#pragma once

/// @file cornerRank.hpp
/// @brief The order corners are ranked in, the ranking, and the greedy minimum-distance
/// filter over ranked corners. **INTERNAL.**

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/error.hpp"
#include "../ops/cornerTypes.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief Strict weak ordering over corners: response DESCENDING, ties broken by
/// DESCENDING raster position -- larger `y` first, then larger `x`.
/// @note **THE TIE RULE IS THE REFERENCE'S, NOT A CHOICE MADE HERE.** gftt.cpp
/// sorts `std::vector<const float*>` -- pointers INTO the `eig` map,
/// collected in ascending raster order -- with
/// `cv_internal::greaterThanPtr`, whose body is
/// `(*a > *b) ? true : (*a < *b) ? false : (a > b)` and whose comment says
/// "Ensure a fully deterministic result of the sort". On a contiguous
/// `CV_32F` map a larger address IS a later raster position, so equal
/// responses come out LATER-POSITION-FIRST there. This comparator is that
/// rule spelled on coordinates instead of addresses. docs/ARCHITECTURE.md
/// section 12 has the case where the direction decides the answer.
/// @note A TOTAL order over distinct positions, as `greaterThanPtr` is over
/// distinct addresses -- so `std::sort` needs no stability from either.
struct CornerStronger {
    /// @note **The response is compared as its BIT PATTERN, which is the same
    /// order.** A response is never negative and never NaN
    /// (docs/ARCHITECTURE.md section 12), so `bits(a) > bits(b)` holds exactly when
    /// `a > b` does and `bits(a) == bits(b)` exactly when they are equal --
    /// the two cases a float comparison needs an unordered test to
    /// separate. The CUDA backend's ordering key rests on the same fact
    /// (`backends/cuda/src/corner.cu`); this is that fact used one step
    /// earlier, on the host, where the corner is still a struct.
    bool operator()(const Corner& a, const Corner& b) const {
        uint32_t ra, rb;
        std::memcpy(&ra, &a.response, sizeof(ra));
        std::memcpy(&rb, &b.response, sizeof(rb));
        if (ra != rb) return ra > rb;
        if (a.y != b.y) return a.y > b.y;
        return a.x > b.x;
    }
};

/// @brief `CornerStronger` over pool entries: the same total order, on the same
/// values. **INTERNAL.**
struct CandidateStronger {
    bool operator()(const CornerCandidate& a, const CornerCandidate& b) const {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        // Little-endian, the eight bytes ARE the key: the response's bits on top,
        // then y, then x, which is exactly the order below -- one 64-bit compare
        // where that is three, and the heap and the sort make little else.
        static_assert(sizeof(CornerCandidate) == 8 && offsetof(CornerCandidate, x) == 0 &&
                          offsetof(CornerCandidate, y) == 2 &&
                          offsetof(CornerCandidate, response) == 4,
                      "the candidate's bytes must be its ordering key");
        uint64_t ka, kb;
        std::memcpy(&ka, &a, sizeof(ka));
        std::memcpy(&kb, &b, sizeof(kb));
        return ka > kb;
#else
        uint32_t ra, rb;
        std::memcpy(&ra, &a.response, sizeof(ra));
        std::memcpy(&rb, &b.response, sizeof(rb));
        if (ra != rb) return ra > rb;
        if (a.y != b.y) return a.y > b.y;
        return a.x > b.x;
#endif
    }
};

// ---------------------------------------------------------------------------
// THE RANK, AND WHY IT NEED NOT COMPARE TWO CORNERS AT ALL
//
// `CornerStronger` is response descending, then y descending, then x
// descending. The suppression sweep appends candidates in RASTER order -- row
// by row, column by column, in both selection forms and through both
// suppression arms -- and the threshold pass that follows only compacts, so the
// pool reaching this stage is still in raster order. Reversed, raster order IS
// "y descending, then x descending": the tie rule, already in the array.
//
// So the rank is a STABLE sort on the response and nothing else. Four
// stable counting passes over the byte lanes of the response's bit pattern,
// complemented so that ascending key order is descending response, with the
// first pass reading the pool backwards to do the reversal. No comparator runs,
// so none of `std::sort`'s branches are there to mispredict -- and mispredicts
// are what the stage costs: on the 752x480 real frame the sort was 7% of a
// detection by instruction count and 27% of it by TIME.
//
// This is the host form of what `backends/cuda/src/corner.cu` found on the
// device, where replacing a comparison sort with count, prefix-sum and emit was
// worth 4x: the raster order already fixes the tie, so ordering work spent
// rediscovering it is work nobody needs.
//
// TWO PRECONDITIONS, AND THE CALLER CHECKS BOTH.
//
// 1. **The pool is in raster order.** It is, unless the candidate buffer
//    FILLED and the top-K heap started evicting -- which reorders it. The
//    callers track that and fall back to `std::sort`, which is the same answer
//    by the same total order.
// 2. **There is room for a scratch pool of `n` corners.** A counting pass
//    scatters, so it needs somewhere to scatter to. That somewhere is the
//    caller's OWN array, past the candidates: the capacity contract already
//    sizes it for the worst-case survivor count, and using slack a caller has
//    already paid for adds nothing to the peak working set -- which is the
//    ceiling this operation is held to. When the slack is not there, the
//    fallback runs.
// ---------------------------------------------------------------------------

/// @brief The response's bit pattern, complemented: ascending key order is
/// DESCENDING response. **INTERNAL.**
/// @note Non-negative and never NaN, so the pattern orders as the float does --
/// the same fact `CornerStronger` and the CUDA key both rest on.
inline uint32_t responseRankKey(const Corner& c) {
    uint32_t bits;
    std::memcpy(&bits, &c.response, sizeof(bits));
    return ~bits;
}

/// @brief Put a RASTER-ORDERED candidate pool into `CornerStronger` order, by
/// stable counting passes and no comparisons. **INTERNAL.**
/// @param corners The pool, in raster order. Sorted in place.
/// @param n Pool size, at least 1.
/// @param scratch Room for `n` corners, which this may leave in any state.
/// @note **ONE 256-entry histogram, reused.** Holding all four at once is
/// 8 kB of stack and this library compiles for a Cortex-M7, so each pass
/// counts its own lane immediately before scattering it. That pass is a
/// sequential read of four bytes per corner against a scatter of twelve,
/// so it is much the cheaper half of what it buys back in stack.
/// @note A pass whose lane is the same for every corner is the identity
/// permutation, so it is skipped. On a binarized response the high lanes
/// usually are -- the map takes about ninety distinct values -- so this is
/// typically two scatters, not four.
inline void rankRasterPool(Corner* corners, size_t n, Corner* scratch) {
    constexpr int kPasses = 4;
    size_t histogram[256];

    Corner* src = corners;
    Corner* dst = scratch;
    bool reversed = false;  // the first pass RUN carries the reversal
    for (int p = 0; p < kPasses; ++p) {
        const int shift = 8 * p;
        for (size_t b = 0; b < 256; ++b) histogram[b] = 0;
        for (size_t i = 0; i < n; ++i) {
            ++histogram[(responseRankKey(src[i]) >> shift) & 0xFFu];
        }
        if (histogram[(responseRankKey(src[0]) >> shift) & 0xFFu] == n) continue;

        // Prefix-sum in place: the histogram becomes each lane's write cursor.
        size_t running = 0;
        for (size_t b = 0; b < 256; ++b) {
            const size_t c = histogram[b];
            histogram[b] = running;
            running += c;
        }
        if (!reversed) {
            // Backwards, so that equal responses come out in reverse raster
            // order -- y descending then x descending, which is the tie rule.
            for (size_t i = n; i-- > 0;) {
                dst[histogram[(responseRankKey(src[i]) >> shift) & 0xFFu]++] = src[i];
            }
            reversed = true;
        } else {
            for (size_t i = 0; i < n; ++i) {
                dst[histogram[(responseRankKey(src[i]) >> shift) & 0xFFu]++] = src[i];
            }
        }
        Corner* const other = src;
        src = dst;
        dst = other;
    }

    if (!reversed) {
        // Every lane constant: one response for the whole pool. The order is
        // then the tie rule alone, which is the pool reversed.
        for (size_t i = 0, j = n; i < j;) {
            --j;
            const Corner t = corners[i];
            corners[i] = corners[j];
            corners[j] = t;
            ++i;
        }
        return;
    }
    if (src != corners) {
        std::memmove(corners, src, n * sizeof(Corner));
    }
}

/// @brief Rank `n` candidates into `CornerStronger` order. **INTERNAL.**
/// @param rasterOrdered Whether the pool is still in the order the sweep
/// appended it -- false once the top-K heap has evicted anything.
/// @param capacity The caller's whole array, which is where the counting
/// passes find their scratch.
/// @note The two arms are the same answer: `CornerStronger` is a total order
/// over distinct positions, so the sorted sequence is unique and no sort
/// can choose between two of them. `Corner.RankArmsAgree` pins it.
inline void rankCandidates(Corner* corners, size_t n, size_t capacity, bool rasterOrdered) {
    // `capacity / 2 >= n` rather than `capacity - n >= n`: the same test on
    // every input the callers can produce, and it cannot wrap on one they
    // cannot.
    if (rasterOrdered && n != 0 && capacity / 2 >= n) {
        rankRasterPool(corners, n, corners + n);
        return;
    }
    std::sort(corners, corners + n, CornerStronger());
}

// ---------------------------------------------------------------------------
// THE GREEDY SPACING FILTER
//
// Walk the ranked candidates strongest first and accept one when no
// ALREADY-ACCEPTED corner is within `minDistance` of it. That is gftt.cpp's
// loop and this is the same answer; what changed is how many corners a
// candidate has to be compared against.
//
// The naive form tests every candidate against every acceptance so far.
// Measured by instruction count on the 752x480 real frame -- 9852 candidates,
// 117 kept -- that was 18.5% of a whole detection, at about 49 distance tests
// per candidate: the second-largest stage of the operation, behind the response
// sweep and ahead of the sort it has always been billed under. `detect_stage_profile`
// could not see it, because on a host with 50% run-to-run scatter the prefix
// arms it differences put the stage at MINUS 8%.
//
// Two changes, and neither takes a byte:
//
// 1. **THE TEST IS INTEGER.** `dx` and `dy` are pixel differences, so
//    `dx*dx + dy*dy` is an integer, and comparing an integer against
//    `minDistance^2` is comparing it against that square's CEILING. The double
//    form was already exact -- the operands are small integers -- so this is
//    the same predicate with the two conversions and the double compare
//    removed.
//
// 2. **THE ACCEPTED SET IS HELD IN ROW ORDER.** A corner further than
//    `floor(sqrt(minDistance^2 - 1))` rows away cannot be within `minDistance`
//    whatever its column, so with the accepted set sorted by `y` the corners
//    that could conflict are ONE CONTIGUOUS RUN of it, found by binary search.
//    A rejection scans that run instead of the whole set, and an acceptance
//    pays a twelve-byte-per-corner memmove instead of the full rescan it used
//    to -- cheaper than the scan it replaces, so the worst case improves too.
//    The greedy's decision depends on the CONTENTS of the accepted set and not
//    on its order, which is what lets the set be stored in a different one.
//
// The caller is promised the corners strongest first, so the accepted set is
// put back into `CornerStronger` order at the end. That restores the answer
// rather than choosing one: a subset of a `CornerStronger`-sorted list, sorted
// by the same total order, is in its original relative order.
// ---------------------------------------------------------------------------

/// @brief The greedy minimum-distance filter, compacting accepted corners to the
/// front of `corners`. **INTERNAL.**
/// @param corners `ranked` candidates in `CornerStronger` order. On return the
/// first `kept` entries are the accepted corners, in that same order.
/// @param minDistance The reference's `minDistance`, which the caller has
/// already established is at least 1 -- below that gftt.cpp runs no spacing
/// filter at all and neither do the callers here.
/// @param limit The most corners that may be kept.
/// @return How many were kept.
/// @note In place, and the write index never passes the read index: the
/// candidate is copied out before anything moves, and every write lands at or
/// below `kept`, which is at most `i`.
inline size_t spacingFilter(Corner* corners, size_t ranked, double minDistance, size_t limit) {
    // An integer d^2 is below minDistance^2 exactly when it is below that
    // square's ceiling -- for an integer square the ceiling is the square and
    // the STRICT comparison is unchanged, and for any other the ceiling is the
    // first integer above it. Capped short of `long long`'s range so a caller
    // passing an absurd distance saturates instead of wrapping; at that size
    // every pair in any frame conflicts either way.
    const double sq = minDistance * minDistance;
    constexpr double kCap = 4.0e18;
    const long long limitSq =
        (sq >= kCap) ? static_cast<long long>(kCap) : static_cast<long long>(std::ceil(sq));

    // The widest row separation that can still conflict: the largest `band`
    // with `band*band < limitSq`. Taken from the square root and then walked to
    // the exact integer, because a root that lands a ulp either side of the
    // boundary would narrow the search by a row and drop a real conflict.
    long long band = static_cast<long long>(std::sqrt(static_cast<double>(limitSq)));
    if (band < 0) band = 0;
    while (band > 0 && band * band >= limitSq) --band;
    while ((band + 1) * (band + 1) < limitSq) ++band;

    size_t kept = 0;
    for (size_t i = 0; i < ranked && kept < limit; ++i) {
        const Corner candidate = corners[i];
        const long long cy = static_cast<long long>(candidate.y);
        const long long cx = static_cast<long long>(candidate.x);

        // The first accepted corner whose row is within the band. Everything
        // before it is too far above to conflict, whatever its column.
        size_t lo = 0, hi = kept;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (static_cast<long long>(corners[mid].y) < cy - band) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        bool good = true;
        for (size_t j = lo; j < kept; ++j) {
            const long long dy = static_cast<long long>(corners[j].y) - cy;
            if (dy > band) break;  // sorted by row: nothing after this is closer
            const long long dx = static_cast<long long>(corners[j].x) - cx;
            // The column has the same bound as the row, and testing it before
            // squaring is what keeps `dx*dx + dy*dy` inside `long long`: both
            // terms are then below `limitSq`, whose own cap is a quarter of the
            // type. The double form this replaces could not overflow and this
            // one must not either.
            if (dx > band || dx < -band) continue;
            if (dx * dx + dy * dy < limitSq) {
                good = false;
                break;
            }
        }
        if (!good) continue;

        // Insert in row order. The position is at or after `lo`, since every
        // corner before it is on a strictly earlier row.
        size_t ip = lo, ihi = kept;
        while (ip < ihi) {
            const size_t mid = ip + (ihi - ip) / 2;
            if (static_cast<long long>(corners[mid].y) <= cy) {
                ip = mid + 1;
            } else {
                ihi = mid;
            }
        }
        if (ip < kept) {
            std::memmove(corners + ip + 1, corners + ip, (kept - ip) * sizeof(Corner));
        }
        corners[ip] = candidate;
        ++kept;
    }

    // Back into the order the caller is promised. See the section comment on
    // why this restores the answer rather than picking one.
    std::sort(corners, corners + kept, CornerStronger());
    return kept;
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
