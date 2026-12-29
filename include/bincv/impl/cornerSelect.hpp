#pragma once

/// @file cornerSelect.hpp
/// @brief The two selections behind the public ones: over a frame-sized response map,
/// and over a streamed response in a candidate pool of bounded size. **INTERNAL.**

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../ops/cornerTypes.hpp"
#include "cornerRank.hpp"
#include "cornerSweep.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief The selection, over whichever pixels `admit` admits. **INTERNAL.**
/// @note One body, two instantiations: the mask is resolved once at the call
/// rather than tested per pixel through a branch that is uniform anyway.
template <typename Admit>
inline CornerResult selectGoodFeaturesWith(ConstResponseMap response, const Admit& admit,
                                           const GoodFeaturesParams& params, Corner* corners,
                                           size_t capacity) {
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    CornerResult out;
    // NOT `|| capacity == 0`. A caller passing 0 still gets an honest
    // `candidatesTruncated`, because "the buffer could not hold every NMS
    // survivor" is true of a zero-length buffer whenever a survivor exists -- and
    // that flag is the only way a caller learns the answer is a restriction of the
    // reference's. The scan below returns as soon as it finds the first survivor.
    if (response.empty()) return out;
    BINCV_ASSERT(response.stride >= response.width || response.height <= 1,
                 "corner: multi-row map needs a stride covering a whole row");

    const int width = static_cast<int>(response.width);
    const int height = static_cast<int>(response.height);

    // 1. maxVal over the WHOLE map, border included -- cv::minMaxLoc's region, and
    // over the ADMITTED pixels of it, because cv::minMaxLoc takes the mask too. With
    // no mask every pixel is admitted and this is the plain maximum.
    // The mask-free path is split out, and the split is a MEASURED fix, not
    // tidiness: with the admit test inside, the per-pixel branch leaves the
    // compiler nothing to vectorize at all, and the equivalent pass in the
    // streaming form is then 29% of a whole detection on the reference device.
    // `Admit` is a compile-time type, so the no-mask specialization resolves at
    // instantiation, not per pixel. Splitting the loop was NOT enough on its
    // own -- see THE RUNNING MAXIMUM on why `rowMax` reduces bit patterns
    // rather than floats.
    float maxVal = 0.0f;
    bool admittedAny = false;
    if constexpr (std::is_same_v<Admit, AdmitAll>) {
        for (int y = 0; y < height; ++y) {
            const float* r = response.row(static_cast<size_t>(y));
            const float m = impl::rowMax(r, static_cast<size_t>(width));
            maxVal = m > maxVal ? m : maxVal;
        }
        admittedAny = true;
    } else {
        for (int y = 0; y < height; ++y) {
            const float* r = response.row(static_cast<size_t>(y));
            for (int x = 0; x < width; ++x) {
                if (!admit(x, y)) continue;
                const float v = r[static_cast<size_t>(x)];
                if (!admittedAny || v > maxVal) {
                    maxVal = v;
                    admittedAny = true;
                }
            }
        }
    }
    // A mask that admits nothing leaves no pixel that could become a candidate, so
    // there is nothing for the threshold to be a fraction OF and nothing to rank.
    if (!admittedAny) return out;

    // 2. The THRESH_TOZERO cut, in the reference's own arithmetic: the product is
    // formed in double (cv::threshold takes a double) and narrowed to float
    // (cv::threshold narrows for a CV_32F source), and the comparison is
    // STRICTLY greater. A map that is everywhere zero gives maxVal == 0, thr ==
    // 0, and no survivor -- which is the blank-frame case, and is why no
    // special case for it exists.
    const float threshold = static_cast<float>(static_cast<double>(maxVal) * params.qualityLevel);

    // 3. NMS, fused with the threshold. `dilate` + `val == tmp[x]` on the
    // THRESHOLDED map is exactly "val > threshold and val is the maximum of its
    // 3x3 neighbourhood in the RAW map": a neighbour at or below the threshold
    // is zeroed and cannot exceed val, which is itself above the threshold. So
    // the reference's second frame-sized float buffer is not needed and is not
    // taken.
    size_t ranked = 0;
    // The pool is appended in raster order and stays that way until the buffer
    // fills and the heap starts evicting. The rank below is cheaper when it
    // holds -- see THE RANK above -- so it is tracked rather than assumed.
    bool rasterOrdered = true;
    for (int y = 1; y + 1 < height; ++y) {
        const float* prev = response.row(static_cast<size_t>(y - 1));
        const float* cur = response.row(static_cast<size_t>(y));
        const float* next = response.row(static_cast<size_t>(y + 1));
        for (int x = 1; x + 1 < width; ++x) {
            const float val = cur[static_cast<size_t>(x)];
            if (!(val > threshold)) continue;
            bool isMax = true;
            for (int dx = -1; dx <= 1 && isMax; ++dx) {
                const size_t c = static_cast<size_t>(x + dx);
                if (prev[c] > val || cur[c] > val || next[c] > val) isMax = false;
            }
            if (!isMax) continue;
            // AFTER the suppression, not before it: a masked-out neighbour still
            // suppresses, which is what the dilate in the reference does.
            if (!admit(x, y)) continue;

            Corner candidate;
            candidate.x = x;
            candidate.y = y;
            candidate.response = val;

            if (ranked < capacity) {
                // Appended, not pushed. The heap exists only to bound the
                // retained set to `capacity`, so until the buffer is full it
                // orders nothing that is not re-sorted below anyway -- and this
                // loop runs once per NMS survivor, 9852 times on the real
                // frame. It is heapified once, at the moment it first matters.
                corners[ranked++] = candidate;
                if (ranked == capacity) {
                    std::make_heap(corners, corners + ranked, impl::CornerStronger());
                }
            } else {
                // Full: the buffer is a max-heap under CornerStronger, and
                // CornerStronger is the SORT order -- "less" means "stronger" --
                // so the heap's maximum, `corners[0]`, is the WEAKEST retained
                // candidate. That is the one to evict, and the test below is
                // exactly "does this candidate beat the weakest we kept".
                //
                // THE COMPARATOR MUST BE THE SORT'S OWN, NOT ITS REVERSE. A heap
                // built with the reverse order puts the STRONGEST at the root, and
                // the eviction test then fires only for a new global maximum --
                // which discards the previous maximum and leaves the buffer
                // holding the first-scanned survivors instead of the strongest
                // ones. `Corner.CapacityContract` pins the prefix property that
                // catches that, not merely `corners[0]`.
                out.candidatesTruncated = true;
                if (capacity == 0) {
                    // Nothing can ever be ranked, so nothing further can change.
                    // The flag is still the honest answer: survivors exist and this
                    // call could hold none of them.
                    out.candidatesRanked = 0;
                    return out;
                }
                rasterOrdered = false;
                if (impl::CornerStronger()(candidate, corners[0])) {
                    std::pop_heap(corners, corners + ranked, impl::CornerStronger());
                    corners[ranked - 1] = candidate;
                    std::push_heap(corners, corners + ranked, impl::CornerStronger());
                }
            }
        }
    }
    out.candidatesRanked = ranked;
    if (ranked == 0) return out;

    // 4a. Rank. Neither arm allocates: the counting passes scatter into the
    // caller's own slack and `std::sort` is in place. `std::stable_sort` would
    // allocate, which is why the comparator is a TOTAL order instead.
    impl::rankCandidates(corners, ranked, capacity, rasterOrdered);

    // 4b. The greedy spacing filter, compacting accepted corners to the front. The
    // write index never passes the read index, so the compaction is safe in
    // place. Exhaustive rather than gridded: see "The grid is not needed for
    // the answer" at the top of the file.
    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    size_t kept = 0;
    if (params.minDistance >= 1.0) {
        kept = impl::spacingFilter(corners, ranked, params.minDistance, limit);
    } else {
        // gftt.cpp's `else` branch: no spacing at all, just the strongest
        // `maxCorners`. Already sorted and already in place.
        kept = (ranked < limit) ? ranked : limit;
    }
    out.count = kept;
    return out;
}

/// @brief The bounded-pool selection, over whatever produces the frame's response rows.
/// **INTERNAL.** `sweep(onCandidate)` runs one whole sweep -- `sweepCornerResponses`
/// with the caller's row source -- and returns its maximum; it is run again for each
/// pass the spacing walk needs. `masked` says a mask restricted the sweep.
template <typename Sweep>
inline CornerResult selectWithBoundedPool(size_t width, size_t height,
                                          const GoodFeaturesParams& params, ResponseMap ring,
                                          bool masked, Sweep&& sweep, CornerCandidate* pool,
                                          size_t poolCapacity, Corner* corners, size_t capacity) {
    static_cast<void>(ring);  // read only by the assert below, which a release build drops
    CornerResult out;
    out.passes = 0;
    if (width == 0 || height == 0) return out;
    BINCV_ASSERT(ring.data != nullptr && ring.width == width &&
                     ring.height >= kResponseRingRows && ring.stride >= ring.width,
                 "corner: the ring must be three rows of the frame's width");

    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    const bool spaced = params.minDistance >= 1.0;
    // The spacing filter's integer bounds, as `impl::spacingFilter` derives them.
    long long limitSq = 0, band = 0;
    if (spaced) {
        const double sq = params.minDistance * params.minDistance;
        constexpr double kCap = 4.0e18;
        limitSq = (sq >= kCap) ? static_cast<long long>(kCap) : static_cast<long long>(std::ceil(sq));
        band = static_cast<long long>(std::sqrt(static_cast<double>(limitSq)));
        if (band < 0) band = 0;
        while (band > 0 && band * band >= limitSq) --band;
        while ((band + 1) * (band + 1) < limitSq) ++band;
    }

    const impl::CandidateStronger stronger;
    float threshold = 0.0f;
    bool haveBoundary = false;
    CornerCandidate boundary;
    size_t kept = 0;  // corners[0, kept) is the walk's accepted set, in ROW order

    for (;;) {
        ++out.passes;
        size_t retained = 0;
        float maxDiscarded = -1.0f;
        const float runningMax = sweep([&](int x, int cy, float val) {
                CornerCandidate c;
                c.x = static_cast<uint16_t>(x);
                c.y = static_cast<uint16_t>(cy);
                c.response = val;
                // After the first pass, only candidates strictly weaker than every
                // one already walked, and above the threshold the first pass fixed.
                if (haveBoundary && (!(val > threshold) || !stronger(boundary, c))) return;
                if (retained < poolCapacity) {
                    pool[retained++] = c;
                    if (retained == poolCapacity) std::make_heap(pool, pool + retained, stronger);
                    return;
                }
                if (stronger(c, pool[0])) {
                    if (pool[0].response > maxDiscarded) maxDiscarded = pool[0].response;
                    std::pop_heap(pool, pool + retained, stronger);
                    pool[retained - 1] = c;
                    std::push_heap(pool, pool + retained, stronger);
                } else if (val > maxDiscarded) {
                    maxDiscarded = val;
                }
            });
        if (out.passes == 1) {
            if (masked && runningMax == -1.0f) return out;
            threshold = static_cast<float>(static_cast<double>(runningMax) * params.qualityLevel);
        }

        size_t ranked = 0;
        for (size_t i = 0; i < retained; ++i) {
            if (pool[i].response > threshold) pool[ranked++] = pool[i];
        }
        out.candidatesRanked += ranked;
        if (ranked == 0) break;
        std::sort(pool, pool + ranked, stronger);

        // The greedy walk, continued: the accepted set is held in row order so the
        // corners that could conflict are one contiguous run (impl::spacingFilter
        // explains the bounds).
        for (size_t i = 0; i < ranked && kept < limit; ++i) {
            const long long cy = static_cast<long long>(pool[i].y);
            const long long cx = static_cast<long long>(pool[i].x);
            size_t lo = 0;
            if (spaced) {
                size_t hi = kept;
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
                    if (dy > band) break;
                    const long long dx = static_cast<long long>(corners[j].x) - cx;
                    if (dx > band || dx < -band) continue;
                    if (dx * dx + dy * dy < limitSq) {
                        good = false;
                        break;
                    }
                }
                if (!good) continue;
            }
            size_t ip = lo, ihi = kept;
            while (ip < ihi) {
                const size_t mid = ip + (ihi - ip) / 2;
                if (static_cast<long long>(corners[mid].y) <= cy) {
                    ip = mid + 1;
                } else {
                    ihi = mid;
                }
            }
            if (ip < kept) std::memmove(corners + ip + 1, corners + ip, (kept - ip) * sizeof(Corner));
            corners[ip].x = static_cast<int>(pool[i].x);
            corners[ip].y = static_cast<int>(pool[i].y);
            corners[ip].response = pool[i].response;
            ++kept;
        }
        // Done when the walk filled its limit, or when nothing it has not walked is
        // left above the threshold.
        if (kept >= limit || !(maxDiscarded > threshold)) break;
        boundary = pool[ranked - 1];
        haveBoundary = true;
    }

    std::sort(corners, corners + kept, impl::CornerStronger());
    out.count = kept;
    return out;
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
