#pragma once

/// @file lkTrackBatch.hpp
/// @brief A range of keypoints through one pyramid level, eight at a time on AVX2.
/// **INTERNAL.** The points are impl/lkPoint.hpp's, bit for bit; the vector kernel is
/// impl/lkBatch_impl.hpp's.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "../ops/corner.hpp"       // minEigenValue
#include "../ops/covariance.hpp"
#include "../ops/opticalFlowTypes.hpp"
#include "../ops/reduce.hpp"
#include "lkArithmetic.hpp"
#include "lkBatch_impl.hpp"
#include "lkContext.hpp"
#include "lkPoint.hpp"
#include "lkWindow.hpp"
#include "lkWindowSums.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief Force the scalar path, for the tests. **INTERNAL, and not a tuning knob.** The
/// tests run both paths on the same input and compare. A plain `bool`, so not thread-safe
/// to flip while tracking.
BINCV_ARM_SWITCH(lkBatchEnabled, true)

#if defined(BINCV_HAVE_AVX2)

/// @brief One lane: the keypoint it holds and where that point's iteration stands.
/// **INTERNAL.** Per keypoint and scalar on purpose. Only the ten window sums are
/// vectorized; the rest is impl/lkPoint.hpp's functions on `LkDoubleState`.
template <typename WordType>
struct LkLane {
    RegionWords<WordType> region{};
    LkDoubleState state;
    LkDoubleTaps taps;      ///< `tapX`, `tapY` are also what the staged taps were read at
    size_t p = 0;
    size_t rows = 0;
    int it = 0;
    bool active = false;
    bool tapsStaged = false;
};

/// @brief Eight windows' worth of staged operands, in the ONE layout that makes the
/// batch worth having. **INTERNAL**.
///
/// `[row][plane][lane]`: eight keypoints' words at the same row and plane are eight
/// adjacent `uint32_t`, so a `__m256i` load fetches one word from each of eight
/// keypoints. The other arrangement -- one keypoint's window contiguous -- was
/// measured and lost: its vector arithmetic won on operation count and its
/// **gathers** gave the win back.
/// The fix was never a better gather; it was arranging not to need one.
template <size_t N, typename WordType>
struct LkBatchArrays {
    WordType self[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType magX[kLkBatchMaxRows][N][kLkBatchLanes];   ///< masked to each lane's region
    WordType magY[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType signX[kLkBatchMaxRows][kLkBatchLanes];
    WordType signY[kLkBatchMaxRows][kLkBatchLanes];
    WordType t00[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType t01[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType t10[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType t11[kLkBatchMaxRows][N][kLkBatchLanes];
    WordType splitP[kLkBatchMaxRows][N][kLkBatchLanes];   ///< kernel scratch
    WordType splitN[kLkBatchMaxRows][N][kLkBatchLanes];
};

/// @brief Stage ONE lane's iteration-invariant words, and zero-pad it to `winRows`.
/// **INTERNAL**.
///
/// The scalar `stageWindow` written into a lane of the batch layout — same eight words
/// per row, same masking, scattered instead of packed.
///
/// **THE ZERO PADDING IS WHY CLIPPED WINDOWS NEED NO SPECIAL CASE.** Lanes in a batch
/// have different heights, and the vector kernel runs the TALLEST. A short lane's
/// remaining rows are given **zero magnitude**, and a zero magnitude contributes
/// exactly zero to every one of the ten sums — `popcount(V & 0)` is 0 whatever `V` is.
/// So a half-clipped window batches with a full one and the answer is unchanged, with
/// no per-lane row masking anywhere in the kernel.
///
/// Column clipping needs nothing at all: the region mask is applied to `magX`/`magY`
/// here, once, and every product is taken against a masked magnitude.
template <size_t N, typename WordType>
inline void stageLane(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                      LkBatchArrays<N, WordType>& b, size_t lane, size_t winRows) {
    const size_t words = minRowWords<WordType>(lv.prev[0].width);
    const WordType mask = lowBitsMask<WordType>(r.x1 - r.x0);
    size_t i = 0;
    for (size_t y = r.y0; y < r.y1; ++y, ++i) {
        for (size_t k = 0; k < N; ++k) {
            b.self[i][k][lane] = alignedWord<WordType>(lv.prev[k].row(y), words, r.x0);
            b.magX[i][k][lane] = static_cast<WordType>(
                alignedWord<WordType>(lv.dxMag[k].row(y), words, r.x0) & mask);
            b.magY[i][k][lane] = static_cast<WordType>(
                alignedWord<WordType>(lv.dyMag[k].row(y), words, r.x0) & mask);
        }
        b.signX[i][lane] = alignedWord<WordType>(lv.dxSign.row(y), words, r.x0);
        b.signY[i][lane] = alignedWord<WordType>(lv.dySign.row(y), words, r.x0);
    }
    for (; i < winRows; ++i) {
        for (size_t k = 0; k < N; ++k) {
            b.magX[i][k][lane] = 0;
            b.magY[i][k][lane] = 0;
        }
    }
}

/// @brief Refresh ONE lane's four tap words per row at a new integer displacement.
/// **INTERNAL**. `RowReader::extractTaps`, scattered into the lane.
/// @note The `+1`-tap-is-a-shift and the interior fast path, both preserved:
/// the taps for row `i+1`'s upper pair are row `i`'s lower pair, and a window
/// narrower than a word gets its `+1` column by shifting rather than re-reading.
template <size_t N, typename WordType>
inline void extractLaneTaps(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                            long long tapX, long long tapY, LkBatchArrays<N, WordType>& b,
                            size_t lane) {
    const size_t words = minRowWords<WordType>(lv.prev[0].width);
    const size_t width = r.x1 - r.x0;
    const bool tapIsShift = width < bitsPerWord<WordType>();
    const long long srcX = static_cast<long long>(r.x0) + tapX;
    const long long lastCol = static_cast<long long>(lv.next[0].width) - 1;
    const bool colsInside = srcX >= 0 && srcX + static_cast<long long>(width) <= lastCol;
    const size_t height = lv.next[0].height;
    // ROW i's LOWER TAP IS ROW i+1's UPPER TAP -- they name the same level row at the
    // same displacement. Reading it twice is what `RowReader` does, and there it costs
    // nothing worth naming because the two reads are adjacent in one row's work. Here
    // the window is walked once per iteration for eight lanes, so halving the reads of
    // `lv.next` halves the scalar half of the batch's inner loop.
    //
    // Sound because the two spellings agree wherever both apply: `alignedWord` is
    // the interior fast path for exactly the case `displacedRow(...).word(0)` would
    // compute the same bits more slowly, and outside it both sides take `displacedRow`.
    const auto readRow = [&](long long sy, size_t k, long long sx) -> WordType {
        if (colsInside && sy >= 0 && sy < static_cast<long long>(height) && sx == srcX) {
            return alignedWord<WordType>(lv.next[k].row(static_cast<size_t>(sy)), words,
                                         static_cast<size_t>(sx));
        }
        return displacedRow<WordType>(lv.next[k], sy, sx).word(0);
    };

    WordType carry[N];
    WordType carryShift[N];
    bool haveCarry = false;
    size_t i = 0;
    for (size_t y = r.y0; y < r.y1; ++y, ++i) {
        const long long srcY = static_cast<long long>(y) + tapY;
        for (size_t k = 0; k < N; ++k) {
            const WordType upper = haveCarry ? carry[k] : readRow(srcY, k, srcX);
            const WordType lower = readRow(srcY + 1, k, srcX);
            carry[k] = lower;
            b.t00[i][k][lane] = upper;
            b.t10[i][k][lane] = lower;
            if (tapIsShift) {
                b.t01[i][k][lane] = static_cast<WordType>(upper >> 1);
                b.t11[i][k][lane] = static_cast<WordType>(lower >> 1);
            } else {
                const WordType upperR =
                    haveCarry ? carryShift[k] : readRow(srcY, k, srcX + 1);
                const WordType lowerR = readRow(srcY + 1, k, srcX + 1);
                carryShift[k] = lowerR;
                b.t01[i][k][lane] = upperR;
                b.t11[i][k][lane] = lowerR;
            }
        }
        haveCarry = true;
    }
}

/// @brief The 2x2 covariance from ONE LANE of an already-staged batch. **INTERNAL**.
/// For `stagedCovariance`'s reason, in the batch's `[row][plane][lane]`
/// layout: the words are already here, so reading the level's planes a second
/// time is pure repetition.
template <size_t N, typename WordType>
inline GradientCovariance stagedCovarianceLane(const LkBatchArrays<N, WordType>& b,
                                               size_t lane, size_t rows) {
    BitSlicedPairCounts<N> total;
    for (size_t i = 0; i < rows; ++i) {
        const WordType selector =
            static_cast<WordType>(b.signX[i][lane] ^ b.signY[i][lane]);
        for (size_t x = 0; x < N; ++x) {
            for (size_t y = x; y < N; ++y) {
                total.xx[x][y] += popcountWord<WordType>(
                    static_cast<WordType>(b.magX[i][x][lane] & b.magX[i][y][lane]));
                total.yy[x][y] += popcountWord<WordType>(
                    static_cast<WordType>(b.magY[i][x][lane] & b.magY[i][y][lane]));
            }
        }
        for (size_t x = 0; x < N; ++x) {
            for (size_t y = 0; y < N; ++y) {
                const WordType both =
                    static_cast<WordType>(b.magX[i][x][lane] & b.magY[i][y][lane]);
                total.xyTotal[x][y] += popcountWord<WordType>(both);
                total.xySet[x][y] +=
                    popcountWord<WordType>(static_cast<WordType>(both & selector));
            }
        }
    }
    return combineBitSlicedPairs<N>(total);
}

/// @brief Track a RANGE of points through one level, eight at a time, with **lane
/// refill**. **INTERNAL**.
///
/// **THE REFILL IS THE DESIGN, NOT A REFINEMENT ON TOP OF IT.**
/// The iteration distribution was counted before any of
/// this was written: **72.6% of point-levels finish in two iterations or fewer, and a
/// 3.6% tail runs the cap of twenty.** Eight lanes in lockstep cost the MAXIMUM of
/// eight draws from that distribution, which measured **5.20 against a mean of 3.24 --
/// 39.9% of every lane slot wasted.** A naive lockstep batch would have turned a 3.1x
/// kernel into 1.31x on `track`.
///
/// So a lane that finishes takes **the next untracked point** instead of idling. That
/// costs one re-staging, which is the same staging the scalar path does for every
/// point anyway: the work is not new, it happens at a different time.
///
/// @param pFirst,pEnd The half-open range of points this call owns. Splitting the
/// ARRAY is how the operation threads — each range refills from its own
/// cursor and writes only its own points' outputs.
///
/// @note **Points the batch cannot hold are not skipped, they are tracked here**, by
/// `trackOnePoint`, at the moment the refill reaches them. A window wider than a
/// word or taller than `kLkBatchMaxRows` is rare (the shipped window is 31x31)
/// and correct either way. So is every point of a call whose iteration limit is
/// zero: a lane's count is tested after its iteration, and that call takes none.
template <size_t N, typename WordType>
inline void trackRangeBatched(const LKLevelN<N, WordType>& lv, size_t li, const LKContext& c,
                              bool finest, float scale, long long levelWidth,
                              long long levelHeight, double levelMinEigScale,
                              size_t pFirst, size_t pEnd) {
    LkBatchArrays<N, WordType> b;
    // Zeroed once, not per refill. Padded rows keep whatever a previous occupant of
    // the lane left in the TAP arrays -- which is harmless, because their magnitude is
    // zero -- but reading never-written memory is not, so the first pass over each
    // array must find it defined.
    std::memset(&b, 0, sizeof(b));

    LkLane<WordType> lane[kLkBatchLanes];
    const size_t winRows =
        static_cast<size_t>(c.winH) < kLkBatchMaxRows ? static_cast<size_t>(c.winH)
                                                      : kLkBatchMaxRows;
    size_t cursor = pFirst;

    // The next point that is still in play after its window is staged and its matrix
    // tested, into lane L. Leaves the lane idle when the range is exhausted.
    const auto refill = [&](size_t L) {
        while (cursor < pEnd) {
            const size_t p = cursor++;
            if (c.status[p] == 0 || li > entryLevelFor(c, p)) continue;
            float prevX, prevY;
            Rect window;
            RegionWords<WordType> region;
            if (!placeWindow(lv, c, p, scale, levelWidth, levelHeight, prevX, prevY, window,
                             region)) {
                if (finest) c.status[p] = 0;
                continue;
            }
            const size_t width = region.x1 - region.x0;
            const size_t rows = region.y1 - region.y0;
            if (width == 0 || width > bitsPerWord<WordType>() || rows > kLkBatchMaxRows ||
                c.maxIterations == 0) {
                trackOnePoint<LKLevelN<N, WordType>, WordType>(
                    lv, li, c, p, finest, scale, levelWidth, levelHeight, levelMinEigScale);
                continue;
            }
            // Stage FIRST, then take the covariance off the staged lane: a rejected
            // point pays one staging it did not use, against a whole second traversal
            // of the level's planes for every point that IS accepted.
            stageLane<N, WordType>(lv, region, b, L, winRows);
            const GradientCovariance a = stagedCovarianceLane<N, WordType>(b, L, rows);
            LkLane<WordType>& s = lane[L];
            if (!beginDouble(a, levelMinEigScale, c, p, prevX, prevY, s.state)) {
                if (finest) c.status[p] = 0;
                continue;
            }
            s.region = region;
            s.p = p;
            s.rows = rows;
            s.it = 0;
            s.active = true;
            s.tapsStaged = false;
            return;
        }
    };

    int32_t outX[5 * kLkBatchLanes];
    int32_t outY[5 * kLkBatchLanes];
    const auto laneSums = [](const int32_t* out, size_t L) {
        TapSums sums;
        sums.t00 = out[0 * kLkBatchLanes + L];
        sums.t01 = out[1 * kLkBatchLanes + L];
        sums.t10 = out[2 * kLkBatchLanes + L];
        sums.t11 = out[3 * kLkBatchLanes + L];
        sums.self = out[4 * kLkBatchLanes + L];
        return sums;
    };

    for (;;) {
        bool any = false;
        for (size_t L = 0; L < kLkBatchLanes; ++L) {
            if (!lane[L].active) refill(L);
            any = any || lane[L].active;
        }
        if (!any) break;

        // Per lane: the range test and the displacement, and its taps where it moved.
        size_t rowsMax = 0;
        bool lost = false;
        for (size_t L = 0; L < kLkBatchLanes; ++L) {
            LkLane<WordType>& s = lane[L];
            if (!s.active) continue;
            // LOSS RULE 3 -- the estimate walked out of range.
            if (originOutOfRange(floorToLL(s.state.nextX), floorToLL(s.state.nextY), c,
                                 levelWidth, levelHeight)) {
                if (finest) c.status[s.p] = 0;
                s.active = false;
                lost = true;
                continue;
            }
            const LkDoubleTaps t = splitDisplacement(s.state.prevX, s.state.prevY,
                                                     s.state.nextX, s.state.nextY);
            // The iteration shrinks the displacement, so once the estimate settles inside
            // a pixel the same four words serve every remaining iteration.
            if (!s.tapsStaged || s.taps.tapX != t.tapX || s.taps.tapY != t.tapY) {
                extractLaneTaps<N, WordType>(lv, s.region, t.tapX, t.tapY, b, L);
                s.tapsStaged = true;
            }
            s.taps = t;
            if (s.rows > rowsMax) rowsMax = s.rows;
        }
        // A lane lost here would idle through the kernel call. Refill first -- the
        // whole point of this is that an idle lane is the expensive thing.
        if (lost) continue;

        lkBatchResidual<N>(&b.self[0][0][0], &b.t00[0][0][0], &b.t01[0][0][0],
                           &b.t10[0][0][0], &b.t11[0][0][0], &b.magX[0][0][0],
                           &b.signX[0][0], &b.magY[0][0][0], &b.signY[0][0], rowsMax,
                           &b.splitP[0][0][0], &b.splitN[0][0][0], outX, outY);

        // Per lane: the solve and the stopping tests, the iteration cap last.
        for (size_t L = 0; L < kLkBatchLanes; ++L) {
            LkLane<WordType>& s = lane[L];
            if (!s.active) continue;
            const bool converged = stepDouble(s.state, s.taps, laneSums(outX, L),
                                              laneSums(outY, L), s.it, c, s.p);
            ++s.it;
            if (!converged && s.it < c.maxIterations) continue;
            if (finest && c.status[s.p] != 0)
                finishPoint(lv, c, s.p, s.region, s.state.prevX, s.state.prevY, levelWidth,
                            levelHeight);
            s.active = false;
        }
    }
}

#endif  // BINCV_HAVE_AVX2

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
