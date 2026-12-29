#pragma once

/// @file blockMatch.hpp
/// @brief Keypoint tracking by integer Hamming block matching over bit-packed
/// frames. **API TIER 3** -- no OpenCV equivalent. The name follows
/// `calcOpticalFlowPyrLK`'s shape because it fills the same slot in a
/// pipeline, not because OpenCV has this operation.
///
/// There are two ways to track keypoints on binary frames: Lucas-Kanade over
/// binarized derivatives (ops/opticalFlow.hpp, "the LK tracker" below) and the
/// block matching here. This file is the second, built so the two can be
/// compared.
///
/// **SCOPE.** `cv::matchTemplate` is deliberately absent from binCV and stays
/// absent: template matching as an OPERATION is out of scope (docs/ARCHITECTURE.md,
/// section 7). This is not that. It is a tracker's internal search, and it
/// exposes no template-matching API -- the entry point takes keypoints and
/// returns tracked keypoints, exactly as `calcOpticalFlowPyrLK` does.
///
/// ===========================================================================
/// WHAT IT IS, AND WHAT IT COSTS AND SAVES AGAINST THE LK TRACKER
/// ===========================================================================
/// For each keypoint, take the previous frame's window and slide it over the next
/// frame at INTEGER displacements, scoring each by Hamming distance. On bit-packed
/// frames that score is `popcount((prev ^ next) & mask)` per word -- one XOR and
/// one popcount, no derivative, no covariance, no solve, **and not one
/// floating-point operation inside the search**.
///
/// * **IT NEEDS NO DERIVATIVE, AND THAT IS A FOOTPRINT RESULT, NOT A DETAIL.**
/// The LK tracker carries two `SignedQuantMat` pyramids -- `2(N+1)` planes per
/// level on top of the two frames. Block matching carries the two frames and
/// nothing else.
/// * **Its cost is `O(R²)` per level where the LK tracker's is `O(iterations)`.** The
/// search radius is the whole cost story, and the benchmark sweeps it.
/// * **Its accuracy floor is derivable and is stated before any measurement**:
/// a whole-pixel matcher returns `round(d)`, so on a translation with
/// fractional part `q` its per-axis error is exactly `min(q, 1-q)`, which over
/// `q` uniform is **0.2887 px per axis and 0.408 px over two**. `subPixel`
/// below is what addresses that, and it is the only part of this file that is
/// not integer arithmetic.
/// * **It is a ONE-BIT algorithm.** Hamming distance is defined on bits. The LK
/// tracker does better on a 1/2/2/2-bit pyramid than on 1/1/1/1, and block
/// matching cannot enter that comparison without an N-bit cost function. The
/// benchmark reports both the same-depth comparison (the algorithm question)
/// and the best-depth one (the practical question) rather than picking
/// whichever flatters block matching.
///
/// ===========================================================================
/// CONTRACTS -- the same ones ops/opticalFlow.hpp carries
/// ===========================================================================
/// * **Views, never containers**.
/// * **No heap, anywhere, and no scratch buffer.** The search keeps a running
/// minimum rather than a cost surface: a `(2R+1)²` surface would be scratch,
/// and the sub-pixel fit re-evaluates the minimum and its four neighbours instead --
/// five window scores against the `(2R+1)²` the search already paid.
/// * **Never throws.** A track that fails reports `status[i] == 0`.
/// * **Windows clip at the frame edge** and next-frame reads outside the level
/// **replicate**, through the same `impl::clipRegion` and
/// `impl::ReplicatedShiftedRow` the LK tracker uses -- so the two differ in
/// the SEARCH and in nothing else, which is what makes a comparison.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../impl/kernel_util.hpp"
// Point2f, impl::displacedRow, impl::ReplicatedShiftedRow, impl::floorToLL --
// block matching reuses the LK tracker's tap machinery deliberately. Two implementations of
// "read the next frame displaced by (dx, dy) with a replicate border" is how two
// border behaviors happen, and the comparison would then not be one.
#include "opticalFlow.hpp"
#include "reduce.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief Search and window parameters for `calcOpticalFlowBlockMatch`. **API TIER 3.**
struct BlockMatchParams {
    int winWidth = 31;   ///< window width in pixels, > 2
    int winHeight = 31;  ///< window height in pixels, > 2

    /// @brief Half-extent of the integer search at EACH level, in pixels.
    /// @note The cost is `(2*searchRadius + 1)^2` window scores per point per
    /// level, so this is the operation's whole cost story. Coarse-to-fine
    /// makes it cheap in the useful sense: a radius of `R` over `L` levels
    /// reaches a displacement of `R * (2^L - 1)`, so R = 2 over four levels
    /// already covers +/- 30 px at 25 scores per level.
    int searchRadius = 2;

    /// @brief Refine the level-0 result to sub-pixel by fitting a parabola to the
    /// Hamming cost along each axis.
    /// @note This is the ONLY floating-point arithmetic in the operation, it runs
    /// once per point at level 0, and it exists because the integer floor is
    /// 0.408 px (see the header). Five extra window scores per point: the four
    /// neighbours of the integer minimum and the minimum again.
    bool subPixel = true;

    /// @brief Center each point's search on the estimate already in `nextPts`
    /// instead of on `prevPts`. `calcOpticalFlowPyrLK`'s `useInitialFlow`, and
    /// `cv::OPTFLOW_USE_INITIAL_FLOW`.
    ///
    /// **What it is for: finding a point again near where a prediction puts it.**
    /// The search reaches `searchRadius * (2^L - 1)` pixels from its center, and
    /// without a guess that center is the point's previous position. A caller
    /// that knows roughly where the point went -- a VIO frontend from its IMU and
    /// its motion estimate -- can search a small radius around the prediction
    /// instead of a large one around the old position, and the search is then
    /// exhaustive where the prediction says the answer is, which the LK tracker's
    /// descent from the same seed is not.
    ///
    /// @note **`nextPts` becomes an INPUT as well as an output** when this is set,
    /// read in FULL-RESOLUTION frame coordinates, exactly as `prevPts` is.
    /// @note The window in the PREVIOUS frame is still anchored at `prevPts`; only
    /// where the search starts in the NEXT frame moves. The guess's displacement
    /// `nextPts - prevPts` is rounded to whole pixels of the COARSEST level searched
    /// (to the nearest, halves away from zero), and coarse to fine proceeds from
    /// there as it does from zero. With one level the integer search is therefore
    /// centered on the guess rounded to the nearest pixel.
    /// @note A guess whose displacement is not finite, or is more than 2^24 pixels
    /// on an axis, loses the point (`status` 0) rather than being converted: the
    /// conversion would be undefined. Its `nextPts` entry is left as the guess.
    /// @note **A point whose answer leaves the frame is lost**, by the LK tracker's
    /// loss rule 3: the window centered on the returned position must have its origin,
    /// `floor(next - (win - 1) / 2)`, inside `[-winWidth, width) x [-winHeight, height)`
    /// of level 0. Without a guess the search stays within `searchRadius * (2^L - 1)`
    /// pixels of the point; a guess removes that bound, and a search entirely in the
    /// replicated border would otherwise report a match and a cost a caller's gate
    /// could accept. Such a point keeps the guess in `nextPts`.
    /// @note Off, the default, `nextPts` and `status` do not depend on any of this:
    /// `test_blockmatch` pins their digest over a fixed set of scenes and parameters.
    bool useInitialFlow = false;
};

/// @brief One pyramid level for block matching: both frames, and **no derivative**.
/// **API TIER 3.**
/// @note Deliberately not `LKLevel`. Block matching never forms a gradient, and a level
/// type that carried four unused planes would misstate the footprint this
/// operation is partly being measured on.
template <typename WordType>
struct BlockMatchLevel {
    BinMatConstView<WordType> prev;
    BinMatConstView<WordType> next;

    size_t width() const { return prev.width; }
    size_t height() const { return prev.height; }
};

/// @brief Names two frames' level into a BlockMatchLevel. **API TIER 3.**
template <typename WordType>
inline BlockMatchLevel<WordType> blockMatchLevel(const BinMat<WordType>& prev,
                                                 const BinMat<WordType>& next) {
    BlockMatchLevel<WordType> lv;
    lv.prev = prev.constView();
    lv.next = next.constView();
    return lv;
}

namespace impl {

/// @brief Hamming distance between the previous window and the next frame
/// displaced by `(tapX, tapY)`. **INTERNAL.**
/// @return `sum over the window of popcount(prev ^ nextDisplaced)`.
/// @note One XOR and one popcount per word -- the cheapest per-word body in the
/// library, and the entire reason block matching exists as a candidate.
template <typename WordType>
inline long long hammingAt(const BlockMatchLevel<WordType>& lv, const RegionWords<WordType>& r,
                           long long tapX, long long tapY) {
    long long cost = 0;
    for (size_t y = r.y0; y < r.y1; ++y) {
        const WordType* ip = lv.prev.row(y);
        const ReplicatedShiftedRow<WordType> row =
            displacedRow<WordType>(lv.next, static_cast<long long>(y) + tapY, tapX);
        visitRowWords<WordType>(r, [&](size_t i, WordType mask) {
            const WordType diff = static_cast<WordType>((ip[i] ^ row.word(i)) & mask);
            cost += static_cast<long long>(popcountWord<WordType>(diff));
        });
    }
    return cost;
}

/// @brief The vertex of the parabola through `(-1, cm)`, `(0, c0)`, `(+1, cp)`.
/// @return An offset in `(-0.5, 0.5)`, or 0 when the three points are not convex.
/// @note The standard sub-pixel fit, and the guard is not decoration: on a binary
/// cost surface `cm == c0 == cp` happens on any flat plateau, and the
/// denominator is then exactly zero. A non-convex triple means the integer
/// minimum is not a minimum along this axis, and 0 is the honest answer.
/// @note BINCV_HOST_DEVICE. Three integers in, one double out, no memory and no
/// traversal. The CUDA arms of this operation and of ops/stereo.hpp call it
/// rather than restating it: the non-convex guard and the +/-0.5 clamp ARE
/// the sub-pixel contract, and both backends' results are compared bit for
/// bit as floats, so a second copy has nothing to absorb a difference.
BINCV_HOST_DEVICE inline double parabolicOffset(long long cm, long long c0, long long cp) {
    const double denom = static_cast<double>(cm - 2 * c0 + cp);
    if (!(denom > 0.0)) return 0.0;
    const double offset = 0.5 * static_cast<double>(cm - cp) / denom;
    if (offset > 0.5) return 0.5;
    if (offset < -0.5) return -0.5;
    return offset;
}

/// @brief `v` rounded to the nearest integer, halves away from zero. **INTERNAL.**
/// @note The caller range-checks `v` first; the conversion is otherwise undefined.
/// `floor(v + 0.5f)` is not this: the add rounds, so 0.49999997f gives 1 and
/// 8388609.0f gives 8388610.
inline long long roundHalfAwayToLL(float v) { return std::llround(v); }

} // namespace impl

/// @brief Pyramidal keypoint tracking by integer Hamming block matching.
/// **API TIER 3.**
/// @param levels `levelCount` levels, **LEVEL 0 FIRST**, one bit per pixel.
/// @param prevPts `pointCount` keypoints in LEVEL-0 coordinates. Read only.
/// @param nextPts Tracked positions in LEVEL-0 coordinates. Out: written for every
/// point, with `prevPts` where a point is lost. Under `useInitialFlow` also In: the
/// guess each search is centered on, and a lost point's entry keeps its guess.
/// @param status Out: 1 if tracked, 0 if lost, which includes a point with a coordinate
/// that is a NaN, an infinity or past 2^24. Every entry is written.
/// @param err Out, optional (nullptr skips it): each point's best window cost at
/// level 0, as the fraction of the window's pixels that differ -- the Hamming
/// distance at the integer minimum over the number of pixels in the window, after
/// clipping at the frame edge: 0 for an identical window, 1 for its complement. The
/// same units and denominator as the LK tracker's `err` (on binary pixels the mean
/// absolute difference), but taken at the INTEGER minimum, not at the returned
/// sub-pixel position. A lost point's entry is 0. Every entry is written.
/// @param pointCount Number of keypoints.
/// @param params Window, search radius, sub-pixel refinement, and whether
/// `nextPts` carries a guess in (`useInitialFlow`).
///
/// @note Coarse to fine over the same pyramid the LK tracker uses: the displacement found
/// at a level is DOUBLED into the next one and refined there, so a radius of
/// `R` over `L` levels reaches `R * (2^L - 1)` pixels.
/// @note **The previous window sits on the integer grid**, exactly as in the LK
/// tracker, and for the same reason -- so that the two see the same aperture
/// and the comparison is of the search.
/// @note **No allocation, no scratch, no throw.**
template <typename WordType>
inline void calcOpticalFlowBlockMatch(const BlockMatchLevel<WordType>* levels, size_t levelCount,
                                      const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                      float* err, size_t pointCount,
                                      const BlockMatchParams& params = BlockMatchParams()) {
    if (pointCount == 0) return;
    BINCV_ASSERT(prevPts != nullptr && nextPts != nullptr && status != nullptr,
                 "blockMatch: prevPts, nextPts and status must be non-null");
    BINCV_ASSERT(impl::byteRangesDisjoint(prevPts, pointCount * sizeof(Point2f), nextPts,
                                          pointCount * sizeof(Point2f)),
                 "blockMatch: nextPts must not overlap prevPts");
    BINCV_ASSERT(params.winWidth > 2 && params.winHeight > 2,
                 "blockMatch: the window must be more than 2 pixels on a side");
    BINCV_ASSERT(params.searchRadius >= 1, "blockMatch: searchRadius must be at least 1");

    // Under `useInitialFlow` the caller's guess is read below and stays the answer
    // for a point that is lost; otherwise the point itself is the only estimate.
    for (size_t i = 0; i < pointCount; ++i) {
        status[i] = 1;
        if (err != nullptr) err[i] = 0.0f;
        if (!params.useInitialFlow) nextPts[i] = prevPts[i];
    }
    if (levelCount == 0) {
        for (size_t i = 0; i < pointCount; ++i) status[i] = 0;
        return;
    }
    BINCV_ASSERT(levels != nullptr, "blockMatch: levels must be non-null");

    const int winW = params.winWidth;
    const int winH = params.winHeight;
    const float halfWinX = static_cast<float>(winW - 1) * 0.5f;
    const float halfWinY = static_cast<float>(winH - 1) * 0.5f;
    const long long radius = static_cast<long long>(params.searchRadius);

    // The same pyramid cap the LK tracker applies, through the same rule -- a
    // level at or below the window size gives every point nearly the same
    // window and therefore nearly the same answer.
    size_t usableLevels = 1;
    while (usableLevels < levelCount &&
           levels[usableLevels].width() > static_cast<size_t>(winW) &&
           levels[usableLevels].height() > static_cast<size_t>(winH)) {
        ++usableLevels;
    }

    for (size_t p = 0; p < pointCount; ++p) {
        // The displacement estimate, in the CURRENT level's pixels. Integer until
        // the sub-pixel fit at level 0, which is why it can be carried exactly.
        long long estX = 0;
        long long estY = 0;
        double subX = 0.0;
        double subY = 0.0;
        long long bestCost0 = 0;
        long long windowPixels0 = 0;
        bool lost = false;

        // The guess, as whole pixels of the coarsest level: the search's first center.
        if (params.useInitialFlow) {
            const float gx = nextPts[p].x - prevPts[p].x;
            const float gy = nextPts[p].y - prevPts[p].y;
            if (!impl::pointUsable(Point2f{gx, gy})) {
                status[p] = 0;
                continue;
            }
            const float coarse = 1.0f / static_cast<float>(1u << (usableLevels - 1));
            estX = impl::roundHalfAwayToLL(gx * coarse);
            estY = impl::roundHalfAwayToLL(gy * coarse);
        }

        // A refused point searches no level and leaves with the lost ones: given an exit of
        // its own, GCC 14 stops inlining hammingAt into the search, 1.4x the cycles on a
        // Cortex-M7.
        size_t li = usableLevels;
        if (!impl::pointUsable(prevPts[p])) {
            lost = true;
            li = 0;
        }
        while (li-- > 0) {
            const BlockMatchLevel<WordType>& lv = levels[li];
            BINCV_ASSERT(lv.prev.width == lv.next.width && lv.prev.height == lv.next.height,
                         "blockMatch: a level's two planes must share its dimensions");
            const float scale = 1.0f / static_cast<float>(1u << li);

            // Doubling happens on the way IN to each finer level, so that the
            // estimate is always in the level being searched.
            if (li + 1 != usableLevels) {
                estX *= 2;
                estY *= 2;
            }

            const float prevX = prevPts[p].x * scale - halfWinX;
            const float prevY = prevPts[p].y * scale - halfWinY;
            const long long anchorX = impl::floorToLL(prevX);
            const long long anchorY = impl::floorToLL(prevY);
            const Rect window(static_cast<int>(anchorX), static_cast<int>(anchorY), winW, winH);
            const impl::RegionWords<WordType> region =
                impl::clipRegion<WordType>(lv.width(), lv.height(), window);
            if (region.isEmpty) {
                lost = true;
                break;
            }

            // THE SEARCH. A running minimum, not a cost surface -- see CONTRACTS.
            // Ties keep the FIRST candidate in scan order, and the scan is centered,
            // so a flat plateau resolves to its top-left rather than drifting with
            // the previous estimate.
            long long bestCost = -1;
            long long bestDx = 0;
            long long bestDy = 0;
            for (long long dy = -radius; dy <= radius; ++dy) {
                for (long long dx = -radius; dx <= radius; ++dx) {
                    const long long cost =
                        impl::hammingAt<WordType>(lv, region, estX + dx, estY + dy);
                    if (bestCost < 0 || cost < bestCost) {
                        bestCost = cost;
                        bestDx = dx;
                        bestDy = dy;
                    }
                }
            }
            estX += bestDx;
            estY += bestDy;
            if (li == 0) {
                bestCost0 = bestCost;
                windowPixels0 = static_cast<long long>((region.y1 - region.y0) *
                                                       (region.x1 - region.x0));
            }

            // SUB-PIXEL, level 0 only, five extra window scores. The integer floor
            // is 0.408 px and this is the only thing that addresses it.
            if (li == 0 && params.subPixel) {
                const long long c0 = impl::hammingAt<WordType>(lv, region, estX, estY);
                const long long cxm = impl::hammingAt<WordType>(lv, region, estX - 1, estY);
                const long long cxp = impl::hammingAt<WordType>(lv, region, estX + 1, estY);
                const long long cym = impl::hammingAt<WordType>(lv, region, estX, estY - 1);
                const long long cyp = impl::hammingAt<WordType>(lv, region, estX, estY + 1);
                subX = impl::parabolicOffset(cxm, c0, cxp);
                subY = impl::parabolicOffset(cym, c0, cyp);
            }
        }

        if (lost) {
            status[p] = 0;
            continue;
        }
        const float nextX = prevPts[p].x + static_cast<float>(static_cast<double>(estX) + subX);
        const float nextY = prevPts[p].y + static_cast<float>(static_cast<double>(estY) + subY);
        // The LK tracker's loss rule 3 on the returned position, under a guess only:
        // see `useInitialFlow`. Unseeded, the search's reach bounds the answer.
        if (params.useInitialFlow) {
            const long long originX = impl::floorToLL(nextX - halfWinX);
            const long long originY = impl::floorToLL(nextY - halfWinY);
            if (originX < -static_cast<long long>(winW) ||
                originX >= static_cast<long long>(levels[0].width()) ||
                originY < -static_cast<long long>(winH) ||
                originY >= static_cast<long long>(levels[0].height())) {
                status[p] = 0;
                continue;
            }
        }
        nextPts[p].x = nextX;
        nextPts[p].y = nextY;
        if (err != nullptr) {
            err[p] = static_cast<float>(static_cast<double>(bestCost0) /
                                        static_cast<double>(windowPixels0));
        }
    }
}

/// @brief `calcOpticalFlowBlockMatch` without the per-point cost: the convenience
/// form, the same operation with `err` null. **API TIER 3.**
template <typename WordType>
inline void calcOpticalFlowBlockMatch(const BlockMatchLevel<WordType>* levels, size_t levelCount,
                                      const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                      size_t pointCount,
                                      const BlockMatchParams& params = BlockMatchParams()) {
    calcOpticalFlowBlockMatch<WordType>(levels, levelCount, prevPts, nextPts, status, nullptr,
                                        pointCount, params);
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
