#pragma once

/// @file lkPoint.hpp
/// @brief One keypoint through one pyramid level. **INTERNAL.**

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../ops/corner.hpp"       // minEigenValue
#include "../ops/covariance.hpp"   // GradientCovariance
#include "../ops/opticalFlowTypes.hpp"
#include "../ops/reduce.hpp"       // clipRegion
#include "lkArithmetic.hpp"
#include "lkContext.hpp"
#include "lkDiagnostics.hpp"
#include "lkNarrow.hpp"
#include "lkWindow.hpp"
#include "lkWindowSums.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief Place point `p`'s window on the level. **INTERNAL.**
/// @param prevX,prevY Out: the window's origin in the previous frame, at full precision.
/// @param window Out: that origin on the integer grid, unclipped.
/// @param region Out: the part of `window` inside the level.
/// @return false where the point is lost: loss rule 1, or an empty region.
template <typename LevelT, typename WordType>
BINCV_LK_ALWAYS_INLINE bool placeWindow(const LevelT& lv, const LKContext& c, size_t p,
                                        float scale, long long levelWidth,
                                        long long levelHeight, float& prevX, float& prevY,
                                        Rect& window, RegionWords<WordType>& region) {
    prevX = c.prevPts[p].x * scale - c.halfWinX;
    prevY = c.prevPts[p].y * scale - c.halfWinY;
    const long long anchorX = floorToLL(prevX);
    const long long anchorY = floorToLL(prevY);
    if (originOutOfRange(anchorX, anchorY, c, levelWidth, levelHeight)) return false;
    window = Rect(static_cast<int>(anchorX), static_cast<int>(anchorY), c.winW, c.winH);
    region = clipRegion<WordType>(lv.width(), lv.height(), window);
    return !region.isEmpty;
}

/// @brief The `Double` form's state for one point at one level. **INTERNAL.**
/// `trackOnePoint` holds one and each lane of the AVX2 batch another; the functions on it
/// below are the only spelling of the form's arithmetic, which is what makes the batch
/// bit-exact against the scalar path instead of close to it.
struct LkDoubleState {
    float prevX = 0.0f, prevY = 0.0f;   ///< the window's origin in the previous frame
    float nextX = 0.0f, nextY = 0.0f;   ///< the estimate of it in the next
    double a11 = 0.0, a12 = 0.0, a22 = 0.0, det = 0.0;   ///< the 2x2 matrix
    double prevDeltaX = 0.0, prevDeltaY = 0.0;           ///< the last step
};

/// @brief A displacement split for the residual: whole pixels, and the four bilinear
/// weights of the fraction. **INTERNAL.**
struct LkDoubleTaps {
    long long tapX = 0, tapY = 0;
    double w00 = 0.0, w01 = 0.0, w10 = 0.0, w11 = 0.0;
};

/// @brief The displacement from the previous window at `prevX`, `prevY` to `nextX`,
/// `nextY`, split. **INTERNAL.** Every pixel of the window shares it, which is why the
/// weights can leave the per-pixel loop.
/// @note **Measured from `prevX`, not from the window's integer anchor.** The two differ
/// by `frac(prevX)`, which is zero at level 0 for integer keypoints and not at a coarser
/// level. Flooring the anchor moves which pixels the aperture covers (deviation (i)); the
/// residual is still `I(z)` against `J(z + d)` for the full-precision `d`. Measured from
/// the anchor, a stationary point on a real frame ended up to 1.4 px off through four
/// levels: each level converged to `d - frac` and handed twice that error down.
BINCV_LK_ALWAYS_INLINE LkDoubleTaps splitDisplacement(float prevX, float prevY, float nextX,
                                                      float nextY) {
    const double offX = static_cast<double>(nextX) - static_cast<double>(prevX);
    const double offY = static_cast<double>(nextY) - static_cast<double>(prevY);
    LkDoubleTaps t;
    t.tapX = floorToInteger(offX);
    t.tapY = floorToInteger(offY);
    const double fx = offX - exactToDouble(t.tapX);
    const double fy = offY - exactToDouble(t.tapY);
    t.w00 = (1.0 - fx) * (1.0 - fy);
    t.w01 = fx * (1.0 - fy);
    t.w10 = (1.0 - fx) * fy;
    t.w11 = fx * fy;
    return t;
}

/// @brief Loss rule 2, and the state the iteration starts from. **INTERNAL.**
/// @return false for a singular or ill-conditioned window. `det` is a difference of
/// products of exact counts, so it is 0 or at least 1 and needs no epsilon
/// (deviation (iv)).
BINCV_LK_ALWAYS_INLINE bool beginDouble(const GradientCovariance& a, double levelMinEigScale,
                                        const LKContext& c, size_t p, float prevX, float prevY,
                                        LkDoubleState& s) {
    s.a11 = static_cast<double>(a.sumXX);
    s.a22 = static_cast<double>(a.sumYY);
    s.a12 = static_cast<double>(a.sumXY);
    s.det = s.a11 * s.a22 - s.a12 * s.a12;
    const double minEig = static_cast<double>(minEigenValue(a.sumXX, a.sumYY, a.sumXY));
    const double referenceMinEig =
        levelMinEigScale * minEig / static_cast<double>(c.winW * c.winH);
    if (s.det <= 0.0 || referenceMinEig < c.minEigThreshold) return false;
    s.prevX = prevX;
    s.prevY = prevY;
    s.nextX = c.nextPts[p].x - c.halfWinX;
    s.nextY = c.nextPts[p].y - c.halfWinY;
    s.prevDeltaX = 0.0;
    s.prevDeltaY = 0.0;
    return true;
}

/// @brief One iteration's solve: the right-hand side from the ten sums, the step, and
/// the two stopping tests. **INTERNAL.** Writes the new estimate to `nextPts[p]`.
/// @param it The iteration's index; the oscillation test needs a step before this one.
/// @return true when the point has converged.
BINCV_LK_ALWAYS_INLINE bool stepDouble(LkDoubleState& s, const LkDoubleTaps& t,
                                       const TapSums& sumsX, const TapSums& sumsY, int it,
                                       const LKContext& c, size_t p) {
    const double b1 = sumsX.combine(t.w00, t.w01, t.w10, t.w11);
    const double b2 = sumsY.combine(t.w00, t.w01, t.w10, t.w11);
    // The factor of 2 turns the raw [-1, 0, 1] tap into a central difference.
    const double deltaX = kCentralDifferenceScale * (s.a12 * b2 - s.a22 * b1) / s.det;
    const double deltaY = kCentralDifferenceScale * (s.a12 * b1 - s.a11 * b2) / s.det;

    s.nextX += static_cast<float>(deltaX);
    s.nextY += static_cast<float>(deltaY);
    c.nextPts[p].x = s.nextX + c.halfWinX;
    c.nextPts[p].y = s.nextY + c.halfWinY;

    // TERMINATION 1 -- converged.
    if (deltaX * deltaX + deltaY * deltaY <= c.eps2) return true;

    // TERMINATION 2 -- oscillation: this step almost exactly undoes the last one. Back
    // off by half a step and stop. The reference's rule, thresholds included.
    if (it > 0 && std::fabs(deltaX + s.prevDeltaX) < 0.01 &&
        std::fabs(deltaY + s.prevDeltaY) < 0.01) {
        c.nextPts[p].x -= static_cast<float>(deltaX * 0.5);
        c.nextPts[p].y -= static_cast<float>(deltaY * 0.5);
        return true;
    }
    s.prevDeltaX = deltaX;
    s.prevDeltaY = deltaY;
    return false;
}

/// @brief The pass over the position that is RETURNED, at level 0, for a point no loss
/// rule has taken: the range test again, and the residual where it is asked for.
/// **INTERNAL.** The reference makes the same separate pass.
/// @note The weights are recomputed from `nextPts[p]`. The last iteration's would give
/// the residual at the previous iterate: 134% high at `maxIterations = 1`, and off by
/// half a step wherever the oscillation rule fired.
template <typename LevelT, typename WordType>
BINCV_LK_ALWAYS_INLINE void finishPoint(const LevelT& lv, const LKContext& c, size_t p,
                                        const RegionWords<WordType>& region, float prevX,
                                        float prevY, long long levelWidth,
                                        long long levelHeight) {
    const float finalX = c.nextPts[p].x - c.halfWinX;
    const float finalY = c.nextPts[p].y - c.halfWinY;
    // LOSS RULE 3 on the returned estimate: the last step can carry the point out of
    // range after the test inside the loop has passed. Unconditional here; the
    // reference makes it only when `err` was requested (deviation (vii)).
    if (originOutOfRange(floorToLL(finalX), floorToLL(finalY), c, levelWidth, levelHeight)) {
        c.status[p] = 0;
        return;
    }
    if (c.err == nullptr && !(c.maxResidual > 0.0)) return;
    const LkDoubleTaps t = splitDisplacement(prevX, prevY, finalX, finalY);
    const double residual =
        windowMeanAbsDiff(lv, region, t.tapX, t.tapY, t.w00, t.w01, t.w10, t.w11);
    if (c.err != nullptr) c.err[p] = static_cast<float>(residual);
    if (c.maxResidual > 0.0 && residual > c.maxResidual) c.status[p] = 0;
}

/// @brief One point, one level: the whole tracking body for a single keypoint.
/// **INTERNAL.** The AVX2 batch calls it for a window it cannot stage, wider than a word
/// or taller than `kLkBatchMaxRows`.
/// @param minEigLevel The eigenvalue threshold in this level's raw units, for the narrow
/// forms; the `Double` form converts the eigenvalue by `levelMinEigScale` instead.
template <typename LevelT, typename WordType = typename LevelT::Word,
          LKArithmetic Arith = LKArithmetic::Double>
inline void trackOnePoint(const LevelT& lv, size_t li, const LKContext& c, size_t p,
                          bool finest, float scale, long long levelWidth,
                          long long levelHeight, double levelMinEigScale,
                          float minEigLevel = 0.0f) {
    // A status already 0 is a point `lkPrologue` refused, or one lost with a whole level.
    if (c.status[p] == 0 || li > entryLevelFor(c, p)) return;
    BINCV_STAGE_MARK();
    BINCV_STAGE_POINT();
    float prevX, prevY;
    Rect window;
    RegionWords<WordType> region;
    if (!placeWindow(lv, c, p, scale, levelWidth, levelHeight, prevX, prevY, window, region)) {
        if (finest) c.status[p] = 0;
        return;
    }
    BINCV_STAGE_LAP(setup);

    // STAGE the window's words that no iteration changes, once: point-levels average
    // 4.29 iterations, and `region` is fixed for all of them. The buffers are stack
    // locals, because a kernel may not allocate. The budget is checked where they are
    // declared, so it fires only for the (depth, word type) a caller instantiates.
    static_assert(stagingStackBytesImpl<LevelT::Bits, WordType>() <=
                      BINCV_STAGING_BUDGET_BYTES,
                  "binCV: the tracker's staging buffers exceed BINCV_STAGING_BUDGET_BYTES "
                  "for this (bit depth, word type). They are STACK buffers, so on a small "
                  "target this is a stack overflow -- which is silent corruption, not a "
                  "crash. Either raise BINCV_STAGING_BUDGET_BYTES if your stack really is "
                  "that big, or use a shallower bit depth. bincv::stagingStackBytes<N, W>() "
                  "is the exact figure.");
    StagedWindow<LevelT::Bits, WordType> stagedWindow;
    TapCache<LevelT::Bits, WordType> tapCache;   // invalid until first use
    // A level whose every window stages compiles no unstaged path (LkLevelAlwaysStages).
    constexpr bool kAlwaysStaged = LkLevelAlwaysStages<LevelT>::value;
    const bool stagedHere = stageWindow(lv, region, stagedWindow);
    BINCV_ASSERT(stagedHere || !kAlwaysStaged,
                 "opticalFlow: a level whose windows always stage was given one that did not");
    const bool staged = stagedHere || kAlwaysStaged;
    BINCV_STAGE_LAP(staging);

    const GradientCovariance a =
        staged ? stagedCovariance<LevelT::Bits, WordType>(stagedWindow, region.y1 - region.y0)
               : levelCovariance(lv, window);
    LkWindowSums<LevelT, WordType> sums{lv, region, staged ? &stagedWindow : nullptr,
                                        staged ? &tapCache : nullptr,
                                        lkWindowCountSelected()};
    if constexpr (Arith == LKArithmetic::Double) {
        LkDoubleState s;
        if (!beginDouble(a, levelMinEigScale, c, p, prevX, prevY, s)) {
            if (finest) c.status[p] = 0;
            return;
        }
        BINCV_STAGE_LAP(covariance);
        for (int it = 0; it < c.maxIterations; ++it) {
            countIteration(li, p);
            // LOSS RULE 3 -- the estimate walked out of range.
            if (originOutOfRange(floorToLL(s.nextX), floorToLL(s.nextY), c, levelWidth,
                                 levelHeight)) {
                if (finest) c.status[p] = 0;
                break;
            }
            const LkDoubleTaps t = splitDisplacement(s.prevX, s.prevY, s.nextX, s.nextY);
            TapSums sumsX;
            TapSums sumsY;
            sums.get(t.tapX, t.tapY, sumsX, sumsY);
            if (stepDouble(s, t, sumsX, sumsY, it, c, p)) break;
        }
    } else {
        (void)levelMinEigScale;
        // LOSS RULE 2 -- a degenerate or ill-conditioned window.
        const long long det = a.sumXX * a.sumYY - a.sumXY * a.sumXY;
        if (!narrowGateAccepts(a, det, minEigLevel)) {
            if (finest) c.status[p] = 0;
            return;
        }
        BINCV_STAGE_LAP(covariance);
        trackIterationsNarrow<Arith>(a, det, c, li, p, finest, prevX, prevY, levelWidth,
                                     levelHeight, sums);
    }

    BINCV_STAGE_LAP(residual);
    if (finest && c.status[p] != 0)
        finishPoint(lv, c, p, region, prevX, prevY, levelWidth, levelHeight);
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
