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

/// @brief One point, one level — the whole tracking body for a single keypoint.
/// **INTERNAL.**
///
/// **Named once so that the batched path has something to fall back TO**: a window
/// the batch cannot stage — wider than a word, or taller than
/// `kLkBatchMaxRows` — must still be tracked, and tracked identically. Naming the
/// body once is what keeps "identically" a property of the code rather than of two
/// copies staying in step.
template <typename LevelT, typename WordType = typename LevelT::Word,
          LKArithmetic Arith = LKArithmetic::Double>
inline void trackOnePoint(const LevelT& lv, size_t li, const LKContext& c, size_t p,
                          bool finest, float scale, long long levelWidth,
                          long long levelHeight, double kLevelMinEigScale,
                          float minEigLevel = 0.0f) {
    // A status already 0 is a point `lkPrologue` refused, or one lost with a whole level.
    if (c.status[p] == 0 || li > entryLevelFor(c, p)) return;
    BINCV_STAGE_MARK();
    BINCV_STAGE_POINT();
    const float prevX = c.prevPts[p].x * scale - c.halfWinX;
    const float prevY = c.prevPts[p].y * scale - c.halfWinY;
    const long long anchorX = floorToLL(prevX);
    const long long anchorY = floorToLL(prevY);

    // LOSS RULE 1 -- the window's origin is out of range. The reference's
    // own bounds, which allow a window almost entirely outside; what is
    // outside is then clipped away rather than padded (deviation (ii)).
    if (anchorX < -static_cast<long long>(c.winW) || anchorX >= levelWidth ||
        anchorY < -static_cast<long long>(c.winH) || anchorY >= levelHeight) {
        if (finest) c.status[p] = 0;
        return;
    }

    const Rect window(static_cast<int>(anchorX), static_cast<int>(anchorY), c.winW, c.winH);
    const RegionWords<WordType> region =
        clipRegion<WordType>(lv.width(), lv.height(), window);
    if (region.isEmpty) {
        if (finest) c.status[p] = 0;
        return;
    }

    // STAGE: extract the window's ITERATION-INVARIANT words ONCE. Measured:
    // a mean of 4.29 iterations per point per level, every one of which was
    // re-reading the same eight previous-frame words per row. `region` is fixed
    // for the whole iteration, so one staging serves all of them.
    //
    // The buffer is a STACK local -- 2 048 B at the shipped N = 2 -- because a
    // kernel may not allocate and this operation has no caller scratch.
    // `stageWindow` declines rather than overrunning it.
    BINCV_STAGE_LAP(setup);
    // THE BUDGET IS CHECKED WHERE THE BUFFERS ARE DECLARED, so it fires
    // only for the `(N, WordType)` a caller actually instantiates -- a Cortex-M build
    // tracking the shipped 1-bit ladder never trips it, and one at N = 8 gets a build
    // error naming the number instead of a stack overflow in the field.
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

    // BIT-PARALLEL: the 2x2 matrix, from the STAGED window when there is one,
    // because `levelCovariance` reads exactly the planes `stageWindow` has just
    // finished reading and nothing else.
    const GradientCovariance a =
        staged ? stagedCovariance<LevelT::Bits, WordType>(stagedWindow, region.y1 - region.y0)
               : levelCovariance(lv, window);
    // The last counted sums and the integer displacement they were counted at, for
    // the reuse inside the loop. Sums only: nothing after the loop reads them. The
    // reuse belongs to the window-count arm -- it is where the counting is expensive
    // enough to matter, and it is the only arm it has been measured on -- so it
    // runs when that arm is selected and leaves every other path as it was.
    LkWindowSums<LevelT, WordType> sums{lv, region, staged ? &stagedWindow : nullptr,
                                        staged ? &tapCache : nullptr,
                                        lkWindowCountSelected()};
    bool inRange = true;
    if constexpr (Arith == LKArithmetic::Double) {
        const double a11 = static_cast<double>(a.sumXX);
        const double a22 = static_cast<double>(a.sumYY);
        const double a12 = static_cast<double>(a.sumXY);
        const double det = a11 * a22 - a12 * a12;

        // LOSS RULE 2 -- a degenerate window. `det` is a difference of
        // products of exact popcounts, so it is 0 or at least 1 and the test
        // needs no epsilon (deviation (iv)).
        const double minEig = static_cast<double>(minEigenValue(a.sumXX, a.sumYY,
                                                                      a.sumXY));
        const double referenceMinEig = kLevelMinEigScale * minEig /
                                       static_cast<double>(c.winW * c.winH);
        if (det <= 0.0 || referenceMinEig < static_cast<double>(c.minEigThreshold)) {
            if (finest) c.status[p] = 0;
            return;
        }

        BINCV_STAGE_LAP(covariance);
        float nextX = c.nextPts[p].x - c.halfWinX;
        float nextY = c.nextPts[p].y - c.halfWinY;
        double prevDeltaX = 0.0;
        double prevDeltaY = 0.0;

        // The tap offset and the four weights live INSIDE the loop, and
        // deliberately do not survive it. Declared out here, they would let the
        // error term below reuse them, which makes `err` the residual at the
        // previous ITERATE rather than at the position actually returned --
        // 134% high at c.maxIterations = 1, and wrong by a whole half-step
        // whenever the oscillation rule fired. The reference pipeline's LK
        // invoker recomputes them in a separate pass after the loop; so does
        // this, below.
        for (int it = 0; it < c.maxIterations; ++it) {
            countIteration(li, p);
            const long long originX = floorToLL(nextX);
            const long long originY = floorToLL(nextY);

            // LOSS RULE 3 -- the estimate walked out of range mid-iteration.
            if (originX < -static_cast<long long>(c.winW) || originX >= levelWidth ||
                originY < -static_cast<long long>(c.winH) || originY >= levelHeight) {
                if (finest) c.status[p] = 0;
                inRange = false;
                break;
            }

            // FLOAT, once per iteration: split the displacement of the whole
            // window into an integer tap offset and a fraction. Every pixel of
            // the window shares both, which is exactly why the four weights
            // can leave the per-pixel loop.
            // THE DISPLACEMENT IS MEASURED FROM `prevX`, NOT FROM THE
            // INTEGER ANCHOR. `nextX - anchorX` looks equivalent and is not:
            // it differs by `frac(prevX)`, which is zero at level 0 for
            // integer keypoints and is NOT zero at any coarser level, where
            // `prevPt / 2^level` is fractional. Anchoring the window on the
            // grid moves which pixels the aperture covers (deviation (i));
            // it must not move what the residual is a residual OF, which is
            // `I(z)` against `J(z + d)` for `d` the full-precision flow.
            // Measured on the repo's real frame with prev == next: the wrong
            // spelling put a stationary point up to 1.4 px off through four
            // levels, because each level converged to `d - frac` and handed
            // twice that error to the next one down.
            const double offX = static_cast<double>(nextX) - static_cast<double>(prevX);
            const double offY = static_cast<double>(nextY) - static_cast<double>(prevY);
            const long long tapX = floorToInteger(offX);
            const long long tapY = floorToInteger(offY);
            const double fx = offX - exactToDouble(tapX);
            const double fy = offY - exactToDouble(tapY);
            const double w00 = (1.0 - fx) * (1.0 - fy);
            const double w01 = fx * (1.0 - fy);
            const double w10 = (1.0 - fx) * fy;
            const double w11 = fx * fy;

            // BIT-PARALLEL: ten exact integers, twenty popcounts per word --
            // reading the previous frame's eight words from `staged` when this
            // window could be staged. Bit-exact either way; the staged
            // path differs only in where the words come from.
            TapSums sumsX;
            TapSums sumsY;
            sums.get(tapX, tapY, sumsX, sumsY);

            const double b1 = sumsX.combine(w00, w01, w10, w11);
            const double b2 = sumsY.combine(w00, w01, w10, w11);

            // FLOAT, once per iteration: the 2x2 solve. The factor of 2 turns
            // the raw [-1, 0, 1] tap into a central difference; see UNITS.
            const double deltaX = kCentralDifferenceScale * (a12 * b2 - a22 * b1) / det;
            const double deltaY = kCentralDifferenceScale * (a12 * b1 - a11 * b2) / det;

            nextX += static_cast<float>(deltaX);
            nextY += static_cast<float>(deltaY);
            c.nextPts[p].x = nextX + c.halfWinX;
            c.nextPts[p].y = nextY + c.halfWinY;

            // TERMINATION 1 -- converged.
            if (deltaX * deltaX + deltaY * deltaY <= c.eps2) break;

            // TERMINATION 2 -- oscillation: this step almost exactly undoes
            // the last one. Back off by half a step and stop. The reference's
            // rule, thresholds included.
            if (it > 0 && std::fabs(deltaX + prevDeltaX) < 0.01 &&
                std::fabs(deltaY + prevDeltaY) < 0.01) {
                c.nextPts[p].x -= static_cast<float>(deltaX * 0.5);
                c.nextPts[p].y -= static_cast<float>(deltaY * 0.5);
                nextX = c.nextPts[p].x - c.halfWinX;
                nextY = c.nextPts[p].y - c.halfWinY;
                break;
            }
            prevDeltaX = deltaX;
            prevDeltaY = deltaY;
        }
    } else {
        (void)kLevelMinEigScale;
        // LOSS RULE 2 -- a degenerate or ill-conditioned window.
        const long long det = a.sumXX * a.sumYY - a.sumXY * a.sumXY;
        if (!narrowGateAccepts(a, det, minEigLevel)) {
            if (finest) c.status[p] = 0;
            return;
        }
        BINCV_STAGE_LAP(covariance);
        trackIterationsNarrow<Arith>(a, det, c, li, p, finest, prevX, prevY, levelWidth,
                                     levelHeight, sums, inRange);
    }

    BINCV_STAGE_LAP(residual);
    // THE FINAL PASS, AND IT IS THE REFERENCE'S OWN SEPARATE PASS. Two
    // things happen here and both are ABOUT THE POSITION THAT IS
    // RETURNED, not about the last iterate: the range test is re-applied
    // to it, and -- only if it survives -- the error term is measured
    // there, from taps and weights recomputed from `c.nextPts[p]`.
    if (finest && c.status[p] != 0 && inRange) {
        const float finalX = c.nextPts[p].x - c.halfWinX;
        const float finalY = c.nextPts[p].y - c.halfWinY;
        const long long finalOriginX = floorToLL(finalX);
        const long long finalOriginY = floorToLL(finalY);
        if (finalOriginX < -static_cast<long long>(c.winW) || finalOriginX >= levelWidth ||
            finalOriginY < -static_cast<long long>(c.winH) || finalOriginY >= levelHeight) {
            // LOSS RULE 3, applied to the RETURNED estimate. The last
            // iteration's step can carry the point out of range after the
            // in-loop test has already passed, and `status` describes the
            // position the caller gets. The reference makes this same test
            // in this same place -- but only when `err` was requested,
            // which makes its `status` depend on whether the caller wanted
            // an error value. That quirk is not reproduced (deviation
            // (vii)); the test is unconditional here.
            c.status[p] = 0;
        } else if (c.err != nullptr || c.maxResidual > 0.0) {
            const double offX = static_cast<double>(finalX) - static_cast<double>(prevX);
            const double offY = static_cast<double>(finalY) - static_cast<double>(prevY);
            const long long tapX = floorToInteger(offX);
            const long long tapY = floorToInteger(offY);
            const double fx = offX - exactToDouble(tapX);
            const double fy = offY - exactToDouble(tapY);
            const double residual = windowMeanAbsDiff(lv, region, tapX, tapY,
                (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            if (c.err != nullptr) c.err[p] = static_cast<float>(residual);
            // The residual is already here; the reject is one comparison and
            // needs no storage, which is why it is applied at the point of computation
            // rather than in a pass over `err` the caller may not have asked for.
            if (c.maxResidual > 0.0 && residual > c.maxResidual) c.status[p] = 0;
        }
    }
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
