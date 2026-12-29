#pragma once

/// @file opticalFlow.hpp
/// @brief Pyramidal Lucas-Kanade keypoint tracking over bit-packed frames.
/// **API TIER 2** -- `cv::calcOpticalFlowPyrLK`'s role and call shape with
/// deliberately different numerics. NOT bit-exact against OpenCV, and no
/// such promise is available even in principle (see THE BOUNDARY below).
///
/// This is the library's **known hard problem**, and it takes route **(b)** of
/// the two that are open to it. Lucas-Kanade warps its window to
/// subpixel positions and bilinearly interpolates; that is continuous and does not
/// bit-parallelize. Route (a) -- census/Hamming block matching at integer pixels,
/// fully bit-parallel -- is a different algorithm and is ops/blockMatch.hpp, not
/// this file. Route (b) keeps LK's numerics where LK's accuracy comes from and puts
/// everything else on population counts.
///
/// ===========================================================================
/// THE BOUNDARY. WHICH SIDE OF THE BIT-PARALLEL / FLOATING-POINT LINE EACH PIECE
/// FALLS ON -- THIS IS THE ARCHITECTURAL CLAIM THE FILE EXISTS TO TEST
/// ===========================================================================
///
/// **BIT-PARALLEL, EXACT INTEGERS, NO PER-PIXEL FLOAT AT ALL:**
///
/// 1. **Window extraction.** The 31x31 window is a `Rect` clipped against the
/// level through `impl::clipRegion` and walked by `impl::visitRowWords` --
/// the same two helpers every reduction in ops/reduce.hpp uses. No patch is
/// ever copied out. The reference pipeline (the visual-inertial odometry system,
/// not in this repository, that binCV was built to serve stage by stage; see
/// docs/ARCHITECTURE.md) copies the warped patch and its derivative into
/// per-invoker buffers (`winSize.area * 3` shorts = 5766 B at 31x31); this file
/// copies nothing and needs no scratch buffer.
/// 2. **The 2x2 normal-equations matrix `A`.** One call to ops/covariance.hpp's
/// `gradientCovariance` -- four masked popcounts in one traversal, no scratch.
/// Its three entries are EXACT INTEGERS, which is
/// what lets the singularity test below be exact rather than epsilon-guarded.
/// 3. **THE RESIDUAL `b = sum(diff * grad)`, WHICH IS ALSO POPCOUNTS.** This is
/// the one place this file goes further than route (b) promised, and
/// the reason is an identity rather than an optimization. Bilinear
/// interpolation is LINEAR in the four taps, and the taps of a BINARY next
/// frame are bits:
///
/// diff(z) = w00*T00(z) + w01*T01(z) + w10*T10(z) + w11*T11(z) - I(z)
///
/// with `w..` the four bilinear weights -- CONSTANT over the whole window,
/// because every pixel of the window is displaced by the same vector -- and
/// `T00..T11` the next frame's four tap planes, each one bit per pixel. The
/// gradient is ternary, so `sum(M * Ix)` over any bit-plane `M` is a SIGNED
/// MASKED POPCOUNT, `popcount(magX & M) - 2*popcount(magX & M & signX)`.
/// Therefore
///
/// b1 = w00*S(T00) + w01*S(T01) + w10*S(T10) + w11*S(T11) - S(I)
///
/// with `S(M) = sum over the window of M * Ix`, five exact integers. The
/// bilinear interpolation is *performed*, at full precision, by five integer
/// counts and four floating-point multiplies **per window per iteration** --
/// not per pixel. Nothing is approximated and nothing is rounded before the
/// four weights are applied; the reference, by contrast, rounds each
/// interpolated sample to 14-bit fixed point (`CV_DESCALE`) at every pixel.
/// 4. **The tracking error `err`.** Same identity: `|diff|` collapses because
/// `I` is a bit, so `|Jinterp - I| = I + (1 - 2I)*Jinterp`, and the window sum
/// is again five popcounts per tap plane. Bit-parallel, exact.
/// 5. **The four tap planes themselves.** `T01` is `T00` shifted one pixel and
/// `T1x` is one row down, so all four are word-aligned reads of the SAME two
/// next-frame rows with a cross-word bit shift -- `impl::ReplicatedShiftedRow`
/// below. No gather, no per-pixel address arithmetic.
///
/// **FLOATING POINT, ONCE PER WINDOW PER ITERATION -- NEVER PER PIXEL:**
///
/// 6. The subpixel position itself, and the split of the flow into an integer
/// tap offset and a fraction `(a, b)` in `[0, 1)`.
/// 7. The four bilinear weights `w00 = (1-a)(1-b)`... `w11 = ab`.
/// 8. The 2x2 solve `delta = -A^-1 b`, its determinant, and the minimum
/// eigenvalue used to reject a degenerate window.
/// 9. The iteration: `nextPt += delta`, the epsilon test, the oscillation test.
///
/// So the per-pixel cost of this tracker is **integers and popcounts only**, and
/// the floating point is O(iterations), not O(iterations * window area). That is a
/// STRONGER result than route (b) was specified with -- that specification named
/// only the window and the covariance -- and it is stated here rather than buried
/// because the boundary IS the claim. What could not be moved across the line is
/// items 6-9: the position, the weights and the solve are irreducibly continuous.
///
/// ===========================================================================
/// WHAT IS DELIBERATELY DIFFERENT FROM THE REFERENCE, AND WHY
/// ===========================================================================
/// Ported from the reference pipeline's tracker and the vendored OpenCV LK
/// invoker it calls, with that pipeline's parameters (win 31x31, maxLevel 3, maxCount 20,
/// eps 0.03, minEig 0.001, BINARIZED derivative, 2x2-box pyrDown) -- all of which
/// are this file's defaults, verbatim.
///
/// **(i) THE PREVIOUS WINDOW SITS ON THE INTEGER GRID.** The reference warps BOTH
/// windows: it bilinearly interpolates the previous frame and its derivative at
/// the fractional `prevPt`, then interpolates the next frame at `nextPt`. A
/// bit-plane derivative cannot be interpolated -- the popcount identity the
/// covariance rests on is exact only for values in {-1, 0, +1} -- so the previous
/// window is anchored at `floor(prevPt - halfWin)` and the ENTIRE subpixel
/// displacement is carried on the next-frame side. The estimated flow is
/// unaffected: the residual still compares `I(z)` with `J(z + d)` for `d` the
/// full-precision float flow, so `d` is what is being solved for either way. What
/// moves is only WHICH pixels the aperture covers -- by at most half a pixel.
/// **This is the concrete thing route (b) trades away**, and it is the reason
/// this operation is Tier 2 rather than Tier 1.
///
/// **WHEN IT IS ACTIVE, AND WHAT IT MEASURES AT.** `floor(prevPt * scale -
/// halfWin)` truncates nothing when `prevPt` is integral and `scale` is 1: an odd
/// window makes `halfWin` integral too, so a freshly detected keypoint -- `Corner`
/// carries `int x, y` -- has its level-0 aperture exactly where the reference would
/// put it. It IS active at every coarse level, where `scale` makes the product
/// fractional, and from the second frame of any track, because a caller feeds the
/// float `nextPts` back in as the next `prevPts` (examples/vio_frontend.cpp does).
/// So the half-pixel bound is real in a tracking loop and absent on a first step.
/// Measured on a first step at integer keypoints -- the one case a synthetic
/// single-warp harness can pose -- its cost on sub-pixel accuracy is not
/// detectable: a single-level arm, which has no coarse level for it to act on,
/// is no better than the four-level ladder (0.2487 vs 0.2393 px rms), and
/// `cv::calcOpticalFlowPyrLK` given the SAME BITS lands in the same place
/// (0.1423 px median against this tracker's 0.1358). What separates either of
/// them from the 0.06 px they reach on grayscale is the binarization, not the
/// anchoring. The multi-frame case is not measured and this note does not claim
/// it is.
///
/// **(ii) THE WINDOW IS CLIPPED, NOT PADDED.** `buildOpticalFlowPyramid` allocates
/// every pyramid level with a `winSize`-wide border on all four sides and fills it
/// with BORDER_REFLECT_101 -- at 640x480 and a 31x31 window that is a 702x542
/// buffer for a 640x480 level, **1.24x the level's own footprint, at every
/// level**. binCV declines it: the window is intersected with the level exactly as
/// ops/covariance.hpp and ops/reduce.hpp intersect every other region, so `A` and `b` are
/// accumulated over the same clipped pixel set and the solve stays consistent.
/// A window wholly outside gives `A = {0,0,0}`, a zero determinant, and a lost
/// point -- a value, not an error.
///
/// **(iii) NEXT-FRAME TAPS OUTSIDE THE LEVEL REPLICATE.** A tap can fall outside
/// even when the window pixel is inside, because the flow displaces it. Those bits
/// read as the nearest edge pixel (BORDER_REPLICATE). Reflect-101 -- the
/// reference's choice -- is a per-pixel index mapping and is not word-parallel;
/// replicate is two mask-selects per word. Replicate also cannot manufacture a
/// gradient outside the frame, which is the property reflect-101 was chosen for
/// on the derivative.
///
/// **(iv) THE SINGULARITY TEST IS EXACT.** The reference guards `D < FLT_EPSILON`
/// because its `D` is a float product of float box-filtered float Sobel outputs.
/// Here `det = xx*yy - xy*xy` is a difference of products of exact popcounts: it
/// is 0 or at least 1, and nothing lies between. The test is `det <= 0`, with no
/// epsilon, for the same reason ops/corner.hpp's `> threshold` needs none.
///
/// **(v) THE BIT DEPTH PER LEVEL IS THE CALLER'S.** Every level of the `LKLevel`
/// overload is binary: the popcount covariance is exact for a TERNARY derivative,
/// which is what a ONE-bit level produces (ops/covariance.hpp promise 1). An N-bit
/// level takes ops/covariance.hpp's bit-sliced weighted-sum form through the
/// `LKLevelN` and `LKLevels` overloads below. **How many bits each level needs is
/// a measurement, not a given**: 1/1/1/1 is what the 1-bit overload can express,
/// and the 1/2/2/2 ladder the figures in this file were taken on is one point of
/// that measurement, not a claim that it is right.
///
/// **(vi) A LEVEL NO LARGER THAN THE WINDOW IS IGNORED, NOT REFUSED.** The
/// reference stops BUILDING levels at the first one that is not strictly larger
/// than `winSize` (the reference tracker's `if (sz.width <=
/// winSize.width || sz.height <= winSize.height)`) and truncates `maxLevel`. Here
/// the caller owns the pyramid, so the same rule is applied at USE: levels
/// are consumed as a prefix and one at or below the window size ends it. This is
/// a deviation only in WHERE the rule lives. It is load-bearing for binCV in a way
/// it is not for the reference: on such a level every window covers nearly the
/// whole level, so every point gets nearly the same `A` and `b` -- and because
/// binCV clips instead of padding, there is no border to make the windows differ.
///
/// **(vii) THE FINAL-POSITION RANGE TEST IS UNCONDITIONAL.** The reference
/// re-tests the returned position and can set `status` false there, but only
/// inside `if (status && err && level == 0...)` -- so its `status` depends on
/// whether the caller asked for an error value. That is not reproduced: the test
/// runs whether or not `err` is null, because `status` describes the position the
/// caller is handed.
///
/// ===========================================================================
/// THE ITERATION AND THE TERMINATION RULE, TAKEN FROM THE REFERENCE
/// ===========================================================================
/// The reference pipeline's LK invoker decides these, and all five are reproduced:
///
/// * **Coarse to fine, propagating by doubling.** At the coarsest level the
/// estimate starts at the point itself (`useInitialFlow` off); at every
/// finer level it starts at twice the level above's answer. The propagation
/// happens for EVERY point before ANY point is tracked, and it happens even
/// for points that were skipped at the level above -- so a point that leaves
/// the frame at level 2 still arrives at level 1 with a doubled estimate.
/// * **A point is LOST in exactly three ways**, and status is written **only at
/// level 0** -- at coarser levels the point is skipped for that level and
/// tried again at the next one:
/// 1. the previous window's origin is out of range
/// (`ip.x < -winWidth || ip.x >= width`, and likewise in y);
/// 2. the window is degenerate -- `minEig < minEigThreshold` or a singular
/// `det`;
/// 3. the current estimate's origin goes out of range -- tested at the top
/// of every iteration, and once more on the position finally returned
/// (deviation (vii)).
/// * **Up to `maxIterations` iterations**, clamped to [0, 100] as the reference
/// clamps `criteria.maxCount`.
/// * **Converged when `|delta|^2 <= epsilon^2`.** The reference squares
/// `criteria.epsilon` once up front and compares `delta.ddot(delta)`; 0.03 px
/// is the reference pipeline's value and the default here.
/// * **The oscillation rule, which is NOT the epsilon rule.** From iteration 1
/// on, if `|delta + prevDelta| < 0.01` in both components -- i.e. this step
/// almost exactly undoes the last one -- the point is declared converged, the
/// estimate is backed off by HALF the last step, and the loop breaks. Without
/// it a point that lands between two pixels ping-pongs for all 20 iterations
/// and finishes on whichever side the last step took it to.
///
/// ===========================================================================
/// UNITS: WHY THERE IS A FACTOR OF 2 AND A CONSTANT NAMED FOR THE REFERENCE
/// ===========================================================================
/// binCV's pixels are {0, 1} and its binarized derivative is the raw `[-1, 0, 1]`
/// tap, so `Ix` is `I(x+1) - I(x-1)`, which is TWICE the central difference
/// `dI/dx`. The reference reaches the same place by a different route -- pixels in
/// {0, 255}, derivative scaled by 16 in its binarized-derivative routine, intensity
/// descaled by its fixed-point shift -- whose net effect is a gradient of `Ix/2`
/// per unit intensity,
/// identical. Substituting `g = Ix/2` into `delta = -A^-1 b` scales `A` by 1/4 and
/// `b` by 1/2, so the step computed from the raw taps must be multiplied by
/// **exactly 2** (`impl::kCentralDifferenceScale`). Dropping it would not diverge
/// -- it is a damped Gauss-Newton step -- it would halve every step and stop early
/// on the epsilon test, which is the kind of bug that looks like "slightly worse
/// accuracy".
///
/// `minEigThreshold` is quoted in the REFERENCE's units so that
/// the reference pipeline's 0.001 can be used verbatim.
/// `impl::kReferenceMinEigScale` is the conversion, and it is a derivation and not
/// a fitted constant: the reference's `A11` is `FLT_SCALE * sum(ixval^2)` with
/// `ixval = 16*255*Ix`, i.e. `(16*255)^2 / 2^20 = 65025/4096 = 15.875244...` times
/// binCV's integer `sumXX`; and its `minEig` divides the eigenvalue SUM by
/// `2*w*h`, which is this eigenvalue divided by `w*h`.
///
/// ===========================================================================
/// WHAT THIS FILE DOES NOT CLAIM
/// ===========================================================================
/// **Tracking across real image sequences is a separate, end-to-end question. ADVIO ships
/// `.mov`; frame extraction and a comparison harness against the reference
/// pipeline are end-to-end validation, on the far side of the library's input
/// boundary. What is claimed here is measured against SYNTHETIC WARPS with
/// EXACTLY KNOWN ground-truth displacement -- see tests/test_opticalflow.cpp for
/// the tolerance, which is stated with its derivation BEFORE any error is
/// measured.
///
/// ===========================================================================
/// CONTRACTS
/// ===========================================================================
/// * **Views, never containers**. Every per-level argument is a
/// `BinMatConstView`; `lkLevel` is the one convenience that names a
/// container's planes into them.
/// * **No heap, anywhere.** The keypoint arrays, the status array and the error
/// array are the caller's. There is no scratch buffer of any kind -- not one
/// byte -- because item 1 above never copies a patch out.
/// * **Never throws.** Inconsistent arguments are programming
/// errors reported by BINCV_ASSERT in debug and undefined in release. A track
/// that fails reports `status[i] == 0`; that is a value, not an error. So does a point,
/// or a guess under `useInitialFlow`, with a coordinate that is a NaN, an infinity or
/// past 2^24.
/// * **Read-only inputs**, so aliasing between any two inputs is unrestricted.
/// The OUT arrays are a different matter: `nextPts` must not overlap `prevPts`.
/// The level loop writes every `nextPts` entry before it reads any `prevPts`
/// entry, so an in-place call tracks from the wrong anchor -- a BINCV_ASSERT,
/// in the shape of the aliasing rule, rather than a documented hazard.
/// * `nextPts` is written for every point at every level and holds LEVEL
/// coordinates while the level loop runs; on return it holds level-0
/// coordinates. This is the reference's own use of the same array.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../core/error.hpp"
#include "../core/parallel.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../impl/kernel_util.hpp"
#include "../impl/lkContext.hpp"
#include "../impl/lkNarrow.hpp"
#include "../impl/lkPoint.hpp"
#include "../impl/lkTrackBatch.hpp"
#include "../quantMat.hpp"
#include "corner.hpp"
#include "covariance.hpp"
#include "opticalFlowTypes.hpp"
#include "reduce.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

namespace impl {

/// @brief Is this level type the N-bit one, with plane ARRAYS? **INTERNAL.**
/// @note `LKLevel<W>` and `LKLevelN<1, W>` both report `Bits == 1` and are not
/// interchangeable: only the second has `prev`, which is what the batch stages
/// from. `Bits` cannot tell them apart, so this does.
template <typename T>
struct IsLevelN : std::false_type {};
template <size_t N, typename WordType>
struct IsLevelN<LKLevelN<N, WordType>> : std::true_type {};

/// @brief Does this level reach a VECTORIZED residual kernel? **INTERNAL**;
/// `lkPathName<LevelT>()` below is the public spelling.
///
/// True when the level is an `LKLevelN` at depth 1 or 2 with `uint32_t` words: those
/// are the depths the AVX2 batch and the NEON kernels are written for. A deeper level
/// is scalar by nature and that is a legitimate accuracy choice; a WIDER WORD at
/// depth 1 or 2 is not — it is the same kernel, opted out of.
template <typename LevelT>
inline constexpr bool kLkVectorPath =
    IsLevelN<LevelT>::value && (LevelT::Bits == 1 || LevelT::Bits == 2) &&
    sizeof(typename LevelT::Word) == 4;

/// @brief True when this level type's depth HAS vector kernels but its word type
/// cannot reach them. **INTERNAL** — the one configuration that is purely a
/// mistake, as opposed to a slow-but-deliberate one.
template <typename LevelT>
inline constexpr bool kLkWordMissesVectorPath =
    IsLevelN<LevelT>::value && (LevelT::Bits == 1 || LevelT::Bits == 2) &&
    sizeof(typename LevelT::Word) != 4;

/// @brief Can this level type be batched AT ALL — asked at COMPILE time. **INTERNAL.**
/// @note The shipped 1/2/2/2 ladder at `uint32_t`. This has to be a compile-time
/// question and not only a runtime one: `lkBatchResidual` is instantiated for the
/// level's depth, and a level at `N = 4` would fail to COMPILE a kernel it would
/// never have called. Whether the machine has AVX2 is the separate, runtime half.
template <typename T>
inline constexpr bool kBatchableLevel = IsLevelN<T>::value && (T::Bits == 1 || T::Bits == 2) &&
                                        sizeof(typename T::Word) == 4;

/// @brief Track every point through ONE pyramid level. **INTERNAL, and the whole
/// of the tracker's per-level logic.**
/// @tparam LevelT `LKLevel<W>` or `LKLevelN<N, W>` -- the body is written against
/// `width`, `height`, `Bits` and the two dispatched helpers above, so
/// it is identical for both and cannot drift between them.
/// @note `Bits` enters in exactly one place: the `minEigThreshold` conversion.
/// Everything else about the level's depth is inside `levelCovariance` and
/// `residualSums`.
template <typename LevelT, typename WordType = typename LevelT::Word>
inline void trackOneLevel(const LevelT& lv, size_t li, const LKContext& c) {
    // The one place the level's depth reaches the tracking logic. See
    // referenceMinEigScale for why holding the 1-bit constant here would silently
    // reject more points at higher N and confound an accuracy curve across N.
    constexpr double kLevelMinEigScale = referenceMinEigScale(LevelT::Bits);

    const bool finest = (li == 0);
    const float scale = 1.0f / static_cast<float>(1u << li);

    checkLevelPlanes(lv);

    // PASS 1 -- propagate every point's estimate into this level's
    // coordinates, before any point is tracked. The reference does this in its
    // own first loop, and it applies to skipped points too.
    //
    // A point's ENTRY level is where the propagation starts rather than continues.
    // Under the shipped policy that is the coarsest usable level for every point
    // and this is exactly the old two-branch loop; under DeepestFitting it is per
    // point, and a point is left alone entirely above its own entry level -- so
    // `nextPts` must not be doubled there either, which is why the skip is in this
    // pass and not only in the tracking one.
    for (size_t p = 0; p < c.pointCount; ++p) {
        const size_t entry = entryLevelFor(c, p);
        if (li > entry) continue;
        if (li == entry) {
            // THE ONLY LINE `useInitialFlow` CHANGES, AND IT NEEDS NO SECOND BUFFER.
            // A point is written here exactly once -- at its own entry level -- and is
            // untouched at every coarser one, so `nextPts[p]` still holds whatever the
            // caller put there. Reading it here is reading the guess; the scale is the
            // same either way, because a guess arrives in frame coordinates just as
            // `prevPts` does.
            const Point2f seed = c.useInitialFlow ? c.nextPts[p] : c.prevPts[p];
            c.nextPts[p].x = seed.x * scale;
            c.nextPts[p].y = seed.y * scale;
        } else {
            c.nextPts[p].x *= 2.0f;
            c.nextPts[p].y *= 2.0f;
        }
    }

    const long long levelWidth = static_cast<long long>(lv.width());
    const long long levelHeight = static_cast<long long>(lv.height());

    // PASS 2 -- track.
    // KEYPOINTS ARE INDEPENDENT, AND THAT IS WHY THIS SPLITS SAFELY.
    // Each iteration writes only `nextPts[p]`, `status[p]` and `err[p]` -- distinct
    // indices -- and reads only the level's views, which are const. Nothing is
    // accumulated across points, so a split cannot move a flow vector. That is why
    // 2.60x was measured by splitting the ARRAY with no library change at all; this
    // only makes it askable.
    //
    // Serial unless a caller installs a backend (core/parallel.hpp). On a core-only
    // build this is exactly the loop it replaces.
#if defined(BINCV_HAVE_AVX2)
    // EIGHT KEYPOINTS PER AVX2 REGISTER, WITH LANE REFILL.
    // Selected at run time, so nothing about the library's baseline ISA changes and a
    // machine without AVX2 takes the loop below. The split is by RANGE rather than by
    // point, because each range carries its own refill cursor -- and by at most one
    // range per thread, since a short final batch is the one thing a range boundary
    // costs and idle lanes were measured to be expensive.
    if constexpr (kBatchableLevel<LevelT>) {
        if (hasLkBatch() && lkBatchEnabled() && c.arithmetic == LKArithmetic::Double) {
            size_t groups = c.pointCount / kLkBatchLanes;
            const size_t threads = static_cast<size_t>(getNumThreads());
            if (groups > threads) groups = threads;
            if (groups < 1) groups = 1;
            parallelFor(groups, [&](size_t g) {
                trackRangeBatched<LevelT::Bits, WordType>(
                    lv, li, c, finest, scale, levelWidth, levelHeight, kLevelMinEigScale,
                    c.pointCount * g / groups, c.pointCount * (g + 1) / groups);
            });
            return;
        }
    }
#endif
#if BINCV_LK_NARROW_FORMS
    if (c.arithmetic != LKArithmetic::Double) {
        // A level whose sums would overflow the form's integers loses every point, as a
        // form that is not compiled in does: no other form is run in its place.
        const bool fits = narrowFormFits(c.arithmetic, LevelT::Bits, c.winW, c.winH);
        BINCV_ASSERT(fits, "opticalFlow: the window is too large for the Float or Fixed "
                           "form at this level's bit depth (LKArithmetic's bound)");
        if (!fits) {
            for (size_t p = 0; p < c.pointCount; ++p) c.status[p] = 0;
            return;
        }
        // The gate's threshold in this level's raw units, `minEig` before the scale
        // and the window area, worked out once here rather than per point.
        const float minEigLevel = static_cast<float>(
            c.minEigThreshold * static_cast<double>(c.winW * c.winH) / kLevelMinEigScale);
        if (c.arithmetic == LKArithmetic::Float) {
            parallelFor(c.pointCount, [&](size_t p) {
                trackOnePoint<LevelT, WordType, LKArithmetic::Float>(
                    lv, li, c, p, finest, scale, levelWidth, levelHeight, kLevelMinEigScale,
                    minEigLevel);
            });
        } else {
            parallelFor(c.pointCount, [&](size_t p) {
                trackOnePoint<LevelT, WordType, LKArithmetic::Fixed>(
                    lv, li, c, p, finest, scale, levelWidth, levelHeight, kLevelMinEigScale,
                    minEigLevel);
            });
        }
        return;
    }
#endif
    parallelFor(c.pointCount, [&](size_t p) {
        trackOnePoint<LevelT, WordType>(lv, li, c, p, finest, scale, levelWidth,
                                        levelHeight, kLevelMinEigScale);
    });
}

/// @brief Shared prologue: argument checks, and the "every entry is written"
/// contract. **INTERNAL.**
/// @return false when the call is already complete -- no points, or no levels.
inline bool lkPrologue(size_t levelCount, const Point2f* prevPts, Point2f* nextPts,
                       uint8_t* status, float* err, size_t pointCount, const LKParams& params,
                       LKContext& c) {
    if (pointCount == 0) return false;
    BINCV_ASSERT(prevPts != nullptr && nextPts != nullptr && status != nullptr,
                 "opticalFlow: prevPts, nextPts and status must be non-null");
    // PASS 1 writes `nextPts[p]` before PASS 2 reads `prevPts[p]`, so an in-place
    // call is not merely inexact, it tracks from the wrong anchor -- measured at up
    // to 23 px of divergence on a three-level pipeline. Every other kernel in the
    // library carries an explicit predicate; this is that predicate, on the
    // destination array rather than on a view.
    BINCV_ASSERT(byteRangesDisjoint(prevPts, pointCount * sizeof(Point2f), nextPts,
                                    pointCount * sizeof(Point2f)),
                 "opticalFlow: nextPts must not overlap prevPts");
    BINCV_ASSERT(params.winWidth > 2 && params.winHeight > 2,
                 "opticalFlow: the window must be more than 2 pixels on a side");
#if !BINCV_LK_NARROW_FORMS
    // A form that is not compiled in loses every point rather than quietly running
    // another: the points would differ from the ones asked for.
    BINCV_ASSERT(params.arithmetic == LKArithmetic::Double,
                 "opticalFlow: the Float and Fixed forms are not compiled in "
                 "(BINCV_LK_NARROW_FORMS)");
    if (params.arithmetic != LKArithmetic::Double) {
        for (size_t i = 0; i < pointCount; ++i) {
            status[i] = 0;
            if (err != nullptr) err[i] = 0.0f;
        }
        return false;
    }
#endif

    c.prevPts = prevPts;
    c.nextPts = nextPts;
    c.status = status;
    c.err = err;
    c.pointCount = pointCount;
    c.winW = params.winWidth;
    c.winH = params.winHeight;
    c.halfWinX = static_cast<float>(c.winW - 1) * 0.5f;
    c.halfWinY = static_cast<float>(c.winH - 1) * 0.5f;

    // The reference clamps both criteria before use; so does this, for the same
    // reason -- they arrive from a configuration file.
    c.maxIterations = params.maxIterations;
    if (c.maxIterations < 0) c.maxIterations = 0;
    if (c.maxIterations > 100) c.maxIterations = 100;
    float eps = params.epsilon;
    if (eps < 0.0f) eps = 0.0f;
    if (eps > 10.0f) eps = 10.0f;
    c.eps2 = static_cast<double>(eps) * static_cast<double>(eps);
    c.minEigThreshold = static_cast<double>(params.minEigThreshold);
    c.entryLevel = params.entryLevel;
    c.useInitialFlow = params.useInitialFlow;
    c.maxResidual = static_cast<double>(params.maxResidual);
    c.arithmetic = params.arithmetic;
    c.eps2F = eps * eps;
    // Squared Q16 steps are in units of 2^-32 px^2, and they are integers, so
    // `step^2 <= eps2` is exactly `step^2 <= floor(eps2 * 2^32)`.
    c.eps2Q32 = static_cast<long long>(std::floor(c.eps2 * 4294967296.0));

    // Written BEFORE the degenerate exit below, not after it: "every entry is
    // written" is the documented contract, and a caller that reads `status` after
    // a zero-level call must not be reading its own uninitialized buffer.
    for (size_t i = 0; i < pointCount; ++i) {
        const bool usable = pointUsable(prevPts[i]) &&
                            (!params.useInitialFlow || pointUsable(nextPts[i]));
        status[i] = usable ? 1 : 0;
        if (err != nullptr) err[i] = 0.0f;
    }

    // Degenerate but legal, and a VALUE rather than an error:
    // with no levels there is nothing to track on, so every point is lost and its
    // last estimate is the point itself.
    if (levelCount == 0) {
        for (size_t i = 0; i < pointCount; ++i) {
            // Under `useInitialFlow` the caller's guess IS the last estimate, and
            // overwriting it with `prevPts` would throw away the better of the two.
            // Without it, the point itself is the only estimate there has ever been.
            if (!params.useInitialFlow) nextPts[i] = prevPts[i];
            status[i] = 0;
        }
        return false;
    }
    return true;
}

/// @brief THE REFERENCE'S PYRAMID CAP, REPRODUCED (deviation (vi)).
/// **INTERNAL.**
///
/// `buildOpticalFlowPyramid` refuses to build a level that is not strictly larger
/// than the window -- `if (sz.width <= winSize.width || sz.height <=
/// winSize.height) { maxLevel = level; break; }` -- and truncates `maxLevel` to
/// what it built. binCV cannot decline to BUILD a level, because the caller owns
/// the pyramid, so it declines to USE one: levels are consumed as a prefix,
/// coarsest usable first, and anything at or below the window size is ignored. It
/// matters MORE here than in the reference, because binCV clips where the
/// reference pads: on a level no larger than the window every point's window
/// covers nearly the whole level, so every point gets nearly the same `A` and `b`
/// -- one estimate for the entire image, multiplied by 2^level on the way down.
/// Level 0 is always used, whatever its size; it is the frame.
///
/// @note Written against `widthAt`/`heightAt` callables so that the array form and
/// the heterogeneous ladder share ONE copy of the rule.
template <typename DimFn>
inline size_t usableLevelCount(size_t levelCount, int winW, int winH, DimFn dims) {
    size_t usable = 1;
    while (usable < levelCount && dims(usable).width > static_cast<size_t>(winW) &&
           dims(usable).height > static_cast<size_t>(winH)) {
        ++usable;
    }
    return usable;
}
} // namespace impl

/// @brief Pyramidal Lucas-Kanade tracking of sparse keypoints between two binary
/// frames. **API TIER 2** -- `cv::calcOpticalFlowPyrLK`'s role and call
/// shape, deliberately different numerics, NOT bit-exact against OpenCV.
///
/// @tparam WordType The planes' word type.
/// @param levels `levelCount` per-level view bundles, **level 0 (the finest)
/// first**. Every level's six planes must share that level's dimensions.
/// @param levelCount Number of pyramid levels. The reference pipeline's
/// maximum level of 3 means four levels. **Levels at or below the window
/// size are ignored** (deviation (vi)), so passing more of them than the
/// frame can carry is harmless rather than silently wrong; 0 is legal and
/// loses every point.
/// @param prevPts `pointCount` keypoints in LEVEL-0 coordinates. Read only.
/// @param nextPts Out: `pointCount` tracked positions in LEVEL-0 coordinates.
/// Written for every point, whether or not it was tracked -- a lost point's
/// entry is its last estimate, exactly as in the reference, and `status` is
/// the only thing that says which is which.
/// @param status Out: 1 if the point was tracked, 0 if it was lost. Every entry is
/// written -- including on the degenerate `levelCount == 0` call, where
/// every point is lost and `nextPts` is a copy of `prevPts`.
/// @param err Out, OPTIONAL (may be null): the mean absolute residual **at the
/// position that was returned** -- taps and weights recomputed from the
/// final `nextPts`, not left over from the last iterate -- over the clipped
/// window at level 0, in {0, 1} intensity units. Zero for a lost point. See
/// `impl::windowMeanAbsDiff` for the denominator, which is the clipped
/// pixel count and not the window area.
/// @param pointCount Number of keypoints.
/// @param params Window, iteration limit, epsilon and minimum-eigenvalue
/// threshold; defaulted to the reference pipeline's parameters.
///
/// @note **No allocation, no scratch, no throw.** The four arrays are the
/// caller's and nothing else is needed; tests/test_opticalflow.cpp counts
/// `operator new` across this call -- the plain and the over-aligned forms --
/// and requires zero.
/// @note **Every level of THIS overload is one bit deep.** For deeper levels see
/// the `LKLevelN<N, WordType>` overload below (a ladder all at one depth)
/// and `LKLevels<WordType, LevelBits...>` (a ladder of MIXED depths, which
/// is the form a 1/3/4/5 ladder needs). All three run the same body; the depth
/// reaches it in exactly two places, `impl::referenceMinEigScale` and
/// `impl::levelCovariance`.
/// @note **Windows clip at the frame edge** (deviation (ii)) and next-frame taps
/// outside the frame replicate (deviation (iii)). Neither is the reference's
/// border, and both are consequences of declining its `winSize`-wide padded
/// copy of every level.
/// @note Points are propagated coarse-to-fine even when they are skipped at a
/// level, and `status` is written only from level 0 -- the reference's rule,
/// reproduced deliberately, not incidentally.
template <typename WordType>
inline void calcOpticalFlowPyrLK(const LKLevel<WordType>* levels, size_t levelCount,
                                 const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                 float* err, size_t pointCount,
                                 const LKParams& params = LKParams()) {
    impl::LKContext c;
    if (!impl::lkPrologue(levelCount, prevPts, nextPts, status, err, pointCount, params, c)) return;
    BINCV_ASSERT(levels != nullptr, "opticalFlow: levels must be non-null");
    c.usableLevels = impl::usableLevelCount(levelCount, c.winW, c.winH, [&](size_t i) {
        return impl::LevelDims{levels[i].width(), levels[i].height()};
    });
    if (c.usableLevels > impl::kMaxLevels) c.usableLevels = impl::kMaxLevels;
    for (size_t i = 0; i < c.usableLevels; ++i) {
        c.dims[i] = impl::LevelDims{levels[i].width(), levels[i].height()};
    }
    for (size_t li = c.usableLevels; li-- > 0;) impl::trackOneLevel(levels[li], li, c);
}

/// @brief Reads a 64-bit pyramid level as a 32-bit one, so the vector kernels apply.
/// **API TIER 3.** No copy, no allocation.
///
/// ```cpp
/// // 64-bit storage everywhere, and a tracker that still runs its fast kernels:
/// bincv::LKLevelN<2, uint32_t> narrow[4];
/// for (size_t i = 0; i < 4; ++i) narrow[i] = bincv::narrowLevel(levels64[i]);
/// bincv::calcOpticalFlowPyrLK(narrow, 4, prev, next, status, err, count, params);
/// ```
///
/// **64-BIT STORAGE RUNS THE VECTOR KERNELS THROUGH THIS VIEW**, at full speed: the
/// tracker never needed 64-bit kernels, only a view. See `narrowPlane` for why the
/// reinterpretation is exact, and `lkPathName` below for which kernel a level type
/// reaches.
template <size_t N, typename WordType>
inline LKLevelN<N, uint32_t> narrowLevel(const LKLevelN<N, WordType>& lv) {
    static_assert(sizeof(WordType) == 8, "narrowLevel: the source level must be 64-bit");
    LKLevelN<N, uint32_t> out;
    for (size_t i = 0; i < N; ++i) {
        out.prev[i] = narrowPlane<WordType>(lv.prev[i]);
        out.next[i] = narrowPlane<WordType>(lv.next[i]);
        out.dxMag[i] = narrowPlane<WordType>(lv.dxMag[i]);
        out.dyMag[i] = narrowPlane<WordType>(lv.dyMag[i]);
    }
    out.dxSign = narrowPlane<WordType>(lv.dxSign);
    out.dySign = narrowPlane<WordType>(lv.dySign);
    return out;
}

/// @brief Which residual kernel this level type will actually run, as a string.
/// **API TIER 3.**
///
/// **PRINT THIS.** binCV's tracking speed depends on a template argument the caller
/// chooses — the word type — and on what the CPU turns out to support, and neither is
/// visible from the outside. An integrator who chose a 64-bit word measured keypoint
/// tracking 8.6× slower than it should have been and had nothing to look at that would
/// have said so.
///
/// Both shipped example programs print it on startup. Yours should too: it is one line,
/// and it turns "is binCV actually using its fast path here?" from an investigation
/// into a glance.
template <typename LevelT>
inline const char* lkPathName() {
    if constexpr (!impl::kLkVectorPath<LevelT>) {
        return "scalar (this level type has no vector kernel -- N > 2, LKLevel, or a "
               "word that is not uint32_t)";
    } else {
#if defined(BINCV_HAVE_AVX2)
        return impl::hasLkBatch() ? "AVX2, eight keypoints per batch"
                                  : "scalar (this CPU reports no AVX2)";
#elif defined(BINCV_HAVE_NEON)
        return "NEON";
#else
        return "scalar (no SIMD backend for this target)";
#endif
    }
}

/// @brief Pyramidal Lucas-Kanade over a ladder of levels that are all the SAME
/// depth `N`. **API TIER 2.**
/// @param levels `levelCount` levels, **LEVEL 0 FIRST**, each `N` bits per pixel.
/// @note Identical in every respect to the 1-bit entry point above -- same
/// contracts, same deviations, same loss rules, same `err` denominator --
/// because it runs the same body. The two differences are consequences of
/// the depth and are documented where they live:
/// `impl::referenceMinEigScale` (the `minEigThreshold` conversion, which
/// is what keeps the threshold meaning one thing across depths) and
/// `impl::windowMeanAbsDiff` (the `err` term, the one piece of THE BOUNDARY
/// that does not survive `N > 1`).
/// @note `N == 1` here is the same computation as `LKLevel` above, through the
/// generic code path rather than the hand-written one, and
/// tests/test_opticalflow.cpp requires the two to agree exactly.
/// @note **THIS REFUSES TO COMPILE AT DEPTH 1 OR 2 WITH A WORD WIDER THAN 32 BITS**,
/// and the diagnostic names the fix. Those depths have vectorized kernels — the
/// AVX2 eight-keypoint batch and four NEON residual kernels — all gated on
/// `sizeof(WordType) == 4`. A wider word is *correct* and lands in the scalar
/// fallback, silently, on both architectures.
///
/// **That is not a hypothetical.** `uint64_t` measures 1.32x slower on `track` in
/// the benchmark, and the gate is invisible at the point of use: an integrator
/// building a VIO frontend chose `uint64_t` -- reasoning, correctly, that a wider
/// word means fewer operations per row -- and measured keypoint tracking **8.6x
/// slower** before finding the gate. Their trajectory error was identical either way, which is
/// what made it a performance bug rather than a visible one.
///
/// A deeper level (N >= 3) is scalar by nature and compiles without complaint:
/// that is an accuracy choice, not a mistake. **This fires only where the
/// same kernel exists and the word opts out of it.**
///
/// Deliberately measuring the scalar path — as `wordwidth_benchmark` does — is
/// what `BINCV_ALLOW_SCALAR_LK_WORD` is for.
template <size_t N, typename WordType>
inline void calcOpticalFlowPyrLK(const LKLevelN<N, WordType>* levels, size_t levelCount,
                                 const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                 float* err, size_t pointCount,
                                 const LKParams& params = LKParams()) {
#ifndef BINCV_ALLOW_SCALAR_LK_WORD
    static_assert(!impl::kLkWordMissesVectorPath<LKLevelN<N, WordType>>,
                  "binCV: this pyramid depth has vectorized tracking kernels, but they "
                  "are gated on 32-bit words. IF YOUR STORAGE IS 64-BIT, CALL "
                  "bincv::narrowLevel(level) -- it is a view, not a copy, and the "
                  "kernels then apply at full speed. Otherwise use uint32_t "
                  "(bincv::DefaultWord). A wider word is correct and lands in the "
                  "scalar fallback on BOTH x86 and aarch64; measured 8.6x slower "
                  "keypoint tracking in a real pipeline. Define "
                  "BINCV_ALLOW_SCALAR_LK_WORD to measure the scalar path on purpose.");
#endif
    impl::LKContext c;
    if (!impl::lkPrologue(levelCount, prevPts, nextPts, status, err, pointCount, params, c)) return;
    BINCV_ASSERT(levels != nullptr, "opticalFlow: levels must be non-null");
    c.usableLevels = impl::usableLevelCount(levelCount, c.winW, c.winH, [&](size_t i) {
        return impl::LevelDims{levels[i].width(), levels[i].height()};
    });
    if (c.usableLevels > impl::kMaxLevels) c.usableLevels = impl::kMaxLevels;
    for (size_t i = 0; i < c.usableLevels; ++i) {
        c.dims[i] = impl::LevelDims{levels[i].width(), levels[i].height()};
    }
    for (size_t li = c.usableLevels; li-- > 0;) impl::trackOneLevel(levels[li], li, c);
}

/// @brief A tracking ladder whose levels have **DIFFERENT bit depths**, level 0
/// first. **API TIER 2.**
/// @tparam LevelBits One depth per level -- `LKLevels<uint32_t, 1, 3, 4, 5>` is
/// the ladder measured on the reference pipeline.
///
/// @note **The depths are a template parameter list, not a runtime vector, and
/// that is `Pyramid`'s decision rather than a new one.** `QuantMat` is
/// templated on N, so levels of different depths have different TYPES; a
/// runtime container of them would need type erasure, and the `N^2` inner
/// loops of `impl::slicedSignedSum` would become runtime-bounded, which
/// would confound exactly the ns/pixel axis a depth comparison has to report. This mirrors
/// `Pyramid<WordType, LevelBits...>` one-for-one so that a pyramid and the
/// tracker that reads it are declared the same way.
/// @note Holds VIEWS, not containers, so it owns nothing and allocates
/// nothing. The caller owns the two pyramids and the derivative planes.
template <typename WordType, size_t... LevelBits>
struct LKLevels;

template <typename WordType, size_t N0>
struct LKLevels<WordType, N0> {
    static constexpr size_t Levels = 1;
    LKLevelN<N0, WordType> level;

    template <size_t I>
    LKLevelN<N0, WordType>& get() {
        static_assert(I == 0, "LK ladder level index out of range");
        return level;
    }
    template <size_t I>
    const LKLevelN<N0, WordType>& get() const {
        static_assert(I == 0, "LK ladder level index out of range");
        return level;
    }
    impl::LevelDims dimsAt(size_t i) const {
        (void)i;
        return impl::LevelDims{level.width(), level.height()};
    }
    template <typename Fn>
    void visitCoarseToFine(size_t usable, Fn& f, size_t index) const {
        (void)usable;
        f(level, index);
    }
};

template <typename WordType, size_t N0, size_t N1, size_t... Rest>
struct LKLevels<WordType, N0, N1, Rest...> {
    static constexpr size_t Levels = 2 + sizeof...(Rest);
    LKLevelN<N0, WordType> level;
    LKLevels<WordType, N1, Rest...> rest;

    template <size_t I>
    auto& get() {
        if constexpr (I == 0) {
            return level;
        } else {
            return rest.template get<I - 1>();
        }
    }
    template <size_t I>
    const auto& get() const {
        if constexpr (I == 0) {
            return level;
        } else {
            return rest.template get<I - 1>();
        }
    }
    impl::LevelDims dimsAt(size_t i) const {
        return i == 0 ? impl::LevelDims{level.width(), level.height()} : rest.dimsAt(i - 1);
    }

    /// @note Recurses to the coarsest USABLE level and calls `f` on the way back
    /// out, so the visit order is coarse-to-fine -- the tracker's order --
    /// with no array of pointers and no type erasure.
    template <typename Fn>
    void visitCoarseToFine(size_t usable, Fn& f, size_t index) const {
        if (index + 1 < usable) rest.visitCoarseToFine(usable, f, index + 1);
        f(level, index);
    }
};

/// @brief Pyramidal Lucas-Kanade over a ladder of **mixed-depth** levels.
/// **API TIER 2.**
/// @note Same contracts, deviations and loss rules as the two entry points above;
/// each level runs the same body at its own depth. This is the form a depth
/// study needs, because the question it asks -- how many bits does EACH level
/// need -- only has an answer a mixed ladder can express.
template <typename WordType, size_t... LevelBits>
inline void calcOpticalFlowPyrLK(const LKLevels<WordType, LevelBits...>& levels,
                                 const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                 float* err, size_t pointCount,
                                 const LKParams& params = LKParams()) {
    impl::LKContext c;
    if (!impl::lkPrologue(sizeof...(LevelBits), prevPts, nextPts, status, err, pointCount, params,
                          c)) {
        return;
    }
    c.usableLevels = impl::usableLevelCount(sizeof...(LevelBits), c.winW, c.winH,
                                            [&](size_t i) { return levels.dimsAt(i); });
    if (c.usableLevels > impl::kMaxLevels) c.usableLevels = impl::kMaxLevels;
    for (size_t i = 0; i < c.usableLevels; ++i) c.dims[i] = levels.dimsAt(i);
    auto visit = [&](const auto& lv, size_t li) { impl::trackOneLevel(lv, li, c); };
    levels.visitCoarseToFine(c.usableLevels, visit, 0);
}

/// @brief Stack bytes the tracker's staging buffers occupy at `(N, WordType)`.
/// **API TIER 3.**
///
/// **This is the per-call stack of the scalar and NEON paths.** Everything else
/// they keep is O(1): there is no scratch buffer and no allocation anywhere. The
/// AVX2 batch on x86 is the exception it does not cover: `trackRangeBatched`
/// stages eight keypoints at once in an `impl::LkBatchArrays<N, WordType>` on the
/// stack -- 11,264 B at `N = 1` and 20,480 B at `N = 2` with 32-bit words, per
/// `parallelFor` task -- which is neither counted here nor checked by
/// `BINCV_STAGING_BUDGET_BYTES`, because a target with AVX2 is not one with a
/// 16 KB stack.
///
/// @note **For sizing a thread stack, and for asserting against a budget binCV cannot
/// know.** It grows with the bit depth -- `64 * (7N + 2)` words plus the tap
/// cache's key -- so it is 4,120 B at the shipped `N = 2` with 32-bit words and
/// 14,872 B at `N = 8`. On a desktop that is noise; on a Cortex-M with a 16 KB
/// stack the second figure is the whole stack. `BINCV_STAGING_BUDGET_BYTES` turns
/// that into a build error rather than a silent overflow, and this is the number
/// it checks.
template <size_t N, typename WordType>
constexpr size_t stagingStackBytes() {
    return impl::stagingStackBytesImpl<N, WordType>();
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
