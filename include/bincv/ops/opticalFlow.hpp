#pragma once

/// @file opticalFlow.hpp
/// @brief Pyramidal Lucas-Kanade keypoint tracking over bit-packed frames.
/// **API TIER 2** -- `cv::calcOpticalFlowPyrLK`'s role and call shape with deliberately
/// different numerics. NOT bit-exact against OpenCV.
///
/// The tracker finds, for each keypoint of one frame, where it went in the next. It walks
/// a ladder of pyramid levels from coarse to fine and at each level iterates a 2x2 solve
/// over the window around the point. The window's sums are exact integers from population
/// counts; only the position, the four bilinear weights and the solve are floating point,
/// once per window per iteration.
///
/// **This header is the public operation**: the entry points, the ladder of levels and
/// the loop over them. The rest, in the order a reader wants it:
///
/// | File | Holds |
/// |---|---|
/// | ops/opticalFlowTypes.hpp | `LKParams`, `LKArithmetic`, `LKLevel`, `LKLevelN` |
/// | impl/lkPoint.hpp | one keypoint through one level: placement, gate, iteration, final pass |
/// | impl/lkNarrow.hpp | the iteration in `float` and in integers |
/// | impl/lkTrackBatch.hpp, impl/lkBatch_impl.hpp | eight keypoints at a time on AVX2 |
/// | impl/lkWindowSums.hpp | a window's 2x2 matrix, its ten residual sums, its mean residual |
/// | impl/lkSumsNeon.hpp, impl/lkWindowCount.hpp | the residual sums on NEON, and where a population count is software |
/// | impl/lkWindow.hpp | a window's words: reading, shifting and staging them |
/// | impl/lkContext.hpp, impl/lkArithmetic.hpp, impl/lkDiagnostics.hpp | one call's state, conversions, stage timing |
/// | impl/lkConfig.hpp, impl/lkForms.hpp | the compile-time choices |
///
/// docs/ARCHITECTURE.md section 11 has the derivation: which side of the bit-parallel /
/// floating-point boundary each step falls on, why the residual is a population count,
/// the reasons and measurements behind the deviations below, and the units.
///
/// **WHERE IT DEPARTS FROM THE REFERENCE** (the pipeline's tracker and the OpenCV
/// Lucas-Kanade invoker it calls, whose parameters are the defaults here):
///
/// - **(i)** The previous window sits on the integer grid, at `floor(prevPt - halfWin)`.
///   The whole subpixel displacement is carried on the next-frame side.
/// - **(ii)** The window is clipped to the level, not padded.
/// - **(iii)** Next-frame taps outside the level replicate the edge pixel.
/// - **(iv)** The singularity test is exact: `det <= 0`, with no epsilon.
/// - **(v)** The bit depth of each level is the caller's.
/// - **(vi)** A level no larger than the window is ignored, not refused.
/// - **(vii)** The range test on the returned position does not depend on `err`.
///
/// **WHEN A POINT IS LOST.** Status is written only at level 0; at a coarser level the
/// point is skipped and tried again at the next one.
///
/// 1. The previous window's origin is out of range (`x < -winWidth || x >= width`, and
///    likewise in y).
/// 2. The window is degenerate: `minEig < minEigThreshold`, or a singular matrix.
/// 3. The estimate's origin goes out of range, tested before every iteration and once
///    more on the position returned.
/// 4. The caller set `maxResidual` and the window's mean residual exceeds it.
///
/// Before any level, a point is also lost if a coordinate of it, or of its guess under
/// `useInitialFlow`, is a NaN, an infinity or past 2^24.
///
/// **WHEN A POINT STOPS.** After `maxIterations`; when a step is no longer than `epsilon`;
/// or when a step almost exactly undoes the one before it (within 0.01 px in both
/// components), in which case the estimate backs off by half of it.
///
/// **CONTRACTS**
///
/// - **Views, never containers.** Every per-level argument is a `BinMatConstView`;
///   `lkLevel` names a container's planes into them.
/// - **No heap.** The keypoint, status and error arrays are the caller's, and there is no
///   scratch buffer to supply. The stack it needs is `stagingStackBytes`.
/// - **Never throws.** Inconsistent arguments are programming errors, reported by
///   BINCV_ASSERT in debug and undefined in release. A track that fails reports
///   `status[i] == 0`.
/// - **Inputs may alias each other; `nextPts` must not overlap `prevPts`.** Every
///   `nextPts` entry is written before any `prevPts` entry is read (a BINCV_ASSERT).
/// - `nextPts` holds LEVEL coordinates while the level loop runs and level-0 coordinates
///   on return, as the reference's does.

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
/// @note Asked at compile time, because `lkBatchResidual` is instantiated for the
/// level's depth and a level at `N = 4` would fail to compile a kernel it never calls.
/// Whether the machine has AVX2 is the separate, runtime half.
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

/// @brief Track every point through ONE pyramid level. **INTERNAL, and the whole
/// of the tracker's per-level logic.**
/// @tparam LevelT `LKLevel<W>` or `LKLevelN<N, W>` -- the body is written against
/// `width`, `height`, `Bits` and impl/lkWindowSums.hpp's dispatched helpers, so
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
    if constexpr (kLkVectorPath<LevelT>) {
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
/// `impl::windowMeanAbsDiff` (the `err` term, the one step that is per
/// pixel at `N > 1`).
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
template <size_t N, typename WordType>
inline void calcOpticalFlowPyrLK(const LKLevelN<N, WordType>* levels, size_t levelCount,
                                 const Point2f* prevPts, Point2f* nextPts, uint8_t* status,
                                 float* err, size_t pointCount,
                                 const LKParams& params = LKParams()) {
    static_assert(!impl::kLkWordMissesVectorPath<LKLevelN<N, WordType>>,
                  "binCV: this pyramid depth has vectorized tracking kernels, but they "
                  "are gated on 32-bit words. IF YOUR STORAGE IS 64-BIT, CALL "
                  "bincv::narrowLevel(level) -- it is a view, not a copy, and the "
                  "kernels then apply at full speed. Otherwise use uint32_t "
                  "(bincv::DefaultWord). A wider word is correct and lands in the "
                  "scalar fallback on BOTH x86 and aarch64; measured 8.6x slower "
                  "keypoint tracking in a real pipeline.");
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
