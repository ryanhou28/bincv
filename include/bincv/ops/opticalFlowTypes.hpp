#pragma once

/// @file opticalFlowTypes.hpp
/// @brief The Lucas-Kanade tracker's parameters and pyramid levels: what a caller of
/// ops/opticalFlow.hpp fills in. That header includes this one.

#include <cstddef>
#include <cstdint>

#include "../binMat.hpp"
#include "../core/error.hpp"
#include "../core/view.hpp"
#include "../quantMat.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief Which pyramid level a keypoint ENTERS at. **API TIER 3** -- no OpenCV
/// counterpart: OpenCV pads every level instead.
/// @note Not a border and not a padding scheme: it is a policy about which levels
/// a given point is allowed to be tracked on at all. binCV clips where the
/// reference pads (deviation (ii)), and a window that is mostly outside a
/// coarse level yields an ill-conditioned `A` and a one-sided `b` whose
/// error is then multiplied by `2^level` on the way down. That cost is measured:
/// `1/2/2/2` is 1.1285 px over all 102 real-frame keypoints and
/// **0.0016 px over the 43 that never clip**.
/// @note Both are an rms over few points, and on the unclipped set ONE keypoint
/// owns it: `rms * sqrt(43)` equals the row's own max to four decimals, so the
/// figure counts a single aperture-degenerate point diverging rather than a
/// population getting worse. Read the contrast between the two numbers, which is
/// what clipping costs; do not read either as a per-point accuracy. The
/// 5%-trimmed rms over the same points is 0.26 px and flat in bit depth.
enum class LKEntryLevel {
    /// Every point enters at the coarsest usable level. **What ships**, and the
    /// reference's behavior given a padded pyramid it always has enough of.
    Coarsest,
    /// A point enters at the coarsest level whose window lies **fully inside that
    /// level**, and is not tracked above it. Costs **no memory and no keypoints**:
    /// a point near the edge gets a shallower pyramid rather than a padded one or
    /// a rejection. Level 0 is always used, whatever it clips -- it is the frame.
    DeepestFitting,
};

/// @brief The arithmetic of each tracking iteration: the bilinear weights, the
/// right-hand side, the 2x2 solve and the stopping tests. **API TIER 3** -- OpenCV's
/// tracker has one (single-precision solve, 14-bit fixed-point interpolation weights).
/// @note The window sums are exact integers in every form; only what is done with
/// them per iteration differs. `Double` gives the same points on every target whose
/// `double` arithmetic is IEEE and correctly rounded -- in hardware, or in a software
/// routine that rounds correctly -- where the compiler fuses none of its multiplies and
/// adds. Neither is a given. GCC's default, `-ffp-contract=fast`, fuses them wherever the
/// target has a fused multiply-add (an x86-64 build with `-mfma` or `-march=haswell`,
/// AArch64), and the `Double` form does not ask otherwise. And not every software
/// `double` rounds correctly: the Cortex-M7 board's images built without a double FPU
/// link their own add, because the toolchain's is a unit in the last place off in one
/// case (targets/stm32h753/board_dadd.c). The other two forms are for cores where
/// `double` is not in hardware: there each `Double` iteration is about 50 calls into the
/// compiler's software floating point. They give different points, so they are a
/// caller's choice, never a silent default.
/// @note **Measured on a Cortex-M7 (targets/stm32h753/README.md sections 9 and 10):
/// `Float` is the choice for a core without a double FPU, with a single-precision FPU
/// or with none.** It agreed with `Double` on every point of a 1,710-frame sequence at
/// two sizes, and took 46% fewer cycles a point without a double FPU and 24% fewer with
/// no FPU. `Fixed` was faster still with no FPU (39% fewer than `Double`) but failed the
/// accuracy rule there -- one point in 15,666 settled 1 px away from `Double`'s answer
/// where a control moved none -- so it is not recommended; a caller whose own accuracy
/// rule admits it may select it.
/// @note `Float` and `Fixed` are compiled where the compiler reports no double FPU
/// (`BINCV_LK_NARROW_FORMS`, bincv/impl/lkForms.hpp); elsewhere a translation unit
/// defines it to 1 to have them. Without them, selecting either loses every point (and
/// asserts in a debug build).
/// @note **Their integers have a bound.** A window's sums are at most
/// `M = winWidth * winHeight * (2^N - 1)^2` in magnitude at an `N`-bit level. `Float`
/// converts each through 32 bits and needs `M < 2^31`; `Fixed` forms its solve's
/// numerator in 64 bits and needs `M < 2^22 - 256`. Every depth up to 6 meets both at the
/// default 31x31 window (`N = 6` up to 32x32 for `Fixed`); `N = 7` meets `Float`'s
/// there and not `Fixed`'s. A level that does not meet its form's bound loses every point (and asserts
/// in a debug build) rather than overflow.
enum class LKArithmetic {
    /// IEEE `double` throughout. **What ships**: the same points on every target that
    /// computes `double` as the note above says, and what every published tracker
    /// figure measures.
    Double,
    /// IEEE `float` throughout, for a core whose FPU is single precision (Cortex-M4F,
    /// M33, Xtensa LX7) or that has none: the measured choice for both. The determinant
    /// and the eigenvalue gate start from exact integers; the eigenvalue is formed as
    /// `2 det / (S + sqrt(D))`, which keeps its precision in `float` where
    /// `(S - sqrt(D)) / 2` would cancel. Needs `M < 2^31` (above).
    Float,
    /// Integers, for a core with no FPU at all. OpenCV's 14-bit bilinear weights
    /// (`W_BITS`), an exact integer right-hand side, the displacement in 16-bit fixed
    /// point and one rounded integer division per component per iteration. The
    /// eigenvalue gate and the final write of each point are `float`, once per point
    /// and level. Failed the accuracy rule `Float` passed (above). Needs `M < 2^22 - 256`.
    Fixed,
};

/// @brief The tracker's parameters, defaulted to the reference pipeline's verbatim.
/// **API TIER 2** -- `cv::calcOpticalFlowPyrLK`'s `winSize`, `criteria` and
/// `minEigThreshold`, plus the entry-level and residual-reject policies OpenCV
/// does not have.
/// @note Window 31x31, 20 iterations, epsilon 0.03, minimum eigenvalue 0.001. The
/// number of levels is not a field: it is `levelCount`, because the caller owns
/// the pyramid. `useInitialFlow` IS a field, because the reference pipeline's
/// own motion predictor turns it on even though its tracker configuration
/// leaves it off.
struct LKParams {
    int winWidth = 31;     ///< window width in pixels, > 2
    int winHeight = 31;    ///< window height in pixels, > 2
    /// Per level, clamped to [0, 100] as the reference clamps. At 0 no step is taken: a
    /// point's position is its starting estimate.
    int maxIterations = 20;
    float epsilon = 0.03f;       ///< converged when |delta| <= this, in pixels
    float minEigThreshold = 0.001f;  ///< IN THE REFERENCE'S UNITS; docs/ARCHITECTURE.md section 11

    /// Which level each keypoint enters the pyramid at. Defaults to
    /// the shipped behavior; nothing changes unless a caller asks for it.
    LKEntryLevel entryLevel = LKEntryLevel::Coarsest;

    /// @brief Start each point's search from the estimate already in `nextPts`
    /// instead of from `prevPts`. `cv::OPTFLOW_USE_INITIAL_FLOW`.
    ///
    /// **This is how a VIO frontend uses its IMU.** With a pose prediction the caller
    /// knows roughly where every feature went before the tracker runs; handing that
    /// over turns a search into a refinement. HybVIO does exactly this -- its
    /// `computeOpticalFlow` fills the output array from an odometry predictor and sets
    /// `cv::OPTFLOW_USE_INITIAL_FLOW` -- which is why the mode exists here at all.
    ///
    /// @note **`nextPts` becomes an INPUT as well as an output** when this is set, and
    /// is read in FULL-RESOLUTION frame coordinates, exactly as `prevPts` is.
    /// The tracker scales it into each level itself. An uninitialized `nextPts`
    /// under this flag is not a small error: it seeds every search from garbage.
    /// @note The window in the PREVIOUS frame is still anchored at `prevPts`. Only the
    /// starting estimate for the NEXT frame moves -- which is what the flag means
    /// in OpenCV and the only reading under which the residual is still the
    /// residual.
    /// @note **WHEN IT PAYS, AND IT DOES NOT ALWAYS.** This was measured against guess
    /// error on both architectures, and the answer is conditional on how far the
    /// frame moved:
    ///
    /// - **Small motion (5 px over a 1/2/2/2 ladder): a guess buys nothing.**
    /// 0.86x-1.13x on x86 and 0.89x-1.11x on the reference device, with the
    /// endpoint error identical in every arm. The coarsest level already starts
    /// 0.62 px from the answer, so there is nothing left to save.
    /// - **Large motion (24 px): a guess is decisive.** 3.7x on x86 and 5.2x on
    /// the device, and a guess wrong by 8 px still gives 3.5x and 4.1x.
    /// - **A guess wrong by MORE than the true motion is worse than no guess** --
    /// at 5 px of motion an 8 px error costs 10-11% and raises the iteration
    /// count from 2.148 to 2.372.
    ///
    /// So: seed this from a prediction you trust to within the frame's own
    /// motion. A prediction with more error than that is not a prediction.
    /// @note **The large-motion figures are NOT this flag's achievement and should not
    /// be read as one.** Without a guess at 24 px the tracker does not merely run
    /// slower -- it returns a mean endpoint error of 54.7 px while reporting
    /// `status = 1` for every point. A guess routes around that failure; it
    /// does not fix it, and a caller without an IMU still has it.
    bool useInitialFlow = false;

    /// @brief Reject a point whose level-0 residual exceeds this, by clearing `status`.
    /// **0 disables, which is the default.**
    ///
    /// **WHAT IT IS FOR.** A measurement found the tracker returning a mean endpoint error of
    /// 54.7 px on a 24 px translation while reporting `status = 1` for every point: past
    /// the pyramid's reach it does not fail, it answers confidently. `minEigThreshold`
    /// does not catch this -- the windows are well conditioned, they are simply matched
    /// to the wrong place.
    ///
    /// **THE UNITS ARE THE `err` ARRAY'S**, because it is the same number:
    /// `windowMeanAbsDiff` over the warped window, 0 for an identical match and 0.5 for
    /// an uncorrelated one. Measured on synthetic translation, good points sit at
    /// **0.0378 and below** and lost ones at **0.0792 and above** -- disjoint, with a
    /// factor of two of gap.
    ///
    /// @note **IT IS NOT FREE.** The comparison is free; computing the residual is not, and setting this makes it
    /// computed whether or not `err` was requested. Measured: `track` goes from
    /// 2.83 ms to 6.15 ms on x86 for a caller who was passing `err == nullptr` --
    /// **2.17x**. A caller who ALREADY requests `err` pays nothing extra, because
    /// that request costs the same 2.16x on its own.
    /// @note **It is a LOSS RULE, so it shortens tracks by construction, and that is
    /// not automatically a win.** The default is off. A value for a real sequence
    /// has to come from a measurement against track lifetime, not from the
    /// synthetic gap above, which is the easy case.
    float maxResidual = 0.0f;

    /// @brief The per-iteration arithmetic; see `LKArithmetic`. **`Double` by default**,
    /// the only form whose points are the same on every target.
    /// @note `Float` and `Fixed` are judged against `Double` on real frame pairs by
    /// `benchmark/lk_arith_accuracy.cpp`. The residual behind `err` and `maxResidual` is
    /// `double` in every form: it is computed once per point, only when asked for.
    LKArithmetic arithmetic = LKArithmetic::Double;
};

/// @brief One pyramid level's six planes: both frames, and the previous frame's
/// ternary derivative. **API TIER 2** -- the per-level input of
/// `cv::calcOpticalFlowPyrLK`'s role.
/// @note Views, not containers. All six must share the level's dimensions.
/// @note The derivative belongs to the PREVIOUS frame only. LK linearizes about
/// the previous frame, so the next frame's derivative is never formed --
/// which halves the derivative footprint against a naive reading of the
/// algorithm.
template <typename WordType>
struct LKLevel {
    BinMatConstView<WordType> prev;    ///< previous frame at this level, 1 bit/pixel
    BinMatConstView<WordType> next;    ///< next frame at this level, 1 bit/pixel
    BinMatConstView<WordType> dxMag;   ///< `dx.constMagnitude(0)`
    BinMatConstView<WordType> dxSign;  ///< `dx.constSign`; a set bit is NEGATIVE
    BinMatConstView<WordType> dyMag;   ///< `dy.constMagnitude(0)`
    BinMatConstView<WordType> dySign;  ///< `dy.constSign`

    /// Bits per pixel at this level -- one, by construction. `LKLevelN<N>` below
    /// is the same level at N, and the tracking body is written against this
    /// surface so that ONE body serves both (genericity in N is not paid
    /// for at N == 1).
    static constexpr size_t Bits = 1;

    /// The storage word type, so a body templated on the LEVEL can still name it.
    using Word = WordType;

    size_t width() const { return prev.width; }
    size_t height() const { return prev.height; }
};

/// @brief Names a level's containers into an LKLevel. **API TIER 2.**
/// @note The tracker's one container-shaped entry point, in the shape
/// ops/derivative.hpp and ops/covariance.hpp use: the container knows which
/// plane is magnitude and which is sign; the kernel does not.
template <typename WordType>
inline LKLevel<WordType> lkLevel(const BinMat<WordType>& prev, const BinMat<WordType>& next,
                                 const TernaryMat<WordType>& dx, const TernaryMat<WordType>& dy) {
    LKLevel<WordType> lv;
    lv.prev = prev.constView();
    lv.next = next.constView();
    lv.dxMag = dx.constMagnitude(0);
    lv.dxSign = dx.constSign();
    lv.dyMag = dy.constMagnitude(0);
    lv.dySign = dy.constSign();
    return lv;
}

/// @brief One pyramid level at **N bits per pixel**: both frames' bit-planes, and
/// the previous frame's N-bit signed derivative. The generic-N form of
/// `LKLevel`, which is this at `N == 1`. **API TIER 2.**
/// @note Views, not containers. All `4N + 2` planes must share the level's
/// dimensions.
/// @note `prev[i]` / `next[i]` are bit-plane `i`, **plane 0 being the LEAST
/// significant bit** -- QuantMat's own convention, unchanged. `dxMag[j]` is
/// magnitude plane `j` and `dxSign` is the shared sign plane, a set bit
/// meaning NEGATIVE.
/// @note The derivative of an N-bit level is N-bit: `I(x+1) - I(x-1)` over an
/// alphabet of `2^N` values lands in `[-(2^N - 1), 2^N - 1]`, which is
/// exactly `SignedQuantMat<N, WordType>`'s range. So one `N` describes the
/// whole level and there is no second depth parameter.
template <size_t N, typename WordType>
struct LKLevelN {
    static_assert(N >= 1 && N <= 7, "LKLevelN: N outside SignedQuantMat's supported range");

    /// Bits per pixel at this level. The tracker reads it to scale `minEigThreshold`.
    static constexpr size_t Bits = N;

    /// The storage word type, so a body templated on the LEVEL can still name it.
    using Word = WordType;

    BinMatConstView<WordType> prev[N];    ///< previous frame's planes, LSB first
    BinMatConstView<WordType> next[N];    ///< next frame's planes, LSB first
    BinMatConstView<WordType> dxMag[N];   ///< `dx.constMagnitude(j)`
    BinMatConstView<WordType> dxSign;     ///< `dx.constSign`; set bit is NEGATIVE
    BinMatConstView<WordType> dyMag[N];   ///< `dy.constMagnitude(j)`
    BinMatConstView<WordType> dySign;     ///< `dy.constSign`

    size_t width() const { return prev[0].width; }
    size_t height() const { return prev[0].height; }
};

/// @brief Names an N-bit level's containers into an LKLevelN. **API TIER 2.**
/// @note The generic-N counterpart of the `lkLevel` above, in the same shape: the
/// container knows which plane is which, the kernel does not.
template <size_t N, typename WordType>
inline LKLevelN<N, WordType> lkLevel(const QuantMat<N, WordType>& prev,
                                     const QuantMat<N, WordType>& next,
                                     const SignedQuantMat<N, WordType>& dx,
                                     const SignedQuantMat<N, WordType>& dy) {
    LKLevelN<N, WordType> lv;
    for (size_t i = 0; i < N; ++i) {
        lv.prev[i] = prev.constPlane(i);
        lv.next[i] = next.constPlane(i);
        lv.dxMag[i] = dx.constMagnitude(i);
        lv.dyMag[i] = dy.constMagnitude(i);
    }
    lv.dxSign = dx.constSign();
    lv.dySign = dy.constSign();
    return lv;
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
