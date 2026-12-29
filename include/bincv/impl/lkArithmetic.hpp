#pragma once

/// @file lkArithmetic.hpp
/// @brief The tracker's scalar arithmetic: the units, the conversions between integers
/// and floating point, and the ten sums' combination by the bilinear weights.
/// **INTERNAL.** No loop and no plane, so the CUDA tracker calls these too; sparse
/// stereo and block matching share `floorToLL`.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "lkConfig.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief The factor the raw `[-1, 0, 1]` tap needs to become a central
/// difference. docs/ARCHITECTURE.md section 11 derives it (Units).
constexpr double kCentralDifferenceScale = 2.0;

/// @brief binCV's integer minimum eigenvalue, in the units the reference's
/// `minEigThreshold` is quoted in: `(16*255)^2 / 2^20`.
/// @note Written as the quotient of the two integers it comes from, so that a
/// reader can check the derivation rather than recognize 15.875244140625.
constexpr double kReferenceMinEigScale = (16.0 * 255.0) * (16.0 * 255.0) / 1048576.0;

/// @brief `kReferenceMinEigScale` at an arbitrary bit depth.
/// @param bits Bits per pixel at the level, `>= 1`.
///
/// **THIS IS WHAT KEEPS `minEigThreshold` MEANING THE SAME THING AT EVERY N, AND
/// WITHOUT IT AN ACCURACY CURVE ACROSS N WOULD COMPARE DIFFERENT POINT SETS.** The
/// one-bit constant fixes binCV's full-scale intensity at 1 because a bit is the
/// whole alphabet; at N bits the alphabet runs `[0, 2^N - 1]` and the SAME
/// physical intensity is now `2^N - 1` LSBs rather than 1. The reference's
/// `ixval = 16 * 255 * Ix` is quoted per unit of ITS full scale, so the conversion
/// is `16 * 255 / (2^N - 1)` per binCV LSB, squared because `A11` is a sum of
/// squares, and divided by `2^20` exactly as before.
///
/// Getting this wrong is not a small error and it is not a visible one: an N-bit
/// level's `sumXX` is roughly `(2^N - 1)^2` times a 1-bit level's for the same
/// image content, so holding the 1-bit constant would raise the effective
/// rejection threshold by that factor -- 225x at N = 4 -- and REJECT MORE POINTS
/// AT HIGHER N. The accuracy curve would then be measured over a different (and
/// progressively better-conditioned) subset at every depth, which would make deeper
/// levels look better for a reason that has nothing to do with their depth.
/// @note BINCV_HOST_DEVICE, and still constexpr: two divisions and two multiplies
/// over one integer, no memory and no traversal. The CUDA tracker scales its
/// `minEigThreshold` with THIS function rather than a device restatement of
/// it, so the depth conversion has one definition -- a second copy that
/// drifted would reject a different set of keypoints on each backend and
/// still look like a correct answer.
BINCV_HOST_DEVICE constexpr double referenceMinEigScale(size_t bits) {
    return (16.0 * 255.0 / static_cast<double>((size_t{1} << bits) - 1)) *
           (16.0 * 255.0 / static_cast<double>((size_t{1} << bits) - 1)) / 1048576.0;
}

// The generic form must reproduce the derived 1-bit constant exactly, not nearly:
// both are the same expression with the same operands at bits == 1.
static_assert(referenceMinEigScale(1) == kReferenceMinEigScale,
              "referenceMinEigScale(1) must be kReferenceMinEigScale");

/// @brief `floor(a / b)` for integers with `b > 0`, rounding toward MINUS
/// infinity.
/// @note C++ integer division truncates toward zero, which for a negative
/// numerator is one word off in the tap extraction below -- and off by one
/// WORD, i.e. up to 64 pixels, not off by one pixel. Spelled out rather than
/// written inline for that reason.
/// @note BINCV_HOST_DEVICE, with ReplicatedShiftedRow below it. Two integers in,
/// one out, no memory and no traversal -- and it is the arithmetic a device
/// tap extraction is most able to get subtly wrong, which is the argument for
/// sharing it rather than restating it.
BINCV_HOST_DEVICE inline long long floorDiv(long long a, long long b) {
    const long long q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

#if BINCV_LK_NARROW_CONVERT
/// @brief Select the narrowed conversions (BINCV_LK_NARROW_CONVERT). **INTERNAL, and not
/// a tuning knob.** On by default where they are compiled; the tests and the board flip
/// it to hold the two to identical output and to time both. A plain `bool`, so not
/// thread-safe to flip while tracking.
BINCV_ARM_SWITCH(lkNarrowConvertEnabled, BINCV_LK_NARROW_CONVERT_DEFAULT != 0)
#endif

/// @brief `double(v)`, through a 32-bit conversion where `v` fits one and the narrowed
/// conversions are selected. **INTERNAL.** Every 32-bit integer is exact in a double, so
/// the two routes give the same value bit for bit.
BINCV_HOST_DEVICE inline double exactToDouble(long long v) {
#if BINCV_LK_NARROW_CONVERT
    if (lkNarrowConvertEnabled() && v >= -2147483647LL - 1 && v <= 2147483647LL)
        return static_cast<double>(static_cast<int32_t>(v));
#endif
    return static_cast<double>(v);
}

/// @brief `long long(floor(v))`, likewise. **INTERNAL.** An integral `floor` inside the
/// 32-bit range converts to the same integer either way; anything else, a NaN included,
/// takes the 64-bit conversion it always took.
template <typename Real>
BINCV_HOST_DEVICE BINCV_LK_ALWAYS_INLINE long long floorToInteger(Real v) {
    const Real f = std::floor(v);
#if BINCV_LK_NARROW_CONVERT
    if (lkNarrowConvertEnabled() && f >= static_cast<Real>(-2147483648.0) &&
        f < static_cast<Real>(2147483648.0))
        return static_cast<int32_t>(f);
#endif
    return static_cast<long long>(f);
}

/// @brief The five integer sums one gradient component's residual needs.
/// @note `sum(T * Ix)` for each of the four tap planes, and `sum(I * Ix)` for the
/// previous frame. The four bilinear weights combine them ONCE per window --
/// see the residual identity in docs/ARCHITECTURE.md section 11.
struct TapSums {
    long long t00 = 0;
    long long t01 = 0;
    long long t10 = 0;
    long long t11 = 0;
    long long self = 0;

    /// @brief `w00*t00 + w01*t01 + w10*t10 + w11*t11 - self`.
    /// @note BINCV_HOST_DEVICE. Five integers and four weights in, one double out.
    /// It is shared rather than restated because this is where the residual
    /// identity's four multiplies and four adds happen IN A FIXED ORDER, and
    /// the device tracker's bit-exactness against the host rests on that order
    /// being the same expression rather than the same intent. (Both sides are
    /// compiled without FMA contraction; see the CUDA backend's header.)
    BINCV_HOST_DEVICE BINCV_LK_ALWAYS_INLINE double combine(double w00, double w01, double w10,
                                                            double w11) const {
        return w00 * exactToDouble(t00) + w01 * exactToDouble(t01) +
               w10 * exactToDouble(t10) + w11 * exactToDouble(t11) - exactToDouble(self);
    }
};

/// @brief `TapSums`' terms as an index: the four taps in member order, then `self`.
/// **INTERNAL.** A term's bit, `1u << t`, is how `residualSums` is told which sums
/// its caller already has.
inline long long& tapSumsTerm(TapSums& s, size_t t) {
    switch (t) {
        case 0: return s.t00;
        case 1: return s.t01;
        case 2: return s.t10;
        case 3: return s.t11;
        default: return s.self;
    }
}
constexpr unsigned kSelfTerm = 1u << 4;

/// @brief `floor(v)` as a `long long`, for a value already known to be finite and
/// within the frame's range.
/// @note BINCV_HOST_DEVICE. One float in, one integer out, no memory and no
/// traversal -- and it is what turns a keypoint's sub-pixel position into a
/// window ANCHOR, so a second copy would not round differently, it would
/// select a different window and therefore a different cost for every
/// candidate in the search. The CUDA sparse-stereo and block-matching
/// kernels call this one.
BINCV_HOST_DEVICE inline long long floorToLL(float v) {
    return floorToInteger(v);
}

/// @brief Whether a coordinate is one a window can be anchored at: within 2^24 pixels of
/// zero, so false for a NaN or an infinity. **INTERNAL.**
/// @note The sparse matchers' one rule for coordinates a caller passes in. Converting any
/// other `float` to an integer can be undefined, and no frame has such a pixel, so a point
/// with one is lost: `status` (or `valid`) is 0.
/// @note Compared as bits, the sign shifted out: a float comparison reaches a branch on a
/// Cortex-M7 only through the FPU's flags, and cost sparse stereo's refinement 1%.
BINCV_HOST_DEVICE inline bool coordinateUsable(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits << 1) <= (0x4B800000u << 1);  // 2^24
}
BINCV_HOST_DEVICE inline bool pointUsable(Point2f p) {
    return coordinateUsable(p.x) && coordinateUsable(p.y);
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
