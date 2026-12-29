#pragma once

/// @file lkNarrow.hpp
/// @brief The iteration in `float` and in integers (`LKArithmetic::Float` and `Fixed`),
/// for cores where `double` is software. **INTERNAL.** impl/lkPoint.hpp calls it in
/// place of its own `double` iteration.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/fpContract.hpp"
#include "../core/types.hpp"
#include "../ops/covariance.hpp"   // GradientCovariance
#include "../ops/opticalFlowTypes.hpp"
#include "lkArithmetic.hpp"
#include "lkContext.hpp"
#include "lkDiagnostics.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief `floor(v / 2^k)` for a signed `v`, without relying on how `>>` treats a
/// negative operand. **INTERNAL.**
inline long long floorShift(long long v, unsigned k) {
    return v >= 0 ? (v >> k) : ~((~v) >> k);
}

/// @brief `n / d` rounded to nearest, halves away from zero, for `d > 0`. **INTERNAL.**
/// Through the 32-bit divide every Cortex-M3 and later has in hardware when both
/// operands fit one; a 64-bit divide is a library call there.
inline long long roundDiv(long long n, long long d) {
    const long long half = d / 2;
    const long long m = n >= 0 ? n : -n;
    long long q;
    if (m <= 0x7FFFFFFFLL - half && d <= 0x7FFFFFFFLL)
        q = static_cast<long long>(static_cast<int32_t>(m + half) / static_cast<int32_t>(d));
    else
        q = (m + half) / d;
    return n >= 0 ? q : -q;
}

/// @brief `v` in pixels as a Q16 fixed-point integer, rounded to nearest, halves up.
/// **INTERNAL.** `v * 2^16` is exact, and the fraction `s - floor(s)` is exact wherever
/// it decides the result, so the comparison is the one rounding. `floor(v * 2^16 + 0.5f)`
/// would round the sum in `float` first, and comes out one unit high for half the floats
/// in [128, 256) px and for the float just below 2^-17.
inline long long toQ16(float v) {
    const float s = v * 65536.0f;
    const float f = std::floor(s);
    return static_cast<long long>(f) + (s - f >= 0.5f ? 1 : 0);
}

/// @brief Whether the `Float` or `Fixed` form's integers fit at an `N`-bit level with
/// this window (`LKArithmetic`'s bound). **INTERNAL.** A window's sums are at most
/// `M = w h (2^N - 1)^2` in magnitude, the right-hand side `|b| <= 2^15 M` in `Fixed`'s
/// units of 2^-14, so its numerator `8 (a12 b2 - a22 b1)` is below `2^19 M^2`: 64 bits
/// while `M < 2^22`. `Float` converts each sum through 32 bits: `M < 2^31`.
inline bool narrowFormFits(LKArithmetic arith, size_t bits, int winW, int winH) {
    const unsigned long long g = (1ULL << bits) - 1;
    const unsigned long long m = static_cast<unsigned long long>(winW) *
                                 static_cast<unsigned long long>(winH) * g * g;
    return m < (arith == LKArithmetic::Fixed ? (1ULL << 22) : (1ULL << 31));
}

/// @brief The eigenvalue gate for the `Float` and `Fixed` forms. **INTERNAL.**
/// @return true when the window is trackable: `det > 0` and the smaller eigenvalue
/// is at least `minEigLevel`, the threshold already in this level's raw units.
/// @note `det` is exact in 64-bit integers. The eigenvalue is `2 det / (S + sqrt(D))`,
/// the same number as `(S - sqrt(D)) / 2` and the form that keeps its precision in
/// `float`: the smaller eigenvalue of a well-conditioned window is a small
/// difference of two large numbers.
inline bool narrowGateAccepts(const GradientCovariance& a, long long det, float minEigLevel) {
    if (det <= 0) return false;
    const long long d = a.sumXX - a.sumYY;
    const float s = static_cast<float>(a.sumXX + a.sumYY);
    const float disc = static_cast<float>(d * d + 4 * a.sumXY * a.sumXY);
    const float minEig = 2.0f * static_cast<float>(det) / (s + std::sqrt(disc));
    return !(minEig < minEigLevel);
}

// THE NARROW FORMS ARE COMPILED WITHOUT FUSED MULTIPLY-ADDS (core/fpContract.hpp). The
// x86-64 baseline has no FMA and a Cortex-M does: a `float` form fused on the board and
// unfused on the host would give two sets of points, and the board could not be held to
// the host. Only this function, so nothing else in the tracker changes. (The Double
// form's results have matched the host on the M7 bit for bit with contraction on.)
BINCV_FP_CONTRACT_OFF_BEGIN

/// @brief `trackOnePoint`'s iterations in the `Float` or `Fixed` form, for a window
/// that passed the eigenvalue gate. **INTERNAL.** The same loop as the `Double` form's
/// -- loss rule 3, the two stopping tests and the oscillation back-off, in the same
/// order -- spelled in `float` or in integers. `trackOnePoint` does what comes before
/// (staging, the covariance, the gate) and after (the final pass) for every form.
/// @param det The covariance's determinant, exact.
/// `inRange` is cleared where loss rule 3 stopped the loop.
template <LKArithmetic Arith, typename Sums>
inline void trackIterationsNarrow(const GradientCovariance& a, long long det,
                                  const LKContext& c, size_t li, size_t p, bool finest,
                                  float prevX, float prevY, long long levelWidth,
                                  long long levelHeight, Sums& sums, bool& inRange) {
    static_assert(Arith != LKArithmetic::Double, "the Double form is trackOnePoint's own");

    if constexpr (Arith == LKArithmetic::Float) {
        const float a11 = static_cast<float>(a.sumXX);
        const float a22 = static_cast<float>(a.sumYY);
        const float a12 = static_cast<float>(a.sumXY);
        // The central-difference factor of 2 over the determinant: one division per
        // point and level, a multiply per component per iteration.
        const float k = 2.0f / static_cast<float>(det);
        float nextX = c.nextPts[p].x - c.halfWinX;
        float nextY = c.nextPts[p].y - c.halfWinY;
        float prevDeltaX = 0.0f;
        float prevDeltaY = 0.0f;
        for (int it = 0; it < c.maxIterations; ++it) {
            countIteration(li, p);
            // LOSS RULE 3 -- the estimate walked out of range mid-iteration.
            if (originOutOfRange(floorToLL(nextX), floorToLL(nextY), c, levelWidth,
                                 levelHeight)) {
                if (finest) c.status[p] = 0;
                inRange = false;
                break;
            }
            // Measured from `prevX`, as the Double form is (see there). Loss rules 1
            // and 3 bound both positions to the level, so the taps fit 32 bits.
            const float offX = nextX - prevX;
            const float offY = nextY - prevY;
            const int32_t tapX = static_cast<int32_t>(std::floor(offX));
            const int32_t tapY = static_cast<int32_t>(std::floor(offY));
            const float fx = offX - static_cast<float>(tapX);
            const float fy = offY - static_cast<float>(tapY);
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            TapSums sumsX;
            TapSums sumsY;
            sums.getShared(tapX, tapY, sumsX, sumsY);
            // A window's sums fit 32 bits (`narrowFormFits`, checked per level), and a
            // 32-bit conversion is one instruction where a 64-bit one is a call.
#define BINCV_LK_COMBINE_FLOAT(t)                                     \
    (w00 * static_cast<float>(static_cast<int32_t>((t).t00)) +        \
     w01 * static_cast<float>(static_cast<int32_t>((t).t01)) +        \
     w10 * static_cast<float>(static_cast<int32_t>((t).t10)) +        \
     w11 * static_cast<float>(static_cast<int32_t>((t).t11)) -        \
     static_cast<float>(static_cast<int32_t>((t).self)))
            const float b1 = BINCV_LK_COMBINE_FLOAT(sumsX);
            const float b2 = BINCV_LK_COMBINE_FLOAT(sumsY);
#undef BINCV_LK_COMBINE_FLOAT
            const float deltaX = k * (a12 * b2 - a22 * b1);
            const float deltaY = k * (a12 * b1 - a11 * b2);

            nextX += deltaX;
            nextY += deltaY;
            c.nextPts[p].x = nextX + c.halfWinX;
            c.nextPts[p].y = nextY + c.halfWinY;

            // TERMINATION 1 -- converged.
            if (deltaX * deltaX + deltaY * deltaY <= c.eps2F) break;
            // TERMINATION 2 -- oscillation; back off by half a step and stop.
            if (it > 0 && std::fabs(deltaX + prevDeltaX) < 0.01f &&
                std::fabs(deltaY + prevDeltaY) < 0.01f) {
                c.nextPts[p].x -= deltaX * 0.5f;
                c.nextPts[p].y -= deltaY * 0.5f;
                break;
            }
            prevDeltaX = deltaX;
            prevDeltaY = deltaY;
        }
    } else {
        // Q16: the window origin as `(base + d) / 2^16` px, `base` from `prevX` and `d`
        // the displacement the iterations move. Q14: OpenCV's bilinear weights.
        constexpr unsigned kQ = 16;
        constexpr long long kW = 1LL << 14;
        const long long baseX = toQ16(prevX);
        const long long baseY = toQ16(prevY);
        long long dX = toQ16(c.nextPts[p].x - c.halfWinX) - baseX;
        long long dY = toQ16(c.nextPts[p].y - c.halfWinY) - baseY;
        long long prevStepX = 0;
        long long prevStepY = 0;
        bool moved = false;
        for (int it = 0; it < c.maxIterations; ++it) {
            countIteration(li, p);
            // LOSS RULE 3 -- the estimate walked out of range mid-iteration.
            if (originOutOfRange(floorShift(baseX + dX, kQ), floorShift(baseY + dY, kQ), c,
                                 levelWidth, levelHeight)) {
                if (finest) c.status[p] = 0;
                inRange = false;
                break;
            }
            const long long tapX = floorShift(dX, kQ);
            const long long tapY = floorShift(dY, kQ);
            // The fraction to Q14, rounded: 0 .. 2^14 inclusive.
            const long long fx = ((dX - tapX * (1LL << kQ)) + 2) >> 2;
            const long long fy = ((dY - tapY * (1LL << kQ)) + 2) >> 2;
            // OpenCV's tracker's weights, `cvRound((1 - a)(1 - b) 2^14)` and so on with
            // the fourth the remainder, here rounded twice: the fraction to Q14 above,
            // then each product. Products fit 32 bits.
            const int32_t w00 = static_cast<int32_t>(((kW - fx) * (kW - fy) + (kW >> 1)) >> 14);
            const int32_t w01 = static_cast<int32_t>((fx * (kW - fy) + (kW >> 1)) >> 14);
            const int32_t w10 = static_cast<int32_t>(((kW - fx) * fy + (kW >> 1)) >> 14);
            const int32_t w11 = static_cast<int32_t>(kW) - w00 - w01 - w10;

            TapSums sumsX;
            TapSums sumsY;
            sums.getShared(tapX, tapY, sumsX, sumsY);
            // `b` in units of 2^-14, exact.
            const auto combine = [&](const TapSums& t) {
                return static_cast<long long>(w00) * t.t00 + static_cast<long long>(w01) * t.t01 +
                       static_cast<long long>(w10) * t.t10 + static_cast<long long>(w11) * t.t11 -
                       t.self * kW;
            };
            const long long b1 = combine(sumsX);
            const long long b2 = combine(sumsY);
            // delta = 2 (A^-1 b) in pixels; in Q16 that is 2 * 2^16 / 2^14 = 8 times the
            // integer quotient, rounded once.
            const long long stepX = roundDiv(8 * (a.sumXY * b2 - a.sumYY * b1), det);
            const long long stepY = roundDiv(8 * (a.sumXY * b1 - a.sumXX * b2), det);
            dX += stepX;
            dY += stepY;
            moved = true;

            // TERMINATION 1 -- converged: |step|^2 <= eps^2, in units of 2^-32 px^2.
            // A step of 2^30 (16,384 px) is not converged, and squaring it overflows.
            constexpr long long kBig = 1LL << 30;
            if (stepX > -kBig && stepX < kBig && stepY > -kBig && stepY < kBig &&
                stepX * stepX + stepY * stepY <= c.eps2Q32)
                break;
            // TERMINATION 2 -- oscillation: |step + previous| < 0.01 px is <= 655 in Q16.
            if (it > 0) {
                const long long sx = stepX + prevStepX;
                const long long sy = stepY + prevStepY;
                if (sx >= -655 && sx <= 655 && sy >= -655 && sy <= 655) {
                    dX -= stepX / 2;
                    dY -= stepY / 2;
                    break;
                }
            }
            prevStepX = stepX;
            prevStepY = stepY;
        }
        // One conversion per point and level, written once: nothing reads `nextPts[p]`
        // inside the loop, and a point that never moved keeps its seed exactly.
        if (moved) {
            c.nextPts[p].x = static_cast<float>(baseX + dX) * (1.0f / 65536.0f) + c.halfWinX;
            c.nextPts[p].y = static_cast<float>(baseY + dY) * (1.0f / 65536.0f) + c.halfWinY;
        }
    }
}

BINCV_FP_CONTRACT_OFF_END

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
