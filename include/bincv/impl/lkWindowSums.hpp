#pragma once

/// @file lkWindowSums.hpp
/// @brief The tracker's window sums, all exact integers: the ten of the residual's
/// right-hand side, the three of the 2x2 matrix, and the mean absolute residual behind
/// `err`. **INTERNAL.**
///
/// The portable arms are here, with the choice between them and the NEON
/// (impl/lkSumsNeon.hpp) and window-count (impl/lkWindowCount.hpp) ones. Every arm
/// gives the same integers. The AVX2 arm sums eight windows at once and is reached
/// through impl/lkTrackBatch.hpp instead.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "../ops/covariance.hpp"
#include "../ops/opticalFlowTypes.hpp"
#include "../ops/reduce.hpp"
#include "lkArithmetic.hpp"
#include "lkConfig.hpp"
#include "lkSumsNeon.hpp"
#include "lkWindow.hpp"
#include "lkWindowCount.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief `sum over the window of M(z) * Ix(z)` for a ternary derivative, from two
/// popcounts. **INTERNAL.**
/// @return `popcount(mag & M) - 2 * popcount(mag & M & sign)`, i.e. the count of
/// agreeing pixels minus the count of opposing ones.
/// @note The `total - 2*set` spelling rather than
/// `popcount(mag & M & ~sign) - popcount(mag & M & sign)`: one popcount
/// cheaper on a target where the popcount is the expensive operation,
/// and it never forms `~sign`, which would set every padding bit of a
/// trailing word. The same argument as `impl::splitRowRegion`'s.
template <typename WordType>
inline long long signedMaskedSum(WordType mag, WordType sign, WordType m) {
    const WordType both = static_cast<WordType>(mag & m);
    const long long total = static_cast<long long>(popcountWord<WordType>(both));
    const long long opposing =
        static_cast<long long>(popcountWord<WordType>(static_cast<WordType>(both & sign)));
    return total - 2 * opposing;
}

/// @brief `sum over the window of V(z) * G(z)` for an N-bit value `V` against an
/// N-bit SIGN-MAGNITUDE gradient `G`, from `2N^2` popcounts. **INTERNAL.**
/// @param maskedMag The gradient's N magnitude plane words, ALREADY masked to the
/// region -- masked once by the caller rather than `N^2` times here.
/// @param sign The gradient's sign plane word, unmasked: it is only ever ANDed
/// with an already-masked magnitude.
/// @param val The value's N plane words, LSB first.
///
/// `V = sum_i 2^i V_i` and `G = +/- sum_j 2^j M_j`, so
///
/// sum V*G = sum_{i,j} 2^(i+j) * [ popcount(V_i & M_j) - 2*popcount(V_i & M_j & S) ]
///
/// -- the same `total - 2*set` spelling `signedMaskedSum` uses, for the same two
/// reasons (one popcount cheaper than forming both halves, and it never forms
/// `~sign`, which would set every padding bit of a trailing word). This is
/// the generalization of `signedMaskedSum`, which it reduces to exactly at N = 1.
///
/// @note The weight is a MULTIPLY, not a shift. `(total - 2*opposing)` is signed
/// and routinely negative, and left-shifting a negative value is undefined
/// before C++20. ops/covariance.hpp's `combineBitSlicedPairs` multiplies by
/// `int64_t(1) << (i + j)` for the same reason.
/// @note One accumulator, not `N^2` of them. The per-(i,j) counts are weighted and
/// folded immediately, so the register footprint does NOT grow with N and
/// the O(N^2)-per-row accumulator concern -- which is about
/// `BitSlicedPairCounts<N>` in ops/covariance.hpp -- does not arise here.
/// @note The plane operands are POINTERS, not array references, so a caller holding
/// them in a staged buffer or a tap cache passes them IN PLACE (see
/// `RowOperands`). Array arguments decay, so every existing call site is
/// unchanged; `N` was already explicit at all of them.
/// @tparam UseNeon False forces the portable scalar path even where NEON exists.
/// That is not a tuning knob: it is how the vector path is held to
/// BIT-EXACTNESS, by giving the benchmark and the tests both spellings to
/// compare on the same machine.
template <size_t N, typename WordType, bool UseNeon = true>
inline long long slicedSignedSum(const WordType* maskedMag, WordType sign,
                                 const WordType* val) {
#if defined(BINCV_HAVE_NEON)
    if constexpr (UseNeon) {
    // ===================================================================
    // NEON: THE PLANE-PAIR POPCOUNTS BATCHED INTO LANES.
    //
    // This is the bulk-only reduction rule's reservation being cashed in.
    // aarch64 has NO SCALAR POPCOUNT: `CNT` lives in the vector registers, so
    // every scalar `popcountWord` pays `fmov` in and `fmov` out. This call issues
    // `2N^2` of them -- EIGHT at N = 2, the depth three of four levels of the
    // adopted 1/2/2/2 ladder run at. Batching the four plane pairs into
    // lanes crosses the register domain ONCE, at the horizontal add, instead of
    // eight times.
    //
    // The bulk-only rule forbade a per-word popcount in the public API precisely
    // so that the reductions would be shaped to allow this; nothing here would be
    // possible if
    // callers had been handed `popcountWord`.
    //
    // BIT-EXACT: the same integers, weighted the same way. The scalar path below
    // is the portable one AND the equality oracle, and
    // tests/test_opticalflow.cpp compares them.
    //
    // N == 2 only. At N == 1 there are two popcounts and nothing to batch; above
    // 2 the pair count is not a multiple of the lane count and the scalar path is
    // clearer than the packing would be.
    if constexpr (N == 2 && sizeof(WordType) == 4) {
        // The four ordered plane pairs (i, j), weights 2^(i+j) = 1, 2, 2, 4.
        const uint32_t both[4] = {
            static_cast<uint32_t>(val[0] & maskedMag[0]),
            static_cast<uint32_t>(val[1] & maskedMag[0]),
            static_cast<uint32_t>(val[0] & maskedMag[1]),
            static_cast<uint32_t>(val[1] & maskedMag[1])};
        const uint32x4_t vb = vld1q_u32(both);
        const uint32x4_t vs = vandq_u32(vb, vdupq_n_u32(static_cast<uint32_t>(sign)));
        // CNT is per byte; two pairwise widenings give one count per 32-bit lane.
        const uint32x4_t cTotal =
            vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u32(vb))));
        const uint32x4_t cOpp =
            vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u32(vs))));
        // total - 2*opposing, per lane, then weighted and reduced ONCE.
        const int32x4_t diff = vsubq_s32(vreinterpretq_s32_u32(cTotal),
                                         vshlq_n_s32(vreinterpretq_s32_u32(cOpp), 1));
        const int32_t w[4] = {1, 2, 2, 4};
        return static_cast<long long>(vaddvq_s32(vmulq_s32(diff, vld1q_s32(w))));
    }
    }
#endif
    long long acc = 0;
    for (size_t j = 0; j < N; ++j) {
        for (size_t i = 0; i < N; ++i) {
            const WordType both = static_cast<WordType>(val[i] & maskedMag[j]);
            const long long total = static_cast<long long>(popcountWord<WordType>(both));
            const long long opposing =
                static_cast<long long>(popcountWord<WordType>(static_cast<WordType>(both & sign)));
            acc += (total - 2 * opposing) * (1LL << (i + j));
        }
    }
    return acc;
}

/// @brief The right-hand side `b = sum(diff * grad)` of the normal equations, as
/// ten exact integers. **INTERNAL, and the heart of the file.**
/// @param lv The level's six planes.
/// @param r The window, already clipped to the level (impl::clipRegion).
/// @param tapX, tapY The INTEGER part of the displacement, in pixels.
/// @param sumsX, sumsY Out: the five sums for each gradient component.
/// @note One traversal, four tap words and one previous-frame word per word index,
/// twenty popcounts per word. Nothing float is touched inside the loop.
template <typename WordType>
BINCV_LK_ALWAYS_INLINE void residualSums(const LKLevel<WordType>& lv,
                                         const RegionWords<WordType>& r,
                                         long long tapX, long long tapY, TapSums& sumsX, TapSums& sumsY,
                         const StagedWindow<1, WordType>* = nullptr,
                         TapCache<1, WordType>* = nullptr, bool = false) {
    for (size_t y = r.y0; y < r.y1; ++y) {
        const WordType* mx = lv.dxMag.row(y);
        const WordType* sx = lv.dxSign.row(y);
        const WordType* my = lv.dyMag.row(y);
        const WordType* sy = lv.dySign.row(y);
        const WordType* ip = lv.prev.row(y);

        const long long srcY = static_cast<long long>(y) + tapY;
        const ReplicatedShiftedRow<WordType> row0 = displacedRow<WordType>(lv.next, srcY, tapX);
        const ReplicatedShiftedRow<WordType> row0s =
            displacedRow<WordType>(lv.next, srcY, tapX + 1);
        const ReplicatedShiftedRow<WordType> row1 =
            displacedRow<WordType>(lv.next, srcY + 1, tapX);
        const ReplicatedShiftedRow<WordType> row1s =
            displacedRow<WordType>(lv.next, srcY + 1, tapX + 1);

        // Per-row partial sums, for the reason ops/reduce.hpp's row bodies return
        // one: a single accumulator across every row of a window is one serialized
        // dependency chain through the popcount latency.
        TapSums rowX;
        TapSums rowY;
        visitRowWords<WordType>(r, [&](size_t i, WordType mask) {
            const WordType t00 = row0.word(i);
            const WordType t01 = row0s.word(i);
            const WordType t10 = row1.word(i);
            const WordType t11 = row1s.word(i);

            const WordType magX = static_cast<WordType>(mx[i] & mask);
            const WordType signX = sx[i];
            rowX.t00 += signedMaskedSum<WordType>(magX, signX, t00);
            rowX.t01 += signedMaskedSum<WordType>(magX, signX, t01);
            rowX.t10 += signedMaskedSum<WordType>(magX, signX, t10);
            rowX.t11 += signedMaskedSum<WordType>(magX, signX, t11);
            rowX.self += signedMaskedSum<WordType>(magX, signX, ip[i]);

            const WordType magY = static_cast<WordType>(my[i] & mask);
            const WordType signY = sy[i];
            rowY.t00 += signedMaskedSum<WordType>(magY, signY, t00);
            rowY.t01 += signedMaskedSum<WordType>(magY, signY, t01);
            rowY.t10 += signedMaskedSum<WordType>(magY, signY, t10);
            rowY.t11 += signedMaskedSum<WordType>(magY, signY, t11);
            rowY.self += signedMaskedSum<WordType>(magY, signY, ip[i]);
        });
        sumsX.t00 += rowX.t00; sumsX.t01 += rowX.t01; sumsX.t10 += rowX.t10;
        sumsX.t11 += rowX.t11; sumsX.self += rowX.self;
        sumsY.t00 += rowY.t00; sumsY.t01 += rowY.t01; sumsY.t10 += rowY.t10;
        sumsY.t11 += rowY.t11; sumsY.self += rowY.self;
    }
}

/// @brief Force `stagedCovariance`'s scalar arm, for the tests. **INTERNAL, and not
/// a tuning knob.** The NEON arm and the scalar loop are two spellings of the same
/// popcounts; this is what lets a test run both on the same window and compare, as
/// `lkBatchEnabled` does for the AVX2 batch. A plain `bool`, so not thread-safe to
/// flip while tracking -- tests flip it between calls.
BINCV_ARM_SWITCH(lkCovarianceNeonEnabled, true)

/// @brief The 2x2 covariance from the ALREADY-STAGED window. **INTERNAL**.
///
/// **`levelCovariance` WALKS THE SAME WINDOW `stageWindow` HAS JUST FINISHED WALKING.**
/// The staged buffer holds `magX`, `magY`, `signX`, `signY` per row — which is exactly
/// and only what the covariance reads — so the second traversal of the level's planes
/// is pure repetition. The covariance measured
/// **27.5% of `track` on the reference device**; this removes its memory traffic
/// entirely and leaves the arithmetic reading a ~2 KB stack buffer.
///
/// **BIT-EXACT, AND THE REASON IS THAT POPCOUNTS DO NOT CARE WHERE A BIT SITS.** The
/// staged word is the region extracted to bit 0 and masked; `bitSlicedPairRowRegion`
/// reads it in place under `visitRowWords`' mask. Every operand is shifted by the same
/// amount, so every `popcount(a & b)` is the same integer. The sign words are unmasked
/// in both spellings and only ever ANDed with a masked product.
///
/// @param rows `region.y1 - region.y0`. A staged window is one word wide by
/// construction, so this is one word per row and no `visitRowWords` at all.
/// @note The NEON arm is switchable off through `lkCovarianceNeonEnabled`, for the
/// reason every vector arm in the library is: the scalar loop below is the
/// oracle, and a test on aarch64 compares the two on the same window.
template <size_t N, typename WordType>
inline GradientCovariance stagedCovariance(const StagedWindow<N, WordType>& s, size_t rows) {
    BitSlicedPairCounts<N> total;
#if defined(BINCV_HAVE_NEON)
    if constexpr ((N == 1 || N == 2) && sizeof(WordType) == 4) {
        if (lkCovarianceNeonEnabled()) {
            // The lane kernel, on the staged buffer: the counts stay in lanes to the end
            // of the window and the register domain is crossed once per point per level.
            const auto counts = [](uint32x4_t v) {
                return vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u32(v))));
            };
            uint32x4_t accA = vdupq_n_u32(0), accB = vdupq_n_u32(0);
            uint32x4_t accC = vdupq_n_u32(0), accD = vdupq_n_u32(0);
            for (size_t i = 0; i < rows; ++i) {
                const uint32_t sel = static_cast<uint32_t>(s.signX[i] ^ s.signY[i]);
                if constexpr (N == 1) {
                    const uint32_t ax = static_cast<uint32_t>(s.magX[i][0]);
                    const uint32_t ay = static_cast<uint32_t>(s.magY[i][0]);
                    const uint32_t lanes[4] = {ax, ay, ax & ay,
                                               static_cast<uint32_t>(ax & ay & sel)};
                    accA = vaddq_u32(accA, counts(vld1q_u32(lanes)));
                } else {
                    const uint32_t base[4] = {static_cast<uint32_t>(s.magX[i][0]),
                                              static_cast<uint32_t>(s.magX[i][1]),
                                              static_cast<uint32_t>(s.magY[i][0]),
                                              static_cast<uint32_t>(s.magY[i][1])};
                    const uint32x4_t v = vld1q_u32(base);
                    accA = vaddq_u32(accA, counts(v));
                    accB = vaddq_u32(accB, counts(vandq_u32(v, vextq_u32(v, v, 1))));
                    const uint32x4_t cross =
                        vandq_u32(vzip1q_u32(v, v),
                                  vcombine_u32(vget_high_u32(v), vget_high_u32(v)));
                    accC = vaddq_u32(accC, counts(cross));
                    accD = vaddq_u32(accD, counts(vandq_u32(cross, vdupq_n_u32(sel))));
                }
            }
            if constexpr (N == 1) {
                total.xx[0][0] = vgetq_lane_u32(accA, 0);
                total.yy[0][0] = vgetq_lane_u32(accA, 1);
                total.xyTotal[0][0] = vgetq_lane_u32(accA, 2);
                total.xySet[0][0] = vgetq_lane_u32(accA, 3);
            } else {
                total.xx[0][0] = vgetq_lane_u32(accA, 0);
                total.xx[1][1] = vgetq_lane_u32(accA, 1);
                total.yy[0][0] = vgetq_lane_u32(accA, 2);
                total.yy[1][1] = vgetq_lane_u32(accA, 3);
                total.xx[0][1] = vgetq_lane_u32(accB, 0);
                total.yy[0][1] = vgetq_lane_u32(accB, 2);
                total.xyTotal[0][0] = vgetq_lane_u32(accC, 0);
                total.xyTotal[0][1] = vgetq_lane_u32(accC, 1);
                total.xyTotal[1][0] = vgetq_lane_u32(accC, 2);
                total.xyTotal[1][1] = vgetq_lane_u32(accC, 3);
                total.xySet[0][0] = vgetq_lane_u32(accD, 0);
                total.xySet[0][1] = vgetq_lane_u32(accD, 1);
                total.xySet[1][0] = vgetq_lane_u32(accD, 2);
                total.xySet[1][1] = vgetq_lane_u32(accD, 3);
            }
            return combineBitSlicedPairs<N>(total);
        }
    }
#endif
#if BINCV_LK_WINDOW_COUNT
    if constexpr (sizeof(WordType) == 4) {
        if (lkWindowCountEnabled()) return stagedCovarianceWindowCount<N, WordType>(s, rows);
    }
#endif
    for (size_t i = 0; i < rows; ++i) {
        const WordType selector = static_cast<WordType>(s.signX[i] ^ s.signY[i]);
        for (size_t a = 0; a < N; ++a) {
            for (size_t b = a; b < N; ++b) {
                total.xx[a][b] += popcountWord<WordType>(
                    static_cast<WordType>(s.magX[i][a] & s.magX[i][b]));
                total.yy[a][b] += popcountWord<WordType>(
                    static_cast<WordType>(s.magY[i][a] & s.magY[i][b]));
            }
        }
        for (size_t a = 0; a < N; ++a) {
            for (size_t b = 0; b < N; ++b) {
                const WordType both =
                    static_cast<WordType>(s.magX[i][a] & s.magY[i][b]);
                total.xyTotal[a][b] += popcountWord<WordType>(both);
                total.xySet[a][b] +=
                    popcountWord<WordType>(static_cast<WordType>(both & selector));
            }
        }
    }
    return combineBitSlicedPairs<N>(total);
}

/// @brief `residualSums` for a region that fits in ONE word. **INTERNAL.**
/// @note See `alignedResidualSumsNeon1Impl` for why `Staged` is compile-time.
template <size_t N, typename WordType, bool UseNeon, bool Staged>
inline void alignedResidualSumsImpl(const LKLevelN<N, WordType>& lv,
                                    const RegionWords<WordType>& r, long long tapX,
                                    long long tapY, TapSums& sumsX, TapSums& sumsY,
                                    const StagedWindow<N, WordType>* staged,
                                    TapCache<N, WordType>* taps) {
    RowReader<N, WordType, Staged> rd(lv, r, tapX, tapY, staged, taps);
    RowOperands<N, WordType> o;
    for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) {
        rd.load(y, i, o);
        // the taps are stored `[plane][tap]` for the NEON kernels' sake, and
        // `slicedSignedSum` wants a value's N planes contiguous -- so this path
        // transposes the 4xN block once a row. It is the generic fallback (the shipped
        // 1/2/2/2 ladder at `uint32_t` takes the NEON kernels or the AVX2 batch), and
        // 4N moves a row is cheaper than the eight stores a row the other layout would
        // cost the paths that DO ship.
        WordType val[4][N];
        for (size_t k = 0; k < N; ++k) {
            val[0][k] = o.taps[k][0];
            val[1][k] = o.taps[k][1];
            val[2][k] = o.taps[k][2];
            val[3][k] = o.taps[k][3];
        }
        sumsX.t00 += slicedSignedSum<N, WordType, UseNeon>(o.magX, o.signX, val[0]);
        sumsX.t01 += slicedSignedSum<N, WordType, UseNeon>(o.magX, o.signX, val[1]);
        sumsX.t10 += slicedSignedSum<N, WordType, UseNeon>(o.magX, o.signX, val[2]);
        sumsX.t11 += slicedSignedSum<N, WordType, UseNeon>(o.magX, o.signX, val[3]);
        sumsY.t00 += slicedSignedSum<N, WordType, UseNeon>(o.magY, o.signY, val[0]);
        sumsY.t01 += slicedSignedSum<N, WordType, UseNeon>(o.magY, o.signY, val[1]);
        sumsY.t10 += slicedSignedSum<N, WordType, UseNeon>(o.magY, o.signY, val[2]);
        sumsY.t11 += slicedSignedSum<N, WordType, UseNeon>(o.magY, o.signY, val[3]);
        sumsX.self += slicedSignedSum<N, WordType, UseNeon>(o.magX, o.signX, o.self);
        sumsY.self += slicedSignedSum<N, WordType, UseNeon>(o.magY, o.signY, o.self);
    }
}

/// @brief `alignedResidualSums` for a window known to be staged (an on-demand level's).
/// **INTERNAL.** Kept out of line, as `alignedResidualSums` is wherever the tracker calls
/// it: it is the popcount arm, which the window-count default does not run. Inlined
/// into the `Double` form's `trackOnePoint`, its only caller where the narrow forms are
/// not compiled, it made that form's tracking 2.8% slower on the Cortex-M7 although it
/// never executed there.
template <size_t N, typename WordType, bool UseNeon>
BINCV_LK_OUT_OF_LINE inline void alignedResidualSumsStaged(
    const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r, long long tapX,
    long long tapY, TapSums& sumsX, TapSums& sumsY, const StagedWindow<N, WordType>* staged,
    TapCache<N, WordType>* taps) {
    if (r.x1 == r.x0) return;
    alignedResidualSumsImpl<N, WordType, UseNeon, true>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                                        taps);
}

template <size_t N, typename WordType, bool UseNeon>
inline void alignedResidualSums(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                                long long tapX, long long tapY, TapSums& sumsX, TapSums& sumsY,
                                const StagedWindow<N, WordType>* staged = nullptr,
                                TapCache<N, WordType>* taps = nullptr) {
    const size_t width = r.x1 - r.x0;
    if (width == 0) return;
    if (staged != nullptr) {
        alignedResidualSumsImpl<N, WordType, UseNeon, true>(lv, r, tapX, tapY, sumsX, sumsY,
                                                            staged, taps);
    } else {
        alignedResidualSumsImpl<N, WordType, UseNeon, false>(lv, r, tapX, tapY, sumsX, sumsY,
                                                             nullptr, nullptr);
    }
}

/// @brief `residualSums` for a window wider than a word: `ReplicatedShiftedRow` spans,
/// a word loop per row. **INTERNAL.**
/// @note A function of its own so that a level whose windows always stage (an on-demand
/// one) compiles none of it: no window binCV's own configurations track reaches it (31
/// pixels fit a 32-bit word), yet written inside `residualSums` it was a copy in each
/// form of `trackOnePoint` and in the narrow forms' shared window sums. Left to the
/// compiler's inlining: kept out of line by request, it measured 6.7 KB larger on a
/// Cortex-M7 image that tracks stored levels, as a separately optimized copy per depth.
template <size_t N, typename WordType, bool UseNeon>
inline void residualSumsSpans(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                              long long tapX, long long tapY, TapSums& sumsX,
                              TapSums& sumsY) {
    for (size_t y = r.y0; y < r.y1; ++y) {
        const WordType* mx[N];
        const WordType* my[N];
        const WordType* ip[N];
        for (size_t k = 0; k < N; ++k) {
            mx[k] = lv.dxMag[k].row(y);
            my[k] = lv.dyMag[k].row(y);
            ip[k] = lv.prev[k].row(y);
        }
        const WordType* sx = lv.dxSign.row(y);
        const WordType* sy = lv.dySign.row(y);

        const long long srcY = static_cast<long long>(y) + tapY;
        ReplicatedShiftedRow<WordType> tapRows[4][N];
        for (size_t k = 0; k < N; ++k) {
            tapRows[0][k] = displacedRow<WordType>(lv.next[k], srcY, tapX);
            tapRows[1][k] = displacedRow<WordType>(lv.next[k], srcY, tapX + 1);
            tapRows[2][k] = displacedRow<WordType>(lv.next[k], srcY + 1, tapX);
            tapRows[3][k] = displacedRow<WordType>(lv.next[k], srcY + 1, tapX + 1);
        }

        TapSums rowX;
        TapSums rowY;
        visitRowWords<WordType>(r, [&](size_t i, WordType mask) {
            WordType t00[N], t01[N], t10[N], t11[N], self[N];
            for (size_t k = 0; k < N; ++k) {
                t00[k] = tapRows[0][k].word(i);
                t01[k] = tapRows[1][k].word(i);
                t10[k] = tapRows[2][k].word(i);
                t11[k] = tapRows[3][k].word(i);
                self[k] = ip[k][i];
            }

            // Masked ONCE per plane here, then reused across every value plane
            // inside slicedSignedSum -- N masks rather than N^2.
            WordType magX[N], magY[N];
            for (size_t k = 0; k < N; ++k) {
                magX[k] = static_cast<WordType>(mx[k][i] & mask);
                magY[k] = static_cast<WordType>(my[k][i] & mask);
            }
            const WordType signX = sx[i];
            const WordType signY = sy[i];

            rowX.t00 += slicedSignedSum<N, WordType, UseNeon>(magX, signX, t00);
            rowX.t01 += slicedSignedSum<N, WordType, UseNeon>(magX, signX, t01);
            rowX.t10 += slicedSignedSum<N, WordType, UseNeon>(magX, signX, t10);
            rowX.t11 += slicedSignedSum<N, WordType, UseNeon>(magX, signX, t11);
            rowX.self += slicedSignedSum<N, WordType, UseNeon>(magX, signX, self);

            rowY.t00 += slicedSignedSum<N, WordType, UseNeon>(magY, signY, t00);
            rowY.t01 += slicedSignedSum<N, WordType, UseNeon>(magY, signY, t01);
            rowY.t10 += slicedSignedSum<N, WordType, UseNeon>(magY, signY, t10);
            rowY.t11 += slicedSignedSum<N, WordType, UseNeon>(magY, signY, t11);
            rowY.self += slicedSignedSum<N, WordType, UseNeon>(magY, signY, self);
        });
        sumsX.t00 += rowX.t00; sumsX.t01 += rowX.t01; sumsX.t10 += rowX.t10;
        sumsX.t11 += rowX.t11; sumsX.self += rowX.self;
        sumsY.t00 += rowY.t00; sumsY.t01 += rowY.t01; sumsY.t10 += rowY.t10;
        sumsY.t11 += rowY.t11; sumsY.self += rowY.self;
    }
}

/// @brief `b = sum(diff * grad)` at **N bits per pixel**, as ten exact integers.
/// **INTERNAL, and the generic-N form of the function above.**
///
/// **THE RESIDUAL IDENTITY SURVIVES AN N-BIT ALPHABET UNCHANGED, AND THAT IS THE
/// WHOLE REASON AN N-BIT TRACKER IS AFFORDABLE AT ALL.** Item 3 of THE BOUNDARY
/// rests on bilinear interpolation being LINEAR in the four taps -- not on the
/// taps being bits. A linear functional of a bit-sliced value is the weighted sum
/// of its planes' popcounts, so widening the alphabet moves `sum(T * Ix)` from two
/// popcounts to `2N^2` and changes nothing else: the four weights still leave the
/// per-pixel loop, still combine five exact integers ONCE per window per
/// iteration, and still round nothing before they are applied.
///
/// @note **`20 N^2` popcounts per word**, against 20 at N = 1, which this reduces
/// to exactly: five plane sums (four taps and the previous frame) for each
/// of two gradient components, `2N^2` popcounts each. That quadratic is the
/// cost side of going to N bits and it is the same `3N^2 + N`-shaped growth
/// ops/covariance.hpp pays -- both come from the SAME source, a product of
/// two bit-sliced values needing every plane pair.
/// @note The per-row partial sums are the same ten `long long`s at every N, for
/// the reason the 1-bit form has them: a single accumulator
/// across every row is one serialized dependency chain through the popcount
/// latency. The count does not grow with N because `slicedSignedSum` folds
/// its `N^2` terms internally.
/// @note `4N` displaced row readers per row, not `4`. They are built once per row
/// and are word-aligned reads of the same two next-frame rows per plane, so
/// item 5 of THE BOUNDARY also survives: still no gather, still no per-pixel
/// address arithmetic.
/// @tparam AlwaysStaged Every window this level type tracks has been staged (an
/// on-demand level's, `LkLevelAlwaysStages`): only the staged arms are compiled, and
/// `staged` and `taps` must be the window's.
template <size_t N, typename WordType, bool UseNeon = true, bool AlwaysStaged = false>
BINCV_LK_ALWAYS_INLINE void residualSums(const LKLevelN<N, WordType>& lv,
                                         const RegionWords<WordType>& r,
                         long long tapX, long long tapY, TapSums& sumsX, TapSums& sumsY,
                         const StagedWindow<N, WordType>* staged = nullptr,
                         TapCache<N, WordType>* taps = nullptr, unsigned skipTerms = 0) {
    (void)skipTerms;  // only the window-count arm skips; every other path counts all ten
    if constexpr (AlwaysStaged) {
        BINCV_ASSERT(staged != nullptr && taps != nullptr &&
                         r.x1 - r.x0 <= bitsPerWord<WordType>(),
                     "opticalFlow: a level whose windows always stage was given one that did not");
    }
    // ===================================================================
    // THE ALIGNED FAST PATH. A 31-pixel window at an arbitrary offset
    // spans 1.94 `uint32_t` words on average -- it fits in one only when
    // `x0 % 32 <= 1`, two cases in thirty-two -- so the general path below issues
    // TWICE THE POPCOUNTS IT NEEDS, each covering 15.5 useful pixels instead of
    // 31. Extracting the region into bits [0, width) of a single word makes every
    // popcount cover the whole window, and removes the per-word loop and its
    // head/tail masking with it.
    //
    // THE TAPS COST NOTHING EXTRA: `ReplicatedShiftedRow` already shifts, so
    // asking it for `word(0)` with `off = x0 + tapX` returns exactly the source
    // bits at the window's left edge, aligned. Only the previous-frame planes need
    // an explicit extraction, and the region is already clipped, so every bit that
    // survives the mask is inside the frame and no border handling arises.
    //
    // Measured on the reference device: **2.13x**, bit-exact.
    //
    // Guarded on the window fitting a word -- `LKParams` allows any `winWidth`,
    // and at 31x31 (the reference pipeline's window) it fits at every word type binCV supports.
    // ===================================================================
    if (AlwaysStaged || r.x1 - r.x0 <= bitsPerWord<WordType>()) {
#if BINCV_LK_WINDOW_COUNT
        if constexpr (sizeof(WordType) == 4) {
            // Staged windows only. One is unstaged only past kStagedMaxRows rows, which
            // no window here comes near, and a path for it cost 14 KB of flash.
            if (lkWindowCountEnabled() && r.x1 > r.x0 && staged != nullptr) {
                alignedResidualSumsWindowCount<N, WordType>(lv, r, tapX, tapY, sumsX, sumsY,
                                                            staged, taps, skipTerms);
                return;
            }
        }
#endif
#if defined(BINCV_HAVE_NEON)
        // N == 1 is level 0 of every ladder and got NOTHING from the plane-pair
        // batching, because at N == 1 there is one pair. Batching across the four
        // TAPS is what applies here.
        if constexpr (UseNeon && N == 1 && sizeof(WordType) == 4) {
            alignedResidualSumsNeon1<WordType>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                              taps);
            return;
        }
        // N == 2 is levels 1-3 of the shipped ladder. Batching the plane pairs into
        // lanes but reducing once per call still crosses the register domain per
        // call; this kernel folds the pairs into a window-carried accumulator instead.
        if constexpr (UseNeon && N == 2 && sizeof(WordType) == 4) {
            if (r.x1 > r.x0) {
                alignedResidualSumsNeon2<WordType>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                                   taps);
                return;
            }
        }
#endif
        if constexpr (AlwaysStaged) {
            alignedResidualSumsStaged<N, WordType, UseNeon>(lv, r, tapX, tapY, sumsX, sumsY,
                                                            staged, taps);
        } else {
            alignedResidualSums<N, WordType, UseNeon>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                                      taps);
        }
        return;
    }
    if constexpr (!AlwaysStaged) {
        // The general path reads `ReplicatedShiftedRow` SPANS, not single words, so a
        // staged buffer cannot serve it. `stageWindow` already declines for these
        // windows; the pointers are ignored here rather than silently half-used.
        (void)staged;
        (void)taps;
        residualSumsSpans<N, WordType, UseNeon>(lv, r, tapX, tapY, sumsX, sumsY);
    }
}

/// @brief Mean absolute residual over the window, in binCV's {0, 1} intensity
/// units. **INTERNAL.**
/// @note `|Jinterp - I| = I + (1 - 2I)*Jinterp` because `I` is a BIT and
/// `Jinterp` lies in [0, 1]. So the absolute value -- the one nonlinearity
/// in the whole operation -- still collapses to popcounts: the window sum is
/// `count(I) + sum(Jinterp) - 2*sum over I of Jinterp`, and each `sum` is
/// the four tap planes' counts weighted by the four bilinear weights.
/// @note **THE DENOMINATOR IS THE CLIPPED PIXEL COUNT**, i.e. the number of pixels
/// actually compared, not the window's area. The reference divides by the
/// FULL window area (`errval / (32*winSize.width*cn*winSize.height)`),
/// because it pads every level and so always has `w*h` pixels to compare.
/// The two agree exactly for a window that does not clip; for one that does,
/// the reference would report the same total spread over more pixels. Since
/// binCV declines the padded level (deviation (ii)), the pixels outside are
/// not merely unknown, they do not exist -- so the mean is taken over the
/// set the residual was actually computed on, which is also the set `A` and
/// `b` were accumulated over. For an unclipped window, multiply by 255 to
/// reach the reference's {0,255} scale.
template <typename WordType>
inline float windowMeanAbsDiff(const LKLevel<WordType>& lv, const RegionWords<WordType>& r,
                               long long tapX, long long tapY, double w00, double w01, double w10,
                               double w11) {
    size_t pixels = 0;
    size_t countI = 0;
    long long allT[4] = {0, 0, 0, 0};
    long long selfT[4] = {0, 0, 0, 0};

    for (size_t y = r.y0; y < r.y1; ++y) {
        const WordType* ip = lv.prev.row(y);
        const long long srcY = static_cast<long long>(y) + tapY;
        const ReplicatedShiftedRow<WordType> taps[4] = {
            displacedRow<WordType>(lv.next, srcY, tapX),
            displacedRow<WordType>(lv.next, srcY, tapX + 1),
            displacedRow<WordType>(lv.next, srcY + 1, tapX),
            displacedRow<WordType>(lv.next, srcY + 1, tapX + 1)};

        visitRowWords<WordType>(r, [&](size_t i, WordType mask) {
            pixels += popcountWord<WordType>(mask);
            const WordType iw = static_cast<WordType>(ip[i] & mask);
            countI += popcountWord<WordType>(iw);
            for (int k = 0; k < 4; ++k) {
                const WordType t = static_cast<WordType>(taps[k].word(i) & mask);
                allT[k] += static_cast<long long>(popcountWord<WordType>(t));
                selfT[k] += static_cast<long long>(
                    popcountWord<WordType>(static_cast<WordType>(t & iw)));
            }
        });
    }
    if (pixels == 0) return 0.0f;

    const double w[4] = {w00, w01, w10, w11};
    double sumJ = 0.0;
    double sumJoverI = 0.0;
    for (int k = 0; k < 4; ++k) {
        sumJ += w[k] * static_cast<double>(allT[k]);
        sumJoverI += w[k] * static_cast<double>(selfT[k]);
    }
    const double total = static_cast<double>(countI) + sumJ - 2.0 * sumJoverI;
    return static_cast<float>(total / static_cast<double>(pixels));
}

/// @brief Mean absolute residual over the window at **N bits per pixel**.
/// **INTERNAL.**
///
/// ===========================================================================
/// THIS IS THE ONE PIECE OF THE BIT-PARALLEL BOUNDARY THAT DOES NOT SURVIVE
/// N > 1, AND IT IS STATED RATHER THAN QUIETLY APPROXIMATED
/// ===========================================================================
/// Items 1, 2, 3 and 5 of THE BOUNDARY at the top of this file all carry over to
/// an N-bit alphabet unchanged, because every one of them is LINEAR in the
/// intensity and a linear functional of a bit-sliced value is a weighted sum of
/// its planes' popcounts. **Item 4 is the exception, and it is the only one.**
/// `|Jinterp - I|` collapsed to `I + (1 - 2I)*Jinterp` because `I` is a BIT: with
/// `Jinterp` in `[0, 1]` the SIGN of `Jinterp - I` is fixed by `I` alone, so the
/// one nonlinearity in the operation never has to be evaluated. At N > 1 the sign
/// depends on both operands, and bit-slicing does not recover it -- `Jinterp` is a
/// convex combination of four integers with floating-point weights, so it is not
/// an integer and there is no comparator to slice. Rounding it to fixed point
/// first, as the reference does per pixel, would make a comparator available but
/// would need a bit-sliced multiply-accumulate to build its planes, which costs
/// more than the scalar loop it would replace.
///
/// So this is computed PER PIXEL, and that is a real and acknowledged asymmetry
/// with the 1-bit form above. It is not a hole in the tracker's claim, for four
/// reasons that are properties of where `err` sits rather than excuses: it is an
/// OPTIONAL output (`err == nullptr` is the pipeline's own call and skips this
/// entirely), it is computed at level 0 ONLY, it runs once per point per frame and
/// never inside the iteration loop, and nothing in the solve reads it -- `status`
/// does not depend on it unless `LKParams::maxResidual` is set (deviation (vii),
/// and that reject is the one thing that departs from it). **The per-pixel cost of
/// TRACKING at N bits remains integers and popcounts only.**
///
/// **AND "OPTIONAL" HAS A PRICE.** Measured on 816 keypoints over a 1/2/2/2 ladder,
/// asking for `err` takes `track` from 2.83 ms to 6.12 ms on x86 -- **2.16x**: one
/// window pass per point against an iteration loop that averages under two
/// iterations. A caller who passes an `err` array
/// "to log it" is more than doubling their tracking time, and one who does not needs to
/// know that `maxResidual` turns the same cost on.
///
/// @note **UNITS: LSBs, so the scale depends on N.** The 1-bit form returns a mean
/// in `{0, 1}` intensity units; this returns one in `[0, 2^N - 1]` units,
/// because that is the level's alphabet. Divide by `2^N - 1` to compare
/// across depths, or multiply by `255 / (2^N - 1)` to reach the reference's
/// `{0, 255}` scale. At N = 1 both statements reduce to the 1-bit form's.
/// @note The denominator is the CLIPPED pixel count, exactly as above and for the
/// same reason.
template <size_t N, typename WordType>
inline float windowMeanAbsDiff(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                               long long tapX, long long tapY, double w00, double w01, double w10,
                               double w11) {
    const double w[4] = {w00, w01, w10, w11};
    size_t pixels = 0;
    double total = 0.0;

    for (size_t y = r.y0; y < r.y1; ++y) {
        const WordType* ip[N];
        for (size_t k = 0; k < N; ++k) ip[k] = lv.prev[k].row(y);

        const long long srcY = static_cast<long long>(y) + tapY;
        ReplicatedShiftedRow<WordType> tapRows[4][N];
        for (size_t k = 0; k < N; ++k) {
            tapRows[0][k] = displacedRow<WordType>(lv.next[k], srcY, tapX);
            tapRows[1][k] = displacedRow<WordType>(lv.next[k], srcY, tapX + 1);
            tapRows[2][k] = displacedRow<WordType>(lv.next[k], srcY + 1, tapX);
            tapRows[3][k] = displacedRow<WordType>(lv.next[k], srcY + 1, tapX + 1);
        }

        visitRowWords<WordType>(r, [&](size_t i, WordType mask) {
            WordType iw[N];
            WordType tw[4][N];
            for (size_t k = 0; k < N; ++k) {
                iw[k] = ip[k][i];
                for (size_t t = 0; t < 4; ++t) tw[t][k] = tapRows[t][k].word(i);
            }
            for (size_t b = 0; b < bitsPerWord<WordType>(); ++b) {
                const WordType bit = bitMask<WordType>(b);
                if ((mask & bit) == 0) continue;
                unsigned iv = 0;
                for (size_t k = 0; k < N; ++k) {
                    if ((iw[k] & bit) != 0) iv |= (1u << k);
                }
                double j = 0.0;
                for (size_t t = 0; t < 4; ++t) {
                    unsigned jv = 0;
                    for (size_t k = 0; k < N; ++k) {
                        if ((tw[t][k] & bit) != 0) jv |= (1u << k);
                    }
                    j += w[t] * static_cast<double>(jv);
                }
                total += std::fabs(j - static_cast<double>(iv));
                ++pixels;
            }
        });
    }
    if (pixels == 0) return 0.0f;
    return static_cast<float>(total / static_cast<double>(pixels));
}

/// @brief The 2x2 normal-equations matrix for a level of any depth. **INTERNAL.**
/// @note Two overloads over one name so that `trackOneLevel` names the operation
/// rather than the representation. The N-bit one is ops/covariance.hpp's
/// bit-sliced weighted-sum form, which is bit-identical to the
/// ternary one at N == 1 -- so this dispatch changes which code runs but
/// cannot change the answer at the depth both can express.
template <typename WordType>
inline GradientCovariance levelCovariance(const LKLevel<WordType>& lv, Rect window) {
    return gradientCovariance<WordType>(lv.dxMag, lv.dyMag, lv.dxSign, lv.dySign, window);
}
template <size_t N, typename WordType>
inline GradientCovariance levelCovariance(const LKLevelN<N, WordType>& lv, Rect window) {
    return gradientCovariance<N, WordType>(lv.dxMag, lv.dyMag, lv.dxSign, lv.dySign, window);
}

/// @brief Whether every window a level type tracks is staged. **INTERNAL.**
/// True for an on-demand level (ops/opticalFlowOnDemand.hpp), whose entry points admit
/// only windows that stage, so the tracker compiles none of the paths an unstaged window
/// takes for it: they could only read derivative planes such a level does not have.
template <typename LevelT>
struct LkLevelAlwaysStages : std::false_type {};

/// @brief The ten window sums at an integer displacement, counted or reused.
/// **INTERNAL.** One copy of the reuse logic for every `LKArithmetic` form.
/// @note THE SUMS ARE COUNTED AT AN INTEGER DISPLACEMENT, AND MOST ITERATIONS DO NOT
/// MOVE IT. The ten integers are a function of the level, the window and
/// (tapX, tapY) and of nothing else -- the subpixel part enters only through the four
/// weights, after the counting. So an iteration whose displacement floors to the
/// previous one's has exactly the previous one's sums, and counting them again would
/// recompute the same integers. Under the window-count arm only (`reuse`).
template <typename LevelT, typename WordType>
struct LkWindowSums {
    const LevelT& lv;
    const RegionWords<WordType>& region;
    StagedWindow<LevelT::Bits, WordType>* staged;
    TapCache<LevelT::Bits, WordType>* tapCache;
    bool reuse;
    TapSums lastX{};
    TapSums lastY{};
    long long lastTapX = 0;
    long long lastTapY = 0;
    bool have = false;

    /// The narrow forms' entry: one out-of-line copy for both.
    BINCV_LK_OUT_OF_LINE void getShared(long long tapX, long long tapY, TapSums& sumsX,
                                     TapSums& sumsY) {
        get(tapX, tapY, sumsX, sumsY);
    }

    BINCV_LK_ALWAYS_INLINE void get(long long tapX, long long tapY, TapSums& sumsX,
                                    TapSums& sumsY) {
        if (have && tapX == lastTapX && tapY == lastTapY) {
            sumsX = lastX;
            sumsY = lastY;
            return;
        }
#ifdef BINCV_LK_STAGE_TIMING
        ++impl::stageTiming().iterations;
#endif
        // WHAT THE LAST COUNT ALREADY HAS, when the displacement did move. The two
        // `self` sums -- the previous frame against the gradient -- do not depend
        // on it at all. And a tap's sum is the next frame at one ABSOLUTE offset
        // against the gradient, so positions a pixel apart share taps: after a
        // step right, t00 here is t01 there. Two of the four for a step along an
        // axis, one for a diagonal step; every move between counted iterations
        // measured at most a pixel on each axis. Where the counting path can skip
        // a term it does; one that cannot counts it again and gets the same integer.
        unsigned known = 0;
        if (have) {
            known = kSelfTerm;
            const long long dx = tapX - lastTapX;
            const long long dy = tapY - lastTapY;
            for (long long ey = 0; ey < 2; ++ey) {
                for (long long ex = 0; ex < 2; ++ex) {
                    const long long ox = ex + dx;
                    const long long oy = ey + dy;
                    if (ox >= 0 && ox <= 1 && oy >= 0 && oy <= 1)
                        known |= 1u << static_cast<unsigned>(ey * 2 + ex);
                }
            }
        }
        if constexpr (LkLevelAlwaysStages<LevelT>::value) {
            residualSums<LevelT::Bits, WordType, true, true>(lv, region, tapX, tapY, sumsX,
                                                             sumsY, staged, tapCache, known);
        } else {
            residualSums(lv, region, tapX, tapY, sumsX, sumsY, staged, tapCache, known);
        }
        if (have) {
            const long long dx = tapX - lastTapX;
            const long long dy = tapY - lastTapY;
            for (size_t t = 0; t < 5; ++t) {
                if (!(known & (1u << t))) continue;
                const size_t from =
                    t == 4 ? 4
                           : static_cast<size_t>((static_cast<long long>(t / 2) + dy) * 2 +
                                                 static_cast<long long>(t % 2) + dx);
                tapSumsTerm(sumsX, t) = tapSumsTerm(lastX, from);
                tapSumsTerm(sumsY, t) = tapSumsTerm(lastY, from);
            }
        }
        if (reuse) {
            lastX = sumsX;
            lastY = sumsY;
            lastTapX = tapX;
            lastTapY = tapY;
            have = true;
        }
    }
};

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
