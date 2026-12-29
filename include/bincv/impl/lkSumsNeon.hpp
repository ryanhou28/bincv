#pragma once

/// @file lkSumsNeon.hpp
/// @brief The residual's ten sums on NEON, at one and two bits per pixel: the four taps
/// in the four lanes of a vector, counts kept in bytes to the end of the window.
/// **INTERNAL.** Compiled only where the target has NEON; impl/lkWindowSums.hpp
/// dispatches here.

#include <cstddef>
#include <cstdint>

#include "../core/simd.hpp"
#include "lkArithmetic.hpp"
#include "lkWindow.hpp"

#if defined(BINCV_HAVE_NEON)

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief `tv[I] - 2*ov[I]`, widened, with the lane index a TEMPLATE parameter.
/// **INTERNAL.**
/// @note **The index cannot be a function argument.** `vgetq_lane_u32` takes an
/// immediate, so an `int` parameter only compiles where the optimizer inlines
/// the call and folds it to a constant -- which it does at `-O2` and does not
/// at `-O0`. A lambda taking `int i` builds in every Release configuration and
/// in none of the Debug ones; a template parameter cannot regress that way.
template <int I>
inline long long neonLaneResidual(uint32x4_t tv, uint32x4_t ov) {
    return static_cast<long long>(vgetq_lane_u32(tv, I)) -
           2 * static_cast<long long>(vgetq_lane_u32(ov, I));
}

/// @brief The aligned residual at **N == 1**, batching across the FOUR TAPS with
/// accumulators carried across the WHOLE WINDOW. **INTERNAL**.
/// @note `Staged` is compile-time; see `RowReader`. This is that same consolidation:
/// the NEON paths get staging and the tap cache without a fifth copy of the
/// extraction block.
template <typename WordType, bool Staged>
inline void alignedResidualSumsNeon1Impl(const LKLevelN<1, WordType>& lv,
                                         const RegionWords<WordType>& r, long long tapX,
                                         long long tapY, TapSums& sumsX, TapSums& sumsY,
                                         const StagedWindow<1, WordType>* staged,
                                         TapCache<1, WordType>* taps) {
    RowReader<1, WordType, Staged> rd(lv, r, tapX, tapY, staged, taps);
    RowOperands<1, WordType> o;

    // Byte-domain accumulation, as in the N == 2 kernel. `vcntq_u8` gives per-byte
    // counts and a byte count is at most 8, so 31 rows fit in a byte and the two
    // `vpaddlq` widenings move out of the row loop entirely.
    uint8x16_t bTotX = vdupq_n_u8(0), bOppX = vdupq_n_u8(0);
    uint8x16_t bTotY = vdupq_n_u8(0), bOppY = vdupq_n_u8(0);
    uint8x16_t bSelf = vdupq_n_u8(0);
    uint32x4_t totX = vdupq_n_u32(0), oppX = vdupq_n_u32(0);
    uint32x4_t totY = vdupq_n_u32(0), oppY = vdupq_n_u32(0);
    uint32x4_t accSelf = vdupq_n_u32(0);

    const auto widen = [](uint8x16_t v) { return vpaddlq_u16(vpaddlq_u8(v)); };
    const auto flush = [&]() {
        totX = vaddq_u32(totX, widen(bTotX)); bTotX = vdupq_n_u8(0);
        oppX = vaddq_u32(oppX, widen(bOppX)); bOppX = vdupq_n_u8(0);
        totY = vaddq_u32(totY, widen(bTotY)); bTotY = vdupq_n_u8(0);
        oppY = vaddq_u32(oppY, widen(bOppY)); bOppY = vdupq_n_u8(0);
        accSelf = vaddq_u32(accSelf, widen(bSelf)); bSelf = vdupq_n_u8(0);
    };

    size_t sinceFlush = 0;
    for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) {
        rd.load(y, i, o);
        const WordType selfW = o.self[0];
        const WordType magX = o.magX[0];
        const WordType magY = o.magY[0];
        const WordType sgnX = o.signX;
        const WordType sgnY = o.signY;
        // `[plane][tap]` -- one load, nothing to marshal.
        const uint32x4_t vt = vld1q_u32(o.taps[0]);

        const uint32x4_t bx = vandq_u32(vt, vdupq_n_u32(static_cast<uint32_t>(magX)));
        bTotX = vaddq_u8(bTotX, vcntq_u8(vreinterpretq_u8_u32(bx)));
        const uint32x4_t sx = vandq_u32(bx, vdupq_n_u32(static_cast<uint32_t>(sgnX)));
        bOppX = vaddq_u8(bOppX, vcntq_u8(vreinterpretq_u8_u32(sx)));

        const uint32x4_t by = vandq_u32(vt, vdupq_n_u32(static_cast<uint32_t>(magY)));
        bTotY = vaddq_u8(bTotY, vcntq_u8(vreinterpretq_u8_u32(by)));
        const uint32x4_t sy = vandq_u32(by, vdupq_n_u32(static_cast<uint32_t>(sgnY)));
        bOppY = vaddq_u8(bOppY, vcntq_u8(vreinterpretq_u8_u32(sy)));

        // {total_X, opposing_X, total_Y, opposing_Y} -- one `cnt` for all four.
        const WordType bsX = static_cast<WordType>(selfW & magX);
        const WordType bsY = static_cast<WordType>(selfW & magY);
        const uint32_t selfLanes[4] = {static_cast<uint32_t>(bsX),
                                       static_cast<uint32_t>(bsX & sgnX),
                                       static_cast<uint32_t>(bsY),
                                       static_cast<uint32_t>(bsY & sgnY)};
        bSelf = vaddq_u8(bSelf, vcntq_u8(vreinterpretq_u8_u32(vld1q_u32(selfLanes))));

        if (++sinceFlush == 31) {
            flush();
            sinceFlush = 0;
        }
    }
    if (sinceFlush != 0) flush();

    // ONE domain crossing per window per component, not one per row. The lane
    // index is a template argument because the intrinsic takes an immediate --
    // see neonLaneResidual above, and the Debug build that found it.
    sumsX.t00 += neonLaneResidual<0>(totX, oppX);
    sumsX.t01 += neonLaneResidual<1>(totX, oppX);
    sumsX.t10 += neonLaneResidual<2>(totX, oppX);
    sumsX.t11 += neonLaneResidual<3>(totX, oppX);
    sumsX.self += static_cast<long long>(vgetq_lane_u32(accSelf, 0)) -
                  2 * static_cast<long long>(vgetq_lane_u32(accSelf, 1));
    sumsY.t00 += neonLaneResidual<0>(totY, oppY);
    sumsY.t01 += neonLaneResidual<1>(totY, oppY);
    sumsY.t10 += neonLaneResidual<2>(totY, oppY);
    sumsY.t11 += neonLaneResidual<3>(totY, oppY);
    sumsY.self += static_cast<long long>(vgetq_lane_u32(accSelf, 2)) -
                  2 * static_cast<long long>(vgetq_lane_u32(accSelf, 3));
}

template <typename WordType>
inline void alignedResidualSumsNeon1(const LKLevelN<1, WordType>& lv,
                                     const RegionWords<WordType>& r, long long tapX,
                                     long long tapY, TapSums& sumsX, TapSums& sumsY,
                                     const StagedWindow<1, WordType>* staged,
                                     TapCache<1, WordType>* taps) {
    if (staged != nullptr) {
        alignedResidualSumsNeon1Impl<WordType, true>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                                     taps);
    } else {
        alignedResidualSumsNeon1Impl<WordType, false>(lv, r, tapX, tapY, sumsX, sumsY,
                                                      nullptr, nullptr);
    }
}

/// @brief The aligned residual at **N == 2**, the plane pairs folded inside the row
/// into one accumulator per component. **INTERNAL**.
/// @note See `alignedResidualSumsNeon1Impl` for why `Staged` is compile-time.
template <typename WordType, bool Staged>
inline void alignedResidualSumsNeon2Impl(const LKLevelN<2, WordType>& lv,
                                         const RegionWords<WordType>& r, long long tapX,
                                         long long tapY, TapSums& sumsX, TapSums& sumsY,
                                         const StagedWindow<2, WordType>* staged,
                                         TapCache<2, WordType>* taps) {
    constexpr size_t N = 2;
    RowReader<N, WordType, Staged> rd(lv, r, tapX, tapY, staged, taps);
    RowOperands<N, WordType> o;

    // THE COUNTS STAY IN BYTES UNTIL THE END OF THE WINDOW.
    //
    // `vcntq_u8` counts per byte. Turning that into a per-TAP total takes two
    // `vpaddlq` widenings; paid **on every row**, followed by the subtract, the
    // shift and the multiply-accumulate, that is eleven operations per plane pair
    // per row. A byte count is at most 8 and a window is 31 rows, so **248 fits in a
    // byte**: the widening can wait for the window's end and the row body collapses to
    // AND, `cnt`, byte-add.
    //
    // Six operations where there would be eleven, and it is the same trick
    // that makes the bit-plane FAST worth having.
    //
    // Sixteen byte accumulators — total and opposing for each of the four plane pairs,
    // twice for the two components — plus four for the previous-frame term. aarch64
    // has thirty-two vector registers and they fit; this is the shape that would NOT
    // have fitted on x86, which is why the AVX2 batch is a different kernel.
    uint8x16_t tX[4], oX[4], tY[4], oY[4];
    for (int k = 0; k < 4; ++k) {
        tX[k] = vdupq_n_u8(0); oX[k] = vdupq_n_u8(0);
        tY[k] = vdupq_n_u8(0); oY[k] = vdupq_n_u8(0);
    }
    uint8x16_t tS[2], oS[2];
    for (int k = 0; k < 2; ++k) { tS[k] = vdupq_n_u8(0); oS[k] = vdupq_n_u8(0); }

    int32x4_t accX = vdupq_n_s32(0), accY = vdupq_n_s32(0);
    int32x4_t accSelfX = vdupq_n_s32(0), accSelfY = vdupq_n_s32(0);
    static const int32_t kPairW[4] = {1, 2, 2, 4};

    // Widen the byte accumulators into the running 32-bit ones and clear them. Called
    // every 31 rows and once at the end -- 31 * 8 = 248, and a 32nd row would overflow.
    const auto flushPairs = [&](uint8x16_t (&tp)[4], uint8x16_t (&op)[4], int32x4_t& acc) {
        for (int k = 0; k < 4; ++k) {
            const uint32x4_t ct = vpaddlq_u16(vpaddlq_u8(tp[k]));
            const uint32x4_t co = vpaddlq_u16(vpaddlq_u8(op[k]));
            const int32x4_t d = vsubq_s32(vreinterpretq_s32_u32(ct),
                                          vshlq_n_s32(vreinterpretq_s32_u32(co), 1));
            acc = vmlaq_n_s32(acc, d, kPairW[k]);
            tp[k] = vdupq_n_u8(0);
            op[k] = vdupq_n_u8(0);
        }
    };
    const auto flushSelf = [&](uint8x16_t& tp, uint8x16_t& op, int32x4_t& acc) {
        const uint32x4_t ct = vpaddlq_u16(vpaddlq_u8(tp));
        const uint32x4_t co = vpaddlq_u16(vpaddlq_u8(op));
        acc = vaddq_s32(acc, vsubq_s32(vreinterpretq_s32_u32(ct),
                                       vshlq_n_s32(vreinterpretq_s32_u32(co), 1)));
        tp = vdupq_n_u8(0);
        op = vdupq_n_u8(0);
    };

    size_t sinceFlush = 0;
    for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) {
        rd.load(y, i, o);
        // `[plane][tap]`, so this is two loads and no marshalling.
        const uint32x4_t vp0 = vld1q_u32(o.taps[0]), vp1 = vld1q_u32(o.taps[1]);
        const uint32x4_t sgX = vdupq_n_u32(static_cast<uint32_t>(o.signX));
        const uint32x4_t sgY = vdupq_n_u32(static_cast<uint32_t>(o.signY));

        // pairs (i, j) = (0,0) (1,0) (0,1) (1,1); weights 1, 2, 2, 4.
        const uint32x4_t mx[2] = {vdupq_n_u32(static_cast<uint32_t>(o.magX[0])),
                                  vdupq_n_u32(static_cast<uint32_t>(o.magX[1]))};
        const uint32x4_t my[2] = {vdupq_n_u32(static_cast<uint32_t>(o.magY[0])),
                                  vdupq_n_u32(static_cast<uint32_t>(o.magY[1]))};
        const uint32x4_t vp[2] = {vp0, vp1};
        for (int k = 0; k < 4; ++k) {
            const uint32x4_t bx = vandq_u32(vp[k & 1], mx[k >> 1]);
            tX[k] = vaddq_u8(tX[k], vcntq_u8(vreinterpretq_u8_u32(bx)));
            oX[k] = vaddq_u8(oX[k],
                             vcntq_u8(vreinterpretq_u8_u32(vandq_u32(bx, sgX))));
            const uint32x4_t by = vandq_u32(vp[k & 1], my[k >> 1]);
            tY[k] = vaddq_u8(tY[k], vcntq_u8(vreinterpretq_u8_u32(by)));
            oY[k] = vaddq_u8(oY[k],
                             vcntq_u8(vreinterpretq_u8_u32(vandq_u32(by, sgY))));
        }

        // The previous-frame term: the same four plane pairs against `self`, in lanes —
        // and built by SHUFFLE, not through a stack array. `self`, `magX` and
        // `magY` are each two CONTIGUOUS words in the staged row (and in the unstaged
        // scratch), so a 64-bit load and two lane moves give `{s0,s1,s0,s1}` against
        // `{m0,m0,m1,m1}`. The array spelling was four ANDs, four stores and a load
        // that waited on all of them -- the store-to-load round trip the `[plane][tap]`
        // layout exists to avoid.
        const uint32x4_t ss = vcombine_u32(vld1_u32(o.self), vld1_u32(o.self));
        const auto spread = [](const WordType* m) {
            const uint32x2_t p = vld1_u32(m);
            const uint32x4_t d = vcombine_u32(p, p);
            return vzip1q_u32(d, d);   // {m0, m0, m1, m1}
        };
        const uint32x4_t vbx = vandq_u32(ss, spread(o.magX));
        const uint32x4_t vby = vandq_u32(ss, spread(o.magY));
        tS[0] = vaddq_u8(tS[0], vcntq_u8(vreinterpretq_u8_u32(vbx)));
        oS[0] = vaddq_u8(oS[0], vcntq_u8(vreinterpretq_u8_u32(vandq_u32(vbx, sgX))));
        tS[1] = vaddq_u8(tS[1], vcntq_u8(vreinterpretq_u8_u32(vby)));
        oS[1] = vaddq_u8(oS[1], vcntq_u8(vreinterpretq_u8_u32(vandq_u32(vby, sgY))));

        if (++sinceFlush == 31) {
            flushPairs(tX, oX, accX);
            flushPairs(tY, oY, accY);
            flushSelf(tS[0], oS[0], accSelfX);
            flushSelf(tS[1], oS[1], accSelfY);
            sinceFlush = 0;
        }
    }
    if (sinceFlush != 0) {
        flushPairs(tX, oX, accX);
        flushPairs(tY, oY, accY);
        flushSelf(tS[0], oS[0], accSelfX);
        flushSelf(tS[1], oS[1], accSelfY);
    }

    // ONE domain crossing per component, not one per call.
    sumsX.t00 += vgetq_lane_s32(accX, 0); sumsX.t01 += vgetq_lane_s32(accX, 1);
    sumsX.t10 += vgetq_lane_s32(accX, 2); sumsX.t11 += vgetq_lane_s32(accX, 3);
    sumsY.t00 += vgetq_lane_s32(accY, 0); sumsY.t01 += vgetq_lane_s32(accY, 1);
    sumsY.t10 += vgetq_lane_s32(accY, 2); sumsY.t11 += vgetq_lane_s32(accY, 3);
    const int32x4_t vw = vld1q_s32(kPairW);
    sumsX.self += static_cast<long long>(vaddvq_s32(vmulq_s32(accSelfX, vw)));
    sumsY.self += static_cast<long long>(vaddvq_s32(vmulq_s32(accSelfY, vw)));
}

template <typename WordType>
inline void alignedResidualSumsNeon2(const LKLevelN<2, WordType>& lv,
                                     const RegionWords<WordType>& r, long long tapX,
                                     long long tapY, TapSums& sumsX, TapSums& sumsY,
                                     const StagedWindow<2, WordType>* staged,
                                     TapCache<2, WordType>* taps) {
    if (staged != nullptr) {
        alignedResidualSumsNeon2Impl<WordType, true>(lv, r, tapX, tapY, sumsX, sumsY, staged,
                                                     taps);
    } else {
        alignedResidualSumsNeon2Impl<WordType, false>(lv, r, tapX, tapY, sumsX, sumsY,
                                                      nullptr, nullptr);
    }
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv

#endif  // BINCV_HAVE_NEON
