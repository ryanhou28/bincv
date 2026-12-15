#pragma once

/// @file sensorBinHalf.hpp
/// @brief An 8-bit image at half size in each axis by an 8-bit model of an image
/// sensor's 2x2 binning rule: each column's two rows averaged unless they differ by
/// `limit` or more, where the darker is kept; then each row's two columns averaged.
/// Every mean rounds half up. **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// WHY THIS EXISTS
///
/// A camera that bins on its sensor does not take the plain mean of a 2x2 block. The
/// MT9V034 (onsemi MT9V034/D Rev. 7, "Pixel Binning") combines rows first, averaging
/// the two unless they differ by 200 LSB or more of its 10-bit range, where it keeps
/// the darker, and then averages columns. A stereo rig whose right camera bins on its
/// sensor while the left delivers full resolution needs the left camera's rows binned
/// by that rule, in software, for the two cameras' half-size edge maps to be one
/// representation: edge maps from a box mean and from this rule disagree on 8-14% of
/// pixels on EuRoC.
///
/// This is a model of the sensor's rule, not a bit-exact copy of it. The sensor bins
/// its 10-bit values and then delivers 8 bits; this bins the 8-bit values a
/// full-resolution camera delivers, with the limit scaled to 8 bits (200 of 1,023 is
/// 50 of 255, `kMt9v034BinLimit`). The two can differ: 10-bit 400 and 405 deliver as
/// 100 and 101, which this averages to 101, where the sensor's mean of 402.5 delivers as
/// 100. Where both take the same branch of the rule they agree to within 1 LSB; a column
/// pair whose 8-bit difference is exactly the limit can fall on the other side of the
/// sensor's 200, and there they differ by up to about a quarter of the limit (13 LSB at
/// 50).
///
/// ops/areaHalfMedianEdgeStream.hpp's `SensorBinMedianEdgeStream` is the streaming
/// form, fused ahead of the sensor stage; this is the whole-frame call and the row
/// body both share.
///
/// ---------------------------------------------------------------------------
/// THE RULE THIS COMPUTES, EXACTLY
///
/// For output pixel (x, y), with `a b` source row 2y's pixels 2x and 2x + 1 and `c d`
/// row 2y + 1's:
///
///     pair(p, q) = |p - q| >= limit ? min(p, q) : (p + q + 1) >> 1
///     out        = (pair(a, c) + pair(b, d) + 1) >> 1
///
/// A limit of 0 keeps the darker everywhere. No limit makes it the box mean: the two
/// roundings differ from `(a + b + c + d + 2) >> 2`, which is what `resizeAreaHalf`
/// computes.
///
/// ---------------------------------------------------------------------------
/// THREE ARMS, EACH SWITCHABLE
///
/// - the scalar body, which is also every row's tail and the oracle the arms are held
///   to;
/// - the host's vector unit, AVX2 on x86 or NEON on aarch64: each has the rounded
///   average and the minimum of bytes as one instruction, so a column pair is five
///   instructions for 16 of them on NEON, which has the absolute difference and an
///   unsigned compare too, and eight for 32 on AVX2, which makes both from saturating
///   subtracts and a maximum; the row pair is a pairwise widening add and a rounding
///   shift (`impl::sensorBinSimdEnabled`);
/// - the ARMv7E-M DSP extension: `uqsub8` gives each byte's `max(p - q, 0)`, from which
///   the minimum is a plain subtract and the absolute difference an or; `usub8` against
///   the limit sets the GE flags `sel` reads; the rounded average is
///   `(p | q) - (((p ^ q) >> 1) & 0x7F7F7F7F)`, borrow-free by bytes; and the row pair
///   is two `uxtab16` into 16-bit lanes (`impl::sensorBinDspEnabled`).
///
/// A core with neither runs the scalar body.
///
/// @note Never allocates and never throws.

#include <cstddef>
#include <cstdint>
#include <cstring>

// BEFORE THE GATE: it defines BINCV_HAVE_NEON from the compiler's own macros.
#include "../core/simd.hpp"

#include "../core/error.hpp"
#include "../impl/dsp.hpp"

#if defined(BINCV_DSP_EMULATED) || defined(BINCV_DSP_NATIVE)
#define BINCV_SENSORBIN_DSP 1
#endif
// A test build that asks for the DSP arm on a host gets it there instead of the host's
// own vector arm (impl/dsp.hpp). !__CUDACC__: a CUDA translation unit takes the
// portable arm, as every other x86 arm's gate does.
#if !defined(BINCV_DSP_EMULATED) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define BINCV_SENSORBIN_AVX2 1
#include <immintrin.h>
#elif !defined(BINCV_DSP_EMULATED) && defined(BINCV_HAVE_NEON) && defined(__aarch64__)
#define BINCV_SENSORBIN_NEON 1
#include <arm_neon.h>
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief The MT9V034's binning limit at 8 bits: 200 of its 1,023 LSB is 50 of 255.
/// **API TIER 3.**
inline constexpr uint8_t kMt9v034BinLimit = 50;

namespace impl {

/// @brief One output row by the rule, pixel by pixel. **INTERNAL** -- every arm's tail,
/// and the oracle the arms are held to.
inline void sensorBinRowScalar(const uint8_t* r0, const uint8_t* r1, size_t outW,
                               uint8_t* out, uint8_t limit) {
    const auto pair = [limit](unsigned p, unsigned q) -> unsigned {
        const unsigned d = p > q ? p - q : q - p;
        return d >= limit ? (p < q ? p : q) : (p + q + 1u) >> 1;
    };
    for (size_t x = 0; x < outW; ++x) {
        const unsigned v0 = pair(r0[2 * x], r1[2 * x]);
        const unsigned v1 = pair(r0[2 * x + 1], r1[2 * x + 1]);
        out[x] = static_cast<uint8_t>((v0 + v1 + 1u) >> 1);
    }
}

inline uint32_t sensorBinLoad(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

#if defined(BINCV_SENSORBIN_DSP)
/// @brief The DSP arm on or off, for the board's comparison and the tests. **INTERNAL.**
inline bool& sensorBinDspEnabled() {
    static bool on = true;
    return on;
}

/// @brief Four column pairs at once: bytes of `p` (row 2y) against bytes of `q` (row
/// 2y + 1), `lim` the limit in every byte. **INTERNAL.**
inline uint32_t sensorBinPairsDsp(uint32_t p, uint32_t q, uint32_t lim) {
    const uint32_t pq = dsp::uqsub8(p, q), qp = dsp::uqsub8(q, p);
    const uint32_t mn = p - pq;  // each byte min(p, q): p - max(p - q, 0), no borrow
    const uint32_t ad = pq | qp;  // each byte |p - q|: one of the two is 0
    const uint32_t av = (p | q) - (((p ^ q) >> 1) & 0x7F7F7F7Fu);  // (p + q + 1) >> 1
    dsp::usub8(ad, lim);  // GE where |p - q| >= limit
    return dsp::sel(mn, av);
}

/// @brief The DSP arm, four outputs a step. **INTERNAL.**
inline void sensorBinRowDsp(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out,
                            uint8_t limit) {
    const uint32_t lim = 0x01010101u * limit, rnd = 0x00010001u, m = 0x00FF00FFu;
    size_t x = 0;
    for (; x + 4 <= outW; x += 4) {
        const uint32_t v0 =
            sensorBinPairsDsp(sensorBinLoad(r0 + 2 * x), sensorBinLoad(r1 + 2 * x), lim);
        const uint32_t v1 =
            sensorBinPairsDsp(sensorBinLoad(r0 + 2 * x + 4), sensorBinLoad(r1 + 2 * x + 4), lim);
        // [v0 + v1 + 1, v2 + v3 + 1] in two 16-bit lanes, halved, packed to bytes.
        const uint32_t s0 = dsp::uxtab16Ror8(dsp::uxtab16(rnd, v0), v0);
        const uint32_t s1 = dsp::uxtab16Ror8(dsp::uxtab16(rnd, v1), v1);
        const uint32_t q0 = (s0 >> 1) & m, q1 = (s1 >> 1) & m;
        const uint32_t u0 = q0 | (q0 >> 8), u1 = q1 | (q1 >> 8);
        const uint32_t o = (u0 & 0xFFFFu) | (u1 << 16);
        std::memcpy(out + x, &o, 4);
    }
    sensorBinRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x, limit);
}
#endif

#if defined(BINCV_SENSORBIN_AVX2)
/// @brief The AVX2 arm on or off. **INTERNAL.**
inline bool& sensorBinSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasSensorBinSimd() {
    static const bool kYes = __builtin_cpu_supports("avx2");
    return kYes && sensorBinSimdEnabled();
}

/// @brief Thirty-two column pairs, from 32 bytes of each row. **INTERNAL.**
__attribute__((target("avx2"))) inline __m256i sensorBinPairsAvx2(const uint8_t* a,
                                                                  const uint8_t* b,
                                                                  __m256i lim) {
    const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i ad = _mm256_or_si256(_mm256_subs_epu8(p, q), _mm256_subs_epu8(q, p));
    const __m256i far = _mm256_cmpeq_epi8(_mm256_max_epu8(ad, lim), ad);  // |p - q| >= limit
    return _mm256_blendv_epi8(_mm256_avg_epu8(p, q), _mm256_min_epu8(p, q), far);
}

/// @brief Sixteen row-pair means as 16-bit lanes from 32 column-pair bytes. **INTERNAL.**
__attribute__((target("avx2"))) inline __m256i sensorBinRowPairsAvx2(__m256i v) {
    const __m256i s = _mm256_maddubs_epi16(v, _mm256_set1_epi8(1));
    return _mm256_srli_epi16(_mm256_add_epi16(s, _mm256_set1_epi16(1)), 1);
}

/// @brief Thirty-two outputs a step. The pack interleaves the two 128-bit halves, which
/// one permute puts back in order. **INTERNAL.**
__attribute__((target("avx2"))) inline void sensorBinRowAvx2(const uint8_t* r0,
                                                             const uint8_t* r1, size_t outW,
                                                             uint8_t* out, uint8_t limit) {
    const __m256i lim = _mm256_set1_epi8(static_cast<char>(limit));
    size_t x = 0;
    for (; x + 32 <= outW; x += 32) {
        const __m256i lo = sensorBinRowPairsAvx2(sensorBinPairsAvx2(r0 + 2 * x, r1 + 2 * x, lim));
        const __m256i hi =
            sensorBinRowPairsAvx2(sensorBinPairsAvx2(r0 + 2 * x + 32, r1 + 2 * x + 32, lim));
        const __m256i o = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + x), o);
    }
    sensorBinRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x, limit);
}
#elif defined(BINCV_SENSORBIN_NEON)
/// @brief The NEON arm on or off. **INTERNAL.**
inline bool& sensorBinSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasSensorBinSimd() { return sensorBinSimdEnabled(); }

/// @brief Sixteen column pairs: `vrhadd` is `(p + q + 1) >> 1`, `vabd` the absolute
/// difference. **INTERNAL.**
inline uint8x16_t sensorBinPairsNeon(const uint8_t* a, const uint8_t* b, uint8x16_t lim) {
    const uint8x16_t p = vld1q_u8(a), q = vld1q_u8(b);
    return vbslq_u8(vcgeq_u8(vabdq_u8(p, q), lim), vminq_u8(p, q), vrhaddq_u8(p, q));
}

/// @brief Sixteen outputs a step: `uaddlp` sums each row pair into a 16-bit lane and
/// `rshrn #1` is `(s + 1) >> 1` narrowed. **INTERNAL.**
inline void sensorBinRowNeon(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out,
                             uint8_t limit) {
    const uint8x16_t lim = vdupq_n_u8(limit);
    size_t x = 0;
    for (; x + 16 <= outW; x += 16) {
        const uint16x8_t s0 = vpaddlq_u8(sensorBinPairsNeon(r0 + 2 * x, r1 + 2 * x, lim));
        const uint16x8_t s1 =
            vpaddlq_u8(sensorBinPairsNeon(r0 + 2 * x + 16, r1 + 2 * x + 16, lim));
        vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(s0, 1), vrshrn_n_u16(s1, 1)));
    }
    sensorBinRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x, limit);
}
#endif

/// @brief One output row from the two source rows it bins. **INTERNAL** -- the body the
/// whole-frame call and the streaming one (ops/areaHalfMedianEdgeStream.hpp) both go
/// through, so they cannot differ.
/// @param r0,r1 Source rows `2y` and `2y + 1`, `2 * outW` pixels each.
inline void sensorBinRow(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out,
                         uint8_t limit) {
#if defined(BINCV_SENSORBIN_AVX2)
    if (hasSensorBinSimd()) {
        sensorBinRowAvx2(r0, r1, outW, out, limit);
        return;
    }
#elif defined(BINCV_SENSORBIN_NEON)
    if (hasSensorBinSimd()) {
        sensorBinRowNeon(r0, r1, outW, out, limit);
        return;
    }
#endif
#if defined(BINCV_SENSORBIN_DSP)
    if (sensorBinDspEnabled()) {
        sensorBinRowDsp(r0, r1, outW, out, limit);
        return;
    }
#endif
    sensorBinRowScalar(r0, r1, outW, out, limit);
}

}  // namespace impl

/// @brief Half size in each axis by a sensor's 2x2 binning rule: column pairs averaged
/// unless they differ by `limit` or more, where the darker is kept, then row pairs
/// averaged, each mean rounded half up. **API TIER 3.**
/// @param src `width` x `height` 8-bit pixels, row-major, `srcStride` bytes between rows.
/// @param dst `width / 2` x `height / 2`, `dstStride` bytes between rows.
/// @param limit The difference at which the darker of a column pair is kept;
/// `kMt9v034BinLimit` is the MT9V034's.
/// @pre `width` and `height` even. `src` and `dst` must not overlap.
/// @note Never allocates and never throws.
inline void sensorBinHalf(const uint8_t* src, size_t width, size_t height, size_t srcStride,
                          uint8_t* dst, size_t dstStride, uint8_t limit = kMt9v034BinLimit) {
    BINCV_ASSERT(width % 2 == 0 && height % 2 == 0,
                 "sensorBinHalf: width and height must be even");
    if (width == 0 || height == 0) return;
    BINCV_ASSERT(src != nullptr && dst != nullptr,
                 "sensorBinHalf: a non-empty image needs non-null pointers");
    BINCV_ASSERT(srcStride >= width && dstStride >= width / 2,
                 "sensorBinHalf: a stride shorter than its row");
    for (size_t y = 0; y < height / 2; ++y) {
        impl::sensorBinRow(src + 2 * y * srcStride, src + (2 * y + 1) * srcStride, width / 2,
                           dst + y * dstStride, limit);
    }
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
