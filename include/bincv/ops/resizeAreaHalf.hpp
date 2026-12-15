#pragma once

/// @file resizeAreaHalf.hpp
/// @brief A wide (8- or 16-bit) image at half size in each axis, each output pixel the
/// rounded mean of a 2x2 block: `(a + b + c + d + 2) >> 2`. **API TIER 1** -- equal to
/// `cv::resize(src, dst, Size(w / 2, h / 2), 0, 0, INTER_AREA)`.
///
/// ---------------------------------------------------------------------------
/// WHY THIS EXISTS
///
/// A frontend that runs at half resolution still has a full-size sensor, and the
/// cheapest half-size image is the one the sensor would make if it binned: the mean of
/// each 2x2 block. Done before the sensor stage it quarters everything after it -- the
/// median, the edge test and every row they hold -- and on a core with no vector unit
/// the box itself costs about a fifth of the full-size stage it replaces.
/// ops/areaHalfMedianEdgeStream.hpp is the streaming form, fused ahead of the sensor
/// stage; this is the whole-frame call and the row body both share.
///
/// ---------------------------------------------------------------------------
/// TIER 1, AND THE ONE CASE OF `cv::resize` IT COVERS IS IN ITS NAME
///
/// `INTER_AREA` at an exact factor of two takes OpenCV's fast area path, which for
/// 8- and 16-bit single-channel images is `(a + b + c + d + 2) >> 2` -- the sum of the
/// block, rounded half up. That is what this computes, and `tests/test_resize_area_half.cpp`
/// holds it to `cv::resize` bit for bit. Every other factor takes OpenCV's general
/// area loop, which rounds a block's mean half to EVEN (`saturate_cast` of a float): at
/// a factor of 4, `(sum + 8) >> 4` differs from it wherever a sum is 8 modulo 16. So
/// the width and height must be even, and nothing else is offered under this name.
///
/// ---------------------------------------------------------------------------
/// FOUR ARMS FOR 8-BIT PIXELS, EACH SWITCHABLE
///
/// - the scalar body, which is also the 16-bit path and every row's tail;
/// - the host's vector unit, AVX2 on x86 or NEON on aarch64: a pairwise widening add
///   per row, one add between the rows, and the rounding shift, 32 or 16 outputs a step
///   (`impl::areaHalfSimdEnabled`);
/// - 32-bit SWAR: four outputs a step from two words of each row, the pair sums in
///   16-bit lanes, for a core with no vector unit and no DSP extension
///   (`impl::areaHalfSwarEnabled`);
/// - the ARMv7E-M DSP extension: `uxtab16` adds bytes 0 and 2 of a word -- or 1 and 3,
///   rotated -- into two 16-bit lanes in one instruction, so a block's four pixels are
///   four instructions for two outputs, the rounding constant folded into the first
///   (`impl::areaHalfDspEnabled`, and `impl::areaHalfDspForm` for how the four are
///   scheduled).
///
/// The SWAR and DSP arms read four bytes of a row as one word with byte 0 in the low
/// lane, which is the layout only on a little-endian machine, so they compile only
/// where the compiler says it is one (`__BYTE_ORDER__`); elsewhere the scalar body runs.
///
/// ---------------------------------------------------------------------------
/// WHICH ARM RUNS BY DEFAULT, AND WHERE THAT WAS MEASURED
///
/// - x86-64: the AVX2 arm, 2.0x the scalar body and 1.5x to 1.6x `cv::resize` on one
///   thread. SWAR is off: it timed level with the scalar body, which the compiler
///   vectorizes. 32-bit x86 takes the same defaults, unmeasured. MSVC states no byte
///   order and compiles no AVX2 arm here, so it runs the scalar body.
/// - Cortex-M7: the DSP arm, `Tree` form (below), 1.14x SWAR. SWAR is 1.52x the scalar
///   body there, so it is the default on a core with neither a vector unit nor the DSP
///   extension.
/// - **aarch64: unmeasured.** The NEON arm is on by default, and SWAR behind it, by the
///   same reasoning as the measured targets; nothing has timed either there.
///
/// @note Accepts only unsigned sources: every arm but the scalar body reads bytes as
/// unsigned, and `cv::resize`'s fast area path is for `CV_8U` and `CV_16U`.
/// @note Never allocates and never throws.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// BEFORE THE GATE: it defines BINCV_HAVE_NEON from the compiler's own macros.
#include "../core/simd.hpp"

#include "../core/error.hpp"
#include "../impl/dsp.hpp"

// The word arms (SWAR, DSP) assume a little-endian word; see the file note.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define BINCV_AREA_SWAR 1
#if defined(BINCV_DSP_EMULATED) || defined(BINCV_DSP_NATIVE)
#define BINCV_AREA_DSP 1
#endif
#endif
// A test build that asks for the DSP arm on a host gets it there instead of the host's
// own vector arm (impl/dsp.hpp). !__CUDACC__: a CUDA translation unit takes the
// portable arms, as every other x86 arm's gate does.
#if !defined(BINCV_DSP_EMULATED) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define BINCV_AREA_AVX2 1
#include <immintrin.h>
#elif !defined(BINCV_DSP_EMULATED) && defined(BINCV_HAVE_NEON) && defined(__aarch64__)
#define BINCV_AREA_NEON 1
#include <arm_neon.h>
#endif

// Whether the SWAR arm is on by default: off on x86, where it timed level with the
// scalar body on x86-64, which the compiler vectorizes; on elsewhere.
#if !defined(BINCV_AREA_SWAR_DEFAULT)
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define BINCV_AREA_SWAR_DEFAULT 0
#else
#define BINCV_AREA_SWAR_DEFAULT 1
#endif
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief One output row by the rule, pixel by pixel. **INTERNAL** -- the 16-bit path,
/// every arm's tail, and the oracle the arms are held to.
template <typename SrcT>
inline void areaHalfRowScalar(const SrcT* r0, const SrcT* r1, size_t outW, SrcT* out) {
    for (size_t x = 0; x < outW; ++x) {
        const uint32_t s = 2u + static_cast<uint32_t>(r0[2 * x]) + r0[2 * x + 1] + r1[2 * x] +
                           r1[2 * x + 1];
        out[x] = static_cast<SrcT>(s >> 2);
    }
}

#if defined(BINCV_AREA_SWAR)
/// @brief The 32-bit SWAR arm on or off. **INTERNAL.**
inline bool& areaHalfSwarEnabled() {
    static bool on = BINCV_AREA_SWAR_DEFAULT != 0;
    return on;
}

/// @brief Four outputs from two pair-sum words, each holding two 16-bit lane sums with
/// the rounding constant in: `[s0 s1]`, `[s2 s3]` -> bytes `o0 o1 o2 o3`. **INTERNAL.**
inline uint32_t areaHalfPack(uint32_t lo, uint32_t hi) {
    constexpr uint32_t m = 0x00FF00FFu;
    const uint32_t q0 = (lo >> 2) & m, q1 = (hi >> 2) & m;  // [o0 . o1 .], [o2 . o3 .]
    const uint32_t u0 = q0 | (q0 >> 8), u1 = q1 | (q1 >> 8);
    return (u0 & 0xFFFFu) | (u1 << 16);
}

/// @brief Four bytes of a row as one word, byte 0 in the low lane. **INTERNAL.**
inline uint32_t areaHalfLoad(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

/// @brief The 32-bit SWAR arm: no instruction beyond a plain 32-bit core's. **INTERNAL.**
inline void areaHalfRowSwar(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out) {
    constexpr uint32_t m = 0x00FF00FFu, rnd = 0x00020002u;
    size_t x = 0;
    for (; x + 4 <= outW; x += 4) {
        const uint32_t a0 = areaHalfLoad(r0 + 2 * x), a1 = areaHalfLoad(r0 + 2 * x + 4);
        const uint32_t b0 = areaHalfLoad(r1 + 2 * x), b1 = areaHalfLoad(r1 + 2 * x + 4);
        const uint32_t s0 = (a0 & m) + ((a0 >> 8) & m) + (b0 & m) + ((b0 >> 8) & m) + rnd;
        const uint32_t s1 = (a1 & m) + ((a1 >> 8) & m) + (b1 & m) + ((b1 >> 8) & m) + rnd;
        const uint32_t o = areaHalfPack(s0, s1);
        std::memcpy(out + x, &o, 4);
    }
    areaHalfRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x);
}
#endif

#if defined(BINCV_AREA_DSP)
/// @brief The DSP arm on or off, for the board's comparison and the tests. **INTERNAL.**
inline bool& areaHalfDspEnabled() {
    static bool on = true;
    return on;
}

/// @brief How the DSP arm sums a block. **INTERNAL.** Two forms, one switch, so the
/// board times both in one image:
/// - `Chain`: each lane sum is four dependent `uxtab16`, the rounding constant folded
///   into the first;
/// - `Tree`: the even and odd bytes summed in two independent pairs of `uxtab16` and
///   joined by one plain add, so the dependent chain is three deep instead of four.
///
/// `Tree` is the default. On a Cortex-M7 neither form is reliably the faster: their
/// order turns over with the layout of the image around them, though their own
/// instructions do not change. Inside the fused half-size sensor stage
/// (ops/areaHalfMedianEdgeStream.hpp) one image timed `Tree` at 1,157,212 cycles a
/// 752x480 frame against `Chain`'s 1,234,761, another at 1,129,099 against 1,098,233;
/// alone over a frame, 528,323 against 491,944 in one and 528,146 against 538,866 in
/// another. Either form moves by up to 9.5% between images, more than the gap between
/// them in any one.
enum class AreaHalfDspForm { Chain, Tree };

inline AreaHalfDspForm& areaHalfDspForm() {
    static AreaHalfDspForm f = AreaHalfDspForm::Tree;
    return f;
}

/// @brief Two pair-sum lanes of one row-pair word by the DSP form `F`. **INTERNAL.**
template <AreaHalfDspForm F>
inline uint32_t areaHalfLanesDsp(uint32_t a, uint32_t b) {
    constexpr uint32_t rnd = 0x00020002u;
    if constexpr (F == AreaHalfDspForm::Tree) {
        const uint32_t even = dsp::uxtab16(dsp::uxtab16(rnd, a), b);
        const uint32_t odd = dsp::uxtab16Ror8(dsp::uxtab16Ror8(0u, a), b);
        return even + odd;  // each lane at most 1,022: no carry crosses into the next
    } else {
        return dsp::uxtab16Ror8(dsp::uxtab16(dsp::uxtab16Ror8(dsp::uxtab16(rnd, a), a), b), b);
    }
}

/// @brief The DSP arm, four outputs a step. **INTERNAL.**
/// @note Eight outputs a step, two independent chains, measured slower on the M7
/// (537,692 against 517,073 cycles a 752x480 frame): the loop then runs out of
/// registers.
template <AreaHalfDspForm F>
inline void areaHalfRowDspForm(const uint8_t* r0, const uint8_t* r1, size_t outW,
                               uint8_t* out) {
    size_t x = 0;
    for (; x + 4 <= outW; x += 4) {
        const uint32_t a0 = dsp::loadWord(r0 + 2 * x), a1 = dsp::loadWord(r0 + 2 * x + 4);
        const uint32_t b0 = dsp::loadWord(r1 + 2 * x), b1 = dsp::loadWord(r1 + 2 * x + 4);
        const uint32_t o = areaHalfPack(areaHalfLanesDsp<F>(a0, b0), areaHalfLanesDsp<F>(a1, b1));
        std::memcpy(out + x, &o, 4);
    }
    areaHalfRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x);
}

inline void areaHalfRowDsp(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out) {
    if (areaHalfDspForm() == AreaHalfDspForm::Tree) {
        areaHalfRowDspForm<AreaHalfDspForm::Tree>(r0, r1, outW, out);
    } else {
        areaHalfRowDspForm<AreaHalfDspForm::Chain>(r0, r1, outW, out);
    }
}
#endif

#if defined(BINCV_AREA_AVX2)
/// @brief The AVX2 arm on or off. **INTERNAL.**
inline bool& areaHalfSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasAreaHalfSimd() {
    static const bool kYes = __builtin_cpu_supports("avx2");
    return kYes && areaHalfSimdEnabled();
}

/// @brief Sixteen rounded block means as 16-bit lanes, from 32 bytes of each row.
/// `maddubs` against ones sums each horizontal pair into a 16-bit lane, one add takes
/// the row below, and the rounding is an add and a shift. **INTERNAL.**
__attribute__((target("avx2"))) inline __m256i areaHalfLanesAvx2(const uint8_t* a,
                                                                 const uint8_t* b) {
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i s =
        _mm256_add_epi16(_mm256_maddubs_epi16(va, ones), _mm256_maddubs_epi16(vb, ones));
    return _mm256_srli_epi16(_mm256_add_epi16(s, _mm256_set1_epi16(2)), 2);
}

/// @brief Thirty-two outputs a step. The pack interleaves the two 128-bit halves, which
/// one permute puts back in order. **INTERNAL.**
__attribute__((target("avx2"))) inline void areaHalfRowAvx2(const uint8_t* r0,
                                                            const uint8_t* r1, size_t outW,
                                                            uint8_t* out) {
    size_t x = 0;
    for (; x + 32 <= outW; x += 32) {
        const __m256i lo = areaHalfLanesAvx2(r0 + 2 * x, r1 + 2 * x);
        const __m256i hi = areaHalfLanesAvx2(r0 + 2 * x + 32, r1 + 2 * x + 32);
        const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + x), p);
    }
    areaHalfRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x);
}
#elif defined(BINCV_AREA_NEON)
/// @brief The NEON arm on or off. **INTERNAL.**
inline bool& areaHalfSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasAreaHalfSimd() { return areaHalfSimdEnabled(); }

/// @brief Sixteen outputs a step: `uaddlp` sums each horizontal pair into a 16-bit lane,
/// `uadalp` adds the row below's, and `rshrn #2` is `(s + 2) >> 2` narrowed -- the
/// rule in one instruction. **INTERNAL.**
inline void areaHalfRowNeon(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out) {
    size_t x = 0;
    for (; x + 16 <= outW; x += 16) {
        const uint16x8_t s0 = vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * x)), vld1q_u8(r1 + 2 * x));
        const uint16x8_t s1 =
            vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * x + 16)), vld1q_u8(r1 + 2 * x + 16));
        vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(s0, 2), vrshrn_n_u16(s1, 2)));
    }
    areaHalfRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x);
}
#endif

/// @brief One output row from the two source rows it averages. **INTERNAL** -- the
/// body the whole-frame call and the streaming one (ops/areaHalfMedianEdgeStream.hpp)
/// both go through, so they cannot differ.
/// @param r0,r1 Source rows `2y` and `2y + 1`, `2 * outW` pixels each.
template <typename SrcT>
inline void areaHalfRow(const SrcT* r0, const SrcT* r1, size_t outW, SrcT* out) {
    static_assert(std::is_unsigned<SrcT>::value && sizeof(SrcT) <= 2,
                  "areaHalfRow: an unsigned 8- or 16-bit source");
    if constexpr (std::is_same<SrcT, uint8_t>::value) {
        const uint8_t* a = reinterpret_cast<const uint8_t*>(r0);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(r1);
        uint8_t* o = reinterpret_cast<uint8_t*>(out);
#if defined(BINCV_AREA_AVX2)
        if (hasAreaHalfSimd()) {
            areaHalfRowAvx2(a, b, outW, o);
            return;
        }
#elif defined(BINCV_AREA_NEON)
        if (hasAreaHalfSimd()) {
            areaHalfRowNeon(a, b, outW, o);
            return;
        }
#endif
#if defined(BINCV_AREA_DSP)
        if (areaHalfDspEnabled()) {
            areaHalfRowDsp(a, b, outW, o);
            return;
        }
#endif
#if defined(BINCV_AREA_SWAR)
        if (areaHalfSwarEnabled()) {
            areaHalfRowSwar(a, b, outW, o);
            return;
        }
#endif
        (void)a;
        (void)b;
        (void)o;
    }
    areaHalfRowScalar(r0, r1, outW, out);
}

}  // namespace impl

/// @brief Half size in each axis by the rounded mean of each 2x2 block.
/// **API TIER 1** -- equal to `cv::resize(src, dst, Size(width / 2, height / 2), 0, 0,
/// INTER_AREA)` for `CV_8UC1` and `CV_16UC1`.
/// @param src `width` x `height`, row-major, `srcStride` ELEMENTS between rows.
/// @param dst `width / 2` x `height / 2`, `dstStride` elements between rows.
/// @pre `width` and `height` even: only an exact factor of two is OpenCV's
/// `(a + b + c + d + 2) >> 2`. `src` and `dst` must not overlap.
/// @note Never allocates and never throws.
template <typename SrcT>
inline void resizeAreaHalf(const SrcT* src, size_t width, size_t height, size_t srcStride,
                           SrcT* dst, size_t dstStride) {
    static_assert(std::is_unsigned<SrcT>::value && sizeof(SrcT) <= 2,
                  "resizeAreaHalf: an unsigned 8- or 16-bit source");
    BINCV_ASSERT(width % 2 == 0 && height % 2 == 0,
                 "resizeAreaHalf: width and height must be even");
    if (width == 0 || height == 0) return;
    BINCV_ASSERT(src != nullptr && dst != nullptr,
                 "resizeAreaHalf: a non-empty image needs non-null pointers");
    BINCV_ASSERT(srcStride >= width && dstStride >= width / 2,
                 "resizeAreaHalf: a stride shorter than its row");
    for (size_t y = 0; y < height / 2; ++y) {
        impl::areaHalfRow(src + 2 * y * srcStride, src + (2 * y + 1) * srcStride, width / 2,
                          dst + y * dstStride);
    }
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
