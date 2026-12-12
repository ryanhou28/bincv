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
/// THREE ARMS FOR 8-BIT PIXELS, EACH SWITCHABLE
///
/// - the scalar body, which is also the 16-bit path and every row's tail;
/// - 32-bit SWAR: four outputs a step from two words of each row, the pair sums in
///   16-bit lanes, for a core with no DSP extension (`impl::areaHalfSwarEnabled`);
/// - the ARMv7E-M DSP extension: `uxtab16` adds bytes 0 and 2 of a word -- or 1 and 3,
///   rotated -- into two 16-bit lanes in one instruction, so a block's four pixels are
///   four instructions for two outputs, the rounding constant folded into the first
///   (`impl::areaHalfDspEnabled`, and `impl::areaHalfDspForm` for how the four are
///   scheduled).
///
/// The SWAR arm is the default only where it measured faster than the scalar body,
/// which a compiler free to vectorize the scalar loop is not obliged to allow.
///
/// @note Never allocates and never throws.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/error.hpp"
#include "../impl/dsp.hpp"

#if defined(BINCV_DSP_EMULATED) || defined(BINCV_DSP_NATIVE)
#define BINCV_AREA_DSP 1
#endif

// Whether the SWAR arm is on by default.
#if !defined(BINCV_AREA_SWAR_DEFAULT)
#define BINCV_AREA_SWAR_DEFAULT 1
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief The 32-bit SWAR arm on or off. **INTERNAL.**
inline bool& areaHalfSwarEnabled() {
    static bool on = BINCV_AREA_SWAR_DEFAULT != 0;
    return on;
}

#if defined(BINCV_AREA_DSP)
/// @brief The DSP arm on or off, for the board's comparison and the tests. **INTERNAL.**
inline bool& areaHalfDspEnabled() {
    static bool on = true;
    return on;
}
#endif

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

/// @brief Four outputs from two pair-sum words, each holding two 16-bit lane sums with
/// the rounding constant in: `[s0 s1]`, `[s2 s3]` -> bytes `o0 o1 o2 o3`. **INTERNAL.**
inline uint32_t areaHalfPack(uint32_t lo, uint32_t hi) {
    constexpr uint32_t m = 0x00FF00FFu;
    const uint32_t q0 = (lo >> 2) & m, q1 = (hi >> 2) & m;  // [o0 . o1 .], [o2 . o3 .]
    const uint32_t u0 = q0 | (q0 >> 8), u1 = q1 | (q1 >> 8);
    return (u0 & 0xFFFFu) | (u1 << 16);
}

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

#if defined(BINCV_AREA_DSP)
/// @brief How the DSP arm sums a block. **INTERNAL.** Three forms, one switch, so the
/// board times them in one image:
/// - `Chain`: each lane sum is four dependent `uxtab16`, the rounding constant folded
///   into the first;
/// - `Tree`: the even and odd bytes summed in two independent pairs of `uxtab16` and
///   joined by one plain add, so the dependent chain is three deep instead of four;
/// - `Mixed`: the first two outputs by `uxtab16`, the next two by SWAR, so the DSP
///   instructions and the plain ALU ones can issue side by side.
enum class AreaHalfDspForm { Chain, Tree, Mixed };

inline AreaHalfDspForm& areaHalfDspForm() {
    static AreaHalfDspForm f = AreaHalfDspForm::Chain;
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
        const uint32_t a0 = areaHalfLoad(r0 + 2 * x), a1 = areaHalfLoad(r0 + 2 * x + 4);
        const uint32_t b0 = areaHalfLoad(r1 + 2 * x), b1 = areaHalfLoad(r1 + 2 * x + 4);
        const uint32_t s0 = areaHalfLanesDsp<F>(a0, b0);
        uint32_t s1;
        if constexpr (F == AreaHalfDspForm::Mixed) {
            constexpr uint32_t m = 0x00FF00FFu, rnd = 0x00020002u;
            s1 = (a1 & m) + ((a1 >> 8) & m) + (b1 & m) + ((b1 >> 8) & m) + rnd;
        } else {
            s1 = areaHalfLanesDsp<F>(a1, b1);
        }
        const uint32_t o = areaHalfPack(s0, s1);
        std::memcpy(out + x, &o, 4);
    }
    areaHalfRowScalar(r0 + 2 * x, r1 + 2 * x, outW - x, out + x);
}

inline void areaHalfRowDsp(const uint8_t* r0, const uint8_t* r1, size_t outW, uint8_t* out) {
    switch (areaHalfDspForm()) {
        case AreaHalfDspForm::Tree:
            areaHalfRowDspForm<AreaHalfDspForm::Tree>(r0, r1, outW, out);
            return;
        case AreaHalfDspForm::Mixed:
            areaHalfRowDspForm<AreaHalfDspForm::Mixed>(r0, r1, outW, out);
            return;
        default:
            areaHalfRowDspForm<AreaHalfDspForm::Chain>(r0, r1, outW, out);
            return;
    }
}
#endif

/// @brief One output row from the two source rows it averages. **INTERNAL** -- the
/// body the whole-frame call and the streaming one (ops/areaHalfMedianEdgeStream.hpp)
/// both go through, so they cannot differ.
/// @param r0,r1 Source rows `2y` and `2y + 1`, `2 * outW` pixels each.
template <typename SrcT>
inline void areaHalfRow(const SrcT* r0, const SrcT* r1, size_t outW, SrcT* out) {
    if constexpr (sizeof(SrcT) == 1) {
        const uint8_t* a = reinterpret_cast<const uint8_t*>(r0);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(r1);
        uint8_t* o = reinterpret_cast<uint8_t*>(out);
#if defined(BINCV_AREA_DSP)
        if (areaHalfDspEnabled()) {
            areaHalfRowDsp(a, b, outW, o);
            return;
        }
#endif
        if (areaHalfSwarEnabled()) {
            areaHalfRowSwar(a, b, outW, o);
            return;
        }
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
    static_assert(sizeof(SrcT) <= 2, "resizeAreaHalf: an 8- or 16-bit source");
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
