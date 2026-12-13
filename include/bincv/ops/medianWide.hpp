#pragma once

/// @file medianWide.hpp
/// @brief Median filter on a WIDE (8- or 16-bit) image over a caller-chosen
/// neighbourhood. **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// WHY THIS EXISTS ALONGSIDE ops/denoise.hpp
///
/// [ops/denoise.hpp](denoise.hpp) implements the same neighbourhood for BINARY
/// input, where median collapses to `maj3` -- one expression, 32 pixels per word.
/// That is the right kernel and it is not going anywhere.
///
/// But the reference pipeline (the visual-inertial odometry system, not in this
/// repository, that binCV was built to serve stage by stage; see
/// docs/ARCHITECTURE.md) filters the **grayscale** image, BEFORE binarization: its
/// frontend runs a three-sample median and only then its edge threshold. A
/// binary-only median cannot sit where the reference puts it, so a caller that
/// wanted the reference's pipeline would have to borrow OpenCV for this one step.
///
/// ---------------------------------------------------------------------------
/// THE NEIGHBOURHOOD IS THE CALLER'S, AND THE REFERENCE HAS TWO OF THEM
///
/// The reference pipeline's denoiser carries a three-sample median -- the
/// asymmetric L, `p1` above / `p2` center / `p3` right -- **and** a five-sample
/// one, the plus. Both ship here as named constants, and an
/// arbitrary offset set is a template argument rather than a fork.
///
/// This is emphatically NOT `cv::medianBlur`, whose neighbourhood is a square and
/// whose border is replicated. Tier 3, and the name is not borrowed.
///
/// ---------------------------------------------------------------------------
/// THE BORDER IS ZERO FILL, AND THAT IS THE REFERENCE'S, NOT A CHOICE
///
/// The reference builds its shifted neighbours as `cv::Mat::zeros` and copies the
/// overlapping region in, so the row and column that fall off the edge KEEP THE
/// ZEROS. A pixel at the top row therefore takes its median against a 0, not
/// against a replicated or reflected neighbour. ops/denoise.hpp records the same
/// rule for the same reason.

// BEFORE THE GATE, NOT AFTER. This header defines BINCV_HAVE_NEON from the
// compiler's own macros on aarch64, so an include-only integration still gets the
// NEON kernels. Relying on transitive inclusion would not do -- this file evaluates
// its gate before its first core include.
#include "../core/simd.hpp"

#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"

// !__CUDACC__: a CUDA translation unit takes the portable arm, matching every
// other x86 arm's gate (impl/binMat_impl.hpp has the full note).
#include "../impl/dsp.hpp"

// BINCV_DSP_EMULATED first: a test build that asks for the DSP arm on a host gets
// it there instead of the host's own vector arm (impl/dsp.hpp).
#if defined(BINCV_DSP_EMULATED)
#define BINCV_MEDIAN_DSP 1
#include <cstring>
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define BINCV_MEDIAN_AVX2 1
#include <immintrin.h>
#elif defined(BINCV_HAVE_NEON) && defined(__aarch64__)
#define BINCV_MEDIAN_NEON 1
#include <arm_neon.h>
#elif defined(BINCV_DSP_NATIVE)
// The ARMv7E-M / ARMv8-M DSP extension: four byte lanes in a general register, which
// on a core with no vector unit is the widest arithmetic there is.
#define BINCV_MEDIAN_DSP 1
#include <cstring>
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief One sample position, relative to the pixel being written. **API TIER 3.**
struct MedianOffset {
    int dy;
    int dx;
};

/// @brief A neighbourhood: `K` offsets, `K` odd so the median is a single element.
/// **API TIER 3.**
template <size_t K>
struct MedianPattern {
    static_assert(K % 2 == 1, "a median needs an odd number of samples");
    MedianOffset offset[K];
};

/// @brief The reference pipeline's three-sample median: above, center, right.
/// **API TIER 3.**
/// @note An asymmetric **L**, not a line and not a square. It is chosen for what it
/// costs in race logic, not for isotropy, which is why no OpenCV kernel
/// matches it.
inline constexpr MedianPattern<3> kMedianReferenceL{{{-1, 0}, {0, 0}, {0, 1}}};

/// @brief The reference pipeline's five-sample median: the plus. **API TIER 3.**
inline constexpr MedianPattern<5> kMedianReferencePlus{
    {{0, 0}, {0, 1}, {1, 0}, {0, -1}, {-1, 0}}};

namespace impl {

#if defined(BINCV_MEDIAN_AVX2)
/// @brief Force the portable arm, for the benchmark and the tests. **INTERNAL.**
inline bool& medianSimdEnabled() {
    static bool on = true;
    return on;
}

/// @brief Is AVX2 present? Asked once, not once per row. **INTERNAL.**
inline bool hasMedianSimd() {
    static const bool kYes = __builtin_cpu_supports("avx2");
    return kYes && medianSimdEnabled();
}

/// @brief `med3` for thirty-two pixels: `max(min(a,b), min(max(a,b), c))`.
__attribute__((target("avx2"))) inline void med3Store(const uint8_t* a, const uint8_t* b,
                                                      const uint8_t* c, uint8_t* out) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
    const __m256i lo = _mm256_min_epu8(va, vb);
    const __m256i hi = _mm256_max_epu8(va, vb);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                        _mm256_max_epu8(lo, _mm256_min_epu8(hi, vc)));
}
#elif defined(BINCV_MEDIAN_NEON)
/// @brief Force the portable arm, for the benchmark and the tests. **INTERNAL.**
inline bool& medianSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasMedianSimd() { return medianSimdEnabled(); }

/// @brief `med3` for sixteen pixels. NEON is baseline on aarch64; nothing to dispatch on.
inline void med3Store(const uint8_t* a, const uint8_t* b, const uint8_t* c, uint8_t* out) {
    const uint8x16_t va = vld1q_u8(a), vb = vld1q_u8(b), vc = vld1q_u8(c);
    const uint8x16_t lo = vminq_u8(va, vb);
    const uint8x16_t hi = vmaxq_u8(va, vb);
    vst1q_u8(out, vmaxq_u8(lo, vminq_u8(hi, vc)));
}
#elif defined(BINCV_MEDIAN_DSP)
inline bool& medianSimdEnabled() {
    static bool on = true;
    return on;
}

inline bool hasMedianSimd() { return medianSimdEnabled(); }

/// @brief Sixteen medians of three, four byte lanes at a time. `usub8` leaves each
/// lane's `a >= b` in its GE flag and `sel` picks by it, so a byte min or max is two
/// instructions; the median is three of them sharing one compare.
inline void med3Store(const uint8_t* a, const uint8_t* b, const uint8_t* c, uint8_t* out) {
    for (size_t o = 0; o < 16; o += 4) {
        uint32_t va, vb, vc;
        std::memcpy(&va, a + o, 4);
        std::memcpy(&vb, b + o, 4);
        std::memcpy(&vc, c + o, 4);
        (void)dsp::usub8(va, vb);  // GE[i]: a_i >= b_i
        const uint32_t lo = dsp::sel(vb, va);
        const uint32_t hi = dsp::sel(va, vb);
        (void)dsp::usub8(hi, vc);  // GE[i]: hi_i >= c_i
        const uint32_t m = dsp::sel(vc, hi);
        (void)dsp::usub8(lo, m);   // GE[i]: lo_i >= m_i
        const uint32_t med = dsp::sel(lo, m);
        std::memcpy(out + o, &med, 4);
    }
}

/// @brief Force the unaligned arm on rows the aligned one could serve, so the board
/// can time the two in one image. **INTERNAL.**
inline bool& medianAlignedRowEnabled() {
    static bool on = true;
    return on;
}

inline uint32_t medianLoad4(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

/// @brief Four medians of three: `max(min(a, b), min(max(a, b), c))`, seven DSP
/// instructions sharing three compares. **INTERNAL.**
inline uint32_t med3Word(uint32_t a, uint32_t b, uint32_t c) {
    (void)dsp::usub8(a, b);  // GE[i]: a_i >= b_i
    const uint32_t lo = dsp::sel(b, a);
    const uint32_t hi = dsp::sel(a, b);
    (void)dsp::usub8(hi, c);
    const uint32_t m = dsp::sel(c, hi);
    (void)dsp::usub8(lo, m);
    return dsp::sel(lo, m);
}

/// @brief Use `med3WordDiff` (on) or `med3Word` (off) on aligned rows, so the board can
/// time the two in one image. **INTERNAL.**
inline bool& medianDiffFormEnabled() {
    static bool on = false;
    return on;
}

/// @brief The same four medians from three saturating differences and four plain adds.
/// **INTERNAL.**
/// @note `d = uqsub8(a, b)` is `a - b` in each lane where that is positive and 0 where it
/// is not, so `a - d` is `min(a, b)` and `b + d` is `max(a, b)`, and neither borrows or
/// carries out of its lane: every lane's result is a byte. The other two steps are the
/// same identity. Seven instructions as `med3Word`, but only three are DSP instructions,
/// which issue one a cycle on the M7; the four adds issue beside them.
inline uint32_t med3WordDiff(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t d = dsp::uqsub8(a, b);
    const uint32_t lo = a - d, hi = b + d;
    const uint32_t mn = hi - dsp::uqsub8(hi, c);
    return lo + dsp::uqsub8(mn, lo);
}

// ==================================================================
// ON ALIGNED ROWS, THE RIGHT-HAND SAMPLE IS SHIFTED, NOT LOADED.
//
// The sixteen-pixel arm above reads the sample one column right with a load one
// byte off alignment, which on this core takes 3 cycles where an aligned one issues
// two to a cycle. When the rows are 4-byte aligned and a whole number of words, the
// word one byte on is funnel-shifted out of the row's own aligned words instead,
// `(s >> 8) | (n << 24)`. The word after the row's last is taken as zero, which IS
// the border: the last column's right-hand sample is outside the row and reads as
// zero. So is a missing row, so the arm covers every column of every row, the
// border included, and nothing is left to the scalar body.

/// @brief Whether `pattern` is the shape the aligned arm serves: two samples in
/// column 0 and one in column +1 of the same row as one of them. **INTERNAL.**
/// @param a,b The two column-0 samples; `b` shares its row with `r`, the column-+1 one.
template <size_t K>
inline bool medianAlignedShape(const MedianPattern<K>& pattern, size_t& a, size_t& b,
                               size_t& r) {
    if constexpr (K != 3) {
        (void)pattern; (void)a; (void)b; (void)r;
        return false;
    } else {
        r = K;
        for (size_t k = 0; k < K; ++k) {
            if (pattern.offset[k].dx == 1) r = k;
        }
        if (r == K) return false;
        const size_t o0 = r == 0 ? 1 : 0, o1 = r == 2 ? 1 : 2;
        if (pattern.offset[o0].dx != 0 || pattern.offset[o1].dx != 0) return false;
        if (pattern.offset[o1].dy == pattern.offset[r].dy) {
            a = o0;
            b = o1;
        } else if (pattern.offset[o0].dy == pattern.offset[r].dy) {
            a = o1;
            b = o0;
        } else {
            return false;
        }
        return true;
    }
}

#if defined(BINCV_SENSOR_ASM) && defined(BINCV_DSP_NATIVE) && defined(__thumb2__)
#define BINCV_MEDIAN_ASM 1
/// @brief Use the assembly loop below on aligned rows with a row above (on), or the C
/// forms (off). **INTERNAL.** Compiled only where `BINCV_SENSOR_ASM` asks for it.
inline bool& medianAsmEnabled() {
    static bool on = true;
    return on;
}

/// @brief The first `2 * pairs` words of an aligned row of medians, two words a step,
/// scheduled by hand for the Cortex-M7. **INTERNAL.**
/// @pre `a`, `b` and `out` 4-byte aligned, `pairs >= 1`, and the row `b` has at least
/// `2 * pairs + 1` words: the step's last right-hand word is read, never past it.
/// @note Each word is the median by clamping: with `d = uqsub8(a, s)`, `lo = a - d` and
/// `hi = s + d` are `min(a, s)` and `max(a, s)`, and `c + uqsub8(lo, c) - uqsub8(c, hi)`
/// is `c` clamped to `[lo, hi]`, which is `med3(a, s, c)`; no lane borrows or carries,
/// because every partial result is a byte. Three DSP instructions a word, which issue one
/// a cycle, and nine others, which issue beside them; each `uqsub8`'s result is read two
/// instructions on, because it takes two cycles to deliver.
inline void medianPairsAsm(const uint8_t* a, const uint8_t* b, uint8_t* out, size_t pairs) {
    uint32_t s = medianLoad4(b);
    uint32_t n0, n1, a0, a1, d0, d1, c0, c1;
    __asm__ volatile(
        "1:\n\t"
        "ldr     %[n0], [%[pb], #4]\n\t"
        "ldr     %[a0], [%[pa]], #8\n\t"
        "lsr     %[c0], %[s], #8\n\t"
        "ldr     %[n1], [%[pb], #8]!\n\t"
        "uqsub8  %[d0], %[a0], %[s]\n\t"
        "orr     %[c0], %[c0], %[n0], lsl #24\n\t"
        "ldr     %[a1], [%[pa], #-4]\n\t"
        "lsr     %[c1], %[n0], #8\n\t"
        "uqsub8  %[d1], %[a1], %[n0]\n\t"
        "orr     %[c1], %[c1], %[n1], lsl #24\n\t"
        "sub     %[a0], %[a0], %[d0]\n\t"
        "add     %[d0], %[s], %[d0]\n\t"
        "sub     %[a1], %[a1], %[d1]\n\t"
        "add     %[d1], %[n0], %[d1]\n\t"
        "uqsub8  %[a0], %[a0], %[c0]\n\t"
        "mov     %[s], %[n1]\n\t"
        "uqsub8  %[d0], %[c0], %[d0]\n\t"
        "uqsub8  %[a1], %[a1], %[c1]\n\t"
        "add     %[c0], %[c0], %[a0]\n\t"
        "uqsub8  %[d1], %[c1], %[d1]\n\t"
        "sub     %[c0], %[c0], %[d0]\n\t"
        "add     %[c1], %[c1], %[a1]\n\t"
        "str     %[c0], [%[po]], #8\n\t"
        "sub     %[c1], %[c1], %[d1]\n\t"
        "str     %[c1], [%[po], #-4]\n\t"
        "subs    %[k], %[k], #1\n\t"
        "bne     1b\n\t"
        : [pa] "+r"(a), [pb] "+r"(b), [po] "+r"(out), [k] "+r"(pairs), [s] "+r"(s),
          [n0] "=&r"(n0), [n1] "=&r"(n1), [a0] "=&r"(a0), [a1] "=&r"(a1), [d0] "=&r"(d0),
          [d1] "=&r"(d1), [c0] "=&r"(c0), [c1] "=&r"(c1)
        :
        : "cc", "memory");
}
#endif

/// @brief One row of medians from aligned rows, sixteen pixels a step. **INTERNAL.**
/// @param a The row of the second column-0 sample, or null (reads as zero).
/// @param b The row holding both the column-0 and the column-+1 sample.
/// @pre `b` and `out` 4-byte aligned, `a` too when not null; `width % 4 == 0`.
/// @tparam kDiff `med3WordDiff` rather than `med3Word`.
template <bool kZeroA, bool kDiff>
inline void medianRowAlignedL(const uint8_t* __restrict a, const uint8_t* __restrict b,
                              size_t width, uint8_t* __restrict out) {
    const size_t words = width / 4;
    uint32_t s = medianLoad4(b);
    size_t i = 0;
    const auto word = [&](size_t j, uint32_t n) {
        const uint32_t va = kZeroA ? 0u : medianLoad4(a + 4 * j);
        const uint32_t c = (s >> 8) | (n << 24);
        const uint32_t m = kDiff ? med3WordDiff(va, s, c) : med3Word(va, s, c);
        std::memcpy(out + 4 * j, &m, 4);
        s = n;
    };
    for (; i + 4 < words; i += 4) {
        word(i, medianLoad4(b + 4 * i + 4));
        word(i + 1, medianLoad4(b + 4 * i + 8));
        word(i + 2, medianLoad4(b + 4 * i + 12));
        word(i + 3, medianLoad4(b + 4 * i + 16));
    }
    for (; i + 1 < words; ++i) word(i, medianLoad4(b + 4 * i + 4));
    word(i, 0u);
}

#if defined(BINCV_MEDIAN_ASM)
/// @brief `medianRowAlignedL` with a row above, its words but the last one or two through
/// `medianPairsAsm`. **INTERNAL.**
/// @pre As `medianRowAlignedL`, and `width >= 12`.
inline void medianRowAlignedAsm(const uint8_t* __restrict a, const uint8_t* __restrict b,
                                size_t width, uint8_t* __restrict out) {
    const size_t words = width / 4;
    const size_t pairs = (words - 1) / 2;
    medianPairsAsm(a, b, out, pairs);
    uint32_t s = medianLoad4(b + 8 * pairs);
    for (size_t j = 2 * pairs; j < words; ++j) {
        const uint32_t n = j + 1 < words ? medianLoad4(b + 4 * j + 4) : 0u;
        const uint32_t m = med3WordDiff(medianLoad4(a + 4 * j), s, (s >> 8) | (n << 24));
        std::memcpy(out + 4 * j, &m, 4);
        s = n;
    }
}
#endif
#endif

/// @brief One pixel by the scalar rule, border included. **INTERNAL.**
/// @note The vector sweep covers the interior and calls this for everything else, so
/// the out-of-range-reads-as-zero rule stays written down exactly once.
/// @brief The pattern's horizontal reach: every `x` in `[lo, hi)` has all its samples
/// inside a row of `width`. **INTERNAL.** Empty when the row is narrower than the
/// pattern.
template <size_t K>
inline void medianInterior(const MedianPattern<K>& pattern, size_t width, size_t& lo,
                           size_t& hi) {
    int dxLo = 0, dxHi = 0;
    for (size_t k = 0; k < K; ++k) {
        dxLo = pattern.offset[k].dx < dxLo ? pattern.offset[k].dx : dxLo;
        dxHi = pattern.offset[k].dx > dxHi ? pattern.offset[k].dx : dxHi;
    }
    lo = static_cast<size_t>(-dxLo);
    const size_t reach = static_cast<size_t>(dxHi);
    hi = width > reach ? width - reach : 0;
    // A row narrower than the pattern's reach has no interior, and neither bound may
    // pass the row's end: the border sweeps run [0, lo) and [hi, width).
    if (lo > width) lo = width;
    if (hi < lo) hi = lo;
}

/// @brief The median of K samples, in place: `v[K / 2]` after the call. **INTERNAL.**
/// @note For three samples, `max(min(a, b), min(max(a, b), c))` -- the same function
/// as the vector arm's, and as the insertion sort, with no branch. Every larger
/// pattern sorts: `K` is 3 or 5 in every shipped pattern and odd by static_assert,
/// so the sort is a handful of compares fully unrolled.
template <size_t K, typename SrcT>
inline SrcT medianOf(SrcT (&v)[K]) {
    if constexpr (K == 3) {
        const SrcT lo = v[0] < v[1] ? v[0] : v[1];
        const SrcT hi = v[0] < v[1] ? v[1] : v[0];
        const SrcT m = hi < v[2] ? hi : v[2];
        return lo > m ? lo : m;
    } else {
        for (size_t i = 1; i < K; ++i) {
            SrcT key = v[i];
            size_t j = i;
            while (j > 0 && v[j - 1] > key) {
                v[j] = v[j - 1];
                --j;
            }
            v[j] = key;
        }
        return v[K / 2];
    }
}

/// @brief One output row. **INTERNAL** -- the body every row of every entry point
/// goes through, so the whole-frame call and the streaming one
/// (ops/medianEdgeStream.hpp) cannot differ.
/// @param rows `rows[k]` is the source row that `pattern.offset[k]` lands on, or
/// null when that row is outside the image -- the vertical border is the caller's,
/// and a null row reads as zero. The horizontal border is this function's, and
/// reads as zero too.
template <size_t K, typename SrcT>
inline void medianRow(const SrcT* const (&rows)[K], size_t width, SrcT* out,
                      const MedianPattern<K>& pattern) {
#if defined(BINCV_MEDIAN_DSP)
    if constexpr (K == 3 && sizeof(SrcT) == 1) {
        size_t ka = 0, kb = 0, kr = 0;
        if (hasMedianSimd() && medianAlignedRowEnabled() && width % 4 == 0 && width > 0 &&
            medianAlignedShape(pattern, ka, kb, kr) && rows[kb] != nullptr &&
            rows[kr] == rows[kb] &&
            ((reinterpret_cast<uintptr_t>(rows[ka]) | reinterpret_cast<uintptr_t>(rows[kb]) |
              reinterpret_cast<uintptr_t>(out)) & 3u) == 0) {
            const uint8_t* ra = reinterpret_cast<const uint8_t*>(rows[ka]);
            const uint8_t* rb = reinterpret_cast<const uint8_t*>(rows[kb]);
            uint8_t* o = reinterpret_cast<uint8_t*>(out);
            const bool diff = medianDiffFormEnabled();
#if defined(BINCV_MEDIAN_ASM)
            if (ra != nullptr && medianAsmEnabled() && width >= 12) {
                medianRowAlignedAsm(ra, rb, width, o);
                return;
            }
#endif
            if (ra == nullptr) {
                if (diff) {
                    medianRowAlignedL<true, true>(nullptr, rb, width, o);
                } else {
                    medianRowAlignedL<true, false>(nullptr, rb, width, o);
                }
            } else if (diff) {
                medianRowAlignedL<false, true>(ra, rb, width, o);
            } else {
                medianRowAlignedL<false, false>(ra, rb, width, o);
            }
            return;
        }
    }
#endif
    size_t lo = 0, hi = 0;
    medianInterior(pattern, width, lo, hi);
    bool allRows = true;
    for (size_t k = 0; k < K; ++k) allRows = allRows && rows[k] != nullptr;
    if (!allRows) lo = hi = width;  // no interior: every pixel takes the checked path

    // The checked sample: the border rule, in one place.
    const auto checked = [&](size_t x) {
        SrcT v[K];
        for (size_t k = 0; k < K; ++k) {
            const long long sx = static_cast<long long>(x) + pattern.offset[k].dx;
            v[k] = (rows[k] != nullptr && sx >= 0 && sx < static_cast<long long>(width))
                       ? rows[k][static_cast<size_t>(sx)]
                       : SrcT{0};
        }
        out[x] = medianOf<K, SrcT>(v);
    };

    for (size_t x = 0; x < lo; ++x) checked(x);

    size_t x = lo;
#if defined(BINCV_MEDIAN_AVX2) || defined(BINCV_MEDIAN_NEON) || defined(BINCV_MEDIAN_DSP)
    // ==================================================================
    // THE THREE-SAMPLE MEDIAN IS MIN AND MAX, AND NOTHING ELSE.
    //
    // med3(a, b, c) = max(min(a, b), min(max(a, b), c))
    //
    // Five register operations for as many pixels as fit — thirty-two on AVX2, sixteen
    // on NEON — against a scalar sorting network **and three bounds-checked gathers**
    // per pixel. The first end-to-end profile put this kernel at **78% of the
    // whole pipeline** the moment it was wired in, which is what made it worth
    // writing.
    //
    // ONLY THE INTERIOR: every sample of every pixel it covers is inside its row.
    if constexpr (K == 3 && sizeof(SrcT) == 1) {
#if defined(BINCV_MEDIAN_AVX2)
        constexpr size_t kStep = 32;
#else
        constexpr size_t kStep = 16;
#endif
        if (hasMedianSimd()) {
            const ptrdiff_t d0 = pattern.offset[0].dx, d1 = pattern.offset[1].dx,
                            d2 = pattern.offset[2].dx;
            for (; x + kStep <= hi; x += kStep) {
                const ptrdiff_t xi = static_cast<ptrdiff_t>(x);
                med3Store(reinterpret_cast<const uint8_t*>(rows[0] + (xi + d0)),
                          reinterpret_cast<const uint8_t*>(rows[1] + (xi + d1)),
                          reinterpret_cast<const uint8_t*>(rows[2] + (xi + d2)),
                          reinterpret_cast<uint8_t*>(out + x));
            }
        }
    }
#endif
    // The interior, one pixel at a time: no bounds test, because [lo, hi) is where
    // none is needed. The row pointers and column offsets are copied into locals
    // first: `out` is a byte pointer, which may alias anything, so a sample spelled
    // `rows[k][x + pattern.offset[k].dx]` would be reloaded after every store.
    if (x < hi) {
        const SrcT* r[K];
        ptrdiff_t d[K];
        for (size_t k = 0; k < K; ++k) {
            r[k] = rows[k];
            d[k] = pattern.offset[k].dx;
        }
        if constexpr (K == 3) {
            const SrcT* const r0 = r[0];
            const SrcT* const r1 = r[1];
            const SrcT* const r2 = r[2];
            const ptrdiff_t d0 = d[0], d1 = d[1], d2 = d[2];
            for (; x < hi; ++x) {
                const ptrdiff_t xi = static_cast<ptrdiff_t>(x);
                SrcT v[3] = {r0[xi + d0], r1[xi + d1], r2[xi + d2]};
                out[x] = medianOf<3, SrcT>(v);
            }
        } else {
            for (; x < hi; ++x) {
                const ptrdiff_t xi = static_cast<ptrdiff_t>(x);
                SrcT v[K];
                for (size_t k = 0; k < K; ++k) v[k] = r[k][xi + d[k]];
                out[x] = medianOf<K, SrcT>(v);
            }
        }
    }

    for (; x < width; ++x) checked(x);
}

}  // namespace impl

/// @brief Median filter over a caller-chosen neighbourhood. **API TIER 3.**
/// @param src,dst Row-major, strides in ELEMENTS. **`src` and `dst` must not alias**
/// -- every output reads neighbours that a partial in-place write would have
/// already changed.
/// @note Out-of-range samples read as **zero**; see the border note above.
/// @note Never allocates and never throws.
template <size_t K, typename SrcT>
inline void medianWide(const SrcT* src, size_t width, size_t height, size_t srcStride,
                       SrcT* dst, size_t dstStride, const MedianPattern<K>& pattern) {
    BINCV_ASSERT(src != dst, "medianWide: src and dst must not alias");
    if (width == 0 || height == 0) return;
    BINCV_ASSERT(src != nullptr && dst != nullptr,
                 "medianWide: a non-empty image needs non-null pointers");

    // Row by row through the one body every entry point shares. The vertical border
    // is applied here: a sample row outside the image is handed over as null.
    for (size_t y = 0; y < height; ++y) {
        const SrcT* rows[K];
        for (size_t k = 0; k < K; ++k) {
            const long long sy = static_cast<long long>(y) + pattern.offset[k].dy;
            rows[k] = (sy >= 0 && sy < static_cast<long long>(height))
                          ? src + static_cast<size_t>(sy) * srcStride
                          : nullptr;
        }
        impl::medianRow<K, SrcT>(rows, width, dst + y * dstStride, pattern);
    }
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
