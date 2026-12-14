#pragma once

/// @file dsp.hpp
/// @brief The ARMv7E-M DSP instructions binCV's DSP arms use, by one spelling that is
/// either the instruction or a portable model of it. **INTERNAL.**
///
/// ---------------------------------------------------------------------------
/// WHY A MODEL OF THE INSTRUCTIONS EXISTS
///
/// The DSP arms (the median, the edge test, the 2x2 area downsample) compile only
/// where `__ARM_FEATURE_SIMD32` is defined, which is an M-profile part and nothing a
/// test host is. Without a model they are checked only by board images, by hand, so
/// an edit to one could be structurally wrong and pass every host configuration.
///
/// `BINCV_EMULATE_DSP` is a TEST-ONLY define: it selects the DSP arms on any host and
/// runs them on the model below, so `verify.sh` holds them to the scalar rule on every
/// push, on x86-64 and aarch64 alike. It is never a build a caller should ship --
/// the model is a byte loop and is slower than the scalar body it stands in for.
///
/// ---------------------------------------------------------------------------
/// THE GE FLAGS ARE STATE, AND THE MODEL KEEPS THEM AS STATE
///
/// `usub8` and `uadd8` write the four APSR.GE bits as a side effect and `sel` reads
/// them, so a model that returned the flags would not be the same program. The model
/// keeps them in a thread-local word, written and read in the order the arm's source
/// gives, which is the order the compiler keeps them in on the part.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/error.hpp"  // the ABI namespace

#if defined(BINCV_EMULATE_DSP)
#define BINCV_DSP_EMULATED 1
#elif defined(__ARM_FEATURE_SIMD32) && !defined(__CUDACC__)
#define BINCV_DSP_NATIVE 1
#include <arm_acle.h>
#endif

#if defined(BINCV_DSP_EMULATED) || defined(BINCV_DSP_NATIVE)
namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {
namespace dsp {

#if defined(BINCV_DSP_NATIVE)

inline uint32_t usub8(uint32_t a, uint32_t b) { return __usub8(a, b); }
inline uint32_t uadd8(uint32_t a, uint32_t b) { return __uadd8(a, b); }
inline uint32_t sel(uint32_t a, uint32_t b) { return __sel(a, b); }
inline uint32_t uqsub8(uint32_t a, uint32_t b) { return __uqsub8(a, b); }
inline uint32_t uqadd8(uint32_t a, uint32_t b) { return __uqadd8(a, b); }
inline uint32_t usad8(uint32_t a, uint32_t b) { return __usad8(a, b); }
inline uint32_t usada8(uint32_t a, uint32_t b, uint32_t acc) { return __usada8(a, b, acc); }
inline uint32_t uxtab16(uint32_t acc, uint32_t x) { return __uxtab16(acc, x); }

/// `uxtab16 d, acc, x, ror #8`: bytes 1 and 3 of `x` added into the two halfword
/// lanes. GCC does not fold a rotation into the intrinsic's operand, so it is spelled
/// out.
inline uint32_t uxtab16Ror8(uint32_t acc, uint32_t x) {
    uint32_t d;
    __asm__("uxtab16 %0, %1, %2, ror #8" : "=r"(d) : "r"(acc), "r"(x));
    return d;
}

#else  // BINCV_DSP_EMULATED

/// The four APSR.GE bits, one per byte lane, as the last `usub8` or `uadd8` left them.
inline uint32_t& geFlags() {
    static thread_local uint32_t ge = 0;
    return ge;
}

inline uint32_t lane(uint32_t v, unsigned i) { return (v >> (8u * i)) & 0xFFu; }

/// Lane-wise `a - b`, modulo 256; GE[i] is `a_i >= b_i`.
inline uint32_t usub8(uint32_t a, uint32_t b) {
    uint32_t r = 0, ge = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t x = lane(a, i), y = lane(b, i);
        r |= ((x - y) & 0xFFu) << (8u * i);
        ge |= (x >= y ? 1u : 0u) << i;
    }
    geFlags() = ge;
    return r;
}

/// Lane-wise `a + b`, modulo 256; GE[i] is the lane's carry out.
inline uint32_t uadd8(uint32_t a, uint32_t b) {
    uint32_t r = 0, ge = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t s = lane(a, i) + lane(b, i);
        r |= (s & 0xFFu) << (8u * i);
        ge |= (s >= 256u ? 1u : 0u) << i;
    }
    geFlags() = ge;
    return r;
}

/// Byte `i` from `a` where GE[i] is set, else from `b`.
inline uint32_t sel(uint32_t a, uint32_t b) {
    const uint32_t ge = geFlags();
    uint32_t r = 0;
    for (unsigned i = 0; i < 4; ++i) {
        r |= (((ge >> i) & 1u) ? lane(a, i) : lane(b, i)) << (8u * i);
    }
    return r;
}

/// Lane-wise `a - b`, saturating at 0.
inline uint32_t uqsub8(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t x = lane(a, i), y = lane(b, i);
        r |= (x > y ? x - y : 0u) << (8u * i);
    }
    return r;
}

/// Lane-wise `a + b`, saturating at 255.
inline uint32_t uqadd8(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t s = lane(a, i) + lane(b, i);
        r |= (s > 255u ? 255u : s) << (8u * i);
    }
    return r;
}

/// The sum of the four lanes' absolute differences.
inline uint32_t usad8(uint32_t a, uint32_t b) {
    uint32_t s = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t x = lane(a, i), y = lane(b, i);
        s += x > y ? x - y : y - x;
    }
    return s;
}

inline uint32_t usada8(uint32_t a, uint32_t b, uint32_t acc) { return acc + usad8(a, b); }

/// Bytes 0 and 2 of `x`, zero-extended, added into `acc`'s two halfword lanes, each
/// modulo 2^16.
inline uint32_t uxtab16(uint32_t acc, uint32_t x) {
    const uint32_t lo = ((acc & 0xFFFFu) + (x & 0xFFu)) & 0xFFFFu;
    const uint32_t hi = ((acc >> 16) + ((x >> 16) & 0xFFu)) & 0xFFFFu;
    return lo | (hi << 16);
}

inline uint32_t uxtab16Ror8(uint32_t acc, uint32_t x) {
    return uxtab16(acc, (x >> 8) | (x << 24));
}

#endif

/// @brief Four bytes of a row as one word, byte 0 in the low lane. One `ldr` on the
/// part, aligned or not.
inline uint32_t loadWord(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

/// @brief The word at byte `o` of a row of `width` bytes, with every byte at or past
/// `width` read as zero and never loaded. **The row's last word, partial or past the
/// end**: a whole word inside the row is one load, anything else is assembled.
inline uint32_t loadWordTail(const uint8_t* row, size_t o, size_t width) {
    if (o >= width) return 0u;
    if (width - o >= 4) return loadWord(row + o);
    uint32_t v = 0;
    for (size_t i = 0; o + i < width; ++i) v |= static_cast<uint32_t>(row[o + i]) << (8 * i);
    return v;
}

}  // namespace dsp
}  // namespace impl
}  // inline namespace BINCV_ABI_NAMESPACE
}  // namespace bincv
#endif
