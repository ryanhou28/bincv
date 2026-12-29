#pragma once

/// @file cornerGroups.hpp
/// @brief Which eight-pixel groups of a response row can be non-zero: the bit-sliced
/// response (impl/cornerSliced.hpp) writes the bitmap and the sweep
/// (impl/cornerSweep.hpp) skips the groups it leaves clear. **INTERNAL.** Compiled where
/// `BINCV_CORNER_GROUP_SKIP` asks for it.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "cornerConfig.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

#if BINCV_CORNER_GROUP_SKIP
// ---------------------------------------------------------------------------
// WHICH GROUPS OF A RESPONSE ROW CAN BE NON-ZERO
//
// The bit-sliced response already knows, per eight pixels, whether any count in
// the window is non-zero -- it skips the gather and the transpose of a group that
// has none. A response row hands that on to a `GroupBits`, which keeps it as a
// bitmap, bit `g` for pixels `[8g, 8g + 8)`: a clear bit means every response in the
// group is exactly 0, a set bit only that one may not be.
//
// Every caller but the sweep passes a sink with no bitmap and pays a null test per
// non-empty group. A sink type that did nothing would instead be a second copy of
// the 12 KB row body, and in the tracker image that growth alone moved GCC's
// inlining of Lucas-Kanade's hot loop.
// ---------------------------------------------------------------------------

/// @brief A response row's group flags, as a bitmap of 32-bit words, or dropped when
/// `bits` is null. **INTERNAL.**
struct GroupBits {
    uint32_t* bits = nullptr;
    /// Every group of a row `width` pixels wide marked zero.
    void clear(size_t width) const {
        if (bits == nullptr) return;
        for (size_t i = 0; i < (width + 255) / 256; ++i) bits[i] = 0;
    }
    /// The group holding pixel `x0` -- a multiple of 8 -- marked possibly non-zero.
    void mark(size_t x0) const {
        if (bits != nullptr) bits[x0 / 256] |= uint32_t{1} << (x0 / 8 % 32);
    }
    /// Every group marked, for a response computed without the flags.
    void markAll(size_t width) const {
        if (bits == nullptr) return;
        for (size_t i = 0; i < (width + 255) / 256; ++i) bits[i] = ~uint32_t{0};
    }
};

/// @brief The widest row the sweep keeps group flags for: three rows of them are
/// 192 bytes of stack. A wider frame sweeps every pixel. **INTERNAL.**
inline constexpr size_t kGroupSkipMaxWidth = 4096;
inline constexpr size_t kGroupSkipWords = kGroupSkipMaxWidth / 256;

/// @brief Calls `fn(x0, x1)` for each run `[x0, x1)` of `[lo, hi)` covered by groups
/// `groups` marks, in order. **INTERNAL.** Adjacent marked groups are one run, so a
/// dense row costs a call per 256 pixels rather than per 8.
template <typename Fn>
inline void forMarkedGroups(const uint32_t* groups, size_t lo, size_t hi, Fn&& fn) {
    if (lo >= hi) return;
    const size_t g0 = lo / 8, g1 = (hi + 7) / 8;
    for (size_t wi = g0 / 32; wi * 32 < g1; ++wi) {
        uint32_t bits = groups[wi];
        if (wi == g0 / 32) bits &= ~uint32_t{0} << (g0 % 32);
        if ((wi + 1) * 32 > g1) bits &= (uint32_t{1} << (g1 % 32)) - 1u;
        while (bits != 0) {
            const unsigned first = static_cast<unsigned>(__builtin_ctz(bits));
            const uint32_t rest = ~(bits >> first);
            const unsigned end = rest == 0 ? 32u : first + static_cast<unsigned>(__builtin_ctz(rest));
            bits = end == 32u ? 0u : bits & (~uint32_t{0} << end);
            const size_t x0 = (wi * 32 + first) * 8, x1 = (wi * 32 + end) * 8;
            fn(x0 > lo ? x0 : lo, x1 < hi ? x1 : hi);
        }
    }
}

/// @brief `rowMaxNonNegative` over `[lo, hi)`, reading only the groups `groups` marks.
/// **INTERNAL.** The same answer: every unread response is 0, and the reduction is
/// seeded at 0.
inline float rowMaxMarked(const float* row, size_t lo, size_t hi, const uint32_t* groups) {
    uint32_t m = 0;
    forMarkedGroups(groups, lo, hi, [&](size_t x0, size_t x1) {
        for (size_t i = x0; i < x1; ++i) {
            uint32_t bits;
            std::memcpy(&bits, row + i, sizeof(bits));
            m = bits > m ? bits : m;
        }
    });
    float out;
    std::memcpy(&out, &m, sizeof(out));
    return out;
}

/// @brief The sweep's skip of zero groups on or off; off, it reads every pixel. **INTERNAL.**
BINCV_ARM_SWITCH(cornerGroupSkipEnabled, true)
#endif

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
