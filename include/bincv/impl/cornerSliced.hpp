#pragma once

/// @file cornerSliced.hpp
/// @brief One row of the response at `blockSize == 3`, a word of pixels at a time, from
/// bit-sliced 3x3 box sums. **INTERNAL.** The size every pipeline here runs; the other
/// sizes are ops/cornerResponse.hpp's.

#include <cstddef>
#include <cstdint>

#include "../binMat.hpp"   // bitsPerWord, minRowWords
#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "cornerConfig.hpp"
#include "cornerEigen.hpp"
#include "cornerGroups.hpp"
#include "kernel_util.hpp"   // transpose8x8

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

// ===========================================================================
// THE BLOCKSIZE-3 FAST PATH: 3x3 BOX SUMS, BIT-SLICED.
//
// The per-pixel form below issues one `clipRegion` and ~12 popcounts PER PIXEL,
// over a window three bits wide in a word of 32 or 64. Sweeping `blockSize`
// 3/5/7/9 and fitting `T = A + B*bs^2` measured **A ~ 12.1 ms against B*9 ~ 2.3 ms
// at 640x480** -- nine times the window work costs 2.29x, so the kernel was **84%
// per-pixel addressing** and only 16% window work. Vectorizing the popcounts would
// therefore have been worth about 1.2x; this is the other 84%.
//
// Every quantity the response needs is a 3x3 BOX SUM OF A BIT-PLANE:
//
// xx = sum over the window of magX
// yy = sum over the window of magY
// crossTerm = sum(magX & magY & ~sel) - sum(magX & magY & sel), sel = sX ^ sY
//
// and a box sum of bits is word-parallel. Horizontally `a(x-1) + a(x) + a(x+1)` is
// ONE FULL ADDER into two planes (0..3); vertically three of those sum into four
// planes (0..9, and 3+3+3 = 9 fits exactly). So a whole word of pixels is summed
// at once. This is the bit-sliced box-sum technique and the same shape
// `pyrDown`'s `boxSum4` already uses; it was simply never applied here, to the
// largest kernel in the pipeline.
//
// **EXACT, NOT APPROXIMATE, AND THE BORDER IS WHERE THAT IS EARNED.** A clipped
// window counts only pixels inside the frame. Here a row outside the frame is a
// null pointer and therefore a ZERO plane; a bit shifted in from a word that does
// not exist is 0, so the `x-1` term vanishes at x = 0 and the `x+1` term at the
// right edge; and bits past `width` in the trailing word are zero by the padding
// invariant. The
// three counts are the same EXACT INTEGERS the per-pixel form produces, and
// `minEigenValue` turns the same integers into the same `float` -- so the response
// map is bit-identical and therefore so are the corners, their order and their
// count. tests/test_corner.cpp holds that.
//
// Measured on the reference device (a Raspberry Pi 4), 752x480 real frame, the
// whole response map: **per-pixel 37.93 ms, bit-sliced 7.890 ms (4.81x), with
// the sparsity skip 5.430 ms (6.98x)**. Taken before the bounds tests were
// hoisted out of the word loop and the empty-pixel-group skip was added, so both
// ratios understate the shipped kernel's gap.
// ===========================================================================

/// @brief `h = L + C + R` for one bit-plane: one full adder, two output planes.
/// @note BINCV_HOST_DEVICE. Five words in registers and no memory traversal, so
/// the CUDA backend's blockSize-3 kernel calls this rather than carrying a
/// device twin. The full adder is where the box sum is EXACT; a transcription
/// that dropped one of the three majority terms would still produce a
/// plausible response map.
template <typename WordType>
BINCV_HOST_DEVICE inline void boxHorizontal3(WordType l, WordType c, WordType r, WordType& h0,
                                             WordType& h1) {
    h0 = static_cast<WordType>(l ^ c ^ r);
    h1 = static_cast<WordType>((l & c) | (c & r) | (l & r));
}

/// @brief Sum three 2-bit numbers into four planes (0..9).
/// @note BINCV_HOST_DEVICE, for `boxHorizontal3`'s reason.
template <typename WordType>
BINCV_HOST_DEVICE inline void boxVertical3(const WordType (&a)[2], const WordType (&b)[2],
                                           const WordType (&c)[2], WordType (&out)[4]) {
    const WordType s0 = static_cast<WordType>(a[0] ^ b[0]);
    const WordType k0 = static_cast<WordType>(a[0] & b[0]);
    const WordType s1 = static_cast<WordType>(a[1] ^ b[1] ^ k0);
    const WordType k1 = static_cast<WordType>((a[1] & b[1]) | (b[1] & k0) | (a[1] & k0));
    out[0] = static_cast<WordType>(s0 ^ c[0]);
    const WordType m0 = static_cast<WordType>(s0 & c[0]);
    out[1] = static_cast<WordType>(s1 ^ c[1] ^ m0);
    const WordType m1 = static_cast<WordType>((s1 & c[1]) | (c[1] & m0) | (s1 & m0));
    out[2] = static_cast<WordType>(k1 ^ m1);
    out[3] = static_cast<WordType>(k1 & m1);
}

/// @brief The 0..9 value carried by four bit-planes at bit `bit`.
/// @note BINCV_HOST_DEVICE, for `boxHorizontal3`'s reason. The device kernel
/// extracts per bit rather than through the host's 8x8 transpose -- a CPU
/// device for turning per-bit gathers into byte moves, with nothing to
/// transpose on a machine whose shift is one instruction -- but the VALUE it
/// extracts comes from here.
template <typename WordType>
BINCV_HOST_DEVICE inline long long boxValueAt(const WordType (&p)[4], size_t bit) {
    const WordType m = static_cast<WordType>(static_cast<WordType>(1) << bit);
    return static_cast<long long>(((p[0] & m) != 0 ? 1 : 0) + ((p[1] & m) != 0 ? 2 : 0) +
                                  ((p[2] & m) != 0 ? 4 : 0) + ((p[3] & m) != 0 ? 8 : 0));
}

/// @brief A word of `row`, or 0 when the row or the index does not exist.
/// @note BINCV_HOST_DEVICE. A pointer and two indices, no traversal -- and the
/// "does not exist reads as zero" rule is where a CLIPPED window becomes exact
/// rather than approximate, so the device kernel calls this rather than
/// restating the guard.
template <typename WordType>
BINCV_HOST_DEVICE inline WordType boxWordAt(const WordType* row, size_t words, long long w) {
    if (row == nullptr || w < 0 || static_cast<size_t>(w) >= words) return 0;
    return row[static_cast<size_t>(w)];
}

// ---------------------------------------------------------------------------
// WHY THE WORD BODY IS A TEMPLATE AND NOT A LOOP
//
// `boxWordAt` reads a word that may not exist -- an out-of-frame row is a null
// pointer and a column past either end of the row has no word -- and returning
// zero for both is what makes the clipped window EXACT rather than approximate.
// The sweep asks it 54 times per word: 18 for the sparsity test and 36 for the
// four planes at three columns. On the 752x480 real frame that guard alone was
// 9.3% of a whole detection by instruction count, and it costs a second time by
// standing between the sparsity test and the load that re-reads the same words,
// where it blocks the common subexpression.
//
// It only ever fires on the frame's first and last ROW and each row's first and
// last WORD. So the body is compiled twice from one source: once guarded, for
// those edges, and once with the guard dropped where the caller has already
// established every read is in range. Two rows of 480 and two words of 24 take
// the guarded arm; everything else takes the other.
// ---------------------------------------------------------------------------

/// @brief One word of the bit-sliced `blockSize == 3` sweep. **INTERNAL.**
/// @tparam Bounded Whether the reads need `boxWordAt`'s guard. `false` requires
/// that all three rows exist AND that `w` has a word on each side of it --
/// the caller establishes both, and getting it wrong reads out of bounds.
/// @note The two instantiations are the same arithmetic on the same words. Only
/// the addressing differs, so the response is bit-identical between them.
/// @param groups Where the sweep's group skip compiles it in: told which eight-pixel
/// groups may be non-zero.
template <typename WordType, bool Bounded
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValWordSliced(const WordType* const (&mxr)[3],
                                        const WordType* const (&myr)[3],
                                        const WordType* const (&sxr)[3],
                                        const WordType* const (&syr)[3], size_t words, size_t w,
                                        size_t lo, size_t hi, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                        , const Groups& groups = Groups{}
#endif
                                        ) {
    constexpr size_t kBits = bitsPerWord<WordType>();
    const auto at = [words](const WordType* row, long long ww) -> WordType {
        if constexpr (Bounded) {
            return boxWordAt<WordType>(row, words, ww);
        } else {
            (void)words;
            return row[static_cast<size_t>(ww)];
        }
    };

    // THE SPARSITY SKIP. A word's outputs depend on source columns
    // [kBits*w - 1, kBits*w + kBits], which live in words w-1, w and w+1. If
    // `magX | magY` is zero across all three in all three rows, every box sum
    // is zero, so minEig is exactly 0 for a whole word of pixels and no sqrt is
    // taken. Measured skip rate on the reference pipeline's own content:
    // 22-39% of words, and it is worth 1.45x on top of the reformulation.
    // It is data-dependent by nature -- a dense frame skips nothing.
    WordType any = 0;
    for (size_t i = 0; i < 3; ++i) {
        for (long long d = -1; d <= 1; ++d) {
            const long long ww = static_cast<long long>(w) + d;
            any = static_cast<WordType>(any | at(mxr[i], ww) | at(myr[i], ww));
        }
    }
    if (any == 0) {
        for (size_t x = lo; x < hi; ++x) dstRow[x] = 0.0f;
        return;
    }

    WordType hA[3][2], hB[3][2], hP[3][2], hN[3][2];
    for (size_t i = 0; i < 3; ++i) {
        WordType ca = 0, cb = 0, cp = 0, cn = 0;
        WordType pa = 0, pb = 0, pp = 0, pn = 0;
        WordType na = 0, nb = 0, np = 0, nn = 0;
        auto load = [&](long long ww, WordType& oa, WordType& ob, WordType& op, WordType& on) {
            const WordType a = at(mxr[i], ww);
            const WordType b = at(myr[i], ww);
            const WordType sel = static_cast<WordType>(at(sxr[i], ww) ^ at(syr[i], ww));
            const WordType both = static_cast<WordType>(a & b);
            oa = a;
            ob = b;
            on = static_cast<WordType>(both & sel);
            op = static_cast<WordType>(both ^ on);
        };
        load(static_cast<long long>(w), ca, cb, cp, cn);
        load(static_cast<long long>(w) - 1, pa, pb, pp, pn);
        load(static_cast<long long>(w) + 1, na, nb, np, nn);
        // Pixel x lives at bit x % kBits, so column x-1 is one bit lower: a LEFT
        // shift brings it to x, pulling in the previous word's top bit.
        auto sl = [kBits](WordType cur, WordType prev) {
            return static_cast<WordType>((cur << 1) | (prev >> (kBits - 1)));
        };
        auto sr = [kBits](WordType cur, WordType next) {
            return static_cast<WordType>((cur >> 1) | (next << (kBits - 1)));
        };
        boxHorizontal3<WordType>(sl(ca, pa), ca, sr(ca, na), hA[i][0], hA[i][1]);
        boxHorizontal3<WordType>(sl(cb, pb), cb, sr(cb, nb), hB[i][0], hB[i][1]);
        boxHorizontal3<WordType>(sl(cp, pp), cp, sr(cp, np), hP[i][0], hP[i][1]);
        boxHorizontal3<WordType>(sl(cn, pn), cn, sr(cn, nn), hN[i][0], hN[i][1]);
    }

    WordType vA[4], vB[4], vP[4], vN[4];
    boxVertical3<WordType>(hA[0], hA[1], hA[2], vA);
    boxVertical3<WordType>(hB[0], hB[1], hB[2], vB);
    boxVertical3<WordType>(hP[0], hP[1], hP[2], vP);
    boxVertical3<WordType>(hN[0], hN[1], hN[2], vN);

    // The word survived the sparsity skip, but most of its PIXELS can still be
    // empty -- a word is 32 or 64 columns and an edge crosses a few of them.
    // A pixel is zero exactly when its bit is clear in all sixteen count
    // planes, so one OR of the planes says which pixels have anything at all,
    // and a group of eight with nothing in it skips the gather and the
    // transpose rather than being gathered, transposed and then found empty
    // one pixel at a time.
    WordType anyPix = 0;
    for (size_t pp = 0; pp < 4; ++pp) {
        anyPix = static_cast<WordType>(anyPix | vA[pp] | vB[pp] | vP[pp] | vN[pp]);
    }

    // Eight pixels per step through the 8x8 bit transpose, not one bit test
    // per (pixel, plane): a loop reading the planes a bit at a time spends
    // 38% of the whole sweep in the per-pixel gathers on the reference device.
    // vA and vB ride one transpose (nibble each), vP and vN the other, so a
    // byte comes out holding a pixel's two values.
#if BINCV_CORNER_ROOT_TABLE
    const bool rootTable = cornerRootTableEnabled();
    const bool responseTable = rootTable && cornerResponseTableEnabled();
#endif
    for (size_t x0 = lo; x0 < hi; x0 += 8) {
        const unsigned b8 = static_cast<unsigned>(x0 - lo);
        const size_t span = hi - x0 < 8 ? hi - x0 : 8;
        if (((anyPix >> b8) & WordType{0xFF}) == 0) {
            for (size_t j = 0; j < span; ++j) dstRow[x0 + j] = 0.0f;
            continue;
        }
#if BINCV_CORNER_GROUP_SKIP
        groups.mark(x0);
#endif
        uint64_t gAB = 0, gPN = 0;
        for (size_t pp = 0; pp < 4; ++pp) {
            gAB |= static_cast<uint64_t>((vA[pp] >> b8) & WordType{0xFF}) << (8 * pp);
            gAB |= static_cast<uint64_t>((vB[pp] >> b8) & WordType{0xFF}) << (8 * (pp + 4));
            gPN |= static_cast<uint64_t>((vP[pp] >> b8) & WordType{0xFF}) << (8 * pp);
            gPN |= static_cast<uint64_t>((vN[pp] >> b8) & WordType{0xFF}) << (8 * (pp + 4));
        }
        const uint64_t tAB = transpose8x8(gAB);
        const uint64_t tPN = transpose8x8(gPN);
        for (size_t j = 0; j < span; ++j) {
            const unsigned ab = static_cast<unsigned>((tAB >> (8 * j)) & 0xFFu);
            const unsigned pn = static_cast<unsigned>((tPN >> (8 * j)) & 0xFFu);
            // A pixel with every count zero is exactly 0 -- the word skip
            // above catches empty WORDS, and on edge-sparse content most
            // pixels of a surviving word are still empty. Same integers,
            // no sqrt.
            if ((ab | pn) == 0u) {
                dstRow[x0 + j] = 0.0f;
                continue;
            }
#if BINCV_CORNER_ROOT_TABLE
            if (responseTable) {
                const unsigned pos = pn & 0xFu, neg = pn >> 4;
                dstRow[x0 + j] = kCornerResponse3x3.v[ab & 0xFu][ab >> 4]
                                                     [pos > neg ? pos - neg : neg - pos];
                continue;
            }
            if (rootTable) {
                dstRow[x0 + j] = minEigenValue3x3(
                    static_cast<int>(ab & 0xFu), static_cast<int>(ab >> 4),
                    static_cast<int>(pn & 0xFu) - static_cast<int>(pn >> 4));
                continue;
            }
#endif
            dstRow[x0 + j] = minEigenValue(
                static_cast<long long>(ab & 0xFu), static_cast<long long>(ab >> 4),
                static_cast<long long>(pn & 0xFu) - static_cast<long long>(pn >> 4));
        }
    }
}

/// @brief `cornerMinEigenValRowSliced` over the three rows it reads, given as pointers
/// -- row y - 1, y and y + 1 of each plane, null where the row is outside the frame --
/// so a caller that holds only those rows computes the same response row. **INTERNAL.**
/// `rowsPresent` says that none is null.
/// Where the group skip compiles it in, `groups` is told which eight-pixel groups may be
/// non-zero.
template <typename WordType
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValRowSlicedRows(const WordType* const (&mxr)[3],
                                           const WordType* const (&myr)[3],
                                           const WordType* const (&sxr)[3],
                                           const WordType* const (&syr)[3], size_t width,
                                           bool rowsPresent, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                           , const Groups& groups = Groups{}
#endif
                                           ) {
    constexpr size_t kBits = bitsPerWord<WordType>();
    const size_t words = minRowWords<WordType>(width);
#if BINCV_CORNER_GROUP_SKIP
    groups.clear(width);
#endif
    for (size_t w = 0; w < words; ++w) {
        const size_t lo = w * kBits;
        const size_t hi = (lo + kBits < width) ? (lo + kBits) : width;
#if BINCV_CORNER_GROUP_SKIP
        if (rowsPresent && w > 0 && w + 1 < words) {
            cornerMinEigenValWordSliced<WordType, false>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                         dstRow, groups);
        } else {
            cornerMinEigenValWordSliced<WordType, true>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                        dstRow, groups);
        }
#else
        if (rowsPresent && w > 0 && w + 1 < words) {
            cornerMinEigenValWordSliced<WordType, false>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                         dstRow);
        } else {
            cornerMinEigenValWordSliced<WordType, true>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                        dstRow);
        }
#endif
    }
}

/// @brief One row of `cornerMinEigenVal` at `blockSize == 3`, bit-sliced.
/// @note Bit-identical to the per-pixel form; see the section comment above.
template <typename WordType
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValRowSliced(BinMatConstView<WordType> magX,
                                       BinMatConstView<WordType> magY,
                                       BinMatConstView<WordType> signX,
                                       BinMatConstView<WordType> signY, size_t y, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                       , const Groups& groups = Groups{}
#endif
                                       ) {
    const size_t width = magX.width;
    const size_t height = magX.height;

    const WordType* mxr[3];
    const WordType* myr[3];
    const WordType* sxr[3];
    const WordType* syr[3];
    for (int k = -1; k <= 1; ++k) {
        const long long r = static_cast<long long>(y) + k;
        const bool ok = r >= 0 && r < static_cast<long long>(height);
        const size_t i = static_cast<size_t>(k + 1);
        mxr[i] = ok ? magX.row(static_cast<size_t>(r)) : nullptr;
        myr[i] = ok ? magY.row(static_cast<size_t>(r)) : nullptr;
        sxr[i] = ok ? signX.row(static_cast<size_t>(r)) : nullptr;
        syr[i] = ok ? signY.row(static_cast<size_t>(r)) : nullptr;
    }
    // Every row this one reads exists, so no read can be a null plane. The
    // word test is per word, below -- together they are the precondition the
    // unguarded body is compiled against.
    const bool rowsPresent = y > 0 && y + 1 < height;
#if BINCV_CORNER_GROUP_SKIP
    cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width, rowsPresent, dstRow,
                                             groups);
#else
    cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width, rowsPresent, dstRow);
#endif
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
