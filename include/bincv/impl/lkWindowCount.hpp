#pragma once

/// @file lkWindowCount.hpp
/// @brief The window sums where a population count is software: partial counts carried
/// down the window in byte lanes. **INTERNAL.** The same integers as the arms in
/// impl/lkWindowSums.hpp, which dispatches here when `BINCV_LK_WINDOW_COUNT` compiles
/// these in and `lkWindowCountEnabled` selects them.

#include <cstddef>
#include <cstdint>

#include "../core/simd.hpp"
#include "../ops/covariance.hpp"   // GradientCovariance, combineBitSlicedPairs
#include "lkArithmetic.hpp"
#include "lkConfig.hpp"
#include "lkWindow.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

#if BINCV_LK_WINDOW_COUNT
/// @brief Select the window-count arms -- the residual's and the staged covariance's.
/// **INTERNAL, and not a tuning knob.**
/// Exists where the arms are compiled (BINCV_LK_WINDOW_COUNT); on by default where a
/// population count is software (BINCV_LK_WINDOW_COUNT_DEFAULT). The tests flip it to
/// hold the two arms to identical output on any machine. A plain `bool`, so not
/// thread-safe to flip while tracking -- tests flip it between calls.
BINCV_ARM_SWITCH(lkWindowCountEnabled, BINCV_LK_WINDOW_COUNT_DEFAULT != 0)
#endif

/// @brief Whether the window-count arms run: a constant `false` where they are not
/// compiled, so every branch on it folds away. **INTERNAL.**
inline bool lkWindowCountSelected() {
#if BINCV_LK_WINDOW_COUNT
    return lkWindowCountEnabled();
#else
    return false;
#endif
}

/// @brief Each byte of `v` replaced by its own population count, 0 to 8. **INTERNAL.**
inline uint32_t byteCounts32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (v + (v >> 4)) & 0x0F0F0F0Fu;
}

/// @brief `v`, unchanged, in a register the optimizer cannot see into. **INTERNAL.**
/// A mask the compiler knows is a constant gets an AND with an immediate, which on
/// Thumb-2 cannot also shift its other operand; one held in a register can, and the
/// SWAR count's `(x >> s) & mask` becomes one instruction instead of two.
inline uint32_t keepInRegister(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+r"(v));
#endif
    return v;
}

/// @brief The four byte lanes of `lanes`, summed. **INTERNAL.**
inline uint32_t collapseByteCounts(uint32_t lanes) {
    lanes = (lanes & 0x00FF00FFu) + ((lanes >> 8) & 0x00FF00FFu);
    return (lanes & 0xFFFFu) + (lanes >> 16);
}

/// @brief The SWAR count stopped at nibbles, and the widening to bytes, with their
/// masks held in registers. **INTERNAL.** Stopping at nibbles is what lets counts of
/// one weight be added before they are widened -- a nibble holds 15, a single word's
/// count at most 4 -- and `widen` masks both nibbles before adding, so it is right for
/// any nibble values, not only the at-most-8 sums the usual
/// `(x + (x >> 4)) & 0x0F0F0F0F` assumes.
struct NibbleCounts {
    uint32_t m1 = keepInRegister(0x55555555u);
    uint32_t m2 = keepInRegister(0x33333333u);
    uint32_t m4 = keepInRegister(0x0F0F0F0Fu);
    /// Each nibble of `x` replaced by its population count, 0 to 4.
    uint32_t nibbles(uint32_t x) const {
        x = x - ((x >> 1) & m1);
        return (x & m2) + ((x >> 2) & m2);
    }
    /// Each byte the sum of its two nibbles.
    uint32_t widen(uint32_t x) const { return (x & m4) + ((x >> 4) & m4); }
};

/// @brief A signed gradient's N + 1 two's-complement planes, from its N magnitude
/// planes and its sign. **INTERNAL.** `c_j` weighs 2^j for j < N and `c_N` weighs
/// -2^N. `-m` under the sign is `~m + 1`: the sign bits run down the planes as a
/// carry, and where the magnitude is zero the carry runs out the top and every plane
/// is zero, as it must be -- so an unmasked sign is fine against a masked magnitude.
template <size_t N, typename WordType>
inline void twosComplementPlanes(const WordType (&mag)[N], uint32_t sign, uint32_t (&c)[N + 1]) {
    uint32_t carry = sign;
    BINCV_LK_UNROLL
    for (size_t j = 0; j < N; ++j) {
        const uint32_t x = static_cast<uint32_t>(mag[j]) ^ sign;
        c[j] = x ^ carry;
        carry &= x;
    }
    c[N] = sign ^ carry;
}

/// @brief `stagedCovariance`'s counts, carried down the window. **INTERNAL.**
/// The fourteen single-word counts a row makes at N = 2 become fourteen words of
/// per-byte partial counts, folded every 31 rows and once at the end -- the same
/// integers, in the shape `alignedResidualSumsWindowCount` explains.
template <size_t N, typename WordType>
BINCV_LK_OUT_OF_LINE inline GradientCovariance stagedCovarianceWindowCount(
    const StagedWindow<N, WordType>& s, size_t rows) {
    static_assert(sizeof(WordType) == 4, "the byte-lane count is written for 32-bit words");
    if constexpr (N <= 2) {
        // `windowCountTerm`'s two economies, applied to the three sums. `xy` is the x
        // magnitude against the y gradient made signed by the sign SELECTOR -- negative
        // where the two signs differ -- in two's complement: N(N + 1) counts where
        // `xyTotal`/`xySet` make 2N^2, merged by weight into N + 1 lanes. `xx` and
        // `yy` are each a magnitude against itself, whose square at N = 2 is
        // m0 + 4 (m0 & m1) + 4 m1: two lanes, the second merged before widening. So
        // at N = 2 a row makes twelve nibble counts and seven widenings where it
        // made fourteen whole counts. The weights are `combineBitSlicedPairs`'s.
        constexpr uint32_t kMaxNibble = 4u * ((1u << N) - 1u);
        constexpr size_t kFold = 255u / (2u * kMaxNibble);
        const NibbleCounts nc;
        int32_t sumXX = 0, sumYY = 0, sumXY = 0;
        for (size_t i0 = 0; i0 < rows; i0 += kFold) {
            const size_t i1 = rows - i0 < kFold ? rows : i0 + kFold;
            uint32_t xx[N] = {}, yy[N] = {}, xy[N + 1] = {};
            for (size_t i = i0; i < i1; ++i) {
                const uint32_t x0 = static_cast<uint32_t>(s.magX[i][0]);
                const uint32_t y0 = static_cast<uint32_t>(s.magY[i][0]);
                xx[0] += nc.widen(nc.nibbles(x0));
                yy[0] += nc.widen(nc.nibbles(y0));
                if constexpr (N == 2) {
                    const uint32_t x1 = static_cast<uint32_t>(s.magX[i][1]);
                    const uint32_t y1 = static_cast<uint32_t>(s.magY[i][1]);
                    xx[1] += nc.widen(nc.nibbles(x0 & x1) + nc.nibbles(x1));
                    yy[1] += nc.widen(nc.nibbles(y0 & y1) + nc.nibbles(y1));
                }
                uint32_t c[N + 1];
                twosComplementPlanes<N, WordType>(
                    s.magY[i], static_cast<uint32_t>(s.signX[i] ^ s.signY[i]), c);
                uint32_t negative = 0;
                BINCV_LK_UNROLL
                for (size_t k = 0; k < N; ++k) {
                    const uint32_t v = static_cast<uint32_t>(s.magX[i][k]);
                    uint32_t positive = 0;
                    BINCV_LK_UNROLL
                    for (size_t j = 0; j < N; ++j) positive += nc.nibbles(v & c[j]) << j;
                    xy[k] += nc.widen(positive);
                    negative += nc.nibbles(v & c[N]) << k;
                }
                xy[N] += nc.widen(negative);
            }
            sumXX += static_cast<int32_t>(collapseByteCounts(xx[0]));
            sumYY += static_cast<int32_t>(collapseByteCounts(yy[0]));
            if constexpr (N == 2) {
                sumXX += static_cast<int32_t>(collapseByteCounts(xx[1]) << 2);
                sumYY += static_cast<int32_t>(collapseByteCounts(yy[1]) << 2);
            }
            BINCV_LK_UNROLL
            for (size_t k = 0; k < N; ++k)
                sumXY += static_cast<int32_t>(collapseByteCounts(xy[k]) << k);
            sumXY -= static_cast<int32_t>(collapseByteCounts(xy[N]) << N);
        }
        GradientCovariance out;
        out.sumXX = sumXX;
        out.sumYY = sumYY;
        out.sumXY = sumXY;
        return out;
    }
    BitSlicedPairCounts<N> total;
    // Runs of at most 31 rows (31 * 8 = 248, the most a byte lane holds), each folded
    // after it -- a loop, not a fold lambda, for the reason `alignedResidualSumsWindowCount`
    // gives: an out-of-line lambda would hold the counts on the stack for every row.
    for (size_t i0 = 0; i0 < rows; i0 += 31) {
        const size_t i1 = rows - i0 < 31 ? rows : i0 + 31;
        uint32_t xx[N][N] = {}, yy[N][N] = {}, xyT[N][N] = {}, xyS[N][N] = {};
        for (size_t i = i0; i < i1; ++i) {
            const uint32_t selector = static_cast<uint32_t>(s.signX[i] ^ s.signY[i]);
            BINCV_LK_UNROLL
            for (size_t a = 0; a < N; ++a) {
                const uint32_t xa = static_cast<uint32_t>(s.magX[i][a]);
                const uint32_t ya = static_cast<uint32_t>(s.magY[i][a]);
                BINCV_LK_UNROLL
                for (size_t b = a; b < N; ++b) {
                    xx[a][b] += byteCounts32(xa & static_cast<uint32_t>(s.magX[i][b]));
                    yy[a][b] += byteCounts32(ya & static_cast<uint32_t>(s.magY[i][b]));
                }
                BINCV_LK_UNROLL
                for (size_t b = 0; b < N; ++b) {
                    const uint32_t both = xa & static_cast<uint32_t>(s.magY[i][b]);
                    xyT[a][b] += byteCounts32(both);
                    xyS[a][b] += byteCounts32(both & selector);
                }
            }
        }
        BINCV_LK_UNROLL
        for (size_t a = 0; a < N; ++a)
            BINCV_LK_UNROLL
            for (size_t b = 0; b < N; ++b) {
                total.xx[a][b] += collapseByteCounts(xx[a][b]);
                total.yy[a][b] += collapseByteCounts(yy[a][b]);
                total.xyTotal[a][b] += collapseByteCounts(xyT[a][b]);
                total.xySet[a][b] += collapseByteCounts(xyS[a][b]);
            }
    }
    return combineBitSlicedPairs<N>(total);
}

/// @brief Every row's four taps into the cache, for `alignedResidualSumsWindowCount`.
/// **INTERNAL.** What `RowReader` does when the displacement has made the cache stale,
/// and nothing when it has not. The usual window -- narrower than a word, its source
/// columns and every source row inside the frame -- reads the next frame straight down
/// a column: one row pointer and one bit offset per plane for the whole window, where
/// `RowReader` re-derives both for every word and tests the frame's edges as it goes.
/// Each word is `alignedWord`'s, and the right-hand taps the shift `RowReader` makes, so
/// the cache holds the same words; any other window goes through `RowReader` itself.
/// The reads were a quarter of the arm's time on the Cortex-M7, at 127 cycles a row.
template <size_t N, typename WordType>
inline void windowCountTaps(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                            long long tapX, long long tapY,
                            const StagedWindow<N, WordType>* staged,
                            TapCache<N, WordType>* taps) {
    if (taps->valid && taps->tapX == tapX && taps->tapY == tapY) return;
    constexpr size_t kBits = bitsPerWord<WordType>();
    const size_t rows = r.y1 - r.y0;
    const size_t width = r.x1 - r.x0;
    const long long srcX = static_cast<long long>(r.x0) + tapX;
    const long long srcY = static_cast<long long>(r.y0) + tapY;
    const long long lastCol = static_cast<long long>(lv.next[0].width) - 1;
    const bool down = width < kBits && srcX >= 0 &&
                      srcX + static_cast<long long>(width) <= lastCol && srcY >= 0 &&
                      srcY + static_cast<long long>(rows) < static_cast<long long>(lv.next[0].height);
    if (!down) {
        RowReader<N, WordType, true> rd(lv, r, tapX, tapY, staged, taps);
        RowOperands<N, WordType> o;
        for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) rd.load(y, i, o);
        return;
    }
    taps->tapX = tapX;
    taps->tapY = tapY;
    taps->valid = true;
    const size_t words = minRowWords<WordType>(lv.prev[0].width);
    const size_t w0 = static_cast<size_t>(srcX) / kBits;
    const unsigned sh = static_cast<unsigned>(static_cast<size_t>(srcX) % kBits);
    const bool haveHi = w0 + 1 < words;
    for (size_t k = 0; k < N; ++k) {
        const size_t stride = lv.next[k].stride;
        const WordType* p = lv.next[k].row(static_cast<size_t>(srcY)) + w0;
        const auto word = [sh, haveHi](const WordType* q) {
            if (sh == 0) return q[0];
            const WordType hi = haveHi ? q[1] : WordType{0};
            return static_cast<WordType>((q[0] >> sh) | (hi << (kBits - sh)));
        };
        WordType upper = word(p);
        for (size_t i = 0; i < rows; ++i) {
            p += stride;
            const WordType lower = word(p);
            taps->taps[i][k][0] = upper;
            taps->taps[i][k][1] = static_cast<WordType>(upper >> 1);
            taps->taps[i][k][2] = lower;
            taps->taps[i][k][3] = static_cast<WordType>(lower >> 1);
            upper = lower;
        }
    }
#ifdef BINCV_LK_STAGE_TIMING
    stageTiming().tapRows += rows;
#endif
}

/// @brief One term's signed sum over a staged window, `sum v * g` for the value
/// planes `value(i, k)` -- row i, plane k, a tap from the cache or the previous
/// frame -- against the gradient `mag`/`sgn`. **INTERNAL.**
/// Kept out of line, once per value layout: the term is then chosen once, outside the
/// rows, instead of on every row, and the row loop exists twice rather than once per
/// term and axis, which inlined at -O3 it did -- 9 KB of the arm at N = 2.
template <size_t N, typename WordType, typename Value>
BINCV_LK_OUT_OF_LINE inline int32_t windowCountTerm(const WordType (*mag)[N], const WordType* sgn,
                                                    size_t rows, Value value) {
    // THE GRADIENT IN TWO'S COMPLEMENT. `pos - neg` counts each value plane
    // against 2N gradient planes; the signed gradient written in N + 1
    // two's-complement planes -- c_j of weight 2^j for j < N, then c_N of weight
    // -2^N -- is the same number from N + 1 counts: six a row per term at N = 2
    // where there were eight.
    //
    // AND THE COUNTS OF ONE WEIGHT ARE ADDED BEFORE THEY ARE WIDENED. A count of
    // one word stops at nibbles, each at most 4, and the nibbles of
    // `sum_j<N 2^j count(v_k & c_j)` add up to at most 4 (2^N - 1) = 12 at N = 2:
    // still a nibble. So each value plane widens to bytes once, the N negative
    // planes once more between them, and N + 1 lanes carry the window where 2N^2
    // did. A lane gains at most 8 (2^N - 1) a row, which sets the fold.
    constexpr uint32_t kMaxNibble = 4u * ((1u << N) - 1u);
    constexpr size_t kFold = 255u / (2u * kMaxNibble);
    static_assert(2u * kMaxNibble <= 255u && kMaxNibble <= 15u,
                  "the merged counts must fit a nibble and a row must fit a byte");
    const NibbleCounts nc;
    int32_t acc = 0;
    for (size_t i0 = 0; i0 < rows; i0 += kFold) {
        const size_t i1 = rows - i0 < kFold ? rows : i0 + kFold;
        uint32_t lane[N + 1] = {};
        for (size_t i = i0; i < i1; ++i) {
            uint32_t c[N + 1];
            twosComplementPlanes<N, WordType>(mag[i], static_cast<uint32_t>(sgn[i]), c);
            uint32_t negative = 0;
            BINCV_LK_UNROLL
            for (size_t k = 0; k < N; ++k) {
                const uint32_t v = static_cast<uint32_t>(value(i, k));
                uint32_t positive = 0;
                BINCV_LK_UNROLL
                for (size_t j = 0; j < N; ++j) positive += nc.nibbles(v & c[j]) << j;
                lane[k] += nc.widen(positive);
                negative += nc.nibbles(v & c[N]) << k;
            }
            lane[N] += nc.widen(negative);
        }
        BINCV_LK_UNROLL
        for (size_t k = 0; k < N; ++k)
            acc += static_cast<int32_t>(collapseByteCounts(lane[k]) << k);
        acc -= static_cast<int32_t>(collapseByteCounts(lane[N]) << N);
    }
    return acc;
}

/// @brief `alignedResidualSumsImpl`'s sums, counting where a population count is
/// software. **INTERNAL.**
///
/// **THE SAME INTEGERS, COUNTED DOWN THE WINDOW INSTEAD OF ACROSS EACH ROW.** The
/// portable path calls `slicedSignedSum` ten times a row, and each call makes 2N^2
/// single-word counts and folds them into a `long long` with its weight: at N = 2
/// that is eighty counts a row, and on a core without a count instruction each is a
/// call into libgcc's SWAR sequence, which spends a third of its work collapsing
/// four byte lanes into one number. Here the SWAR runs inline and STOPS at the byte
/// lanes: each of the 20N^2 terms keeps a 32-bit word of per-byte partial counts that
/// rows are added into, and the collapse, the subtraction and the weights are paid
/// once per window. A byte lane gains at most 8 a row, so 31 rows -- the reference
/// window's height -- fit before the lanes are folded into 32-bit totals.
///
/// `total - 2 * opposing` is spelled `positive - negative` here (`v & mag & ~sign`
/// against `v & mag & sign`), which is the same number; at N <= 2 `windowCountTerm`
/// spells it in two's complement, fewer counts again. NEON's N = 2 kernel carries a
/// window accumulator for the same reason; this is the shape without a vector unit.
///
/// The window must be staged: its operands are read from `staged` and `taps`.
///
/// `skipTerms` names terms the caller already has -- bit t for tap t in `TapSums`
/// order, bit 4 (`kSelfTerm`) for `self` -- and the register-blocked path leaves
/// them uncounted and untouched. The row-outermost path counts every term; either
/// way the caller puts its own values back, so the two agree.
template <size_t N, typename WordType>
BINCV_LK_OUT_OF_LINE inline void alignedResidualSumsWindowCount(const LKLevelN<N, WordType>& lv,
                                           const RegionWords<WordType>& r, long long tapX,
                                           long long tapY, TapSums& sumsX, TapSums& sumsY,
                                           const StagedWindow<N, WordType>* staged,
                                           TapCache<N, WordType>* taps, unsigned skipTerms) {
    static_assert(sizeof(WordType) == 4, "the byte-lane count is written for 32-bit words");
    constexpr size_t kTerms = 5;            // the four taps, then the previous frame
    constexpr size_t kRowsPerFold = 31;     // 31 * 8 = 248, the most a byte lane holds

    // REGISTER-BLOCKED. The operands of every row sit in the staged window and the
    // tap cache for the whole call, so the loop can run the rows INSIDE each (axis,
    // term) pair: its partial-count words stay in registers instead of being loaded,
    // added to and stored back once per row, as the 20N^2 of them must be when the
    // rows run outermost. N <= 2 is where they fit a 32-bit core's registers. Same
    // integers either way.
    if constexpr (N <= 2) {
        windowCountTaps<N, WordType>(lv, r, tapX, tapY, staged, taps);
        const size_t rows = r.y1 - r.y0;
        long long sum[2][kTerms] = {};
        for (size_t a = 0; a < 2; ++a) {
            const WordType (*mag)[N] = a == 0 ? staged->magX : staged->magY;
            const WordType* sgn = a == 0 ? staged->signX : staged->signY;
            for (size_t t = 0; t < 4; ++t) {
                if (skipTerms & (1u << t)) continue;
                sum[a][t] = windowCountTerm<N, WordType>(
                    mag, sgn, rows, [taps, t](size_t i, size_t k) { return taps->taps[i][k][t]; });
            }
            if (!(skipTerms & kSelfTerm)) {
                sum[a][4] = windowCountTerm<N, WordType>(
                    mag, sgn, rows, [staged](size_t i, size_t k) { return staged->self[i][k]; });
            }
        }
        // A skipped term's sum stays zero, so adding it leaves the caller's value.
        sumsX.t00 += sum[0][0];
        sumsX.t01 += sum[0][1];
        sumsX.t10 += sum[0][2];
        sumsX.t11 += sum[0][3];
        sumsX.self += sum[0][4];
        sumsY.t00 += sum[1][0];
        sumsY.t01 += sum[1][1];
        sumsY.t10 += sum[1][2];
        sumsY.t11 += sum[1][3];
        sumsY.self += sum[1][4];
        return;
    }
    (void)skipTerms;  // the row-outermost form below counts every term

    uint32_t lanes[2][kTerms][N][N][2] = {};
    uint32_t totals[2][kTerms][N][N][2] = {};
    const auto fold = [&]() {
        for (size_t a = 0; a < 2; ++a)
            for (size_t t = 0; t < kTerms; ++t)
                for (size_t k = 0; k < N; ++k)
                    for (size_t j = 0; j < N; ++j)
                        for (size_t s = 0; s < 2; ++s) {
                            totals[a][t][k][j][s] += collapseByteCounts(lanes[a][t][k][j][s]);
                            lanes[a][t][k][j][s] = 0;
                        }
    };

    RowReader<N, WordType, true> rd(lv, r, tapX, tapY, staged, taps);
    RowOperands<N, WordType> o;
    size_t rowsInLanes = 0;
    for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) {
        rd.load(y, i, o);
        uint32_t pos[2][N], neg[2][N];
        BINCV_LK_UNROLL
        for (size_t j = 0; j < N; ++j) {
            const uint32_t mx = static_cast<uint32_t>(o.magX[j]);
            const uint32_t my = static_cast<uint32_t>(o.magY[j]);
            const uint32_t sx = static_cast<uint32_t>(o.signX);
            const uint32_t sy = static_cast<uint32_t>(o.signY);
            pos[0][j] = mx & ~sx;
            neg[0][j] = mx & sx;
            pos[1][j] = my & ~sy;
            neg[1][j] = my & sy;
        }
        BINCV_LK_UNROLL
        for (size_t t = 0; t < kTerms; ++t) {
            BINCV_LK_UNROLL
            for (size_t k = 0; k < N; ++k) {
                const uint32_t v = static_cast<uint32_t>(t < 4 ? o.taps[k][t] : o.self[k]);
                BINCV_LK_UNROLL
                for (size_t a = 0; a < 2; ++a) {
                    BINCV_LK_UNROLL
                    for (size_t j = 0; j < N; ++j) {
                        lanes[a][t][k][j][0] += byteCounts32(v & pos[a][j]);
                        lanes[a][t][k][j][1] += byteCounts32(v & neg[a][j]);
                    }
                }
            }
        }
        if (++rowsInLanes == kRowsPerFold) {
            fold();
            rowsInLanes = 0;
        }
    }
    fold();

    // Weighted once: 2^(k+j) for value plane k against magnitude plane j, as
    // `slicedSignedSum` weights them. A window of at most 64 rows of 32 pixels holds
    // at most 2048 set bits per term, so every partial below fits 32 bits.
    long long sum[2][kTerms] = {};
    for (size_t a = 0; a < 2; ++a)
        for (size_t t = 0; t < kTerms; ++t) {
            int32_t acc = 0;
            for (size_t k = 0; k < N; ++k)
                for (size_t j = 0; j < N; ++j) {
                    const int32_t d = static_cast<int32_t>(totals[a][t][k][j][0]) -
                                      static_cast<int32_t>(totals[a][t][k][j][1]);
                    acc += d * (int32_t{1} << (k + j));
                }
            sum[a][t] = acc;
        }
    sumsX.t00 += sum[0][0];
    sumsX.t01 += sum[0][1];
    sumsX.t10 += sum[0][2];
    sumsX.t11 += sum[0][3];
    sumsX.self += sum[0][4];
    sumsY.t00 += sum[1][0];
    sumsY.t01 += sum[1][1];
    sumsY.t10 += sum[1][2];
    sumsY.t11 += sum[1][3];
    sumsY.self += sum[1][4];
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
