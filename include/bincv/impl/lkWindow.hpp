#pragma once

/// @file lkWindow.hpp
/// @brief Reading a window's words: a row displaced by whole pixels, a window staged
/// into one word a row, its taps cached, and the reader the residual kernels share.
/// **INTERNAL.** No sums here; those are impl/lkWindowSums.hpp's.

#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../ops/opticalFlowTypes.hpp"
#include "../ops/reduce.hpp"   // RegionWords
#include "kernel_util.hpp"
#include "lkArithmetic.hpp"    // floorDiv
#include "lkDiagnostics.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief One row of a binary plane, readable at an arbitrary PIXEL offset, with
/// columns outside `[0, width)` reading as the nearest edge pixel.
/// **INTERNAL.**
///
/// @note This is the whole of the "bilinear tap" machinery, and it is a bit shift.
/// `word(i)` returns the `WordBits` bits that sit under word `i` of the
/// window's own coordinate grid after displacement by `off` pixels, so a
/// caller ANDs it straight against a derivative mask word (see the residual
/// below) with no per-pixel address arithmetic anywhere.
/// @note **The replicate fill is why this is not simply a shift.** `leftFill` and
/// `rightFill` are all-ones or all-zeros words holding the value of pixel 0
/// and pixel `width - 1`; the two mask-selects at the end substitute them
/// for the bits whose source column fell outside. Deviation (iii) at the top
/// of the file is what that implements.
/// @note Bits past `width` in the last word are cleared by `tailMask` before any
/// shift, so a source plane with dirty padding gives the clean plane's
/// answer -- the padding invariant, applied one level down from the reductions
/// that state it.
/// @note `word` and `sourceWord` carry BINCV_HOST_DEVICE. They are SCALAR and
/// TRAVERSAL-FREE -- at most two indexed word reads, a funnel shift and two
/// mask-selects, with no loop over anything -- and the CUDA tracker builds
/// this aggregate over a DEVICE row pointer and calls them. The fields are
/// filled by a device-side builder rather than by `displacedRow`, which
/// takes a host view; what must not be forked is the bit arithmetic, and
/// that is what is shared here.
template <typename WordType>
struct ReplicatedShiftedRow {
    const WordType* row = nullptr;  ///< the source row, or null for an empty plane
    size_t words = 0;               ///< words that hold pixels: minRowWords(width)
    size_t width = 0;               ///< the plane's width in pixels
    WordType tailMask = 0;          ///< valid bits of word `words - 1`
    long long off = 0;              ///< displacement in pixels; may be negative
    WordType leftFill = 0;          ///< all ones iff pixel 0 is set
    WordType rightFill = 0;         ///< all ones iff pixel width-1 is set

    /// @brief The source word `k`, with the trailing partial word masked and any
    /// index outside the row reading as zero (the replicate fill covers it).
    BINCV_HOST_DEVICE WordType sourceWord(long long k) const {
        if (k < 0 || static_cast<unsigned long long>(k) >= words) return 0;
        const size_t ku = static_cast<size_t>(k);
        const WordType allOnes = static_cast<WordType>(~static_cast<WordType>(0));
        return static_cast<WordType>(row[ku] & ((ku + 1 == words) ? tailMask : allOnes));
    }

    /// @brief Bits of the displaced row lying under word `i` of the window grid.
    BINCV_HOST_DEVICE WordType word(size_t i) const {
        constexpr long long bits = static_cast<long long>(bitsPerWord<WordType>());
        const long long start = static_cast<long long>(i) * bits + off;
        const long long q = floorDiv(start, bits);
        const size_t s = static_cast<size_t>(start - q * bits);

        WordType raw = sourceWord(q);
        if (s != 0) {
            const WordType hi = sourceWord(q + 1);
            raw = static_cast<WordType>(static_cast<WordType>(raw >> s) |
                                        static_cast<WordType>(hi << (bitsPerWord<WordType>() - s)));
        }

        // Bits whose source column was < 0, and bits whose source column was
        // >= width. Both counts are clamped to a whole word, which is what makes a
        // window displaced entirely off the plane read as a solid edge value
        // rather than as an out-of-range shift.
        long long lowOutside = -start;
        if (lowOutside < 0) lowOutside = 0;
        if (lowOutside > bits) lowOutside = bits;
        long long highOutside = start + bits - static_cast<long long>(width);
        if (highOutside < 0) highOutside = 0;
        if (highOutside > bits) highOutside = bits;

        if (lowOutside > 0) {
            const WordType m = lowBitsMask<WordType>(static_cast<size_t>(lowOutside));
            raw = static_cast<WordType>(static_cast<WordType>(raw & static_cast<WordType>(~m)) |
                                        static_cast<WordType>(leftFill & m));
        }
        if (highOutside > 0) {
            const WordType m = static_cast<WordType>(
                ~lowBitsMask<WordType>(static_cast<size_t>(bits - highOutside)));
            raw = static_cast<WordType>(static_cast<WordType>(raw & static_cast<WordType>(~m)) |
                                        static_cast<WordType>(rightFill & m));
        }
        return raw;
    }
};

/// @brief Reads one pixel of a plane, for the two edge values a replicate fill
/// needs. **INTERNAL**, and called twice per row, never per pixel.
/// @note BINCV_HOST_DEVICE, for ReplicatedShiftedRow's reason: one indexed word
/// read and a mask, no traversal.
template <typename WordType>
BINCV_HOST_DEVICE inline WordType edgeFill(const WordType* row, size_t column) {
    const bool set = (row[wordIndex<WordType>(column)] & bitMask<WordType>(column)) != 0;
    return set ? static_cast<WordType>(~static_cast<WordType>(0)) : static_cast<WordType>(0);
}

/// @brief Builds a displaced reader for row `y` of `plane`, clamped vertically.
/// @note The vertical half of the replicate border is this clamp; the horizontal
/// half is inside ReplicatedShiftedRow. Two axes, two mechanisms, because a
/// row displacement moves no bits and a column displacement moves all
/// of them.
template <typename WordType>
inline ReplicatedShiftedRow<WordType> displacedRow(const BinMatConstView<WordType>& plane,
                                                   long long y, long long off) {
    ReplicatedShiftedRow<WordType> r;
    if (plane.height == 0 || plane.width == 0) return r;
    long long clamped = y;
    if (clamped < 0) clamped = 0;
    const long long lastRow = static_cast<long long>(plane.height) - 1;
    if (clamped > lastRow) clamped = lastRow;

    r.row = plane.row(static_cast<size_t>(clamped));
    r.words = minRowWords<WordType>(plane.width);
    r.width = plane.width;
    r.tailMask = rowTailMask<WordType>(plane.width);
    r.off = off;
    r.leftFill = edgeFill<WordType>(r.row, 0);
    r.rightFill = edgeFill<WordType>(r.row, plane.width - 1);
    return r;
}

/// @brief Bits `[x0, x0 + bitsPerWord)` of a row, aligned to bit 0. **INTERNAL.**
/// @note The `s == 0` guard is not decoration: shifting a word by its own width is
/// undefined, and that case is 1 in 32 rather than exotic.
/// @note BINCV_HOST_DEVICE. Two indexed word reads and a shift, no traversal --
/// and the CUDA tracker stages its window with this, so the `s == 0` guard
/// and the past-the-end reads are decided once for both backends.
template <typename WordType>
BINCV_HOST_DEVICE inline WordType alignedWord(const WordType* row, size_t words, size_t x0) {
    constexpr size_t bits = bitsPerWord<WordType>();
    const size_t w0 = x0 / bits;
    const size_t s = x0 % bits;
    const WordType lo = (w0 < words) ? row[w0] : static_cast<WordType>(0);
    if (s == 0) return lo;
    const WordType hi = (w0 + 1 < words) ? row[w0 + 1] : static_cast<WordType>(0);
    return static_cast<WordType>((lo >> s) | (hi << (bits - s)));
}

/// @brief Rows the staging path handles. The shipped window is 31.
/// @note A bound, not a tuning knob: it fixes the size of a STACK buffer, and a
/// kernel may not allocate. A taller window declines and takes the unstaged
/// path.
/// @note **THE ROW CAP FIXES THE SHAPE AND LETS THE MEMORY FLOAT**, which is the wrong
/// way round for an embedded target — hence `BINCV_STAGING_BUDGET_BYTES` below.
constexpr size_t kStagedMaxRows = 64;

/// @brief The stack these two structures may occupy, in BYTES.
///
/// **WHY A BYTE BUDGET EXISTS ALONGSIDE THE ROW CAP.** The row cap bounds the window's
/// SHAPE; the memory it costs then floats with the bit depth, because every row carries
/// `3N + 2` staged words and `4N` tap words. At the shipped `N = 2` that is 4 KB, and at
/// the `N = 8` ceiling about 14.5 KB.
///
/// On a desktop 8 MB stack, 14.5 KB is noise. **On a Cortex-M with a 16 KB stack it is
/// the whole stack, and overflowing one there is not a crash — it is silent memory
/// corruption.** That is the failure this budget exists to convert into a build error.
///
/// **A byte CAP was the other candidate and was declined.** Capping rows by a byte
/// budget at run time would silently send a normal 31-row window to the slower unstaged
/// path at high `N` (only ~28 rows fit in 4 KB) — trading a silent overflow for a silent
/// slowdown, which is not an improvement. A compile-time budget instead **fails to build
/// and names the number**, so the choice is made by a person.
///
/// The default admits everything binCV ships today, so nothing changes unless a caller
/// asks. **An embedded integrator sets this to their real stack budget** — the point is
/// that they then find out at compile time rather than in the field.
#ifndef BINCV_STAGING_BUDGET_BYTES
#define BINCV_STAGING_BUDGET_BYTES 16384
#endif

/// @brief One window's ITERATION-INVARIANT words, extracted once. **INTERNAL**.
///
/// Of the twelve words a row needs, **eight belong to the PREVIOUS frame** -- `self`,
/// `magX`, `magY`, `signX`, `signY` -- and LK linearises about the previous frame, so
/// they are identical on every one of the measured **4.29 mean iterations** and were being
/// re-extracted on all of them. `region` is fixed per point per level, so one staging
/// serves the whole iteration.
template <size_t N, typename WordType>
struct StagedWindow {
    WordType self[kStagedMaxRows][N];
    WordType magX[kStagedMaxRows][N];   ///< already masked to the region
    WordType magY[kStagedMaxRows][N];
    WordType signX[kStagedMaxRows];
    WordType signY[kStagedMaxRows];
};

/// @brief The four TAP words per row, cached against the integer displacement they
/// were read at. **INTERNAL**.
///
/// The taps move, which is why the row staging could not cache them -- but they move as
/// `floor(offX)`, and the iteration is *shrinking* `off`. Once the estimate settles
/// inside a pixel the integer part stops changing and the same four words are
/// re-extracted every remaining iteration. **Sound by construction:** the tap words
/// are a pure function of `lv.next`, `region` and `(tapX, tapY)`; the first two are
/// fixed for the point and the third is the key.
template <size_t N, typename WordType>
struct TapCache {
    /// `[row][plane][tap]`, tap order `t00, t01, t10, t11`. **THE INNERMOST AXIS IS THE
    /// TAP AND THAT IS THE WHOLE POINT**: the NEON kernels put the four taps of
    /// one plane in the four lanes of a vector, so this layout makes that a single
    /// `vld1q_u32`. Four separate arrays would cost **eight stores and two loads a
    /// row** to marshal, each load waiting on its stores -- the store-to-load round
    /// trip that measured 1.5x in the covariance.
    WordType taps[kStagedMaxRows][N][4];
    long long tapX = 0;
    long long tapY = 0;
    bool valid = false;
};

/// @brief The two staging buffers' combined size. **INTERNAL** -- the public spelling
/// is `bincv::stagingStackBytes`, below, which forwards to this.
template <size_t N, typename WordType>
constexpr size_t stagingStackBytesImpl() {
    return sizeof(StagedWindow<N, WordType>) + sizeof(TapCache<N, WordType>);
}

/// @brief Fill a `StagedWindow`, or decline. **INTERNAL**.
/// @return False when this window cannot be staged, leaving the caller on the
/// unstaged path. Declines are not failures: a window wider than a word uses
/// `ReplicatedShiftedRow` spans rather than single words, and a taller one
/// would overrun a fixed stack buffer.
template <size_t N, typename WordType>
inline bool stageWindow(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r,
                        StagedWindow<N, WordType>& s) {
    const size_t width = r.x1 - r.x0;
    if (width == 0 || width > bitsPerWord<WordType>()) return false;
    const size_t rows = r.y1 - r.y0;
    if (rows > kStagedMaxRows) return false;
    const size_t words = minRowWords<WordType>(lv.prev[0].width);
    const WordType mask = lowBitsMask<WordType>(width);
    for (size_t y = r.y0, i = 0; y < r.y1; ++y, ++i) {
        for (size_t k = 0; k < N; ++k) {
            s.self[i][k] = alignedWord<WordType>(lv.prev[k].row(y), words, r.x0);
            s.magX[i][k] = static_cast<WordType>(
                alignedWord<WordType>(lv.dxMag[k].row(y), words, r.x0) & mask);
            s.magY[i][k] = static_cast<WordType>(
                alignedWord<WordType>(lv.dyMag[k].row(y), words, r.x0) & mask);
        }
        s.signX[i] = alignedWord<WordType>(lv.dxSign.row(y), words, r.x0);
        s.signY[i] = alignedWord<WordType>(lv.dySign.row(y), words, r.x0);
    }
    return true;
}

/// @brief The 1-bit `LKLevel` declines unconditionally. **INTERNAL.**
/// @note `stageWindow` is written against `LKLevelN`'s plane arrays. Declining keeps
/// one tracking body serving both level types without a compile error.
template <typename WordType>
inline bool stageWindow(const LKLevel<WordType>&, const RegionWords<WordType>&,
                        StagedWindow<1, WordType>&) {
    return false;
}

/// @brief One row's twelve operands, as POINTERS. **INTERNAL**.
/// @note **Pointers, and that was measured.** They let a staged or cached operand be
/// used IN PLACE, which is the whole point of staging and the tap cache. Copying
/// them into a value struct instead gave back what staging bought -- both were
/// measured, and only pointers PLUS a compile-time `Staged` reached parity.
template <size_t N, typename WordType>
struct RowOperands {
    const WordType (*taps)[4];   ///< `[plane][tap]`; see `TapCache`
    const WordType* self;
    const WordType* magX;   ///< already masked to the region
    const WordType* magY;
    WordType signX;
    WordType signY;
    WordType tapScratch[N][4];   ///< where the unstaged path materializes them
    WordType scratch[3][N];
};

/// @brief The ONE place a window row's operands are read. **INTERNAL**.
///
/// **WHY THIS EXISTS.** The extraction block is needed by the scalar path and by each
/// NEON kernel, staged and unstaged. One reader serves all of them -- and the
/// `+1`-tap-is-a-shift and the interior fast path live here once instead of in
/// every copy.
///
/// @tparam Staged Compile-time, NOT a runtime pointer test. A measurement put a single
/// body branching on `staged != nullptr` per row at **17% of `track` on
/// x86**: the compiler stops specializing the row loop. Two instantiations of
/// one source is the price of that 17%.
template <size_t N, typename WordType, bool Staged>
class RowReader {
public:
    RowReader(const LKLevelN<N, WordType>& lv, const RegionWords<WordType>& r, long long tapX,
              long long tapY, const StagedWindow<N, WordType>* staged,
              TapCache<N, WordType>* taps)
        : lv_(lv), staged_(staged), taps_(taps), x0_(r.x0), width_(r.x1 - r.x0),
          words_(minRowWords<WordType>(lv.prev[0].width)),
          mask_(lowBitsMask<WordType>(r.x1 - r.x0)),
          tapIsShift_(r.x1 - r.x0 < bitsPerWord<WordType>()),
          srcX_(static_cast<long long>(r.x0) + tapX), tapY_(tapY) {
        const long long lastCol = static_cast<long long>(lv.next[0].width) - 1;
        colsInside_ = srcX_ >= 0 && srcX_ + static_cast<long long>(width_) <= lastCol;
        if constexpr (Staged) {
            tapsFresh_ = taps_->valid && taps_->tapX == tapX && taps_->tapY == tapY;
            if (!tapsFresh_) {
                taps_->tapX = tapX;
                taps_->tapY = tapY;
                taps_->valid = true;
            }
        }
    }

    /// @param y Absolute row in the level. @param i Row index within the window.
    void load(size_t y, size_t i, RowOperands<N, WordType>& o) {
        if constexpr (Staged) {
            if (!tapsFresh_) {
                extractTaps(y, taps_->taps[i]);
#ifdef BINCV_LK_STAGE_TIMING
                ++stageTiming().tapRows;
#endif
            }
            // ALIAS, do not copy. `Staged` is compile-time, so this branch is the
            // whole body here and the operands are used where they already live.
            o.taps = taps_->taps[i];
            o.self = staged_->self[i];
            o.magX = staged_->magX[i];
            o.magY = staged_->magY[i];
            o.signX = staged_->signX[i];
            o.signY = staged_->signY[i];
        } else {
            extractTaps(y, o.tapScratch);
            extractInvariants(y, o.scratch[0], o.scratch[1], o.scratch[2], o.signX, o.signY);
            o.taps = o.tapScratch;
            o.self = o.scratch[0];
            o.magX = o.scratch[1];
            o.magY = o.scratch[2];
        }
    }

private:
    /// The four displaced taps: the `+1`-is-a-shift and the interior fast path.
    ///
    /// **ROW i's LOWER TAP IS ROW i+1's UPPER TAP** — they name the same level row at
    /// the same displacement, and the window is walked in increasing `y`, so carrying
    /// it forward halves the reads of `lv.next`..
    ///
    /// Sound because the two spellings agree wherever both apply: `alignedWord` is
    /// the interior fast path for exactly the case `displacedRow(...).word(0)` would
    /// compute the same bits more slowly, and outside it both take `displacedRow`.
    WordType readNext(long long sy, size_t k, long long sx) const {
        if (colsInside_ && sx == srcX_ && sy >= 0 &&
            sy < static_cast<long long>(lv_.next[0].height)) {
            return alignedWord<WordType>(lv_.next[k].row(static_cast<size_t>(sy)), words_,
                                         static_cast<size_t>(sx));
        }
        return displacedRow<WordType>(lv_.next[k], sy, sx).word(0);
    }

    void extractTaps(size_t y, WordType (*out)[4]) {
        const long long srcY = static_cast<long long>(y) + tapY_;
        const bool carryOk = haveCarry_ && y == carryRow_ + 1;
        for (size_t k = 0; k < N; ++k) {
            const WordType upper = carryOk ? carry_[k] : readNext(srcY, k, srcX_);
            const WordType lower = readNext(srcY + 1, k, srcX_);
            carry_[k] = lower;
            out[k][0] = upper;
            out[k][2] = lower;
            if (tapIsShift_) {
                out[k][1] = static_cast<WordType>(upper >> 1);
                out[k][3] = static_cast<WordType>(lower >> 1);
            } else {
                const WordType upperR =
                    carryOk ? carryShift_[k] : readNext(srcY, k, srcX_ + 1);
                const WordType lowerR = readNext(srcY + 1, k, srcX_ + 1);
                carryShift_[k] = lowerR;
                out[k][1] = upperR;
                out[k][3] = lowerR;
            }
        }
        carryRow_ = y;
        haveCarry_ = true;
    }

    /// The eight previous-frame words -- what stages when it can.
    void extractInvariants(size_t y, WordType* self, WordType* magX, WordType* magY,
                           WordType& signX, WordType& signY) const {
        for (size_t k = 0; k < N; ++k) {
            self[k] = alignedWord<WordType>(lv_.prev[k].row(y), words_, x0_);
            magX[k] = static_cast<WordType>(
                alignedWord<WordType>(lv_.dxMag[k].row(y), words_, x0_) & mask_);
            magY[k] = static_cast<WordType>(
                alignedWord<WordType>(lv_.dyMag[k].row(y), words_, x0_) & mask_);
        }
        signX = alignedWord<WordType>(lv_.dxSign.row(y), words_, x0_);
        signY = alignedWord<WordType>(lv_.dySign.row(y), words_, x0_);
    }

    const LKLevelN<N, WordType>& lv_;
    const StagedWindow<N, WordType>* staged_;
    TapCache<N, WordType>* taps_;
    size_t x0_, width_, words_;
    WordType mask_;
    bool tapIsShift_, colsInside_ = false, tapsFresh_ = false;
    WordType carry_[N] = {};
    WordType carryShift_[N] = {};
    bool haveCarry_ = false;
    size_t carryRow_ = 0;
    long long srcX_, tapY_;
};

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
