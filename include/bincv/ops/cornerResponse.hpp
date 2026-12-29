#pragma once

/// @file cornerResponse.hpp
/// @brief The minimum-eigenvalue corner response, as a whole map or a row at a time.
/// **API TIER 2.** ops/corner.hpp includes this and selects corners from it.
///
/// At `blockSize == 3` both forms are the bit-sliced row (impl/cornerSliced.hpp). At any
/// other size the map slides two window counts down each column and the row recomputes
/// every window; the numbers are the same either way.

#include <cstddef>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../impl/cornerEigen.hpp"
#include "../impl/cornerSliced.hpp"
#include "../quantMat.hpp"
#include "cornerTypes.hpp"
#include "reduce.hpp"   // countAndSplit, countCovariance, SlidingWindowCount

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief One ROW of the minimum-eigenvalue response map. **API TIER 2** -- the
/// same numbers `cornerMinEigenVal` writes into row `y`, bit for bit.
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`; set is NEGATIVE.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param blockSize Side of the square covariance window, >= 1.
/// @param y Row of the frame to evaluate, in `[0, height)`.
/// @param dstRow Caller-owned array of at least `magX.width` floats.
///
/// @note **The building block a caller streams with**, and the one the rolling
/// form below uses. A caller with a camera and no megabyte can size a
/// `kResponseRingRows`-row buffer and drive this directly.
/// @note **Row-major, and therefore RECOMPUTED rather than slid.** Nothing in
/// ops/reduce.hpp slides SIDEWAYS, and the downward accumulator
/// `cornerMinEigenVal` uses would need one instance per column -- a
/// `width`-long scratch array, which is exactly the carry the streaming form
/// is held to count. One fused `countCovariance` per pixel needs none, and
/// that recomputation measured FASTER than the sliding form at `blockSize` 3.
/// It is slower at 15 and 31; the measured crossover is in the block-size
/// table above. At `blockSize` 3 the bit-sliced form replaces both.
/// @note **Bit-identical to `cornerMinEigenVal`'s row `y`, not merely close.**
/// Both feed `impl::minEigenValue` the same exact integers -- the sums are
/// popcounts and cannot differ between a slid and a recomputed traversal.
/// `Corner.Streaming_RowMatchesFrameMap_*` compares every pixel.
/// @note Windows CLIP at the frame edge (promise 2), as above.
/// @note Never throws; allocates nothing; no scratch at all.
template <typename WordType>
inline void cornerMinEigenValRow(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                                 BinMatConstView<WordType> signX, BinMatConstView<WordType> signY,
                                 int blockSize, int y, float* dstRow) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(blockSize > 0, "corner: blockSize must be positive");
    if (magX.width == 0 || magX.height == 0) return;
    BINCV_ASSERT(dstRow != nullptr, "corner: a non-empty row needs a non-null destination");
    BINCV_ASSERT(y >= 0 && y < static_cast<int>(magX.height),
                 "corner: the row index must be inside the frame");

    // blockSize 3 is the reference pipeline's value and the case the bit-sliced
    // box sums above cover. Other block sizes keep the per-pixel form: the fast
    // path serves the shipped configuration and the general one stays for the
    // rest.
    if (blockSize == 3) {
        impl::cornerMinEigenValRowSliced<WordType>(magX, magY, signX, signY,
                                                   static_cast<size_t>(y), dstRow);
        return;
    }

    const int width = static_cast<int>(magX.width);
    for (int x = 0; x < width; ++x) {
        // The fused four-popcount form: one traversal, no scratch, no
        // selector plane. The sliding form's `countAndSplit` + two slid row counts
        // produce the same three integers by a different route.
        const CovarianceCount c = countCovariance<WordType>(magX, magY, signX, signY,
                                                            impl::blockWindow(x, y, blockSize));
        dstRow[static_cast<size_t>(x)] =
            impl::minEigenValue(static_cast<long long>(c.xx), static_cast<long long>(c.yy),
                                c.crossTerm());
    }
}

/// @brief The minimum-eigenvalue corner response at every pixel, from binarized
/// ternary derivatives. **API TIER 2** -- `cv::cornerMinEigenVal`'s role
/// with the reference pipeline's BINARIZED numerics, NOT bit-exact against
/// it (see the tier note at the top of this file).
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`; set is NEGATIVE.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param blockSize Side of the square covariance window, >= 1. The reference uses
/// 3. Anchored as `cv::boxFilter` anchors it (impl::blockWindow).
/// @param dst Caller-owned response map with the planes' dimensions. Every pixel
/// is written; nothing is read from it.
///
/// @note **This is the sliding form.** Two `SlidingWindowCount`s carry `sumXX` and
/// `sumYY` down each column; only the cross term is recomputed per position,
/// because nothing in ops/reduce.hpp slides a split. The full argument, and
/// what it does and does not predict about the speedup, is under "THE
/// SLIDING FORM" at the top of the file.
/// @note **Windows CLIP at the frame edge** (the promise 2) where the
/// reference's box filter replicates. See "THE BORDER" above for exactly
/// which pixels that can move.
/// @note **TERNARY PLANES ONLY, and this overload cannot check it** -- a
/// `BinMatConstView` carries no plane count, so an N-bit level's planes
/// compile here and give the LSB plane's response. Prefer the container
/// spelling. ops/covariance.hpp promise 1 has the measured example.
/// @note Never throws; no allocation; no scratch beyond two accumulators.
template <typename WordType>
inline void cornerMinEigenVal(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                              BinMatConstView<WordType> signX, BinMatConstView<WordType> signY,
                              int blockSize, ResponseMap dst) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(dst.width == magX.width && dst.height == magX.height,
                 "corner: the response map must have the planes' dimensions");
    BINCV_ASSERT(blockSize > 0, "corner: blockSize must be positive");

    if (magX.width == 0 || magX.height == 0) return;

    BINCV_ASSERT(dst.data != nullptr, "corner: a non-empty response map needs a non-null pointer");
    BINCV_ASSERT(dst.stride >= dst.width || dst.height <= 1,
                 "corner: multi-row map needs a stride covering a whole row");

    // AT blockSize 3 THE ROW FORM WRITES THIS SAME MAP, BIT FOR BIT, FROM BIT-SLICED
    // BOX SUMS -- measured 2.3x to 2.6x faster than the sliding sweep below at
    // 640x480, over 307200 response pixels of which none differ. Above 3 the sweep
    // wins: 5 through 9 measure as a tie and 11 upward favour it, so the dispatch
    // sits at the one size where the difference is not inside the noise. It is also
    // the size every pipeline here runs.
    if (blockSize == 3) {
        for (size_t y = 0; y < magX.height; ++y) {
            cornerMinEigenValRow<WordType>(magX, magY, signX, signY, blockSize,
                                           static_cast<int>(y), dst.row(y));
        }
        return;
    }

    const int width = static_cast<int>(magX.width);
    const int height = static_cast<int>(magX.height);
    const int off = blockSize / 2;

    // COLUMN-MAJOR, because SlidingWindowCount slides downward and a row-major
    // sweep would need one accumulator per column -- caller-owned scratch this
    // operation does not take. Two accumulators, rebuilt per column, is the price.
    for (int x = 0; x < width; ++x) {
        SlidingWindowCount<WordType> xxSlide(magX, Rect(x - off, -off, blockSize, blockSize));
        SlidingWindowCount<WordType> yySlide(magY, Rect(x - off, -off, blockSize, blockSize));

        for (int y = 0; y < height; ++y) {
            // The one number with no incremental form: `magX & magY` split by
            // `signX ^ signY`, recomputed per position through the four-argument
            // form -- the one that needs no selector plane.
            const SplitCount xy = countAndSplit<WordType>(magX, magY, signX, signY,
                                                          impl::blockWindow(x, y, blockSize));
            dst.row(static_cast<size_t>(y))[static_cast<size_t>(x)] = impl::minEigenValue(
                static_cast<long long>(xxSlide.count()), static_cast<long long>(yySlide.count()),
                xy.crossTerm());
            xxSlide.slideDown();
            yySlide.slideDown();
        }
    }
}

/// @brief The container spelling of cornerMinEigenVal. **API TIER 2.**
/// @param dx Horizontal ternary derivative -- what `derivativeX` writes at level 0.
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @note **Ternary only.** `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an N-bit
/// level is "no matching function" here rather than a silently wrong map.
/// @note A thin naming of the view form: the container knows which plane is
/// magnitude and which is sign, and the kernel does not have to.
template <typename WordType>
inline void cornerMinEigenVal(const TernaryMat<WordType>& dx, const TernaryMat<WordType>& dy,
                              int blockSize, ResponseMap dst) {
    cornerMinEigenVal<WordType>(dx.constMagnitude(0), dy.constMagnitude(0), dx.constSign(),
                                dy.constSign(), blockSize, dst);
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
