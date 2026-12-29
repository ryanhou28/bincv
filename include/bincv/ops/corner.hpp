#pragma once

/// @file corner.hpp
/// @brief Corner detection: `cv::goodFeaturesToTrack`'s selection over the
/// minimum-eigenvalue response of a binarized derivative. **API TIER 2** -- its role and
/// call shape with deliberately different numerics. NOT bit-exact against OpenCV.
///
/// A corner is a pixel whose surrounding window has gradient in both directions. The
/// response is the smaller eigenvalue of that window's 2x2 gradient matrix, whose three
/// sums are exact integers from population counts. The selection then keeps the
/// responses above a fraction of the frame's strongest, suppresses all but 3x3 maxima,
/// ranks what is left, and accepts strongest first at a minimum distance.
///
/// **Which form to call.** All return the same corners in the same order.
///
/// - `goodFeaturesToTrackStreaming` with a ring keeps three response rows. It is the one
///   to use at `blockSize` 3, where it is the faster and by far the smaller.
/// - ...with a ring and a pool also bounds the candidate memory, and sweeps again when
///   the pool runs out.
/// - ...from a `GradientSource` derives the gradient as it goes, so the derivative planes
///   are never stored.
/// - `goodFeaturesToTrack` with a scratch map keeps the frame's whole response, for a
///   caller who wants the map or runs a block of about 15 or more.
/// - `goodFeaturesToTrack` with no scratch allocates its ring, for porting from OpenCV.
///
/// **Where the rest is**, in the order a reader wants it:
///
/// | File | Holds |
/// |---|---|
/// | ops/cornerTypes.hpp | `Corner`, `GoodFeaturesParams`, `CornerResult`, `ResponseMap` |
/// | ops/cornerResponse.hpp | the response as a map or a row, at any block size |
/// | impl/cornerSliced.hpp | the response row at `blockSize` 3, a word of pixels at a time |
/// | impl/cornerEigen.hpp | one window's response, and its 3x3 tables |
/// | impl/cornerSweep.hpp | the running maximum, the 3x3 suppression, masks, the three-row sweep |
/// | impl/cornerRank.hpp | the order of corners, the ranking, the spacing filter |
/// | impl/cornerSelect.hpp | the selections over a map and over a bounded pool |
/// | impl/cornerGroups.hpp, impl/cornerConfig.hpp | the zero-group bitmap, the compile-time choices |
///
/// docs/ARCHITECTURE.md section 12 has the reasons and the measurements: what is taken
/// from the reference and where this departs from it, why no comparison needs a
/// tolerance, why three rows are enough, and what each form costs.
///
/// **PROMISES**
///
/// 1. **Ternary planes only, i.e. pyramid level 0.** The container spellings reject
///    `SignedQuantMat<N>` for `N > 1` at compile time; the view spellings cannot.
/// 2. **Windows clip at the frame edge**, where the reference's box filter replicates.
/// 3. **Views, never containers, in the kernels.** The response map is a caller-owned
///    `float` buffer described by `ResponseMap`.
/// 4. **No heap**, except in the one overload that says so. The candidate list is the
///    caller's output array (the capacity contract on `selectGoodFeatures`), and
///    ranking and spacing work inside it.
/// 5. **Never throws.** Mismatched dimensions, a non-positive `blockSize`, a stride too
///    short for a row and a null map are programming errors, reported by BINCV_ASSERT in
///    debug builds and undefined in release.
/// 6. **Padding is never counted.**

#include <algorithm>
#include <cstddef>
#include <new>  // std::nothrow -- the owning overload at the bottom, and nothing else

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../impl/cornerRank.hpp"
#include "../impl/cornerSelect.hpp"
#include "../impl/cornerSliced.hpp"
#include "../impl/cornerSweep.hpp"
#include "../quantMat.hpp"
#include "cornerResponse.hpp"
#include "cornerTypes.hpp"
#include "derivative.hpp"
#include "reduce.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief The quality threshold, 3x3 non-maximum suppression and minimum-distance
/// spacing filter `cv::goodFeaturesToTrack` performs, over an existing
/// response map. **API TIER 2.**
/// @param response The map, typically from cornerMinEigenVal. Read only.
/// @param params Quality level, minimum distance and corner cap. `blockSize` is
/// unused here -- it belongs to the map, which is already computed.
/// @param corners Caller-owned output array. **It is also the candidate buffer**;
/// see the capacity contract below.
/// @param capacity Number of `Corner`s `corners` can hold.
/// @return `{count, candidatesRanked, candidatesTruncated}`. The first `count`
/// entries of `corners` are the selected corners, strongest first.
///
/// @note **THE CAPACITY CONTRACT, WHICH IS NOT `maxCorners`.** `capacity` bounds
/// the NMS survivors this call can RANK, not the corners it returns. The
/// result equals the reference's exactly when `capacity` is at least the
/// number of survivors -- whose worst case is `(width-2)*(height-2)`, since
/// every interior pixel of an all-equal map is a 3x3 maximum. When capacity
/// is smaller, the `capacity` strongest survivors are ranked, the rest are
/// dropped, and `candidatesTruncated` is set: the returned `count` is then a
/// LOWER BOUND on the reference's, because a dropped survivor might have
/// been accepted by the spacing filter after the ranked ones ran out. The
/// flag is honest at `capacity == 0` too: a zero-length buffer holds no
/// survivor, so it reports truncation whenever the map has one, and only a
/// map with no survivor at all gives `{0, 0, false}`.
/// **Sizing `capacity` to `maxCorners` is the mistake this note exists to
/// prevent** -- 200 candidates out of 5000 fill the spacing filter's first
/// few slots and then run out. The reference pays an unbounded
/// `std::vector<const float*>` for the same thing; this operation takes the
/// caller's buffer instead, because a kernel does not allocate.
/// @note **The order of the four steps IS the specification.** Threshold, then
/// NMS, then rank, then spacing -- gftt.cpp's order. Swapping NMS and the
/// spacing filter changes which corners survive; the case that pins it is
/// `Corner.SelectionOrder_PinsNmsBeforeDistance`.
/// @note **The outermost row and column can never be corners.** The reference's
/// candidate scan runs `[1, height-1) x [1, width-1)` -- so does this one,
/// which is also why the map's border deviation from the reference cannot
/// reach the output.
/// @note Ties in response are broken by DESCENDING raster position, which is what
/// gftt.cpp's `greaterThanPtr` does on pointers into a contiguous map. See
/// `impl::CornerStronger`.
/// @note No allocation: an in-place bounded heap, an in-place `std::sort`, and an
/// in-place compaction. Never throws.
inline CornerResult selectGoodFeatures(ConstResponseMap response,
                                       const GoodFeaturesParams& params, Corner* corners,
                                       size_t capacity) {
    return impl::selectGoodFeaturesWith(response, impl::AdmitAll{}, params, corners, capacity);
}

/// @brief The same selection, restricted to the pixels a mask admits. **API TIER 2**
/// -- `cv::goodFeaturesToTrack`'s `mask` argument, over an existing response map.
/// @tparam WordType The mask's word type.
/// @param response The map, typically from cornerMinEigenVal. Read only.
/// @param mask One bit per pixel, the response map's dimensions; a SET bit admits its
/// pixel. **An empty mask admits everything**, which is what a defaulted
/// `cv::noArray()` does.
/// @param params Quality level, minimum distance and corner cap.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. The capacity contract above applies unchanged.
/// @return `{count, candidatesRanked, candidatesTruncated}`.
///
/// @note **THE MASK GATES CANDIDATES AND THE QUALITY THRESHOLD, NOT THE SUPPRESSION.**
/// That is `cv::goodFeaturesToTrack`'s behaviour and it is not an accident of it:
/// `minMaxLoc` takes the mask, so the threshold is a fraction of the strongest
/// ADMITTED response; the 3x3 dilate does not, so a masked-out pixel still
/// suppresses an admitted neighbour it dominates. Zeroing the masked pixels of
/// the map instead gets the first right and the second wrong, and the two
/// differ at every mask boundary.
/// @note **A mask is a binary image, so here it is one bit per pixel** -- 38400 B at
/// 640x480, against the 307200 B `CV_8U` mask OpenCV takes for the same thing.
/// @note **This is not how you avoid re-detecting on top of live tracks.** Those are
/// not a property of this frame's response map; `bincv::spaceCandidates` is that
/// operation, and a VIO frontend needs both.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult selectGoodFeatures(ConstResponseMap response, BinMatConstView<WordType> mask,
                                       const GoodFeaturesParams& params, Corner* corners,
                                       size_t capacity) {
    if (mask.empty()) {
        return impl::selectGoodFeaturesWith(response, impl::AdmitAll{}, params, corners, capacity);
    }
    BINCV_ASSERT(mask.width == response.width && mask.height == response.height,
                 "corner: the mask must have the response map's dimensions");
    return impl::selectGoodFeaturesWith(response, impl::AdmitMasked<WordType>{mask}, params,
                                        corners, capacity);
}

// ---------------------------------------------------------------------------
// STAGE 3 -- the whole operation
// ---------------------------------------------------------------------------

/// @brief `goodFeaturesToTrack` over a binarized ternary derivative pair: the
/// response map, then the selection. **API TIER 2** -- the same role and
/// call shape as `cv::goodFeaturesToTrack`, with the reference pipeline's
/// BINARIZED numerics. **Not bit-exact against OpenCV.**
/// @tparam WordType The containers' word type.
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param params Defaults are the reference pipeline's four values.
/// @param scratch Caller-owned response map with the derivatives' dimensions. It
/// is written, then read. **This is the operation's whole memory cost**:
/// 4 bytes per pixel, 1228800 B at 640x480 -- eight times the four
/// one-bit planes it reads, and the reason it is the caller's to place,
/// reuse across frames, or point at a pool. **If the map itself is not
/// wanted, `goodFeaturesToTrackStreaming` returns the same corners over a
/// three-row ring** -- 7680 B, and measurably faster at `blockSize` 3.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **Read selectGoodFeatures' capacity
/// contract**: this is not `maxCorners`.
/// @return `{count, candidatesRanked, candidatesTruncated}`.
///
/// @note **Ternary only** -- `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an
/// N-bit pyramid level does not match this overload (promise 1).
/// @param mask Optional, one bit per pixel, the derivatives' dimensions; a SET bit
/// admits its pixel. **Empty admits everything**, which is what a defaulted
/// `cv::noArray()` does. It gates candidates and the quality threshold but
/// not the suppression -- see `selectGoodFeatures`' masked overload, which
/// spells out why those three are not the same choice.
/// @note **IF WHAT YOU WANTED THE MASK FOR WAS TO AVOID DETECTING ON TOP OF TRACKS
/// YOU ARE ALREADY FOLLOWING, THAT IS `ops/occupancy.hpp`, NOT A MASK HERE.**
/// This operation's spacing filter spaces a detection's corners against EACH
/// OTHER -- `cv::goodFeaturesToTrack`'s job and all of it -- and the previous
/// frame's tracks are not among its inputs and cannot be, because they are not
/// a property of the response map. `bincv::spaceCandidates(corners, count,
/// live, liveCount, radius, freeSlots)` is the second half, and every VIO
/// frontend needs both. It exists because this library's own example had
/// written that loop by hand.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrack(const TernaryMat<WordType>& dx,
                                        const TernaryMat<WordType>& dy,
                                        const GoodFeaturesParams& params, ResponseMap scratch,
                                        Corner* corners, size_t capacity,
                                        BinMatConstView<WordType> mask = {}) {
    cornerMinEigenVal<WordType>(dx, dy, params.blockSize, scratch);
    return selectGoodFeatures<WordType>(ConstResponseMap(scratch), mask, params, corners,
                                        capacity);
}

/// @brief `goodFeaturesToTrack` over a THREE-ROW ring instead of a frame-sized
/// response map. **API TIER 2**, and **bit-for-bit the same corners** as
/// the frame-map spelling above.
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param params Defaults are the reference pipeline's four values.
/// @param ring Caller-owned scratch: `magX.width` wide, **at least
/// `kResponseRingRows` rows**, any stride covering a row. 7680 B at
/// 640 px against the frame map's 1228800 B. Written, then read; nothing
/// is read from it first, and its contents on return are unspecified.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **The capacity contract on
/// selectGoodFeatures applies UNCHANGED**, including which counts are
/// exact and when `candidatesTruncated` is set.
/// @return `{count, candidatesRanked, candidatesTruncated}` -- the same triple,
/// with the same corners in the same order, as
/// `goodFeaturesToTrack(dx, dy, params, frameMap, corners, capacity)`.
///
/// @note **EQUALITY IS THE CONTRACT, NOT A RESEMBLANCE.** Same count, same
/// coordinates, same order, same triple, on every frame -- ties included,
/// which is where a changed traversal order would show. Why that is exact
/// rather than approximate is the four-step argument in
/// docs/ARCHITECTURE.md section 12; `Corner.Streaming_*` proves it by comparing the full
/// arrays at four word types, six block sizes, several frame sizes and
/// capacities that truncate.
/// @note **One pass, not two.** The global maximum is carried as a running
/// maximum and the threshold applied after the last row; the candidate
/// heap is a top-K over RAW 3x3 maxima, which the threshold then filters.
/// @note **The whole extra carry is ONE `float`** (the strongest discarded
/// candidate, which is what `candidatesTruncated` is computed from). No
/// per-column accumulator, no second candidate array, no carried
/// derivative rows -- so the true peak is `3 * width * 4` bytes plus the
/// candidate array the frame-map form already owns.
/// @param mask Optional, one bit per pixel, the derivative planes' dimensions; a
/// SET bit admits its pixel, and **empty admits everything**. It gates
/// candidates and the quality threshold but not the suppression -- the rule
/// `selectGoodFeatures`' masked overload spells out -- and the seed row's
/// running maximum is gated the same way, so the two forms agree under a
/// mask exactly as they do without one.
/// @note **TERNARY PLANES ONLY, and this overload cannot check it** -- a
/// `BinMatConstView` carries no plane count. Prefer the container
/// spelling.
/// @note Never throws; allocates nothing; the ring is the caller's.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(BinMatConstView<WordType> magX,
                                                 BinMatConstView<WordType> magY,
                                                 BinMatConstView<WordType> signX,
                                                 BinMatConstView<WordType> signY,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, Corner* corners,
                                                 size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(params.blockSize > 0, "corner: blockSize must be positive");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    CornerResult out;
    if (magX.width == 0 || magX.height == 0) return out;

    BINCV_ASSERT(ring.data != nullptr, "corner: the streaming form needs a non-null ring");
    BINCV_ASSERT(ring.width == magX.width, "corner: the ring must be as wide as the frame");
    BINCV_ASSERT(ring.height >= kResponseRingRows,
                 "corner: the ring needs kResponseRingRows rows -- three, at every blockSize");
    BINCV_ASSERT(ring.stride >= ring.width, "corner: the ring's stride must cover a whole row");
    BINCV_ASSERT(mask.empty() || (mask.width == magX.width && mask.height == magX.height),
                 "corner: the mask must have the derivative planes' dimensions");

    const bool masked = !mask.empty();
    // The whole carry, beside the caller's two buffers: the number of retained
    // candidates and the strongest response this call THREW AWAY. The second is
    // what `candidatesTruncated` is reconstructed from: a discarded maximum above the
    // threshold means the survivors outnumbered the capacity, and only that does.
    // -1 is below every possible threshold, since a response is never negative.
    size_t retained = 0;
    float maxDiscarded = -1.0f;
    // See the frame-map form: raster order survives until the heap evicts.
    bool rasterOrdered = true;

    const float runningMax = impl::sweepCornerCandidates<WordType>(
        magX, magY, signX, signY, params, ring, mask, [&](int x, int cy, float val) {
            Corner candidate;
            candidate.x = x;
            candidate.y = cy;
            candidate.response = val;

            if (retained < capacity) {
                corners[retained++] = candidate;
                if (retained == capacity) {
                    std::make_heap(corners, corners + retained, impl::CornerStronger());
                }
                return;
            }
            if (capacity == 0) {
                if (val > maxDiscarded) maxDiscarded = val;
                return;
            }
            rasterOrdered = false;
            if (impl::CornerStronger()(candidate, corners[0])) {
                if (corners[0].response > maxDiscarded) maxDiscarded = corners[0].response;
                std::pop_heap(corners, corners + retained, impl::CornerStronger());
                corners[retained - 1] = candidate;
                std::push_heap(corners, corners + retained, impl::CornerStronger());
            } else if (val > maxDiscarded) {
                maxDiscarded = val;
            }
        });

    if (masked && runningMax == -1.0f) return out;

    // The threshold, now that the last row has been seen. Formed exactly as
    // selectGoodFeatures forms it -- product in `double`, narrowed to `float`,
    // strictly-greater comparison -- because equality of the two forms is
    // equality of this number first.
    const float threshold =
        static_cast<float>(static_cast<double>(runningMax) * params.qualityLevel);

    // The post-filter, compacting in place. The survivors above a threshold are an
    // up-set of the ranking's order, so the strongest `capacity` raw maxima filtered now
    // are the set the frame-map form ranks (docs/ARCHITECTURE.md section 12).
    size_t ranked = 0;
    for (size_t i = 0; i < retained; ++i) {
        if (corners[i].response > threshold) corners[ranked++] = corners[i];
    }
    out.candidatesRanked = ranked;
    out.candidatesTruncated = (maxDiscarded > threshold);
    if (ranked == 0) return out;

    // From here the stages are selectGoodFeatures' 4a and 4b, on the same array
    // in the same order with the same limit. The threshold pass above only
    // compacted, so a raster-ordered pool is raster-ordered still.
    impl::rankCandidates(corners, ranked, capacity, rasterOrdered);

    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    size_t kept = 0;
    if (params.minDistance >= 1.0) {
        kept = impl::spacingFilter(corners, ranked, params.minDistance, limit);
    } else {
        kept = (ranked < limit) ? ranked : limit;
    }
    out.count = kept;
    return out;
}

/// @brief `goodFeaturesToTrackStreaming` in memory the CALLER bounds, with the same
/// corners an unbounded pool would give. **API TIER 2** -- `cv::goodFeaturesToTrack`'s
/// selection.
///
/// **WHY A SECOND FORM.** The selection ranks every local maximum above the quality
/// threshold and walks them strongest first, keeping one when no kept corner is
/// within `minDistance`, until `maxCorners` are kept. How deep that walk goes is a
/// property of the image: on the reference sequence at 752x480 it runs through
/// 3,000 to 23,000 candidates, because most detections end with fewer than
/// `maxCorners` corners and so exhaust the candidates. The one-pool form holds them
/// all or truncates -- and a truncated pool changes the answer. This form takes a
/// pool of any size and SWEEPS AGAIN when the walk outruns it: each pass keeps the
/// strongest candidates strictly weaker than every one already walked, ranks them
/// and continues the same walk. The corners are those of an unbounded pool, in the
/// same order; a smaller pool costs a response sweep per pass instead of memory.
///
/// @param pool The candidate pool, `poolCapacity` entries, the caller's; at least 1.
/// @param corners Where the kept corners go, strongest first; `capacity` entries.
/// At most `min(capacity, maxCorners)` are kept, as in the other forms.
/// @note `candidatesRanked` counts every candidate walked, over all passes;
/// `candidatesTruncated` is always false; `passes` says how many sweeps it took.
/// @note **TERNARY PLANES ONLY**, as the view form above.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(BinMatConstView<WordType> magX,
                                                 BinMatConstView<WordType> magY,
                                                 BinMatConstView<WordType> signX,
                                                 BinMatConstView<WordType> signY,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, CornerCandidate* pool,
                                                 size_t poolCapacity, Corner* corners,
                                                 size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(magX.width <= 65535 && magX.height <= 65535,
                 "corner: a pool entry holds a position in 16 bits");
    BINCV_ASSERT(params.blockSize > 0, "corner: blockSize must be positive");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(pool != nullptr && poolCapacity > 0, "corner: the pool needs at least one entry");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    return impl::selectWithBoundedPool(
        magX.width, magX.height, params, ring, !mask.empty(),
        [&](auto&& onCandidate) {
            return impl::sweepCornerCandidates<WordType>(magX, magY, signX, signY, params, ring,
                                                         mask, onCandidate);
        },
        pool, poolCapacity, corners, capacity);
}

/// @brief `goodFeaturesToTrackStreaming` in a bounded pool, deriving the gradient as it
/// sweeps instead of reading stored derivative planes. **API TIER 2** -- the corners
/// the stored form returns from `derivativeX`/`derivativeY` of the same image with the
/// same border, bit for bit.
/// @param src The image, and the derivative's border.
/// @param gradientRows Caller scratch of at least `gradientRowWords<N, WordType>(width)`
/// words: the three derivative rows the 3x3 window reads, made as the sweep reaches
/// them, so the derivative planes are never held -- at 752x480, 1,152 bytes where the
/// two level-0 planes are 90,240.
/// @note blockSize 3 only, the reference value and the bit-sliced response's. Any
/// other returns no corners (and asserts in a checked build).
/// @note Each sweep derives the frame's gradient again, so a detection the pool makes
/// sweep twice derives it twice; the stored form reads its planes twice instead.
template <size_t N, typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(const GradientSource<N, WordType>& src,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, WordType* gradientRows,
                                                 size_t gradientRowWordsAvailable,
                                                 CornerCandidate* pool, size_t poolCapacity,
                                                 Corner* corners, size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    const size_t width = src.planes[0].width;
    const size_t height = src.planes[0].height;
    BINCV_ASSERT(params.blockSize == 3,
                 "corner: the on-demand gradient serves blockSize 3, the bit-sliced response");
    BINCV_ASSERT(width <= 65535 && height <= 65535,
                 "corner: a pool entry holds a position in 16 bits");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(pool != nullptr && poolCapacity > 0, "corner: the pool needs at least one entry");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");
    BINCV_ASSERT((gradientRows != nullptr &&
                  gradientRowWordsAvailable >= gradientRowWords<N, WordType>(width)),
                 "corner: the gradient scratch must hold gradientRowWords(width) words");
    static_cast<void>(gradientRowWordsAvailable);
    if (params.blockSize != 3) {
        CornerResult none;
        none.passes = 0;
        return none;
    }

    const size_t words = impl::minRowWords<WordType>(width);
    const ptrdiff_t leftSrc = impl::borderIndex(static_cast<ptrdiff_t>(-1), width, src.border);
    const ptrdiff_t rightSrc =
        impl::borderIndex(static_cast<ptrdiff_t>(width), width, src.border);
    // Slot s, axis a (0 = x), plane p (N = the sign): one row of `words` words each.
    const auto rowOf = [&](size_t slot, size_t axis, size_t plane) {
        return gradientRows + ((slot * 2 + axis) * (N + 1) + plane) * words;
    };
    size_t derived = 0;  // derivative rows made in this sweep
    const auto derive = [&](size_t r) {
        const size_t slot = r % kResponseRingRows;
        const WordType* srcRow[N];
        const WordType* rowA[N];
        const WordType* rowB[N];
        WordType* magX[N];
        WordType* magY[N];
        const ptrdiff_t ya = impl::borderIndex(static_cast<ptrdiff_t>(r) + 1, height, src.border);
        const ptrdiff_t yb = impl::borderIndex(static_cast<ptrdiff_t>(r) - 1, height, src.border);
        for (size_t p = 0; p < N; ++p) {
            srcRow[p] = src.planes[p].row(r);
            rowA[p] = ya >= 0 ? src.planes[p].row(static_cast<size_t>(ya)) : nullptr;
            rowB[p] = yb >= 0 ? src.planes[p].row(static_cast<size_t>(yb)) : nullptr;
            magX[p] = rowOf(slot, 0, p);
            magY[p] = rowOf(slot, 1, p);
        }
        impl::gradientRow<N, WordType>(srcRow, rowA, rowB, width, leftSrc, rightSrc,
                                       src.borderValue, magX, rowOf(slot, 0, N), magY,
                                       rowOf(slot, 1, N));
    };
    // Response row y reads derivative rows y - 1 .. y + 1, which the sweep reaches in
    // order: each row is made once per sweep, when the response first needs it.
#if BINCV_CORNER_GROUP_SKIP
    const auto rowAt = [&](int yi, float* dst, const auto&... groups) {
#else
    const auto rowAt = [&](int yi, float* dst) {
#endif
        const size_t y = static_cast<size_t>(yi);
        const size_t need = y + 1 < height ? y + 1 : height - 1;
        while (derived <= need) derive(derived++);
        const WordType* mxr[3];
        const WordType* myr[3];
        const WordType* sxr[3];
        const WordType* syr[3];
        for (size_t k = 0; k < 3; ++k) {
            const bool ok = y + k >= 1 && y + k - 1 < height;
            const size_t slot = ok ? (y + k - 1) % kResponseRingRows : 0;
            mxr[k] = ok ? rowOf(slot, 0, 0) : nullptr;
            myr[k] = ok ? rowOf(slot, 1, 0) : nullptr;
            sxr[k] = ok ? rowOf(slot, 0, N) : nullptr;
            syr[k] = ok ? rowOf(slot, 1, N) : nullptr;
        }
#if BINCV_CORNER_GROUP_SKIP
        impl::cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width,
                                                       y > 0 && y + 1 < height, dst, groups...);
#else
        impl::cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width,
                                                       y > 0 && y + 1 < height, dst);
#endif
    };
    return impl::selectWithBoundedPool(
        width, height, params, ring, !mask.empty(),
        [&](auto&& onCandidate) {
            derived = 0;
            return impl::sweepCornerResponses<WordType>(width, height, params, ring, mask, rowAt,
                                                        onCandidate);
        },
        pool, poolCapacity, corners, capacity);
}

/// @brief The container spelling of the streaming form. **API TIER 2.**
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param ring Caller-owned scratch, `dx.cols` wide and at least
/// `kResponseRingRows` rows.
/// @note **Ternary only** -- `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an
/// N-bit pyramid level does not match this overload, exactly as it does not
/// match `goodFeaturesToTrack`.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(const TernaryMat<WordType>& dx,
                                                 const TernaryMat<WordType>& dy,
                                                 const GoodFeaturesParams& params, ResponseMap ring,
                                                 Corner* corners, size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    return goodFeaturesToTrackStreaming<WordType>(dx.constMagnitude(0), dy.constMagnitude(0),
                                                  dx.constSign(), dy.constSign(), params, ring,
                                                  corners, capacity, mask);
}

/// @brief `goodFeaturesToTrack` with `cv::goodFeaturesToTrack`'s shape: no caller
/// scratch. **API TIER 2.**
/// @tparam WordType The containers' word type.
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param params Quality level, minimum distance, corner cap and block size.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **Read selectGoodFeatures' capacity
/// contract**: this is not `maxCorners`.
/// @param mask Optional, one bit per pixel; a SET bit admits its pixel. Empty admits
/// everything.
/// @return `{count, candidatesRanked, candidatesTruncated, allocationFailed}`, the same
/// corners in the same order as either scratch-taking spelling.
///
/// @note **THIS IS ONE OF THE TWO ENTRY POINTS IN THE LIBRARY THAT ALLOCATE** (the
/// other is `findEssentialMat`'s no-scratch overload in ops/essential.hpp),
/// and it is here so that a hosted caller porting from OpenCV does not have to
/// learn what a response ring is to make one call. It takes a three-row ring
/// -- 7680 B at 640 px, not the frame-sized map -- and releases it before
/// returning.
/// @note **IT IS A WRAPPER, NOT A SECOND IMPLEMENTATION.** It forwards to
/// `goodFeaturesToTrackStreaming`, which is the kernel. Nothing here is duplicated,
/// which is the property that stops the two from drifting apart.
/// @note **A TARGET WITH NO HEAP NEVER INSTANTIATES IT.** This is a template, so a
/// build that does not call it does not emit it, and the rest of the header keeps
/// the library's rule that a kernel does not allocate. On such a target, call
/// `goodFeaturesToTrackStreaming` and own the ring.
/// @note **Allocation failure is a RETURN VALUE, not a throw.** The library builds with
/// exceptions disabled, so this uses `new (std::nothrow)` and reports
/// `allocationFailed`; a caller cannot check for a failed allocation in advance,
/// which is what makes it a return value under this library's error policy.
template <typename WordType>
inline CornerResult goodFeaturesToTrack(const TernaryMat<WordType>& dx,
                                        const TernaryMat<WordType>& dy,
                                        const GoodFeaturesParams& params, Corner* corners,
                                        size_t capacity, BinMatConstView<WordType> mask = {}) {
    CornerResult out;
    const BinMatConstView<WordType> plane = dx.constMagnitude(0);
    if (plane.width == 0 || plane.height == 0) return out;

    float* ring = new (std::nothrow) float[kResponseRingRows * plane.width];
    if (ring == nullptr) {
        out.allocationFailed = true;
        return out;
    }
    const ResponseMap ringView{ring, plane.width, kResponseRingRows, plane.width};
    out = goodFeaturesToTrackStreaming<WordType>(dx, dy, params, ringView, corners, capacity,
                                                 mask);
    delete[] ring;
    return out;
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
