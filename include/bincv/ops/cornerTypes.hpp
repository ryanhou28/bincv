#pragma once

/// @file cornerTypes.hpp
/// @brief What a caller of ops/corner.hpp fills in and reads back: the response map's
/// view, a corner, the detection's parameters and its result. That header includes this
/// one.

#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "derivative.hpp"   // BorderType

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief A caller-owned, non-owning view of a `float` response map.
/// @note **API TIER 3 as a TYPE** -- OpenCV passes a `cv::Mat`, and binCV has no
/// float container. This is the same pointer/extent/stride shape
/// BinMatConstView uses, so a caller can point it at a `cv::Mat`'s
/// rows, a stack array or a pool block without a conversion.
/// @note `stride` is in ELEMENTS, not bytes, matching BinMatView's "in words".
struct ResponseMap {
    float* data = nullptr;  ///< first element of row 0
    size_t width = 0;       ///< row length in pixels
    size_t height = 0;      ///< number of rows
    size_t stride = 0;      ///< distance between rows, in floats

    ResponseMap() = default;
    /// @note **FOUR ARGUMENTS, AND THE CONSTRUCTOR EXISTS SO THREE WILL NOT COMPILE.**
    /// As a bare aggregate this type would accept `{data, width, height}` and
    /// leave `stride` zero, which makes `row(y)` return row 0 for every `y` --
    /// every row of a multi-row map aliased, silently. The `BINCV_ASSERT` in
    /// `row` catches that only in a checked build and is a NO-OP in release, so
    /// a release binary would run on garbage and look like it works. The same
    /// rule as BinMatView's constructor, for the same reason.
    ResponseMap(float* data_, size_t width_, size_t height_, size_t stride_)
        : data(data_), width(width_), height(height_), stride(stride_) {}

    bool empty() const { return data == nullptr || width == 0 || height == 0; }

    float* row(size_t y) {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
    const float* row(size_t y) const {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
};

/// @brief The read-only spelling of ResponseMap (the two-view-types rule).
/// **API TIER 3 as a type**, like ResponseMap.
struct ConstResponseMap {
    const float* data = nullptr;
    size_t width = 0;
    size_t height = 0;
    size_t stride = 0;

    ConstResponseMap() = default;
    ConstResponseMap(const float* data_, size_t width_, size_t height_, size_t stride_)
        : data(data_), width(width_), height(height_), stride(stride_) {}
    /// @note Implicit, so `selectGoodFeatures(map,...)` compiles with a mutable
    /// ResponseMap. Unlike the bit views this is never a template argument,
    /// so the deduction hazard does not arise.
    ConstResponseMap(const ResponseMap& m)
        : data(m.data), width(m.width), height(m.height), stride(m.stride) {}

    bool empty() const { return data == nullptr || width == 0 || height == 0; }

    const float* row(size_t y) const {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
};

/// @brief One detected corner: integer pixel coordinates and its response.
/// **API TIER 2 as a type** -- one entry of the point list
/// `cv::goodFeaturesToTrack` returns, with the response carried alongside.
/// @note **Integer coordinates, matching the reference.** gftt.cpp emits
/// `cv::Point2f((float)x, (float)y)` -- a float type holding an integer
/// value, because `cv::goodFeaturesToTrack`'s signature says `Point2f`.
/// Nothing in this operation is subpixel; ops/opticalFlow.hpp is where
/// subpixel positions come from.
/// @note Deliberately NOT named `KeyPoint`: `cv::KeyPoint` carries size, angle,
/// octave and class fields this does not have, and Tier 2 borrows call
/// shapes, not struct layouts.
struct Corner {
    int x = 0;              ///< column
    int y = 0;              ///< row
    float response = 0.0f;  ///< minimum eigenvalue at (x, y); never negative, never NaN
};

/// @brief The four parameters `goodFeaturesToTrack` takes, defaulted to the values
/// the reference pipeline actually runs. **API TIER 2** --
/// `cv::goodFeaturesToTrack`'s parameters.
/// @note The defaults are the reference pipeline's: 200 corners, quality level
/// 0.01, minimum distance 33.33333333333, block size 3. The reference selects
/// the minimum eigenvalue, which is why there is no Harris option here at all
/// -- an unused second response function is an untested one. Its Sobel
/// aperture setting is ignored by the BINARIZED derivative path (a fixed
/// `[-1, 0, 1]` tap), so it has no field.
struct GoodFeaturesParams {
    int maxCorners = 200;                    ///< <= 0 means "no limit" (reference behavior)
    double qualityLevel = 0.01;              ///< survivors need response > this * max response
    double minDistance = 33.33333333333;     ///< < 1 disables the spacing filter, as in gftt.cpp
    int blockSize = 3;                       ///< covariance window, square, centered as OpenCV centers it
};

/// @brief What `goodFeaturesToTrack` / `selectGoodFeatures` report back.
/// **API TIER 3** -- OpenCV returns a point vector and nothing else.
/// @note `candidatesTruncated` is not decoration. It is the ONLY way a caller
/// learns that the answer is a restriction of the reference's rather than
/// equal to it -- see the capacity contract on selectGoodFeatures.
struct CornerResult {
    size_t count = 0;                  ///< corners written to the caller's array
    size_t candidatesRanked = 0;       ///< NMS survivors that were ranked
    bool candidatesTruncated = false;  ///< true when `capacity` could not hold every NMS survivor
    /// @brief The owning overload could not obtain its ring. Nothing else ever sets it:
    /// every other entry point takes the caller's scratch and cannot fail this way.
    bool allocationFailed = false;
    /// @brief Sweeps of the response the bounded-pool form made: 1 when the
    /// candidates fitted its pool, more when the spacing walk outran it. The other
    /// forms always sweep once.
    size_t passes = 1;
};

/// @brief A candidate in the bounded-pool form's pool: eight bytes, where a `Corner`
/// is twelve. **API TIER 3.** Exact for any frame up to 65,535 pixels on a side --
/// the response is the same float, the position the same integers.
struct CornerCandidate {
    uint16_t x = 0;
    uint16_t y = 0;
    float response = 0.0f;
};

/// @brief Rows the streaming form's ring must have. **API TIER 3.**
/// @note THREE, whatever `blockSize` is. The suppression `goodFeaturesToTrack`
/// performs is a 3x3 `dilate` (gftt.cpp step 3) and does not grow with the
/// covariance window: the window that grows with `blockSize` is read out of
/// the BIT planes, which the streaming form does not stream.
constexpr size_t kResponseRingRows = 3;

/// @brief The image a detection takes its gradient from, and the border the gradient is
/// taken with -- `derivativeX` and `derivativeY`'s, defaulting as they do. **API TIER 3.**
/// @note One bit only. The response is the ternary gradient's, which reads one magnitude
/// plane; an N-bit image's gradient has N, and a detector handed one would rank corners
/// by the least significant of them -- a number, and not a corner response.
template <size_t N, typename WordType>
struct GradientSource {
    static_assert(N == 1, "GradientSource: detection derives a ternary gradient, so the "
                          "image must be one bit");
    BinMatConstView<WordType> planes[N];   ///< the image's planes, least significant first
    BorderType border = BORDER_REFLECT_101;
    bool borderValue = false;              ///< BORDER_CONSTANT's fill
};

/// @brief Words of scratch the on-demand detector needs at this width: three rows of
/// both derivatives, `N + 1` planes each. **API TIER 3.**
template <size_t N, typename WordType>
constexpr size_t gradientRowWords(size_t width) {
    constexpr size_t kBits = impl::bitsPerWord<WordType>();
    return kResponseRingRows * 2 * (N + 1) * ((width + kBits - 1) / kBits);
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
