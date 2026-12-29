#pragma once

/// @file areaHalfMedianEdgeStream.hpp
/// @brief The sensor stage at half size, fed full-size rows: each pair of rows is
/// halved 2x2 -- by the box mean (`AreaHalfMedianEdgeStream`, `resizeAreaHalf`) or by
/// a sensor's binning rule (`SensorBinMedianEdgeStream`, `sensorBinHalf`) -- then
/// `medianWide` and `edgeThreshold` run on the half-size rows as they are made.
/// **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// WHY THIS EXISTS
///
/// A frontend that runs at half resolution behind a full-size camera has two other
/// ways to get there, and both cost more:
///
/// - halve the frame, then run the stage on it: a half-size 8-bit frame held, 90,240
///   bytes at 752x480 in;
/// - halve rows into a staging buffer and push them to `MedianEdgeStream`: the staging
///   rows besides the stream's own, and every row the next push still reads copied.
///
/// This holds only the neighbourhood, at half width: the halved rows a median reads,
/// which are written once into a ring and read in place, and the three median rows the
/// edge test reads. For the reference's L that is 5 rows of 376 = 1,880 bytes at
/// 752x480 in, and no row is ever copied.
///
/// ---------------------------------------------------------------------------
/// WHICH HALVING
///
/// The box mean is what a frontend that only wants fewer pixels should take. The
/// sensor rule is for a camera paired with one that bins on its sensor: a stereo rig
/// whose right camera bins 2x2 on chip and whose left delivers full resolution gets
/// the left camera's half-size edge map in the right camera's own representation from
/// this stream, beside the left's full-size sensor stage over the same rows.
///
/// ---------------------------------------------------------------------------
/// ROWS ARRIVE IN PAIRS
///
/// A push takes an even number of full-size rows: each pair is one halved row, so
/// nothing of a pair has to be held across pushes. A camera's DMA delivers lines in
/// blocks, and a block of an odd number of lines is the caller's to split.
///
/// ---------------------------------------------------------------------------
/// BIT-IDENTICAL TO THE HALVING, THEN `medianWide`, THEN `edgeThreshold`
///
/// Every halved row comes from `impl::areaHalfRow` or `impl::sensorBinRow`, every
/// median row from `impl::medianRow`, every edge row from `impl::edgeRow` -- the bodies
/// the whole-frame calls loop over -- with the same borders, as in
/// ops/medianEdgeStream.hpp, which documents when each row is completed.
/// `tests/test_area_half_median_edge_stream.cpp` holds both streams to the three
/// whole-frame calls over every chunking.
///
/// @note Never allocates and never throws; the scratch is the caller's.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../binMat.hpp"
#include "../core/error.hpp"
#include "edge.hpp"
#include "medianEdgeStream.hpp"
#include "medianWide.hpp"
#include "resizeAreaHalf.hpp"
#include "sensorBinHalf.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief How a half-size stream halves each pair of rows: the parameter that tells
/// `AreaHalfMedianEdgeStream` from `SensorBinMedianEdgeStream`. **API TIER 3.**
enum class HalfBin {
    AREA,    ///< the box mean, `resizeAreaHalf`'s `(a + b + c + d + 2) >> 2`
    SENSOR,  ///< a sensor's binning rule, `sensorBinHalf`'s (8-bit sources only)
};

namespace impl {

/// The binning limit, held only by a stream that bins (`HalfBin::SENSOR`): the box's
/// stream keeps the box stream's layout and code. **INTERNAL.**
template <HalfBin B>
struct HalfBinLimit {
    explicit HalfBinLimit(uint8_t limit) : binLimit_(limit) {}
    uint8_t binLimit_;
};
template <>
struct HalfBinLimit<HalfBin::AREA> {
    explicit HalfBinLimit(uint8_t) {}
};

}  // namespace impl

/// @brief Each pair of full-size rows halved by `B`, then `medianWide`, then
/// `edgeThreshold`, two input rows at a time. **API TIER 3.** Callers name it by its
/// aliases below, `AreaHalfMedianEdgeStream` and `SensorBinMedianEdgeStream`, which fix
/// the halving; one class rather than two, so the two halvings share one schedule.
/// @tparam K, WordType, C, R, S As `MedianEdgeStream`.
/// @tparam SrcT An unsigned 8- or 16-bit pixel, as `resizeAreaHalf` takes; 8-bit for
/// `HalfBin::SENSOR`.
template <HalfBin B, size_t K, typename SrcT, typename WordType, EdgeCombine C,
          EdgeRelation R, EdgeSpatial S>
class HalfMedianEdgeStream : private impl::HalfBinLimit<B> {
    static_assert(std::is_unsigned<SrcT>::value && sizeof(SrcT) <= 2,
                  "AreaHalfMedianEdgeStream: an unsigned 8- or 16-bit source, as resizeAreaHalf");
    static_assert(B == HalfBin::AREA || sizeof(SrcT) == 1,
                  "HalfBin::SENSOR: an 8-bit source (sensorBinHalf)");
    using Schedule = impl::MedianEdgeSchedule<K, SrcT, WordType, C, R, S>;

public:
    /// @brief Scratch elements (of `SrcT`) for an OUTPUT `width` (half the input's).
    static constexpr size_t scratchElements(size_t width, const MedianPattern<K>& pattern) {
        return Schedule::scratchElements(width, Schedule::inputRows(pattern));
    }

    /// @param scratch At least `scratchElements(dst.width, pattern)` elements, the
    /// caller's, untouched by anything else until the frame is done. Each row in it
    /// starts on a 4-byte boundary when the scratch does, which the DSP arms' aligned
    /// rows need.
    /// @param dst The binary frame the edge rows are written into: half the input's
    /// width and height.
    /// @param threshold The edge test's, as `edgeThreshold`'s.
    template <HalfBin B2 = B, std::enable_if_t<B2 == HalfBin::AREA, int> = 0>
    HalfMedianEdgeStream(SrcT* scratch, size_t scratchCount, const MedianPattern<K>& pattern,
                         BinMatView<WordType> dst, SrcT threshold)
        : impl::HalfBinLimit<B>(0),
          schedule_(scratch, scratchCount, Schedule::inputRows(pattern), pattern, dst,
                    threshold) {}

    /// @param scratch, scratchCount, pattern, dst, threshold As above.
    /// @param binLimit The binning's limit, as `sensorBinHalf`'s; by default the
    /// MT9V034's, `kMt9v034BinLimit`.
    template <HalfBin B2 = B, std::enable_if_t<B2 == HalfBin::SENSOR, int> = 0>
    HalfMedianEdgeStream(SrcT* scratch, size_t scratchCount, const MedianPattern<K>& pattern,
                         BinMatView<WordType> dst, SrcT threshold,
                         uint8_t binLimit = kMt9v034BinLimit)
        : impl::HalfBinLimit<B>(binLimit),
          schedule_(scratch, scratchCount, Schedule::inputRows(pattern), pattern, dst,
                    threshold) {}

    /// @brief Starts a new frame; `dst` is written again from row 0.
    void reset() { schedule_.reset(); }

    /// @brief Feeds the next `count` full-size rows, `2 * dst.width` pixels each and
    /// `srcStride` elements apart, and writes every edge row they complete.
    /// @pre `count` even.
    /// @note The rows are read in place and only for the duration of the call.
    void push(const SrcT* rows, size_t count, size_t srcStride) {
        const size_t w = schedule_.width();
        BINCV_ASSERT(count % 2 == 0, "half-size stream: rows arrive in pairs");
        BINCV_ASSERT(schedule_.rowsArrived() + count / 2 <= schedule_.height(),
                     "half-size stream: more rows than the frame has");
        for (size_t i = 0; i + 1 < count; i += 2) {
            const SrcT* a = rows + i * srcStride;
            const SrcT* b = rows + (i + 1) * srcStride;
            SrcT* halved = schedule_.inputSlot(schedule_.rowsArrived());
            if constexpr (B == HalfBin::SENSOR) {
                impl::sensorBinRow(reinterpret_cast<const uint8_t*>(a),
                                   reinterpret_cast<const uint8_t*>(b), w,
                                   reinterpret_cast<uint8_t*>(halved), this->binLimit_);
            } else {
                impl::areaHalfRow(a, b, w, halved);
            }
            // The ring still holds every row the next median reads: it reaches back one
            // row fewer than the ring has slots.
            schedule_.advance(1, [this](size_t row) { return schedule_.inputSlot(row); });
        }
    }

    /// @brief Edge rows of `dst` written so far, from row 0.
    size_t rowsDone() const { return schedule_.rowsDone(); }

private:
    Schedule schedule_;
};

/// @brief `resizeAreaHalf`, then `medianWide`, then `edgeThreshold`, two input rows at
/// a time. **API TIER 3.**
/// @tparam K, WordType, C, R, S As `MedianEdgeStream`.
/// @tparam SrcT An unsigned 8- or 16-bit pixel, as `resizeAreaHalf` takes.
/// @note `HalfMedianEdgeStream` with the box: its constructor takes the scratch, the
/// median's pattern, `dst` (half the input's width and height) and the edge threshold.
template <size_t K, typename SrcT = uint8_t, typename WordType = uint32_t,
          EdgeCombine C = EdgeCombine::Or, EdgeRelation R = EdgeRelation::Ge,
          EdgeSpatial S = EdgeSpatial::Wide>
using AreaHalfMedianEdgeStream =
    HalfMedianEdgeStream<HalfBin::AREA, K, SrcT, WordType, C, R, S>;

/// @brief `sensorBinHalf`, then `medianWide`, then `edgeThreshold`, two input rows at a
/// time: the half-size edge map of a camera paired with one that bins on its sensor.
/// **API TIER 3.**
/// @tparam K, WordType, C, R, S As `MedianEdgeStream`; the source is 8-bit.
/// @note `HalfMedianEdgeStream` with the sensor's rule: its constructor takes what
/// `AreaHalfMedianEdgeStream`'s does, then the binning limit (`kMt9v034BinLimit`, the
/// MT9V034's, by default).
template <size_t K, typename WordType = uint32_t, EdgeCombine C = EdgeCombine::Or,
          EdgeRelation R = EdgeRelation::Ge, EdgeSpatial S = EdgeSpatial::Wide>
using SensorBinMedianEdgeStream =
    HalfMedianEdgeStream<HalfBin::SENSOR, K, uint8_t, WordType, C, R, S>;

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
