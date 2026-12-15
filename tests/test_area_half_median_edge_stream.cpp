// The sensor stage at half size, fed full-size rows (ops/areaHalfMedianEdgeStream.hpp),
// against the three whole-frame calls it replaces and against a definition of all
// three written here pixel by pixel: for both halvings, the box mean
// (`AreaHalfMedianEdgeStream`) and the sensor's binning rule
// (`SensorBinMedianEdgeStream`).
//
// As in tests/test_median_edge_stream.cpp, the oracle shares nothing with the library
// but the arithmetic, because the stream and the whole-frame calls share their row
// bodies and comparing one with the other alone would pass a wrong body.
//
// WHAT IS SWEPT.
//  * output widths around every word and lane boundary, every residue modulo 8 where
//    the DSP arms' aligned rows serve, and the frame sizes a half-resolution frontend
//    runs at: 376x240 and 188x120 out.
//  * output heights 1 to 5, for the borders above and below.
//  * every even way of cutting the frame into pushes: two rows at a time, four, six,
//    ten, irregular, the whole frame at once; from the image in place and from a
//    staging buffer of another stride overwritten after every push.
//  * the box's arms one at a time, and the median and edge vector arms on and off
//    (the aligned DSP rows off too, in a DSP build); for the sensor rule, its arms one
//    at a time, at the MT9V034's limit and at 0 and 255.
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/edge.hpp"
#include "bincv/ops/medianWide.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"
#include "bincv/ops/sensorBinHalf.hpp"
#include "test_util.hpp"

namespace {

using namespace bincv;
using W = uint32_t;

template <typename T>
std::vector<T> randomImage(size_t w, size_t h, uint64_t seed, unsigned span) {
    std::vector<T> img(w * h);
    uint64_t s = seed;
    for (auto& v : img) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<T>((s >> 33) % span);
    }
    return img;
}

template <typename T>
std::vector<T> naiveBox(const std::vector<T>& in, size_t w, size_t h) {
    std::vector<T> out((w / 2) * (h / 2));
    for (size_t y = 0; y < h / 2; ++y)
        for (size_t x = 0; x < w / 2; ++x) {
            const unsigned s = 2u + in[2 * y * w + 2 * x] + in[2 * y * w + 2 * x + 1] +
                               in[(2 * y + 1) * w + 2 * x] + in[(2 * y + 1) * w + 2 * x + 1];
            out[y * (w / 2) + x] = static_cast<T>(s / 4);
        }
    return out;
}

/// The sensor's rule: rows first, the darker kept at a difference of `limit` or more.
std::vector<uint8_t> naiveSensorBin(const std::vector<uint8_t>& in, size_t w, size_t h,
                                    int limit) {
    const auto pair = [limit](int p, int q) {
        return (p > q ? p - q : q - p) >= limit ? (p < q ? p : q) : (p + q + 1) >> 1;
    };
    std::vector<uint8_t> out((w / 2) * (h / 2));
    for (size_t y = 0; y < h / 2; ++y)
        for (size_t x = 0; x < w / 2; ++x) {
            const uint8_t* r0 = in.data() + 2 * y * w + 2 * x;
            const uint8_t* r1 = r0 + w;
            out[y * (w / 2) + x] =
                static_cast<uint8_t>((pair(r0[0], r1[0]) + pair(r0[1], r1[1]) + 1) >> 1);
        }
    return out;
}

template <size_t K, typename T>
std::vector<T> naiveMedian(const std::vector<T>& in, size_t w, size_t h,
                           const MedianPattern<K>& pat) {
    std::vector<T> out(w * h);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            std::vector<T> v;
            for (size_t k = 0; k < K; ++k) {
                const long long sy = static_cast<long long>(y) + pat.offset[k].dy;
                const long long sx = static_cast<long long>(x) + pat.offset[k].dx;
                const bool inside = sy >= 0 && sx >= 0 && sy < static_cast<long long>(h) &&
                                    sx < static_cast<long long>(w);
                v.push_back(inside ? in[static_cast<size_t>(sy) * w + static_cast<size_t>(sx)]
                                   : T{0});
            }
            std::sort(v.begin(), v.end());
            out[y * w + x] = v[K / 2];
        }
    }
    return out;
}

long long reflect101(long long i, long long n) {
    if (n <= 1) return 0;
    while (i < 0 || i > n - 1) {
        if (i < 0) i = -i;
        if (i > n - 1) i = 2 * (n - 1) - i;
    }
    return i;
}

/// The reference's edge predicate: OR, >=, the central difference.
template <typename T>
std::vector<uint8_t> naiveEdge(const std::vector<T>& in, size_t w, size_t h, long long t) {
    const long long n = static_cast<long long>(w), m = static_cast<long long>(h);
    const auto at = [&](long long y, long long x) {
        return static_cast<long long>(in[static_cast<size_t>(reflect101(y, m) * n +
                                                             reflect101(x, n))]);
    };
    std::vector<uint8_t> out(w * h);
    for (long long y = 0; y < m; ++y)
        for (long long x = 0; x < n; ++x)
            out[static_cast<size_t>(y * n + x)] =
                std::llabs(at(y, x + 1) - at(y, x - 1)) >= t ||
                std::llabs(at(y + 1, x) - at(y - 1, x)) >= t;
    return out;
}

size_t bitsWrong(const std::vector<W>& bits, size_t stride, size_t w, size_t h,
                 const std::vector<uint8_t>& want) {
    size_t bad = 0;
    for (size_t y = 0; y < h; ++y)
        for (size_t x = 0; x < stride * 32; ++x) {
            const bool got = (bits[y * stride + x / 32] >> (x % 32)) & 1u;
            const bool exp = x < w ? want[y * w + x] != 0 : false;
            if (got != exp) ++bad;
        }
    return bad;
}

void setSensorArms(bool on, bool aligned) {
#if defined(BINCV_EDGE_AVX2) || defined(BINCV_EDGE_NEON) || defined(BINCV_EDGE_DSP)
    impl::edgeSimdEnabled() = on;
#endif
#if defined(BINCV_MEDIAN_AVX2) || defined(BINCV_MEDIAN_NEON) || defined(BINCV_MEDIAN_DSP)
    impl::medianSimdEnabled() = on;
#endif
#if defined(BINCV_EDGE_DSP)
    // On, the edge's partial-chunk rows are taken at every width, not only from the
    // default minimum, so the small widths here reach them.
    impl::edgeAlignedRowEnabled() = aligned;
    impl::edgeAlignedTailMinWidth() = aligned ? 0 : impl::kEdgeAlignedTailMinWidth;
#endif
#if defined(BINCV_MEDIAN_DSP)
    impl::medianAlignedRowEnabled() = aligned;
#endif
    (void)on;
    (void)aligned;
}

/// 0 scalar, 1 SWAR, 2 and 3 the DSP arm's two forms (chained, tree), 4 the host's
/// vector arm; false when the build has no such arm.
bool setBoxArm(int arm) {
#if defined(BINCV_AREA_AVX2) || defined(BINCV_AREA_NEON)
    impl::areaHalfSimdEnabled() = arm == 4;
#else
    if (arm == 4) return false;
#endif
#if defined(BINCV_AREA_DSP)
    impl::areaHalfDspEnabled() = arm == 2 || arm == 3;
    impl::areaHalfDspForm() =
        arm == 3 ? impl::AreaHalfDspForm::Tree : impl::AreaHalfDspForm::Chain;
#else
    if (arm == 2 || arm == 3) return false;
#endif
#if defined(BINCV_AREA_SWAR)
    impl::areaHalfSwarEnabled() = arm == 1;
#else
    if (arm == 1) return false;
#endif
    return true;
}

/// The sensor rule's arms: 0 scalar, 1 the host's vector arm, 2 the DSP arm.
bool setBinArm(int arm) {
#if defined(BINCV_SENSORBIN_AVX2) || defined(BINCV_SENSORBIN_NEON)
    impl::sensorBinSimdEnabled() = arm == 1;
#else
    if (arm == 1) return false;
#endif
#if defined(BINCV_SENSORBIN_DSP)
    impl::sensorBinDspEnabled() = arm == 2;
#else
    if (arm == 2) return false;
#endif
    return true;
}

void restoreArms() {
    setSensorArms(true, true);
#if defined(BINCV_EDGE_DSP)
    impl::edgeAlignedTailMinWidth() = impl::kEdgeAlignedTailMinWidth;
#endif
#if defined(BINCV_SENSORBIN_AVX2) || defined(BINCV_SENSORBIN_NEON)
    impl::sensorBinSimdEnabled() = true;
#endif
#if defined(BINCV_SENSORBIN_DSP)
    impl::sensorBinDspEnabled() = true;
#endif
#if defined(BINCV_AREA_AVX2) || defined(BINCV_AREA_NEON)
    impl::areaHalfSimdEnabled() = true;
#endif
#if defined(BINCV_AREA_DSP)
    impl::areaHalfDspEnabled() = true;
    impl::areaHalfDspForm() = impl::AreaHalfDspForm::Tree;
#endif
#if defined(BINCV_AREA_SWAR)
    impl::areaHalfSwarEnabled() = BINCV_AREA_SWAR_DEFAULT != 0;
#endif
}

/// Pushes of full-size rows, every one even: the irregular mode is 2, 8, 4, 14, 6, 2, 10.
std::vector<size_t> chunks(size_t rows, size_t mode) {
    std::vector<size_t> c;
    static const size_t kIrregular[] = {2, 8, 4, 14, 6, 2, 10};
    size_t done = 0, i = 0;
    while (done < rows) {
        size_t n = mode == 0 ? rows : mode == 99 ? kIrregular[i++ % 7] : mode;
        if (n > rows - done) n = rows - done;
        c.push_back(n);
        done += n;
    }
    return c;
}

/// One full-size image (`2 * ow` x `2 * oh`): the whole-frame calls and the stream in
/// every chunking, with every combination of arms, each held to the oracle.
size_t sweepOne(size_t ow, size_t oh, uint8_t threshold, uint64_t seed, unsigned span) {
    const size_t w = 2 * ow, h = 2 * oh;
    const std::vector<uint8_t> img = randomImage<uint8_t>(w, h, seed, span);
    const std::vector<uint8_t> want =
        naiveEdge(naiveMedian<3>(naiveBox(img, w, h), ow, oh, kMedianReferenceL), ow, oh,
                  threshold);
    const size_t stride = (ow + 31) / 32;
    size_t wrong = 0;
    for (int box = 0; box < 5; ++box) {
        if (!setBoxArm(box)) continue;
        for (int sensor = 2; sensor >= 0; --sensor) {
            setSensorArms(sensor != 0, sensor == 2);
            // The three whole-frame calls.
            std::vector<uint8_t> half(ow * oh), med(ow * oh);
            resizeAreaHalf(img.data(), w, h, w, half.data(), ow);
            medianWide<3, uint8_t>(half.data(), ow, oh, ow, med.data(), ow, kMedianReferenceL);
            std::vector<W> bits(stride * oh, ~W{0});
            edgeThreshold(med.data(), ow, oh, ow, BinMatView<W>(bits.data(), ow, oh, stride),
                          threshold);
            wrong += bitsWrong(bits, stride, ow, oh, want);

            size_t which = 0;
            for (size_t mode : {size_t{2}, size_t{4}, size_t{6}, size_t{10}, size_t{0},
                                size_t{99}}) {
                using Stream = AreaHalfMedianEdgeStream<3, uint8_t>;
                std::vector<uint8_t> scratch(Stream::scratchElements(ow, kMedianReferenceL));
                std::vector<W> sb(stride * oh, ~W{0});
                Stream st(scratch.data(), scratch.size(), kMedianReferenceL,
                          BinMatView<W>(sb.data(), ow, oh, stride), threshold);
                st.reset();
                const bool staged = (which++ % 2) == 1;
                const size_t sstride = w + 3;
                std::vector<uint8_t> staging(sstride * h);
                size_t row = 0, lastDone = 0;
                for (size_t n : chunks(h, mode)) {
                    if (staged) {
                        for (size_t r = 0; r < n; ++r)
                            std::copy(img.begin() + static_cast<std::ptrdiff_t>((row + r) * w),
                                      img.begin() + static_cast<std::ptrdiff_t>((row + r + 1) * w),
                                      staging.begin() + static_cast<std::ptrdiff_t>(r * sstride));
                        st.push(staging.data(), n, sstride);
                        std::fill(staging.begin(), staging.end(), uint8_t{0x5A});
                    } else {
                        st.push(img.data() + row * w, n, w);
                    }
                    row += n;
                    if (st.rowsDone() < lastDone) ++wrong;
                    lastDone = st.rowsDone();
                }
                if (st.rowsDone() != oh) ++wrong;
                wrong += bitsWrong(sb, stride, ow, oh, want);
            }
        }
    }
    restoreArms();
    return wrong;
}

/// The sensor rule's stream on one full-size image, every chunking and every arm of
/// the binning and of the stage, held to the oracle; and the whole-frame chain beside.
size_t sweepSensor(size_t ow, size_t oh, uint8_t threshold, uint8_t limit, uint64_t seed,
                   unsigned span) {
    const size_t w = 2 * ow, h = 2 * oh;
    const std::vector<uint8_t> img = randomImage<uint8_t>(w, h, seed, span);
    const std::vector<uint8_t> want =
        naiveEdge(naiveMedian<3>(naiveSensorBin(img, w, h, limit), ow, oh, kMedianReferenceL),
                  ow, oh, threshold);
    const size_t stride = (ow + 31) / 32;
    size_t wrong = 0;
    for (int bin = 0; bin < 3; ++bin) {
        if (!setBinArm(bin)) continue;
        for (int sensor = 2; sensor >= 0; --sensor) {
            setSensorArms(sensor != 0, sensor == 2);
            std::vector<uint8_t> half(ow * oh), med(ow * oh);
            sensorBinHalf(img.data(), w, h, w, half.data(), ow, limit);
            medianWide<3, uint8_t>(half.data(), ow, oh, ow, med.data(), ow, kMedianReferenceL);
            std::vector<W> bits(stride * oh, ~W{0});
            edgeThreshold(med.data(), ow, oh, ow, BinMatView<W>(bits.data(), ow, oh, stride),
                          threshold);
            wrong += bitsWrong(bits, stride, ow, oh, want);
            for (size_t mode : {size_t{2}, size_t{4}, size_t{16}, size_t{0}, size_t{99}}) {
                using Stream = SensorBinMedianEdgeStream<3>;
                std::vector<uint8_t> scratch(Stream::scratchElements(ow, kMedianReferenceL));
                std::vector<W> sb(stride * oh, ~W{0});
                Stream st(scratch.data(), scratch.size(), kMedianReferenceL,
                          BinMatView<W>(sb.data(), ow, oh, stride), threshold, limit);
                st.reset();
                size_t row = 0, lastDone = 0;
                for (size_t n : chunks(h, mode)) {
                    st.push(img.data() + row * w, n, w);
                    row += n;
                    if (st.rowsDone() < lastDone) ++wrong;
                    lastDone = st.rowsDone();
                }
                if (st.rowsDone() != oh) ++wrong;
                wrong += bitsWrong(sb, stride, ow, oh, want);
            }
        }
    }
    restoreArms();
    return wrong;
}

} // namespace

BINCV_TEST(AreaHalfMedianEdgeStream, EveryWidthAndHeight) {
    // 34 to 42 and 124 to 131 put every residue mod 8 where the edge's aligned rows serve.
    static const size_t kWidths[] = {1,   2,   3,   4,   5,   15,  16,  17,  31,  32,
                                     33,  34,  35,  36,  37,  38,  39,  40,  41,  42,
                                     47,  63,  64,  65,  66,  94,  97,  124, 125, 126,
                                     127, 128, 129, 130, 131};
    size_t cases = 0;
    for (size_t ow : kWidths) {
        for (size_t oh = 1; oh <= 5; ++oh) {
            for (uint8_t t : {uint8_t{17}, uint8_t{0}, uint8_t{255}}) {
                const size_t bad = sweepOne(ow, oh, t, 0xA5EEDULL + ow * 31 + oh, 256);
                BINCV_CHECK(bad == 0);
                if (bad) std::printf("  %zux%zu out, t=%u: %zu bits wrong\n", ow, oh, t, bad);
                ++cases;
            }
        }
    }
    std::printf(" %zu sizes x thresholds, every path agrees with the oracle\n", cases);
}

BINCV_TEST(AreaHalfMedianEdgeStream, HalfAndQuarterFrames) {
    // 752x480 in, 376x240 out, and 376x240 in, 188x120 out; low contrast, so the
    // threshold is met and missed everywhere.
    BINCV_CHECK(sweepOne(376, 240, uint8_t{17}, 0xFACEULL, 48) == 0);
    BINCV_CHECK(sweepOne(188, 120, uint8_t{17}, 0xBEEFULL, 48) == 0);
}

BINCV_TEST(AreaHalfMedianEdgeStream, ScratchIsTheNeighbourhood) {
    // Two boxed rows for the L and three median rows, at the output's width rounded
    // up to whole words: 5 x 376 at 752 in. The plus reaches a row further each way.
    BINCV_CHECK((AreaHalfMedianEdgeStream<3, uint8_t>::scratchElements(376, kMedianReferenceL)) ==
                1880);
    BINCV_CHECK((AreaHalfMedianEdgeStream<3, uint8_t>::scratchElements(94, kMedianReferenceL)) ==
                5 * 96);
    BINCV_CHECK((AreaHalfMedianEdgeStream<5, uint8_t>::scratchElements(376,
                                                                       kMedianReferencePlus)) ==
                6 * 376);
}

BINCV_TEST(AreaHalfMedianEdgeStream, PatternsThatReachBelow) {
    // The plus reads the boxed row below, so its medians complete a pair later; held
    // to the whole-frame calls (themselves held to the oracle above and in
    // test_median_edge_stream) over every chunking.
    for (size_t ow : {size_t{1}, size_t{34}, size_t{37}}) {
        for (size_t oh : {size_t{1}, size_t{2}, size_t{5}}) {
            const size_t w = 2 * ow, h = 2 * oh, stride = (ow + 31) / 32;
            const auto img = randomImage<uint8_t>(w, h, 5 + ow + oh, 256);
            std::vector<uint8_t> half(ow * oh), med(ow * oh);
            resizeAreaHalf(img.data(), w, h, w, half.data(), ow);
            medianWide<5, uint8_t>(half.data(), ow, oh, ow, med.data(), ow, kMedianReferencePlus);
            std::vector<W> want(stride * oh);
            edgeThreshold(med.data(), ow, oh, ow, BinMatView<W>(want.data(), ow, oh, stride),
                          uint8_t{17});
            for (size_t mode : {size_t{2}, size_t{0}, size_t{99}}) {
                using Stream = AreaHalfMedianEdgeStream<5, uint8_t>;
                std::vector<uint8_t> scratch(Stream::scratchElements(ow, kMedianReferencePlus));
                std::vector<W> got(stride * oh, ~W{0});
                Stream st(scratch.data(), scratch.size(), kMedianReferencePlus,
                          BinMatView<W>(got.data(), ow, oh, stride), uint8_t{17});
                st.reset();
                size_t row = 0;
                for (size_t n : chunks(h, mode)) {
                    st.push(img.data() + row * w, n, w);
                    row += n;
                }
                BINCV_CHECK(st.rowsDone() == oh);
                BINCV_CHECK(got == want);
            }
        }
    }
}

BINCV_TEST(SensorBinMedianEdgeStream, EveryWidthAndHeight) {
    static const size_t kWidths[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 97};
    size_t cases = 0;
    for (size_t ow : kWidths) {
        for (size_t oh = 1; oh <= 5; ++oh) {
            for (uint8_t limit : {kMt9v034BinLimit, uint8_t{0}, uint8_t{255}}) {
                const size_t bad = sweepSensor(ow, oh, uint8_t{17}, limit,
                                               0x5E5ULL + ow * 37 + oh * 3 + limit, 256);
                BINCV_CHECK(bad == 0);
                if (bad) std::printf("  %zux%zu out, limit %u: %zu bits wrong\n", ow, oh,
                                     unsigned{limit}, bad);
                ++cases;
            }
        }
    }
    std::printf(" %zu sizes x limits, every path agrees with the oracle\n", cases);
}

BINCV_TEST(SensorBinMedianEdgeStream, AStereoRigsHalfFrame) {
    // 752x480 in, 376x240 out at the MT9V034's limit and SEAL's threshold; a span of
    // 120 puts column pairs on both sides of the limit everywhere.
    BINCV_CHECK(sweepSensor(376, 240, uint8_t{17}, kMt9v034BinLimit, 0xD1CEULL, 120) == 0);
    // The scratch is the box's: the same neighbourhood at the same width.
    BINCV_CHECK((SensorBinMedianEdgeStream<3>::scratchElements(376, kMedianReferenceL)) ==
                (AreaHalfMedianEdgeStream<3, uint8_t>::scratchElements(376, kMedianReferenceL)));
}

// Only the sensor rule's stream takes a binning limit; the box's has none to take.
static_assert(std::is_constructible<SensorBinMedianEdgeStream<3>, uint8_t*, size_t,
                                    const MedianPattern<3>&, BinMatView<W>, uint8_t,
                                    uint8_t>::value,
              "the sensor rule's stream takes a limit");
static_assert(std::is_constructible<SensorBinMedianEdgeStream<3>, uint8_t*, size_t,
                                    const MedianPattern<3>&, BinMatView<W>, uint8_t>::value,
              "and defaults it");
static_assert(!std::is_constructible<AreaHalfMedianEdgeStream<3, uint8_t>, uint8_t*, size_t,
                                     const MedianPattern<3>&, BinMatView<W>, uint8_t,
                                     uint8_t>::value,
              "the box's stream takes no limit");

BINCV_TEST_MAIN("test_area_half_median_edge_stream")
