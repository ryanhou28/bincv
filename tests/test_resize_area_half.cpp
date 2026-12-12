// resizeAreaHalf (ops/resizeAreaHalf.hpp): every arm against a per-pixel definition
// written here, and, where OpenCV is present, against cv::resize INTER_AREA -- the
// Tier 1 claim.
//
// WHAT IS SWEPT, AND WHY.
//  * output widths 1 to 41 and a few far past them: the SWAR and DSP arms step four
//    outputs, NEON sixteen and AVX2 thirty-two, and each leaves its tail to the scalar
//    body.
//  * every arm the build has, switched on alone: scalar, SWAR, the host's vector arm
//    (AVX2 or NEON), and the DSP arm in each of its three forms (DSP builds only, on the
//    host through impl/dsp.hpp's model).
//  * the byte values that carry: all-255 blocks (a sum of 1022, ten bits) and sums at
//    every residue modulo 4, so the rounding is checked where it can go wrong.
//  * rows at odd addresses and strides wider than the row, so no arm leans on alignment.
//  * 16-bit sources, where only the scalar body runs.
//  * at a factor of 4, the general area path's rounding, which is NOT `(sum + 8) >> 4`:
//    pinned so the reason this operation stops at a factor of two stays checked.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bincv/ops/resizeAreaHalf.hpp"
#include "test_util.hpp"

#ifdef BINCV_WITH_OPENCV
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace {

using namespace bincv;

template <typename T>
std::vector<T> randomImage(size_t n, uint64_t seed, uint32_t span) {
    std::vector<T> v(n);
    uint64_t s = seed;
    for (auto& x : v) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        x = static_cast<T>((s >> 33) % span);
    }
    return v;
}

/// The rule, pixel by pixel, sharing nothing with the library but the arithmetic.
template <typename T>
std::vector<T> naiveAreaHalf(const std::vector<T>& in, size_t w, size_t h, size_t stride) {
    std::vector<T> out((w / 2) * (h / 2));
    for (size_t y = 0; y < h / 2; ++y) {
        for (size_t x = 0; x < w / 2; ++x) {
            uint64_t s = 0;
            for (size_t dy = 0; dy < 2; ++dy)
                for (size_t dx = 0; dx < 2; ++dx) s += in[(2 * y + dy) * stride + 2 * x + dx];
            out[y * (w / 2) + x] = static_cast<T>((s + 2) / 4);
        }
    }
    return out;
}

enum Arm { kScalar, kSwar, kDsp, kDspTree, kDspMixed, kVector };
constexpr Arm kArms[] = {kScalar, kSwar, kDsp, kDspTree, kDspMixed, kVector};

bool setArm(Arm a) {
#if defined(BINCV_AREA_AVX2) || defined(BINCV_AREA_NEON)
    impl::areaHalfSimdEnabled() = a == kVector;
#else
    if (a == kVector) return false;
#endif
    const bool dspArm = a == kDsp || a == kDspTree || a == kDspMixed;
#if defined(BINCV_AREA_DSP)
    impl::areaHalfDspEnabled() = dspArm;
    impl::areaHalfDspForm() = a == kDspTree    ? impl::AreaHalfDspForm::Tree
                              : a == kDspMixed ? impl::AreaHalfDspForm::Mixed
                                               : impl::AreaHalfDspForm::Chain;
#else
    if (dspArm) return false;
#endif
    impl::areaHalfSwarEnabled() = a == kSwar;
    return true;
}

void restoreArms() {
#if defined(BINCV_AREA_AVX2) || defined(BINCV_AREA_NEON)
    impl::areaHalfSimdEnabled() = true;
#endif
#if defined(BINCV_AREA_DSP)
    impl::areaHalfDspEnabled() = true;
    impl::areaHalfDspForm() = impl::AreaHalfDspForm::Chain;
#endif
    impl::areaHalfSwarEnabled() = BINCV_AREA_SWAR_DEFAULT != 0;
}

/// One image through every arm, at a byte offset and a stride, against the oracle.
template <typename T>
size_t sweepOne(size_t w, size_t h, size_t pad, size_t offset, const std::vector<T>& pixels) {
    const size_t stride = w + pad;
    std::vector<T> buf(offset + stride * h + 4);
    for (size_t i = 0; i < stride * h; ++i) buf[offset + i] = pixels[i % pixels.size()];
    const std::vector<T> img(buf.begin() + static_cast<std::ptrdiff_t>(offset),
                             buf.begin() + static_cast<std::ptrdiff_t>(offset + stride * h));
    const std::vector<T> want = naiveAreaHalf(img, w, h, stride);
    size_t wrong = 0;
    for (Arm a : kArms) {
        if (!setArm(a)) continue;
        const size_t ow = w / 2, oh = h / 2, ostride = ow + 3;
        std::vector<T> out(ostride * oh + 1, static_cast<T>(0x5A));
        resizeAreaHalf(buf.data() + offset, w, h, stride, out.data() + 1, ostride);
        for (size_t y = 0; y < oh; ++y) {
            for (size_t x = 0; x < ostride; ++x) {
                const T got = out[1 + y * ostride + x];
                if (x < ow) {
                    wrong += got != want[y * ow + x];
                } else {
                    wrong += got != static_cast<T>(0x5A);  // nothing past the row
                }
            }
        }
        wrong += out[0] != static_cast<T>(0x5A);
    }
    restoreArms();
    return wrong;
}

} // namespace

BINCV_TEST(ResizeAreaHalf, EveryWidthEveryArm) {
    size_t cases = 0;
    std::vector<size_t> widths;
    for (size_t ow = 1; ow <= 41; ++ow) widths.push_back(2 * ow);
    for (size_t ow : {size_t{94}, size_t{188}, size_t{376}}) widths.push_back(2 * ow);
    for (size_t w : widths) {
        for (size_t h : {size_t{2}, size_t{4}, size_t{6}}) {
            for (size_t pad : {size_t{0}, size_t{5}}) {
                for (size_t off : {size_t{0}, size_t{1}, size_t{3}}) {
                    const auto img = randomImage<uint8_t>((w + pad) * h, 7 * w + h + off, 256);
                    const size_t bad = sweepOne<uint8_t>(w, h, pad, off, img);
                    BINCV_CHECK(bad == 0);
                    if (bad) std::printf("  %zux%zu pad %zu off %zu: %zu wrong\n", w, h, pad, off, bad);
                    ++cases;
                }
            }
        }
    }
    std::printf(" %zu shapes, every arm against the per-pixel rule\n", cases);
}

BINCV_TEST(ResizeAreaHalf, EveryRoundingAndTheTopOfTheRange) {
    // All 255: a block sum of 1020 plus the rounding constant, past what eight bits
    // or a byte lane holds. Then blocks whose sums cover every residue modulo 4, from
    // 0 to 1020, so half-up rounding is checked at every sum it can see.
    const size_t w = 2 * 256, h = 2;
    std::vector<uint8_t> full(w * h, 255);
    BINCV_CHECK(sweepOne<uint8_t>(w, h, 0, 0, full) == 0);
    std::vector<uint8_t> ramp(w * h);
    for (size_t x = 0; x < w / 2; ++x) {
        // Block x sums to 4x - (x % 4)... spread over its four pixels.
        const unsigned sum = static_cast<unsigned>(x) * 4u - static_cast<unsigned>(x % 4);
        const unsigned q = sum / 4, r = sum % 4;
        ramp[2 * x] = static_cast<uint8_t>(q + (r > 0));
        ramp[2 * x + 1] = static_cast<uint8_t>(q + (r > 1));
        ramp[w + 2 * x] = static_cast<uint8_t>(q + (r > 2));
        ramp[w + 2 * x + 1] = static_cast<uint8_t>(q);
    }
    BINCV_CHECK(sweepOne<uint8_t>(w, h, 0, 0, ramp) == 0);
}

BINCV_TEST(ResizeAreaHalf, SixteenBitSource) {
    for (size_t w : {size_t{2}, size_t{10}, size_t{64}, size_t{94}}) {
        const auto img = randomImage<uint16_t>(w * 4, 31 + w, 65536);
        BINCV_CHECK(sweepOne<uint16_t>(w, 4, 0, 0, img) == 0);
        std::vector<uint16_t> top(w * 4, 65535);
        BINCV_CHECK(sweepOne<uint16_t>(w, 4, 0, 0, top) == 0);
    }
}

#ifdef BINCV_WITH_OPENCV
namespace {

template <typename T>
size_t againstOpenCv(size_t w, size_t h, int type, uint64_t seed, uint32_t span) {
    const auto px = randomImage<T>(w * h, seed, span);
    cv::Mat src(static_cast<int>(h), static_cast<int>(w), type);
    for (size_t y = 0; y < h; ++y)
        for (size_t x = 0; x < w; ++x) src.at<T>(static_cast<int>(y), static_cast<int>(x)) = px[y * w + x];
    cv::Mat ref;
    cv::resize(src, ref, cv::Size(static_cast<int>(w / 2), static_cast<int>(h / 2)), 0, 0,
               cv::INTER_AREA);
    size_t wrong = 0;
    for (Arm a : kArms) {
        if (!setArm(a)) continue;
        std::vector<T> out((w / 2) * (h / 2));
        resizeAreaHalf(px.data(), w, h, w, out.data(), w / 2);
        for (size_t y = 0; y < h / 2; ++y)
            for (size_t x = 0; x < w / 2; ++x)
                wrong += out[y * (w / 2) + x] != ref.at<T>(static_cast<int>(y), static_cast<int>(x));
    }
    restoreArms();
    return wrong;
}

} // namespace

BINCV_TEST(ResizeAreaHalf, BitExactAgainstCvResizeInterArea) {
    size_t cases = 0;
    for (size_t w : {size_t{2}, size_t{6}, size_t{34}, size_t{94}, size_t{188}, size_t{376},
                     size_t{752}}) {
        for (size_t h : {size_t{2}, size_t{8}, size_t{480}}) {
            BINCV_CHECK((againstOpenCv<uint8_t>(w, h, CV_8UC1, w * 13 + h, 256)) == 0);
            BINCV_CHECK((againstOpenCv<uint16_t>(w, h, CV_16UC1, w * 17 + h, 65536)) == 0);
            cases += 2;
        }
    }
    std::printf(" %zu shapes and types equal to cv::resize INTER_AREA at half size\n", cases);
}

BINCV_TEST(ResizeAreaHalf, AFactorOfFourRoundsHalfToEven) {
    // Why the operation stops at two: at a factor of 4 OpenCV's area path takes the
    // general loop, and a block whose sum is 8 modulo 16 rounds to even, where
    // `(sum + 8) >> 4` rounds up. Blocks summing to 8 and 24: 0 and 2, not 1 and 2.
    cv::Mat src = cv::Mat::zeros(4, 8, CV_8UC1);
    src.at<uint8_t>(0, 0) = 8;
    src.at<uint8_t>(0, 4) = 24;
    cv::Mat ref;
    cv::resize(src, ref, cv::Size(2, 1), 0, 0, cv::INTER_AREA);
    BINCV_CHECK(ref.at<uint8_t>(0, 0) == 0);   // (8 + 8) >> 4 would be 1
    BINCV_CHECK(ref.at<uint8_t>(0, 1) == 2);
}
#endif

BINCV_TEST_MAIN("test_resize_area_half")
