// sensorBinHalf (ops/sensorBinHalf.hpp): every arm against a per-pixel definition
// written here, which is the 8-bit model of the MT9V034's rule that binVIO's dataset
// tool applies to its videos (rows first, the darker kept at a difference of 50 or
// more, each mean rounded half up). It is the model that is held exact here; the header
// says how far the model is from the sensor's own 10-bit arithmetic.
//
// WHAT IS SWEPT, AND WHY.
//  * output widths 1 to 41 and a few far past them: the DSP arm steps four outputs,
//    NEON sixteen and AVX2 thirty-two, and each leaves its tail to the scalar body.
//  * every arm the build has, switched on alone: scalar, the host's vector arm (AVX2 or
//    NEON), and the DSP arm (DSP builds only, on the host through impl/dsp.hpp's model).
//  * every pair of byte values once, for both columns of a block: the limit's edge
//    (|p - q| of 49, 50 and 51), equal pixels, 0 and 255.
//  * limits 0, 1, 50 (the MT9V034's), 128 and 255.
//  * rows at odd addresses and strides wider than the row, so no arm leans on alignment.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bincv/ops/sensorBinHalf.hpp"
#include "test_util.hpp"

namespace {

using namespace bincv;

std::vector<uint8_t> randomImage(size_t n, uint64_t seed, uint32_t span) {
    std::vector<uint8_t> v(n);
    uint64_t s = seed;
    for (auto& x : v) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        x = static_cast<uint8_t>((s >> 33) % span);
    }
    return v;
}

/// The definition, written as binVIO's tools/binarize_sequence.cpp writes it.
uint8_t oracle(int a, int b, int c, int d, int limit) {
    const auto row = [limit](int p, int q) {
        return std::abs(p - q) >= limit ? (p < q ? p : q) : (p + q + 1) >> 1;
    };
    return static_cast<uint8_t>((row(a, c) + row(b, d) + 1) >> 1);
}

std::vector<uint8_t> naive(const std::vector<uint8_t>& in, size_t w, size_t h, size_t stride,
                           int limit) {
    std::vector<uint8_t> out((w / 2) * (h / 2));
    for (size_t y = 0; y < h / 2; ++y)
        for (size_t x = 0; x < w / 2; ++x) {
            const uint8_t* r0 = in.data() + 2 * y * stride + 2 * x;
            const uint8_t* r1 = r0 + stride;
            out[y * (w / 2) + x] = oracle(r0[0], r0[1], r1[0], r1[1], limit);
        }
    return out;
}

/// 0 scalar, 1 the host's vector arm, 2 the DSP arm; false when the build has none.
bool setArm(int arm) {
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
#if defined(BINCV_SENSORBIN_AVX2) || defined(BINCV_SENSORBIN_NEON)
    impl::sensorBinSimdEnabled() = true;
#endif
#if defined(BINCV_SENSORBIN_DSP)
    impl::sensorBinDspEnabled() = true;
#endif
}

const uint8_t kLimits[] = {0, 1, kMt9v034BinLimit, 128, 255};

}  // namespace

BINCV_TEST(SensorBinHalf, EveryWidthEveryArm) {
    size_t cases = 0, arms = 0;
    for (int arm = 0; arm < 3; ++arm) {
        if (!setArm(arm)) continue;
        ++arms;
        std::vector<size_t> widths;
        for (size_t ow = 1; ow <= 41; ++ow) widths.push_back(ow);
        for (size_t ow : {size_t{64}, size_t{97}, size_t{376}}) widths.push_back(ow);
        for (size_t ow : widths) {
            for (uint8_t limit : kLimits) {
                const size_t w = 2 * ow, h = 6, stride = w + 3;
                // One byte in: the source starts at an odd address.
                std::vector<uint8_t> buf = randomImage(1 + stride * h, ow * 131 + limit, 256);
                const std::vector<uint8_t> src(buf.begin() + 1, buf.end());
                const std::vector<uint8_t> want = naive(src, w, h, stride, limit);
                std::vector<uint8_t> got(1 + (ow + 5) * (h / 2), 0xA5);
                sensorBinHalf(src.data(), w, h, stride, got.data() + 1, ow + 5, limit);
                size_t bad = 0;
                for (size_t y = 0; y < h / 2; ++y)
                    for (size_t x = 0; x < ow; ++x)
                        bad += got[1 + y * (ow + 5) + x] != want[y * ow + x];
                // Past each row's end the destination is untouched.
                for (size_t y = 0; y < h / 2; ++y)
                    for (size_t x = ow; x < ow + 5 && 1 + y * (ow + 5) + x < got.size(); ++x)
                        bad += got[1 + y * (ow + 5) + x] != 0xA5;
                BINCV_CHECK(bad == 0);
                if (bad) std::printf("  arm %d, %zu wide, limit %u: %zu wrong\n", arm, ow,
                                     unsigned{limit}, bad);
                ++cases;
            }
        }
    }
    restoreArms();
    std::printf(" %zu arms, %zu widths x limits\n", arms, cases);
}

BINCV_TEST(SensorBinHalf, EveryPairOfValues) {
    // Block i's first column holds the pair (p, q) = (i >> 8, i & 255), its second
    // column another pair, scattered, so every (p, q) is met in each column. 256 x 256
    // pairs, 64 blocks to a row.
    for (int arm = 0; arm < 3; ++arm) {
        if (!setArm(arm)) continue;
        for (uint8_t limit : kLimits) {
            size_t bad = 0;
            const size_t w = 128, h = 2048;  // 64 x 1024 blocks, one (p, q) each
            std::vector<uint8_t> src(w * h);
            for (size_t i = 0; i < 65536; ++i) {
                const size_t by = i / 64, bx = i % 64;
                const uint8_t p = static_cast<uint8_t>(i >> 8), q = static_cast<uint8_t>(i);
                const size_t j = (i * 40503u + 7u) & 0xFFFFu;
                uint8_t* r0 = src.data() + 2 * by * w + 2 * bx;
                r0[0] = p;
                r0[w] = q;
                r0[1] = static_cast<uint8_t>(j >> 8);
                r0[w + 1] = static_cast<uint8_t>(j);
            }
            const std::vector<uint8_t> want = naive(src, w, h, w, limit);
            std::vector<uint8_t> got(want.size());
            sensorBinHalf(src.data(), w, h, w, got.data(), w / 2, limit);
            for (size_t k = 0; k < want.size(); ++k) bad += got[k] != want[k];
            BINCV_CHECK(bad == 0);
            if (bad) std::printf("  arm %d, limit %u: %zu wrong\n", arm, unsigned{limit}, bad);
        }
    }
    restoreArms();
}

BINCV_TEST(SensorBinHalf, TheRuleByHand) {
    // A pair that differs by 49 is averaged, by 50 the darker is kept; the column means
    // then round half up.
    const uint8_t src[2 * 4] = {100, 10, 0, 255, 149, 60, 0, 254};
    uint8_t out[2] = {0, 0};
    sensorBinHalf(src, 4, 2, 4, out, 2);
    // (100, 149): 49 apart -> 125; (10, 60): 50 apart -> 10; (125 + 10 + 1) >> 1 = 68.
    BINCV_CHECK(out[0] == 68);
    // (0, 0) -> 0; (255, 254) -> 255; (0 + 255 + 1) >> 1 = 128.
    BINCV_CHECK(out[1] == 128);
    // A limit of 0 keeps the darker everywhere: (100, 10) -> 55.
    sensorBinHalf(src, 4, 2, 4, out, 2, 0);
    BINCV_CHECK(out[0] == 55);
}

BINCV_TEST_MAIN("test_sensor_bin_half")
