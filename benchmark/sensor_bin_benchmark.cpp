// sensorBinHalf and the sensor-binned half-size sensor stage (ops/sensorBinHalf.hpp,
// ops/areaHalfMedianEdgeStream.hpp's SensorBinMedianEdgeStream) on the host, 752x480 in.
//
// THE RULE, WRITTEN BEFORE MEASURING.
//
// 1. Which arm is the default here. The host's vector arm (AVX2 on x86-64, NEON on
//    aarch64) is the default if it is faster than the scalar body by more than the larger
//    of the two spreads, timed from one binary through `impl::sensorBinSimdEnabled`;
//    otherwise the scalar body, which the compiler is free to vectorize, is.
// 2. The role comparison. Nothing existing computes the rule -- OpenCV has no sensor
//    binning -- so the existing option is a caller's scalar loop, which the scalar body
//    is. The box (`resizeAreaHalf`) is timed beside it as the price of a plain 2x2 mean,
//    reported, no bar.
// 3. The fused stage against the box's fused stage, and against the frame binned then
//    streamed (a half frame held), each with the bytes it holds besides its output.
//    Reported; the decision on the stage is the board's (targets/stm32h753/README.md
//    section 12), because that is where it runs.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "bincv/binMat.hpp"
#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/medianEdgeStream.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"
#include "bincv/ops/sensorBinHalf.hpp"
#include "measure_util.hpp"

namespace {
constexpr size_t kW = 752, kH = 480, kW2 = kW / 2, kH2 = kH / 2;
constexpr int kRepeats = 9;
constexpr double kMinMs = 30.0;

#if defined(BINCV_SENSORBIN_AVX2) || defined(BINCV_SENSORBIN_NEON)
constexpr bool kVector = true;
void setVector(bool on) { bincv::impl::sensorBinSimdEnabled() = on; }
#else
constexpr bool kVector = false;
void setVector(bool) {}
#endif

void print(const std::vector<measure::Bench>& bs, const std::vector<measure::Timing>& t) {
    for (size_t i = 0; i < bs.size(); ++i)
        std::printf(" %-58s %8.1f us  spread %.0f%%\n", bs[i].name.c_str(), t[i].medianNs / 1e3,
                    t[i].spreadPct());
}
}  // namespace

int main() {
    // Low contrast with steps: column pairs land on both sides of the limit everywhere.
    std::vector<uint8_t> src(kW * kH), half(kW2 * kH2);
    uint64_t st = 0xB1A5EDULL;
    for (auto& v : src) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<uint8_t>(60u + (st >> 33) % 120u);
    }
    std::printf("=== sensorBinHalf and the sensor-binned half-size stage, %zux%zu in ===\n\n",
                kW, kH);
    {
        std::vector<measure::Bench> bs = {
            {"sensorBinHalf, scalar body", [&](int) {
                 setVector(false);
                 bincv::sensorBinHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }},
            {"sensorBinHalf, the host's vector arm", [&](int) {
                 setVector(true);
                 bincv::sensorBinHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf (the box), default arms", [&](int) {
                 bincv::resizeAreaHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }}};
        const auto t = measure::measureInterleaved(bs, kRepeats, kMinMs);
        print(bs, t);
        std::printf("   vector arm compiled: %s\n", kVector ? "yes" : "NO (its row times the "
                                                                       "scalar body)");
        std::printf("   vector / scalar          %.2fx (below 1 by more than the spread: vector "
                    "faster)\n",
                    t[1].medianNs / t[0].medianNs);
        std::printf("   sensor rule / box        %.2fx\n\n", t[1].medianNs / t[2].medianNs);
    }
    setVector(true);

    {
        using Sensor = bincv::SensorBinMedianEdgeStream<3>;
        using Box = bincv::AreaHalfMedianEdgeStream<3, uint8_t>;
        using Stream = bincv::MedianEdgeStream<3, uint8_t>;
        const auto& L = bincv::kMedianReferenceL;
        std::vector<uint8_t> sensorScratch(Sensor::scratchElements(kW2, L));
        std::vector<uint8_t> boxScratch(Box::scratchElements(kW2, L));
        std::vector<uint8_t> halfScratch(Stream::scratchElements(kW2, L));
        bincv::BinMat<uint32_t> bitsHalf(kW2, kH2);
        Sensor sensor(sensorScratch.data(), sensorScratch.size(), L, bitsHalf.view(),
                      uint8_t{17});
        Box box(boxScratch.data(), boxScratch.size(), L, bitsHalf.view(), uint8_t{17});
        Stream halfStream(halfScratch.data(), halfScratch.size(), L, bitsHalf.view(),
                          uint8_t{17});
        std::vector<measure::Bench> bs = {
            {"sensor-binned stream, 16 rows a push", [&](int) {
                 sensor.reset();
                 for (size_t y = 0; y < kH; y += 16) sensor.push(src.data() + y * kW, 16, kW);
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }},
            {"box stream, 16 rows a push", [&](int) {
                 box.reset();
                 for (size_t y = 0; y < kH; y += 16) box.push(src.data() + y * kW, 16, kW);
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }},
            {"sensorBinHalf frame, then MedianEdgeStream, 8 rows a push", [&](int) {
                 bincv::sensorBinHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 halfStream.reset();
                 for (size_t y = 0; y < kH2; y += 8) halfStream.push(half.data() + y * kW2, 8, kW2);
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }}};
        const auto t = measure::measureInterleaved(bs, kRepeats, kMinMs);
        print(bs, t);
        std::printf("   held besides the output: sensor-binned stream %zu B; box stream %zu B; "
                    "frame then stream %zu B\n",
                    sensorScratch.size(), boxScratch.size(), half.size() + halfScratch.size());
        std::printf("   sensor / box %.2fx, fused / frame then stream %.2fx\n\n",
                    t[0].medianNs / t[1].medianNs, t[0].medianNs / t[2].medianNs);
    }
    std::printf(" sink %zu\n", static_cast<size_t>(measure::g_sink));
    return 0;
}
