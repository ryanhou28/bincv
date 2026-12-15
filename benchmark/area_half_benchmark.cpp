// resizeAreaHalf and the half-size sensor stage (ops/resizeAreaHalf.hpp,
// ops/areaHalfMedianEdgeStream.hpp) on the host, 752x480 in.
//
// THE RULE, WRITTEN BEFORE MEASURING.
//
// 1. Which arm is the default here. The SWAR arm is on by default on an architecture
//    only if it is faster than the scalar body there by more than the larger of the two
//    spreads; otherwise the scalar body, which the compiler is free to vectorize, is the
//    default. Timed from one binary through `impl::areaHalfSwarEnabled`. A 16-bit
//    source, which the SWAR arm's gate excludes, must time ~1.00x with the switch on and
//    off, or the switch is not doing what this file says.
// 1b. Added after the first launches (docs/reports/logs/area_half-x86_64-launches.log,
//    which measured the scalar body and SWAR level and both 1.23-1.31x slower than
//    cv::resize), before measuring it: the host's vector arm (AVX2 on x86-64, NEON on
//    aarch64) is the default there if it is faster than the scalar body by more than the
//    larger spread, timed through `impl::areaHalfSimdEnabled`; rule 1 then applies to
//    what runs with it off. A 16-bit source, which the vector arm's gate excludes, must
//    time ~1.00x with that switch on and off.
// 2. The role comparison is reported, not a gate on the host. The operation exists for
//    cores with no vector unit, where OpenCV does not run; on a host the best existing
//    option is `cv::resize(..., INTER_AREA)`, single-threaded, and if binCV's default
//    arm is slower than it, the ratio is reported for review as the ships-on-both-axes
//    rule asks, with no bar invented here.
// 3. The stage, three ways, each with the bytes it holds besides its 1-bit output: the
//    fused stream; the frame boxed by `resizeAreaHalf` then `MedianEdgeStream` over the
//    half frame (a half frame held); and eight boxed rows staged then pushed to
//    `MedianEdgeStream` (the caller's own fusion). And the 752x480 stream it replaces.
//    Reported; the decision on the stage is the board's (targets/stm32h753/README.md
//    section 8), because that is where it runs.

#include <cstdint>
#include <cstdio>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "bincv/binMat.hpp"
#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/medianEdgeStream.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"
#include "measure_util.hpp"

namespace {
constexpr size_t kW = 752, kH = 480, kW2 = kW / 2, kH2 = kH / 2;
constexpr int kRepeats = 9;
constexpr double kMinMs = 30.0;

#if defined(BINCV_AREA_AVX2) || defined(BINCV_AREA_NEON)
constexpr bool kVector = true;
void setVector(bool on) { bincv::impl::areaHalfSimdEnabled() = on; }
#else
constexpr bool kVector = false;
void setVector(bool) {}
#endif

#if defined(BINCV_AREA_SWAR)
constexpr bool kSwar = true;
bool& swarSwitch() { return bincv::impl::areaHalfSwarEnabled(); }
#else
constexpr bool kSwar = false;
bool& swarSwitch() {
    static bool inert = false;
    return inert;
}
#endif

void print(const std::vector<measure::Bench>& bs, const std::vector<measure::Timing>& t) {
    for (size_t i = 0; i < bs.size(); ++i)
        std::printf(" %-58s %8.1f us  spread %.0f%%\n", bs[i].name.c_str(), t[i].medianNs / 1e3,
                    t[i].spreadPct());
}
}  // namespace

int main() {
    cv::setNumThreads(1);
    std::vector<uint8_t> src(kW * kH), half(kW2 * kH2);
    uint64_t st = 0xC0FFEEULL;
    for (auto& v : src) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<uint8_t>(st >> 40);
    }
    std::vector<uint16_t> src16(kW * kH), half16(kW2 * kH2);
    for (size_t i = 0; i < src.size(); ++i) src16[i] = static_cast<uint16_t>(src[i] * 16u + 3u);

    bool& swar = swarSwitch();
    const bool swarDefault = swar;
    std::printf("=== resizeAreaHalf and the half-size sensor stage, %zux%zu in ===\n", kW, kH);
    std::printf(" SWAR arm on this build: %s\n\n",
                !kSwar ? "NOT COMPILED (its rows time the scalar body)"
                       : swarDefault ? "compiled, on by default" : "compiled, off by default");

    {
        cv::Mat cvSrc(static_cast<int>(kH), static_cast<int>(kW), CV_8UC1, src.data());
        cv::Mat cvDst;
        std::vector<measure::Bench> bs = {
            {"resizeAreaHalf 8-bit, scalar body", [&](int) {
                 setVector(false);
                 swar = false;
                 bincv::resizeAreaHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf 8-bit, 32-bit SWAR arm", [&](int) {
                 setVector(false);
                 swar = true;
                 bincv::resizeAreaHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf 8-bit, the host's vector arm", [&](int) {
                 setVector(true);
                 swar = swarDefault;
                 bincv::resizeAreaHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 measure::g_sink += half[kW2 * 7 + 5];
             }},
            {"cv::resize INTER_AREA 8-bit, one thread", [&](int) {
                 cv::resize(cvSrc, cvDst, cv::Size(static_cast<int>(kW2), static_cast<int>(kH2)),
                            0, 0, cv::INTER_AREA);
                 measure::g_sink += cvDst.data[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf 16-bit, SWAR switch off", [&](int) {
                 setVector(false);
                 swar = false;
                 bincv::resizeAreaHalf(src16.data(), kW, kH, kW, half16.data(), kW2);
                 measure::g_sink += half16[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf 16-bit, SWAR switch on (its gate excludes)", [&](int) {
                 setVector(false);
                 swar = true;
                 bincv::resizeAreaHalf(src16.data(), kW, kH, kW, half16.data(), kW2);
                 measure::g_sink += half16[kW2 * 7 + 5];
             }},
            {"resizeAreaHalf 16-bit, vector switch on (its gate excludes)", [&](int) {
                 setVector(true);
                 swar = false;
                 bincv::resizeAreaHalf(src16.data(), kW, kH, kW, half16.data(), kW2);
                 measure::g_sink += half16[kW2 * 7 + 5];
             }}};
        const auto t = measure::measureInterleaved(bs, kRepeats, kMinMs);
        print(bs, t);
        std::printf("   vector arm compiled: %s\n", kVector ? "yes" : "NO (its row times the "
                                                                       "default arms)");
        std::printf("   SWAR / scalar            %.2fx (below 1 by more than the spread: SWAR "
                    "faster)\n",
                    t[1].medianNs / t[0].medianNs);
        std::printf("   vector / scalar          %.2fx\n", t[2].medianNs / t[0].medianNs);
        std::printf("   vector / OpenCV          %.2fx\n", t[2].medianNs / t[3].medianNs);
        std::printf("   16-bit SWAR on / off     %.2fx (~1.00x: the gate excludes it)\n",
                    t[5].medianNs / t[4].medianNs);
        std::printf("   16-bit vector on / off   %.2fx (~1.00x: the gate excludes it)\n\n",
                    t[6].medianNs / t[4].medianNs);
    }
    swar = swarDefault;
    setVector(true);

    {
        using Fused = bincv::AreaHalfMedianEdgeStream<3, uint8_t>;
        using Stream = bincv::MedianEdgeStream<3, uint8_t>;
        const auto& L = bincv::kMedianReferenceL;
        std::vector<uint8_t> fusedScratch(Fused::scratchElements(kW2, L));
        std::vector<uint8_t> halfScratch(Stream::scratchElements(kW2, L));
        std::vector<uint8_t> fullScratch(Stream::scratchElements(kW, L));
        std::vector<uint8_t> staged(8 * kW2);
        bincv::BinMat<uint32_t> bitsHalf(kW2, kH2), bitsFull(kW, kH);
        Fused fused(fusedScratch.data(), fusedScratch.size(), L, bitsHalf.view(), uint8_t{17});
        Stream halfStream(halfScratch.data(), halfScratch.size(), L, bitsHalf.view(),
                          uint8_t{17});
        Stream fullStream(fullScratch.data(), fullScratch.size(), L, bitsFull.view(),
                          uint8_t{17});
        std::vector<measure::Bench> bs = {
            {"fused stream, 16 rows a push", [&](int) {
                 fused.reset();
                 for (size_t y = 0; y < kH; y += 16) fused.push(src.data() + y * kW, 16, kW);
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }},
            {"resizeAreaHalf frame, then MedianEdgeStream, 8 rows a push", [&](int) {
                 bincv::resizeAreaHalf(src.data(), kW, kH, kW, half.data(), kW2);
                 halfStream.reset();
                 for (size_t y = 0; y < kH2; y += 8) halfStream.push(half.data() + y * kW2, 8, kW2);
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }},
            {"8 rows boxed to staging, then MedianEdgeStream", [&](int) {
                 halfStream.reset();
                 for (size_t y = 0; y < kH; y += 16) {
                     for (size_t r = 0; r < 8; ++r)
                         bincv::impl::areaHalfRow(src.data() + (y + 2 * r) * kW,
                                                  src.data() + (y + 2 * r + 1) * kW, kW2,
                                                  staged.data() + r * kW2);
                     halfStream.push(staged.data(), 8, kW2);
                 }
                 measure::g_sink += bitsHalf.view().row(kH2 / 2)[0];
             }},
            {"752x480 MedianEdgeStream, 16 rows a push (full size)", [&](int) {
                 fullStream.reset();
                 for (size_t y = 0; y < kH; y += 16) fullStream.push(src.data() + y * kW, 16, kW);
                 measure::g_sink += bitsFull.view().row(kH / 2)[0];
             }}};
        const auto t = measure::measureInterleaved(bs, kRepeats, kMinMs);
        print(bs, t);
        std::printf("   held besides the output: fused %zu B; frame then stream %zu B; staged "
                    "%zu B; full size %zu B\n",
                    fusedScratch.size(), half.size() + halfScratch.size(),
                    staged.size() + halfScratch.size(), fullScratch.size());
        std::printf("   fused / staged %.2fx, fused / full size %.2fx\n\n",
                    t[0].medianNs / t[2].medianNs, t[0].medianNs / t[3].medianNs);
    }

    std::printf(" sink %zu\n", static_cast<size_t>(measure::g_sink));
    return 0;
}
