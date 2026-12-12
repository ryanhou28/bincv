// A build without Lucas–Kanade's narrow forms that selects one.
//
// BINCV_LK_NARROW_FORMS is 0 here on every target, before any binCV header is seen: the
// suite is what a program for a core with no double FPU gets when it leaves the Float and
// Fixed forms out (bincv/impl/lkForms.hpp), and what any other host gets by default.
// Selecting either form must then lose every point, never quietly run Double: Double's
// points differ from the ones asked for. Double must still track.
//
// In a build with live debug checks the same call asserts instead; test_assert_abort's
// case lk-form-not-compiled is that half, so here the narrow calls run only where
// BINCV_ASSERT compiles away.

#define BINCV_LK_NARROW_FORMS 0

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "bincv/ops/opticalFlowOnDemand.hpp"
#include "bincv/quantMat.hpp"
#include "test_util.hpp"

static_assert(BINCV_LK_NARROW_FORMS == 0, "this suite is the build without the narrow forms");

namespace {

constexpr int kW = 96;
constexpr int kH = 64;
constexpr size_t kPoints = 12;

// Blobs of a smooth field, binarized: every window sees edges in both directions.
void render(bincv::QuantMat<1, uint32_t>& m, double shiftX) {
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const double u = static_cast<double>(x) - shiftX;
            const double v = std::sin(0.37 * u) * std::cos(0.29 * y) + 0.5 * std::sin(0.11 * (u + y));
            m.set(y, x, v > 0.0 ? 1u : 0u);
        }
    }
}

struct Tracked {
    bincv::Point2f next[kPoints];
    uint8_t status[kPoints];
    float err[kPoints];
};

Tracked track(bincv::LKArithmetic arithmetic) {
    bincv::QuantMat<1, uint32_t> prev(kW, kH), next(kW, kH);
    render(prev, 0.0);
    render(next, 1.0);
    const bincv::LKLevelOnDemand<1, uint32_t> level = bincv::lkLevelOnDemand(prev, next);
    bincv::Point2f pts[kPoints];
    for (size_t i = 0; i < kPoints; ++i)
        pts[i] = bincv::Point2f{24.0f + 12.0f * static_cast<float>(i % 4),
                                20.0f + 12.0f * static_cast<float>(i / 4)};
    Tracked t;
    for (size_t i = 0; i < kPoints; ++i) {
        t.next[i] = pts[i];
        t.status[i] = 0xAA;
        t.err[i] = -1.0f;
    }
    bincv::LKParams params;
    params.winWidth = 15;
    params.winHeight = 15;
    params.arithmetic = arithmetic;
    bincv::calcOpticalFlowPyrLK(&level, 1, pts, t.next, t.status, t.err, kPoints, params);
    return t;
}

}  // namespace

BINCV_TEST(LkFormsOff, DoubleStillTracks) {
    const Tracked t = track(bincv::LKArithmetic::Double);
    size_t tracked = 0;
    for (size_t i = 0; i < kPoints; ++i) {
        if (t.status[i] != 1) continue;
        ++tracked;
        const double startX = 24.0 + 12.0 * static_cast<double>(i % 4);
        BINCV_CHECK(std::fabs(static_cast<double>(t.next[i].x) - startX - 1.0) < 0.5);
    }
    std::printf(" Double: %zu of %zu points tracked\n", tracked, kPoints);
    BINCV_CHECK(tracked > kPoints / 2);
}

#if !BINCV_DEBUG_CHECKS
BINCV_TEST(LkFormsOff, SelectingANarrowFormLosesEveryPoint) {
    for (const bincv::LKArithmetic a : {bincv::LKArithmetic::Float, bincv::LKArithmetic::Fixed}) {
        const Tracked t = track(a);
        for (size_t i = 0; i < kPoints; ++i) {
            BINCV_CHECK_EQ(static_cast<int>(t.status[i]), 0);
            BINCV_CHECK_EQ(t.err[i], 0.0f);
        }
    }
}
#endif

BINCV_TEST_MAIN("test_lk_forms_off")
