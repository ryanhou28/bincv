/// @file bincv_m7_blockmatch.cpp
/// @brief `calcOpticalFlowBlockMatch` seeded from a guess, on the M7: what one point
/// costs on level 0 at the windows and radii a caller re-finding a lost track would use.
///
///   BLOCKMATCH      build the scene of benchmark/blockmatch_scene.hpp; for each arm,
///                   match every point from a guess 2 px right and 1 px up of the truth,
///                   with the per-point cost out; check every point landed on the true
///                   shift at zero cost; a digest of the points' and costs' bits, for a
///                   host build of the same scene to be held to; then cycles a call and
///                   a point, median of 5
///
/// The arms (`bmscene::kArms`): windows 15 and 31 at radius 2, 4, 6 and 8, sub-pixel on
/// (five extra window scores a point); and at radius 4, window 31, one call seeded with
/// a guess equal to the previous position and one unseeded, which search the same
/// windows, to price the seeding alone. `m7_reference blockmatch` prints the
/// same digest from a host build. Memory: both frames in the AXI SRAM, nothing allocated.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "bincv/ops/blockMatch.hpp"
#include "blockmatch_scene.hpp"
#include "board.h"
#include "m7_harness.hpp"

namespace {

using namespace bmscene;

constexpr size_t kRepeats = 5;

__attribute__((section(".frames"), aligned(32))) uint32_t g_prev[kPlaneWords];
__attribute__((section(".frames"), aligned(32))) uint32_t g_next[kPlaneWords];
bincv::Point2f g_pts[kMaxPoints];
bincv::Point2f g_out[kMaxPoints];
uint8_t g_status[kMaxPoints];
float g_err[kMaxPoints];

void cmdBlockMatch(const char*) {
    const size_t n = build(g_prev, g_next, g_pts);
    bincv::BlockMatchLevel<uint32_t> level;
    level.prev = bincv::BinMatConstView<uint32_t>{g_prev, kW, kH, kStrideWords};
    level.next = bincv::BinMatConstView<uint32_t>{g_next, kW, kH, kStrideWords};
    boardPuts("-- calcOpticalFlowBlockMatch, level 0 of 752x480, sub-pixel, err out --\n  ");
    boardPutU32(static_cast<uint32_t>(n));
    boardPuts(" points, shift (5, -3), guess (+2, -1) from it\n");
    uint32_t digest = kFnvSeed;
    for (const Arm& a : kArms) {
        bincv::BlockMatchParams p;
        p.searchRadius = a.radius;
        p.winWidth = a.win;
        p.winHeight = a.win;
        p.subPixel = true;
        p.useInitialFlow = a.start != Start::Unseeded;
        uint32_t cycles[kRepeats];
        for (size_t k = 0; k < kRepeats; ++k) {
            guess(g_pts, g_out, n, a.start);
            const uint32_t t0 = boardCycles();
            bincv::calcOpticalFlowBlockMatch<uint32_t>(&level, 1, g_pts, g_out, g_status, g_err,
                                                       n, p);
            cycles[k] = boardCycles() - t0;
        }
        size_t exact = 0;
        for (size_t i = 0; i < n; ++i)
            exact += g_status[i] == 1 && g_err[i] == 0.0f && found(g_pts[i], g_out[i]);
        digest = fnv1a(digest, g_out, n * sizeof(bincv::Point2f));
        digest = fnv1a(digest, g_err, n * sizeof(float));
        digest = fnv1a(digest, g_status, n);
        const uint32_t c = m7::medianOf(cycles, kRepeats);
        boardPuts("  ");
        boardPuts(startName(a.start));
        boardPuts("R=");
        boardPutU32(static_cast<uint32_t>(a.radius));
        boardPuts(" win=");
        boardPutU32(static_cast<uint32_t>(a.win));
        boardPuts(" exact=");
        boardPutU32(static_cast<uint32_t>(exact));
        boardPuts(" call ");
        boardPutU32(c);
        boardPuts(" cyc, point ");
        m7::putRatio(c, static_cast<uint32_t>(n));
        boardPuts(" cyc\n");
    }
    boardPuts("  digest ");
    boardPutHex32(digest);
    boardPuts("\nOK\n");
}

const m7::Command kCommands[] = {{"BLOCKMATCH", &cmdBlockMatch}};

}  // namespace

// Where abort() ends. The kernel's argument checks reach it, and a board has nothing to
// return to, so it stops with the check's message the last thing on the UART.
extern "C" void _exit(int) {
    for (;;) {
    }
}

int main() { m7::serve("blockmatch", kCommands, sizeof(kCommands) / sizeof(kCommands[0])); }
