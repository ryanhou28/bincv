#pragma once

/// @file blockmatch_scene.hpp
/// @brief The scene the board's seeded block-match timing runs on, shared with any host
/// program that checks its answer: a 752x480 binary frame about one pixel in eight set,
/// the next frame the same shifted by (kShiftX, kShiftY) with a replicate border, and a
/// grid of points far enough inside that every true match is in the frame.
///
/// The cost of a window score does not depend on what the bits are, only on the window,
/// the radius and where the window falls against the word grid, so a random frame times
/// what a real edge frame would; the known shift lets the board check its own answer.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "bincv/binMat.hpp"

namespace bmscene {

constexpr int kW = 752;
constexpr int kH = 480;
constexpr int kShiftX = 5;
constexpr int kShiftY = -3;
constexpr int kStep = 40;
constexpr int kMargin = 40;
constexpr size_t kMaxPoints = 256;

constexpr size_t kStrideWords = (kW + 31) / 32;
constexpr size_t kPlaneWords = kStrideWords * kH;

inline int clampInt(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/// Fills `prev` and `next` (each `kPlaneWords` words) and writes the grid's points.
/// @return The number of points.
inline size_t build(uint32_t* prevWords, uint32_t* nextWords, bincv::Point2f* pts) {
    // The padding bits past column 752 must be zero, and the board's frame buffers
    // start as whatever the SRAM held.
    std::memset(prevWords, 0, kPlaneWords * sizeof(uint32_t));
    std::memset(nextWords, 0, kPlaneWords * sizeof(uint32_t));
    bincv::BinMat<uint32_t> prev(prevWords, kW, kH, kStrideWords);
    bincv::BinMat<uint32_t> next(nextWords, kW, kH, kStrideWords);
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            prev.set(y, x, ((st >> 33) & 7u) == 0);
        }
    }
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            next.set(y, x, prev.at(clampInt(y - kShiftY, 0, kH - 1), clampInt(x - kShiftX, 0, kW - 1)));
    size_t n = 0;
    for (int y = kMargin; y < kH - kMargin && n < kMaxPoints; y += kStep) {
        for (int x = kMargin; x < kW - kMargin && n < kMaxPoints; x += kStep) {
            // A quarter-pixel offset that varies, so windows fall at every alignment.
            pts[n].x = static_cast<float>(x + (y / kStep) % 7) + 0.25f;
            pts[n].y = static_cast<float>(y) + 0.75f;
            ++n;
        }
    }
    return n;
}

/// Where an arm's search starts: seeded from a guess (kGuessX, kGuessY) from the truth;
/// seeded from a guess equal to the previous position, which searches the same windows
/// as the unseeded arm and so prices the seeding alone; or unseeded.
enum class Start { Guess, GuessAtPrev, Unseeded };

/// The arms the board times: windows 15 and 31 at radius 2, 4, 6 and 8 from the guess,
/// and at radius 4, window 31, seeded at the previous position and unseeded.
struct Arm {
    int radius;
    int win;
    Start start;
};
constexpr Arm kArms[] = {{2, 15, Start::Guess},       {4, 15, Start::Guess},
                         {6, 15, Start::Guess},       {8, 15, Start::Guess},
                         {2, 31, Start::Guess},       {4, 31, Start::Guess},
                         {6, 31, Start::Guess},       {8, 31, Start::Guess},
                         {4, 31, Start::GuessAtPrev}, {4, 31, Start::Unseeded}};
constexpr int kGuessX = 2;
constexpr int kGuessY = -1;

/// What `nextPts` holds before an arm's call (an unseeded arm ignores it and writes over
/// it).
inline void guess(const bincv::Point2f* pts, bincv::Point2f* out, size_t n, Start start) {
    for (size_t i = 0; i < n; ++i)
        out[i] = start == Start::GuessAtPrev
                     ? pts[i]
                     : bincv::Point2f{pts[i].x + static_cast<float>(kShiftX + kGuessX),
                                      pts[i].y + static_cast<float>(kShiftY + kGuessY)};
}

/// The arm's name as the board and the host print it.
inline const char* startName(Start start) {
    return start == Start::Guess ? "seeded   " : start == Start::GuessAtPrev ? "at-prev  "
                                                                             : "unseeded ";
}

/// Whether `out` is the true match of `pt`: within half a pixel of the shift on each axis
/// (sub-pixel moves it off the integer, by the parabola through the neighbouring costs).
inline bool found(bincv::Point2f pt, bincv::Point2f out) {
    const float ex = out.x - pt.x - static_cast<float>(kShiftX);
    const float ey = out.y - pt.y - static_cast<float>(kShiftY);
    return ex >= -0.5f && ex <= 0.5f && ey >= -0.5f && ey <= 0.5f;
}

/// FNV-1a over a byte range, for a digest the host can be held to.
inline uint32_t fnv1a(uint32_t h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}
constexpr uint32_t kFnvSeed = 2166136261u;

}  // namespace bmscene
