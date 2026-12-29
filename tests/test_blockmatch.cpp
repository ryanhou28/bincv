// Block matching's seeded search and per-point cost.
//
// Core-only. `calcOpticalFlowBlockMatch` takes a guess in `nextPts`
// (`BlockMatchParams::useInitialFlow`) and reports each point's best window cost
// (`err`). Everything here runs on SYNTHETIC frames, where the next frame is the
// previous one shifted by a known whole-pixel displacement with a replicate border,
// so the answer is exact and the cost of the true match inside the frame is zero.
//
// Four things are held:
//   1. the existing callers' answer does not move: the unseeded nextPts and status
//      match a digest of the kernel before `useInitialFlow` and `err` existed; the
//      convenience form and the err form with `err` null or not give the same nextPts
//      and status, bit for bit, at every word type; and a guess equal to `prevPts`
//      gives them too, but for the points loss rule 3 takes off the frame;
//   2. a guess moves the search: a displacement past the search's reach is found
//      from a guess near it, and missed without one;
//   3. `err` is the Hamming distance at the answer over the clipped window's pixels,
//      checked against a per-pixel count, and it is the level's minimum;
//   4. the edges of the contract: a non-finite or huge guess, no levels, a window
//      clipped at the frame edge, a guess outside the frame, and the loss rule that
//      bounds an answer to the frame.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "bincv/binMat.hpp"
#include "bincv/ops/blockMatch.hpp"
#include "test_util.hpp"

namespace {
using namespace bincv;

/// A random binary frame with about one pixel in `oneIn` set.
template <typename W>
BinMat<W> randomFrame(int w, int h, uint64_t seed, unsigned oneIn = 4) {
    BinMat<W> m(w, h);
    uint64_t st = seed;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            m.set(y, x, ((st >> 33) % oneIn) == 0);
        }
    }
    return m;
}

int clampInt(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/// `src` displaced by (dx, dy): next(y, x) = src(y - dy, x - dx), replicate border.
template <typename W>
BinMat<W> shifted(const BinMat<W>& src, int dx, int dy) {
    const int w = static_cast<int>(src.cols());
    const int h = static_cast<int>(src.rows());
    BinMat<W> m(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            m.set(y, x, src.at(clampInt(y - dy, 0, h - 1), clampInt(x - dx, 0, w - 1)));
    return m;
}

/// Every second pixel of every second row: a 1-bit coarser level for the ladder.
template <typename W>
BinMat<W> decimated(const BinMat<W>& src) {
    const int w = (static_cast<int>(src.cols()) + 1) / 2;
    const int h = (static_cast<int>(src.rows()) + 1) / 2;
    BinMat<W> m(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) m.set(y, x, src.at(2 * y, 2 * x));
    return m;
}

/// The per-pixel reference: the window anchored where the kernel anchors it at
/// level 0, clipped to the frame, against `next` displaced by (dx, dy) with a
/// replicate border. Returns the Hamming distance and the clipped pixel count.
template <typename W>
void naiveCost(const BinMat<W>& prev, const BinMat<W>& next, Point2f p, int winW, int winH,
               long long dx, long long dy, long long& cost, long long& pixels) {
    const int w = static_cast<int>(prev.cols());
    const int h = static_cast<int>(prev.rows());
    const long long ax = static_cast<long long>(std::floor(p.x - 0.5f * static_cast<float>(winW - 1)));
    const long long ay = static_cast<long long>(std::floor(p.y - 0.5f * static_cast<float>(winH - 1)));
    cost = 0;
    pixels = 0;
    for (long long y = ay; y < ay + winH; ++y) {
        if (y < 0 || y >= h) continue;
        for (long long x = ax; x < ax + winW; ++x) {
            if (x < 0 || x >= w) continue;
            ++pixels;
            const int ny = clampInt(static_cast<int>(y + dy), 0, h - 1);
            const int nx = clampInt(static_cast<int>(x + dx), 0, w - 1);
            cost += prev.at(static_cast<int>(y), static_cast<int>(x)) != next.at(ny, nx);
        }
    }
}

template <typename W>
struct Ladder {
    std::vector<BinMat<W>> prev, next;
    std::vector<BlockMatchLevel<W>> levels;
    Ladder(const BinMat<W>& p0, const BinMat<W>& n0, size_t count) {
        prev.push_back(p0);
        next.push_back(n0);
        for (size_t i = 1; i < count; ++i) {
            prev.push_back(decimated(prev.back()));
            next.push_back(decimated(next.back()));
        }
        for (size_t i = 0; i < count; ++i) levels.push_back(blockMatchLevel(prev[i], next[i]));
    }
};

std::vector<Point2f> randomPoints(int w, int h, size_t n, uint64_t seed, int margin) {
    std::vector<Point2f> pts(n);
    uint64_t st = seed;
    for (auto& p : pts) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        p.x = static_cast<float>(margin) +
              static_cast<float>((st >> 33) % static_cast<uint64_t>(w - 2 * margin)) +
              static_cast<float>((st >> 20) & 0xFF) / 256.0f;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        p.y = static_cast<float>(margin) +
              static_cast<float>((st >> 33) % static_cast<uint64_t>(h - 2 * margin)) +
              static_cast<float>((st >> 20) & 0xFF) / 256.0f;
    }
    return pts;
}

bool sameBits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof ua);
    std::memcpy(&ub, &b, sizeof ub);
    return ua == ub;
}

// ---------------------------------------------------------------------------
// 1. The existing callers' answer does not move.
// ---------------------------------------------------------------------------
/// FNV-1a over a byte range.
uint32_t fnv1a(uint32_t h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}

/// A digest of the unseeded operation's nextPts and status over two scenes (one frame
/// shifted by (3, -2), and two unrelated frames, where costs tie and plateaus resolve
/// by scan order), one to three levels, radius 1 to 3, windows 7, 15 and 31, sub-pixel
/// off and on, 60 points with windows clipped at the frame edge. Through the convenience
/// form, the only one the kernel before `useInitialFlow` and `err` had.
template <typename W>
uint32_t flagOffDigest(size_t& results) {
    const int w = 160, h = 120;
    const BinMat<W> p0 = randomFrame<W>(w, h, 0x1111u);
    const BinMat<W> shiftedNext = shifted(p0, 3, -2);
    const BinMat<W> unrelated = randomFrame<W>(w, h, 0x9999u, 3);
    const std::vector<Point2f> pts = randomPoints(w, h, 60, 0x2222u, 0);
    uint32_t digest = 2166136261u;
    results = 0;
    for (const BinMat<W>* n0 : {&shiftedNext, &unrelated}) {
        for (size_t levels = 1; levels <= 3; ++levels) {
            const Ladder<W> L(p0, *n0, levels);
            for (int radius = 1; radius <= 3; ++radius) {
                for (int win : {7, 15, 31}) {
                    for (bool sub : {false, true}) {
                        BlockMatchParams params;
                        params.searchRadius = radius;
                        params.winWidth = win;
                        params.winHeight = win;
                        params.subPixel = sub;
                        std::vector<Point2f> out(pts.size());
                        std::vector<uint8_t> st(pts.size());
                        calcOpticalFlowBlockMatch(L.levels.data(), L.levels.size(), pts.data(),
                                                  out.data(), st.data(), pts.size(), params);
                        digest = fnv1a(digest, out.data(), out.size() * sizeof(Point2f));
                        digest = fnv1a(digest, st.data(), st.size());
                        results += pts.size();
                    }
                }
            }
        }
    }
    return digest;
}

/// `flagOffDigest`'s value from the kernel before `useInitialFlow` and `err`, built from
/// the same scenes with the same convenience call. Every word type gives it.
constexpr uint32_t kFlagOffDigestBefore = 0xf077815bu;

template <typename W>
void flagOffMatchesTheKernelBefore() {
    size_t results = 0;
    const uint32_t digest = flagOffDigest<W>(results);
    std::printf(" %zu point results, digest %08lx (before the change: %08lx)\n", results,
                static_cast<unsigned long>(digest),
                static_cast<unsigned long>(kFlagOffDigestBefore));
    BINCV_CHECK_EQ(results, size_t{6480});
    BINCV_CHECK_EQ(digest, kFlagOffDigestBefore);
}

template <typename W>
void existingCallersUnchanged() {
    const int w = 160, h = 120;
    const BinMat<W> p0 = randomFrame<W>(w, h, 0x1111u);
    const BinMat<W> n0 = shifted(randomFrame<W>(w, h, 0x1111u), 3, -2);
    const std::vector<Point2f> pts = randomPoints(w, h, 60, 0x2222u, 0);
    size_t mismatches = 0, compared = 0, lostOffFrame = 0;
    for (size_t levels = 1; levels <= 3; ++levels) {
        const Ladder<W> L(p0, n0, levels);
        for (int radius = 1; radius <= 3; ++radius) {
            for (int win : {7, 15, 31}) {
                for (bool sub : {false, true}) {
                    BlockMatchParams params;
                    params.searchRadius = radius;
                    params.winWidth = win;
                    params.winHeight = win;
                    params.subPixel = sub;
                    std::vector<Point2f> a(pts.size()), b(pts.size()), c(pts.size()), d(pts);
                    std::vector<uint8_t> sa(pts.size()), sb(pts.size()), sc(pts.size()),
                        sd(pts.size());
                    std::vector<float> errC(pts.size()), errD(pts.size());
                    calcOpticalFlowBlockMatch(L.levels.data(), L.levels.size(), pts.data(),
                                              a.data(), sa.data(), pts.size(), params);
                    calcOpticalFlowBlockMatch<W>(L.levels.data(), L.levels.size(), pts.data(),
                                                 b.data(), sb.data(), nullptr, pts.size(),
                                                 params);
                    calcOpticalFlowBlockMatch(L.levels.data(), L.levels.size(), pts.data(),
                                              c.data(), sc.data(), errC.data(), pts.size(),
                                              params);
                    BlockMatchParams seeded = params;
                    seeded.useInitialFlow = true;  // the guess IS prevPts
                    calcOpticalFlowBlockMatch(L.levels.data(), L.levels.size(), pts.data(),
                                              d.data(), sd.data(), errD.data(), pts.size(),
                                              seeded);
                    const float half = 0.5f * static_cast<float>(win - 1);
                    for (size_t i = 0; i < pts.size(); ++i) {
                        ++compared;
                        const bool same = sameBits(a[i].x, b[i].x) && sameBits(a[i].y, b[i].y) &&
                                          sameBits(a[i].x, c[i].x) && sameBits(a[i].y, c[i].y) &&
                                          sa[i] == sb[i] && sa[i] == sc[i];
                        // The guess at prevPts searches what no guess does, and differs
                        // only by loss rule 3: an answer whose window origin is off the
                        // frame is lost, with the guess and err 0 in place of it.
                        const long long ox = static_cast<long long>(std::floor(a[i].x - half));
                        const long long oy = static_cast<long long>(std::floor(a[i].y - half));
                        const bool offFrame = sa[i] == 1 && (ox < -win || ox >= w ||
                                                             oy < -win || oy >= h);
                        const bool seededSame =
                            offFrame ? sd[i] == 0 && d[i].x == pts[i].x && d[i].y == pts[i].y &&
                                           errD[i] == 0.0f
                                     : sameBits(a[i].x, d[i].x) && sameBits(a[i].y, d[i].y) &&
                                           sa[i] == sd[i] && sameBits(errC[i], errD[i]);
                        lostOffFrame += offFrame;
                        mismatches += !(same && seededSame);
                    }
                }
            }
        }
    }
    std::printf(" %zu point results compared across 4 call forms, %zu differ; the guess at "
                "prevPts loses %zu whose answer is off the frame\n",
                compared, mismatches, lostOffFrame);
    BINCV_CHECK(compared > 0);
    BINCV_CHECK(lostOffFrame > 0);
    BINCV_CHECK_EQ(mismatches, size_t{0});
}

// ---------------------------------------------------------------------------
// 2. A guess moves the search.
// ---------------------------------------------------------------------------
template <typename W>
void guessReachesPastTheRadius() {
    const int w = 200, h = 150, tx = 9, ty = -7;
    const BinMat<W> p0 = randomFrame<W>(w, h, 0x3333u);
    const BinMat<W> n0 = shifted(p0, tx, ty);
    const Ladder<W> L(p0, n0, 1);
    // Far enough from the edges that every true match is inside the frame.
    const std::vector<Point2f> pts = randomPoints(w, h, 40, 0x4444u, 30);
    BlockMatchParams params;
    params.searchRadius = 2;
    params.winWidth = 15;
    params.winHeight = 15;
    params.subPixel = false;

    std::vector<Point2f> plain(pts.size());
    std::vector<uint8_t> st(pts.size());
    std::vector<float> err(pts.size());
    calcOpticalFlowBlockMatch(L.levels.data(), 1, pts.data(), plain.data(), st.data(), err.data(),
                              pts.size(), params);
    size_t plainFound = 0;
    for (size_t i = 0; i < pts.size(); ++i)
        plainFound += plain[i].x == pts[i].x + tx && plain[i].y == pts[i].y + ty;

    // A guess wrong by (+1.3, -0.8): rounded to (+1, -1) from the truth, inside R = 2.
    std::vector<Point2f> seeded(pts.size());
    for (size_t i = 0; i < pts.size(); ++i)
        seeded[i] = Point2f{pts[i].x + static_cast<float>(tx) + 1.3f,
                            pts[i].y + static_cast<float>(ty) - 0.8f};
    params.useInitialFlow = true;
    calcOpticalFlowBlockMatch(L.levels.data(), 1, pts.data(), seeded.data(), st.data(),
                              err.data(), pts.size(), params);
    size_t found = 0, zeroCost = 0, tracked = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        tracked += st[i];
        found += seeded[i].x == pts[i].x + tx && seeded[i].y == pts[i].y + ty;
        zeroCost += err[i] == 0.0f;
    }
    std::printf(" shift (%d, %d), R = 2: unseeded finds %zu of %zu, seeded %zu, zero cost %zu\n",
                tx, ty, plainFound, pts.size(), found, zeroCost);
    BINCV_CHECK_EQ(plainFound, size_t{0});
    BINCV_CHECK_EQ(tracked, pts.size());
    BINCV_CHECK_EQ(found, pts.size());
    BINCV_CHECK_EQ(zeroCost, pts.size());

    // Over three levels the guess is rounded at the coarsest and refined down:
    // a guess 3 px off still lands, from a shift R = 1 alone could not reach. The
    // shift is a multiple of 4, so every decimated level is itself an exact shift.
    const BinMat<W> n1 = shifted(p0, 20, 12);
    const Ladder<W> L3(p0, n1, 3);
    params.searchRadius = 1;
    std::vector<Point2f> g3(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) g3[i] = Point2f{pts[i].x + 23.0f, pts[i].y + 9.0f};
    calcOpticalFlowBlockMatch(L3.levels.data(), 3, pts.data(), g3.data(), st.data(), err.data(),
                              pts.size(), params);
    size_t found3 = 0;
    for (size_t i = 0; i < pts.size(); ++i)
        found3 += st[i] && g3[i].x == pts[i].x + 20 && g3[i].y == pts[i].y + 12 && err[i] == 0.0f;
    std::printf(" shift (20, 12), three levels, R = 1, guess (23, 9): %zu of %zu\n", found3,
                pts.size());
    BINCV_CHECK_EQ(found3, pts.size());
}

// ---------------------------------------------------------------------------
// 3. `err` is the cost at the answer, and the minimum of its search.
// ---------------------------------------------------------------------------
template <typename W>
void errIsTheWindowCost() {
    const int w = 96, h = 80;
    // Two unrelated frames: nothing matches, so every cost is a real count.
    const BinMat<W> p0 = randomFrame<W>(w, h, 0x5555u, 3);
    const BinMat<W> n0 = randomFrame<W>(w, h, 0x6666u, 3);
    const Ladder<W> L(p0, n0, 1);
    // Margin 0: some windows clip at the frame edge, and the count must follow.
    const std::vector<Point2f> pts = randomPoints(w, h, 80, 0x7777u, 0);
    size_t wrong = 0, notMin = 0, clipped = 0, lost = 0;
    for (bool seeded : {false, true}) {
        BlockMatchParams params;
        params.searchRadius = 3;
        params.winWidth = 11;
        params.winHeight = 9;
        params.subPixel = false;
        params.useInitialFlow = seeded;
        std::vector<Point2f> out(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            out[i] = Point2f{pts[i].x + 2.6f, pts[i].y - 4.4f};  // centered at (+3, -4)
        std::vector<uint8_t> st(pts.size());
        std::vector<float> err(pts.size());
        calcOpticalFlowBlockMatch(L.levels.data(), 1, pts.data(), out.data(), st.data(),
                                  err.data(), pts.size(), params);
        const long long cx = seeded ? 3 : 0, cy = seeded ? -4 : 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            // The minimum over the search, with ties to the first in scan order.
            long long best = -1, bx = 0, by = 0;
            for (long long sy = -3; sy <= 3; ++sy) {
                for (long long sx = -3; sx <= 3; ++sx) {
                    long long c = 0, n = 0;
                    naiveCost(p0, n0, pts[i], params.winWidth, params.winHeight, cx + sx,
                              cy + sy, c, n);
                    if (best < 0 || c < best) {
                        best = c;
                        bx = cx + sx;
                        by = cy + sy;
                    }
                }
            }
            if (st[i] == 0) {
                // Lost only by loss rule 3 under a guess: the minimum's window origin is
                // outside [-win, w) x [-win, h). The guess stays, and err is 0.
                const long long ox =
                    static_cast<long long>(std::floor(pts[i].x + static_cast<float>(bx) - 5.0f));
                const long long oy =
                    static_cast<long long>(std::floor(pts[i].y + static_cast<float>(by) - 4.0f));
                const bool outside = ox < -11 || ox >= w || oy < -9 || oy >= h;
                ++lost;
                wrong += !(seeded && outside && err[i] == 0.0f && out[i].x == pts[i].x + 2.6f &&
                           out[i].y == pts[i].y - 4.4f);
                continue;
            }
            const long long dx = static_cast<long long>(out[i].x - pts[i].x);
            const long long dy = static_cast<long long>(out[i].y - pts[i].y);
            long long cost = 0, pixels = 0;
            naiveCost(p0, n0, pts[i], params.winWidth, params.winHeight, dx, dy, cost, pixels);
            clipped += pixels < params.winWidth * params.winHeight;
            const float expect =
                static_cast<float>(static_cast<double>(cost) / static_cast<double>(pixels));
            wrong += !sameBits(err[i], expect);
            notMin += !(best == cost && bx == dx && by == dy);
        }
    }
    std::printf(" err against the per-pixel count: %zu wrong, %zu not the search's minimum, "
                "%zu clipped windows, %zu lost off the frame\n",
                wrong, notMin, clipped, lost);
    BINCV_CHECK(clipped > 0);
    BINCV_CHECK_EQ(wrong, size_t{0});
    BINCV_CHECK_EQ(notMin, size_t{0});
}

// ---------------------------------------------------------------------------
// 4. The edges of the contract.
// ---------------------------------------------------------------------------
template <typename W>
void contractEdges() {
    const int w = 64, h = 48;
    const BinMat<W> p0 = randomFrame<W>(w, h, 0x8888u);
    const BinMat<W> n0 = shifted(p0, 2, 2);  // even: level 1 is an exact shift too
    const Ladder<W> L(p0, n0, 2);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<Point2f> pts = {{30.0f, 20.0f}, {30.0f, 20.0f}, {30.0f, 20.0f},
                                      {30.0f, 20.0f}, {30.0f, 20.0f}, {1.0f, 1.0f}};
    std::vector<Point2f> guess = {{nan, 20.0f},         {30.0f, inf},
                                  {30.0f + 2e7f, 20.0f}, {1030.0f, -980.0f},
                                  {32.0f, 22.0f},        {3.0f, 3.0f}};
    BlockMatchParams params;
    params.useInitialFlow = true;
    params.winWidth = 9;
    params.winHeight = 9;
    params.subPixel = false;
    std::vector<uint8_t> st(pts.size(), 7);
    std::vector<float> err(pts.size(), -1.0f);
    calcOpticalFlowBlockMatch(L.levels.data(), 2, pts.data(), guess.data(), st.data(), err.data(),
                              pts.size(), params);
    // Non-finite and huge guesses: lost, the guess left in place, err 0.
    BINCV_CHECK_EQ(st[0], uint8_t{0});
    BINCV_CHECK(std::isnan(guess[0].x));
    BINCV_CHECK_EQ(st[1], uint8_t{0});
    BINCV_CHECK(std::isinf(guess[1].y));
    BINCV_CHECK_EQ(st[2], uint8_t{0});
    BINCV_CHECK(guess[2].x == 30.0f + 2e7f);
    BINCV_CHECK(err[0] == 0.0f && err[1] == 0.0f && err[2] == 0.0f);
    // A guess far outside the frame: the search is all in the replicated border, so
    // the point is lost by loss rule 3, the guess left in place, err 0.
    BINCV_CHECK_EQ(st[3], uint8_t{0});
    BINCV_CHECK(guess[3].x == 1030.0f && guess[3].y == -980.0f && err[3] == 0.0f);
    // The true shift, inside and at the corner (a clipped window).
    BINCV_CHECK_EQ(st[4], uint8_t{1});
    BINCV_CHECK(guess[4].x == 32.0f && guess[4].y == 22.0f && err[4] == 0.0f);
    BINCV_CHECK_EQ(st[5], uint8_t{1});
    BINCV_CHECK(guess[5].x == 3.0f && guess[5].y == 3.0f && err[5] == 0.0f);

    // A point that names no pixel is lost, with or without a guess. 2^32 is a coordinate
    // whose window anchor, cut to 32 bits, would land inside the frame.
    const std::vector<Point2f> nowhere = {
        {nan, 20.0f}, {30.0f, -inf}, {4294967296.0f, 20.0f}, {30.0f, -4294967296.0f}};
    for (const bool seeded : {false, true}) {
        params.useInitialFlow = seeded;
        std::vector<Point2f> out(nowhere.size(), Point2f{30.0f, 20.0f});
        std::vector<uint8_t> s(nowhere.size(), 7);
        std::vector<float> e(nowhere.size(), -1.0f);
        calcOpticalFlowBlockMatch(L.levels.data(), 2, nowhere.data(), out.data(), s.data(),
                                  e.data(), nowhere.size(), params);
        for (size_t i = 0; i < nowhere.size(); ++i) {
            BINCV_CHECK_EQ(s[i], uint8_t{0});
            BINCV_CHECK_EQ(e[i], 0.0f);
        }
    }
    params.useInitialFlow = true;

    // No levels: every point lost, every guess kept, every err written.
    std::vector<Point2f> keep = {{5.5f, 6.5f}};
    const Point2f one[1] = {{3.0f, 4.0f}};
    uint8_t s1 = 9;
    float e1 = -1.0f;
    calcOpticalFlowBlockMatch<W>(nullptr, 0, one, keep.data(), &s1, &e1, 1, params);
    BINCV_CHECK_EQ(s1, uint8_t{0});
    BINCV_CHECK(keep[0].x == 5.5f && keep[0].y == 6.5f && e1 == 0.0f);
    params.useInitialFlow = false;
    calcOpticalFlowBlockMatch<W>(nullptr, 0, one, keep.data(), &s1, &e1, 1, params);
    BINCV_CHECK(keep[0].x == 3.0f && keep[0].y == 4.0f);
}

/// Loss rule 3 at its four bounds. On two empty frames every window costs 0, so the
/// search keeps its first candidate, (-R, -R) from the guess, and the answer is known:
/// from (30, 20) with a whole-pixel guess (gx, gy), R = 1 and a 9x9 window, the answer is
/// (29 + gx, 19 + gy) and its window origin (25 + gx, 15 + gy). The rule keeps an origin
/// in [-9, 64) x [-9, 48) on the 64x48 frame.
template <typename W>
void answerLeavesTheFrame() {
    const BinMat<W> empty(64, 48);
    const Ladder<W> L(empty, empty, 1);
    BlockMatchParams params;
    params.useInitialFlow = true;
    params.searchRadius = 1;
    params.winWidth = 9;
    params.winHeight = 9;
    params.subPixel = false;
    // gx = 38 and -34, gy = 32 and -24: origins 63, -9, 47 and -9, the last kept.
    // One more outward on each: lost.
    const int gxs[] = {38, 39, -34, -35, 0, 0, 0, 0};
    const int gys[] = {0, 0, 0, 0, 32, 33, -24, -25};
    const uint8_t expect[] = {1, 0, 1, 0, 1, 0, 1, 0};
    std::vector<Point2f> pts(8, Point2f{30.0f, 20.0f}), guess(8);
    for (size_t i = 0; i < 8; ++i)
        guess[i] = Point2f{30.0f + static_cast<float>(gxs[i]), 20.0f + static_cast<float>(gys[i])};
    const std::vector<Point2f> given = guess;
    std::vector<uint8_t> st(8, 7);
    std::vector<float> err(8, -1.0f);
    calcOpticalFlowBlockMatch(L.levels.data(), 1, pts.data(), guess.data(), st.data(), err.data(),
                              pts.size(), params);
    for (size_t i = 0; i < 8; ++i) {
        BINCV_CHECK_EQ(st[i], expect[i]);
        BINCV_CHECK(err[i] == 0.0f);
        const Point2f want = expect[i] ? Point2f{29.0f + static_cast<float>(gxs[i]),
                                                 19.0f + static_cast<float>(gys[i])}
                                       : given[i];
        BINCV_CHECK(guess[i].x == want.x && guess[i].y == want.y);
    }
}

} // namespace

BINCV_TEST(BlockMatch, ExistingCallersUnchanged_uint8_t) { existingCallersUnchanged<uint8_t>(); }
BINCV_TEST(BlockMatch, ExistingCallersUnchanged_uint16_t) { existingCallersUnchanged<uint16_t>(); }
BINCV_TEST(BlockMatch, ExistingCallersUnchanged_uint32_t) { existingCallersUnchanged<uint32_t>(); }
BINCV_TEST(BlockMatch, ExistingCallersUnchanged_uint64_t) { existingCallersUnchanged<uint64_t>(); }
BINCV_TEST(BlockMatch, GuessReachesPastTheRadius_uint32_t) { guessReachesPastTheRadius<uint32_t>(); }
BINCV_TEST(BlockMatch, GuessReachesPastTheRadius_uint64_t) { guessReachesPastTheRadius<uint64_t>(); }
BINCV_TEST(BlockMatch, ErrIsTheWindowCost_uint8_t) { errIsTheWindowCost<uint8_t>(); }
BINCV_TEST(BlockMatch, ErrIsTheWindowCost_uint32_t) { errIsTheWindowCost<uint32_t>(); }
BINCV_TEST(BlockMatch, ErrIsTheWindowCost_uint64_t) { errIsTheWindowCost<uint64_t>(); }
BINCV_TEST(BlockMatch, ContractEdges_uint32_t) { contractEdges<uint32_t>(); }
BINCV_TEST(BlockMatch, ContractEdges_uint64_t) { contractEdges<uint64_t>(); }
BINCV_TEST(BlockMatch, AnswerLeavesTheFrame_uint32_t) { answerLeavesTheFrame<uint32_t>(); }
BINCV_TEST(BlockMatch, AnswerLeavesTheFrame_uint64_t) { answerLeavesTheFrame<uint64_t>(); }
BINCV_TEST(BlockMatch, FlagOffMatchesTheKernelBefore_uint8_t) {
    flagOffMatchesTheKernelBefore<uint8_t>();
}
BINCV_TEST(BlockMatch, FlagOffMatchesTheKernelBefore_uint16_t) {
    flagOffMatchesTheKernelBefore<uint16_t>();
}
BINCV_TEST(BlockMatch, FlagOffMatchesTheKernelBefore_uint32_t) {
    flagOffMatchesTheKernelBefore<uint32_t>();
}
BINCV_TEST(BlockMatch, FlagOffMatchesTheKernelBefore_uint64_t) {
    flagOffMatchesTheKernelBefore<uint64_t>();
}

BINCV_TEST(BlockMatch, GuessRoundsHalvesAwayFromZero) {
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(2.4f), 2LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(2.5f), 3LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(-2.5f), -3LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(-2.4f), -2LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(-0.4f), 0LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(0.0f), 0LL);
    // Where `floor(v + 0.5f)` rounds in the add: the float just below one half, and an
    // odd integer past 2^23, where the add's result is not representable.
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(0.49999997f), 0LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(-0.49999997f), 0LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(8388609.0f), 8388609LL);
    BINCV_CHECK_EQ(impl::roundHalfAwayToLL(-8388609.0f), -8388609LL);
}

BINCV_TEST_MAIN("test_blockmatch")
