// lk_arith_accuracy.cpp -- Lucas–Kanade's Float and Fixed forms (LKParams::arithmetic)
// against the Double form, on the points a real tracker tracks.
//
// WHAT IT ANSWERS. Whether a core without a double FPU can track with `float` or with
// integers instead of `double` and get the same answers, in the only sense the Double
// form's answer is defined: the iterations stop once a step is under `epsilon` (0.03 px),
// so a point's Double position is determined to about that much and no better.
//
// THE POINTS. The assembled tracker (frontend_pipeline.hpp, the source the board runs)
// runs the sequence in the Double form with its derivatives made on demand and the
// 1/2/2/2 ladder -- binVIO's configuration. At every `stride`-th frame pair, right after
// its own Lucas–Kanade, the same points are tracked again on the same levels: by the
// Float form, by the Fixed form, and by a CONTROL -- the Double form with every point
// moved 2^-12 px right and down (four units in the last place of a float coordinate
// between 512 and 1024 px), the shift taken back off the answer. The control prices
// how often the Double form itself changes its answer for a change of its input far
// below anything a camera resolves.
//
// A DIFFERENT ANSWER is a point whose status differs from the Double form's, or that
// both tracked and whose two positions are more than `epsilon` apart.
//
// THE RULE, written before any of this was run:
//   A form passes if, at both resolutions of the reference sequence (EuRoC V1_02 at
//   752x480 and at 376x240), its count of different answers is no larger than the
//   control's. The distances' distribution, the status changes by direction and the
//   host time are reported and decide nothing (the host is not the target; the
//   board times the forms, targets/stm32h753/README.md section 9).
//
// Usage: lk_arith_accuracy <blob.bsq> [frames] [--stride N] [--eps PX] [--list]
//   stride default 5; eps, every form's `epsilon` and the distance a different answer
//   needs, default LKParams' (0.03 px). The rule above is judged at the default.
//   --list prints every different answer -- its frame, its index among the frame's
//   points, where it started and where each form put it -- so one can be traced.
// No OpenCV: frames come from a BSQ1 blob (scripts/make_sequence_blob.py).

// The Float and Fixed forms are compiled by default only where there is no double FPU;
// this program runs them wherever it is built.
#ifndef BINCV_LK_NARROW_FORMS
#define BINCV_LK_NARROW_FORMS 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "frontend_pipeline.hpp"

#include "bincv/io/sequence.hpp"

namespace {

using W = uint32_t;
using bincv::LKArithmetic;
using bincv::Point2f;

struct NanoClock {
    uint64_t operator()() const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    }
};

/// The control's shift: 2^-12 px, exact in a float coordinate below 2048 px.
constexpr float kShift = 1.0f / 4096.0f;

struct Arm {
    Arm(const char* n, LKArithmetic a, bool s) : name(n), arithmetic(a), shifted(s) {}
    const char* name;
    LKArithmetic arithmetic;
    bool shifted;               ///< the control
    size_t points = 0;
    size_t lostOnlyHere = 0;    ///< Double tracked it, this did not
    size_t trackedOnlyHere = 0; ///< this tracked it, Double did not
    size_t beyondEps = 0;       ///< both tracked, farther apart than epsilon
    size_t bitIdentical = 0;    ///< both tracked, the same floats
    std::vector<float> dist;    ///< both tracked: the distance, px
    uint64_t ns = 0;

    size_t different() const { return lostOnlyHere + trackedOnlyHere + beyondEps; }
};

double quantile(std::vector<float>& v, double q) {
    if (v.empty()) return 0.0;
    const size_t i = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i), v.end());
    return static_cast<double>(v[i]);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: lk_arith_accuracy <blob.bsq> [frames] [--stride N] [--eps PX] [--list]\n");
        return 2;
    }
    size_t maxFrames = 0, stride = 5;
    bool list = false;
    bincv::LKParams lkDouble;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stride") == 0 && i + 1 < argc) {
            stride = static_cast<size_t>(std::atol(argv[++i]));
        } else if (std::strcmp(argv[i], "--list") == 0) {
            list = true;
        } else if (std::strcmp(argv[i], "--eps") == 0 && i + 1 < argc) {
            lkDouble.epsilon = static_cast<float>(std::atof(argv[++i]));
        } else {
            maxFrames = static_cast<size_t>(std::atol(argv[i]));
        }
    }
    if (stride == 0) stride = 1;

    std::FILE* in = std::fopen(argv[1], "rb");
    if (!in) {
        std::printf("cannot open %s\n", argv[1]);
        return 2;
    }
    uint8_t head[bincv::kSequenceHeaderBytes];
    if (std::fread(head, 1, sizeof head, in) != sizeof head) {
        std::printf("short read on the header\n");
        return 2;
    }
    const bincv::SequenceHeader sh = bincv::readSequenceHeader(head, sizeof head);
    if (!sh.valid || sh.mode != bincv::kSequenceMode8Bit) {
        std::printf("not an 8-bit BSQ1 blob\n");
        return 2;
    }
    size_t frames = sh.frameCount;
    if (maxFrames && maxFrames < frames) frames = maxFrames;

    const bincv::GoodFeaturesParams gftt;
    const frontend::Layout<W> L(sh.width, sh.height, 8192,
                                static_cast<size_t>(gftt.maxCorners), true);
    std::vector<uint8_t> frame(L.w * L.h), sensor(L.sensorScratchBytes());
    std::vector<W> pyrA(L.pyramidWords()), pyrB(L.pyramidWords()), deriv(L.derivativeWords() + 1),
        gradient(L.gradientWords());
    std::vector<float> ring(L.ringFloats());
    std::vector<bincv::CornerCandidate> pool(L.poolCapacity);
    std::vector<bincv::Corner> corners(L.maxTracks);
    std::vector<Point2f> points(L.maxTracks), tracked(L.maxTracks);
    std::vector<uint8_t> status(L.maxTracks);
    std::vector<int> age(L.maxTracks);
    frontend::Memory<W> mem;
    mem.sensor = sensor.data();
    mem.pyramidA = pyrA.data();
    mem.pyramidB = pyrB.data();
    mem.derivatives = deriv.data();
    mem.gradientRows = gradient.data();
    mem.ring = ring.data();
    mem.pool = pool.data();
    mem.corners = corners.data();
    mem.points = points.data();
    mem.tracked = tracked.data();
    mem.status = status.data();
    mem.age = age.data();
    frontend::Tracker<W, NanoClock, true, false> tr(L, mem, NanoClock{}, nullptr, nullptr);
    tr.clear();

    const double eps = static_cast<double>(lkDouble.epsilon);
    Arm arms[] = {{"Float", LKArithmetic::Float, false},
                  {"Fixed", LKArithmetic::Fixed, false},
                  {"control: Double, input +2^-12 px", LKArithmetic::Double, true}};
    uint64_t doubleNs = 0;
    size_t pairs = 0;
    std::vector<Point2f> from(L.maxTracks), out(L.maxTracks);
    std::vector<uint8_t> st(L.maxTracks);

    for (size_t f = 0; f < frames; ++f) {
        if (std::fread(frame.data(), 1, frame.size(), in) != frame.size()) {
            std::printf("short read at frame %zu\n", f);
            return 2;
        }
        tr.beginFrame();
        for (size_t y = 0; y < L.h; ++y) tr.pushRows(frame.data() + y * L.w, 1, L.w);
        if (f == 0) {
            tr.seed();
            continue;
        }
        const bool probeThis = (f % stride) == 0;
        tr.step(gftt, lkDouble,
                [&](const auto& levels, const Point2f* pts, const Point2f* dbl,
                    const uint8_t* dblStatus, size_t n) {
                    if (!probeThis || n == 0) return;
                    ++pairs;
                    {
                        // The Double form's time on the same call, for scale.
                        const uint64_t t0 = NanoClock{}();
                        bincv::calcOpticalFlowPyrLK(levels, pts, out.data(), st.data(), nullptr,
                                                    n, lkDouble);
                        doubleNs += NanoClock{}() - t0;
                    }
                    for (Arm& a : arms) {
                        bincv::LKParams lk = lkDouble;
                        lk.arithmetic = a.arithmetic;
                        for (size_t i = 0; i < n; ++i) {
                            from[i] = pts[i];
                            if (a.shifted) {
                                from[i].x += kShift;
                                from[i].y += kShift;
                            }
                        }
                        const uint64_t t0 = NanoClock{}();
                        bincv::calcOpticalFlowPyrLK(levels, from.data(), out.data(), st.data(),
                                                    nullptr, n, lk);
                        a.ns += NanoClock{}() - t0;
                        for (size_t i = 0; i < n; ++i) {
                            ++a.points;
                            const bool d = dblStatus[i] != 0, h = st[i] != 0;
                            if (d && !h) ++a.lostOnlyHere;
                            if (!d && h) ++a.trackedOnlyHere;
                            const auto show = [&](double e) {
                                if (!list) return;
                                std::printf("different: %s frame %zu point %zu from (%.9g, %.9g) "
                                            "Double %d (%.9g, %.9g) here %d (%.9g, %.9g) %.4g px\n",
                                            a.name, f, i, static_cast<double>(pts[i].x),
                                            static_cast<double>(pts[i].y), d ? 1 : 0,
                                            static_cast<double>(dbl[i].x),
                                            static_cast<double>(dbl[i].y), h ? 1 : 0,
                                            static_cast<double>(out[i].x),
                                            static_cast<double>(out[i].y), e);
                            };
                            if (d != h) show(0.0);
                            if (!(d && h)) continue;
                            const double x = static_cast<double>(out[i].x) - (a.shifted ? kShift : 0.0);
                            const double y = static_cast<double>(out[i].y) - (a.shifted ? kShift : 0.0);
                            const double ex = x - static_cast<double>(dbl[i].x);
                            const double ey = y - static_cast<double>(dbl[i].y);
                            const double e = std::sqrt(ex * ex + ey * ey);
                            a.dist.push_back(static_cast<float>(e));
                            if (e > eps) {
                                ++a.beyondEps;
                                show(e);
                            }
                            if (!a.shifted && std::memcmp(&out[i], &dbl[i], sizeof(Point2f)) == 0)
                                ++a.bitIdentical;
                        }
                    }
                });
    }
    std::fclose(in);

    std::printf("=== LK forms against Double: %zux%zu, %zu frames, every %zu-th pair: %zu pairs, "
                "%zu points ===\n",
                sh.width, sh.height, frames, stride, pairs, arms[0].points);
    std::printf("different answer: status differs, or both tracked and > %.3f px apart\n\n", eps);
    std::printf("%-34s %9s %9s %9s %9s %10s %10s %10s %10s %10s %8s\n", "form", "different",
                "lost", "gained", ">eps", "identical", "median px", "p99 px", "p99.9 px",
                "max px", "host x");
    for (Arm& a : arms) {
        const double med = quantile(a.dist, 0.5), p99 = quantile(a.dist, 0.99),
                     p999 = quantile(a.dist, 0.999);
        const double mx = a.dist.empty() ? 0.0 : static_cast<double>(*std::max_element(a.dist.begin(), a.dist.end()));
        std::printf("%-34s %9zu %9zu %9zu %9zu %10zu %10.2e %10.2e %10.2e %10.2e %8.2f\n", a.name,
                    a.different(), a.lostOnlyHere, a.trackedOnlyHere, a.beyondEps, a.bitIdentical,
                    med, p99, p999, mx,
                    static_cast<double>(a.ns) / static_cast<double>(doubleNs ? doubleNs : 1));
    }
    const Arm& control = arms[2];
    std::printf("\nrule: different answers no more than the control's (%zu)\n", control.different());
    for (int k = 0; k < 2; ++k) {
        std::printf("  %s: %zu -> %s\n", arms[k].name, arms[k].different(),
                    arms[k].different() <= control.different() ? "PASS" : "FAIL");
    }
    return 0;
}
