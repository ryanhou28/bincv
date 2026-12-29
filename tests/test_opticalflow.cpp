// Hybrid Lucas-Kanade keypoint tracking -- ops/opticalFlow.hpp.
//
// WHAT THIS SUITE HAS TO STAND BEHIND, GIVEN THAT NOTHING HERE IS BIT-EXACT
// AGAINST ANYTHING
//
// The operation is API TIER 2 and there is no denominator to be exact against.
// `cv::calcOpticalFlowPyrLK` warps and interpolates BOTH windows over CV_8U
// content; this one anchors the previous window on the integer grid and carries
// the whole subpixel displacement on the next-frame side, over 1-bit content
// (ops/opticalFlow.hpp, deviation (i)). An exact comparison is not available even
// in principle. Four independent things stand in its place.
//
// 1. GROUND TRUTH, NOT ANOTHER ESTIMATOR. Every accuracy case is a SYNTHETIC
// WARP of a CONTINUOUS field: `frame1(z) = [f(A^-1 z) > 0]` where `frame0(z)
// = [f(z) > 0]`. The displacement of every point is then EXACTLY `A z - z`,
// analytically, with no resampling anywhere -- the binarization is applied to
// the warped continuous field rather than to a resampled binary image, which
// is the only way to warp binary content without inventing information. The
// harness was written before the tracker was pointed at it.
// 2. AN INDEPENDENT PER-PIXEL FLOAT IMPLEMENTATION of the same documented
// algorithm, sharing no code with the kernel: it reads `dx.at` / `dy.at`
// one pixel at a time, bilinearly interpolates the next frame one pixel at a
// time in `double`, and accumulates `xx/yy/xy` and `b1/b2` with multiplies.
// That is the formulation the popcount identity of ops/opticalFlow.hpp is
// asserted to REPLACE, so agreement between the two is the whole
// bit-parallel claim -- checked both at the level of one residual (tight, at
// many offsets) and at the level of a whole tracked frame.
// 3. WORD-TYPE INVARIANCE. The same logical frames at uint8_t, uint16_t,
// uint32_t and uint64_t must give BIT-IDENTICAL flow. Every quantity inside
// is an exact integer count or a double derived from one, so any difference
// is a word-boundary bug -- and the cross-word tap shift is where such a bug
// would live.
// 4. THE LOSS RULES, driven to fire. A blank frame, a window off the edge, an
// estimate that walks out of range.
//
// ===========================================================================
// THE TOLERANCE, STATED BEFORE ANY ERROR WAS MEASURED, WITH ITS DERIVATION
// ===========================================================================
// A tolerance chosen after seeing the errors is not a tolerance. These four
// numbers come from properties of the REPRESENTATION, not from a run:
//
// T1. RMS endpoint error <= 0.25 px.
// A binarized frame locates each edge crossing to within +/-0.5 px -- that
// is the quantization step of a 1-bit representation, and no estimator
// reading only binarized content can do better on a SINGLE crossing. A 31x31
// window on textured content contains many crossings at many orientations,
// and the least-squares fit averages them, so the aggregate error must beat
// the single-crossing bound. A factor of two is the modest form of that
// claim: it asserts an effective count of only four independent crossings
// per window.
// T2. Maximum endpoint error <= 1.0 px.
// ONE WHOLE PIXEL OF THE GRID THE ESTIMATE IS READ OFF. The same +/-0.5 px
// per-axis localization bound as T1, doubled: T1 says the AGGREGATE must
// beat the single-crossing bound by a factor of two, T2 says no SINGLE point
// may miss it by more than a factor of two. A point worse than one whole
// pixel is not a noisy estimate of the right displacement, it is a different
// displacement.
// The derivation rests on the representation alone, not on a comparison with an
// integer-only census/Hamming matcher: such a matcher returns `round(d)`, not
// `floor(d)`, so its error is `min(q, 1-q) <= 0.5` per axis rather than 1.0, and
// binCV contains no such matcher to have measured in any case.
// T3. At least 80% of eligible points tracked, AND NO TRACKED POINT MAY BE
// STUCK. `status == 1` is not evidence of tracking on its own: on the real
// frame every one of 102 points comes back tracked, including ones that
// returned EXACTLY their input position while ground truth moved by 1.4 px.
// A point is STUCK when ground truth moved it by at least 0.5 px -- the
// 1-bit localization bound, i.e. a motion the representation can resolve at
// all -- and the tracker reports a total displacement no larger than
// `lk_term_criteria_eps` (0.03 px), the step size at which the iteration
// declares itself converged. Such a point never moved; counting it as
// tracked is what made an 80% rule vacuous.
// T4. THE CRITERION THAT SEPARATES THIS OPERATION FROM AN INTEGER-GRID ONE. A
// tracker whose displacements are whole pixels can only return the nearest
// integer, so on a translation with fractional part `q` its endpoint error
// is `min(q, 1-q)` per axis by construction -- 0.25 at q = 0.25, 0.50 at
// q = 0.50, 0.25 at q = 0.75. The RMS error here must be strictly below
// that, otherwise the subpixel machinery -- which is the entire cost of
// route (b) -- has bought nothing. This is a property of the integer grid,
// derived, and NOT a measurement of route (a): no census/Hamming matcher is
// implemented or run here.
//
// AND ONE ALLOWANCE, ALSO DERIVED RATHER THAN FITTED. LK's model is a pure
// translation of the window. Under a rotation `theta` or a scale `s` the true
// displacement varies ACROSS the window, by up to `halfWin * theta` and
// `halfWin * |s - 1|` respectively at the window's corners. That is model error,
// not estimator error, and it is added to T1 and T2 for those two cases only.
// At 31x31 and 1 degree it is 0.26 px; at 31x31 and 1.02x it is 0.30 px.
//
// ELIGIBILITY, ALSO FIXED IN ADVANCE. A point is eligible when its 31x31 window
// AND its ground-truth destination window both lie fully inside the frame. Near
// the border the two frames do not contain the same content -- material enters
// and leaves -- so "ground truth" there is not ground truth. The reference fills
// that region by reflecting the frame into a padded copy, which is not ground
// truth either; ops/opticalFlow.hpp declines the padded copy (deviation (ii)).
//
// ===========================================================================
// THE FOOTPRINT CASE
// ===========================================================================
// `Flow.PipelineFootprint_640x480` is the number the project's memory claim
// rests on: peak working set of denoise -> pyramid -> derivative ->
// corner -> track, at 640x480, broken down by stage, with every allocation
// counted rather than estimated. predicts the float response map dominates.
// The case prints the table and pins the dominant term, so a future change that
// moves it fails here rather than in a report nobody re-ran.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#ifdef BINCV_WITH_OPENCV
#include <filesystem>

#include <opencv2/opencv.hpp>
#endif

#include "bincv/binMat.hpp"
#include "bincv/core/types.hpp"
#include "bincv/ops/corner.hpp"
#include "bincv/ops/covariance.hpp"
#include "bincv/ops/denoise.hpp"
#include "bincv/ops/derivative.hpp"
#include "bincv/ops/blockMatch.hpp"
#include "bincv/ops/opticalFlow.hpp"
#include "bincv/ops/opticalFlowOnDemand.hpp"
#include "bincv/ops/pyramid.hpp"
#include "bincv/quantMat.hpp"
#include "test_util.hpp"

// ---------------------------------------------------------------------------
// The allocation counter, in the idiom tests/test_storage.cpp established and
// tests/test_corner.cpp reuses -- the C++17 OVER-ALIGNED forms included, which a
// counter replacing only the plain pair cannot see.
// ---------------------------------------------------------------------------
namespace {
std::size_t g_newCount = 0;
// LIVE BYTES AND THEIR HIGH-WATER MARK, not just a call count. A counter of
// `operator new` CALLS cannot say what a stage's peak is, and a table that adds up
// the buffers its author listed cannot be moved by a buffer nobody listed --
// including one acquired inside a kernel. These two
// make the total a READING: every allocation adds its REQUESTED size, every free
// subtracts it, and `g_peakBytes` records the largest live total since it was last
// armed. The requested size is recoverable at free time because every block
// carries a header (below), which is why this replaces the plain `malloc` form.
std::size_t g_liveBytes = 0;
std::size_t g_peakBytes = 0;

// {requested bytes, base pointer} written immediately below the returned address.
// 16 B on a 64-bit target, and every block is therefore allocated with alignment
// at least that, so the header never breaks the alignment the caller asked for.
constexpr std::size_t kAllocHeader = 2 * sizeof(void*);

void* countedAllocateAligned(std::size_t bytes, std::size_t alignment) {
    ++g_newCount;
    if (bytes > static_cast<std::size_t>(PTRDIFF_MAX)) std::abort();
    if (alignment < kAllocHeader) alignment = kAllocHeader;
    const std::size_t wanted = (bytes == 0) ? 1 : bytes;
    const std::size_t rounded = ((wanted + alignment - 1) / alignment) * alignment;
    // `::aligned_alloc`, not `std::aligned_alloc`: newlib declares it in the global
    // namespace and does not pull it into `std`, so the qualified spelling fails to
    // compile for arm-none-eabi. Both name the same function everywhere else.
    void* base = ::aligned_alloc(alignment, rounded + alignment);
    if (base == nullptr) std::abort();
    char* ret = static_cast<char*>(base) + alignment;
    std::memcpy(ret - sizeof(void*), &base, sizeof(void*));
    std::memcpy(ret - kAllocHeader, &wanted, sizeof(std::size_t));
    g_liveBytes += wanted;
    if (g_liveBytes > g_peakBytes) g_peakBytes = g_liveBytes;
    return ret;
}

void* countedAllocate(std::size_t bytes) {
    return countedAllocateAligned(bytes, alignof(std::max_align_t));
}

void countedFree(void* p) noexcept {
    if (p == nullptr) return;
    char* ret = static_cast<char*>(p);
    void* base = nullptr;
    std::size_t wanted = 0;
    std::memcpy(&base, ret - sizeof(void*), sizeof(void*));
    std::memcpy(&wanted, ret - kAllocHeader, sizeof(std::size_t));
    g_liveBytes -= wanted;
    std::free(base);
}

/// @brief Arm the high-water mark at the current live total.
void armPeak() { g_peakBytes = g_liveBytes; }
} // namespace

void* operator new(std::size_t bytes)   { return countedAllocate(bytes); }
void* operator new[](std::size_t bytes) { return countedAllocate(bytes); }
void operator delete(void* p) noexcept                { countedFree(p); }
void operator delete[](void* p) noexcept              { countedFree(p); }
void operator delete(void* p, std::size_t) noexcept   { countedFree(p); }
void operator delete[](void* p, std::size_t) noexcept { countedFree(p); }

void* operator new(std::size_t bytes, std::align_val_t a) {
    return countedAllocateAligned(bytes, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t bytes, std::align_val_t a) {
    return countedAllocateAligned(bytes, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept                { countedFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept              { countedFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept   { countedFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { countedFree(p); }

namespace {

using bincv::BinMat;
using bincv::Corner;
using bincv::CornerResult;
using bincv::GoodFeaturesParams;
using bincv::LKLevel;
using bincv::LKParams;
using bincv::Point2f;
using bincv::Rect;
using bincv::ResponseMap;
using bincv::TernaryMat;

// ---------------------------------------------------------------------------
// THE TOLERANCE. Named here, once, so that no case can quietly use a different
// one. See the derivation at the top of the file.
// ---------------------------------------------------------------------------
constexpr double kRmsTolerance = 0.25;     ///< T1, pixels
constexpr double kMaxTolerance = 1.00;     ///< T2, pixels
constexpr double kMinTrackedFraction = 0.80;  ///< T3
/// The per-iteration arithmetic `runPoints` tracks with: `Double`, what ships, except
/// where a case sets another to hold it to the same tolerances.
bincv::LKArithmetic gArithmetic = bincv::LKArithmetic::Double;
/// T3's second half. Ground truth moved by at least this much -- the 1-bit
/// localization bound, the smallest motion the representation resolves at all...
constexpr double kTruthMoved = 0.50;
///...and the tracker moved by no more than this: `lk_term_criteria_eps`, the step
/// at which the iteration calls itself converged. Both derived, neither fitted.
constexpr double kStuckFlow = 0.03;

// ---------------------------------------------------------------------------
// THE GROUND-TRUTH WARP HARNESS
//
// A continuous scalar field, sampled through the INVERSE warp and thresholded.
// Nothing is resampled and nothing is interpolated: `frame1` is the binarization
// of the warped field, not a warp of the binarization. Ground truth is therefore
// the warp's own arithmetic, exact to double precision.
// ---------------------------------------------------------------------------

/// @brief The texture. Four incommensurate terms at four orientations, so that
/// the binarized level set has edge crossings at many angles and the 2x2
/// covariance is well conditioned somewhere -- which is what makes a
/// corner detector produce points at all.
double field(double x, double y) {
    return std::sin(x / 7.3 + 0.4) * std::cos(y / 5.1)
         + 0.6 * std::sin((x + y) / 11.7)
         + 0.5 * std::cos((x - 2.0 * y) / 9.3)
         + 0.4 * std::sin(x / 3.1) * std::sin(y / 3.7);
}

/// @brief An affine warp about a center: `A (z - c) + c + t`.
struct Warp {
    double m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
    double tx = 0.0, ty = 0.0;
    double cx = 0.0, cy = 0.0;

    void forward(double x, double y, double& ox, double& oy) const {
        const double dx = x - cx, dy = y - cy;
        ox = m00 * dx + m01 * dy + cx + tx;
        oy = m10 * dx + m11 * dy + cy + ty;
    }
    /// @note The inverse is written out rather than solved numerically: a 2x2
    /// inverse is four lines and a numerical solve would make the ground
    /// truth depend on a solver's accuracy.
    void inverse(double x, double y, double& ox, double& oy) const {
        const double det = m00 * m11 - m01 * m10;
        const double i00 =  m11 / det, i01 = -m01 / det;
        const double i10 = -m10 / det, i11 =  m00 / det;
        const double dx = x - cx - tx, dy = y - cy - ty;
        ox = i00 * dx + i01 * dy + cx;
        oy = i10 * dx + i11 * dy + cy;
    }
};

Warp translation(double tx, double ty) {
    Warp w; w.tx = tx; w.ty = ty; return w;
}
Warp rotation(double degrees, double cx, double cy) {
    Warp w;
    const double r = degrees * 3.14159265358979323846 / 180.0;
    w.m00 = std::cos(r); w.m01 = -std::sin(r);
    w.m10 = std::sin(r); w.m11 =  std::cos(r);
    w.cx = cx; w.cy = cy;
    return w;
}
Warp scaling(double s, double cx, double cy) {
    Warp w; w.m00 = s; w.m11 = s; w.cx = cx; w.cy = cy; return w;
}

/// @brief `dst(z) = [field(warp^-1 z) > 0]`.
template <typename WordType>
void renderWarped(BinMat<WordType>& dst, const Warp& warp) {
    for (int y = 0; y < dst.rows(); ++y) {
        for (int x = 0; x < dst.cols(); ++x) {
            double sx = 0.0, sy = 0.0;
            warp.inverse(static_cast<double>(x), static_cast<double>(y), sx, sy);
            dst.set(y, x, field(sx, sy) > 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// The pyramid bundle the tracker takes. Every level is ONE bit deep, because the
// popcount covariance is exact only for a ternary derivative
// (ops/opticalFlow.hpp, deviation (v)).
// ---------------------------------------------------------------------------
template <typename WordType>
struct Pipeline {
    std::vector<BinMat<WordType>> prev, next;
    std::vector<TernaryMat<WordType>> dx, dy;
    std::vector<LKLevel<WordType>> levels;

    Pipeline(int width, int height, int levelCount) {
        int w = width, h = height;
        for (int i = 0; i < levelCount; ++i) {
            prev.emplace_back(w, h);
            next.emplace_back(w, h);
            dx.emplace_back(w, h);
            dy.emplace_back(w, h);
            w = static_cast<int>(bincv::pyrDownWidth(static_cast<size_t>(w)));
            h = static_cast<int>(bincv::pyrDownHeight(static_cast<size_t>(h)));
        }
    }

    /// @brief The two KERNEL stages: pyrDown down both ladders, then the ternary
    /// derivative of every previous level. Allocates nothing.
    void runKernels() {
        for (size_t i = 1; i < prev.size(); ++i) {
            bincv::pyrDownBox<1, 1, WordType>(prev[i - 1], prev[i]);
            bincv::pyrDownBox<1, 1, WordType>(next[i - 1], next[i]);
        }
        for (size_t i = 0; i < prev.size(); ++i) {
            bincv::derivativeX(prev[i], dx[i]);
            bincv::derivativeY(prev[i], dy[i]);
        }
    }

    /// @brief Names the planes into the view bundles. The vector is the TEST's,
    /// not a kernel buffer -- kept out of runKernels so that the
    /// allocation count around the kernels is a reading of the kernels.
    void bindLevels() {
        levels.clear();
        levels.reserve(prev.size());
        for (size_t i = 0; i < prev.size(); ++i) {
            levels.push_back(bincv::lkLevel(prev[i], next[i], dx[i], dy[i]));
        }
    }

    /// @brief Everything downstream of level 0 of both frames.
    void build() {
        runKernels();
        bindLevels();
    }
};

// ---------------------------------------------------------------------------
// THE INDEPENDENT PER-PIXEL FLOAT IMPLEMENTATION
//
// The formulation ops/opticalFlow.hpp's popcount identity replaces: one multiply
// and one bilinear interpolation per pixel per iteration, accumulated in double.
// It shares no code with the kernel -- not the covariance, not the residual, not
// the tap extraction. It reproduces the same DOCUMENTED algorithm (integer-anchored
// previous window, clipped window, replicated next-frame taps, the same
// termination rules), because the point is to check the arithmetic, not to
// re-derive the design.
// ---------------------------------------------------------------------------

template <typename WordType>
double refPixel(const BinMat<WordType>& m, long long x, long long y) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= m.cols()) x = m.cols() - 1;
    if (y >= m.rows()) y = m.rows() - 1;
    return m.at(static_cast<int>(y), static_cast<int>(x)) ? 1.0 : 0.0;
}

template <typename WordType>
double refBilinear(const BinMat<WordType>& m, double x, double y) {
    const long long ix = static_cast<long long>(std::floor(x));
    const long long iy = static_cast<long long>(std::floor(y));
    const double a = x - static_cast<double>(ix);
    const double b = y - static_cast<double>(iy);
    return (1.0 - a) * (1.0 - b) * refPixel(m, ix, iy)
         + a * (1.0 - b) * refPixel(m, ix + 1, iy)
         + (1.0 - a) * b * refPixel(m, ix, iy + 1)
         + a * b * refPixel(m, ix + 1, iy + 1);
}

/// @brief The window's clipped pixel extent, computed independently of
/// impl::clipRegion.
struct Extent { long long x0, x1, y0, y1; };

Extent refClip(long long ax, long long ay, int winW, int winH, long long width,
               long long height) {
    Extent e;
    e.x0 = std::max<long long>(ax, 0);
    e.y0 = std::max<long long>(ay, 0);
    e.x1 = std::min<long long>(ax + winW, width);
    e.y1 = std::min<long long>(ay + winH, height);
    return e;
}

/// @brief `b1`, `b2` by per-pixel multiply-accumulate.
template <typename WordType>
void refResidual(const BinMat<WordType>& prev, const BinMat<WordType>& next,
                 const TernaryMat<WordType>& dx, const TernaryMat<WordType>& dy,
                 const Extent& e, double offX, double offY, double& b1, double& b2) {
    b1 = 0.0;
    b2 = 0.0;
    for (long long y = e.y0; y < e.y1; ++y) {
        for (long long x = e.x0; x < e.x1; ++x) {
            const double gx = static_cast<double>(dx.at(static_cast<int>(y), static_cast<int>(x)));
            const double gy = static_cast<double>(dy.at(static_cast<int>(y), static_cast<int>(x)));
            if (gx == 0.0 && gy == 0.0) continue;
            const double jv = refBilinear(next, static_cast<double>(x) + offX,
                                          static_cast<double>(y) + offY);
            const double iv = prev.at(static_cast<int>(y), static_cast<int>(x)) ? 1.0 : 0.0;
            const double diff = jv - iv;
            b1 += diff * gx;
            b2 += diff * gy;
        }
    }
}

/// @brief `mean |J(z + off) - I(z)|` over the clipped window, per pixel, in double.
/// @note The quantity `impl::windowMeanAbsDiff` computes from popcounts. Written
/// here as the multiply-free definition -- one bilinear interpolation and
/// one absolute value per pixel -- so that the collapse
/// `|Jinterp - I| = I + (1 - 2I)*Jinterp` is checked rather than asserted.
template <typename WordType>
double refMeanAbsDiff(const BinMat<WordType>& prev, const BinMat<WordType>& next, const Extent& e,
                      double offX, double offY) {
    double sum = 0.0;
    size_t n = 0;
    for (long long y = e.y0; y < e.y1; ++y) {
        for (long long x = e.x0; x < e.x1; ++x) {
            const double jv = refBilinear(next, static_cast<double>(x) + offX,
                                          static_cast<double>(y) + offY);
            const double iv = prev.at(static_cast<int>(y), static_cast<int>(x)) ? 1.0 : 0.0;
            sum += std::fabs(jv - iv);
            ++n;
        }
    }
    return (n > 0) ? sum / static_cast<double>(n) : 0.0;
}

/// @brief How many of `levelCount` levels the tracker will actually use, by the
/// reference's own rule: a level at or below the window size ends the
/// pyramid (ops/opticalFlow.hpp, deviation (vi)). Computed here from the
/// level DIMENSIONS, independently of the kernel's own loop.
template <typename WordType>
size_t usableLevelCount(const Pipeline<WordType>& fe, int winW, int winH) {
    size_t n = 1;
    while (n < fe.prev.size() && fe.prev[n].cols() > winW && fe.prev[n].rows() > winH) ++n;
    return n;
}

/// @brief The whole tracker, per pixel, in double.
template <typename WordType>
void refTrack(const Pipeline<WordType>& fe, const std::vector<Point2f>& prevPts,
              std::vector<Point2f>& nextPts, std::vector<uint8_t>& status,
              const LKParams& params) {
    const size_t n = prevPts.size();
    nextPts.assign(n, Point2f{});
    status.assign(n, uint8_t{1});
    const int winW = params.winWidth, winH = params.winHeight;
    const float halfX = static_cast<float>(winW - 1) * 0.5f;
    const float halfY = static_cast<float>(winH - 1) * 0.5f;
    const double eps2 = static_cast<double>(params.epsilon) * static_cast<double>(params.epsilon);
    // Deviation (vi), reproduced independently: levels at or below the window are
    // not used. Derived from the level sizes here, not read off the kernel.
    const size_t levelCount = usableLevelCount(fe, winW, winH);

    for (size_t li = levelCount; li-- > 0;) {
        const BinMat<WordType>& P = fe.prev[li];
        const BinMat<WordType>& N = fe.next[li];
        const TernaryMat<WordType>& DX = fe.dx[li];
        const TernaryMat<WordType>& DY = fe.dy[li];
        const float scale = 1.0f / static_cast<float>(1u << li);
        const bool coarsest = (li + 1 == levelCount);
        const bool finest = (li == 0);
        const long long W = static_cast<long long>(P.cols());
        const long long H = static_cast<long long>(P.rows());

        for (size_t p = 0; p < n; ++p) {
            if (coarsest) {
                nextPts[p].x = prevPts[p].x * scale;
                nextPts[p].y = prevPts[p].y * scale;
            } else {
                nextPts[p].x *= 2.0f;
                nextPts[p].y *= 2.0f;
            }
        }

        for (size_t p = 0; p < n; ++p) {
            const float px = prevPts[p].x * scale - halfX;
            const float py = prevPts[p].y * scale - halfY;
            const long long ax = static_cast<long long>(std::floor(px));
            const long long ay = static_cast<long long>(std::floor(py));
            if (ax < -winW || ax >= W || ay < -winH || ay >= H) {
                if (finest) status[p] = 0;
                continue;
            }
            const Extent e = refClip(ax, ay, winW, winH, W, H);
            if (e.x0 >= e.x1 || e.y0 >= e.y1) {
                if (finest) status[p] = 0;
                continue;
            }
            double xx = 0.0, yy = 0.0, xy = 0.0;
            for (long long y = e.y0; y < e.y1; ++y) {
                for (long long x = e.x0; x < e.x1; ++x) {
                    const double gx =
                        static_cast<double>(DX.at(static_cast<int>(y), static_cast<int>(x)));
                    const double gy =
                        static_cast<double>(DY.at(static_cast<int>(y), static_cast<int>(x)));
                    xx += gx * gx;
                    yy += gy * gy;
                    xy += gx * gy;
                }
            }
            const double det = xx * yy - xy * xy;
            const double s = xx + yy;
            const double d = xx - yy;
            const double lambda = 0.5 * (s - std::sqrt(d * d + 4.0 * xy * xy));
            const double refEig = bincv::impl::kReferenceMinEigScale *
                                  static_cast<double>(static_cast<float>(lambda)) /
                                  static_cast<double>(winW * winH);
            if (det <= 0.0 || refEig < static_cast<double>(params.minEigThreshold)) {
                if (finest) status[p] = 0;
                continue;
            }
            float nx = nextPts[p].x - halfX;
            float ny = nextPts[p].y - halfY;
            double pdx = 0.0, pdy = 0.0;
            for (int it = 0; it < params.maxIterations; ++it) {
                const long long ox = static_cast<long long>(std::floor(nx));
                const long long oy = static_cast<long long>(std::floor(ny));
                if (ox < -winW || ox >= W || oy < -winH || oy >= H) {
                    if (finest) status[p] = 0;
                    break;
                }
                // From `px`/`py`, not from the integer anchor -- see the note in
                // ops/opticalFlow.hpp. The two differ by frac(prevPt) at every
                // level above 0.
                const double offX = static_cast<double>(nx) - static_cast<double>(px);
                const double offY = static_cast<double>(ny) - static_cast<double>(py);
                double b1 = 0.0, b2 = 0.0;
                refResidual(P, N, DX, DY, e, offX, offY, b1, b2);
                const double dX = 2.0 * (xy * b2 - yy * b1) / det;
                const double dY = 2.0 * (xy * b1 - xx * b2) / det;
                nx += static_cast<float>(dX);
                ny += static_cast<float>(dY);
                nextPts[p].x = nx + halfX;
                nextPts[p].y = ny + halfY;
                if (dX * dX + dY * dY <= eps2) break;
                if (it > 0 && std::fabs(dX + pdx) < 0.01 && std::fabs(dY + pdy) < 0.01) {
                    nextPts[p].x -= static_cast<float>(dX * 0.5);
                    nextPts[p].y -= static_cast<float>(dY * 0.5);
                    nx = nextPts[p].x - halfX;
                    ny = nextPts[p].y - halfY;
                    break;
                }
                pdx = dX;
                pdy = dY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Point selection and error accounting
// ---------------------------------------------------------------------------

/// @brief Corners of `dx`/`dy` that are ELIGIBLE under the rule fixed at the top
/// of the file: this window and the ground-truth destination window both
/// fully inside the frame.
template <typename WordType>
std::vector<Point2f> eligiblePoints(const TernaryMat<WordType>& dx,
                                    const TernaryMat<WordType>& dy, int width, int height,
                                    const Warp& warp, int winW, int winH) {
    std::vector<float> mapStorage(static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);
    ResponseMap map{mapStorage.data(), static_cast<size_t>(width), static_cast<size_t>(height),
                    static_cast<size_t>(width)};
    std::vector<Corner> found(static_cast<size_t>(width) * static_cast<size_t>(height));
    GoodFeaturesParams params;  // the reference pipeline's parameters verbatim
    // (The reference pipeline is the visual-inertial odometry system, not in this
    // repository, that binCV was built to serve stage by stage; see docs/ARCHITECTURE.md.)
    const CornerResult r =
        bincv::goodFeaturesToTrack(dx, dy, params, map, found.data(), found.size());

    const double margin = 0.5 * static_cast<double>(std::max(winW, winH) - 1) + 2.0;
    std::vector<Point2f> out;
    for (size_t i = 0; i < r.count; ++i) {
        const double x = found[i].x, y = found[i].y;
        double wx = 0.0, wy = 0.0;
        warp.forward(x, y, wx, wy);
        const bool inside = x >= margin && y >= margin &&
                            x <= static_cast<double>(width) - 1.0 - margin &&
                            y <= static_cast<double>(height) - 1.0 - margin &&
                            wx >= margin && wy >= margin &&
                            wx <= static_cast<double>(width) - 1.0 - margin &&
                            wy <= static_cast<double>(height) - 1.0 - margin;
        if (inside) out.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
    }
    return out;
}

/// @brief The smallest `referenceMinEig` over a point set -- the quantity LOSS
/// RULE 2 compares against `minEigThreshold`, in the reference's units.
/// @note Reported rather than asserted: a rejection threshold that never rejects
/// anything on the content the operation is aimed at is a fact about the
/// coverage of the loss rules, and the only honest place to put it is next
/// to the numbers it explains.
template <typename WordType>
double smallestReferenceMinEig(const Pipeline<WordType>& fe, const std::vector<Point2f>& pts,
                               const LKParams& params) {
    const double halfX = 0.5 * static_cast<double>(params.winWidth - 1);
    const double halfY = 0.5 * static_cast<double>(params.winHeight - 1);
    double smallest = -1.0;
    for (const Point2f& p : pts) {
        const Rect window(static_cast<int>(std::floor(static_cast<double>(p.x) - halfX)),
                          static_cast<int>(std::floor(static_cast<double>(p.y) - halfY)),
                          params.winWidth, params.winHeight);
        const bincv::GradientCovariance a = bincv::gradientCovariance<WordType>(
            fe.dx[0].constMagnitude(0), fe.dy[0].constMagnitude(0), fe.dx[0].constSign(),
            fe.dy[0].constSign(), window);
        const double eig = static_cast<double>(bincv::impl::minEigenValue(a.sumXX, a.sumYY,
                                                                         a.sumXY));
        const double referenceEig = bincv::impl::kReferenceMinEigScale * eig /
                                    static_cast<double>(params.winWidth * params.winHeight);
        if (smallest < 0.0 || referenceEig < smallest) smallest = referenceEig;
    }
    return smallest;
}

/// @brief The subset of `pts` whose window is fully inside EVERY level of `fe`.
/// @note The control for deviation (ii). binCV clips the window against the level
/// where the reference pads it with a winSize-wide reflected border, and at
/// a coarse level a point that is comfortably interior at level 0 can have
/// most of its window outside. Restricting to points that never clip
/// separates that cost from the cost of the level's BIT DEPTH, which is the
/// distinction turns on.
template <typename WordType>
std::vector<Point2f> unclippedAtEveryLevel(const Pipeline<WordType>& fe,
                                           const std::vector<Point2f>& pts, int winW, int winH) {
    std::vector<Point2f> out;
    const double halfX = 0.5 * static_cast<double>(winW - 1);
    const double halfY = 0.5 * static_cast<double>(winH - 1);
    for (const Point2f& p : pts) {
        bool ok = true;
        for (size_t li = 0; li < fe.prev.size(); ++li) {
            const double scale = 1.0 / static_cast<double>(1u << li);
            const double x = static_cast<double>(p.x) * scale;
            const double y = static_cast<double>(p.y) * scale;
            if (x - halfX < 0.0 || y - halfY < 0.0 ||
                x + halfX >= static_cast<double>(fe.prev[li].cols()) ||
                y + halfY >= static_cast<double>(fe.prev[li].rows())) {
                ok = false;
                break;
            }
        }
        if (ok) out.push_back(p);
    }
    return out;
}

/// @note `diverged` and `medianError` exist because `rms` ALONE MISREADS A SMALL SET,
/// and the cost of that is on the record. This file's ladder sweep was read as
/// "tracking accuracy peaks at 2 bits per pixel and degrades with more", which sent
/// an investigation after a mechanism that does not exist. On 43 unclipped points
/// every one of those rms figures was ONE keypoint: `rms * sqrt(43)` equalled the
/// row's own `max` to four decimals in every ladder, so the metric was counting a
/// single aperture-degenerate point diverging rather than a population degrading.
/// Drop that point and the 500x spread across bit depths becomes 0.001-0.0025 px.
/// The two numbers were printed side by side the whole time and nobody multiplied.
///
/// So the two axes are now separate and both are printed. `medianError` is the
/// accuracy of the points that tracked; `diverged` is how many did not. Neither
/// substitutes for the other, and MEDIAN ALONE WOULD BE WORSE THAN RMS: a
/// configuration losing ten points of forty-three still reads a median near
/// 0.0002 px and looks flawless. That is also why the timing harness's reason for
/// preferring medians does not transfer -- a slow timing sample is noise to
/// reject, a diverged keypoint is an outcome to count.
struct FlowStats {
    size_t eligible = 0;
    size_t tracked = 0;
    size_t stuck = 0;     ///< T3: tracked, but never moved while truth did
    size_t truthMoved = 0;  ///< points whose ground truth moved >= kTruthMoved
    size_t diverged = 0;  ///< tracked, but further from truth than the row's own bar
    double rms = 0.0;
    double medianError = 0.0;
    double maxError = 0.0;
};

/// @param divergedAbove The bar `diverged` counts against. The caller passes the
/// tolerance its own verdict uses, so the count and the verdict cannot disagree
/// about what a failure is.
FlowStats measure(const std::vector<Point2f>& prevPts, const std::vector<Point2f>& nextPts,
                  const std::vector<uint8_t>& status, const Warp& warp,
                  double divergedAbove = kMaxTolerance) {
    FlowStats s;
    s.eligible = prevPts.size();
    double sumSq = 0.0;
    std::vector<double> errors;
    errors.reserve(prevPts.size());
    for (size_t i = 0; i < prevPts.size(); ++i) {
        if (status[i] == 0) continue;
        double gx = 0.0, gy = 0.0;
        warp.forward(static_cast<double>(prevPts[i].x), static_cast<double>(prevPts[i].y), gx, gy);
        const double ex = static_cast<double>(nextPts[i].x) - gx;
        const double ey = static_cast<double>(nextPts[i].y) - gy;
        const double e = std::sqrt(ex * ex + ey * ey);
        sumSq += e * e;
        if (e > s.maxError) s.maxError = e;
        if (e > divergedAbove) ++s.diverged;
        errors.push_back(e);
        ++s.tracked;

        // T3's second half. Both quantities are of the POINT, not of the frame:
        // under a rotation or a scale the ground-truth displacement is near zero
        // at the center of the image and large at its corners, so "did truth
        // move" has to be asked per point.
        const double tx = gx - static_cast<double>(prevPts[i].x);
        const double ty = gy - static_cast<double>(prevPts[i].y);
        const double truth = std::sqrt(tx * tx + ty * ty);
        const double fx = static_cast<double>(nextPts[i].x) - static_cast<double>(prevPts[i].x);
        const double fy = static_cast<double>(nextPts[i].y) - static_cast<double>(prevPts[i].y);
        const double reported = std::sqrt(fx * fx + fy * fy);
        if (truth >= kTruthMoved) {
            ++s.truthMoved;
            if (reported <= kStuckFlow) ++s.stuck;
        }
    }
    s.rms = (s.tracked > 0) ? std::sqrt(sumSq / static_cast<double>(s.tracked)) : 0.0;
    // The median takes no parameter, which is why it is the robust number here
    // rather than a trimmed mean: a trim fraction would be a threshold nobody
    // decided, and this project does not invent one.
    if (!errors.empty()) {
        std::sort(errors.begin(), errors.end());
        const size_t n = errors.size();
        s.medianError = (n % 2 == 1) ? errors[n / 2]
                                     : 0.5 * (errors[n / 2 - 1] + errors[n / 2]);
    }
    return s;
}

/// @brief Runs one warp case end to end and checks it against the tolerance
/// stated at the top of the file.
/// @param modelError The a-priori allowance for a non-translational warp:
/// `halfWin * theta` or `halfWin * |s-1|`, and exactly 0 for a translation.
template <typename WordType>
FlowStats runPoints(const char* label, Pipeline<WordType>& fe, const Warp& warp,
                    const std::vector<Point2f>& pts, double modelError, bool enforce) {
    LKParams params;  // the reference pipeline's parameters verbatim
    params.arithmetic = gArithmetic;
    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> status(pts.size());
    std::vector<float> err(pts.size());
    bincv::calcOpticalFlowPyrLK<WordType>(fe.levels.data(), fe.levels.size(), pts.data(),
                                          out.data(), status.data(), err.data(), pts.size(),
                                          params);

    const FlowStats s = measure(pts, out, status, warp, kMaxTolerance + modelError);
    const bool withinRms = s.rms <= kRmsTolerance + modelError;
    const bool withinMax = s.maxError <= kMaxTolerance + modelError;
    std::printf(" %-26s eligible=%3zu tracked=%3zu stuck=%3zu/%3zu div=%3zu med=%.4f "
                "rms=%.4f max=%.4f (tol rms<=%.4f max<=%.4f) %s\n",
                label, s.eligible, s.tracked, s.stuck, s.truthMoved, s.diverged,
                s.medianError, s.rms, s.maxError,
                kRmsTolerance + modelError, kMaxTolerance + modelError,
                (withinRms && withinMax) ? "WITHIN" : "OVER TOLERANCE");
    BINCV_CHECK(s.eligible >= 16);
    BINCV_CHECK(static_cast<double>(s.tracked) >=
                kMinTrackedFraction * static_cast<double>(s.eligible));
    if (enforce) {
        BINCV_CHECK(withinRms);
        BINCV_CHECK(withinMax);
        // T3's second half. On an enforced case this is implied by T2 wherever
        // ground truth exceeds the max tolerance, and it is NOT implied where
        // truth is between 0.5 px and 1.0 px -- which is exactly the range the
        // real frame fails in. Asserting it here costs nothing on content that
        // works and is the gate that content which does not work must fail.
        BINCV_CHECK_EQ(s.stuck, size_t{0});
    }
    return s;
}

/// @brief Selects the eligible points and runs them.
template <typename WordType>
FlowStats runOnFrames(const char* label, Pipeline<WordType>& fe, const Warp& warp,
                      double modelError, bool enforce = true) {
    LKParams params;
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], fe.prev[0].cols(),
                                                    fe.prev[0].rows(), warp, params.winWidth,
                                                    params.winHeight);
    return runPoints<WordType>(label, fe, warp, pts, modelError, enforce);
}

/// @brief The synthetic-texture spelling: render both frames from the continuous
/// field and run.
template <typename WordType>
FlowStats runCase(const char* label, int width, int height, const Warp& warp, double modelError) {
    const int levelCount = 4;  // the reference pipeline's parameters: lk_max_level 3
    Pipeline<WordType> fe(width, height, levelCount);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();
    return runOnFrames<WordType>(label, fe, warp, modelError);
}


// ---------------------------------------------------------------------------
// THE SAME PIPELINE AT A CHOSEN BIT DEPTH PER LEVEL
//
// `Pipeline` above is the shipped 1-bit ladder and stays exactly as it is -- it
// is what every number so far was measured on. This is its generic-N counterpart,
// and it exists so that the bit-depth question can be asked without disturbing the
// baseline it has to be compared against.
//
// **LEVEL 0 IS ONE BIT IN EVERY LADDER AND IS NOT A VARIABLE.** It is the binary
// frame -- the project's premise. Only the levels pyrDown
// PRODUCES have a depth to choose, which is why every ladder below starts `1,...`.
// ---------------------------------------------------------------------------
namespace {

/// @brief One SignedQuantMat per level, each at that level's depth and extent.
/// @note Recursive for the reason impl::PyramidLevels is: the levels have
/// DIFFERENT types, so a vector of them would need type erasure.
template <typename WordType, size_t... LevelBits>
struct DerivLadder;

template <typename WordType, size_t N0>
struct DerivLadder<WordType, N0> {
    bincv::SignedQuantMat<N0, WordType> mat;
    DerivLadder(int w, int h) : mat(w, h) {}
    template <size_t I>
    bincv::SignedQuantMat<N0, WordType>& get() {
        static_assert(I == 0, "derivative ladder index out of range");
        return mat;
    }
    size_t bytes() const { return mat.sizeInWords() * sizeof(WordType); }
};

template <typename WordType, size_t N0, size_t N1, size_t... Rest>
struct DerivLadder<WordType, N0, N1, Rest...> {
    bincv::SignedQuantMat<N0, WordType> mat;
    DerivLadder<WordType, N1, Rest...> rest;
    DerivLadder(int w, int h)
        : mat(w, h),
          rest(static_cast<int>(bincv::pyrDownWidth(static_cast<size_t>(w))),
               static_cast<int>(bincv::pyrDownHeight(static_cast<size_t>(h)))) {}
    template <size_t I>
    auto& get() {
        if constexpr (I == 0) {
            return mat;
        } else {
            return rest.template get<I - 1>();
        }
    }
    size_t bytes() const { return mat.sizeInWords() * sizeof(WordType) + rest.bytes(); }
};

template <typename WordType, size_t... LevelBits>
struct LadderPipeline {
    static constexpr size_t Levels = sizeof...(LevelBits);
    using Pyr = bincv::Pyramid<WordType, LevelBits...>;

    Pyr prev, next;
    DerivLadder<WordType, LevelBits...> dx, dy;
    bincv::LKLevels<WordType, LevelBits...> levels;
    bincv::BorderType border = bincv::BORDER_REFLECT_101;  ///< the derivatives'

    LadderPipeline(int w, int h) : prev(w, h), next(w, h), dx(w, h), dy(w, h) {}

    /// @brief pyrDown down both ladders, then the derivative of every previous
    /// level, then bind the views. Level 0 of both pyramids is the caller's.
    void build() {
        prev.template build<bincv::PyrDownFilter::Box2x2, bincv::PyrDownBorder::Replicate>();
        next.template build<bincv::PyrDownFilter::Box2x2, bincv::PyrDownBorder::Replicate>();
        buildDeriv<0>();
        bind<0>();
    }

    template <size_t I>
    void buildDeriv() {
        if constexpr (I < Levels) {
            bincv::derivativeX(prev.template level<I>(), dx.template get<I>(), border);
            bincv::derivativeY(prev.template level<I>(), dy.template get<I>(), border);
            buildDeriv<I + 1>();
        }
    }
    template <size_t I>
    void bind() {
        if constexpr (I < Levels) {
            levels.template get<I>() = bincv::lkLevel<Pyr::template levelBits<I>()>(
                prev.template level<I>(), next.template level<I>(), dx.template get<I>(),
                dy.template get<I>());
            bind<I + 1>();
        }
    }

    /// @brief Peak working set of the tracking stage: both pyramids and BOTH
    /// derivative ladders. They coexist -- the tracker reads all of them --
    /// so this is a peak, not a per-buffer ratio.
    size_t bytes() const {
        return prev.sizeInBytes() + next.sizeInBytes() + dx.bytes() + dy.bytes();
    }
};

/// @brief Copies a rendered 1-bit frame into a ladder's level 0.
template <typename WordType, size_t... LevelBits>
void seedLevelZero(LadderPipeline<WordType, LevelBits...>& fe, const BinMat<WordType>& prevSrc,
                   const BinMat<WordType>& nextSrc) {
    for (int y = 0; y < prevSrc.rows(); ++y) {
        for (int x = 0; x < prevSrc.cols(); ++x) {
            fe.prev.template level<0>().set(y, x, prevSrc.at(y, x));
            fe.next.template level<0>().set(y, x, nextSrc.at(y, x));
        }
    }
}

/// @brief Binds an on-demand ladder to a pipeline's own pyramids and derivative border.
template <size_t I, typename WordType, size_t... LevelBits>
void bindOnDemand(LadderPipeline<WordType, LevelBits...>& fe,
                  bincv::LKLevelsOnDemand<WordType, LevelBits...>& od) {
    if constexpr (I < sizeof...(LevelBits)) {
        od.template get<I>() = bincv::lkLevelOnDemand(fe.prev.template level<I>(),
                                                      fe.next.template level<I>(), fe.border);
        bindOnDemand<I + 1>(fe, od);
    }
}

/// @brief Runs one ladder over one warp and returns its own FlowStats.
/// @note Uses `measure` -- the SAME function every number came out of --
/// so the tolerance and the stuck rule cannot drift between the baseline
/// and the sweep. Two copies of a tolerance is how two tolerances happen.
template <typename WordType, size_t... LevelBits>
FlowStats runLadder(const char* label, const BinMat<WordType>& prevSrc,
                    const BinMat<WordType>& nextSrc, const Warp& warp,
                    const std::vector<Point2f>& pts, double modelError, size_t* bytesOut) {
    LadderPipeline<WordType, LevelBits...> fe(prevSrc.cols(), prevSrc.rows());
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();
    if (bytesOut != nullptr) *bytesOut = fe.bytes();

    LKParams params;  // the reference pipeline's parameters verbatim
    params.arithmetic = gArithmetic;
    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> status(pts.size());
    bincv::calcOpticalFlowPyrLK(fe.levels, pts.data(), out.data(), status.data(), nullptr,
                                pts.size(), params);
    const FlowStats s = measure(pts, out, status, warp, kMaxTolerance + modelError);
    const bool within = s.rms <= kRmsTolerance + modelError && s.maxError <= kMaxTolerance +
                        modelError;
    std::printf(" %-12s tracked=%3zu/%3zu stuck=%2zu/%2zu div=%2zu med=%7.4f rms=%7.4f "
                "max=%7.4f bytes=%8zu %s\n",
                label, s.tracked, s.eligible, s.stuck, s.truthMoved, s.diverged,
                s.medianError, s.rms, s.maxError, fe.bytes(), within ? "WITHIN" : "OVER");
    return s;
}

} // namespace

constexpr int kW = 320;
constexpr int kH = 240;

#ifdef BINCV_WITH_OPENCV
// ---------------------------------------------------------------------------
// THE SAME MEASUREMENT ON THE REPO'S REAL TEST IMAGE
//
// Everything above runs on synthetic texture; the claim needs real content
// as well, and real content needs a PNG decoder. This half is
// therefore behind BINCV_WITH_OPENCV -- the pattern tests/test_denoise.cpp and
// tests/test_derivative.cpp already use -- rather than in a separate suite, so
// that it shares ONE harness, ONE tolerance and ONE set of eligibility rules with
// the synthetic cases. Two copies of a tolerance is how two tolerances happen.
//
// THE BINARIZATION IS THE REFERENCE PIPELINE'S OWN, NOT A THRESHOLD CHOSEN HERE.
// The reference pipeline's edge filter at threshold 17 is what produces the frames
// the reference pipeline actually tracks: `|[-1,0,1] * I| >= 17` horizontally OR vertically. Ported below, it
// reproduces the repo's shipped `_bin_normalized.png` to within 0.024% of pixels,
// which is how it is known to be the right function rather than a plausible one.
// An earlier version of this case used a global Otsu threshold instead and
// produced content -- 19% set, 2.7% edge pixels, large smooth regions -- that the
// pipeline never sees; it is worth saying so, because the two binarizations give
// materially different tracking numbers and only one of them is the reference's.
//
// THE GROUND TRUTH IS CONSTRUCTED THE SAME WAY IT IS FOR SYNTHETIC TEXTURE: the
// warp is applied to the GRAYSCALE frame -- the continuous-valued thing -- and the
// binarization is applied AFTERWARDS to both frames, by the same function. Warping
// the bits instead would require resampling binary content, which cannot be done
// without inventing information; that is the mistake this harness is shaped to
// avoid. The only inexactness left is the bicubic resampling of the grayscale, and
// it is in the CONTENT, not in the ground truth: the displacement of every point
// is still the warp's own arithmetic.
// ---------------------------------------------------------------------------

/// @brief The reference pipeline's three-pixel median, ported line for line from
/// its denoiser. **STAGE ONE of the reference preprocessing.**
/// @note p1 is the pixel ABOVE, p2 the center, p3 the pixel to the RIGHT:
/// `median = max(min(p1,p2), min(max(p1,p2), p3))`. Borders are ZERO-filled,
/// which is what the reference's `cv::Mat::zeros` + `copyTo` does -- not a
/// replicate or a reflect, and the difference shows on the first row and the
/// last column.
cv::Mat referenceDenoise(const cv::Mat& img) {
    cv::Mat rightPixels = cv::Mat::zeros(img.size(), img.type());
    cv::Mat abovePixels = cv::Mat::zeros(img.size(), img.type());
    img.colRange(1, img.cols).copyTo(rightPixels.colRange(0, img.cols - 1));
    img.rowRange(0, img.rows - 1).copyTo(abovePixels.rowRange(1, img.rows));
    cv::Mat minP1P2, maxP1P2, minMax, out;
    cv::min(abovePixels, img, minP1P2);
    cv::max(abovePixels, img, maxP1P2);
    cv::min(maxP1P2, rightPixels, minMax);
    cv::max(minP1P2, minMax, out);
    return out;
}

/// @brief The reference pipeline's edge filter, ported call for call. **STAGE TWO.**
cv::Mat referenceEdgeFilter(const cv::Mat& gray, int edgeThreshold) {
    const cv::Mat kernelX = (cv::Mat_<float>(1, 3) << -1, 0, 1);
    const cv::Mat kernelY = (cv::Mat_<float>(3, 1) << -1, 0, 1);
    cv::Mat diffX, diffY;
    cv::filter2D(gray, diffX, CV_32F, kernelX);
    cv::filter2D(gray, diffY, CV_32F, kernelY);
    diffX = cv::abs(diffX);
    diffY = cv::abs(diffY);
    const cv::Mat mask = (diffX >= edgeThreshold) | (diffY >= edgeThreshold);
    cv::Mat out = cv::Mat::zeros(gray.size(), CV_8U);
    out.setTo(255, mask);
    return out;
}

/// @brief THE REFERENCE PREPROCESSING, BOTH STAGES, in the order
/// the reference pipeline's temporal stage runs them: the denoiser, then the edge
/// filter. Its configuration enables the denoiser (the three-pixel median) and sets
/// the edge threshold to 17, so both stages run and this is the content the
/// reference pipeline actually sees.
///
/// The denoiser is real but small: measured over 1710 EuRoC V1_02_medium frames,
/// **14.14% of pixels set without it against 13.04% with it**.
cv::Mat referencePreprocess(const cv::Mat& gray, int edgeThreshold) {
    return referenceEdgeFilter(referenceDenoise(gray), edgeThreshold);
}

/// @brief cv::warpAffine's 2x3 for `p' = A (p - c) + c + t`, i.e. the forward map
/// from frame 0 to frame 1.
cv::Mat affineOf(const Warp& w) {
    cv::Mat m(2, 3, CV_64F);
    m.at<double>(0, 0) = w.m00;
    m.at<double>(0, 1) = w.m01;
    m.at<double>(1, 0) = w.m10;
    m.at<double>(1, 1) = w.m11;
    m.at<double>(0, 2) = w.cx - (w.m00 * w.cx + w.m01 * w.cy) + w.tx;
    m.at<double>(1, 2) = w.cy - (w.m10 * w.cx + w.m11 * w.cy) + w.ty;
    return m;
}

/// @brief Loads the repo's sample frame as grayscale. Empty if it is missing.
cv::Mat loadRealFrame() {
    const std::string path = std::filesystem::path(__FILE__).parent_path().string() +
                             "/images/1403715887284058112.png";
    return cv::imread(path, cv::IMREAD_GRAYSCALE);
}

/// @brief Builds the two binarized frames for one warp of the real image.
template <typename WordType>
void buildRealPipeline(const cv::Mat& gray, const Warp& warp, int levelCount,
                       Pipeline<WordType>& fe) {
    cv::Mat warped;
    cv::warpAffine(gray, warped, affineOf(warp), gray.size(), cv::INTER_CUBIC,
                   cv::BORDER_REFLECT_101);
    const cv::Mat bin0 = referencePreprocess(gray, 17);
    const cv::Mat bin1 = referencePreprocess(warped, 17);
    fe.prev[0].fromCVMat(bin0);
    fe.next[0].fromCVMat(bin1);
    fe.build();
    (void)levelCount;
}

template <typename WordType>
FlowStats runRealFrameCase(const cv::Mat& gray, const char* label, const Warp& warp,
                           double modelError, int levelCount, bool enforce) {
    Pipeline<WordType> fe(gray.cols, gray.rows, levelCount);
    buildRealPipeline(gray, warp, levelCount, fe);
    return runOnFrames<WordType>(label, fe, warp, modelError, enforce);
}
#endif // BINCV_WITH_OPENCV

} // namespace

// ===========================================================================
// T1/T2/T3 -- the tolerance, on translations
// ===========================================================================

BINCV_TEST(Flow, SubPixelTranslation_uint32_t) {
    std::printf("\n sub-pixel translations -- the case a whole-pixel tracker cannot do\n");
    runCase<uint32_t>("shift (0.25, 0.25)", kW, kH, translation(0.25, 0.25), 0.0);
    runCase<uint32_t>("shift (0.50, 0.50)", kW, kH, translation(0.50, 0.50), 0.0);
    runCase<uint32_t>("shift (0.75, 0.75)", kW, kH, translation(0.75, 0.75), 0.0);
    runCase<uint32_t>("shift (0.75, 0.25)", kW, kH, translation(0.75, 0.25), 0.0);
    runCase<uint32_t>("shift (2.25, -1.50)", kW, kH, translation(2.25, -1.50), 0.0);
}

BINCV_TEST(Flow, IntegerTranslation_uint32_t) {
    std::printf("\n integer translations -- the easy baseline\n");
    runCase<uint32_t>("shift (1, 0)", kW, kH, translation(1.0, 0.0), 0.0);
    runCase<uint32_t>("shift (0, -2)", kW, kH, translation(0.0, -2.0), 0.0);
    runCase<uint32_t>("shift (3, 2)", kW, kH, translation(3.0, 2.0), 0.0);
    runCase<uint32_t>("shift (-5, 4)", kW, kH, translation(-5.0, 4.0), 0.0);
}

// ===========================================================================
// T4 -- THE CLAIM. A tracker whose displacements are whole pixels returns
// round(d), so on a translation with fractional part q its error is min(q, 1-q).
// This must beat that bound. See T4 at the top of the file: it is a property of
// the integer grid, NOT a measurement of route (a), which is and is
// neither implemented nor run here.
// ===========================================================================

BINCV_TEST(Flow, BeatsTheIntegerGrid_uint32_t) {
    std::printf("\n T4: RMS must be strictly below min(q, 1-q), the error a\n"
                " whole-pixel tracker cannot avoid on a translation of q\n");
    const double fractions[3] = {0.25, 0.5, 0.75};
    for (int i = 0; i < 3; ++i) {
        const double q = fractions[i];
        const double bound = std::min(q, 1.0 - q);
        const FlowStats s = runCase<uint32_t>("", kW, kH, translation(q, 0.0), 0.0);
        std::printf(" q=%.2f rms=%.4f whole-pixel bound min(q,1-q)=%.4f -> %s\n", q, s.rms,
                    bound, (s.rms < bound) ? "BEATS IT" : "DOES NOT BEAT IT");
        BINCV_CHECK(s.rms < bound);
    }
}

// ===========================================================================
// Rotation and scale, with the a-priori model-error allowance
// ===========================================================================

BINCV_TEST(Flow, RotationAndScale_uint32_t) {
    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double degrees = 1.0;
    const double rotModel = halfWin * degrees * 3.14159265358979323846 / 180.0;
    const double scaleFactor = 1.02;
    const double scaleModel = halfWin * (scaleFactor - 1.0);
    std::printf("\n rotation %.1f deg -> model error allowance %.4f px\n"
                " scale %.3fx -> model error allowance %.4f px\n",
                degrees, rotModel, scaleFactor, scaleModel);
    runCase<uint32_t>("rotate 1 deg", kW, kH, rotation(degrees, kW * 0.5, kH * 0.5), rotModel);
    runCase<uint32_t>("rotate -1 deg", kW, kH, rotation(-degrees, kW * 0.5, kH * 0.5), rotModel);
    runCase<uint32_t>("scale 1.02", kW, kH, scaling(scaleFactor, kW * 0.5, kH * 0.5), scaleModel);
    runCase<uint32_t>("scale 0.98", kW, kH, scaling(1.0 / scaleFactor, kW * 0.5, kH * 0.5),
                      scaleModel);
}

// ===========================================================================
// THE BIT-PARALLEL RESIDUAL IDENTITY -- evidence 2, at its sharpest
// ===========================================================================

namespace {

template <typename WordType>
void residualIdentity(const char* typeName) {
    Pipeline<WordType> fe(96, 72, 1);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], translation(1.37, -0.62));
    fe.build();

    const int winW = 15, winH = 15;
    double worst = 0.0;
    size_t compared = 0;
    // Origins swept from a full window outside every edge to a full window past
    // it, and offsets covering both signs, both integer parts and every quadrant
    // of the bilinear cell -- the tap shift is the arithmetic most able to be
    // subtly wrong, and it is wrong differently at each of those.
    for (int oy = -winH; oy <= 72; oy += 7) {
        for (int ox = -winW; ox <= 96; ox += 9) {
            const bincv::impl::RegionWords<WordType> region =
                bincv::impl::clipRegion<WordType>(96, 72, Rect(ox, oy, winW, winH));
            if (region.isEmpty) continue;
            const Extent e = refClip(ox, oy, winW, winH, 96, 72);
            const double offsets[6][2] = {{0.0, 0.0},   {0.25, 0.75}, {-1.5, 2.25},
                                          {3.4, -2.9},  {-0.1, -0.1}, {17.0, -13.0}};
            for (int k = 0; k < 6; ++k) {
                const double offX = static_cast<double>(ox) + offsets[k][0];
                const double offY = static_cast<double>(oy) + offsets[k][1];
                const long long tapX = static_cast<long long>(std::floor(offX - ox));
                const long long tapY = static_cast<long long>(std::floor(offY - oy));
                const double fx = (offX - ox) - static_cast<double>(tapX);
                const double fy = (offY - oy) - static_cast<double>(tapY);
                const double w00 = (1.0 - fx) * (1.0 - fy);
                const double w01 = fx * (1.0 - fy);
                const double w10 = (1.0 - fx) * fy;
                const double w11 = fx * fy;

                bincv::impl::TapSums sx, sy;
                bincv::impl::residualSums<WordType>(fe.levels[0], region, tapX, tapY, sx, sy);
                const double gotB1 = sx.combine(w00, w01, w10, w11);
                const double gotB2 = sy.combine(w00, w01, w10, w11);

                double wantB1 = 0.0, wantB2 = 0.0;
                refResidual(fe.prev[0], fe.next[0], fe.dx[0], fe.dy[0], e, offX - ox, offY - oy,
                            wantB1, wantB2);
                worst = std::max(worst, std::fabs(gotB1 - wantB1));
                worst = std::max(worst, std::fabs(gotB2 - wantB2));
                ++compared;
            }
        }
    }
    std::printf(" residual identity %-9s %6zu positions, worst |popcount - per-pixel| = %.3e\n",
                typeName, compared, worst);
    BINCV_CHECK(compared > 400);
    // Both sides sum the same terms in different orders in double; only rounding
    // separates them. 1e-9 on sums of magnitude ~1e2 is ~1e-11 relative, far
    // tighter than any real disagreement could hide under.
    BINCV_CHECK(worst < 1e-9);
}

} // namespace

// ===========================================================================
// THE VECTOR SPELLINGS AGAINST THEIR SCALAR ORACLE
//
// `slicedSignedSum`, `alignedResidualSumsNeon1` and
// `alignedResidualSumsNeon2` each have a NEON path and a portable scalar
// path, and the header says the scalar one is the equality oracle. Until this
// test existed that was true only in `benchmark/residual_n1.cpp` and
// `benchmark/residual_n2.cpp` -- which nothing in `verify.sh` runs, so the claim
// in the headers pointed at a check the gate did not perform.
//
// `UseNeon` is a template parameter precisely so both spellings compile on one
// machine. On x86 the NEON path compiles out and this compares the scalar path
// with itself, which is a tautology and says so; `scripts/verify_cross.sh` runs
// the aarch64 build under emulation, and THAT is where this test has teeth.
// ===========================================================================
namespace {

template <size_t N>
void residualNeonMatchesScalar(const char* label) {
    using W = uint32_t;
    const int w = 200, h = 160;
    bincv::QuantMat<N, W> prev(w, h), next(w, h);
    uint64_t st = 0xC0FFEEULL;
    auto rnd = [&st]() { st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                         return static_cast<unsigned>(st >> 33); };
    const unsigned maxV = (1u << N) - 1u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Sparse and signed-varied: a dense field would let a sign bug hide.
            prev.set(y, x, (rnd() % 8u < 3u) ? rnd() % (maxV + 1u) : 0u);
            next.set(y, x, (rnd() % 8u < 3u) ? rnd() % (maxV + 1u) : 0u);
        }
    }
    bincv::SignedQuantMat<N, W> dx(w, h), dy(w, h);
    bincv::derivativeX(prev, dx);
    bincv::derivativeY(prev, dy);
    const auto lv = bincv::lkLevel<N>(prev, next, dx, dy);

    size_t compared = 0, bad = 0;
    // Windows swept off every edge as well as through the interior, so the border
    // path and the interior fast path are both exercised, and taps of both signs.
    for (int y = -31; y <= h; y += 13) {
        for (int x = -31; x <= w; x += 17) {
            const auto reg = bincv::impl::clipRegion<W>(static_cast<size_t>(w),
                                                        static_cast<size_t>(h),
                                                        bincv::Rect(x, y, 31, 31));
            if (reg.isEmpty) continue;
            for (int k = 0; k < 4; ++k) {
                const long long tapX = (k % 2) ? -3 : 2;
                const long long tapY = (k / 2) ? 4 : -1;
                bincv::impl::TapSums a1, b1, a2, b2;
                bincv::impl::residualSums<N, W, false>(lv, reg, tapX, tapY, a1, b1);
                bincv::impl::residualSums<N, W, true>(lv, reg, tapX, tapY, a2, b2);
                const bool eq = a1.t00 == a2.t00 && a1.t01 == a2.t01 && a1.t10 == a2.t10 &&
                                a1.t11 == a2.t11 && a1.self == a2.self && b1.t00 == b2.t00 &&
                                b1.t01 == b2.t01 && b1.t10 == b2.t10 && b1.t11 == b2.t11 &&
                                b1.self == b2.self;
                if (!eq) ++bad;
                ++compared;
            }
        }
    }
#if defined(BINCV_HAVE_NEON)
    const char* note = "NEON vs scalar";
#elif defined(__x86_64__) || defined(_M_X64)
    // Since the x86 path is real at N == 2, so this comparison has teeth
    // here too -- it is the AVX2 batched popcount against the scalar oracle.
    const char* note = (N == 2) ? "AVX2 vs scalar" : "scalar vs scalar (no x86 path at this N)";
#else
    const char* note = "scalar vs scalar (no platform path here)";
#endif
    std::printf(" residual %s %5zu windows, %zu differ [%s]\n", label, compared, bad, note);
    BINCV_CHECK(compared > 100);
    BINCV_CHECK(bad == 0);
}

/// the STAGED path against the unstaged one, on the same windows.
///
/// The staged path reads the previous frame's eight per-row words from a buffer
/// extracted once instead of re-extracting them every iteration. It is bit-exact BY
/// CONSTRUCTION -- same words, same order, different storage -- and this is what pins
/// that claim, because nothing else does: the tracker-level tests would catch a gross
/// error but not a stale row or an off-by-one in the staging index.
///
/// Windows that DECLINE staging are counted, not skipped. A version that declined
/// everything would pass a comparison that only looked at the accepted ones.
template <size_t N>
void stagedMatchesUnstaged(const char* label) {
    using W = uint32_t;
    const int w = 190, h = 150;
    bincv::QuantMat<N, W> prev(w, h), next(w, h);
    uint64_t st = 0xBEEF57ULL;
    auto rnd = [&st]() { st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                         return static_cast<unsigned>(st >> 33); };
    const unsigned maxV = (1u << N) - 1u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            prev.set(y, x, (rnd() % 8u < 3u) ? rnd() % (maxV + 1u) : 0u);
            next.set(y, x, (rnd() % 8u < 3u) ? rnd() % (maxV + 1u) : 0u);
        }
    }
    bincv::SignedQuantMat<N, W> dx(w, h), dy(w, h);
    bincv::derivativeX(prev, dx);
    bincv::derivativeY(prev, dy);
    const auto lv = bincv::lkLevel<N>(prev, next, dx, dy);

    size_t compared = 0, bad = 0, declined = 0;
    for (int y = -31; y <= h; y += 13) {
        for (int x = -31; x <= w; x += 17) {
            const auto reg = bincv::impl::clipRegion<W>(static_cast<size_t>(w),
                                                        static_cast<size_t>(h),
                                                        bincv::Rect(x, y, 31, 31));
            if (reg.isEmpty) continue;
            bincv::impl::StagedWindow<N, W> sw;
            if (!bincv::impl::stageWindow<N, W>(lv, reg, sw)) { ++declined; continue; }
            // ONE cache across the whole tap sequence, deliberately. reuses the
            // tap words whenever the integer displacement is unchanged, so the
            // sequence below drives FILL (a new tap), REUSE (the same tap again) and
            // INVALIDATION (a different tap, then back to the first). A fresh cache
            // per call would test only the fill path -- which is the one that cannot
            // be wrong.
            bincv::impl::TapCache<N, W> tc;
            const long long taps[6][2] = {{2, -1}, {2, -1}, {-3, 4}, {-3, 4}, {2, -1}, {-3, -1}};
            for (const auto& t : taps) {
                const long long tapX = t[0], tapY = t[1];
                bincv::impl::TapSums a1, b1, a2, b2;
                bincv::impl::residualSums<N, W, true>(lv, reg, tapX, tapY, a1, b1);
                bincv::impl::residualSums<N, W, true>(lv, reg, tapX, tapY, a2, b2, &sw, &tc);
                const bool eq = a1.t00 == a2.t00 && a1.t01 == a2.t01 && a1.t10 == a2.t10 &&
                                a1.t11 == a2.t11 && a1.self == a2.self && b1.t00 == b2.t00 &&
                                b1.t01 == b2.t01 && b1.t10 == b2.t10 && b1.t11 == b2.t11 &&
                                b1.self == b2.self;
                if (!eq) ++bad;
                ++compared;
            }
        }
    }
    std::printf(" staged %s %5zu windows compared, %zu differ, %zu declined\n", label,
                compared, bad, declined);
    BINCV_CHECK(compared > 100);
    BINCV_CHECK(bad == 0);
}

} // namespace

BINCV_TEST(Flow, StagedMatchesUnstaged_N1) { stagedMatchesUnstaged<1>("N=1"); }
BINCV_TEST(Flow, StagedMatchesUnstaged_N2) { stagedMatchesUnstaged<2>("N=2"); }
BINCV_TEST(Flow, StagedMatchesUnstaged_N3) { stagedMatchesUnstaged<3>("N=3"); }

BINCV_TEST(Flow, ResidualNeonMatchesScalar_N1) { residualNeonMatchesScalar<1>("N=1"); }
BINCV_TEST(Flow, ResidualNeonMatchesScalar_N2) { residualNeonMatchesScalar<2>("N=2"); }
BINCV_TEST(Flow, ResidualNeonMatchesScalar_N3) { residualNeonMatchesScalar<3>("N=3"); }

BINCV_TEST(Flow, ResidualIdentity_uint8_t)  { residualIdentity<uint8_t>("uint8_t"); }
BINCV_TEST(Flow, ResidualIdentity_uint16_t) { residualIdentity<uint16_t>("uint16_t"); }
BINCV_TEST(Flow, ResidualIdentity_uint32_t) { residualIdentity<uint32_t>("uint32_t"); }
BINCV_TEST(Flow, ResidualIdentity_uint64_t) { residualIdentity<uint64_t>("uint64_t"); }

// ===========================================================================
// THE WHOLE TRACKER AGAINST THE PER-PIXEL FLOAT IMPLEMENTATION
// ===========================================================================

BINCV_TEST(Flow, MatchesPerPixelFloatImplementation_uint32_t) {
    Pipeline<uint32_t> fe(160, 128, 3);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], translation(1.6, -0.85));
    fe.build();

    LKParams params;
    std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], 160, 128,
                                              translation(1.6, -0.85), params.winWidth,
                                              params.winHeight);
    BINCV_CHECK(pts.size() >= 4);

    std::vector<Point2f> got(pts.size());
    std::vector<uint8_t> gotStatus(pts.size());
    bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                          got.data(), gotStatus.data(), nullptr, pts.size(),
                                          params);

    std::vector<Point2f> want;
    std::vector<uint8_t> wantStatus;
    refTrack(fe, pts, want, wantStatus, params);

    double worst = 0.0;
    size_t statusMismatches = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (gotStatus[i] != wantStatus[i]) ++statusMismatches;
        const double ex = static_cast<double>(got[i].x) - static_cast<double>(want[i].x);
        const double ey = static_cast<double>(got[i].y) - static_cast<double>(want[i].y);
        worst = std::max(worst, std::sqrt(ex * ex + ey * ey));
    }
    std::printf(" whole tracker vs per-pixel float: %zu points, worst disagreement %.3e px,"
                " %zu status mismatches\n", pts.size(), worst, statusMismatches);
    BINCV_CHECK_EQ(statusMismatches, size_t{0});
    // The two differ only in the ORDER of a sum, and the positions are stored as
    // float, so the two iterations follow the same path. A hundredth of a pixel is
    // three orders of magnitude below the tolerance the operation is held to.
    BINCV_CHECK(worst < 0.01);
}

// ===========================================================================
// WORD-TYPE INVARIANCE -- where a cross-word tap bug would live
// ===========================================================================

BINCV_TEST(Flow, WordTypeInvariance) {
    const Warp warp = translation(1.4, -0.7);
    std::vector<Point2f> reference;
    std::vector<uint8_t> referenceStatus;
    size_t mismatches = 0;

    // A width that is NOT a multiple of 64, so every word type has a different
    // trailing partial word and a different set of cross-word boundaries.
    const int w = 149, h = 101;

    Pipeline<uint8_t>  f8(w, h, 3);
    Pipeline<uint16_t> f16(w, h, 3);
    Pipeline<uint32_t> f32(w, h, 3);
    Pipeline<uint64_t> f64(w, h, 3);
    renderWarped(f8.prev[0], Warp{});  renderWarped(f8.next[0], warp);  f8.build();
    renderWarped(f16.prev[0], Warp{}); renderWarped(f16.next[0], warp); f16.build();
    renderWarped(f32.prev[0], Warp{}); renderWarped(f32.next[0], warp); f32.build();
    renderWarped(f64.prev[0], Warp{}); renderWarped(f64.next[0], warp); f64.build();

    LKParams params;
    std::vector<Point2f> pts =
        eligiblePoints(f32.dx[0], f32.dy[0], w, h, warp, params.winWidth, params.winHeight);
    BINCV_CHECK(pts.size() >= 3);

    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> st(pts.size());

#define BINCV_FLOW_RUN(fe, W)                                                            \
    bincv::calcOpticalFlowPyrLK<W>((fe).levels.data(), (fe).levels.size(), pts.data(),    \
                                   out.data(), st.data(), nullptr, pts.size(), params);   \
    if (reference.empty()) { reference = out; referenceStatus = st; }                     \
    else {                                                                               \
        for (size_t i = 0; i < pts.size(); ++i) {                                        \
            if (out[i].x != reference[i].x || out[i].y != reference[i].y ||               \
                st[i] != referenceStatus[i]) ++mismatches;                                \
        }                                                                                \
    }

    BINCV_FLOW_RUN(f8, uint8_t)
    BINCV_FLOW_RUN(f16, uint16_t)
    BINCV_FLOW_RUN(f32, uint32_t)
    BINCV_FLOW_RUN(f64, uint64_t)
#undef BINCV_FLOW_RUN

    std::printf(" word-type invariance at %dx%d: %zu points, %zu bit-level mismatches\n", w, h,
                pts.size(), mismatches);
    BINCV_CHECK_EQ(mismatches, size_t{0});
}

// ===========================================================================
// `err` IS THE RESIDUAL AT THE POSITION THAT WAS RETURNED
//
// THE BUG THIS PINS: `err` computed from the tap offset and the four
// bilinear weights left over from the START of the last executed iteration --
// i.e. one whole step before the position actually handed back, and one and a
// half steps before it whenever the oscillation rule fired and backed the
// estimate off by half a delta. Measured against an independent per-pixel float
// residual at the RETURNED point: 134% high at maxIterations = 1, 51% at 2, 0.4%
// at the default 20. Nothing in the suite read an `err` value at all, so the
// popcount collapse `|Jinterp - I| = I + (1 - 2I)*Jinterp` -- one of the two
// identities the whole file rests on -- had no coverage while the residual
// identity next to it had 864 positions per word type.
//
// The iteration budget is swept deliberately: at the default the tracker has
// converged and a stale-by-one-iteration error is nearly the right answer, which
// is exactly why a test that only ran the default would not have caught it.
// ===========================================================================

BINCV_TEST(Flow, ErrorIsMeasuredAtTheReturnedPosition_uint32_t) {
    std::printf("\n err vs an independent per-pixel float residual AT THE RETURNED POINT\n");
    const Warp warp = translation(1.37, -0.62);
    const int iterationBudgets[4] = {1, 2, 3, 20};
    for (int k = 0; k < 4; ++k) {
        Pipeline<uint32_t> fe(160, 128, 1);
        renderWarped(fe.prev[0], Warp{});
        renderWarped(fe.next[0], warp);
        fe.build();

        LKParams params;
        params.maxIterations = iterationBudgets[k];
        std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], 160, 128, warp,
                                                  params.winWidth, params.winHeight);
        BINCV_CHECK(pts.size() >= 4);
        std::vector<Point2f> out(pts.size());
        std::vector<uint8_t> st(pts.size());
        std::vector<float> er(pts.size());
        bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                              out.data(), st.data(), er.data(), pts.size(),
                                              params);

        const double halfX = 0.5 * static_cast<double>(params.winWidth - 1);
        const double halfY = 0.5 * static_cast<double>(params.winHeight - 1);
        double worst = 0.0;
        size_t compared = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (st[i] == 0) continue;
            // The window is the PREVIOUS frame's, anchored on the integer grid
            // (deviation (i)); the displacement is measured from the unrounded
            // previous position, which is what the kernel's `offX`/`offY` are.
            const double px = static_cast<double>(pts[i].x) - halfX;
            const double py = static_cast<double>(pts[i].y) - halfY;
            const Extent e = refClip(static_cast<long long>(std::floor(px)),
                                     static_cast<long long>(std::floor(py)), params.winWidth,
                                     params.winHeight, 160, 128);
            const double offX = (static_cast<double>(out[i].x) - halfX) - px;
            const double offY = (static_cast<double>(out[i].y) - halfY) - py;
            const double want = refMeanAbsDiff(fe.prev[0], fe.next[0], e, offX, offY);
            worst = std::max(worst, std::fabs(static_cast<double>(er[i]) - want));
            ++compared;
        }
        std::printf(" maxIterations=%2d %2zu points worst |err - per-pixel float| = %.3e\n",
                    params.maxIterations, compared, worst);
        BINCV_CHECK(compared >= 4);
        // Both sides sum the same terms in a different order and `err` is stored
        // as float, so only rounding separates them: 1e-6 on a quantity of order
        // 0.04 is four orders of magnitude below the smallest staleness the bug
        // produced (0.0001 at the default budget, 0.055 at one iteration).
        BINCV_CHECK(worst < 1e-6);
    }
}

// ===========================================================================
// A LEVEL NO LARGER THAN THE WINDOW IS IGNORED (deviation (vi))
//
// The reference stops BUILDING levels at the first one that is not strictly
// larger than winSize and truncates maxLevel; binCV cannot decline to build one,
// because the caller owns the pyramid, so it declines to USE one. Without the
// rule the repo's own 149x101 word-type case was tracking on a 38x26 level under
// a 31x31 window -- every window clipped, every point getting nearly the same A
// and b, and that estimate multiplied by 4 on the way down.
//
// The check is EQUALITY against the same call with the undersized levels never
// passed, which is the only formulation that cannot be satisfied by a cap that
// fires at the wrong level.
// ===========================================================================

BINCV_TEST(Flow, LevelsAtOrBelowTheWindowAreIgnored_uint32_t) {
    LKParams params;
    const Warp warp = translation(1.4, -0.7);
    const int w = 149, h = 101;

    Pipeline<uint32_t> fe(w, h, 4);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();

    const size_t usable = usableLevelCount(fe, params.winWidth, params.winHeight);
    std::printf("\n level sizes at %dx%d:", w, h);
    for (size_t i = 0; i < fe.prev.size(); ++i) {
        std::printf(" %dx%d%s", fe.prev[i].cols(), fe.prev[i].rows(),
                    (i + 1 == usable) ? " |" : "");
    }
    std::printf(" window %dx%d -> %zu of %zu levels usable\n", params.winWidth,
                params.winHeight, usable, fe.prev.size());
    BINCV_CHECK(usable < fe.prev.size());  // the case must actually exercise the cap

    std::vector<Point2f> pts =
        eligiblePoints(fe.dx[0], fe.dy[0], w, h, warp, params.winWidth, params.winHeight);
    BINCV_CHECK(pts.size() >= 3);

    std::vector<Point2f> withAll(pts.size()), withUsable(pts.size());
    std::vector<uint8_t> stAll(pts.size()), stUsable(pts.size());
    bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                          withAll.data(), stAll.data(), nullptr, pts.size(),
                                          params);
    bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), usable, pts.data(), withUsable.data(),
                                          stUsable.data(), nullptr, pts.size(), params);

    size_t mismatches = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (withAll[i].x != withUsable[i].x || withAll[i].y != withUsable[i].y ||
            stAll[i] != stUsable[i]) {
            ++mismatches;
        }
    }
    std::printf(" %zu points: passing 4 levels is BIT-IDENTICAL to passing %zu, mismatches=%zu\n",
                pts.size(), usable, mismatches);
    BINCV_CHECK_EQ(mismatches, size_t{0});

    // And the per-pixel float implementation, which derives the same cap from the
    // level sizes rather than from the kernel, agrees with both.
    std::vector<Point2f> want;
    std::vector<uint8_t> wantStatus;
    refTrack(fe, pts, want, wantStatus, params);
    double worst = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) {
        const double ex = static_cast<double>(withAll[i].x) - static_cast<double>(want[i].x);
        const double ey = static_cast<double>(withAll[i].y) - static_cast<double>(want[i].y);
        worst = std::max(worst, std::sqrt(ex * ex + ey * ey));
        if (stAll[i] != wantStatus[i]) ++mismatches;
    }
    std::printf(" vs per-pixel float with the same cap: worst %.3e px, %zu status mismatches\n",
                worst, mismatches);
    BINCV_CHECK_EQ(mismatches, size_t{0});
    BINCV_CHECK(worst < 0.01);
}

// ===========================================================================
// THE LOSS RULES, DRIVEN TO FIRE
// ===========================================================================

BINCV_TEST(Flow, LossRules_uint32_t) {
    LKParams params;

    // Rule 2 -- a blank frame has no gradient anywhere, so every window is
    // singular and every point must be lost.
    {
        Pipeline<uint32_t> fe(96, 72, 2);
        fe.prev[0].fill(false);
        fe.next[0].fill(false);
        fe.build();
        std::vector<Point2f> pts{{40.0f, 30.0f}, {50.0f, 40.0f}};
        std::vector<Point2f> out(2);
        std::vector<uint8_t> st(2);
        std::vector<float> er(2);
        bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                              out.data(), st.data(), er.data(), 2, params);
        BINCV_CHECK_EQ(st[0], uint8_t{0});
        BINCV_CHECK_EQ(st[1], uint8_t{0});
        BINCV_CHECK_EQ(er[0], 0.0f);
    }

    // Rule 1 -- the window's origin out of range. At level 0 with a 31x31 window
    // the anchor is `p - 15`, so a point at -20 is a full window off the frame.
    {
        Pipeline<uint32_t> fe(96, 72, 1);
        renderWarped(fe.prev[0], Warp{});
        renderWarped(fe.next[0], translation(1.0, 0.0));
        fe.build();
        std::vector<Point2f> pts{{-64.0f, 30.0f}, {200.0f, 30.0f}, {40.0f, -64.0f},
                                 {40.0f, 200.0f}, {40.0f, 30.0f}};
        std::vector<Point2f> out(pts.size());
        std::vector<uint8_t> st(pts.size());
        bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                              out.data(), st.data(), nullptr, pts.size(), params);
        BINCV_CHECK_EQ(st[0], uint8_t{0});
        BINCV_CHECK_EQ(st[1], uint8_t{0});
        BINCV_CHECK_EQ(st[2], uint8_t{0});
        BINCV_CHECK_EQ(st[3], uint8_t{0});
        BINCV_CHECK_EQ(st[4], uint8_t{1});
    }

    // A point that names no pixel -- a NaN, an infinity, or past 2^24 -- is lost before
    // anything converts it, on every arm and arithmetic form, and so is a guess that
    // names none. The point beside them is tracked as if it were alone.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        Pipeline<uint32_t> fe(96, 72, 2);
        renderWarped(fe.prev[0], Warp{});
        renderWarped(fe.next[0], translation(1.0, 0.0));
        fe.build();
        const std::vector<Point2f> pts{{nan, 30.0f},          {40.0f, inf}, {-inf, nan},
                                       {4294967296.0f, 30.0f}, {40.0f, 30.0f}};
        const std::vector<Point2f> guesses{{nan, 30.0f}, {40.0f, -inf}, {1e30f, 30.0f},
                                           {40.0f, nan}, {40.0f, 30.0f}};
        const std::vector<Point2f> same(pts.size(), Point2f{40.0f, 30.0f});
        const auto run = [&](const std::vector<Point2f>& from, std::vector<Point2f> to,
                             const LKParams& p) {
            std::vector<uint8_t> st(from.size(), uint8_t{7});
            std::vector<float> er(from.size(), -1.0f);
            bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(),
                                                  from.data(), to.data(), st.data(), er.data(),
                                                  from.size(), p);
            for (size_t i = 0; i + 1 < from.size(); ++i) {
                BINCV_CHECK_EQ(st[i], uint8_t{0});
                BINCV_CHECK_EQ(er[i], 0.0f);
            }
            BINCV_CHECK_EQ(st[4], uint8_t{1});
            return to[4];
        };
        for (const bincv::LKArithmetic arith :
             {bincv::LKArithmetic::Double, bincv::LKArithmetic::Float,
              bincv::LKArithmetic::Fixed}) {
            for (const bool batch : {true, false}) {
                bincv::impl::lkBatchEnabled() = batch;
                LKParams p = params;
                p.arithmetic = arith;
                Point2f alone;
                uint8_t st = 0;
                bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(),
                                                      &same[4], &alone, &st, nullptr, 1, p);
                const Point2f beside = run(pts, same, p);
                p.useInitialFlow = true;
                const Point2f seeded = run(same, guesses, p);
                BINCV_CHECK(beside.x == alone.x && beside.y == alone.y);
                BINCV_CHECK(seeded.x == alone.x && seeded.y == alone.y);
            }
        }
        bincv::impl::lkBatchEnabled() = true;
    }

    // Rule 3, ON THE POSITION THAT IS RETURNED. The in-loop test runs at the top
    // of each iteration, so the LAST step can carry a point out of range after it
    // has already passed -- and `status` describes the position the caller gets.
    // With one iteration allowed, the point below starts at a legal origin (46 of
    // a 48-wide level, a window almost entirely clipped away, which is legal
    // under rule 1) and its single step lands the origin at 48, one past the end.
    // The reference makes exactly this test in exactly this place, but only when
    // `err` was requested; here it is unconditional (deviation (vii)), so the
    // case is run BOTH ways and must agree.
    {
        Pipeline<uint32_t> fe(48, 48, 1);
        renderWarped(fe.prev[0], Warp{});
        renderWarped(fe.next[0], translation(3.0, 0.0));
        fe.build();
        LKParams one = params;
        one.maxIterations = 1;
        const std::vector<Point2f> pts{{61.0f, 21.0f}};
        const double half = 0.5 * static_cast<double>(one.winWidth - 1);
        const long long anchor = static_cast<long long>(std::floor(61.0 - half));
        BINCV_CHECK(anchor >= -one.winWidth && anchor < 48);  // rule 1 does NOT fire

        for (int withErr = 0; withErr < 2; ++withErr) {
            std::vector<Point2f> out(1);
            std::vector<uint8_t> st(1, uint8_t{1});
            std::vector<float> er(1, -1.0f);
            bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                                  out.data(), st.data(),
                                                  (withErr != 0) ? er.data() : nullptr, 1, one);
            const long long finalOrigin =
                static_cast<long long>(std::floor(static_cast<double>(out[0].x) - half));
            // The fixture must actually produce an out-of-range RETURNED origin,
            // or the case proves nothing.
            BINCV_CHECK(finalOrigin >= 48);
            BINCV_CHECK_EQ(st[0], uint8_t{0});
            if (withErr != 0) BINCV_CHECK_EQ(er[0], 0.0f);
        }
    }

    // Degenerate arguments are values, not errors -- AND EVERY OUT ENTRY IS
    // WRITTEN, which is the documented contract. A zero-level call that returned
    // before the initialization loop would leave `status` and `err` holding whatever
    // the caller's buffer held; the poison below is what makes that visible
    // rather than accidentally-correct on a zeroed vector.
    {
        std::vector<Point2f> pts{{1.0f, 1.0f}, {7.0f, 9.0f}};
        std::vector<Point2f> out{{-1.0f, -1.0f}, {-1.0f, -1.0f}};
        std::vector<uint8_t> st{uint8_t{7}, uint8_t{7}};
        std::vector<float> er{-1.0f, -1.0f};
        bincv::calcOpticalFlowPyrLK<uint32_t>(nullptr, 0, pts.data(), out.data(), st.data(),
                                              er.data(), pts.size(), params);
        for (size_t i = 0; i < pts.size(); ++i) {
            BINCV_CHECK_EQ(st[i], uint8_t{0});   // no level -> nothing was tracked
            BINCV_CHECK_EQ(er[i], 0.0f);
            BINCV_CHECK_EQ(out[i].x, pts[i].x);  // last estimate is the point itself
            BINCV_CHECK_EQ(out[i].y, pts[i].y);
        }

        Pipeline<uint32_t> fe(64, 64, 1);
        fe.build();
        bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                              out.data(), st.data(), nullptr, 0, params);
        BINCV_CHECK(true);  // zero points is a no-op
    }
}

// ===========================================================================
// NO HEAP
// ===========================================================================

BINCV_TEST(Flow, NoHeapInTheTracker_uint32_t) {
    Pipeline<uint32_t> fe(128, 96, 3);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], translation(1.25, 0.5));
    fe.build();

    LKParams params;
    std::vector<Point2f> pts{{40.0f, 40.0f}, {60.0f, 50.0f}, {70.0f, 30.0f}};
    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> st(pts.size());
    std::vector<float> er(pts.size());

    const std::size_t before = g_newCount;
    bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                          out.data(), st.data(), er.data(), pts.size(), params);
    const std::size_t during = g_newCount - before;
    std::printf(" operator new across calcOpticalFlowPyrLK: %zu\n", during);
    BINCV_CHECK_EQ(during, std::size_t{0});

    // The counter is exercised, so that the zero above is a reading and not a
    // blind spot -- the idiom tests/test_covariance.cpp established.
    const std::size_t probeBefore = g_newCount;
    {
        std::vector<double> probe(8, 1.0);
        BINCV_CHECK(probe.size() == 8);
    }
    struct alignas(64) OverAligned { double v[8]; };
    {
        OverAligned* p = new OverAligned();
        BINCV_CHECK(p != nullptr);
        delete p;
    }
    // Read the counter into a local BEFORE the check: BINCV_CHECK_EQ names its
    // argument twice, once in the condition and once inside std::to_string, and
    // std::to_string allocates -- so the counter would be moved by the very act of
    // reading it, in an order the standard does not fix.
    const std::size_t probeAllocs = g_newCount - probeBefore;
    BINCV_CHECK_EQ(probeAllocs, std::size_t{2});
}

// ===========================================================================
// THE FOOTPRINT OF THE FULL PIPELINE -- the number the memory claim rests on
// ===========================================================================

namespace {
/// @brief FNV-1a over the exact bytes of a ranked corner prefix -- coordinates and
/// the response's exact `float` bits.
/// @note The element-for-element comparison of the two shapes still happens, in
/// full, in the scaffolding block below; this exists so that the two MEASURED
/// peak windows can each re-check the answer without holding the other
/// shape's array live inside the window being measured. A buffer carried
/// across the boundary purely to compare against would land in the peak and
/// corrupt the reading it was carried through.
std::uint64_t cornerDigest(const Corner* c, std::size_t n) {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void* p, std::size_t bytes) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < bytes; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    mix(&n, sizeof(n));
    for (std::size_t i = 0; i < n; ++i) {
        mix(&c[i].x, sizeof(c[i].x));
        mix(&c[i].y, sizeof(c[i].y));
        mix(&c[i].response, sizeof(c[i].response));
    }
    return h;
}
} // namespace


BINCV_TEST(Flow, PipelineFootprint_640x480) {
    constexpr int W = 640;
    constexpr int H = 480;
    constexpr int LEVELS = 4;   // the reference pipeline's parameters: lk_max_level 3
    constexpr int POINTS = 200; // the reference pipeline's maximum corner count
    using Word = uint32_t;      //

    std::printf("\n PEAK FOOTPRINT OF THE FULL PIPELINE, %dx%d, %d pyramid levels,\n"
                " 1 bit per level, uint32_t words. THE TWO TOTALS ARE READ OFF A LIVE-BYTE\n"
                " HIGH-WATER MARK, not summed from a list of buffers, and the per-stage rows\n"
                " are then required to ACCOUNT for that reading exactly.\n", W, H, LEVELS);

    // THE BASELINE. Everything the test harness itself has on the heap before the
    // pipeline exists. Every peak below is reported as `high-water - baseline`, so
    // gtest's own allocations are outside the number rather than inside it.
    const std::size_t baseline = g_liveBytes;

    // ---- stage 1: denoise -------------------------------------------------
    // The incoming binarized frame. denoiseMedian3 writes into pyramid level 0,
    // so the only buffer this stage owns is its source.
    BinMat<Word> incoming(W, H);
    BinMat<Word> incomingNext(W, H);
    renderWarped(incoming, translation(0.0, 0.0));
    renderWarped(incomingNext, translation(1.4, -0.7));

    Pipeline<Word> fe(W, H, LEVELS);

    const std::size_t beforeDenoise = g_newCount;
    bincv::denoiseMedian3<Word>(incoming.constView(), fe.prev[0].view());
    bincv::denoiseMedian3<Word>(incomingNext.constView(), fe.next[0].view());
    const std::size_t denoiseAllocs = g_newCount - beforeDenoise;

    // ---- stages 2 and 3: pyramid and derivative ---------------------------
    const std::size_t beforeBuild = g_newCount;
    fe.runKernels();
    const std::size_t buildAllocs = g_newCount - beforeBuild;
    fe.bindLevels();

    // ---- stage 5's buffers, allocated NOW ---------------------------------
    // The track stage owns four fixed-size arrays. They are allocated before either
    // peak window so that both windows contain the WHOLE pipeline and the two
    // readings differ by exactly one thing: the corner stage's response storage.
    std::vector<Point2f> prevPts(POINTS);
    std::vector<Point2f> nextPts(POINTS);
    std::vector<uint8_t> status(POINTS);
    std::vector<float> errs(POINTS);

    GoodFeaturesParams gftt;

    // ---- SCAFFOLDING: the equality, and the survivor count ----------------
    // THIS BLOCK IS NOT MEASURED AND SAYS SO. It holds both shapes' outputs at once
    // -- which is the only way to compare them element for element -- plus a W*H
    // probe buffer that cannot truncate. All of it is destroyed before either peak
    // window is armed. What survives is three scalars and a digest.
    std::size_t candidateCount = 0;
    std::size_t refCount = 0;
    std::uint64_t refDigest = 0;
    {
        std::vector<float> probeStorage(static_cast<std::size_t>(W) * static_cast<std::size_t>(H),
                                        0.0f);
        ResponseMap probeMap{probeStorage.data(), static_cast<std::size_t>(W),
                             static_cast<std::size_t>(H), static_cast<std::size_t>(W)};
        std::vector<Corner> probe(static_cast<std::size_t>(W) * static_cast<std::size_t>(H));
        const CornerResult probeResult = bincv::goodFeaturesToTrack(fe.dx[0], fe.dy[0], gftt,
                                                                    probeMap, probe.data(),
                                                                    probe.size());
        BINCV_CHECK_EQ(probeResult.candidatesTruncated, false);
        BINCV_CHECK(probeResult.count > 0);
        candidateCount = probeResult.candidatesRanked;
        refCount = probeResult.count;
        refDigest = cornerDigest(probe.data(), probeResult.candidatesRanked);

        // The ring, against the map, on the pipeline's own content -- the whole
        // ranked prefix, coordinates and exact float bits.
        std::vector<float> ringStorage(bincv::kResponseRingRows * static_cast<std::size_t>(W),
                                       0.0f);
        ResponseMap ring{ringStorage.data(), static_cast<std::size_t>(W),
                         bincv::kResponseRingRows, static_cast<std::size_t>(W)};
        std::vector<Corner> streamCorners(candidateCount);
        const CornerResult streamResult = bincv::goodFeaturesToTrackStreaming(
            fe.dx[0], fe.dy[0], gftt, ring, streamCorners.data(), streamCorners.size());
        BINCV_CHECK_EQ(streamResult.count, refCount);
        BINCV_CHECK_EQ(streamResult.candidatesRanked, candidateCount);
        BINCV_CHECK_EQ(streamResult.candidatesTruncated, false);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < candidateCount; ++i) {
            if (streamCorners[i].x != probe[i].x || streamCorners[i].y != probe[i].y ||
                streamCorners[i].response != probe[i].response) {
                ++differing;
            }
        }
        BINCV_CHECK_EQ(differing, std::size_t{0});
    }

    // ---- READING 1: the frame-map pipeline's peak -------------------------
    // Sized to the MEASURED NMS survivor count, which is what / this did:
    // the array is also the candidate buffer, so an over-sized one would inflate
    // the footprint and an under-sized one would truncate.
    //
    // NOTHING INSIDE EITHER MEASURED WINDOW MAY ASSERT. `BINCV_CHECK_EQ` builds its
    // message eagerly -- `std::to_string(actual)` runs whether the check passes or
    // not -- so a check inside the window allocates a few hundred bytes and lands
    // in the high-water mark being read. That is not hypothetical: the first
    // version of this rewrite asserted inside the window and the two readings
    // disagreed by 313 B. The windows therefore only RECORD; every assertion is
    // made after the buffers are gone.
    std::size_t framePeak = 0;
    std::size_t cornerAllocs = 0;
    std::size_t trackAllocs = 0;
    std::size_t responseBytes = 0;
    std::size_t candidateBytes = 0;
    std::size_t frameCount = 0;
    std::size_t frameRanked = 0;
    bool frameTruncated = true;
    std::uint64_t frameDigest = 0;
    {
        armPeak();
        std::vector<float> responseStorage(static_cast<std::size_t>(W) *
                                               static_cast<std::size_t>(H), 0.0f);
        ResponseMap response{responseStorage.data(), static_cast<std::size_t>(W),
                             static_cast<std::size_t>(H), static_cast<std::size_t>(W)};
        std::vector<Corner> corners(candidateCount);
        const std::size_t beforeCorner = g_newCount;
        const CornerResult cornerResult = bincv::goodFeaturesToTrack(fe.dx[0], fe.dy[0], gftt,
                                                                    response, corners.data(),
                                                                    corners.size());
        cornerAllocs = g_newCount - beforeCorner;
        frameCount = cornerResult.count;
        frameRanked = cornerResult.candidatesRanked;
        frameTruncated = cornerResult.candidatesTruncated;
        frameDigest = cornerDigest(corners.data(), cornerResult.candidatesRanked);
        responseBytes = responseStorage.size() * sizeof(float);
        candidateBytes = corners.size() * sizeof(Corner);

        // Stage 5 runs here, on the frame-map form's corners, so the track stage's
        // buffers are inside the window that is measured rather than beside it.
        const std::size_t used = std::min<std::size_t>(cornerResult.count, POINTS);
        for (std::size_t i = 0; i < used; ++i) {
            prevPts[i] = Point2f{static_cast<float>(corners[i].x),
                                 static_cast<float>(corners[i].y)};
        }
        const std::size_t beforeTrack = g_newCount;
        bincv::calcOpticalFlowPyrLK<Word>(fe.levels.data(), fe.levels.size(), prevPts.data(),
                                          nextPts.data(), status.data(), errs.data(), used);
        trackAllocs = g_newCount - beforeTrack;
        // READ AT THE HIGH-WATER MARK, before anything in this scope is freed.
        framePeak = g_peakBytes - baseline;
    }
    BINCV_CHECK_EQ(frameTruncated, false);
    BINCV_CHECK_EQ(frameCount, refCount);
    BINCV_CHECK_EQ(frameRanked, candidateCount);
    BINCV_CHECK_EQ(frameDigest, refDigest);

    // ---- READING 2: the streaming pipeline's peak -------------------------
    // THE FRAME MAP IS GONE. It was destroyed when the scope above closed, which is
    // the point: a table that prints a streaming peak while a 1 228 800 B float map
    // is still live is not measuring the streaming shape.
    std::size_t streamPeak = 0;
    std::size_t streamAllocs = 0;
    std::size_t streamTrackAllocs = 0;
    std::size_t ringBytes = 0;
    std::size_t streamCount = 0;
    std::size_t streamRanked = 0;
    bool streamTruncated = true;
    std::uint64_t streamDigest = 0;
    {
        armPeak();
        std::vector<float> ringStorage(bincv::kResponseRingRows * static_cast<std::size_t>(W),
                                       0.0f);
        ResponseMap ring{ringStorage.data(), static_cast<std::size_t>(W),
                         bincv::kResponseRingRows, static_cast<std::size_t>(W)};
        std::vector<Corner> streamCorners(candidateCount);
        const std::size_t beforeStream = g_newCount;
        const CornerResult streamResult = bincv::goodFeaturesToTrackStreaming(
            fe.dx[0], fe.dy[0], gftt, ring, streamCorners.data(), streamCorners.size());
        streamAllocs = g_newCount - beforeStream;
        streamCount = streamResult.count;
        streamRanked = streamResult.candidatesRanked;
        streamTruncated = streamResult.candidatesTruncated;
        streamDigest = cornerDigest(streamCorners.data(), streamResult.candidatesRanked);
        ringBytes = ringStorage.size() * sizeof(float);

        const std::size_t used = std::min<std::size_t>(streamResult.count, POINTS);
        for (std::size_t i = 0; i < used; ++i) {
            prevPts[i] = Point2f{static_cast<float>(streamCorners[i].x),
                                 static_cast<float>(streamCorners[i].y)};
        }
        const std::size_t beforeTrack = g_newCount;
        bincv::calcOpticalFlowPyrLK<Word>(fe.levels.data(), fe.levels.size(), prevPts.data(),
                                          nextPts.data(), status.data(), errs.data(), used);
        streamTrackAllocs = g_newCount - beforeTrack;
        streamPeak = g_peakBytes - baseline;
    }
    BINCV_CHECK_EQ(streamTruncated, false);
    BINCV_CHECK_EQ(streamCount, refCount);
    BINCV_CHECK_EQ(streamRanked, candidateCount);
    BINCV_CHECK_EQ(streamDigest, refDigest);

    // ---- the attribution, and the requirement that it ADD UP --------------
    const std::size_t wordBytes = sizeof(Word);
    std::size_t pyramidBytes = 0, derivativeBytes = 0;
    for (int i = 0; i < LEVELS; ++i) {
        pyramidBytes += (fe.prev[static_cast<std::size_t>(i)].sizeInWords() +
                         fe.next[static_cast<std::size_t>(i)].sizeInWords()) * wordBytes;
        derivativeBytes += (fe.dx[static_cast<std::size_t>(i)].sizeInWords() +
                            fe.dy[static_cast<std::size_t>(i)].sizeInWords()) * wordBytes;
    }
    const std::size_t denoiseBytes = (incoming.sizeInWords() + incomingNext.sizeInWords()) *
                                     wordBytes;
    const std::size_t cornerBytes = responseBytes + candidateBytes;
    const std::size_t trackBytes = (prevPts.size() + nextPts.size()) * sizeof(Point2f) +
                                   status.size() * sizeof(uint8_t) +
                                   errs.size() * sizeof(float);
    const std::size_t total = denoiseBytes + pyramidBytes + derivativeBytes + cornerBytes +
                              trackBytes;
    // THE CONTAINER BOOKKEEPING NO STAGE OWNS: the vectors of BinMat/TernaryMat
    // objects inside `Pipeline` and its `levels` bundle. Named and printed rather
    // than folded into a stage, because the two readings must differ by the
    // response storage ALONE, and that is only checkable if the residual is stated.
    const std::size_t bookkeeping = framePeak - total;

    auto row = [&](const char* name, const char* what, std::size_t bytes) {
        std::printf(" %-12s %-46s %9zu B %5.1f%%\n", name, what, bytes,
                    100.0 * static_cast<double>(bytes) / static_cast<double>(total));
    };
    std::printf(" %-12s %-46s %9s %6s\n", "STAGE", "BUFFERS IT OWNS", "BYTES", "SHARE");
    row("denoise", "2 incoming frames, 1 bit/px (dst is pyramid L0)", denoiseBytes);
    row("pyramid", "2 x 4 levels, 1 bit/px", pyramidBytes);
    row("derivative", "dx+dy ternary, 2 bits/px, prev pyramid only", derivativeBytes);
    row("corner", "float response map + candidate array (see note)", cornerBytes);
    row("track", "prevPts/nextPts/status/err, 200 points", trackBytes);
    std::printf(" %-12s %-46s %9zu B\n", "TOTAL", "", total);
    std::printf(" MEASURED PEAK (live-byte high-water mark, harness baseline removed):"
                " %zu B\n = the rows above + %zu B of container bookkeeping no stage owns"
                " (vectors of BinMat/TernaryMat and the LKLevel bundle)\n", framePeak,
                bookkeeping);
    std::printf(" of which the float response map alone: %zu B (%.1f%%), %zu candidates"
                " (%zu B)\n", responseBytes,
                100.0 * static_cast<double>(responseBytes) / static_cast<double>(total),
                candidateCount, candidateBytes);
    // THE ONE CONTENT-DEPENDENT TERM, SAID PLAINLY. Every other row is fixed by
    // the frame size; the candidate array is sized by how many NMS survivors this
    // frame happens to have, so the total is a PER-FRAME READING and not an upper
    // bound. A deployed caller cannot know the count in advance and must either
    // provision for it or accept truncation; provisioning the structural maximum
    // (W*H) would be 3 686 400 B and would make the candidate array, not the
    // response map, the dominant term. The real-frame case prints the same count
    // on decoded content, which is where the observed range comes from.
    std::printf(" the candidate array is the ONLY content-dependent row: %zu B here"
                " (%.1f%% of the total); provisioning W*H would be %zu B\n",
                candidateBytes, 100.0 * static_cast<double>(candidateBytes) /
                                    static_cast<double>(total),
                static_cast<std::size_t>(W) * static_cast<std::size_t>(H) * sizeof(Corner));
    std::printf(" operator new inside the kernels: denoise %zu, pyramid+derivative %zu,"
                " corner %zu, corner-streaming %zu, track %zu/%zu\n", denoiseAllocs, buildAllocs,
                cornerAllocs, streamAllocs, trackAllocs, streamTrackAllocs);

    // ---- THE SAME TABLE WITH THE STREAMING CORNER STAGE ---------------
    // Same five stages, same accounting, one row replaced -- so the 71.4% row can
    // be read directly against its replacement rather than against a projection.
    //
    // The 16 B of carry the streaming form keeps for the two GLOBAL properties -- a
    // running maximum, a running retained count and the strongest discarded
    // response -- is NOT on the heap and therefore cannot appear in the reading. It
    // is added to the attributed total explicitly and labeled as the one term here
    // that is counted rather than read, because a measurement said every byte of carry comes
    // off the saving and rounding it away would be the easy lie.
    const std::size_t streamCarryBytes = 2 * sizeof(float) + sizeof(std::size_t);
    const std::size_t streamCornerBytes = ringBytes + candidateBytes + streamCarryBytes;
    const std::size_t streamTotal = denoiseBytes + pyramidBytes + derivativeBytes +
                                    streamCornerBytes + trackBytes;
    std::printf("\n THE SAME PIPELINE WITH the STREAMING CORNER STAGE (identical corners,\n"
                " asserted above -- count, coordinates, order and CornerResult):\n");
    std::printf(" %-12s %-46s %9s %6s\n", "STAGE", "BUFFERS IT OWNS", "BYTES", "SHARE");
    auto srow = [&](const char* name, const char* what, std::size_t bytes) {
        std::printf(" %-12s %-46s %9zu B %5.1f%%\n", name, what, bytes,
                    100.0 * static_cast<double>(bytes) / static_cast<double>(streamTotal));
    };
    srow("denoise", "2 incoming frames, 1 bit/px (dst is pyramid L0)", denoiseBytes);
    srow("pyramid", "2 x 4 levels, 1 bit/px", pyramidBytes);
    srow("derivative", "dx+dy ternary, 2 bits/px, prev pyramid only", derivativeBytes);
    srow("corner", "3-row float ring + candidate array + 3 scalars", streamCornerBytes);
    srow("track", "prevPts/nextPts/status/err, 200 points", trackBytes);
    std::printf(" %-12s %-46s %9zu B\n", "TOTAL", "", streamTotal);
    std::printf(" MEASURED PEAK (same high-water mark, frame map DESTROYED first):"
                " %zu B\n = the rows above - %zu B of stack carry + %zu B of the same"
                " container bookkeeping\n", streamPeak, streamCarryBytes, bookkeeping);
    std::printf(" corner stage %zu B -> %zu B (%.2fx); pipeline %zu B -> %zu B (%.2fx)\n",
                cornerBytes, streamCornerBytes,
                static_cast<double>(cornerBytes) / static_cast<double>(streamCornerBytes), total,
                streamTotal, static_cast<double>(total) / static_cast<double>(streamTotal));
    std::printf(" the ring is %zu B and the carry %zu B; the candidate array (%zu B) is now\n"
                " the corner stage's dominant term, and it is the one content-dependent row\n",
                ringBytes, streamCarryBytes, candidateBytes);

    // THE ATTRIBUTION MUST ACCOUNT FOR THE READING, EXACTLY.
    //
    // This is what makes the two totals measurements rather than sums over a list
    // of buffers someone remembered to write down. `framePeak` and `streamPeak` are
    // high-water marks over LIVE BYTES: any heap buffer anywhere in the pipeline --
    // including one acquired inside a kernel, which no enumeration can see -- lands
    // in them. Requiring the stage rows to reproduce them to the byte means a
    // buffer that appears without a row fails here.
    //
    // The residual is the same in both readings BY CHECK, not by assumption, so the
    // saving below is a difference of two measurements of the same thing.
    //
    // WHAT THIS READING STILL CANNOT SEE, SAID PLAINLY: it is a HEAP high-water
    // mark. A kernel that kept a frame-sized `static` array, or one that put a
    // frame-sized array on the stack, would not move it -- measured, by mutating
    // `goodFeaturesToTrackStreaming` to hold a `static float[640*480]`: the BSS of
    // the test binary grows from 648 B to 1 229 464 B and every number here is
    // unchanged (29/29 checks still pass). What
    // covers that is the no-heap rule's companion -- scratch is CALLER-PROVIDED
    // -- and reading the header, not this case. A heap buffer anywhere,
    // including one allocated and freed INSIDE a kernel, does move it: the same
    // mutation spelled `new float[640*480]... delete` fails the two checks below
    // (streaming peak 1 730 912 B against 502 112 B).
    BINCV_CHECK_EQ(framePeak, total + bookkeeping);
    BINCV_CHECK_EQ(streamPeak, streamTotal - streamCarryBytes + bookkeeping);
    BINCV_CHECK(bookkeeping < ringBytes);
    // The saving, read: the two windows differ by the response storage alone.
    BINCV_CHECK_EQ(framePeak - streamPeak, responseBytes - ringBytes);

    // The saving gate, evaluated in the place that can actually fail: if a
    // later change puts the streaming pipeline back above 750 000 B, the
    // footprint claim has gone and this says so rather than a report nobody re-ran.
    BINCV_CHECK(streamTotal <= 750000);
    BINCV_CHECK(streamAllocs == 0);
    // The claim, NEGATED -- and negated in a form that can actually fail.
    // `ring < everything else` is near-vacuous at 7 680 B against 492 784 B and
    // tests nothing. These two do: the response storage must be smaller than every
    // other stage in the table, and the corner stage must no longer be the largest
    // stage in the pipeline at all. Either is false the moment the ring grows with
    // the frame again.
    BINCV_CHECK(ringBytes < denoiseBytes && ringBytes < pyramidBytes &&
                ringBytes < derivativeBytes);
    BINCV_CHECK(ringBytes < candidateBytes);
    BINCV_CHECK(streamCornerBytes < derivativeBytes);

    // NO HEAP inside any kernel.
    BINCV_CHECK_EQ(denoiseAllocs, std::size_t{0});
    BINCV_CHECK_EQ(buildAllocs, std::size_t{0});
    BINCV_CHECK_EQ(cornerAllocs, std::size_t{0});
    BINCV_CHECK_EQ(trackAllocs, std::size_t{0});
    BINCV_CHECK_EQ(streamTrackAllocs, std::size_t{0});

    // The prediction, pinned. The float response map is 4 B/pixel where
    // every other plane in the pipeline is 1 or 2 BITS per pixel, so it is
    // expected to dominate. If a future change moves the dominant term, this
    // fails here rather than in a report nobody re-ran.
    // The assertion is the expression the line below PRINTS, candidate array
    // included. Spelled `pyramid + derivative + denoise + track` it omitted the
    // candidate row -- the second-largest term and the only one that moves with
    // content -- so it compared 1 228 800 B against a constant and could not fail
    // at this frame size for any content, while the printed sentence could flip.
    BINCV_CHECK(responseBytes > total - responseBytes);
    std::printf(" the response map %s the rest of the pipeline combined.\n",
                (responseBytes > total - responseBytes) ? "EXCEEDS" : "does not exceed");

    // A SCALE REFERENCE, AND EXPLICITLY NOT THE DENOMINATOR. A performance claim
    // needs the comparison to be "OpenCV doing the same semantic operation on
    // the same binary content stored as CV_8U" -- for this pipeline that is two
    // CV_8U frames, two winSize-padded CV_8U pyramids, CV_16S derivatives and the
    // same float response map, and none of it is computed here. Building and
    // measuring that pipeline is. What the ratio below says is only
    // how the binCV pipeline's peak compares with a single raw 640x480 frame, so
    // that the table has a familiar unit; it is not a memory win and must not be
    // quoted as one.
    const std::size_t oneByteFrame = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    std::printf(" SCALE REFERENCE (not the CV_8U denominator, which is):"
                " whole pipeline = %.2f x ONE raw CV_8U 640x480 frame (%zu B)\n",
                static_cast<double>(total) / static_cast<double>(oneByteFrame), oneByteFrame);
}

// ===========================================================================
// THE REAL FRAME -- same harness, same tolerance, decoded content
//
// READ THE VERDICT COLUMN. The tolerance stated at the top of this file is MET on
// synthetic texture and is NOT MET here, and this case is written to say so rather
// than to be widened until it passes. What it asserts is what it can assert
// without taking a decision this file is not entitled to take: that a stationary
// frame tracks EXACTLY, that the bit-parallel implementation agrees with the
// per-pixel float one on this content too -- and the direction and the SPLIT of
// the effects that explain the miss.
//
// THERE ARE TWO INDEPENDENT FAILURE MODES HERE, AND AN EARLIER VERSION OF THIS
// FILE ATTRIBUTED BOTH OF THEM TO THE PYRAMID. They are separated below because
// / this is scoped by which is which.
//
// (1) A LEVEL-0 FAILURE MODE, WITH NO PYRAMID INVOLVED AT ALL. On this content
// a 31x31 window at ONE level tracks an AXIS-ALIGNED 1 px translation to
// 0.002 px RMS -- and the DIAGONAL one, (1,1), to 0.75 px, with 28% of the
// points returning EXACTLY zero flow while ground truth moved by 1.41 px.
// Those points are a stationary point of the iteration, not a rejection:
// `b1 = b2 = 0` at zero displacement, on a one-pixel-wide edge map whose
// gradients along the two axes are the same pixels. The old banner's "level
// 0 tracks a 1-pixel translation to 0.002 px RMS" was true only of the
// axis-aligned case it happened to measure. It is why the sub-pixel table
// misses the tolerance at ONE level, where there is no pyramid to blame.
//
// (2) A PYRAMID FAILURE MODE, WHICH IS REAL AND IS **PART** BIT DEPTH AND
// **PART** CLIPPING. Accuracy degrades monotonically as 1-bit levels are
// added: 0.0017 px RMS at one level to 3.25 px at four for a 1 px shift.
// Two things move together there and this case measures them apart, by
// running the SAME warp over the subset of points whose window is fully
// inside EVERY level. On that subset the 1 px shift gives 1.47 px at four
// levels instead of 3.25 -- so roughly half of the headline number is the
// coarse-level window CLIPPING binCV chose over the reference's 1.24x padded
// levels (deviation (ii)), an accuracy cost of that decision that had never
// been measured. The other half survives the control: 0.0024 px at one level
// to 1.47 px at four, on windows that never clip at any level, is still a
// 600x degradation and still six times the tolerance, so a level whose
// pixels are BITS genuinely cannot localise sub-pixel motion, and /
// remains a precondition. What it is NOT is the whole story.
//
// AND THE REJECTION THRESHOLD REJECTS NOTHING HERE. `lk_min_eig_threshold: 0.001`
// against a smallest measured `referenceMinEig` of 0.033 on these points -- a
// factor of 33. Every one of 102 points comes back tracked in every case above,
// including the stuck ones, which is why T3 grew its second half (see the top of
// the file): a status byte is not evidence of tracking. Outside the blank-frame
// case in Flow.LossRules, loss rule 2 is untested on real content because it
// never fires on real content.
// ===========================================================================


// ---------------------------------------------------------------------------
// the N-BIT TRACKER.
//
// ops/opticalFlow.hpp grew a generic-N path so that this can ask its question at
// all -- a pyramid level deeper than one bit was not previously trackable. Two
// things have to be true before any accuracy number measured on it means
// anything, and both are checked here rather than argued:
//
// 1. AT N == 1 THE GENERIC PATH MUST BE THE HAND-WRITTEN PATH. Not close --
// identical. The 1-bit tracker is the one every result in this was measured
// on, so if the generic route disagreed with it at the depth both express,
// every depth comparison would be measuring the rewrite rather than the
// depth.
// 2. AT N > 1 THE BIT-SLICED RESIDUAL MUST BE EXACT. There is no hand-written
// path to compare against there, so the control is a per-pixel loop in
// `long long` that knows nothing about bit-slicing -- the same shape of
// control `refTrack` is for the 1-bit residual.
// ---------------------------------------------------------------------------
namespace {

/// @brief Per-pixel `sum(V * G)` over a clipped window, in exact integers.
/// @note Deliberately naive and deliberately NOT bit-sliced: it reads pixel
/// VALUES through QuantMat::at and multiplies them. It reproduces
/// displacedRow's BORDER_REPLICATE by clamping, which is the one piece of
/// the kernel's behavior a per-pixel control still has to model.
template <size_t N, typename WordType>
unsigned replicatedAt(const bincv::QuantMat<N, WordType>& m, long long x, long long y) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x > m.cols() - 1) x = m.cols() - 1;
    if (y > m.rows() - 1) y = m.rows() - 1;
    return m.at(static_cast<int>(y), static_cast<int>(x));
}

/// @brief The ten sums `impl::residualSums` produces, computed pixel by pixel.
template <size_t N, typename WordType>
void referenceResidualSums(const bincv::QuantMat<N, WordType>& prev,
                           const bincv::QuantMat<N, WordType>& next,
                           const bincv::SignedQuantMat<N, WordType>& dx,
                           const bincv::SignedQuantMat<N, WordType>& dy, const bincv::Rect& window,
                           long long tapX, long long tapY, long long (&outX)[5],
                           long long (&outY)[5]) {
    for (int k = 0; k < 5; ++k) { outX[k] = 0; outY[k] = 0; }
    const int x0 = std::max(0, window.x);
    const int y0 = std::max(0, window.y);
    const int x1 = std::min(prev.cols(), window.x + window.width);
    const int y1 = std::min(prev.rows(), window.y + window.height);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const long long gx = dx.at(y, x);
            const long long gy = dy.at(y, x);
            const long long taps[5] = {
                replicatedAt(next, x + tapX, y + tapY),
                replicatedAt(next, x + tapX + 1, y + tapY),
                replicatedAt(next, x + tapX, y + tapY + 1),
                replicatedAt(next, x + tapX + 1, y + tapY + 1),
                prev.at(y, x)};
            for (int k = 0; k < 5; ++k) {
                outX[k] += taps[k] * gx;
                outY[k] += taps[k] * gy;
            }
        }
    }
}

/// @brief `2N^2` popcounts per word against `2N` multiplies per pixel, at one N.
template <size_t N, typename WordType>
size_t checkResidualAtDepth(uint64_t seed) {
    const int width = 77, height = 53;
    bincv::QuantMat<N, WordType> prev(width, height), next(width, height);
    const unsigned maxValue = (1u << N) - 1u;
    uint64_t state = seed;
    auto nextRandom = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<unsigned>(state >> 33);
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            prev.set(y, x, nextRandom() % (maxValue + 1u));
            next.set(y, x, nextRandom() % (maxValue + 1u));
        }
    }
    bincv::SignedQuantMat<N, WordType> dx(width, height), dy(width, height);
    bincv::derivativeX(prev, dx);
    bincv::derivativeY(prev, dy);
    const auto level = bincv::lkLevel<N>(prev, next, dx, dy);

    size_t mismatches = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const bincv::Rect window(static_cast<int>(nextRandom() % 60u) - 4,
                                 static_cast<int>(nextRandom() % 40u) - 4,
                                 3 + static_cast<int>(nextRandom() % 20u),
                                 3 + static_cast<int>(nextRandom() % 20u));
        // Taps run negative and past the right edge on purpose: that is the only
        // way the control exercises the replicate border the kernel implements
        // with mask-selects rather than with a clamp.
        const long long tapX = static_cast<long long>(nextRandom() % 11u) - 5;
        const long long tapY = static_cast<long long>(nextRandom() % 11u) - 5;
        const auto region = bincv::impl::clipRegion<WordType>(
            static_cast<size_t>(width), static_cast<size_t>(height), window);
        if (region.isEmpty) continue;

        bincv::impl::TapSums sumsX, sumsY;
        bincv::impl::residualSums(level, region, tapX, tapY, sumsX, sumsY);
        long long wantX[5], wantY[5];
        referenceResidualSums(prev, next, dx, dy, window, tapX, tapY, wantX, wantY);
        const long long gotX[5] = {sumsX.t00, sumsX.t01, sumsX.t10, sumsX.t11, sumsX.self};
        const long long gotY[5] = {sumsY.t00, sumsY.t01, sumsY.t10, sumsY.t11, sumsY.self};
        for (int k = 0; k < 5; ++k) {
            if (gotX[k] != wantX[k] || gotY[k] != wantY[k]) ++mismatches;
        }
    }
    return mismatches;
}

} // namespace

BINCV_TEST(Flow, GenericNAtOneBitIsTheHandWrittenPath_uint32_t) {
    // BinMat<W> IS QuantMat<1, W> and TernaryMat<W> IS SignedQuantMat<1, W>, so
    // both lkLevel overloads accept these arguments. Partial ordering picks the
    // MORE SPECIALIZED 1-bit one for a bare call; `lkLevel<1>` names the generic
    // one, because binding `1` to the 1-bit overload's `typename WordType` is
    // ill-formed and removes it from the set. That is what makes this comparison
    // possible at all, and it is checked here so a future change to either
    // signature fails loudly rather than silently comparing a path with itself.
    Pipeline<uint32_t> fe(160, 120, 3);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], translation(1.3, -0.7));
    fe.build();

    static_assert(std::is_same<decltype(bincv::lkLevel(fe.prev[0], fe.next[0], fe.dx[0], fe.dy[0])),
                               bincv::LKLevel<uint32_t>>::value,
                  "a bare lkLevel call must select the 1-bit overload");
    static_assert(
        std::is_same<decltype(bincv::lkLevel<1>(fe.prev[0], fe.next[0], fe.dx[0], fe.dy[0])),
                     bincv::LKLevelN<1, uint32_t>>::value,
        "lkLevel<1> must select the generic-N overload");

    std::vector<bincv::LKLevelN<1, uint32_t>> generic;
    for (size_t i = 0; i < fe.levels.size(); ++i) {
        generic.push_back(bincv::lkLevel<1>(fe.prev[i], fe.next[i], fe.dx[i], fe.dy[i]));
    }

    std::vector<Point2f> points;
    for (int y = 24; y < 120 - 24; y += 6) {
        for (int x = 24; x < 160 - 24; x += 6) {
            points.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
        }
    }
    std::vector<Point2f> handWritten(points.size()), genericOut(points.size());
    std::vector<uint8_t> handStatus(points.size()), genericStatus(points.size());
    std::vector<float> handErr(points.size()), genericErr(points.size());
    LKParams params;

    bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), points.data(),
                                          handWritten.data(), handStatus.data(), handErr.data(),
                                          points.size(), params);
    bincv::calcOpticalFlowPyrLK<1, uint32_t>(generic.data(), generic.size(), points.data(),
                                             genericOut.data(), genericStatus.data(),
                                             genericErr.data(), points.size(), params);

    size_t statusDiff = 0, positionDiff = 0, errDiff = 0, tracked = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (handStatus[i] != genericStatus[i]) ++statusDiff;
        if (handStatus[i] != 0) ++tracked;
        // EXACT equality, deliberately. Both paths do the same double arithmetic
        // in the same order; anything but a bit-for-bit match is a real difference.
        if (handWritten[i].x != genericOut[i].x || handWritten[i].y != genericOut[i].y) {
            ++positionDiff;
        }
        // `err` is the interesting one: the 1-bit path uses the collapsed identity
        // `|J - I| = I + (1 - 2I)*J` and the generic path evaluates |.| per pixel,
        // so this compares two DIFFERENT computations of the same quantity.
        if (handErr[i] != genericErr[i]) ++errDiff;
    }
    std::printf(" generic-N at N=1 vs hand-written: %zu points, %zu tracked,"
                " status/pos/err differences %zu/%zu/%zu\n",
                points.size(), tracked, statusDiff, positionDiff, errDiff);
    BINCV_CHECK(tracked > 100);
    BINCV_CHECK_EQ(statusDiff, size_t{0});
    BINCV_CHECK_EQ(positionDiff, size_t{0});
    BINCV_CHECK_EQ(errDiff, size_t{0});
}

BINCV_TEST(Flow, NBitResidualIsExactAgainstPerPixel_uint32_t) {
    // N = 1 is in the sweep even though the test above already covers that depth:
    // here it is the generic kernel against a per-pixel control rather than
    // against the other kernel, so a fault shared by both bit-sliced paths would
    // still show up.
    const size_t n1 = checkResidualAtDepth<1, uint32_t>(11);
    const size_t n2 = checkResidualAtDepth<2, uint32_t>(22);
    const size_t n3 = checkResidualAtDepth<3, uint32_t>(33);
    const size_t n4 = checkResidualAtDepth<4, uint32_t>(44);
    const size_t n5 = checkResidualAtDepth<5, uint32_t>(55);
    std::printf(" bit-sliced residual vs per-pixel, mismatching sums at N=1..5:"
                " %zu %zu %zu %zu %zu\n", n1, n2, n3, n4, n5);
    BINCV_CHECK_EQ(n1, size_t{0});
    BINCV_CHECK_EQ(n2, size_t{0});
    BINCV_CHECK_EQ(n3, size_t{0});
    BINCV_CHECK_EQ(n4, size_t{0});
    BINCV_CHECK_EQ(n5, size_t{0});
}

// ---------------------------------------------------------------------------
// THE AVX2 KEYPOINT BATCH IS THE SAME ARITHMETIC OR IT IS A BUG.
//
// Bit-exactness against the serial path is a PRECONDITION, not a band:
// the batch computes the same integers from the same words, so any difference is a
// defect and not a trade-off. `impl::lkBatchEnabled` exists so that both spellings
// can be run on identical input in one process -- the pattern `slicedSignedSum`'s
// `UseNeon` established, and for the same reason.
//
// THE POINT SET IS A GRID OVER THE WHOLE FRAME, BORDERS INCLUDED, and that is what
// makes this a real test rather than a happy-path one. It exercises:
//
// * lanes of DIFFERENT HEIGHTS batched together, which is what the zero-magnitude
// padding is for -- a clipped window's absent rows must contribute exactly zero;
// * lanes of different WIDTHS, which the per-lane region mask on `magX`/`magY`
// handles with no kernel involvement;
// * points rejected before the loop, which must not consume a lane;
// * points that converge at different iteration counts, which is the whole reason
// the refill exists.
// ---------------------------------------------------------------------------
BINCV_TEST(Flow, KeypointBatchIsBitExact_uint32_t) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    const Warp warp = translation(1.3, -0.7);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, warp);

    LadderPipeline<uint32_t, 1, 2, 2, 2> fe(width, height);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    std::vector<Point2f> pts;
    for (int y = 1; y < height - 1; y += 5) {
        for (int x = 1; x < width - 1; x += 7) {
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
        }
    }
    const size_t n = pts.size();
    std::vector<Point2f> outA(n), outB(n);
    std::vector<uint8_t> stA(n), stB(n);
    std::vector<float> errA(n), errB(n);
    LKParams params;

    bincv::impl::lkBatchEnabled() = true;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outA.data(), stA.data(), errA.data(), n,
                         params);
    bincv::impl::lkBatchEnabled() = false;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outB.data(), stB.data(), errB.data(), n,
                         params);
    bincv::impl::lkBatchEnabled() = true;

    // BIT comparison, not a tolerance. Two spellings of the same integer arithmetic
    // feeding the same `double` solve have no license to differ in the last place.
    size_t posDiff = 0, statusDiff = 0, errDiff = 0, tracked = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stA[i] != stB[i]) ++statusDiff;
        if (stA[i]) ++tracked;
        if (std::memcmp(&outA[i], &outB[i], sizeof(Point2f)) != 0) ++posDiff;
        if (std::memcmp(&errA[i], &errB[i], sizeof(float)) != 0) ++errDiff;
    }
    std::printf("\n %zu points, %zu tracked; batch %s\n", n, tracked,
                bincv::impl::hasLkBatch() ? "EXERCISED (AVX2 present)"
                                          : "not available on this machine");
    std::printf(" batched vs serial: %zu positions differ, %zu status, %zu err\n", posDiff,
                statusDiff, errDiff);
    BINCV_CHECK(n > 100);
    BINCV_CHECK(tracked > 20);
    BINCV_CHECK_EQ(posDiff, size_t{0});
    BINCV_CHECK_EQ(statusDiff, size_t{0});
    BINCV_CHECK_EQ(errDiff, size_t{0});
}

// ---------------------------------------------------------------------------
// THE ITERATION LIMIT AT BOTH ENDS OF ITS RANGE, [0, 100].
//
// The scalar loops test the count before an iteration and the AVX2 batch tests it after
// one, so 0 is where the two can part. At 0 the reference takes no step: every point
// comes back where it started, with a status that still says whether its window could
// have been tracked and an error measured at that position.
// ---------------------------------------------------------------------------
BINCV_TEST(Flow, IterationLimitZeroOneAndCapOnEveryPath) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, translation(1.3, -0.7));
    LadderPipeline<uint32_t, 1, 2, 2, 2> fe(width, height);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    std::vector<Point2f> pts;
    for (int y = 1; y < height - 1; y += 5) {
        for (int x = 1; x < width - 1; x += 7) {
            pts.push_back(Point2f{static_cast<float>(x) + 0.25f, static_cast<float>(y) + 0.5f});
        }
    }
    const size_t n = pts.size();
    struct Tracks {
        std::vector<Point2f> pts;
        std::vector<uint8_t> status;
        std::vector<float> err;
    };
    const auto run = [&](int maxIterations, bincv::LKArithmetic arithmetic, bool batch) {
        LKParams params;
        params.maxIterations = maxIterations;
        params.arithmetic = arithmetic;
        params.epsilon = 0.0f;  // so that points do reach the limit
        Tracks t{std::vector<Point2f>(n), std::vector<uint8_t>(n), std::vector<float>(n)};
        bincv::impl::lkBatchEnabled() = batch;
        calcOpticalFlowPyrLK(fe.levels, pts.data(), t.pts.data(), t.status.data(),
                             t.err.data(), n, params);
        bincv::impl::lkBatchEnabled() = true;
        return t;
    };
    const auto pointsThatDiffer = [&](const std::vector<Point2f>& a,
                                      const std::vector<Point2f>& b) {
        size_t differ = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(Point2f)) != 0) ++differ;
        }
        return differ;
    };
    const auto tracked = [&](const Tracks& t) {
        size_t k = 0;
        for (const uint8_t s : t.status) k += s;
        return k;
    };
    using bincv::LKArithmetic;

    // The batch against the scalar path: 0, 1, the cap, and a value outside each end.
    for (const int maxIterations : {-1, 0, 1, 100, 101}) {
        const Tracks batch = run(maxIterations, LKArithmetic::Double, true);
        const Tracks scalar = run(maxIterations, LKArithmetic::Double, false);
        const size_t differ = pointsThatDiffer(batch.pts, scalar.pts);
        std::printf(" maxIterations %4d: %zu of %zu points differ between batch and scalar, "
                    "%zu tracked\n",
                    maxIterations, differ, n, tracked(batch));
        BINCV_CHECK_EQ(differ, size_t{0});
        BINCV_CHECK(batch.status == scalar.status);
        BINCV_CHECK(std::memcmp(batch.err.data(), scalar.err.data(), n * sizeof(float)) == 0);
        BINCV_CHECK(tracked(batch) > 20);
    }

    // Zero takes no step on any path; one does; out of range means the nearer end.
    for (const LKArithmetic arithmetic :
         {LKArithmetic::Double, LKArithmetic::Float, LKArithmetic::Fixed}) {
        for (const bool batch : {true, false}) {
            const Tracks none = run(0, arithmetic, batch);
            BINCV_CHECK_EQ(pointsThatDiffer(none.pts, pts), size_t{0});
            BINCV_CHECK(tracked(none) > 20);
            BINCV_CHECK(pointsThatDiffer(run(1, arithmetic, batch).pts, pts) > 20);
            BINCV_CHECK_EQ(pointsThatDiffer(run(-1, arithmetic, batch).pts, none.pts),
                           size_t{0});
            BINCV_CHECK_EQ(pointsThatDiffer(run(101, arithmetic, batch).pts,
                                            run(100, arithmetic, batch).pts),
                           size_t{0});
        }
    }
}

// ---------------------------------------------------------------------------
// THE BATCH KERNEL AGAINST ITS OWN ORACLE, WORD FOR WORD.
//
// `impl::lkBatchResidualScalar` is the scalar spelling `lkBatchResidual` is held to,
// and the end-to-end comparison above never reaches the inputs that stress the
// kernel's byte-domain folding: dense words in every plane, the tallest batch the
// kernel takes, lanes of unrelated content. Here both read the same random
// `[row][plane][lane]` arrays at every density, and the oracle is in turn held to a
// third spelling that shares nothing with either -- the window sum `V * G`
// accumulated pixel by pixel from the bits -- so the oracle is checked where the
// batch is not compiled too. The batch's outputs start as the complement of the
// oracle's, so a batch that wrote nothing would fail; where AVX2 is absent they are
// the oracle's, so every machine executes the same checks.
// ---------------------------------------------------------------------------
namespace {

/// `sum over the window of V * G` for one lane, one pixel at a time: V and |G| are the
/// planes' binary weights, G negative where the sign bit is set.
template <size_t N>
int32_t batchLaneByPixels(const uint32_t* val, const uint32_t* mag, const uint32_t* sgn,
                          size_t rows, size_t lane) {
    constexpr size_t L = bincv::impl::kLkBatchLanes;
    int32_t acc = 0;
    for (size_t i = 0; i < rows; ++i) {
        for (size_t b = 0; b < 32; ++b) {
            int32_t v = 0, g = 0;
            for (size_t k = 0; k < N; ++k) {
                v += static_cast<int32_t>((val[(i * N + k) * L + lane] >> b) & 1u) << k;
                g += static_cast<int32_t>((mag[(i * N + k) * L + lane] >> b) & 1u) << k;
            }
            if ((sgn[i * L + lane] >> b) & 1u) g = -g;
            acc += v * g;
        }
    }
    return acc;
}

uint64_t batchRand(uint64_t& s) {  // xorshift64
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

template <size_t N>
void batchMatchesOracle(const char* label) {
    constexpr size_t L = bincv::impl::kLkBatchLanes;
    constexpr size_t kMaxRows = bincv::impl::kLkBatchMaxRows;
    // A density per value set: each word is the AND of `d` random words, so d = 0 is
    // all ones -- every byte count at its largest -- and d = 3 is one bit in eight.
    const auto fill = [](std::vector<uint32_t>& v, uint64_t& s, unsigned d) {
        for (uint32_t& w : v) {
            uint32_t x = ~0u;
            for (unsigned k = 0; k < d; ++k) x &= static_cast<uint32_t>(batchRand(s));
            w = x;
        }
    };
    uint64_t state = 0x1B47C3ULL + N;
    size_t cases = 0, oracleWrong = 0, batchWrong = 0;
    for (const size_t rows : {size_t{1}, size_t{2}, size_t{7}, size_t{31}, kMaxRows}) {
        for (unsigned density = 0; density <= 3; ++density) {
            const size_t planeWords = kMaxRows * N * L;
            std::vector<uint32_t> self(planeWords), t00(planeWords), t01(planeWords),
                t10(planeWords), t11(planeWords), magX(planeWords), magY(planeWords),
                signX(kMaxRows * L), signY(kMaxRows * L);
            for (std::vector<uint32_t>* v : {&self, &t00, &t01, &t10, &t11})
                fill(*v, state, density);
            fill(magX, state, density);
            fill(magY, state, (density + 1) % 4);
            fill(signX, state, 1);
            fill(signY, state, 2);

            int32_t oX[5 * L], oY[5 * L];
            bincv::impl::lkBatchResidualScalar<N>(self.data(), t00.data(), t01.data(),
                                                  t10.data(), t11.data(), magX.data(),
                                                  signX.data(), magY.data(), signY.data(), rows,
                                                  oX, oY);
            // The complement of the oracle's values, so a batch that writes nothing
            // fails every lane; the oracle's own where there is no batch to run.
            int32_t bX[5 * L], bY[5 * L];
            for (size_t k = 0; k < 5 * L; ++k) {
                bX[k] = ~oX[k];
                bY[k] = ~oY[k];
            }
            bool batchRan = false;
#if defined(BINCV_HAVE_AVX2)
            if (bincv::impl::hasLkBatch()) {
                std::vector<uint32_t> splitP(planeWords), splitN(planeWords);
                bincv::impl::lkBatchResidual<N>(self.data(), t00.data(), t01.data(), t10.data(),
                                                t11.data(), magX.data(), signX.data(),
                                                magY.data(), signY.data(), rows, splitP.data(),
                                                splitN.data(), bX, bY);
                batchRan = true;
            }
#endif
            if (!batchRan) {
                std::memcpy(bX, oX, sizeof bX);
                std::memcpy(bY, oY, sizeof bY);
            }
            const uint32_t* const values[5] = {t00.data(), t01.data(), t10.data(), t11.data(),
                                               self.data()};
            for (size_t v = 0; v < 5; ++v) {
                for (size_t lane = 0; lane < L; ++lane) {
                    const int32_t px =
                        batchLaneByPixels<N>(values[v], magX.data(), signX.data(), rows, lane);
                    const int32_t py =
                        batchLaneByPixels<N>(values[v], magY.data(), signY.data(), rows, lane);
                    oracleWrong += size_t{oX[v * L + lane] != px} + size_t{oY[v * L + lane] != py};
                    batchWrong += size_t{bX[v * L + lane] != oX[v * L + lane]} +
                                  size_t{bY[v * L + lane] != oY[v * L + lane]};
                }
            }
            ++cases;
        }
    }
    std::printf("\n %s: %zu batches; oracle vs pixel sums %zu wrong, batch vs oracle %zu wrong "
                "(batch %s)\n",
                label, cases, oracleWrong, batchWrong,
#if defined(BINCV_HAVE_AVX2)
                bincv::impl::hasLkBatch() ? "EXERCISED" : "not available on this machine"
#else
                "not compiled on this architecture"
#endif
    );
    BINCV_CHECK_EQ(cases, size_t{20});
    BINCV_CHECK_EQ(oracleWrong, size_t{0});
    BINCV_CHECK_EQ(batchWrong, size_t{0});
}

}  // namespace

BINCV_TEST(Flow, KeypointBatchMatchesItsOracle_N1) { batchMatchesOracle<1>("N=1"); }
BINCV_TEST(Flow, KeypointBatchMatchesItsOracle_N2) { batchMatchesOracle<2>("N=2"); }

BINCV_TEST(Flow, X24_LadderSweep_Synthetic_uint32_t) {
    // The synthetic half. It PASSED at four 1-bit levels;
    // the miss was on the reference pipeline's own edge maps. So this half is not
    // where the rule is decided -- it is the control that stops a ladder from
    // passing on real content by wrecking synthetic content, which the decision
    // rule requires explicitly.
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    const Warp warp = translation(1.3, -0.7);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, warp);

    // The point set is IDENTICAL across ladders by construction: eligiblePoints
    // reads level 0's derivative, and level 0 is 1 bit in every ladder. That is
    // what makes the rows below comparable at all (band D of the rule).
    Pipeline<uint32_t> base(width, height, 4);
    renderWarped(base.prev[0], Warp{});
    renderWarped(base.next[0], warp);
    base.build();
    LKParams params;
    const std::vector<Point2f> pts = eligiblePoints(base.dx[0], base.dy[0], width, height, warp,
                                                    params.winWidth, params.winHeight);
    std::printf("\n synthetic %dx%d, translation (1.30, -0.70), %zu eligible points\n",
                width, height, pts.size());
    std::printf(" tolerance: rms <= %.4f, max <= %.4f (the, inherited verbatim)\n",
                kRmsTolerance, kMaxTolerance);

    size_t b = 0;
    const FlowStats one   = runLadder<uint32_t, 1>            ("1 (1 level)", prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1111 = runLadder<uint32_t, 1, 1, 1, 1>   ("1/1/1/1",     prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1222 = runLadder<uint32_t, 1, 2, 2, 2>   ("1/2/2/2",     prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1333 = runLadder<uint32_t, 1, 3, 3, 3>   ("1/3/3/3",     prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1344 = runLadder<uint32_t, 1, 3, 4, 4>   ("1/3/4/4",     prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1355 = runLadder<uint32_t, 1, 3, 5, 5>   ("1/3/5/5",     prevSrc, nextSrc, warp, pts, 0.0, &b);
    const FlowStats l1357 = runLadder<uint32_t, 1, 3, 5, 7>   ("1/3/5/7",     prevSrc, nextSrc, warp, pts, 0.0, &b);

    // No tolerance is asserted here: this is a sweep, and the rule is evaluated
    // on the real-frame half. What IS asserted is the precondition that makes the
    // sweep readable -- every ladder saw the same points and tracked enough of them.
    const FlowStats* all[] = {&one, &l1111, &l1222, &l1333, &l1344, &l1355, &l1357};
    for (const FlowStats* s : all) {
        BINCV_CHECK_EQ(s->eligible, pts.size());
        BINCV_CHECK(static_cast<double>(s->tracked) >=
                    kMinTrackedFraction * static_cast<double>(s->eligible));
    }
}

BINCV_TEST(Flow, MixedDepthLadderTracksAndIsNotTheUniformOne_uint32_t) {
    // The mixed-depth ladder is the form the bit-depth question needs, so it has to
    // run before this can be measured. This checks the PLUMBING -- that every level is
    // visited coarse-to-fine at its own depth and that points come back tracked --
    // not the accuracy, which a measurement decides.
    const int width = 160, height = 120;
    bincv::QuantMat<1, uint32_t> p0(width, height), n0(width, height);
    bincv::QuantMat<3, uint32_t> p1(80, 60), n1(80, 60);
    bincv::QuantMat<4, uint32_t> p2(40, 30), n2(40, 30);
    // Level 0 is the frame; the coarse levels here are a decimation of it, which
    // is enough for a plumbing check and is NOT how this will build them.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const bool a = field(static_cast<double>(x), static_cast<double>(y)) > 0.0;
            const bool b = field(static_cast<double>(x) - 1.0, static_cast<double>(y)) > 0.0;
            p0.set(y, x, a ? 1u : 0u);
            n0.set(y, x, b ? 1u : 0u);
        }
    }
    for (int y = 0; y < 60; ++y) {
        for (int x = 0; x < 80; ++x) {
            p1.set(y, x, static_cast<unsigned>(x + y) % 8u);
            n1.set(y, x, static_cast<unsigned>(x + y + 1) % 8u);
        }
    }
    for (int y = 0; y < 30; ++y) {
        for (int x = 0; x < 40; ++x) {
            p2.set(y, x, static_cast<unsigned>(x * 2 + y) % 16u);
            n2.set(y, x, static_cast<unsigned>(x * 2 + y + 1) % 16u);
        }
    }
    bincv::SignedQuantMat<1, uint32_t> dx0(width, height), dy0(width, height);
    bincv::SignedQuantMat<3, uint32_t> dx1(80, 60), dy1(80, 60);
    bincv::SignedQuantMat<4, uint32_t> dx2(40, 30), dy2(40, 30);
    bincv::derivativeX(p0, dx0); bincv::derivativeY(p0, dy0);
    bincv::derivativeX(p1, dx1); bincv::derivativeY(p1, dy1);
    bincv::derivativeX(p2, dx2); bincv::derivativeY(p2, dy2);

    bincv::LKLevels<uint32_t, 1, 3, 4> ladder;
    ladder.get<0>() = bincv::lkLevel<1>(p0, n0, dx0, dy0);
    ladder.get<1>() = bincv::lkLevel<3>(p1, n1, dx1, dy1);
    ladder.get<2>() = bincv::lkLevel<4>(p2, n2, dx2, dy2);
    static_assert(bincv::LKLevels<uint32_t, 1, 3, 4>::Levels == 3, "three levels");

    std::vector<Point2f> points;
    for (int y = 20; y < height - 20; y += 8) {
        for (int x = 20; x < width - 20; x += 8) {
            points.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
        }
    }
    std::vector<Point2f> out(points.size());
    std::vector<uint8_t> outStatus(points.size());
    LKParams params;
    params.winWidth = 11;
    params.winHeight = 11;
    bincv::calcOpticalFlowPyrLK(ladder, points.data(), out.data(), outStatus.data(), nullptr,
                                points.size(), params);

    size_t tracked = 0, moved = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (outStatus[i] != 0) ++tracked;
        if (out[i].x != points[i].x || out[i].y != points[i].y) ++moved;
    }
    std::printf(" mixed 1/3/4 ladder: %zu points, %zu tracked, %zu moved\n", points.size(),
                tracked, moved);
    BINCV_CHECK(tracked > 0);
    BINCV_CHECK(moved > 0);
}

#ifdef BINCV_WITH_OPENCV
BINCV_TEST(Flow, RealFrameWarps_uint32_t) {
    const cv::Mat gray = loadRealFrame();
    if (gray.empty()) {
        std::printf(" (skipped: sample image not found)\n");
        BINCV_CHECK(true);
        return;
    }
    const cv::Mat bin = referencePreprocess(gray, 17);
    std::printf("\n the repo's real test image, %dx%d, binarized by the reference\n"
                " pipeline's own edge filter at threshold 17:"
                " %.2f%% set\n", gray.cols, gray.rows,
                100.0 * static_cast<double>(cv::countNonZero(bin)) /
                    static_cast<double>(gray.total()));

    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double rotModel = halfWin * 1.0 * 3.14159265358979323846 / 180.0;
    const double scaleModel = halfWin * 0.02;

    // A stationary frame must track EXACTLY, at every level count. This is the
    // one real-frame property that is asserted without qualification, and it is
    // the one that caught the offset-origin bug ops/opticalFlow.hpp records: with
    // the tap displacement measured from the integer anchor instead of from
    // `prevPt`, a stationary point drifted by up to 1.4 px through four levels.
    for (int levels = 1; levels <= 4; ++levels) {
        char label[64];
        std::snprintf(label, sizeof(label), "real: stationary, %d level(s)", levels);
        const FlowStats s =
            runRealFrameCase<uint32_t>(gray, label, translation(0.0, 0.0), 0.0, levels, true);
        BINCV_CHECK_EQ(s.maxError, 0.0);
    }

    // ---- failure mode (1): ONE level, no pyramid -------------------------
    // `enforce` is false: see the banner above.
    std::printf("\n ONE 1-bit level (level 0 only) -- NO PYRAMID EXISTS IN ANY ROW BELOW:\n");
    const FlowStats one025 = runRealFrameCase<uint32_t>(gray, "real: shift (0.25, 0.25)",
                                                        translation(0.25, 0.25), 0.0, 1, false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0.25, 0)", translation(0.25, 0.0), 0.0, 1,
                               false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0.50, 0.50)", translation(0.50, 0.50), 0.0, 1,
                               false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0.75, 0.75)", translation(0.75, 0.75), 0.0, 1,
                               false);
    // THE AXIS-ALIGNED / DIAGONAL SPLIT, which is the point of this block. The
    // first two rows are the near-exact special case an earlier version of this
    // file reported as if it were the general one; the last two are the same
    // content, the same harness and the same single level.
    const FlowStats oneAxis =
        runRealFrameCase<uint32_t>(gray, "real: shift (1, 0)", translation(1.0, 0.0), 0.0, 1,
                                   false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0, 1)", translation(0.0, 1.0), 0.0, 1, false);
    const FlowStats oneDiag =
        runRealFrameCase<uint32_t>(gray, "real: shift (1, 1)", translation(1.0, 1.0), 0.0, 1,
                                   false);
    const FlowStats oneDiag2 =
        runRealFrameCase<uint32_t>(gray, "real: shift (2, 2)", translation(2.0, 2.0), 0.0, 1,
                                   false);

    // PINNED: the level-0 failure mode exists and is NOT the pyramid. A diagonal
    // integer translation -- the easiest case there is, exactly recoverable by an
    // integer search -- misses both halves of the tolerance at one level, and it
    // does so by leaving points exactly where they started.
    std::printf("\n LEVEL 0, NO PYRAMID: axis-aligned (1,0) rms %.4f vs diagonal (1,1)"
                " rms %.4f, %zu/%zu points stuck at zero flow\n",
                oneAxis.rms, oneDiag.rms, oneDiag.stuck, oneDiag.truthMoved);
    BINCV_CHECK(oneAxis.rms <= kRmsTolerance);      // the special case, still special
    BINCV_CHECK(oneDiag.rms > kRmsTolerance);       // and the general one, still missing
    BINCV_CHECK(oneDiag.maxError > kMaxTolerance);
    BINCV_CHECK(oneDiag.stuck > 0);                 // by not moving at all
    BINCV_CHECK(oneDiag2.stuck > 0);

    // ---- failure mode (2): the pyramid, and the clipping control ---------
    std::printf("\n FOUR 1-bit levels -- the reference pipeline's lk_max_level 3:\n");
    const FlowStats four025 = runRealFrameCase<uint32_t>(gray, "real: shift (0.25, 0.25)",
                                                         translation(0.25, 0.25), 0.0, 4, false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0.50, 0.50)", translation(0.50, 0.50), 0.0, 4,
                               false);
    runRealFrameCase<uint32_t>(gray, "real: shift (0.75, 0.75)", translation(0.75, 0.75), 0.0, 4,
                               false);
    const FlowStats four100 =
        runRealFrameCase<uint32_t>(gray, "real: shift (1, 0)", translation(1.0, 0.0), 0.0, 4,
                                   false);
    runRealFrameCase<uint32_t>(gray, "real: shift (2, -3)", translation(2.0, -3.0), 0.0, 4, false);
    runRealFrameCase<uint32_t>(gray, "real: rotate 1 deg",
                               rotation(1.0, gray.cols * 0.5, gray.rows * 0.5), rotModel, 4,
                               false);
    runRealFrameCase<uint32_t>(gray, "real: scale 1.02",
                               scaling(1.02, gray.cols * 0.5, gray.rows * 0.5), scaleModel, 4,
                               false);

    // THE FINDING, PINNED. Adding 1-bit pyramid levels makes this content WORSE,
    // by a margin far outside any run-to-run variation -- there is none, the whole
    // computation is deterministic. If a future change (an N-bit level, the
    // expected answer) reverses it, this fails and the banner above has to be rewritten,
    // which is the point.
    std::printf("\n 1 level -> 4 levels: q=0.25 rms %.4f -> %.4f, 1 px rms %.4f -> %.4f\n",
                one025.rms, four025.rms, oneAxis.rms, four100.rms);
    BINCV_CHECK(four025.rms > one025.rms);
    BINCV_CHECK(four100.rms > oneAxis.rms);

    // AND HOW MUCH OF IT IS THE CLIPPED WINDOW RATHER THAN THE BIT DEPTH. One
    // fixed point set -- the windows that are inside every one of the four levels
    // -- evaluated at each level count, against the same rows above. Same content,
    // same warps, same kernels; the only thing removed is deviation (ii).
    std::printf("\n THE CLIPPING CONTROL: the same warps over the points whose 31x31 window\n"
                " is inside EVERY level, so no window clips at any level:\n");
    double subsetOne = 0.0, subsetFour = 0.0;
    for (int levels = 1; levels <= 4; ++levels) {
        Pipeline<uint32_t> fe(gray.cols, gray.rows, levels);
        buildRealPipeline(gray, translation(1.0, 0.0), levels, fe);
        Pipeline<uint32_t> deepest(gray.cols, gray.rows, 4);
        buildRealPipeline(gray, translation(1.0, 0.0), 4, deepest);
        const std::vector<Point2f> all =
            eligiblePoints(fe.dx[0], fe.dy[0], gray.cols, gray.rows, translation(1.0, 0.0),
                           params.winWidth, params.winHeight);
        const std::vector<Point2f> inside =
            unclippedAtEveryLevel(deepest, all, params.winWidth, params.winHeight);
        char label[64];
        // Both columns at every level count, so the comparison is a table in the
        // suite's own output rather than two numbers from two different runs.
        std::snprintf(label, sizeof(label), "real: (1,0), %d level(s), ALL", levels);
        runPoints<uint32_t>(label, fe, translation(1.0, 0.0), all, 0.0, false);
        std::snprintf(label, sizeof(label), "real: (1,0), %d level(s), unclipped", levels);
        const FlowStats s =
            runPoints<uint32_t>(label, fe, translation(1.0, 0.0), inside, 0.0, false);
        if (levels == 1) subsetOne = s.rms;
        if (levels == 4) subsetFour = s.rms;
    }
    std::printf(" 1 px shift at FOUR levels: all %zu points rms %.4f, the %s subset rms %.4f\n",
                four100.eligible, four100.rms, "unclipped-at-every-level", subsetFour);

    // PINNED, BOTH DIRECTIONS. Removing the clipping removes a large part of the
    // error -- so the attribution "1-bit levels and nothing else" is wrong -- and
    // what is left still degrades by orders of magnitude with level count and is
    // still nowhere near the tolerance -- so the 1-bit level is a real cause and
    // this is still a precondition. Both halves have to hold or the diagnosis in
    // the level-count precondition is wrong and has to be rewritten.
    BINCV_CHECK(subsetFour < four100.rms);          // clipping contributes
    BINCV_CHECK(subsetFour > kRmsTolerance);        // and is not the whole cause
    BINCV_CHECK(subsetFour > subsetOne);            // depth degrades unclipped windows too
    BINCV_CHECK(subsetOne <= kRmsTolerance);

    // ---- what the loss rules and the footprint table need said out loud ---
    {
        Pipeline<uint32_t> fe(gray.cols, gray.rows, 1);
        buildRealPipeline(gray, translation(0.5, 0.5), 1, fe);
        const std::vector<Point2f> pts =
            eligiblePoints(fe.dx[0], fe.dy[0], gray.cols, gray.rows, translation(0.5, 0.5),
                           params.winWidth, params.winHeight);
        const double smallest = smallestReferenceMinEig(fe, pts, params);
        std::printf("\n LOSS RULE 2 ON THIS CONTENT: smallest referenceMinEig over %zu points"
                    " = %.4f,\n threshold = %.4f -> it rejects NOTHING here (factor %.0f of"
                    " headroom)\n", pts.size(), smallest,
                    static_cast<double>(params.minEigThreshold),
                    smallest / static_cast<double>(params.minEigThreshold));
        BINCV_CHECK(smallest > static_cast<double>(params.minEigThreshold));

        // The content-dependent term of the footprint table, on decoded content,
        // so that Flow.PipelineFootprint_640x480's per-frame candidate count has a
        // measured range rather than a single reading.
        std::vector<float> mapStorage(static_cast<std::size_t>(gray.cols) *
                                          static_cast<std::size_t>(gray.rows), 0.0f);
        ResponseMap map{mapStorage.data(), static_cast<std::size_t>(gray.cols),
                        static_cast<std::size_t>(gray.rows), static_cast<std::size_t>(gray.cols)};
        std::vector<Corner> found(static_cast<std::size_t>(gray.cols) *
                                  static_cast<std::size_t>(gray.rows));
        GoodFeaturesParams gftt;
        const CornerResult r =
            bincv::goodFeaturesToTrack(fe.dx[0], fe.dy[0], gftt, map, found.data(), found.size());
        BINCV_CHECK_EQ(r.candidatesTruncated, false);
        std::printf(" FOOTPRINT RANGE: %zu NMS survivors on this %dx%d real frame"
                    " (%zu B of candidate array); the 640x480 table reports its own\n",
                    r.candidatesRanked, gray.cols, gray.rows,
                    r.candidatesRanked * sizeof(Corner));
    }

    // AND THE BIT-PARALLEL IMPLEMENTATION IS NOT WHAT IS LOSING THE ACCURACY. The
    // per-pixel float implementation, on this same content, must agree with it.
    {
        Pipeline<uint32_t> fe(gray.cols, gray.rows, 1);
        buildRealPipeline(gray, translation(0.5, 0.5), 1, fe);
        std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], gray.cols, gray.rows,
                                                  translation(0.5, 0.5), params.winWidth,
                                                  params.winHeight);
        BINCV_CHECK(pts.size() >= 16);
        std::vector<Point2f> got(pts.size());
        std::vector<uint8_t> gotStatus(pts.size());
        bincv::calcOpticalFlowPyrLK<uint32_t>(fe.levels.data(), fe.levels.size(), pts.data(),
                                              got.data(), gotStatus.data(), nullptr, pts.size(),
                                              params);
        std::vector<Point2f> want;
        std::vector<uint8_t> wantStatus;
        refTrack(fe, pts, want, wantStatus, params);
        double worst = 0.0;
        size_t statusMismatches = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (gotStatus[i] != wantStatus[i]) ++statusMismatches;
            const double ex = static_cast<double>(got[i].x) - static_cast<double>(want[i].x);
            const double ey = static_cast<double>(got[i].y) - static_cast<double>(want[i].y);
            worst = std::max(worst, std::sqrt(ex * ex + ey * ey));
        }
        std::printf(" real frame, popcount residual vs per-pixel float: %zu points,"
                    " worst %.3e px, %zu status mismatches\n", pts.size(), worst,
                    statusMismatches);
        BINCV_CHECK_EQ(statusMismatches, size_t{0});
        BINCV_CHECK(worst < 0.01);
    }
}

// ---------------------------------------------------------------------------
// THE MEASUREMENT THE RULE IS DECIDED ON.
//
// These are the failing rows, re-run at every ladder. The tolerance,
// the binarization, the warps, the eligibility rule and the stuck rule are all
// the originals, reached through the same functions -- nothing here is re-derived.
// ---------------------------------------------------------------------------
namespace {

/// @brief How many DISTINCT values a level actually holds, against how many its
/// declared depth could hold. The question, asked of the real path.
template <size_t N, typename WordType>
void printLevelAlphabet(const bincv::QuantMat<N, WordType>& level, int index) {
    std::vector<size_t> counts(size_t{1} << N, 0);
    for (int y = 0; y < level.rows(); ++y) {
        for (int x = 0; x < level.cols(); ++x) counts[level.at(y, x)]++;
    }
    size_t distinct = 0, set = 0;
    for (size_t v = 0; v < counts.size(); ++v) {
        if (counts[v] != 0) ++distinct;
        if (v != 0) set += counts[v];
    }
    std::printf(" L%d %4dx%-4d declared N=%zu (%zu values) ACTUALLY USED %2zu"
                " non-zero %6zu / %zu (%.2f%%)\n",
                index, level.cols(), level.rows(), N, counts.size(), distinct, set,
                static_cast<size_t>(level.cols()) * static_cast<size_t>(level.rows()),
                100.0 * static_cast<double>(set) /
                    static_cast<double>(level.cols() * level.rows()));
}

template <typename WordType>
void x24RealCase(const cv::Mat& gray, const char* label, const Warp& warp, double modelError,
                 bool unclippedOnly = false) {
    cv::Mat warped;
    cv::warpAffine(gray, warped, affineOf(warp), gray.size(), cv::INTER_CUBIC,
                   cv::BORDER_REFLECT_101);
    const cv::Mat bin0 = referencePreprocess(gray, 17);
    const cv::Mat bin1 = referencePreprocess(warped, 17);

    BinMat<WordType> prevSrc(gray.cols, gray.rows), nextSrc(gray.cols, gray.rows);
    prevSrc.fromCVMat(bin0);
    nextSrc.fromCVMat(bin1);

    // The point set comes from LEVEL 0, which is 1 bit in every ladder, so every
    // row below is measured over the SAME points. Band D of the rule exists
    // because a curve over different point sets is not a curve.
    Pipeline<WordType> base(gray.cols, gray.rows, 4);
    base.prev[0].fromCVMat(bin0);
    base.next[0].fromCVMat(bin1);
    base.build();
    LKParams params;
    std::vector<Point2f> pts = eligiblePoints(base.dx[0], base.dy[0], gray.cols, gray.rows,
                                              warp, params.winWidth, params.winHeight);
    // The control for deviation (ii), applied HERE because it is the one
    // thing that could hide a depth effect: it attributed about half the
    // four-level error to the clipped coarse-level window, and a window that is
    // half outside the level is not measuring that level's ALPHABET.
    if (unclippedOnly) {
        pts = unclippedAtEveryLevel(base, pts, params.winWidth, params.winHeight);
    }

    std::printf("\n %s -- %zu eligible points, tol rms<=%.4f max<=%.4f\n", label, pts.size(),
                kRmsTolerance + modelError, kMaxTolerance + modelError);
    size_t b = 0;
    runLadder<WordType, 1>            ("1 (1 level)", prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 1, 1, 1>   ("1/1/1/1",     prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 2, 2, 2>   ("1/2/2/2",     prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 3, 3, 3>   ("1/3/3/3",     prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 3, 4, 4>   ("1/3/4/4",     prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 3, 5, 5>   ("1/3/5/5",     prevSrc, nextSrc, warp, pts, modelError, &b);
    runLadder<WordType, 1, 3, 5, 7>   ("1/3/5/7",     prevSrc, nextSrc, warp, pts, modelError, &b);
}

} // namespace

BINCV_TEST(Flow, X24_LadderSweep_RealFrame_uint32_t) {
    const cv::Mat gray = loadRealFrame();
    if (gray.empty()) {
        std::printf(" (skipped: sample image not found)\n");
        BINCV_CHECK(true);
        return;
    }
    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double rotModel = halfWin * 1.0 * 3.14159265358979323846 / 180.0;
    const double scaleModel = halfWin * 0.02;

    std::printf("\n ===================================================================\n"
                " pyramid level bit depths, on the reference pipeline's\n"
                " own edge maps -- THE CONFIGURATION MISSED ON.\n"
                " Tolerance is the, inherited verbatim: rms <= %.4f, max <= %.4f.\n"
                " `bytes` is both pyramids plus both derivative ladders -- a PEAK,\n"
                " since the tracker reads all of them.\n"
                " ===================================================================\n",
                kRmsTolerance, kMaxTolerance);

    x24RealCase<uint32_t>(gray, "real: stationary",        translation(0.0, 0.0), 0.0);
    x24RealCase<uint32_t>(gray, "real: shift (1, 0)",      translation(1.0, 0.0), 0.0);
    x24RealCase<uint32_t>(gray, "real: shift (0.25, 0.25)", translation(0.25, 0.25), 0.0);
    x24RealCase<uint32_t>(gray, "real: shift (0.50, 0.50)", translation(0.50, 0.50), 0.0);
    x24RealCase<uint32_t>(gray, "real: shift (0.75, 0.75)", translation(0.75, 0.75), 0.0);
    x24RealCase<uint32_t>(gray, "real: shift (2, -3)",     translation(2.0, -3.0), 0.0);
    x24RealCase<uint32_t>(gray, "real: rotate 1 deg",      rotation(1.0, gray.cols * 0.5,
                                                                    gray.rows * 0.5), rotModel);
    x24RealCase<uint32_t>(gray, "real: scale 1.02",        scaling(1.02, gray.cols * 0.5,
                                                                   gray.rows * 0.5), scaleModel);

    // THE CLIPPING CONTROL. If depth helps anywhere, it should help here: these
    // are the points whose 31x31 window is fully inside EVERY level, so the
    // coarse-level reading is of the level's alphabet and not of its border.
    std::printf("\n ---- restricted to points that never clip at ANY level ----\n");
    x24RealCase<uint32_t>(gray, "unclipped: shift (1, 0)", translation(1.0, 0.0), 0.0, true);
    x24RealCase<uint32_t>(gray, "unclipped: shift (0.25, 0.25)", translation(0.25, 0.25), 0.0,
                          true);
    x24RealCase<uint32_t>(gray, "unclipped: shift (0.75, 0.75)", translation(0.75, 0.75), 0.0,
                          true);

    // THE DISCRIMINATING CASE. Everything above is a motion a single level can
    // already handle, so a ladder can score well there by CONTRIBUTING NOTHING.
    // These are displacements a one-level tracker cannot follow -- the pyramid
    // has to do real work -- which is the only regime in which "this ladder is
    // better" means "this ladder tracks", rather than "this ladder does least
    // harm".
    std::printf("\n ---- unclipped, LARGE motion: the pyramid must actually work ----\n");
    x24RealCase<uint32_t>(gray, "unclipped: shift (2, -3)", translation(2.0, -3.0), 0.0, true);
    x24RealCase<uint32_t>(gray, "unclipped: shift (6, 4)", translation(6.0, 4.0), 0.0, true);
    x24RealCase<uint32_t>(gray, "unclipped: shift (12, -8)", translation(12.0, -8.0), 0.0, true);

    // THE SAME READING, RE-RUN AGAINST THE REAL PYRAMID PATH.
    // An earlier reading put the natural alphabet at 1/3/4/5 from one 256^2 frame;
    // the representation corrects it to 1/3/5/7. This measures what the
    // uncapped ladder ACTUALLY holds on the reference pipeline's own edge map,
    // which is the content the pipeline sees, and closes that caveat.
    {
        bincv::Pyramid<uint32_t, 1, 3, 5, 7> deep(gray.cols, gray.rows);
        const cv::Mat bin0 = referencePreprocess(gray, 17);
        deep.level<0>().fromCVMat(bin0);
        deep.build<bincv::PyrDownFilter::Box2x2, bincv::PyrDownBorder::Replicate>();
        std::printf("\n ---- re-run: the UNCAPPED ladder's real alphabet ----\n");
        printLevelAlphabet(deep.level<0>(), 0);
        printLevelAlphabet(deep.level<1>(), 1);
        printLevelAlphabet(deep.level<2>(), 2);
        printLevelAlphabet(deep.level<3>(), 3);
    }

    // No pass/fail asserted here: the rule is evaluated from the whole curve, and
    // asserting a band inside the sweep that produces it would be deciding the
    // experiment from inside the measurement.
    BINCV_CHECK(true);
}


// ---------------------------------------------------------------------------
// THE COARSE-LEVEL WINDOW BORDER.
//
// The bit-depth question is blocked here: 1/2/2/2 is 1.1285 px over all 102 real-frame
// keypoints and 0.0016 px over the 43 that never clip. The metric below is
// YIELD, chosen before the first run, because three of the four arms trade points for
// accuracy and a per-point error alone would reward throwing points away.
// ---------------------------------------------------------------------------
namespace {

struct Yield {
    size_t eligible = 0;   ///< the denominator: ALL eligible keypoints, always
    size_t attempted = 0;  ///< how many the arm even tried (arm D tries fewer)
    size_t usable = 0;     ///< tracked AND within the 1.0 px tolerance
    double rmsUsable = 0.0;
    double rmsAll = 0.0;
    size_t bytes = 0;
    double fraction() const {
        return eligible ? static_cast<double>(usable) / static_cast<double>(eligible) : 0.0;
    }
};

/// @brief One arm: a ladder, a point subset, and an entry-level policy.
/// @param eligibleTotal The DENOMINATOR -- every eligible keypoint in the frame,
/// including the ones this arm declined to attempt. That is what makes arm
/// D's 59% discard count against it.
template <typename WordType, size_t... LevelBits>
Yield runArm(const char* label, const BinMat<WordType>& prevSrc, const BinMat<WordType>& nextSrc,
             const Warp& warp, const std::vector<Point2f>& pts, size_t eligibleTotal,
             bincv::LKEntryLevel policy, double modelError) {
    LadderPipeline<WordType, LevelBits...> fe(prevSrc.cols(), prevSrc.rows());
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    LKParams params;  // the reference pipeline's parameters verbatim, except the policy under test
    params.entryLevel = policy;
    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> status(pts.size());
    bincv::calcOpticalFlowPyrLK(fe.levels, pts.data(), out.data(), status.data(), nullptr,
                                pts.size(), params);

    Yield y;
    y.eligible = eligibleTotal;
    y.attempted = pts.size();
    y.bytes = fe.bytes();
    const double bound = kMaxTolerance + modelError;
    double sumSqUsable = 0.0, sumSqAll = 0.0;
    size_t counted = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (status[i] == 0) continue;
        double gx = 0.0, gy = 0.0;
        warp.forward(static_cast<double>(pts[i].x), static_cast<double>(pts[i].y), gx, gy);
        const double ex = static_cast<double>(out[i].x) - gx;
        const double ey = static_cast<double>(out[i].y) - gy;
        const double e = std::sqrt(ex * ex + ey * ey);
        sumSqAll += e * e;
        ++counted;
        if (e <= bound) {
            ++y.usable;
            sumSqUsable += e * e;
        }
    }
    y.rmsUsable = y.usable ? std::sqrt(sumSqUsable / static_cast<double>(y.usable)) : 0.0;
    y.rmsAll = counted ? std::sqrt(sumSqAll / static_cast<double>(counted)) : 0.0;
    std::printf(" %-28s attempted=%3zu usable=%3zu/%3zu YIELD=%5.1f%% "
                "rms(usable)=%7.4f rms(all)=%8.4f bytes=%7zu\n",
                label, y.attempted, y.usable, y.eligible, 100.0 * y.fraction(), y.rmsUsable,
                y.rmsAll, y.bytes);
    return y;
}


/// @brief The bytes the REFERENCE's per-level border scheme would actually cost.
/// @note Reported separately from arm B's measurement scaffold because they are
/// NOT the same thing -- see runArmB. `buildOpticalFlowPyramid` allocates
/// every level with a `winSize`-wide border on all four sides, so level l
/// is (w_l + 2*win) x (h_l + 2*win). The relative cost is WORST at the
/// coarse levels, which is the opposite of where intuition puts it.
size_t referenceBorderBytes(int width, int height, int levels, const std::vector<size_t>& bits,
                            int win) {
    size_t words = 0;
    int w = width, h = height;
    for (int l = 0; l < levels; ++l) {
        const int pw = w + 2 * win, ph = h + 2 * win;
        const size_t rowWords = (static_cast<size_t>(pw) + 31) / 32;
        // two frames at `bits[l]` planes, two derivatives at bits[l]+1 planes each
        const size_t planes = 2 * bits[static_cast<size_t>(l)] + 2 * (bits[static_cast<size_t>(l)] + 1);
        words += rowWords * static_cast<size_t>(ph) * planes;
        w = static_cast<int>(bincv::pyrDownWidth(static_cast<size_t>(w)));
        h = static_cast<int>(bincv::pyrDownHeight(static_cast<size_t>(h)));
    }
    return words * sizeof(uint32_t);
}

/// @brief ARM B -- a padded pyramid, measured WITHOUT touching the kernel.
///
/// **HOW, AND WHY IT IS AN UPPER BOUND RATHER THAN THE REFERENCE'S SCHEME.**
/// The reference pads every level by `winSize` after building it, which needs a
/// per-level coordinate origin the tracker does not have. Padding LEVEL 0 by
/// `win * 2^(levels-1)` instead gives level l a margin of `win * 2^(levels-1-l)`
/// -- exactly `win` at the deepest level and MORE at every finer one -- and it
/// costs nothing in the kernel, because a single level-0 offset survives the
/// `* scale` propagation intact. So this arm answers "what does having the window
/// always inside BUY", which is what band B needs to know, and it answers it
/// generously: if even this does not reach the gate, no padding scheme does.
/// Its footprint is NOT the reference's and is not reported as such --
/// `referenceBorderBytes` computes that separately.
///
/// The padding is reflect-101 on the GRAYSCALE, the reference's own border, applied
/// before binarization so the border carries plausible edge content rather than a
/// manufactured constant.
template <typename WordType, size_t... LevelBits>
Yield runArmB(const cv::Mat& gray, const Warp& warp, const std::vector<Point2f>& pts,
              size_t eligibleTotal, double modelError, int pad) {
    cv::Mat warped;
    cv::warpAffine(gray, warped, affineOf(warp), gray.size(), cv::INTER_CUBIC,
                   cv::BORDER_REFLECT_101);
    cv::Mat gp, wp;
    cv::copyMakeBorder(gray, gp, pad, pad, pad, pad, cv::BORDER_REFLECT_101);
    cv::copyMakeBorder(warped, wp, pad, pad, pad, pad, cv::BORDER_REFLECT_101);
    const cv::Mat bin0 = referencePreprocess(gp, 17);
    const cv::Mat bin1 = referencePreprocess(wp, 17);

    BinMat<WordType> prevSrc(gp.cols, gp.rows), nextSrc(gp.cols, gp.rows);
    prevSrc.fromCVMat(bin0);
    nextSrc.fromCVMat(bin1);

    LadderPipeline<WordType, LevelBits...> fe(gp.cols, gp.rows);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    // The SAME keypoints, in padded coordinates. A constant level-0 offset is the
    // one thing that survives `prevPts * scale` at every level without the kernel
    // knowing about it.
    std::vector<Point2f> shifted;
    shifted.reserve(pts.size());
    for (const Point2f& q : pts) {
        shifted.push_back(Point2f{q.x + static_cast<float>(pad), q.y + static_cast<float>(pad)});
    }

    LKParams params;
    std::vector<Point2f> out(shifted.size());
    std::vector<uint8_t> status(shifted.size());
    bincv::calcOpticalFlowPyrLK(fe.levels, shifted.data(), out.data(), status.data(), nullptr,
                                shifted.size(), params);

    Yield y;
    y.eligible = eligibleTotal;
    y.attempted = pts.size();
    y.bytes = fe.bytes();
    const double bound = kMaxTolerance + modelError;
    double sumSqUsable = 0.0, sumSqAll = 0.0;
    size_t counted = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (status[i] == 0) continue;
        // Ground truth in UNPADDED coordinates, then offset -- the warp is a
        // property of the original frame and must not be evaluated in the padded
        // frame's coordinates, where its center of rotation would move.
        double gx = 0.0, gy = 0.0;
        warp.forward(static_cast<double>(pts[i].x), static_cast<double>(pts[i].y), gx, gy);
        const double ex = static_cast<double>(out[i].x) - (gx + pad);
        const double ey = static_cast<double>(out[i].y) - (gy + pad);
        const double e = std::sqrt(ex * ex + ey * ey);
        sumSqAll += e * e;
        ++counted;
        if (e <= bound) {
            ++y.usable;
            sumSqUsable += e * e;
        }
    }
    y.rmsUsable = y.usable ? std::sqrt(sumSqUsable / static_cast<double>(y.usable)) : 0.0;
    y.rmsAll = counted ? std::sqrt(sumSqAll / static_cast<double>(counted)) : 0.0;
    std::printf(" %-28s attempted=%3zu usable=%3zu/%3zu YIELD=%5.1f%% "
                "rms(usable)=%7.4f rms(all)=%8.4f bytes=%7zu*\n",
                "B padded pyramid (bound)", y.attempted, y.usable, y.eligible,
                100.0 * y.fraction(), y.rmsUsable, y.rmsAll, y.bytes);
    return y;
}

template <typename WordType, size_t... LevelBits>
void x25Case(const cv::Mat& gray, const char* ladderName, const char* caseName, const Warp& warp,
             double modelError) {
    cv::Mat warped;
    cv::warpAffine(gray, warped, affineOf(warp), gray.size(), cv::INTER_CUBIC,
                   cv::BORDER_REFLECT_101);
    const cv::Mat bin0 = referencePreprocess(gray, 17);
    const cv::Mat bin1 = referencePreprocess(warped, 17);
    BinMat<WordType> prevSrc(gray.cols, gray.rows), nextSrc(gray.cols, gray.rows);
    prevSrc.fromCVMat(bin0);
    nextSrc.fromCVMat(bin1);

    Pipeline<WordType> base(gray.cols, gray.rows, 4);
    base.prev[0].fromCVMat(bin0);
    base.next[0].fromCVMat(bin1);
    base.build();
    LKParams params;
    const std::vector<Point2f> all = eligiblePoints(base.dx[0], base.dy[0], gray.cols, gray.rows,
                                                    warp, params.winWidth, params.winHeight);
    const std::vector<Point2f> unclipped =
        unclippedAtEveryLevel(base, all, params.winWidth, params.winHeight);

    std::printf("\n %s ladder %s -- %zu eligible (%zu never clip), usable bound %.2f px\n",
                caseName, ladderName, all.size(), unclipped.size(), kMaxTolerance + modelError);
    runArm<WordType, LevelBits...>("A clip, all levels (ships)", prevSrc, nextSrc, warp, all,
                                   all.size(), bincv::LKEntryLevel::Coarsest, modelError);
    runArm<WordType, LevelBits...>("C per-point entry level", prevSrc, nextSrc, warp, all,
                                   all.size(), bincv::LKEntryLevel::DeepestFitting, modelError);
    runArm<WordType, LevelBits...>("D reject anything clipping", prevSrc, nextSrc, warp,
                                   unclipped, all.size(), bincv::LKEntryLevel::Coarsest,
                                   modelError);
    // Band B of the rule: arms C and D did not both clear the gate, so B is
    // built. `pad` gives the DEEPEST level exactly a winSize margin.
    runArmB<WordType, LevelBits...>(gray, warp, all, all.size(), modelError,
                                    params.winWidth * (1 << 3));
    std::printf(" * arm B's bytes are its SCAFFOLD's, not the reference scheme's;"
                " that is %zu B\n",
                referenceBorderBytes(gray.cols, gray.rows, 4,
                                     std::vector<size_t>{LevelBits...}, params.winWidth));
}

} // namespace

BINCV_TEST(Flow, X25_CoarseLevelBorder_uint32_t) {
    const cv::Mat gray = loadRealFrame();
    if (gray.empty()) {
        std::printf(" (skipped: sample image not found)\n");
        BINCV_CHECK(true);
        return;
    }
    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double rotModel = halfWin * 1.0 * 3.14159265358979323846 / 180.0;
    const double scaleModel = halfWin * 0.02;

    std::printf("\n ===================================================================\n"
                " the coarse-level window border.\n"
                " YIELD = eligible keypoints tracked within %.2f px, over ALL eligible\n"
                " keypoints -- a point DROPPED by policy counts as not usable, which\n"
                " is what makes arm D's discard count against it.\n"
                " Arms A and C see every point; arm D sees only the never-clipping ones.\n"
                " ===================================================================\n",
                kMaxTolerance);

    const char* kL1 = "1/1/1/1";
    const char* kL2 = "1/2/2/2";
    struct Case { const char* name; Warp warp; double model; };
    std::printf("\n ---- ladder 1/1/1/1 (ships) ----\n");
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "shift (1, 0)", translation(1.0, 0.0), 0.0);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "shift (0.25, 0.25)", translation(0.25, 0.25), 0.0);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "shift (0.75, 0.75)", translation(0.75, 0.75), 0.0);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "shift (2, -3)", translation(2.0, -3.0), 0.0);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "shift (6, 4)", translation(6.0, 4.0), 0.0);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "rotate 1 deg",
                                  rotation(1.0, gray.cols * 0.5, gray.rows * 0.5), rotModel);
    x25Case<uint32_t, 1, 1, 1, 1>(gray, kL1, "scale 1.02",
                                  scaling(1.02, gray.cols * 0.5, gray.rows * 0.5), scaleModel);

    std::printf("\n ---- ladder 1/2/2/2 (the leader) ----\n");
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "shift (1, 0)", translation(1.0, 0.0), 0.0);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "shift (0.25, 0.25)", translation(0.25, 0.25), 0.0);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "shift (0.75, 0.75)", translation(0.75, 0.75), 0.0);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "shift (2, -3)", translation(2.0, -3.0), 0.0);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "shift (6, 4)", translation(6.0, 4.0), 0.0);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "rotate 1 deg",
                                  rotation(1.0, gray.cols * 0.5, gray.rows * 0.5), rotModel);
    x25Case<uint32_t, 1, 2, 2, 2>(gray, kL2, "scale 1.02",
                                  scaling(1.02, gray.cols * 0.5, gray.rows * 0.5), scaleModel);

    // The bands are evaluated from the whole table; deciding one inside the
    // measurement that produces it would be circular.
    BINCV_CHECK(true);
}


// ---------------------------------------------------------------------------
// ROUTE (a) AGAINST ROUTE (b).
//
// Same frame, same keypoints, same window, same ladder, same yield metric. The
// two differ in the SEARCH and in nothing else, which is what makes this a
// comparison of algorithms rather than of border behaviors.
// ---------------------------------------------------------------------------
namespace {

/// @brief Route (a) over a 1-bit ladder built by the existing Pipeline.
Yield runBlockMatch(const char* label, Pipeline<uint32_t>& fe, const Warp& warp,
                    const std::vector<Point2f>& pts, size_t eligibleTotal, double modelError,
                    int radius, bool subPixel) {
    std::vector<bincv::BlockMatchLevel<uint32_t>> levels;
    levels.reserve(fe.prev.size());
    for (size_t i = 0; i < fe.prev.size(); ++i) {
        levels.push_back(bincv::blockMatchLevel(fe.prev[i], fe.next[i]));
    }
    bincv::BlockMatchParams params;
    params.searchRadius = radius;
    params.subPixel = subPixel;

    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> status(pts.size());
    bincv::calcOpticalFlowBlockMatch(levels.data(), levels.size(), pts.data(), out.data(),
                                     status.data(), pts.size(), params);

    Yield y;
    y.eligible = eligibleTotal;
    y.attempted = pts.size();
    // ROUTE (a)'s FOOTPRINT IS THE TWO FRAME LADDERS AND NOTHING ELSE. It forms no
    // derivative, so the two SignedQuantMat ladders route (b) carries do not exist
    // here -- that is a real saving and it is counted, not assumed.
    size_t words = 0;
    for (size_t i = 0; i < fe.prev.size(); ++i) {
        words += fe.prev[i].sizeInWords() + fe.next[i].sizeInWords();
    }
    y.bytes = words * sizeof(uint32_t);

    const double bound = kMaxTolerance + modelError;
    double sumSqUsable = 0.0, sumSqAll = 0.0;
    size_t counted = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (status[i] == 0) continue;
        double gx = 0.0, gy = 0.0;
        warp.forward(static_cast<double>(pts[i].x), static_cast<double>(pts[i].y), gx, gy);
        const double ex = static_cast<double>(out[i].x) - gx;
        const double ey = static_cast<double>(out[i].y) - gy;
        const double e = std::sqrt(ex * ex + ey * ey);
        sumSqAll += e * e;
        ++counted;
        if (e <= bound) {
            ++y.usable;
            sumSqUsable += e * e;
        }
    }
    y.rmsUsable = y.usable ? std::sqrt(sumSqUsable / static_cast<double>(y.usable)) : 0.0;
    y.rmsAll = counted ? std::sqrt(sumSqAll / static_cast<double>(counted)) : 0.0;
    std::printf(" %-28s attempted=%3zu usable=%3zu/%3zu YIELD=%5.1f%% "
                "rms(usable)=%7.4f rms(all)=%8.4f bytes=%7zu\n",
                label, y.attempted, y.usable, y.eligible, 100.0 * y.fraction(), y.rmsUsable,
                y.rmsAll, y.bytes);
    return y;
}

void x26Case(const cv::Mat& gray, const char* caseName, const Warp& warp, double modelError) {
    cv::Mat warped;
    cv::warpAffine(gray, warped, affineOf(warp), gray.size(), cv::INTER_CUBIC,
                   cv::BORDER_REFLECT_101);
    const cv::Mat bin0 = referencePreprocess(gray, 17);
    const cv::Mat bin1 = referencePreprocess(warped, 17);

    Pipeline<uint32_t> fe(gray.cols, gray.rows, 4);
    fe.prev[0].fromCVMat(bin0);
    fe.next[0].fromCVMat(bin1);
    fe.build();
    LKParams lkParams;
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], gray.cols, gray.rows, warp,
                                                    lkParams.winWidth, lkParams.winHeight);

    BinMat<uint32_t> prevSrc(gray.cols, gray.rows), nextSrc(gray.cols, gray.rows);
    prevSrc.fromCVMat(bin0);
    nextSrc.fromCVMat(bin1);

    std::printf("\n %s -- %zu eligible, usable bound %.2f px\n", caseName, pts.size(),
                kMaxTolerance + modelError);
    // Route (b), SAME 1/1/1/1 ladder -- the algorithm question.
    runArm<uint32_t, 1, 1, 1, 1>("(b) LK, ladder 1/1/1/1", prevSrc, nextSrc, warp, pts, pts.size(),
                                 bincv::LKEntryLevel::Coarsest, modelError);
    // Route (b) on its best ladder -- the practical question. Route (a) cannot
    // enter this comparison without an N-bit cost function.
    runArm<uint32_t, 1, 2, 2, 2>("(b) LK, ladder 1/2/2/2", prevSrc, nextSrc, warp, pts, pts.size(),
                                 bincv::LKEntryLevel::Coarsest, modelError);
    runBlockMatch("(a1) block, R=2, integer", fe, warp, pts, pts.size(), modelError, 2, false);
    runBlockMatch("(a2) block, R=2, subpixel", fe, warp, pts, pts.size(), modelError, 2, true);
    runBlockMatch("(a2) block, R=4, subpixel", fe, warp, pts, pts.size(), modelError, 4, true);
}

} // namespace

BINCV_TEST(Flow, X26_BlockMatchVersusLK_uint32_t) {
    const cv::Mat gray = loadRealFrame();
    if (gray.empty()) {
        std::printf(" (skipped: sample image not found)\n");
        BINCV_CHECK(true);
        return;
    }
    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double rotModel = halfWin * 1.0 * 3.14159265358979323846 / 180.0;
    const double scaleModel = halfWin * 0.02;

    std::printf("\n ===================================================================\n"
                " route (a) Hamming block matching vs route (b) hybrid LK.\n"
                " Derived BEFORE measuring: an integer-only matcher returns round(d),\n"
                " so its error is min(q, 1-q) per axis -- 0.2887 px per axis and\n"
                " 0.408 px over two, for q uniform. (a1) landing near that is a\n"
                " confirmation the search works, NOT a finding about accuracy.\n"
                " ===================================================================\n");

    x26Case(gray, "shift (1, 0)", translation(1.0, 0.0), 0.0);
    x26Case(gray, "shift (0.25, 0.25)", translation(0.25, 0.25), 0.0);
    x26Case(gray, "shift (0.75, 0.75)", translation(0.75, 0.75), 0.0);
    x26Case(gray, "shift (2, -3)", translation(2.0, -3.0), 0.0);
    x26Case(gray, "shift (6, 4)", translation(6.0, 4.0), 0.0);
    x26Case(gray, "rotate 1 deg", rotation(1.0, gray.cols * 0.5, gray.rows * 0.5), rotModel);
    x26Case(gray, "scale 1.02", scaling(1.02, gray.cols * 0.5, gray.rows * 0.5), scaleModel);
    BINCV_CHECK(true);
}


// ---------------------------------------------------------------------------
// DOES THE DOWNSAMPLING FILTER CHANGE THE ACCURACY STORY?
//
// Every accuracy number in this project was measured on a BOX-DOWNSAMPLED
// pyramid, because BOX_2x2 is the only one of the reference's six
// LKPyrDownFilterType variants binCV implements. A 2x2 box is a poor lowpass and
// aliases, and aliasing at coarse levels is a classic cause of pyramid-LK failure
// -- so it is a candidate cause earlier measurements could not see.
//
// THE FILTERS ARE BUILT HERE WITH A REFERENCE IMPLEMENTATION, NOT A BIT-SLICED
// KERNEL, AND DELIBERATELY SO. The question is whether the filter matters at all.
// If it does not, no fast kernel needs writing; if it does, the kernel is worth the
// work and this arm is the accuracy target it must reproduce. Same discipline as
// the ceilings measured elsewhere.
//
// Each level is built by filtering the PREVIOUS level and subsampling by 2, then
// quantizing to N bits -- which is what the paper's Fig. 12 describes and what
// pyrDown does, differing only in the filter.
// ---------------------------------------------------------------------------
namespace {

enum class PyrFilter { Box2x2, Gaussian5x5, Gaussian3x3, Box3x3, Median3x3, DirectSubsample };

const char* filterName(PyrFilter f) {
    switch (f) {
        case PyrFilter::Box2x2: return "BOX_2x2 (shipped)";
        case PyrFilter::Gaussian5x5: return "GAUSSIAN_5x5 (anchor)";
        case PyrFilter::Gaussian3x3: return "GAUSSIAN_3x3";
        case PyrFilter::Box3x3: return "BOX_3x3";
        case PyrFilter::Median3x3: return "MEDIAN_3x3";
        default: return "DIRECT_SUBSAMPLE";
    }
}

// This harness builds its levels with binCV's own bit-sliced pyramid kernels,
// verified exact against a per-pixel integer reference in tests/test_pyramid.cpp.
// A float reference -- cv::sepFilter2D / cv::blur on CV_32F, quantized into each
// level -- would model a pyramid with NO CASCADED QUANTIZATION ERROR, which is not
// the pyramid the tracker sees; nothing stands in for the real kernels.

} // namespace


namespace {

/// Builds a LadderPipeline's levels 1.. with **binCV's own `pyrDownFiltered`
/// cascade** -- the pipeline that ships. Level 0 is the binary frame in every arm;
/// it is the input, not a choice.
///
/// ===========================================================================
/// THE SEED IS THE SHIPPED CASCADE, AND THAT IS THE POINT.
///
/// binCV quantizes level 1 to N1 bits, then filters THAT QUANTIZED LEVEL to make
/// level 2, and so on, so each coarse level is a quantization of a quantization of
/// a quantization. A seed that builds the whole pyramid in `CV_32F` and quantizes
/// EACH LEVEL FROM THE FLOAT CHAIN models a pyramid with **no cascaded quantization
/// error** where the shipped one has three stages of it, and **systematically
/// understates the cost of taking bits away**. Measured: such a seed prices level
/// 3's second bit at **-0.69 yield points** where the pipeline measures **-4.6** --
/// a 6.7x understatement, enough to invert a dominance claim across all three
/// pyramid parameters.
///
/// `MEDIAN_3x3` is not on this path: binCV has no median kernel (one was declined
/// on the evidence), so there is nothing to measure the shipped pipeline against,
/// and comparing four real filters against one idealised one in the same table is
/// exactly the mixing this seed exists to avoid.
/// ===========================================================================
template <bincv::PyrDownFilter F, typename WordType, size_t... LevelBits>
void seedPyramid(LadderPipeline<WordType, LevelBits...>& fe, const cv::Mat& binPrev,
                 const cv::Mat& binNext) {
    for (int y = 0; y < binPrev.rows; ++y) {
        for (int x = 0; x < binPrev.cols; ++x) {
            fe.prev.template level<0>().set(y, x, binPrev.at<uchar>(y, x) ? 1u : 0u);
            fe.next.template level<0>().set(y, x, binNext.at<uchar>(y, x) ? 1u : 0u);
        }
    }
    // The shipped cascade: each level is filtered from the QUANTIZED level above it.
    fe.prev.template build<F, bincv::PyrDownBorder::Reflect101>();
    fe.next.template build<F, bincv::PyrDownBorder::Reflect101>();
    fe.template buildDeriv<0>();
    fe.template bind<0>();
}

/// Runtime filter -> compile-time dispatch, so a sweep can loop over filters.
template <typename WordType, size_t... LevelBits>
void seedFiltered(LadderPipeline<WordType, LevelBits...>& fe, const cv::Mat& binPrev,
                  const cv::Mat& binNext, PyrFilter f) {
    using B = bincv::PyrDownFilter;
    switch (f) {
        case PyrFilter::DirectSubsample:
            seedPyramid<B::DirectSubsample>(fe, binPrev, binNext); break;
        case PyrFilter::Box2x2:      seedPyramid<B::Box2x2>(fe, binPrev, binNext); break;
        case PyrFilter::Box3x3:      seedPyramid<B::Box3x3>(fe, binPrev, binNext); break;
        case PyrFilter::Gaussian3x3: seedPyramid<B::Gaussian3x3>(fe, binPrev, binNext); break;
        case PyrFilter::Gaussian5x5: seedPyramid<B::Gaussian5x5>(fe, binPrev, binNext); break;
        case PyrFilter::Median3x3:
        default:
            // No binCV kernel exists; callers must not sweep this arm any more.
            std::fprintf(stderr, "MEDIAN_3x3 has no binCV kernel and no "
                                 "float-reference stand-in.\n");
            std::abort();
    }
}

/// Yield for one (filter, ladder) point.
template <typename WordType, size_t... LevelBits>
Yield runFilterArm(const cv::Mat& binPrev, const cv::Mat& binNext, const Warp& warp,
                   const std::vector<Point2f>& pts, double modelError, PyrFilter f) {
    LadderPipeline<WordType, LevelBits...> fe(binPrev.cols, binPrev.rows);
    seedFiltered(fe, binPrev, binNext, f);
    LKParams params;
    std::vector<Point2f> out(pts.size());
    std::vector<uint8_t> status(pts.size());
    bincv::calcOpticalFlowPyrLK(fe.levels, pts.data(), out.data(), status.data(), nullptr,
                                pts.size(), params);
    Yield y;
    y.eligible = pts.size();
    y.attempted = pts.size();
    y.bytes = fe.bytes();
    const double bound = kMaxTolerance + modelError;
    double sq = 0.0;
    size_t counted = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (!status[i]) continue;
        double gx = 0.0, gy = 0.0;
        warp.forward(pts[i].x, pts[i].y, gx, gy);
        const double ex = out[i].x - gx, ey = out[i].y - gy;
        const double e = std::sqrt(ex * ex + ey * ey);
        ++counted;
        if (e <= bound) { ++y.usable; sq += e * e; }
    }
    y.rmsUsable = y.usable ? std::sqrt(sq / static_cast<double>(y.usable)) : 0.0;
    (void)counted;
    return y;
}

} // namespace

BINCV_TEST(Flow, PyramidFilterDesignSpace_uint32_t) {
    const cv::Mat gray = loadRealFrame();
    if (gray.empty()) { std::printf(" (skipped: sample image not found)\n"); BINCV_CHECK(true); return; }

    struct Case { const char* name; Warp warp; double model; };
    LKParams lkp;
    const double halfWin = 0.5 * (lkp.winWidth - 1);
    const std::vector<Case> cases = {
        {"shift (1, 0)", translation(1.0, 0.0), 0.0},
        {"shift (0.25,0.25)", translation(0.25, 0.25), 0.0},
        {"shift (0.75,0.75)", translation(0.75, 0.75), 0.0},
        {"shift (2, -3)", translation(2.0, -3.0), 0.0},
        {"shift (6, 4)", translation(6.0, 4.0), 0.0},
        {"rotate 1 deg", rotation(1.0, gray.cols * 0.5, gray.rows * 0.5),
         halfWin * 3.14159265358979323846 / 180.0},
    };
    const PyrFilter filters[] = {PyrFilter::Gaussian5x5, PyrFilter::Gaussian3x3,
                                 PyrFilter::Box3x3,      PyrFilter::Box2x2,
                                 PyrFilter::DirectSubsample};
    // MEDIAN_3x3 dropped: binCV has no median kernel, so there is nothing to
    // measure the shipped pipeline against. a measurement had already excluded it on
    // evidence -- 7.53 points below the box and flat in N.

    std::printf("\n ===================================================================\n"
                " the pyramid design space, FILTER x BIT DEPTH.\n"
                " Filters built with a REFERENCE implementation, not a bit-sliced\n"
                " kernel: the question is whether the filter matters at all.\n"
                " ANCHOR is GAUSSIAN_5x5 -- what cv::buildOpticalFlowPyramid applies.\n"
                " Level 0 is the binary frame in every arm; only levels 1-3 vary.\n"
                " ===================================================================\n");

    for (const Case& c : cases) {
        cv::Mat warped;
        cv::warpAffine(gray, warped, affineOf(c.warp), gray.size(), cv::INTER_CUBIC,
                       cv::BORDER_REFLECT_101);
        const cv::Mat b0 = referencePreprocess(gray, 17);
        const cv::Mat b1 = referencePreprocess(warped, 17);
        Pipeline<uint32_t> base(gray.cols, gray.rows, 4);
        base.prev[0].fromCVMat(b0); base.next[0].fromCVMat(b1); base.build();
        const std::vector<Point2f> pts = eligiblePoints(base.dx[0], base.dy[0], gray.cols,
                                                        gray.rows, c.warp, lkp.winWidth,
                                                        lkp.winHeight);
        std::printf("\n %s -- %zu eligible, bound %.2f px\n", c.name, pts.size(),
                    kMaxTolerance + c.model);
        // N is capped at 7: the derivative of an N-bit level is SignedQuantMat<N>,
            // which needs N+1 planes and QuantMat tops out at 8. The paper stores 8 bits
            // for its Gaussian; 7 is the closest binCV can represent.
            std::printf(" %-24s %10s %10s %10s %10s\n", "filter", "N=2", "N=3", "N=5", "N=7");
        for (PyrFilter f : filters) {
            const Yield y2 = runFilterArm<uint32_t, 1, 2, 2, 2>(b0, b1, c.warp, pts, c.model, f);
            const Yield y3 = runFilterArm<uint32_t, 1, 3, 3, 3>(b0, b1, c.warp, pts, c.model, f);
            const Yield y5 = runFilterArm<uint32_t, 1, 5, 5, 5>(b0, b1, c.warp, pts, c.model, f);
            const Yield y8 = runFilterArm<uint32_t, 1, 7, 7, 7>(b0, b1, c.warp, pts, c.model, f);
            std::printf(" %-24s %9.1f%% %9.1f%% %9.1f%% %9.1f%%\n", filterName(f),
                        100.0 * y2.fraction(), 100.0 * y3.fraction(), 100.0 * y5.fraction(),
                        100.0 * y8.fraction());
        }
    }
    std::printf("\n Values are YIELD: eligible keypoints tracked within the bound.\n");
    BINCV_CHECK(true);
}

// ---------------------------------------------------------------------------
// SEQUENCE ARM: the same design space over MANY frames.
//
// The table above is ONE image and ~102 eligible keypoints per case. The choice
// between BOX_2x2 and BOX_3x3 rested on a 1.47-point yield difference measured at that
// sample size, which is not obviously larger than the frame-to-frame spread --
// so the ranking is worth re-reading over a sequence before anyone leans on it.
//
// Gated on the environment, and DELIBERATELY so: the gate must stay hermetic and
// must not depend on a dataset that is not in the repository. With no variable
// set this test skips in one check, which is what verify.sh sees. Set
//
// BINCV_FILTER_SWEEP_FRAMES=<dir> directory of frames (PNG), sorted by name
// BINCV_FILTER_SWEEP_STRIDE=<n> sample every n-th frame (default 1)
// BINCV_FILTER_SWEEP_SHARD=<i>/<k> run only frames congruent to i mod k
//
// and it sweeps. Each arm prints one machine-readable ROW line so shards merge
// by summation -- yields are ratios and cannot be averaged across frames with
// different eligible counts.
// ---------------------------------------------------------------------------
// ===========================================================================
// THE LADDER x FILTER SWEEP, over a sequence.
//
// Is 1/2/2/2 still the operating point? The DEEPENING direction is already closed
// -- BOX_2x2 is flat from N=2 to N=7 -- so what is left
// is the opposite one: 1/2/2/2 asserts that EVERY coarse level needs two bits,
// and 1/2/1/1 and 1/2/2/1 have never been run. BOX_3x3 then became cheap
// enough that a shallower ladder with a better filter might beat a deeper ladder
// with a cheap one, so the two axes are swept together rather than separately.
//
// Yield only -- time and bytes come from benchmark/pyramid_depth_benchmark.cpp on
// the reference device, because a development machine cannot answer either.
// Gated on BINCV_LADDER_SWEEP_FRAMES for the same reason the sequence arm above is.
// ===========================================================================
BINCV_TEST(Flow, LadderFilterSequence_uint32_t) {
    const char* dir = std::getenv("BINCV_LADDER_SWEEP_FRAMES");
    if (!dir) {
        std::printf(" (skipped: set BINCV_LADDER_SWEEP_FRAMES=<frame-dir> to run the ladder sweep)\n");
        BINCV_CHECK(true);
        return;
    }
    size_t stride = 1;
    if (const char* sv = std::getenv("BINCV_LADDER_SWEEP_STRIDE")) {
        const long v = std::atol(sv);
        if (v > 0) stride = static_cast<size_t>(v);
    }
    size_t shard = 0, shards = 1;
    if (const char* sh = std::getenv("BINCV_LADDER_SWEEP_SHARD")) {
        long a = 0, b = 1;
        if (std::sscanf(sh, "%ld/%ld", &a, &b) == 2 && b > 0 && a >= 0 && a < b) {
            shard = static_cast<size_t>(a);
            shards = static_cast<size_t>(b);
        }
    }
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".png") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    const cv::Mat probe = files.empty() ? cv::Mat()
                                        : cv::imread(files[0].string(), cv::IMREAD_GRAYSCALE);
    if (probe.empty()) {
        std::printf(" (skipped: no readable frames under %s)\n", dir);
        BINCV_CHECK(true);
        return;
    }

    struct Case { const char* name; Warp warp; double model; };
    LKParams lkp;
    const double halfWin = 0.5 * (lkp.winWidth - 1);
    const std::vector<Case> cases = {
        {"shift (1, 0)", translation(1.0, 0.0), 0.0},
        {"shift (0.25,0.25)", translation(0.25, 0.25), 0.0},
        {"shift (0.75,0.75)", translation(0.75, 0.75), 0.0},
        {"shift (2, -3)", translation(2.0, -3.0), 0.0},
        {"shift (6, 4)", translation(6.0, 4.0), 0.0},
        {"rotate 1 deg", rotation(1.0, probe.cols * 0.5, probe.rows * 0.5),
         halfWin * 3.14159265358979323846 / 180.0},
    };
    // 4 ladders x 2 filters. Bytes are a property of the ladder alone.
    static const char* kLadder[4] = {"1/1/1/1", "1/2/1/1", "1/2/2/1", "1/2/2/2"};
    size_t elig[4][2] = {}, usable[4][2] = {}, bytes[4] = {};
    size_t frames = 0;

    std::printf("\n =================================================================\n"
                " LADDER x FILTER over a sequence. dir %s\n"
                " %zu frames present, stride %zu\n"
                " =================================================================\n",
                dir, files.size(), stride);

    for (size_t fi = 0; fi < files.size(); fi += stride) {
        if ((fi / stride) % shards != shard) continue;
        const cv::Mat gray = cv::imread(files[fi].string(), cv::IMREAD_GRAYSCALE);
        if (gray.empty() || gray.cols != probe.cols || gray.rows != probe.rows) continue;
        const cv::Mat b0 = referencePreprocess(gray, 17);
        for (const Case& c : cases) {
            cv::Mat warped;
            cv::warpAffine(gray, warped, affineOf(c.warp), gray.size(), cv::INTER_CUBIC,
                           cv::BORDER_REFLECT_101);
            const cv::Mat b1 = referencePreprocess(warped, 17);
            Pipeline<uint32_t> base(gray.cols, gray.rows, 4);
            base.prev[0].fromCVMat(b0); base.next[0].fromCVMat(b1); base.build();
            const std::vector<Point2f> pts =
                eligiblePoints(base.dx[0], base.dy[0], gray.cols, gray.rows, c.warp,
                               lkp.winWidth, lkp.winHeight);
            if (pts.empty()) continue;
            for (size_t fk = 0; fk < 2; ++fk) {
                const PyrFilter f = fk == 0 ? PyrFilter::Box2x2 : PyrFilter::Box3x3;
                const Yield y0 = runFilterArm<uint32_t, 1, 1, 1, 1>(b0, b1, c.warp, pts, c.model, f);
                const Yield y1 = runFilterArm<uint32_t, 1, 2, 1, 1>(b0, b1, c.warp, pts, c.model, f);
                const Yield y2 = runFilterArm<uint32_t, 1, 2, 2, 1>(b0, b1, c.warp, pts, c.model, f);
                const Yield y3 = runFilterArm<uint32_t, 1, 2, 2, 2>(b0, b1, c.warp, pts, c.model, f);
                const Yield* ys[4] = {&y0, &y1, &y2, &y3};
                for (size_t L = 0; L < 4; ++L) {
                    elig[L][fk] += ys[L]->eligible;
                    usable[L][fk] += ys[L]->usable;
                    bytes[L] = ys[L]->bytes;
                }
            }
        }
        ++frames;
        if (frames % 25 == 0) std::printf(" ... %zu frames\n", frames);
    }

    std::printf("\n %zu frames measured\n", frames);
    std::printf("\n %-10s %12s %12s %12s\n", "ladder", "BOX_2x2", "BOX_3x3", "bytes");
    for (size_t L = 0; L < 4; ++L) {
        const double a = elig[L][0] ? 100.0 * static_cast<double>(usable[L][0]) /
                                          static_cast<double>(elig[L][0]) : 0.0;
        const double b = elig[L][1] ? 100.0 * static_cast<double>(usable[L][1]) /
                                          static_cast<double>(elig[L][1]) : 0.0;
        std::printf(" %-10s %11.2f%% %11.2f%% %12zu\n", kLadder[L], a, b, bytes[L]);
    }
    for (size_t L = 0; L < 4; ++L)
        for (size_t fk = 0; fk < 2; ++fk)
            std::printf("LADDER_ROW %zu %zu %zu %zu %zu\n", L, fk, elig[L][fk], usable[L][fk], bytes[L]);
    std::printf("LADDER_FRAMES %zu\n", frames);
    BINCV_CHECK(true);
}

BINCV_TEST(Flow, PyramidFilterDesignSpaceSequence_uint32_t) {
    const char* dir = std::getenv("BINCV_FILTER_SWEEP_FRAMES");
    if (!dir) {
        std::printf(" (skipped: set BINCV_FILTER_SWEEP_FRAMES=<frame-dir> to run the sequence arm)\n");
        BINCV_CHECK(true);
        return;
    }
    size_t stride = 1;
    if (const char* sv = std::getenv("BINCV_FILTER_SWEEP_STRIDE")) {
        const long v = std::atol(sv);
        if (v > 0) stride = static_cast<size_t>(v);
    }
    size_t shard = 0, shards = 1;
    if (const char* sh = std::getenv("BINCV_FILTER_SWEEP_SHARD")) {
        long a = 0, b = 1;
        if (std::sscanf(sh, "%ld/%ld", &a, &b) == 2 && b > 0 && a >= 0 && a < b) {
            shard = static_cast<size_t>(a);
            shards = static_cast<size_t>(b);
        }
    }

    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".png") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::printf(" (skipped: no .png frames under %s)\n", dir);
        BINCV_CHECK(true);
        return;
    }

    struct Case { const char* name; Warp warp; double model; };
    LKParams lkp;
    const double halfWin = 0.5 * (lkp.winWidth - 1);
    const cv::Mat probe = cv::imread(files[0].string(), cv::IMREAD_GRAYSCALE);
    if (probe.empty()) {
        std::printf(" (skipped: could not read %s)\n", files[0].string().c_str());
        BINCV_CHECK(true);
        return;
    }
    const std::vector<Case> cases = {
        {"shift (1, 0)", translation(1.0, 0.0), 0.0},
        {"shift (0.25,0.25)", translation(0.25, 0.25), 0.0},
        {"shift (0.75,0.75)", translation(0.75, 0.75), 0.0},
        {"shift (2, -3)", translation(2.0, -3.0), 0.0},
        {"shift (6, 4)", translation(6.0, 4.0), 0.0},
        {"rotate 1 deg", rotation(1.0, probe.cols * 0.5, probe.rows * 0.5),
         halfWin * 3.14159265358979323846 / 180.0},
    };
    const PyrFilter filters[] = {PyrFilter::Gaussian5x5, PyrFilter::Gaussian3x3,
                                 PyrFilter::Box3x3,      PyrFilter::Box2x2,
                                 PyrFilter::DirectSubsample};
    // MEDIAN_3x3 dropped: binCV has no median kernel, so there is nothing to
    // measure the shipped pipeline against. a measurement had already excluded it on
    // evidence -- 7.53 points below the box and flat in N.
    static const size_t kDepths[4] = {2, 3, 5, 7};

    // [filter][depth] totals, summed over every frame and every warp case.
    size_t elig[5][4] = {}, usable[5][4] = {};
    // Per-frame yield, kept so the SPREAD is reportable rather than only the mean.
    std::vector<double> perFrame[5][4];
    size_t frames = 0;

    std::printf("\n ===================================================================\n"
                " sequence arm: FILTER x BIT DEPTH over a frame sequence.\n"
                " dir %s\n"
                " %zu frames present, stride %zu, shard %zu/%zu\n"
                " ===================================================================\n",
                dir, files.size(), stride, shard, shards);

    for (size_t fi = 0; fi < files.size(); fi += stride) {
        if ((fi / stride) % shards != shard) continue;
        const cv::Mat gray = cv::imread(files[fi].string(), cv::IMREAD_GRAYSCALE);
        if (gray.empty() || gray.cols != probe.cols || gray.rows != probe.rows) continue;
        const cv::Mat b0 = referencePreprocess(gray, 17);

        size_t fElig[5][4] = {}, fUsable[5][4] = {};
        for (const Case& c : cases) {
            cv::Mat warped;
            cv::warpAffine(gray, warped, affineOf(c.warp), gray.size(), cv::INTER_CUBIC,
                           cv::BORDER_REFLECT_101);
            const cv::Mat b1 = referencePreprocess(warped, 17);
            Pipeline<uint32_t> base(gray.cols, gray.rows, 4);
            base.prev[0].fromCVMat(b0); base.next[0].fromCVMat(b1); base.build();
            const std::vector<Point2f> pts =
                eligiblePoints(base.dx[0], base.dy[0], gray.cols, gray.rows, c.warp,
                               lkp.winWidth, lkp.winHeight);
            if (pts.empty()) continue;
            for (size_t k = 0; k < 5; ++k) {
                const PyrFilter f = filters[k];
                const Yield y[4] = {runFilterArm<uint32_t, 1, 2, 2, 2>(b0, b1, c.warp, pts, c.model, f),
                                    runFilterArm<uint32_t, 1, 3, 3, 3>(b0, b1, c.warp, pts, c.model, f),
                                    runFilterArm<uint32_t, 1, 5, 5, 5>(b0, b1, c.warp, pts, c.model, f),
                                    runFilterArm<uint32_t, 1, 7, 7, 7>(b0, b1, c.warp, pts, c.model, f)};
                for (size_t d = 0; d < 4; ++d) {
                    fElig[k][d] += y[d].eligible;
                    fUsable[k][d] += y[d].usable;
                }
            }
        }
        for (size_t k = 0; k < 5; ++k) {
            for (size_t d = 0; d < 4; ++d) {
                elig[k][d] += fElig[k][d];
                usable[k][d] += fUsable[k][d];
                if (fElig[k][d]) {
                    perFrame[k][d].push_back(static_cast<double>(fUsable[k][d]) /
                                             static_cast<double>(fElig[k][d]));
                }
            }
        }
        ++frames;
        if (frames % 25 == 0) std::printf(" ... %zu frames\n", frames);
    }

    std::printf("\n %zu frames measured (shard %zu/%zu)\n", frames, shard, shards);
    std::printf("\n %-24s %10s %10s %10s %10s\n", "filter", "N=2", "N=3", "N=5", "N=7");
    for (size_t k = 0; k < 5; ++k) {
        std::printf(" %-24s", filterName(filters[k]));
        for (size_t d = 0; d < 4; ++d) {
            const double y = elig[k][d] ? 100.0 * static_cast<double>(usable[k][d]) /
                                              static_cast<double>(elig[k][d])
                                        : 0.0;
            std::printf(" %9.2f%%", y);
        }
        std::printf("\n");
    }
    // Frame-to-frame spread of the two arms the choice was made between: if the 10th-90th
    // bands overlap heavily, the ranking is a claim about the mean, not about
    // any individual frame, and the entry has to say so.
    std::printf("\n per-frame spread (p10 / median / p90), N=3:\n");
    for (size_t k = 0; k < 5; ++k) {
        std::vector<double> v = perFrame[k][1];
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        const auto q = [&v](double p) {
            return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))];
        };
        std::printf(" %-24s %8.2f%% %8.2f%% %8.2f%%\n", filterName(filters[k]),
                    100.0 * q(0.10), 100.0 * q(0.50), 100.0 * q(0.90));
    }
    // Machine-readable, for merging shards by SUMMATION. Yields are ratios; a
    // mean of per-shard yields is not the yield of the union unless every shard
    // has the same eligible count, which they do not.
    for (size_t k = 0; k < 5; ++k) {
        for (size_t d = 0; d < 4; ++d) {
            std::printf("ROW %zu %zu %zu %zu\n", k, kDepths[d], elig[k][d], usable[k][d]);
        }
    }
    std::printf("FRAMES %zu\n", frames);
    BINCV_CHECK(true);
}

#endif // BINCV_WITH_OPENCV


// ---------------------------------------------------------------------------
// -- THE INITIAL-FLOW MODE
//
// `LKParams::useInitialFlow` starts each point's search from the estimate already in
// `nextPts` rather than from `prevPts`. It exists because a VIO frontend has an IMU: a
// pose prediction says roughly where every feature went before the tracker runs.
//
// THE SHARP TEST IS THE IDENTITY, NOT THE IMPROVEMENT. Seeding the guess with
// `prevPts` is, by definition, exactly what the default does -- so the two must agree
// BIT FOR BIT, on every point, every status and every err. That single check covers the
// scaling, the entry-level interaction and the propagation between levels at once, and
// it fails loudly if the flag is wired into the wrong pass. An "it converged better"
// test cannot do that: a plumbing error that merely shifts the seed a little still
// converges.
// ---------------------------------------------------------------------------

BINCV_TEST(Flow, InitialFlowWithPrevPtsIsExactlyTheDefault_uint32_t) {
    using W = uint32_t;
    Pipeline<W> fe(320, 240, 4);
    const Warp warp = translation(3.0, -2.0);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();

    LKParams params;
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], fe.prev[0].cols(),
                                                    fe.prev[0].rows(), warp, params.winWidth,
                                                    params.winHeight);
    BINCV_CHECK(pts.size() >= 16);

    std::vector<Point2f> outA(pts.size()), outB(pts.size());
    std::vector<uint8_t> stA(pts.size()), stB(pts.size());
    std::vector<float> errA(pts.size()), errB(pts.size());

    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), outA.data(),
                                   stA.data(), errA.data(), pts.size(), params);

    // The guess IS prevPts, so the flag must change nothing whatsoever.
    LKParams seeded = params;
    seeded.useInitialFlow = true;
    outB = pts;
    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), outB.data(),
                                   stB.data(), errB.data(), pts.size(), seeded);

    size_t differ = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (outA[i].x != outB[i].x || outA[i].y != outB[i].y) ++differ;
        if (stA[i] != stB[i]) ++differ;
        if (errA[i] != errB[i]) ++differ;
    }
    std::printf(" initial-flow seeded with prevPts: %zu of %zu points differ from the default\n",
                differ, pts.size());
    BINCV_CHECK_EQ(differ, size_t{0});
}

BINCV_TEST(Flow, InitialFlowSeedIsReadAndUsed_uint32_t) {
    using W = uint32_t;
    Pipeline<W> fe(320, 240, 4);
    // A translation far enough that the coarsest level's estimate matters, so a WRONG
    // guess cannot be silently corrected back to the right answer by the fine levels.
    const Warp warp = translation(5.0, 4.0);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();

    LKParams params;
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], fe.prev[0].cols(),
                                                    fe.prev[0].rows(), warp, params.winWidth,
                                                    params.winHeight);
    BINCV_CHECK(pts.size() >= 16);

    LKParams seeded = params;
    seeded.useInitialFlow = true;

    // A guess AT the truth and a guess far from it. If the seed were being ignored the
    // two would come back identical; if it were being read they cannot, because the
    // second starts its coarsest-level search 12 px away in the wrong direction.
    std::vector<Point2f> good(pts.size()), bad(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        double gx = 0.0, gy = 0.0;
        warp.forward(static_cast<double>(pts[i].x), static_cast<double>(pts[i].y), gx, gy);
        good[i] = Point2f{static_cast<float>(gx), static_cast<float>(gy)};
        bad[i] = Point2f{pts[i].x - 12.0f, pts[i].y + 12.0f};
    }
    std::vector<uint8_t> stG(pts.size()), stB(pts.size());
    std::vector<float> errG(pts.size()), errB(pts.size());
    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), good.data(),
                                   stG.data(), errG.data(), pts.size(), seeded);
    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), bad.data(),
                                   stB.data(), errB.data(), pts.size(), seeded);

    size_t differ = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (good[i].x != bad[i].x || good[i].y != bad[i].y) ++differ;
    }
    const FlowStats sg = measure(pts, good, stG, warp);
    const FlowStats sb = measure(pts, bad, stB, warp);
    std::printf(" seed at truth: rms %.4f (%zu tracked) | seed 17 px off: rms %.4f (%zu tracked)"
                " | %zu of %zu points differ\n",
                sg.rms, sg.tracked, sb.rms, sb.tracked, differ, pts.size());
    // THE SEED IS READ. Not "the good one is better" -- that is a separate question and is
    // measured there, on both architectures, against a range of guess errors.
    BINCV_CHECK(differ > 0);
    BINCV_CHECK(sg.rms <= kRmsTolerance);
}

BINCV_TEST(Flow, InitialFlowSurvivesTheZeroLevelExit_uint32_t) {
    using W = uint32_t;
    // With no levels every point is lost. WITHOUT a guess the last estimate is the
    // point itself; WITH one the caller's estimate is the last estimate there is, and
    // overwriting it with prevPts would throw away the better of the two.
    const std::vector<Point2f> pts = {{10.0f, 10.0f}, {20.0f, 30.0f}};
    std::vector<Point2f> out = {{11.5f, 12.5f}, {23.0f, 34.0f}};
    std::vector<uint8_t> st(2);

    LKParams seeded;
    seeded.useInitialFlow = true;
    bincv::calcOpticalFlowPyrLK<W>(static_cast<const bincv::LKLevel<W>*>(nullptr), 0, pts.data(),
                                   out.data(), st.data(), nullptr, 2, seeded);
    BINCV_CHECK(out[0].x == 11.5f && out[0].y == 12.5f);
    BINCV_CHECK(out[1].x == 23.0f && out[1].y == 34.0f);
    BINCV_CHECK_EQ(st[0], uint8_t{0});
    BINCV_CHECK_EQ(st[1], uint8_t{0});

    std::vector<Point2f> plain = {{11.5f, 12.5f}, {23.0f, 34.0f}};
    bincv::calcOpticalFlowPyrLK<W>(static_cast<const bincv::LKLevel<W>*>(nullptr), 0, pts.data(),
                                   plain.data(), st.data(), nullptr, 2, LKParams{});
    BINCV_CHECK(plain[0].x == 10.0f && plain[0].y == 10.0f);
    BINCV_CHECK(plain[1].x == 20.0f && plain[1].y == 30.0f);
}


// ---------------------------------------------------------------------------
// -- THE RESIDUAL REJECT
//
// Past the pyramid's reach the tracker does not fail, it answers confidently:
// measured 54.7 px of endpoint error with `status = 1` on every point. `maxResidual`
// clears `status` when the level-0 residual -- the number `err` already carries --
// exceeds a threshold.
//
// THE DEFAULT IS OFF AND THIS FILE PINS THAT FIRST, because the parameter changes which
// points a caller keeps and every recorded pipeline number was taken without it.
// ---------------------------------------------------------------------------

BINCV_TEST(Flow, ResidualRejectDefaultsOffAndChangesNothing_uint32_t) {
    using W = uint32_t;
    Pipeline<W> fe(320, 240, 4);
    const Warp warp = translation(3.0, -2.0);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();

    LKParams params;
    BINCV_CHECK(params.maxResidual == 0.0f);
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], fe.prev[0].cols(),
                                                    fe.prev[0].rows(), warp, params.winWidth,
                                                    params.winHeight);
    std::vector<Point2f> a(pts.size()), b(pts.size());
    std::vector<uint8_t> sa(pts.size()), sb(pts.size());
    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), a.data(),
                                   sa.data(), nullptr, pts.size(), params);
    LKParams off = params;
    off.maxResidual = 0.0f;
    bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), b.data(),
                                   sb.data(), nullptr, pts.size(), off);
    size_t differ = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (a[i].x != b[i].x || a[i].y != b[i].y || sa[i] != sb[i]) ++differ;
    }
    BINCV_CHECK_EQ(differ, size_t{0});
}

BINCV_TEST(Flow, ResidualRejectRemovesTheSilentLargeMotionFailure_uint32_t) {
    using W = uint32_t;
    // 28 px, which measured as past the cliff: at 19 px every point is good and at
    // 28 px every point is wrong, so this is the case this is about.
    Pipeline<W> fe(640, 480, 4);
    const Warp warp = translation(24.0, 16.0);
    renderWarped(fe.prev[0], Warp{});
    renderWarped(fe.next[0], warp);
    fe.build();

    LKParams params;
    const std::vector<Point2f> pts = eligiblePoints(fe.dx[0], fe.dy[0], fe.prev[0].cols(),
                                                    fe.prev[0].rows(), warp, params.winWidth,
                                                    params.winHeight);
    BINCV_CHECK(pts.size() >= 50);

    auto run = [&](float thr, size_t& tracked, size_t& wrong) {
        LKParams p = params;
        p.maxResidual = thr;
        std::vector<Point2f> out(pts.size());
        std::vector<uint8_t> st(pts.size());
        bincv::calcOpticalFlowPyrLK<W>(fe.levels.data(), fe.levels.size(), pts.data(), out.data(),
                                       st.data(), nullptr, pts.size(), p);
        tracked = 0; wrong = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (!st[i]) continue;
            ++tracked;
            double gx = 0.0, gy = 0.0;
            warp.forward(static_cast<double>(pts[i].x), static_cast<double>(pts[i].y), gx, gy);
            if (std::hypot(static_cast<double>(out[i].x) - gx,
                           static_cast<double>(out[i].y) - gy) > 1.0) ++wrong;
        }
    };

    size_t trackedOff = 0, wrongOff = 0, trackedOn = 0, wrongOn = 0;
    run(0.0f, trackedOff, wrongOff);
    run(0.05f, trackedOn, wrongOn);
    std::printf(" 24px motion: reject OFF -> %zu tracked, %zu wrong; reject 0.05 -> %zu "
                "tracked, %zu wrong\n", trackedOff, wrongOff, trackedOn, wrongOn);

    // OFF: the failure this rule exists for -- points reported tracked and not close.
    BINCV_CHECK(wrongOff > 0);
    // ON: none of them survive. This is the whole claim.
    BINCV_CHECK_EQ(wrongOn, size_t{0});
}


// ---------------------------------------------------------------------------
// -- THE STAGING STACK BUDGET
//
// The tracker stages each window into two STACK buffers. The row cap bounds their
// SHAPE; their SIZE then floats with the bit depth and the word type. On a desktop that
// is noise. On a Cortex-M with a 16 KB stack, the N = 8 figure is the whole stack -- and
// overflowing one there is silent corruption, not a crash.
//
// `BINCV_STAGING_BUDGET_BYTES` turns that into a build error. This case pins the sizes
// the budget is checked against, so a layout change that quietly doubles them fails here
// rather than on a board.
// ---------------------------------------------------------------------------
BINCV_TEST(Flow, StagingStackBytesAreWhatTheBudgetAssumes) {
    // 64 rows x (3N + 2) staged words + 64 rows x 4N tap words -- so 64 * (7N + 2)
    // words -- PLUS 24 bytes of `TapCache` scalars (`tapX`, `tapY`, `valid` with its
    // padding). The constant is small and easy to forget, and forgetting it is how a
    // budget check ends up off by one cache line.
    auto expect = [](size_t n, size_t wordBytes) {
        return size_t{64} * (7 * n + 2) * wordBytes + 24;
    };
    BINCV_CHECK_EQ((bincv::stagingStackBytes<1, uint32_t>()), expect(1, 4));
    BINCV_CHECK_EQ((bincv::stagingStackBytes<2, uint32_t>()), expect(2, 4));
    BINCV_CHECK_EQ((bincv::stagingStackBytes<8, uint32_t>()), expect(8, 4));
    BINCV_CHECK_EQ((bincv::stagingStackBytes<2, uint64_t>()), expect(2, 8));

    std::printf(" staging stack: uint32 N=1 %zu B N=2 %zu B N=8 %zu B | uint64 N=2 %zu B\n",
                bincv::stagingStackBytes<1, uint32_t>(), bincv::stagingStackBytes<2, uint32_t>(),
                bincv::stagingStackBytes<8, uint32_t>(), bincv::stagingStackBytes<2, uint64_t>());

    // THE SHIPPED LADDER MUST FIT A SMALL TARGET, and that is the claim worth pinning:
    // 1/2/2/2 at 32-bit words is what an embedded caller actually runs.
    // Locals, because `stagingStackBytes<2, uint32_t>` inside a one-argument macro
    // reads its comma as an argument separator.
    const size_t n1 = bincv::stagingStackBytes<1, uint32_t>();
    const size_t n2 = bincv::stagingStackBytes<2, uint32_t>();
    BINCV_CHECK(n1 <= 4096);
    BINCV_CHECK(n2 <= 8192);
    // And the default budget must admit everything binCV ships, or the library would
    // not compile out of the box.
    BINCV_CHECK(n2 <= static_cast<size_t>(BINCV_STAGING_BUDGET_BYTES));

    // A 64-bit word DOUBLES it. Relevant: whichever way that question goes, a
    // native 64-bit staging path costs twice the stack of narrowing to 32.
    // The ARRAYS double; the 24 bytes of scalars do not, so it is 2x less that constant.
    const size_t n2w64 = bincv::stagingStackBytes<2, uint64_t>();
    BINCV_CHECK_EQ(n2w64, 2 * (n2 - 24) + 24);
}

BINCV_TEST_MAIN("test_opticalflow")

// ---------------------------------------------------------------------------
// `stagedCovariance`'s NEON arm and its scalar loop are two spellings of the
// same population counts, and `impl::lkCovarianceNeonEnabled()` is the switch
// that lets one binary run both. Same frames, same points, same parameters; the
// only difference is the switch. On a build without the NEON arm (x86-64, or
// any non-aarch64 target) the switch changes nothing and the comparison is of a
// run against itself, which is the case where the fast path's own gate excludes
// it: it still has to report identical output, and it says so in its print.
// ---------------------------------------------------------------------------
BINCV_TEST(Flow, CovarianceNeonArmIsBitExact_uint32_t) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    const Warp warp = translation(1.3, -0.7);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, warp);

    LadderPipeline<uint32_t, 1, 2, 2, 2> fe(width, height);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    std::vector<Point2f> pts;
    for (int y = 1; y < height - 1; y += 5) {
        for (int x = 1; x < width - 1; x += 7) {
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
        }
    }
    const size_t n = pts.size();
    std::vector<Point2f> outA(n), outB(n);
    std::vector<uint8_t> stA(n), stB(n);
    std::vector<float> errA(n), errB(n);
    LKParams params;

    bincv::impl::lkCovarianceNeonEnabled() = true;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outA.data(), stA.data(), errA.data(), n,
                         params);
    bincv::impl::lkCovarianceNeonEnabled() = false;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outB.data(), stB.data(), errB.data(), n,
                         params);
    bincv::impl::lkCovarianceNeonEnabled() = true;

    size_t posDiff = 0, statusDiff = 0, errDiff = 0, tracked = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stA[i] != stB[i]) ++statusDiff;
        if (stA[i]) ++tracked;
        if (std::memcmp(&outA[i], &outB[i], sizeof(Point2f)) != 0) ++posDiff;
        if (std::memcmp(&errA[i], &errB[i], sizeof(float)) != 0) ++errDiff;
    }
#if defined(BINCV_HAVE_NEON)
    const char* arm = "EXERCISED (NEON arm compiled)";
#else
    const char* arm = "not compiled on this machine (scalar arm both times)";
#endif
    std::printf("\n %zu points, %zu tracked; NEON covariance %s\n", n, tracked, arm);
    std::printf(" NEON vs scalar: %zu positions differ, %zu status, %zu err\n", posDiff,
                statusDiff, errDiff);
    BINCV_CHECK(n > 100);
    BINCV_CHECK(tracked > 20);
    BINCV_CHECK(posDiff == 0);
    BINCV_CHECK(statusDiff == 0);
    BINCV_CHECK(errDiff == 0);
}

inline uint64_t nextRand(uint64_t& state) {  // xorshift64
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

// ---------------------------------------------------------------------------
// Derivatives on demand (ops/opticalFlowOnDemand.hpp) against the stored planes.
// First the staged words themselves, the one place the two forms differ: every
// window position along every edge and through the interior, every border type,
// several depths and word types. Inside the window the words must be the stored
// form's exactly; a sign may differ only where the magnitude is zero.
// ---------------------------------------------------------------------------
template <size_t N, typename WordType>
size_t onDemandStagingMismatches(int width, int height, bincv::BorderType border, uint64_t seed,
                                 size_t& windows) {
    using bincv::impl::StagedWindow;
    using bincv::impl::RegionWords;
    bincv::QuantMat<N, WordType> src(width, height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            src.set(y, x, static_cast<unsigned>(nextRand(seed) % (1u << N)));
    bincv::SignedQuantMat<N, WordType> dx(width, height), dy(width, height);
    bincv::derivativeX(src, dx, border);
    bincv::derivativeY(src, dy, border);
    bincv::LKLevelN<N, WordType> stored;
    for (size_t k = 0; k < N; ++k) {
        stored.prev[k] = src.constPlane(k);
        stored.next[k] = src.constPlane(k);
        stored.dxMag[k] = dx.constMagnitude(k);
        stored.dyMag[k] = dy.constMagnitude(k);
    }
    stored.dxSign = dx.constSign();
    stored.dySign = dy.constSign();
    const auto onDemand =
        bincv::impl::onDemandImpl(bincv::lkLevelOnDemand(src, src, border));

    constexpr size_t kBits = bincv::impl::bitsPerWord<WordType>();
    // The reference width where the word holds it, and a window the whole word wide,
    // whose top bit is the only one that reads past the word.
    const size_t widths[2] = {kBits < 31 ? kBits - 1 : 31, kBits};
    size_t bad = 0;
    for (size_t winW : widths)
    for (int y0 = -4; y0 < height; y0 += 3) {
        for (int x0 = -6; x0 < width; ++x0) {
            const bincv::Rect window(x0, y0, static_cast<int>(winW), 9);
            const RegionWords<WordType> r = bincv::impl::clipRegion<WordType>(
                static_cast<size_t>(width), static_cast<size_t>(height), window);
            if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
            StagedWindow<N, WordType> a{}, b{};
            const bool sa = bincv::impl::stageWindow(stored, r, a);
            const bool sb = bincv::impl::stageWindow(onDemand, r, b);
            if (sa != sb) { ++bad; continue; }
            if (!sa) continue;
            ++windows;
            for (size_t i = 0; i < r.y1 - r.y0; ++i) {
                for (size_t k = 0; k < N; ++k) {
                    if (a.self[i][k] != b.self[i][k] || a.magX[i][k] != b.magX[i][k] ||
                        a.magY[i][k] != b.magY[i][k])
                        ++bad;
                }
                WordType mx = 0, my = 0;
                for (size_t k = 0; k < N; ++k) {
                    mx = static_cast<WordType>(mx | a.magX[i][k]);
                    my = static_cast<WordType>(my | a.magY[i][k]);
                }
                if (static_cast<WordType>((a.signX[i] ^ b.signX[i]) & mx) != 0 ||
                    static_cast<WordType>((a.signY[i] ^ b.signY[i]) & my) != 0)
                    ++bad;
            }
        }
    }
    return bad;
}

BINCV_TEST(Flow, OnDemandStagingMatchesStoredDerivatives) {
    const bincv::BorderType borders[] = {bincv::BORDER_REFLECT_101, bincv::BORDER_REFLECT,
                                         bincv::BORDER_REPLICATE, bincv::BORDER_WRAP,
                                         bincv::BORDER_CONSTANT};
    size_t bad = 0, windows = 0;
    uint64_t seed = 0xD1CEULL;
    for (bincv::BorderType border : borders) {
        bad += onDemandStagingMismatches<1, uint32_t>(70, 23, border, seed++, windows);
        bad += onDemandStagingMismatches<2, uint32_t>(70, 23, border, seed++, windows);
        bad += onDemandStagingMismatches<3, uint32_t>(45, 19, border, seed++, windows);
        bad += onDemandStagingMismatches<2, uint64_t>(130, 17, border, seed++, windows);
        bad += onDemandStagingMismatches<1, uint16_t>(37, 15, border, seed++, windows);
        bad += onDemandStagingMismatches<2, uint8_t>(29, 13, border, seed++, windows);
        bad += onDemandStagingMismatches<1, uint32_t>(32, 9, border, seed++, windows);
        bad += onDemandStagingMismatches<1, uint32_t>(1, 5, border, seed++, windows);
    }
    std::printf(" on-demand staging vs stored derivatives: %zu windows, %zu differ\n", windows,
                bad);
    BINCV_CHECK_EQ(bad, static_cast<size_t>(0));
    BINCV_CHECK(windows > 10000);
}

// And whole ladders: the same pyramids tracked through stored derivative planes and
// through on-demand levels, every depth the tracker runs and three borders. Points,
// status and error must be the same bits.
template <size_t... LevelBits>
size_t onDemandTrackingMismatches(bincv::BorderType border, size_t& tracked, size_t& points,
                                  bincv::LKArithmetic arithmetic = bincv::LKArithmetic::Double) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, translation(1.3, -0.7));
    LadderPipeline<uint32_t, LevelBits...> fe(width, height);
    fe.border = border;
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    bincv::LKLevelsOnDemand<uint32_t, LevelBits...> od;
    bindOnDemand<0>(fe, od);

    std::vector<Point2f> pts;
    for (int y = 0; y < height; y += 5)
        for (int x = 0; x < width; x += 7)
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
    const size_t n = pts.size();
    std::vector<Point2f> outA(n), outB(n);
    std::vector<uint8_t> stA(n), stB(n);
    std::vector<float> errA(n), errB(n);
    LKParams params;
    params.arithmetic = arithmetic;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outA.data(), stA.data(), errA.data(), n, params);
    calcOpticalFlowPyrLK(od, pts.data(), outB.data(), stB.data(), errB.data(), n, params);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stA[i] != stB[i] || std::memcmp(&outA[i], &outB[i], sizeof(Point2f)) != 0 ||
            std::memcmp(&errA[i], &errB[i], sizeof(float)) != 0)
            ++bad;
        tracked += stA[i] != 0;
    }
    points += n;
    return bad;
}

BINCV_TEST(Flow, OnDemandTrackingMatchesStoredDerivatives) {
    const bincv::BorderType borders[] = {bincv::BORDER_REFLECT_101, bincv::BORDER_REPLICATE,
                                         bincv::BORDER_CONSTANT};
    size_t bad = 0, tracked = 0, points = 0;
    for (bincv::BorderType border : borders) {
        bad += onDemandTrackingMismatches<1, 2, 2, 2>(border, tracked, points);
        bad += onDemandTrackingMismatches<1, 1, 1, 1>(border, tracked, points);
        bad += onDemandTrackingMismatches<2, 3, 3>(border, tracked, points);
    }
    // The window-count arm stages through the same buffer; run it over on-demand too.
    bool& sw = bincv::impl::lkWindowCountEnabled();
    const bool saved = sw;
    sw = true;
    bad += onDemandTrackingMismatches<1, 2, 2, 2>(bincv::BORDER_REFLECT_101, tracked, points);
    // And the two narrow forms, with the window count's sum reuse off and on.
    for (const bool on : {false, true}) {
        sw = on;
        for (const bincv::LKArithmetic a : {bincv::LKArithmetic::Float, bincv::LKArithmetic::Fixed}) {
            bad += onDemandTrackingMismatches<1, 2, 2, 2>(bincv::BORDER_REFLECT_101, tracked,
                                                          points, a);
            bad += onDemandTrackingMismatches<2, 3, 3>(bincv::BORDER_REPLICATE, tracked, points,
                                                       a);
        }
    }
    sw = saved;
    std::printf(" on-demand vs stored tracking: %zu points, %zu tracked, %zu differ\n", points,
                tracked, bad);
    BINCV_CHECK_EQ(bad, static_cast<size_t>(0));
    BINCV_CHECK(tracked > points / 2);

    // A window the tracker cannot stage is refused, every point lost.
    LadderPipeline<uint32_t, 1, 2> fe(64, 48);
    fe.build();
    bincv::LKLevelsOnDemand<uint32_t, 1, 2> od;
    bindOnDemand<0>(fe, od);
    Point2f p{20.0f, 20.0f}, q{};
    uint8_t st = 1;
    LKParams wide;
    wide.winWidth = 41;
    wide.winHeight = 15;
#if BINCV_DEBUG_CHECKS
    (void)p; (void)q; (void)st; (void)wide;
#else
    calcOpticalFlowPyrLK(od, &p, &q, &st, nullptr, 1, wide);
    BINCV_CHECK_EQ(st, static_cast<uint8_t>(0));
#endif
}

// ---------------------------------------------------------------------------
// The staged covariance's window-count arm against the portable loop, directly:
// random staged windows -- magnitudes masked to a region, signs not, as staging
// leaves them -- at every row count a staged window can have, so every fold
// boundary is crossed. GradientCovariance's three integers must be identical.
// ---------------------------------------------------------------------------
template <size_t N>
size_t covarianceWindowCountMismatches(uint64_t seed, size_t& windows) {
    bincv::impl::StagedWindow<N, uint32_t> sw{};
    size_t bad = 0;
    for (size_t rows = 1; rows <= bincv::impl::kStagedMaxRows; ++rows) {
        for (int rep = 0; rep < 8; ++rep) {
            const uint32_t width = static_cast<uint32_t>(1 + nextRand(seed) % 32);
            const uint32_t region = width == 32 ? ~0u : ((1u << width) - 1u);
            // Density from sparse to full, so the lanes reach their limits too.
            const uint32_t dense = static_cast<uint32_t>(rep % 4);
            for (size_t i = 0; i < rows; ++i) {
                for (size_t k = 0; k < N; ++k) {
                    uint32_t mx = static_cast<uint32_t>(nextRand(seed));
                    uint32_t my = static_cast<uint32_t>(nextRand(seed));
                    for (uint32_t d = 0; d < dense; ++d) {
                        mx |= static_cast<uint32_t>(nextRand(seed));
                        my |= static_cast<uint32_t>(nextRand(seed));
                    }
                    sw.magX[i][k] = mx & region;
                    sw.magY[i][k] = my & region;
                }
                sw.signX[i] = static_cast<uint32_t>(nextRand(seed));
                sw.signY[i] = static_cast<uint32_t>(nextRand(seed));
            }
            bool& on = bincv::impl::lkWindowCountEnabled();
            const bool saved = on;
            on = true;
            const bincv::GradientCovariance a = bincv::impl::stagedCovariance<N, uint32_t>(sw, rows);
            on = false;
            const bincv::GradientCovariance b = bincv::impl::stagedCovariance<N, uint32_t>(sw, rows);
            on = saved;
            if (a.sumXX != b.sumXX || a.sumYY != b.sumYY || a.sumXY != b.sumXY) ++bad;
            ++windows;
        }
    }
    return bad;
}

BINCV_TEST(Flow, CovarianceWindowCountArmIsBitExact) {
    size_t windows1 = 0, windows2 = 0;
    const size_t bad1 = covarianceWindowCountMismatches<1>(0xC0FFEEULL, windows1);
    const size_t bad2 = covarianceWindowCountMismatches<2>(0xBEEF5ULL, windows2);
    std::printf(" covariance window count vs portable: N=1 %zu windows, %zu differ; "
                "N=2 %zu windows, %zu differ\n",
                windows1, bad1, windows2, bad2);
    BINCV_CHECK_EQ(bad1, static_cast<size_t>(0));
    BINCV_CHECK_EQ(bad2, static_cast<size_t>(0));
    BINCV_CHECK(windows1 > 500 && windows2 > 500);
}

// ---------------------------------------------------------------------------
// The residual's window-count arm (`impl::lkWindowCountEnabled()`) and the arm a
// hardware count takes are two spellings of the same integers: the first carries
// per-byte partial counts down the window and weights them once, the second counts
// and weights every row. Compiled and on by default only where a population count
// is software; this suite compiles it everywhere (tests/CMakeLists.txt), and the
// switch is what puts it under test on any other machine. Same frames, same
// points, every ladder depth the tracker runs; nothing may differ.
// ---------------------------------------------------------------------------
template <size_t... LevelBits>
void windowCountArmIsBitExact(const char* label) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, translation(1.3, -0.7));

    LadderPipeline<uint32_t, LevelBits...> fe(width, height);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    std::vector<Point2f> pts;
    for (int y = 1; y < height - 1; y += 5) {
        for (int x = 1; x < width - 1; x += 7) {
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
        }
    }
    const size_t n = pts.size();
    std::vector<Point2f> outA(n), outB(n);
    std::vector<uint8_t> stA(n), stB(n);
    std::vector<float> errA(n), errB(n);
    LKParams params;

    // The keypoint batch (AVX2) tracks without `residualSums` at all, so with it on
    // this comparison would hold the arm to itself without ever running it.
    bool& batch = bincv::impl::lkBatchEnabled();
    const bool savedBatch = batch;
    batch = false;
    bool& sw = bincv::impl::lkWindowCountEnabled();
    const bool saved = sw;
    sw = true;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outA.data(), stA.data(), errA.data(), n, params);
    sw = false;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outB.data(), stB.data(), errB.data(), n, params);
    sw = saved;
    batch = savedBatch;

    size_t posDiff = 0, statusDiff = 0, errDiff = 0, tracked = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stA[i] != stB[i]) ++statusDiff;
        if (stA[i]) ++tracked;
        if (std::memcmp(&outA[i], &outB[i], sizeof(Point2f)) != 0) ++posDiff;
        if (std::memcmp(&errA[i], &errB[i], sizeof(float)) != 0) ++errDiff;
    }
    std::printf(" %-10s %zu points, %zu tracked; window count vs per-row count: %zu positions,"
                " %zu status, %zu err differ\n",
                label, n, tracked, posDiff, statusDiff, errDiff);
    BINCV_CHECK(tracked > 20);
    BINCV_CHECK(posDiff == 0);
    BINCV_CHECK(statusDiff == 0);
    BINCV_CHECK(errDiff == 0);
}

BINCV_TEST(Flow, WindowCountArmIsBitExact) {
    windowCountArmIsBitExact<1, 2, 2, 2>("1/2/2/2");
    windowCountArmIsBitExact<1, 1, 1, 1>("1/1/1/1");
    windowCountArmIsBitExact<2, 3, 3>("2/3/3");
}

// ---------------------------------------------------------------------------
// The narrowed conversions (`impl::lkNarrowConvertEnabled()`): a 64-bit integer to
// double, and a floor to a 64-bit integer, taken through 32 bits where the value fits.
// Compiled and on by default only on the M and R profiles, where the 64-bit conversions are
// software; this suite compiles them everywhere (tests/CMakeLists.txt). The helpers at
// and across the 32-bit boundary first, then whole trackings with the switch on and off
// -- with the window-count arm and without, the reference window and a short one, and
// guesses far enough out of range to take the 64-bit route -- and nothing may differ.
// ---------------------------------------------------------------------------
template <size_t... LevelBits>
size_t narrowConvertMismatches(bool windowCount, int winHeight, size_t& tracked) {
    const int width = kW, height = kH;
    BinMat<uint32_t> prevSrc(width, height), nextSrc(width, height);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, translation(-2.6, 1.9));

    LadderPipeline<uint32_t, LevelBits...> fe(width, height);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();

    std::vector<Point2f> pts, guess;
    for (int y = 1; y < height - 1; y += 5) {
        for (int x = 1; x < width - 1; x += 7) {
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
            // Every ninth guess is far outside the 32-bit range, the rest near the answer.
            const bool far = pts.size() % 9 == 0;
            guess.push_back(Point2f{far ? 3.0e9f : static_cast<float>(x) - 2.0f,
                                    far ? -5.0e9f : static_cast<float>(y) + 2.0f});
        }
    }
    const size_t n = pts.size();
    LKParams params;
    params.winHeight = winHeight;
    params.useInitialFlow = true;
    std::vector<Point2f> outA(guess), outB(guess);
    std::vector<uint8_t> stA(n), stB(n);
    std::vector<float> errA(n), errB(n);

    bool& batch = bincv::impl::lkBatchEnabled();
    bool& wc = bincv::impl::lkWindowCountEnabled();
    bool& nc = bincv::impl::lkNarrowConvertEnabled();
    const bool savedBatch = batch, savedWc = wc, savedNc = nc;
    batch = false;
    wc = windowCount;
    nc = true;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outA.data(), stA.data(), errA.data(), n, params);
    nc = false;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outB.data(), stB.data(), errB.data(), n, params);
    batch = savedBatch;
    wc = savedWc;
    nc = savedNc;

    size_t bad = 0;
    tracked = 0;
    for (size_t i = 0; i < n; ++i) {
        tracked += stA[i] != 0;
        if (stA[i] != stB[i] || std::memcmp(&outA[i], &outB[i], sizeof(Point2f)) != 0 ||
            std::memcmp(&errA[i], &errB[i], sizeof(float)) != 0)
            ++bad;
    }
    return bad;
}

BINCV_TEST(Flow, NarrowConvertIsBitExact) {
    bool& nc = bincv::impl::lkNarrowConvertEnabled();
    const bool saved = nc;
    // The helpers, across the boundary. Every value must convert as the 64-bit
    // conversion converts it, whichever route it takes.
    const long long ints[] = {0, 1, -1, 2147483647LL, -2147483647LL - 1, 2147483648LL,
                              -2147483649LL, 1LL << 40, -(1LL << 40), 123456789LL};
    const double reals[] = {0.0, -0.5, 0.5, 2147483647.0, 2147483647.5, 2147483648.0,
                            -2147483648.0, -2147483648.5, -2147483649.0, 1e12, -1e12,
                            -1.0000001, 3.9999999};
    const float floats[] = {0.0f, -0.5f, 2147483520.0f, 2147483648.0f, -2147483648.0f,
                            -2147483904.0f, 3.0e9f, -5.0e9f, 7.25f, -7.25f};
    for (const bool on : {true, false}) {
        nc = on;
        for (const long long v : ints) {
            const double a = bincv::impl::exactToDouble(v), b = static_cast<double>(v);
            BINCV_CHECK(std::memcmp(&a, &b, sizeof a) == 0);
        }
        for (const double v : reals)
            BINCV_CHECK_EQ(bincv::impl::floorToInteger(v), static_cast<long long>(std::floor(v)));
        for (const float v : floats)
            BINCV_CHECK_EQ(bincv::impl::floorToInteger(v), static_cast<long long>(std::floor(v)));
    }
    nc = saved;

    size_t tracked = 0, bad = 0;
    for (const bool windowCount : {true, false}) {
        for (const int winHeight : {31, 15}) {
            bad += narrowConvertMismatches<1, 2, 2, 2>(windowCount, winHeight, tracked);
            BINCV_CHECK(tracked > 20);
            bad += narrowConvertMismatches<1, 2, 2>(windowCount, winHeight, tracked);
            BINCV_CHECK(tracked > 20);
            bad += narrowConvertMismatches<2, 3, 3>(windowCount, winHeight, tracked);
            BINCV_CHECK(tracked > 20);
        }
    }
    std::printf(" narrowed conversions vs 64-bit: %zu tracked points differ\n", bad);
    BINCV_CHECK_EQ(bad, static_cast<size_t>(0));
}

// ---------------------------------------------------------------------------
// THE NARROW FORMS (`LKArithmetic::Float` and `Fixed`). They are not bit-exact against
// `Double` and are not meant to be: benchmark/lk_arith_accuracy.cpp judges them on
// real frame pairs. What is held here is what must hold whatever that finds -- the
// integer helpers exact, the default unchanged, the tolerances every form must meet,
// each form actually running, each form the same points whether the window sums are
// reused or recounted, and a window past a form's integer bound refused.
// ---------------------------------------------------------------------------
BINCV_TEST(Flow, NarrowArithmeticHelpersAreExact) {
    BINCV_CHECK(LKParams{}.arithmetic == bincv::LKArithmetic::Double);
    uint64_t seed = 0xF1C5ED5EEDULL;
    size_t bad = 0, checked = 0;
    const long long edges[] = {0, 1, -1, 2, -2, 65535, 65536, -65536, -65537, 2147483647LL,
                               -2147483648LL, 2147483648LL, (1LL << 44) + 3, -(1LL << 44) - 5};
    for (const long long v : edges) {
        for (const unsigned k : {0u, 1u, 14u, 16u, 31u}) {
            const long double exact = std::floor(static_cast<long double>(v) /
                                                 static_cast<long double>(1ULL << k));
            bad += bincv::impl::floorShift(v, k) != static_cast<long long>(exact);
            ++checked;
        }
    }
    const long long dens[] = {1, 2, 3, 7, 961, 65536, 2147483647LL, 2147483648LL, 1LL << 40};
    for (int i = 0; i < 20000; ++i) {
        const long long d = i < 9 ? dens[i] : 1 + static_cast<long long>(nextRand(seed) >> (i % 40 + 20));
        long long n = static_cast<long long>(nextRand(seed) >> (i % 50 + 14));
        if (i & 1) n = -n;
        if (i % 7 == 0) n = (i & 2) ? d / 2 : -(d / 2);   // halves, and the 32-bit edge
        if (i % 11 == 0) n = (i & 2) ? 0x7FFFFFFFLL - d / 2 : -(0x7FFFFFFFLL - d / 2) - 1;
        // Round half away from zero, from exact integer arithmetic.
        const long long m = n >= 0 ? n : -n;
        const long long q = m / d, r = m % d;
        const long long up = (2 * r >= d) ? q + 1 : q;
        const long long want = n >= 0 ? up : -up;
        bad += bincv::impl::roundDiv(n, d) != want;
        ++checked;
    }
    std::printf(" floorShift and roundDiv: %zu checked, %zu wrong\n", checked, bad);
    BINCV_CHECK_EQ(bad, static_cast<size_t>(0));

    // toQ16: round(v * 2^16), halves up, against the same in long double, where every
    // step is exact. Every float in [128, 256) px with the low bits stepped (half of them
    // came out one unit high when the sum was rounded in float first), the floats around
    // 2^-17 (the one just below it did too), every integer and half-integer pixel and
    // their neighbours, both signs.
    size_t q16Bad = 0, q16Checked = 0;
    const auto q16 = [&](float v) {
        for (const float x : {v, -v}) {
            const long long want = static_cast<long long>(
                std::floor(static_cast<long double>(x) * 65536.0L + 0.5L));
            q16Bad += bincv::impl::toQ16(x) != want;
            ++q16Checked;
        }
    };
    for (float v = 128.0f; v < 256.0f; v = std::nextafter(v + 1.0f / 4096.0f, 512.0f)) q16(v);
    for (const float unit : {std::ldexp(1.0f, -17), std::ldexp(3.0f, -17)}) {
        float v = unit;
        for (int k = 0; k < 4; ++k) v = std::nextafter(v, 0.0f);
        for (int k = 0; k < 9; ++k, v = std::nextafter(v, 1.0f)) q16(v);
    }
    for (int i = 0; i <= 1600; ++i) {
        const float v = static_cast<float>(i) * 0.5f;
        q16(v);
        q16(std::nextafter(v, 0.0f));
        q16(std::nextafter(v, 1000.0f));
    }
    for (int i = 0; i < 100000; ++i) {
        // Any float from 2^-27 to 2^10 px: a random exponent and mantissa.
        const uint64_t r = nextRand(seed);
        const uint32_t bits = static_cast<uint32_t>((100 + r % 37) << 23) |
                              static_cast<uint32_t>((r >> 8) & 0x7FFFFFu);
        float v;
        std::memcpy(&v, &bits, sizeof v);
        q16(v);
    }
    std::printf(" toQ16: %zu checked, %zu wrong\n", q16Checked, q16Bad);
    BINCV_CHECK_EQ(q16Bad, static_cast<size_t>(0));
    BINCV_CHECK(q16Checked > 200000);
}

BINCV_TEST(Flow, NarrowArithmeticMeetsTheTolerances_uint32_t) {
    LKParams params;
    const double halfWin = 0.5 * static_cast<double>(params.winWidth - 1);
    const double rotModel = halfWin * 1.0 * 3.14159265358979323846 / 180.0;
    const double scaleModel = halfWin * 0.02;
    for (const bincv::LKArithmetic a : {bincv::LKArithmetic::Float, bincv::LKArithmetic::Fixed}) {
        gArithmetic = a;
        std::printf("\n %s form, the Double form's tolerances\n",
                    a == bincv::LKArithmetic::Float ? "Float" : "Fixed");
        runCase<uint32_t>("shift (0.25, 0.25)", kW, kH, translation(0.25, 0.25), 0.0);
        runCase<uint32_t>("shift (0.75, 0.25)", kW, kH, translation(0.75, 0.25), 0.0);
        runCase<uint32_t>("shift (2.25, -1.50)", kW, kH, translation(2.25, -1.50), 0.0);
        runCase<uint32_t>("shift (-5, 4)", kW, kH, translation(-5.0, 4.0), 0.0);
        runCase<uint32_t>("rotate 1 deg", kW, kH, rotation(1.0, kW * 0.5, kH * 0.5), rotModel);
        runCase<uint32_t>("scale 1.02", kW, kH, scaling(1.02, kW * 0.5, kH * 0.5), scaleModel);
    }
    gArithmetic = bincv::LKArithmetic::Double;
}

namespace {

/// Each narrow form against Double over one translation of the synthetic field, on
/// the shipped 1/2/2/2 ladder: how many points differ at all, how many change status,
/// and the median and largest distance where both tracked.
template <size_t... LevelBits>
void narrowAgainstDouble(bincv::LKArithmetic arithmetic, const Warp& warp, size_t& differ,
                         size_t& statusDiffer, size_t& both, double& median, double& largest) {
    BinMat<uint32_t> prevSrc(kW, kH), nextSrc(kW, kH);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, warp);
    LadderPipeline<uint32_t, LevelBits...> fe(kW, kH);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();
    std::vector<Point2f> pts;
    for (int y = 20; y < kH - 20; y += 6)
        for (int x = 20; x < kW - 20; x += 6)
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
    const size_t n = pts.size();
    std::vector<Point2f> outD(n), outN(n);
    std::vector<uint8_t> stD(n), stN(n);
    LKParams params;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outD.data(), stD.data(), nullptr, n, params);
    params.arithmetic = arithmetic;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outN.data(), stN.data(), nullptr, n, params);
    std::vector<double> d;
    for (size_t i = 0; i < n; ++i) {
        differ += std::memcmp(&outD[i], &outN[i], sizeof(Point2f)) != 0 || stD[i] != stN[i];
        statusDiffer += stD[i] != stN[i];
        if (stD[i] && stN[i]) {
            const double ex = static_cast<double>(outD[i].x) - static_cast<double>(outN[i].x);
            const double ey = static_cast<double>(outD[i].y) - static_cast<double>(outN[i].y);
            d.push_back(std::sqrt(ex * ex + ey * ey));
        }
    }
    both += d.size();
    std::sort(d.begin(), d.end());
    median = d.empty() ? 0.0 : d[d.size() / 2];
    largest = d.empty() ? 0.0 : d.back();
}

}  // namespace

BINCV_TEST(Flow, NarrowArithmeticRunsAndStaysNearDouble_uint32_t) {
    const LKParams defaults;
    for (const bincv::LKArithmetic a : {bincv::LKArithmetic::Float, bincv::LKArithmetic::Fixed}) {
        for (const Warp& w : {translation(0.3, -0.4), translation(2.6, 1.2)}) {
            size_t differ = 0, statusDiffer = 0, both = 0;
            double median = 0.0, largest = 0.0;
            narrowAgainstDouble<1, 2, 2, 2>(a, w, differ, statusDiffer, both, median, largest);
            std::printf(" %s vs Double: %zu tracked by both, %zu points differ, %zu in status, "
                        "median %.2e px, largest %.2e px\n",
                        a == bincv::LKArithmetic::Float ? "Float" : "Fixed", both, differ,
                        statusDiffer, median, largest);
            // The form runs: something differs in the last bits.
            BINCV_CHECK(differ > 0);
            BINCV_CHECK(both > 100);
            // The Double form's own answer is only defined to within its stopping
            // tolerance, so a typical point must land inside it.
            BINCV_CHECK(median <= static_cast<double>(defaults.epsilon));
        }
    }
}

namespace {

/// One narrow form over one translation, the window sums counted by the window-count
/// arm (which reuses them across iterations that keep the integer displacement) and by
/// the popcount arm (which recounts them): how many points differ in any bit or status.
template <size_t... LevelBits>
size_t narrowReuseMismatches(bincv::LKArithmetic arithmetic, const Warp& warp,
                             size_t& tracked) {
    BinMat<uint32_t> prevSrc(kW, kH), nextSrc(kW, kH);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, warp);
    LadderPipeline<uint32_t, LevelBits...> fe(kW, kH);
    seedLevelZero(fe, prevSrc, nextSrc);
    fe.build();
    std::vector<Point2f> pts;
    for (int y = 20; y < kH - 20; y += 6)
        for (int x = 20; x < kW - 20; x += 6)
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
    const size_t n = pts.size();
    std::vector<Point2f> outOn(n), outOff(n);
    std::vector<uint8_t> stOn(n), stOff(n);
    LKParams params;
    params.arithmetic = arithmetic;
    bool& sw = bincv::impl::lkWindowCountEnabled();
    const bool saved = sw;
    sw = true;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outOn.data(), stOn.data(), nullptr, n, params);
    sw = false;
    calcOpticalFlowPyrLK(fe.levels, pts.data(), outOff.data(), stOff.data(), nullptr, n, params);
    sw = saved;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        bad += std::memcmp(&outOn[i], &outOff[i], sizeof(Point2f)) != 0 || stOn[i] != stOff[i];
        tracked += stOn[i] != 0;
    }
    return bad;
}

}  // namespace

BINCV_TEST(Flow, NarrowFormsSamePointsWhetherSumsAreReusedOrRecounted) {
    for (const bincv::LKArithmetic a : {bincv::LKArithmetic::Float, bincv::LKArithmetic::Fixed}) {
        size_t bad = 0, tracked = 0;
        for (const Warp& w : {translation(0.3, -0.4), translation(2.6, 1.2)}) {
            bad += narrowReuseMismatches<1, 2, 2, 2>(a, w, tracked);
            bad += narrowReuseMismatches<2, 3, 3>(a, w, tracked);
        }
        std::printf(" %s, window count against popcount: %zu tracked, %zu differ\n",
                    a == bincv::LKArithmetic::Float ? "Float" : "Fixed", tracked, bad);
        BINCV_CHECK_EQ(bad, static_cast<size_t>(0));
        BINCV_CHECK(tracked > 400);
    }
}

BINCV_TEST(Flow, NarrowFormsRefuseAWindowPastTheirBound) {
    using bincv::LKArithmetic;
    // M = w h (2^N - 1)^2: Fixed needs M < 2^22 - 256, Float M < 2^31.
    BINCV_CHECK(bincv::impl::narrowFormFits(LKArithmetic::Fixed, 2, 31, 31));
    BINCV_CHECK(bincv::impl::narrowFormFits(LKArithmetic::Fixed, 6, 32, 32));
    BINCV_CHECK(!bincv::impl::narrowFormFits(LKArithmetic::Fixed, 6, 33, 33));
    BINCV_CHECK(!bincv::impl::narrowFormFits(LKArithmetic::Fixed, 7, 31, 31));
    BINCV_CHECK(bincv::impl::narrowFormFits(LKArithmetic::Float, 7, 31, 31));
    BINCV_CHECK(bincv::impl::narrowFormFits(LKArithmetic::Float, 7, 364, 364));
    BINCV_CHECK(!bincv::impl::narrowFormFits(LKArithmetic::Float, 7, 366, 366));
    BINCV_CHECK(bincv::impl::narrowFormFits(LKArithmetic::Float, 1, 2048, 1024));

    // On a 6-bit level a 33x33 window is past Fixed's bound and inside Float's: Fixed
    // loses every point, Float tracks.
    BinMat<uint32_t> prevSrc(kW, kH), nextSrc(kW, kH);
    renderWarped(prevSrc, Warp{});
    renderWarped(nextSrc, translation(0.3, -0.4));
    LadderPipeline<uint32_t, 6> fe(kW, kH);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            fe.prev.template level<0>().set(y, x, prevSrc.at(y, x) ? 63u : 0u);
            fe.next.template level<0>().set(y, x, nextSrc.at(y, x) ? 63u : 0u);
        }
    }
    fe.build();
    std::vector<Point2f> pts;
    for (int y = 24; y < kH - 24; y += 8)
        for (int x = 24; x < kW - 24; x += 8)
            pts.push_back(Point2f{static_cast<float>(x), static_cast<float>(y)});
    const size_t n = pts.size();
    std::vector<Point2f> out(n);
    std::vector<uint8_t> st(n);
    LKParams params;
    params.winWidth = 33;
    params.winHeight = 33;
    const auto trackedBy = [&](LKArithmetic a) {
        params.arithmetic = a;
        calcOpticalFlowPyrLK(fe.levels, pts.data(), out.data(), st.data(), nullptr, n, params);
        size_t t = 0;
        for (size_t i = 0; i < n; ++i) t += st[i] != 0;
        return t;
    };
    const size_t byDouble = trackedBy(LKArithmetic::Double);
    const size_t byFloat = trackedBy(LKArithmetic::Float);
    std::printf(" 6-bit level, 33x33 window: %zu points, Double tracks %zu, Float %zu\n", n,
                byDouble, byFloat);
    BINCV_CHECK(byDouble > 10);
    BINCV_CHECK(byFloat + byFloat / 10 >= byDouble);
    // At 32x32, inside Fixed's bound, Fixed tracks.
    params.winWidth = 32;
    params.winHeight = 32;
    BINCV_CHECK(trackedBy(LKArithmetic::Fixed) > n / 2);
    params.winWidth = 33;
    params.winHeight = 33;
#if BINCV_DEBUG_CHECKS
    // There the refusal is an assertion, which would end the run.
#else
    BINCV_CHECK_EQ(trackedBy(LKArithmetic::Fixed), static_cast<size_t>(0));
#endif
}
