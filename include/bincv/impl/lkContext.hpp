#pragma once

/// @file lkContext.hpp
/// @brief What tracking one point at one level needs besides the level: the call's
/// parameters in the tracker's own units, each point's entry level, and the bounds test
/// on a window's origin. **INTERNAL.**

#include <cstddef>
#include <cstdint>

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../ops/opticalFlowTypes.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// The most pyramid levels the tracker will consume. The reference pipeline's
/// maximum level of 3 is four levels; a 640x480 frame stalls at 1 pixel after 10.
/// Fixed so that `LKContext` can carry every level's extent WITHOUT a scratch
/// allocation.
constexpr size_t kMaxLevels = 16;

/// A level's extent, so `usableLevelCount` needs no <utility>.
struct LevelDims {
    size_t width = 0;
    size_t height = 0;
};

/// @brief Everything the per-level tracking body needs that does not vary with the
/// level. **INTERNAL.**
/// @note Not templated on WordType: nothing in it is a view or a word. The level
/// is the only WordType-dependent argument `trackOneLevel` takes, which is
/// what lets one body serve a ladder whose levels have DIFFERENT types.
struct LKContext {
    const Point2f* prevPts = nullptr;
    Point2f* nextPts = nullptr;
    uint8_t* status = nullptr;
    float* err = nullptr;
    size_t pointCount = 0;
    size_t usableLevels = 0;
    int winW = 0;
    int winH = 0;
    float halfWinX = 0.0f;
    float halfWinY = 0.0f;
    int maxIterations = 0;
    double eps2 = 0.0;
    double minEigThreshold = 0.0;
    LKEntryLevel entryLevel = LKEntryLevel::Coarsest;
    bool useInitialFlow = false;
    double maxResidual = 0.0;   ///< 0 disables; the residual reject
    LKArithmetic arithmetic = LKArithmetic::Double;
    float eps2F = 0.0f;              ///< `eps2` for the Float form
    long long eps2Q32 = 0;           ///< `eps2` in pixels^2 * 2^32, for the Fixed form

    /// Every usable level's extent, so that a point's entry level can be RECOMPUTED
    /// rather than cached. A per-point array would be scratch, and this operation
    /// has none -- not one byte (no heap allocation inside kernels).
    /// The recomputation is at most `kMaxLevels` comparisons per point per level,
    /// against a 31x31 window's worth of popcounts.
    LevelDims dims[kMaxLevels];
};

/// @brief Is point `p`'s window entirely inside level `li`?
/// @note **This is `unclippedAtEveryLevel`'s predicate in tests/test_opticalflow.cpp,
/// deliberately spelled the same way.** The test measures a policy against a
/// point set defined by clipping; if the kernel's notion of "fits" and the
/// harness's disagreed, the experiment would be comparing two definitions
/// rather than two policies.
inline bool windowFitsAtLevel(const LKContext& c, const Point2f& point, size_t li) {
    const double scale = 1.0 / static_cast<double>(size_t{1} << li);
    const double x = static_cast<double>(point.x) * scale;
    const double y = static_cast<double>(point.y) * scale;
    return x - static_cast<double>(c.halfWinX) >= 0.0 &&
           y - static_cast<double>(c.halfWinY) >= 0.0 &&
           x + static_cast<double>(c.halfWinX) < static_cast<double>(c.dims[li].width) &&
           y + static_cast<double>(c.halfWinY) < static_cast<double>(c.dims[li].height);
}

/// @brief The coarsest usable level whose window contains point `p`, or 0.
/// @note Fitting is MONOTONE in the level index -- the window's half-extent is
/// fixed in pixels while the level halves, so `x >= halfWin * 2^l` tightens
/// as `l` grows -- which is what makes "the coarsest level that fits" also
/// "every level below it fits", and therefore makes a single scan correct.
/// @note Returns 0 when nothing fits: level 0 is always tracked, whatever it clips,
/// because it is the frame. So this policy loses NO keypoints.
inline size_t entryLevelFor(const LKContext& c, size_t p) {
    if (c.entryLevel == LKEntryLevel::Coarsest) return c.usableLevels - 1;
    for (size_t li = c.usableLevels; li-- > 0;) {
        if (windowFitsAtLevel(c, c.prevPts[p], li)) return li;
    }
    return 0;
}

/// @brief A level's planes all share its dimensions. **INTERNAL.**
template <typename WordType>
inline void checkLevelPlanes(const LKLevel<WordType>& lv) {
    BINCV_ASSERT(lv.prev.width == lv.next.width && lv.prev.height == lv.next.height &&
                     lv.prev.width == lv.dxMag.width && lv.prev.height == lv.dxMag.height &&
                     lv.prev.width == lv.dxSign.width && lv.prev.height == lv.dxSign.height &&
                     lv.prev.width == lv.dyMag.width && lv.prev.height == lv.dyMag.height &&
                     lv.prev.width == lv.dySign.width && lv.prev.height == lv.dySign.height,
                 "opticalFlow: a level's six planes must share its dimensions");
    (void)lv;
}

/// @brief The same check over an N-bit level's `4N + 2` planes. **INTERNAL.**
template <size_t N, typename WordType>
inline void checkLevelPlanes(const LKLevelN<N, WordType>& lv) {
    const size_t w = lv.prev[0].width;
    const size_t h = lv.prev[0].height;
    for (size_t k = 0; k < N; ++k) {
        BINCV_ASSERT(lv.prev[k].width == w && lv.prev[k].height == h &&
                         lv.next[k].width == w && lv.next[k].height == h &&
                         lv.dxMag[k].width == w && lv.dxMag[k].height == h &&
                         lv.dyMag[k].width == w && lv.dyMag[k].height == h,
                     "opticalFlow: a level's planes must share its dimensions");
    }
    BINCV_ASSERT(lv.dxSign.width == w && lv.dxSign.height == h && lv.dySign.width == w &&
                     lv.dySign.height == h,
                 "opticalFlow: a level's sign planes must share its dimensions");
    (void)w;
    (void)h;
}

/// @brief Loss rule 3's test, and rule 1's: a window origin outside the range the
/// reference allows, which admits a window almost entirely outside the level.
/// Only the narrow forms call it. The `Double` form spells the same test out, in
/// `trackOnePoint` and in the batch: a call there, inlined or not, changes how GCC inlines
/// the rest of `trackOnePoint`, and on the Cortex-M7 the `Double` form's tracking
/// measured 0.9% to 5.4% slower with it, in each of the four tracking images timed.
/// **INTERNAL.**
inline bool originOutOfRange(long long x, long long y, const LKContext& c,
                             long long levelWidth, long long levelHeight) {
    return x < -static_cast<long long>(c.winW) || x >= levelWidth ||
           y < -static_cast<long long>(c.winH) || y >= levelHeight;
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
