#pragma once

/// @file lkDiagnostics.hpp
/// @brief The tracker's two compile-time diagnostics: where its time goes by stage
/// (`BINCV_LK_STAGE_TIMING`) and how many iterations each point takes
/// (`BINCV_LK_ITERATION_HISTOGRAM`). **INTERNAL.** Both off by default, and then every
/// hook here compiles to nothing.

#include <cstddef>
#if defined(BINCV_LK_STAGE_TIMING) && !defined(BINCV_LK_STAGE_CLOCK)
#include <chrono>
#endif

#include "../core/error.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

#ifdef BINCV_LK_STAGE_TIMING
/// @brief Where `track`'s time actually goes, by stage. **DIAGNOSTIC ONLY — off by
/// default and compiled out otherwise.**
///
/// An iteration-cap sweep on the reference device put roughly **45% of `track`
/// OUTSIDE the iteration loop** -- staging, the covariance, the clip -- and this
/// is what says which.
///
/// Nanoseconds, accumulated over every point and level. Four clock reads against a
/// ~2 300 ns point-level is a few percent, and it is compared only against itself.
struct StageTiming {
    unsigned long long setup = 0;        ///< propagation, bounds, `clipRegion`
    unsigned long long staging = 0;      ///< `stageWindow`
    unsigned long long covariance = 0;   ///< `levelCovariance` and the eigen test
    unsigned long long residual = 0;     ///< the iteration loop: taps and `residualSums`
    unsigned long long points = 0;
    unsigned long long tapRows = 0;      ///< window rows whose taps were EXTRACTED
    unsigned long long iterations = 0;   ///< `residualSums` calls
};
inline StageTiming& stageTiming() {
    static StageTiming t;
    return t;
}
/// @note `BINCV_LK_STAGE_CLOCK`, when defined, is an expression that reads the
/// caller's clock -- a cycle counter on a bare-metal target, which has no
/// `std::chrono` -- and the stages are then in its units.
inline unsigned long long stageNow() {
#ifdef BINCV_LK_STAGE_CLOCK
    return static_cast<unsigned long long>(BINCV_LK_STAGE_CLOCK);
#else
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#endif
}
#define BINCV_STAGE_MARK() unsigned long long bincvStageMark = impl::stageNow()
#define BINCV_STAGE_LAP(field)                                  \
    do {                                                        \
        const unsigned long long bincvNow = impl::stageNow();   \
        impl::stageTiming().field += bincvNow - bincvStageMark; \
        bincvStageMark = bincvNow;                              \
    } while (0)
#define BINCV_STAGE_POINT() ++impl::stageTiming().points
#else
#define BINCV_STAGE_MARK() ((void)0)
#define BINCV_STAGE_LAP(field) ((void)0)
#define BINCV_STAGE_POINT() ((void)0)
#endif

#ifdef BINCV_LK_ITERATION_HISTOGRAM
/// @brief The iteration counter. **DIAGNOSTIC ONLY — off by default, and it must
/// stay that way.**
///
/// The AVX2 keypoint batch runs eight lanes in lockstep, so a batch costs the
/// **maximum** iteration count over its eight points, not the mean. That
/// ratio decides whether the batch is worth writing at all, and it is knowable from a
/// histogram before any AVX2 exists — which is the entire reason this hook exists.
///
/// `counts` is caller-owned and `levelCount * pointCount` wide; entry `li * n + p` is
/// the number of iterations point `p` actually executed at level `li`, zero for a point
/// rejected before the loop. **Written from inside `parallelFor`**, so a caller that has
/// installed a parallel backend must not read it — indices are distinct, but the
/// benchmark that consumes this runs serial anyway.
struct IterationTrace {
    unsigned* counts = nullptr;
    size_t pointCount = 0;
};
inline IterationTrace& iterationTrace() {
    static IterationTrace t;
    return t;
}
#endif

/// @brief One iteration counted, where the diagnostic histogram is compiled.
/// **INTERNAL.**
inline void countIteration(size_t li, size_t p) {
#ifdef BINCV_LK_ITERATION_HISTOGRAM
    const IterationTrace& tr = iterationTrace();
    if (tr.counts != nullptr) ++tr.counts[li * tr.pointCount + p];
#else
    (void)li;
    (void)p;
#endif
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
