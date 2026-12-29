#pragma once

/// @file ransac.hpp
/// @brief Random sample consensus with a bounded, caller-owned working set.
/// **API TIER 2** -- `cv::estimateAffine2D(..., RANSAC, ...)`'s role and call
/// shape, with an agreement bound rather than bit-exactness (see PRECISION).
///
/// ---------------------------------------------------------------------------
/// WHAT THIS IS FOR, AND WHAT IT IS NOT
///
/// A caller chooses their estimator. binCV does not have an opinion about whether
/// RANSAC, MSAC or MAGSAC is the right consensus rule for their data, and nothing
/// here argues for one. What this file offers is the same operation with binCV's
/// memory contract attached:
///
///   * **Nothing here allocates.** The sample indices, the inlier flags and the
///     candidate models all live in scratch the caller provides, sized by
///     `ransacScratchBytes()` before the call rather than discovered during it.
///   * **The working set is computable from the signature.** `cv::estimateAffine2D`
///     allocates internally, so what one call costs is not visible to its caller.
///     Here it is `ransacScratchBytes(correspondences)` and nothing else.
///   * **It needs no OpenCV.** `-DBINCV_USE_OPENCV=OFF` is a supported build, and a
///     caller on that path has features and flow to consume.
///
/// **THE SPEED IS NOT THE POINT AND IS NOT CLAIMED TO BE.** RANSAC's cost is
/// dominated by the minimal solver -- dense floating-point arithmetic on very small
/// matrices -- which is not work bit-packing has anything to say about. The one
/// structurally bit-parallel step, counting inliers, runs over a few hundred to a
/// few thousand flags: 25 to 250 bytes, resident in L1 either way. ops/opticalFlow's
/// window measurement already established what happens at that scale, and it is
/// nothing. `benchmark/ransac_benchmark.cpp` reports the honest figure beside the
/// footprint rather than leaving the reader to assume one.
///
/// ---------------------------------------------------------------------------
/// THE MODEL IS A POLICY, SO THE LOOP IS WRITTEN ONCE
///
/// Sampling, scoring, consensus and termination do not depend on what is being
/// estimated. A model supplies four things and the driver supplies the rest:
///
///   using Type = ...;                          // the model itself
///   static constexpr size_t kMinimalSetSize;   // correspondences per hypothesis
///   static constexpr size_t kMaxModels;        // hypotheses one minimal set yields
///   static size_t estimate(const Point2f* from, const Point2f* to,
///                          const size_t* idx, Type* out);   // -> count written
///   static float residual(const Type& m, Point2f from, Point2f to);
///   static bool refine(const Point2f* from, const Point2f* to,
///                      const uint32_t* inlierFlags, size_t count,
///                      Type* inout);   // least-squares refit over the consensus
///                                      // set; false when the model has no
///                                      // closed-form refit, leaving `inout` as is
///
/// `estimate` returns how many models it produced, because a minimal solver may
/// produce several (a 3-point pose solver yields up to four) or none (a degenerate
/// sample). The driver scores every one of them. `refine` is called once, on the
/// winner, when `RansacParams::refine` is set; `inlierFlags` is one bit per
/// correspondence in the scratch layout `ransacScratchWords` describes.
///
/// This is the shape the harder solvers slot into unchanged. `Affine2D` below is
/// the one this file ships; an essential-matrix or perspective-pose model is a new
/// policy and no change to the loop.
///
/// A policy may also carry STATE -- something the caller knows that the
/// correspondences do not say, such as a rotation measured by a gyroscope. Such a
/// policy's members are ordinary member functions, and the caller hands the driver
/// an instance (`ransac(model, ...)`). A stateless policy is called through
/// `ransac<Model>(...)`, which is the same driver over `Model{}`.
///
/// ---------------------------------------------------------------------------
/// PRECISION, AND WHY THERE IS NO TIER 1 HERE
///
/// **RANSAC is randomised, so bit-exactness against OpenCV is not available even in
/// principle** -- two implementations that sample differently see different
/// hypotheses and stop at different iterations. That is a property of the algorithm,
/// not a shortfall of this one, and it is why this is Tier 2 with a stated bound
/// rather than Tier 1 with a proof.
///
/// What IS pinned:
///
///   * **Determinism.** The same seed, correspondences and parameters give the same
///     model, bit for bit, on every run of the same build: the same compiler, flags and
///     math library. A caller who cannot reproduce a result cannot debug one, so the
///     sampler is a counter-based generator seeded from `RansacParams::seed` and
///     nothing reads a global. The sample indices are integers and the same
///     everywhere; the MODEL is not promised across builds, because the solvers'
///     floating point is compiled as the build compiles it. GCC fuses multiply-adds
///     wherever the target has an FMA -- aarch64 always, x86-64 at `-march=x86-64-v3`
///     and up -- and on 200 synthetic problems the same GCC gave different essential
///     matrices, and 32 more iterations in all, at `-march=x86-64-v3` than at the
///     baseline. Compiling the solvers unfused (core/fpContract.hpp) made the two
///     agree, and cost the x86-64-v3 build 1 to 18% -- 6 to 10% on most rows -- of
///     benchmark/ransac_benchmark.cpp and benchmark/essential_benchmark.cpp, so the
///     solvers are left to the build. A caller who needs one model on every target
///     compiles the translation unit that calls them `-ffp-contract=off`.
///   * **The consensus rule.** A correspondence is an inlier when its residual is
///     strictly below `threshold`, which is what OpenCV's `ransacReprojThreshold`
///     means, so the two agree about what a given model's support is even when they
///     disagree about which model they found.
///
/// tests/test_ransac.cpp holds both, and measures agreement with
/// `cv::estimateAffine2D` on the same correspondences.

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <new>  // std::nothrow -- the owning overloads at the bottom, and nothing else

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"

// Scoring decided on squares: a model that can say "inlier or not" without its
// residual's square root and divide supplies `isInlier`, and the driver asks it instead
// of comparing `residual`. Selected, and COMPILED, only on M- and R-profile Arm, where a
// double square root and divide are two of the slowest instructions the core has -- or
// software, on one without a double-precision unit -- so every other target compiles
// the scoring loop it always has. It changes inline bodies, so like
// BINCV_LK_WINDOW_COUNT it must be the same in every translation unit of a program.
#if defined(BINCV_ARM_M_OR_R_PROFILE)
#define BINCV_RANSAC_SQUARED_TEST_DEFAULT 1
#else
#define BINCV_RANSAC_SQUARED_TEST_DEFAULT 0
#endif
#if !defined(BINCV_RANSAC_SQUARED_TEST)
#define BINCV_RANSAC_SQUARED_TEST BINCV_RANSAC_SQUARED_TEST_DEFAULT
#endif
#if BINCV_RANSAC_SQUARED_TEST_DEFAULT && !BINCV_RANSAC_SQUARED_TEST
#error "BINCV_RANSAC_SQUARED_TEST=0 on a target whose default selects the squared test"
#endif
#if BINCV_RANSAC_SQUARED_TEST
#include <type_traits>
#include <utility>
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

#if BINCV_RANSAC_SQUARED_TEST
namespace impl {

/// @brief Whether the driver asks a model's `isInlier`. **INTERNAL.** Exists where the
/// test is compiled (BINCV_RANSAC_SQUARED_TEST); on by default on M- and R-profile Arm.
/// The tests and the board flip it to hold the two scorings to each other and to time
/// them.
BINCV_ARM_SWITCH(ransacSquaredTestEnabled, BINCV_RANSAC_SQUARED_TEST_DEFAULT != 0)

/// @brief Whether the driver scores a hypothesis through the model's single-precision
/// `Scorer`, where it has one. **INTERNAL.** On wherever the squared test is; the tests
/// and the board flip it, as they flip that one.
BINCV_ARM_SWITCH(ransacFloatScorerEnabled, BINCV_RANSAC_SQUARED_TEST_DEFAULT != 0)

/// @brief Whether `Model` supplies `isInlier(model, from, to, threshold)`. **INTERNAL.**
template <typename Model, typename = void>
struct RansacHasIsInlier : std::false_type {};
template <typename Model>
struct RansacHasIsInlier<
    Model, decltype(static_cast<void>(std::declval<const Model&>().isInlier(
               std::declval<const typename Model::Type&>(), Point2f(), Point2f(), 0.0f)))>
    : std::true_type {};

/// @brief Whether `Model` supplies `Scorer`: built once per hypothesis from the model
/// and the threshold, then asked `isInlier`'s question of each correspondence.
/// **INTERNAL.**
template <typename Model, typename = void>
struct RansacHasScorer : std::false_type {};
template <typename Model>
struct RansacHasScorer<Model, std::void_t<typename Model::Scorer>> : std::true_type {};

} // namespace impl
#endif

/// @brief The four parameters a RANSAC call takes. **API TIER 2** -- the same
/// meanings `cv::estimateAffine2D` gives them.
struct RansacParams {
    /// @brief Inlier cutoff, in the residual's own units. A correspondence is an
    /// inlier when its residual is STRICTLY below this, matching OpenCV's
    /// `ransacReprojThreshold`.
    double threshold = 3.0;
    /// @brief Probability that the returned model is free of outliers, used by the
    /// adaptive stopping rule. OpenCV spells this `confidence`.
    double confidence = 0.99;
    /// @brief Hard cap on hypotheses, whatever the stopping rule says. OpenCV
    /// spells this `maxIters`.
    int maxIterations = 2000;
    /// @brief Seeds the sampler. **The same seed gives the same answer**, which is
    /// the whole reason this is a parameter rather than a global.
    uint64_t seed = UINT64_C(0x9E3779B97F4A7C15);
    /// @brief Refit the winning model over its consensus set before returning.
    ///
    /// **On by default, because off is measurably wrong.** A minimal-set fit is
    /// exact only when its sample is exact; with noise on the inliers it carries
    /// that sample's error into the answer. Measured against a planted transform
    /// at 0.5 px of inlier noise, the un-refitted affine model lands 0.90 px from
    /// the truth where the refitted one lands 0.068 px -- a factor of 13, and the
    /// factor grows as the noise falls. `cv::estimateAffine2D` refits, so leaving
    /// this off also makes the two disagree for no stated reason.
    ///
    /// Switchable so a benchmark can time both arms and so a caller who only wants
    /// the consensus set can skip the work. Models with no closed-form refit ignore
    /// it; `EssentialModel` is one, and `cv::findEssentialMat` does not refit either.
    bool refine = true;

    /// @brief Sample from a GROWING PREFIX of the correspondences instead of the
    /// whole set: iteration `i` draws its minimal set from the first
    /// `minimalSet + i` correspondences (clamped to `count`). PROSAC's idea,
    /// in its simplest deterministic schedule.
    ///
    /// **The caller's obligation is the ORDER**: correspondences must arrive
    /// best-first by some quality the caller trusts -- a descriptor matcher's
    /// distances are exactly that. With a
    /// truthful order the first clean sample arrives iterations earlier and
    /// the adaptive stop does the rest; with a WRONG order this degrades
    /// toward uniform sampling as the prefix grows, it does not break. The
    /// stopping rule is unchanged (it argues from the support actually seen),
    /// determinism in `seed` is unchanged, and uniform sampling remains the
    /// default because a caller with unordered correspondences should not
    /// get a silent behavior change.
    bool orderedSampling = false;
};

/// @brief What a RANSAC call reports back. **API TIER 2.**
struct RansacResult {
    /// @brief Correspondences supporting the returned model.
    size_t inliers = 0;
    /// @brief Hypotheses actually scored, which the stopping rule usually cuts well
    /// below `maxIterations`. Reported because it is the honest cost of the call.
    int iterations = 0;
    /// @brief False when no model was found -- too few correspondences, or every
    /// minimal sample degenerate. The output model is then untouched.
    bool found = false;
    /// @brief The owning overload could not obtain its flags. Nothing else sets it:
    /// every scratch-taking entry point takes the caller's buffer and cannot
    /// fail this way.
    bool allocationFailed = false;
    /// @brief The returned model is a least-squares fit over its consensus set
    /// rather than the minimal-set fit. False when `RansacParams::refine` was off,
    /// when the model has no closed-form refit, or when the consensus set turned
    /// out to be degenerate for one. Reported because it changes what the model
    /// IS, and a caller comparing against another implementation needs to know.
    bool refined = false;
};

/// @brief Caller-owned scratch: one flag per correspondence, twice.
/// @note **API TIER 3 as a TYPE** -- OpenCV allocates this internally and has no
/// equivalent to name. Two arrays rather than one because the driver has to
/// compare a candidate's support against the best so far without having
/// scored the best again.
struct RansacScratch {
    /// @brief `2 * ransacScratchWords(count)` words: the best model's inlier flags
    /// followed by the candidate's.
    uint32_t* words = nullptr;
    size_t capacity = 0;  ///< correspondences it can cover

    bool empty() const { return words == nullptr || capacity == 0; }
};

/// @brief Words in one inlier set over `correspondences` points. **API TIER 3.**
/// @note Annotated for both targets: it is the flag layout's own rule -- which
/// word a correspondence's bit lives in -- and anything that writes those
/// flags has to agree with it. A device kernel re-deriving `(n + 31) / 32`
/// would be a second definition of the layout, which is the drift the shared
/// format exists to prevent.
BINCV_HOST_DEVICE inline constexpr size_t ransacScratchWords(size_t correspondences) {
    return (correspondences + 31) / 32;
}

/// @brief Bytes of scratch a call over `correspondences` points needs.
/// **API TIER 3.**
/// @note **AN INLIER FLAG IS ONE BIT, NOT ONE BYTE**, which is the whole premise of
/// this library applied to its own scratch. Two sets of flags at one bit each
/// is 256 B at 1 000 correspondences where a byte each would be 2 000 -- and
/// copying the winning set becomes a word copy rather than a byte loop.
/// @note This is the operation's whole caller-visible memory cost, and it is here
/// so a caller can size a buffer before the call rather than discover it
/// during one.
inline constexpr size_t ransacScratchBytes(size_t correspondences) {
    return 2 * ransacScratchWords(correspondences) * sizeof(uint32_t);
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

namespace impl {

/// @brief Counter-based generator: state advances, output is mixed from it.
/// **INTERNAL.**
/// @note Counter-based rather than stateful-stream so that a run is reproducible
/// from the seed alone, with no dependence on how many values were drawn
/// before it.
/// @note Annotated for both targets: the sequence is a pure integer function of
/// the counter, so anything reproducing that counter draws the SAME minimal
/// sets and the two sides can be compared per hypothesis rather than only in
/// distribution.
BINCV_HOST_DEVICE inline uint64_t ransacMix(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31);
}

/// @brief `k` distinct indices below `n`, written to `out`. **INTERNAL.**
/// @return false when `n` cannot supply `k` distinct indices.
/// @note Rejection against the indices already drawn. `k` is 3 to 8 for every
/// minimal solver worth having, so the quadratic scan is a handful of
/// comparisons and needs no set.
BINCV_HOST_DEVICE inline bool ransacSample(size_t n, size_t k, uint64_t counter,
                                           size_t* out) {
    if (n < k) return false;
    for (size_t i = 0; i < k; ++i) {
        // A fresh draw per attempt, so a collision does not bias the retry.
        for (size_t attempt = 0; attempt < 64; ++attempt) {
            const size_t pick =
                static_cast<size_t>(ransacMix(counter * UINT64_C(0x100000001B3) + attempt) % n);
            bool clash = false;
            for (size_t j = 0; j < i; ++j) {
                if (out[j] == pick) {
                    clash = true;
                    break;
                }
            }
            if (!clash) {
                out[i] = pick;
                break;
            }
            if (attempt == 63) return false;
        }
        ++counter;
    }
    return true;
}

/// @brief The adaptive stopping rule: iterations needed to see one clean sample
/// with probability `confidence`, given the support seen so far. **INTERNAL.**
/// @note This is what keeps a 2 000-iteration cap from costing 2 000 iterations.
/// With 80% inliers and a 3-point model it stops at about 7.
inline int ransacIterationsNeeded(size_t inliers, size_t total, size_t minimalSet,
                                  double confidence) {
    if (total == 0 || inliers == 0) return INT32_MAX;
    const double w = static_cast<double>(inliers) / static_cast<double>(total);
    double wk = 1.0;
    for (size_t i = 0; i < minimalSet; ++i) wk *= w;
    if (wk >= 1.0) return 1;
    const double denom = std::log(1.0 - wk);
    if (denom >= 0.0) return INT32_MAX;
    const double needed = std::log(1.0 - confidence) / denom;
    if (!(needed > 0.0)) return 1;
    if (needed >= 2147483647.0) return INT32_MAX;
    return static_cast<int>(needed) + 1;
}

} // namespace impl

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// @brief Fit `Model` to the correspondences by random sample consensus.
/// **API TIER 2** -- the role and call shape of OpenCV's RANSAC estimators, with
/// caller-owned scratch and no allocation.
/// @tparam Model The model policy; see "THE MODEL IS A POLICY" at the top of this file.
/// @param model The policy instance, carrying whatever state it has; `Model{}` for a
/// stateless one, which the overload below supplies.
/// @param from Source points. `count` entries.
/// @param to Destination points, paired with `from` by index. `count` entries.
/// @param count Correspondences. Fewer than `Model::kMinimalSetSize` returns `found = false`.
/// @param params Threshold, confidence, iteration cap and seed.
/// @param scratch Caller-owned, `capacity >= count`. See `ransacScratchBytes`.
/// @param bestModel Written only when the result reports `found`.
/// @param inlierMask Optional, `count` entries; receives 1 for each inlier of the
/// returned model and 0 elsewhere. Pass `nullptr` if not wanted --
/// unlike `cv::estimateAffine2D`, not asking for it costs nothing.
/// @return `{inliers, iterations, found}`.
///
/// @note **Deterministic.** Same seed, same inputs, same answer, from the same build
/// (compiler, flags, math library); see PRECISION at the top of this file for why a
/// target with an FMA can give a different model. Nothing here reads a global generator.
/// @note **No allocation and no throw**, as everywhere else in this library.
/// @note **The returned model is refit over its consensus set** when the policy
/// offers a refit and `RansacParams::refine` is on, which is the default;
/// `RansacResult::refined` says which you got. This matches what each OpenCV
/// counterpart does, and matching matters more than it sounds:
/// `cv::estimateAffine2D` refines with up to `refineIters` Levenberg-Marquardt
/// steps, and while binCV skipped that its model sat 13x further from a planted
/// transform at 0.5 px of inlier noise. `cv::findEssentialMat` does not refine,
/// and neither does `EssentialModel` -- there the minimal-set model is what both
/// return and the two measure the same.
/// @note The inlier mask is NOT recomputed after a refit, which is also what
/// OpenCV does. The reported count is the support the stopping rule actually
/// used, so re-scoring would let it drift away from the number that ended the
/// search.
template <typename Model>
inline RansacResult ransac(const Model& model, const Point2f* from, const Point2f* to,
                           size_t count, const RansacParams& params, RansacScratch scratch,
                           typename Model::Type* bestModel, uint8_t* inlierMask = nullptr) {
    BINCV_ASSERT(from != nullptr || count == 0, "ransac: a non-zero count needs source points");
    BINCV_ASSERT(to != nullptr || count == 0, "ransac: a non-zero count needs destination points");
    BINCV_ASSERT(bestModel != nullptr, "ransac: needs somewhere to put the model");
    BINCV_ASSERT(params.threshold > 0.0, "ransac: threshold must be positive");
    BINCV_ASSERT(params.confidence > 0.0 && params.confidence < 1.0,
                 "ransac: confidence must be in (0, 1)");
    BINCV_ASSERT(params.maxIterations > 0, "ransac: maxIterations must be positive");

    RansacResult out;
    // Too few points draw no sample, touch no scratch, and have their mask zeroed at the end
    // with everyone's: an exit here with a loop of its own makes GCC 14 stop inlining this
    // into the known-rotation estimator, 3% slower on a Cortex-M7.
    const bool enough = count >= Model::kMinimalSetSize;
    BINCV_ASSERT(!enough || !scratch.empty(), "ransac: a non-empty problem needs scratch");
    BINCV_ASSERT(!enough || scratch.capacity >= count,
                 "ransac: scratch capacity must cover every correspondence");

    const float threshold = static_cast<float>(params.threshold);
#if BINCV_RANSAC_SQUARED_TEST
    const bool squaredTest = impl::ransacSquaredTestEnabled();   // once a call, not a point
    const bool floatScorer = squaredTest && impl::ransacFloatScorerEnabled();
#endif
    const size_t words = enough ? ransacScratchWords(count) : 0;
    uint32_t* bestFlags = scratch.words;
    uint32_t* candFlags = scratch.words + words;
    for (size_t w = 0; w < words; ++w) bestFlags[w] = 0;

    size_t indices[Model::kMinimalSetSize];
    typename Model::Type models[Model::kMaxModels];

    size_t bestInliers = 0;
    int limit = enough ? params.maxIterations : 0;

    for (int iter = 0; iter < limit && iter < params.maxIterations; ++iter) {
        out.iterations = iter + 1;

        const uint64_t counter = params.seed + static_cast<uint64_t>(iter) * UINT64_C(0x9E3779B9);
        // Ordered sampling draws from a prefix that starts at the minimal set
        // and grows by one per iteration -- early hypotheses come from the
        // caller's best-ranked correspondences, late ones approach uniform.
        const size_t pool =
            params.orderedSampling
                ? (Model::kMinimalSetSize + static_cast<size_t>(iter) < count
                       ? Model::kMinimalSetSize + static_cast<size_t>(iter)
                       : count)
                : count;
        if (!impl::ransacSample(pool, Model::kMinimalSetSize, counter, indices)) continue;

        const size_t produced = model.estimate(from, to, indices, models);
        for (size_t m = 0; m < produced; ++m) {
            for (size_t w = 0; w < words; ++w) candFlags[w] = 0;
            size_t support = 0;
#if BINCV_RANSAC_SQUARED_TEST
            // The single-precision scorer is its own loop, built once per hypothesis; the
            // loop below is the squared test's and the residual's, as it was.
            bool scored = false;
            if constexpr (impl::RansacHasScorer<Model>::value) {
                if (floatScorer) {
                    const typename Model::Scorer score(models[m], threshold);
                    for (size_t i = 0; i < count; ++i) {
                        if (score(from[i], to[i])) {
                            candFlags[i >> 5] |= static_cast<uint32_t>(1u) << (i & 31u);
                            ++support;
                        }
                    }
                    scored = true;
                }
            }
            for (size_t i = 0; i < count && !scored; ++i) {
                bool inlier;
                if constexpr (impl::RansacHasIsInlier<Model>::value) {
                    inlier = squaredTest
                                 ? model.isInlier(models[m], from[i], to[i], threshold)
                                 : model.residual(models[m], from[i], to[i]) < threshold;
                } else {
                    inlier = model.residual(models[m], from[i], to[i]) < threshold;
                }
                if (inlier) {
                    candFlags[i >> 5] |= static_cast<uint32_t>(1u) << (i & 31u);
                    ++support;
                }
            }
#else
            for (size_t i = 0; i < count; ++i) {
                if (model.residual(models[m], from[i], to[i]) < threshold) {
                    candFlags[i >> 5] |= static_cast<uint32_t>(1u) << (i & 31u);
                    ++support;
                }
            }
#endif
            if (support <= bestInliers) continue;

            bestInliers = support;
            *bestModel = models[m];
            out.found = true;
            // A word copy, where a byte-per-flag scratch would be a byte loop.
            for (size_t w = 0; w < words; ++w) bestFlags[w] = candFlags[w];

            // Tighten the cap as the support estimate improves. This is where the
            // iteration count actually comes from; maxIterations is a backstop.
            const int needed = impl::ransacIterationsNeeded(support, count,
                                                            Model::kMinimalSetSize,
                                                            params.confidence);
            if (needed < limit) limit = needed;
        }
    }

    out.inliers = bestInliers;

    // Refit over the consensus set. The minimal-set model got us the right SUBSET;
    // it is not the best fit to that subset once the inliers carry noise.
    //
    // The mask is deliberately NOT recomputed afterwards, which is what
    // cv::estimateAffine2D does: it refines the model and keeps the mask RANSAC
    // produced. Re-scoring would let the reported inlier count drift away from the
    // count the stopping rule actually used.
    if (out.found && params.refine) {
        out.refined = model.refine(from, to, bestFlags, count, bestModel);
    }

    if (inlierMask != nullptr) {
        // Unpacked on the way out, because the MASK is the caller's and OpenCV's
        // shape for it is a byte per point.
        for (size_t i = 0; i < count; ++i) {
            const bool in = out.found && ((bestFlags[i >> 5] >> (i & 31u)) & 1u) != 0u;
            inlierMask[i] = in ? uint8_t{1} : uint8_t{0};
        }
    }
    return out;
}

/// @brief `ransac` over a stateless policy, `Model{}`. **API TIER 2.** See the
/// overload above for every parameter.
template <typename Model>
inline RansacResult ransac(const Point2f* from, const Point2f* to, size_t count,
                           const RansacParams& params, RansacScratch scratch,
                           typename Model::Type* bestModel, uint8_t* inlierMask = nullptr) {
    return ransac(Model{}, from, to, count, params, scratch, bestModel, inlierMask);
}

// ---------------------------------------------------------------------------
// The model this file ships
// ---------------------------------------------------------------------------

/// @brief A 2D affine transform, row-major: `[m[0] m[1] m[2]; m[3] m[4] m[5]]`.
/// **API TIER 2** -- what `cv::estimateAffine2D` returns, in the same layout as
/// its `CV_64F` 2x3 `cv::Mat` read row by row.
struct Affine2D {
    float m[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
};

/// @brief The 3-point affine model policy. **API TIER 2.**
/// @note Three correspondences determine a 2D affine exactly, and the solve is a
/// pair of 3x3 linear systems sharing one matrix -- no eigen decomposition,
/// no iteration, one determinant. That is why this is the model this file
/// ships first: it is the one whose numerics can be checked by inspection.
struct Affine2DModel {
    using Type = Affine2D;
    static constexpr size_t kMinimalSetSize = 3;
    static constexpr size_t kMaxModels = 1;

    /// @brief Solve the affine through the three sampled correspondences.
    /// @return 1, or 0 when the three source points are collinear.
    static size_t estimate(const Point2f* from, const Point2f* to, const size_t* idx,
                           Affine2D* out) {
        const Point2f a = from[idx[0]], b = from[idx[1]], c = from[idx[2]];
        const Point2f p = to[idx[0]], q = to[idx[1]], r = to[idx[2]];

        // Twice the signed area of the source triangle. Zero means collinear, and a
        // near-zero one means a model that fits three points and nothing else -- the
        // sample is rejected rather than producing a hypothesis the scorer must waste
        // a full pass on.
        const double d = static_cast<double>(b.x - a.x) * static_cast<double>(c.y - a.y) -
                         static_cast<double>(c.x - a.x) * static_cast<double>(b.y - a.y);
        if (!(std::fabs(d) > 1e-8)) return 0;

        const double inv = 1.0 / d;
        // Cramer's rule on the shared 3x3, once per output row.
        const double x1 = static_cast<double>(a.x), y1 = static_cast<double>(a.y);
        const double x2 = static_cast<double>(b.x), y2 = static_cast<double>(b.y);
        const double x3 = static_cast<double>(c.x), y3 = static_cast<double>(c.y);

        const double u1 = static_cast<double>(p.x), v1 = static_cast<double>(p.y);
        const double u2 = static_cast<double>(q.x), v2 = static_cast<double>(q.y);
        const double u3 = static_cast<double>(r.x), v3 = static_cast<double>(r.y);

        const double au = ((u2 - u1) * (y3 - y1) - (u3 - u1) * (y2 - y1)) * inv;
        const double bu = ((x2 - x1) * (u3 - u1) - (x3 - x1) * (u2 - u1)) * inv;
        const double cu = u1 - au * x1 - bu * y1;

        const double av = ((v2 - v1) * (y3 - y1) - (v3 - v1) * (y2 - y1)) * inv;
        const double bv = ((x2 - x1) * (v3 - v1) - (x3 - x1) * (v2 - v1)) * inv;
        const double cv = v1 - av * x1 - bv * y1;

        out->m[0] = static_cast<float>(au);
        out->m[1] = static_cast<float>(bu);
        out->m[2] = static_cast<float>(cu);
        out->m[3] = static_cast<float>(av);
        out->m[4] = static_cast<float>(bv);
        out->m[5] = static_cast<float>(cv);
        return 1;
    }

    /// @brief Least-squares refit over the consensus set, which is what makes this
    /// agree with `cv::estimateAffine2D` on noisy data rather than merely on clean
    /// data. **Closed form, not iterative:** the affine model is linear in its six
    /// parameters, so the least-squares optimum is a solve, and OpenCV's
    /// Levenberg-Marquardt refinement converges to that same point.
    ///
    /// Solved about the centroid. The rows decouple once centred, leaving one 2x2
    /// normal matrix shared by both, and centring is what keeps it conditioned:
    /// on raw 640x480 coordinates the uncentred matrix carries entries near 1e8
    /// beside entries near 1, and the small ones stop carrying information.
    /// @param flags Bit-packed inlier flags, one bit per correspondence.
    /// @return false when the consensus set is too small or its source points are
    /// collinear, in which case `model` is left as the minimal-set fit.
    static bool refine(const Point2f* from, const Point2f* to, const uint32_t* flags,
                       size_t count, Affine2D* model) {
        double mx = 0.0, my = 0.0, mu = 0.0, mv = 0.0;
        size_t used = 0;
        for (size_t i = 0; i < count; ++i) {
            if (((flags[i >> 5] >> (i & 31u)) & 1u) == 0u) continue;
            mx += static_cast<double>(from[i].x);
            my += static_cast<double>(from[i].y);
            mu += static_cast<double>(to[i].x);
            mv += static_cast<double>(to[i].y);
            ++used;
        }
        if (used < kMinimalSetSize) return false;
        const double n = static_cast<double>(used);
        mx /= n;
        my /= n;
        mu /= n;
        mv /= n;

        double sxx = 0.0, sxy = 0.0, syy = 0.0;
        double sxu = 0.0, syu = 0.0, sxv = 0.0, syv = 0.0;
        for (size_t i = 0; i < count; ++i) {
            if (((flags[i >> 5] >> (i & 31u)) & 1u) == 0u) continue;
            const double x = static_cast<double>(from[i].x) - mx;
            const double y = static_cast<double>(from[i].y) - my;
            const double u = static_cast<double>(to[i].x) - mu;
            const double v = static_cast<double>(to[i].y) - mv;
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
            sxu += x * u;
            syu += y * u;
            sxv += x * v;
            syv += y * v;
        }
        const double det = sxx * syy - sxy * sxy;
        // Scale-relative, because sxx and syy grow with the point count and the
        // square of the coordinate range; an absolute epsilon would mean something
        // different at every image size.
        const double scale = sxx + syy;
        if (!(std::fabs(det) > 1e-12 * scale * scale)) return false;

        const double inv = 1.0 / det;
        const double a0 = (sxu * syy - syu * sxy) * inv;
        const double a1 = (syu * sxx - sxu * sxy) * inv;
        const double a3 = (sxv * syy - syv * sxy) * inv;
        const double a4 = (syv * sxx - sxv * sxy) * inv;

        model->m[0] = static_cast<float>(a0);
        model->m[1] = static_cast<float>(a1);
        model->m[2] = static_cast<float>(mu - a0 * mx - a1 * my);
        model->m[3] = static_cast<float>(a3);
        model->m[4] = static_cast<float>(a4);
        model->m[5] = static_cast<float>(mv - a3 * mx - a4 * my);
        return true;
    }

    /// @brief Euclidean reprojection error, in pixels -- the units
    /// `cv::estimateAffine2D`'s `ransacReprojThreshold` is in.
    static float residual(const Affine2D& t, Point2f a, Point2f b) {
        const float px = t.m[0] * a.x + t.m[1] * a.y + t.m[2];
        const float py = t.m[3] * a.x + t.m[4] * a.y + t.m[5];
        const float dx = px - b.x;
        const float dy = py - b.y;
        return std::sqrt(dx * dx + dy * dy);
    }
};

/// @brief `cv::estimateAffine2D(..., RANSAC, ...)`'s role over caller-owned scratch.
/// **API TIER 2** -- see PRECISION at the top of this file for what agrees and
/// what cannot.
/// @param from Source points, `count` entries.
/// @param to Destination points, `count` entries.
/// @param count Correspondences.
/// @param params Threshold, confidence, iteration cap and seed.
/// @param scratch Caller-owned, `capacity >= count`; `ransacScratchBytes(count)`.
/// @param model Written only when the result reports `found`.
/// @param inlierMask Optional, `count` entries. `nullptr` costs nothing.
/// @note Never throws; allocates nothing.
inline RansacResult estimateAffine2D(const Point2f* from, const Point2f* to, size_t count,
                                     const RansacParams& params, RansacScratch scratch,
                                     Affine2D* model, uint8_t* inlierMask = nullptr) {
    return ransac<Affine2DModel>(from, to, count, params, scratch, model, inlierMask);
}

/// @brief `ransac` with no scratch parameter: it takes the flags itself.
/// **API TIER 2** -- the call shape OpenCV's estimators have.
/// @note **THIS IS THE ONLY PART OF THIS FILE THAT ALLOCATES**, and it exists so a
/// caller porting from OpenCV does not have to restructure to make one call.
/// It is a WRAPPER over the form above, not a second implementation.
/// @note **It does not reduce the memory the operation needs** -- the same two
/// flags per correspondence are live either way. What the scratch-taking form
/// buys is that the number is knowable before the call and the buffer can be
/// reused across frames; what this form buys is convenience.
/// @note A target with no heap never instantiates it: this is a template, so a
/// build that does not call it does not emit it.
/// @note Allocation failure is a RETURN VALUE (`allocationFailed`), not a throw --
/// the library builds with exceptions disabled.
template <typename Model>
inline RansacResult ransac(const Point2f* from, const Point2f* to, size_t count,
                           const RansacParams& params, typename Model::Type* bestModel,
                           uint8_t* inlierMask = nullptr) {
    RansacResult out;
    if (count == 0) return out;
    uint32_t* flags = new (std::nothrow) uint32_t[2 * ransacScratchWords(count)];
    if (flags == nullptr) {
        for (size_t i = 0; inlierMask != nullptr && i < count; ++i) inlierMask[i] = 0;
        out.allocationFailed = true;
        return out;
    }
    const RansacScratch scratch{flags, count};
    out = ransac<Model>(from, to, count, params, scratch, bestModel, inlierMask);
    delete[] flags;
    return out;
}

/// @brief `estimateAffine2D` with no scratch parameter. **API TIER 2.**
/// @note See the owning `ransac` above for what this does and does not buy.
inline RansacResult estimateAffine2D(const Point2f* from, const Point2f* to, size_t count,
                                     const RansacParams& params, Affine2D* model,
                                     uint8_t* inlierMask = nullptr) {
    return ransac<Affine2DModel>(from, to, count, params, model, inlierMask);
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
