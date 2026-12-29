#pragma once

/// @file cornerSweep.hpp
/// @brief What reads response rows: the running maximum, the 3x3 non-maximum
/// suppression, the policies that say which pixels may be corners, and the streaming
/// sweep that runs them over a three-row ring. **INTERNAL.**

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../ops/cornerResponse.hpp"
#include "../ops/cornerTypes.hpp"
#include "../ops/derivative.hpp"   // signedDifference, rowBit
#include "cornerConfig.hpp"
#include "cornerGroups.hpp"
#include "cornerSliced.hpp"

// The non-maximum suppression prefilter's vector path IS ATTACHED TO THE STREAMING FORM
// ONLY. That is the recommended path at the reference pipeline's blockSize 3, the one
// with the smaller working set (12.56 B/pixel against the frame map's 16.54) and the one
// the reports publish. The frame-map form keeps the scalar scan: it is a different caller's
// path, and an arm nobody has measured there would be an arm nobody has priced.
//
// AVX2 ONLY, AND THAT IS A MEASUREMENT RATHER THAN AN OVERSIGHT. A NEON arm was
// written, compiled and run on the reference device, and it LOST: 43.936 ns per
// pixel against the scalar path's 43.395, at 0.13% and 0.30% spread, so the
// regression is several times the noise. AVX2 tests eight pixels per step where
// NEON tests four, and the prefilter issues nine unconditional maxima where the
// scalar path short-circuits on a cheap threshold compare that rejects ~97% of
// pixels. At four lanes that trade does not pay. The arm is gated to the ISA it
// was measured to help on, not to every ISA that could host it.

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

// ---------------------------------------------------------------------------
// THE RUNNING MAXIMUM
//
// Both selection forms reduce every pixel of the map to one maximum. It reads
// like the one loop a compiler is certain to vectorize and it is the one it
// cannot: `max` over floats is not reassociable, because NaN and -0.0 make the
// result depend on the order the lanes are combined in, so GCC and Clang both
// leave a float max-reduce scalar whatever the flags. Measured by instruction
// count on the 752x480 real frame, that scalar pass was 6.8% of a whole
// detection -- more than the AVX2 suppression prefilter costs.
//
// A response is never negative and never NaN (PRECISION, at the top of this
// file), so its IEEE bit pattern orders exactly as the float does and the
// maximum of the patterns IS the maximum of the values. An UNSIGNED integer
// max-reduce is reassociable, so the same loop over the same bytes vectorizes.
// ---------------------------------------------------------------------------

/// @brief The largest of `n` NON-NEGATIVE responses, by bit pattern. **INTERNAL.**
/// @note The precondition is the file's own PRECISION guarantee, not a hope: a
/// response is `0.5 * (s - sqrt(disc))` with `s*s >= disc` by Cauchy-Schwarz
/// on exact integers, so it is `+0.0f` or positive and never NaN. Feed this a
/// map from anywhere else and a negative value reads as very large.
/// @note Seeded at 0 rather than at `row[0]`, which is the same answer for a
/// non-negative row and one fewer special case.
inline float rowMaxNonNegative(const float* row, size_t n) {
    uint32_t m = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, row + i, sizeof(bits));
        m = bits > m ? bits : m;
    }
    float out;
    std::memcpy(&out, &m, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// THE NON-MAXIMUM SUPPRESSION PREFILTER
//
// Both selection forms ask the same question of every interior pixel: is
// `mid[x]` above the threshold, and is any of its nine neighbours STRICTLY
// greater? On the reference device (a Raspberry Pi 4) a detection on the
// 752x480 real frame splits as response sweep 48.6%, this scan plus its heap
// 33.4%, rank 5.7%, spacing 12.4% (`benchmark/detect_stage_profile`, taken at
// `6d74d57`, on `main` as `8729e05`, spreads 0-7%). The scan is the largest
// selection stage, it is scalar without this prefilter, and the same test on
// OpenCV's side is `cv::dilate`, which is vectorized on both architectures.
//
// Only about 2.7% of pixels survive, so the useful shape is a PREFILTER: test
// eight (or four) pixels at once, and run the scalar body only on the lanes that
// pass. No buffer is added -- the mask is consumed lane by lane where it is
// produced -- because peak working set is the axis this operation wins on.
//
// THE PREDICATE IS THE SCALAR ONE, NOT AN APPROXIMATION OF IT. `m` is the
// maximum over all nine, so `mid[x] >= m` holds exactly when no neighbour is
// strictly greater, which is what the scalar loop's `isMax` computes. Ties do
// not suppress, there as here.
// ---------------------------------------------------------------------------

/// @brief Both of this file's vector arms, the suppression prefilter and the running
/// maximum, on or off: the same gate compiles them and the same benchmark row times
/// them. **INTERNAL.**
BINCV_ARM_SWITCH(cornerSimdEnabled, true)

#if defined(BINCV_HAVE_AVX2)
/// @brief How many pixels one prefilter step covers. **INTERNAL.**
inline constexpr int kNmsLanes = 8;

/// @brief Which of the eight pixels at `x` are strict 3x3 maxima above `threshold`.
/// @return Bit `i` set means `x + i` passes; the caller does the rest scalar.
/// @note Reads `above/mid/below` at `x - 1 .. x + 8`, so the caller must keep one
/// pixel of margin on each side -- both call sites scan `[1, width - 1)`.
__attribute__((target("avx2"))) inline unsigned nmsLaneMask(const float* above, const float* mid,
                                                            const float* below, int x,
                                                            float threshold) {
    const float* a = above + x;
    const float* m = mid + x;
    const float* b = below + x;
    const __m256 c = _mm256_loadu_ps(m);
    __m256 mx = _mm256_max_ps(_mm256_loadu_ps(a - 1), _mm256_loadu_ps(a));
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(a + 1));
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(m - 1));
    mx = _mm256_max_ps(mx, c);
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(m + 1));
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(b - 1));
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(b));
    mx = _mm256_max_ps(mx, _mm256_loadu_ps(b + 1));
    const __m256 overT = _mm256_cmp_ps(c, _mm256_set1_ps(threshold), _CMP_GT_OQ);
    const __m256 isMax = _mm256_cmp_ps(c, mx, _CMP_GE_OQ);
    return static_cast<unsigned>(_mm256_movemask_ps(_mm256_and_ps(overT, isMax)));
}

/// @brief `rowMaxNonNegative` over eight lanes. **INTERNAL.**
/// @note `vpmaxud` is one instruction for eight lanes. The baseline ISA has no
/// unsigned 32-bit maximum at all -- `pmaxud` arrived with SSE4.1 -- so the
/// portable arm compiles to a bias-compare-blend sequence over four lanes,
/// which is why this is worth an arm where the reduction is otherwise
/// unremarkable. aarch64 needs none: `umax` is baseline NEON there and the
/// portable loop already vectorizes.
/// @note The tail is the portable arm on the same bytes, so the two agree by
/// construction rather than by test -- though the test checks anyway.
__attribute__((target("avx2"))) inline float rowMaxNonNegativeAvx2(const float* row, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
        acc = _mm256_max_epu32(acc, v);
    }
    alignas(32) uint32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    uint32_t m = 0;
    for (size_t k = 0; k < 8; ++k) m = lanes[k] > m ? lanes[k] : m;
    for (; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, row + i, sizeof(bits));
        m = bits > m ? bits : m;
    }
    float out;
    std::memcpy(&out, &m, sizeof(out));
    return out;
}
#endif

/// @brief The running maximum's dispatch. **INTERNAL.**
inline float rowMax(const float* row, size_t n) {
#if defined(BINCV_HAVE_AVX2)
    if (simdReady(cornerSimdEnabled())) return rowMaxNonNegativeAvx2(row, n);
#endif
    return rowMaxNonNegative(row, n);
}

/// @brief Admits every pixel -- the selection's behaviour when no mask is given.
/// **INTERNAL.**
struct AdmitAll {
    bool operator()(int, int) const { return true; }
};

/// @brief Admits the pixels whose mask bit is set. **INTERNAL.**
/// @note A mask is a binary image, so in binCV it is a `BinMatConstView` and costs
/// one bit per pixel -- 38400 B at 640x480 against the 307200 B `cv::Mat`
/// OpenCV takes for the same thing.
template <typename WordType>
struct AdmitMasked {
    BinMatConstView<WordType> mask;

    bool operator()(int x, int y) const {
        constexpr size_t kBits = bitsPerWord<WordType>();
        const size_t ux = static_cast<size_t>(x);
        const WordType bit = static_cast<WordType>(WordType{1} << (ux % kBits));
        return (mask.row(static_cast<size_t>(y))[ux / kBits] & bit) != 0;
    }
};

/// @brief Whether an admit policy can list a row's admitted pixels as runs. **INTERNAL.**
/// `admit.runs(y, fn)` calls `fn(x0, x1)` for each maximal run `[x0, x1)` it admits in
/// row `y`, so the running maximum reduces runs instead of testing every pixel.
template <typename Admit, typename = void>
struct AdmitHasRuns : std::false_type {};
template <typename Admit>
struct AdmitHasRuns<Admit, std::void_t<decltype(std::declval<const Admit&>().runs(
                               0, std::declval<void (*)(size_t, size_t)>()))>>
    : std::true_type {};

/// @brief A pixel mask as the sweep's admit policy, and whether it admits selectively.
/// **INTERNAL.** A policy of any other type is its own and always selective.
template <typename WordType>
inline AdmitMasked<WordType> admitPolicy(BinMatConstView<WordType> mask) {
    return AdmitMasked<WordType>{mask};
}
template <typename WordType, typename Policy>
inline const Policy& admitPolicy(const Policy& policy) {
    return policy;
}
template <typename WordType>
inline bool admitActive(BinMatConstView<WordType> mask) {
    return !mask.empty();
}
template <typename Policy>
inline bool admitActive(const Policy&) {
    return true;
}

/// @brief The streaming sweep every selection form shares: each response row into
/// the caller's ring, the running maximum, and the 3x3 non-maximum suppression.
/// **INTERNAL.** `rowAt(y, dst)` writes response row y, called for y = 0, 1, ... in
/// order; `onCandidate(x, y, response)` is called for every admitted pixel that
/// survives the suppression above the running threshold -- which only ever rises, so
/// a pixel below it is below the final one too. Returns the frame's maximum response,
/// or -1 when a mask admitted no pixel at all. `mask` is a pixel mask, or any policy
/// `admitPolicy` resolves: which pixels may be corners and count toward the maximum.
template <typename WordType, typename Mask, typename RowAt, typename OnCandidate>
inline float sweepCornerResponses(size_t frameWidth, size_t frameHeight,
                                  const GoodFeaturesParams& params, ResponseMap ring, Mask mask,
                                  RowAt&& rowAt, OnCandidate&& onCandidate) {
    // Hoisted out of both loops: `masked` is a constant for the whole call, so the
    // no-mask path pays a predictable branch and never touches the mask's memory.
    const bool masked = admitActive(mask);
    const auto masked_admit = admitPolicy<WordType>(mask);
    using Admit = std::remove_const_t<decltype(masked_admit)>;
    const auto admit = [&](int mx, int my) { return !masked || masked_admit(mx, my); };

    const int width = static_cast<int>(frameWidth);
    const int height = static_cast<int>(frameHeight);

    // Row 0 seeds the running maximum. UNDER A MASK THE SEED IS GATED TOO: a
    // strong unadmitted pixel in row 0 would otherwise inflate the running
    // maximum past the strongest ADMITTED response, the final threshold would
    // exceed the frame-map form's, and the two forms would part company --
    // exactly the equality this function promises.
    // `Corner.Mask_StreamingSeedRowObeysTheMask` pins the adversarial case.
    //
    // The unmasked path reduces the row through `rowMax`, and the masked path's
    // per-pixel gate is kept out of its way on purpose: with the gate inside the
    // reduction, this loop and its per-row twin below are 29% of a whole
    // detection on the reference device.
    //
    // The masked seed starts BELOW every response (-1: a response is never
    // negative, see PRECISION above). Until the first admitted pixel arrives the
    // running threshold is then negative, which only UNDER-prunes -- and the
    // top-K argument in the section comment already tolerates any running
    // threshold at or below the final one, so the answer is unchanged.
#if BINCV_CORNER_GROUP_SKIP
    // The response rows' group flags, one bitmap a ring row, where a row hands them
    // over: a `rowAt` that takes a third argument is given a `GroupBits` to fill.
    constexpr bool kRowAtGroups = std::is_invocable_v<RowAt&, int, float*, const GroupBits&>;
    uint32_t groupStore[kResponseRingRows][kGroupSkipWords];
    const bool useGroups =
        kRowAtGroups && cornerGroupSkipEnabled() && frameWidth <= kGroupSkipMaxWidth;
    const auto groupsOf = [&](int y) -> const uint32_t* {
        return groupStore[static_cast<size_t>(y) % kResponseRingRows];
    };
    const auto produce = [&](int y, float* dst) {
        if constexpr (kRowAtGroups) {
            if (useGroups) {
                rowAt(y, dst, GroupBits{groupStore[static_cast<size_t>(y) % kResponseRingRows]});
                return;
            }
        }
        rowAt(y, dst);
    };
    // The largest admitted response of a run, or of a whole row.
    const auto runMax = [&](const float* row, int y, size_t x0, size_t x1) {
        return useGroups ? impl::rowMaxMarked(row, x0, x1, groupsOf(y))
                         : impl::rowMax(row + x0, x1 - x0);
    };
#endif
    float* first = ring.row(0);
#if BINCV_CORNER_GROUP_SKIP
    produce(0, first);
#else
    rowAt(0, first);
#endif
    float runningMax;
    if (masked) {
        runningMax = -1.0f;
        if constexpr (AdmitHasRuns<Admit>::value) {
            masked_admit.runs(0, [&](size_t x0, size_t x1) {
#if BINCV_CORNER_GROUP_SKIP
                const float m = runMax(first, 0, x0, x1);
#else
                const float m = impl::rowMax(first + x0, x1 - x0);
#endif
                if (m > runningMax) runningMax = m;
            });
        } else {
            for (int x = 0; x < width; ++x) {
                if (!masked_admit(x, 0)) continue;
                if (first[static_cast<size_t>(x)] > runningMax)
                    runningMax = first[static_cast<size_t>(x)];
            }
        }
    } else {
#if BINCV_CORNER_GROUP_SKIP
        runningMax = runMax(first, 0, 0, static_cast<size_t>(width));
#else
        runningMax = impl::rowMax(first, static_cast<size_t>(width));
#endif
    }

    for (int y = 1; y < height; ++y) {
        float* cur = ring.row(static_cast<size_t>(y) % kResponseRingRows);
#if BINCV_CORNER_GROUP_SKIP
        produce(y, cur);
#else
        rowAt(y, cur);
#endif
        // The mask gates this the way it gates the frame-map form's maxVal: the
        // threshold is a fraction of the strongest ADMITTED response, because
        // that is the region cv::minMaxLoc is given. The unmasked twin is
        // `rowMax` -- see the seed loop on why the two are split.
        if (masked) {
            if constexpr (AdmitHasRuns<Admit>::value) {
                masked_admit.runs(static_cast<size_t>(y), [&](size_t x0, size_t x1) {
#if BINCV_CORNER_GROUP_SKIP
                    const float m = runMax(cur, y, x0, x1);
#else
                    const float m = impl::rowMax(cur + x0, x1 - x0);
#endif
                    if (m > runningMax) runningMax = m;
                });
            } else {
                for (int x = 0; x < width; ++x) {
                    if (!masked_admit(x, y)) continue;
                    if (cur[static_cast<size_t>(x)] > runningMax)
                        runningMax = cur[static_cast<size_t>(x)];
                }
            }
        } else {
#if BINCV_CORNER_GROUP_SKIP
            const float m = runMax(cur, y, 0, static_cast<size_t>(width));
#else
            const float m = impl::rowMax(cur, static_cast<size_t>(width));
#endif
            runningMax = m > runningMax ? m : runningMax;
        }

        if (y < 2) continue;  // row `y - 1` has no row above it yet

        // The RUNNING threshold. Monotone in `runningMax`, therefore never above
        // the final threshold, therefore only ever rejects pixels that the final
        // threshold rejects too. That is the whole reason a one-pass form gives
        // the two-pass answer.
        const float running =
            static_cast<float>(static_cast<double>(runningMax) * params.qualityLevel);

        const int cy = y - 1;
        const float* above = ring.row(static_cast<size_t>(cy - 1) % kResponseRingRows);
        const float* mid = ring.row(static_cast<size_t>(cy) % kResponseRingRows);
        const float* below = cur;

        // What a surviving maximum does. Written once and called from both the
        // vector-prefiltered sweep and the scalar remainder, so the two arms
        // cannot drift -- the prefilter decides WHICH pixels reach here and
        // nothing else.
        const auto consider = [&](int x, float val) {
            if (!admit(x, cy)) return;
            onCandidate(x, cy, val);
        };

        // The sweep. The vector arm tests `kNmsLanes` pixels per step and hands
        // the survivors to `consider`; the remainder -- the tail, and every pixel
        // when the arm is switched off -- runs the same predicate scalar.
        int x = 1;
        const int xEnd = width - 1;
#if defined(BINCV_HAVE_AVX2)
        if (impl::simdReady(impl::cornerSimdEnabled())) {
            for (; x + impl::kNmsLanes <= xEnd; x += impl::kNmsLanes) {
                unsigned lanes = impl::nmsLaneMask(above, mid, below, x, running);
                while (lanes != 0u) {
                    const int lane = __builtin_ctz(lanes);
                    lanes &= lanes - 1u;
                    consider(x + lane, mid[static_cast<size_t>(x + lane)]);
                }
            }
        }
#endif
        // The scalar arm compares BIT PATTERNS. A response is never negative and
        // never -0 (PRECISION above), and non-negative floats order exactly as their
        // bit patterns do as unsigned integers, so every comparison here is the one
        // the floats would make. On a core whose float compare has to move its flags
        // across to the integer side before it can branch -- Cortex-M's `vcmp`,
        // `vmrs` -- that is most of what this loop costs: the suppression measured
        // 2.5x faster on the M7. A running threshold below zero (the masked seed's)
        // admits every response.
        const bool everyPasses = !(running >= 0.0f);
        uint32_t runBits = 0;
        if (!everyPasses) std::memcpy(&runBits, &running, sizeof runBits);
        const auto bitsAt = [](const float* row, size_t c) {
            uint32_t u;
            std::memcpy(&u, row + c, sizeof u);
            return u;
        };
#if BINCV_CORNER_GROUP_SKIP
        const auto suppress = [&](size_t c) {
            const uint32_t v = bitsAt(mid, c);
            if (!(everyPasses || v > runBits)) return;  // permanently dead; see above
            if (bitsAt(above, c - 1) > v || bitsAt(mid, c - 1) > v || bitsAt(below, c - 1) > v ||
                bitsAt(above, c) > v || bitsAt(below, c) > v || bitsAt(above, c + 1) > v ||
                bitsAt(mid, c + 1) > v || bitsAt(below, c + 1) > v)
                return;
            consider(static_cast<int>(c), mid[c]);
        };
        // A pixel whose response is 0 is never a candidate while the running threshold
        // is not negative -- `v > runBits` fails for it -- so only the groups that may
        // hold a non-zero response are read.
        if (useGroups && !everyPasses) {
            impl::forMarkedGroups(groupsOf(cy), static_cast<size_t>(x),
                                  static_cast<size_t>(xEnd), [&](size_t x0, size_t x1) {
                                      for (size_t c = x0; c < x1; ++c) suppress(c);
                                  });
            continue;
        }
        for (; x < xEnd; ++x) suppress(static_cast<size_t>(x));
#else
        for (; x < xEnd; ++x) {
            const size_t c = static_cast<size_t>(x);
            const uint32_t v = bitsAt(mid, c);
            if (!(everyPasses || v > runBits)) continue;  // permanently dead; see above
            if (bitsAt(above, c - 1) > v || bitsAt(mid, c - 1) > v || bitsAt(below, c - 1) > v ||
                bitsAt(above, c) > v || bitsAt(below, c) > v || bitsAt(above, c + 1) > v ||
                bitsAt(mid, c + 1) > v || bitsAt(below, c + 1) > v)
                continue;
            consider(x, mid[c]);
        }
#endif
    }

    // A mask that admitted NOTHING leaves the seed untouched. The frame-map form
    // returns the empty result before it forms a threshold, so this form must
    // too -- a threshold formed from the -1 sentinel goes negative, and at
    // qualityLevel > 1 the `maxDiscarded > threshold` reconstruction below would
    // then report a truncation the frame-map form does not.
    return runningMax;
}

/// @brief `sweepCornerResponses` over stored derivative planes. **INTERNAL.**
template <typename WordType, typename Mask, typename OnCandidate>
inline float sweepCornerCandidates(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                                   BinMatConstView<WordType> signX,
                                   BinMatConstView<WordType> signY,
                                   const GoodFeaturesParams& params, ResponseMap ring, Mask mask,
                                   OnCandidate&& onCandidate) {
    const int blockSize = params.blockSize;
    return sweepCornerResponses<WordType>(
        magX.width, magX.height, params, ring, mask,
#if BINCV_CORNER_GROUP_SKIP
        [&](int y, float* dst, const auto&... groups) {
            if constexpr (sizeof...(groups) > 0) {
                // Only the bit-sliced row knows its groups; any other marks them all.
                if (blockSize == 3) {
                    cornerMinEigenValRowSliced<WordType>(magX, magY, signX, signY,
                                                         static_cast<size_t>(y), dst, groups...);
                    return;
                }
                cornerMinEigenValRow<WordType>(magX, magY, signX, signY, blockSize, y, dst);
                (groups.markAll(magX.width), ...);
                return;
            }
#else
        [&](int y, float* dst) {
#endif
            cornerMinEigenValRow<WordType>(magX, magY, signX, signY, blockSize, y, dst);
        },
        onCandidate);
}

/// @brief One row of `derivativeX` and `derivativeY` for the on-demand detector, from
/// the source rows it needs. **INTERNAL.** The same expressions as derivative.hpp's
/// routes -- the taps one bit each way, the border at the two edge columns and rows,
/// `signedDifference` between them, the tail masked -- kept apart from the routes
/// because sharing a row function with them changed how the whole-frame derivative
/// compiled on aarch64, 5.5% slower. `Corner.OnDemandGradient_IdenticalToStoredDerivatives`
/// holds it to the routes' output.
/// @param rowA, rowB The rows below and above, null where the border puts them outside.
template <size_t N, typename WordType>
inline void gradientRow(const WordType* const (&srcRow)[N], const WordType* const (&rowA)[N],
                        const WordType* const (&rowB)[N], size_t width, ptrdiff_t leftSrc,
                        ptrdiff_t rightSrc, bool borderValue, WordType* const (&magX)[N],
                        WordType* signX, WordType* const (&magY)[N], WordType* signY) {
    constexpr size_t kBits = bitsPerWord<WordType>();
    const size_t words = minRowWords<WordType>(width);
    const WordType tailMask = rowTailMask<WordType>(width);
    const WordType lastLiveBit = bitMask<WordType>(width - 1);
    const WordType topBit = static_cast<WordType>(static_cast<WordType>(1) << (kBits - 1));
    const WordType fill =
        borderValue ? static_cast<WordType>(~static_cast<WordType>(0)) : static_cast<WordType>(0);
    const bool haveA = rowA[0] != nullptr;
    const bool haveB = rowB[0] != nullptr;
    WordType prev[N];
    for (size_t p = 0; p < N; ++p) {
        const bool bit = leftSrc < 0 ? borderValue
                                     : rowBit<WordType>(srcRow[p], static_cast<size_t>(leftSrc));
        prev[p] = bit ? topBit : static_cast<WordType>(0);
    }
    for (size_t i = 0; i < words; ++i) {
        const bool last = i + 1 == words;
        WordType a[N], b[N], ya[N], yb[N];
        for (size_t p = 0; p < N; ++p) {
            const WordType cur = srcRow[p][i];
            const WordType nxt = last ? static_cast<WordType>(0) : srcRow[p][i + 1];
            a[p] = static_cast<WordType>(static_cast<WordType>(cur >> 1) |
                                         static_cast<WordType>(nxt << (kBits - 1)));
            b[p] = static_cast<WordType>(static_cast<WordType>(cur << 1) |
                                         static_cast<WordType>(prev[p] >> (kBits - 1)));
            prev[p] = cur;
            if (last) {
                const bool bit = rightSrc < 0
                                     ? borderValue
                                     : rowBit<WordType>(srcRow[p], static_cast<size_t>(rightSrc));
                a[p] = static_cast<WordType>(
                    static_cast<WordType>(a[p] & static_cast<WordType>(~lastLiveBit)) |
                    (bit ? lastLiveBit : static_cast<WordType>(0)));
            }
            ya[p] = haveA ? rowA[p][i] : fill;
            yb[p] = haveB ? rowB[p][i] : fill;
        }
        WordType mx[N], my[N];
        WordType sx = static_cast<WordType>(0), sy = static_cast<WordType>(0);
        signedDifference<N, WordType, false>(a, b, mx, sx);
        signedDifference<N, WordType, false>(ya, yb, my, sy);
        for (size_t p = 0; p < N; ++p) {
            magX[p][i] = last ? static_cast<WordType>(mx[p] & tailMask) : mx[p];
            magY[p][i] = last ? static_cast<WordType>(my[p] & tailMask) : my[p];
        }
        signX[i] = last ? static_cast<WordType>(sx & tailMask) : sx;
        signY[i] = last ? static_cast<WordType>(sy & tailMask) : sy;
    }
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
