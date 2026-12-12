#pragma once

/// @file corner.hpp
/// @brief The minimum-eigenvalue corner response and the good-features selection
/// it feeds. **API TIER 2** -- see the tier note below.
///
/// This is the operation the whole covariance machinery was built for.
/// ops/covariance.hpp gives the 2x2 Lucas-Kanade matrix
/// `[sumXX, sumXY; sumXY, sumYY]` over ONE window;
/// this file evaluates its smaller eigenvalue at EVERY pixel of a frame and then
/// performs the selection `cv::goodFeaturesToTrack` performs -- a quality
/// threshold, a 3x3 non-maximum suppression, and a minimum-distance spacing
/// filter.
///
/// ---------------------------------------------------------------------------
/// THE TIER, STATED FIRST BECAUSE IT IS THE THING A CALLER MUST NOT GET WRONG
///
/// **API TIER 2**: the same call shape and the same ROLE as
/// `cv::goodFeaturesToTrack` / `cv::cornerMinEigenVal`, with deliberately
/// different numerics. It is **NOT** bit-exact against OpenCV and no test here
/// claims it is. Two independent reasons, and either one alone would be enough:
///
/// * **The derivatives are binarized, not Sobel.** binCV's `Ix` and `Iy` are
/// `[-1, 0, 1]` taps over a ONE-BIT image, so every gradient is in
/// {-1, 0, +1}. `cv::cornerMinEigenVal` runs a 3x3 Sobel over a byte image.
/// Those are different numbers before any window is summed. That is the
/// reference pipeline's own choice (the visual-inertial odometry system, not in
/// this repository, that binCV was built to serve stage by stage; see
/// docs/ARCHITECTURE.md): its corner stage differentiates the binarized frame,
/// and this file reproduces THAT, not OpenCV's default path.
/// * **`cv::cornerMinEigenVal` works in float and cannot be compared exactly.**
/// Its `eig` map is `CV_32F` produced by a float box filter over float
/// products of float Sobel outputs. binCV's three sums are EXACT INTEGERS from
/// population counts, so the only rounding on this side is the square root.
/// An exact integer comparison against `cv::cornerMinEigenVal` is therefore
/// not available even in principle, and the validation here is against a
/// per-pixel reference of this file's own (tests/test_corner.cpp) plus the
/// reference pipeline's documented behavior.
///
/// Nothing in this file is Tier 1 and nothing in it promises OpenCV bit-exactness.
///
/// ---------------------------------------------------------------------------
/// THE OPERATION, READ OUT OF THE REFERENCE RATHER THAN INFERRED
///
/// The reference pipeline's detector runs OpenCV's good-features selection with
/// these values: 200 corners, quality level 0.01, minimum distance
/// 33.33333333333, block size 3, and the MINIMUM EIGENVALUE rather than Harris.
/// GoodFeaturesParams' defaults are those four values and say so.
///
/// `cornerEigenValsVecs` forms, per pixel, `dx*dx`, `dx*dy`, `dy*dy`; box-filters
/// the three planes with `normalize = false` (so a SUM over the block, not a mean);
/// and calls `calcMinEigenVal`:
///
/// float a = cov[j*3]*0.5f; // sumXX / 2
/// float b = cov[j*3+1]; // sumXY
/// float c = cov[j*3+2]*0.5f; // sumYY / 2
/// dst[j] = (a + c) - std::sqrt((a - c)*(a - c) + b*b);
///
/// which is `(sumXX + sumYY)/2 - sqrt(((sumXX - sumYY)/2)^2 + sumXY^2)`, the
/// smaller eigenvalue of `[[xx, xy], [xy, yy]]`. Those three sums are exactly
/// ops/covariance.hpp's `GradientCovariance` over a `blockSize x blockSize` window, so this file
/// computes no products and no box filter: it asks ops/covariance.hpp's popcounts
/// for the same three integers.
///
/// **The reference's scale factor is dropped, deliberately and without effect.**
/// `cornerEigenValsVecs` scales both derivatives by `1/(block_size * 255)` for a
/// `CV_8U` source, so its `eig` is this file's response times a single positive
/// constant `s^2`. The min-eigenvalue is homogeneous of degree one in the matrix,
/// so every response scales by the same `s^2` -- which changes no ordering, no
/// 3x3 maximum, and no `qualityLevel * maxVal` decision, because that threshold is
/// RELATIVE to the map's own maximum. The scale exists in the reference to keep a
/// byte image's products inside float range; binCV's pixels are already {0, 1}.
/// What a caller must not do is compare a response from this file against an
/// absolute threshold taken from the reference.
///
/// ---------------------------------------------------------------------------
/// THE SLIDING FORM IS WHY THE INCREMENTAL REDUCTIONS EXIST, AND IT IS USED HERE
///
/// A response map sweeps a window over EVERY pixel. That is the "DENSE" access
/// pattern verbatim -- the one ops/reduce.hpp's table and ops/covariance.hpp's
/// docstring both point at this operation for -- so `impl::cornerResponseColumn`
/// sweeps a COLUMN at a time with two `SlidingWindowCount`s alive:
///
/// SlidingWindowCount<WordType> xx(magX, firstWindow); // ΣIx², slid
/// SlidingWindowCount<WordType> yy(magY, firstWindow); // ΣIy², slid
/// for (y...) {
/// const SplitCount xy = countAndSplit(magX, magY, signX, signY, window);
/// response = minEigenValue(xx.count, yy.count, xy.crossTerm);
/// xx.slideDown; yy.slideDown;
/// }
///
/// **TWO OF THE THREE NUMBERS SLIDE AND THE THIRD DOES NOT, and that is not an
/// oversight here -- it is the property ops/covariance.hpp's docstring says this
/// operation has to know.**
/// `SlidingWindowCount` slides ONE plane's popcount, so `sumXX` and `sumYY` each
/// get one accumulator and cost two row counts per position whatever `blockSize`
/// is. `sumXY` needs `magX & magY` split by `signX ^ signY`, nothing in
/// ops/reduce.hpp slides a split, and making it slide would cost TWO frame-sized
/// planes per pyramid level -- more than the one selector plane
/// ops/covariance.hpp already declined on memory grounds. So the cross term is recomputed per position
/// through the four-argument `countAndSplit`, which is the widest form that needs
/// no scratch.
///
/// **The sweep is column-major because the accumulator only slides DOWNWARD.**
/// A row-major sweep would need one accumulator per column -- a `width`-long
/// scratch array the caller would have to own, which is a second shape and a
/// second decision -- and exactly that was declined for the box accumulator. Two live
/// accumulators and zero scratch is what this costs instead. That traversal order
/// is not free, and the measurement below prices it.
///
/// ---------------------------------------------------------------------------
/// AND IT IS NOT A WIN AT THE REFERENCE PIPELINE'S OWN BLOCK SIZE. READ THIS
/// BEFORE QUOTING 15.9x AT THIS OPERATION.
///
/// The 15.9x is a single-plane `countNonZero` dense sweep. It applies to the
/// two numbers that slide and to nothing else, and when the shape is embedded in
/// THIS caller the advantage does not merely shrink -- below `blockSize` 15 it
/// reverses. Measured on the reference device (a Raspberry Pi 4, aarch64) at
/// 640x480 with `benchmark/corner_benchmark.cpp`, within-run spreads 0.04-3.4%:
///
/// blockSize sliding recompute net incremental traversal
/// ns/pixel ns/pixel ratio alone alone
/// 3 101.25 84.83 0.84x 0.94x 1.12x
/// 7 142.84 138.55 0.97x 1.04x 1.07x
/// 15 252.89 278.78 1.10x 1.14x 1.03x
/// 31 581.44 704.39 1.21x 1.22x 1.01x
///
/// The last two columns separate the two things this shape changes at once, using
/// a third variant that recomputes COLUMN-MAJOR: the incremental state alone is
/// worth 0.93x at `blockSize` 3 (a LOSS), 1.04x at 7 and 1.24x at 31, while the
/// column-major traversal the accumulator forces costs 12% at 3, 7% at 7 and 1% at
/// 31. **The two effects cross over at DIFFERENT sizes** -- the incremental one
/// between 3 and 7, the net between 7 and 15 -- because the traversal penalty is
/// still 7% where the incremental win is only 4%. Their sum is **1.20x SLOWER than
/// the obvious row-major recomputation at `blockSize = 3`, which is exactly what
/// the reference pipeline runs.**
///
/// The spreads above are WITHIN-run. Run-to-run scatter over four device runs of
/// the same binary is 0.18-0.34% on the net ratio at `blockSize` 3, 7 and 15, and
/// 3.3% at 31. **The ranking holds in every run at every block size** -- the net
/// ratio never reaches 1.00 at 3 or 7 and never falls to 1.00 at 15 or 31 -- so
/// the crossover is a measured boundary and not an artefact of one run.
///
/// ops/reduce.hpp's "WHICH SHAPE TO REACH FOR" table and ops/covariance.hpp's
/// docstring both send a dense sweep to the incremental form; the qualification
/// this table adds is the window size. What ships: at `blockSize` 3 the
/// bit-sliced row form below is faster than either arm above, and
/// `cornerMinEigenVal` takes the sliding form at every other size. It does not
/// select between sliding and recomputing on `blockSize`, because this table
/// alone cannot place that threshold -- one device and one frame size is not
/// enough, and an x86-64 run has the opposite sign at `blockSize` 3 (1.19x in
/// the sliding form's favor) with spreads past 50%.
///
/// ---------------------------------------------------------------------------
/// AND AGAINST OPENCV, WHICH IS THE TIER 2 DENOMINATOR AND IS NOT THE TABLE ABOVE
///
/// The table above is binCV against binCV. The published comparison is against
/// OpenCV doing the SAME semantic operation on the SAME binary content stored as
/// `CV_8U`, with peak working set beside speed
/// (`benchmark/corner_opencv_benchmark.cpp`; docs/reports/features.md carries the
/// figures). Two denominators are timed: the reference pipeline written out in
/// stock OpenCV -- two `filter2D` taps, three product planes, a `boxFilter` SUM,
/// the min eigenvalue, then gftt.cpp's selection -- which is the correctness
/// reference, and STOCK `cv::goodFeaturesToTrack`, which is the arm a caller
/// would otherwise run and therefore the one the ratio leads with. Reference
/// device (a Raspberry Pi 4, aarch64), 640x480, ten launches, taken at `6d74d57`
/// (on `main` as `8729e05`):
///
/// variant ns/pixel vs stock B/pixel
/// binCV, streaming ring (shipped) 24.10 2.42x 12.56 (5.14 sized)
/// binCV, frame map 25.36 2.30x 16.54
/// OpenCV Sobel (stock cv::goodFeaturesToTrack) 58.34 1.00x 29.00
/// OpenCV binarized (the correctness reference) 75.53 0.772x 36.94 (29.35 sized)
///
/// **binCV is 2.31x smaller than stock and 2.42x faster; against the binarized
/// pipeline it is 3.13x faster and 5.71x smaller once both candidate buffers are
/// sized to the measured survivor count** ("sized" in the table). The OpenCV side
/// spends SEVEN frame-sized `float` planes where this file spends THREE ROWS --
/// which is the trade, stated with both numbers because neither settles it alone.
///
/// **And the two agree exactly on which corners those are.** Over four synthetic
/// frames, 723 corners of 723 at identical positions, worst displacement 0.00 px;
/// on the repository's real frame the response map is BIT-IDENTICAL over 360960
/// pixels and all 163 corners match
/// (`tests/test_opencv_interop.cpp`, `OpenCVInterop.RealFrameCorners`). That is
/// stronger than tier 2 owes and it is measured, not promised: the tier 2 caveat
/// is about `cv::cornerMinEigenVal`'s SOBEL path, which computes different numbers.
///
/// ---------------------------------------------------------------------------
/// PRECISION: EXACT INTEGERS IN, ONE SQUARE ROOT, `float` OUT
///
/// `sumXX`, `sumYY` and `sumXY` are exact integers bounded by `blockSize^2`. The
/// response is evaluated as
///
/// (S - sqrt(D)) / 2 with S = xx + yy, D = (xx - yy)^2 + 4*xy^2
///
/// rather than as the halved form above, so that **both operands of the square
/// root are integers and no rounding happens before it**. `S` and `D` are exact in
/// `double` for any window this library can express (`D <= 5*blockSize^4`, and
/// `double` is exact to 2^53). `std::sqrt` is required by IEEE-754 to be CORRECTLY
/// ROUNDED, so the `double` result carries one rounding from the root and at most
/// one from the subtraction -- and it is bit-identical on every IEEE-754 platform
/// and for every `WordType`, which tests/test_corner.cpp checks rather than
/// assumes. `double` and not `float` for the arithmetic: `float` would round `D`
/// itself once `blockSize` passes 16, which is a rounding BEFORE the root and
/// therefore not bounded by it.
///
/// **Two consequences worth stating, because the selection below compares
/// responses with `==`:**
///
/// * **The response is exactly 0.0 if and only if the window's matrix is
/// singular** (`det = xx*yy - xy^2 == 0`, which includes every empty and every
/// rank-one window -- a straight edge, or no gradient at all). `S^2 - D =
/// 4*det`, so `det == 0` makes `D` the perfect square `S^2`, the root exact,
/// and the difference exactly zero. No clamping, no epsilon.
/// * **Otherwise the response is at least `1/(2*blockSize^2)`**: with `det >= 1`,
/// `S - sqrt(D) = 4*det/(S + sqrt(D)) >= 2/S >= 1/blockSize^2`. So a positive
/// response can never round to zero, in `double` or in `float`, and the
/// `val > threshold` test needs no tolerance.
///
/// **The map is stored as `float`, which is the reference's own `eig` type and
/// half the footprint of `double` (2 B/pixel saved -- 614 kB at 640x480, which is
/// FOUR TIMES the whole four-plane derivative working set the operation reads).
/// Its margin is wide at the reference's `blockSize = 3` and it NARROWS AS
/// `blockSize` GROWS, which is measured, not waved at.** Two distinct responses
/// differ by at least about `1/(2*sqrt(5)*blockSize^2)` while a `float` ulp at the
/// top of the range is about `2*blockSize^2 * 2^-23`; the headroom is ~1.3e4 at
/// `blockSize = 3` and falls to ~2 by `blockSize = 31`, so at large block sizes
/// `float` storage CAN merge two responses that differ in `double` and manufacture
/// a 3x3 tie. tests/test_corner.cpp counts exactly that -- positions where the
/// `float` map merges neighbours the `double` oracle separates, and NMS survivors
/// that differ between the two maps -- at `blockSize` 3, 7, 15 and 31, and prints
/// the counts. A caller running a large block and needing `double`'s separation
/// should take the response map from `cornerMinEigenVal` and select on its own.
///
/// ---------------------------------------------------------------------------
/// THE SELECTION, AND WHY ITS ORDER IS THE WHOLE SPECIFICATION
///
/// `goodFeaturesToTrack` performs FOUR steps and their order decides which corners
/// survive. The reference's order, read out of gftt.cpp:
///
/// 1. `maxVal = minMaxLoc(eig)` over the WHOLE map, border included.
/// 2. `threshold(eig, eig, maxVal*qualityLevel, 0, THRESH_TOZERO)` -- strictly
/// greater than the threshold survives.
/// 3. `dilate(eig, tmp, Mat)` and keep `x` where `val != 0 && val == tmp[x]`,
/// scanning `y` in `[1, height-1)` and `x` in `[1, width-1)`. That is a 3x3
/// NON-MAXIMUM SUPPRESSION, and it EXCLUDES the outermost row and column from
/// ever being a corner.
/// 4. `std::sort` descending by response, then the greedy MINIMUM-DISTANCE
/// spacing filter, accepting until `maxCorners`.
///
/// **NMS comes BEFORE the sort and the spacing filter, and swapping those two
/// stages changes the answer.** NMS's kills are not a subset of the spacing
/// filter's: the spacing filter only removes a point that is close to an ACCEPTED
/// one, while NMS removes a point that is beside a HIGHER one whether or not that
/// higher one is ever accepted. The case that pins it, and which
/// `Corner.SelectionOrder_PinsNmsBeforeDistance` builds as a response map directly:
///
/// A = (10, 10) response 100 B = (13, 10) response 99
/// C = (14, 10) response 98 minDistance = 3.5
///
/// * **NMS first (this file, and the reference).** C is beside B, which is
/// higher, so NMS deletes C. Candidates are `{A, B}`; A is accepted; B is 3
/// from A and `9 < 12.25` rejects it. Result: **{A}**.
/// * **Spacing first.** All three are ranked: A accepted; B rejected (9 < 12.25);
/// C is 4 from A and `16 >= 12.25`, so C is ACCEPTED. Result: **{A, C}** -- a
/// corner one pixel from a stronger response that was itself discarded.
///
/// This file matches the first. The test asserts `{A}` and asserts that the second
/// order would have produced `{A, C}`, so the case has teeth rather than merely
/// agreeing with whatever the code does.
///
/// **The grid is not needed for the answer, only for the reference's speed.** The
/// reference partitions the image into `cvRound(minDistance)` cells and searches
/// the 3x3 cell neighbourhood; with `cell >= minDistance - 0.5`, two points in
/// cells two apart are more than `minDistance` apart, so that search is exact and
/// an exhaustive check over the accepted points gives the IDENTICAL set. This file
/// does the exhaustive check: `maxCorners` is 200 in the reference configuration,
/// so it is at most 200*200 integer comparisons per frame, and it needs no grid --
/// which is the same as saying it needs no allocation.
///
/// **TIES ARE THE REFERENCE'S ORDER, AND THE REFERENCE DOES SPECIFY ONE.** Equal
/// responses are COMMON in this operation -- a checkerboard makes the whole
/// interior equal, and integer popcounts over a 3x3 window take few distinct
/// values -- so the tie rule decides real output. gftt.cpp sorts
/// `std::vector<const float*>`, pointers INTO the `eig` map collected in ascending
/// raster order, with
///
/// struct greaterThanPtr { // opencv_internal/include/gftt.hpp
/// bool operator()(const float* a, const float* b) const
/// // Ensure a fully deterministic result of the sort
/// { return (*a > *b) ? true : (*a < *b) ? false : (a > b); }
/// };
///
/// The comment is the reference's own. That third arm is a strict total order over
/// distinct addresses, and on a contiguous `CV_32F` map a larger address is a LATER
/// raster position -- so equal responses come out **later-position-first**, and the
/// reference's sort is fully determined rather than unspecified.
///
/// `impl::CornerStronger` is that rule spelled on coordinates: response
/// descending, then `y` DESCENDING, then `x` descending. It is not a refinement or
/// a deviation, it is the same order, which is what a tier 2 operation validated
/// against the reference's behavior owes it. The direction matters: with
/// `minDistance` 3 and equal responses at `(1, 1)` and `(3, 1)` the greedy spacing
/// filter keeps whichever comes first, so an ascending tiebreak returns `(1, 1)`
/// and the reference returns `(3, 1)`. On a checkerboard, where the whole interior
/// ties, that moves every selected position.
///
/// ---------------------------------------------------------------------------
/// THE BORDER, AND THE RING OF SPURIOUS CORNERS THAT IS NOT THERE
///
/// BORDER_REFLECT_101 was chosen for the derivative partly BECAUSE a zero fill
/// would manufacture an edge around the whole frame for this operation to detect.
/// That reasoning is checked rather than repeated: `Corner.BorderRing_*` runs the
/// detector on a blank frame and on an all-ones frame, at every word type and
/// every block size, and requires ZERO corners -- and then runs the same frames
/// through a BORDER_CONSTANT derivative and requires the ring to APPEAR, so the
/// check can fail. With reflect-101, `src(x+1) == src(x-1)` at every edge, the
/// derivative is exactly zero there, a uniform frame has an all-zero response map,
/// `maxVal` is 0, and THRESH_TOZERO admits nothing.
///
/// **The response map's own border differs from the reference's by design.**
/// This file CLIPS a window at the frame edge (promise 2 below) where `cv::boxFilter` in the
/// reference replicates it under BORDER_REPLICATE, so this file's response is
/// smaller than the reference's in the outermost `blockSize/2` rows and columns.
/// At the reference's `blockSize = 3` that is the outermost row and column alone,
/// which step 3 above excludes from candidacy in both implementations -- so it can
/// move nothing except `maxVal`, and only downward, since a clipped sum is never
/// larger. At larger block sizes the deviation reaches inside the border and is a
/// real difference; it is recorded here rather than hidden.
///
/// ---------------------------------------------------------------------------
/// WHAT THIS OPERATION PROMISES
///
/// 1. **Views, never containers, in the kernel**. The response map is a
/// caller-owned `float` buffer described by ResponseMap, in the same
/// pointer/extent/stride shape the bit views use.
/// 2. **NO HEAP, ANYWHERE.** No allocation in the response map, in the NMS scan,
/// in the ranking or in the spacing filter. The candidate list IS the caller's
/// output array (see the capacity contract on selectGoodFeatures); the
/// ranking's counting passes scatter into that array's own slack and its
/// fallback is an in-place `std::sort`, the top-K bound is a
/// `std::make_heap`/`pop_heap`/`push_heap` over the same array, and the
/// spacing filter compacts in place. tests/test_corner.cpp counts
/// `operator new` -- plain and C++17 over-aligned -- across every entry point
/// and requires zero.
/// 3. **Never throws.** Mismatched dimensions, a non-positive
/// `blockSize`, a stride too short for a row and a null map are programming
/// errors reported by BINCV_ASSERT in debug builds and undefined in release.
/// There is no error return.
/// 4. **Ternary planes only, i.e. pyramid level 0.** The container spelling takes
/// `TernaryMat` and rejects `SignedQuantMat<N>` for `N > 1` at compile time;
/// the view spelling cannot and does not.
/// **This limit is this file's own, not ops/covariance.hpp's.** That file has
/// an N-bit kernel, but the corner response reads `countAndSplit` and
/// `SlidingWindowCount` directly rather than going through
/// `gradientCovariance`, so it is ternary-only until it is widened itself.
/// 5. **Padding is never counted**, inherited from the reductions.
/// 6. **There are TWO shapes, and they return the SAME corners.**
/// `goodFeaturesToTrack` takes a frame-sized `float` map;
/// `goodFeaturesToTrackStreaming` takes a THREE-ROW ring --
/// 1228800 B against 7680 B at 640x480 -- and returns identical corners,
/// identical order, identical `CornerResult`. That is a contract proven
/// element for element by `Corner.Streaming_*`, not a resemblance. The
/// streaming form is the RECOMMENDED path at the reference pipeline's
/// `blockSize` 3; the frame-map form stays for callers who need the
/// map itself, and is faster at large blocks. See "STAGE 4" below.

#include <algorithm>  // std::sort, make_heap, push_heap, pop_heap -- none of which allocates
#include <cmath>      // std::sqrt, correctly rounded (see PRECISION above)
#include <cstddef>
#include <cstdint>
#include <cstring>  // std::memcpy for the bit-pattern max, std::memmove for the spacing insert
#include <new>  // std::nothrow -- the owning overload at the bottom, and nothing else
#include <type_traits>  // is_same_v -- the mask-free max-reduce specialization
#include <utility>      // declval -- whether an admit policy lists runs

#include "../core/error.hpp"
#include "../core/types.hpp"
#include "../core/view.hpp"
#include "../quantMat.hpp"
#include "derivative.hpp"
// countAndSplit and SlidingWindowCount: the cross term that recomputes and the
// two sums that slide. Nothing here writes a word loop.
#include "reduce.hpp"

// The non-maximum suppression prefilter's vector path, gated the way
// ops/pack.hpp gates the packer's: selected at RUN TIME so the baseline ISA is
// unchanged and a benchmark can time both arms.
//
// IT IS ATTACHED TO THE STREAMING FORM ONLY. That is the recommended path at
// the reference pipeline's blockSize 3, the one with the smaller working set
// (12.56 B/pixel against the frame map's 16.54) and the one the reports
// publish. The frame-map form keeps the scalar scan: it is a different caller's
// path, and an arm nobody has measured there would be an arm nobody has priced.
// !__CUDACC__: no vector arm is reachable from device code.
//
// x86 ONLY, AND THAT IS A MEASUREMENT RATHER THAN AN OVERSIGHT. A NEON arm was
// written, compiled and run on the reference device, and it LOST: 43.936 ns per
// pixel against the scalar path's 43.395, at 0.13% and 0.30% spread, so the
// regression is several times the noise. AVX2 tests eight pixels per step where
// NEON tests four, and the prefilter issues nine unconditional maxima where the
// scalar path short-circuits on a cheap threshold compare that rejects ~97% of
// pixels. At four lanes that trade does not pay. The arm is gated to the ISA it
// was measured to help on, not to every ISA that could host it.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__CUDACC__)
#define BINCV_CORNERNMS_AVX2 1
#define BINCV_CORNERNMS_SIMD 1
#include <immintrin.h>
#endif

// The 3x3 response's square root FROM A TABLE (`impl::minEigenValue3x3`): selected by
// default on M-profile Arm, where a double-precision root is a long unpipelined
// instruction or, without a double FPU, a library call -- and every pixel with a
// gradient in its window pays one. On the Cortex-M7 detection measured 1.47x faster
// for it, for 2,984 bytes of flash (targets/stm32h753/README.md). Compiled there, or where a translation unit asks;
// the tests define it to hold the table to the root on any machine. It changes
// inline bodies, so it must be the same in every translation unit of a program.
#if defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')
#define BINCV_CORNER_ROOT_TABLE_DEFAULT 1
#else
#define BINCV_CORNER_ROOT_TABLE_DEFAULT 0
#endif
#if !defined(BINCV_CORNER_ROOT_TABLE)
#define BINCV_CORNER_ROOT_TABLE BINCV_CORNER_ROOT_TABLE_DEFAULT
#endif
#if BINCV_CORNER_ROOT_TABLE_DEFAULT && !BINCV_CORNER_ROOT_TABLE
#error "BINCV_CORNER_ROOT_TABLE=0 on a target whose default selects the root table"
#endif
// Where the root table is compiled, the whole response can come from a second table,
// `impl::kCornerResponse3x3` (4,000 bytes): no double arithmetic per pixel at all, which
// matters on a core whose FPU is single precision or absent. A run-time switch
// (`impl::cornerResponseTableEnabled`) selects it; this is the switch's default, on
// wherever the root table is on by default. On the Cortex-M7 it made detection 8% faster
// with the double FPU and 2.24x faster built for a single-precision one
// (targets/stm32h753/README.md section 9).
#if !defined(BINCV_CORNER_RESPONSE_TABLE_DEFAULT)
#define BINCV_CORNER_RESPONSE_TABLE_DEFAULT BINCV_CORNER_ROOT_TABLE_DEFAULT
#endif

// The sweep's running maximum and suppression SKIP EIGHT-PIXEL GROUPS whose response
// is known to be zero, from a bitmap the bit-sliced response row writes as it goes
// (`impl::GroupBits`). Selected by default on M-profile Arm, where the suppression
// tests every pixel scalar: on the Cortex-M7 a grid detection over the cells a
// tracker has not filled measured 1.08x faster, and a dense one the same, for about
// 4.7 KB of flash (targets/stm32h753/README.md). Compiled there, or where a
// translation unit asks; the tests define it to hold the skipping sweep to the one
// that reads every pixel. It changes inline bodies, so it must be the same in every
// translation unit of a program.
#if defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')
#define BINCV_CORNER_GROUP_SKIP_DEFAULT 1
#else
#define BINCV_CORNER_GROUP_SKIP_DEFAULT 0
#endif
#if !defined(BINCV_CORNER_GROUP_SKIP)
#define BINCV_CORNER_GROUP_SKIP BINCV_CORNER_GROUP_SKIP_DEFAULT
#endif

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief A caller-owned, non-owning view of a `float` response map.
/// @note **API TIER 3 as a TYPE** -- OpenCV passes a `cv::Mat`, and binCV has no
/// float container. This is the same pointer/extent/stride shape
/// BinMatConstView uses, so a caller can point it at a `cv::Mat`'s
/// rows, a stack array or a pool block without a conversion.
/// @note `stride` is in ELEMENTS, not bytes, matching BinMatView's "in words".
struct ResponseMap {
    float* data = nullptr;  ///< first element of row 0
    size_t width = 0;       ///< row length in pixels
    size_t height = 0;      ///< number of rows
    size_t stride = 0;      ///< distance between rows, in floats

    ResponseMap() = default;
    /// @note **FOUR ARGUMENTS, AND THE CONSTRUCTOR EXISTS SO THREE WILL NOT COMPILE.**
    /// As a bare aggregate this type would accept `{data, width, height}` and
    /// leave `stride` zero, which makes `row(y)` return row 0 for every `y` --
    /// every row of a multi-row map aliased, silently. The `BINCV_ASSERT` in
    /// `row` catches that only in a checked build and is a NO-OP in release, so
    /// a release binary would run on garbage and look like it works. The same
    /// rule as BinMatView's constructor, for the same reason.
    ResponseMap(float* data_, size_t width_, size_t height_, size_t stride_)
        : data(data_), width(width_), height(height_), stride(stride_) {}

    bool empty() const { return data == nullptr || width == 0 || height == 0; }

    float* row(size_t y) {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
    const float* row(size_t y) const {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
};

/// @brief The read-only spelling of ResponseMap (the two-view-types rule).
/// **API TIER 3 as a type**, like ResponseMap.
struct ConstResponseMap {
    const float* data = nullptr;
    size_t width = 0;
    size_t height = 0;
    size_t stride = 0;

    ConstResponseMap() = default;
    ConstResponseMap(const float* data_, size_t width_, size_t height_, size_t stride_)
        : data(data_), width(width_), height(height_), stride(stride_) {}
    /// @note Implicit, so `selectGoodFeatures(map,...)` compiles with a mutable
    /// ResponseMap. Unlike the bit views this is never a template argument,
    /// so the deduction hazard does not arise.
    ConstResponseMap(const ResponseMap& m)
        : data(m.data), width(m.width), height(m.height), stride(m.stride) {}

    bool empty() const { return data == nullptr || width == 0 || height == 0; }

    const float* row(size_t y) const {
        BINCV_ASSERT(stride != 0 || height <= 1, "corner: multi-row map needs a non-zero stride");
        return data + y * stride;
    }
};

/// @brief One detected corner: integer pixel coordinates and its response.
/// **API TIER 2 as a type** -- one entry of the point list
/// `cv::goodFeaturesToTrack` returns, with the response carried alongside.
/// @note **Integer coordinates, matching the reference.** gftt.cpp emits
/// `cv::Point2f((float)x, (float)y)` -- a float type holding an integer
/// value, because `cv::goodFeaturesToTrack`'s signature says `Point2f`.
/// Nothing in this operation is subpixel; ops/opticalFlow.hpp is where
/// subpixel positions come from.
/// @note Deliberately NOT named `KeyPoint`: `cv::KeyPoint` carries size, angle,
/// octave and class fields this does not have, and Tier 2 borrows call
/// shapes, not struct layouts.
struct Corner {
    int x = 0;              ///< column
    int y = 0;              ///< row
    float response = 0.0f;  ///< minimum eigenvalue at (x, y); see PRECISION above
};

/// @brief The four parameters `goodFeaturesToTrack` takes, defaulted to the values
/// the reference pipeline actually runs. **API TIER 2** --
/// `cv::goodFeaturesToTrack`'s parameters.
/// @note The defaults are the reference pipeline's: 200 corners, quality level
/// 0.01, minimum distance 33.33333333333, block size 3. The reference selects
/// the minimum eigenvalue, which is why there is no Harris option here at all
/// -- an unused second response function is an untested one. Its Sobel
/// aperture setting is ignored by the BINARIZED derivative path (a fixed
/// `[-1, 0, 1]` tap), so it has no field.
struct GoodFeaturesParams {
    int maxCorners = 200;                    ///< <= 0 means "no limit" (reference behavior)
    double qualityLevel = 0.01;              ///< survivors need response > this * max response
    double minDistance = 33.33333333333;     ///< < 1 disables the spacing filter, as in gftt.cpp
    int blockSize = 3;                       ///< covariance window, square, centered as OpenCV centers it
};

/// @brief What `goodFeaturesToTrack` / `selectGoodFeatures` report back.
/// **API TIER 3** -- OpenCV returns a point vector and nothing else.
/// @note `candidatesTruncated` is not decoration. It is the ONLY way a caller
/// learns that the answer is a restriction of the reference's rather than
/// equal to it -- see the capacity contract on selectGoodFeatures.
struct CornerResult {
    size_t count = 0;                  ///< corners written to the caller's array
    size_t candidatesRanked = 0;       ///< NMS survivors that were ranked
    bool candidatesTruncated = false;  ///< true when `capacity` could not hold every NMS survivor
    /// @brief The owning overload could not obtain its ring. Nothing else ever sets it:
    /// every other entry point takes the caller's scratch and cannot fail this way.
    bool allocationFailed = false;
    /// @brief Sweeps of the response the bounded-pool form made: 1 when the
    /// candidates fitted its pool, more when the spacing walk outran it. The other
    /// forms always sweep once.
    size_t passes = 1;
};

/// @brief A candidate in the bounded-pool form's pool: eight bytes, where a `Corner`
/// is twelve. **API TIER 3.** Exact for any frame up to 65,535 pixels on a side --
/// the response is the same float, the position the same integers.
struct CornerCandidate {
    uint16_t x = 0;
    uint16_t y = 0;
    float response = 0.0f;
};

namespace impl {

/// @brief The smaller eigenvalue of `[[xx, xy], [xy, yy]]`, from exact integers.
/// @return `(S - sqrt(D))/2` with `S = xx + yy` and `D = (xx - yy)^2 + 4*xy^2`,
/// rounded once to `float`.
/// @note Spelled with INTEGER operands under the root on purpose: the halved form
/// `(a + c) - sqrt((a - c)^2 + b^2)` that gftt.cpp uses rounds `a`, `b` and
/// `c` before the root, which is a rounding the root's correct rounding does
/// not bound. These two agree exactly whenever the halved form is exact, and
/// this one is exact strictly more often.
/// @note Exactly 0.0f iff `xx*yy - xy*xy == 0`; otherwise at least
/// `1/(2*blockSize^2)`. See PRECISION at the top of the file -- the `!= 0`
/// test in the selection depends on it and needs no epsilon.
/// @note BINCV_HOST_DEVICE. Three integers in, one float out. The claim this
/// carries is not "it compiles on the device" but "it gives the same float":
/// the operands under the root are exact integers and the expression is
/// IEEE-754 double arithmetic with one correctly-rounded square root, which
/// both targets have, so the two agree bit for bit and the CUDA suite sweeps
/// that rather than assuming it. Do not let this become `sqrtf`, `--use_fast_math`
/// or a reassociated form on either side: a corner response that differs in
/// the last bit changes which corners survive a quality-level cut.
BINCV_HOST_DEVICE inline float minEigenValue(long long xx, long long yy, long long xy) {
    const double s = static_cast<double>(xx) + static_cast<double>(yy);
    const double d = static_cast<double>(xx) - static_cast<double>(yy);
    const double c = static_cast<double>(xy);
    const double disc = d * d + 4.0 * c * c;
    return static_cast<float>(0.5 * (s - std::sqrt(disc)));
}

/// @brief `sqrt(d*d + 4*c*c)` for `d`, `c` in [0, 9], correctly rounded. **INTERNAL.**
/// Exact hex literals: Python's `float.hex(math.sqrt(d*d + 4*c*c))`.
inline constexpr double kCornerRoot3x3[10][10] = {
    {0x0.0p+0, 0x1.0000000000000p+1, 0x1.0000000000000p+2, 0x1.8000000000000p+2, 0x1.0000000000000p+3, 0x1.4000000000000p+3, 0x1.8000000000000p+3, 0x1.c000000000000p+3, 0x1.0000000000000p+4, 0x1.2000000000000p+4},
    {0x1.0000000000000p+0, 0x1.1e3779b97f4a8p+1, 0x1.07e0f66afed07p+2, 0x1.854bfb363dc39p+2, 0x1.01fe03f61bad0p+3, 0x1.419894c2329f0p+3, 0x1.8154be2773526p+3, 0x1.c12432fec0329p+3, 0x1.007fe00ff6070p+4, 0x1.2071b0abcd838p+4},
    {0x1.0000000000000p+1, 0x1.6a09e667f3bcdp+1, 0x1.1e3779b97f4a8p+2, 0x1.94c583ada5b53p+2, 0x1.07e0f66afed07p+3, 0x1.465655f122ff6p+3, 0x1.854bfb363dc39p+3, 0x1.c48c6001f0ac0p+3, 0x1.01fe03f61bad0p+4, 0x1.21c5b70d9f824p+4},
    {0x1.8000000000000p+1, 0x1.cd82b446159f3p+1, 0x1.4000000000000p+2, 0x1.ad5336963eefcp+2, 0x1.11687a8ae14a3p+3, 0x1.4e16fdacff937p+3, 0x1.8bd171a07e38ap+3, 0x1.ca2b9714180f7p+3, 0x1.04760c95db310p+4, 0x1.23f8fc68ae52bp+4},
    {0x1.0000000000000p+2, 0x1.1e3779b97f4a8p+2, 0x1.6a09e667f3bcdp+2, 0x1.cd82b446159f3p+2, 0x1.1e3779b97f4a8p+3, 0x1.58a68a4a8d9f3p+3, 0x1.94c583ada5b53p+3, 0x1.d1ed52076fbe9p+3, 0x1.07e0f66afed07p+4, 0x1.2706821902e9ap+4},
    {0x1.4000000000000p+2, 0x1.58a68a4a8d9f3p+2, 0x1.99ccc999fff00p+2, 0x1.f3db2174e7468p+2, 0x1.2de32c6628741p+3, 0x1.65c55827df1d2p+3, 0x1.a000000000000p+3, 0x1.dbb6d5ce3a42fp+3, 0x1.0c3578c15393ep+4, 0x1.2ae79842f2858p+4},
    {0x1.8000000000000p+2, 0x1.94c583ada5b53p+2, 0x1.cd82b446159f3p+2, 0x1.0f876ccdf6cd9p+3, 0x1.4000000000000p+3, 0x1.752e50db3a3a2p+3, 0x1.ad5336963eefcp+3, 0x1.e768d399dc470p+3, 0x1.11687a8ae14a3p+4, 0x1.2f9422c23c47ep+4},
    {0x1.c000000000000p+2, 0x1.d1ed52076fbe9p+2, 0x1.01fe03f61bad0p+3, 0x1.2706821902e9ap+3, 0x1.542a278d2d036p+3, 0x1.869c1a85cc346p+3, 0x1.bc8ee6b2865b9p+3, 0x1.f4e115049ec26p+3, 0x1.176d9090c79a8p+4, 0x1.3502e64db5456p+4},
    {0x1.0000000000000p+3, 0x1.07e0f66afed07p+3, 0x1.1e3779b97f4a8p+3, 0x1.4000000000000p+3, 0x1.6a09e667f3bcdp+3, 0x1.99ccc999fff00p+3, 0x1.cd82b446159f3p+3, 0x1.01fe03f61bad0p+4, 0x1.1e3779b97f4a8p+4, 0x1.3b29d7d635662p+4},
    {0x1.2000000000000p+3, 0x1.2706821902e9ap+3, 0x1.3b29d7d635662p+3, 0x1.5a22073490377p+3, 0x1.8154be2773526p+3, 0x1.ae841693db8b4p+3, 0x1.e000000000000p+3, 0x1.0a4b06be193b9p+4, 0x1.25b89092b8fbfp+4, 0x1.41fe68f0af33dp+4},
};

/// @brief `minEigenValue` for the counts of a 3x3 window -- `xx`, `yy` in [0, 9],
/// `xy` in [-9, 9] -- with the square root read from a table. **INTERNAL.**
/// The same float, bit for bit: `D = (xx - yy)^2 + 4*xy^2` depends only on
/// `|xx - yy|` and `|xy|`, ten values each, so the hundred correctly rounded roots
/// are the table, and everything around the root is `minEigenValue`'s own double
/// expression. `Corner.RootTable_EveryWindowCount` compares all 1,900 inputs, and
/// each entry against `std::sqrt`.
constexpr float minEigenValue3x3(int xx, int yy, int xy) {
    const int d = xx > yy ? xx - yy : yy - xx;
    const int c = xy < 0 ? -xy : xy;
    return static_cast<float>(0.5 * (static_cast<double>(xx + yy) - kCornerRoot3x3[d][c]));
}

/// @brief Every value `minEigenValue3x3` can return, indexed `[xx][yy][|xy|]`.
/// **INTERNAL.** 1,000 floats, 4,000 bytes.
struct CornerResponse3x3 {
    float v[10][10][10];
};

/// @brief The table, filled by the compiler from `minEigenValue3x3` itself.
/// @note Built at compile time, so the conversions, the subtraction and the multiply
/// are the compiler's IEEE arithmetic and none of them is in the image: a core with no
/// double FPU pays nothing for them. `|xy|` is enough because the root depends on `xy*xy`
/// only. `Corner.ResponseTable_EveryWindowCount` holds every entry to `minEigenValue`.
constexpr CornerResponse3x3 makeCornerResponse3x3() {
    CornerResponse3x3 t{};
    for (int xx = 0; xx < 10; ++xx)
        for (int yy = 0; yy < 10; ++yy)
            for (int c = 0; c < 10; ++c) t.v[xx][yy][c] = minEigenValue3x3(xx, yy, c);
    return t;
}
inline constexpr CornerResponse3x3 kCornerResponse3x3 = makeCornerResponse3x3();

#if BINCV_CORNER_ROOT_TABLE
/// @brief Select `minEigenValue3x3` in the 3x3 response. **INTERNAL, and not a tuning
/// knob.** Exists where the table is compiled (BINCV_CORNER_ROOT_TABLE); on by default
/// on M-profile. A benchmark flips it to time both arms; it is a plain `bool`, so
/// not thread-safe to flip during a detection.
inline bool& cornerRootTableEnabled() {
    static bool on = BINCV_CORNER_ROOT_TABLE_DEFAULT != 0;
    return on;
}

/// @brief Read the whole 3x3 response from `kCornerResponse3x3` instead of computing
/// it around the tabled root. **INTERNAL, and not a tuning knob.** The same floats;
/// it removes the last double arithmetic from the per-pixel path, which a core
/// without a double FPU does in software. Applies only while
/// `cornerRootTableEnabled()` is on. Default: BINCV_CORNER_RESPONSE_TABLE_DEFAULT.
inline bool& cornerResponseTableEnabled() {
    static bool on = BINCV_CORNER_RESPONSE_TABLE_DEFAULT != 0;
    return on;
}
#endif

/// @brief The window OpenCV's box filter of side `blockSize` reduces at pixel
/// `(x, y)`, anchored where `cv::Point(-1, -1)` puts it.
/// @note `cv::boxFilter`'s default anchor is `ksize/2` by integer division, so an
/// ODD `blockSize` is centered and an EVEN one leans up and left. Written out
/// rather than assumed, because "center" is ambiguous for even sides and the
/// reference passes 3.
inline Rect blockWindow(int x, int y, int blockSize) {
    const int off = blockSize / 2;
    return Rect(x - off, y - off, blockSize, blockSize);
}

/// @brief Strict weak ordering over corners: response DESCENDING, ties broken by
/// DESCENDING raster position -- larger `y` first, then larger `x`.
/// @note **THE TIE RULE IS THE REFERENCE'S, NOT A CHOICE MADE HERE.** gftt.cpp
/// sorts `std::vector<const float*>` -- pointers INTO the `eig` map,
/// collected in ascending raster order -- with
/// `cv_internal::greaterThanPtr`, whose body is
/// `(*a > *b) ? true : (*a < *b) ? false : (a > b)` and whose comment says
/// "Ensure a fully deterministic result of the sort". On a contiguous
/// `CV_32F` map a larger address IS a later raster position, so equal
/// responses come out LATER-POSITION-FIRST there. This comparator is that
/// rule spelled on coordinates instead of addresses. See "TIES ARE THE
/// REFERENCE'S" at the top of the file.
/// @note A TOTAL order over distinct positions, as `greaterThanPtr` is over
/// distinct addresses -- so `std::sort` needs no stability from either.
struct CornerStronger {
    /// @note **The response is compared as its BIT PATTERN, which is the same
    /// order.** A response is never negative and never NaN (PRECISION, at
    /// the top of this file), so `bits(a) > bits(b)` holds exactly when
    /// `a > b` does and `bits(a) == bits(b)` exactly when they are equal --
    /// the two cases a float comparison needs an unordered test to
    /// separate. The CUDA backend's ordering key rests on the same fact
    /// (`backends/cuda/src/corner.cu`); this is that fact used one step
    /// earlier, on the host, where the corner is still a struct.
    bool operator()(const Corner& a, const Corner& b) const {
        uint32_t ra, rb;
        std::memcpy(&ra, &a.response, sizeof(ra));
        std::memcpy(&rb, &b.response, sizeof(rb));
        if (ra != rb) return ra > rb;
        if (a.y != b.y) return a.y > b.y;
        return a.x > b.x;
    }
};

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
// THE RANK, AND WHY IT NEED NOT COMPARE TWO CORNERS AT ALL
//
// `CornerStronger` is response descending, then y descending, then x
// descending. The suppression sweep appends candidates in RASTER order -- row
// by row, column by column, in both selection forms and through both
// suppression arms -- and the threshold pass that follows only compacts, so the
// pool reaching this stage is still in raster order. Reversed, raster order IS
// "y descending, then x descending": the tie rule, already in the array.
//
// So the rank is a STABLE sort on the response and nothing else. Four
// stable counting passes over the byte lanes of the response's bit pattern,
// complemented so that ascending key order is descending response, with the
// first pass reading the pool backwards to do the reversal. No comparator runs,
// so none of `std::sort`'s branches are there to mispredict -- and mispredicts
// are what the stage costs: on the 752x480 real frame the sort was 7% of a
// detection by instruction count and 27% of it by TIME.
//
// This is the host form of what `backends/cuda/src/corner.cu` found on the
// device, where replacing a comparison sort with count, prefix-sum and emit was
// worth 4x: the raster order already fixes the tie, so ordering work spent
// rediscovering it is work nobody needs.
//
// TWO PRECONDITIONS, AND THE CALLER CHECKS BOTH.
//
// 1. **The pool is in raster order.** It is, unless the candidate buffer
//    FILLED and the top-K heap started evicting -- which reorders it. The
//    callers track that and fall back to `std::sort`, which is the same answer
//    by the same total order.
// 2. **There is room for a scratch pool of `n` corners.** A counting pass
//    scatters, so it needs somewhere to scatter to. That somewhere is the
//    caller's OWN array, past the candidates: the capacity contract already
//    sizes it for the worst-case survivor count, and using slack a caller has
//    already paid for adds nothing to the peak working set -- which is the
//    ceiling this operation is held to. When the slack is not there, the
//    fallback runs.
// ---------------------------------------------------------------------------

/// @brief The response's bit pattern, complemented: ascending key order is
/// DESCENDING response. **INTERNAL.**
/// @note Non-negative and never NaN, so the pattern orders as the float does --
/// the same fact `CornerStronger` and the CUDA key both rest on.
inline uint32_t responseRankKey(const Corner& c) {
    uint32_t bits;
    std::memcpy(&bits, &c.response, sizeof(bits));
    return ~bits;
}

/// @brief Put a RASTER-ORDERED candidate pool into `CornerStronger` order, by
/// stable counting passes and no comparisons. **INTERNAL.**
/// @param corners The pool, in raster order. Sorted in place.
/// @param n Pool size, at least 1.
/// @param scratch Room for `n` corners, which this may leave in any state.
/// @note **ONE 256-entry histogram, reused.** Holding all four at once is
/// 8 kB of stack and this library compiles for a Cortex-M7, so each pass
/// counts its own lane immediately before scattering it. That pass is a
/// sequential read of four bytes per corner against a scatter of twelve,
/// so it is much the cheaper half of what it buys back in stack.
/// @note A pass whose lane is the same for every corner is the identity
/// permutation, so it is skipped. On a binarized response the high lanes
/// usually are -- the map takes about ninety distinct values -- so this is
/// typically two scatters, not four.
inline void rankRasterPool(Corner* corners, size_t n, Corner* scratch) {
    constexpr int kPasses = 4;
    size_t histogram[256];

    Corner* src = corners;
    Corner* dst = scratch;
    bool reversed = false;  // the first pass RUN carries the reversal
    for (int p = 0; p < kPasses; ++p) {
        const int shift = 8 * p;
        for (size_t b = 0; b < 256; ++b) histogram[b] = 0;
        for (size_t i = 0; i < n; ++i) {
            ++histogram[(responseRankKey(src[i]) >> shift) & 0xFFu];
        }
        if (histogram[(responseRankKey(src[0]) >> shift) & 0xFFu] == n) continue;

        // Prefix-sum in place: the histogram becomes each lane's write cursor.
        size_t running = 0;
        for (size_t b = 0; b < 256; ++b) {
            const size_t c = histogram[b];
            histogram[b] = running;
            running += c;
        }
        if (!reversed) {
            // Backwards, so that equal responses come out in reverse raster
            // order -- y descending then x descending, which is the tie rule.
            for (size_t i = n; i-- > 0;) {
                dst[histogram[(responseRankKey(src[i]) >> shift) & 0xFFu]++] = src[i];
            }
            reversed = true;
        } else {
            for (size_t i = 0; i < n; ++i) {
                dst[histogram[(responseRankKey(src[i]) >> shift) & 0xFFu]++] = src[i];
            }
        }
        Corner* const other = src;
        src = dst;
        dst = other;
    }

    if (!reversed) {
        // Every lane constant: one response for the whole pool. The order is
        // then the tie rule alone, which is the pool reversed.
        for (size_t i = 0, j = n; i < j;) {
            --j;
            const Corner t = corners[i];
            corners[i] = corners[j];
            corners[j] = t;
            ++i;
        }
        return;
    }
    if (src != corners) {
        std::memmove(corners, src, n * sizeof(Corner));
    }
}

/// @brief Rank `n` candidates into `CornerStronger` order. **INTERNAL.**
/// @param rasterOrdered Whether the pool is still in the order the sweep
/// appended it -- false once the top-K heap has evicted anything.
/// @param capacity The caller's whole array, which is where the counting
/// passes find their scratch.
/// @note The two arms are the same answer: `CornerStronger` is a total order
/// over distinct positions, so the sorted sequence is unique and no sort
/// can choose between two of them. `Corner.RankArmsAgree` pins it.
inline void rankCandidates(Corner* corners, size_t n, size_t capacity, bool rasterOrdered) {
    // `capacity / 2 >= n` rather than `capacity - n >= n`: the same test on
    // every input the callers can produce, and it cannot wrap on one they
    // cannot.
    if (rasterOrdered && n != 0 && capacity / 2 >= n) {
        rankRasterPool(corners, n, corners + n);
        return;
    }
    std::sort(corners, corners + n, CornerStronger());
}

// ---------------------------------------------------------------------------
// THE GREEDY SPACING FILTER
//
// Walk the ranked candidates strongest first and accept one when no
// ALREADY-ACCEPTED corner is within `minDistance` of it. That is gftt.cpp's
// loop and this is the same answer; what changed is how many corners a
// candidate has to be compared against.
//
// The naive form tests every candidate against every acceptance so far.
// Measured by instruction count on the 752x480 real frame -- 9852 candidates,
// 117 kept -- that was 18.5% of a whole detection, at about 49 distance tests
// per candidate: the second-largest stage of the operation, behind the response
// sweep and ahead of the sort it has always been billed under. `detect_stage_profile`
// could not see it, because on a host with 50% run-to-run scatter the prefix
// arms it differences put the stage at MINUS 8%.
//
// Two changes, and neither takes a byte:
//
// 1. **THE TEST IS INTEGER.** `dx` and `dy` are pixel differences, so
//    `dx*dx + dy*dy` is an integer, and comparing an integer against
//    `minDistance^2` is comparing it against that square's CEILING. The double
//    form was already exact -- the operands are small integers -- so this is
//    the same predicate with the two conversions and the double compare
//    removed.
//
// 2. **THE ACCEPTED SET IS HELD IN ROW ORDER.** A corner further than
//    `floor(sqrt(minDistance^2 - 1))` rows away cannot be within `minDistance`
//    whatever its column, so with the accepted set sorted by `y` the corners
//    that could conflict are ONE CONTIGUOUS RUN of it, found by binary search.
//    A rejection scans that run instead of the whole set, and an acceptance
//    pays a twelve-byte-per-corner memmove instead of the full rescan it used
//    to -- cheaper than the scan it replaces, so the worst case improves too.
//    The greedy's decision depends on the CONTENTS of the accepted set and not
//    on its order, which is what lets the set be stored in a different one.
//
// The caller is promised the corners strongest first, so the accepted set is
// put back into `CornerStronger` order at the end. That restores the answer
// rather than choosing one: a subset of a `CornerStronger`-sorted list, sorted
// by the same total order, is in its original relative order.
// ---------------------------------------------------------------------------

/// @brief The greedy minimum-distance filter, compacting accepted corners to the
/// front of `corners`. **INTERNAL.**
/// @param corners `ranked` candidates in `CornerStronger` order. On return the
/// first `kept` entries are the accepted corners, in that same order.
/// @param minDistance The reference's `minDistance`, which the caller has
/// already established is at least 1 -- below that gftt.cpp runs no spacing
/// filter at all and neither do the callers here.
/// @param limit The most corners that may be kept.
/// @return How many were kept.
/// @note In place, and the write index never passes the read index: the
/// candidate is copied out before anything moves, and every write lands at or
/// below `kept`, which is at most `i`.
inline size_t spacingFilter(Corner* corners, size_t ranked, double minDistance, size_t limit) {
    // An integer d^2 is below minDistance^2 exactly when it is below that
    // square's ceiling -- for an integer square the ceiling is the square and
    // the STRICT comparison is unchanged, and for any other the ceiling is the
    // first integer above it. Capped short of `long long`'s range so a caller
    // passing an absurd distance saturates instead of wrapping; at that size
    // every pair in any frame conflicts either way.
    const double sq = minDistance * minDistance;
    constexpr double kCap = 4.0e18;
    const long long limitSq =
        (sq >= kCap) ? static_cast<long long>(kCap) : static_cast<long long>(std::ceil(sq));

    // The widest row separation that can still conflict: the largest `band`
    // with `band*band < limitSq`. Taken from the square root and then walked to
    // the exact integer, because a root that lands a ulp either side of the
    // boundary would narrow the search by a row and drop a real conflict.
    long long band = static_cast<long long>(std::sqrt(static_cast<double>(limitSq)));
    if (band < 0) band = 0;
    while (band > 0 && band * band >= limitSq) --band;
    while ((band + 1) * (band + 1) < limitSq) ++band;

    size_t kept = 0;
    for (size_t i = 0; i < ranked && kept < limit; ++i) {
        const Corner candidate = corners[i];
        const long long cy = static_cast<long long>(candidate.y);
        const long long cx = static_cast<long long>(candidate.x);

        // The first accepted corner whose row is within the band. Everything
        // before it is too far above to conflict, whatever its column.
        size_t lo = 0, hi = kept;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (static_cast<long long>(corners[mid].y) < cy - band) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        bool good = true;
        for (size_t j = lo; j < kept; ++j) {
            const long long dy = static_cast<long long>(corners[j].y) - cy;
            if (dy > band) break;  // sorted by row: nothing after this is closer
            const long long dx = static_cast<long long>(corners[j].x) - cx;
            // The column has the same bound as the row, and testing it before
            // squaring is what keeps `dx*dx + dy*dy` inside `long long`: both
            // terms are then below `limitSq`, whose own cap is a quarter of the
            // type. The double form this replaces could not overflow and this
            // one must not either.
            if (dx > band || dx < -band) continue;
            if (dx * dx + dy * dy < limitSq) {
                good = false;
                break;
            }
        }
        if (!good) continue;

        // Insert in row order. The position is at or after `lo`, since every
        // corner before it is on a strictly earlier row.
        size_t ip = lo, ihi = kept;
        while (ip < ihi) {
            const size_t mid = ip + (ihi - ip) / 2;
            if (static_cast<long long>(corners[mid].y) <= cy) {
                ip = mid + 1;
            } else {
                ihi = mid;
            }
        }
        if (ip < kept) {
            std::memmove(corners + ip + 1, corners + ip, (kept - ip) * sizeof(Corner));
        }
        corners[ip] = candidate;
        ++kept;
    }

    // Back into the order the caller is promised. See the section comment on
    // why this restores the answer rather than picking one.
    std::sort(corners, corners + kept, CornerStronger());
    return kept;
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

/// @brief Force the portable arms, for the benchmark and the tests. **INTERNAL.**
/// @note Not a tuning knob. It is how the vector arms are held to producing the
/// same candidates and the same threshold as the scalar ones, and how a
/// benchmark can show a vector arm is actually RUNNING -- a vector block
/// that is compiled out looks exactly like one that is on, and improvements
/// measured against it are measured against nothing.
/// @note ONE switch for both of this file's arms -- the suppression prefilter
/// and the running maximum. They are compiled by the same gate and timed by
/// the same benchmark row, so two switches would be two things to forget.
inline bool& cornerSimdEnabled() {
    static bool on = true;
    return on;
}

#if defined(BINCV_CORNERNMS_AVX2)
inline bool hasCornerSimd() {
    static const bool kYes = __builtin_cpu_supports("avx2");
    return kYes && cornerSimdEnabled();
}
#else
inline bool hasCornerSimd() { return false; }
#endif

/// @brief How many pixels one prefilter step covers. **INTERNAL.**
#if defined(BINCV_CORNERNMS_AVX2)
inline constexpr int kNmsLanes = 8;
#else
inline constexpr int kNmsLanes = 1;
#endif

#if defined(BINCV_CORNERNMS_AVX2)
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
#endif

#if defined(BINCV_CORNERNMS_AVX2)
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
#if defined(BINCV_CORNERNMS_AVX2)
    if (hasCornerSimd()) return rowMaxNonNegativeAvx2(row, n);
#endif
    return rowMaxNonNegative(row, n);
}

#if BINCV_CORNER_GROUP_SKIP
// ---------------------------------------------------------------------------
// WHICH GROUPS OF A RESPONSE ROW CAN BE NON-ZERO
//
// The bit-sliced response already knows, per eight pixels, whether any count in
// the window is non-zero -- it skips the gather and the transpose of a group that
// has none. A response row hands that on to a `GroupBits`, which keeps it as a
// bitmap, bit `g` for pixels `[8g, 8g + 8)`: a clear bit means every response in the
// group is exactly 0, a set bit only that one may not be.
//
// Every caller but the sweep passes a sink with no bitmap and pays a null test per
// non-empty group. A sink type that did nothing would instead be a second copy of
// the 12 KB row body, and in the tracker image that growth alone moved GCC's
// inlining of Lucas-Kanade's hot loop.
// ---------------------------------------------------------------------------

/// @brief A response row's group flags, as a bitmap of 32-bit words, or dropped when
/// `bits` is null. **INTERNAL.**
struct GroupBits {
    uint32_t* bits = nullptr;
    /// Every group of a row `width` pixels wide marked zero.
    void clear(size_t width) const {
        if (bits == nullptr) return;
        for (size_t i = 0; i < (width + 255) / 256; ++i) bits[i] = 0;
    }
    /// The group holding pixel `x0` -- a multiple of 8 -- marked possibly non-zero.
    void mark(size_t x0) const {
        if (bits != nullptr) bits[x0 / 256] |= uint32_t{1} << (x0 / 8 % 32);
    }
    /// Every group marked, for a response computed without the flags.
    void markAll(size_t width) const {
        if (bits == nullptr) return;
        for (size_t i = 0; i < (width + 255) / 256; ++i) bits[i] = ~uint32_t{0};
    }
};

/// @brief The widest row the sweep keeps group flags for: three rows of them are
/// 192 bytes of stack. A wider frame sweeps every pixel. **INTERNAL.**
inline constexpr size_t kGroupSkipMaxWidth = 4096;
inline constexpr size_t kGroupSkipWords = kGroupSkipMaxWidth / 256;

/// @brief Calls `fn(x0, x1)` for each run `[x0, x1)` of `[lo, hi)` covered by groups
/// `groups` marks, in order. **INTERNAL.** Adjacent marked groups are one run, so a
/// dense row costs a call per 256 pixels rather than per 8.
template <typename Fn>
inline void forMarkedGroups(const uint32_t* groups, size_t lo, size_t hi, Fn&& fn) {
    if (lo >= hi) return;
    const size_t g0 = lo / 8, g1 = (hi + 7) / 8;
    for (size_t wi = g0 / 32; wi * 32 < g1; ++wi) {
        uint32_t bits = groups[wi];
        if (wi == g0 / 32) bits &= ~uint32_t{0} << (g0 % 32);
        if ((wi + 1) * 32 > g1) bits &= (uint32_t{1} << (g1 % 32)) - 1u;
        while (bits != 0) {
            const unsigned first = static_cast<unsigned>(__builtin_ctz(bits));
            const uint32_t rest = ~(bits >> first);
            const unsigned end = rest == 0 ? 32u : first + static_cast<unsigned>(__builtin_ctz(rest));
            bits = end == 32u ? 0u : bits & (~uint32_t{0} << end);
            const size_t x0 = (wi * 32 + first) * 8, x1 = (wi * 32 + end) * 8;
            fn(x0 > lo ? x0 : lo, x1 < hi ? x1 : hi);
        }
    }
}

/// @brief `rowMaxNonNegative` over `[lo, hi)`, reading only the groups `groups` marks.
/// **INTERNAL.** The same answer: every unread response is 0, and the reduction is
/// seeded at 0.
inline float rowMaxMarked(const float* row, size_t lo, size_t hi, const uint32_t* groups) {
    uint32_t m = 0;
    forMarkedGroups(groups, lo, hi, [&](size_t x0, size_t x1) {
        for (size_t i = x0; i < x1; ++i) {
            uint32_t bits;
            std::memcpy(&bits, row + i, sizeof(bits));
            m = bits > m ? bits : m;
        }
    });
    float out;
    std::memcpy(&out, &m, sizeof(out));
    return out;
}

/// @brief Force the sweep to read every pixel, so the board can time both forms in one
/// image and the tests can hold one to the other. **INTERNAL.**
inline bool& cornerGroupSkipEnabled() {
    static bool on = true;
    return on;
}
#endif

} // namespace impl

// ---------------------------------------------------------------------------
// STAGE 1 -- the response map
// ---------------------------------------------------------------------------

// Declared here so the frame-map form below can fill itself a row at a time. The
// definition, and the documentation, live with the streaming shape it was written
// for -- a plain comment rather than a docstring, so the reference does not list
// the same function twice.
template <typename WordType>
inline void cornerMinEigenValRow(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                                 BinMatConstView<WordType> signX, BinMatConstView<WordType> signY,
                                 int blockSize, int y, float* dstRow);

/// @brief The minimum-eigenvalue corner response at every pixel, from binarized
/// ternary derivatives. **API TIER 2** -- `cv::cornerMinEigenVal`'s role
/// with the reference pipeline's BINARIZED numerics, NOT bit-exact against
/// it (see the tier note at the top of this file).
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`; set is NEGATIVE.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param blockSize Side of the square covariance window, >= 1. The reference uses
/// 3. Anchored as `cv::boxFilter` anchors it (impl::blockWindow).
/// @param dst Caller-owned response map with the planes' dimensions. Every pixel
/// is written; nothing is read from it.
///
/// @note **This is the sliding form.** Two `SlidingWindowCount`s carry `sumXX` and
/// `sumYY` down each column; only the cross term is recomputed per position,
/// because nothing in ops/reduce.hpp slides a split. The full argument, and
/// what it does and does not predict about the speedup, is under "THE
/// SLIDING FORM" at the top of the file.
/// @note **Windows CLIP at the frame edge** (the promise 2) where the
/// reference's box filter replicates. See "THE BORDER" above for exactly
/// which pixels that can move.
/// @note **TERNARY PLANES ONLY, and this overload cannot check it** -- a
/// `BinMatConstView` carries no plane count, so an N-bit level's planes
/// compile here and give the LSB plane's response. Prefer the container
/// spelling. ops/covariance.hpp promise 1 has the measured example.
/// @note Never throws; no allocation; no scratch beyond two accumulators.
template <typename WordType>
inline void cornerMinEigenVal(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                              BinMatConstView<WordType> signX, BinMatConstView<WordType> signY,
                              int blockSize, ResponseMap dst) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(dst.width == magX.width && dst.height == magX.height,
                 "corner: the response map must have the planes' dimensions");
    BINCV_ASSERT(blockSize > 0, "corner: blockSize must be positive");

    if (magX.width == 0 || magX.height == 0) return;

    BINCV_ASSERT(dst.data != nullptr, "corner: a non-empty response map needs a non-null pointer");
    BINCV_ASSERT(dst.stride >= dst.width || dst.height <= 1,
                 "corner: multi-row map needs a stride covering a whole row");

    // AT blockSize 3 THE ROW FORM WRITES THIS SAME MAP, BIT FOR BIT, FROM BIT-SLICED
    // BOX SUMS -- measured 2.3x to 2.6x faster than the sliding sweep below at
    // 640x480, over 307200 response pixels of which none differ. Above 3 the sweep
    // wins: 5 through 9 measure as a tie and 11 upward favour it, so the dispatch
    // sits at the one size where the difference is not inside the noise. It is also
    // the size every pipeline here runs.
    if (blockSize == 3) {
        for (size_t y = 0; y < magX.height; ++y) {
            cornerMinEigenValRow<WordType>(magX, magY, signX, signY, blockSize,
                                           static_cast<int>(y), dst.row(y));
        }
        return;
    }

    const int width = static_cast<int>(magX.width);
    const int height = static_cast<int>(magX.height);
    const int off = blockSize / 2;

    // COLUMN-MAJOR, because SlidingWindowCount slides downward and a row-major
    // sweep would need one accumulator per column -- caller-owned scratch this
    // operation does not take. Two accumulators, rebuilt per column, is the price.
    for (int x = 0; x < width; ++x) {
        SlidingWindowCount<WordType> xxSlide(magX, Rect(x - off, -off, blockSize, blockSize));
        SlidingWindowCount<WordType> yySlide(magY, Rect(x - off, -off, blockSize, blockSize));

        for (int y = 0; y < height; ++y) {
            // The one number with no incremental form: `magX & magY` split by
            // `signX ^ signY`, recomputed per position through the four-argument
            // form -- the one that needs no selector plane.
            const SplitCount xy = countAndSplit<WordType>(magX, magY, signX, signY,
                                                          impl::blockWindow(x, y, blockSize));
            dst.row(static_cast<size_t>(y))[static_cast<size_t>(x)] = impl::minEigenValue(
                static_cast<long long>(xxSlide.count()), static_cast<long long>(yySlide.count()),
                xy.crossTerm());
            xxSlide.slideDown();
            yySlide.slideDown();
        }
    }
}

/// @brief The container spelling of cornerMinEigenVal. **API TIER 2.**
/// @param dx Horizontal ternary derivative -- what `derivativeX` writes at level 0.
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @note **Ternary only.** `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an N-bit
/// level is "no matching function" here rather than a silently wrong map.
/// @note A thin naming of the view form: the container knows which plane is
/// magnitude and which is sign, and the kernel does not have to.
template <typename WordType>
inline void cornerMinEigenVal(const TernaryMat<WordType>& dx, const TernaryMat<WordType>& dy,
                              int blockSize, ResponseMap dst) {
    cornerMinEigenVal<WordType>(dx.constMagnitude(0), dy.constMagnitude(0), dx.constSign(),
                                dy.constSign(), blockSize, dst);
}

// ---------------------------------------------------------------------------
// STAGE 2 -- the selection
// ---------------------------------------------------------------------------

namespace impl {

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

/// @brief The selection, over whichever pixels `admit` admits. **INTERNAL.**
/// @note One body, two instantiations: the mask is resolved once at the call
/// rather than tested per pixel through a branch that is uniform anyway.
template <typename Admit>
inline CornerResult selectGoodFeaturesWith(ConstResponseMap response, const Admit& admit,
                                           const GoodFeaturesParams& params, Corner* corners,
                                           size_t capacity);

} // namespace impl

/// @brief The quality threshold, 3x3 non-maximum suppression and minimum-distance
/// spacing filter `cv::goodFeaturesToTrack` performs, over an existing
/// response map. **API TIER 2.**
/// @param response The map, typically from cornerMinEigenVal. Read only.
/// @param params Quality level, minimum distance and corner cap. `blockSize` is
/// unused here -- it belongs to the map, which is already computed.
/// @param corners Caller-owned output array. **It is also the candidate buffer**;
/// see the capacity contract below.
/// @param capacity Number of `Corner`s `corners` can hold.
/// @return `{count, candidatesRanked, candidatesTruncated}`. The first `count`
/// entries of `corners` are the selected corners, strongest first.
///
/// @note **THE CAPACITY CONTRACT, WHICH IS NOT `maxCorners`.** `capacity` bounds
/// the NMS survivors this call can RANK, not the corners it returns. The
/// result equals the reference's exactly when `capacity` is at least the
/// number of survivors -- whose worst case is `(width-2)*(height-2)`, since
/// every interior pixel of an all-equal map is a 3x3 maximum. When capacity
/// is smaller, the `capacity` strongest survivors are ranked, the rest are
/// dropped, and `candidatesTruncated` is set: the returned `count` is then a
/// LOWER BOUND on the reference's, because a dropped survivor might have
/// been accepted by the spacing filter after the ranked ones ran out. The
/// flag is honest at `capacity == 0` too: a zero-length buffer holds no
/// survivor, so it reports truncation whenever the map has one, and only a
/// map with no survivor at all gives `{0, 0, false}`.
/// **Sizing `capacity` to `maxCorners` is the mistake this note exists to
/// prevent** -- 200 candidates out of 5000 fill the spacing filter's first
/// few slots and then run out. The reference pays an unbounded
/// `std::vector<const float*>` for the same thing; this operation takes the
/// caller's buffer instead, because a kernel does not allocate.
/// @note **The order of the four steps IS the specification.** Threshold, then
/// NMS, then rank, then spacing -- gftt.cpp's order. Swapping NMS and the
/// spacing filter changes which corners survive; the case that pins it is at
/// the top of this file and in `Corner.SelectionOrder_PinsNmsBeforeDistance`.
/// @note **The outermost row and column can never be corners.** The reference's
/// candidate scan runs `[1, height-1) x [1, width-1)` -- so does this one,
/// which is also why the map's border deviation from the reference cannot
/// reach the output.
/// @note Ties in response are broken by DESCENDING raster position, which is what
/// gftt.cpp's `greaterThanPtr` does on pointers into a contiguous map. See
/// "TIES ARE THE REFERENCE'S ORDER" at the top of this file.
/// @note No allocation: an in-place bounded heap, an in-place `std::sort`, and an
/// in-place compaction. Never throws.
inline CornerResult selectGoodFeatures(ConstResponseMap response,
                                       const GoodFeaturesParams& params, Corner* corners,
                                       size_t capacity) {
    return impl::selectGoodFeaturesWith(response, impl::AdmitAll{}, params, corners, capacity);
}

/// @brief The same selection, restricted to the pixels a mask admits. **API TIER 2**
/// -- `cv::goodFeaturesToTrack`'s `mask` argument, over an existing response map.
/// @tparam WordType The mask's word type.
/// @param response The map, typically from cornerMinEigenVal. Read only.
/// @param mask One bit per pixel, the response map's dimensions; a SET bit admits its
/// pixel. **An empty mask admits everything**, which is what a defaulted
/// `cv::noArray()` does.
/// @param params Quality level, minimum distance and corner cap.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. The capacity contract above applies unchanged.
/// @return `{count, candidatesRanked, candidatesTruncated}`.
///
/// @note **THE MASK GATES CANDIDATES AND THE QUALITY THRESHOLD, NOT THE SUPPRESSION.**
/// That is `cv::goodFeaturesToTrack`'s behaviour and it is not an accident of it:
/// `minMaxLoc` takes the mask, so the threshold is a fraction of the strongest
/// ADMITTED response; the 3x3 dilate does not, so a masked-out pixel still
/// suppresses an admitted neighbour it dominates. Zeroing the masked pixels of
/// the map instead gets the first right and the second wrong, and the two
/// differ at every mask boundary.
/// @note **A mask is a binary image, so here it is one bit per pixel** -- 38400 B at
/// 640x480, against the 307200 B `CV_8U` mask OpenCV takes for the same thing.
/// @note **This is not how you avoid re-detecting on top of live tracks.** Those are
/// not a property of this frame's response map; `bincv::spaceCandidates` is that
/// operation, and a VIO frontend needs both.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult selectGoodFeatures(ConstResponseMap response, BinMatConstView<WordType> mask,
                                       const GoodFeaturesParams& params, Corner* corners,
                                       size_t capacity) {
    if (mask.empty()) {
        return impl::selectGoodFeaturesWith(response, impl::AdmitAll{}, params, corners, capacity);
    }
    BINCV_ASSERT(mask.width == response.width && mask.height == response.height,
                 "corner: the mask must have the response map's dimensions");
    return impl::selectGoodFeaturesWith(response, impl::AdmitMasked<WordType>{mask}, params,
                                        corners, capacity);
}

namespace impl {

template <typename Admit>
inline CornerResult selectGoodFeaturesWith(ConstResponseMap response, const Admit& admit,
                                           const GoodFeaturesParams& params, Corner* corners,
                                           size_t capacity) {
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    CornerResult out;
    // NOT `|| capacity == 0`. A caller passing 0 still gets an honest
    // `candidatesTruncated`, because "the buffer could not hold every NMS
    // survivor" is true of a zero-length buffer whenever a survivor exists -- and
    // that flag is the only way a caller learns the answer is a restriction of the
    // reference's. The scan below returns as soon as it finds the first survivor.
    if (response.empty()) return out;
    BINCV_ASSERT(response.stride >= response.width || response.height <= 1,
                 "corner: multi-row map needs a stride covering a whole row");

    const int width = static_cast<int>(response.width);
    const int height = static_cast<int>(response.height);

    // 1. maxVal over the WHOLE map, border included -- cv::minMaxLoc's region, and
    // over the ADMITTED pixels of it, because cv::minMaxLoc takes the mask too. With
    // no mask every pixel is admitted and this is the plain maximum.
    // The mask-free path is split out, and the split is a MEASURED fix, not
    // tidiness: with the admit test inside, the per-pixel branch leaves the
    // compiler nothing to vectorize at all, and the equivalent pass in the
    // streaming form is then 29% of a whole detection on the reference device.
    // `Admit` is a compile-time type, so the no-mask specialization resolves at
    // instantiation, not per pixel. Splitting the loop was NOT enough on its
    // own -- see THE RUNNING MAXIMUM on why `rowMax` reduces bit patterns
    // rather than floats.
    float maxVal = 0.0f;
    bool admittedAny = false;
    if constexpr (std::is_same_v<Admit, AdmitAll>) {
        for (int y = 0; y < height; ++y) {
            const float* r = response.row(static_cast<size_t>(y));
            const float m = impl::rowMax(r, static_cast<size_t>(width));
            maxVal = m > maxVal ? m : maxVal;
        }
        admittedAny = true;
    } else {
        for (int y = 0; y < height; ++y) {
            const float* r = response.row(static_cast<size_t>(y));
            for (int x = 0; x < width; ++x) {
                if (!admit(x, y)) continue;
                const float v = r[static_cast<size_t>(x)];
                if (!admittedAny || v > maxVal) {
                    maxVal = v;
                    admittedAny = true;
                }
            }
        }
    }
    // A mask that admits nothing leaves no pixel that could become a candidate, so
    // there is nothing for the threshold to be a fraction OF and nothing to rank.
    if (!admittedAny) return out;

    // 2. The THRESH_TOZERO cut, in the reference's own arithmetic: the product is
    // formed in double (cv::threshold takes a double) and narrowed to float
    // (cv::threshold narrows for a CV_32F source), and the comparison is
    // STRICTLY greater. A map that is everywhere zero gives maxVal == 0, thr ==
    // 0, and no survivor -- which is the blank-frame case, and is why no
    // special case for it exists.
    const float threshold = static_cast<float>(static_cast<double>(maxVal) * params.qualityLevel);

    // 3. NMS, fused with the threshold. `dilate` + `val == tmp[x]` on the
    // THRESHOLDED map is exactly "val > threshold and val is the maximum of its
    // 3x3 neighbourhood in the RAW map": a neighbour at or below the threshold
    // is zeroed and cannot exceed val, which is itself above the threshold. So
    // the reference's second frame-sized float buffer is not needed and is not
    // taken.
    size_t ranked = 0;
    // The pool is appended in raster order and stays that way until the buffer
    // fills and the heap starts evicting. The rank below is cheaper when it
    // holds -- see THE RANK above -- so it is tracked rather than assumed.
    bool rasterOrdered = true;
    for (int y = 1; y + 1 < height; ++y) {
        const float* prev = response.row(static_cast<size_t>(y - 1));
        const float* cur = response.row(static_cast<size_t>(y));
        const float* next = response.row(static_cast<size_t>(y + 1));
        for (int x = 1; x + 1 < width; ++x) {
            const float val = cur[static_cast<size_t>(x)];
            if (!(val > threshold)) continue;
            bool isMax = true;
            for (int dx = -1; dx <= 1 && isMax; ++dx) {
                const size_t c = static_cast<size_t>(x + dx);
                if (prev[c] > val || cur[c] > val || next[c] > val) isMax = false;
            }
            if (!isMax) continue;
            // AFTER the suppression, not before it: a masked-out neighbour still
            // suppresses, which is what the dilate in the reference does.
            if (!admit(x, y)) continue;

            Corner candidate;
            candidate.x = x;
            candidate.y = y;
            candidate.response = val;

            if (ranked < capacity) {
                // Appended, not pushed. The heap exists only to bound the
                // retained set to `capacity`, so until the buffer is full it
                // orders nothing that is not re-sorted below anyway -- and this
                // loop runs once per NMS survivor, 9852 times on the real
                // frame. It is heapified once, at the moment it first matters.
                corners[ranked++] = candidate;
                if (ranked == capacity) {
                    std::make_heap(corners, corners + ranked, impl::CornerStronger());
                }
            } else {
                // Full: the buffer is a max-heap under CornerStronger, and
                // CornerStronger is the SORT order -- "less" means "stronger" --
                // so the heap's maximum, `corners[0]`, is the WEAKEST retained
                // candidate. That is the one to evict, and the test below is
                // exactly "does this candidate beat the weakest we kept".
                //
                // THE COMPARATOR MUST BE THE SORT'S OWN, NOT ITS REVERSE. A heap
                // built with the reverse order puts the STRONGEST at the root, and
                // the eviction test then fires only for a new global maximum --
                // which discards the previous maximum and leaves the buffer
                // holding the first-scanned survivors instead of the strongest
                // ones. `Corner.CapacityContract` pins the prefix property that
                // catches that, not merely `corners[0]`.
                out.candidatesTruncated = true;
                if (capacity == 0) {
                    // Nothing can ever be ranked, so nothing further can change.
                    // The flag is still the honest answer: survivors exist and this
                    // call could hold none of them.
                    out.candidatesRanked = 0;
                    return out;
                }
                rasterOrdered = false;
                if (impl::CornerStronger()(candidate, corners[0])) {
                    std::pop_heap(corners, corners + ranked, impl::CornerStronger());
                    corners[ranked - 1] = candidate;
                    std::push_heap(corners, corners + ranked, impl::CornerStronger());
                }
            }
        }
    }
    out.candidatesRanked = ranked;
    if (ranked == 0) return out;

    // 4a. Rank. Neither arm allocates: the counting passes scatter into the
    // caller's own slack and `std::sort` is in place. `std::stable_sort` would
    // allocate, which is why the comparator is a TOTAL order instead.
    impl::rankCandidates(corners, ranked, capacity, rasterOrdered);

    // 4b. The greedy spacing filter, compacting accepted corners to the front. The
    // write index never passes the read index, so the compaction is safe in
    // place. Exhaustive rather than gridded: see "The grid is not needed for
    // the answer" at the top of the file.
    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    size_t kept = 0;
    if (params.minDistance >= 1.0) {
        kept = impl::spacingFilter(corners, ranked, params.minDistance, limit);
    } else {
        // gftt.cpp's `else` branch: no spacing at all, just the strongest
        // `maxCorners`. Already sorted and already in place.
        kept = (ranked < limit) ? ranked : limit;
    }
    out.count = kept;
    return out;
}

} // namespace impl

// ---------------------------------------------------------------------------
// STAGE 3 -- the whole operation
// ---------------------------------------------------------------------------

/// @brief `goodFeaturesToTrack` over a binarized ternary derivative pair: the
/// response map, then the selection. **API TIER 2** -- the same role and
/// call shape as `cv::goodFeaturesToTrack`, with the reference pipeline's
/// BINARIZED numerics. **Not bit-exact against OpenCV.**
/// @tparam WordType The containers' word type.
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param params Defaults are the reference pipeline's four values.
/// @param scratch Caller-owned response map with the derivatives' dimensions. It
/// is written, then read. **This is the operation's whole memory cost**:
/// 4 bytes per pixel, 1228800 B at 640x480 -- eight times the four
/// one-bit planes it reads, and the reason it is the caller's to place,
/// reuse across frames, or point at a pool. **If the map itself is not
/// wanted, `goodFeaturesToTrackStreaming` returns the same corners over a
/// three-row ring** -- 7680 B, and measurably faster at `blockSize` 3.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **Read selectGoodFeatures' capacity
/// contract**: this is not `maxCorners`.
/// @return `{count, candidatesRanked, candidatesTruncated}`.
///
/// @note **Ternary only** -- `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an
/// N-bit pyramid level does not match this overload (the promise 1).
/// @param mask Optional, one bit per pixel, the derivatives' dimensions; a SET bit
/// admits its pixel. **Empty admits everything**, which is what a defaulted
/// `cv::noArray()` does. It gates candidates and the quality threshold but
/// not the suppression -- see `selectGoodFeatures`' masked overload, which
/// spells out why those three are not the same choice.
/// @note **IF WHAT YOU WANTED THE MASK FOR WAS TO AVOID DETECTING ON TOP OF TRACKS
/// YOU ARE ALREADY FOLLOWING, THAT IS `ops/occupancy.hpp`, NOT A MASK HERE.**
/// This operation's spacing filter spaces a detection's corners against EACH
/// OTHER -- `cv::goodFeaturesToTrack`'s job and all of it -- and the previous
/// frame's tracks are not among its inputs and cannot be, because they are not
/// a property of the response map. `bincv::spaceCandidates(corners, count,
/// live, liveCount, radius, freeSlots)` is the second half, and every VIO
/// frontend needs both. It exists because this library's own example had
/// written that loop by hand.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrack(const TernaryMat<WordType>& dx,
                                        const TernaryMat<WordType>& dy,
                                        const GoodFeaturesParams& params, ResponseMap scratch,
                                        Corner* corners, size_t capacity,
                                        BinMatConstView<WordType> mask = {}) {
    cornerMinEigenVal<WordType>(dx, dy, params.blockSize, scratch);
    return selectGoodFeatures<WordType>(ConstResponseMap(scratch), mask, params, corners,
                                        capacity);
}


// ---------------------------------------------------------------------------
// STAGE 4 -- THE STREAMING SHAPE 
//
// WHY A SECOND SHAPE EXISTS AT ALL, AND WHAT IT IS NOT
//
// The whole VIO frontend's peak working set at 640x480 measured
// 1721568 B, of which the `float` response map above is 1228800 B -- 71.4%,
// more than every other stage combined, at 4 BYTES per pixel where every image
// plane in the pipeline is one or two BITS. The streaming form keeps only the
// three rows the 3x3 NMS reads and never materializes the frame-sized map.
//
// It is NOT a replacement. `cornerMinEigenVal` + `selectGoodFeatures` stay,
// because a caller who wants to select twice over one map, or to hand the map
// to something else, still needs the map. That pair makes the map caller-provided rather than deciding for the
// caller; the fused entry point below adds the other shape beside it.
//
// THE HARD PART: THE SELECTION IS NOT LOCAL, AND A THREE-ROW RING GIVES NONE OF
// THAT FOR FREE
//
// Two properties of `goodFeaturesToTrack` are GLOBAL, and both are load-bearing:
//
// * the quality threshold is `qualityLevel * the maximum over the WHOLE map`,
// border included -- which is not known until the last row is evaluated;
// * the greedy spacing filter needs the survivors ordered across the whole
// frame, under CornerStronger's exact tie rule.
//
// The obvious repair is a second pass -- evaluate every response once to find the
// maximum, then again to threshold and suppress. THAT IS NOT WHAT THIS DOES, and
// the reason is an exact argument rather than an approximation:
//
// 1. **The threshold is a pure POST-FILTER over the raw 3x3 maxima.** The
// selection above already rests on this -- it fuses the threshold into the
// NMS scan precisely because a thresholded neighbour can never beat an
// above-threshold center. So the candidate set is
// `{raw 3x3 maxima} filtered by response > threshold`, and the filter can be
// applied last instead of first.
// 2. **The set the caller's buffer must hold is a TOP-K, and the threshold only
// removes the WEAK end.** Let `A` be the raw 3x3 maxima and
// `S = {a in A : a.response > threshold}`. `CornerStronger` orders on
// response first, so `S` is UPWARD CLOSED in `A`: anything stronger than a
// member of `S` is itself in `S`. For an up-set,
// `topK(A) intersect S == topK(S)` when `|S| > K`, and `== S` when
// `|S| <= K`. **So keeping the K strongest RAW maxima and thresholding
// afterwards yields exactly the candidate set the frame-map form ranks** --
// not a similar one. `K` is the caller's `capacity`, the same buffer the
// frame-map form already uses, so the carry for the global sort is ZERO
// EXTRA BYTES.
// 3. **`candidatesTruncated` survives the same way, from ONE float.** The flag
// means `|S| > capacity`. Let `D = A \ topK(A)` be the discarded maxima. If
// some `d` in `D` is above the threshold then every retained candidate is at
// least as strong, hence also above it, so `|S| >= capacity + 1`; and if
// none is, then `S` is contained in the retained set, so `|S| <= capacity`.
// Therefore `truncated == (max response over D > threshold)` -- exactly, and
// it costs one running `float`.
// 4. **The plateau problem is handled by a RUNNING threshold, and the prune is
// provably answer-preserving.** Un-thresholded, every pixel of a flat plateau
// is a 3x3 maximum, and a zero plateau is most of an edge map -- so feeding
// the heap every raw maximum would be `(w-2)*(h-2)` heap operations. The
// running maximum is monotone non-decreasing, `x -> float(double(x)*q)` is
// monotone for `q > 0`, so the running threshold NEVER EXCEEDS the final one
// and anything it rejects is permanently below the final threshold, i.e. not
// in `S`. Removing non-members of `S` from `A` changes neither
// `topK(A) intersect S` nor the discarded-maximum test in item 3, because
// both arguments only ever used `S`'s up-set property inside whatever `A`
// is. **So the prune is a speed device with no effect on the answer**, which
// is why it can be as aggressive as the running maximum allows.
//
// The result is ONE evaluation per pixel, one pass, a three-row ring, and 16 B of
// scalar carry on top of the candidate array the frame-map form already owns --
// a running maximum, a running retained count and the strongest discarded
// response. Only the last of those three has no counterpart in the frame-map
// form; all three are counted in the footprint table anyway, because
// every byte of carry comes off the saving. `Corner.Streaming_*` proves the
// equality element for element rather than asserting this argument.
//
// WHAT IT COSTS AND WHAT IT SAVES -- MEASURED, ON THE REFERENCE DEVICE
//
// Reference device (a Raspberry Pi 4, aarch64), 640x480, `uint32_t`, `blockSize`
// 3 (the reference pipeline's own value), ten launches, taken at `6d74d57` (on
// `main` as `8729e05`):
//
// form whole detector corner peak pipeline peak
// frame map 25.36 ns/px 1333848 B 1721568 B
// streaming 24.10 ns/px 112744 B 500464 B
// 1.05x 11.8x 3.44x
//
// The streaming form is the faster AND much smaller of the two at the reference
// pipeline's block size (1.18x on the time ratio on x86-64). The peaks are the
// ones the selection stages leave unchanged: the rank uses the caller's own
// slack, the spacing filter and the prefilter add no buffer. The reason a
// one-pass form over a ring is not slower than the frame map is the traversal:
// a ring FORCES a row-major sweep, and the column-major sliding sweep is itself
// slower than row-major recomputation at `blockSize` 3 (the table at the top
// of this file), so the streaming form collects that discount before paying
// for anything.
//
// It costs where the sliding accumulator earns its keep, which is LARGE blocks
// -- and NOT at the same block size in the two benchmarked word types. This
// sweep was taken before the selection stages were optimized, so its
// `blockSize` 3 column is stale (1.05x today, above) and the crossover has not
// been re-taken; T is the streaming form's time over the frame map's:
//
// blockSize 3 7 15 31 crossover
// T, uint32_t 0.77 0.92 1.00 1.08 between 15 and 31
// T, uint64_t 0.77 0.93 1.03 1.13 between 7 and 15
//
// A `uint32_t` caller running blockSize 31 and wanting the last 8%, or a
// `uint64_t` caller at 15 or above wanting the last 3-13%, should take the
// frame-map form -- and will usually want the map anyway.
//
// A two-pass shape -- evaluate every response once for the maximum, then again
// to threshold and suppress, over the same three-row ring -- measured 1.71x the
// one-pass form's time for the same peak. Nothing ships two implementations of
// one answer, and the second pass buys nothing.
// ---------------------------------------------------------------------------

/// @brief Rows the streaming form's ring must have. **API TIER 3.**
/// @note THREE, whatever `blockSize` is. The suppression `goodFeaturesToTrack`
/// performs is a 3x3 `dilate` (gftt.cpp step 3) and does not grow with the
/// covariance window: the window that grows with `blockSize` is read out of
/// the BIT planes, which the streaming form does not stream.
constexpr size_t kResponseRingRows = 3;

namespace impl {

// ===========================================================================
// THE BLOCKSIZE-3 FAST PATH: 3x3 BOX SUMS, BIT-SLICED.
//
// The per-pixel form below issues one `clipRegion` and ~12 popcounts PER PIXEL,
// over a window three bits wide in a word of 32 or 64. Sweeping `blockSize`
// 3/5/7/9 and fitting `T = A + B*bs^2` measured **A ~ 12.1 ms against B*9 ~ 2.3 ms
// at 640x480** -- nine times the window work costs 2.29x, so the kernel was **84%
// per-pixel addressing** and only 16% window work. Vectorizing the popcounts would
// therefore have been worth about 1.2x; this is the other 84%.
//
// Every quantity the response needs is a 3x3 BOX SUM OF A BIT-PLANE:
//
// xx = sum over the window of magX
// yy = sum over the window of magY
// crossTerm = sum(magX & magY & ~sel) - sum(magX & magY & sel), sel = sX ^ sY
//
// and a box sum of bits is word-parallel. Horizontally `a(x-1) + a(x) + a(x+1)` is
// ONE FULL ADDER into two planes (0..3); vertically three of those sum into four
// planes (0..9, and 3+3+3 = 9 fits exactly). So a whole word of pixels is summed
// at once. This is the bit-sliced box-sum technique and the same shape
// `pyrDown`'s `boxSum4` already uses; it was simply never applied here, to the
// largest kernel in the pipeline.
//
// **EXACT, NOT APPROXIMATE, AND THE BORDER IS WHERE THAT IS EARNED.** A clipped
// window counts only pixels inside the frame. Here a row outside the frame is a
// null pointer and therefore a ZERO plane; a bit shifted in from a word that does
// not exist is 0, so the `x-1` term vanishes at x = 0 and the `x+1` term at the
// right edge; and bits past `width` in the trailing word are zero by the padding
// invariant. The
// three counts are the same EXACT INTEGERS the per-pixel form produces, and
// `minEigenValue` turns the same integers into the same `float` -- so the response
// map is bit-identical and therefore so are the corners, their order and their
// count. tests/test_corner.cpp holds that.
//
// Measured on the reference device (a Raspberry Pi 4), 752x480 real frame, the
// whole response map: **per-pixel 37.93 ms, bit-sliced 7.890 ms (4.81x), with
// the sparsity skip 5.430 ms (6.98x)**. Taken before the bounds tests were
// hoisted out of the word loop and the empty-pixel-group skip was added, so both
// ratios understate the shipped kernel's gap.
// ===========================================================================

/// @brief `h = L + C + R` for one bit-plane: one full adder, two output planes.
/// @note BINCV_HOST_DEVICE. Five words in registers and no memory traversal, so
/// the CUDA backend's blockSize-3 kernel calls this rather than carrying a
/// device twin. The full adder is where the box sum is EXACT; a transcription
/// that dropped one of the three majority terms would still produce a
/// plausible response map.
template <typename WordType>
BINCV_HOST_DEVICE inline void boxHorizontal3(WordType l, WordType c, WordType r, WordType& h0,
                                             WordType& h1) {
    h0 = static_cast<WordType>(l ^ c ^ r);
    h1 = static_cast<WordType>((l & c) | (c & r) | (l & r));
}

/// @brief Sum three 2-bit numbers into four planes (0..9).
/// @note BINCV_HOST_DEVICE, for `boxHorizontal3`'s reason.
template <typename WordType>
BINCV_HOST_DEVICE inline void boxVertical3(const WordType (&a)[2], const WordType (&b)[2],
                                           const WordType (&c)[2], WordType (&out)[4]) {
    const WordType s0 = static_cast<WordType>(a[0] ^ b[0]);
    const WordType k0 = static_cast<WordType>(a[0] & b[0]);
    const WordType s1 = static_cast<WordType>(a[1] ^ b[1] ^ k0);
    const WordType k1 = static_cast<WordType>((a[1] & b[1]) | (b[1] & k0) | (a[1] & k0));
    out[0] = static_cast<WordType>(s0 ^ c[0]);
    const WordType m0 = static_cast<WordType>(s0 & c[0]);
    out[1] = static_cast<WordType>(s1 ^ c[1] ^ m0);
    const WordType m1 = static_cast<WordType>((s1 & c[1]) | (c[1] & m0) | (s1 & m0));
    out[2] = static_cast<WordType>(k1 ^ m1);
    out[3] = static_cast<WordType>(k1 & m1);
}

/// @brief The 0..9 value carried by four bit-planes at bit `bit`.
/// @note BINCV_HOST_DEVICE, for `boxHorizontal3`'s reason. The device kernel
/// extracts per bit rather than through the host's 8x8 transpose -- a CPU
/// device for turning per-bit gathers into byte moves, with nothing to
/// transpose on a machine whose shift is one instruction -- but the VALUE it
/// extracts comes from here.
template <typename WordType>
BINCV_HOST_DEVICE inline long long boxValueAt(const WordType (&p)[4], size_t bit) {
    const WordType m = static_cast<WordType>(static_cast<WordType>(1) << bit);
    return static_cast<long long>(((p[0] & m) != 0 ? 1 : 0) + ((p[1] & m) != 0 ? 2 : 0) +
                                  ((p[2] & m) != 0 ? 4 : 0) + ((p[3] & m) != 0 ? 8 : 0));
}

/// @brief A word of `row`, or 0 when the row or the index does not exist.
/// @note BINCV_HOST_DEVICE. A pointer and two indices, no traversal -- and the
/// "does not exist reads as zero" rule is where a CLIPPED window becomes exact
/// rather than approximate, so the device kernel calls this rather than
/// restating the guard.
template <typename WordType>
BINCV_HOST_DEVICE inline WordType boxWordAt(const WordType* row, size_t words, long long w) {
    if (row == nullptr || w < 0 || static_cast<size_t>(w) >= words) return 0;
    return row[static_cast<size_t>(w)];
}

// ---------------------------------------------------------------------------
// WHY THE WORD BODY IS A TEMPLATE AND NOT A LOOP
//
// `boxWordAt` reads a word that may not exist -- an out-of-frame row is a null
// pointer and a column past either end of the row has no word -- and returning
// zero for both is what makes the clipped window EXACT rather than approximate.
// The sweep asks it 54 times per word: 18 for the sparsity test and 36 for the
// four planes at three columns. On the 752x480 real frame that guard alone was
// 9.3% of a whole detection by instruction count, and it costs a second time by
// standing between the sparsity test and the load that re-reads the same words,
// where it blocks the common subexpression.
//
// It only ever fires on the frame's first and last ROW and each row's first and
// last WORD. So the body is compiled twice from one source: once guarded, for
// those edges, and once with the guard dropped where the caller has already
// established every read is in range. Two rows of 480 and two words of 24 take
// the guarded arm; everything else takes the other.
// ---------------------------------------------------------------------------

/// @brief One word of the bit-sliced `blockSize == 3` sweep. **INTERNAL.**
/// @tparam Bounded Whether the reads need `boxWordAt`'s guard. `false` requires
/// that all three rows exist AND that `w` has a word on each side of it --
/// the caller establishes both, and getting it wrong reads out of bounds.
/// @note The two instantiations are the same arithmetic on the same words. Only
/// the addressing differs, so the response is bit-identical between them.
/// @param groups Where the sweep's group skip compiles it in: told which eight-pixel
/// groups may be non-zero.
template <typename WordType, bool Bounded
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValWordSliced(const WordType* const (&mxr)[3],
                                        const WordType* const (&myr)[3],
                                        const WordType* const (&sxr)[3],
                                        const WordType* const (&syr)[3], size_t words, size_t w,
                                        size_t lo, size_t hi, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                        , const Groups& groups = Groups{}
#endif
                                        ) {
    constexpr size_t kBits = bitsPerWord<WordType>();
    const auto at = [words](const WordType* row, long long ww) -> WordType {
        if constexpr (Bounded) {
            return boxWordAt<WordType>(row, words, ww);
        } else {
            (void)words;
            return row[static_cast<size_t>(ww)];
        }
    };

    // THE SPARSITY SKIP. A word's outputs depend on source columns
    // [kBits*w - 1, kBits*w + kBits], which live in words w-1, w and w+1. If
    // `magX | magY` is zero across all three in all three rows, every box sum
    // is zero, so minEig is exactly 0 for a whole word of pixels and no sqrt is
    // taken. Measured skip rate on the reference pipeline's own content:
    // 22-39% of words, and it is worth 1.45x on top of the reformulation.
    // It is data-dependent by nature -- a dense frame skips nothing.
    WordType any = 0;
    for (size_t i = 0; i < 3; ++i) {
        for (long long d = -1; d <= 1; ++d) {
            const long long ww = static_cast<long long>(w) + d;
            any = static_cast<WordType>(any | at(mxr[i], ww) | at(myr[i], ww));
        }
    }
    if (any == 0) {
        for (size_t x = lo; x < hi; ++x) dstRow[x] = 0.0f;
        return;
    }

    WordType hA[3][2], hB[3][2], hP[3][2], hN[3][2];
    for (size_t i = 0; i < 3; ++i) {
        WordType ca = 0, cb = 0, cp = 0, cn = 0;
        WordType pa = 0, pb = 0, pp = 0, pn = 0;
        WordType na = 0, nb = 0, np = 0, nn = 0;
        auto load = [&](long long ww, WordType& oa, WordType& ob, WordType& op, WordType& on) {
            const WordType a = at(mxr[i], ww);
            const WordType b = at(myr[i], ww);
            const WordType sel = static_cast<WordType>(at(sxr[i], ww) ^ at(syr[i], ww));
            const WordType both = static_cast<WordType>(a & b);
            oa = a;
            ob = b;
            on = static_cast<WordType>(both & sel);
            op = static_cast<WordType>(both ^ on);
        };
        load(static_cast<long long>(w), ca, cb, cp, cn);
        load(static_cast<long long>(w) - 1, pa, pb, pp, pn);
        load(static_cast<long long>(w) + 1, na, nb, np, nn);
        // Pixel x lives at bit x % kBits, so column x-1 is one bit lower: a LEFT
        // shift brings it to x, pulling in the previous word's top bit.
        auto sl = [kBits](WordType cur, WordType prev) {
            return static_cast<WordType>((cur << 1) | (prev >> (kBits - 1)));
        };
        auto sr = [kBits](WordType cur, WordType next) {
            return static_cast<WordType>((cur >> 1) | (next << (kBits - 1)));
        };
        boxHorizontal3<WordType>(sl(ca, pa), ca, sr(ca, na), hA[i][0], hA[i][1]);
        boxHorizontal3<WordType>(sl(cb, pb), cb, sr(cb, nb), hB[i][0], hB[i][1]);
        boxHorizontal3<WordType>(sl(cp, pp), cp, sr(cp, np), hP[i][0], hP[i][1]);
        boxHorizontal3<WordType>(sl(cn, pn), cn, sr(cn, nn), hN[i][0], hN[i][1]);
    }

    WordType vA[4], vB[4], vP[4], vN[4];
    boxVertical3<WordType>(hA[0], hA[1], hA[2], vA);
    boxVertical3<WordType>(hB[0], hB[1], hB[2], vB);
    boxVertical3<WordType>(hP[0], hP[1], hP[2], vP);
    boxVertical3<WordType>(hN[0], hN[1], hN[2], vN);

    // The word survived the sparsity skip, but most of its PIXELS can still be
    // empty -- a word is 32 or 64 columns and an edge crosses a few of them.
    // A pixel is zero exactly when its bit is clear in all sixteen count
    // planes, so one OR of the planes says which pixels have anything at all,
    // and a group of eight with nothing in it skips the gather and the
    // transpose rather than being gathered, transposed and then found empty
    // one pixel at a time.
    WordType anyPix = 0;
    for (size_t pp = 0; pp < 4; ++pp) {
        anyPix = static_cast<WordType>(anyPix | vA[pp] | vB[pp] | vP[pp] | vN[pp]);
    }

    // Eight pixels per step through the 8x8 bit transpose, not one bit test
    // per (pixel, plane): a loop reading the planes a bit at a time spends
    // 38% of the whole sweep in the per-pixel gathers on the reference device.
    // vA and vB ride one transpose (nibble each), vP and vN the other, so a
    // byte comes out holding a pixel's two values.
#if BINCV_CORNER_ROOT_TABLE
    const bool rootTable = cornerRootTableEnabled();
    const bool responseTable = rootTable && cornerResponseTableEnabled();
#endif
    for (size_t x0 = lo; x0 < hi; x0 += 8) {
        const unsigned b8 = static_cast<unsigned>(x0 - lo);
        const size_t span = hi - x0 < 8 ? hi - x0 : 8;
        if (((anyPix >> b8) & WordType{0xFF}) == 0) {
            for (size_t j = 0; j < span; ++j) dstRow[x0 + j] = 0.0f;
            continue;
        }
#if BINCV_CORNER_GROUP_SKIP
        groups.mark(x0);
#endif
        uint64_t gAB = 0, gPN = 0;
        for (size_t pp = 0; pp < 4; ++pp) {
            gAB |= static_cast<uint64_t>((vA[pp] >> b8) & WordType{0xFF}) << (8 * pp);
            gAB |= static_cast<uint64_t>((vB[pp] >> b8) & WordType{0xFF}) << (8 * (pp + 4));
            gPN |= static_cast<uint64_t>((vP[pp] >> b8) & WordType{0xFF}) << (8 * pp);
            gPN |= static_cast<uint64_t>((vN[pp] >> b8) & WordType{0xFF}) << (8 * (pp + 4));
        }
        const uint64_t tAB = transpose8x8(gAB);
        const uint64_t tPN = transpose8x8(gPN);
        for (size_t j = 0; j < span; ++j) {
            const unsigned ab = static_cast<unsigned>((tAB >> (8 * j)) & 0xFFu);
            const unsigned pn = static_cast<unsigned>((tPN >> (8 * j)) & 0xFFu);
            // A pixel with every count zero is exactly 0 -- the word skip
            // above catches empty WORDS, and on edge-sparse content most
            // pixels of a surviving word are still empty. Same integers,
            // no sqrt.
            if ((ab | pn) == 0u) {
                dstRow[x0 + j] = 0.0f;
                continue;
            }
#if BINCV_CORNER_ROOT_TABLE
            if (responseTable) {
                const unsigned pos = pn & 0xFu, neg = pn >> 4;
                dstRow[x0 + j] = kCornerResponse3x3.v[ab & 0xFu][ab >> 4]
                                                     [pos > neg ? pos - neg : neg - pos];
                continue;
            }
            if (rootTable) {
                dstRow[x0 + j] = minEigenValue3x3(
                    static_cast<int>(ab & 0xFu), static_cast<int>(ab >> 4),
                    static_cast<int>(pn & 0xFu) - static_cast<int>(pn >> 4));
                continue;
            }
#endif
            dstRow[x0 + j] = minEigenValue(
                static_cast<long long>(ab & 0xFu), static_cast<long long>(ab >> 4),
                static_cast<long long>(pn & 0xFu) - static_cast<long long>(pn >> 4));
        }
    }
}

/// @brief `cornerMinEigenValRowSliced` over the three rows it reads, given as pointers
/// -- row y - 1, y and y + 1 of each plane, null where the row is outside the frame --
/// so a caller that holds only those rows computes the same response row. **INTERNAL.**
/// `rowsPresent` says that none is null.
/// Where the group skip compiles it in, `groups` is told which eight-pixel groups may be
/// non-zero.
template <typename WordType
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValRowSlicedRows(const WordType* const (&mxr)[3],
                                           const WordType* const (&myr)[3],
                                           const WordType* const (&sxr)[3],
                                           const WordType* const (&syr)[3], size_t width,
                                           bool rowsPresent, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                           , const Groups& groups = Groups{}
#endif
                                           ) {
    constexpr size_t kBits = bitsPerWord<WordType>();
    const size_t words = minRowWords<WordType>(width);
#if BINCV_CORNER_GROUP_SKIP
    groups.clear(width);
#endif
    for (size_t w = 0; w < words; ++w) {
        const size_t lo = w * kBits;
        const size_t hi = (lo + kBits < width) ? (lo + kBits) : width;
#if BINCV_CORNER_GROUP_SKIP
        if (rowsPresent && w > 0 && w + 1 < words) {
            cornerMinEigenValWordSliced<WordType, false>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                         dstRow, groups);
        } else {
            cornerMinEigenValWordSliced<WordType, true>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                        dstRow, groups);
        }
#else
        if (rowsPresent && w > 0 && w + 1 < words) {
            cornerMinEigenValWordSliced<WordType, false>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                         dstRow);
        } else {
            cornerMinEigenValWordSliced<WordType, true>(mxr, myr, sxr, syr, words, w, lo, hi,
                                                        dstRow);
        }
#endif
    }
}

/// @brief One row of `cornerMinEigenVal` at `blockSize == 3`, bit-sliced.
/// @note Bit-identical to the per-pixel form; see the section comment above.
template <typename WordType
#if BINCV_CORNER_GROUP_SKIP
          , typename Groups = GroupBits
#endif
          >
inline void cornerMinEigenValRowSliced(BinMatConstView<WordType> magX,
                                       BinMatConstView<WordType> magY,
                                       BinMatConstView<WordType> signX,
                                       BinMatConstView<WordType> signY, size_t y, float* dstRow
#if BINCV_CORNER_GROUP_SKIP
                                       , const Groups& groups = Groups{}
#endif
                                       ) {
    const size_t width = magX.width;
    const size_t height = magX.height;

    const WordType* mxr[3];
    const WordType* myr[3];
    const WordType* sxr[3];
    const WordType* syr[3];
    for (int k = -1; k <= 1; ++k) {
        const long long r = static_cast<long long>(y) + k;
        const bool ok = r >= 0 && r < static_cast<long long>(height);
        const size_t i = static_cast<size_t>(k + 1);
        mxr[i] = ok ? magX.row(static_cast<size_t>(r)) : nullptr;
        myr[i] = ok ? magY.row(static_cast<size_t>(r)) : nullptr;
        sxr[i] = ok ? signX.row(static_cast<size_t>(r)) : nullptr;
        syr[i] = ok ? signY.row(static_cast<size_t>(r)) : nullptr;
    }
    // Every row this one reads exists, so no read can be a null plane. The
    // word test is per word, below -- together they are the precondition the
    // unguarded body is compiled against.
    const bool rowsPresent = y > 0 && y + 1 < height;
#if BINCV_CORNER_GROUP_SKIP
    cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width, rowsPresent, dstRow,
                                             groups);
#else
    cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width, rowsPresent, dstRow);
#endif
}

} // namespace impl

/// @brief One ROW of the minimum-eigenvalue response map. **API TIER 2** -- the
/// same numbers `cornerMinEigenVal` writes into row `y`, bit for bit.
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`; set is NEGATIVE.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param blockSize Side of the square covariance window, >= 1.
/// @param y Row of the frame to evaluate, in `[0, height)`.
/// @param dstRow Caller-owned array of at least `magX.width` floats.
///
/// @note **The building block a caller streams with**, and the one the rolling
/// form below uses. A caller with a camera and no megabyte can size a
/// `kResponseRingRows`-row buffer and drive this directly.
/// @note **Row-major, and therefore RECOMPUTED rather than slid.** Nothing in
/// ops/reduce.hpp slides SIDEWAYS, and the downward accumulator
/// `cornerMinEigenVal` uses would need one instance per column -- a
/// `width`-long scratch array, which is exactly the carry the streaming form
/// is held to count. One fused `countCovariance` per pixel needs none, and
/// that recomputation measured FASTER than the sliding form at `blockSize` 3.
/// It is slower at 15 and 31; the measured crossover is in the block-size
/// table above. At `blockSize` 3 the bit-sliced form replaces both.
/// @note **Bit-identical to `cornerMinEigenVal`'s row `y`, not merely close.**
/// Both feed `impl::minEigenValue` the same exact integers -- the sums are
/// popcounts and cannot differ between a slid and a recomputed traversal.
/// `Corner.Streaming_RowMatchesFrameMap_*` compares every pixel.
/// @note Windows CLIP at the frame edge (promise 2), as above.
/// @note Never throws; allocates nothing; no scratch at all.
template <typename WordType>
inline void cornerMinEigenValRow(BinMatConstView<WordType> magX, BinMatConstView<WordType> magY,
                                 BinMatConstView<WordType> signX, BinMatConstView<WordType> signY,
                                 int blockSize, int y, float* dstRow) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(blockSize > 0, "corner: blockSize must be positive");
    if (magX.width == 0 || magX.height == 0) return;
    BINCV_ASSERT(dstRow != nullptr, "corner: a non-empty row needs a non-null destination");
    BINCV_ASSERT(y >= 0 && y < static_cast<int>(magX.height),
                 "corner: the row index must be inside the frame");

    // blockSize 3 is the reference pipeline's value and the case the bit-sliced
    // box sums above cover. Other block sizes keep the per-pixel form: the fast
    // path serves the shipped configuration and the general one stays for the
    // rest.
    if (blockSize == 3) {
        impl::cornerMinEigenValRowSliced<WordType>(magX, magY, signX, signY,
                                                   static_cast<size_t>(y), dstRow);
        return;
    }

    const int width = static_cast<int>(magX.width);
    for (int x = 0; x < width; ++x) {
        // The fused four-popcount form: one traversal, no scratch, no
        // selector plane. The sliding form's `countAndSplit` + two slid row counts
        // produce the same three integers by a different route.
        const CovarianceCount c = countCovariance<WordType>(magX, magY, signX, signY,
                                                            impl::blockWindow(x, y, blockSize));
        dstRow[static_cast<size_t>(x)] =
            impl::minEigenValue(static_cast<long long>(c.xx), static_cast<long long>(c.yy),
                                c.crossTerm());
    }
}

namespace impl {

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
#if defined(BINCV_CORNERNMS_SIMD)
        if (impl::hasCornerSimd()) {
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

}  // namespace impl

/// @brief `goodFeaturesToTrack` over a THREE-ROW ring instead of a frame-sized
/// response map. **API TIER 2**, and **bit-for-bit the same corners** as
/// the frame-map spelling above.
/// @tparam WordType The views' word type.
/// @param magX Magnitude plane of the x-derivative -- `dx.constMagnitude(0)`.
/// @param magY Magnitude plane of the y-derivative -- `dy.constMagnitude(0)`.
/// @param signX Sign plane of the x-derivative -- `dx.constSign`.
/// @param signY Sign plane of the y-derivative -- `dy.constSign`.
/// @param params Defaults are the reference pipeline's four values.
/// @param ring Caller-owned scratch: `magX.width` wide, **at least
/// `kResponseRingRows` rows**, any stride covering a row. 7680 B at
/// 640 px against the frame map's 1228800 B. Written, then read; nothing
/// is read from it first, and its contents on return are unspecified.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **The capacity contract on
/// selectGoodFeatures applies UNCHANGED**, including which counts are
/// exact and when `candidatesTruncated` is set.
/// @return `{count, candidatesRanked, candidatesTruncated}` -- the same triple,
/// with the same corners in the same order, as
/// `goodFeaturesToTrack(dx, dy, params, frameMap, corners, capacity)`.
///
/// @note **EQUALITY IS THE CONTRACT, NOT A RESEMBLANCE.** Same count, same
/// coordinates, same order, same triple, on every frame -- ties included,
/// which is where a changed traversal order would show. Why that is exact
/// rather than approximate is the four-item argument in the section
/// comment above; `Corner.Streaming_*` proves it by comparing the full
/// arrays at four word types, six block sizes, several frame sizes and
/// capacities that truncate.
/// @note **One pass, not two.** The global maximum is carried as a running
/// maximum and the threshold applied after the last row; the candidate
/// heap is a top-K over RAW 3x3 maxima, which the threshold then filters.
/// See the section comment for why that is the same answer.
/// @note **The whole extra carry is ONE `float`** (the strongest discarded
/// candidate, which is what `candidatesTruncated` is computed from). No
/// per-column accumulator, no second candidate array, no carried
/// derivative rows -- so the true peak is `3 * width * 4` bytes plus the
/// candidate array the frame-map form already owns.
/// @param mask Optional, one bit per pixel, the derivative planes' dimensions; a
/// SET bit admits its pixel, and **empty admits everything**. It gates
/// candidates and the quality threshold but not the suppression -- the rule
/// `selectGoodFeatures`' masked overload spells out -- and the seed row's
/// running maximum is gated the same way, so the two forms agree under a
/// mask exactly as they do without one.
/// @note **TERNARY PLANES ONLY, and this overload cannot check it** -- a
/// `BinMatConstView` carries no plane count. Prefer the container
/// spelling.
/// @note Never throws; allocates nothing; the ring is the caller's.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(BinMatConstView<WordType> magX,
                                                 BinMatConstView<WordType> magY,
                                                 BinMatConstView<WordType> signX,
                                                 BinMatConstView<WordType> signY,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, Corner* corners,
                                                 size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(params.blockSize > 0, "corner: blockSize must be positive");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    CornerResult out;
    if (magX.width == 0 || magX.height == 0) return out;

    BINCV_ASSERT(ring.data != nullptr, "corner: the streaming form needs a non-null ring");
    BINCV_ASSERT(ring.width == magX.width, "corner: the ring must be as wide as the frame");
    BINCV_ASSERT(ring.height >= kResponseRingRows,
                 "corner: the ring needs kResponseRingRows rows -- three, at every blockSize");
    BINCV_ASSERT(ring.stride >= ring.width, "corner: the ring's stride must cover a whole row");
    BINCV_ASSERT(mask.empty() || (mask.width == magX.width && mask.height == magX.height),
                 "corner: the mask must have the derivative planes' dimensions");

    const bool masked = !mask.empty();
    // The whole carry, beside the caller's two buffers: the number of retained
    // candidates and the strongest response this call THREW AWAY. The second is
    // what `candidatesTruncated` is reconstructed from -- see item 3 of the
    // section comment. -1 is below every possible threshold, since a response is
    // never negative (PRECISION, at the top of this file).
    size_t retained = 0;
    float maxDiscarded = -1.0f;
    // See the frame-map form: raster order survives until the heap evicts.
    bool rasterOrdered = true;

    const float runningMax = impl::sweepCornerCandidates<WordType>(
        magX, magY, signX, signY, params, ring, mask, [&](int x, int cy, float val) {
            Corner candidate;
            candidate.x = x;
            candidate.y = cy;
            candidate.response = val;

            if (retained < capacity) {
                corners[retained++] = candidate;
                if (retained == capacity) {
                    std::make_heap(corners, corners + retained, impl::CornerStronger());
                }
                return;
            }
            if (capacity == 0) {
                if (val > maxDiscarded) maxDiscarded = val;
                return;
            }
            rasterOrdered = false;
            if (impl::CornerStronger()(candidate, corners[0])) {
                if (corners[0].response > maxDiscarded) maxDiscarded = corners[0].response;
                std::pop_heap(corners, corners + retained, impl::CornerStronger());
                corners[retained - 1] = candidate;
                std::push_heap(corners, corners + retained, impl::CornerStronger());
            } else if (val > maxDiscarded) {
                maxDiscarded = val;
            }
        });

    if (masked && runningMax == -1.0f) return out;

    // The threshold, now that the last row has been seen. Formed exactly as
    // selectGoodFeatures forms it -- product in `double`, narrowed to `float`,
    // strictly-greater comparison -- because equality of the two forms is
    // equality of this number first.
    const float threshold =
        static_cast<float>(static_cast<double>(runningMax) * params.qualityLevel);

    // The post-filter of item 1, compacting in place. What survives is exactly
    // `topK(A) intersect S`, which item 2 shows is the frame-map form's ranked set.
    size_t ranked = 0;
    for (size_t i = 0; i < retained; ++i) {
        if (corners[i].response > threshold) corners[ranked++] = corners[i];
    }
    out.candidatesRanked = ranked;
    out.candidatesTruncated = (maxDiscarded > threshold);  // item 3
    if (ranked == 0) return out;

    // From here the stages are selectGoodFeatures' 4a and 4b, on the same array
    // in the same order with the same limit. The threshold pass above only
    // compacted, so a raster-ordered pool is raster-ordered still.
    impl::rankCandidates(corners, ranked, capacity, rasterOrdered);

    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    size_t kept = 0;
    if (params.minDistance >= 1.0) {
        kept = impl::spacingFilter(corners, ranked, params.minDistance, limit);
    } else {
        kept = (ranked < limit) ? ranked : limit;
    }
    out.count = kept;
    return out;
}

namespace impl {

/// @brief `CornerStronger` over pool entries: the same total order, on the same
/// values. **INTERNAL.**
struct CandidateStronger {
    bool operator()(const CornerCandidate& a, const CornerCandidate& b) const {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        // Little-endian, the eight bytes ARE the key: the response's bits on top,
        // then y, then x, which is exactly the order below -- one 64-bit compare
        // where that is three, and the heap and the sort make little else.
        static_assert(sizeof(CornerCandidate) == 8 && offsetof(CornerCandidate, x) == 0 &&
                          offsetof(CornerCandidate, y) == 2 &&
                          offsetof(CornerCandidate, response) == 4,
                      "the candidate's bytes must be its ordering key");
        uint64_t ka, kb;
        std::memcpy(&ka, &a, sizeof(ka));
        std::memcpy(&kb, &b, sizeof(kb));
        return ka > kb;
#else
        uint32_t ra, rb;
        std::memcpy(&ra, &a.response, sizeof(ra));
        std::memcpy(&rb, &b.response, sizeof(rb));
        if (ra != rb) return ra > rb;
        if (a.y != b.y) return a.y > b.y;
        return a.x > b.x;
#endif
    }
};

}  // namespace impl

namespace impl {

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

/// @brief The bounded-pool selection, over whatever produces the frame's response rows.
/// **INTERNAL.** `sweep(onCandidate)` runs one whole sweep -- `sweepCornerResponses`
/// with the caller's row source -- and returns its maximum; it is run again for each
/// pass the spacing walk needs. `masked` says a mask restricted the sweep.
template <typename Sweep>
inline CornerResult selectWithBoundedPool(size_t width, size_t height,
                                          const GoodFeaturesParams& params, ResponseMap ring,
                                          bool masked, Sweep&& sweep, CornerCandidate* pool,
                                          size_t poolCapacity, Corner* corners, size_t capacity) {
    static_cast<void>(ring);  // read only by the assert below, which a release build drops
    CornerResult out;
    out.passes = 0;
    if (width == 0 || height == 0) return out;
    BINCV_ASSERT(ring.data != nullptr && ring.width == width &&
                     ring.height >= kResponseRingRows && ring.stride >= ring.width,
                 "corner: the ring must be three rows of the frame's width");

    const size_t limit = (params.maxCorners > 0)
                             ? std::min(capacity, static_cast<size_t>(params.maxCorners))
                             : capacity;
    const bool spaced = params.minDistance >= 1.0;
    // The spacing filter's integer bounds, as `impl::spacingFilter` derives them.
    long long limitSq = 0, band = 0;
    if (spaced) {
        const double sq = params.minDistance * params.minDistance;
        constexpr double kCap = 4.0e18;
        limitSq = (sq >= kCap) ? static_cast<long long>(kCap) : static_cast<long long>(std::ceil(sq));
        band = static_cast<long long>(std::sqrt(static_cast<double>(limitSq)));
        if (band < 0) band = 0;
        while (band > 0 && band * band >= limitSq) --band;
        while ((band + 1) * (band + 1) < limitSq) ++band;
    }

    const impl::CandidateStronger stronger;
    float threshold = 0.0f;
    bool haveBoundary = false;
    CornerCandidate boundary;
    size_t kept = 0;  // corners[0, kept) is the walk's accepted set, in ROW order

    for (;;) {
        ++out.passes;
        size_t retained = 0;
        float maxDiscarded = -1.0f;
        const float runningMax = sweep([&](int x, int cy, float val) {
                CornerCandidate c;
                c.x = static_cast<uint16_t>(x);
                c.y = static_cast<uint16_t>(cy);
                c.response = val;
                // After the first pass, only candidates strictly weaker than every
                // one already walked, and above the threshold the first pass fixed.
                if (haveBoundary && (!(val > threshold) || !stronger(boundary, c))) return;
                if (retained < poolCapacity) {
                    pool[retained++] = c;
                    if (retained == poolCapacity) std::make_heap(pool, pool + retained, stronger);
                    return;
                }
                if (stronger(c, pool[0])) {
                    if (pool[0].response > maxDiscarded) maxDiscarded = pool[0].response;
                    std::pop_heap(pool, pool + retained, stronger);
                    pool[retained - 1] = c;
                    std::push_heap(pool, pool + retained, stronger);
                } else if (val > maxDiscarded) {
                    maxDiscarded = val;
                }
            });
        if (out.passes == 1) {
            if (masked && runningMax == -1.0f) return out;
            threshold = static_cast<float>(static_cast<double>(runningMax) * params.qualityLevel);
        }

        size_t ranked = 0;
        for (size_t i = 0; i < retained; ++i) {
            if (pool[i].response > threshold) pool[ranked++] = pool[i];
        }
        out.candidatesRanked += ranked;
        if (ranked == 0) break;
        std::sort(pool, pool + ranked, stronger);

        // The greedy walk, continued: the accepted set is held in row order so the
        // corners that could conflict are one contiguous run (impl::spacingFilter
        // explains the bounds).
        for (size_t i = 0; i < ranked && kept < limit; ++i) {
            const long long cy = static_cast<long long>(pool[i].y);
            const long long cx = static_cast<long long>(pool[i].x);
            size_t lo = 0;
            if (spaced) {
                size_t hi = kept;
                while (lo < hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (static_cast<long long>(corners[mid].y) < cy - band) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                bool good = true;
                for (size_t j = lo; j < kept; ++j) {
                    const long long dy = static_cast<long long>(corners[j].y) - cy;
                    if (dy > band) break;
                    const long long dx = static_cast<long long>(corners[j].x) - cx;
                    if (dx > band || dx < -band) continue;
                    if (dx * dx + dy * dy < limitSq) {
                        good = false;
                        break;
                    }
                }
                if (!good) continue;
            }
            size_t ip = lo, ihi = kept;
            while (ip < ihi) {
                const size_t mid = ip + (ihi - ip) / 2;
                if (static_cast<long long>(corners[mid].y) <= cy) {
                    ip = mid + 1;
                } else {
                    ihi = mid;
                }
            }
            if (ip < kept) std::memmove(corners + ip + 1, corners + ip, (kept - ip) * sizeof(Corner));
            corners[ip].x = static_cast<int>(pool[i].x);
            corners[ip].y = static_cast<int>(pool[i].y);
            corners[ip].response = pool[i].response;
            ++kept;
        }
        // Done when the walk filled its limit, or when nothing it has not walked is
        // left above the threshold.
        if (kept >= limit || !(maxDiscarded > threshold)) break;
        boundary = pool[ranked - 1];
        haveBoundary = true;
    }

    std::sort(corners, corners + kept, impl::CornerStronger());
    out.count = kept;
    return out;
}

} // namespace impl

/// @brief `goodFeaturesToTrackStreaming` in memory the CALLER bounds, with the same
/// corners an unbounded pool would give. **API TIER 2** -- `cv::goodFeaturesToTrack`'s
/// selection.
///
/// **WHY A SECOND FORM.** The selection ranks every local maximum above the quality
/// threshold and walks them strongest first, keeping one when no kept corner is
/// within `minDistance`, until `maxCorners` are kept. How deep that walk goes is a
/// property of the image: on the reference sequence at 752x480 it runs through
/// 3,000 to 23,000 candidates, because most detections end with fewer than
/// `maxCorners` corners and so exhaust the candidates. The one-pool form holds them
/// all or truncates -- and a truncated pool changes the answer. This form takes a
/// pool of any size and SWEEPS AGAIN when the walk outruns it: each pass keeps the
/// strongest candidates strictly weaker than every one already walked, ranks them
/// and continues the same walk. The corners are those of an unbounded pool, in the
/// same order; a smaller pool costs a response sweep per pass instead of memory.
///
/// @param pool The candidate pool, `poolCapacity` entries, the caller's; at least 1.
/// @param corners Where the kept corners go, strongest first; `capacity` entries.
/// At most `min(capacity, maxCorners)` are kept, as in the other forms.
/// @note `candidatesRanked` counts every candidate walked, over all passes;
/// `candidatesTruncated` is always false; `passes` says how many sweeps it took.
/// @note **TERNARY PLANES ONLY**, as the view form above.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(BinMatConstView<WordType> magX,
                                                 BinMatConstView<WordType> magY,
                                                 BinMatConstView<WordType> signX,
                                                 BinMatConstView<WordType> signY,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, CornerCandidate* pool,
                                                 size_t poolCapacity, Corner* corners,
                                                 size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    BINCV_ASSERT(magX.width == magY.width && magX.height == magY.height &&
                     magX.width == signX.width && magX.height == signX.height &&
                     magX.width == signY.width && magX.height == signY.height,
                 "corner: the four derivative planes must have the same dimensions");
    BINCV_ASSERT(magX.width <= 65535 && magX.height <= 65535,
                 "corner: a pool entry holds a position in 16 bits");
    BINCV_ASSERT(params.blockSize > 0, "corner: blockSize must be positive");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(pool != nullptr && poolCapacity > 0, "corner: the pool needs at least one entry");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");

    return impl::selectWithBoundedPool(
        magX.width, magX.height, params, ring, !mask.empty(),
        [&](auto&& onCandidate) {
            return impl::sweepCornerCandidates<WordType>(magX, magY, signX, signY, params, ring,
                                                         mask, onCandidate);
        },
        pool, poolCapacity, corners, capacity);
}

/// @brief The image a detection takes its gradient from, and the border the gradient is
/// taken with -- `derivativeX` and `derivativeY`'s, defaulting as they do. **API TIER 3.**
/// @note One bit only. The response is the ternary gradient's, which reads one magnitude
/// plane; an N-bit image's gradient has N, and a detector handed one would rank corners
/// by the least significant of them -- a number, and not a corner response.
template <size_t N, typename WordType>
struct GradientSource {
    static_assert(N == 1, "GradientSource: detection derives a ternary gradient, so the "
                          "image must be one bit");
    BinMatConstView<WordType> planes[N];   ///< the image's planes, least significant first
    BorderType border = BORDER_REFLECT_101;
    bool borderValue = false;              ///< BORDER_CONSTANT's fill
};

/// @brief Words of scratch the on-demand detector needs at this width: three rows of
/// both derivatives, `N + 1` planes each. **API TIER 3.**
template <size_t N, typename WordType>
constexpr size_t gradientRowWords(size_t width) {
    constexpr size_t kBits = impl::bitsPerWord<WordType>();
    return kResponseRingRows * 2 * (N + 1) * ((width + kBits - 1) / kBits);
}

/// @brief `goodFeaturesToTrackStreaming` in a bounded pool, deriving the gradient as it
/// sweeps instead of reading stored derivative planes. **API TIER 2** -- the corners
/// the stored form returns from `derivativeX`/`derivativeY` of the same image with the
/// same border, bit for bit.
/// @param src The image, and the derivative's border.
/// @param gradientRows Caller scratch of at least `gradientRowWords<N, WordType>(width)`
/// words: the three derivative rows the 3x3 window reads, made as the sweep reaches
/// them, so the derivative planes are never held -- at 752x480, 1,152 bytes where the
/// two level-0 planes are 90,240.
/// @note blockSize 3 only, the reference value and the bit-sliced response's. Any
/// other returns no corners (and asserts in a checked build).
/// @note Each sweep derives the frame's gradient again, so a detection the pool makes
/// sweep twice derives it twice; the stored form reads its planes twice instead.
template <size_t N, typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(const GradientSource<N, WordType>& src,
                                                 const GoodFeaturesParams& params,
                                                 ResponseMap ring, WordType* gradientRows,
                                                 size_t gradientRowWordsAvailable,
                                                 CornerCandidate* pool, size_t poolCapacity,
                                                 Corner* corners, size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    const size_t width = src.planes[0].width;
    const size_t height = src.planes[0].height;
    BINCV_ASSERT(params.blockSize == 3,
                 "corner: the on-demand gradient serves blockSize 3, the bit-sliced response");
    BINCV_ASSERT(width <= 65535 && height <= 65535,
                 "corner: a pool entry holds a position in 16 bits");
    BINCV_ASSERT(params.qualityLevel > 0.0, "corner: qualityLevel must be positive");
    BINCV_ASSERT(params.minDistance >= 0.0, "corner: minDistance must not be negative");
    BINCV_ASSERT(pool != nullptr && poolCapacity > 0, "corner: the pool needs at least one entry");
    BINCV_ASSERT(corners != nullptr || capacity == 0,
                 "corner: a non-zero capacity needs a non-null corner array");
    BINCV_ASSERT((gradientRows != nullptr &&
                  gradientRowWordsAvailable >= gradientRowWords<N, WordType>(width)),
                 "corner: the gradient scratch must hold gradientRowWords(width) words");
    static_cast<void>(gradientRowWordsAvailable);
    if (params.blockSize != 3) {
        CornerResult none;
        none.passes = 0;
        return none;
    }

    const size_t words = impl::minRowWords<WordType>(width);
    const ptrdiff_t leftSrc = impl::borderIndex(static_cast<ptrdiff_t>(-1), width, src.border);
    const ptrdiff_t rightSrc =
        impl::borderIndex(static_cast<ptrdiff_t>(width), width, src.border);
    // Slot s, axis a (0 = x), plane p (N = the sign): one row of `words` words each.
    const auto rowOf = [&](size_t slot, size_t axis, size_t plane) {
        return gradientRows + ((slot * 2 + axis) * (N + 1) + plane) * words;
    };
    size_t derived = 0;  // derivative rows made in this sweep
    const auto derive = [&](size_t r) {
        const size_t slot = r % kResponseRingRows;
        const WordType* srcRow[N];
        const WordType* rowA[N];
        const WordType* rowB[N];
        WordType* magX[N];
        WordType* magY[N];
        const ptrdiff_t ya = impl::borderIndex(static_cast<ptrdiff_t>(r) + 1, height, src.border);
        const ptrdiff_t yb = impl::borderIndex(static_cast<ptrdiff_t>(r) - 1, height, src.border);
        for (size_t p = 0; p < N; ++p) {
            srcRow[p] = src.planes[p].row(r);
            rowA[p] = ya >= 0 ? src.planes[p].row(static_cast<size_t>(ya)) : nullptr;
            rowB[p] = yb >= 0 ? src.planes[p].row(static_cast<size_t>(yb)) : nullptr;
            magX[p] = rowOf(slot, 0, p);
            magY[p] = rowOf(slot, 1, p);
        }
        impl::gradientRow<N, WordType>(srcRow, rowA, rowB, width, leftSrc, rightSrc,
                                       src.borderValue, magX, rowOf(slot, 0, N), magY,
                                       rowOf(slot, 1, N));
    };
    // Response row y reads derivative rows y - 1 .. y + 1, which the sweep reaches in
    // order: each row is made once per sweep, when the response first needs it.
#if BINCV_CORNER_GROUP_SKIP
    const auto rowAt = [&](int yi, float* dst, const auto&... groups) {
#else
    const auto rowAt = [&](int yi, float* dst) {
#endif
        const size_t y = static_cast<size_t>(yi);
        const size_t need = y + 1 < height ? y + 1 : height - 1;
        while (derived <= need) derive(derived++);
        const WordType* mxr[3];
        const WordType* myr[3];
        const WordType* sxr[3];
        const WordType* syr[3];
        for (size_t k = 0; k < 3; ++k) {
            const bool ok = y + k >= 1 && y + k - 1 < height;
            const size_t slot = ok ? (y + k - 1) % kResponseRingRows : 0;
            mxr[k] = ok ? rowOf(slot, 0, 0) : nullptr;
            myr[k] = ok ? rowOf(slot, 1, 0) : nullptr;
            sxr[k] = ok ? rowOf(slot, 0, N) : nullptr;
            syr[k] = ok ? rowOf(slot, 1, N) : nullptr;
        }
#if BINCV_CORNER_GROUP_SKIP
        impl::cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width,
                                                       y > 0 && y + 1 < height, dst, groups...);
#else
        impl::cornerMinEigenValRowSlicedRows<WordType>(mxr, myr, sxr, syr, width,
                                                       y > 0 && y + 1 < height, dst);
#endif
    };
    return impl::selectWithBoundedPool(
        width, height, params, ring, !mask.empty(),
        [&](auto&& onCandidate) {
            derived = 0;
            return impl::sweepCornerResponses<WordType>(width, height, params, ring, mask, rowAt,
                                                        onCandidate);
        },
        pool, poolCapacity, corners, capacity);
}

/// @brief The container spelling of the streaming form. **API TIER 2.**
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param ring Caller-owned scratch, `dx.cols` wide and at least
/// `kResponseRingRows` rows.
/// @note **Ternary only** -- `TernaryMat<W>` is `SignedQuantMat<1, W>`, so an
/// N-bit pyramid level does not match this overload, exactly as it does not
/// match `goodFeaturesToTrack`.
/// @note Never throws; allocates nothing.
template <typename WordType>
inline CornerResult goodFeaturesToTrackStreaming(const TernaryMat<WordType>& dx,
                                                 const TernaryMat<WordType>& dy,
                                                 const GoodFeaturesParams& params, ResponseMap ring,
                                                 Corner* corners, size_t capacity,
                                                 BinMatConstView<WordType> mask = {}) {
    return goodFeaturesToTrackStreaming<WordType>(dx.constMagnitude(0), dy.constMagnitude(0),
                                                  dx.constSign(), dy.constSign(), params, ring,
                                                  corners, capacity, mask);
}

/// @brief `goodFeaturesToTrack` with `cv::goodFeaturesToTrack`'s shape: no caller
/// scratch. **API TIER 2.**
/// @tparam WordType The containers' word type.
/// @param dx Horizontal ternary derivative (ops/derivative.hpp, level 0).
/// @param dy Vertical ternary derivative, with `dx`'s dimensions.
/// @param params Quality level, minimum distance, corner cap and block size.
/// @param corners Caller-owned output array, also the candidate buffer.
/// @param capacity Entries in `corners`. **Read selectGoodFeatures' capacity
/// contract**: this is not `maxCorners`.
/// @param mask Optional, one bit per pixel; a SET bit admits its pixel. Empty admits
/// everything.
/// @return `{count, candidatesRanked, candidatesTruncated, allocationFailed}`, the same
/// corners in the same order as either scratch-taking spelling.
///
/// @note **THIS IS ONE OF THE TWO ENTRY POINTS IN THE LIBRARY THAT ALLOCATE** (the
/// other is `findEssentialMat`'s no-scratch overload in ops/essential.hpp),
/// and it is here so that a hosted caller porting from OpenCV does not have to
/// learn what a response ring is to make one call. It takes a three-row ring
/// -- 7680 B at 640 px, not the frame-sized map -- and releases it before
/// returning.
/// @note **IT IS A WRAPPER, NOT A SECOND IMPLEMENTATION.** It forwards to
/// `goodFeaturesToTrackStreaming`, which is the kernel. Nothing here is duplicated,
/// which is the property that stops the two from drifting apart.
/// @note **A TARGET WITH NO HEAP NEVER INSTANTIATES IT.** This is a template, so a
/// build that does not call it does not emit it, and the rest of the header keeps
/// the library's rule that a kernel does not allocate. On such a target, call
/// `goodFeaturesToTrackStreaming` and own the ring.
/// @note **Allocation failure is a RETURN VALUE, not a throw.** The library builds with
/// exceptions disabled, so this uses `new (std::nothrow)` and reports
/// `allocationFailed`; a caller cannot check for a failed allocation in advance,
/// which is what makes it a return value under this library's error policy.
template <typename WordType>
inline CornerResult goodFeaturesToTrack(const TernaryMat<WordType>& dx,
                                        const TernaryMat<WordType>& dy,
                                        const GoodFeaturesParams& params, Corner* corners,
                                        size_t capacity, BinMatConstView<WordType> mask = {}) {
    CornerResult out;
    const BinMatConstView<WordType> plane = dx.constMagnitude(0);
    if (plane.width == 0 || plane.height == 0) return out;

    float* ring = new (std::nothrow) float[kResponseRingRows * plane.width];
    if (ring == nullptr) {
        out.allocationFailed = true;
        return out;
    }
    const ResponseMap ringView{ring, plane.width, kResponseRingRows, plane.width};
    out = goodFeaturesToTrackStreaming<WordType>(dx, dy, params, ringView, corners, capacity,
                                                 mask);
    delete[] ring;
    return out;
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
