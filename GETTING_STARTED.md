# Getting started

binCV is header-only and needs a C++17 compiler. **The library itself never uses
OpenCV** — every `#include <opencv2/...>` in `include/` sits behind
`BINCV_WITH_OPENCV`. OpenCV buys you `cv::Mat` interop, the tests that check Tier 1
operations against it, and the benchmarks that compare against it.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run the tests:

```bash
cd build && ctest --output-on-failure
```

Building without it — the core-only configuration an embedded target uses:

```bash
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DBINCV_USE_OPENCV=OFF
```

### Options

| Option | Default | Effect |
|---|---|---|
| `BINCV_USE_OPENCV` | ON | Interop, the interop tests, and the OpenCV-comparison benchmarks |
| `BINCV_BUILD_TESTS` | ON | Build the suites and register them with ctest |
| `BINCV_BUILD_BENCHMARKS` | ON | Benchmarks. The binCV-versus-binCV ones build without OpenCV; the comparisons are skipped without it |
| `BINCV_BUILD_EMBEDDED` | OFF | The bare-metal targets under `targets/`. Needs an arm-none-eabi cross build — see `cmake/toolchain-cortex-m7.cmake` |
| `BINCV_X86_POPCNT` | ON | Build with `-mpopcnt`. Every published x86-64 figure has it on; off builds and runs, about 3.75× slower on the tracking pipeline (see `CMakeLists.txt`) |
| `BINCV_USE_GTEST` | AUTO | The test backend: a system GoogleTest if one is found, else a fetch from GitHub at configure time. `OFF` uses the built-in dependency-free harness, which is what an offline or `-fno-exceptions` build wants |
| `BINCV_WERROR` | OFF | Warnings fatal. The verify gate turns it on |
| `BINCV_CUDA` | OFF | The CUDA backend under `backends/cuda/` — see [backends/cuda/README.md](backends/cuda/README.md) |

## Benchmark

One operation against its OpenCV counterpart, in the OpenCV configuration (the
`*_opencv_benchmark` binaries and `fill_benchmark` need it; the binCV-only ones build in
every configuration):

```bash
./build/benchmark/logic_benchmark          # bitwise logic against cv::bitwise_*
./build/benchmark/fill_benchmark --width 640 --height 480 \
    --iterations 100 --dtype binary --sparsity 0.5
```

`./scripts/run_all_benchmarks.sh` runs every benchmark once into a directory you name.

**Always benchmark a Release build**, and read the rules below on the comparison
denominator before quoting a ratio.

**One run is one draw.** The spread a benchmark prints bounds the noise *inside* that
process; what a launch pays once is constant within it and invisible to it. Take a figure
as a sweep of launches instead, and let the tool say how far the host can actually see:

```bash
./scripts/run_launches.sh -n 30 ./build/benchmark/corner_opencv_benchmark   # -g locks the governor
./scripts/aggregate_launches.py corner_opencv_benchmark-x86_64-launches.log --ladder
```

On the reference device the two agree closely and this is a formality. On a desktop it is
not: the same ratio has scattered 66% across sixty launches while every launch reported ~5%.
**Every x86-64 figure in [docs/reports/](docs/reports/README.md) is taken this way** — a
median of thirty launches with a bootstrap interval — and a single-launch x86 number is not
published there.

## Use it in your project

With CMake — **do this rather than adding the include path by hand:**

```cmake
add_subdirectory(path/to/bincv)
target_link_libraries(your_target PRIVATE bincv_core)
```

The ISA flags that select the fast paths ride on the `bincv_core` target. Adding
the `include/` directory to your include path alone gives you a correct library that is
several times slower, with no warning — the vector kernels produce identical results, so
nothing looks wrong.

**Log this once at start-up and you will never wonder:**

```cpp
#include "bincv/core/simd.hpp"
std::printf("%s\n", bincv::simdStatusString());
// binCV SIMD: NEON=yes DSP=n/a AVX2=n/a popcount=hardware (fast paths active)
```

## First program

Threshold a grayscale frame straight into bit-planes — no OpenCV, no 8-bit intermediate:

```cpp
#include <cstdio>
#include <vector>
#include "bincv/ops/edge.hpp"
#include "bincv/ops/reduce.hpp"

int main() {
    const size_t w = 640, h = 480;
    std::vector<uint8_t> gray(w * h);            // your camera's bytes

    bincv::BinMat<uint32_t> edges(w, h);         // 38 400 B, not 307 200
    bincv::edgeThreshold(gray.data(), w, h, /*stride=*/w, edges.view(), uint8_t{17});

    std::printf("%zu edge pixels\n", bincv::countNonZero(edges.constView()));
}
```

`BinMat<uint32_t>` is a binary image at one bit per pixel. `edges.view()` hands a kernel
a non-owning `{pointer, width, height, stride}` — kernels take views, never containers.

## Choosing a word type

`uint32_t` unless you have measured a reason otherwise. It is the default because it
balances work per operation against the memory a wider stride wastes on small images.

If you already hold 64-bit words, keep them and narrow at the call:

```cpp
bincv::edgeThreshold(src, w, h, stride, bincv::narrowPlaneMutable(dst64.view()), t);
```

That is a reinterpretation, not a copy — a 64-bit bit-plane already is a 32-bit one with
twice the stride — and it runs at native 32-bit speed.

## A feature tracking pipeline

`examples/vio_frontend.cpp` is a complete feature tracking pipeline: sensor
stage, pyramid, derivatives, corner detection, Lucas–Kanade, and re-detection when tracks
run out. (A *VIO frontend* is what visual-inertial odometry calls exactly that stack — the
image-processing half that feeds the optimizer.) It is the best starting point for anything
larger than one operation.

```bash
./build/examples/vio_frontend tests/images                # two frames shipped in the repo
./build/examples/vio_frontend <directory-of-png-frames>   # OpenCV builds
./build/examples/vio_frontend frames.bsq                  # any build, core-only included
```

The two frames under `tests/images` are enough to see it run. For a real sequence the
reports use EuRoC MAV `V1_02_medium`, camera `cam0` (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the dataset's citation and where it
is published): point the example at the sequence's `mav0/cam0/data` directory, or turn that
directory into a blob for a core-only build with
`scripts/make_sequence_blob.py <dir> -o v1_02.bsq` (needs `numpy` and `cv2` or Pillow).

With OpenCV present it reads PNG through `cv::imread` and runs the sensor stage in
OpenCV's vocabulary — deliberately, to show the caller's half of the input boundary. A
core-only build reads a **sequence blob** instead (`scripts/make_sequence_blob.py` turns
a frame directory into one on any host) and runs the sensor stage in binCV's own
spelling (`medianWide` + `edgeThreshold`), so the embedded configuration runs real
dataset frames end to end with no OpenCV anywhere. binCV itself links no codec on any
target — see [ARCHITECTURE.md](docs/ARCHITECTURE.md) — and the library's own file I/O
is PNM (`readPbm`/`writePbm`, `readPgm`/`writePgm`) plus the blob reader
(`io/sequence.hpp`), which need nothing.

`examples/slam_frontend.cpp` is the descriptor-association counterpart — the
SLAM frontend loop: FAST per pyramid level, intensity-centroid orientation, steered
BRIEF, Hamming matching against the previous frame, and the five-point essential
matrix under RANSAC. It prints a per-stage, per-level profile and its headline is
the RANSAC inlier rate.

```bash
./build/examples/slam_frontend <directory-of-png-frames>
```


## Embedded targets

One thing to set before you build for a small part:

```cpp
// The tracker stages windows on the stack. Declare what you have and the build
// fails if it would not fit, instead of overflowing silently at run time.
#define BINCV_STAGING_BUDGET_BYTES 8192
```

`bincv::stagingStackBytes<N, WordType>()` gives the exact figure for a configuration.

Kernels never allocate and never throw; scratch buffers, where an operation needs one, are
parameters you provide. Container constructors and `wrap` validate their geometry through
`BINCV_THROW`, which throws when exceptions are enabled and prints and aborts when they are
not (`-fno-exceptions`, or `BINCV_NO_EXCEPTIONS`), so a core-only build has no exception
path at all.

**Check your C library's `memcpy` and `memset`.** Kernels call them on whole rows, and the
compiler turns a kernel's own zero-filling loop into a `memset` call. newlib-nano
(`--specs=nano.specs`) builds all three of `memcpy`, `memmove` and `memset` as byte loops;
on the Cortex-M7 they made the streaming sensor stage 13% slower and dense disparity 14%.
Link word-wide ones — full newlib's, your vendor's, or
[targets/stm32h753/string.c](targets/stm32h753/string.c).

**A microcontroller gets arms of its own**, chosen from the compiler's macros and compiled
nowhere else, so the other targets' code is untouched. The ones that replace a population
count are selected wherever that count is software — M- and R-profile Arm, and RISC-V
without Zbb; the rest are M- and R-profile only, chosen for a core whose double-precision
root, 64-bit conversions and floating-point compares are slow or missing. The DSP
extension's arms are selected on both profiles too:

| | what it does | on the Cortex-M7 ([targets/stm32h753](targets/stm32h753/README.md)) |
|---|---|---|
| `BINCV_LK_WINDOW_COUNT` | Lucas–Kanade counts down the window in byte lanes | tracking 4.57× faster; 13,556 B of flash |
| `BINCV_LK_NARROW_CONVERT` | Lucas–Kanade converts its window sums and offsets through 32 bits where they fit, instead of calling the C runtime's 64-bit conversions | tracking 1.05× faster; 2,976 B |
| `BINCV_CORNER_ROOT_TABLE` | the 3x3 corner response's square root from a table | detection 1.47× faster; 2,984 B of flash |
| `BINCV_STEREO_WINDOW_COUNT` | sparse stereo's refinement reads its windows once and counts down them in byte lanes | refinement 6.48× faster; 1,137 B |
| `BINCV_STEREO_INTEGER_ROW_GATE` | sparse stereo's descriptor stage tests rows on the coordinates' bit patterns | descriptor stage 2.89× faster; 2,209 B |
| `BINCV_RANSAC_SQUARED_TEST` | RANSAC decides an inlier in single precision under a proven error bound, then on squares, taking the root only near the threshold | scoring 1.66× faster, the estimation up to 1.11×; 1,914 B |

Each has a run-time switch (`impl::lkWindowCountEnabled`, `impl::lkNarrowConvertEnabled`,
`impl::cornerRootTableEnabled`,
`impl::stereoWindowCountEnabled`, `impl::stereoIntegerRowGateEnabled`,
`impl::ransacSquaredTestEnabled` and `impl::ransacFloatScorerEnabled`) so one image can
time both
arms, and each gives the published code's output bit for bit. They change inline bodies,
so like `BINCV_NO_NEON` a define must be the same in every translation unit.

**RANSAC's five-point solver has a second form built for such a part.**
`findEssentialMatRealRoots` (`fivePointEssentialRealRoots`, `EssentialModelRealRoots`) finds
only the real roots of the solver's degree-10 polynomial, isolating them between its
derivative's, where `findEssentialMat` finds all ten complex ones together: on the Cortex-M7
a solve is 8× faster, an estimation 2× to 7×, in the same stack. Its answers are not the
published solver's bit for bit — it is held to every accuracy bound that solver is, and on
the measured scenes it finds the same inliers — so it is a separate name rather than an arm.

**With a gyroscope, the rotation need not be estimated at all.**
`essentialFromKnownRotation` (`ops/essentialKnownRotation.hpp`,
`KnownRotationEssentialModel`) takes the rotation between the two frames as an argument,
and the epipolar constraint is then linear in the translation: a hypothesis is two
correspondences and three cross products, and a two-point sample is clean far more often
than a five-point one, so the stopping rule needs fewer of them. It returns an
`EssentialMatrix` like `findEssentialMat` and refits the translation over the consensus set
in closed form. **It takes the rotation as exact**, so the sensor's error lands in every
residual — whether that pays is the caller's sensor's to measure.

**A detector that needs no candidate pool.** `gridCorners` (`ops/gridCorners.hpp`) keeps the
strongest corner or corners of each cell of a grid in one sweep, in a few eight-byte slots a
cell — the cell size, the count, the thresholds, spacing, a cap, the cells that already hold
features and a mask are all arguments. It answers a different question from
`goodFeaturesToTrack`, so it is a separate operation rather than a mode of it. For a
frontend that tops up the tracks it keeps, `GridCornerParams::skipFullCells` leaves the
full cells out of the search entirely — as a mask would, so the relative threshold is
taken over the open cells only — and the form that derives its gradient then skips most
of their work.

**Three things exist for a frame that does not fit.** `MedianEdgeStream`
(`ops/medianEdgeStream.hpp`) runs the sensor stage on rows as a camera delivers them, in
a few rows of scratch instead of two whole 8-bit frames; `AreaHalfMedianEdgeStream`
(`ops/areaHalfMedianEdgeStream.hpp`) does the same at half size from full-size rows,
averaging each 2x2 block first as `resizeAreaHalf` (`cv::resize` with `INTER_AREA`) does.
`goodFeaturesToTrackStreaming`
takes a candidate pool of the size you choose and returns the same corners an
unbounded one would, sweeping again when the pool is outrun. And the derivative planes
need not be stored at all: `LKLevelOnDemand` / `LKLevelsOnDemand`
(`ops/opticalFlowOnDemand.hpp`) track from the two pyramids alone, computing each
window's derivatives as they stage it, and `goodFeaturesToTrackStreaming` over a
`GradientSource` derives the detector's gradient row by row. Both give the stored
form's output bit for bit; on the Cortex-M7 tracker they remove 275,040 of 511,848
bytes at no measurable cost in time ([targets/stm32h753](targets/stm32h753/README.md)).

### Building for Cortex-M7

The bare-metal target under `targets/stm32h753/` (NUCLEO-H753ZI) builds with an
`arm-none-eabi` GCC on `PATH`:

```bash
cmake -S . -B build-m7 \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-cortex-m7.cmake \
      -DBINCV_BUILD_EMBEDDED=ON -DBINCV_BUILD_TESTS=OFF \
      -DBINCV_USE_OPENCV=OFF -DBINCV_BUILD_BENCHMARKS=OFF
cmake --build build-m7
```

[targets/stm32h753/README.md](targets/stm32h753/README.md) says how to flash an image and
drive it with `scripts/m7_host.py`, and what was measured on that part. `scripts/verify_cortex_m.sh` is the
compile-only gate for that architecture.

## Conventions

Function names, argument order and semantics follow OpenCV where an equivalent exists.
Every public entry point declares an **API tier** in its docstring:

- **Tier 1** — bit-exact with the OpenCV function it names.
- **Tier 2** — same role and call shape, different numerics; the docstring says how.
- **Tier 3** — no OpenCV equivalent, and deliberately not an OpenCV name.

Destinations are out-parameters, as in OpenCV.

## Where to look next

| | |
|---|---|
| [docs/API.md](docs/API.md) | every public entry point, its brief and its tier |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the library is put together, and why |
| the headers | densely commented; the reasoning for a kernel is next to it |
