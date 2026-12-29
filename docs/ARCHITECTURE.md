# binCV — design notes

How the library is put together, and why the load-bearing choices are what they are.
For what each function does, see [API.md](API.md); for how to build and use it, see
[GETTING_STARTED.md](../GETTING_STARTED.md).

---

## 1. The representation

A binary image is stored one bit per pixel: pixel `x` of a row lives at bit `x % W` of
word `x / W`, where `W` is the word width. A whole row is a handful of machine words, and
a pointwise operation over 640 pixels is 20 `uint32_t` operations rather than 640 byte
operations.

Everything else follows from wanting that to stay true as the pixel type widens.

### N-bit values are bit-planes, not packed fields

An N-bit image is **N separate 1-bit planes**, not pixels packed N bits wide. Plane `i`
holds bit `i` of every pixel.

The reason is arithmetic. With packed fields, adding two images means masking each field,
adding, and handling carries between neighbours — work proportional to the field width
and awkward at every boundary. With bit-planes, addition is a **bit-sliced adder**: a
chain of full-adders built from AND, XOR and OR over whole words, where each gate
processes `W` pixels at once. Comparison, thresholding and weighted sums decompose the
same way.

It also means the 1-bit case is not a special case. A binary image is an N-bit image with
N = 1, and every kernel is written once.

### Signed values are sign-magnitude

A derivative is signed, and a two's-complement bit-plane representation would make the
sign bit participate in every carry. Instead a signed value carries **N magnitude planes
plus one sign plane**.

This pays off directly in the tracker. A ternary derivative — the N = 1 case, values in
{−1, 0, +1} — makes the gradient covariance a set of population counts over masks, with
no multiplies at all:

```
Σ Ix²  = popcount(magX)
Σ IxIy = popcount(magX & magY & ~(signX ^ signY))     // agreeing signs: +1
       − popcount(magX & magY &  (signX ^ signY))     // opposing signs: −1
```

### Padding bits are always zero

A row whose width is not a multiple of `W` has bits past the last pixel in its final
word. **Every operation that writes whole words clears them.** This is not tidiness: a
word-wise reduction counts set bits, so a stray padding bit is a phantom pixel. Measured
during development, a word-wise NOT without the mask was bit-exact against OpenCV on
every test and left 826 200 phantom bits behind for the next reduction to count.

---

## 2. Containers, views and ownership

**Containers own memory and have value semantics.** Copying a matrix copies its pixels.
There is no reference counting and no shared mutable state, so a function that takes a
matrix by value cannot surprise its caller.

**Kernels take views, never containers.** A view is `{pointer, width, height, stride}`.
This is the single most consequential interface decision in the library:

- A kernel compiles **once** per (word type, depth) rather than once per container type,
  and works on caller memory, a sub-region, a sensor DMA buffer, or a container, without
  knowing which.
- Strides are read per row, so a kernel is correct on over-aligned rows and on a caller's
  buffer with its own pitch.
- Sharing is explicit. A view is how you say "look at this without owning it".

There are two view types, mutable and const, rather than one templated on constness —
because template deduction does not consider the mutable-to-const conversion, and a
single type would have made every call site spell out its arguments.

### Kernels do not allocate

No kernel allocates, and none throws. Scratch buffers, where an operation needs one, are
caller-provided parameters. On a target with no heap this is the difference between a
library that runs and one that does not, and it also means the memory an operation costs
is visible in its signature.

---

## 3. Word type

Every container and kernel is templated on the word type — `uint8_t` through `uint64_t` —
and **`uint32_t` is the default**.

Wider words do less work per pixel, and on bulk operations 64-bit is measurably faster.
But binCV's memory footprint is the claim it exists to make, and a wider word rounds each
row's stride up more coarsely. Measured across a pyramid, 64-bit words cost **1.33× the
bytes at the upper levels** and nothing at the base — and the upper levels are where a small
target is tightest ([footprint.md](reports/footprint.md), the word-width rows). Where speed
and footprint conflict and nothing else settles it, footprint wins.

**A 64-bit caller does not lose the vector kernels.** On little-endian a 64-bit bit-plane
already *is* a 32-bit bit-plane with twice the stride, so `narrowPlane` and `narrowLevel`
reinterpret it — no copy, no allocation — and the 32-bit vector paths apply. Measured on
the reference device, a narrowed buffer runs at the native 32-bit speed, bit-identical
([footprint.md](reports/footprint.md), the narrowing rows). That is why there is no second
set of 64-bit kernels: they could at best match it.

---

## 4. Reductions are bulk-only

**There is no public per-word popcount, and that is deliberate.** On aarch64 the population
count instruction operates on a vector register, so counting a single general-purpose word
costs two register-domain crossings — roughly the cost of the count itself. A library that
exposes `popcount(word)` invites callers to write loops that pay that per word.

So reductions are offered over **regions, masks and sliding windows**, and the crossings
are amortized across the whole traversal. Internal helpers stay internal.

---

## 5. API tiers

Every public entry point declares one:

- **Tier 1** — bit-exact with the OpenCV function it names, proven by a test. It takes
  OpenCV's name because it gives OpenCV's answer.
- **Tier 2** — the same role and call shape, different numerics. It may take the name;
  the docstring says where it differs and by how much.
- **Tier 3** — no OpenCV equivalent. **These deliberately do not borrow OpenCV names**,
  because a familiar name on unfamiliar semantics is worse than an unfamiliar one.

---

## 6. Errors

A programming error — mismatched dimensions, a stride too short, overlapping buffers that
must not overlap — is an assertion, active in debug builds and absent in release. A
condition a caller cannot check in advance is a return value.

The library builds with exceptions disabled, so nothing in a kernel throws.

---

## 7. Where the operation set begins and ends

**binCV accepts a single-channel, integer-typed, strided pixel array and turns it into an
N-bit matrix.** Getting to that array is the caller's.

That one sentence settles cases in both directions. An 8-bit grayscale frame, a 12-bit
sensor buffer in `uint16_t`, the Y plane of an NV12 frame — all of them *are* such an
array, and the stride parameter already covers them. Decoding a PNG, demosaicing a Bayer
frame or converting color are not: each turns one wide image into another and leaves the
caller exactly as far from bits as before.

**Everything from such an array down to bits is binCV's, including sources wider than
8 bits.** Downconverting first is not merely slower, it changes the answer: a 12-bit
gradient of 15 counts becomes exactly zero once the operands are truncated to 8 bits, and
low-contrast scenes are where a feature tracker needs every edge it can get.

### What binCV computes, as opposed to what it accepts

The paragraphs above are the **input** boundary and they are a rule. What binCV *computes*
is not a rule, and it is worth saying so plainly rather than implying a taxonomy that does
not exist.

binCV provides memory- and performance-optimized versions of operations a vision pipeline
already runs. It takes no position on which algorithm a caller should use; the point is to
make the one they chose cost less. An operation belongs here when it sits on a path
**users** run *and* binCV can make it smaller or faster — and does not when binCV would
contribute nothing but a second implementation to keep correct. A library's users include
people outside this repository, so an operation does not wait for an in-repo caller to
exist. What an in-repo caller *is* for is pricing: every
operation still gets a benchmark arm the day it is written, and a representative pipeline
is what turns kernel numbers into shares.

That covers image processing, features and tracking, stereo, and the geometry the
tracking pipeline consumes downstream of them. The SLAM use case brought the descriptor path — orientation,
steered BRIEF, Hamming matching — and sparse rectified stereo, for the same reason tracking
brought LK: users' pipelines run them, and bits make them cheaper. Dense disparity came in
on the same test ([reports/stereo.md](reports/stereo.md)). IMU fusion and bundle adjustment
are absent on the second prong, not the first: float linear algebra offers the
representation nothing to exploit.

### The reference pipeline

Headers and reports refer to **the reference pipeline**. It is a visual-inertial odometry
system, not part of this repository, whose frontend binCV was built to replace stage by
stage: sensor stage, pyramid, derivatives, corner detection, pyramidal Lucas–Kanade, and
keypoint lifecycle. Its stage boundaries, window sizes and parameter choices are where
binCV's defaults come from, and `examples/vio_frontend.cpp` reproduces its stage order with
binCV calls. Where a header says a choice matches "the reference pipeline", that is the
system being described, and the choice is stated in the header so the reader does not need
it.

### binCV links no codec, on any target

This follows from the input boundary rather than from a size budget. **Every tier's real
frame source already is the input contract.** A capture SDK's buffer, a camera's YUV420 Y
plane, a V4L2 buffer and a sensor's DMA rows are all single-channel, integer-typed, strided
pixel arrays — which is why `packBits` and `packRows` take a stride, so they consume one
with no conversion at all. Nothing on a caller's path decodes anything.

Encoded files turn up in exactly one place, identically on every tier: reading a **dataset**
to test or benchmark against. That is tooling, and tooling runs on a host — including on
desktop, where the host already has OpenCV.

So there is no optional decoder target and no vendored codec. The size argument —
`libpng` + `libz` at 336 KB (measured during development, not re-taken) against the
tracking pipeline's 436,704-byte peak working set — is real but secondary; it argues about
linkage. The decisive point is that a decoder would sit on a
path nobody walks. It is also worth noting where a vendored decoder fits worst: the target
with no package manager is the one that can hold neither the decoder nor the wide frame it
would produce, and it is the target that argument was aimed at.

binCV therefore reads and writes **PNM only** — `P4` and `P5` — because that is a header and
a copy rather than a codec. Two properties keep this honest, and both are load-bearing:

- **Output costs the representation's footprint, not the source image's.** `P4` stores one
  bit per pixel, which is binCV's own layout, so a 752×480 frame writes as 45,131 bytes.
  `P5` stores a byte per pixel and writes the same frame as 360,975 — an 8× buffer, on the
  target where buffers are scarcest, for the one use that justifies carrying a format at
  all. `writePbm` is the default; `writePgm` remains for grey levels. `writePbm` is also
  roughly twice as slow, which is the trade: both run once per file, off every per-frame
  path, so the buffer is what counts and memory wins.
- **Input streams; a resident wide frame is never assumed.** A `P5` body is a byte per
  pixel, so reading one whole costs exactly the frame binCV exists not to hold. That is
  free out of memory-mapped flash and not free off a UART or an SD card, so
  `readPgmHeaderFromPrefix` parses the header from the first bytes to arrive and `packRows`
  takes the pixels a chunk of rows at a time. Rows are independent, so the streamed result
  is bit-identical to the whole-buffer one. `P4` needs no such path: its file already is
  the matrix.

A frame **sequence** travels the same way. `io/sequence.hpp`'s blob is a fixed 32-byte
header followed by `P4`- or `P5`-shaped bodies back to back — the same two layouts,
concatenated, no third pixel format and still no codec — so a filesystem-less target can
be fed a whole dataset from one byte range: a file to `fread` or mmap, an app asset, an
`xxd -i` array in flash, a stream over USB/UART. `scripts/make_sequence_blob.py` writes
one on the host, which is where the decoders live; its packed mode also runs the sensor
stage there, trading coverage for 8× more frames in the same flash, and the header
records which trade a blob made so a reader cannot confuse them.

---

## 8. Platforms

binCV targets desktop, mobile and embedded CPUs. None of these is a lesser target; they
differ in what they make expensive.

| | what shapes the code |
|---|---|
| **x86-64** — desktop, laptops | `POPCNT` is required. AVX2 is selected at run time, so the baseline ISA is unchanged and one binary runs everywhere |
| **aarch64 Cortex-A** — mobile, single-board | NEON throughout. Population count is a vector instruction, which is why reductions are bulk-only |
| **Cortex-M** — microcontrollers | No population count and no NEON. The DSP extension's four byte lanes carry the sensor stage, and kernels that count many short words are shaped for a software count. Built and run on a Cortex-M7 |
| **RISC-V** | Population count is in an optional extension, so it is the Cortex-M question on a target where it may go either way |

x86-64 and aarch64 are measured throughout these notes. **Cortex-M is built, run and
partly measured** — see below for exactly how far that goes. 32-bit Cortex-A and RISC-V
have not been built, and until they are, nothing here is a claim about them.

### What runs freestanding, and what does not

Measured on an STM32H753ZI (Cortex-M7) with arm-none-eabi GCC 14.2, `-fno-exceptions
-fno-rtti`, newlib, and no vendor SDK:

**Runs.** `bincv_core` in full — containers, views and the `ops/` kernels. 37 of the 42
test translation units cross-compile clean under the whole warning set at 32-bit `size_t`,
a pointer width the four-word-type sweep is otherwise never compiled at; the five that do
not need `<thread>` or OpenCV, or are a deliberate compile failure, and the gate names each
with its reason. The first run of that gate found one 64-bit assumption, in a test rather
than the library (`scripts/verify_cortex_m.sh`).

**Does not, by design.** `threads/pool.hpp` needs `<thread>`, `<mutex>` and
`<condition_variable>`, which newlib does not supply. That is section 9 behaving as
intended rather than a gap: binCV is serial by default and threads through a
caller-installed backend, so a target with no threads never installs one.

**Needs care, neither on a kernel path.** `std::aligned_alloc` is absent from newlib's
`std` even though `::aligned_alloc` exists, and `simdStatusString` uses `snprintf`, which
drags in enough of newlib's stdio to want `_sbrk` at link time. No kernel allocates,
throws or does I/O, so neither reaches one.

**Measured there:** the assembled feature tracker at 752×480, bit-identical to the x86-64
run on every frame, in 511,848 bytes split across two RAM banks, or 237,960 with its
derivatives made where they are read and 175,184 detecting on a grid; the reductions and
dense disparity; sparse stereo and sub-pixel corner refinement, bit-identical to the host,
and the five-point RANSAC, identical in its masks and within 5e-11 in its model, the
difference being the compiler's fused multiply-adds, with a real-root solver built for the
part that solves 8× faster; all at the part's full 480 MHz, with the clock checked against
the board's 32.768 kHz crystal rather than assumed. **Not measured there:** any comparison
against OpenCV or another library.

**The stack was expected to be the binding constraint. On the first real part it was
not.** The tracker stages each window into stack buffers whose size grows with the bit
depth: about 4 KB at the shipped depth, 15 KB at the deepest supported. Measured on the
STM32H753ZI, that is **4,120 bytes at N = 2 against a 16 KB stack** — a quarter of it, and
comfortable. The prediction still holds at the deepest depths, where 15 KB of a 16 KB
stack leaves nothing, and it would hold on a smaller part; it simply did not bite here.

The mechanism is what makes that checkable rather than hopeful:
`BINCV_STAGING_BUDGET_BYTES` declares the budget and a static assertion fails the build
rather than overflowing at run time, which matters because overflowing a stack is silent
corruption rather than a crash. `stagingStackBytes<N, W>()` gives the exact figure, and
the bare-metal target sets the budget from the same number its linker script reserves so
the two cannot drift.

---

## 8.5 Backends

A backend runs binCV's operations on a different compute device. There is one
today, `backends/cuda/`, and the shape it takes is a settled decision.

**The format and the contract are shared; containers, kernels and the execution
model are forked entirely.** A device bit-plane is byte-identical to a host one
— pixel `x` at bit `x % 32` of word `x / 32`, rows a stride apart, padding bits
zero — so the invariants of section 1 have exactly one definition, upload and
download are raw pitched copies with no conversion, and "the GPU gives the CPU's
answer" is a byte comparison a test runs, not an aspiration. What is *not*
shared is every line that touches the device: allocation, streams, tiling, the
warp. A device traversal has nothing in common with a row loop, and pretending
otherwise would cost the performance the backend exists for.

**A backend is never a drop-in dispatch target.** Data location is visible in
the type. `bincv::cuda::DeviceBinMatView` is a distinct type from
`BinMatView<uint32_t>` — layout-identical, asserted so — precisely so that
handing a host pointer to a device kernel is a compile error rather than a
late, memory-corrupting runtime one. Operations live in `bincv::cuda::`, take
device views and an explicit stream, and allocate nothing (section 2's rule,
unchanged); upload and download are the only operations that name host memory.
A kernel launch is microseconds against operations measured in microseconds, so
a per-op host/device switch would be latency-bound regardless — the GPU wins
only when a whole pipeline stays resident, which is a different API shape, not a
hidden copy behind a familiar call.

**The device word type is `uint32_t`, and only that.** A CUDA core is a 32-bit
integer machine: there is no 64-bit integer datapath, so a `uint64_t` operation
is two 32-bit operations and a register pair — the Cortex-M result (section 3's
inversion: `uint64_t` slower at 32-bit width), not the aarch64 one. The 32-bit
granule is also the width the hardware's own primitives speak: `__popc` counts a
32-bit register, and `__ballot_sync` returns one bit per lane of a 32-lane warp
— a packed 32-pixel word produced in a single instruction, which is how the
device sensor stage and census transform pack. Wider *memory* access still
happens, as 128-bit `uint4` loads inside a kernel; load width and format word
width are independent, exactly as a NEON load moves 128 bits of 32-bit-word
plane on the host. No caller is restricted by the choice: on little-endian a
plane at any host word width is byte-identical to a `uint32_t` plane (section 3,
`narrowPlane`), so upload accepts all four host word types as a byte copy.

**The views are forked; a handful of scalar helpers are shared, and the line
between those two is the whole of the rule.** `core/error.hpp` defines
`BINCV_HOST_DEVICE`, which expands to `__host__ __device__` under nvcc and to
*nothing* under every other compiler. It is not a general annotation of the core
types, and it is not a door to a shared kernel. A function may carry it only
when it is **scalar and traversal-free** — no loop over pixels, rows or words,
no allocation, and no walk over an image. That covers the closed-form rules the
two sides would otherwise each have to derive. Geometry and addressing:
`impl::borderIndex`, `impl::reflect101Edge`, `impl::clipRegion` (with
`regionFromExtent` and `clipColumns` under it), `impl::wordIndex`,
`impl::bitMask`, `impl::lowBitsMask`, `impl::extendedRowWord` and
`impl::squareInsideImage`. Value rules: `impl::quantScale`,
`impl::thresholdCutoff`, `impl::minEigenValue`, `maj3`, `thresholdGE` and
`SplitCount::crossTerm`. And the per-word arithmetic the feature-tracking kernels are
written in: `impl::rowBit`, `impl::ternaryDifference`,
`impl::signedDifference` and `impl::signedDifferenceRipple`;
`impl::combineBitSlicedPairs`; `impl::boxHorizontal3`, `impl::boxVertical3`,
`impl::boxValueAt` and `impl::boxWordAt`; `impl::fastShiftedWord`,
`impl::fastArcAny` and `impl::fastLongestRun`; and `briefAngleBin`. Anything
that walks an image stays forked, because that is exactly where the host's
row-major, popcount, cache-line shape and the device's warp shape genuinely
disagree — the device FAST kernel *calls* `fastLongestRun` to score a ring, and
forks entirely the question of which rings to look at.

**The line is traversal, not pointer-freedom**, and two entries in that list are
where the distinction is visible: `thresholdGE` takes a plane pointer and reads
one word from each of `nPlanes`, and `impl::extendedRowWord` takes a row pointer
and reads one word at a caller-computed index. Neither decides *which* pixels to
visit or in what order — the caller's traversal does that, and the traversal is
what stays forked. What they encode is a closed-form rule about the bits once
read, which is exactly the thing that must not exist twice. `extendedRowWord` is
the clearest case: it is the row-edge blend that makes padding bits past `width`
read as the fill, and a copy of it that differs by one bit is invisible in the
middle of a frame and makes every word-wise reduction over-count. Two device
copies of it existed for a while and had already diverged in spelling; both now
call the host's function, at no instruction cost.

The reason the line sits there is that a second derivation of one rule is this
project's recurring failure mode: the copy that drifts does not crash, it
answers a plausible question nobody asked. A restated clip geometry in
`reduce.cu`, a restated rounding rule in `pack.cu`, and a "does a square patch
fit inside the image" predicate that existed in seven spellings across the
orientation and descriptor code on both sides were each folded back onto one
definition (`impl::squareInsideImage` in `impl/kernel_util.hpp` for the last)
— behaviour-preserving and instruction-neutral in every case, because the
reason to fold is one definition of the rule, not speed.

Three properties are **proven rather than asserted**. The library still compiles
under a plain C++17 compiler with no CUDA installed — `tests/test_error.cpp`
inspects the macro's expansion and fails the build if it is not empty, in every
configuration including the Cortex-M gate, where the compiler is
`arm-none-eabi-g++`. Its mirror in the CUDA suite fails if the expansion is
empty *there*, since either assertion alone would be satisfied by a macro that
is always empty. And `backends/cuda/tests/test_cuda_shared_helpers.cu` sweeps
every shared helper on both targets and compares the answers exactly —
`minEigenValue` by float bit pattern, because "close enough" is not the claim.
`BINCV_ASSERT` works inside a shared helper (`detail::assertFailed` has a
`printf`/`__trap()` device branch), so preconditions do not vanish on one of the
two targets; `BINCV_THROW` deliberately does not, since it reports a host-side
setup failure.

The shared layer is therefore the byte layout, the contracts, those scalar
rules, and the equality tests. The two device copies of the row-geometry helpers
(`rowWords`, `rowTailMask`) remain copies — they are `uint32_t`-specific device
forms of templated host originals — and are asserted equal to those originals
across widths rather than trusted to stay in step.

**What runs, and what is measured.** The backend covers most of the host
operation set — logic, reductions, the sensor stage, threshold, shift,
morphology, the wide median, census, dense disparity by both entries, pyramid,
derivatives, gradient covariance, corner response and `goodFeaturesToTrack`,
FAST, orientation, descriptors and matching, sparse stereo, pyramidal
Lucas–Kanade and sub-pixel refinement — each bit-exact against the host
library, proven by `backends/cuda/tests` and gated by `scripts/verify_cuda.sh`
(which exits 77 without a GPU, the "not performed" code the other cross-target
gates use). `backends/cuda/README.md` has the per-operation table. Speed is
measured on an **RTX 3070 Ti (SM 8.6) under WSL2** against the `cv::cuda`
counterpart of each operation, and against the host library's own arm for the
resident pipeline; the numbers and what each covers are in
`docs/reports/cuda.md`. As with every other platform in section 8, a number is a
claim only about the hardware it was measured on: **no Jetson or other device
has been run**, so nothing here is a claim about one — though the design is
built to accommodate one without a rewrite (the ops take views, so a unified- or
managed-memory pointer wraps into a device view with no copy, and the target SM
is a build setting, not a source change).

## 9. Threading

binCV is **serial by default and threads through a caller-installed backend**. It does not
create threads, and on a core-only build the parallel path compiles to the serial one.

Tracking splits over keypoints, which is safe by construction: each keypoint writes only
its own outputs and reads only shared const state. Measured, this scales about 2.6× at
four threads with peak memory flat, because the only per-thread cost is stack
([feature-tracking.md](reports/feature-tracking.md), the threading rows).

An integrator with an existing pool installs theirs and binCV never spawns anything.

---

## 10. Vector paths

Vector arms exist for every measured architecture — AVX2 and NEON, and on Cortex-M the DSP
extension's byte lanes, which a Cortex-R with the extension also takes — and three rules
govern them.

**Every vector arm is switchable off**, so a benchmark can time both and a test can hold
them to producing identical results. A vector kernel that is faster and different is not
an optimization.

**A feature gate is derived from the compiler's own macros wherever the compiler can know
it.** `core/simd.hpp` derives all of them, once: `BINCV_HAVE_AVX2`, `BINCV_HAVE_NEON` or
`BINCV_HAVE_DSP`, at most one in a build. Every kernel's `#if` tests one of the three and
`simdStatus()` reports from them. NEON is mandatory in ARMv8, so `__ARM_NEON` is defined
with no flags — routing that through a build-system define once made every NEON kernel
vanish for a consumer who added the include path without linking the target, silently, at
2.25× the cost on the reference device (measured during development, not re-taken).
Build-system defines are reserved for what the compiler genuinely cannot know, such as whether
`-mpopcnt` was passed, and those are reported by `simdStatus()` instead.

**Runtime dispatch is per-kernel, not per-call.** Marking a small hot function with a
target attribute blocks inlining; measured during development, that cost 1.9× — more than
the dispatch saved.

## 11. The Lucas–Kanade tracker

`calcOpticalFlowPyrLK` (`ops/opticalFlow.hpp`) is the library's known hard problem. The
algorithm warps its window to subpixel positions and interpolates bilinearly, which is
continuous and does not look bit-parallel. binCV keeps the numerics where Lucas–Kanade's
accuracy comes from and puts everything else on population counts. Matching census codes at
integer pixels, which is bit-parallel throughout, is a different algorithm with its own header
(`ops/blockMatch.hpp`).

### Which side of the boundary each step falls on

**Per pixel there are only integers and population counts.** Floating point costs
O(iterations), not O(iterations × window area).

Exact integers, bit-parallel:

1. **Reading the window.** It is a `Rect` clipped against the level by `impl::clipRegion`, as
   every reduction in `ops/reduce.hpp` is, and its words are read in place. The reference copies
   the warped patch and its derivative into per-invoker buffers (`winSize.area * 3` shorts,
   5,766 B at 31×31). binCV copies no patch and asks the caller for no scratch buffer; what it
   stages is the window's words, on the stack (`stagingStackBytes`).
2. **The 2×2 matrix `A`.** Four masked population counts in one traversal
   (`ops/covariance.hpp`). Its three entries are exact, which is what lets the singularity test
   be exact.
3. **The residual `b = sum(diff * grad)`**, by the identity below.
4. **The tracking error `err`.** `I` is a bit, so `|Jinterp - I| = I + (1 - 2I) * Jinterp`, and
   the window's sum is five population counts per tap plane. This one holds only at one bit per
   pixel (`impl::windowMeanAbsDiff`).
5. **The four tap planes.** `T01` is `T00` shifted by one pixel and `T1x` is one row down, so all
   four are word reads of the same two next-frame rows with a cross-word shift. No gather, no
   per-pixel address arithmetic.

Floating point, once per window per iteration:

6. the subpixel position, split into an integer tap offset and a fraction `(a, b)` in `[0, 1)`;
7. the four bilinear weights, `w00 = (1-a)(1-b)` to `w11 = ab`;
8. the solve `delta = -A^-1 b`, its determinant and the smaller eigenvalue;
9. the iteration: the update, the epsilon test, the oscillation test.

### Why the residual is a population count

Bilinear interpolation is linear in its four taps, and the taps of a binary next frame are bits:

```
diff(z) = w00*T00(z) + w01*T01(z) + w10*T10(z) + w11*T11(z) - I(z)
```

The four weights are constant over the window, because every pixel of it is displaced by the same
vector. The gradient is ternary, so the sum of `M * Ix` over any bit-plane `M` is a signed masked
population count, `popcount(magX & M) - 2 * popcount(magX & M & signX)`. Writing `S(M)` for it,

```
b1 = w00*S(T00) + w01*S(T01) + w10*S(T10) + w11*S(T11) - S(I)
```

That is five exact integers and four multiplies per window per iteration. The interpolation is
performed at full precision and nothing is rounded before the weights are applied. The reference
rounds each interpolated sample to 14-bit fixed point (`CV_DESCALE`) at every pixel.

### Where it departs from the reference, and why

It is ported from the reference pipeline's tracker and the OpenCV Lucas–Kanade invoker that
pipeline calls, with its parameters as defaults: window 31×31, four levels, 20 iterations,
epsilon 0.03, minimum eigenvalue 0.001, a binarized derivative and a 2×2-box `pyrDown`.

**(i) The previous window sits on the integer grid.** The reference warps both windows: it
interpolates the previous frame and its derivative at the fractional `prevPt`, then the next frame
at `nextPt`. A bit-plane derivative cannot be interpolated, because the population-count identity
is exact only for values in {-1, 0, +1}. So the previous window is anchored at
`floor(prevPt - halfWin)` and the whole subpixel displacement is carried on the next-frame side.
The flow being solved for is the same, since the residual still compares `I(z)` with `J(z + d)`
for the full-precision `d`. What moves is which pixels the aperture covers, by at most half a
pixel. This is what the approach trades away, and why the operation is Tier 2.

- *When it is active.* Not on a first step at level 0: an odd window makes `halfWin` integral and a
  detected `Corner` has integer coordinates. It is active at every coarser level, where the scale
  makes the product fractional, and from the second frame of any track, because a caller feeds
  the float `nextPts` back in as the next `prevPts`.
- *What it costs.* On a first step at integer keypoints, which is the one case a synthetic
  single-warp harness can pose, nothing detectable. A single-level arm, with no coarse level for
  it to act on, is no better than the four-level ladder (0.2487 against 0.2393 px rms), and
  `cv::calcOpticalFlowPyrLK` given the same bits lands in the same place (0.1423 px median against
  0.1358). What separates both from the 0.06 px they reach on grayscale is the binarization. The
  multi-frame case is not measured.

**(ii) The window is clipped, not padded.** `buildOpticalFlowPyramid` gives every level a
`winSize`-wide BORDER_REFLECT_101 border on all four sides: a 702×542 buffer for a 640×480 level
at a 31×31 window, 1.24× the level's own footprint. binCV intersects the window with the level as
`ops/covariance.hpp` and `ops/reduce.hpp` do every other region, so `A` and `b` are accumulated over
the same pixels and the solve stays consistent. A window wholly outside gives `A = 0`, a zero
determinant and a lost point.

**(iii) Next-frame taps outside the level replicate.** A tap can fall outside even when the window
pixel is inside, because the flow displaces it. Reflect-101 is a per-pixel index mapping and is not
word-parallel; replicating the edge is two mask-selects per word. It also cannot manufacture a
gradient outside the frame, which is the property reflect-101 was chosen for on the derivative.

**(iv) The singularity test is exact.** The reference guards `D < FLT_EPSILON` because its `D` is a
float product of box-filtered float Sobel outputs. Here `det = xx*yy - xy*xy` is a difference of
products of exact counts: it is 0 or at least 1. The test is `det <= 0`, with no epsilon, for the
same reason `ops/corner.hpp`'s `> threshold` needs none.

**(v) The bit depth of each level is the caller's.** The `LKLevel` overload is one bit throughout:
the population-count covariance is exact for a ternary derivative, which is what a one-bit level
produces. An N-bit level takes the bit-sliced weighted sums through `LKLevelN` and `LKLevels`. How
many bits each level needs is a measurement; the 1/2/2/2 ladder the published figures use is one
point of it.

**(vi) A level no larger than the window is ignored, not refused.** The reference stops *building*
levels at the first one that is not strictly larger than `winSize`. Here the caller owns the
pyramid, so the same rule is applied at use: levels are consumed as a prefix, and one at or below
the window size ends it. It matters more here than in the reference, because on such a level
every window covers nearly the whole level and, with clipping and no padding, every point would
get nearly the same `A` and `b`.

**(vii) The final range test is unconditional.** The reference re-tests the returned position only
inside `if (status && err && level == 0...)`, so its `status` depends on whether the caller asked
for an error value. `status` describes the position the caller is handed, so binCV always tests.

### The iteration

The rules are the reference's own:

- **Coarse to fine, by doubling.** At its coarsest level the estimate starts at the point itself,
  unless `useInitialFlow` gives a guess, and at every finer level at twice the level above's
  answer. This happens for every point before any point is tracked, points skipped at the level
  above included, so a point that leaves the frame at level 2 still arrives at level 1.
- **At most `maxIterations`**, clamped to [0, 100] as the reference clamps `criteria.maxCount`.
- **Converged when `|delta|^2 <= epsilon^2`.**
- **The oscillation rule is separate from the epsilon rule.** From the second iteration on, a step
  that almost exactly undoes the last one (`|delta + prevDelta| < 0.01` in both components) ends
  the loop and backs the estimate off by half a step. Without it, a point that lands between two
  pixels goes back and forth for all 20 iterations and finishes on whichever side the last step took
  it to.

The three loss rules are listed at the top of `ops/opticalFlow.hpp`.

### Units

binCV's pixels are {0, 1} and its binarized derivative is the raw `[-1, 0, 1]` tap, so `Ix` is
`I(x+1) - I(x-1)`, twice the central difference. The reference reaches the same gradient by another
route: pixels in {0, 255}, a derivative scaled by 16, and intensity descaled by its fixed-point
shift. Substituting `g = Ix/2` into `delta = -A^-1 b` scales `A` by 1/4 and `b` by 1/2, so the step
computed from the raw taps is multiplied by **exactly 2** (`impl::kCentralDifferenceScale`).
Dropping the factor would not diverge. It would halve every step and stop early on the epsilon
test, which looks like slightly worse accuracy.

`minEigThreshold` is quoted in the reference's units so that its 0.001 can be used as it is.
`impl::kReferenceMinEigScale` converts, and is derived: the reference's `A11` is
`FLT_SCALE * sum(ixval^2)` with `ixval = 16 * 255 * Ix`, which is
`(16 * 255)^2 / 2^20 = 65025/4096 = 15.875244...` times binCV's integer `sumXX`, and its `minEig`
divides the eigenvalue *sum* by `2*w*h`, which is this eigenvalue divided by `w*h`.

### What the tests claim

`tests/test_opticalflow.cpp` measures against synthetic warps whose displacement is known exactly,
with a tolerance derived before any error is measured. Tracking across real image sequences is a
separate question; [the feature-tracking report](reports/feature-tracking.md) answers it.

## 12. Corner detection

`goodFeaturesToTrack` and `goodFeaturesToTrackStreaming` (`ops/corner.hpp`) evaluate the smaller
eigenvalue of the 2×2 gradient matrix at every pixel and perform `cv::goodFeaturesToTrack`'s
selection on it: a quality threshold, a 3×3 non-maximum suppression and a minimum distance.

### Why it is Tier 2

Two reasons, either one enough. The derivatives are binarized: `[-1, 0, 1]` taps over a one-bit
image, so every gradient is in {-1, 0, +1}, where `cv::cornerMinEigenVal` runs a 3×3 Sobel over
bytes. That is the reference pipeline's own choice, whose corner stage differentiates the binarized
frame. And OpenCV's response is a float box filter over float products, where binCV's three sums are
exact integers, so an exact comparison is not available even in principle. The tests compare
against a per-pixel reference of their own (`tests/test_corner.cpp`).

Against the same pipeline written out in stock OpenCV over the binarized frame, the two agree more
closely than Tier 2 owes. Over four synthetic frames, 723 corners of 723 are at identical positions;
on the repository's real frame the response map is bit-identical over 360,960 pixels and all 163
corners match (`OpenCVInterop.RealFrameCorners`).

### The response

The reference runs OpenCV's selection with 200 corners, quality level 0.01, minimum distance
33.33333333333 and block size 3, on the minimum eigenvalue rather than Harris. Those are
`GoodFeaturesParams`' defaults. `cornerEigenValsVecs` forms `dx*dx`, `dx*dy` and `dy*dy`, sums each
over the block (`normalize = false`), and `calcMinEigenVal` computes

```
(sumXX + sumYY)/2 - sqrt(((sumXX - sumYY)/2)^2 + sumXY^2)
```

Those sums are `ops/covariance.hpp`'s `GradientCovariance` over a `blockSize × blockSize` window, so
binCV forms no products and runs no box filter.

**The reference's scale factor is dropped, and that changes no answer.** It scales both derivatives
by `1/(block_size * 255)` to keep a byte image's products inside float range. The eigenvalue is
homogeneous of degree one, so every response is multiplied by one positive constant, and the
threshold is relative to the map's own maximum. What a caller must not do is compare a binCV response
with an absolute threshold taken from the reference.

**No comparison needs a tolerance.** The response is evaluated as `(S - sqrt(D)) / 2` with
`S = xx + yy` and `D = (xx - yy)^2 + 4*xy^2`, so both operands are integers and nothing is rounded
before the root. `D <= 5 * blockSize^4` is exact in `double`, and IEEE-754 requires `std::sqrt` to be
correctly rounded, so the result is bit-identical on every IEEE platform and word type. (`float`
would round `D` itself once `blockSize` passes 16.) Two consequences the selection rests on:

- The response is exactly 0 if and only if the matrix is singular (`det = xx*yy - xy^2 == 0`, which
  includes a straight edge and an empty window). `S^2 - D = 4*det`, so `det == 0` makes `D` a perfect
  square and the difference exact.
- Otherwise it is at least `1/(2 * blockSize^2)`, because `S - sqrt(D) = 4*det/(S + sqrt(D)) >= 2/S`.
  It never rounds to zero, is never negative and is never NaN. That is also what lets responses be
  compared, reduced and sorted by their bit patterns.

**The map is `float`**, the reference's own type: 614 kB less than `double` at 640×480, four times the
four derivative planes the operation reads. The margin is wide at `blockSize` 3 and narrows with the
block. Two distinct responses differ by at least about `1/(2 * sqrt(5) * blockSize^2)`, and a `float`
ulp at the top of the range is about `2 * blockSize^2 * 2^-23`: a headroom of about 13,000 at 3 and 2
at 31. At large blocks `float` storage can therefore merge two responses that differ in `double` and
make a 3×3 tie; `tests/test_corner.cpp` counts how often, at 3, 7, 15 and 31.

### The two ways to sum a window, and the crossover between them

At `blockSize` 3 every form uses the bit-sliced row (`impl/cornerSliced.hpp`), which beats both of
the ways below. At any other size there are two, because the traversals differ:

- **The map slides.** `cornerMinEigenVal` walks a column at a time with two `SlidingWindowCount`s, so
  `sumXX` and `sumYY` cost two row counts per position whatever the block size. `sumXY` needs
  `magX & magY` split by `signX ^ signY`, which nothing slides; sliding it would cost two more
  frame-sized planes per level, so it is recomputed. The sweep is by column because the accumulator
  slides downward only; by row it would need one per column, which is scratch the caller would have to
  supply.
- **The row recomputes.** `cornerMinEigenValRow` does one `countCovariance` per pixel, because a caller
  who holds three rows has no column to slide down.

Neither is always the faster, which is why both exist. On a Raspberry Pi 4 at 640×480
(`benchmark/corner_benchmark.cpp`, within-run spreads 0.04 to 3.4%):

| `blockSize` | sliding, ns/px | recompute, ns/px | net | incremental state alone | traversal alone |
|---|---|---|---|---|---|
| 3 | 101.25 | 84.83 | 0.84× | 0.94× | 1.12× |
| 7 | 142.84 | 138.55 | 0.97× | 1.04× | 1.07× |
| 15 | 252.89 | 278.78 | 1.10× | 1.14× | 1.03× |
| 31 | 581.44 | 704.39 | 1.21× | 1.22× | 1.01× |

The last two columns come from a third variant that recomputes by column. The incremental state starts
to pay between 3 and 7, but the column traversal it forces still costs 7% there, so the net crosses
over between 7 and 15. Over four runs of the same binary the net ratio moved by 0.18 to 0.34% at 3, 7
and 15 and by 3.3% at 31, and the ranking held in every run at every size. `ops/reduce.hpp`'s 15.9×
for a sliding sweep is a single plane's count, and does not carry over to this caller.

`cornerMinEigenVal` does not choose between the two on `blockSize`: one device and one frame size
cannot place that threshold, and an x86-64 run had the opposite sign at 3 (1.19× in the sliding form's
favor) with spreads past 50%.

### The selection's order is its specification

The reference's four steps, from `gftt.cpp`:

1. `maxVal` is the maximum over the whole map, border included.
2. Responses strictly above `maxVal * qualityLevel` survive.
3. A survivor must equal the maximum of its 3×3 neighborhood. The outermost row and column are never
   candidates.
4. Survivors are sorted strongest first, and accepted greedily at the minimum distance until
   `maxCorners`.

**Suppression comes before spacing, and swapping them changes the answer.** Suppression removes a
point beside a higher one whether or not that one is ever accepted; spacing removes only a point close
to an accepted one. Take A = (10, 10) with response 100, B = (13, 10) with 99 and C = (14, 10) with
98, at `minDistance` 3.5. Suppression first deletes C, then A rejects B: the result is {A}. Spacing
first would accept A, reject B, and accept C, four pixels from A: a corner one pixel from a stronger
response that was itself thrown away. `Corner.SelectionOrder_PinsNmsBeforeDistance` asserts both.

**Ties are broken by later raster position, which is the reference's rule.** Equal responses are common
here: a checkerboard ties everywhere, and counts over a 3×3 window take few values. `gftt.cpp` sorts
pointers into the map with `greaterThanPtr`, whose last arm compares addresses ("Ensure a fully
deterministic result of the sort"), so on a contiguous map the later position comes first.
`impl::CornerStronger` is that rule on coordinates. The direction decides real output: with
`minDistance` 3 and equal responses at (1, 1) and (3, 1), the reference keeps (3, 1).

**No grid is needed.** The reference searches a grid of `cvRound(minDistance)` cells, which is exact, so
comparing against every accepted corner gives the same set. At 200 corners that is cheap and needs no
allocation; `impl::spacingFilter` narrows it to the rows that can conflict.

### The border

BORDER_REFLECT_101 was chosen for the derivative partly because a zero fill would put an edge around the
whole frame for this operation to find. `Corner.BorderRing_*` checks it: a blank frame and an all-ones
frame give zero corners at every word type and block size, and the same frames through a
BORDER_CONSTANT derivative do give the ring, so the check can fail.

The response's own border differs from the reference's by design. binCV clips a window at the frame
edge where `cv::boxFilter` replicates, so the response is smaller in the outermost `blockSize/2` rows
and columns. At `blockSize` 3 those are never candidates, so all it can move is `maxVal`, and only
downward. At larger blocks it reaches inside and is a real difference.

### Why three rows are enough

The frame's response map is 4 bytes per pixel where every image plane is one or two bits: 1,228,800 B at
640×480, 71.4% of the whole frontend's peak. The streaming form keeps only the three rows the 3×3
suppression reads. Two properties of the selection are global, and both survive in one pass:

1. **The threshold is a filter that can be applied last.** A neighbor below the threshold can never
   beat a center above it, so the candidates are the raw 3×3 maxima `A` filtered by the threshold.
2. **The strongest K raw maxima, filtered afterwards, are the set the map form ranks.** Let `S` be the
   maxima above the threshold. The order compares the response first, so anything stronger than a member
   of `S` is in `S`, and therefore `topK(A) ∩ S = topK(S)`. K is the caller's `capacity`, the buffer
   the map form already uses.
3. **`candidatesTruncated` needs one `float`.** It means `|S| > capacity`, which holds exactly when the
   strongest discarded maximum is above the threshold.
4. **A running threshold prunes without changing the answer.** On a flat plateau every pixel is a 3×3
   maximum, so keeping every raw one would be a heap operation per pixel. The running maximum only
   rises, so the running threshold never exceeds the final one, and what it rejects is not in `S`.

The carry beside the caller's candidate array is 16 B. `Corner.Streaming_*` compares the two forms element for
element: count, positions, order and flags.

Each form's cost on a Raspberry Pi 4 at 640×480, `uint32_t`, `blockSize` 3, ten launches:

| Form | Detector, ns/px | Corner peak | Pipeline peak |
|---|---|---|---|
| frame map | 25.36 | 1,333,848 B | 1,721,568 B |
| streaming | 24.10 | 112,744 B | 500,464 B |

The streaming form is the faster too (1.05× here, 1.18× on x86-64), and loses its lead at large blocks
where the sliding accumulator pays. This sweep of its time over the map form's was taken before the
selection stages were optimized, so its first column is out of date:

| `blockSize` | 3 | 7 | 15 | 31 |
|---|---|---|---|---|
| `uint32_t` | 0.77 | 0.92 | 1.00 | 1.08 |
| `uint64_t` | 0.77 | 0.93 | 1.03 | 1.13 |

A caller at a block past the crossover should take the map form, and will usually want the map anyway. A
two-pass streaming form, once for the maximum and once to select, measured 1.71× the one-pass form's
time for the same peak, and does not ship.

The comparison with OpenCV, its two denominators and the working sets are in
[the features report](reports/features.md).
