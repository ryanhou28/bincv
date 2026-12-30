# binCV on Cortex-M7 — STM32H753ZI

A bare-metal target for the NUCLEO-H753ZI: binCV where there is no hardware population
count and no vector unit, and 1 MB of RAM in five banks. Everything in this directory is the
harness; binCV itself is `bincv_core`, the same headers every other target compiles.

**The assembled feature tracker runs here at the reference sequence's full 752×480,
bit-identical to the x86-64 host on every frame, in 511,848 bytes — or 237,960 with its
derivatives made where they are read, 175,184 detecting on a grid** — section 3. Sparse stereo, the five-point RANSAC
and sub-pixel corner refinement run here too, each against the host's output (sections 5
to 7).

## Build, flash, run

Needs an `arm-none-eabi` GCC on `PATH` (or `BINCV_ARM_TOOLCHAIN_DIR` pointing at one).

```bash
cmake -S . -B build-m7 \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-cortex-m7.cmake \
      -DBINCV_BUILD_EMBEDDED=ON -DBINCV_BUILD_TESTS=OFF \
      -DBINCV_USE_OPENCV=OFF -DBINCV_BUILD_BENCHMARKS=OFF
cmake --build build-m7          # one image per benchmark, below
```

**One image per benchmark**, each named after its own translation unit
(`bincv_m7_reduce.cpp` is `bincv_m7_reduce`), for the reason there is one host binary per
benchmark: `scripts/check_figure_staleness.py` ages a figure when a file its image compiles
changes, and one image compiling every kernel would age every figure on every edit.
`m7_harness.cpp` is what they share — bring-up and the command loop.

| image | command | what it measures |
|---|---|---|
| `bincv_m7_reduce` | `REDUCE` | population count without an instruction (section 1) |
| `bincv_m7_dense` | `DENSE` | dense disparity at both word types (section 2) |
| `bincv_m7_track` | `TRACK`, `SET lkwc`, `SET rt`, `SET nc`, `SET gs`, `SET resp`, `SET lkar` | the assembled feature tracker over a sequence (section 3) |
| `bincv_m7_track_ondemand` | `TRACK`, `SET lkwc`, `SET rt`, `SET nc`, `SET gs`, `SET resp`, `SET lkar` | the same tracker, its derivatives made where they are read (section 3) |
| `bincv_m7_track_grid` | `TRACK`, `SET lkwc`, `SET rt`, `SET nc`, `SET gs`, `SET topup` | the on-demand tracker detecting on a grid (section 3) |
| `bincv_m7_sensor` | `SENSOR` | the sensor stage by part, DSP arms on and off (section 4) |
| `bincv_m7_areahalf` | `AREAHALF`, `TAILSWEEP` | the sensor stage at half size, fed full-size rows; the stage at 188 and 94 wide (section 8) |
| `bincv_m7_sensorband` | `BAND`, `MICRO` | the sensor stage as a camera's band interrupt runs it (section 13) |
| `bincv_m7_sensorbin3` | `BIN3` (and `BAND`, `MICRO`) | the same source with `BINCV_M7_BIN3`: a stereo rig with one camera binned on its sensor, three stages a band (section 14) |
| `bincv_m7_cycles` | `CYCLES` | what single instructions cost on this core: the model the DSP arms are written against (section 4) |
| `bincv_m7_stereo` | `STEREO` | sparse stereo by stage, its arms off and on (section 5) |
| `bincv_m7_essential` | `ESSENTIAL`, `ESSENTIALDUMP` | the five-point RANSAC, scoring both ways; the models and masks in full (section 6) |
| `bincv_m7_subpix` | `SUBPIX`, `SUBPIXDUMP` | `cornerSubPix`; the points in full (section 7) |
| `bincv_m7_blockmatch` | `BLOCKMATCH` | block matching seeded from a guess, a point's cost on level 0 (section 12) |
| `bincv_m7_lkstages` | `TRACK` | diagnostic only, never a published figure: `track` by stage |

`m7_reference` (a host benchmark) prints what the `*DUMP` commands print, from the same
scene sources, and `scripts/m7_dump_compare.py` holds one to the other value by value.

The images are driven from the host by **`scripts/m7_host.py`**:

```bash
scripts/m7_host.py flash bincv_m7_reduce            # through the ST-LINK's drive
scripts/m7_host.py run PING CLOCK REDUCE            # one session, replies printed
scripts/m7_host.py launches -n 10 --image bincv_m7_reduce \
    -o docs/reports/logs/m7-reduce-cortex-m7-launches.log REDUCE STACK
```

`launches` is `run_launches.sh` for the board: it builds the image from the current tree,
flashes it, and takes N launches, each one a system reset so caches, stack and statics start
cold. Its log carries the same header the host runners write, `# sources:` included, so a
figure taken on the board goes stale when the code under it moves, like any other.

Every exchange is a request and a reply: the host sends a command line, the board answers
with lines ending in `OK` or `ERR`, and binary data only travels when the board has asked for
exactly that many bytes, so nothing the board times includes the link and its receive FIFO
cannot overrun. The link runs at 4 Mbaud over the ST-LINK's virtual COM port and moved 3.7 MB
without a CRC failure. Under WSL2 the COM port stays on the Windows side and
`scripts/m7_bridge.ps1` pipes it to a socket, which needs no administrator; the ST-LINK's
drive is flashed by ejecting it first, because Windows otherwise reports the copy as
corrupted.

**The images replace newlib-nano's `memcpy`, `memmove` and `memset`** with word-wide ones
([string.c](string.c)). Nano builds all three as byte loops, and binCV's kernels call them: the
sensor stream copies the row a later push still reads, and GCC compiles a kernel's own
zero-filling loop into a `memset` call — thirty-two of them in the tracker image. Against
nano's, the sensor stream was 13% faster when it copied every row it was given (section 4
reads them in place now) and dense disparity 14% (section 2): the logs before and after are
in the repository's history. A build on nano pays that, whatever it runs.

The tests do not build for this target as a whole (`threads/pool.hpp` needs `<thread>`,
which newlib does not supply), which is why `BINCV_BUILD_TESTS=OFF` above.
`scripts/verify_cortex_m.sh` is the compile gate: it builds the 37 suites that can be built
at 32-bit `size_t` and links every image; it does not run them.

## The clock, and how it is checked

**480 MHz**: PLL1 from the ST-LINK's 8 MHz clock in HSE bypass, `DIVM1 = 2`, `DIVN1 = 240`,
`DIVP1 = 2`, voltage scale 0, the AXI and AHB buses at 240 MHz and every APB at 120 MHz,
flash at 4 wait states — the settings Zephyr uses for this board. I+D caches on throughout.

A misconfigured PLL still runs everything, and every number it produces is then plausible and
wrong, so the configured frequency is not trusted: the `CLOCK` command counts core cycles
across one second of the board's 32.768 kHz LSE crystal, through LPTIM1, and every launch
logs it. At 480 MHz the core read **477.80–480.30 MHz** across the launches below,
within 0.5% of nominal. That wander is the ST-LINK's 8 MHz reference
rather than the method — on the internal 64 MHz oscillator the same check read 64.246–64.269
MHz over fourteen checks, a 350 ppm spread that includes the RC oscillator's own drift
([log](../../docs/reports/logs/m7-reduce-cortex-m7-resetclock-launches.log)). **Figures here
are cycle counts, which none of this touches**; milliseconds are converted at 480 MHz and
carry that 0.5%.

The first figures on this board were taken on the 64 MHz reset clock, before this path was
brought up and checked. `-DBINCV_M7_RESET_CLOCK=ON` still builds that configuration, and its
logs sit beside the 480 MHz ones. The two configurations differ in flash wait states (7
at reset), bus ratio and voltage scale, and their cycle counts are close but not equal: the
dense-disparity kernel takes 39,077,852 cycles there and 39,080,267 at 480 MHz
([log](../../docs/reports/logs/m7-dense-cortex-m7-resetclock-launches.log)), and the
population count 201,321 against 204,590. Which setting moves which count was not
isolated. (With newlib-nano's byte-loop `memset`, before `string.c`, the dense counts were
52,595,561 and 46,934,832 — 12% apart — so a figure that leans on the C library inherits
its sensitivity to the bus.)

## What was measured

1. **Population count without an instruction** — four ways to count the bits of a 32-bit
   word, timed inside the bulk reduction that calls them.
2. **Dense disparity at 32-bit pointer width** — the binary dense kernel on an M-profile
   core, at `uint32` against `uint64`.
3. **The assembled feature tracker** at 752×480, against the host frame by frame, with its
   derivatives stored and made where they are read, and detecting on a grid.
4. **The sensor stage**, by part, with and without the DSP extension.
5. **Sparse stereo**: BRIEF, the descriptor stage and the window refinement.
6. **The five-point essential matrix under RANSAC.**
7. **Sub-pixel corner refinement.**
8. **The sensor stage at half size**, fed full-size rows: a 2x2 area downsample fused
   ahead of the median and the edge test, and the stage at widths that are not a multiple
   of 8.
9. **Cores without a double FPU**, priced on this one: the images built for a
   single-precision FPU or none, the corner response read whole from a table, and
   Lucas–Kanade's iterations in `float` and in integers.
10. **Code size for 512 KB parts**, and what section 9 left open: the tracker's flash by
    function, the paths an image carries and never runs, the `Double` form's cost where the
    narrow forms are compiled, the `Fixed` form's one failed point, and the edge cut-off.
11. **Review of sections 9 and 10**: the narrow forms' integer bounds, the `Fixed` form's
    Q16 rounding, what the `Double` form's inline request and a shared range test cost, and
    the edge cut-off on section 8's dispatch.
12. **Block matching from a guess**: what one point costs on level 0, seeded, with its
    window cost out, at the windows and radii a caller re-finding a lost track uses.
13. **The sensor stage toward 1.5 ms a camera**, in the shape a camera's band interrupt
    hands it over: profiled by pass and by placement, and the forms that try to close the
    gap.
14. **A stereo rig with one camera binned on its sensor**: the three-stage band interrupt.
15. **The edge test with its threshold in bit 7**: an edge row with fewer DSP instructions,
    in C and in assembly, measured and removed.
16. **A push of line pairs**: the binned rig's left camera in one push a band.

All at 480 MHz, from the logs named under each table. Every launch returned the same cycle
count to within 0.02%: this core has no frequency scaling, no other process and no OS, so
the run-to-run scatter the host logs exist to measure is not there to measure.

**What moves a figure instead is where the linker puts the code.** Each table is one image, and
the same source linked with its functions in another order times differently. Over six orders
the standard deviation was about 0.1% for RANSAC and the sub-pixel refinement, 0.3% to 1% for
dense disparity and the descriptor stage, up to 1.5% for the sensor streams, 0.6% to 1.8% for a
tracker's `track`, 2% to 3% where doubles are software, and up to 8% for block matching
([#155](https://github.com/ryanhou28/bincv/pull/155)). binVIO's whole frame moves by 0.7% over
sixteen orders, 3.0% end to end (its M-263), and one row that one image put at +5.4% came out at
+1.3% over six ([#141](https://github.com/ryanhou28/bincv/issues/141)). So a difference of under
3% between two images is not resolved by one of each; arms compared inside one image share its
layout.

## 1. Population count

### What is compared

Four ways to count the bits of one 32-bit word, all producing identical results, timed
over `countNonZero` on a 752×480 `BinMat<uint32_t>` (11,520 words per pass) rather than in
isolation:

| arm | what it is |
|---|---|
| **A — shipped** | `impl::popcountWord`, i.e. `__builtin_popcountll`. On this target GCC emits a call to libgcc's `__popcountsi2`. |
| B — portable | `impl::popcountWordPortable`, a 64-bit SWAR sequence inlined. |
| C — SWAR32 | The same SWAR arithmetic as libgcc's, inlined, never widening past 32 bits. |
| D — SWAR32 + DSP | C, with the final byte sum done by `USAD8` (ARMv7E-M DSP extension). |

A is the baseline because A is what a caller gets today. Disassembly showed that A and C
are the same arithmetic — libgcc's `__popcountsi2` is the SWAR sequence — so the only
difference between them is that A is out of line: a `bl` and a `bx lr` per word. B does
genuinely widen to 64 bits and is the largest of the four at 180 bytes.

The rule: find the fastest of the four, prove all four agree bit-for-bit, and report speed
beside code size so the two are weighed together. There is no adopt threshold here; a
threshold is a judgement made per case, and this file records the decision and the grounds
under Result. All four arms are compiled into every image and selected by
`BINCV_M7_POPCOUNT_ARM`, so one firmware times all four in one run and a mis-attached
`#define` cannot silently select one; the four counts must agree, and disagreement is a
failure rather than a footnote.

### Result

Each launch is the median of 7 interleaved repeats; the cycles are the median over ten
launches, which agreed exactly ([log](../../docs/reports/logs/m7-reduce-cortex-m7-launches.log)).
All four arms and `bincv::countNonZero` returned 180,378.

| arm | cycles | vs A | `.text` |
|---|---|---|---|
| **A — shipped** (`__popcountsi2`) | 204,590 | 1.00× | 48 B |
| B — portable (64-bit SWAR) | 377,909 | 1.85× slower | 180 B |
| C — SWAR32 | 216,032 | 1.06× slower | 78 B |
| D — SWAR32 + `USAD8` | 182,058 | 1.12× faster | 78 B |

**Decision at the time: not adopted; arm A stays.** D is the fastest, and the library kept
the slower arm on two grounds: a 1.12× gain on a microbenchmark that counts bits and does
nothing else, and a chip-specific path that must stay bit-exact with the portable one on
every future change with nothing in CI executing it. **The second ground no longer
stands** — an M-profile arm is now judged on its measurement, with its correctness proven
on the board, rather than declined because CI cannot run it — so the decision is open
again. It belongs with the Lucas–Kanade work below, where the counts that remain are
single words, rather than with this loop.

Three things it settled:

- **The call was not the cost.** C removes A's per-word call and is slower by 6%: the M7
  predicts the call perfectly and dual-issues around it, while the inlined SWAR adds
  register pressure the call did not.
- **`USAD8` is the only thing that helped**, and only by removing two shift-adds from the
  tail. There is no cheap win in the per-word counter on this core.
- **B is 1.85× slower than what ships.** `popcountWordPortable` is not what this target
  compiles to (GCC calls libgcc's `__popcountsi2`), and `reduce.hpp` says so.

For scale: 204,590 cycles is **0.43 ms** to count a 752×480 frame at 480 MHz. The first
bring-up expected the AXI SRAM, at half the core clock, to become the limit at 480 MHz; it
did not — the count takes 1.6% more cycles than the 201,321 it takes at the reset clock,
because 46 KB in 0.2 million cycles is far below what the bus delivers.

### The loop, which is where the win was

The arms above change the per-word counter. The thing to change is the **loop**. Four loop
shapes, in `benchmark/reduce_loop_arms.hpp` so the board and the host time the same source,
none using an intrinsic or a target `#if`:

- **L0** — the shipped shape: one accumulator, one call per word.
- **L1** — four independent accumulators, same per-word call.
- **L2** — keep the SWAR's per-byte lanes in an accumulator and pay its horizontal collapse
  once per 16 words instead of once per word.
- **L3** — L2, plus merging word pairs before the nibble step.

| | M7 (no popcount) | x86, no POPCNT | x86, POPCNT |
|---|---|---|---|
| L0 | 1.00× | 1.00× | 1.00× |
| L1 | 1.17× slower | 0.93× | 0.60× |
| **L2** | **0.42×** | **0.12×** | 1.06× |
| L3 | 0.43× | 0.11× | 0.96× |

M7 figures are cycle ratios at 480 MHz, ten launches that agreed exactly
([log](../../docs/reports/logs/m7-reduce-cortex-m7-launches.log); L0 is 205,904 cycles). Host
figures are medians whose run-to-run spread was 49–107%, so only the order-of-magnitude
differences there carry, which is all that is claimed from them.

**L2 is 2.4× faster on the M7 and roughly 8× on x86 without POPCNT**, in plain C++ any
target compiles. The split is by family, not by part: L2 wins wherever the count is a
software SWAR and is neutral-to-slightly-worse where the hardware has an instruction, so
gating it on "no hardware population count" leaves x86-with-POPCNT and aarch64 on exactly
the code they have today. L3 does not beat L2, so what remained was never in the body of
the count. L1 is target-dependent (1.67× faster on x86 with POPCNT, 17% slower on the M7)
and not a candidate. aarch64 was not measured; it has `cnt`, so L2 is predicted neutral or
slightly worse there, and the gate keeps it on its current path either way.

### What it is worth on the feature tracking pipeline: nothing

`benchmark/feature_tracking_profile.cpp`, built with `BINCV_X86_POPCNT` ON and OFF, prices
how much of the pipeline is population count at all (640×480, 140 keypoints, 31×31 window;
host spreads 7–47%, so read the large ratios only):

| stage | POPCNT on | POPCNT off | ratio |
|---|---|---|---|
| LK covariance + setup | 0.483 ms | 1.111 ms | 2.30× |
| corner response sweep | 3.101 ms | 3.503 ms | 1.13× |
| corner selection | 2.413 ms | 2.214 ms | ~1 |
| build | 1.032 ms | 0.992 ms | ~1 |
| whole pipeline | 7.31 ms | 8.12 ms | 1.11× |

L2 applies to none of it. The one popcount-bound stage is the LK covariance, whose
per-window counts are one to two words per row; L2 amortizes a collapse across sixteen
consecutive words, and a window row does not contain sixteen. Nothing on the hot path calls
a whole-frame `countNonZero`. So L2's 2.6× is real and confined to **long contiguous
reductions**, which the public API offers and this pipeline never performs; adopting it for
the pipeline's sake would optimize a loop shape the pipeline does not execute.

Two things this turned up are worth more than L2 was. The pipeline is only 1.11×
popcount-sensitive here, against the 3.75× recorded in the top-level `CMakeLists.txt` for a
different workload on a different machine; that discrepancy is worth resolving before the
3.75× is quoted again. And the biggest stage, the corner response sweep, is not
popcount-bound at all (1.13× where the covariance moves 2.30×); whatever governs it is
elsewhere. Its share of the whole depends on how often detection runs, which is a property
of the caller's duty cycle, not of the operation.

## 2. Dense disparity, and the word-type claim

`denseDisparity.hpp` recommends `uint64` for the binary dense kernel on 64-bit cores, where
it is worth 1.63× on the reference device. On this core every `uint64` operation is
synthesized from register pairs, so that guidance was a claim this target had never tested,
and the compile gate proves the kernel builds at 32-bit `size_t` without proving it runs.

### What is compared

`denseDisparityBinary` at 320×240, 32 disparities, 9×9 — a frame the part's RAM holds with
room to spare (a 752×480 output map alone would be 361 KB of its 512 KB AXI SRAM) — at
`uint32` against `uint64` over the same bits: the `uint64` buffers are byte copies of the
`uint32` ones, and a 320-pixel row has zero padding at both widths. DWT cycles per frame,
median of interleaved repeats, scratch bytes beside them. Correctness gates the timing: the
pair is a known constant shift, the supported region must answer with exactly that
constant, and the two word types' maps must agree byte for byte. There is no adopt
decision: both word types ship and the caller chooses; the header carries the result.

### Result

Each launch is the median of 3 interleaved repeats; the cycles are the median over ten
launches, which agreed to within 0.004% ([log](../../docs/reports/logs/m7-dense-cortex-m7-launches.log)).
Both word types exact on the supported region, and the two maps byte-identical.

| word type | cycles | ms at 480 MHz | scratch |
|---|---|---|---|
| **`uint32`** | 39,080,267 | **81.4** | 6,480 B |
| `uint64` | 49,892,302 | 103.9 | 6,480 B |

**`uint64` is 1.28× slower: the 64-bit guidance inverts at 32-bit pointer width**, as a
core synthesizing every 64-bit ripple from register pairs would suggest, and now as a
measurement — 1.28× at the reset clock too. `denseDisparity.hpp` carries the
width-qualified guidance. The scratch tie is geometry, not a rule: at this width both types
pack the same bytes.

The ratio was 1.41× (40,177,240 against 56,819,546) before
[#143](https://github.com/ryanhou28/bincv/pull/143) and
[#145](https://github.com/ryanhou28/bincv/pull/145). Over six layouts of each image, `uint64`
is 11.1% faster than it was (95% interval 10.7 to 11.5) and `uint32` 2.2% (1.9 to 2.5): GCC
now inlines the `uint64` plane adder, and both changes are the code's rather than the
layout's.

For scale only: a QVGA depth map on a microcontroller in 81 ms, in 6.5 KB of scratch. There
is no comparison against anything else on this part here; this is the kernel's own cost.

## 3. The feature tracker

### What runs

The assembled tracker of [feature-tracking.md](../../docs/reports/feature-tracking.md) —
sensor stage, a 1/2/2/2 pyramid, derivatives, `goodFeaturesToTrack` whenever fewer than 60
tracks survive, pyramidal Lucas–Kanade, the cull — over EuRoC `V1_02_medium` `cam0`, 1,709
frame pairs at **752×480**: the reference sequence at its full resolution, with the reference
pipeline's parameters.

It is **one source on both sides**. `benchmark/frontend_pipeline.hpp` is the benchmark's binCV
half written against views over memory the caller provides, since containers allocate and
this part has a 4 KB heap; the host's `frontend_sequence` runs it, and `bincv_m7_track` runs
the same source here.

Two things differ in shape from the published benchmark, and they are what make the tracker
fit:

- **The sensor stage takes the frame row by row**
  ([ops/medianEdgeStream.hpp](../../include/bincv/ops/medianEdgeStream.hpp)), as a camera
  delivers it, instead of as a whole 8-bit frame with an 8-bit median buffer beside it —
  721,920 bytes at 752×480 that this part could not hold alongside the rest. The stream is
  bit-identical to the two whole-frame calls (`tests/test_median_edge_stream.cpp`).
- **Detection collects candidates into a pool of 8,192** (64 KB) where the benchmark gives
  it an array of 20,000 (240 KB). The bounded-pool `goodFeaturesToTrackStreaming` returns
  exactly the corners an unbounded pool would, sweeping the frame again when the spacing walk
  outruns the pool. The benchmark's array does truncate one of its 82 detections, so where
  it reports 10,279 tracks and 96.4% survival this reports the untruncated answer:
  10,286 tracks, median lifetime 11 frames, 96.5% survival.

The board asks the host for rows and the host answers with them and their CRC-32; no
transfer is inside a timed region.

### Exact against the host, every frame

The board digests every frame's integer outputs — the binary frame, the pyramid, the
derivatives, the corners — and sends Lucas–Kanade's points back as exact float bits; the
host compares both with the same source run on x86-64
([log](../../docs/reports/logs/m7-track-cortex-m7.log)).

| | result |
|---|---|
| integer digests equal | 1,709 of 1,709 frames |
| points bit-identical | 1,709 of 1,709 frames: 0 of 159,510 points differ |
| detections, tracks observed, median lifetime | 82, 10,286, 11 frames |

The integer digests are the guarantee: every integer stage is exact by construction. The
float agreement is an observation about what the two compilers emitted for this source, not
something either was configured to promise.

### Memory

Buffer geometry, so exact; the stack is measured by painting.

| | bytes | bank |
|---|---|---|
| pyramids, two | 152,640 | AXI SRAM |
| derivative ladders | 275,040 | AXI SRAM |
| response ring | 9,024 | AXI SRAM |
| sensor stream rows | 3,008 | D2 SRAM |
| corner pool (8,192) and the kept corners (200) | 67,936 | D2 SRAM |
| tracks | 4,200 | D2 SRAM |
| **everything the pipeline holds** | **511,848** | |
| stack, measured | 7,316 | DTCM |
| flash, the whole image | 142,088 | |

The image compiles Lucas–Kanade's narrow forms in, so that one image can time all three
(section 9); without them its text is 115,216 bytes against 141,980.

The first three rows are the 436,704 bytes the published footprint counts. The pool's
size is a cost in sweeps, never in the answer: 34 of the 82 detections outran it and
swept again, at most three times.

### Speed

Mean cycles per frame over the sequence, at the real duty cycle (82 detections in 1,709
frames):

| stage | cycles per frame | ms at 480 MHz | share |
|---|---|---|---|
| sensor stage | 2,544,121 | 5.30 | 16.3% |
| pyramid | 482,025 | 1.00 | 3.1% |
| derivatives | 448,624 | 0.93 | 2.9% |
| detect | 1,032,816 | 2.15 | 6.6% |
| track | 11,128,695 | 23.18 | 71.2% |
| **the frame** | **15,636,282** | **32.58** | |

For scale only — there is nothing on this part to compare it with yet: a full-resolution
frame through the whole tracker in 33 ms.

The sensor stage was 2,879,702 cycles (6.00 ms) before the median's aligned arm (section 4).
Over six layouts on the sequence's first 60 frames, `detect` is 8.9% faster than before the
response table (section 9; 95% interval 8.1 to 9.8) and `track` 2.6% slower (1.4 to 3.8).
Most of `track`'s cost came with [#138](https://github.com/ryanhou28/bincv/pull/138), which
added the table and the narrow Lucas–Kanade forms: timed step by step over the same layouts,
it accounts for 2.0% (0.9 to 3.1), and which of its changes costs that was not isolated. From
[#144](https://github.com/ryanhou28/bincv/pull/144) on, `track` has moved by −0.5% (−2.3 to
+1.3).

### What moved it

**One image, two arms.** Lucas–Kanade's window-count arm (`impl::lkWindowCountEnabled()`, on by
default where a population count is software) against the per-row count every other target
runs — the published tracking code — over the same 60 frames, both bit-identical to the host
([off](../../docs/reports/logs/m7-track-lkwc0-cortex-m7.log),
[on](../../docs/reports/logs/m7-track-lkwc1-cortex-m7.log)):

| | per-row count | window count | |
|---|---|---|---|
| track, cycles per frame | 89,565,333 | 18,689,106 | 4.79× |
| whole frame | 95,019,040 | 24,142,989 | 3.94× |

Its price is flash: **13,556 bytes**, measured by building the same image without it —
0.7% of this part's 2 MB, and no RAM: the arm adds no buffer. It is on by default on every
core whose population count is software
([#104](https://github.com/ryanhou28/bincv/issues/104)).

What the arm does, against the per-row count's eighty libgcc calls per window row at two bits
per pixel:

- **It counts down the window.** Per-byte partial counts are carried in a register and
  collapsed once per fold, instead of each single-word count being collapsed and widened.
- **It writes the signed gradient in two's complement**, N + 1 planes from the magnitude
  and the sign, so a term costs N(N + 1) counts where `pos − neg` costs 2N² — six a row
  at N = 2, not eight. Counts of one weight are added as nibbles before they are widened,
  so a term carries N + 1 lanes and they stay in registers.
- **It holds the count's masks in registers**, so each `(x >> s) & m` is one Thumb-2
  instruction.
- **It counts less.** An iteration whose displacement floors to the previous one's reuses
  its sums; the previous frame's two sums are carried across every iteration; and when the
  displacement moves by a pixel the taps the two positions share are carried too — every
  move between counted iterations on this sequence was at most a pixel per axis.
- **It reads the next frame straight down a column**, one row pointer and bit offset per
  plane for the whole window.
- The staged covariance gets the same treatment: the selector-signed gradient in two's
  complement, the squares merged by weight.

**The steps, in order**, each measured on the same 60 frames as it was made. The images
they ran on no longer exist, so these are a record rather than figures to re-take; the A/B
above is the committed measurement. On this part a figure moves by about 1% with unrelated
code — where the linker puts things — so a step smaller than that is not resolved.

| step | track, cycles per frame |
|---|---|
| the published code | 89.75M |
| the residual counted down the window | 47.82M |
| the staged covariance counted down the window | 45.24M |
| register-blocked when the window is staged | 41.48M |
| an iteration that floors to the previous displacement reuses its sums | 34.71M |
| the previous frame's two sums carried across iterations | 33.16M |
| the fold loops unrolled, the term chosen once outside the rows | 33.74M |
| the gradient in two's complement, counts merged by weight before widening | 26.76M |
| the count's masks held in registers | 24.84M |
| tap sums carried across a one-pixel move | 23.18M |
| the term count out of line, staged windows only (−14 KB of flash) | 23.55M |
| the staged covariance in two's complement | 22.24M |
| taps read down a column | 19.94M |
| word-wide `memcpy`/`memset` in the image (above) | 19.50M |

The reuse would apply on any target — Lucas–Kanade's ten integers are a function of the
window and the integer displacement only — but it runs only under this arm, and the arm is
compiled only where it is the default: a change that would move the x86-64 or Pi figures is
measured there in its own right, not carried in with microcontroller work.

**The conversions, through 32 bits.** Each iteration turns its ten window sums into doubles
for the bilinear combination, and its displacement into an integer tap and a fraction — and
the sums are `long long`, the tap a `long long` floor. This core's floating-point unit
converts 32-bit integers in one instruction and 64-bit ones not at all, so each of those
sixteen conversions an iteration was a call into libgcc, and `__aeabi_l2d` finishes in the
soft-float adder. None of the values comes near 2³¹, and a value that fits 32 bits converts
to the same double, or the same integer, either way; so on M-profile each conversion takes
the 32-bit instruction when its value fits and the 64-bit routine otherwise
(`BINCV_LK_NARROW_CONVERT`, switchable with `SET nc`). On the same 60 frames, both arms
bit-identical to the host ([off](../../docs/reports/logs/m7-track-nc0-cortex-m7.log),
[on](../../docs/reports/logs/m7-track-nc1-cortex-m7.log)):

| | the 64-bit conversions | through 32 bits | |
|---|---|---|---|
| track, cycles per frame | 19,970,686 | 18,689,061 | 1.069× |
| whole frame | 25,425,348 | 24,143,749 | 1.053× |

2,976 bytes of flash, measured the same way, and no RAM. What it removes is a cost per
iteration rather than per window row, so its share grows as the window shortens.

**Detection** runs three changes of its own. The 3×3 response's square root comes from a
table on M-profile (`BINCV_CORNER_ROOT_TABLE`, switchable with `SET rt`): a 3×3 window's
counts are 0 to 9, so the discriminant has a hundred values, and the table holds their
correctly rounded roots inside `minEigenValue`'s own double expression — the same float.
It costs 2,984 bytes of flash, measured the same way, and over the 60 frames above, whose
one detection sweeps three times, it takes `detect` from 2,402,108 cycles a frame to
1,640,966 — 1.46×, the frame 3.1%
([off](../../docs/reports/logs/m7-track-rt0-cortex-m7.log),
[on](../../docs/reports/logs/m7-track-rt1-cortex-m7.log)). The scalar suppression compares the responses' bit patterns
rather than the floats, which order the same way because a response is never negative, and
which a Cortex-M branches on without moving flags out of the FPU. And the pool orders its
candidates by one 64-bit compare. Over the sequence those took `detect` from 1,410,239
cycles a frame to 1,195,793, while its pool shrank from 240 KB to 64 KB and 34 of the 82
detections sweep more than once; the sweep's skip of empty groups (below, under the grid's
top-up) then took it to 1,083,175, and the response table (section 9) to the 1,032,816 above.

### Derivatives where they are read

The derivative ladders are 275,040 of the 511,848 bytes, and nothing reads them but the
tracker's window staging and the detector's sweep. Both can make what they read instead:
`LKLevelOnDemand` ([ops/opticalFlowOnDemand.hpp](../../include/bincv/ops/opticalFlowOnDemand.hpp))
stages each window's derivative words from the previous frame as it stages the window, and
`goodFeaturesToTrackStreaming` over a `GradientSource` derives three gradient rows as its
sweep reaches them. The stored form stays the default; a caller picks by what it constructs.
`bincv_m7_track_ondemand` is the tracker built that way, over the same 1,709 frames
([log](../../docs/reports/logs/m7-track-ondemand-cortex-m7.log)):

| | stored derivatives | made where read | |
|---|---|---|---|
| everything the pipeline holds, bytes | 511,848 | 237,960 | −54% |
| derivatives, cycles per frame | 448,624 | 0 | |
| detect | 1,032,816 | 1,062,134 | |
| track | 11,128,695 | 11,242,377 | |
| **the frame** | **15,636,282** | **15,326,495** | |
| integer digests, points | equal, bit-identical | equal, bit-identical | |

In this pair of images, making the derivatives where they are read takes detection 2.8% more
cycles and tracking 1.0% more, against the 448,624 the derivative stage no longer takes, and
the frame 2.0% fewer. It holds less than half: 1,152 bytes of gradient rows replace 275,040 of
ladders, and the measured stack is 7,084 bytes against 7,316. Over six layouts of each
tracker, on the first 60 frames, on-demand tracking costs 2.0% more (95% interval 0.7 to 3.3)
and the frame moves −0.3% (−1.3 to +0.7), so what these images establish is the memory at no
cost in frame time, rather than a speed-up. How
much the tracking pays moves with where each build puts its code: one arm, the narrowed
conversions, measures 1.069× in the stored image and 1.055× on demand
([off](../../docs/reports/logs/m7-track-ondemand-nc0-cortex-m7.log),
[on](../../docs/reports/logs/m7-track-ondemand-nc1-cortex-m7.log)). The
window must stage — a word wide and `kStagedMaxRows` tall — or every point is reported lost.

### Detection on a grid

`bincv_m7_track_grid` is the on-demand tracker detecting with `gridCorners`
([ops/gridCorners.hpp](../../include/bincv/ops/gridCorners.hpp)) instead of
`goodFeaturesToTrackStreaming`: the reference's detection gridded — one corner in each cell
the reference spacing wide (34 pixels), the same quality level, window and cap of 200
(`frontend::gridParams`) — over the same 1,709 frames, with the same lifecycle
([log](../../docs/reports/logs/m7-track-grid-cortex-m7.log)). It is a different detector, so
it is a different tracker; the table is what a caller choosing between them weighs:

| | `goodFeaturesToTrackStreaming` | `gridCorners` |
|---|---|---|
| everything the pipeline holds, bytes | 237,960 | **175,184** |
| detections | 82 | 51 |
| cycles a detection | 22.1 M, 1 to 3 sweeps | **12.6 M, one sweep** |
| detect, cycles per frame | 1,062,134 | 376,180 |
| points tracked over the sequence | 159,510 | 199,970 |
| track, cycles per frame | 11,242,377 | 14,011,640 |
| **the frame** | **15,326,495** (31.9 ms) | **17,420,389** (36.3 ms) |
| tracks observed, median lifetime, survival | 10,286, 11 frames, 96.5% | 9,716, 14 frames, 96.6% |
| integer digests, points | equal, bit-identical | equal, bit-identical |

The grid drops the 64 KB pool for 2,760 bytes of slots, never sweeps twice, and its tracks
live longer, so it detects less often. Its frame costs more because each detection fills the
cap — 200 corners where the spacing walk often finds fewer — so a quarter more points are
tracked; per point tracked the cost is the same, 120 thousand cycles in both.

**A top-up skips the cells it has.** This tracker re-detects from nothing when too few tracks
survive; a frontend that keeps its tracks instead detects in the cells they leave empty,
passing `gridCorners` how many each cell holds. With `skipFullCells` the full cells are left
out as a mask would leave them, and the form that derives its gradient clears it more than
two pixels from any open cell, so a full cell's responses are computed only where an open
neighbour's suppression reads them. `SET topup 1` times that detection after every frame,
over the cells the live tracks hold — `gridParams`'s grid, both settings — while the tracker
runs on unchanged ([log](../../docs/reports/logs/m7-track-grid-topup-cortex-m7.log), 299
frames):

| | `skipFullCells` off | on | |
|---|---|---|---|
| a top-up detection, cycles | 16,285,209 | 12,172,662 | 1.34× |
| corners over the 299 frames | 41,631 | 41,631 | |
| frames whose corners differ | | 0 | |

The two settings mean different things — with it on, the relative threshold is a fraction of
the strongest response in the open cells rather than in the frame — and on these frames they
returned the same corners every time; `GridCorners.SkipFullCellsIsTheMaskOfOpenCells` holds
the setting to the mask it stands for. What it saves grows with the share of cells full.

The ratio was 1.42× (17,786,821 against 12,567,803) in the image before: over six layouts of
each, on the first 60 frames, detection with the setting off is 10.7% faster than it was and
with it on 3.3%, so less is left to skip.

**The sweep reads only the groups that can hold a corner** (`BINCV_CORNER_GROUP_SKIP`, on by
default on M-profile, switchable with `SET gs`). The bit-sliced response already knows which
eight-pixel groups have no gradient anywhere in their window, since it skips their gather, and
it now hands that on as a bitmap: the running maximum and the suppression walk only the groups
that may be non-zero, adjacent ones merged into one run. A zero response is never a candidate
while the running threshold is non-negative, and while it is negative the sweep reads every
pixel, so the work changes and the corners do not. The same 299 frames, both settings in the
image the switch was decided on, which is older than the table above's
([off](../../docs/reports/logs/m7-track-grid-topup-gs0-cortex-m7.log),
[on](https://github.com/ryanhou28/bincv/blob/b200207/docs/reports/logs/m7-track-grid-topup-cortex-m7.log)):

| a top-up detection, cycles | every pixel | marked groups | |
|---|---|---|---|
| `skipFullCells` on | 14,126,067 | 12,567,803 | 1.12× |
| `skipFullCells` off | 18,726,614 | 17,786,821 | 1.05× |

Today's image still gains 1.10× to 1.12× from it with `skipFullCells` on, over four layouts
and 60 frames. It costs 4,944 bytes of flash in the grid tracker's image (4,584 in the stored
tracker's), measured by building without it, and 192 bytes of stack; `Corner.GroupSkipIsTheSweepThatReadsEveryPixel`
holds it to the sweep that reads every pixel, over every form and three kinds of mask.

### What this does not claim

**No comparison.** Nothing here is measured against OpenCV or any other library on this part
([#108](https://github.com/ryanhou28/bincv/issues/108)).

**One sequence**, at one resolution. At 376×240 the reference parameters break down —
spacing 33 pixels apart leaves room for fewer tracks than the 60 the lifecycle demands, so
the tracker re-detects on almost every frame — and a smaller frame needs its own parameters,
not these.

## 4. The sensor stage, with the DSP extension

On a core with no vector unit the widest arithmetic is the ARMv7E-M DSP extension's four
byte lanes in a general register. The median and the edge threshold each have an arm on it
(`__ARM_FEATURE_SIMD32`, the compiler's own macro; switchable at run time like every vector
arm): a byte min or max is `usub8` then `sel`, an absolute difference two `uqsub8`, and
`usub8` against the threshold leaves each lane's answer in its GE flag.

### What an instruction costs here

`bincv_m7_cycles` times single instructions in blocks of 32
([log](../../docs/reports/logs/m7-cycles-cortex-m7-launches.log)). Three of its rows shaped the
arms:

- **An unaligned word load takes 3 cycles**, where aligned ones issue two a cycle. The edge
  test reads each pixel's left and right neighbours, a byte either side, so two such loads
  per four pixels were a quarter of the row.
- **A DSP SIMD instruction issues one a cycle, and `uqsub8` takes two to deliver** where
  `usub8` and `sel` take one. Forms that trade the GE flags for saturating arithmetic have
  fewer instructions and measured slower.
- **An immediate shift, and an `orr` with a shifted operand, issue beside a DSP
  instruction.** So the word one byte along, `(c >> 8) | (q << 24)`, costs no DSP slot.

### The edge test on aligned rows

When the three rows are 4-byte aligned, the edge row takes each pixel's neighbours out of
the middle row's own aligned words by those shifts, keeps its thresholds on the GE flags,
and gathers eight pixels' bits at once: `sel` picks each lane's bit out of a constant and
one `usad8` sums the four lanes into a byte. A width that is not a multiple of 8 ends in a
partial chunk, whose words past the row are read as zero without being loaded (section 8);
that form is taken from 188 wide (`impl::edgeAlignedTailMinWidth`), the width it was
measured faster at, and a row of whole chunks compiles without its code. Any other row takes
the unaligned arm, so the switch (`impl::edgeAlignedRowEnabled`) must make no difference on a
row a byte off alignment, and it does not (below). GCC's scheduling pass before register
allocation makes this loop spill, so the row is compiled with that pass off: 1.19× on the row.
1,196 bytes of flash.

### The median on aligned rows

The reference L (`kMedianReferenceL`) takes, at a pixel, the pixel above, the pixel itself
and the one to its right, with zero past the row's end. When the rows are 4-byte aligned and the width is a multiple
of 4, the right-hand word is funnel-shifted out of the row's own aligned words,
`(s >> 8) | (n << 24)`, instead of loaded a byte off alignment; past the last word the next
word is 0, which is the zero fill. Three `usub8`/`sel` pairs make a median of three for four
pixels. The arm takes any three-sample pattern of that kind: two samples in column 0 and
one in column +1 on the same row as one of them (the L, the L turned down, or with the
right-hand sample on the row above). Any other row or pattern takes the unaligned arm
(`impl::medianAlignedRowEnabled`), and a row a byte off alignment times the same with the
switch on or off. 976 bytes of flash on the tracker's image.

### The stream reads the caller's rows where they are

A push no longer copies the rows it is given: the medians read them in place, and only the
rows the next push's first median still reaches back to are kept — for the reference's L the
last one, one row in sixteen when rows arrive sixteen at a time. The stream holds four rows
instead of five, 3,008 bytes at 752 wide, and each starts on a word boundary when its scratch
does, so the edge rows it hands over take the aligned arm.

### Speed

`bincv_m7_sensor` runs every row of both parts, and the aligned edge arm over all four of its
predicates at thirteen thresholds either side of 0, 128 and 255, against the portable arms
before it times anything, and the stream pushed sixteen rows at a time over the whole frame
with the arms on and with the median's unaligned arm, each against the portable arms; 0 values
differ ([log](../../docs/reports/logs/m7-sensor-cortex-m7-launches.log)). Cycles for 480 rows
of 752, median of 5:

| | portable | DSP arm | |
|---|---|---|---|
| median rows, the unaligned arm | 4,367,421 | 1,255,591 | 3.48× |
| median rows, the aligned arm | | **879,371** | 1.43× the unaligned |
| median rows a byte off alignment, aligned arm on / off | | 1,609,469 / 1,608,901 | its gate excludes them |
| edge rows, the unaligned arm | 7,535,905 | 2,347,118 | 3.21× |
| edge rows, the aligned arm | | **1,389,874** | 1.69× the unaligned |
| edge rows a byte off alignment, aligned arm on / off | | 2,465,244 / 2,464,456 | its gate excludes them |
| the stream, a row a push from rows in the cache | 13,453,373 | 2,533,066 | 5.31× |
| the same, the median's unaligned arm | | 3,092,036 | |
| **the stream, sixteen rows a push from a frame** | 12,276,295 | **2,360,486** | 5.20× |
| the same, the median's unaligned arm | | 2,911,195 | |

The last rows are the shape of a caller whose rows arrive in blocks and are checked as they
land: each block of the frame is read once before it is pushed. The image before the median's
aligned arm timed the median at 1,179,948 and the sixteen-row stream at 2,694,698; the same
code times 1,255,591 and 2,911,195 here, so arms are compared inside one image. In the tracker
the stage went from 4,246,284 to 2,879,702 cycles a frame with the edge arm and the in-place
stream, and to 2,523,370 with the aligned median; the tracker of section 3 now reads 2,544,121.

### Toward two milliseconds a frame: the rule, written before measuring

A camera's sensor stage at 752×480 cost 2,879,702 cycles a frame in the tracker (6.0 ms),
and a caller binarizing two cameras on the board pays it twice inside its camera interrupts.
The ask is about 2 ms a frame (about 1M cycles); 3 ms (1.44M) is still worth having. Three
changes are measured, each behind its own run-time switch so one image times both sides:

- the median on aligned rows, its right-hand sample funnel-shifted out of aligned words
  instead of loaded a byte off alignment (`impl::medianAlignedRowEnabled`);
- the edge test with its threshold in bit 7 by a saturating add and four bits gathered by
  one multiply, four pixels a step (`impl::edgeSatGatherEnabled`, against `edgeByte8`);
- the stream making each median row in the same pass as the edge row above it
  (`impl::medianEdgeFusedEnabled`, against the two passes).

The rule:

- **Exact, or nothing ships.** The host suites, `bincv_m7_sensor`'s comparisons (every row
  of both parts against the portable arms, the edge arm over four predicates at thirteen
  thresholds, the stream pushed sixteen rows at a time against the portable arms over the
  whole frame) at 0 differences, and the tracker over the full sequence bit-identical to
  the host on every frame.
- **Each change ships if it is faster on its own part by more than the ~1% layout band**,
  timed against the arm it replaces in the same image, and a case its gate excludes times
  the same with its switch on and off. Saturating edge forms measured slower than the GE
  flags before (above); if this one does too, it is dropped.
- **Memory does not grow:** the stream's scratch stays 3,008 bytes at 752 wide, and no
  allocation or deep stack enters a push, which runs in a camera's interrupt. Flash and
  stack are reported as facts.
- **The result is judged against the ask in the tracker's cycles a frame:** at or under
  about 1M it meets it, at or under 1.44M it is the 3 ms worth having, and above that it is
  reported as partial, for the owner to weigh.

### Toward two milliseconds a frame: the result

**Partial: 2,879,702 to 2,544,121 cycles a frame in the tracker, 1.13×, 5.30 ms** (2,523,370
in the image it was decided on). Exact on
every check: the comparisons above at 0 differences, the tracker bit-identical to the host
on all 1,709 frames ([log](../../docs/reports/logs/m7-track-cortex-m7.log)), the host suites
green. The stream's scratch stays 3,008 bytes; the tracker's measured stack is 7,316.

- **The median on aligned rows ships:** 1.43× on its part, 1.21× on the stream.
- **The saturating edge test is dropped:** 0.92× against the GE-flag arm on the same rows,
  as the saturating forms before it.
- **The fused pass is dropped:** 0.92× to 0.96× against the two passes. Neither is in the
  library; each was measured behind its own run-time switch in the same image, as the rule
  above says.

Why 2 ms is out of reach in C on this formulation: the median needs seven DSP instructions
per four pixels and the edge test about twenty more with its loads and gather, near thirty
for both; at the 1.5 instructions a cycle these loops measure, 752×480 is about 1.8M cycles
before stores and loop overhead, where the ask is 1M.

## 5. Sparse stereo

### What runs

The sparse rectified matcher of [ops/stereo.hpp](../../include/bincv/ops/stereo.hpp) — BRIEF
descriptors, the descriptor stage along the epipolar row, the Hamming-window refinement with
its parabola — over the host benchmark's synthetic pair: a smoothed random 752×480 frame
and the same frame shifted 21 pixels, 500 keypoints a side, 256-bit descriptors, disparities
0 to 64, 11×11 windows. The board builds the pair from the host's own source
([benchmark/stereo_scene.hpp](../../benchmark/stereo_scene.hpp)) a row at a time, so one 8-bit
frame serves both sides: described and binarized as the left, then shifted in place into
the right.

### Exact against the host

Both frames' bits, both descriptor sets and the 500 matches digest equal to the x86-64
host's `stereo_benchmark` ([log](../../docs/reports/logs/m7-stereo-cortex-m7-launches.log)).
The matcher is integers until the parabola, whose double comes from three integer scores
with no multiply-add to fuse.

### Speed

Cycles, median of 5:

| | published | with the M-profile arms | |
|---|---|---|---|
| BRIEF, one frame | 1,711,570 | | |
| descriptor stage | 4,710,989 | 1,647,599 | 2.86× |
| refinement stage | 8,793,503 | 1,328,164 | 6.62× |

Matching a frame pair — both stages, one call — takes 2,980,394 cycles, 6.2 ms, where the
published stages take 13.5 million between them.

**A keypoint's usability is decided before the refinement starts**, in a loop of its own that
flags every pair holding a NaN, an infinity or a coordinate past 2^24. Inside the refinement
loop the test makes GCC 14 stop inlining the window score into the scan, up to 1.1× the cycles.
The two arms share one scan and one parabola
([#145](https://github.com/ryanhou28/bincv/pull/145)), and over six layouts that costs neither:
against the code with a copy in each arm, the staged arm moves +0.20% (95% interval −0.19 to
+0.59), the per-row one −0.25% (−0.47 to −0.03) and both stages together +0.16% (−0.02 to
+0.34).

**Refinement reads its windows once** (`BINCV_STEREO_WINDOW_COUNT`, where a population count
is software; `impl::stereoWindowCountEnabled`). The published stage scores eleven
disparities a keypoint by re-extracting both frames' rows for each and counting every word
whole — with libgcc's `__popcountsi2`, on this core. The arm stages the left window, and a
right strip holding the window at every disparity it can score, one word a row each; a score
is then a shift, an XOR and a count whose byte lanes are added down the window and collapsed
once. The window and the strip must lie inside their frames and the strip fit 32 bits —
`winW + 2 × refineRadius + 2` — and a keypoint that does not takes the published path. At
radius 12 no strip fits, and the two time the same, 20,717,029 cycles against 20,720,923:
the check that the arm runs where it is said to. 1,137 bytes of flash.

**The descriptor stage tests rows on bit patterns** (`BINCV_STEREO_INTEGER_ROW_GATE`,
M-profile; `impl::stereoIntegerRowGateEnabled`). The published stage tests all 250,000
left–right pairs here with a float subtraction and two comparisons, and on this core a float
comparison reaches a branch only through the FPU's flags, while the two-sided test's branch
goes either way at random: 19 cycles a pair. With `yL` fixed, the right rows the test passes
are one interval of floats, because `y − yL` rounds monotonically in `y`, and so one interval
of their bit patterns read as ordered integers. The arm finds that interval once per left
keypoint — from where float arithmetic puts its ends, `yL ∓ rowTol`, galloping outward and
evaluating the published comparison itself — and a pair becomes one integer range check on
the bits as they lie in memory, which on one side of zero are already in order. A NaN passes
the published test and lies in no interval, so a call holding one, or a left keypoint that
is not finite, takes the published path. 6.6 cycles a pair, and 2,209 bytes of flash.

BRIEF is 12 instructions a tested pair of pixels and takes 13 cycles a pair: its samples are
byte loads scattered over a 31×31 patch of the 8-bit frame, which sits in AXI SRAM because
that is where the caller put it. Nothing here was changed in it.

Both stages hold nothing but their inputs and outputs; the refinement arm stages 248 bytes
on the stack.

## 6. The five-point essential matrix under RANSAC

### What runs

`findEssentialMat` ([ops/essential.hpp](../../include/bincv/ops/essential.hpp)) — and
`findEssentialMatRealRoots`, the same estimation over a minimal solver built for a part like
this one — over three scenes of
[benchmark/essential_scene.hpp](../../benchmark/essential_scene.hpp): points seen by two
cameras a known rotation and translation apart, in normalised coordinates, with a planted
share of outliers — 200 and 500 correspondences at 30%, 1,000 at 50% — threshold 0.002 and a
cap of 500 iterations. The scene is built without trigonometry, so the board and the host
start from the same bits. Double precision throughout, on the M7's double-precision FPU; the
solver's working set is stack, the inlier flags two bits per correspondence of caller
scratch.

### Against the host

| | 200 at 30% | 500 at 30% | 1,000 at 50% |
|---|---|---|---|
| iterations, inliers — both solvers | 26, 140 | 25, 352 | 134, 508 |
| inlier mask — both solvers | identical | identical | identical |
| the model, largest difference from the host's | 5.6e-15 | 4.5e-12 | 4.8e-11 |
| the same, real-root solver | 6.2e-15 | 4.5e-12 | 4.8e-11 |

**The models differ in their last bits, and the reason is the compiler, not the kernel.**
GCC's default `-ffp-contract=fast` fuses the solvers' multiply-adds into the M7's
`vfma.f64`, and the x86-64 baseline has no FMA to fuse them into. Built with
`-ffp-contract=off`, both solvers' models are the host's to the bit in all three scenes, as
is everything else — newlib's `cos`, `sin` and `log` gave glibc's answers here
([default](../../docs/reports/logs/m7-essential-cortex-m7-launches.log),
[contraction off](../../docs/reports/logs/m7-essential-nofpcontract-cortex-m7-launches.log);
`scripts/m7_dump_compare.py` against `m7_reference essential --dump`).

### Speed

Cycles for the whole estimation, median of 3:

| | 200 at 30% | 500 at 30% | 1,000 at 50% |
|---|---|---|---|
| published, scoring by the residual | 78,473,605 | 139,760,093 | 374,373,743 |
| published, the squared test | 78,136,526 | 138,904,382 | 366,564,431 |
| published, the float scorer — this core's default | 76,940,764 | 135,880,622 | 336,021,006 |
| **real-root solver**, the float scorer | **14,416,699** | **19,638,561** | **147,052,022** |
| ms at 480 MHz, the defaults: published → real-root | 160.3 → **30.0** | 283.1 → **40.9** | 700.0 → **306.4** |

And their parts, from the same log: a five-point solve, over 200 samples of the last scene
drawn five at a time, costs 3,385,124 cycles published and **419,743** real-root — **8.06×**;
scoring costs 238 cycles a correspondence by the residual, 191 by the squared test and 143 by
the float scorer.

**The published solver's cost is its root finder.** The solve's cost moves with the sample,
because its root finder iterates until it converges, 92 to 208 passes a solve on these
scenes. On the host's instruction counts over the three scenes the solver is 73% of the
estimation and scoring 23%, and inside the solver the Aberth–Ehrlich iteration that finds
the degree-10 polynomial's roots is 80% — all ten roots, complex, to a step of 1e-14, with
two double divides per pair of roots per pass — and the Jacobi eigendecomposition that
recovers each root's `(x, y)` is 15%.

### A solver built for the part

`fivePointEssentialRealRoots` shares the published solver's system — the nullspace, the ten
cubics, `det M(z)` from the same eleven nodes, one source for both — and replaces the two
steps that are nearly all of its cost:

- **Only the real roots, isolated between the derivative's.** Between two consecutive real
  roots of `p'`, `p` is monotone, so it holds one root there exactly when it changes sign.
  The highest derivative is linear; each lower one's roots are bracketed by the one above,
  and polished by Newton's method held inside the bracket. About 10 n² operations for
  degree n, where the simultaneous iteration costs that per pass. A tangent root, which
  changes no sign, is looked for at a root of `p'` and accepted by the published finder's
  own near-real test, translated.
- **Each root's `(x, y)` from one elimination** with complete pivoting on `M(z)` itself,
  instead of an eigendecomposition of `M^T M`, which squares the condition number.
- Its Chebyshev nodes are tabulated, so it links no trigonometry.

**Its accuracy is its own, and it is held to every bound the published solver is held to.**
Every accuracy case in `tests/test_essential.cpp` runs for both solvers at the same bounds,
and they return the same figures: the planted E recovered on 196 of 200 samples, 4.70
solutions a call, every solution epipolar; 25 of 25 scenes cleanly separated; inlier counts
within 5% of `cv::findEssentialMat` on 12 of 12 scenes and on three degenerate geometries;
epipolar error under noise 0.000409 against OpenCV's 0.000392. Solution by solution, the two
agree wherever the problem is well conditioned — every published solution within 1e-10 of
satisfying the essential constraints has a real-root counterpart within 4.1e-9 on x86-64
and 1.5e-7 on aarch64 — and
differ, both inaccurate, where it is not: 2.3% of solutions on planted poses
(`Essential.RealRootSolverAgreesWhereWellConditioned`). On the board's three scenes the two
find the same inliers in the same iterations.

Its stack is the published solver's, 5,512 bytes on this core — the peak is the cubic
construction the two share — and its code 20,896 bytes against 21,316, with no `cos` or
`sin` behind it. The published solver's own code is untouched: it compiles to the same
instructions as before on x86-64 and aarch64.

**With the solve cheap, scoring is what is left** at large point counts: at 1,000
correspondences about 81 of the real-root estimation's 147 million cycles are scoring — 134
iterations, about 4.2 hypotheses each (848 solutions in the 200 samples above), 1,000
correspondences, 143 cycles a test — and 56 million the solves. At 200 the solves are three
quarters of it.

**The squared test** (`BINCV_RANSAC_SQUARED_TEST`, M-profile, `impl::ransacSquaredTestEnabled`)
decides each point's `residual < threshold` on squares wherever the squares decide it —
outside a band of 2⁻²⁰ either side of the threshold, eight times the float rounding the
residual takes — and takes the square root and the divide, two of the slowest instructions
this core has, only inside it. Every decision is the published one: the masks, the
iterations and the models are identical with it on and off, and
`Essential.SquaredTestDecidesAsTheResidual` holds it to the residual at thresholds placed on
each residual and one float either side. Inside the band the residual is the published one
to the bit only if the compiler fuses the two copies of it alike, and on this board it does:
both are nine fused multiply-adds, seven multiplies and six adds.

**The float scorer** stands in front of it (same switch, and
`impl::ransacFloatScorerEnabled`): per hypothesis E goes to single precision once, and per
correspondence the residual's numerator and denominator are computed in float beside bounds
on their error — every float rounding, fused or not, and E's own: `12 u m L1 L2` on the
numerator and `36 u m² (L1² + L2²)` on the denominator, with `m` the largest entry of E,
`L = |x| + |y| + 1` and `u = 2⁻²⁴`. A correspondence whose whole interval lies inside the
threshold, with 2⁻¹⁸ to spare, is an inlier however the double arithmetic would round; one
wholly outside is an outlier; anything else — and anything outside the range where the
products stay finite and normal — goes to the squared test. So every decision is still the
residual's: the tests hold it there at thresholds on each residual and one float either side,
at coordinates 300 times larger, and on random matrices at the points where only the
denominator vanishes, which is the case its bound exists for and which an essential matrix
never presents. 143 cycles a correspondence against 191.

Together the two are worth what scoring is worth — 1.02× at 200 correspondences and 1.11×
at 1,000, on the published solver — for 1,914 bytes of flash.

### When the rotation is known

`essentialFromKnownRotation`
([ops/essentialKnownRotation.hpp](../../include/bincv/ops/essentialKnownRotation.hpp)) is
handed the rotation between the frames — a gyroscope's, on a device that has one — and
estimates only the translation: two correspondences fix it, as a cross product of the two
planes they confine it to. The `KNOWNROT` command runs it over the same three scenes, given
their planted rotation exactly, at the same threshold and cap:

| | 200 at 30% | 500 at 30% | 1,000 at 50% |
|---|---|---|---|
| iterations, inliers | 7, 140 | 7, 352 | 16, 508 |
| inlier mask | the five-point's, and the host's | the same | the same |
| the model, largest difference from the host's | 1.7e-16 | 1.1e-16 | 2.2e-16 |
| cycles, refitting the translation over the consensus set (the default) | **238,115** | **571,138** | **2,532,432** |
| cycles, without the refit | 209,488 | 511,843 | 2,457,575 |
| ms at 480 MHz, real-root five-point → known rotation | 30.0 → **0.50** | 40.9 → **1.19** | 306.4 → **5.28** |

A two-point solve is 331 cycles, against the real-root five-point's 419,743, and the stopping
rule asks for a quarter to an eighth of the hypotheses, so what is left is scoring — the same
float scorer, inherited. The models differ from the host's in their last bits for the
reason the five-point's do, and built with `-ffp-contract=off` they are the host's to the
bit; the masks are the host's either way.

**The rotation is taken as exact**, and that is the whole trade: a real gyroscope's bias,
noise, calibration and timing error land in every residual, and whether this estimator keeps
the five-point's consensus under them is a property of the device it runs on, which these
scenes do not have. They measure the cost, not that.

## 7. Sub-pixel corner refinement

### What runs

`cornerSubPix` ([ops/subpix.hpp](../../include/bincv/ops/subpix.hpp)) over the 200 corners
`goodFeaturesToTrackStreaming` finds in the stereo scene's left frame
([benchmark/subpix_scene.hpp](../../benchmark/subpix_scene.hpp)), from the binarized
frame's 1-bit signed derivatives: 11×11 window, 40 iterations, ε 0.001. The scene is random
texture, so the derivatives are dense — 84 of a window's 121 pixels carry a gradient — and
that is the operation's expensive case: its word-wise skip of flat pixels has little to skip.

### Against the host

All 200 refined points are the host's to the bit
([log](../../docs/reports/logs/m7-subpix-cortex-m7-launches.log)).

### Speed

Cycles for the 200 corners, median of 5: **94,240,086**, 471,200 a corner (196 ms at 480 MHz).

**This is `cv::cornerSubPix`'s walk, and the walk is the cost.** The window is sampled at the
sub-pixel position, as OpenCV samples it, and on this scene the walk runs 30.8 window sums a
corner. The rounded-anchor kernel this image measured before ran 3.4: re-anchoring on the
rounded position reaches a fixed point within a few steps, which is why it was cheap and why
it was a different refinement (7,588,395 cycles, ending a median of 0.73 px from
`cv::cornerSubPix` on real frames). A sample also costs a little more to reach — 114 of a
window's 121 are visited against 84, since its blend reads one column and one row beyond its
own — but not to compute: about 134 cycles of double-precision arithmetic each, against 131
before.

The Gaussian mask is a stack buffer sized for the largest window, 3,844 bytes whatever the
window is, and the rows a window reads are staged in 792 more — together under a third of
this harness's 16 KB stack.

### What sections 5 to 7 do not claim

**One synthetic scene each**, chosen so the board can build it from the host's own source,
which is what lets its output be held to the host's. They price kernels, not a pipeline: a frontend that calls them sets its own
keypoint counts, windows and thresholds, and the descriptor stage's cost in particular grows
with the product of the two sides' keypoint counts. **No comparison** against another library
on this part ([#108](https://github.com/ryanhou28/bincv/issues/108)).

## 8. The sensor stage at half size

A frontend running at 376×240 behind a 752×480 camera needs half-size edge bits from
full-size rows. `resizeAreaHalf` (ops/resizeAreaHalf.hpp) averages each 2×2 block,
`(a + b + c + d + 2) >> 2`, which is `cv::resize` with `INTER_AREA` at an exact factor of two
and is held to it bit for bit on the host. `AreaHalfMedianEdgeStream`
(ops/areaHalfMedianEdgeStream.hpp) takes full-size rows two at a time, boxes each pair into a
ring of half-width rows and runs the sensor stage's median and edge rows on them in place:
5 rows of 376, 1,880 bytes of scratch, and no row copied.

Two other ways reach the same bits, and the stream is judged against the better of them:
boxing the frame and then streaming it, which holds a 90,240-byte half frame, and boxing a
block of rows into a staging buffer and pushing that to `MedianEdgeStream`, which holds the
staged rows (8 × 376) beside that stream's own 4 rows (4,512 bytes) and copies one row a push.

The same image times the stage at 188×120 and 94×60, the widths a quarter- and
eighth-size frame has. Neither is a multiple of 8, which the edge test's aligned row needs
for whole chunks, and 94 is not a multiple of 4, which the median's needs. The edge test's
aligned row takes a row's last, partial chunk through a load that reads the bytes past the
row as zero without loading them, from 188 wide (below). The median's aligned row was given
the same treatment, measured slower at 94 wide, and is not in the library: it still needs a
multiple of 4.

### The rule, written before measuring

- **Exact, or nothing ships.** On the board: the box's SWAR and DSP arms against its scalar
  body over the whole frame; the fused stream and the staged one, with every box arm and the
  sensor arms with and without their aligned rows, against the portable chain over the whole
  frame; the stream at 376, 188 and 94 wide with the aligned rows on, the edge's off and all
  off, against the portable arms; all at 0 differences. On the host: the suites green,
  `cv::resize` matched at 8 and 16 bits, and the DSP arms held to the same oracles through
  `BINCV_EMULATE_DSP`.
- **The box's default arm on this core is the fastest** by more than the ~1% layout band.
  The DSP arm was timed in three forms: the four
  `uxtab16` of a lane in one dependent chain, the form the arm was first written in; the even
  and odd bytes summed
  in two independent pairs and joined by a plain add; and half the outputs by `uxtab16`,
  half by SWAR, so DSP and plain ALU instructions can issue side by side. The default form
  is the one whose fused stream is fastest, if it beats the chained form by more than the
  band; otherwise the chained form stays. SWAR is the default where DSP is absent if it
  beats the scalar body by more than the band.
- **The fused stream ships as the half-size stage if it takes no more cycles a frame than the
  staged form, within the ~1% band**, both timed in one image with the DSP box: it holds
  1,880 bytes against 4,512. If it is slower by more than the band, the 2.6 KB it saves
  against the cycles it costs is a trade for the owner, reported, not decided here.
- **The tails ship if exact and faster than what they replace by more than the ~1% band**:
  at 188 wide against the edge's aligned rows off (the median's were already on there), at
  94 wide against both off. At 752 wide, whose rows never reach the tail code, the re-taken
  `bincv_m7_sensor` must time within the ~1% band of its previous log (the stream, sixteen
  rows a push, 2,376,697), or the change to the loop's last word cost the common case.
- Reported as facts: the stage against the 752×480 stream it replaces, against the
  376×240 stream alone (what a sensor that bins in its own pixel array leaves to do), the
  milliseconds at 480 MHz, flash and stack.

### What it measured

Every launch of a sitting returned the same cycle count to within 0.1%
([AREAHALF log](../../docs/reports/logs/m7-areahalf-cortex-m7-launches.log),
[SENSOR log](../../docs/reports/logs/m7-sensor-cortex-m7-launches.log)). Every comparison in
the rule's first item: 0 differences. The figures below are from one image, whose
settings outside each comparison are the library's defaults: the tree-form DSP box, and the
median's and edge's aligned rows on, the edge's partial-chunk rows from 188 wide.

**The box.** Cycles for one 752×480 frame, median of 5:

| arm | cycles | |
|---|---|---|
| scalar body | 919,713 | |
| 32-bit SWAR | 604,031 | 1.52× the scalar body |
| DSP, chained | 538,866 | 1.12× SWAR |
| **DSP, tree (the library's)** | **528,146** | 1.14× SWAR |

SWAR passes its rule, so it stays the default where the DSP extension is absent. The third
DSP form, half the outputs by SWAR, was slower than both others alone and inside the stage.
Only the tree form is in the library.

| the fused stage, 752×480 in, 376×240 bits out | cycles |
|---|---|
| **DSP box, tree (the library's)** | **1,129,099** |
| DSP box, chained | 1,098,233 |
| SWAR box | 1,207,198 |
| scalar box | 1,522,149 |
| DSP box tree, aligned median and edge rows off | 1,467,335 |

**Which DSP form is faster is not settled by these images.** The two forms' code is the same
in every image this section was timed on, and their order turns over with the image around
them. Inside the fused stage, earlier images timed the tree form 4.8% and 6.3% faster
(1,157,212 against 1,234,761 in the latter); this one times it 2.8% slower. Alone over a
frame, an earlier image timed the chained form at 491,944 and the tree at 528,323; this one
times them at 538,866 and 528,146. Each form moves by up to 9.5% between images while its
own instructions do not, which is more than the gap between the forms in any of them and
far more than the rule's ~1% band. The rule as written, read on this image alone, would keep
the chained form; on the earlier ones it chose the tree. With no form reliably the faster,
the library keeps the tree and no switch between them.

**The fused stream against the staged form: passes.** Staged with the same tree box,
1,224,709 cycles, so the fused stream takes 7.8% fewer and holds 1,880 bytes against 4,512.
The staged form with the chained box (1,222,450) is no faster.

**The stage against what it replaces**, in the same image:

| | cycles | ms at 480 MHz |
|---|---|---|
| `MedianEdgeStream` at 752×480, the full-size stage | 2,495,447 | 5.20 |
| **the fused half-size stage** | **1,129,099** | **2.35** |
| `MedianEdgeStream` at 376×240 over a boxed frame, no box | 672,925 | 1.40 |

The half-size stage costs 0.45 of the full-size one. Against a sensor that bins in its own
pixel array, which leaves only the 376×240 stream to do, it costs 1.68×: the box adds
456,174 cycles a frame, 0.95 ms. Stack: 1,196 bytes for the whole AREAHALF command. The
flash the stage adds was not isolated in this image; the edge row's partial-chunk
instantiation is 2,266 bytes of it.

**The tails: the edge's passes at 188 and fails at 94, so it runs from 188.**

| stream | defaults | edge's partial chunk at every width | edge's aligned rows off | all aligned rows off | |
|---|---|---|---|---|---|
| 188×120 | **226,266** | (the default) | 266,652 | 306,903 | the edge tail 1.17× |
| 184×120 (a multiple of 8, for scale) | 198,190 | | | | |
| 94×60 | 104,578 | 105,589 | (the same arms as all off) | 102,449 | the edge tail **0.97×** against all off |

At 94 the partial-chunk row is 3% slower than the unaligned arm, so it is off there by
default (`impl::kEdgeAlignedTailMinWidth`, which this sitting set at 188, the width it was
measured faster at; section 9 measures the widths between, and section 11 sets the cut-off
from them). The gate's own check does
not read the ~1.00× it should: at 94 wide the defaults, which run the same arms as all
aligned rows off, time 0.97× against them, 2,129 cycles a frame. So a 3% difference at this
width is not resolved by this image either, and the 94-wide default rests on the rule as
written rather than on a margin the measurement can see. The median's partial word was
given the same treatment, cost the 94-wide stage 4.8% in an earlier image (105,372 against
100,514 cycles), and was taken out: its aligned rows still need a multiple of 4.

**The 752-wide stream: within the band.** The tail code is compiled into a separate
instantiation of the aligned edge row (`kPartial`), so a row of whole chunks runs the body it
had: on the tracker's image the library changes here leave every function's instructions
identical except the edge row's dispatch, which tests one more condition on the
partial-chunk path only. `bincv_m7_sensor`'s sixteen-row stream times **2,360,486** against
2,376,697 before the tails, 0.7% faster, and its aligned median and edge rows are within
0.4% of their figures then (879,342 and 1,394,132; section 4 has the rest).

## 9. Cores without a double FPU

Many cores a small drone or camera carries have a single-precision FPU (Cortex-M4F, M33,
Xtensa LX7) or none (RISC-V cores such as the GAP8's). There, every `double` operation is a
call into libgcc's software routines, tens of cycles each. This section prices binCV's
`double` on such cores by building the same images for them and running them here.

**`BINCV_M7_FPU`** (cmake/toolchain-cortex-m7.cmake) selects the FPU the images are built
for: `dp`, the H7's own and every figure above; `sp`, `-mfpu=fpv5-sp-d16`, so `float` is in
hardware and `double` in software; `none`, `-mfloat-abi=soft`. An `sp` or `none` image runs
on this part at the same clock and memory, so its time less the `dp` image's is the price of
the missing FPU and nothing else. Those images also link [board_dadd.c](board_dadd.c): the
toolchain's software double add is a unit in the last place off in one case (opposite signs,
exponents exactly 33 apart, a sum that falls a binade), which would part an image from the
host reference it is held to.

Two changes come with the section, each switchable:

- **The corner response from one table.** With the root table on, the 3x3 response still did
  `float(0.5 * (double(xx + yy) - root))` per pixel with a gradient: a conversion, a subtract,
  a multiply and a narrowing, all software without a double FPU. That value depends only on
  `xx`, `yy` and `|xy|`, each 0..9, so `impl::kCornerResponse3x3` holds all 1,000 floats
  (4,000 bytes), filled by the compiler from the same expression. `SET resp 1` selects it.
- **Lucas–Kanade in `float` or in integers** (`LKParams::arithmetic`, `SET lkar 0|1|2`). Each
  `Double` iteration forms four bilinear weights, two right-hand sides from five integer sums
  each, a 2x2 solve and two stopping tests: about 50 software operations without a double
  FPU. `Float` does the same in single precision, with the eigenvalue gate formed as
  `2 det / (S + sqrt(D))` from the exact integer determinant. `Fixed` uses OpenCV's 14-bit
  bilinear weights, an exact 64-bit right-hand side, the displacement in 16-bit fixed point
  and one rounded integer division per component; only the gate and the point's final write
  are `float`, once per point and level. Neither is bit-exact against `Double`, so neither is
  ever a default: a caller chooses one.

### The rules, written before measuring

Every board run below must match its host reference: for `TRACK`, `frontend_sequence --out`
with the same `--lk` and `--response-table`, every frame's digest equal and every point
bit-identical; for `ESSENTIAL` and `KNOWNROT`, the digests `m7_reference essential` prints.
A run that does not match is reported as a failure and decides nothing. Runs are of
`bincv_m7_track_ondemand` (derivatives made where they are read, the 1/2/2/2 ladder: the
configuration binVIO runs) over the first 200 frames of EuRoC V1_02 at 752x480. The band is
this section's 1%: a single run here repeats to within 0.02%, and figures that moved by less
than about 1% between images of the same code have come from code layout (section 8).

1. **The response table is exact or nothing.** `Corner.ResponseTable_EveryWindowCount` holds
   all 1,900 window counts and whole response rows to `minEigenValue`; on the board, `resp`
   on matches the host reference in `dp` and `sp` images.
2. **Its default.** `detect`, mean cycles a frame, `resp` off and on, in the `dp` and `sp`
   images. If the table is no slower in `dp` (within the band) and faster in `sp` by more than
   the band, it becomes the M-profile default. If it is slower in `dp` by more than the band
   and faster in `sp` by more than the band, it becomes the default only where the compiler
   reports no double FPU (`__ARM_FP` without bit 3). Otherwise it stays off. Its 4,000 bytes
   of flash are reported beside the cycles.
3. **The LK forms' accuracy** is `benchmark/lk_arith_accuracy.cpp`'s rule, at 752x480 and
   376x240: a form passes if its count of answers different from `Double`'s (a status that
   differs, or both tracked and more than `epsilon`, 0.03 px, apart) is no larger than a
   control's, the `Double` form on the same points moved 2^-12 px.
4. **The LK forms' speed.** `track` in the `dp`, `sp` and `none` images, `lkar` 0, 1 and 2,
   as cycles per point handed to the tracker (the forms keep slightly different tracks, so
   frames carry slightly different counts). A form is documented as the choice for a core
   without a double FPU if it passes rule 3 and its `sp` cycles per point are below
   `Double`'s by more than the band; for a core with no FPU, the same against `Double` in
   the `none` image. `Double` stays the default everywhere. The `dp` figures are reported:
   whether a narrow form also pays on this part is a question for a caller's own accuracy
   rule, since the points change.
5. **The five-point solver and the cheaper model**, reported as facts: `ESSENTIAL` and
   `KNOWNROT` in the `dp` and `sp` images, per scene, so the known-rotation estimator's
   price without a double FPU stands beside the five-point solver's.
6. **The edge's partial last chunk, a width cut-off.** `TAILSWEEP` (bincv_m7_areahalf) times
   the stream at every even width from 90 to 186 that is not a multiple of 8, the edge's
   aligned rows on and off, after holding both to the portable arms. The cut-off is the
   smallest width W such that at every measured width from W up, the aligned rows are faster
   by more than the band; below W the edge row declines the partial chunk and takes the
   unaligned arm. If the widths that pay do not form such a run from 186 down (a width above
   W that does not pay), no cut-off is set, the tail stays on at every width, and the sweep is
   reported for the owner.


### What it measured

Four sittings. The first ran every rule's measurement on the code the rules were written
against; the second checked what the decisions changed (below, under rule 6 and "What the
changes cost the `Double` form"); the third and fourth timed the fix that check called for
(the fourth re-took rule 4 on it; the third was cut off after its first two runs). The host was busy with other work throughout (load 11 to
25), which no figure here can see: each is a cycle count taken on the board. **Every
`TRACK` run matched its host reference**: in every run of every sitting, 199 of 199 frames'
integer digests equal and every point bit-identical
([logs](../../docs/reports/logs/m7-track-ondemand-fpu-dp-lkar0-resp0-cortex-m7.log), one per
image and setting, named `m7-track-ondemand-fpu-<image>-lkar<n>-resp<n>`).

**1. The response table is exact: passes.** `Corner.ResponseTable_EveryWindowCount`: 0 of
1,900 window counts and 0 response rows differ. On the board, `resp 1` matched the host
reference in the `dp` and the `sp` image.

**2. Its default: on, wherever the root table is.** `detect`, mean cycles a frame, first
sitting ([logs](../../docs/reports/logs/m7-track-ondemand-fpu-sp-resp1-cortex-m7.log),
`m7-track-ondemand-fpu-<image>-resp<n>`):

| image | `resp 0` | `resp 1` | |
|---|---|---|---|
| `dp` | 911,037 | **838,277** | 8.0% fewer cycles |
| `sp` | 1,967,090 | **878,552** | 2.24x faster |

The table is no slower with the double FPU and faster without it, both by more than the
band, so it is the M-profile default: `BINCV_CORNER_RESPONSE_TABLE_DEFAULT` now follows
`BINCV_CORNER_ROOT_TABLE_DEFAULT`. Its 4,000 bytes of flash were already in every image that
compiles the switch, on or off. With it, detection built for a single-precision FPU costs
within 5% of what it costs with the double FPU.

**3. The forms' accuracy: `Float` passes, `Fixed` fails.** `lk_arith_accuracy`, EuRoC V1_02,
every fifth frame pair of 1,710 frames
([log](../../docs/reports/logs/lk-arith-accuracy-x86_64.log)):

| | points | different answers | status flips | median distance | p99.9 | largest |
|---|---|---|---|---|---|---|
| **752x480** | 31,794 | | | | | |
| `Float` | | **0** | 0 | 0 px | 6.1e-5 px | 3.6e-4 px |
| `Fixed` | | **4** | 0 | 3.1e-5 px | 6.6e-3 px | 0.11 px |
| control, `Double` moved 2^-12 px | | 7 | 0 | 0 px | 0 px | 3.93 px |
| **376x240** | 15,666 | | | | | |
| `Float` | | **0** | 0 | 0 px | 3.1e-5 px | 1.3e-4 px |
| `Fixed` | | **1** | 0 | 2.4e-5 px | 6.7e-3 px | 1.01 px |
| control | | 0 | 0 | 0 px | 0 px | 8.6e-3 px |

`Float` agrees with `Double` on every point at both sizes, 97% or more of them to the bit. `Fixed`
has fewer different answers than the control at 752x480 and one more at 376x240, a point
both forms tracked and left 1.01 px apart, where the control changed nothing. The rule asks
for both sizes, so `Fixed` fails it. Its typical point is as close as `Float`'s (a median of
3e-5 px); what it fails on is one point in 15,666 that settles somewhere else, which `Double`
itself does for 7 points in 31,794 when its input moves by 2^-12 px.

The same benchmark at `epsilon` 0.1 px (`--eps 0.1`, every form and the tracker, with a
different answer then needing 0.1 px), reported and deciding nothing: `Float` 0 different
answers at both sizes; `Fixed` 5 at 752x480 against the control's 2, and 1 at 376x240
against 0. A coarser stopping step does not rescue `Fixed`.

**4. The forms' speed: `Float` is the choice without a double FPU.** `track`, cycles per
point handed to the tracker (28,942 points over the 199 frame pairs in every run: the forms
kept the same tracks). These are the fourth sitting's, on the code as it now stands (the
inlining change under "What the changes cost the `Double` form" moved them; the first
sitting's figures are within 3.3% of these and gave every verdict below the same way):

| image | `Double` | `Float` | `Fixed` |
|---|---|---|---|
| `dp` | 105,887 | 98,908 (6.6% fewer) | 103,121 (2.6% fewer) |
| `sp` | 183,445 | **99,411 (45.8% fewer)** | 104,834 (42.9% fewer) |
| `none` | 192,655 | **145,659 (24.4% fewer)** | 116,655 (39.4% fewer) |

and the whole frame, mean cycles (ms at 480 MHz), `resp 0`:

| image | `Double` | `Float` | `Fixed` |
|---|---|---|---|
| `dp` | 19,334,743 (40.3) | 18,320,044 (38.2) | 18,932,818 (39.4) |
| `sp` | 31,728,099 (66.1) | 19,506,200 (40.6) | 20,295,757 (42.3) |
| `none` | 33,017,316 (68.8) | 26,181,192 (54.5) | 21,963,213 (45.8) |

`Float` passes rule 3 and is faster than `Double` by far more than the band in the `sp` and
the `none` image, so it is **the documented choice for a core without a double FPU, with or
without a single-precision one**. Without a double FPU, `Double` adds 64% to 71% to the
frame. `Float` and the response table together bring the `sp` image to about the `dp`
default build's own frame: 31.7 M cycles less 12.2 M for `Float` and 1.1 M for the table is
18.4 M (38.4 ms), against 18.7 M (39.0 ms) for the `dp` build with the table on and the
narrow forms compiled out; both are sums of savings measured in separate runs. `Fixed` is
the fastest form with no FPU at all, 20% fewer cycles a point than `Float` there, but it
failed rule 3 and is not documented as a choice: a caller whose own accuracy rule admits it
may still select it. `Double` stays the default everywhere. In the `dp` image `Float` is
6.6% faster, and since it changes points, that is for a caller's own rule. Stack: 7,668 to
7,860 bytes in every run.

Flash: the `bincv_m7_track_ondemand` image measured here is 135,080 bytes for `dp`, 143,016
for `sp` and 145,224 for `none` (the software `double` and `float` routines). Against the
image built from the code before this section (117,332 bytes of text), the `dp` one carried
17.6 KB more: the 4,000-byte table and the `Float` and `Fixed` forms, which a program
carries whether it selects them or not, because the form is chosen at run time. That is
paid on a core that has no use for them, so after this sitting the narrow forms became a
compile-time choice as well (`BINCV_LK_NARROW_FORMS`): compiled by default only where the
compiler reports no double FPU (`__ARM_FP` without bit 3, or no FPU; RISC-V without D), and
on request anywhere else; the tracking images request them so one image times all three.
Built for `dp` without them, the image's text is 121,624 bytes, the 4,000-byte table and
292 bytes over the earlier code; with them (and the inlining fix below), 141,284.

**5. The five-point solver and the cheaper model.** `ESSENTIAL` and `KNOWNROT`, cycles for
each scene's whole RANSAC ([dp](../../docs/reports/logs/m7-essential-dp-fpu-cortex-m7-launches.log),
[sp](../../docs/reports/logs/m7-essential-sp-fpu-cortex-m7-launches.log)):

| scene | five-point, real-root, `dp` | `sp` | known rotation, `dp` | `sp` |
|---|---|---|---|---|
| 200 points, 30% outliers | 14,417,441 (30.0 ms) | 88,396,820 (184.2 ms) | 238,106 (0.50 ms) | 647,356 (1.35 ms) |
| 500 points, 30% outliers | 19,639,699 (40.9 ms) | 94,501,560 (196.9 ms) | 571,178 (1.19 ms) | 1,360,005 (2.83 ms) |
| 1,000 points, 50% outliers | 147,048,238 (306.4 ms) | 531,003,470 (1,106.3 ms) | 2,532,097 (5.28 ms) | 3,550,748 (7.40 ms) |

One solve: five-point real-root 419,744 cycles in `dp`, 3,267,272 in `sp` (7.8x); the
published five-point 3,385,115 and 46,138,063 (13.6x); the two-point known-rotation
solve 332 and 4,517. Without a double FPU the five-point RANSAC
costs 3.6 to 6.1 times more and the known-rotation one 1.4 to 2.7 times more, so the gap
between them widens from 34–61x to 69–150x. The `sp` image's models, masks and iteration
counts are the host's to the bit in every scene (software `double` contracts nothing). The
`dp` image's masks and iteration counts are the host's and its models are the ones section 6
publishes, which differ from the host's by the multiply-adds GCC fuses (section 6).

Two counts in the `sp` log to leave alone: the published solver at 1,000 points, scoring by the
residual and by the squared test, passes 2^32 cycles in one call and wraps the 32-bit cycle
counter.

**`sp` moves with code layout more than `dp` does.** The RANSAC loop these images share was
changed in [#157](https://github.com/ryanhou28/bincv/pull/157), whose rule allowed any other row
1% over main as a mean over six layouts. The `sp` five-point rows missed it:

| `sp` row | six layouts, against main | unchanged functions at one address |
|---|---|---|
| real-root solver, 200 points | +1.15% [−1.19, +3.48] | +0.20% [+0.18, +0.21] |
| 500 points | +1.34% [−0.83, +3.52] | +0.47% [+0.46, +0.48] |
| 1,000 points | +1.68% [−0.37, +3.73] | +0.87% [+0.84, +0.89] |
| published solver, float scorer, 200 / 500 / 1,000 points | +1.70 / +1.66 / +1.67% (about ±4.9) | 0.00 / 0.00 / −0.01% |
| one two-point solve | +4.61% [−1.70, +10.92] | −1.20% [−5.25, +2.85] |

Means and 95% intervals. The right column links the same six orders again with every function
the two images share at the same address in both. Both five-point solvers and libgcc's double
routines are byte for byte the same in the two images, so the published solver's excess is where
they landed. The real-root rows do cost 0.2% to 0.9% more: they call `ransac<EssentialModel>`,
which changed. A given build can still land on a slower layout by several percent, and neither
column settles the two-point solve.

**6. The edge's partial last chunk: a cut-off at 98** (section 10 moved it to 124; section
11, sweeping the code as it stands, puts it at 98). `TAILSWEEP`, 3 launches, every width's
median the same to within 0.1% between launches, every width exact against the portable arms
([log](../../docs/reports/logs/m7-tailsweep-cortex-m7-launches.log)). The aligned rows'
speed-up of the whole median-and-edge stream (off cycles / on cycles):

| width | 90 | 92 | 94 | 98 | 100 | 102 | 106 to 186 |
|---|---|---|---|---|---|---|---|
| speed-up | **0.965** | 1.034 | **0.983** | 1.045 | 1.266 | 1.139 | 1.013 to 1.311 |

Every width from 98 up pays by more than the band (the least, 1.013 at 122), and 94 does
not, so **W = 98**: `impl::kEdgeAlignedTailMinWidth`. A row whose width is not a multiple
of 8 takes the aligned arm from 98 wide; below it, the unaligned one. 92 pays on its own and
is given up; the rule asks for a run of widths, and a cut-off that skipped 94 would rest on
one measured point. For the 94-wide eighth frame of section 8, this is the 3% the table
there reported lost.

The image with the cut-off, swept again in the second sitting
([log](../../docs/reports/logs/m7-tailsweep-cutoff-cortex-m7-launches.log)): 90, 92 and 94
now time 0.998, 0.996 and 0.998, the aligned arm declining them as intended (the
check that the gate is where it is said to be), and 98 to 186 are each within 2.5% of the
first sweep. One of them, 122, came in at 1.008, inside the band where the first sweep had
1.013; the rule run on this sweep alone would have put the cut-off at 124. The cut-off stays
at 98, as the sweep it was decided on gave it, and the closeness of 122 is reported here for
the owner: widths whose gain is near the band move across it with code layout.

### What the changes cost the `Double` form

`Double` stays the default everywhere, so what this section's code costs a caller who never
selects a narrow form is measured on its own: the tracking image built from the code before
this section against the current one, 200 frames, in the same sitting, both
matching the host reference on every frame.

| `track`, cycles a frame | before | this section's code | |
|---|---|---|---|
| second sitting, both forms compiled in | 14,773,345 | 15,353,175 | 3.9% more |
| third sitting, `dp` default (forms compiled out) | 14,773,177 | **14,860,585** | **0.6% more** |
| fourth sitting, forms compiled in, inlined again | (14,773,177) | 15,399,879 | 4.2% more |

The first row is a finding, not a price: moving the per-iteration window sums into a helper
the three forms share gave the compiler three callers, and it stopped inlining them into the
`Double` loop. They are inlined there again by request, the narrow forms share one
out-of-line copy, and a `dp` build no longer compiles the narrow forms at all (above). The
second row, the build a `dp` caller gets, is inside the band. The third is a build that
compiles the forms in, as every build for a core without a double FPU does by default:
inlining the sums again did not take it back (the base figure is the third sitting's; the
base image read 14,773,345 and 14,773,177 in two sittings, so the sittings agree), and what
else the forms' presence moves out of the `Double` form's body was not found here. On those
cores `Float` is the documented choice, and `Double`'s 4.2% stands as an open cost (section
10 found it and closed it). `detect` with the table switched off reads 911,235 cycles
against 896,119 before, 1.7% more from the switch's test in the loop; with the table on, the
default, it reads 838,151, 6.5% fewer than before.

## 10. Code size, and the forms' loose ends

A part with 512 KB for code and data together (a GAP8's L2, an ESP32-S3's SRAM) holds a
tracking program only if its code is small. binVIO's image for a no-FPU core carries 203 KB of
binCV at the commit it pins (a2b5d0a), most of it Lucas–Kanade and corner code compiled once
per bit depth and level type. This section measures the tracking images' text by function and
cuts what no configuration runs, and closes what section 9 left open.

**Terms.** *Text* is the image's `.text` as `arm-none-eabi-size` reports it, code and
read-only data. *binCV's text* is the sized symbols whose mangled name is in namespace
`bincv`, aliases counted once. An *on-demand level* is one whose derivatives are made where
they are read (`ops/opticalFlowOnDemand.hpp`); its entry points admit only windows that
stage, one word wide and at most `kStagedMaxRows` tall. A *forms-in* build compiles the
`Float` and `Fixed` forms beside `Double`; the *`dp` default* build is what a caller with a
double FPU gets, `Double` alone. The *base* is the code as section 9 left it. The *head* is
the code at the end of this section, before the changes section 11 made.

### The rules, written before measuring

1. **Exact, or nothing ships.** Every `TRACK` run matches its host reference
   (`frontend_sequence --out`, the same `--lk`): 199 of 199 digests and every point
   bit-identical. `verify.sh` green in all four configurations, `verify_cortex_m.sh` green.
2. **A size cut ships if it moves no result and costs no time.** It must lower the text of
   the `bincv_m7_track_ondemand` image in the `dp` default build or a forms-in build, and in
   the same sitting the `dp` default build's `track` (mean cycles a frame, 200 frames of
   V1_02) must be no more than the band, 1%, above the base's, and the `none` image's
   `Double` `track` no more than the band above the base's (`Double` is what binVIO runs
   there). A cut that fails either time test is taken out and reported. Reported beside it,
   deciding nothing: the text of every tracking image, and of binVIO main's
   `binvio_m7_mobile` for `nofpu-mono` and `h7-mono` built against each binCV.
3. **The `Double` form where the narrow forms are compiled** (section 9 left it 4.2% slower):
   closed if, in the same sitting, a forms-in `dp` image's `Double` `track` is within the
   band of the `dp` default build of the same code. If it is not, the stage breakdown
   (`BINCV_LK_STAGE_TIMING`) of the two is reported for the owner.
4. **The `Fixed` form's one point.** The point (376x240, frame 1045, point 26) was traced
   before this rule was written: at level 0 the `Double` form's first step is 0.029996 px and
   stops under the 0.03 px test; `Fixed`'s is 0.030001 px, so it goes on, and on a window
   whose smallest eigenvalue is small it walks 1.01 px over the next iterations. The two
   steps differ by 5e-6 px, below the Q16 step's own rounding (7.6e-6 px). One candidate is
   tried, chosen for its reason and not for this point: the four bilinear weights rounded
   once from the exact Q16 fraction, as OpenCV rounds them, where the form rounded the
   fraction to Q14 first and the products again. It is kept if it passes `lk_arith_accuracy`'s
   rule (section 9, rule 3) at both sizes, and with it `Fixed` becomes the documented choice
   for a core with no FPU if its `none` cycles a point are below `Float`'s by more than the
   band. If it fails, it is taken out, `Fixed` stays undocumented, and the failure is
   reported as a stopping-test flip.
5. **The edge cut-off's 122.** `TAILSWEEP` taken twice more, 3 launches each, on the current
   code. Each width's speed-up is the median of the four sweeps (section 9's two and these);
   section 9's rule 6 is applied to those medians. The cut-off stays at 98 if it gives 98 and
   moves to what it gives otherwise.

### What it measured

**Summary.** The on-demand tracking image is 19.3 KB smaller in the `dp` default build
(121,624 to 102,280 bytes of text) and 19.6 KB smaller with the narrow forms compiled in, bit
for bit, and its `Double` tracking is 0.2% faster. On-demand levels no longer compile the
paths an unstaged window takes, and two functions the compiler had started to inline are
kept out of line. Those two were also section 9's 4.2%: `Double` with the narrow forms in now
times within the band of the build without them. `Fixed`'s one point is a stopping-test flip;
the one principled fix failed the accuracy rule, so `Fixed` stays undocumented. The narrow
forms are now compiled by default on Xtensa too, and the build that leaves them out and
selects one is tested. Two more `TAILSWEEP`s move the edge's partial-chunk cut-off from 98 to
124, as rule 5 says, at no frame width binCV or binVIO uses.

All times below are `track`, mean cycles a frame over 199 frame pairs of V1_02 at 752x480,
LK `Double` unless named, the response table off (`resp=0`); every run matched its host
reference, 199 of 199 digests and every point bit-identical. The base and the variants that
did not ship were timed in scratch sittings from copies of the tree; their figures are quoted
here and their logs are not kept, because a log's `# sources:` line is taken from the
repository's working tree and would not describe the copy that was built. The published logs
are the head's, taken last.

**1. Where the text was, and what came out.** binCV's sized symbols in the `dp` default
on-demand image at the base, by function, all instantiations together: `trackOnePoint`
13.6 KB, `cornerMinEigenValWordSliced` 11.4 KB, `sweepCornerResponses` 11.2 KB,
`alignedResidualSums` 9.1 KB, `alignedResidualSumsImpl` 8.4 KB, `windowMeanAbsDiff` 7.0 KB,
`stageWindow` 5.6 KB, `alignedResidualSumsWindowCount` 5.0 KB, the corner response table
4.0 KB, `residualSums` 3.3 KB: 99.0 KB of binCV in 120.3 KB of sized symbols. An on-demand
level stages every window (its entry points admit no other), yet each instantiation still
compiled the paths for a window that does not stage: the residual's general path, for windows
wider than a word, and the popcount arm's unstaged branch, both reading stored derivative
planes such a level does not have. A trait (`LkLevelAlwaysStages`) now marks such a level, and
the residual compiles only the staged path for it; the general path is a function of its own
(`residualSumsSpans`) that stored levels still call.

That change alone (change A) failed rule 2: the `dp` default build's `Double` went
from 14,860,582 to 15,426,542 cycles, 3.8% slower. With less code around them, GCC now inlined
the staged popcount arm and the on-demand `stageWindow` into `Double`'s `trackOnePoint`, their
only caller in that build. The popcount arm never runs there (the window-count arm is the
default on M-profile), and `stageWindow` runs once a point and level, so neither belongs in
the loop's function. Kept out of line by request, one at a time, in the second sitting:

| `dp` default build | text | `track` | against base |
|---|---|---|---|
| base | 121,624 | 14,860,512 | |
| change A | 106,280 | 15,426,542 (first sitting; base 14,860,582) | +3.81% |
| A, the popcount arm out of line | 104,504 | 15,003,848 | +0.96% |
| A, that and `stageWindow` out of line (**the head**) | **102,280** | **14,832,455** | **−0.19%** |

The base read 14,860,492 at the end of the second sitting and the head 14,832,654: the sitting
did not drift. Rule 2 passes on the head: text lower in both builds, the `dp` default within
the band (faster), and the `none` image's `Double` 27,264,995 against the base's 28,019,532
(2.7% faster). Two other things were tried and taken out. Kept out of line by request, the
general path grew the stored-level image (`bincv_m7_track`, `dp` default) by 6.7 KB, from
118,700 to 125,420 bytes of text, and binVIO's `h7-mono` image by 6.2 KB, as a separately
optimized copy per depth; it is left to the compiler. And `floorToInteger` inlined in
`Double`'s loop (to answer item 2) made the forms-in `Double` 0.8% slower (14,973,570 against
change A's 14,861,082) and cost binVIO's no-FPU image 5 KB.

Text in bytes (`arm-none-eabi-size`) of every tracking image, the base against the head:

| image | build | base | head |
|---|---|---|---|
| `bincv_m7_track_ondemand` | `dp` default | 121,624 | **102,280** |
| | `dp` forms-in | 141,284 | **121,716** |
| | `none` | 151,252 | **132,260** |
| `bincv_m7_track` (stored levels) | `dp` default | 118,700 | **118,716** |
| | `dp` forms-in | 139,308 | **139,148** |
| | `none` | 149,140 | **149,924** |
| `bincv_m7_track_grid` | `dp` default | 127,616 | **107,840** |
| | `dp` forms-in | 145,596 | **126,956** |
| | `none` | 155,676 | **137,516** |

binVIO main's board image (`binvio_m7_mobile`), built against each binCV. binVIO tracks
stored-derivative levels beside three on-demand ladders, chosen at run time, so it keeps the
general path; and in a build without a double FPU it carries the narrow forms although it
never selects them (it runs `Double` everywhere):

| profile | a2b5d0a (binVIO's pin) | base | head |
|---|---|---|---|
| `h7-mono` | 421,040 | 422,120 | **420,208** |
| `nofpu-mono` | 497,168 | 537,560 | **534,328** |
| `nofpu-mono`, `BINCV_LK_NARROW_FORMS=0` | (no forms) | 498,632 | **497,096** |

What is left of binCV in binVIO's `nofpu-mono` image is binVIO's choice of what to compile,
not code binCV carries for nothing: the narrow forms (37 KB, which `BINCV_LK_NARROW_FORMS=0`
takes out, since binVIO selects `Double`), the stored-level tracker beside the on-demand one
(the general path alone is 15.5 KB), `windowMeanAbsDiff` (about 8 KB, compiled because `err`
and `maxResidual` are run-time arguments, though binVIO passes neither), the five-point
solver beside the known-rotation one, and both corner sweeps (grid and
`goodFeaturesToTrack`).

**2. `Double` with the narrow forms compiled in: closed.** Section 9's 4.2% was the same
mechanism seen from the other side. With the forms in, the popcount arm and `stageWindow`
each had several callers, so the compiler kept them out of line in every form, and `Double`'s
function was the smaller one: at change A the forms-in `Double` (14,861,082) matched the
base's `dp` default to 0.003%, while the `dp` default itself had slowed. At the base, it was
the other way round for the functions change A removed. Kept out of line in both builds, the
head's forms-in `Double` reads 14,762,926 against its own `dp` default's 14,832,455: within
the band, 0.5% faster. Rule 3 closes it. A stage breakdown (`bincv_m7_lkstages` built for
on-demand levels, diagnostic only) was taken in the first sitting and was not needed.

**3. `Fixed`'s one point: a stopping-test flip, and the fix failed.** The candidate (the four
weights rounded once from the exact Q16 fraction, OpenCV's way) gave, under
`lk_arith_accuracy` at 0.03 px: at 752x480, 4 different answers against the control's 7
(pass); at 376x240, **2 against the control's 0 (fail)**: frame 1045 point 26 still walks
1.01 px, and frame 1110 point 40 now differs by 0.042 px. It was taken out, and `Fixed` stays
undocumented. Its point is a window whose smallest eigenvalue is small, where `Double`'s first
step stops 4e-6 px under the 0.03 px test and `Fixed`'s, 5e-6 px longer, does not; any
rounding of the step can land on either side of a test that close. The accuracy log, re-taken
on the head, gives every figure section 9 gave
([log](../../docs/reports/logs/lk-arith-accuracy-x86_64.log)), and `--list` now names each
different answer.

**4. Xtensa, and the build that leaves the forms out.** The default moved into a macro-only
header (`bincv/impl/lkForms.hpp`) and now also compiles the narrow forms on Xtensa
(`__XTENSA__`): GCC's Xtensa port emits single-precision floating point at most, so `double`
is software on every Xtensa core, an ESP32-S3's LX7 included. `test_lk_forms_gate` includes
that header under each core's predefined macros (Cortex-M7 `dp`, M4F, M33, M0 or soft float,
AArch64, RV32IMC, RV32IMAFC, RV64GC, Xtensa with and without an FPU, x86-64), one object per
case, and checks each default; with the Xtensa line removed it fails on both Xtensa cases.
`test_lk_forms_off` is a build with the forms out that selects one: `Double` still tracks,
and `Float` and `Fixed` lose every point (status 0, error 0) where asserts compile away.
`test_assert_abort lk-form-not-compiled` is the same call in a checked build, which must die
with the "not compiled in" message.

**5. The edge cut-off: 124.** Two more sweeps of 3 launches
([1](../../docs/reports/logs/m7-tailsweep-recheck1-cortex-m7-launches.log),
[2](../../docs/reports/logs/m7-tailsweep-recheck2-cortex-m7-launches.log)), each within 0.2%
of section 9's second sweep at every width. Both ran the same image bytes as that sweep (each
log's `# image:` sha256 is `5bcb9173404f`), so the four sweeps are two images, three of them
one: the medians below say how repeatable that image is, not how far layout moves a width. The median speed-up of the four sweeps:

| width | 90 to 94 | 98 | 100 | 102 to 118 | 122 | 124 | 126 to 186 |
|---|---|---|---|---|---|---|---|
| median | declined (section 9's first sweep: 0.965 to 1.034) | 1.042 | 1.248 | 1.035 to 1.181 | **1.009** | 1.104 | 1.022 to 1.302 |

122 does not pay by more than the band, so the unbroken run of widths that pay starts at 124,
and the rule moves `kEdgeAlignedTailMinWidth` there (section 11's sweep, on section 8's
dispatch, puts it back at 98). Widths 98 to 118 that are not a
multiple of 8 now take the unaligned arm and give up 3.5% to 25% each. No frame width binCV
or binVIO tracks is among them: 752, 376 and 188 take the aligned arm either way, 94 the
unaligned one. The committed image, swept
([log](../../docs/reports/logs/m7-tailsweep-cutoff124-cortex-m7-launches.log)): 90 to 122
read 0.987 to 0.999, the aligned arm declining them as intended, and 124 to 186 are each
within 0.3% of the four sweeps' medians.

The head's published logs: `dp` default
([log](../../docs/reports/logs/m7-track-ondemand-fpu-dp-noforms-cortex-m7.log)), forms-in
`Double` ([log](../../docs/reports/logs/m7-track-ondemand-fpu-dp-lkar0-resp0-cortex-m7.log)),
`none` `Double` ([log](../../docs/reports/logs/m7-track-ondemand-fpu-none-lkar0-resp0-cortex-m7.log)),
taken in a third sitting on the head: 14,832,712, 14,763,106 and 27,264,815 cycles, each
within 0.002% of the second sitting's figure for the same code. Section 11 has what the logs
read now.

## 11. Review of sections 9 and 10

A review of the two sections' code found an integer overflow in the `Fixed` form, a
conversion to Q16 that rounded twice, a claim about the `Double` form's portability that
held only without multiply-add contraction, and an inline request whose stated reason the
measurements did not support. The code was also moved onto section 8's dispatch for the
edge's partial chunk (one constant, `impl::kEdgeAlignedTailMinWidth`, and one run-time
switch, `edgeAlignedTailMinWidth()`), whose timing section 8's own changes to the edge row
may have moved. This section records the fixes and the two board measurements they needed.

### The rules, written before measuring

Every `TRACK` run must match its host reference (199 of 199 digests, every point
bit-identical) or it decides nothing. The band is 1%, as in sections 9 and 10.

- **R-A, the edge cut-off on the code as it is.** `TAILSWEEP`, 3 launches, every width held
  to the portable arms; the speed-up is edge-aligned-off cycles over partial-chunk-at-every-
  width cycles, medians of 5. Section 9's rule 6 on this sweep alone: the cut-off is the
  smallest W such that every measured width from W up is faster by more than the band. If
  the widths that pay do not form such a run, the constant stays at section 8's 188 and the
  sweep goes to the owner. Check: below W, the library's defaults must read within the band
  of edge-aligned-off.
- **R-B, the `Double` form's code.** Four builds of the same code differing in (h) the loss
  rules' range test at the `Double` form's three sites, written as the helper
  `originOutOfRange` or spelled out, and (i) `BINCV_LK_ALWAYS_INLINE` on `residualSums` and
  `LkWindowSums::get`, or plain `inline`: v0 spelled out, request on (the code before this
  section); v1 helper, on; v2 helper, off; v3 spelled out, off. Metric: `track`, `Double`,
  mean cycles a frame over 199 frame pairs of V1_02 at 752x480, in four images:
  `bincv_m7_track` `dp` default, `bincv_m7_track_ondemand` `dp` default, `dp` forms-in and
  `none`. (i) The request is dropped if without it (v3 against v0) no image is slower by
  more than the band. (h) With (i)'s decision applied, the helper goes into the `Double`
  form's sites if no image is slower with it by more than the band; otherwise the `Double`
  form keeps the spelled-out test and the helper serves the narrow forms. Text is reported
  beside, deciding nothing. Drift: v0's stored-level image run first and last.

### What it measured

**1. The narrow forms' integer bounds.** With M = w·h·(2^N−1)^2 for a w×h window at bit depth
N, the `Fixed` form's solve forms a numerator up to 16·2^14·M^2, which fits a signed 64-bit
integer only while M < 2^22; at N = 7 and the default 31x31 window it could reach 2^65.8.
The `Float` form casts its sums to 32 bits, which needs M < 2^31. Every depth up to 6 meets
both bounds at 31x31 (N = 6 up to 32x32 for `Fixed`); N = 7 meets `Float`'s and not
`Fixed`'s. A level whose window is past its form's bound now refuses it: an assertion in a
checked build, and every point lost (status 0) where asserts compile away, as a form that
is not compiled in is handled. `Flow.NarrowFormsRefuseAWindowPastTheirBound` holds a 6-bit
level to it: at 33x33, `Double` and `Float` track 816 of 816 points and `Fixed` 0; at 32x32,
`Fixed` tracks. `LKArithmetic`'s documentation states both bounds.

**2. The `Fixed` form's Q16 conversion rounded twice.** `floor(v · 65536 + 0.5)` in `float`
rounds the sum before the floor: over all 2,464,696,320 finite floats with |v| < 10^6, it
gave 8,388,609 results one Q16 step high (half the floats in [128, 256) px, and v just
under 2^-17), against a `long double` reference. It now takes the floor of the exact
product and compares the exact remainder against 0.5: 0 wrong over the same floats, and
`Flow.NarrowArithmeticHelpersAreExact` checks 1,196,538 values at the edges. `Float` does not
use Q16 and is unchanged. `Fixed`'s answers move, and its verdicts do not
([log](../../docs/reports/logs/lk-arith-accuracy-x86_64.log), re-taken):

| `Fixed` against `Double` | different | identical | p99.9 | largest | rule |
|---|---|---|---|---|---|
| 752x480, before | 4 | 4,883 | 6.6e-3 px | 0.113 px | pass (control 7) |
| 752x480, now | 4 | 4,853 | 6.2e-3 px | 0.112 px | pass (control 7) |
| 376x240, before | 1 | 932 | 6.7e-3 px | 1.01 px | fail (control 0) |
| 376x240, now | 1 | 933 | 6.7e-3 px | 1.01 px | fail (control 0) |

At `epsilon` 0.1 px, 5 against the control's 2 and 1 against 0, as before. Over the whole
sequence in `frontend_sequence` (1,710 frames, on-demand levels, `--lk fixed`), the old and
new conversion differ in some bit at 88,528 of the 156,968 slots both tracked: median 3.4e-5
px, p99 0.0042 px, 2 status changes; a track carries its difference forward and slots are
reassigned after that, so 271 slots end more than 0.1 px apart. With `--lk float`, nothing
differs.

**3. The `Double` form's inline request and the shared range test (R-B).** Every run matched
its host reference. The drift runs read 14,674,250 and 14,674,384 cycles, 0.001% apart.

| `track`, cycles a frame | v0: spelled out, request on | v1: helper, on | v2: helper, off | v3: spelled out, off |
|---|---|---|---|---|
| stored levels, `dp` default | **14,674,539** | 14,800,222 (+0.86%) | 14,964,165 | 14,878,468 (+1.39%) |
| on-demand, `dp` default | **14,831,814** | 15,061,444 (+1.55%) | 15,243,040 | 15,144,860 (+2.11%) |
| on-demand, `dp` forms-in | **14,678,594** | 15,052,970 (+2.55%) | 14,801,651 | 15,154,577 (+3.24%) |
| on-demand, `none` | **26,948,605** | 28,389,559 (+5.35%) | 27,336,009 | 27,984,340 (+3.84%) |

Percentages are against v0. (i): without the request, every image is slower by more than the
band (1.4% to 3.8%), so it stays, and its comment now gives this measurement. Section 9's
account of it (the sums kept out of line once three forms called them) is not what these
images show: in the v3 on-demand images the sums are inlined anyway, and they are still
slower. (h): with the request on, the helper at the `Double` form's sites is slower in every
image, by more than the band in three (1.55% to 5.35%), so the `Double` form keeps the
spelled-out test, in `trackOnePoint` and in the x86 batch, and only the narrow forms call
`originOutOfRange`. A call at those sites changes what GCC inlines around it: with the
helper, the `dp` default stored-level image is 5.2 KB smaller (`TapSums::combine` goes out
of line).

Text in bytes of the tracking images:

| image | build | v0 (the code as it now stands) | v1 | v2 | v3 |
|---|---|---|---|---|---|
| `bincv_m7_track_ondemand` | `dp` default | 102,120 | 102,072 | 102,280 | 101,944 |
| | `dp` forms-in | 122,372 | 119,188 | 119,876 | 116,548 |
| | `none` | 132,852 | 129,396 | 130,484 | 126,868 |
| `bincv_m7_track` | `dp` default | 118,732 | 113,548 | 120,876 | 118,700 |
| | `dp` forms-in | 138,652 | 136,140 | 131,100 | 131,180 |
| | `none` | 149,380 | 146,516 | 140,996 | 140,932 |
| `bincv_m7_track_grid` | `dp` default | 107,664 | 105,328 | 108,048 | 108,432 |
| | `dp` forms-in | 127,772 | 123,804 | 125,420 | 123,980 |
| | `none` | 138,412 | 134,220 | 136,220 | 134,364 |

The code as it now stands is v0 in every function of all nine images (each function's
instructions compared with addresses normalized). Where the narrow forms are not compiled it
is also the code before this section: the three `dp` default images are identical to it in
every function, and so, on x86-64 built without the narrow forms (as a library build there
is), are `frontend_sequence`, `lk_memorybound`, `feature_tracking_profile` and
`vio_frontend`. Where the narrow forms are compiled (the forms-in and `none` images, and
`frontend_sequence` by default), the functions that dispatch to them, `Double`'s
`trackOnePoint` among them, changed with the bound check and the gate's new place.

**4. The edge cut-off on section 8's dispatch: 98 (R-A).** `TAILSWEEP`, 3 launches, every
width's ratio within 0.12% between launches, every width exact against the portable arms
([log](../../docs/reports/logs/m7-tailsweep-merged-cortex-m7-launches.log), taken with the
constant at 124 by design). The partial-chunk arm's speed-up, edge-aligned-off over on:

| width | 90 | 92 | 94 | 98 | 100 to 118 | 122 | 124 to 186 |
|---|---|---|---|---|---|---|---|
| speed-up | **0.960** | 1.037 | **0.977** | 1.047 | 1.040 to 1.247 | 1.015 | 1.030 to 1.312 |

Every width from 98 up pays by more than the band and 94 does not, so **W = 98**, and
`impl::kEdgeAlignedTailMinWidth` is 98. This is the third sweep to measure 122: 1.013 in
section 9's first, 1.008 in its second (an image the two re-checks of section 10 ran again),
1.015 here. Its gain sits on the band, and the cut-off moves between 98 and 124 with it; no
frame width binCV or binVIO tracks is between them.

The check reads 0.988 to 1.000 at the widths the constant (124 in this image) declined,
where it should read within the band of 1.00: at 90 and 94, below W, it reads 0.989. The
defaults run the arms edge-aligned-off runs at those widths and took 1,901 to 2,495 cycles a
frame more at widths 2 or 6 past a multiple of 8, and 34 to 814 more at widths 4 past one;
section 8 found the same 2,129 cycles at 94. Where that comes from was not found here. It is
not the arm running where it should not: the arm's own speed-up at those widths is 0.960 to
1.247, and where it does run the defaults read it to within 0.002 (1.096 against 1.097 at
124). The check is reported as failed by 0.1% at 90 and 94, for the owner. The image with the
cut-off at 98, swept in a second sitting
([log](../../docs/reports/logs/m7-tailsweep-cutoff98-cortex-m7-launches.log)): the defaults read
0.989, 1.000 and 0.989 at 90, 92 and 94, the arm declining them, and from 98 to 186 they read
the arm's own speed-up to within 0.11% at every width; every width's speed-up is within 0.12%
of the first sweep's.

**5. The published logs, re-taken.** `dp` default
([log](../../docs/reports/logs/m7-track-ondemand-fpu-dp-noforms-cortex-m7.log)), forms-in
`Double` ([log](../../docs/reports/logs/m7-track-ondemand-fpu-dp-lkar0-resp0-cortex-m7.log)),
`none` `Double`
([log](../../docs/reports/logs/m7-track-ondemand-fpu-none-lkar0-resp0-cortex-m7.log)):
in this section's sitting they read 14,832,047, 14,678,690 and 26,948,546 cycles, each within
0.002% of the first sitting's v0 for the same image, and every point bit-identical to the host.
Against section 10's figures for the same three images (14,832,712, 14,763,106 and 27,264,815), the `dp` default is
unchanged and the forms-in and `none` `Double` are 0.6% and 1.2% faster; this section's
changes and section 8's, which came in with it, were not timed apart. The logs now hold a
later re-take, on `442d6f4`: 15,039,259, 15,152,408 and 27,550,368, which is 1.4%, 3.2% and
2.2% more, points still bit-identical. One image each does not settle moves of that size
(layout alone moves the on-demand tracker's `track` by 1.8%, standard deviation).

**Also changed, measured by the suites rather than the board.** `LKArithmetic`'s
documentation says what each form promises: `Double` is the same on every target where
`double` is IEEE hardware or correctly rounded software and nothing contracts a multiply-add
(GCC fuses by default where FMA exists; [board_dadd.c](board_dadd.c) is the correctly
rounded software add), and `Float`, not `Fixed`, is the choice without a double FPU, as
section 9 measured. The narrow forms now count iterations for the diagnostic histogram and
lap the covariance stage as `Double` does; `Flow.NarrowFormsSamePointsWhetherSumsAreReusedOrRecounted`
holds each to the same points with the window-count arm's reuse on and off (6,392 points
tracked, 0 differ). A RISC-V core with Zdinx (`double` in the integer registers) no longer
gets the narrow forms by default, and `test_lk_forms_gate` has its case. The partial-chunk
arm is tested at all eight residues from 124 to 131 in both stream suites, and at every
width from 8 below the library's cut-off to 7 above it.

## 12. Block matching from a guess

`calcOpticalFlowBlockMatch` can center each point's search on a guess in `nextPts`
(`BlockMatchParams::useInitialFlow`) and report each point's best window cost (`err`, the
fraction of the window's pixels that differ at the integer minimum). The use it was written
for is a VIO frontend on a slow camera finding a track again near where its motion
prediction puts it, after the LK tracker lost it or RANSAC rejected it: a search of a few
pixels around the prediction on level 0, gated on the cost. A seeded point whose answer's
window origin leaves the frame (outside `[-win, width) × [-win, height)`, the LK tracker's
loss rule 3) is lost, since a guess removes the bound the search's reach otherwise puts on
the answer. Off, the operation is what it was: 576,000 point results (four word types, 96
parameter sets, five scenes) were bit-identical to the kernel before the change, and
`test_blockmatch` holds every word type to a digest of 6,480 point results taken from
that kernel.

**Terms.** *Level 0* is the full-resolution frame; the seeded arms search it alone, so a
point costs `(2R+1)² + 5` window scores (the five are the sub-pixel fit: the four
neighbours of the integer minimum and the minimum again). *A point's cost* is
the call's cycles over the scene's 170 points. The scene (`benchmark/blockmatch_scene.hpp`)
is a random 752×480 frame, one pixel in eight set, and the same frame shifted by (5, −3);
each arm's guess is 2 px right and 1 px up of the truth. A window score's cost depends on
the window and where it falls against the word grid, not on the bits, so a random frame
times what an edge frame would.

### The rules, written before measuring

1. **Exact, or there is no figure.** On the board, every seeded arm finds all 170 points
   within half a pixel of the true shift at zero cost (`exact=170`), the unseeded arm (radius
   4 from the old position, which cannot reach a 5 px shift) finds none, and the digest of
   every arm's points, costs and statuses equals `m7_reference blockmatch`'s from the host.
2. **What a point costs, descriptive.** Cycles a point and microseconds at 480 MHz, median of
   5 calls, for each window and radius; reported with the scene's limits above. No decision
   rests on it here: the caller that asked for the operation prices it inside its own frame.
3. **The guess costs nothing.** The seeded arm at radius 4, window 31 against the unseeded
   one at the same radius and window: within 1% (the band section 9 uses), since the two
   score the same number of windows and differ only in where they start.

### Results

`docs/reports/logs/m7-blockmatch-cortex-m7-launches.log`: three launches of
`bincv_m7_blockmatch` (`BLOCKMATCH STACK`) on the NUCLEO-H753ZI at 480 MHz. Every launch
printed the same cycles to the cycle, so the table is any one of them. The `at-prev` arm is
seeded with a guess equal to the previous position: it scores exactly the unseeded arm's
windows, so the two differ only by the seeding's own work. It was added after a first
sitting failed rule 3, to find out why.

| arm | radius | window | exact | cycles a point | µs a point at 480 MHz |
|---|---|---|---|---|---|
| seeded | 2 | 15 | 170 | 50,888 | 106.0 |
| seeded | 4 | 15 | 170 | 136,682 | 284.8 |
| seeded | 6 | 15 | 170 | 271,426 | 565.5 |
| seeded | 8 | 15 | 170 | 453,002 | 943.8 |
| seeded | 2 | 31 | 170 | 131,171 | 273.3 |
| seeded | 4 | 31 | 170 | 358,022 | 745.9 |
| seeded | 6 | 31 | 170 | 714,412 | 1,488.4 |
| seeded | 8 | 31 | 170 | 1,193,773 | 2,487.0 |
| at-prev | 4 | 31 | 0 | 354,619 | 738.8 |
| unseeded | 4 | 31 | 0 | 354,476 | 738.5 |

1. **Exact: passes.** Every seeded arm `exact=170`, the `at-prev` and unseeded arms none,
   and the digest is `ed578271` on the board and from `m7_reference blockmatch` on the host.
   Stack: 936 bytes.
2. **Cost, descriptive.** At 1,540 to 1,700 cycles a window score at window 15 and 4,060 to
   4,370 at window 31, the larger radii cheaper a score. At radius 4 and window 15 that is
   0.28 ms a point: ten points a frame are 2.8 ms.

   Code layout moves these arms by a standard deviation of 1.7% to 2.4% across six layouts.
   They need the window score (`hammingAt`) inlined into the search. An early exit for
   unusable points ahead of the search made GCC keep it out of line, 24% to 40% slower, so a
   lost point runs the search over no levels instead
   ([#157](https://github.com/ryanhou28/bincv/pull/157)).
3. **The guess costs nothing: fails, narrowly, for a reason other than the guess.** The
   seeded arm at radius 4, window 31 costs 358,022 cycles a point against the unseeded arm's
   354,476: +1.00%, a hair outside the 1% band. The
   `at-prev` arm costs 354,619: +0.04% over the unseeded arm, which is the seeding's own
   work (one subtraction, one rounding and the loss rule's test a point). The other 0.96% is
   where the windows fall: the seeded search's offsets are 3 to 11 px right of the previous
   position and the unseeded one's −4 to 4, so their windows meet the word grid at different
   bit offsets, which the Terms above say a window score's cost depends on. The rule is
   reported as failed; comparing at the same offsets, as `at-prev` does, was the right rule.

## 13. The sensor stage toward 1.5 ms a camera

A caller binarizing two 752x480 cameras on this board, each in its camera's band interrupt,
needs the stage at about 1.5 ms a camera (720,000 cycles) to keep up at 20 frames a second.
Section 4 left it at 2,523,370 cycles a frame in the tracker (5.26 ms), and that caller
measured 5.56 ms a camera in its interrupt. This section profiles the stage by pass, in the
shape a camera hands it over, and measures the forms the profile points to.

**Terms.** A *band* is 16 rows of both cameras, line by line (a line is the left camera's
row, then the right camera's), in one of two band slots in AXI SRAM, as a camera's DMA
writes them; each camera's rows are pushed as one push of 16 rows at a stride of two rows.
A band is *cold* when it was written and then cleaned and invalidated from the D-cache
before it is pushed, as a DMA leaves it. *Polluted* means 32 KB of unrelated reads between
bands, which is what the caller's main loop does to the 16 KB D-cache between band
interrupts. The *placement* is where the stream's scratch lives: AXI SRAM (the default
benchmark's), DTCM or D2 SRAM.

### The rule, written before measuring

The benchmark is a new image, `bincv_m7_sensorband`, command `BAND`: 30 cold bands a frame,
cycles a camera a frame, median of 5 frames. It also times, deciding nothing, the profile:
the medians alone and the edge rows alone over the same bands, the same bands read word by
word with no compute (the *read floor*), warm and polluted variants, and each placement.

1. **Exact, or nothing ships.** The host suites green (the DSP emulation suites included),
   `verify_cortex_m.sh` green; on the board, every form's bits over a whole frame of both
   cameras, pushed as above, equal the portable arms' (0 words differ), and section 4's
   `SENSOR` comparisons at 0 differences. A change to a default arm also needs the tracker
   bit-identical to the host over the full sequence, as section 4's did.
2. **A form becomes a default if it is faster than the arm it replaces by more than the 1%
   band** on `BAND` (cold, unpolluted, scratch in AXI SRAM), timed in the same image, and a
   case its gate excludes times within the band with its switch on and off. A form that is
   not faster is dropped and stays in the history.
3. **Memory does not grow by default.** The default stream's scratch stays 3,008 bytes at 752
   wide, and nothing is allocated in a push. A form that needs more scratch, and any
   placement other than the caller's, is an option reported with its bytes, never a default.
   Flash and stack are reported as facts.
4. **Hand-written assembly is an opt-in form, never a default by this rule.** Only the board
   can check it (the host suites run the C forms), so an assembly loop keeps its C form as
   the reference and the switched-off arm, passes rule 1 on the board, and is reported for
   the owner to promote or not.
5. **Judged against the ask** in `BAND`'s cycles a camera a frame, the best default and the
   best option: at or under 720,000 meets it; above, the result is partial and is reported
   with (a) the read floor, (b) the best form's instructions per four pixels against the
   core's two instructions a cycle, and (c) what the caller would get, from its own
   real-time model (binVIO's `rtsim.py` on the runs its stage cost was measured with) at
   those camera costs.

### What it measured

**Summary.** The best form reaches **2,367,737 cycles a camera a frame (4.93 ms)**
(2,374,706 on the code as merged): the median by hand-written assembly with the stream's
scratch in DTCM. That is 3.3× the
720,000 asked, so by rule 5 the result is partial. No default changed. The one form faster
than the C arms is assembly, which rule 4 keeps opt-in, and the C forms tried (the median's
difference form, an edge loop by hand) were slower and are dropped. The stage is bound by
its instructions, not by memory: a cold band costs 1.5% over a hot one, pollution between
bands costs nothing, and reading the band alone takes a tenth of the stage. The medians take
about a third of the stage and the edge rows the rest. At the fewest instructions found for
the two passes, the core's two instructions a cycle put the stage at no less than about
1.64 million cycles a camera, and its one SIMD instruction a cycle at no less than about
0.77 million even for an edge test that was not built. In binVIO's real-time model, the best
form would drop 4.70% of frames instead of 5.73%: full-resolution stereo at 20 Hz still
does not keep up.

All figures below are `BAND`, cycles a camera a frame (median of 5 frames, left camera; the
right camera's stream is within 0.7%), 752x480 in 30 bands of 16 rows
([log](../../docs/reports/logs/m7-sensorband-cortex-m7-launches.log), three launches, on the
code with the dropped forms taken out). The forms that were dropped were timed in sitting 4,
on the code that still held them (in PR #140's history); their figures are quoted from that
sitting and have no log.

**On the code as merged.** Section 15's forms and their switches were removed from the edge
row after these figures, and section 16's `pushPairs` became `push`'s body. `BAND` was
re-taken on that code ([log](../../docs/reports/logs/m7-sensorband-merged-cortex-m7-launches.log),
three launches): every form 0 words differ; the C arms' stream 2,545,711 cycles (+0.5% on the
2,533,746 below) and 2,503,602 with DTCM scratch; the median by assembly 2,418,041 (−5.0% on
the C arms, as below) and 2,374,706 with DTCM scratch. One figure moved past the band: the
assembly's medians alone take 821,692 cycles cold, −11.8% on the C arms' 931,886 rather than
the −14.1% below. The assembly's closing steps were reordered in review to match
`med3WordDiff` step for step, but that is not the cause: in one sitting, images differing only
in those steps took 821,834 and 824,514. These runs do not say what else moved it. The tables
below are the first log's figures.

**Rule 1, exactness.** Every form, at every placement, computed the portable arms' bits over
both whole frames (0 words differ), in every sitting and in every launch of the log.
`SENSOR` matches at 0 differences on the head's `bincv_m7_sensor`
([log](../../docs/reports/logs/m7-sensor-head-cortex-m7-launches.log); section 4's figures
stay with their own log), whose code is byte-identical to the base's: the median assembly is
compiled only where `BINCV_SENSOR_ASM` is defined, and only this bench defines it. The host suites, the DSP emulation suite
included, and `verify_cortex_m.sh` are green. The host cannot run the assembly. Its
arithmetic, step for step, is `med3WordDiff`, which the host tests for every triple of byte
values; the loop itself is checked only on this board. On the merged code, whose `push` is
`pushPairs`, `SENSOR` again matches at 0 differences
([log](../../docs/reports/logs/m7-sensor-merged-cortex-m7-launches.log)): its median and edge
rows time within 0.02% of section 4's, and its sixteen-row stream 2,384,268 cycles against
section 4's 2,360,486 (+1.0%).

**1. The profile.** The default C arms (the DSP arms, the median's `sel` form):

| pass or case | cycles | against the stream, cold |
|---|---|---|
| the stream, scratch in AXI SRAM, band cold (**the rule's case**) | 2,533,746 | |
| the same, band hot (read just before the push) | 2,496,970 | −1.45% |
| the same, band cold, 32 KB read between bands | 2,534,569 | +0.03% |
| the stream, scratch in DTCM | 2,498,192 | −1.40% |
| the stream, scratch in D2 SRAM | 2,543,005 | +0.37% |
| the medians alone, band cold | 933,217 | 37% of it |
| the edge rows alone, medians in the cache | 1,473,301 | 58% of it |
| reading the band, word by word, cold | 258,031 | 10% of it |
| the same, with a `pld` two cache lines ahead | 173,548 | |
| the portable arms (no DSP instructions) | 12,736,781 | 5.0× |

The medians and the edge rows alone add up to about the stream; the rest is the stream's
bookkeeping. Where the band is in the cache barely matters, and where the scratch is matters
little: DTCM saves 1.4%, and D2 SRAM, which the core reaches over a slower bus, costs
0.4%. A `pld` ahead of the reads cuts the read floor by a third on the left camera (a tenth on
the right), but
the read floor is a tenth of the stage, so prefetching could save at most about
84,000 cycles, under 4%, and was not built into the stream. The camera's DMA cannot write
DTCM on this part (only the MDMA reaches it), so the band stays in AXI SRAM.

**2. The forms tried.**

| form | stream, AXI, cold | stream, DTCM, cold | medians alone, cold | edge rows alone | rule 2 |
|---|---|---|---|---|---|
| the C arms (default) | 2,533,746 | 2,498,192 | 933,217 | 1,473,301 | |
| the median by assembly | **2,407,911** | **2,367,737** | 801,405 | 1,473,082 | −5.0%; opt-in (rule 4) |
| *sitting 4:* the C arms | 2,573,069 | 2,535,530 | 976,520 | 1,478,786 | |
| the median's difference form, C | 2,605,013 | 2,563,447 | 1,009,117 | 1,478,528 | +1.2%; dropped |
| the median by assembly | 2,427,364 | 2,388,101 | 846,801 | 1,478,768 | −5.7% |
| the edge by assembly | 2,812,238 | 2,755,922 | 976,515 | 1,708,223 | +9.3%; dropped |
| the median and the edge by assembly | 2,675,903 | 2,622,281 | 846,980 | 1,708,368 | +4.0%; dropped |

The same C arms timed 1.5% faster in the log's image than in sitting 4's, whose median and
edge row functions also carried the dropped forms' switches (its medians alone were 4.6%
slower). Each sitting's forms are compared with that sitting's C arms.

- **The median's difference form** computes the same median from three saturating
  differences and four plain adds (`d = uqsub8(a, b)` makes `a - d` the minimum and `b + d`
  the maximum, with no lane carrying). That is three DSP instructions a word instead of the
  `sel` form's seven, and the M7 issues one DSP instruction a cycle beside one plain one. In
  C it was 3.3% slower on the medians: GCC kept each word's chain together, and on this core a
  saturating subtract's result is ready only two cycles later.
- **The median by assembly** uses the same identities, two words a step, ordered by hand so
  that each `uqsub8`'s result is read two instructions later and each DSP instruction has a
  plain one beside it: 13 instructions for four pixels. It takes the medians from
  933,217 to 801,405 cycles (−14.1%) and the stream −5.0%. Its gate sends rows
  with no row above to the C arm, and the medians of such rows time 831,891 with the
  switch off and 831,891 with it on. It costs 300 bytes of flash and no stack or
  scratch.
- **The edge by assembly** made 32 pixels a step in two phases (the vertical difference
  first, then the horizontal) to keep the twelve registers it needs. It came out 15.5% slower
  than GCC's code for the C arm. Each phase is a chain of dependent instructions, and the
  core's measured pairing rules (below) leave many of them unpaired. Writing it again around
  those rules is listed under what is left.
- **Placement.** DTCM scratch saves 1.4% with the C arms and 1.7% with the median by
  assembly (1.5–2.0% for every form in sitting 4); the scratch is 3,008 bytes whichever bank
  holds it. It is an option for the caller, which owns the buffer.

**3. What the core pairs.** Timed by the bench's `MICRO` command in sitting 4 (no log
kept), in blocks of 32 instructions: a DSP SIMD instruction issues once a cycle and pairs
with a plain ALU instruction, a load, a store or a multiply, but never with another DSP
instruction. A `uqsub8` whose result is read by the very next instruction stalls it, because
the result arrives two cycles after issue. `ldrd` and `strd` do not pair
with DSP instructions. Two loads pair only within one doubleword or two adjacent ones. A `sel`
whose result feeds the next `orr`, and a load whose result feeds a shifted `orr`, stall.

**4. The floor (rule 5).** The ask, 720,000 cycles, is 8.0 cycles for each 4 pixels of a
camera (90,240 groups of 4 a frame).
- **(a) The read floor.** Reading the band alone takes 258,031 cycles cold, and
  173,548 with a `pld` ahead: from a quarter to over a third of the ask, before anything
  is computed.
- **(b) Instructions per 4 pixels against two a cycle.** The median by assembly is 13
  instructions for 4 pixels, 3 of them DSP. GCC's edge loop is 187 instructions for 32
  pixels, 23.4 for 4, of which 8.5 are DSP. That is 36.4 for 4 pixels, which at the core's two
  a cycle is at least 18.2 cycles: **at least 1.64 million cycles a camera (3.4 ms) for these
  formulations**, before the stream's bookkeeping. They ran at about 1.45 instructions a
  cycle. Counting only DSP instructions, which issue once a cycle, gives 11.5 cycles for 4
  pixels, 1.04 million. An edge test written with fewer DSP instructions, which was not
  built, could bring the edge to about 5.5 (add the threshold to each median row once with
  `uqadd8`, test the four differences with one `uqsub8` each, and pack the bits with one
  `uqadd8` and a multiply). That makes 8.5 DSP cycles for 4 pixels, 767,000 cycles, still
  over the ask, with no loads, shifts or stores counted. With the core's measured pairing,
  this argument puts 1.5 ms out of reach of word-parallel code on this core.
- **(c) What the caller would get.** binVIO's real-time model (`tools/embedded/rtsim.py`), on
  the eleven real-time runs it used for this question (`--cut 3.42`, two cameras, a 15 ms
  readout), reproduces the caller's own measurement at 5.56 ms a camera (5.73% of frames
  dropped, p95 116.3 ms). The caller ran the C arms, so each form's cost in the caller is
  5.56 ms scaled by its cycles over the C arms' here; that assumes the interrupt's own
  overhead scales with the stage, which overstates the gain slightly:

| a camera's stage | cycles (`BAND`) | in the caller, ms | dropped | worst run | p95 ms |
|---|---|---|---|---|---|
| the C arms, AXI scratch (as the caller measured) | 2,533,746 | 5.56 | 5.73% | 2 | 116.3 |
| the median by assembly, AXI scratch | 2,407,911 | 5.28 | 4.90% | 2 | 115.3 |
| the median by assembly, DTCM scratch | 2,367,737 | 5.20 | 4.70% | 2 | 114.9 |
| the instruction floor of (b) | 1,640,000 | 3.60 | 1.23% | 2 | 98.6 |
| the ask | 720,000 | 1.5 | 0.19% | 1 | 80.8 |

Even the instruction floor of (b) drops 1.23% of frames, with runs that drop two in a row.
At the ask, the model's worst run drops one frame in a row; above about 1.5 ms, `mh-02`
drops two in a row.

**What is left.**
- An edge loop written around the pairing rules in section 3, perhaps with the threshold
  added to the median rows as they are made: at most about a third off the edge rows, by the
  instruction counts in (b), which would bring the stage to about 1.9 million cycles (4 ms),
  still well short of the ask.
- Promoting the median assembly is the owner's call (rule 4): 5.0% off the stream (5.7% in
  sitting 4), 26 hand-scheduled instructions that only this board can check.
- The ask needs about 3.5× less work than the C arms do, which no change to the loops in this
  section can give. Ways around it: fewer pixels (a 376-wide binned camera costs 1.70 ms, the
  caller's own measurement), a part with a vector unit, or doing the median and edge test
  outside the core.

## 14. A stereo rig with one camera binned on its sensor

A stereo rig can bin its right camera 2x2 on the sensor (376x240, as the MT9V034 can) and
keep its left camera at full resolution, so that the board binarizes a quarter of the right
camera's pixels. Matching the right camera's half-size edge map against the left camera's
needs the left camera's half-size map in the same representation: the left camera's rows
binned by a model of the sensor's own rule, then binarized at 376x240. binVIO measured that
matching the right camera against a half-size map made any other way (the full-size map's
2x2 reduction) costs most of what the second camera buys, and against the left camera's own
sensor-binned map almost none of it.

So the board runs three stages a band instead of two full ones: the left camera at full
size (section 13's stage), the left camera binned by the sensor's rule and binarized at half
size, and the right camera at half size. The second is new: `sensorBinHalf`
(ops/sensorBinHalf.hpp) is the binning rule, and `SensorBinMedianEdgeStream`
(ops/areaHalfMedianEdgeStream.hpp) streams it ahead of the median and the edge test, as
`AreaHalfMedianEdgeStream` streams the box (section 8).

**The rule** (the MT9V034's, onsemi MT9V034/D Rev. 7, "Pixel Binning", as binVIO's dataset
tool models it): each column's two rows averaged unless they differ by 50 or more of 255,
where the darker is kept; then each row's two columns averaged; every mean rounded half up.
It is an 8-bit model: the sensor applies the rule to 10-bit values and then delivers 8 bits,
so the two agree to within 1 LSB except on a column pair that differs by exactly the limit,
which can fall on the other side of the sensor's (ops/sensorBinHalf.hpp works the cases).

**Terms.** The *rig's lines* are what the one camera interface carries: each line is the
left camera's 752-byte row and half of the right camera's 376-byte row, after the left row on
an even line and before it on an odd one, so right row r lies whole across lines 2r and 2r + 1
(binVIO's stand-in for this rig). A *band* is 16 such lines in one of two slots in AXI SRAM,
cleaned and invalidated before it is pushed, as section 13's. The left camera's rows are
pushed one at a time to its full-size stage, a pair at a time to the binning stage, and the
right camera's 8 rows in one push.

### The rule, written before measuring

The benchmark is `BIN3` in `bincv_m7_sensorband`: 30 cold bands a frame, cycles a frame by
stage and the dearest band's three stages together, median of 5 frames, for the C arms and the
median by assembly (section 13's opt-in), with the three streams' scratch in AXI SRAM and in
DTCM, the stages staged (the left camera's band at full size, then binned) or interleaved
(each line pair at full size, then binned). It also times the binning row alone, the sensor's
rule against the box, each with its DSP arm and with the portable one.

1. **Exact, or nothing ships.** The host suites green, the DSP emulation suites included
   (`test_sensor_bin_half` holds every arm to a definition written in the test for every pair
   of byte values and five limits, and `test_area_half_median_edge_stream` holds the stream
   to the three whole-frame calls over every chunking); `verify_cortex_m.sh` green; on the
   board, every form's three stages over a whole frame equal the portable arms' (0 words
   differ).
2. **The DSP arm of the binning is its default on this core** if it is faster than the
   portable arm by more than the 1% band on `BIN3`'s binning row alone; otherwise the
   portable arm is, and the DSP arm is dropped. On a host, the vector arm is the default if
   it is faster than the scalar body by more than the larger spread (`sensor_bin_benchmark`).
3. **Memory.** The binning stream's scratch is the box stream's, 5 rows of 376 bytes
   (1,880) at 752 wide in, nothing allocated in a push, and the binning row holds no state.
4. **Reported, no bar:** cycles a frame by stage; the dearest band against its 500 µs slot
   (240,000 cycles) at a 15 ms readout; staged against interleaved; AXI against DTCM scratch;
   the sensor's rule's cost a row against the box's. Whether three stages keep up is the
   caller's question, answered by its own real-time model and board runs (binVIO T8.Y).
5. **The role comparison.** Nothing existing computes this rule: OpenCV has no sensor
   binning, and the existing option a caller has is a scalar loop (binVIO's host tool), which
   is the portable arm here. The DSP arm is judged against it by rule 2.

### What it measured

One sitting, 3 launches, every row within 0.1% between launches
([BIN3 log](../../docs/reports/logs/m7-bin3-cortex-m7-launches.log)). `BIN3` runs in an image
of its own, `bincv_m7_sensorbin3`: the same source as `bincv_m7_sensorband` with
`BINCV_M7_BIN3` defined, so that section 13's image stays byte-identical to the one its figures
were taken on. The host
([log](../../docs/reports/logs/sensor_bin-x86_64-launches.log), re-taken on the code as
merged) is the x86-64 desktop, 5 launches pinned to one core.

**On the code as merged** (section 15's forms removed, section 16's `pushPairs` in;
[log](../../docs/reports/logs/m7-bin3-merged-cortex-m7-launches.log), three launches), both
forms' three stages again give 0 words differ, and the stages moved past the band: with the
C arms, staged, AXI, 2,809,516 / 1,346,091 / 693,461 cycles, all three 4,849,068 (−2.6% on
the 4,976,378 below), the dearest band 167,863. The binning row with the DSP arm takes
788,884 (+3.0%) and the box 564,050 (−7.5%); the
command's stack is 1,596 bytes. The board figures below are the first log's, taken with the
bit-7 forms' switches in the edge row; section 16 has the merged figures for line pairs.

**1. Exact: passes.** `verify.sh` green in all four configurations, `verify_cortex_m.sh`
green, and on the board both forms' three stages over a whole frame equal the portable arms'
(0 words differ, every launch).

**2. The DSP arm of the binning is the default: passes.** The binning row alone, 240 rows of
376 out from cold line pairs:

| the row | portable arm | DSP arm | |
|---|---|---|---|
| the sensor's rule | 2,109,218 (8,788 a row) | **765,752 (3,190 a row)** | DSP 2.75× faster |
| the box (`resizeAreaHalf`) | 621,631 (2,590 a row) | 609,909 (2,541 a row) | |

With its DSP arm the sensor's rule costs 1.26× the box a row (the portable arm, 3.39×). On
the host the AVX2 arm takes 12.0 µs a frame against the scalar body's 98.7 µs (8.2×, the
launches' scatter 2%), so it is the host's default; the box takes 6.7 µs.

**3. Memory: passes.** The binning stream's scratch is 1,880 bytes (5 rows of 376, a
`static_assert` in the image), the box stream's; a push allocates nothing; `sensorBinRow`
holds no state. The whole command's stack: 1,580 bytes. On the host the fused stream takes
28.6 µs a frame against 32.2 µs for the frame binned and then streamed, which holds 91,744
bytes besides its output against the fused stream's 1,880. (Before section 16's `pushPairs`
they took 29.6 and 28.4 µs. In a scratch A/B of the two `push` bodies, `MedianEdgeStream`
alone took 2.5% more with `pushPairs`, 16.3 µs against 15.9; the rest of the move is where
the code landed, since the box stream, whose code is the same in both, moved 6% in the same
A/B.)

**4. Reported.** Cycles a frame by stage, 30 cold bands, median of 5 frames:

| form | scratch | order | left, full size | left, binned | right | all three | dearest band |
|---|---|---|---|---|---|---|---|
| C arms | AXI | staged | 2,865,994 | 1,425,516 | 684,868 | **4,976,378** | 172,037 |
| C arms | AXI | interleaved | 2,846,524 | 1,421,089 | 688,224 | 4,955,837 | 171,251 |
| C arms | DTCM | staged | 2,820,920 | 1,385,657 | 668,845 | 4,875,422 | 168,855 |
| C arms | DTCM | interleaved | 2,793,936 | 1,396,240 | 671,085 | 4,861,261 | 168,205 |
| median assembly | AXI | staged | 2,693,413 | 1,393,039 | 675,213 | 4,761,665 | 165,030 |
| median assembly | AXI | interleaved | 2,706,281 | 1,391,908 | 674,349 | 4,772,538 | 165,585 |
| median assembly | DTCM | staged | 2,646,050 | 1,354,853 | 657,692 | **4,658,595** | 161,714 |
| median assembly | DTCM | interleaved | 2,652,539 | 1,368,530 | 656,125 | 4,677,194 | 162,131 |

- Three stages take 4,976,378 cycles a frame (10.37 ms) with the C arms, against 5,067,492
  for two cameras at full size (twice section 13's 2,533,746): **1.8% fewer**. The best form
  takes 4,658,595 (9.71 ms), 8.1% fewer.
- The binned stage costs about the binning row plus a half-size stage: 1,425,516 against
  765,752 + 684,868 = 1,450,620.
- The full-size stage costs 13% more here than in section 13 (2,865,994 against 2,533,746):
  the rig's left rows are 752 and 1,128 bytes apart in turn, so they are pushed one at a time
  rather than 16 at a stride.
- The dearest band's three stages take 172,037 cycles, 72% of the 240,000-cycle slot a band
  has at a 15 ms readout (16 rows of 480 in 15 ms is 500 µs).
- Interleaved against staged: 0.4% fewer with the C arms, 0.2-0.4% more with the median
  assembly.
  DTCM against AXI scratch: 2.0% fewer with the C arms, 2.2% with the median assembly.

**5. The role comparison: passes.** The DSP arm against the portable arm, a caller's scalar
loop: 2.75× faster on the board, and AVX2 8.2× on the host.

**What it means for the caller.** Three stages cost 1.8% less than two full ones, so a rig
that bins its right camera on its sensor frees almost none of the band interrupt's time: the
right camera's quarter-size stage is cheap, but binning the left camera's rows for it costs
nearly as much as the stage it replaces. binVIO's real-time model, scaled from its own
measured interrupt, predicts the same drops as two full cameras (4.90% against 5.17%).

## 15. The edge test with its threshold in bit 7

Section 13 left the sensor stage at 2,367,737 cycles a camera a frame at best, and a caller
binarizing two 752x480 cameras at 20 frames a second still drops frames. Its edge rows are
58% of the stage, and they spend seventeen DSP instructions on eight pixels where the core
issues one DSP instruction a cycle and never two together. This section measured an edge
row that spends twelve, in C and in assembly. Every form of it was slower than the default
edge row, so by section 13's rule 2 all of them were removed from the library; they are in
PR #140's history, and what follows is the record of why.

**Terms.** *The bit-7 edge row* tested each axis's absolute difference against the
threshold with one saturating add, `uqadd8(d, 128 - tp)`, whose bit 7 is set exactly when
`d >= tp` (`uqsub8(d, tp - 128)` above 128), combined the axes with a plain OR, and gathered
eight pixels' bit 7s into one byte with one `umull`, storing the byte. It served
4-byte-aligned rows whose width is a multiple of 8 (752 and 376 are; 188 is not and kept the
arm it had). *Its C form* had a run-time switch; *its assembly form* (every step but a row's
first and last) was compiled only under `BINCV_SENSOR_ASM`, as section 13's median assembly
is, and had a switch of its own.

### The rule, written before measuring

The benchmark is section 13's `BAND` and section 14's `BIN3`, with two more forms each: the
bit-7 edge row in C beside the default C arms, and the median and the bit-7 edge row by
assembly.

1. **Exact, or nothing ships.** The host suites green, the DSP emulation suites included
   (`test_median_edge_stream_dsp` held the bit-7 C row to the oracle at every threshold
   from 0 to 255, both relations and both combinations, on full-range pixels; the same
   sweep now holds the default aligned row);
   `verify_cortex_m.sh` green; on the board every form's bits over whole frames (`BAND`, both
   cameras; `BIN3`, the three stages) equal the portable arms' (0 words differ). A change of
   a default also needs the tracker (`bincv_m7_track`) bit-identical to the host over the
   full sequence.
2. **The bit-7 C row becomes the default** if, in one image, the stream with it is faster
   than with the default arms by more than the 1% band on `BAND` (cold, AXI scratch, both
   cameras), and the edge rows alone are faster by more than 1%. Otherwise it stays off,
   kept as the host-tested definition the assembly is written from.
3. **The assembly is an opt-in form** (section 13's rule 4): it keeps its C form as the
   reference and the switched-off arm, passes rule 1 on the board, and is reported for the
   owner to promote or not.
4. **Memory does not grow:** no scratch, no allocation in a push. Flash and stack are
   reported.
5. **Reported, no bar:** cycles a camera a frame for each form, the edge rows alone, and the
   three stages of `BIN3` with the dearest band against its 240,000-cycle slot; and what the
   caller's own model (binVIO's `rtsim.py`) says at those costs. Whether a caller keeps up is
   its own question, answered on its board runs (binVIO T8.Z).

*Added before its first timing, after the first `BAND` (the one-pass C row 2,035,202 cycles
for the edge rows against the default's 1,482,000, the one-pass assembly 1,595,929; all four
forms 0 words differ):* the bit-7 row in C has a second form, **two passes** over chunks of up
to 32 steps, with a switch of its own: the vertical tests into a buffer on the stack,
then the horizontal ones, combined and gathered. Rule 2 applies to it as to the one-pass form;
if both pass, the faster becomes the default. Its stack (a 256-byte buffer) is reported. It is
timed alone and under the median assembly.

### What it measured

On the board (`bincv_m7_sensorband` and `bincv_m7_sensorbin3` with the bit-7 forms in, at
480 MHz; logs `docs/reports/logs/m7-sensorband-bit7.txt`, `m7-sensorbin3-bit7.txt`), every form
gave 0 words differ on both benchmarks. Cycles a camera a frame, `BAND` cold, AXI scratch, two
runs:

| form | stream | edge rows alone | medians alone |
|---|---:|---:|---:|
| default DSP arms | 2,544,089 / 2,541,588 | 1,480,639 | 934,769 |
| median assembly | 2,425,432 / 2,427,655 | 1,480,136 | 802,896 |
| bit-7 edge in C, one pass | 2,958,804 / 2,955,504 | 1,878,089 | 934,830 |
| bit-7 edge in C, two passes | 3,136,986 / 3,131,449 | 2,042,961 | 934,821 |
| median and bit-7 edge by assembly | 2,573,063 / 2,574,452 | 1,601,560 | 802,948 |

**Rule 2 fails for both bit-7 C forms:** each is slower than the default (the edge rows by 27%
and 38%), so neither becomes the default and the default arms are unchanged. The one-pass
assembly is 8% slower than the default edge rows too. Counting cycles under `MICRO`'s pairing
table says why: the bit-7 step takes 40 instructions for 8 pixels where the default arm's
saturating-subtract step takes fewer per pixel, and the DSP instructions it adds never dual-issue
with each other.

**All three forms were removed**, by section 13's rule 2: a form that is not faster is
dropped and stays in the history. The C forms lost by 27% and 38% on the edge rows, the
assembly by 8%, and the assembly's one gain, in section 16's line-pair push, is inside the
band (section 16 says why it is not counted). Section 13 dropped its own losing edge
assembly by the same rule. Rule 2 above would have kept the one-pass C form, switched off,
as the assembly's host-tested reference; with the assembly gone it has nothing to be the
reference of. `BINCV_SENSOR_ASM` means section 13's median assembly and nothing else.
(Before the removal, the edge assembly was briefly on by default under that define, and
binVIO's first sitting of its stereo-rig cut ran with it.)

The stage's best form on this board is the median assembly with the default edge rows: 2,425,432
cycles a camera a frame (−4.7%), 2,385,893 with DTCM scratch (−6.2%). The edge rows, 1,480,000
cycles, are now 61% of it; no form here moved them. In `BIN3` (three stages, interleaved, DTCM
scratch) the median assembly takes 4,913,199 cycles a frame against the default's 5,163,511
(−4.8%), its dearest band 171,313 cycles of the 240,000-cycle slot.

`BIN3` shows a larger cost outside the kernels: the left camera's full-size stage takes
3,019,706 cycles there (staged, AXI) against `BAND`'s 2,544,089 for the same 752x480 frame. Its
rows are pushed one at a time, since they are 752 bytes apart on one side of a line pair and
1,128 on the other, and a one-row push copies every row into the held slot and pays a call per
row. Section 16 takes that up.

## 16. A push of line pairs

**Why.** In the rig of section 14 the left camera's rows are not at one stride, so its
full-size stage is pushed a row at a time, and `BIN3` measures it 19% dearer than the same frame
pushed sixteen rows at a time in `BAND` (3,019,706 cycles against 2,544,089, section 15). A push
that takes a band whose rows alternate two offsets reads them all in place and copies one row in
sixteen, as `BAND`'s push does.

**What.** `MedianEdgeStream::pushPairs(rows, count, pairStride, oddOffset)`: row `2j` of the
chunk at `rows + j * pairStride`, row `2j + 1` at `rows + j * pairStride + oddOffset`. `push`
is the case `pairStride = 2 * srcStride`, `oddOffset = srcStride`. The same rows reach the same
row bodies, so it cannot change a bit.

### The rule, written before measuring

1. **Exact.** The host suites green, with `test_median_edge_stream` holding `pushPairs` to the
   whole-frame calls over every chunking of a line-pair layout, odd counts included;
   `verify_cortex_m.sh` green; on the board `BIN3`'s new order gives 0 words differ.
2. **No cost to `push`.** `BAND`'s stream with the default arms stays inside the 1% band of
   section 15's 2,544,089 cycles (cold, AXI scratch).
3. **Reported, no bar:** `BIN3`'s three stages with the left camera pushed as line pairs, under
   the default arms and the median assembly, and the dearest band. Whether binVIO's rig uses it
   is binVIO's question (its T8.Z); its own tracker results cannot move, by rule 1.

### What it measured

On the board (with `pushPairs`, the bit-7 forms still in; log
`docs/reports/logs/m7-sensorbin3-pairs.txt`,
which holds `BIN3` and then `BAND`), every form and order gave 0 words differ (rule 1, the board
half). **Rule 2 passes:** `BAND`'s stream with the default arms took 2,551,657 and 2,548,262
cycles, +0.3% on section 15's 2,544,089.

Cycles a frame of `BIN3`, left at full size, left binned, right; and the dearest band:

| form, order, scratch | left full | left binned | right | all three | dearest band |
|---|---:|---:|---:|---:|---:|
| default arms, interleaved, AXI (the rig's form today) | 3,051,338 | 1,442,682 | 750,214 | 5,244,234 | 182,219 |
| default arms, line pairs, DTCM | 2,678,878 | 1,395,502 | 729,994 | 4,804,374 | 167,211 |
| median assembly, line pairs, DTCM | 2,650,688 | 1,376,558 | 701,407 | 4,728,653 | 164,727 |
| median and bit-7 edge by assembly, line pairs, DTCM | 2,582,481 | 1,402,446 | 732,905 | 4,717,832 | 164,531 |

(The interleaved row is from section 15's run; the others from this one.) A push of line pairs
takes the left camera's full-size stage from 3,051,338 to 2,678,878 cycles (−12%) with the arms
unchanged; with the median assembly and DTCM scratch the three stages fall from 5,244,234 to
4,728,653 cycles a frame (−9.8%), 9.85 ms at 480 MHz.

**On the code as merged** ([log](../../docs/reports/logs/m7-bin3-merged-cortex-m7-launches.log),
three launches, the bit-7 forms and their switches gone), every form and order gives 0 words
differ, and rule 2 still passes: `BAND`'s stream with the default arms takes 2,545,711 cycles,
+0.1% on section 15's 2,544,089 ([log](../../docs/reports/logs/m7-sensorband-merged-cortex-m7-launches.log)).
`BIN3`, launch medians:

| form, order, scratch | left full | left binned | right | all three | dearest band |
|---|---:|---:|---:|---:|---:|
| default arms, interleaved, AXI | 2,808,896 | 1,399,187 | 696,481 | 4,904,564 | 169,689 |
| default arms, line pairs, DTCM | 2,511,110 | 1,305,814 | 676,613 | 4,493,537 | 155,974 |
| median assembly, line pairs, DTCM | 2,371,448 | 1,300,266 | 656,255 | **4,327,969** | 150,683 |

The median assembly with line pairs and DTCM scratch takes **4,327,969 cycles a frame (9.02
ms)**, 8.5% under the 4,728,653 above: the best form the library keeps. Its left full-size
stage now costs what `BAND`'s stream does (2,371,448 against 2,374,706 with DTCM scratch).

Rule 2 judged `push`'s cost on `BAND` alone. Elsewhere it shows. Every other M7 image built
from the merged code with `push`'s body as before `pushPairs` is byte-identical to the one built
before this pull request, so these moves are `pushPairs`'s. `SENSOR`'s sixteen-row stream takes
2,384,268 cycles against section 4's 2,360,486 (+1.0%;
[log](../../docs/reports/logs/m7-sensor-merged-cortex-m7-launches.log)). `AREAHALF`'s rows
that push to a `MedianEdgeStream` move from −0.9% to +2.1% on section 8's
([log](../../docs/reports/logs/m7-areahalf-merged-cortex-m7-launches.log); the 376x240
stream over a boxed frame +1.3%, the staged form +1.7%, the 184-wide stream +2.1%), while the
fused stream, which has its own push, moves −0.7% with its default box. On the x86-64
host a scratch A/B of the two bodies put `MedianEdgeStream` alone at +2.5% (section 14).

The 2×2 box alone times as it did in section 8: 527,235 cycles a frame with the DSP arm against
528,146, and 603,841 with SWAR against 604,031. On this core `resizeAreaHalf` is compiled out of
line. Inlined into its caller, it was 4.4% and 3.9% slower over six layouts. DSP is 1.15× SWAR,
and SWAR 1.52× the scalar body.

The binning row's portable arm depends on where its loop starts. It takes
2,023,833 cycles in this image. The image before had the same instructions with the loop
starting at another offset, and took 2,109,912 (+4.3% over six layouts, which do not move a
loop within its function).

The last row disagrees with section 15. There the bit-7 edge assembly was 8% slower than the
default edge rows (`BAND`'s edge rows alone); here, under the median assembly, it makes the
left camera's full-size stage 2.6% faster (2,582,481 against 2,650,688) and the two
half-size stages 1.9% and 4.5% slower, so the three stages come out 0.2% faster (4,717,832
against 4,728,653). The three stages' 0.2% is inside the 1% band, and section 15's rule
judges an edge form on `BAND`, where it lost, so the form was removed with the other two. The
merged code bears that out: with the forms gone, the default edge row under the median
assembly takes the full-size stage to 2,371,448 cycles, 8.2% under the edge assembly's
2,582,481 here. The forms' presence cost `BIN3`'s full-size stage about 12% (2,650,688
against 2,371,448) while `BAND`'s stream did not move (2,544,089 against 2,545,711), and the
edge assembly's path skipped part of that cost. These runs do not say which instructions.
