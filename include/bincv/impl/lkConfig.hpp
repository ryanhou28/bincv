#pragma once

/// @file lkConfig.hpp
/// @brief The tracker's compile-time choices: which arms are compiled, and the
/// inlining and unrolling requests their speed rests on. **INTERNAL.** Macros only.
///
/// `BINCV_LK_WINDOW_COUNT`, `BINCV_LK_NARROW_CONVERT` and `BINCV_LK_NARROW_FORMS`
/// (impl/lkForms.hpp) change inline bodies, so each must be the same in every
/// translation unit of a program.

#include "../core/simd.hpp"
#include "lkForms.hpp"

// WHERE A POPULATION COUNT IS SOFTWARE. M- and R-profile Arm have no count instruction
// (`CNT` is NEON's), and on RISC-V `cpop` is the optional Zbb extension; on both,
// `__builtin_popcount` is a call into libgcc's SWAR sequence. The residual's
// window-count arm (`alignedResidualSumsWindowCount`) is the shape for that, and
// this selects it by default there -- from the compiler's own macros. It compiles on
// every target, so the tests hold it to the arm a hardware count takes.
// The window-count arms are kept OUT OF LINE: one call per window is nothing beside
// the window's counting, and inlined they would grow the residual's dispatch past the
// point the compiler goes on inlining it into the tracker. BINCV_LK_OUT_OF_LINE is also
// what keeps the other functions out of line that say so where they are defined.
#if defined(__GNUC__) || defined(__clang__)
#define BINCV_LK_OUT_OF_LINE __attribute__((noinline))
#else
#define BINCV_LK_OUT_OF_LINE
#endif

// The window-count arms' inner loops have small constant trip counts -- terms, planes,
// signs -- and their speed rests on the compiler unrolling them completely and
// specializing each term. -O3 does; -O2 and -Os, the usual flags on a microcontroller,
// do not, and measured 1.41x and 2.72x slower on the whole tracker for it. So the
// unrolling is asked for rather than left to the optimization level. nvcc's front end
// knows neither spelling and warns at each use, and no device code runs these arms.
#if defined(__CUDACC__)
#define BINCV_LK_UNROLL
#elif defined(__clang__)
#define BINCV_LK_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define BINCV_LK_UNROLL _Pragma("GCC unroll 16")
#else
#define BINCV_LK_UNROLL
#endif

// THE PER-ITERATION WINDOW SUMS ARE INLINED WHERE THE DOUBLE FORM CALLS THEM, by
// request. Left to the compiler (plain `inline`), the Double form's tracking measured
// 1.4% to 3.8% slower on the Cortex-M7, in each of the four tracking images timed: stored
// levels, on-demand levels with and without the narrow forms, and no FPU (200 frames of
// EuRoC V1_02, every point the same either way). The narrow forms share one out-of-line
// copy (`LkWindowSums::getShared`) rather than taking two more.
// The Double form's step (impl/lkPoint.hpp) is inlined by request too, down to the
// conversions it makes: `trackOnePoint` and the AVX2 batch share it, and left to the
// compiler it cost the scalar path up to 1.4% more instructions on the Cortex-M7.
#if defined(__GNUC__) || defined(__clang__)
#define BINCV_LK_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define BINCV_LK_ALWAYS_INLINE inline
#endif

// The window-count arms: selected by default where a population count is software,
// which the compiler knows -- M- and R-profile Arm, and RISC-V without Zbb.
#if defined(BINCV_ARM_M_OR_R_PROFILE)
#define BINCV_LK_WINDOW_COUNT_DEFAULT 1
#elif defined(__riscv) && !defined(__riscv_zbb)
#define BINCV_LK_WINDOW_COUNT_DEFAULT 1
#else
#define BINCV_LK_WINDOW_COUNT_DEFAULT 0
#endif
// ...and COMPILED only there, unless a translation unit asks for them. Compiled in but
// switched off, they still cost a core with a count instruction: the dispatch and
// the sums reuse grow the tracker's per-point loop enough that GCC stops inlining
// the residual into it, which measured 1.17x slower tracking on the Pi 4 across the
// sequence (3.28 to 3.82 ms a frame) with the arm never selected. The tests define
// it to 1 to hold the arm to the other one on any machine. It changes inline bodies,
// so like BINCV_NO_NEON it must be the same in every translation unit of a program.
#if !defined(BINCV_LK_WINDOW_COUNT)
#define BINCV_LK_WINDOW_COUNT BINCV_LK_WINDOW_COUNT_DEFAULT
#endif
#if BINCV_LK_WINDOW_COUNT_DEFAULT && !BINCV_LK_WINDOW_COUNT
#error "BINCV_LK_WINDOW_COUNT=0 on a target whose default selects the window-count arm"
#endif

// The conversions between 64-bit integers and floating point, taken through 32 bits
// where the value fits. A 32-bit Arm floating-point unit converts 32-bit integers in
// one instruction and 64-bit ones not at all, so `double(long long)` and
// `long long(floor(x))` are calls into the C runtime's software routines -- the first
// finishes in the soft-float adder -- and the tracker makes sixteen of them an
// iteration, converting window sums and pixel offsets that never come near 2^31.
// Selected and compiled only on M- and R-profile Arm. On the Cortex-M7 it measured 1.05x
// on the whole of `track` at the reference 31x31 window, more at a shorter one; every
// other target converts as it always has. `floorToLL` is the same conversion, so sparse
// stereo and block matching take it too. Like BINCV_LK_WINDOW_COUNT it changes inline
// bodies, so it must be the same in every translation unit.
#if defined(BINCV_ARM_M_OR_R_PROFILE)
#define BINCV_LK_NARROW_CONVERT_DEFAULT 1
#else
#define BINCV_LK_NARROW_CONVERT_DEFAULT 0
#endif
#if !defined(BINCV_LK_NARROW_CONVERT)
#define BINCV_LK_NARROW_CONVERT BINCV_LK_NARROW_CONVERT_DEFAULT
#endif
#if BINCV_LK_NARROW_CONVERT_DEFAULT && !BINCV_LK_NARROW_CONVERT
#error "BINCV_LK_NARROW_CONVERT=0 on a target whose default selects the narrowed conversions"
#endif
