#pragma once

/// @file lkForms.hpp
/// @brief Whether Lucas–Kanade's narrow arithmetic forms (`LKArithmetic::Float` and
/// `LKArithmetic::Fixed`) are compiled: `BINCV_LK_NARROW_FORMS`, and its default from
/// the compiler's own macros.
///
/// Macros only, and no includes: tests/lk_forms_gate_case.cpp includes this file under
/// the predefined macros of each core tests/test_lk_forms_gate.cpp names, on whatever host
/// runs the tests, so the default is checked for cores no test host is.
///
/// The form is chosen at run time (`LKParams::arithmetic`), so a program carries every
/// form it compiles whether it selects it or not: the two narrow forms are about 19 KB of
/// a Cortex-M7 tracking image built with the double FPU (targets/stm32h753/README.md
/// section 10). So they are compiled by default only where the compiler reports no
/// double-precision FPU, the cores they are for:
///   - Arm without bit 3 of `__ARM_FP` (a single-precision FPU: Cortex-M4F, M33) or with
///     no `__ARM_FP` at all (no FPU: Cortex-M0, M3, or `-mfloat-abi=soft`);
///   - RISC-V without the D extension (`__riscv_flen` below 64, or absent: a GAP8's
///     RV32IMC cores, an ESP32-C3), unless it has Zdinx, which computes `double` in
///     hardware in the integer registers and defines no `__riscv_flen`;
///   - Xtensa (`__XTENSA__`). GCC's Xtensa port emits single-precision floating-point
///     instructions at most, so `double` is software on every Xtensa core: an ESP32-S3's
///     LX7 has a single-precision FPU, an ESP32's LX6 likewise, and some cores have none.
/// Elsewhere a translation unit defines BINCV_LK_NARROW_FORMS to 1 to have them (the
/// tests, the accuracy benchmark and the board's tracking images do). A program for one
/// of the cores above that only ever selects `Double` defines it to 0 and saves their
/// size.
///
/// Without them, selecting either narrow form loses every point, and asserts in a debug
/// build: it never runs `Double` instead, whose points would differ from the ones asked
/// for.
///
/// Like BINCV_LK_WINDOW_COUNT, it changes inline bodies, so it must be the same in every
/// translation unit of a program.

#if (defined(__ARM_ARCH) && (!defined(__ARM_FP) || !(__ARM_FP & 8))) ||  \
    (defined(__riscv) && (!defined(__riscv_flen) || __riscv_flen < 64) && \
     !defined(__riscv_zdinx)) ||                                           \
    defined(__XTENSA__)
#define BINCV_LK_NARROW_FORMS_DEFAULT 1
#else
#define BINCV_LK_NARROW_FORMS_DEFAULT 0
#endif
#if !defined(BINCV_LK_NARROW_FORMS)
#define BINCV_LK_NARROW_FORMS BINCV_LK_NARROW_FORMS_DEFAULT
#endif
