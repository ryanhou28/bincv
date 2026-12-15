// One core's predefined macros, then the gate: tests/test_lk_forms_gate.cpp's cases.
//
// Compiled once per case with BINCV_GATE_CASE naming the core. The host's own target
// macros are taken away first, so the gate sees what that core's compiler predefines
// (the values below are what arm-none-eabi-gcc 14.2 and clang 18 print with -dM -E for
// the flags named, and what GCC's Xtensa port defines). Nothing else is included: the
// host's system headers never see another target's macros.

#undef __ARM_ARCH
#undef __ARM_FP
#undef __riscv
#undef __riscv_flen
#undef __riscv_zdinx
#undef __XTENSA__
#undef __XTENSA_HARD_FLOAT__
#undef __XTENSA_SOFT_FLOAT__

#if BINCV_GATE_CASE == 1        // Cortex-M7, -mfpu=fpv5-d16: a double-precision FPU
#define __ARM_ARCH 7
#define __ARM_FP 14
#elif BINCV_GATE_CASE == 2      // Cortex-M4F, -mfpu=fpv4-sp-d16
#define __ARM_ARCH 7
#define __ARM_FP 4
#elif BINCV_GATE_CASE == 3      // Cortex-M33, -mfpu=fpv5-sp-d16
#define __ARM_ARCH 8
#define __ARM_FP 4
#elif BINCV_GATE_CASE == 4      // Cortex-M0, or any Arm core built -mfloat-abi=soft
#define __ARM_ARCH 6
#elif BINCV_GATE_CASE == 5      // AArch64
#define __ARM_ARCH 8
#define __ARM_FP 14
#elif BINCV_GATE_CASE == 6      // RISC-V RV32IMC: a GAP8's cores, an ESP32-C3
#define __riscv 1
#elif BINCV_GATE_CASE == 7      // RISC-V RV32IMAFC: single precision
#define __riscv 1
#define __riscv_flen 32
#elif BINCV_GATE_CASE == 8      // RISC-V RV64GC: double precision
#define __riscv 1
#define __riscv_flen 64
#elif BINCV_GATE_CASE == 9      // Xtensa LX7 (ESP32-S3): a single-precision FPU
#define __XTENSA__ 1
#define __XTENSA_HARD_FLOAT__ 1
#elif BINCV_GATE_CASE == 10     // Xtensa without an FPU
#define __XTENSA__ 1
#define __XTENSA_SOFT_FLOAT__ 1
#elif BINCV_GATE_CASE == 11     // x86-64: none of the above
#elif BINCV_GATE_CASE == 12     // RISC-V RV32IMC_Zdinx: double in hardware, in the x registers
#define __riscv 1
#define __riscv_zdinx 1000000
#else
#error "BINCV_GATE_CASE names no case"
#endif

#include "bincv/impl/lkForms.hpp"

#define BINCV_GATE_CAT2(a, b) a##b
#define BINCV_GATE_CAT(a, b) BINCV_GATE_CAT2(a, b)

int BINCV_GATE_CAT(lkFormsGateCase, BINCV_GATE_CASE)();
int BINCV_GATE_CAT(lkFormsGateCase, BINCV_GATE_CASE)() { return BINCV_LK_NARROW_FORMS_DEFAULT; }
