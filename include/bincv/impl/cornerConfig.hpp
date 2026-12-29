#pragma once

/// @file cornerConfig.hpp
/// @brief The corner detector's compile-time choices: which tabled and group-skipping
/// forms are compiled. **INTERNAL.** Macros only. Each changes inline bodies, so it must
/// be the same in every translation unit of a program.

#include "../core/simd.hpp"

// The 3x3 response's square root FROM A TABLE (`impl::minEigenValue3x3`): selected by
// default on M- and R-profile Arm, where a double-precision root is a long unpipelined
// instruction or, without a double FPU, a library call -- and every pixel with a
// gradient in its window pays one. On the Cortex-M7 detection measured 1.47x faster
// for it, for 2,984 bytes of flash (targets/stm32h753/README.md). Compiled there, or
// where a translation unit asks; the tests define it to hold the table to the root on any
// machine. It changes inline bodies, so it must be the same in every translation unit of
// a program.
#if defined(BINCV_ARM_M_OR_R_PROFILE)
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
// (`impl::GroupBits`). Selected by default on M- and R-profile Arm, where the suppression
// tests every pixel scalar: on the Cortex-M7 a grid detection over the cells a
// tracker has not filled measured 1.08x faster, and a dense one the same, for about
// 4.7 KB of flash (targets/stm32h753/README.md). Compiled there, or where a
// translation unit asks; the tests define it to hold the skipping sweep to the one
// that reads every pixel. It changes inline bodies, so it must be the same in every
// translation unit of a program.
#if defined(BINCV_ARM_M_OR_R_PROFILE)
#define BINCV_CORNER_GROUP_SKIP_DEFAULT 1
#else
#define BINCV_CORNER_GROUP_SKIP_DEFAULT 0
#endif
#if !defined(BINCV_CORNER_GROUP_SKIP)
#define BINCV_CORNER_GROUP_SKIP BINCV_CORNER_GROUP_SKIP_DEFAULT
#endif
