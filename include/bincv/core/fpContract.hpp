#pragma once

/// @file fpContract.hpp
/// @brief A region of code compiled without fused multiply-adds. **INTERNAL.**
///
/// GCC's default for the GNU dialects, `-ffp-contract=fast`, fuses `a * b + c` into one
/// rounding wherever the target has an FMA instruction, across statements, at its own
/// discretion. The x86-64 baseline has no FMA, aarch64 and the Cortex-M7 do, and
/// `-march=x86-64-v3` adds one to x86. So one source compiles to different arithmetic
/// on different targets, and two spellings of the same sum -- a kernel and the oracle
/// that checks it -- can be fused differently on the same target. Each is a correct
/// rounding; they are not the same rounding, and an iteration that tests a threshold
/// can end a step apart on the difference.
///
/// Code between `BINCV_FP_CONTRACT_OFF_BEGIN` and `BINCV_FP_CONTRACT_OFF_END` rounds
/// every product and every sum on its own, as written, on every target:
///
/// - GCC: `#pragma GCC optimize("fp-contract=off")`, which marks every function defined
///   in the region. GCC does not inline a marked function into an unmarked caller --
///   its body would take the caller's setting -- so a region holds a kernel's whole call
///   tree, and its entry point is a call.
/// - Clang: `#pragma clang fp contract(off)`, under `float_control(push)`. Clang decides
///   contraction per expression as it parses, so the setting travels with the code.
/// - nvcc: nothing. Its front end does not know the GCC pragma, and device code follows
///   `--fmad`; the CUDA backend pins its host translation units with `-ffp-contract=off`.
/// - Anything else: nothing. MSVC does not contract unless asked to.
///
/// A region is a namespace-scope span. It does not nest.

#if defined(__NVCC__)
#define BINCV_FP_CONTRACT_OFF_BEGIN
#define BINCV_FP_CONTRACT_OFF_END
#elif defined(__clang__)
#define BINCV_FP_CONTRACT_OFF_BEGIN \
    _Pragma("float_control(push)") _Pragma("clang fp contract(off)")
#define BINCV_FP_CONTRACT_OFF_END _Pragma("float_control(pop)")
#elif defined(__GNUC__)
#define BINCV_FP_CONTRACT_OFF_BEGIN \
    _Pragma("GCC push_options") _Pragma("GCC optimize(\"fp-contract=off\")")
#define BINCV_FP_CONTRACT_OFF_END _Pragma("GCC pop_options")
#else
#define BINCV_FP_CONTRACT_OFF_BEGIN
#define BINCV_FP_CONTRACT_OFF_END
#endif
