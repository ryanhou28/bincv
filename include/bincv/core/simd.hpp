#pragma once

/// @file simd.hpp
/// @brief Which vector arms a build compiles, decided here once for every kernel; the
/// runtime switches that turn an arm off; and `simdStatus`, which reports both.
/// **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// THE GATES
///
/// | macro | defined where | the arms it compiles |
/// |---|---|---|
/// | `BINCV_HAVE_AVX2` | x86, GCC or Clang | functions with a `target("avx2")` attribute, taken at run time where the CPU has AVX2, so the build's baseline does not change |
/// | `BINCV_HAVE_NEON` | aarch64 | NEON, which every aarch64 has |
/// | `BINCV_HAVE_DSP` | 32-bit Arm of the M or R profile with the DSP extension | four byte lanes in a general register (impl/dsp.hpp) |
///
/// **At most one is defined.** Every kernel's `#if` tests one of these, and
/// `simdStatus` reports from them, so the report cannot disagree with the code.
///
/// They come from the compiler's own macros, and nothing a build system defines can
/// set them: binCV is header-only, so a gate that needed a CMake target would turn off
/// silently for anyone who only adds the include path. The vector arms are bit-exact
/// with the scalar ones, so nothing but the clock would show it -- keypoint tracking on
/// a Raspberry Pi 4 takes 19.03 ms a frame with NEON and 42.83 ms without.
///
/// **`-mpopcnt` is the one flag no header can supply.** On x86 it changes code
/// generation: without it `__builtin_popcount` is a table lookup, worth 3.75x on the
/// tracking pipeline. `simdStatus` reports it, so one logged line shows it missing.
///
/// Two defines turn arms off or on by hand. Both must be the same in every translation
/// unit of a program:
/// - `BINCV_NO_NEON` compiles the scalar arms on aarch64;
/// - `BINCV_EMULATE_DSP`, for tests only, compiles the DSP arms on any host, over a model
///   of the instructions, instead of the host's own arms.
///
/// ---------------------------------------------------------------------------
/// USE IT
///
/// ```cpp
/// std::printf("%s\n", bincv::simdStatusString());
/// // binCV SIMD: NEON=NO DSP=n/a AVX2=yes popcount=hardware (fast paths active)
/// // binCV SIMD: NEON=NO DSP=n/a AVX2=yes popcount=SOFTWARE (SLOW -- link the bincv_core target, do not just add its include path)
/// ```

// -------------------------------------------------------------------------------
// 32-bit Arm of the M or R profile: Cortex-M, Cortex-R. In-order cores with no vector
// unit, no population count, conversions between floating point and 32-bit integers only,
// and a double-precision root and divide that are long unpipelined instructions or library
// calls. The kernel forms shaped for that (impl/lkConfig.hpp, cornerConfig.hpp, ops/ransac.hpp,
// stereo.hpp) default on by this macro. A 32-bit A-profile core is left out: nothing has
// been measured on one. `__arm__` excludes the 64-bit R-profile cores, which have NEON.
// -------------------------------------------------------------------------------
#if defined(__arm__) && defined(__ARM_ARCH_PROFILE) && \
    (__ARM_ARCH_PROFILE == 'M' || __ARM_ARCH_PROFILE == 'R')
#define BINCV_ARM_M_OR_R_PROFILE 1
#endif

// -------------------------------------------------------------------------------
// The gates. BINCV_HAVE_NEON is undefined first because older builds of this library
// passed it on the command line, for some targets with no NEON kernel to turn on.
//
// The DSP arms read four pixels as one word with the first in the low lane, so they need
// a little-endian core. `__ARM_FEATURE_SIMD32` alone would also admit 32-bit A-profile.
//
// !__CUDACC__: a CUDA translation unit takes the portable arms. No vector arm is reachable
// from device code, and nvcc's frontend rejects GCC's AVX-512 headers under -O3.
// -------------------------------------------------------------------------------
#undef BINCV_HAVE_NEON
#if defined(BINCV_EMULATE_DSP)
#define BINCV_HAVE_DSP 1
#elif defined(__ARM_FEATURE_SIMD32) && defined(BINCV_ARM_M_OR_R_PROFILE) && \
    !defined(__ARM_BIG_ENDIAN) && !defined(__CUDACC__)
#define BINCV_HAVE_DSP 1
#include <arm_acle.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(BINCV_NO_NEON)
#define BINCV_HAVE_NEON 1
#include <arm_neon.h>
#elif (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define BINCV_HAVE_AVX2 1
#include <immintrin.h>
#endif

#include "error.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

namespace impl {

/// @brief Defines `bool& name()`, a runtime switch for one arm of a kernel. **INTERNAL.**
///
/// Not a tuning knob. It is how a test holds an arm to the one it replaces in one binary,
/// and how a benchmark shows an arm is running: a vector block that is compiled out by
/// mistake measures the same with its switch on and off. A plain `bool`, so not
/// thread-safe to flip while the kernel runs.
#define BINCV_ARM_SWITCH(name, onByDefault) \
    inline bool& name() {                   \
        static bool on = (onByDefault);     \
        return on;                          \
    }

#if defined(BINCV_HAVE_AVX2)
/// @brief Whether this CPU has AVX2, asked once a process. **INTERNAL.** The library's
/// only CPU probe.
inline bool cpuHasAvx2() {
    static const bool kYes = __builtin_cpu_supports("avx2");
    return kYes;
}
#endif

/// @brief Whether the vector arm behind `armSwitch` runs: one is compiled, the CPU has
/// it, and the switch is on. **INTERNAL.**
inline bool simdReady(const bool& armSwitch) {
#if defined(BINCV_HAVE_AVX2)
    return cpuHasAvx2() && armSwitch;
#elif defined(BINCV_HAVE_NEON) || defined(BINCV_HAVE_DSP)
    return armSwitch;
#else
    (void)armSwitch;
    return false;
#endif
}

}  // namespace impl

/// @brief What this translation unit compiled, and what the CPU under it supports.
/// **API TIER 3.**
/// @note Every field is about the BUILD except `avx2Runtime`, which is about the CPU.
struct SimdStatus {
    bool neon = false;             ///< NEON arms compiled in (aarch64)
    bool dsp = false;              ///< DSP-extension arms compiled in (Cortex-M, Cortex-R)
    bool avx2Compiled = false;     ///< AVX2 arms compiled in (x86 with GCC or Clang)
    bool avx2Runtime = false;      ///<...and this CPU supports AVX2
    bool hardwarePopcount = false; ///< `-mpopcnt` on x86; always true on aarch64 (`cnt`)
    bool isX86 = false;
    bool isAarch64 = false;
};

/// @brief What vector paths are actually active. **API TIER 3.**
/// @note Cheap and safe to call at start-up; the AVX2 runtime probe is cached.
inline SimdStatus simdStatus() {
    SimdStatus s;
#if defined(BINCV_HAVE_NEON)
    s.neon = true;
#elif defined(BINCV_HAVE_DSP)
    s.dsp = true;
#elif defined(BINCV_HAVE_AVX2)
    s.avx2Compiled = true;
    s.avx2Runtime = impl::cpuHasAvx2();
#endif
#if defined(__aarch64__)
    s.isAarch64 = true;
    // ARMv8's `cnt` is unconditional -- there is no aarch64 without it, so there is no
    // flag to forget.
    s.hardwarePopcount = true;
#elif defined(__x86_64__) || defined(__i386__)
    s.isX86 = true;
#if defined(__POPCNT__)
    s.hardwarePopcount = true;
#endif
#endif
    return s;
}

/// @brief One line naming every fast path and whether it is on. **API TIER 3.**
/// @note **LOG THIS ONCE AT START-UP.** It is the whole answer to "why is binCV slower
/// than I expected" for the two failure modes that produce no other symptom --
/// and both of them are silent because the fast and slow paths agree exactly.
/// @note Returns a pointer to a function-local static that every call rewrites; valid
/// for the program's lifetime, not to be freed, and not thread-safe -- call it
/// once at start-up.
inline const char* simdStatusString() {
    static char buf[192];
    const SimdStatus s = simdStatus();
    const char* avx2 = !s.isX86          ? "n/a"
                       : !s.avx2Compiled ? "NOT COMPILED"
                       : s.avx2Runtime   ? "yes"
                                         : "compiled, unsupported by this CPU";
    // The reading is spelled out because a reader who has to work out which combination
    // is bad is a reader who will not notice the bad one.
    //
    // A target with no vector unit and no population count instruction is not
    // misconfigured: the software path is its only path, and "link bincv_core" would
    // change nothing there. A Cortex-M or Cortex-R with the DSP extension has a fast path
    // of its own, the byte-lane arms, and still no population count.
    const bool noFastPath = !s.isX86 && !s.isAarch64 && !s.dsp;
    const char* verdict =
        noFastPath ? "scalar only -- this target has no vector or popcount instruction"
        : s.isAarch64 && !s.neon ? "SLOW -- built without NEON"
        : s.isX86 && !s.hardwarePopcount
            ? "SLOW -- link the bincv_core target, do not just add its include path"
        : s.dsp ? "DSP arms active; this target has no popcount instruction"
                : "fast paths active";
    const char* dsp = s.dsp ? "yes" : (s.isX86 || s.isAarch64) ? "n/a" : "NO";
    std::snprintf(buf, sizeof(buf), "binCV SIMD: NEON=%s DSP=%s AVX2=%s popcount=%s (%s)",
                  s.neon ? "yes" : "NO", dsp, avx2,
                  s.hardwarePopcount ? "hardware" : "SOFTWARE", verdict);
    return buf;
}

}  // namespace BINCV_ABI_NAMESPACE
}  // namespace bincv
