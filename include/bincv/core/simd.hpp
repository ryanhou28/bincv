#pragma once

/// @file simd.hpp
/// @brief Which vector paths this build actually compiled, and the auto-detection that
/// stops one of them from going missing. **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// A FAST PATH THAT DEPENDS ON A CMAKE TARGET GOES MISSING SILENTLY
///
/// `BINCV_HAVE_NEON` and `-mpopcnt` are INTERFACE properties of the `bincv_core` CMake
/// target. binCV is header-only, so an integrator can do the natural thing --
/// `-I.../include`, no `target_link_libraries` -- and get a **correct** library with
/// every NEON kernel `#ifdef`-ed out. Nothing warns, and nothing computes a different
/// answer, because the vector kernels are bit-exact with the scalar ones.
///
/// Measured on a Raspberry Pi 4 (aarch64), keypoint tracking of one frame:
///
/// | keypoint tracking | |
/// |---|---|
/// | include path only | 42.83 ms |
/// | linking `bincv_core` | 19.03 ms |
///
/// **2.25× from one CMake line**, with no diagnostic in between -- an integrator who
/// misses it reports that binCV's tracker is slower than OpenCV's on ARM. The
/// `uint64_t` word-type trap (core/types.hpp) is invisible for the same reason.
///
/// ---------------------------------------------------------------------------
/// THE FIX IS DETECTION, NOT A DIAGNOSTIC
///
/// **On aarch64 the compiler already tells us.** NEON is mandatory in ARMv8, so
/// `__ARM_NEON` and `__aarch64__` are defined with no flags at all -- which means
/// `BINCV_HAVE_NEON` never needed to come from CMake on that target, and making it do so
/// is what tied the fast path to a link line. This header defines it from the
/// compiler's own macros, so **an include-only integration on aarch64 gets the NEON
/// kernels**. Every NEON kernel is aarch64-only, so 32-bit ARM has none to gate, and
/// neither the define nor `simdStatus` claims NEON there.
///
/// **`-mpopcnt` cannot be fixed this way and is not pretended away.** It changes code
/// generation rather than gating a `#if`: without it `__builtin_popcount` becomes a
/// table lookup, worth 3.75x. No header can add a compiler flag to a translation
/// unit it is being included into. What this header does instead is make the omission
/// **visible** -- `simdStatus` reports it, so a consumer can log one line and see it.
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
// THE AUTO-DETECTION. Must come before any `#if defined(BINCV_HAVE_NEON)`, which is
// why this header is included explicitly at the top of every file that has one --
// three of them gate BEFORE their first core include, so relying on transitive
// inclusion would have re-created that silent loss in a new place.
// -------------------------------------------------------------------------------
// `BINCV_NO_NEON` forces the scalar arm, and it is not a convenience: every vector
// arm must be switchable off so a benchmark can time both and show which one it is
// running. Auto-defining `BINCV_HAVE_NEON` from the compiler's macros would
// otherwise leave no way to turn NEON off, so the off-switch is a separate define.
#if !defined(BINCV_HAVE_NEON) && !defined(BINCV_NO_NEON) && defined(__ARM_NEON) && \
    defined(__aarch64__)
#define BINCV_HAVE_NEON 1
#endif
#if defined(BINCV_NO_NEON) && defined(BINCV_HAVE_NEON)
#error "BINCV_NO_NEON and BINCV_HAVE_NEON are both defined -- pick one"
#endif
// -------------------------------------------------------------------------------
// M-PROFILE HAS NO NEON, AND THE COMPILER WILL NOT SAY SO ON ITS OWN.
//
// `arm-none-eabi-g++ -mcpu=cortex-m7 -mfpu=neon` exits 0, emits no diagnostic, and
// defines `__ARM_NEON`. So a build system that concludes "this target has NEON"
// from a `-mfpu=neon` compile check concludes it on a Cortex-M7, and `simdStatus`
// then reports NEON=yes on a part that has no vector unit at all. That is the same
// failure with the sign reversed: not a fast path silently missing, but a fast path
// silently claimed -- and it is worse, because the number it would corrupt is the
// population count measurement that the M-profile port exists to make.
//
// `__ARM_ARCH_PROFILE` is the macro that does know: 'M' on Cortex-M, 'A' on
// Cortex-A. Consulting it keeps the gate on the compiler's own macros, which is
// where this project puts a gate the compiler can decide.
//
// An #error rather than a quiet #undef, because on an M-profile target the define
// can only have come from a build system asserting something untrue, and the line
// GETTING_STARTED tells a reader to log at start-up is the one place that must not
// lie about which paths are live.
#if defined(BINCV_HAVE_NEON) && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')
#error "BINCV_HAVE_NEON is defined for an M-profile target, which has no NEON. A -mfpu=neon compile check is not a NEON test on Cortex-M: it succeeds there. Drop the define; the scalar path is the only path on this part."
#endif

// -------------------------------------------------------------------------------
// THE ARMv7E-M DSP EXTENSION IS AN M-PROFILE FAST PATH, AND `__ARM_FEATURE_SIMD32`
// ALONE DOES NOT SAY M-PROFILE.
//
// The byte-lane instructions (`usub8`, `sel`, `usad8`, ...) behind the DSP arms in
// impl/dsp.hpp are defined on 32-bit A-profile too, where the macro is also set. The
// arms were written and measured for a Cortex-M's single-issue pipeline and checked
// only there and in the host model; on an A-profile part they would be an unmeasured
// path, so they are gated on the profile as well, from the compiler's own macro.
// -------------------------------------------------------------------------------
#if defined(__ARM_FEATURE_SIMD32) && defined(__ARM_ARCH_PROFILE) && \
    (__ARM_ARCH_PROFILE == 'M') && !defined(__CUDACC__)
#define BINCV_HAVE_DSP 1
#endif

#include "error.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief What this translation unit compiled, and what the CPU under it supports.
/// **API TIER 3.**
/// @note Every field is about the BUILD except `avx2Runtime`, which is about the CPU.
struct SimdStatus {
    bool neon = false;             ///< NEON kernels compiled in (aarch64; there are no others)
    bool dsp = false;              ///< ARMv7E-M DSP arms compiled in (M-profile, impl/dsp.hpp)
    bool avx2Compiled = false;     ///< AVX2 kernels compiled in (x86 with a GNU-ish compiler)
    bool avx2Runtime = false;      ///<...and this CPU supports AVX2
    bool hardwarePopcount = false; ///< `-mpopcnt` on x86; always true on aarch64 (`cnt`)
    bool isX86 = false;
    bool isAarch64 = false;
};

/// @brief What vector paths are actually active. **API TIER 3.**
/// @note Cheap and safe to call at start-up; the AVX2 runtime probe is cached.
inline SimdStatus simdStatus() {
    SimdStatus s;
#if defined(BINCV_HAVE_NEON) && defined(__aarch64__)
    s.neon = true;
#endif
#if defined(BINCV_HAVE_DSP)
    s.dsp = true;
#endif
#if defined(__aarch64__)
    s.isAarch64 = true;
    // ARMv8's `cnt` is unconditional -- there is no aarch64 without it, so there is no
    // flag to forget.
    s.hardwarePopcount = true;
#endif
#if defined(__x86_64__) || defined(__i386__)
    s.isX86 = true;
#if defined(__POPCNT__)
    s.hardwarePopcount = true;
#endif
// !__CUDACC__: a CUDA translation unit takes the portable arms (fast.hpp, pack.hpp).
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    s.avx2Compiled = true;
    static const bool kAvx2 = __builtin_cpu_supports("avx2");
    s.avx2Runtime = kAvx2;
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
    // Three readings, not two. A target with no vector unit and no population count
    // instruction is not misconfigured -- the software path is the ONLY path, and
    // "link bincv_core" is advice that would change nothing there. Cortex-M is that
    // target, and with only the two flags below this line read
    // "popcount=SOFTWARE (fast paths active)" on a Cortex-M7: self-contradictory in
    // its own sentence, on the one line GETTING_STARTED tells a reader to trust.
    // A Cortex-M with the DSP extension has a fast path of its own -- the byte-lane
    // arms -- and still no popcount instruction, so it gets a fourth reading.
    const bool noFastPath = !s.isX86 && !s.isAarch64 && !s.dsp;
    const bool slow = (s.isAarch64 && !s.neon) || (s.isX86 && !s.hardwarePopcount);
    const char* verdict =
        noFastPath ? "scalar only -- this target has no vector or popcount instruction"
        : slow     ? "SLOW -- link the bincv_core target, do not just add its include path"
        : s.dsp    ? "DSP arms active; this target has no popcount instruction"
                   : "fast paths active";
    const char* dsp = s.dsp ? "yes" : (s.isX86 || s.isAarch64) ? "n/a" : "NO";
    std::snprintf(buf, sizeof(buf), "binCV SIMD: NEON=%s DSP=%s AVX2=%s popcount=%s (%s)",
                  s.neon ? "yes" : "NO", dsp, avx2,
                  s.hardwarePopcount ? "hardware" : "SOFTWARE", verdict);
    return buf;
}

}  // namespace BINCV_ABI_NAMESPACE
}  // namespace bincv
