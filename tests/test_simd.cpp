// ===========================================================================
// core/simd.hpp -- which fast paths this build actually compiled.
//
// A binCV user added `-I.../include` and never linked `bincv_core`, so every NEON
// kernel was #ifdef-ed out. Nothing warned and nothing computed a different answer --
// the vector kernels are bit-exact with the scalar ones -- and their tracker ran 2.25x
// slower than it should have on a Pi 4. Measured on this repo's own diagnostic, on the
// reference device: 20.31 ms with NEON against 36.16 ms without, 1.78x.
//
// The guard for that is in core/simd.hpp, which derives every gate from the compiler's own
// macros and ignores a build-system define, so a translation unit compiled with no defines
// at all still gets its arms; `scripts/verify_cross.sh`
// and the native aarch64 CI job then compile and run every NEON region. What this file
// pins is the reported STATUS being consistent with the build it is reporting on, which
// is what a consumer logs and acts on.
// ===========================================================================

#include <cstdio>
#include <cstring>

#include "bincv/core/simd.hpp"
#include "test_util.hpp"

BINCV_TEST(Simd, StatusAgreesWithTheBuildItDescribes) {
    const bincv::SimdStatus s = bincv::simdStatus();
    std::printf(" %s\n", bincv::simdStatusString());

    // Exactly one architecture, and it is the one the compiler thinks it is.
#if defined(__aarch64__)
    BINCV_CHECK(s.isAarch64);
    BINCV_CHECK(!s.isX86);
    // ARMv8 makes NEON mandatory, so there is no aarch64 build that legitimately lacks
    // it -- which is precisely why deriving the define from the compiler works and why
    // taking it from a CMake target was the bug.
    BINCV_CHECK(s.neon);
    // `cnt` is unconditional on ARMv8; there is no flag to forget.
    BINCV_CHECK(s.hardwarePopcount);
#elif defined(__x86_64__) || defined(__i386__)
    BINCV_CHECK(s.isX86);
    BINCV_CHECK(!s.isAarch64);
    BINCV_CHECK(!s.neon);
    BINCV_CHECK(!s.dsp);
#elif defined(__arm__)
    // 32-bit ARM: every NEON kernel is aarch64-only, so NEON is never reported here,
    // whatever the build defined; the DSP arms are reported on the M and R profiles.
    BINCV_CHECK(!s.neon);
#if defined(__ARM_FEATURE_SIMD32) && defined(__ARM_ARCH_PROFILE) && \
    (__ARM_ARCH_PROFILE == 'M' || __ARM_ARCH_PROFILE == 'R')
    BINCV_CHECK(s.dsp);
#else
    BINCV_CHECK(!s.dsp);
#endif
#endif

    // The struct and the string cannot disagree: the string is what a consumer reads.
    const char* line = bincv::simdStatusString();
    BINCV_CHECK(line != nullptr && std::strlen(line) > 0);
    BINCV_CHECK(std::strstr(line, "binCV SIMD:") != nullptr);
    BINCV_CHECK(std::strstr(line, s.neon ? "NEON=yes" : "NEON=NO") != nullptr);
    BINCV_CHECK(std::strstr(line, s.dsp                     ? "DSP=yes"
                                  : (s.isX86 || s.isAarch64) ? "DSP=n/a"
                                                             : "DSP=NO") != nullptr);
    BINCV_CHECK(std::strstr(line, s.hardwarePopcount ? "popcount=hardware"
                                                     : "popcount=SOFTWARE") != nullptr);

    // THE VERDICT IS THE POINT OF THE LINE. A build missing a fast path must say so in
    // words -- a reader who has to work out which combination is bad will not notice
    // the bad one.
    // Three verdicts, mirroring simdStatusString. A target with neither a vector unit
    // nor a popcount instruction is not misconfigured -- the software path is the only
    // path, and "link bincv_core" would change nothing there -- so it gets its own
    // wording. Measured on a Cortex-M7 before that branch existed, this line read
    // "popcount=SOFTWARE (fast paths active)", which contradicts itself.
    // A Cortex-M with the DSP extension is the fourth: its byte-lane arms are a fast
    // path, and it still has no popcount instruction.
    const bool noFastPath = !s.isX86 && !s.isAarch64 && !s.dsp;
    const bool slow = (s.isAarch64 && !s.neon) || (s.isX86 && !s.hardwarePopcount);
    BINCV_CHECK((std::strstr(line, "SLOW") != nullptr) == slow);
    if (noFastPath) {
        BINCV_CHECK(std::strstr(line, "scalar only") != nullptr);
    } else if (!slow && s.dsp) {
        BINCV_CHECK(std::strstr(line, "DSP arms active") != nullptr);
    } else if (!slow) {
        BINCV_CHECK(std::strstr(line, "fast paths active") != nullptr);
    }

    // The defines and the report are the same facts, so they cannot drift apart.
#if defined(BINCV_HAVE_NEON)
    BINCV_CHECK(s.neon);
#else
    BINCV_CHECK(!s.neon);
#endif
#if defined(BINCV_HAVE_DSP)
    BINCV_CHECK(s.dsp);
#else
    BINCV_CHECK(!s.dsp);
#endif
#if defined(BINCV_HAVE_AVX2)
    BINCV_CHECK(s.avx2Compiled);
#else
    BINCV_CHECK(!s.avx2Compiled);
#endif
    BINCV_CHECK(int{s.neon} + int{s.dsp} + int{s.avx2Compiled} <= 1);
    // An arm runs exactly where the report says one can.
    BINCV_CHECK_EQ(bincv::impl::simdReady(true), s.neon || s.dsp || s.avx2Runtime);
    BINCV_CHECK(!bincv::impl::simdReady(false));
}

BINCV_TEST_MAIN("test_simd")
