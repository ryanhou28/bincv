#!/usr/bin/env bash
#
# verify_cortex_m.sh -- Cortex-M (ARMv7E-M) correctness gate.
#
# Cortex-M is the target binCV's memory claim is aimed at, and it is the one the
# other gates cannot see at all. Three things are true here and nowhere else in
# this repository's verification:
#
#   * `size_t` is 32 bits. Every index, stride and planeWords() is a size_t, and
#     the four-word-type sweep is otherwise only ever compiled at 64-bit pointer
#     width. The first run of this gate found a test asserting `size_t{1} << 63`.
#   * There is no population count instruction and no NEON, so the software path
#     is the only path and every vector `#if` takes its other branch.
#   * There is no OS. No heap beyond what the link provides, no exceptions, no
#     threads -- `-fno-exceptions -fno-rtti`, newlib, no vendor SDK.
#
# It also checks which 32-bit Arm cores compile the DSP extension's arms (core/simd.hpp):
# the M and R profiles with the extension, and nothing else. A Cortex-R5 has the same
# instructions, and a core that loses the arms computes the same answers more slowly, so
# only a look at the compiled code notices.
#
# It also holds the stack figure ops/essential.hpp publishes to the compiler's own.
#
# CORRECTNESS ONLY, AND COMPILE-ONLY. This gate does not execute anything: a
# Cortex-M image cannot run on the host, and qemu-system emulation of a specific
# part is a heavier dependency than a gate should carry; a cross-compiler
# suffices for a correctness gate. Execution is verified on real hardware -- see
# targets/stm32h753/README.md -- and nothing here is a timing result.
#
#   ./scripts/verify_cortex_m.sh
#
# The toolchain is found on PATH, or via BINCV_ARM_TOOLCHAIN_DIR:
#
#   BINCV_ARM_TOOLCHAIN_DIR=~/toolchains/arm-gnu-.../bin ./scripts/verify_cortex_m.sh
#
# The suites compile to /dev/null, but the firmware link step is a real CMake
# build tree, created under $TMPDIR and deleted on exit. On a machine whose root
# filesystem is nearly full, put it somewhere else:
#
#   BINCV_CORTEX_M_BUILD_DIR=/scratch/bincv-cortex-m ./scripts/verify_cortex_m.sh
#
# EXIT CODES
#   0   Cortex-M compilation verified
#   1   verification FAILED
#   2   bad invocation -- the build directory it was given is unusable
#   77  could not run at all (no arm-none-eabi toolchain) -- NOT a pass, the same
#       contract scripts/verify_cross.sh uses so that a caller can tell a skipped
#       run from a verified one.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}"

MCPU="-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard"
WARN="-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror"
LANG_FLAGS="-std=c++17 -O2 -fno-exceptions -fno-rtti"

echo "============================================================"
echo "  binCV -- Cortex-M7 correctness (compile-only, 32-bit size_t)"
echo "============================================================"
echo

skip() {
    echo
    echo "  SKIPPED: $1"
    echo "  Cortex-M compilation was NOT verified. This is not a failure -- but it"
    echo "  is also not a pass, and Cortex-M is the target the memory claim is for."
    echo "  Install an arm-none-eabi toolchain, or set BINCV_ARM_TOOLCHAIN_DIR."
    echo "  (exit 77, so a caller can tell this apart from a verified pass.)"
    echo
    exit 77
}

# --- availability ------------------------------------------------------------
if [[ -n "${BINCV_ARM_TOOLCHAIN_DIR:-}" ]]; then
    CXX="${BINCV_ARM_TOOLCHAIN_DIR}/arm-none-eabi-g++"
    [[ -x "${CXX}" ]] || skip "BINCV_ARM_TOOLCHAIN_DIR is set but ${CXX} is not executable"
else
    command -v arm-none-eabi-g++ >/dev/null 2>&1 || \
        skip "arm-none-eabi-g++ is not on PATH and BINCV_ARM_TOOLCHAIN_DIR is unset"
    CXX="$(command -v arm-none-eabi-g++)"
fi

echo "  toolchain: ${CXX}"
echo "             $("${CXX}" --version | head -1)"

# The compiler must actually be an M-profile one. A host g++ symlinked into place,
# or an aarch64 cross-compiler, would compile most of this and prove nothing about
# the target -- and __ARM_ARCH_PROFILE is the same macro core/simd.hpp gates on.
# (GCC spells the profile as the character constant 'M', which -dM prints as 77.)
#
# This probe decides whether the gate runs at all, so it is deliberately not
# `... | grep -q` with the compiler's stderr sent to /dev/null. That spelling
# skipped once, here, on an arm-none-eabi-g++ 14.2 that reports __ARM_ARCH_PROFILE
# 77 when asked directly -- while scripts/verify.sh was building on 12 cores. It
# has not been reproduced since, including 120 attempts under synthetic load, and
# the spelling is why: it threw away both things that would have said which
# failure it was. Two holes, closed rather than diagnosed:
#
#   * grep -q exits at its first match and closes the pipe. The compiler is
#     still writing -- the dump is ~16 KB over several writes and the match lands
#     at byte ~9000 -- so it can take SIGPIPE and exit 141, which `set -o
#     pipefail` makes the PIPELINE's status even though the match succeeded. The
#     same SIGPIPE-under-pipefail failure scripts/verify.sh's print_first()
#     documents. Capturing first cannot lose that race: nothing closes the read
#     end early.
#   * Discarding stderr made every other way the probe can fail -- the compiler
#     not starting, a missing shared library, a killed process -- indistinguishable
#     from "this is not an M-profile compiler". A gate that skips must say WHY,
#     or the next person re-runs it and believes whichever answer they get. If
#     this ever skips again, the compiler's own words are now in the output.
PROBE_OUT="$(echo 'int main(){return 0;}' | "${CXX}" ${MCPU} -x c++ -dM -E - 2>&1)"
case "${PROBE_OUT}" in
    *"__ARM_ARCH_PROFILE 77"*) ;;
    *)
        echo "  the target-profile probe did not find __ARM_ARCH_PROFILE. The compiler said:"
        printf '%s\n' "${PROBE_OUT:-<no output at all>}" | sed -n '1,10{s/^/      /;p}'
        skip "${CXX} did not report an M-profile target for ${MCPU}"
        ;;
esac
echo "  ok -- reports __ARM_ARCH_PROFILE 'M'"
echo

# --- what is excluded, and why -----------------------------------------------
# Named individually. A gate that silently skips what it cannot build reports a
# pass for a shrinking set of files, which is the vacuity this project's warning
# policy exists to prevent.
declare -A EXCLUDED=(
  [test_parallel]="threads/pool.hpp needs <thread>/<mutex>; newlib has none. ARCHITECTURE 9: binCV is serial by default and threads through a caller-installed backend, so a target with no threads never installs one."
  [test_parallel_other_tu]="the second translation unit of test_parallel; it includes threads/pool.hpp for the same reason and is excluded for the same reason."
  [test_opencv_interop]="needs OpenCV, which is not an embedded dependency."
  [test_equivalence]="needs OpenCV; guarded by its own #error."
  [test_covariance_n_bound]="a deliberate compile FAILURE, driven by tests/expect_fatal.cmake. Checked below rather than skipped."
  [test_area_half_signed]="a deliberate compile FAILURE, once per entry point (tests/CMakeLists.txt). Checked below rather than skipped."
)

echo "  not compiled here, by design:"
for name in "${!EXCLUDED[@]}"; do
    printf '    %-24s %s\n' "${name}" "${EXCLUDED[$name]}"
done | sort
echo

# --- compile ------------------------------------------------------------------
#
# The firmware tree below is a real CMake build; BINCV_CORTEX_M_BUILD_DIR moves
# it off the default $TMPDIR, the same escape hatch scripts/verify.sh gives with
# BINCV_BUILD_DIR. Still removed on exit either way.
if [[ -n "${BINCV_CORTEX_M_BUILD_DIR:-}" ]]; then
    TMP_PARENT="${BINCV_CORTEX_M_BUILD_DIR}"
    TMP_SOURCE="BINCV_CORTEX_M_BUILD_DIR"
else
    TMP_PARENT="${TMPDIR:-/tmp}"
    TMP_SOURCE="TMPDIR"
fi
# Name which setting produced the path. Reporting the variable this gate reads
# for a path that came from the default tells a reader to go fix something they
# never set.
if ! mkdir -p "${TMP_PARENT}" 2>/dev/null || [[ ! -w "${TMP_PARENT}" ]]; then
    echo "  ${TMP_SOURCE}='${TMP_PARENT}' is not a writable directory" >&2
    exit 2
fi
TMP_DIR="$(mktemp -d "${TMP_PARENT%/}/bincv-cortex-m.XXXXXX")" || TMP_DIR=""
if [[ -z "${TMP_DIR}" ]]; then
    echo "  could not create a build tree under ${TMP_SOURCE}='${TMP_PARENT}'" >&2
    exit 2
fi
trap 'rm -rf "${TMP_DIR}"' EXIT
if [[ "${TMP_SOURCE}" == "BINCV_CORTEX_M_BUILD_DIR" ]]; then
    echo "  build tree: ${TMP_DIR}"
fi

INCLUDES="-I${SRC_DIR}/include -I${SRC_DIR}/tests"
compiled=0
failed=0
warned=0
FAILED_LIST=()

echo "  compiling the suites for cortex-m7..."
for src in "${SRC_DIR}"/tests/test_*.cpp; do
    base="$(basename "${src}" .cpp)"
    [[ -n "${EXCLUDED[$base]:-}" ]] && continue

    log="${TMP_DIR}/${base}.log"
    if "${CXX}" ${MCPU} ${LANG_FLAGS} ${WARN} ${INCLUDES} -c "${src}" -o /dev/null 2>"${log}"; then
        compiled=$((compiled + 1))
        if grep -q 'warning:' "${log}"; then
            warned=$((warned + 1))
            echo "    WARNING in ${base}:"
            head -5 "${log}" | sed 's/^/      /'
        fi
    else
        failed=$((failed + 1))
        FAILED_LIST+=("${base}")
        echo "    FAILED ${base}:"
        grep -E 'error:' "${log}" | head -4 | sed 's/^/      /'
    fi
done
echo "  ${compiled} suite(s) compiled clean, ${failed} failed"

# --- the negative test must still fail ---------------------------------------
# The same argument as verify.sh's gate self-check: a check nobody has watched
# fail is not known to work, and a static_assert that stopped firing on this
# target would look exactly like a pass.
echo
echo "  checking that the deliberate-failure suites still fail to compile..."
for fatal in "test_covariance_n_bound" "test_area_half_signed" \
             "test_area_half_signed -DBINCV_SIGNED_STREAM=1"; do
    read -r fatal_src fatal_def <<< "${fatal}"
    # shellcheck disable=SC2086
    if "${CXX}" ${MCPU} ${LANG_FLAGS} ${WARN} ${INCLUDES} ${fatal_def} \
            -c "${SRC_DIR}/tests/${fatal_src}.cpp" -o /dev/null 2>/dev/null; then
        echo "    FAILED: ${fatal} COMPILED. Its static_assert is not firing"
        echo "            on this target, so what it refuses is accepted here."
        failed=$((failed + 1))
    else
        echo "    ok -- ${fatal} fails, as it must"
    fi
done

# --- the DSP arms, on the profiles that have them -----------------------------
echo
echo "  checking the DSP arms on Cortex-R5 and their absence elsewhere..."
R5="-mcpu=cortex-r5 -mthumb -mfpu=vfpv3-d16 -mfloat-abi=hard"
A7="-mcpu=cortex-a7 -mthumb -mfpu=neon-vfpv4 -mfloat-abi=hard"
M0="-mcpu=cortex-m0 -mthumb"
DSP_INSTRUCTIONS='uadd8|usub8|uqsub8|uhadd8|usada?8|uxtab16|sel'
# suite, core flags, "dsp" or "none"
dsp_check() {
    local obj="${TMP_DIR}/$1.o" log="${TMP_DIR}/$1-dsp.log" count
    # shellcheck disable=SC2086
    if ! "${CXX}" $2 ${LANG_FLAGS} ${WARN} ${INCLUDES} -c "${SRC_DIR}/tests/$1.cpp" \
            -o "${obj}" 2>"${log}"; then
        echo "    FAILED: $1 does not compile for ${2%% *}"
        grep -E 'error:' "${log}" | head -4 | sed 's/^/      /'
        failed=$((failed + 1))
        return
    fi
    count="$("${CXX%g++}objdump" -d "${obj}" | grep -cE "[[:space:]](${DSP_INSTRUCTIONS})[[:space:]]")"
    if [[ ("$3" == dsp && ${count} -eq 0) || ("$3" == none && ${count} -ne 0) ]]; then
        echo "    FAILED: $1 for ${2%% *} has ${count} DSP instructions; expected $3"
        failed=$((failed + 1))
    else
        echo "    ok -- $1 for ${2%% *}: ${count} DSP instructions"
    fi
}
for suite in test_edge test_median_wide test_resize_area_half test_sensor_bin_half; do
    dsp_check "${suite}" "${R5}" dsp
done
dsp_check test_edge "${A7}" none
dsp_check test_edge "${M0}" none

# --- the five-point solver's stack --------------------------------------------
# essentialSolverStackBytes() is what a caller sizes a stack from, so it is held to the
# whole chain the compiler reports, at each FPU and optimization level a build here uses.
echo
echo "  measuring the five-point solver's stack against essentialSolverStackBytes()..."
stack_limit="$(sed -n 's/.*essentialSolverStackBytes() { return \([0-9]*\); }.*/\1/p' \
    "${SRC_DIR}/include/bincv/ops/essential.hpp")"
cat > "${TMP_DIR}/stack.cpp" <<'EOF'
#include "bincv/ops/essential.hpp"
using namespace bincv;
extern "C" int solver(const Point2f* a, const Point2f* b, EssentialMatrix* e) {
    return fivePointEssential(a, b, e);
}
extern "C" int solverRealRoots(const Point2f* a, const Point2f* b, EssentialMatrix* e) {
    return fivePointEssentialRealRoots(a, b, e);
}
EOF
stack_worst=0
for fpu in "-mfpu=fpv5-d16 -mfloat-abi=hard" "-mfpu=fpv5-sp-d16 -mfloat-abi=hard" \
           "-mfloat-abi=soft"; do
    for opt in -O2 -O3 -Os; do
        # shellcheck disable=SC2086
        if ! chains="$("${CXX}" -mcpu=cortex-m7 -mthumb ${fpu} ${LANG_FLAGS} ${opt} -DNDEBUG \
                ${INCLUDES} -fcallgraph-info=su -c "${TMP_DIR}/stack.cpp" \
                -o "${TMP_DIR}/stack.o" 2>&1 \
                && python3 "${SRC_DIR}/scripts/stack_chain.py" "${TMP_DIR}/stack.ci" \
                    solver solverRealRoots 2>&1)"; then
            echo "    FAILED: could not measure the stack (${fpu} ${opt}): ${chains}"
            failed=$((failed + 1))
            continue
        fi
        while IFS=$'\t' read -r bytes function chain; do
            if [[ ${bytes} -gt ${stack_worst} ]]; then
                stack_worst=${bytes}
                stack_chain="${function}, ${fpu} ${opt}: ${chain}"
            fi
        done <<< "${chains}"
    done
done
if [[ -z "${stack_limit}" || ${stack_worst} -eq 0 || ${stack_worst} -gt ${stack_limit} ]]; then
    echo "    FAILED: the deepest chain is ${stack_worst} bytes and the header says" \
         "'${stack_limit}'"
    failed=$((failed + 1))
else
    echo "    ok -- ${stack_worst} bytes at the deepest, ${stack_limit} published"
fi
echo "    ${stack_chain:-}"

# --- the library must link into a real image ---------------------------------
# Compiling every suite proves the headers are portable. It does not prove the
# library links with no OS underneath it, which is a separate failure mode:
# a missing symbol appears only at link time.
echo
echo "  linking the bare-metal image (proves it links with no OS)..."
FW_DIR="${TMP_DIR}/fw"
fw_ok=0
if cmake -S "${SRC_DIR}" -B "${FW_DIR}" \
        -DCMAKE_TOOLCHAIN_FILE="${SRC_DIR}/cmake/toolchain-cortex-m7.cmake" \
        ${BINCV_ARM_TOOLCHAIN_DIR:+-DBINCV_ARM_TOOLCHAIN_DIR="${BINCV_ARM_TOOLCHAIN_DIR}"} \
        -DBINCV_USE_OPENCV=OFF -DBINCV_BUILD_TESTS=OFF -DBINCV_BUILD_BENCHMARKS=OFF \
        -DBINCV_BUILD_EMBEDDED=ON -DBINCV_WERROR=ON > "${TMP_DIR}/fw-configure.log" 2>&1; then
    if cmake --build "${FW_DIR}" -j"$(nproc 2>/dev/null || echo 4)" \
            > "${TMP_DIR}/fw-build.log" 2>&1; then
        fw_ok=1
        # The SIMD line the firmware would print is the one GETTING_STARTED tells a
        # reader to trust. A Cortex-M7 has the DSP extension and no popcount
        # instruction, so the line must say exactly that -- not "fast paths active",
        # and not "scalar only", which would mean the DSP arms are compiled out.
        #
        # `strings | grep -q` is spelled as a capture for the reason the profile
        # check above is: grep -q closes the pipe on its first match, strings takes
        # SIGPIPE on a multi-megabyte ELF, and pipefail turns that into a failure --
        # here a FALSE red, reporting a correct image as claiming a fast path.
        # Every image, since each is what a figure on the board is taken from.
        for ELF in "${FW_DIR}"/targets/stm32h753/bincv_m7_*.elf; do
            simd_ok=0
            if grep -q 'DSP arms active' "${ELF}" 2>/dev/null; then
                simd_ok=1
            else
                elf_strings="$(strings "${ELF}" 2>/dev/null || true)"
                case "${elf_strings}" in *'DSP arms active'*) simd_ok=1 ;; esac
            fi
            if [[ ${simd_ok} -eq 1 ]]; then
                echo "    ok -- $(basename "${ELF}") links, and its SIMD status reports 'DSP arms active'"
            else
                echo "    FAILED: $(basename "${ELF}") links but does not carry the 'DSP arms active'"
                echo "            status string, so simdStatusString is misreading this target."
                failed=$((failed + 1))
            fi
            size_line="$("${CXX%g++}size" "${ELF}" 2>/dev/null | tail -1)"
            [[ -n "${size_line}" ]] && echo "    size (text/data/bss): ${size_line}"
        done
    else
        echo "    FAILED to build:"
        grep -E 'error:|Error' "${TMP_DIR}/fw-build.log" | head -5 | sed 's/^/      /'
        failed=$((failed + 1))
    fi
else
    echo "    FAILED to configure:"
    tail -5 "${TMP_DIR}/fw-configure.log" | sed 's/^/      /'
    failed=$((failed + 1))
fi

# --- verdict ------------------------------------------------------------------
echo
echo "============================================================"
if [[ ${failed} -eq 0 && ${warned} -eq 0 ]]; then
    echo "  CORTEX-M OK -- ${compiled} suites compile clean at 32-bit size_t,"
    echo "  the negative test still fails, and the bare-metal image links."
    echo "  Compile-only: nothing was executed. Execution is verified on hardware,"
    echo "  see targets/stm32h753/README.md."
    echo "============================================================"
    exit 0
fi
echo "  CORTEX-M FAILED -- ${failed} error(s), ${warned} warning(s)"
[[ ${#FAILED_LIST[@]} -gt 0 ]] && echo "  suites that did not compile: ${FAILED_LIST[*]}"
echo "============================================================"
exit 1
