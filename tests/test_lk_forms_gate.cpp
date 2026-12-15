// The default of BINCV_LK_NARROW_FORMS (bincv/impl/lkForms.hpp) on every core it names.
//
// The gate comes from the compiler's own macros, and no test host is a Cortex-M4F, a
// RISC-V core or an Xtensa: built natively, the gate is only ever seen answering for the
// host. So tests/lk_forms_gate_case.cpp includes it under each core's predefined macros,
// one translation unit per case, and this suite reads what each one decided.

#include <cstdio>

#include "bincv/impl/lkForms.hpp"
#include "test_util.hpp"

int lkFormsGateCase1();
int lkFormsGateCase2();
int lkFormsGateCase3();
int lkFormsGateCase4();
int lkFormsGateCase5();
int lkFormsGateCase6();
int lkFormsGateCase7();
int lkFormsGateCase8();
int lkFormsGateCase9();
int lkFormsGateCase10();
int lkFormsGateCase11();
int lkFormsGateCase12();

namespace {

struct GateCase {
    const char* core;
    int (*forms)();
    int expected;
};

constexpr int kOut = 0;  // Double alone
constexpr int kIn = 1;   // Float and Fixed compiled as well

}  // namespace

BINCV_TEST(LkFormsGate, NarrowFormsExactlyWhereThereIsNoDoubleFpu) {
    const GateCase cases[] = {
        {"Cortex-M7, double-precision FPU", lkFormsGateCase1, kOut},
        {"Cortex-M4F, single-precision FPU", lkFormsGateCase2, kIn},
        {"Cortex-M33, single-precision FPU", lkFormsGateCase3, kIn},
        {"Cortex-M0 or soft float, no FPU", lkFormsGateCase4, kIn},
        {"AArch64", lkFormsGateCase5, kOut},
        {"RISC-V RV32IMC (GAP8, ESP32-C3)", lkFormsGateCase6, kIn},
        {"RISC-V RV32IMAFC", lkFormsGateCase7, kIn},
        {"RISC-V RV64GC", lkFormsGateCase8, kOut},
        {"Xtensa LX7 (ESP32-S3), single-precision FPU", lkFormsGateCase9, kIn},
        {"Xtensa, no FPU", lkFormsGateCase10, kIn},
        {"x86-64", lkFormsGateCase11, kOut},
        {"RISC-V RV32IMC with Zdinx", lkFormsGateCase12, kOut},
    };
    for (const GateCase& c : cases) {
        const int got = c.forms();
        std::printf(" %-46s narrow forms %d (expected %d)\n", c.core, got, c.expected);
        BINCV_CHECK_EQ(got, c.expected);
    }
}

BINCV_TEST_MAIN("test_lk_forms_gate")
