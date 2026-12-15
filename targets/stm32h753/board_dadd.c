/*
 * board_dadd.c -- an exactly rounded double add and subtract for the images built without a
 * double FPU (BINCV_M7_FPU sp or none).
 *
 * libgcc's __aeabi_dadd in the Arm GNU Toolchain 14.2.Rel1 (v7e-m multilibs) is not always
 * correctly rounded: where a small operand of the other sign takes a sum just above a power
 * of two to just below it, with the exponents exactly 33 apart, the result can be a unit in
 * the last place off (a = -0x1.7a5e42p-33, b = 0x1.0000000029b7p+0 gives 0x1.fffffffed90fbp-1
 * where IEEE 754 and the M7's VADD.F64 give ...fcp-1). The host reference computes in IEEE
 * arithmetic, so an image on libgcc's add can leave it. The images link these through
 * -Wl,--wrap=__aeabi_dadd and its two siblings, so every caller gets the IEEE sum: libgcc's
 * where it is right, add_bits' in the one case where it may not be (see add()). Round to
 * nearest, ties to even, with subnormals; NaN in gives a quiet NaN out.
 *
 * The same file as binVIO's targets/stm32h753/board_dadd.c, which was checked against x86's
 * SSE2 add on 500,000,000 operand pairs and against VADD.F64 on the board.
 */
#include <stdint.h>
#include <string.h>

#define SIGN 0x8000000000000000ull
#define EXP_MASK 0x7ff0000000000000ull
#define FRAC 0x000fffffffffffffull
#define HIDDEN 0x0010000000000000ull

static uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static double value(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }

/* a + b on the bit patterns. */
static uint64_t add_bits(uint64_t a, uint64_t b) {
    uint64_t aa = a & ~SIGN, bb = b & ~SIGN;
    if (aa < bb) { uint64_t t = a; a = b; b = t; t = aa; aa = bb; bb = t; }
    /* |a| >= |b| from here; a NaN sorts above infinity, so a holds any NaN. */
    if (aa >= EXP_MASK) {
        if (aa > EXP_MASK) return a | 0x0008000000000000ull;           /* NaN */
        if (bb == EXP_MASK && ((a ^ b) & SIGN)) return 0x7ff8000000000000ull;  /* inf - inf */
        return a;                                                        /* inf */
    }
    if (bb == 0) return aa == 0 ? (a & b) : a;        /* -0 only for -0 + -0 */
    int ea = (int)(aa >> 52), eb = (int)(bb >> 52);
    uint64_t ma = aa & FRAC, mb = bb & FRAC;
    if (ea) ma |= HIDDEN; else ea = 1;
    if (eb) mb |= HIDDEN; else eb = 1;
    ma <<= 3; mb <<= 3;                               /* guard, round and sticky bits */
    int d = ea - eb;
    if (d > 0) mb = d > 60 ? 1 : (mb >> d) | ((mb << (64 - d)) != 0);
    uint64_t sign = a & SIGN, m;
    int e = ea;
    if ((a ^ b) & SIGN) {
        m = ma - mb;
        if (m == 0) return 0;                         /* x - x is +0 */
        /* With d >= 2 at most one shift is needed and the sticky bit is never shifted
           into the kept bits; with d <= 1, mb lost nothing. */
        while (!(m & (HIDDEN << 3)) && e > 1) { m <<= 1; --e; }
    } else {
        m = ma + mb;
        if (m & (HIDDEN << 4)) { m = (m >> 1) | (m & 1); ++e; }
    }
    uint64_t r = m & 7;
    m >>= 3;
    if (r > 4 || (r == 4 && (m & 1))) {
        ++m;
        if (m & (HIDDEN << 1)) { m >>= 1; ++e; }
    }
    if (e >= 0x7ff) return sign | EXP_MASK;
    uint64_t ef = (m & HIDDEN) ? (uint64_t)e : 0;     /* no hidden bit: subnormal */
    return sign | (ef << 52) | (m & FRAC);
}

/* The run-time ABI's helpers take and return doubles in core registers in every float ABI. */
#ifndef SOFT_ABI
#define SOFT_ABI __attribute__((pcs("aapcs")))
#endif
SOFT_ABI double __real___aeabi_dadd(double a, double b);

/* libgcc's add where it rounds correctly, this one where it may not. Its __adddf3 aligns the
   smaller operand into three words; past a shift of 32 the lowest word is kept only as a
   sticky bit (its "orr ip, ip, #2"). That is enough to round in the larger operand's binade,
   but when a sum of opposite signs falls one binade and the result is shifted left a bit,
   the new rounding bit comes from the word that was dropped, and only at a shift of exactly
   33 is it that word's top bit, so only then can the sum round the wrong way. The shift is
   the larger exponent less the smaller, a subnormal's exponent counting as 1. Those sums are
   done here, everything else by libgcc. binVIO's board battery compares both with
   VADD.F64, libgcc's add per shift and this one on every kind. */
/* Out of line, with the helpers' own ABI, so the common path stays a few instructions. */
__attribute__((noinline)) SOFT_ABI static double slow(uint64_t a, uint64_t b) { return value(add_bits(a, b)); }
static double add(uint64_t a, uint64_t b) {
    if ((a ^ b) & SIGN) {
        int ea = (int)((a >> 52) & 0x7ff), eb = (int)((b >> 52) & 0x7ff);
        int d = (ea ? ea : 1) - (eb ? eb : 1);
        if (d == 33 || d == -33) return slow(a, b);
    }
    return __real___aeabi_dadd(value(a), value(b));
}

SOFT_ABI double __wrap___aeabi_dadd(double a, double b) { return add(bits(a), bits(b)); }
SOFT_ABI double __wrap___aeabi_dsub(double a, double b) { return add(bits(a), bits(b) ^ SIGN); }
SOFT_ABI double __wrap___aeabi_drsub(double a, double b) { return add(bits(b), bits(a) ^ SIGN); }
