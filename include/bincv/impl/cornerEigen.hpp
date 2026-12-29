#pragma once

/// @file cornerEigen.hpp
/// @brief The response of one window: the smaller eigenvalue of a 2x2 matrix of exact
/// integers, and the two tables that stand in for its square root over a 3x3 window.
/// **INTERNAL.** The Lucas-Kanade tracker gates its windows on the same function.

#include <cmath>

#include "../core/error.hpp"
#include "../core/simd.hpp"
#include "../core/types.hpp"
#include "cornerConfig.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {
namespace impl {

/// @brief The smaller eigenvalue of `[[xx, xy], [xy, yy]]`, from exact integers.
/// @return `(S - sqrt(D))/2` with `S = xx + yy` and `D = (xx - yy)^2 + 4*xy^2`,
/// rounded once to `float`.
/// @note Spelled with INTEGER operands under the root on purpose: the halved form
/// `(a + c) - sqrt((a - c)^2 + b^2)` that gftt.cpp uses rounds `a`, `b` and
/// `c` before the root, which is a rounding the root's correct rounding does
/// not bound. These two agree exactly whenever the halved form is exact, and
/// this one is exact strictly more often.
/// @note Exactly 0.0f iff `xx*yy - xy*xy == 0`; otherwise at least
/// `1/(2*blockSize^2)`. See PRECISION at the top of the file -- the `!= 0`
/// test in the selection depends on it and needs no epsilon.
/// @note BINCV_HOST_DEVICE. Three integers in, one float out. The claim this
/// carries is not "it compiles on the device" but "it gives the same float":
/// the operands under the root are exact integers and the expression is
/// IEEE-754 double arithmetic with one correctly-rounded square root, which
/// both targets have, so the two agree bit for bit and the CUDA suite sweeps
/// that rather than assuming it. Do not let this become `sqrtf`, `--use_fast_math`
/// or a reassociated form on either side: a corner response that differs in
/// the last bit changes which corners survive a quality-level cut.
BINCV_HOST_DEVICE inline float minEigenValue(long long xx, long long yy, long long xy) {
    const double s = static_cast<double>(xx) + static_cast<double>(yy);
    const double d = static_cast<double>(xx) - static_cast<double>(yy);
    const double c = static_cast<double>(xy);
    const double disc = d * d + 4.0 * c * c;
    return static_cast<float>(0.5 * (s - std::sqrt(disc)));
}

/// @brief `sqrt(d*d + 4*c*c)` for `d`, `c` in [0, 9], correctly rounded. **INTERNAL.**
/// Exact hex literals: Python's `float.hex(math.sqrt(d*d + 4*c*c))`.
inline constexpr double kCornerRoot3x3[10][10] = {
    {0x0.0p+0, 0x1.0000000000000p+1, 0x1.0000000000000p+2, 0x1.8000000000000p+2, 0x1.0000000000000p+3, 0x1.4000000000000p+3, 0x1.8000000000000p+3, 0x1.c000000000000p+3, 0x1.0000000000000p+4, 0x1.2000000000000p+4},
    {0x1.0000000000000p+0, 0x1.1e3779b97f4a8p+1, 0x1.07e0f66afed07p+2, 0x1.854bfb363dc39p+2, 0x1.01fe03f61bad0p+3, 0x1.419894c2329f0p+3, 0x1.8154be2773526p+3, 0x1.c12432fec0329p+3, 0x1.007fe00ff6070p+4, 0x1.2071b0abcd838p+4},
    {0x1.0000000000000p+1, 0x1.6a09e667f3bcdp+1, 0x1.1e3779b97f4a8p+2, 0x1.94c583ada5b53p+2, 0x1.07e0f66afed07p+3, 0x1.465655f122ff6p+3, 0x1.854bfb363dc39p+3, 0x1.c48c6001f0ac0p+3, 0x1.01fe03f61bad0p+4, 0x1.21c5b70d9f824p+4},
    {0x1.8000000000000p+1, 0x1.cd82b446159f3p+1, 0x1.4000000000000p+2, 0x1.ad5336963eefcp+2, 0x1.11687a8ae14a3p+3, 0x1.4e16fdacff937p+3, 0x1.8bd171a07e38ap+3, 0x1.ca2b9714180f7p+3, 0x1.04760c95db310p+4, 0x1.23f8fc68ae52bp+4},
    {0x1.0000000000000p+2, 0x1.1e3779b97f4a8p+2, 0x1.6a09e667f3bcdp+2, 0x1.cd82b446159f3p+2, 0x1.1e3779b97f4a8p+3, 0x1.58a68a4a8d9f3p+3, 0x1.94c583ada5b53p+3, 0x1.d1ed52076fbe9p+3, 0x1.07e0f66afed07p+4, 0x1.2706821902e9ap+4},
    {0x1.4000000000000p+2, 0x1.58a68a4a8d9f3p+2, 0x1.99ccc999fff00p+2, 0x1.f3db2174e7468p+2, 0x1.2de32c6628741p+3, 0x1.65c55827df1d2p+3, 0x1.a000000000000p+3, 0x1.dbb6d5ce3a42fp+3, 0x1.0c3578c15393ep+4, 0x1.2ae79842f2858p+4},
    {0x1.8000000000000p+2, 0x1.94c583ada5b53p+2, 0x1.cd82b446159f3p+2, 0x1.0f876ccdf6cd9p+3, 0x1.4000000000000p+3, 0x1.752e50db3a3a2p+3, 0x1.ad5336963eefcp+3, 0x1.e768d399dc470p+3, 0x1.11687a8ae14a3p+4, 0x1.2f9422c23c47ep+4},
    {0x1.c000000000000p+2, 0x1.d1ed52076fbe9p+2, 0x1.01fe03f61bad0p+3, 0x1.2706821902e9ap+3, 0x1.542a278d2d036p+3, 0x1.869c1a85cc346p+3, 0x1.bc8ee6b2865b9p+3, 0x1.f4e115049ec26p+3, 0x1.176d9090c79a8p+4, 0x1.3502e64db5456p+4},
    {0x1.0000000000000p+3, 0x1.07e0f66afed07p+3, 0x1.1e3779b97f4a8p+3, 0x1.4000000000000p+3, 0x1.6a09e667f3bcdp+3, 0x1.99ccc999fff00p+3, 0x1.cd82b446159f3p+3, 0x1.01fe03f61bad0p+4, 0x1.1e3779b97f4a8p+4, 0x1.3b29d7d635662p+4},
    {0x1.2000000000000p+3, 0x1.2706821902e9ap+3, 0x1.3b29d7d635662p+3, 0x1.5a22073490377p+3, 0x1.8154be2773526p+3, 0x1.ae841693db8b4p+3, 0x1.e000000000000p+3, 0x1.0a4b06be193b9p+4, 0x1.25b89092b8fbfp+4, 0x1.41fe68f0af33dp+4},
};

/// @brief `minEigenValue` for the counts of a 3x3 window -- `xx`, `yy` in [0, 9],
/// `xy` in [-9, 9] -- with the square root read from a table. **INTERNAL.**
/// The same float, bit for bit: `D = (xx - yy)^2 + 4*xy^2` depends only on
/// `|xx - yy|` and `|xy|`, ten values each, so the hundred correctly rounded roots
/// are the table, and everything around the root is `minEigenValue`'s own double
/// expression. `Corner.RootTable_EveryWindowCount` compares all 1,900 inputs, and
/// each entry against `std::sqrt`.
constexpr float minEigenValue3x3(int xx, int yy, int xy) {
    const int d = xx > yy ? xx - yy : yy - xx;
    const int c = xy < 0 ? -xy : xy;
    return static_cast<float>(0.5 * (static_cast<double>(xx + yy) - kCornerRoot3x3[d][c]));
}

/// @brief Every value `minEigenValue3x3` can return, indexed `[xx][yy][|xy|]`.
/// **INTERNAL.** 1,000 floats, 4,000 bytes.
struct CornerResponse3x3 {
    float v[10][10][10];
};

/// @brief The table, filled by the compiler from `minEigenValue3x3` itself.
/// @note Built at compile time, so the conversions, the subtraction and the multiply
/// are the compiler's IEEE arithmetic and none of them is in the image: a core with no
/// double FPU pays nothing for them. `|xy|` is enough because the root depends on `xy*xy`
/// only. `Corner.ResponseTable_EveryWindowCount` holds every entry to `minEigenValue`.
constexpr CornerResponse3x3 makeCornerResponse3x3() {
    CornerResponse3x3 t{};
    for (int xx = 0; xx < 10; ++xx)
        for (int yy = 0; yy < 10; ++yy)
            for (int c = 0; c < 10; ++c) t.v[xx][yy][c] = minEigenValue3x3(xx, yy, c);
    return t;
}
inline constexpr CornerResponse3x3 kCornerResponse3x3 = makeCornerResponse3x3();

#if BINCV_CORNER_ROOT_TABLE
/// @brief Select `minEigenValue3x3` in the 3x3 response. **INTERNAL, and not a tuning
/// knob.** Exists where the table is compiled (BINCV_CORNER_ROOT_TABLE); on by default
/// on M- and R-profile Arm.
BINCV_ARM_SWITCH(cornerRootTableEnabled, BINCV_CORNER_ROOT_TABLE_DEFAULT != 0)

/// @brief Read the whole 3x3 response from `kCornerResponse3x3` instead of computing
/// it around the tabled root. **INTERNAL, and not a tuning knob.** The same floats;
/// it removes the last double arithmetic from the per-pixel path, which a core
/// without a double FPU does in software. Applies only while
/// `cornerRootTableEnabled()` is on. Default: BINCV_CORNER_RESPONSE_TABLE_DEFAULT.
BINCV_ARM_SWITCH(cornerResponseTableEnabled, BINCV_CORNER_RESPONSE_TABLE_DEFAULT != 0)
#endif

/// @brief The window OpenCV's box filter of side `blockSize` reduces at pixel
/// `(x, y)`, anchored where `cv::Point(-1, -1)` puts it.
/// @note `cv::boxFilter`'s default anchor is `ksize/2` by integer division, so an
/// ODD `blockSize` is centered and an EVEN one leans up and left. Written out
/// rather than assumed, because "center" is ambiguous for even sides and the
/// reference passes 3.
inline Rect blockWindow(int x, int y, int blockSize) {
    const int off = blockSize / 2;
    return Rect(x - off, y - off, blockSize, blockSize);
}

} // namespace impl
} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
