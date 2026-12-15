// ---------------------------------------------------------------------------
// tests/test_area_half_signed.cpp -- a translation unit that MUST NOT COMPILE.
//
// resizeAreaHalf and AreaHalfMedianEdgeStream take unsigned 8- and 16-bit pixels.
// Their arms past the scalar body read a row's bytes as unsigned, so a signed 8-bit
// source once reached them and gave a different answer from the scalar body: a block
// of 50, -100, 50, -100 came out -25 from the scalar body and 103 from the AVX2 arm.
// Both are refused by a static_assert, which the SFINAE traits other suites use cannot
// see, so this is built by a ctest case registered WILL_FAIL (tests/CMakeLists.txt, as
// test_covariance_n_bound): it passes only when this file fails to compile. Remove
// the assert and this compiles, and the case goes red.
//
// BINCV_SIGNED_STREAM selects the stream instead of the whole-frame call, so each
// entry point has its own case: one file that used both would fail on the first and
// say nothing about the second.
// ---------------------------------------------------------------------------

#include <cstdint>

#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"

int main() {
    int8_t src[4 * 64] = {};
#if defined(BINCV_SIGNED_STREAM)
    int8_t scratch[5 * 32] = {};
    uint32_t bits[2] = {};
    bincv::AreaHalfMedianEdgeStream<3, int8_t> st(
        scratch, sizeof scratch, bincv::kMedianReferenceL,
        bincv::BinMatView<uint32_t>(bits, 32, 2, 1), int8_t{17});
    st.push(src, 4, 64);
    return static_cast<int>(st.rowsDone());
#else
    int8_t dst[2 * 32] = {};
    bincv::resizeAreaHalf(src, 64, 4, 64, dst, 32);
    return dst[0];
#endif
}
