// The sensor stage over rows as they arrive (ops/medianEdgeStream.hpp), against the
// two whole-frame calls it replaces and against a definition of both written here
// pixel by pixel.
//
// WHY THE ORACLE IS WRITTEN HERE AND NOT BORROWED. The stream and the whole-frame
// calls now share their row bodies, so comparing one with the other would pass even
// if the shared body were wrong. Every path is therefore held to two naive
// per-pixel definitions -- the median with zero fill, the edge test with
// BORDER_REFLECT_101 -- that share nothing with the library but the arithmetic.
//
// WHAT IS SWEPT, AND WHY THOSE NUMBERS.
//  * widths around every word and vector boundary: the vector edge row takes its
//    first word from column 1 and words near the right edge from column w - 33,
//    and those anchors change at 32, 33, 34, 64, 65; the vector median steps 32 or
//    16 pixels and leaves a tail.
//  * heights 1 to 5: the reflected row above row 0 and below the last are the same
//    row at height 2, and the row itself at height 1.
//  * every way of cutting the frame into pushes -- one row at a time, two, three,
//    five, irregular, the whole frame at once -- because a stream that is right for
//    one chunking and wrong for another is the failure this shape invites.
//  * the vector arms ON and OFF, where they exist.
//  * rows pushed from the image itself, and from a staging buffer of another stride
//    that is overwritten after every push: the stream reads a push's rows in place,
//    so one that kept a pointer past the call would read the garbage.
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <vector>

#include "bincv/ops/edge.hpp"
#include "bincv/ops/medianEdgeStream.hpp"
#include "bincv/ops/medianWide.hpp"
#include "test_util.hpp"

namespace {

using namespace bincv;
using W = uint32_t;

template <typename T>
std::vector<T> randomImage(size_t w, size_t h, uint64_t seed, unsigned span) {
    std::vector<T> img(w * h);
    uint64_t s = seed;
    for (auto& v : img) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<T>((s >> 33) % span);
    }
    return img;
}

template <size_t K, typename T>
std::vector<T> naiveMedian(const std::vector<T>& in, size_t w, size_t h,
                           const MedianPattern<K>& pat) {
    std::vector<T> out(w * h);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            std::vector<T> v;
            for (size_t k = 0; k < K; ++k) {
                const long long sy = static_cast<long long>(y) + pat.offset[k].dy;
                const long long sx = static_cast<long long>(x) + pat.offset[k].dx;
                const bool inside = sy >= 0 && sx >= 0 && sy < static_cast<long long>(h) &&
                                    sx < static_cast<long long>(w);
                v.push_back(inside ? in[static_cast<size_t>(sy) * w + static_cast<size_t>(sx)]
                                   : T{0});
            }
            std::sort(v.begin(), v.end());
            out[y * w + x] = v[K / 2];
        }
    }
    return out;
}

long long reflect101(long long i, long long n) {
    if (n <= 1) return 0;
    while (i < 0 || i > n - 1) {
        if (i < 0) i = -i;
        if (i > n - 1) i = 2 * (n - 1) - i;
    }
    return i;
}

/// The edge predicate, pixel by pixel, as its documentation states it.
template <EdgeCombine C, EdgeRelation R, EdgeSpatial S, typename T>
std::vector<uint8_t> naiveEdge(const std::vector<T>& in, size_t w, size_t h, long long t) {
    const long long n = static_cast<long long>(w), m = static_cast<long long>(h);
    const auto at = [&](long long y, long long x) {
        return static_cast<long long>(in[static_cast<size_t>(reflect101(y, m) * n +
                                                             reflect101(x, n))]);
    };
    const long long a = (S == EdgeSpatial::Backward) ? 0 : 1;
    const long long b = (S == EdgeSpatial::Forward) ? 0 : 1;
    std::vector<uint8_t> out(w * h);
    for (long long y = 0; y < m; ++y) {
        for (long long x = 0; x < n; ++x) {
            const long long dh = std::llabs(at(y, x + a) - at(y, x - b));
            const long long dv = std::llabs(at(y + a, x) - at(y - b, x));
            const bool ph = (R == EdgeRelation::Ge) ? dh >= t : dh > t;
            const bool pv = (R == EdgeRelation::Ge) ? dv >= t : dv > t;
            out[static_cast<size_t>(y * n + x)] = (C == EdgeCombine::Or) ? (ph || pv) : (ph && pv);
        }
    }
    return out;
}

/// Bits that differ from `want`, plus any padding bit that is set.
size_t bitsWrong(const std::vector<W>& bits, size_t stride, size_t w, size_t h,
                 const std::vector<uint8_t>& want) {
    size_t bad = 0;
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < stride * 32; ++x) {
            const bool got = (bits[y * stride + x / 32] >> (x % 32)) & 1u;
            const bool exp = x < w ? want[y * w + x] != 0 : false;
            if (got != exp) ++bad;
        }
    }
    return bad;
}

void setVectorArms(bool on) {
    impl::edgeSimdEnabled() = on;
    impl::medianSimdEnabled() = on;
}

/// The DSP arms' aligned-row forms, where they exist: off leaves the unaligned DSP
/// arms to serve the same rows, so both are held to the oracle.
/// The edge's partial-chunk minimum while its aligned rows are on: 0, every width, so
/// the small widths here reach them; a case sets the library's own to test its cut-off.
size_t gEdgeTailMin = 0;

void setAlignedArms(bool on) {
#if defined(BINCV_HAVE_DSP)
    impl::edgeAlignedRowEnabled() = on;
    impl::edgeAlignedTailMinWidth() = on ? gEdgeTailMin : impl::kEdgeAlignedTailMinWidth;
    impl::medianAlignedRowEnabled() = on;
#endif
    (void)on;
}

/// How many arm settings sweepOne runs: all on, the aligned DSP rows off (DSP builds
/// only), all off.
#if defined(BINCV_HAVE_DSP)
constexpr int kArmSettings = 3;
#else
constexpr int kArmSettings = 2;
#endif

/// The irregular chunking: 1, 4, 2, 7, 3, ... rows per push.
std::vector<size_t> chunks(size_t h, size_t mode) {
    std::vector<size_t> c;
    static const size_t kIrregular[] = {1, 4, 2, 7, 3, 1, 5};
    size_t done = 0, i = 0;
    while (done < h) {
        size_t n = mode == 0 ? h : mode == 99 ? kIrregular[i++ % 7] : mode;
        if (n > h - done) n = h - done;
        c.push_back(n);
        done += n;
    }
    return c;
}

/// Everything for one image and one pattern: whole frame with the vector arms on and
/// off, then the stream in every chunking, each held to the naive oracle.
template <size_t K, typename T, EdgeCombine C = EdgeCombine::Or,
          EdgeRelation R = EdgeRelation::Ge, EdgeSpatial S = EdgeSpatial::Wide>
size_t sweepOne(size_t w, size_t h, const MedianPattern<K>& pat, T threshold, uint64_t seed,
                unsigned span) {
    const std::vector<T> img = randomImage<T>(w, h, seed, span);
    const std::vector<uint8_t> want =
        naiveEdge<C, R, S, T>(naiveMedian<K, T>(img, w, h, pat), w, h, threshold);
    const size_t stride = (w + 31) / 32;
    size_t wrong = 0;

    for (int arms = kArmSettings - 1; arms >= 0; --arms) {
        setVectorArms(arms != 0);
        setAlignedArms(arms == kArmSettings - 1);
        std::vector<T> med(w * h);
        std::vector<W> bits(stride * h, ~W{0});   // padding must be CLEARED, not left
        medianWide<K, T>(img.data(), w, h, w, med.data(), w, pat);
        edgeThreshold<C, R, S, T, W>(med.data(), w, h, w, BinMatView<W>(bits.data(), w, h, stride),
                                     threshold);
        wrong += bitsWrong(bits, stride, w, h, want);

        size_t which = 0;
        for (size_t mode : {size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{0}, size_t{99}}) {
            using Stream = MedianEdgeStream<K, T, W, C, R, S>;
            std::vector<T> scratch(Stream::scratchElements(w, pat));
            std::vector<W> sb(stride * h, ~W{0});
            Stream st(scratch.data(), scratch.size(), pat, BinMatView<W>(sb.data(), w, h, stride),
                      threshold);
            st.reset();
            // Rows in place, staged at another stride, or as line pairs (pushPairs:
            // the odd row of each pair after a gap, as a rig's lines interleave two
            // cameras); the pairs get chunkings 3 and 99, odd counts included.
            const size_t layout = which++ % 3;
            const bool staged = layout == 1, pairs = layout == 2;
            const size_t sstride = w + 3;
            const size_t pairStride = 2 * w + 7, oddOffset = w + 5;
            std::vector<T> staging(pairs ? pairStride * (h / 2 + 1) : sstride * h,
                                   static_cast<T>(0x5A5A));
            size_t row = 0, lastDone = 0;
            for (size_t n : chunks(h, mode)) {
                if (pairs) {
                    for (size_t r = 0; r < n; ++r) {
                        std::copy(img.begin() + static_cast<std::ptrdiff_t>((row + r) * w),
                                  img.begin() + static_cast<std::ptrdiff_t>((row + r + 1) * w),
                                  staging.begin() + static_cast<std::ptrdiff_t>(
                                      (r / 2) * pairStride + (r % 2) * oddOffset));
                    }
                    st.pushPairs(staging.data(), n, pairStride,
                                 static_cast<std::ptrdiff_t>(oddOffset));
                    std::fill(staging.begin(), staging.end(), static_cast<T>(0x5A5A));
                } else if (staged) {
                    for (size_t r = 0; r < n; ++r) {
                        std::copy(img.begin() + static_cast<std::ptrdiff_t>((row + r) * w),
                                  img.begin() + static_cast<std::ptrdiff_t>((row + r + 1) * w),
                                  staging.begin() + static_cast<std::ptrdiff_t>(r * sstride));
                    }
                    st.push(staging.data(), n, sstride);
                    std::fill(staging.begin(), staging.end(), static_cast<T>(0x5A5A));
                } else {
                    st.push(img.data() + row * w, n, w);
                }
                row += n;
                if (st.rowsDone() < lastDone) ++wrong;   // never goes backwards
                lastDone = st.rowsDone();
            }
            if (st.rowsDone() != h) ++wrong;
            wrong += bitsWrong(sb, stride, w, h, want);
        }
    }
    setVectorArms(true);
    setAlignedArms(true);
    return wrong;
}

/// Where a line pair's two rows sit in a buffer: row 2j at `first + j * stride`, row
/// 2j + 1 `odd` further on, or before it when `odd` is negative.
struct PairLayout {
    size_t first, stride;
    std::ptrdiff_t odd;
};

/// `pushPairs` over one image laid out as `lay`, in every chunking and with every arm
/// setting, against the naive oracle.
template <size_t K>
size_t pairsWrong(size_t w, size_t h, const MedianPattern<K>& pat, const PairLayout& lay,
                  uint64_t seed) {
    const uint8_t threshold = 17;
    const std::vector<uint8_t> img = randomImage<uint8_t>(w, h, seed, 40);
    const std::vector<uint8_t> want = naiveEdge<EdgeCombine::Or, EdgeRelation::Ge,
                                                EdgeSpatial::Wide, uint8_t>(
        naiveMedian<K, uint8_t>(img, w, h, pat), w, h, threshold);
    const size_t stride = (w + 31) / 32;
    size_t wrong = 0;
    for (int arms = kArmSettings - 1; arms >= 0; --arms) {
        setVectorArms(arms != 0);
        setAlignedArms(arms == kArmSettings - 1);
        for (size_t mode : {size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{0}, size_t{99}}) {
            using Stream = MedianEdgeStream<K, uint8_t, W>;
            std::vector<uint8_t> scratch(Stream::scratchElements(w, pat));
            std::vector<W> bits(stride * h, ~W{0});
            Stream st(scratch.data(), scratch.size(), pat,
                      BinMatView<W>(bits.data(), w, h, stride), threshold);
            std::vector<uint8_t> lines(lay.first + lay.stride * (h / 2 + 1), 0x5A);
            size_t row = 0;
            for (size_t n : chunks(h, mode)) {
                for (size_t r = 0; r < n; ++r) {
                    const std::ptrdiff_t at =
                        static_cast<std::ptrdiff_t>(lay.first + (r / 2) * lay.stride) +
                        (r % 2 != 0 ? lay.odd : 0);
                    std::copy_n(img.begin() + static_cast<std::ptrdiff_t>((row + r) * w), w,
                                lines.begin() + at);
                }
                st.pushPairs(lines.data() + lay.first, n, lay.stride, lay.odd);
                std::fill(lines.begin(), lines.end(), uint8_t{0x5A});
                row += n;
            }
            if (st.rowsDone() != h) ++wrong;
            wrong += bitsWrong(bits, stride, w, h, want);
        }
    }
    setVectorArms(true);
    setAlignedArms(true);
    return wrong;
}

} // namespace

BINCV_TEST(MedianEdgeStream, ReferenceShapeEveryWidthAndHeight) {
    // 34 to 42, 89 to 97 and 124 to 131 put every residue mod 8 where the aligned DSP
    // rows serve.
    static const size_t kWidths[] = {1,   2,   3,   15,  16,  17,  31,  32,  33,  34,
                                     35,  36,  37,  38,  39,  40,  41,  42,  47,  63,
                                     64,  65,  66,  89,  90,  91,  92,  93,  94,  95,
                                     96,  97,  100, 124, 125, 126, 127, 128, 129, 130,
                                     131};
    size_t cases = 0;
    for (size_t w : kWidths) {
        for (size_t h = 1; h <= 5; ++h) {
            for (uint8_t t : {uint8_t{17}, uint8_t{0}, uint8_t{255}}) {
                const size_t bad = sweepOne<3, uint8_t>(w, h, kMedianReferenceL, t,
                                                        0x5EED0000ULL + w * 31 + h, 256);
                BINCV_CHECK(bad == 0);
                if (bad) std::printf("  %zux%zu t=%u: %zu bits wrong\n", w, h, t, bad);
                ++cases;
            }
        }
    }
    std::printf(" reference L, 8-bit: %zu sizes x thresholds, all paths agree with the oracle\n",
                cases);
}

BINCV_TEST(MedianEdgeStream, LinePairsAtEitherOffset) {
    // Each pair's odd row after its even row and before it (a negative oddOffset), with
    // both on 4-byte boundaries, where the aligned DSP median serves both, and with the
    // odd one off them, where it serves neither row beside the other.
    size_t cases = 0;
    for (size_t w : {size_t{4}, size_t{36}, size_t{92}, size_t{128}, size_t{752}}) {
        const std::ptrdiff_t aligned = static_cast<std::ptrdiff_t>(w + 8);
        const PairLayout layouts[] = {{0, 2 * w + 12, aligned},
                                      {w + 8, 2 * w + 12, -aligned},
                                      {0, 2 * w + 12, aligned + 1},
                                      {w + 8, 2 * w + 12, 1 - aligned}};
        for (const PairLayout& lay : layouts) {
            for (size_t h : {size_t{1}, size_t{2}, size_t{5}, size_t{16}}) {
                const size_t bad = pairsWrong<3>(w, h, kMedianReferenceL, lay, 51 + w + h) +
                                   pairsWrong<5>(w, h, kMedianReferencePlus, lay, 53 + w + h);
                BINCV_CHECK(bad == 0);
                if (bad) {
                    std::printf("  %zux%zu, odd rows at %td: %zu bits wrong\n", w, h, lay.odd,
                                bad);
                }
                ++cases;
            }
        }
    }
    std::printf(" %zu shapes and layouts\n", cases);
}

BINCV_TEST(MedianEdgeStream, EdgeTailAtTheLibrarysMinimum) {
    // The edge's aligned rows at the library's own partial-chunk minimum
    // (impl::kEdgeAlignedTailMinWidth): every residue mod 8 on both sides of it, so the
    // widths it declines and the widths it takes are both held to the oracle.
#if defined(BINCV_HAVE_DSP)
    gEdgeTailMin = impl::kEdgeAlignedTailMinWidth;
    const size_t lo = impl::kEdgeAlignedTailMinWidth - 8;
#else
    const size_t lo = 90;
#endif
    size_t cases = 0;
    for (size_t w = lo; w < lo + 16; ++w) {
        for (size_t h : {size_t{1}, size_t{3}, size_t{5}}) {
            const size_t bad = sweepOne<3, uint8_t>(w, h, kMedianReferenceL, uint8_t{17},
                                                    0x7A11ULL + w * 31 + h, 256);
            BINCV_CHECK(bad == 0);
            if (bad) std::printf("  %zux%zu: %zu bits wrong\n", w, h, bad);
            ++cases;
        }
    }
    gEdgeTailMin = 0;
    std::printf(" %zu shapes from %zu wide\n", cases, lo);
}

BINCV_TEST(MedianEdgeStream, ReferenceFrameSize) {
    // The frame the pipeline runs on, and a low-contrast image whose gradients sit
    // around the threshold so both answers occur everywhere.
    BINCV_CHECK((sweepOne<3, uint8_t>(752, 480, kMedianReferenceL, uint8_t{17}, 0xA11CEULL,
                                      40)) == 0);
    BINCV_CHECK((sweepOne<3, uint8_t>(376, 240, kMedianReferenceL, uint8_t{17}, 0xB0BULL, 40)) ==
                0);
    // The half and quarter frames: 188 is not a multiple of 8, 94 not of 4.
    BINCV_CHECK((sweepOne<3, uint8_t>(188, 120, kMedianReferenceL, uint8_t{17}, 0xC0DEULL, 40)) ==
                0);
    BINCV_CHECK((sweepOne<3, uint8_t>(94, 60, kMedianReferenceL, uint8_t{17}, 0xD0D0ULL, 40)) ==
                0);
}

BINCV_TEST(MedianEdgeStream, EveryThresholdOnAlignedRows) {
    // Every threshold, both relations (Gt moves tp one up, to 256 at t = 255, where no
    // vector row serves) and both combinations, on full-range pixels so that 0 and 255
    // meet every threshold: at 40 and 48 wide, a multiple of 8 and at least the 34 the
    // vector rows need, so the DSP build's whole-step aligned rows serve them, and at
    // the frame's 752.
    size_t cases = 0;
    for (size_t w : {size_t{40}, size_t{48}, size_t{752}}) {
        const size_t h = w == 752 ? 3 : 4;
        for (unsigned t = 0; t < 256; t += (w == 752 ? 15 : 1)) {
            const uint8_t tt = static_cast<uint8_t>(t);
            BINCV_CHECK((sweepOne<3, uint8_t>(w, h, kMedianReferenceL, tt, 41 + w + t, 256)) == 0);
            BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::Or, EdgeRelation::Gt,
                                  EdgeSpatial::Wide>(w, h, kMedianReferenceL, tt, 43 + w + t,
                                                     256)) == 0);
            BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::And, EdgeRelation::Ge,
                                  EdgeSpatial::Wide>(w, h, kMedianReferenceL, tt, 47 + w + t,
                                                     256)) == 0);
            cases += 3;
        }
    }
    std::printf(" %zu thresholds x predicates x widths, all paths agree with the oracle\n", cases);
}

BINCV_TEST(MedianEdgeStream, PatternsThatReachBelow) {
    // The plus reaches the row below, so median rows complete one push later; the
    // diagonal reaches both ways; the last reaches two rows down.
    constexpr MedianPattern<3> diagonal{{{-1, -1}, {0, 0}, {1, 1}}};
    constexpr MedianPattern<3> deep{{{0, 0}, {2, 0}, {0, -2}}};
    for (size_t w : {size_t{1}, size_t{33}, size_t{34}, size_t{70}}) {
        for (size_t h : {size_t{1}, size_t{2}, size_t{3}, size_t{6}}) {
            BINCV_CHECK((sweepOne<5, uint8_t>(w, h, kMedianReferencePlus, uint8_t{17}, 7 + w + h,
                                              256)) == 0);
            BINCV_CHECK((sweepOne<3, uint8_t>(w, h, diagonal, uint8_t{17}, 11 + w + h, 256)) == 0);
            BINCV_CHECK((sweepOne<3, uint8_t>(w, h, deep, uint8_t{17}, 13 + w + h, 256)) == 0);
        }
    }
}

BINCV_TEST(MedianEdgeStream, OtherShapesTheAlignedMedianTakes) {
    // The aligned DSP median serves any three-sample pattern with two samples in column 0
    // and one in column +1 sharing a row with one of them, not only the reference L:
    // here the L turned down, listed in another order, and with the column-+1 sample on
    // the row above. Widths that are multiples of 4, where it runs.
    constexpr MedianPattern<3> down{{{1, 0}, {0, 0}, {0, 1}}};
    constexpr MedianPattern<3> reordered{{{0, 1}, {-2, 0}, {0, 0}}};
    constexpr MedianPattern<3> upper{{{-1, 0}, {-1, 1}, {0, 0}}};
    for (const MedianPattern<3>* p : {&down, &reordered, &upper}) {
#if defined(BINCV_HAVE_DSP)
        size_t a = 0, b = 0, r = 0;
        BINCV_CHECK(impl::medianAlignedShape(*p, a, b, r));
#endif
        for (size_t w : {size_t{4}, size_t{36}, size_t{92}}) {
            for (size_t h : {size_t{1}, size_t{2}, size_t{3}, size_t{6}}) {
                BINCV_CHECK((sweepOne<3, uint8_t>(w, h, *p, uint8_t{17}, 41 + w + h, 256)) == 0);
            }
        }
    }
}

BINCV_TEST(MedianEdgeStream, EveryPredicateVariant) {
    // The scalar row body carries every combination; the vector row only the shipped one.
    for (size_t w : {size_t{5}, size_t{34}, size_t{67}}) {
        const size_t h = 4;
        BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::And, EdgeRelation::Ge, EdgeSpatial::Wide>(
                        w, h, kMedianReferenceL, uint8_t{9}, 21 + w, 64)) == 0);
        BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::Or, EdgeRelation::Gt, EdgeSpatial::Wide>(
                        w, h, kMedianReferenceL, uint8_t{9}, 22 + w, 64)) == 0);
        BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::Or, EdgeRelation::Ge,
                              EdgeSpatial::Forward>(w, h, kMedianReferenceL, uint8_t{9}, 23 + w,
                                                    64)) == 0);
        BINCV_CHECK((sweepOne<3, uint8_t, EdgeCombine::And, EdgeRelation::Gt,
                              EdgeSpatial::Backward>(w, h, kMedianReferenceL, uint8_t{9}, 24 + w,
                                                     64)) == 0);
    }
}

BINCV_TEST(MedianEdgeStream, SixteenBitSource) {
    // Wider than eight bits, which is in scope precisely so a small gradient survives
    // to the threshold; the vector arms do not apply and the scalar body must.
    for (size_t w : {size_t{3}, size_t{34}, size_t{100}}) {
        for (size_t h : {size_t{1}, size_t{4}}) {
            BINCV_CHECK((sweepOne<3, uint16_t>(w, h, kMedianReferenceL, uint16_t{300}, 31 + w + h,
                                               4096)) == 0);
            BINCV_CHECK((sweepOne<5, uint16_t>(w, h, kMedianReferencePlus, uint16_t{40000},
                                               37 + w + h, 65536)) == 0);
        }
    }
}

BINCV_TEST(MedianEdgeStream, ScratchIsTheNeighbourhood) {
    // What the header promises the stream holds: the input rows a later push's medians
    // reach back to, and the three median rows the edge test reads -- 4 x 752 at the
    // reference's shape. A row is rounded up to whole 4-byte words.
    BINCV_CHECK((MedianEdgeStream<3, uint8_t>::scratchElements(752, kMedianReferenceL)) == 3008);
    BINCV_CHECK((MedianEdgeStream<5, uint8_t>::scratchElements(752, kMedianReferencePlus)) ==
                5 * 752);
    BINCV_CHECK((MedianEdgeStream<3, uint8_t>::scratchElements(33, kMedianReferenceL)) == 4 * 36);
    BINCV_CHECK((MedianEdgeStream<3, uint16_t>::scratchElements(33, kMedianReferenceL)) ==
                4 * 34);
}

#if defined(BINCV_HAVE_DSP)
BINCV_TEST(MedianEdgeStream, DifferenceFormMedianIsExhaustivelyTheMedian) {
    // med3WordDiff, the M7's assembly median step for step (medianPairsAsm) and the C
    // that finishes its rows, against the median of three by sorting, for every triple
    // of byte values: each word carries four of them, one a lane. The host cannot run
    // the assembly itself; the board's BAND command holds it to the portable arms.
    size_t bad = 0;
    for (uint32_t a = 0; a < 256; ++a) {
        for (uint32_t b = 0; b < 256; ++b) {
            for (uint32_t c = 0; c < 256; c += 4) {
                const uint32_t va = a * 0x01010101u, vb = b * 0x01010101u;
                const uint32_t vc = c | (c + 1) << 8 | (c + 2) << 16 | (c + 3) << 24;
                const uint32_t m = impl::med3WordDiff(va, vb, vc);
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t x = c + k;
                    const uint32_t want = std::max(std::min(a, b), std::min(std::max(a, b), x));
                    bad += ((m >> (8 * k)) & 0xFFu) != want;
                }
            }
        }
    }
    BINCV_CHECK(bad == 0);
}
#endif

BINCV_TEST_MAIN("test_median_edge_stream")
