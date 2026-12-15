/// @file bincv_m7_areahalf.cpp
/// @brief The sensor stage at half size on the M7: `resizeAreaHalf`'s arms, the fused
/// `AreaHalfMedianEdgeStream` against the two ways a caller would otherwise get there,
/// and the stage at 188 and 94 wide, where the edge's aligned rows end in a partial
/// chunk and the median's aligned rows decline a width that is not a multiple of 4.
///
///   AREAHALF   every comparison first, 0 must differ:
///              - the box's SWAR arm and its DSP arm in both forms against its scalar
///                body, whole frame;
///              - the fused stream and the staged one, with every box arm and the
///                sensor arms with and without their aligned rows, against the
///                portable chain (scalar box, portable median and edge), whole frame;
///              - the stream at 376, 188 and 94 wide with the library's defaults, the
///                edge's partial-chunk rows at every width, the edge's aligned rows
///                off, and all aligned rows off, against the portable arms;
///              then cycles a frame, median of 5 interleaved repeats.
///   TAILSWEEP  the stream at every even width from 90 to 186 that is not a multiple
///              of 8, 120 rows cropped from the quarter frame, with the edge's aligned
///              rows taking the partial last chunk at every width, with them off (the
///              unaligned arm), and with the library's defaults (the partial chunk from
///              impl::kEdgeAlignedTailMinWidth); each against the portable arms first,
///              then cycles, median of 5.
///
/// Raw rows arrive sixteen at a time from a 752x480 frame in the AXI SRAM, each chunk
/// copied to a receive buffer and read once, untimed, as bincv_m7_sensor's chunked
/// stream does: the shape of a camera whose lines land in blocks and are checked as
/// they land. The frame is a smooth ramp, blocks and low-contrast noise, so the box,
/// the median and the edge test all land on both sides of the threshold.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "board.h"
#include "m7_harness.hpp"

#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/medianEdgeStream.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"

namespace {

constexpr size_t kW = 752, kH = 480;
constexpr size_t kW2 = kW / 2, kH2 = kH / 2;
constexpr size_t kW4 = kW2 / 2, kH4 = kH2 / 2;  // 188 x 120
constexpr size_t kW8 = kW4 / 2, kH8 = kH4 / 2;  // 94 x 60
constexpr size_t kW184 = 184;                   // a multiple of 8, for scale
constexpr size_t kChunk = 16;
constexpr size_t kRepeats = 5;

constexpr size_t words(size_t w) { return (w + 31) / 32; }

using Fused = bincv::AreaHalfMedianEdgeStream<3, uint8_t>;
using Stream = bincv::MedianEdgeStream<3, uint8_t>;

__attribute__((section(".frames"), aligned(32))) uint8_t g_frame[kW * kH];
__attribute__((section(".frames"), aligned(32))) uint8_t g_chunk[kChunk * kW];
__attribute__((section(".frames"), aligned(32))) uint8_t g_staged[(kChunk / 2) * kW2];
__attribute__((section(".frames"), aligned(32))) uint8_t g_fusedScratch[5 * kW2];
__attribute__((section(".frames"), aligned(32))) uint8_t g_scratch[4 * kW];
__attribute__((section(".frames"), aligned(32))) uint32_t g_bitsFull[kH * words(kW)];
__attribute__((section(".frames"), aligned(32))) uint32_t g_bitsA[kH2 * words(kW2)];
__attribute__((section(".frames"), aligned(32))) uint32_t g_bitsB[kH2 * words(kW2)];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_half[kW2 * kH2];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_halfB[kW2 * kH2];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_q188[kW4 * kH4];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_q184[kW184 * kH4];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_q94[kW8 * kH8];

static_assert(sizeof g_fusedScratch >= Fused::scratchElements(kW2, bincv::kMedianReferenceL),
              "the fused stream's scratch");
static_assert(sizeof g_scratch >= Stream::scratchElements(kW, bincv::kMedianReferenceL),
              "the stream's scratch");

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void fill() {
    uint32_t s = 0x12345679u;
    for (size_t y = 0; y < kH; ++y) {
        for (size_t x = 0; x < kW; ++x) {
            const uint32_t ramp = static_cast<uint32_t>((x + 2 * y) / 8);
            const uint32_t block = (((x / 24) ^ (y / 20)) & 1u) ? 40u : 0u;
            const uint32_t noise = xorshift(s) >> 27;
            g_frame[y * kW + x] = static_cast<uint8_t>((ramp + block + noise + 60u) & 0xFFu);
        }
    }
}

// ---------------------------------------------------------------------------- arms

enum BoxArm { kBoxScalar, kBoxSwar, kBoxChain, kBoxTree };

void setBox(BoxArm a) {
    bincv::impl::areaHalfDspEnabled() = a >= kBoxChain;
    bincv::impl::areaHalfDspForm() = a == kBoxTree ? bincv::impl::AreaHalfDspForm::Tree
                                                   : bincv::impl::AreaHalfDspForm::Chain;
    bincv::impl::areaHalfSwarEnabled() = a == kBoxSwar;
}

/// The median and edge arms: 2 every arm on, 1 the aligned DSP rows off (the unaligned
/// DSP arms serve), 0 the portable arms. `edgeOnly` at level 1 keeps the median's
/// aligned rows on, so only the edge's are off. `tailEverywhere` at level 2 takes the
/// edge's partial-chunk rows at every width instead of from the library's minimum.
void setSensor(int level, bool edgeOnly = false, bool tailEverywhere = false) {
    bincv::impl::edgeSimdEnabled() = level > 0;
    bincv::impl::edgeAlignedRowEnabled() = level > 1;
    bincv::impl::edgeAlignedTailMinWidth() =
        tailEverywhere ? 0 : bincv::impl::kEdgeAlignedTailMinWidth;
    bincv::impl::medianSimdEnabled() = level > 0;
    bincv::impl::medianAlignedRowEnabled() = level > 1 || (edgeOnly && level > 0);
}

/// The library's defaults: the tree-form DSP box, every sensor arm on.
void defaults() {
    setBox(kBoxTree);
    setSensor(2);
}

// ---------------------------------------------------------------------------- timed shapes

/// The box over the whole frame, row pair by row pair.
uint32_t timeBox(uint8_t* dst) {
    const uint32_t t0 = boardCycles();
    bincv::resizeAreaHalf(g_frame, kW, kH, kW, dst, kW2);
    return boardCycles() - t0;
}

/// Chunk `y` of the frame into the receive buffer, read once.
void arrive(size_t y) {
    std::memcpy(g_chunk, g_frame + y * kW, kChunk * kW);
    uint32_t sum = 0;
    for (size_t i = 0; i < kChunk * kW; i += 4) sum += g_chunk[i];
    __asm__ volatile("" ::"r"(sum));
}

/// The fused stream: sixteen raw rows a push.
uint32_t timeFused(uint32_t* bits) {
    Fused st(g_fusedScratch, sizeof g_fusedScratch, bincv::kMedianReferenceL,
             bincv::BinMatView<uint32_t>(bits, kW2, kH2, words(kW2)), uint8_t{17});
    st.reset();
    uint32_t total = 0;
    for (size_t y = 0; y < kH; y += kChunk) {
        arrive(y);
        const uint32_t t0 = boardCycles();
        st.push(g_chunk, kChunk, kW);
        total += boardCycles() - t0;
    }
    return total;
}

/// The caller's own fusion: sixteen raw rows boxed into eight staged rows, then pushed
/// to the half-width `MedianEdgeStream`.
uint32_t timeStaged(uint32_t* bits) {
    Stream st(g_scratch, sizeof g_scratch, bincv::kMedianReferenceL,
              bincv::BinMatView<uint32_t>(bits, kW2, kH2, words(kW2)), uint8_t{17});
    st.reset();
    uint32_t total = 0;
    for (size_t y = 0; y < kH; y += kChunk) {
        arrive(y);
        const uint32_t t0 = boardCycles();
        for (size_t r = 0; r < kChunk / 2; ++r)
            bincv::impl::areaHalfRow(g_chunk + 2 * r * kW, g_chunk + (2 * r + 1) * kW, kW2,
                                     g_staged + r * kW2);
        st.push(g_staged, kChunk / 2, kW2);
        total += boardCycles() - t0;
    }
    return total;
}

/// `MedianEdgeStream` over a w x h frame at `src`, sixteen rows a push.
uint32_t timeStream(const uint8_t* src, size_t w, size_t h, uint32_t* bits) {
    Stream st(g_scratch, sizeof g_scratch, bincv::kMedianReferenceL,
              bincv::BinMatView<uint32_t>(bits, w, h, words(w)), uint8_t{17});
    st.reset();
    uint32_t total = 0;
    for (size_t y = 0; y < h; y += kChunk) {
        const size_t n = h - y < kChunk ? h - y : kChunk;
        std::memcpy(g_chunk, src + y * w, n * w);
        uint32_t sum = 0;
        for (size_t i = 0; i < n * w; i += 4) sum += g_chunk[i];
        __asm__ volatile("" ::"r"(sum));
        const uint32_t t0 = boardCycles();
        st.push(g_chunk, n, w);
        total += boardCycles() - t0;
    }
    return total;
}

size_t bytesDiffer(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
    return bad;
}

size_t wordsDiffer(const uint32_t* a, const uint32_t* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
    return bad;
}

/// The stream at a small width with every arm setting, against the portable arms.
size_t smallWidthDisagrees(const uint8_t* src, size_t w, size_t h) {
    setSensor(0);
    timeStream(src, w, h, g_bitsA);
    size_t bad = 0;
    const auto against = [&] {
        timeStream(src, w, h, g_bitsB);
        bad += wordsDiffer(g_bitsA, g_bitsB, h * words(w));
    };
    setSensor(2);
    against();
    setSensor(2, false, true);
    against();
    setSensor(1, true);
    against();
    setSensor(1);
    against();
    defaults();
    return bad;
}

void putPart(const char* name, uint32_t cyc) {
    boardPuts("  ");
    boardPuts(name);
    boardPuts("  ");
    boardPutU32(cyc);
    boardPuts(" cyc\n");
}

void putRatio(const char* what, uint32_t slow, uint32_t fast) {
    boardPuts("    ");
    boardPuts(what);
    boardPuts(" ");
    m7::putRatio(slow, fast);
    boardPuts("x\n");
}

void cmdAreaHalf(const char*) {
    fill();
    // The half, quarter and eighth frames, by the scalar body.
    setBox(kBoxScalar);
    bincv::resizeAreaHalf(g_frame, kW, kH, kW, g_half, kW2);
    bincv::resizeAreaHalf(g_half, kW2, kH2, kW2, g_q188, kW4);
    bincv::resizeAreaHalf(g_q188, kW4, kH4, kW4, g_q94, kW8);
    for (size_t y = 0; y < kH4; ++y) std::memcpy(g_q184 + y * kW184, g_q188 + y * kW4, kW184);

    size_t badBox = 0;
    for (BoxArm a : {kBoxSwar, kBoxChain, kBoxTree}) {
        setBox(a);
        timeBox(g_halfB);
        badBox += bytesDiffer(g_half, g_halfB, sizeof g_half);
    }
    boardPuts("-- the box's SWAR and DSP arms against its scalar body, whole frame --\n  ");
    boardPutU32(static_cast<uint32_t>(badBox));
    boardPuts(badBox == 0 ? " values differ\n" : " values DIFFER\n");

    // The portable chain: scalar box, then the portable sensor arms over the half frame.
    setSensor(0);
    timeStream(g_half, kW2, kH2, g_bitsA);
    size_t badFused = 0;
    for (BoxArm a : {kBoxScalar, kBoxSwar, kBoxChain, kBoxTree}) {
        for (int level = 1; level <= 2; ++level) {
            setBox(a);
            setSensor(level);
            timeFused(g_bitsB);
            badFused += wordsDiffer(g_bitsA, g_bitsB, kH2 * words(kW2));
            timeStaged(g_bitsB);
            badFused += wordsDiffer(g_bitsA, g_bitsB, kH2 * words(kW2));
        }
    }
    defaults();
    boardPuts("-- the fused stream and the staged one, every arm, against the portable chain "
              "--\n  ");
    boardPutU32(static_cast<uint32_t>(badFused));
    boardPuts(badFused == 0 ? " words differ\n" : " words DIFFER\n");

    const size_t badSmall = smallWidthDisagrees(g_q188, kW4, kH4) +
                            smallWidthDisagrees(g_q94, kW8, kH8) +
                            smallWidthDisagrees(g_half, kW2, kH2);
    boardPuts("-- the stream at 376, 188 and 94 wide, defaults, edge tail at every width, "
              "edge's aligned rows off, all off, against the portable arms --\n  ");
    boardPutU32(static_cast<uint32_t>(badSmall));
    boardPuts(badSmall == 0 ? " words differ\n" : " words DIFFER\n");
    if (badBox != 0 || badFused != 0 || badSmall != 0) {
        boardPuts("ERR the arms do not compute what the portable ones do\n");
        return;
    }

    enum { kBoxS, kBoxW, kBoxC, kBoxT, kFusedTree, kFusedChain, kFusedW, kFusedS,
           kFusedUnal, kStagedTree, kStagedChain, kHalfOnly, kFull, k188On, k188EdgeOff,
           k188Off, k184On, k94On, k94Tail, k94Off, kParts };
    uint32_t c[kParts][kRepeats];
    for (size_t r = 0; r < kRepeats; ++r) {
        defaults();
        setBox(kBoxScalar);
        c[kBoxS][r] = timeBox(g_halfB);
        c[kFusedS][r] = timeFused(g_bitsB);
        setBox(kBoxSwar);
        c[kBoxW][r] = timeBox(g_halfB);
        c[kFusedW][r] = timeFused(g_bitsB);
        setBox(kBoxChain);
        c[kBoxC][r] = timeBox(g_halfB);
        c[kFusedChain][r] = timeFused(g_bitsB);
        c[kStagedChain][r] = timeStaged(g_bitsB);
        defaults();
        c[kBoxT][r] = timeBox(g_halfB);
        c[kFusedTree][r] = timeFused(g_bitsB);
        c[kStagedTree][r] = timeStaged(g_bitsB);
        c[kHalfOnly][r] = timeStream(g_half, kW2, kH2, g_bitsB);
        c[kFull][r] = timeStream(g_frame, kW, kH, g_bitsFull);
        c[k188On][r] = timeStream(g_q188, kW4, kH4, g_bitsB);
        c[k184On][r] = timeStream(g_q184, kW184, kH4, g_bitsB);
        c[k94On][r] = timeStream(g_q94, kW8, kH8, g_bitsB);
        setSensor(2, false, true);
        c[k94Tail][r] = timeStream(g_q94, kW8, kH8, g_bitsB);
        setSensor(1, true);
        c[k188EdgeOff][r] = timeStream(g_q188, kW4, kH4, g_bitsB);
        setSensor(1);
        c[k188Off][r] = timeStream(g_q188, kW4, kH4, g_bitsB);
        c[k94Off][r] = timeStream(g_q94, kW8, kH8, g_bitsB);
        c[kFusedUnal][r] = timeFused(g_bitsB);
    }
    defaults();
    uint32_t v[kParts];
    for (size_t p = 0; p < kParts; ++p) v[p] = m7::medianOf(c[p], kRepeats);

    boardPuts("-- cycles a frame, median of 5 --\n");
    putPart("box 752x480 -> 376x240, scalar body", v[kBoxS]);
    putPart("box 752x480 -> 376x240, 32-bit SWAR arm", v[kBoxW]);
    putPart("box 752x480 -> 376x240, DSP arm, chained", v[kBoxC]);
    putPart("box 752x480 -> 376x240, DSP arm, tree (the default)", v[kBoxT]);
    putRatio("SWAR buys over scalar", v[kBoxS], v[kBoxW]);
    putRatio("DSP chained buys over SWAR", v[kBoxW], v[kBoxC]);
    putRatio("DSP tree buys over SWAR", v[kBoxW], v[kBoxT]);
    putPart("fused stream 752x480 in, 376x240 out, DSP box tree (the default)", v[kFusedTree]);
    putPart("fused stream, DSP box chained", v[kFusedChain]);
    putPart("fused stream, SWAR box", v[kFusedW]);
    putPart("fused stream, scalar box", v[kFusedS]);
    putPart("fused stream, DSP box tree, aligned median/edge rows off", v[kFusedUnal]);
    putPart("staged: 8 rows boxed (DSP tree), pushed to MedianEdgeStream", v[kStagedTree]);
    putRatio("staged / fused, DSP box tree", v[kStagedTree], v[kFusedTree]);
    putPart("staged, DSP box chained", v[kStagedChain]);
    putRatio("staged chained / fused tree", v[kStagedChain], v[kFusedTree]);
    putPart("MedianEdgeStream 376x240 over a boxed frame (no box)", v[kHalfOnly]);
    putPart("MedianEdgeStream 752x480 (the stage replaced)", v[kFull]);
    putRatio("full size / fused", v[kFull], v[kFusedTree]);
    putPart("stream 188x120, defaults (edge partial chunk on)", v[k188On]);
    putPart("stream 188x120, edge's aligned rows off, median's on", v[k188EdgeOff]);
    putPart("stream 188x120, aligned rows off", v[k188Off]);
    putRatio("edge tail buys at 188", v[k188EdgeOff], v[k188On]);
    putPart("stream 184x120, defaults (a multiple of 8)", v[k184On]);
    putPart("stream 94x60, defaults (edge partial chunk off below its minimum width)",
            v[k94On]);
    putPart("stream 94x60, edge partial chunk at every width", v[k94Tail]);
    putPart("stream 94x60, aligned rows off", v[k94Off]);
    putRatio("defaults against aligned rows off at 94 (~1.00x: the width gate excludes it)",
             v[k94Off], v[k94On]);
    putRatio("edge tail buys at 94", v[k94Off], v[k94Tail]);
    boardPuts("OK\n");
}

/// Where the edge's partial last chunk starts to pay: the stream at widths between the
/// eighth frame's 94 and the quarter frame's 188, the edge's aligned rows on and off.
void cmdTailSweep(const char*) {
    fill();
    setBox(kBoxScalar);
    bincv::resizeAreaHalf(g_frame, kW, kH, kW, g_half, kW2);
    bincv::resizeAreaHalf(g_half, kW2, kH2, kW2, g_q188, kW4);
    defaults();
    boardPuts("-- width, edge partial chunk at every width, edge aligned rows off, "
              "defaults (cycles, median of 5); off/on, off/defaults x1000 --\n");
    size_t badAll = 0;
    for (size_t w = 90; w <= 186; w += 2) {
        if (w % 8 == 0) continue;
        uint8_t* crop = g_halfB;   // free here: w x 120 fits a half frame
        for (size_t y = 0; y < kH4; ++y) std::memcpy(crop + y * w, g_q188 + y * kW4, w);
        const size_t bad = smallWidthDisagrees(crop, w, kH4);
        badAll += bad;
        uint32_t on[kRepeats], off[kRepeats], dflt[kRepeats];
        for (size_t r = 0; r < kRepeats; ++r) {
            setSensor(2, false, true);
            on[r] = timeStream(crop, w, kH4, g_bitsB);
            setSensor(1, true);
            off[r] = timeStream(crop, w, kH4, g_bitsB);
            setSensor(2);
            dflt[r] = timeStream(crop, w, kH4, g_bitsB);
        }
        defaults();
        const uint32_t a = m7::medianOf(on, kRepeats), b = m7::medianOf(off, kRepeats);
        const uint32_t d = m7::medianOf(dflt, kRepeats);
        const auto ratio = [](uint32_t num, uint32_t den) {
            return static_cast<uint32_t>((static_cast<uint64_t>(num) * 1000u + den / 2) / den);
        };
        boardPuts("  ");
        boardPutU32(static_cast<uint32_t>(w));
        boardPutc(' ');
        boardPutU32(a);
        boardPutc(' ');
        boardPutU32(b);
        boardPutc(' ');
        boardPutU32(d);
        boardPutc(' ');
        boardPutU32(ratio(b, a));
        boardPutc(' ');
        boardPutU32(ratio(b, d));
        boardPuts(bad == 0 ? "\n" : " DIFFER\n");
    }
    if (badAll != 0) {
        boardPuts("ERR the arms do not compute what the portable ones do\n");
        return;
    }
    boardPuts("OK\n");
}

const m7::Command kCommands[] = {{"AREAHALF", &cmdAreaHalf}, {"TAILSWEEP", &cmdTailSweep}};

}  // namespace

int main() { m7::serve("areahalf", kCommands, sizeof(kCommands) / sizeof(kCommands[0])); }
