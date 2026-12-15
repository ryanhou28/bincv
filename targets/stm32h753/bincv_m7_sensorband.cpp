/// @file bincv_m7_sensorband.cpp
/// @brief The sensor stage in the shape a camera's band interrupt hands it over: two
/// 752x480 cameras, line by line, 16-row bands in a two-slot ring in AXI SRAM, each
/// band cold when it is pushed, as a DMA leaves it.
///
///   BAND     every form's bits over a whole frame of both cameras against the portable
///            arms' first (0 words must differ); then, median of 5 frames, cycles a
///            camera a frame for:
///            - the stream, each form and placement, cold, warm and polluted;
///            - the profile: the medians alone, the edge rows alone, and the band read
///              word by word with no compute (the read floor), cold and warm.
///   BIN3     (image bincv_m7_sensorbin3) a stereo rig whose right camera bins 2x2 on its sensor: lines of the left
///            camera's 752-byte row and half of the right camera's binned 376-byte row,
///            through three stages a band -- the left camera at full size, the left
///            camera binned by the sensor's rule and binarized at half size
///            (`SensorBinMedianEdgeStream`), and the right camera at half size -- each
///            form's bits against the portable arms', then cycles a frame by stage and the
///            dearest band, and the binning row alone, each arm, against the box's.
///
/// A line is the left camera's row, then the right camera's, so each camera's rows are
/// pushed 16 at a time at a stride of two rows, as a caller binarizing both cameras of a
/// stereo pair does. A band is written, then cleaned and invalidated from the D-cache
/// before it is pushed: its lines are in the SRAM and none is in the cache, which is how
/// a DMA leaves them. "Polluted" reads 32 KB of unrelated memory between bands, as the
/// caller's main loop does to the 16 KB D-cache between band interrupts. The rows are a
/// fixed pseudo-random image of low contrast, so the edge test lands on both sides of
/// its threshold everywhere; the right camera's rows are other rows of it.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "board.h"
#include "m7_harness.hpp"

#include "bincv/ops/edge.hpp"
#include "bincv/ops/medianEdgeStream.hpp"
#include "bincv/ops/medianWide.hpp"
#if defined(BINCV_M7_BIN3)
#include "bincv/ops/areaHalfMedianEdgeStream.hpp"
#include "bincv/ops/resizeAreaHalf.hpp"
#include "bincv/ops/sensorBinHalf.hpp"
#endif

namespace {

constexpr size_t kW = 752, kH = 480;
constexpr size_t kBand = 16, kBands = kH / kBand;
constexpr size_t kLine = 2 * kW;  // a line: the left camera's row, then the right's
constexpr size_t kSlot = kBand * kLine;
constexpr size_t kSrcRows = 96;  // the image the bands are cut from, cycled
constexpr size_t kStride = (kW + 31) / 32;
constexpr size_t kFrameWords = kH * kStride;
constexpr size_t kRepeats = 5;
constexpr size_t kPollute = 32 * 1024;

using Stream = bincv::MedianEdgeStream<3, uint8_t>;
constexpr size_t kScratch = Stream::scratchElements(kW, bincv::kMedianReferenceL);
static_assert(kScratch == 4 * kW, "the stream's scratch at 752 wide");

__attribute__((section(".frames"), aligned(32))) uint8_t g_src[kSrcRows * kW];
__attribute__((section(".frames"), aligned(32))) uint8_t g_ring[2 * kSlot];
__attribute__((section(".frames"), aligned(32))) uint32_t g_bits[2][kFrameWords];
__attribute__((section(".frames"), aligned(32))) uint32_t g_ref[2][kFrameWords];
__attribute__((section(".frames"), aligned(32))) uint8_t g_pollute[kPollute];
__attribute__((section(".frames"), aligned(32))) uint8_t g_scrAxi[2][kScratch];
__attribute__((section(".dtcm"), aligned(32))) uint8_t g_scrDtcm[2][kScratch];
__attribute__((section(".sram2"), aligned(32))) uint8_t g_scrD2[2][kScratch];
// The profile's median rows: a band's 16 and the two before it, per camera.
__attribute__((section(".frames"), aligned(32))) uint8_t g_med[2][(kBand + 2) * kW];
__attribute__((section(".frames"), aligned(32))) uint8_t g_held[2][kW];

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void fillSource() {
    uint32_t s = 0x2545F491u;
    for (size_t i = 0; i < sizeof g_src; ++i) {
        g_src[i] = static_cast<uint8_t>(100u + (xorshift(s) >> 27));  // 100..131
    }
    for (size_t i = 0; i < sizeof g_pollute; ++i) g_pollute[i] = static_cast<uint8_t>(i);
}

// ------------------------------------------------------------------- cache maintenance

volatile uint32_t& reg(uint32_t a) { return *reinterpret_cast<volatile uint32_t*>(a); }

/// Cleans and invalidates every D-cache line over `[p, p + n)` (DCCIMVAC): the bytes are
/// in the SRAM and no line of them is in the cache.
void cleanInvalidate(const void* p, size_t n) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{31};
    const uintptr_t e = reinterpret_cast<uintptr_t>(p) + n;
    __asm__ volatile("dsb" ::: "memory");
    for (; a < e; a += 32) reg(0xE000EF70u) = static_cast<uint32_t>(a);
    __asm__ volatile("dsb\n\tisb" ::: "memory");
}

uint32_t pollute() {
    uint32_t sum = 0;
    for (size_t i = 0; i < kPollute; i += 32) sum += g_pollute[i];
    return sum;
}

// ----------------------------------------------------------------------------- bands

/// Band `k` of the frame into slot `k & 1`: line r is source row 16k + r for the left
/// camera and another source row for the right.
uint8_t* writeBand(size_t k) {
    uint8_t* slot = g_ring + (k & 1u) * kSlot;
    for (size_t r = 0; r < kBand; ++r) {
        const size_t y = k * kBand + r;
        std::memcpy(slot + r * kLine, g_src + (y % kSrcRows) * kW, kW);
        std::memcpy(slot + r * kLine + kW, g_src + ((y * 7 + 37) % kSrcRows) * kW, kW);
    }
    return slot;
}

/// Hot: cold, then each camera's rows read once just before they are pushed, untimed,
/// so they are in the cache (12 KB of a 16 KB cache); the read floor's complement.
uint32_t readRows(const uint8_t* rows, bool pld);

enum class Cache { Cold, Warm, Polluted, Hot };

/// Leaves slot `k & 1` as the camera's DMA would, and the cache as `c` says.
uint8_t* arrive(size_t k, Cache c) {
    uint8_t* slot = writeBand(k);
    if (c != Cache::Warm) cleanInvalidate(slot, kSlot);
    if (c == Cache::Polluted) {
        const uint32_t s = pollute();
        __asm__ volatile("" ::"r"(s));
    }
    return slot;
}

// ------------------------------------------------------------------------------ forms

struct Form {
    const char* name;
    bool simd;     // the DSP arms at all
    bool medAsm;   // the median's assembly loop
    bool bit7;     // the edge row with its threshold in bit 7, in C
    bool edgeAsm;  // the same edge row by assembly
    bool split;    // the bit-7 row in C, in two passes
};

void setForm(const Form& f) {
#if defined(BINCV_EDGE_DSP)
    bincv::impl::edgeSimdEnabled() = f.simd;
#endif
#if defined(BINCV_MEDIAN_DSP)
    bincv::impl::medianSimdEnabled() = f.simd;
#endif
#if defined(BINCV_MEDIAN_ASM)
    bincv::impl::medianAsmEnabled() = f.medAsm;
#endif
#if defined(BINCV_EDGE_DSP)
    bincv::impl::edgeBit7Enabled() = f.bit7;
    bincv::impl::edgeBit7SplitEnabled() = f.split;
#endif
#if defined(BINCV_EDGE_ASM)
    bincv::impl::edgeAsmEnabled() = f.edgeAsm;
#endif
#if defined(BINCV_M7_BIN3) && defined(BINCV_SENSORBIN_DSP)
    bincv::impl::sensorBinDspEnabled() = f.simd;
#endif
#if defined(BINCV_M7_BIN3) && defined(BINCV_AREA_DSP)
    bincv::impl::areaHalfDspEnabled() = f.simd;
#endif
    (void)f;
}

const Form kPortable{"portable arms", false, false, false, false, false};
const Form kSel{"DSP arms (the default)", true, false, false, false, false};
const Form kMedAsm{"DSP arms, median assembly", true, true, false, false, false};
const Form kBit7{"DSP arms, bit-7 edge in C", true, false, true, false, false};
const Form kBit7Split{"DSP arms, bit-7 edge in C, two passes", true, false, true, false, true};
const Form kBit7Asm{"DSP arms, median and bit-7 edge by assembly", true, true, false, true, false};
const Form kAsmSplit{"DSP arms, median assembly, bit-7 edge in C, two passes", true, true, true,
                     false, true};
const Form* const kForms[] = {&kSel, &kMedAsm, &kBit7, &kBit7Split, &kBit7Asm, &kAsmSplit};

/// One frame of both cameras through two streams with scratch at `scr`; cycles a camera
/// in `cyc`.
void streamFrame(uint8_t (*scr)[kScratch], uint32_t (*bits)[kFrameWords], Cache c,
                 uint32_t cyc[2]) {
    Stream s0(scr[0], kScratch, bincv::kMedianReferenceL,
              bincv::BinMatView<uint32_t>(bits[0], kW, kH, kStride), uint8_t{17});
    Stream s1(scr[1], kScratch, bincv::kMedianReferenceL,
              bincv::BinMatView<uint32_t>(bits[1], kW, kH, kStride), uint8_t{17});
    s0.reset();
    s1.reset();
    cyc[0] = cyc[1] = 0;
    for (size_t k = 0; k < kBands; ++k) {
        const uint8_t* slot = arrive(k, c);
        if (c == Cache::Hot) __asm__ volatile("" ::"r"(readRows(slot, false)) : "memory");
        const uint32_t t0 = boardCycles();
        s0.push(slot, kBand, kLine);
        const uint32_t t1 = boardCycles();
        if (c == Cache::Hot) __asm__ volatile("" ::"r"(readRows(slot + kW, false)) : "memory");
        const uint32_t t2 = boardCycles();
        s1.push(slot + kW, kBand, kLine);
        const uint32_t t3 = boardCycles();
        cyc[0] += t1 - t0;
        cyc[1] += t3 - t2;
    }
}

// ---------------------------------------------------------------------------- profile

/// The medians alone, as the stream makes them, into `g_med`: cycles a camera a frame.
/// Band k's rows 16k .. 16k + 15; row 16k's sample above is the band before's last row,
/// held as the stream holds it (the copy untimed here). With `noAbove`, every row is
/// taken as having no row above, which the median assembly's gate sends to the C arm.
void medianFrame(Cache c, bool noAbove, uint32_t cyc[2]) {
    cyc[0] = cyc[1] = 0;
    for (size_t k = 0; k < kBands; ++k) {
        const uint8_t* slot = arrive(k, c);
        for (size_t cam = 0; cam < 2; ++cam) {
            const uint8_t* rows = slot + cam * kW;
            if (c == Cache::Hot) __asm__ volatile("" ::"r"(readRows(rows, false)) : "memory");
            const uint32_t t0 = boardCycles();
            for (size_t r = 0; r < kBand; ++r) {
                const uint8_t* above =
                    noAbove ? nullptr
                            : (r > 0 ? rows + (r - 1) * kLine : (k > 0 ? g_held[cam] : nullptr));
                const uint8_t* here = rows + r * kLine;
                const uint8_t* pr[3] = {above, here, here};
                bincv::impl::medianRow<3, uint8_t>(pr, kW, g_med[cam] + (r + 2) * kW,
                                                   bincv::kMedianReferenceL);
            }
            cyc[cam] += boardCycles() - t0;
            std::memcpy(g_held[cam], rows + (kBand - 1) * kLine, kW);
        }
    }
}

/// The edge rows alone over one band's 16 median rows (rows 1 .. 16 of `g_med`, with
/// rows 0 and 17 as their neighbours), 30 times: cycles a camera a frame. The medians are
/// in the cache, as the stream leaves the rows it just made.
void edgeFrame(uint32_t cyc[2]) {
    cyc[0] = cyc[1] = 0;
    for (size_t k = 0; k < kBands; ++k) {
        for (size_t cam = 0; cam < 2; ++cam) {
            const uint8_t* m = g_med[cam];
            uint32_t* out = g_bits[cam] + k * kBand * kStride;
            const uint32_t t0 = boardCycles();
            for (size_t r = 1; r <= kBand; ++r) {
                bincv::impl::edgeRow<bincv::EdgeCombine::Or, bincv::EdgeRelation::Ge,
                                     bincv::EdgeSpatial::Wide, uint8_t, uint32_t>(
                    m + (r - 1) * kW, m + r * kW, m + (r + 1) * kW, kW,
                    out + (r - 1) * kStride, uint8_t{17});
            }
            cyc[cam] += boardCycles() - t0;
        }
    }
}

/// Every word of the camera's 16 rows, read and summed, nothing else: the read floor.
/// `pld` issues a preload two lines ahead of the reads.
__attribute__((noipa)) uint32_t readRows(const uint8_t* rows, bool pld) {
    uint32_t sum = 0;
    for (size_t r = 0; r < kBand; ++r) {
        const uint64_t* p = reinterpret_cast<const uint64_t*>(rows + r * kLine);
        for (size_t i = 0; i < kW / 8; i += 4) {
            if (pld) __builtin_prefetch(p + i + 8);
            const uint64_t a = p[i], b = p[i + 1], c = p[i + 2], d = p[i + 3];
            sum += static_cast<uint32_t>(a) + static_cast<uint32_t>(a >> 32) +
                   static_cast<uint32_t>(b) + static_cast<uint32_t>(b >> 32) +
                   static_cast<uint32_t>(c) + static_cast<uint32_t>(c >> 32) +
                   static_cast<uint32_t>(d) + static_cast<uint32_t>(d >> 32);
        }
    }
    return sum;
}

void readFrame(Cache c, bool pld, uint32_t cyc[2]) {
    cyc[0] = cyc[1] = 0;
    for (size_t k = 0; k < kBands; ++k) {
        const uint8_t* slot = arrive(k, c);
        for (size_t cam = 0; cam < 2; ++cam) {
            // The barriers keep the compiler from moving the reads, which have no side
            // effect it can see, across either clock read.
            const uint32_t t0 = boardCycles();
            __asm__ volatile("" ::: "memory");
            const uint32_t s = readRows(slot + cam * kW, pld);
            __asm__ volatile("" ::"r"(s) : "memory");
            cyc[cam] += boardCycles() - t0;
            __asm__ volatile("" ::"r"(s));
        }
    }
}

// ------------------------------------------------------------------------------ micro

// Instruction pairs the kernels' schedules depend on, in bincv_m7_cycles' form: 32
// instructions repeated 64 times, cycles per instruction x100, best of 3. A pair whose
// second reads the first's result shows that result's latency to that consumer.
__attribute__((section(".frames"), aligned(32))) uint8_t g_buf[256];

#define REP8(x) x x x x x x x x
#define FOUR(a, b, c, d) REP8(a "\n" b "\n" c "\n" d "\n")
#define BLOCK(name, body)                                                               \
    __attribute__((noinline)) uint32_t name(const uint8_t* p) {                         \
        const uint32_t t0 = boardCycles();                                              \
        for (int i = 0; i < 64; ++i) {                                                  \
            __asm__ volatile(body::"r"(p)                                               \
                             : "r0", "r1", "r2", "r3", "r4", "r8", "r9", "r10", "r11", \
                               "memory", "cc");                                         \
        }                                                                               \
        return boardCycles() - t0;                                                      \
    }

BLOCK(uqsubAddDep, FOUR("uqsub8 r0, r8, r9", "add r1, r0, r9", "uqsub8 r2, r8, r9",
                        "add r3, r2, r9"))
BLOCK(uqsubAddGap, FOUR("uqsub8 r0, r8, r9", "uqsub8 r2, r8, r9", "add r1, r0, r9",
                        "add r3, r2, r9"))
BLOCK(uqsubUqsubDep, FOUR("uqsub8 r0, r8, r9", "uqsub8 r1, r0, r9", "uqsub8 r2, r8, r9",
                          "uqsub8 r3, r2, r9"))
BLOCK(addUqsubDep, FOUR("add r0, r8, r9", "uqsub8 r1, r0, r9", "add r2, r8, r9",
                        "uqsub8 r3, r2, r9"))
BLOCK(ldrAddDep, FOUR("ldr r0, [%0, #0]", "add r1, r0, r9", "ldr r2, [%0, #4]",
                      "add r3, r2, r9"))
BLOCK(ldrUqsubDep, FOUR("ldr r0, [%0, #0]", "uqsub8 r1, r0, r9", "ldr r2, [%0, #4]",
                        "uqsub8 r3, r2, r9"))
BLOCK(ldrGapAdd, FOUR("ldr r0, [%0, #0]", "ldr r2, [%0, #4]", "add r1, r0, r9",
                      "add r3, r2, r9"))
BLOCK(usadUqsub, FOUR("usad8 r0, r8, r9", "uqsub8 r1, r8, r9", "usad8 r2, r8, r9",
                      "uqsub8 r3, r8, r9"))
BLOCK(mulUqsub, FOUR("mul r0, r8, r9", "uqsub8 r1, r8, r9", "mul r2, r8, r9",
                     "uqsub8 r3, r8, r9"))
BLOCK(selOrr, FOUR("usub8 r0, r8, r9", "orr r1, r8, r9", "sel r2, r8, r9",
                   "orr r3, r8, r9"))
BLOCK(selShifted, FOUR("usub8 r0, r8, r9", "orr r1, r8, r9, lsl #24", "sel r2, r8, r9",
                       "orr r3, r8, r9, lsr #8"))
BLOCK(ldrdUqsub, FOUR("ldrd r0, r1, [%0, #0]", "uqsub8 r2, r8, r9", "ldrd r10, r11, [%0, #8]",
                      "uqsub8 r3, r8, r9"))
BLOCK(strdUqsub, FOUR("strd r8, r9, [%0, #64]", "uqsub8 r2, r8, r9",
                      "strd r8, r9, [%0, #72]", "uqsub8 r3, r8, r9"))
BLOCK(lsrShifted, FOUR("lsr r0, r8, #8", "orr r1, r8, r9, lsl #24", "lsl r2, r8, #8",
                       "orr r3, r8, r9, lsr #24"))
BLOCK(ldrShifted, FOUR("ldr r0, [%0, #0]", "orr r1, r8, r9, lsl #24", "ldr r2, [%0, #4]",
                       "orr r3, r8, r9, lsr #24"))
BLOCK(addAdd, FOUR("add r0, r8, r9", "sub r1, r8, r9", "add r2, r8, r9", "sub r3, r8, r9"))
BLOCK(uqsubLdrAdd, FOUR("uqsub8 r0, r8, r9", "ldr r1, [%0, #0]", "add r2, r8, r9",
                        "uqsub8 r3, r8, r9"))
BLOCK(uqsubUsub, FOUR("uqsub8 r0, r8, r9", "add r1, r8, r9", "usub8 r2, r8, r9",
                      "add r3, r8, r9"))
BLOCK(usubSelDep, FOUR("usub8 r0, r8, r9", "sel r1, r8, r9", "usub8 r2, r8, r9",
                       "sel r3, r8, r9"))
BLOCK(uqsubOrrDep, FOUR("uqsub8 r0, r8, r9", "uqsub8 r1, r9, r8", "orr r2, r0, r1",
                        "orr r3, r8, r9"))

BLOCK(ldrApart, FOUR("ldr r0, [%0, #0]", "ldr r1, [%0, #64]", "ldr r2, [%0, #8]",
                     "ldr r3, [%0, #72]"))
BLOCK(ldrSameDw, FOUR("ldr r0, [%0, #0]", "ldr r1, [%0, #4]", "ldr r2, [%0, #64]",
                      "ldr r3, [%0, #68]"))
BLOCK(ldrOddPair, FOUR("ldr r0, [%0, #4]", "ldr r1, [%0, #8]", "ldr r2, [%0, #68]",
                       "ldr r3, [%0, #72]"))
BLOCK(strLdr, FOUR("str r8, [%0, #128]", "ldr r0, [%0, #0]", "str r9, [%0, #132]",
                   "ldr r1, [%0, #64]"))
BLOCK(lsrOrrDep, FOUR("lsr r0, r8, #8", "orr r0, r0, r9, lsl #24", "lsr r1, r9, #8",
                      "orr r1, r1, r8, lsl #24"))
BLOCK(lsrOrrSplit, FOUR("lsr r0, r8, #8", "lsr r1, r9, #8", "orr r0, r0, r9, lsl #24",
                        "orr r1, r1, r8, lsl #24"))
BLOCK(uqsubLsr, FOUR("uqsub8 r0, r8, r9", "lsr r1, r8, #8", "uqsub8 r2, r8, r9",
                     "lsl r3, r8, #8"))
BLOCK(selIndep, FOUR("sel r0, r8, r9", "sel r1, r8, r9", "sel r2, r8, r9", "sel r3, r8, r9"))
BLOCK(usadOrr, FOUR("usad8 r0, r8, r9", "orr r1, r8, r9", "usad8 r2, r8, r9",
                    "orr r3, r8, r9"))
BLOCK(selThenOrrDep, FOUR("sel r0, r8, r9", "orr r1, r0, r9", "sel r2, r8, r9",
                          "orr r3, r2, r9"))
BLOCK(orrThenSelDep, FOUR("orr r0, r8, r9", "sel r1, r0, r9", "orr r2, r8, r9",
                          "sel r3, r2, r9"))
BLOCK(ldrThenShiftedDep, FOUR("ldr r0, [%0, #0]", "orr r1, r8, r0, lsl #24",
                              "ldr r2, [%0, #64]", "orr r3, r8, r2, lsr #8"))
BLOCK(orrOrr3, FOUR("orr r0, r8, r9", "orr r1, r8, r9, lsl #4", "orr r2, r8, r9",
                    "orr r3, r8, r9, lsr #4"))
BLOCK(uqsubLdrLdr, FOUR("uqsub8 r0, r8, r9", "ldr r1, [%0, #0]", "ldr r2, [%0, #64]",
                        "uqsub8 r3, r8, r9"))

struct Micro {
    const char* name;
    uint32_t (*fn)(const uint8_t*);
};

const Micro kMicro[] = {
    {"uqsub8, then an add of its result", uqsubAddDep},
    {"uqsub8 x2, then adds of their results", uqsubAddGap},
    {"uqsub8, then a uqsub8 of its result", uqsubUqsubDep},
    {"add, then a uqsub8 of its result", addUqsubDep},
    {"ldr, then an add of its result", ldrAddDep},
    {"ldr, then a uqsub8 of its result", ldrUqsubDep},
    {"ldr x2, then adds of their results", ldrGapAdd},
    {"usad8 with uqsub8", usadUqsub},
    {"mul with uqsub8", mulUqsub},
    {"usub8/sel with orr", selOrr},
    {"usub8/sel with a shifted-operand orr", selShifted},
    {"ldrd with uqsub8", ldrdUqsub},
    {"strd with uqsub8", strdUqsub},
    {"lsr/lsl with a shifted-operand orr", lsrShifted},
    {"ldr with a shifted-operand orr", ldrShifted},
    {"add/sub, independent", addAdd},
    {"uqsub8, ldr, add, uqsub8", uqsubLdrAdd},
    {"uqsub8 and usub8 with adds", uqsubUsub},
    {"usub8 then sel", usubSelDep},
    {"two uqsub8 then an orr of both", uqsubOrrDep},
    {"ldr x4, different doublewords", ldrApart},
    {"ldr x4, pairs in one doubleword", ldrSameDw},
    {"ldr x4, pairs across doublewords", ldrOddPair},
    {"str and ldr alternating", strLdr},
    {"lsr then the orr that reads it", lsrOrrDep},
    {"lsr, lsr, then the two orrs", lsrOrrSplit},
    {"uqsub8 with lsr/lsl", uqsubLsr},
    {"sel, independent", selIndep},
    {"usad8 with orr", usadOrr},
    {"sel then an orr of its result", selThenOrrDep},
    {"orr then a sel of its result", orrThenSelDep},
    {"ldr then a shifted orr of its result", ldrThenShiftedDep},
    {"orr, shifted orr, alternating", orrOrr3},
    {"uqsub8, ldr, ldr, uqsub8", uqsubLdrLdr},
};

void cmdMicro(const char*) {
    boardPuts("-- cycles per instruction x100, 64 x 32 instructions, best of 3 --\n");
    for (const Micro& m : kMicro) {
        uint32_t best = 0xFFFFFFFFu;
        for (int r = 0; r < 3; ++r) {
            const uint32_t c = m.fn(g_buf);
            best = c < best ? c : best;
        }
        boardPuts("  ");
        boardPuts(m.name);
        boardPuts("  ");
        boardPutU32(best * 100u / (64u * 32u));
        boardPutc('\n');
    }
    boardPuts("OK\n");
}

// ---------------------------------------------------------------------------- command

size_t wordsDiffer(const uint32_t* a, const uint32_t* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
    return bad;
}

void putRow(const char* name, const uint32_t c[2]) {
    boardPuts("  ");
    boardPuts(name);
    boardPuts("  ");
    boardPutU32(c[0]);
    boardPuts(" ");
    boardPutU32(c[1]);
    boardPuts(" cyc\n");
}

/// Median of kRepeats runs of `run`, a camera at a time.
template <typename Run>
void timed(const char* name, Run&& run) {
    uint32_t v[2][kRepeats];
    for (size_t r = 0; r < kRepeats; ++r) {
        uint32_t c[2];
        run(c);
        v[0][r] = c[0];
        v[1][r] = c[1];
    }
    const uint32_t m[2] = {m7::medianOf(v[0], kRepeats), m7::medianOf(v[1], kRepeats)};
    putRow(name, m);
}

void cmdBand(const char*) {
    fillSource();
    uint32_t c[2];
    setForm(kPortable);
    streamFrame(g_scrAxi, g_ref, Cache::Cold, c);
    size_t bad = 0;
    boardPuts("-- each form's bits, both cameras, whole frame, against the portable arms --\n");
    for (const Form* f : kForms) {
        for (uint8_t (*scr)[kScratch] : {g_scrAxi, g_scrDtcm, g_scrD2}) {
            setForm(*f);
            std::memset(g_bits, 0xA5, sizeof g_bits);
            streamFrame(scr, g_bits, Cache::Cold, c);
            const size_t b = wordsDiffer(&g_bits[0][0], &g_ref[0][0], 2 * kFrameWords);
            bad += b;
        }
        boardPuts("  ");
        boardPuts(f->name);
        boardPuts(bad == 0 ? ": 0 words differ\n" : ": words DIFFER\n");
    }
    if (bad != 0) {
        boardPuts("ERR a form does not compute what the portable arms do\n");
        return;
    }

    boardPuts("-- cycles a camera a frame (left right), 752x480, 30 bands of 16 rows, "
              "median of 5 --\n");
    setForm(kPortable);
    timed("stream, portable arms, AXI scratch, cold", [](uint32_t* r) {
        streamFrame(g_scrAxi, g_bits, Cache::Cold, r);
    });
    for (const Form* f : kForms) {
        setForm(*f);
        boardPuts(" ");
        boardPuts(f->name);
        boardPuts(":\n");
        timed("stream, AXI scratch, cold", [](uint32_t* r) {
            streamFrame(g_scrAxi, g_bits, Cache::Cold, r);
        });
        timed("stream, DTCM scratch, cold", [](uint32_t* r) {
            streamFrame(g_scrDtcm, g_bits, Cache::Cold, r);
        });
        if (f == &kSel) {
            timed("stream, AXI scratch, hot", [](uint32_t* r) {
                streamFrame(g_scrAxi, g_bits, Cache::Hot, r);
            });
            timed("stream, AXI scratch, cold, polluted", [](uint32_t* r) {
                streamFrame(g_scrAxi, g_bits, Cache::Polluted, r);
            });
            timed("stream, DTCM scratch, cold, polluted", [](uint32_t* r) {
                streamFrame(g_scrDtcm, g_bits, Cache::Polluted, r);
            });
            timed("stream, D2 scratch, cold", [](uint32_t* r) {
                streamFrame(g_scrD2, g_bits, Cache::Cold, r);
            });
        }
        timed("medians alone, cold", [](uint32_t* r) { medianFrame(Cache::Cold, false, r); });
        timed("medians alone, hot", [](uint32_t* r) { medianFrame(Cache::Hot, false, r); });
        timed("medians alone, hot, no row above (the assembly's gate excludes it)",
              [](uint32_t* r) { medianFrame(Cache::Hot, true, r); });
        timed("edge rows alone, warm", [](uint32_t* r) { edgeFrame(r); });
    }
    boardPuts(" the read floor:\n");
    timed("read, cold", [](uint32_t* r) { readFrame(Cache::Cold, false, r); });
    timed("read, cold, pld two lines ahead", [](uint32_t* r) { readFrame(Cache::Cold, true, r); });
    timed("read, warm", [](uint32_t* r) { readFrame(Cache::Warm, false, r); });
    setForm(kSel);
    boardPuts("OK\n");
}

#if defined(BINCV_M7_BIN3)
// ------------------------------------------------------------------------------- BIN3
// Built into an image of its own (bincv_m7_sensorbin3, which also serves BAND and MICRO),
// so bincv_m7_sensorband and its figures stay as they were. The binning's own DSP arm goes with the stage's form (setForm).

// The rig: the left camera at 752x480, the right binned 2x2 on its sensor to 376x240, both
// through one camera interface. Each line is the left camera's row and half of the right
// camera's row: after the left row on an even line, before it on an odd one, so right row
// r lies whole across lines 2r and 2r + 1 and the right camera's rows are one push at a
// stride of two lines. The left camera's rows are 752 bytes apart on one side of a pair
// and 1,128 on the other, so its full-size stage takes them one at a time and the binning
// stage takes them a pair at a time.
constexpr size_t kW2 = kW / 2, kH2 = kH / 2;
constexpr size_t kHalfRow = kW2 / 2;  // half a right row: 188 bytes
constexpr size_t kLine3 = kW + kHalfRow;  // 940
constexpr size_t kSlot3 = kBand * kLine3;
constexpr size_t kStride2 = (kW2 + 31) / 32;
constexpr size_t kFrameWords2 = kH2 * kStride2;

using BinStream = bincv::SensorBinMedianEdgeStream<3>;
using BoxStream = bincv::AreaHalfMedianEdgeStream<3, uint8_t>;
using HalfStream = bincv::MedianEdgeStream<3, uint8_t>;
constexpr size_t kScratchBin = BinStream::scratchElements(kW2, bincv::kMedianReferenceL);
constexpr size_t kScratchHalf = HalfStream::scratchElements(kW2, bincv::kMedianReferenceL);
static_assert(kScratchBin == 5 * kW2 && kScratchHalf == 4 * kW2, "the half streams' scratch");

__attribute__((section(".frames"), aligned(32))) uint8_t g_ring3[2 * kSlot3];
__attribute__((section(".frames"), aligned(32))) uint8_t g_scr3Axi[kScratch + kScratchBin + kScratchHalf];
__attribute__((section(".dtcm"), aligned(32))) uint8_t g_scr3Dtcm[kScratch + kScratchBin + kScratchHalf];
__attribute__((section(".frames"), aligned(32))) uint8_t g_binOut[kW2];

/// Band `k` into slot `k & 1`, laid out as the rig's lines, cold or warm.
uint8_t* arrive3(size_t k, Cache c) {
    uint8_t* slot = g_ring3 + (k & 1u) * kSlot3;
    for (size_t r = 0; r < kBand; ++r) {
        const size_t y = k * kBand + r;
        uint8_t* line = slot + r * kLine3;
        const uint8_t* left = g_src + (y % kSrcRows) * kW;
        // Right row y / 2, cut from another source row, its half for this line.
        const uint8_t* right = g_src + ((y / 2 * 7 + 37) % kSrcRows) * kW + (y & 1u) * kHalfRow;
        if ((y & 1u) == 0) {
            std::memcpy(line, left, kW);
            std::memcpy(line + kW, right, kHalfRow);
        } else {
            std::memcpy(line, right, kHalfRow);
            std::memcpy(line + kHalfRow, left, kW);
        }
    }
    if (c != Cache::Warm) cleanInvalidate(slot, kSlot3);
    return slot;
}

/// How BIN3 orders a band's three stages.
enum class Order {
    Staged,       // the left camera's whole band at full size, then binned, then the right
    Interleaved,  // each line pair at full size then binned, then the right camera's band
    Pairs,        // Staged, the left camera's band one push of line pairs (section 16)
};

/// One frame of the rig into `bits` (BAND's two frames: the left camera's in the first,
/// the two half-size maps one after the other in the second): cycles a frame by stage
/// (left full, left binned, right) in `cyc`, and the dearest band's three stages together
/// in `cyc[3]`.
void rigFrame(uint8_t* scr, uint32_t (*bits)[kFrameWords], Order order, uint32_t cyc[4]) {
    static_assert(2 * kFrameWords2 <= kFrameWords, "both half-size maps in one frame");
    HalfStream full(scr, kScratch, bincv::kMedianReferenceL,
                    bincv::BinMatView<uint32_t>(bits[0], kW, kH, kStride), uint8_t{17});
    BinStream bin(scr + kScratch, kScratchBin, bincv::kMedianReferenceL,
                  bincv::BinMatView<uint32_t>(bits[1], kW2, kH2, kStride2), uint8_t{17});
    HalfStream right(scr + kScratch + kScratchBin, kScratchHalf, bincv::kMedianReferenceL,
                     bincv::BinMatView<uint32_t>(bits[1] + kFrameWords2, kW2, kH2, kStride2),
                     uint8_t{17});
    cyc[0] = cyc[1] = cyc[2] = cyc[3] = 0;
    for (size_t k = 0; k < kBands; ++k) {
        const uint8_t* slot = arrive3(k, Cache::Cold);
        uint32_t a = 0, b = 0;
        const uint32_t t0 = boardCycles();
        if (order != Order::Interleaved) {
            if (order == Order::Pairs) {
                full.pushPairs(slot, kBand, 2 * kLine3, static_cast<ptrdiff_t>(kLine3 + kHalfRow));
            } else {
                for (size_t i = 0; i < kBand; i += 2) {
                    full.push(slot + i * kLine3, 1, kW);
                    full.push(slot + (i + 1) * kLine3 + kHalfRow, 1, kW);
                }
            }
            const uint32_t t1 = boardCycles();
            for (size_t i = 0; i < kBand; i += 2) bin.push(slot + i * kLine3, 2, kLine3 + kHalfRow);
            a = t1 - t0;
            b = boardCycles() - t1;
        } else {
            for (size_t i = 0; i < kBand; i += 2) {
                const uint32_t u0 = boardCycles();
                full.push(slot + i * kLine3, 1, kW);
                full.push(slot + (i + 1) * kLine3 + kHalfRow, 1, kW);
                const uint32_t u1 = boardCycles();
                bin.push(slot + i * kLine3, 2, kLine3 + kHalfRow);
                a += u1 - u0;
                b += boardCycles() - u1;
            }
        }
        const uint32_t t2 = boardCycles();
        right.push(slot + kW, kBand / 2, 2 * kLine3);
        const uint32_t t3 = boardCycles();
        cyc[0] += a;
        cyc[1] += b;
        cyc[2] += t3 - t2;
        cyc[3] = t3 - t0 > cyc[3] ? t3 - t0 : cyc[3];
    }
}

/// The binning row alone, `binned` by the sensor's rule or else by the box, over a cold
/// frame of the left camera's line pairs: cycles a frame (240 rows of 376 out).
uint32_t binFrame(bool sensorRule) {
    uint32_t cyc = 0;
    for (size_t k = 0; k < kBands; ++k) {
        const uint8_t* slot = arrive3(k, Cache::Cold);
        const uint32_t t0 = boardCycles();
        for (size_t i = 0; i < kBand; i += 2) {
            const uint8_t* r0 = slot + i * kLine3;
            const uint8_t* r1 = slot + (i + 1) * kLine3 + kHalfRow;
            if (sensorRule) {
                bincv::impl::sensorBinRow(r0, r1, kW2, g_binOut, bincv::kMt9v034BinLimit);
            } else {
                bincv::impl::areaHalfRow(r0, r1, kW2, g_binOut);
            }
        }
        cyc += boardCycles() - t0;
        __asm__ volatile("" ::"r"(g_binOut[k]) : "memory");
    }
    return cyc;
}

void putCycles(const char* name, uint32_t c, const char* unit) {
    boardPuts("  ");
    boardPuts(name);
    boardPuts("  ");
    boardPutU32(c);
    boardPuts(unit);
}

void cmdBin3(const char*) {
    fillSource();
    uint32_t c[4];
    setForm(kPortable);
    rigFrame(g_scr3Axi, g_ref, Order::Staged, c);
    boardPuts("-- each form's bits, the three stages, whole frame, against the portable arms --\n");
    size_t bad = 0;
    for (const Form* f : kForms) {
        for (uint8_t* scr : {&g_scr3Axi[0], &g_scr3Dtcm[0]}) {
            for (Order o : {Order::Staged, Order::Interleaved, Order::Pairs}) {
                setForm(*f);
                std::memset(g_bits, 0xA5, sizeof g_bits);
                rigFrame(scr, g_bits, o, c);
                bad += wordsDiffer(&g_bits[0][0], &g_ref[0][0], kFrameWords);
                bad += wordsDiffer(&g_bits[1][0], &g_ref[1][0], 2 * kFrameWords2);
            }
        }
        boardPuts("  ");
        boardPuts(f->name);
        boardPuts(bad == 0 ? ": 0 words differ\n" : ": words DIFFER\n");
    }
    if (bad != 0) {
        boardPuts("ERR a form does not compute what the portable arms do\n");
        return;
    }

    boardPuts("-- cycles a frame: left at 752x480, left binned to 376x240, right at 376x240; "
              "the dearest band, all three; 30 cold bands, median of 5 --\n");
    struct Case {
        const char* name;
        uint8_t* scr;
        Order order;
    };
    const Case cases[] = {{"staged, AXI scratch", g_scr3Axi, Order::Staged},
                          {"interleaved, AXI scratch", g_scr3Axi, Order::Interleaved},
                          {"staged, DTCM scratch", g_scr3Dtcm, Order::Staged},
                          {"interleaved, DTCM scratch", g_scr3Dtcm, Order::Interleaved},
                          {"line pairs, AXI scratch", g_scr3Axi, Order::Pairs},
                          {"line pairs, DTCM scratch", g_scr3Dtcm, Order::Pairs}};
    for (const Form* f : kForms) {
        setForm(*f);
        boardPuts(" ");
        boardPuts(f->name);
        boardPuts(":\n");
        for (const Case& cs : cases) {
            uint32_t v[4][kRepeats];
            for (size_t r = 0; r < kRepeats; ++r) {
                rigFrame(cs.scr, g_bits, cs.order, c);
                for (size_t i = 0; i < 4; ++i) v[i][r] = c[i];
            }
            boardPuts("  ");
            boardPuts(cs.name);
            for (size_t i = 0; i < 4; ++i) {
                boardPuts(i == 3 ? "  band " : "  ");
                boardPutU32(m7::medianOf(v[i], kRepeats));
            }
            boardPuts(" cyc\n");
        }
    }

    boardPuts("-- the binning row alone, 240 rows of 376 from cold line pairs, cycles a frame, "
              "median of 5 --\n");
    for (const Form* f : {&kPortable, &kSel}) {
        setForm(*f);
        boardPuts(" ");
        boardPuts(f->name);
        boardPuts(":\n");
        for (bool sensorRule : {true, false}) {
            uint32_t v[kRepeats];
            for (size_t r = 0; r < kRepeats; ++r) v[r] = binFrame(sensorRule);
            const uint32_t m = m7::medianOf(v, kRepeats);
            putCycles(sensorRule ? "the sensor's rule (MT9V034)" : "the box (resizeAreaHalf)", m,
                      " cyc, ");
            boardPutU32(m / kH2);
            boardPuts(" a row\n");
        }
    }
    setForm(kSel);
    boardPuts("OK\n");
}

const m7::Command kCommands[] = {{"BAND", &cmdBand}, {"MICRO", &cmdMicro}, {"BIN3", &cmdBin3}};
const char* const kImageName = "sensorbin3";
#else
const m7::Command kCommands[] = {{"BAND", &cmdBand}, {"MICRO", &cmdMicro}};
const char* const kImageName = "sensorband";
#endif

}  // namespace

int main() { m7::serve(kImageName, kCommands, sizeof(kCommands) / sizeof(kCommands[0])); }
