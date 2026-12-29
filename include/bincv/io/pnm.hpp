#pragma once

/// @file pnm.hpp
/// @brief Reading and writing PNM — `P4` and `P5` — with **no dependency at all**. **API TIER 3.**
///
/// ---------------------------------------------------------------------------
/// binCV LINKS NO CODEC, ON ANY TARGET
///
/// Not austerity for small parts. Every target's real frame source already **is** the
/// input contract: a capture SDK's buffer, a camera's YUV420 Y plane, a V4L2 buffer
/// and a sensor's DMA rows are all single-channel strided integer arrays, which is
/// why `packBits` and `packRows` take a stride — so they pack with no conversion at
/// all. Nothing on a caller's path decodes anything.
///
/// Encoded files turn up in exactly one place, identically on every tier: reading a
/// **dataset** to test or benchmark against. That is tooling, and tooling runs on a
/// host — including on desktop, where the host already has OpenCV.
///
/// PNM is what a library like this can own outright: `P4` is a header and a copy,
/// `P5` a small parser. That is all these promise — enough to **look at what binCV
/// produced** on a target with no OpenCV, and enough to feed it a test image.
///
/// ---------------------------------------------------------------------------
/// P4 IS THE FORMAT THIS LIBRARY IS SHAPED LIKE
///
/// `P4` stores one bit per pixel, which is binCV's own layout, so the file is the size
/// of the matrix. `P5` stores one **byte** per pixel: a 752x480 frame is 45,120 bytes
/// packed and 360,960 unpacked, so reading or writing it as `P5` moves a buffer eight
/// times larger than the image it represents — on the target where buffers are
/// scarcest. Reach for `readPbm`/`writePbm` unless grey levels are the point.
///
/// The two differ only in bit order: binCV puts pixel `x` at bit `x % WordBits`, least
/// significant first, and `P4` puts a row's leftmost pixel at the most significant bit
/// of its first byte. `impl::reverseByte` is the whole conversion.
///
/// ---------------------------------------------------------------------------
/// BUFFERS, NOT PATHS
///
/// `bincv_core` does no file I/O, has no allocator and builds without exceptions.
/// These take a byte range and give one back; **where the bytes come from is the
/// caller's**, which is also what makes them usable from a filesystem-less target
/// that has the image in flash.
///
/// A `P5` whole-buffer read needs the entire 8-bit frame addressable at once. Out of
/// memory-mapped flash that costs no RAM; off a UART or an SD card it costs exactly
/// the frame binCV exists not to hold. `readPgmHeaderFromPrefix` parses the header
/// from the first bytes to arrive, after which `packRows` consumes the pixels a chunk
/// of rows at a time and the frame is never materialized. `P4` needs no such form:
/// its file already is the matrix, so there is no wide intermediate to stream around.

#include <cstddef>
#include <cstdint>

#include "../binMat.hpp"
#include "../ops/pack.hpp"

namespace bincv {
inline namespace BINCV_ABI_NAMESPACE {

/// @brief What a `readPgm` call found, or why it did not. **API TIER 3.**
struct PgmHeader {
    size_t width = 0;
    size_t height = 0;
    unsigned maxValue = 0;
    size_t pixelOffset = 0;   ///< byte offset of the first pixel
    size_t bodyBytes = 0;     ///< bytes of pixel data the header describes
    bool valid = false;
};

/// @brief What a `readPbm` call found, or why it did not. **API TIER 3.**
/// @note No `maxValue`: `P4` pixels are bits, so the format has no such line.
struct PbmHeader {
    size_t width = 0;
    size_t height = 0;
    size_t pixelOffset = 0;   ///< byte offset of the first pixel
    size_t bodyBytes = 0;     ///< bytes of pixel data the header describes
    bool valid = false;
};

namespace impl {

/// @brief Builds a PNM header into `header`, returning its length. **INTERNAL.**
/// @param magic `'4'` for PBM, which has no maximum-value line, or `'5'` for PGM.
/// @note Built by hand because `<cstdio>` into a fixed buffer is the one thing a
/// freestanding target reliably lacks.
inline size_t pnmHeaderBytes(char magic, size_t width, size_t height, uint8_t* header,
                             size_t cap) {
    size_t h = 0;
    auto put = [&](char c) { if (h < cap) header[h++] = static_cast<uint8_t>(c); };
    auto putNum = [&](size_t v) {
        char tmp[24];
        size_t n = 0;
        if (v == 0) tmp[n++] = '0';
        while (v > 0) { tmp[n++] = static_cast<char>('0' + (v % 10)); v /= 10; }
        while (n > 0) put(tmp[--n]);
    };
    put('P'); put(magic); put('\n');
    putNum(width); put(' '); putNum(height); put('\n');
    if (magic == '5') { putNum(255); put('\n'); }
    return h;
}

/// @brief Reverses the eight bits of a byte. **INTERNAL.**
/// @note Three masked swaps rather than a 256-byte lookup table. The table would be
/// the largest constant object in a build that carries very little else, and this
/// runs once per file rather than once per frame.
inline uint8_t reverseByte(uint8_t b) {
    b = static_cast<uint8_t>(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
    b = static_cast<uint8_t>(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
    b = static_cast<uint8_t>(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
    return b;
}

/// @brief Bytes one P4 row occupies: `width` bits rounded up to a byte. **INTERNAL.**
inline size_t pbmRowBytes(size_t width) { return (width + 7) / 8; }

/// @brief Skips whitespace and `#` comments, PNM's rule. **INTERNAL.**
inline size_t pnmSkip(const uint8_t* d, size_t n, size_t i) {
    for (;;) {
        while (i < n && (d[i] == ' ' || d[i] == '\t' || d[i] == '\n' || d[i] == '\r')) ++i;
        if (i < n && d[i] == '#') {
            while (i < n && d[i] != '\n') ++i;
            continue;
        }
        return i;
    }
}

/// @brief Parses an unsigned decimal at `i` into `out`; returns the index after it,
/// or `n + 1` when no digit is there. **INTERNAL.**
inline size_t pnmNumber(const uint8_t* d, size_t n, size_t i, size_t& out) {
    out = 0;
    size_t digits = 0;
    while (i < n && d[i] >= '0' && d[i] <= '9') {
        out = out * 10 + static_cast<size_t>(d[i] - '0');
        ++i;
        ++digits;
    }
    return digits == 0 ? n + 1 : i;   // n+1 signals "no number here"
}

/// @brief Everything the two public header parses share. **INTERNAL.**
struct PnmHead {
    size_t width = 0;
    size_t height = 0;
    unsigned maxValue = 0;
    size_t pixelOffset = 0;
    size_t bodyBytes = 0;
    bool valid = false;
};

/// @brief Parses a `P4` or `P5` header. **INTERNAL.**
/// @param magic `'4'` or `'5'`. The two headers differ only in that `P4`, whose
/// pixels are bits, has no maximum-value line.
/// @param requireBody Whether the buffer must also hold the pixels the header
/// describes. False lets a streaming caller parse the header out of the first
/// bytes to arrive and take the pixels later.
inline PnmHead pnmParse(const uint8_t* d, size_t n, char magic, bool requireBody) {
    PnmHead h;
    if (d == nullptr || n < 2 || d[0] != 'P' || d[1] != static_cast<uint8_t>(magic)) return h;
    size_t i = pnmSkip(d, n, 2);
    size_t w = 0, ht = 0, mx = 1;
    i = pnmNumber(d, n, i, w);
    if (i > n) return h;
    i = pnmSkip(d, n, i);
    i = pnmNumber(d, n, i, ht);
    if (i > n) return h;
    if (magic == '5') {
        i = pnmSkip(d, n, i);
        i = pnmNumber(d, n, i, mx);
        if (i > n || mx == 0 || mx > 65535) return h;
    }
    // EXACTLY ONE whitespace byte separates the header from the pixels -- the format
    // says so, and consuming more would eat a pixel whose value happens to be 0x20.
    if (i >= n) return h;
    ++i;

    constexpr size_t kMax = static_cast<size_t>(-1);
    const size_t perPixel = (magic == '5' && mx > 255) ? 2u : 1u;
    if (magic != '4' && w != 0 && perPixel > kMax / w) return h;
    const size_t rowBytes = magic == '4' ? pbmRowBytes(w) : w * perPixel;
    // A header claiming more pixels than a size_t can count is malformed, not large:
    // without this the product wraps and a truncated body passes the size check.
    if (rowBytes != 0 && ht > kMax / rowBytes) return h;
    h.bodyBytes = rowBytes * ht;
    if (requireBody && n - i < h.bodyBytes) return h;

    h.width = w;
    h.height = ht;
    h.maxValue = static_cast<unsigned>(mx);
    h.pixelOffset = i;
    h.valid = true;
    return h;
}

/// @brief Unpacks a `P4` BODY -- MSB-first bytes, rows padded to a byte -- into
/// bits. **INTERNAL.**
/// @note The body layout exists in exactly one place, here. `readPbm` consumes it
/// with a header in front; io/sequence.hpp's packed frames are the same bytes
/// with no header at all. A second copy of this loop would be the layout
/// defined twice, and the copy that drifts reads a plausible image wrongly.
/// @note `dst`'s dimensions are the caller's promise; `body` must hold
/// `pbmRowBytes(width) * height` bytes. `dst`'s padding bits are zero on
/// return -- the file may carry anything in ITS row padding, binCV may not.
template <typename WordType>
inline void readP4Body(const uint8_t* body, BinMatView<WordType> dst) {
    constexpr size_t kWordBits = BinMatView<WordType>::WordBits;
    const size_t rowBytes = pbmRowBytes(dst.width);
    const size_t words = minRowWords<WordType>(dst.width);
    for (size_t y = 0; y < dst.height; ++y) {
        WordType* out = dst.row(y);
        for (size_t i = 0; i < words; ++i) out[i] = 0;
        const uint8_t* in = body + y * rowBytes;
        for (size_t j = 0; j < rowBytes; ++j) {
            const size_t x0 = j * 8;
            uint8_t b = reverseByte(in[j]);
            if (x0 + 8 > dst.width) {
                b = static_cast<uint8_t>(b & ((1u << (dst.width - x0)) - 1u));
            }
            const WordType bits = static_cast<WordType>(static_cast<WordType>(b)
                                                        << (x0 % kWordBits));
            out[x0 / kWordBits] = static_cast<WordType>(out[x0 / kWordBits] | bits);
        }
    }
}

} // namespace impl

/// @brief Parses a binary PGM (`P5`) header. **API TIER 3.**
/// @note `P5` only. `P2` is ASCII pixels and exists mostly in tutorials; supporting it
/// would double the parser to read images nobody produces.
/// @note Never allocates and never throws. A malformed buffer returns `valid == false`
/// rather than reporting an error some other way -- this is core, and core has
/// neither exceptions nor an error channel.
inline PgmHeader readPgmHeader(const uint8_t* data, size_t size) {
    const impl::PnmHead p = impl::pnmParse(data, size, '5', true);
    PgmHeader h;
    h.width = p.width;
    h.height = p.height;
    h.maxValue = p.maxValue;
    h.pixelOffset = p.pixelOffset;
    h.bodyBytes = p.bodyBytes;
    h.valid = p.valid;
    return h;
}

/// @brief The same parse, from a **prefix** of the file. **API TIER 3.**
/// @note **This is what makes a `P5` readable without holding one.** `readPgmHeader`
/// requires the pixels to be present, so a caller taking a frame off a UART or an
/// SD card cannot parse the header until it has buffered the whole 8-bit image --
/// the exact frame binCV exists not to hold. This parses from the first bytes to
/// arrive and reports `pixelOffset` and `bodyBytes`; the caller then hands rows to
/// `packRows` as they come in, and nothing wide is ever allocated. Chunk boundaries
/// cannot change the result, so the streamed image is bit-identical to the
/// whole-buffer one.
/// @note Validates the header only. A buffer holding a good header and no pixels is
/// `valid` here and is not a usable `readPgm` argument.
inline PgmHeader readPgmHeaderFromPrefix(const uint8_t* data, size_t size) {
    const impl::PnmHead p = impl::pnmParse(data, size, '5', false);
    PgmHeader h;
    h.width = p.width;
    h.height = p.height;
    h.maxValue = p.maxValue;
    h.pixelOffset = p.pixelOffset;
    h.bodyBytes = p.bodyBytes;
    h.valid = p.valid;
    return h;
}

/// @brief Parses a binary PBM (`P4`) header. **API TIER 3.**
/// @note `P4` only, for the same reason `readPgmHeader` takes `P5` only: `P1` is
/// ASCII pixels and exists mostly in tutorials.
/// @note Never allocates and never throws; a malformed buffer returns
/// `valid == false`.
inline PbmHeader readPbmHeader(const uint8_t* data, size_t size) {
    const impl::PnmHead p = impl::pnmParse(data, size, '4', true);
    PbmHeader h;
    h.width = p.width;
    h.height = p.height;
    h.pixelOffset = p.pixelOffset;
    h.bodyBytes = p.bodyBytes;
    h.valid = p.valid;
    return h;
}

/// @brief Reads a binary PGM straight into bits, under a `PackRule`. **API TIER 3.**
/// @return False if the buffer is not a usable `P5`, or `dst` is the wrong size.
/// @note **8-bit maxima only.** A 16-bit PGM stores big-endian samples, which is a
/// byte order binCV would have to swap; `readPgmHeader` reports `maxValue` so a
/// caller can detect and reject one rather than being handed silent nonsense.
/// @note The pixels never become an 8-bit image inside binCV -- this packs from the
/// file's own buffer.
/// @note **The whole file must be addressable**, because a `P5` body is a byte per
/// pixel and this reads all of it. Out of memory-mapped flash that costs no RAM.
/// Off a UART or an SD card, pair `readPgmHeaderFromPrefix` with `packRows` instead
/// and the frame is never materialized.
template <PackRule R, typename WordType>
inline bool readPgm(const uint8_t* data, size_t size, BinMatView<WordType> dst,
                    uint8_t t = 0) {
    const PgmHeader h = readPgmHeader(data, size);
    if (!h.valid || h.maxValue > 255) return false;
    if (h.width != dst.width || h.height != dst.height) return false;
    packBits<R, uint8_t, WordType>(data + h.pixelOffset, h.width, h.height, h.width, dst, t);
    return true;
}

/// @brief Reads a binary PBM (`P4`) into a bit matrix. **API TIER 3.**
/// @return False if the buffer is not a usable `P4`, or `dst` is the wrong size.
///
/// @note **No `PackRule` and no threshold, because `P4` pixels are already bits.**
/// That is what makes this the cheap way to get a known image onto a small target:
/// the file is the size of the matrix, so unlike `readPgm` there is no wide
/// intermediate at any point, and no whole-frame buffer to find.
/// @note **`P4` sets a bit for BLACK**, which is the format's convention and the
/// opposite of `writePgm`'s default mapping of a set bit to white. `writePbm` and
/// this agree with each other, so a round trip is exact; a viewer simply shows set
/// pixels dark. Pass `onValue = 0, zeroValue = 255` to `writePgm` if the two need
/// to look alike.
/// @note `dst`'s padding bits are zero on return. The format calls a row's trailing
/// bits padding and ignores them, so a file may carry anything there; binCV may
/// not, since word-wise reductions would over-count.
template <typename WordType>
inline bool readPbm(const uint8_t* data, size_t size, BinMatView<WordType> dst) {
    const PbmHeader h = readPbmHeader(data, size);
    if (!h.valid) return false;
    if (h.width != dst.width || h.height != dst.height) return false;
    if (dst.width == 0 || dst.height == 0) return true;
    if (dst.ptr == nullptr) return false;

    impl::readP4Body<WordType>(data + h.pixelOffset, dst);
    return true;
}

/// @brief Writes a binary image as a binary PBM (`P4`) to a caller-supplied buffer.
/// **API TIER 3.**
/// @return Bytes written, or the bytes REQUIRED if `cap` is too small (and nothing is
/// written). Call once with `cap == 0` to size the buffer.
///
/// @note **Prefer this to `writePgm` for looking at a binary image.** P4 stores one bit
/// per pixel, which is binCV's own layout, so the file is the size of the matrix:
/// 45,131 bytes for a 752x480 frame against `writePgm`'s 360,975. That 8x buys
/// nothing but the expansion to a byte per pixel, and it is spent on the target
/// where buffers are scarcest, for the one use -- looking at the output -- that
/// justifies carrying a format at all. `writePgm` stays for a reader that wants
/// grey levels, or for a tool that only speaks PGM.
/// @note The two formats differ only in bit order. binCV puts pixel `x` at bit
/// `x % WordBits`, least significant first; P4 puts a row's leftmost pixel at the
/// most significant bit of its first byte. `WordBits` is a multiple of eight and a
/// row starts at bit zero, so a byte's eight pixels never straddle two words, and
/// they are extracted by shifting a `WordType` rather than aliasing its bytes --
/// which is why this does not depend on the machine's endianness.
/// @note **It is SLOWER than `writePgm`, and that is the trade being made.** Measured
/// at 752x480 by `benchmark/untimed_ops_benchmark`: an eighth of the buffer for
/// roughly twice the time on an x86 host, because a byte-at-a-time bit reversal has
/// nothing like `unpackTo8Bit`'s bulk expansion behind it. Both run once per file and
/// neither is on a per-frame path, so the buffer is the figure that matters and
/// memory wins.
/// @note **`P4` sets a bit for BLACK**, which is the format's convention and the
/// opposite of `writePgm`'s default, where a set bit becomes white. There
/// is no `onValue` here to change it with -- inverting would mean the file is no
/// longer the matrix, which is the whole reason to use `P4`. `readPbm` agrees, so a
/// round trip is exact and a viewer simply shows set pixels dark; pass
/// `onValue = 0, zeroValue = 255` to `writePgm` if the two need to look alike.
/// @note Padding bits past `width` are zero in a binCV row and are written as zero,
/// which is what P4 asks for in its own row padding.
template <typename WordType>
inline size_t writePbm(BinMatConstView<WordType> src, uint8_t* out, size_t cap) {
    uint8_t header[32];
    // CLAMPED BEFORE IT REACHES `need`, AND THAT ORDER IS LOAD-BEARING. `pnmHeaderBytes`
    // cannot exceed the buffer it is given, but the compiler only knows that if it
    // inlines the whole emitter; a shared out-of-line one leaves the length opaque, so
    // `cap < need` stops being provable, the early return stops looking taken, and
    // -Warray-bounds reports the vector store below as overrunning a short `out`.
    // Bounding here states the fact once and keeps it through the arithmetic.
    const size_t raw = impl::pnmHeaderBytes('4', src.width, src.height, header, sizeof(header));
    const size_t headerBytes = raw < sizeof(header) ? raw : sizeof(header);
    const size_t rowBytes = impl::pbmRowBytes(src.width);
    const size_t need = headerBytes + rowBytes * src.height;
    if (out == nullptr || cap < need) return need;
    for (size_t i = 0; i < headerBytes; ++i) out[i] = header[i];
    if (src.width == 0 || src.height == 0) return need;

    constexpr size_t kWordBits = BinMatConstView<WordType>::WordBits;
    for (size_t y = 0; y < src.height; ++y) {
        const WordType* in = src.row(y);
        uint8_t* o = out + headerBytes + y * rowBytes;
        for (size_t j = 0; j < rowBytes; ++j) {
            const size_t x0 = j * 8;
            const uint8_t lsbFirst =
                static_cast<uint8_t>((in[x0 / kWordBits] >> (x0 % kWordBits)) & 0xFFu);
            o[j] = impl::reverseByte(lsbFirst);
        }
    }
    return need;
}

/// @brief Writes a binary image as a binary PGM (`P5`) to a caller-supplied buffer.
/// **API TIER 3.**
/// @return Bytes written, or the bytes REQUIRED if `cap` is too small (and nothing is
/// written). Call once with `cap == 0` to size the buffer.
/// @note **Looking at what binCV produced on a target with no OpenCV**, and debugging
/// a pipeline you cannot see is not debugging. PNM is chosen because it is the only
/// image format whose encoder is a header and a copy -- binCV carries no real codec,
/// on any target, because nothing on a caller's path decodes anything.
/// @note **`writePbm` is the smaller way to do this** and is usually the one to reach
/// for: it emits one bit per pixel rather than one byte, so it needs an eighth of the
/// buffer. Use `writePgm` when `onValue`/`zeroValue` matter or a tool only reads PGM.
/// @note Takes a buffer rather than a path: `bincv_core` does no file I/O, has no
/// allocator and builds without exceptions. Where the bytes go is the caller's.
template <typename WordType>
inline size_t writePgm(BinMatConstView<WordType> src, uint8_t* out, size_t cap,
                       uint8_t onValue = 255, uint8_t zeroValue = 0) {
    // "P5\n<w> <h>\n255\n", built here rather than through `impl::pnmHeaderBytes`, and
    // NOT because of <cstdio> -- that is why it is built by hand at all, since a
    // freestanding target reliably lacks it. It is built INLINE because the length has
    // to stay transparent to the optimizer: routed through a shared out-of-line emitter,
    // `h` goes opaque, `cap < need` stops being provable, and -Warray-bounds reports
    // unpackTo8Bit's aarch64 vector store as overrunning a short `out` -- on the
    // aarch64 -fno-exceptions build only, while every x86 configuration stays green.
    uint8_t header[32];
    size_t h = 0;
    auto put = [&](char c) { if (h < sizeof(header)) header[h++] = static_cast<uint8_t>(c); };
    auto putNum = [&](size_t v) {
        char tmp[24];
        size_t n = 0;
        if (v == 0) tmp[n++] = '0';
        while (v > 0) { tmp[n++] = static_cast<char>('0' + (v % 10)); v /= 10; }
        while (n > 0) put(tmp[--n]);
    };
    put('P'); put('5'); put('\n');
    putNum(src.width); put(' '); putNum(src.height); put('\n');
    putNum(255); put('\n');

    const size_t need = h + src.width * src.height;
    if (out == nullptr || cap < need) return need;
    // `h` is bounded by `header`'s extent by construction (`put` refuses past it),
    // but saying so explicitly is what lets the compiler prove the copy is in range --
    // without it, -Warray-bounds cannot see past the early return and the gate is red.
    const size_t headerBytes = h < sizeof(header) ? h : sizeof(header);
    for (size_t i = 0; i < headerBytes; ++i) out[i] = header[i];
    unpackTo8Bit<WordType>(src, out + headerBytes, src.width, onValue, zeroValue);
    return need;
}

} // inline namespace BINCV_ABI_NAMESPACE
} // namespace bincv
