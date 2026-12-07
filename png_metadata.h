// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// png_metadata.h -- Zero-dependency PNG metadata writer (EXIF, XMP/IPTC, tEXt)
// for Mandelbrot Explorer.
//
// Injects standard ancillary chunks immediately after IHDR (before IDAT) into
// the PNG buffer produced by stbi_write_png_to_mem():
//   - eXIf : Little-endian TIFF/EXIF payload (ImageDescription, Software,
//            DateTime, DateTimeOriginal, DateTimeDigitized, OffsetTime*,
//            and UserComment containing lossless JSON parameters)
//   - iTXt : Adobe XMP / IPTC Core packet ("XML:com.adobe.xmp") with dc:title,
//            dc:description, dc:subject (keywords), photoshop:Headline,
//            xmp:CreatorTool, xmp:CreateDate, exif:UserComment, and a custom
//            mandelbrot: namespace preserving exact double-double coordinates
//   - tEXt : Native PNG text chunks (Title, Description, Software,
//            Creation Time, Comment)
#pragma once

#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mandel.h"

struct ExportMetadata {
    View         view;
    RenderParams params;
    bool         autoIter;
    SYSTEMTIME   localTime;
};

namespace png_meta {

inline uint32_t crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        initialized = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

inline void appendBE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 8)  & 0xFFu));
    out.push_back((uint8_t)(v & 0xFFu));
}

inline void appendLE16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
}

inline void appendLE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8)  & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}

inline void patchLE32(std::vector<uint8_t>& out, size_t pos, uint32_t v) {
    out[pos + 0] = (uint8_t)(v & 0xFFu);
    out[pos + 1] = (uint8_t)((v >> 8)  & 0xFFu);
    out[pos + 2] = (uint8_t)((v >> 16) & 0xFFu);
    out[pos + 3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline void appendChunk(std::vector<uint8_t>& out, const char type[4],
                        const uint8_t* data, size_t len) {
    appendBE32(out, (uint32_t)len);
    size_t typeStart = out.size();
    out.insert(out.end(), (const uint8_t*)type, (const uint8_t*)type + 4);
    if (len > 0) {
        out.insert(out.end(), data, data + len);
    }
    uint32_t crc = crc32(out.data() + typeStart, 4 + len);
    appendBE32(out, crc);
}

inline void appendTextChunk(std::vector<uint8_t>& out, const char* keyword,
                            const std::string& text) {
    std::vector<uint8_t> payload;
    size_t kwLen = strlen(keyword);
    payload.reserve(kwLen + 1 + text.size());
    payload.insert(payload.end(), (const uint8_t*)keyword, (const uint8_t*)keyword + kwLen);
    payload.push_back(0);
    payload.insert(payload.end(), text.begin(), text.end());
    appendChunk(out, "tEXt", payload.data(), payload.size());
}

inline void appendXmpChunk(std::vector<uint8_t>& out, const std::string& xmpXml) {
    static const char kKeyword[] = "XML:com.adobe.xmp";
    std::vector<uint8_t> payload;
    payload.reserve(sizeof(kKeyword) + 4 + xmpXml.size());
    payload.insert(payload.end(), (const uint8_t*)kKeyword,
                   (const uint8_t*)kKeyword + sizeof(kKeyword) - 1);
    payload.push_back(0);  // keyword NUL terminator
    payload.push_back(0);  // compression flag = 0 (uncompressed, per XMP spec)
    payload.push_back(0);  // compression method = 0
    payload.push_back(0);  // empty language tag
    payload.push_back(0);  // empty translated keyword
    payload.insert(payload.end(), xmpXml.begin(), xmpXml.end());
    appendChunk(out, "iTXt", payload.data(), payload.size());
}

inline std::string cleanPaletteName(int palette) {
    if (palette < 0 || palette >= PALETTE_COUNT) palette = 0;
    const char* raw = kPaletteNames[palette];
    if (raw[0] == '[') {
        const char* end = strstr(raw, "] ");
        if (end) return std::string(end + 2);
    }
    return std::string(raw);
}

inline double normalizeZero(double v) {
    return (v == 0.0) ? 0.0 : v;
}

inline std::string fmtDouble(double v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.17g", normalizeZero(v));
    return std::string(buf);
}

inline std::string fmtFloat(float v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.6g", (double)(v == 0.0f ? 0.0f : v));
    return std::string(buf);
}

inline std::string fmtZoomShort(double zoomLevel) {
    char buf[64];
    if (zoomLevel >= 1e6)
        snprintf(buf, sizeof(buf), "%.3ex", zoomLevel);
    else
        snprintf(buf, sizeof(buf), "%.3fx", zoomLevel);
    return std::string(buf);
}

inline std::string fmtCenterHuman(const View& view) {
    double re = normalizeZero(view.cx.hi + view.cx.lo);
    double im = normalizeZero(view.cy.hi + view.cy.lo);
    char buf[128];
    if (im < 0.0)
        snprintf(buf, sizeof(buf), "%.17g - %.17gi", re, -im);
    else
        snprintf(buf, sizeof(buf), "%.17g + %.17gi", re, im);
    return std::string(buf);
}

inline std::string formatTzOffset() {
    TIME_ZONE_INFORMATION tzi{};
    DWORD tzId = GetTimeZoneInformation(&tzi);
    LONG biasMin = tzi.Bias;
    if (tzId == TIME_ZONE_ID_DAYLIGHT)      biasMin += tzi.DaylightBias;
    else if (tzId == TIME_ZONE_ID_STANDARD) biasMin += tzi.StandardBias;
    // Windows Bias satisfies UTC = local + Bias, so ISO-8601 offset = -Bias.
    int offsetMin = -(int)biasMin;
    char sign = (offsetMin < 0) ? '-' : '+';
    int absMin = (offsetMin < 0) ? -offsetMin : offsetMin;
    char buf[16];
    snprintf(buf, sizeof(buf), "%c%02d:%02d", sign, absMin / 60, absMin % 60);
    return std::string(buf);
}

inline std::string xmlEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
        case '&':  out += "&amp;";  break;
        case '<':  out += "&lt;";   break;
        case '>':  out += "&gt;";   break;
        case '"':  out += "&quot;"; break;
        case '\'': out += "&apos;"; break;
        default:   out.push_back(c); break;
        }
    }
    return out;
}

inline std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
        case '\\': out += "\\\\"; break;
        case '"':  out += "\\\""; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char hex[8];
                snprintf(hex, sizeof(hex), "\\u%04x", (unsigned)c);
                out += hex;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    return out;
}

struct TiffEntry {
    uint16_t tag;
    uint16_t type;    // 2=ASCII, 4=LONG, 7=UNDEFINED
    uint32_t count;
    std::vector<uint8_t> data;
};

inline TiffEntry makeAsciiEntry(uint16_t tag, const std::string& s) {
    TiffEntry e{};
    e.tag = tag;
    e.type = 2;
    e.count = (uint32_t)(s.size() + 1);
    e.data.assign(s.begin(), s.end());
    e.data.push_back(0);
    return e;
}

inline TiffEntry makeUndefEntry(uint16_t tag, const uint8_t* bytes, size_t len) {
    TiffEntry e{};
    e.tag = tag;
    e.type = 7;
    e.count = (uint32_t)len;
    e.data.assign(bytes, bytes + len);
    return e;
}

inline TiffEntry makeLongEntry(uint16_t tag, uint32_t val) {
    TiffEntry e{};
    e.tag = tag;
    e.type = 4;
    e.count = 1;
    appendLE32(e.data, val);
    return e;
}

// Windows XP* EXIF tags (e.g. XPSubject 0x9C9F) use TIFF BYTE (type 1)
// containing a NUL-terminated UTF-16LE string.
inline TiffEntry makeXpUtf16Entry(uint16_t tag, const std::string& utf8) {
    TiffEntry e{};
    e.tag = tag;
    e.type = 1;  // BYTE
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
        std::vector<wchar_t> wbuf((size_t)wlen);
        MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, wbuf.data(), wlen);
        e.data.reserve((size_t)wlen * 2);
        for (int i = 0; i < wlen; ++i) {
            uint16_t ch = (uint16_t)wbuf[i];
            e.data.push_back((uint8_t)(ch & 0xFFu));
            e.data.push_back((uint8_t)((ch >> 8) & 0xFFu));
        }
    } else {
        e.data.push_back(0);
        e.data.push_back(0);
    }
    e.count = (uint32_t)e.data.size();
    return e;
}

// Writes an IFD at the end of `out` (offsets relative to byte 0 of `out`).
// If `patchTag` != 0, stores the byte offset of that entry's 4-byte value field
// into `*patchPosOut` so the caller can backfill a sub-IFD pointer.
inline void writeIfd(std::vector<uint8_t>& out, const std::vector<TiffEntry>& entries,
                     uint16_t patchTag = 0, size_t* patchPosOut = nullptr) {
    size_t ifdStart = out.size();
    appendLE16(out, (uint16_t)entries.size());

    std::vector<size_t> offsetPatchPos(entries.size(), 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        const TiffEntry& e = entries[i];
        appendLE16(out, e.tag);
        appendLE16(out, e.type);
        appendLE32(out, e.count);
        size_t valPos = out.size();
        if (patchTag != 0 && e.tag == patchTag && patchPosOut) {
            *patchPosOut = valPos;
        }
        if (e.data.size() <= 4) {
            for (size_t b = 0; b < 4; ++b) {
                out.push_back(b < e.data.size() ? e.data[b] : 0);
            }
        } else {
            offsetPatchPos[i] = valPos;
            appendLE32(out, 0);  // backfilled below
        }
    }
    appendLE32(out, 0);  // next IFD offset = 0

    for (size_t i = 0; i < entries.size(); ++i) {
        if (offsetPatchPos[i] != 0) {
            if (out.size() & 1u) out.push_back(0);  // 2-byte align per TIFF spec
            patchLE32(out, offsetPatchPos[i], (uint32_t)out.size());
            out.insert(out.end(), entries[i].data.begin(), entries[i].data.end());
        }
    }
    (void)ifdStart;
}

inline std::vector<uint8_t> buildExifPayload(const std::string& description,
                                             const std::string& exifDateTime,
                                             const std::string& tzOffset,
                                             const std::string& userCommentAscii) {
    std::vector<uint8_t> tiff;
    tiff.reserve(512 + description.size() + userCommentAscii.size());

    // Little-endian TIFF header (PNG eXIf starts directly here, no "Exif\0\0").
    tiff.push_back('I');
    tiff.push_back('I');
    appendLE16(tiff, 42);
    appendLE32(tiff, 8);  // IFD0 at byte 8

    // IFD0 entries in strictly ascending tag order.
    std::vector<TiffEntry> ifd0;
    ifd0.push_back(makeAsciiEntry(0x010E, description));          // ImageDescription
    ifd0.push_back(makeAsciiEntry(0x0131, "Mandelbrot Explorer"));// Software
    ifd0.push_back(makeAsciiEntry(0x0132, exifDateTime));         // DateTime
    ifd0.push_back(makeLongEntry(0x8769, 0));                     // ExifIFDPointer (patched)
    ifd0.push_back(makeXpUtf16Entry(0x9C9F, description));        // XPSubject (Windows Explorer)

    size_t exifPtrPos = 0;
    writeIfd(tiff, ifd0, 0x8769, &exifPtrPos);

    if (tiff.size() & 1u) tiff.push_back(0);
    patchLE32(tiff, exifPtrPos, (uint32_t)tiff.size());

    // EXIF UserComment requires an 8-byte character code prefix ("ASCII\0\0\0").
    std::vector<uint8_t> uc;
    uc.reserve(8 + userCommentAscii.size());
    static const uint8_t kAsciiPrefix[8] = { 'A', 'S', 'C', 'I', 'I', 0, 0, 0 };
    uc.insert(uc.end(), kAsciiPrefix, kAsciiPrefix + 8);
    uc.insert(uc.end(), userCommentAscii.begin(), userCommentAscii.end());

    // ExifIFD entries in strictly ascending tag order.
    static const uint8_t kExifVer[4] = { '0', '2', '3', '2' };
    std::vector<TiffEntry> exifIfd;
    exifIfd.push_back(makeUndefEntry(0x9000, kExifVer, 4));       // ExifVersion 2.32
    exifIfd.push_back(makeAsciiEntry(0x9003, exifDateTime));      // DateTimeOriginal
    exifIfd.push_back(makeAsciiEntry(0x9004, exifDateTime));      // DateTimeDigitized
    exifIfd.push_back(makeAsciiEntry(0x9010, tzOffset));          // OffsetTime
    exifIfd.push_back(makeAsciiEntry(0x9011, tzOffset));          // OffsetTimeOriginal
    exifIfd.push_back(makeUndefEntry(0x9286, uc.data(), uc.size())); // UserComment

    writeIfd(tiff, exifIfd);
    return tiff;
}

inline std::string cleanFormulaName(int formula, int power, bool julia, float juliaBlend = 0.0f) {
    if (formula < 0 || formula >= FORMULA_COUNT) formula = FORMULA_MANDELBROT;
    if (power < POWER_MIN) power = POWER_MIN;
    if (power > POWER_MAX) power = POWER_MAX;
    std::string base;
    if (formula == FORMULA_MANDELBROT) {
        base = (power == 2) ? "Mandelbrot" : ("Multibrot (z^" + std::to_string(power) + ")");
    } else if (formula == FORMULA_TRICORN) {
        base = (power == 2) ? "Tricorn" : ("Tricorn (conj(z)^" + std::to_string(power) + ")");
    } else {
        base = (power == 2) ? "Burning Ship" : ("Burning Ship (d=" + std::to_string(power) + ")");
    }
    float jb = (julia && juliaBlend <= 0.0f) ? 1.0f : juliaBlend;
    if (jb >= 0.999f) base += " Julia";
    else if (jb > 0.001f) base += " 4D Slice";
    return base;
}

inline std::string fmtComplexHuman(double re, double im) {
    re = normalizeZero(re);
    im = normalizeZero(im);
    char buf[128];
    if (im < 0.0)
        snprintf(buf, sizeof(buf), "%.17g - %.17gi", re, -im);
    else
        snprintf(buf, sizeof(buf), "%.17g + %.17gi", re, im);
    return std::string(buf);
}

inline std::vector<uint8_t> buildMetadataChunks(const ExportMetadata& meta) {
    double width = (meta.view.width > 0.0) ? meta.view.width : 3.5;
    double zoomLevel = 3.5 / width;

    int formulaIdx = (meta.params.formula >= 0 && meta.params.formula < FORMULA_COUNT)
                         ? meta.params.formula : FORMULA_MANDELBROT;
    int powerVal   = (meta.params.power >= POWER_MIN && meta.params.power <= POWER_MAX)
                         ? meta.params.power : 2;
    float jbEff = (meta.params.julia && meta.params.juliaBlend <= 0.0f) ? 1.0f : meta.params.juliaBlend;
    std::string formulaId    = kFormulaIds[formulaIdx];
    std::string formulaHuman = cleanFormulaName(formulaIdx, powerVal, meta.params.julia, jbEff);
    std::string paletteName  = cleanPaletteName(meta.params.palette);
    bool hasPalBlend = (meta.params.paletteBlend > 0.0f && meta.params.paletteBlend < 1.0f &&
                        meta.params.paletteB >= 0 && meta.params.paletteB < PALETTE_COUNT &&
                        meta.params.paletteB != meta.params.palette);
    std::string paletteBName = hasPalBlend ? cleanPaletteName(meta.params.paletteB) : "";
    std::string zoomShort    = fmtZoomShort(zoomLevel);
    std::string centerHuman  = fmtCenterHuman(meta.view);
    std::string precision    = meta.params.useDD ? "double-double" : "double";
    std::string precHuman    = meta.params.useDD ? "double-double (128-bit)" : "double (64-bit)";
    std::string tzOffset     = formatTzOffset();

    char exifDateBuf[32];
    snprintf(exifDateBuf, sizeof(exifDateBuf), "%04u:%02u:%02u %02u:%02u:%02u",
             meta.localTime.wYear, meta.localTime.wMonth, meta.localTime.wDay,
             meta.localTime.wHour, meta.localTime.wMinute, meta.localTime.wSecond);
    std::string exifDateTime(exifDateBuf);

    char isoDateBuf[48];
    snprintf(isoDateBuf, sizeof(isoDateBuf), "%04u-%02u-%02uT%02u:%02u:%02u%s",
             meta.localTime.wYear, meta.localTime.wMonth, meta.localTime.wDay,
             meta.localTime.wHour, meta.localTime.wMinute, meta.localTime.wSecond,
             tzOffset.c_str());
    std::string isoDateTime(isoDateBuf);

    std::string title = formulaHuman + " (" + zoomShort + ")";

    std::string description =
        "Formula: " + formulaHuman +
        (meta.params.julia ? (" | Julia c: " + fmtComplexHuman(meta.params.juliaRe, meta.params.juliaIm)) : "") +
        " | Center: " + centerHuman +
        " | Zoom: " + zoomShort +
        " | Width: " + fmtDouble(width) +
        " | Iterations: " + std::to_string(meta.params.maxIter) +
        (meta.autoIter ? " (auto)" : " (manual)") +
        " | Palette: " + paletteName +
        " | Precision: " + precHuman;

    std::string reStr   = fmtDouble(meta.view.cx.hi + meta.view.cx.lo);
    std::string imStr   = fmtDouble(meta.view.cy.hi + meta.view.cy.lo);
    std::string reHiStr = fmtDouble(meta.view.cx.hi);
    std::string reLoStr = fmtDouble(meta.view.cx.lo);
    std::string imHiStr = fmtDouble(meta.view.cy.hi);
    std::string imLoStr = fmtDouble(meta.view.cy.lo);
    std::string wStr    = fmtDouble(width);
    std::string zStr    = fmtDouble(zoomLevel);
    double angleDeg     = normalizeZero(meta.view.angle * (180.0 / 3.14159265358979323846));
    std::string angStr  = fmtDouble(angleDeg);
    std::string denStr  = fmtFloat(meta.params.colorDensity);
    std::string phStr   = fmtFloat(meta.params.colorPhase);
    std::string lazStr  = fmtFloat(meta.params.lightElevation > 0.0f ? meta.params.lightAzimuth : DEFAULT_LIGHT_AZIMUTH);
    std::string lelStr  = fmtFloat(meta.params.lightElevation > 0.0f ? meta.params.lightElevation : DEFAULT_LIGHT_ELEVATION);
    std::string jReStr  = fmtDouble(meta.params.juliaRe);
    std::string jImStr  = fmtDouble(meta.params.juliaIm);
    std::string jbStr   = fmtFloat(jbEff);

    if (fabs(angleDeg) > 1e-6) {
        description += " | Angle: " + angStr + " deg";
    }

    std::string json =
        "{\"app\":\"Mandelbrot Explorer\""
        ",\"formula\":\"" + jsonEscape(formulaId) + "\""
        ",\"power\":" + std::to_string(powerVal) +
        ",\"julia\":" + (jbEff > 0.0f ? "true" : "false") +
        ",\"julia_blend\":" + jbStr +
        ",\"julia_re\":" + jReStr +
        ",\"julia_im\":" + jImStr +
        ",\"center_re\":" + reStr +
        ",\"center_im\":" + imStr +
        ",\"center_re_hi\":" + reHiStr +
        ",\"center_re_lo\":" + reLoStr +
        ",\"center_im_hi\":" + imHiStr +
        ",\"center_im_lo\":" + imLoStr +
        ",\"width\":" + wStr +
        ",\"zoom\":" + zStr +
        ",\"angle_deg\":" + angStr +
        ",\"iterations\":" + std::to_string(meta.params.maxIter) +
        ",\"auto_iterations\":" + (meta.autoIter ? "true" : "false") +
        ",\"precision\":\"" + precision + "\""
        ",\"palette_index\":" + std::to_string(meta.params.palette) +
        ",\"palette\":\"" + jsonEscape(paletteName) + "\"" +
        (hasPalBlend ? (",\"palette_b_index\":" + std::to_string(meta.params.paletteB) +
                        ",\"palette_b\":\"" + jsonEscape(paletteBName) + "\"" +
                        ",\"palette_blend\":" + fmtFloat(meta.params.paletteBlend)) : "") +
        ",\"log_color\":" + (meta.params.logColor ? "true" : "false") +
        ",\"color_density\":" + denStr +
        ",\"color_phase\":" + phStr +
        ",\"shading_3d\":" + (meta.params.shading3D ? "true" : "false") +
        ",\"light_azimuth_deg\":" + lazStr +
        ",\"light_elevation_deg\":" + lelStr +
        ",\"antialias_2x2\":" + (meta.params.antialias ? "true" : "false") +
        "}";

    std::string xmp =
        "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n"
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n"
        " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
        "  <rdf:Description rdf:about=\"\"\n"
        "   xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n"
        "   xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n"
        "   xmlns:photoshop=\"http://ns.adobe.com/photoshop/1.0/\"\n"
        "   xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"\n"
        "   xmlns:mandelbrot=\"https://mandelbrot-explorer.local/ns/1.0/\">\n"
        "   <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">" + xmlEscape(title) + "</rdf:li></rdf:Alt></dc:title>\n"
        "   <dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">" + xmlEscape(description) + "</rdf:li></rdf:Alt></dc:description>\n"
        "   <dc:subject><rdf:Bag>\n"
        "    <rdf:li>" + xmlEscape(formulaHuman) + "</rdf:li>\n"
        "    <rdf:li>Fractal</rdf:li>\n"
        "    <rdf:li>" + xmlEscape(paletteName) + "</rdf:li>\n"
        "   </rdf:Bag></dc:subject>\n"
        "   <photoshop:Headline>" + xmlEscape(title) + "</photoshop:Headline>\n"
        "   <xmp:CreatorTool>Mandelbrot Explorer</xmp:CreatorTool>\n"
        "   <xmp:CreateDate>" + xmlEscape(isoDateTime) + "</xmp:CreateDate>\n"
        "   <exif:UserComment><rdf:Alt><rdf:li xml:lang=\"x-default\">" + xmlEscape(json) + "</rdf:li></rdf:Alt></exif:UserComment>\n"
        "   <mandelbrot:formula>" + xmlEscape(formulaId) + "</mandelbrot:formula>\n"
        "   <mandelbrot:power>" + std::to_string(powerVal) + "</mandelbrot:power>\n"
        "   <mandelbrot:julia>" + std::string(jbEff > 0.0f ? "true" : "false") + "</mandelbrot:julia>\n"
        "   <mandelbrot:juliaBlend>" + jbStr + "</mandelbrot:juliaBlend>\n"
        "   <mandelbrot:juliaRe>" + jReStr + "</mandelbrot:juliaRe>\n"
        "   <mandelbrot:juliaIm>" + jImStr + "</mandelbrot:juliaIm>\n"
        "   <mandelbrot:centerRe>" + reStr + "</mandelbrot:centerRe>\n"
        "   <mandelbrot:centerIm>" + imStr + "</mandelbrot:centerIm>\n"
        "   <mandelbrot:centerReHi>" + reHiStr + "</mandelbrot:centerReHi>\n"
        "   <mandelbrot:centerReLo>" + reLoStr + "</mandelbrot:centerReLo>\n"
        "   <mandelbrot:centerImHi>" + imHiStr + "</mandelbrot:centerImHi>\n"
        "   <mandelbrot:centerImLo>" + imLoStr + "</mandelbrot:centerImLo>\n"
        "   <mandelbrot:width>" + wStr + "</mandelbrot:width>\n"
        "   <mandelbrot:zoom>" + zStr + "</mandelbrot:zoom>\n"
        "   <mandelbrot:angleDeg>" + angStr + "</mandelbrot:angleDeg>\n"
        "   <mandelbrot:iterations>" + std::to_string(meta.params.maxIter) + "</mandelbrot:iterations>\n"
        "   <mandelbrot:autoIterations>" + std::string(meta.autoIter ? "true" : "false") + "</mandelbrot:autoIterations>\n"
        "   <mandelbrot:precision>" + precision + "</mandelbrot:precision>\n"
        "   <mandelbrot:paletteIndex>" + std::to_string(meta.params.palette) + "</mandelbrot:paletteIndex>\n"
        "   <mandelbrot:palette>" + xmlEscape(paletteName) + "</mandelbrot:palette>\n"
        "   <mandelbrot:logColor>" + std::string(meta.params.logColor ? "true" : "false") + "</mandelbrot:logColor>\n"
        "   <mandelbrot:colorDensity>" + denStr + "</mandelbrot:colorDensity>\n"
        "   <mandelbrot:colorPhase>" + phStr + "</mandelbrot:colorPhase>\n"
        "   <mandelbrot:shading3D>" + std::string(meta.params.shading3D ? "true" : "false") + "</mandelbrot:shading3D>\n"
        "   <mandelbrot:lightAzimuthDeg>" + lazStr + "</mandelbrot:lightAzimuthDeg>\n"
        "   <mandelbrot:lightElevationDeg>" + lelStr + "</mandelbrot:lightElevationDeg>\n"
        "   <mandelbrot:antialias>" + std::string(meta.params.antialias ? "true" : "false") + "</mandelbrot:antialias>\n"
        "  </rdf:Description>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        "<?xpacket end=\"w\"?>";

    std::vector<uint8_t> chunks;
    chunks.reserve(4096);

    std::vector<uint8_t> exif = buildExifPayload(description, exifDateTime, tzOffset, json);
    appendChunk(chunks, "eXIf", exif.data(), exif.size());
    appendXmpChunk(chunks, xmp);
    appendTextChunk(chunks, "Title", title);
    appendTextChunk(chunks, "Description", description);
    appendTextChunk(chunks, "Software", "Mandelbrot Explorer");
    appendTextChunk(chunks, "Creation Time", isoDateTime);
    appendTextChunk(chunks, "Comment", json);

    return chunks;
}

inline FILE* openUtf8Write(const char* path) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    if (wlen > 0) {
        std::vector<wchar_t> wpath((size_t)wlen);
        if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen) > 0) {
            return _wfopen(wpath.data(), L"wb");
        }
    }
    return fopen(path, "wb");
}

inline bool writePngWithMetadata(const char* path, const unsigned char* rawPng,
                                 int rawPngLen, const ExportMetadata& meta) {
    static const uint8_t kPngSig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (!rawPng || rawPngLen < 33) return false;
    if (memcmp(rawPng, kPngSig, 8) != 0) return false;
    if (memcmp(rawPng + 12, "IHDR", 4) != 0) return false;

    std::vector<uint8_t> metaChunks = buildMetadataChunks(meta);

    FILE* f = openUtf8Write(path);
    if (!f) return false;

    bool ok = true;
    if (fwrite(rawPng, 1, 33, f) != 33) ok = false;
    if (ok && !metaChunks.empty()) {
        if (fwrite(metaChunks.data(), 1, metaChunks.size(), f) != metaChunks.size()) ok = false;
    }
    size_t tailLen = (size_t)(rawPngLen - 33);
    if (ok && tailLen > 0) {
        if (fwrite(rawPng + 33, 1, tailLen, f) != tailLen) ok = false;
    }
    if (fclose(f) != 0) ok = false;
    return ok;
}

}  // namespace png_meta
