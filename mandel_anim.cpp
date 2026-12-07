// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// mandel_anim.cpp -- Headless CUDA batch animation renderer for Mandelbrot Explorer.
//
// Reuses mandel.h and mandel.cu directly (identical palettes, 3D shading, 2x2 RGSS AA,
// and automatic double / double-double precision switching) with zero Win32/D3D11
// overhead. Reads a JSON frame coordinate index and either pipes raw BGRA frames
// straight into ffmpeg (hevc_nvenc) for MP4 creation, writes sequential PNG frames
// (<prefix>-0001.png), or both.
//
// Performance features:
//   - Double-buffered pinned host memory + background I/O thread so GPU rendering
//     overlaps with ffmpeg piping, QOI caching, and optional PNG encoding.
//   - Automatic half-loop mirror reuse (--mirror-loop, enabled by default when the
//     JSON coordinate index is a symmetric ping-pong loop): renders only the first
//     half (e.g. frames 1..601), caches frames 2..600 losslessly via fast QOI on disk,
//     and streams frames 600..2 in reverse into the same single-pass HEVC NVENC stream.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <atomic>
#include <io.h>
#include <fcntl.h>
#include <direct.h>

#include "mandel.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

static constexpr double DD_WIDTH_THRESHOLD = 5e-11;
static constexpr double DEG_TO_RAD = 3.14159265358979323846 / 180.0;

struct FrameSpec {
    int    index = 0;       // 1-based frame index
    dd     cx    = { -0.75, 0.0 };
    dd     cy    = {  0.0,  0.0 };
    double width = 3.5;
    int    iterations = 0;  // 0 -> use CLI --iterations
    bool   hasPhase = false;
    float  colorPhase = 0.0f;
    bool   hasJuliaC = false;
    double juliaRe = 0.0;
    double juliaIm = 0.0;
    bool   hasJuliaBlend = false;
    float  juliaBlend = 0.0f;
    bool   hasAngle = false;
    double angleRad = 0.0;
    bool   hasLightAz = false;
    float  lightAz = DEFAULT_LIGHT_AZIMUTH;
    bool   hasLightEl = false;
    float  lightEl = DEFAULT_LIGHT_ELEVATION;
    bool   hasPalette = false;
    int    palette = 0;
    bool   hasPaletteB = false;
    int    paletteB = -1;
    bool   hasPaletteBlend = false;
    float  paletteBlend = 0.0f;
    bool   hasDensity = false;
    float  colorDensity = 1.0f;
};

// ---------------------------------------------------------------------------
// Fast lossless QOI RGB codec for disk-backed mirror-loop caching.
// Bit-exact round-trip for B8G8R8X8 (alpha=0xFF) frames, ~25ms at 4K UHD.
// ---------------------------------------------------------------------------
struct QoiRgb { uint8_t r, g, b; };

static inline int qoi_hash(QoiRgb c) {
    return (c.r * 3 + c.g * 5 + c.b * 7 + 255 * 11) & 63;
}

static void qoi_encode_bgra(const uint8_t* bgra, size_t pixelCount, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(pixelCount * 2 + 16);

    // 8-byte header: magic "QOIM" + uint32 pixelCount
    out.push_back('Q'); out.push_back('O'); out.push_back('I'); out.push_back('M');
    uint32_t pc = (uint32_t)pixelCount;
    out.push_back((uint8_t)(pc & 0xFF));
    out.push_back((uint8_t)((pc >> 8) & 0xFF));
    out.push_back((uint8_t)((pc >> 16) & 0xFF));
    out.push_back((uint8_t)((pc >> 24) & 0xFF));

    QoiRgb index[64] = {};
    QoiRgb prev = { 0, 0, 0 };
    int run = 0;

    for (size_t p = 0; p < pixelCount; ++p) {
        QoiRgb cur = { bgra[p * 4 + 2], bgra[p * 4 + 1], bgra[p * 4 + 0] };
        if (cur.r == prev.r && cur.g == prev.g && cur.b == prev.b) {
            run++;
            if (run == 62 || p + 1 == pixelCount) {
                out.push_back((uint8_t)(0xC0 | (run - 1)));
                run = 0;
            }
            continue;
        }
        if (run > 0) {
            out.push_back((uint8_t)(0xC0 | (run - 1)));
            run = 0;
        }
        int h = qoi_hash(cur);
        if (index[h].r == cur.r && index[h].g == cur.g && index[h].b == cur.b) {
            out.push_back((uint8_t)h);
        } else {
            index[h] = cur;
            int8_t vr = (int8_t)(cur.r - prev.r);
            int8_t vg = (int8_t)(cur.g - prev.g);
            int8_t vb = (int8_t)(cur.b - prev.b);
            int8_t vg_r = (int8_t)(vr - vg);
            int8_t vg_b = (int8_t)(vb - vg);
            if (vr >= -2 && vr <= 1 && vg >= -2 && vg <= 1 && vb >= -2 && vb <= 1) {
                out.push_back((uint8_t)(0x40 | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2)));
            } else if (vg >= -32 && vg <= 31 && vg_r >= -8 && vg_r <= 7 && vg_b >= -8 && vg_b <= 7) {
                out.push_back((uint8_t)(0x80 | (vg + 32)));
                out.push_back((uint8_t)(((vg_r + 8) << 4) | (vg_b + 8)));
            } else {
                out.push_back(0xFE);
                out.push_back(cur.r);
                out.push_back(cur.g);
                out.push_back(cur.b);
            }
        }
        prev = cur;
    }
}

static bool qoi_decode_bgra(const uint8_t* data, size_t len, uint8_t* bgra, size_t pixelCount) {
    if (len < 8 || data[0] != 'Q' || data[1] != 'O' || data[2] != 'I' || data[3] != 'M') {
        return false;
    }
    uint32_t storedPc = (uint32_t)data[4] | ((uint32_t)data[5] << 8) |
                        ((uint32_t)data[6] << 16) | ((uint32_t)data[7] << 24);
    if ((size_t)storedPc != pixelCount) return false;

    QoiRgb index[64] = {};
    QoiRgb prev = { 0, 0, 0 };
    size_t pos = 8;
    int run = 0;

    for (size_t p = 0; p < pixelCount; ++p) {
        if (run > 0) {
            run--;
        } else {
            if (pos >= len) return false;
            uint8_t b1 = data[pos++];
            if (b1 == 0xFE) {
                if (pos + 3 > len) return false;
                prev.r = data[pos++];
                prev.g = data[pos++];
                prev.b = data[pos++];
            } else if ((b1 & 0xC0) == 0xC0) {
                run = (b1 & 0x3F); // emit this pixel + `run` more
            } else if ((b1 & 0xC0) == 0x00) {
                prev = index[b1 & 0x3F];
            } else if ((b1 & 0xC0) == 0x40) {
                prev.r = (uint8_t)(prev.r + ((b1 >> 4) & 0x03) - 2);
                prev.g = (uint8_t)(prev.g + ((b1 >> 2) & 0x03) - 2);
                prev.b = (uint8_t)(prev.b + (b1 & 0x03) - 2);
            } else {
                if (pos >= len) return false;
                uint8_t b2 = data[pos++];
                int vg = (b1 & 0x3F) - 32;
                prev.r = (uint8_t)(prev.r + vg - 8 + ((b2 >> 4) & 0x0F));
                prev.g = (uint8_t)(prev.g + vg);
                prev.b = (uint8_t)(prev.b + vg - 8 + (b2 & 0x0F));
            }
            index[qoi_hash(prev)] = prev;
        }
        bgra[p * 4 + 0] = prev.b;
        bgra[p * 4 + 1] = prev.g;
        bgra[p * 4 + 2] = prev.r;
        bgra[p * 4 + 3] = 0xFF;
    }
    return true;
}

static bool writeQoiFile(const char* path, const uint8_t* bgra, size_t pixelCount, std::vector<uint8_t>& scratch) {
    qoi_encode_bgra(bgra, pixelCount, scratch);
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    bool ok = (fwrite(scratch.data(), 1, scratch.size(), f) == scratch.size());
    fclose(f);
    return ok;
}

static bool readQoiFile(const char* path, uint8_t* bgra, size_t pixelCount, std::vector<uint8_t>& scratch) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 8) { fclose(f); return false; }
    scratch.resize((size_t)sz);
    bool ok = (fread(scratch.data(), 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    if (!ok) return false;
    return qoi_decode_bgra(scratch.data(), scratch.size(), bgra, pixelCount);
}

static bool writePngFromBgra(const char* path, const uint8_t* bgra, int width, int height,
                             std::vector<uint8_t>& rgbBuf) {
    size_t pixelCount = (size_t)width * (size_t)height;
    rgbBuf.resize(pixelCount * 3);
    uint8_t* dst = rgbBuf.data();
    for (size_t p = 0; p < pixelCount; ++p) {
        dst[p * 3 + 0] = bgra[p * 4 + 2]; // R
        dst[p * 3 + 1] = bgra[p * 4 + 1]; // G
        dst[p * 3 + 2] = bgra[p * 4 + 0]; // B
    }
    return stbi_write_png(path, width, height, 3, dst, width * 3) != 0;
}

// ---------------------------------------------------------------------------
// JSON loader + symmetry check
// ---------------------------------------------------------------------------
static bool extractJsonNumber(const std::string& obj, const char* key, double& outVal) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = obj.find(pat);
    if (pos == std::string::npos) return false;
    pos = obj.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < obj.size() && (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\r' || obj[pos] == '\n')) pos++;
    const char* start = obj.c_str() + pos;
    char* end = nullptr;
    double v = strtod(start, &end);
    if (end == start) return false;
    outVal = v;
    return true;
}

static bool loadFramesJson(const char* path, std::vector<FrameSpec>& frames, int& defaultFps) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: cannot open frame index '%s'\n", path);
        return false;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string text((size_t)sz, '\0');
    if (sz > 0 && fread(&text[0], 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        fprintf(stderr, "Error: failed reading '%s'\n", path);
        return false;
    }
    fclose(f);

    double fpsVal = 0.0;
    if (extractJsonNumber(text, "default_fps", fpsVal) && fpsVal >= 1.0 && fpsVal <= 240.0) {
        defaultFps = (int)(fpsVal + 0.5);
    }

    size_t framesPos = text.find("\"frames\"");
    if (framesPos == std::string::npos) {
        fprintf(stderr, "Error: 'frames' array not found in '%s'\n", path);
        return false;
    }
    size_t arrStart = text.find('[', framesPos);
    if (arrStart == std::string::npos) {
        fprintf(stderr, "Error: '[' after 'frames' not found in '%s'\n", path);
        return false;
    }

    size_t pos = arrStart + 1;
    int seq = 0;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
               text[pos] == '\r' || text[pos] == '\n' || text[pos] == ',')) {
            pos++;
        }
        if (pos >= text.size() || text[pos] == ']') break;
        if (text[pos] != '{') {
            fprintf(stderr, "Error: expected '{' in frames array at byte %zu\n", pos);
            return false;
        }
        size_t endObj = text.find('}', pos);
        if (endObj == std::string::npos) {
            fprintf(stderr, "Error: unterminated '{' in frames array\n");
            return false;
        }
        std::string obj = text.substr(pos, endObj - pos + 1);
        pos = endObj + 1;

        seq++;
        FrameSpec fs;
        fs.index = seq;
        double v = 0.0;
        if (extractJsonNumber(obj, "index", v)) fs.index = (int)(v + 0.5);

        double cx_hi = 0.0, cx_lo = 0.0, cy_hi = 0.0, cy_lo = 0.0;
        bool hasCx = extractJsonNumber(obj, "cx_hi", cx_hi) || extractJsonNumber(obj, "cx", cx_hi);
        extractJsonNumber(obj, "cx_lo", cx_lo);
        bool hasCy = extractJsonNumber(obj, "cy_hi", cy_hi) || extractJsonNumber(obj, "cy", cy_hi);
        extractJsonNumber(obj, "cy_lo", cy_lo);
        double w = 0.0;
        bool hasW = extractJsonNumber(obj, "width", w);
        if (!hasCx || !hasCy || !hasW || w <= 0.0) {
            fprintf(stderr, "Error: frame %d missing cx/cy/width\n", seq);
            return false;
        }
        fs.cx = { cx_hi, cx_lo };
        fs.cy = { cy_hi, cy_lo };
        fs.width = w;
        if (extractJsonNumber(obj, "iterations", v) && v > 0.0) {
            fs.iterations = (int)(v + 0.5);
        }
        if (extractJsonNumber(obj, "color_phase", v)) {
            fs.hasPhase = true;
            fs.colorPhase = (float)v;
        }
        double jRe = 0.0, jIm = 0.0;
        if (extractJsonNumber(obj, "julia_re", jRe) && extractJsonNumber(obj, "julia_im", jIm)) {
            fs.hasJuliaC = true;
            fs.juliaRe = jRe;
            fs.juliaIm = jIm;
        }
        double jbVal = 0.0;
        if (extractJsonNumber(obj, "julia_blend", jbVal)) {
            if (jbVal < 0.0) jbVal = 0.0;
            if (jbVal > 1.0) jbVal = 1.0;
            fs.hasJuliaBlend = true;
            fs.juliaBlend = (float)jbVal;
        }
        double angVal = 0.0;
        if (extractJsonNumber(obj, "angle_deg", angVal)) {
            fs.hasAngle = true;
            fs.angleRad = angVal * DEG_TO_RAD;
        } else if (extractJsonNumber(obj, "angle_rad", angVal)) {
            fs.hasAngle = true;
            fs.angleRad = angVal;
        }
        double lVal = 0.0;
        if (extractJsonNumber(obj, "light_az", lVal) || extractJsonNumber(obj, "light_azimuth", lVal)) {
            fs.hasLightAz = true;
            fs.lightAz = (float)lVal;
        }
        if (extractJsonNumber(obj, "light_el", lVal) || extractJsonNumber(obj, "light_elevation", lVal)) {
            fs.hasLightEl = true;
            fs.lightEl = (float)lVal;
        }
        double pVal = 0.0;
        if (extractJsonNumber(obj, "palette", pVal)) {
            int p = (int)(pVal + 0.5);
            if (p < 0) p = 0;
            if (p >= PALETTE_COUNT) p = PALETTE_COUNT - 1;
            fs.hasPalette = true;
            fs.palette = p;
        }
        if (extractJsonNumber(obj, "palette_b", pVal)) {
            int p = (int)(pVal + 0.5);
            if (p < 0) p = 0;
            if (p >= PALETTE_COUNT) p = PALETTE_COUNT - 1;
            fs.hasPaletteB = true;
            fs.paletteB = p;
        }
        if (extractJsonNumber(obj, "palette_blend", pVal)) {
            if (pVal < 0.0) pVal = 0.0;
            if (pVal > 1.0) pVal = 1.0;
            fs.hasPaletteBlend = true;
            fs.paletteBlend = (float)pVal;
        }
        if (extractJsonNumber(obj, "color_density", pVal) && pVal > 0.0) {
            fs.hasDensity = true;
            fs.colorDensity = (float)pVal;
        }
        frames.push_back(fs);
    }

    return !frames.empty();
}

static bool approxEqualRel(double a, double b, double relTol = 1e-12) {
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return fabs(a - b) <= relTol * scale;
}

static bool approxEqualCoord(double a, double b, double refWidth, double relTol = 1e-12) {
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    double tol = relTol * (scale > refWidth ? scale : refWidth);
    if (tol < 1e-30) tol = 1e-30;
    return fabs(a - b) <= tol;
}

static bool viewsMatch(const FrameSpec& a, const FrameSpec& b) {
    if (a.iterations != b.iterations) return false;
    if (a.hasJuliaC != b.hasJuliaC) return false;
    if (a.hasJuliaC && (!approxEqualCoord(a.juliaRe, b.juliaRe, 1.0) ||
                        !approxEqualCoord(a.juliaIm, b.juliaIm, 1.0))) return false;
    if (a.hasJuliaBlend != b.hasJuliaBlend) return false;
    if (a.hasJuliaBlend && fabsf(a.juliaBlend - b.juliaBlend) > 1e-6f) return false;
    if (a.hasAngle != b.hasAngle) return false;
    if (a.hasAngle && fabs(a.angleRad - b.angleRad) > 1e-9) return false;
    if (!approxEqualRel(a.width, b.width, 1e-12)) return false;
    double w = a.width > b.width ? a.width : b.width;
    return approxEqualCoord(a.cx.hi, b.cx.hi, w) &&
           approxEqualCoord(a.cx.lo, b.cx.lo, w) &&
           approxEqualCoord(a.cy.hi, b.cy.hi, w) &&
           approxEqualCoord(a.cy.lo, b.cy.lo, w);
}

static bool framesMatch(const FrameSpec& a, const FrameSpec& b,
                        float defaultPhase, float defaultLightAz, float defaultLightEl,
                        int defaultPalette, float defaultDensity) {
    if (!viewsMatch(a, b)) return false;
    int palAa = a.hasPalette ? a.palette : defaultPalette;
    int palAb = b.hasPalette ? b.palette : defaultPalette;
    float pba = a.hasPaletteBlend ? a.paletteBlend : 0.0f;
    float pbb = b.hasPaletteBlend ? b.paletteBlend : 0.0f;
    int palBa = (pba > 0.0f && a.hasPaletteB) ? a.paletteB : palAa;
    int palBb = (pbb > 0.0f && b.hasPaletteB) ? b.paletteB : palAb;
    if (palAa != palAb || palBa != palBb || fabsf(pba - pbb) > 1e-5f) return false;

    float da = a.hasDensity ? a.colorDensity : defaultDensity;
    float db = b.hasDensity ? b.colorDensity : defaultDensity;
    if (fabsf(da - db) > 1e-4f) return false;

    float pa = wrap01(a.hasPhase ? a.colorPhase : defaultPhase);
    float pb = wrap01(b.hasPhase ? b.colorPhase : defaultPhase);
    float dp = fabsf(pa - pb);
    if (dp > 0.5f) dp = 1.0f - dp;
    if (dp > 1e-5f) return false;

    float aza = fmodf(a.hasLightAz ? a.lightAz : defaultLightAz, 360.0f);
    if (aza < 0.0f) aza += 360.0f;
    float azb = fmodf(b.hasLightAz ? b.lightAz : defaultLightAz, 360.0f);
    if (azb < 0.0f) azb += 360.0f;
    float daz = fabsf(aza - azb);
    if (daz > 180.0f) daz = 360.0f - daz;
    if (daz > 1e-3f) return false;

    float ela = a.hasLightEl ? a.lightEl : defaultLightEl;
    float elb = b.hasLightEl ? b.lightEl : defaultLightEl;
    return fabsf(ela - elb) <= 1e-3f;
}

static std::string parentDir(const char* path) {
    std::string s(path);
    size_t slash = s.find_last_of("/\\");
    if (slash == std::string::npos) return ".";
    return s.substr(0, slash);
}

static int parseFormulaArg(const char* s) {
    if (!s) return FORMULA_MANDELBROT;
    if (strcmp(s, "0") == 0 || _stricmp(s, "mandelbrot") == 0 || _stricmp(s, "multibrot") == 0)
        return FORMULA_MANDELBROT;
    if (strcmp(s, "1") == 0 || _stricmp(s, "tricorn") == 0 || _stricmp(s, "mandelbar") == 0)
        return FORMULA_TRICORN;
    if (strcmp(s, "2") == 0 || _stricmp(s, "burning_ship") == 0 || _stricmp(s, "burningship") == 0 ||
        _stricmp(s, "burning-ship") == 0)
        return FORMULA_BURNING_SHIP;
    return -1;
}

static void printUsage() {
    printf(
        "Usage: mandel_anim.exe --index frames.json [options]\n"
        "  --size WxH          Output resolution (default: 426x240)\n"
        "  --iterations N      Fixed iteration count for all frames (default: 4096)\n"
        "  --formula NAME      Formula: mandelbrot|tricorn|burning_ship (default: mandelbrot)\n"
        "  --power N           Integer exponent d in 2..8 (default: 2)\n"
        "  --julia RE IM       Render Julia set for constant c = RE + i*IM\n"
        "  --julia-blend F     4D (z0, c) hyperplane slice blend in [0..1] (0=param, 1=Julia)\n"
        "  --angle DEG         Clockwise camera rotation in degrees (default: 0.0)\n"
        "  --palette 0..9      Palette index (default: 3 = Ultra Fractal)\n"
        "  --linear            Use linear instead of log color scaling\n"
        "  --density F         Color density multiplier (default: 1.0)\n"
        "  --phase F           Color phase offset [0,1) (default: 0.0)\n"
        "  --3d / --no-3d      Enable/disable 3D normal-map shading (default: on)\n"
        "  --light-az DEG      3D key-light azimuth in degrees [0..360) (default: 225)\n"
        "  --light-el DEG      3D key-light elevation in degrees [5..85] (default: 49)\n"
        "  --light AZ EL       Shorthand for --light-az AZ --light-el EL\n"
        "  --aa / --no-aa      Enable/disable 2x2 RGSS anti-aliasing (default: on)\n"
        "  --mp4 PATH          Pipe raw frames directly to ffmpeg hevc_nvenc MP4\n"
        "  --fps N             Video framerate (default: from JSON or 60)\n"
        "  --cq N              NVENC constant quality (default: 18; lower=higher quality)\n"
        "  --preset P          NVENC preset p1..p7 (default: p6)\n"
        "  --mirror-loop       Auto-reuse first half for symmetric ping-pong loops (default: on)\n"
        "  --no-mirror-loop    Force rendering every frame independently\n"
        "  --cache-dir DIR     Directory for temporary lossless QOI mirror cache\n"
        "  --frames-dir DIR    Also write PNG frames into DIR (<prefix>-0001.png)\n"
        "  --prefix NAME       PNG filename prefix (default: frame)\n"
        "  --every N           When --frames-dir is set, save every Nth frame (default: 1)\n"
        "  --start N           First 1-based frame to render (default: 1)\n"
        "  --end N             Last 1-based frame to render (default: all)\n"
    );
}

int main(int argc, char** argv) {
    const char* indexPath = nullptr;
    const char* mp4Path   = nullptr;
    const char* framesDir = nullptr;
    const char* cacheDirArg = nullptr;
    const char* prefix    = "frame";
    const char* nvPreset  = "p6";

    int    width      = 426;
    int    height     = 240;
    int    iterations = 4096;
    int    formula    = FORMULA_MANDELBROT;
    int    power      = 2;
    bool   julia      = false;
    double juliaRe    = 0.0;
    double juliaIm    = 0.0;
    bool   hasCliJB   = false;
    float  cliJB      = 0.0f;
    double angleRad   = 0.0;
    int    palette    = 3;       // Ultra Fractal
    bool  logColor   = true;
    float density    = 1.0f;
    float phase      = 0.0f;
    bool   shading3D  = true;
    float  lightAz    = DEFAULT_LIGHT_AZIMUTH;
    float  lightEl    = DEFAULT_LIGHT_ELEVATION;
    bool   antialias  = true;
    bool  mirrorLoop = true;
    int   fps        = 0;       // 0 -> use JSON default_fps or 60
    int   cq         = 18;
    int   everyN     = 1;
    int   startFrame = 1;
    int   endFrame   = 0;       // 0 -> all

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (strcmp(a, "--index") == 0 && i + 1 < argc) {
            indexPath = argv[++i];
        } else if (strcmp(a, "--size") == 0 && i + 1 < argc) {
            sscanf(argv[++i], "%dx%d", &width, &height);
        } else if (strcmp(a, "--iterations") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(a, "--formula") == 0 && i + 1 < argc) {
            int f = parseFormulaArg(argv[++i]);
            if (f < 0) {
                fprintf(stderr, "Error: unknown formula '%s' (expected mandelbrot, tricorn, or burning_ship)\n", argv[i]);
                return 1;
            }
            formula = f;
        } else if (strcmp(a, "--power") == 0 && i + 1 < argc) {
            power = atoi(argv[++i]);
            if (power < POWER_MIN) power = POWER_MIN;
            if (power > POWER_MAX) power = POWER_MAX;
        } else if (strcmp(a, "--julia") == 0 && i + 2 < argc) {
            julia = true;
            juliaRe = atof(argv[++i]);
            juliaIm = atof(argv[++i]);
        } else if (strcmp(a, "--julia-blend") == 0 && i + 1 < argc) {
            cliJB = (float)atof(argv[++i]);
            if (cliJB < 0.0f) cliJB = 0.0f;
            if (cliJB > 1.0f) cliJB = 1.0f;
            hasCliJB = true;
        } else if (strcmp(a, "--angle") == 0 && i + 1 < argc) {
            angleRad = atof(argv[++i]) * DEG_TO_RAD;
        } else if (strcmp(a, "--palette") == 0 && i + 1 < argc) {
            palette = atoi(argv[++i]);
            if (palette < 0) palette = 0;
            if (palette >= PALETTE_COUNT) palette = PALETTE_COUNT - 1;
        } else if (strcmp(a, "--linear") == 0) {
            logColor = false;
        } else if (strcmp(a, "--density") == 0 && i + 1 < argc) {
            density = (float)atof(argv[++i]);
        } else if (strcmp(a, "--phase") == 0 && i + 1 < argc) {
            phase = (float)atof(argv[++i]);
        } else if (strcmp(a, "--3d") == 0) {
            shading3D = true;
        } else if (strcmp(a, "--no-3d") == 0) {
            shading3D = false;
        } else if (strcmp(a, "--light-az") == 0 && i + 1 < argc) {
            lightAz = (float)atof(argv[++i]);
        } else if (strcmp(a, "--light-el") == 0 && i + 1 < argc) {
            lightEl = (float)atof(argv[++i]);
            if (lightEl < 5.0f) lightEl = 5.0f;
            if (lightEl > 85.0f) lightEl = 85.0f;
        } else if (strcmp(a, "--light") == 0 && i + 2 < argc) {
            lightAz = (float)atof(argv[++i]);
            lightEl = (float)atof(argv[++i]);
            if (lightEl < 5.0f) lightEl = 5.0f;
            if (lightEl > 85.0f) lightEl = 85.0f;
        } else if (strcmp(a, "--aa") == 0) {
            antialias = true;
        } else if (strcmp(a, "--no-aa") == 0) {
            antialias = false;
        } else if (strcmp(a, "--mirror-loop") == 0) {
            mirrorLoop = true;
        } else if (strcmp(a, "--no-mirror-loop") == 0) {
            mirrorLoop = false;
        } else if (strcmp(a, "--cache-dir") == 0 && i + 1 < argc) {
            cacheDirArg = argv[++i];
        } else if (strcmp(a, "--mp4") == 0 && i + 1 < argc) {
            mp4Path = argv[++i];
        } else if (strcmp(a, "--fps") == 0 && i + 1 < argc) {
            fps = atoi(argv[++i]);
        } else if (strcmp(a, "--cq") == 0 && i + 1 < argc) {
            cq = atoi(argv[++i]);
        } else if (strcmp(a, "--preset") == 0 && i + 1 < argc) {
            nvPreset = argv[++i];
        } else if (strcmp(a, "--frames-dir") == 0 && i + 1 < argc) {
            framesDir = argv[++i];
        } else if (strcmp(a, "--prefix") == 0 && i + 1 < argc) {
            prefix = argv[++i];
        } else if (strcmp(a, "--every") == 0 && i + 1 < argc) {
            everyN = atoi(argv[++i]);
            if (everyN < 1) everyN = 1;
        } else if (strcmp(a, "--start") == 0 && i + 1 < argc) {
            startFrame = atoi(argv[++i]);
        } else if (strcmp(a, "--end") == 0 && i + 1 < argc) {
            endFrame = atoi(argv[++i]);
        } else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            printUsage();
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", a);
            printUsage();
            return 1;
        }
    }

    if (!indexPath || (!mp4Path && !framesDir)) {
        printUsage();
        return 1;
    }

    int jsonFps = 60;
    std::vector<FrameSpec> frames;
    if (!loadFramesJson(indexPath, frames, jsonFps)) {
        return 1;
    }
    if (fps <= 0) fps = jsonFps;

    int totalFrames = (int)frames.size();
    if (startFrame < 1) startFrame = 1;
    if (endFrame <= 0 || endFrame > totalFrames) endFrame = totalFrames;
    if (startFrame > endFrame) {
        fprintf(stderr, "Error: empty frame range %d..%d\n", startFrame, endFrame);
        return 1;
    }

    if (framesDir) {
        _mkdir(framesDir);
    }

    int rangeLen = endFrame - startFrame + 1;
    // Detect consecutive static-viewpoint runs (e.g. color-phase sweeps at fixed view)
    // so the orbit field is computed once on GPU and recolored in milliseconds.
    std::vector<bool> inFieldRun((size_t)(totalFrames + 1), false);
    for (int fIdx = startFrame; fIdx < endFrame; ++fIdx) {
        if (viewsMatch(frames[(size_t)(fIdx - 1)], frames[(size_t)fIdx])) {
            inFieldRun[(size_t)fIdx] = true;
            inFieldRun[(size_t)(fIdx + 1)] = true;
        }
    }

    // Generalized lossless QOI frame reuse: any frame outside an active static-view
    // field run that matches an earlier frame in [startFrame..endFrame] is replayed
    // from QOI cache instead of re-rendering on GPU.
    std::vector<int> reuseSrc((size_t)(totalFrames + 1), 0);
    std::vector<int> cacheRefCount((size_t)(totalFrames + 1), 0);
    int reuseCount = 0;
    int fieldRunFrames = 0;
    int fieldRunStarts = 0;
    for (int fIdx = startFrame; fIdx <= endFrame; ++fIdx) {
        if (inFieldRun[(size_t)fIdx]) {
            fieldRunFrames++;
            if (fIdx == startFrame || !inFieldRun[(size_t)(fIdx - 1)] ||
                !viewsMatch(frames[(size_t)(fIdx - 2)], frames[(size_t)(fIdx - 1)])) {
                fieldRunStarts++;
            }
            continue;
        }
        if (mirrorLoop) {
            const FrameSpec& cur = frames[(size_t)(fIdx - 1)];
            for (int s = startFrame; s < fIdx; ++s) {
                if (reuseSrc[(size_t)s] != 0) continue;
                if (framesMatch(frames[(size_t)(s - 1)], cur, phase, lightAz, lightEl, palette, density)) {
                    reuseSrc[(size_t)fIdx] = s;
                    cacheRefCount[(size_t)s]++;
                    reuseCount++;
                    break;
                }
            }
        }
    }

    bool useCache = (reuseCount > 0);
    std::string cacheDir;
    if (useCache) {
        if (cacheDirArg) {
            cacheDir = cacheDirArg;
        } else {
            std::string base = mp4Path ? parentDir(mp4Path) : std::string(framesDir);
            cacheDir = base + "/.mirror_cache";
        }
        _mkdir(cacheDir.c_str());
    }

    int gpuOrbitFrames = rangeLen - reuseCount - (fieldRunFrames - fieldRunStarts);

    int devCount = 0;
    cudaError_t ce = cudaGetDeviceCount(&devCount);
    if (ce != cudaSuccess || devCount <= 0) {
        fprintf(stderr, "Error: no CUDA GPU available (%s)\n", cudaGetErrorString(ce));
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s (CC %d.%d, %.0f MiB)\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("Render: %dx%d | frames %d..%d (%d total) | %s d=%d%s | iters=%d | palette=%s | density=%.2f | 3D=%s | AA=%s\n",
           width, height, startFrame, endFrame, rangeLen,
           kFormulaIds[formula], power, julia ? " (Julia)" : "",
           iterations, kPaletteNames[palette], density, shading3D ? "on" : "off", antialias ? "on" : "off");
    if (fieldRunFrames > 0) {
        printf("Static-viewpoint GPU phase-recolor ACTIVE: %d phase-sweep frames across %d unique view(s)\n",
               fieldRunFrames, fieldRunStarts);
    }
    if (useCache) {
        printf("Lossless QOI frame-reuse ACTIVE: %d GPU orbit frames + %d cached replay frames (%s)\n",
               gpuOrbitFrames, reuseCount, cacheDir.c_str());
    }
    fflush(stdout);

    size_t pixelCount = (size_t)width * (size_t)height;
    size_t bgraBytes  = pixelCount * 4;

    // Double-buffered pinned host buffers so GPU rendering overlaps with I/O thread.
    unsigned int* d_image    = nullptr;
    SampleField*  d_field    = nullptr;
    unsigned int* h_image[2] = { nullptr, nullptr };
    cudaStream_t  stream     = nullptr;

    if (cudaMalloc((void**)&d_image, bgraBytes) != cudaSuccess ||
        cudaHostAlloc((void**)&h_image[0], bgraBytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&h_image[1], bgraBytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess) {
        fprintf(stderr, "Error: CUDA buffer allocation failed\n");
        return 1;
    }

    FILE* ffmpegPipe = nullptr;
    if (mp4Path) {
        if ((width & 1) || (height & 1)) {
            fprintf(stderr, "Error: HEVC requires even width and height (got %dx%d)\n", width, height);
            return 1;
        }
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "ffmpeg -y -hide_banner -loglevel warning "
                 "-f rawvideo -pix_fmt bgra -s %dx%d -r %d -i - "
                 "-c:v hevc_nvenc -preset %s -tune hq -rc vbr -cq %d -b:v 0 "
                 "-pix_fmt yuv420p -tag:v hvc1 -movflags +faststart \"%s\"",
                 width, height, fps, nvPreset, cq, mp4Path);
        printf("Encoding MP4 via NVENC: %s (fps=%d, cq=%d, preset=%s)\n", mp4Path, fps, cq, nvPreset);
        fflush(stdout);
        ffmpegPipe = _popen(cmd, "wb");
        if (!ffmpegPipe) {
            fprintf(stderr, "Error: failed to launch ffmpeg pipe\n");
            return 1;
        }
        _setmode(_fileno(ffmpegPipe), _O_BINARY);
    }

    using Clock = std::chrono::steady_clock;
    auto tStart = Clock::now();
    int rendered = 0;
    int gpuRendered = 0;
    int recoloredCount = 0;
    int replayedCount = 0;

    bool hasCachedField = false;
    FrameSpec cachedFieldSpec{};

    std::atomic<bool> ioFailed{ false };
    std::string ioErrorMsg;
    std::vector<uint8_t> rgbBuf;
    std::vector<uint8_t> qoiWriteBuf;
    std::vector<uint8_t> qoiReadBuf;
    std::thread ioThread;

    auto cleanupAndFail = [&]() {
        if (ioThread.joinable()) ioThread.join();
        if (ffmpegPipe) _pclose(ffmpegPipe);
        if (d_field) cudaFree(d_field);
        cudaStreamDestroy(stream);
        cudaFreeHost(h_image[0]);
        cudaFreeHost(h_image[1]);
        cudaFree(d_image);
        return 1;
    };

    int curBuf = 0;
    for (int fIdx = startFrame; fIdx <= endFrame; ++fIdx) {
        const FrameSpec& fs = frames[(size_t)(fIdx - 1)];
        int srcIdx = reuseSrc[(size_t)fIdx];

        if (srcIdx > 0) {
            // Release static field cache if leaving a phase-sweep run.
            if (d_field) {
                cudaFree(d_field);
                d_field = nullptr;
                hasCachedField = false;
            }
            // Ensure previous I/O (including any QOI writes) completed before reading cache.
            if (ioThread.joinable()) ioThread.join();
            if (ioFailed.load()) {
                fprintf(stderr, "%s\n", ioErrorMsg.c_str());
                return cleanupAndFail();
            }

            char qoiPath[512];
            snprintf(qoiPath, sizeof(qoiPath), "%s/mirror-%04d.qoi", cacheDir.c_str(), srcIdx);
            if (!readQoiFile(qoiPath, (uint8_t*)h_image[curBuf], pixelCount, qoiReadBuf)) {
                fprintf(stderr, "Error: failed reading mirror cache '%s'\n", qoiPath);
                return cleanupAndFail();
            }
            if (--cacheRefCount[(size_t)srcIdx] <= 0) {
                remove(qoiPath);
            }
            replayedCount++;
        } else {
            View view{};
            view.cx    = fs.cx;
            view.cy    = fs.cy;
            view.width = fs.width;
            view.angle = fs.hasAngle ? fs.angleRad : angleRad;

            RenderParams params{};
            params.maxIter      = (fs.iterations > 0) ? fs.iterations : iterations;
            params.palette      = fs.hasPalette ? fs.palette : palette;
            params.paletteB     = fs.hasPaletteB ? fs.paletteB : -1;
            params.paletteBlend = fs.hasPaletteBlend ? fs.paletteBlend : 0.0f;
            params.useDD        = (fs.width < DD_WIDTH_THRESHOLD);
            params.logColor     = logColor;
            params.colorDensity = fs.hasDensity ? fs.colorDensity : density;
            params.colorPhase   = fs.hasPhase ? fs.colorPhase : phase;
            params.shading3D      = shading3D;
            params.antialias      = antialias;
            float effJB = 0.0f;
            if (fs.hasJuliaBlend) {
                effJB = fs.juliaBlend;
            } else if (hasCliJB) {
                effJB = cliJB;
            } else if (julia || fs.hasJuliaC) {
                effJB = 1.0f;
            }
            params.formula        = formula;
            params.power          = power;
            params.julia          = (effJB > 0.0f);
            params.juliaBlend     = effJB;
            params.juliaRe        = fs.hasJuliaC ? fs.juliaRe : juliaRe;
            params.juliaIm        = fs.hasJuliaC ? fs.juliaIm : juliaIm;
            params.lightAzimuth   = fs.hasLightAz ? fs.lightAz : lightAz;
            params.lightElevation = fs.hasLightEl ? fs.lightEl : lightEl;

            if (inFieldRun[(size_t)fIdx]) {
                if (!hasCachedField || !viewsMatch(cachedFieldSpec, fs)) {
                    size_t fieldSamples = pixelCount * (size_t)(antialias ? 4 : 1);
                    if (!d_field) {
                        if (cudaMalloc((void**)&d_field, fieldSamples * sizeof(SampleField)) != cudaSuccess) {
                            fprintf(stderr, "Error: CUDA SampleField allocation failed (%.1f MiB)\n",
                                    (fieldSamples * sizeof(SampleField)) / (1024.0 * 1024.0));
                            return cleanupAndFail();
                        }
                    }
                    // If any frame in this static-viewpoint run uses Distance Glow
                    // (palette 9), ensure derivatives are captured into d_field even
                    // if --no-3d was passed.
                    RenderParams fieldParams = params;
                    if (!fieldParams.shading3D) {
                        for (int k = fIdx; k <= endFrame && inFieldRun[(size_t)k]; ++k) {
                            const FrameSpec& fk = frames[(size_t)(k - 1)];
                            if (!viewsMatch(fs, fk)) break;
                            int pA = fk.hasPalette ? fk.palette : palette;
                            int pB = (fk.hasPaletteB && fk.hasPaletteBlend && fk.paletteBlend > 0.0f) ? fk.paletteB : -1;
                            if (pA == PALETTE_DISTANCE_GLOW || pB == PALETTE_DISTANCE_GLOW) {
                                fieldParams.shading3D = true;
                                break;
                            }
                        }
                    }
                    mandel_render_field(d_field, width, height, fieldParams, view, (void*)stream);
                    cachedFieldSpec = fs;
                    hasCachedField = true;
                    gpuRendered++;
                } else {
                    recoloredCount++;
                }
                mandel_recolor_field(d_image, d_field, width, height, params, (void*)stream);
            } else {
                if (d_field) {
                    cudaFree(d_field);
                    d_field = nullptr;
                    hasCachedField = false;
                }
                mandel_render(d_image, nullptr, width, height, params, view, (void*)stream);
                gpuRendered++;
            }

            cudaError_t err = cudaMemcpyAsync(h_image[curBuf], d_image, bgraBytes, cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                fprintf(stderr, "Error: CUDA render failed at frame %d: %s\n", fIdx, cudaGetErrorString(err));
                return cleanupAndFail();
            }

            // Wait for previous frame's I/O before launching this frame's I/O.
            if (ioThread.joinable()) ioThread.join();
            if (ioFailed.load()) {
                fprintf(stderr, "%s\n", ioErrorMsg.c_str());
                return cleanupAndFail();
            }
        }

        const uint8_t* bufPtr = (const uint8_t*)h_image[curBuf];
        int frameNum   = fs.index;
        int outSeq     = rendered;
        bool savePng   = framesDir && (((outSeq % everyN) == 0) || (fIdx == endFrame));
        bool saveCache = (srcIdx == 0) && (cacheRefCount[(size_t)fIdx] > 0);

        ioThread = std::thread([&, bufPtr, frameNum, fIdx, savePng, saveCache]() {
            if (ffmpegPipe) {
                if (fwrite(bufPtr, 1, bgraBytes, ffmpegPipe) != bgraBytes) {
                    ioErrorMsg = "Error: ffmpeg pipe write failed at frame " + std::to_string(fIdx);
                    ioFailed.store(true);
                    return;
                }
            }
            if (saveCache) {
                char qoiPath[512];
                snprintf(qoiPath, sizeof(qoiPath), "%s/mirror-%04d.qoi", cacheDir.c_str(), fIdx);
                if (!writeQoiFile(qoiPath, bufPtr, pixelCount, qoiWriteBuf)) {
                    ioErrorMsg = std::string("Error: failed writing cache file '") + qoiPath + "'";
                    ioFailed.store(true);
                    return;
                }
            }
            if (savePng) {
                char pngPath[512];
                snprintf(pngPath, sizeof(pngPath), "%s/%s-%04d.png", framesDir, prefix, frameNum);
                if (!writePngFromBgra(pngPath, bufPtr, width, height, rgbBuf)) {
                    ioErrorMsg = std::string("Error: failed writing PNG '") + pngPath + "'";
                    ioFailed.store(true);
                    return;
                }
            }
        });

        curBuf ^= 1;
        rendered++;
        if (rendered == 1 || (rendered % 100) == 0 || rendered == rangeLen) {
            double elapsed = std::chrono::duration<double>(Clock::now() - tStart).count();
            double fpsRate = rendered / (elapsed > 1e-9 ? elapsed : 1e-9);
            const char* tag = (srcIdx > 0) ? "QOI" : (inFieldRun[(size_t)fIdx] ? "CLR" : "GPU");
            printf("  [%s %4d/%4d] frame=%04d width=%.4e zoom=%.1fx phase=%.2f | %.1f fps | elapsed=%.1fs\n",
                   tag, rendered, rangeLen, fs.index, fs.width, 3.5 / fs.width,
                   fs.hasPhase ? fs.colorPhase : phase, fpsRate, elapsed);
            fflush(stdout);
        }
    }

    if (ioThread.joinable()) ioThread.join();
    if (ioFailed.load()) {
        fprintf(stderr, "%s\n", ioErrorMsg.c_str());
        return cleanupAndFail();
    }
    if (useCache) {
        _rmdir(cacheDir.c_str());
    }

    int ffmpegRc = 0;
    if (ffmpegPipe) {
        fflush(ffmpegPipe);
        ffmpegRc = _pclose(ffmpegPipe);
    }

    if (d_field) cudaFree(d_field);
    cudaStreamDestroy(stream);
    cudaFreeHost(h_image[0]);
    cudaFreeHost(h_image[1]);
    cudaFree(d_image);

    double totalSec = std::chrono::duration<double>(Clock::now() - tStart).count();
    if (ffmpegRc != 0) {
        fprintf(stderr, "Error: ffmpeg exited with code %d\n", ffmpegRc);
        return 1;
    }

    printf("Done: %d total frames (%d GPU orbit, %d GPU recolor, %d QOI replay) in %.2fs (%.1f effective fps, %.2f ms/frame).\n",
           rendered, gpuRendered, recoloredCount, replayedCount, totalSec,
           rendered / (totalSec > 1e-9 ? totalSec : 1e-9),
           (totalSec * 1000.0) / rendered);
    return 0;
}
