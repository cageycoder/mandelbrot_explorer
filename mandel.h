// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// mandel.h -- shared host+device types and math for the Mandelbrot explorer.
//
// Included by:
//   - mandel.cu (nvcc: __host__ __device__ functions)
//   - main.cpp  (cl:  plain inline host functions)
//
// The __device__ / __host__ qualifiers are guarded so the same header compiles
// cleanly under both cl (no __CUDACC__) and nvcc.
#pragma once

#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define MD_INLINE __host__ __device__ inline
#else
#define MD_INLINE static inline
#endif

// ---------------------------------------------------------------------------
// double-double (128-bit) arithmetic
// A number is (hi + lo) with |lo| <= 0.5 ulp(hi); together ~106 bits of
// precision. This is what lets the DD kernel resolve structure that double
// cannot at width < ~1e-11.
// ---------------------------------------------------------------------------
struct dd { double hi, lo; };

#ifdef __CUDA_ARCH__
#define MD_DADD(a, b) __dadd_rn((a), (b))
#define MD_DSUB(a, b) __dsub_rn((a), (b))
#define MD_DMUL(a, b) __dmul_rn((a), (b))
#else
#define MD_DADD(a, b) ((a) + (b))
#define MD_DSUB(a, b) ((a) - (b))
#define MD_DMUL(a, b) ((a) * (b))
#endif

MD_INLINE dd dd_make(double x) { return { x, 0.0 }; }

// a + b   (Knuth TwoSum + QuickTwoSum renormalization, exact for arbitrary magnitudes)
MD_INLINE dd dd_add(dd a, dd b) {
    double s = MD_DADD(a.hi, b.hi);
    double v = MD_DSUB(s, a.hi);
    double e = MD_DADD(MD_DSUB(a.hi, MD_DSUB(s, v)), MD_DSUB(b.hi, v));
    double t = MD_DADD(e, MD_DADD(a.lo, b.lo));
    double h = MD_DADD(s, t);
    return { h, MD_DADD(MD_DSUB(s, h), t) };
}

// a - b   (Knuth TwoDiff + QuickTwoSum renormalization, exact for arbitrary magnitudes)
MD_INLINE dd dd_sub(dd a, dd b) {
    double s = MD_DSUB(a.hi, b.hi);
    double v = MD_DSUB(s, a.hi);
    double e = MD_DSUB(MD_DSUB(a.hi, MD_DSUB(s, v)), MD_DADD(b.hi, v));
    double t = MD_DADD(e, MD_DSUB(a.lo, b.lo));
    double h = MD_DADD(s, t);
    return { h, MD_DADD(MD_DSUB(s, h), t) };
}

// a * b   (exact FMA TwoProd + QuickTwoSum renormalization, ~106 bits)
MD_INLINE dd dd_mul(dd a, dd b) {
    double p = MD_DMUL(a.hi, b.hi);
    double e = fma(a.hi, b.hi, -p);
    e = fma(a.hi, b.lo, e);
    e = fma(a.lo, b.hi, e);
    e = fma(a.lo, b.lo, e);
    double h = MD_DADD(p, e);
    return { h, MD_DADD(MD_DSUB(p, h), e) };
}

// 2 * a (exact in IEEE 754: only increments the exponent, no rounding error)
MD_INLINE dd dd_mul2(dd a) {
    return { a.hi * 2.0, a.lo * 2.0 };
}

// -a and |a| as exact double-double values (used by Tricorn & Burning Ship in DD mode).
MD_INLINE dd dd_neg(dd a) {
    return { -a.hi, -a.lo };
}

MD_INLINE dd dd_abs_dd(dd a) {
    return (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) ? dd_neg(a) : a;
}

// |a| for a real dd, rounded to double.
MD_INLINE double dd_abs(dd a) {
    return dd_abs_dd(a).hi;
}

// Lexicographic test a > b (exact for our magnitudes, which are non-negative).
MD_INLINE bool dd_gt(dd a, dd b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

// ---------------------------------------------------------------------------
// View: camera state. Center is stored in dd so zoom depth is never limited by
// host precision. `width` is the horizontal span in real units; `angle` is the
// clockwise image rotation in radians (0 = standard axis-aligned view).
// ---------------------------------------------------------------------------
struct View {
    dd cx, cy;
    double width;   // horizontal span (real units)
    double angle;   // clockwise image rotation in radians (default 0)
};

MD_INLINE View view_make(double cx, double cy, double width, double angle = 0.0) {
    return { dd_make(cx), dd_make(cy), width, angle };
}

// ---------------------------------------------------------------------------
// Fractal formula families & curated Julia recipes.
// ---------------------------------------------------------------------------
enum FractalFormula {
    FORMULA_MANDELBROT   = 0,  // z^d + c  (Mandelbrot / Multibrot)
    FORMULA_TRICORN      = 1,  // conj(z)^d + c  (Tricorn / Mandelbar)
    FORMULA_BURNING_SHIP = 2,  // (|Re z| + i|Im z|)^d + c  (Burning Ship)
    FORMULA_COUNT        = 3
};

static constexpr int POWER_MIN = 2;
static constexpr int POWER_MAX = 8;

static const char* const kFormulaNames[FORMULA_COUNT] = {
    "Mandelbrot / Multibrot",
    "Tricorn / Mandelbar",
    "Burning Ship"
};

static const char* const kFormulaIds[FORMULA_COUNT] = {
    "mandelbrot",
    "tricorn",
    "burning_ship"
};

struct JuliaPreset {
    const char* name;
    double      re;
    double      im;
};

static constexpr int JULIA_PRESET_COUNT = 8;
static const JuliaPreset kJuliaPresets[JULIA_PRESET_COUNT] = {
    { "Douady's Rabbit (-0.123 + 0.745i)",  -0.1225611668766536,  0.7448617666197442 },
    { "Dendrite (0 + 1i)",                   0.0,                 1.0                },
    { "San Marco (-0.75 + 0i)",             -0.75,                0.0                },
    { "Seahorse Spiral (-0.745 + 0.113i)",  -0.745429,            0.113008           },
    { "Golden Siegel (-0.391 - 0.587i)",    -0.3905408702184,    -0.586787907346969  },
    { "Lightning (-0.800 + 0.156i)",        -0.8,                 0.156              },
    { "Dragon Swirl (-0.400 + 0.600i)",     -0.4,                 0.6                },
    { "Concentric Swirl (0.285 + 0.010i)",   0.285,               0.01               }
};

// Default view: center (-0.75, 0), width 3.5.
MD_INLINE View view_default() { return view_make(-0.75, 0.0, 3.5); }

// Default view tailored to the chosen fractal family, exponent, and mode.
MD_INLINE View view_default_for(int formula, int power, bool julia) {
    if (julia) return view_make(0.0, 0.0, 4.0);
    if (formula == FORMULA_TRICORN) {
        return (power == 2) ? view_make(-0.25, 0.0, 4.8) : view_make(0.0, 0.0, 4.2);
    }
    if (formula == FORMULA_BURNING_SHIP) {
        return (power == 2) ? view_make(-0.45, -0.45, 4.4) : view_make(0.0, 0.0, 4.2);
    }
    return (power == 2) ? view_make(-0.75, 0.0, 3.5) : view_make(0.0, 0.0, 4.2);
}

// ---------------------------------------------------------------------------
// Render configuration passed from host (main.cpp) to CUDA kernels (mandel.cu).
// ---------------------------------------------------------------------------
static constexpr int PALETTE_COUNT = 10;
static constexpr int PALETTE_DISTANCE_GLOW = 9;

// Top-10 palette labels (keys 1-9 select 0-8; key 0 selects 9).
static const char* const kPaletteNames[PALETTE_COUNT] = {
    "[1] HSL Rainbow",
    "[2] Cosine (IQ)",
    "[3] Greyscale",
    "[4] Ultra Fractal",
    "[5] Inferno",
    "[6] Electric",
    "[7] Copper & Patina",
    "[8] Abyssal",
    "[9] Sumi Ink",
    "[0] Distance Glow"
};

static constexpr float DEFAULT_LIGHT_AZIMUTH   = 225.0f; // upper-left (screen +y down)
static constexpr float DEFAULT_LIGHT_ELEVATION = 49.0f;  // degrees above fractal plane

struct RenderParams {
    int    maxIter;
    int    palette;        // 0 .. PALETTE_COUNT-1
    int    paletteB;       // secondary palette for cross-fading (-1 or == palette = none)
    float  paletteBlend;   // cross-fade factor in [0, 1]: 0 = palette, 1 = paletteB
    bool   useDD;          // true -> double-double kernel, false -> double kernel
    bool   logColor;       // true -> log2(1 + smooth) scaling (deep-zoom friendly)
    float  colorDensity;   // color cycle speed multiplier (default 1.0f)
    float  colorPhase;     // cyclic phase offset in [0, 1) (default 0.0f)
    bool   shading3D;      // true -> derivative normal-map 3D lighting
    bool   antialias;      // true -> 2x2 supersampling (4 subpixels per pixel)
    int    formula;        // FractalFormula (0=Mandelbrot/Multibrot, 1=Tricorn, 2=Burning Ship)
    int    power;          // integer exponent d in [POWER_MIN, POWER_MAX] (default 2)
    bool   julia;          // false = parameter plane, true = Julia set (or 4D slice via juliaBlend)
    double juliaRe;        // Julia constant Re(c_*)
    double juliaIm;        // Julia constant Im(c_*)
    float  juliaBlend;     // 4D (z0, c) slice blend in [0, 1]: 0=param plane, 1=Julia, (0,1)=4D slice
    float  lightAzimuth;   // 3D key-light azimuth in degrees [0, 360) (default 225 = upper-left)
    float  lightElevation; // 3D key-light elevation in degrees [5, 85] (default 49)
};

struct RenderStats {
    unsigned int minSmoothBits;  // IEEE-754 bit pattern of min visible exterior smooth_val
    unsigned int maxSmoothBits;  // IEEE-754 bit pattern of max visible exterior smooth_val
    unsigned int exteriorCount;  // number of exterior samples in the frame
    unsigned int interiorCount;  // number of interior samples in the frame
};

// Cached per-sample orbit output for fixed-viewpoint color-phase sweeps.
// `smooth < 0.0f` marks an interior sample.
struct SampleField {
    float smooth;
    float dist_px;
    float nx;
    float ny;
};

// ---------------------------------------------------------------------------
// Host-side render entry point, defined in mandel.cu.
//   d_image : device buffer of wpx*hpx unsigned ints (B8G8R8X8-packed pixels)
//   d_stats : optional device pointer to a single RenderStats struct (nullable)
//   stream  : cudaStream_t passed as void* so this header stays CUDA-type-free
//             (callable from cl-compiled main.cpp).
// ---------------------------------------------------------------------------
void mandel_render(unsigned int* d_image, RenderStats* d_stats, int wpx, int hpx,
                   RenderParams params, View view, void* stream);

// Evaluates Mandelbrot orbits + derivatives once into `d_field`
// (size: wpx * hpx * (params.antialias ? 4 : 1) SampleField entries),
// then `mandel_recolor_field` recolors rapidly for any colorPhase / palette.
void mandel_render_field(SampleField* d_field, int wpx, int hpx,
                         RenderParams params, View view, void* stream,
                         RenderStats* d_stats = nullptr);
void mandel_recolor_field(unsigned int* d_image, const SampleField* d_field,
                          int wpx, int hpx, RenderParams params, void* stream);

// ---------------------------------------------------------------------------
// Palettes & shading.
//   smooth_val : continuous escape count (>= 0)
//   dist_px    : exterior distance estimate in pixels (used by Distance Glow)
//   interior   : true for points that did not escape within maxIter
// ---------------------------------------------------------------------------
struct RGBf { float r, g, b; };
struct ColorStop { float pos, r, g, b; };

MD_INLINE float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

MD_INLINE float wrap01(float x) {
    x = x - floorf(x);
    return x < 0.0f ? x + 1.0f : x;
}

MD_INLINE float hue_to_rgb_ch(float p, float q, float t) {
    if (t < 0.0f) t += 1.0f;
    if (t > 1.0f) t -= 1.0f;
    if (t < 1.0f / 6.0f) return p + (q - p) * 6.0f * t;
    if (t < 1.0f / 2.0f) return q;
    if (t < 2.0f / 3.0f) return p + (q - p) * (2.0f / 3.0f - t) * 6.0f;
    return p;
}

MD_INLINE RGBf hsl_to_rgbf(float h, float s, float l) {
    if (s == 0.0f) return { l, l, l };
    float q = l < 0.5f ? l * (1.0f + s) : l + s - l * s;
    float p = 2.0f * l - q;
    return {
        hue_to_rgb_ch(p, q, h + 1.0f / 3.0f),
        hue_to_rgb_ch(p, q, h),
        hue_to_rgb_ch(p, q, h - 1.0f / 3.0f)
    };
}

// Smoothly interpolates a cyclic stop table whose positions lie in [0, 1).
MD_INLINE RGBf sample_ramp_cyclic(const ColorStop* stops, int n, float t) {
    t = wrap01(t);
    int idx = n - 1;
    for (int i = 0; i < n - 1; ++i) {
        if (t < stops[i + 1].pos) { idx = i; break; }
    }
    int next = (idx + 1) % n;
    float p0 = stops[idx].pos;
    float p1 = (next == 0) ? (stops[0].pos + 1.0f) : stops[next].pos;
    float f = (p1 > p0) ? clamp01((t - p0) / (p1 - p0)) : 0.0f;
    float s = f * f * (3.0f - 2.0f * f);
    return {
        stops[idx].r + (stops[next].r - stops[idx].r) * s,
        stops[idx].g + (stops[next].g - stops[idx].g) * s,
        stops[idx].b + (stops[next].b - stops[idx].b) * s
    };
}

// Smoothly interpolates a clamped stop table spanning [0, 1].
MD_INLINE RGBf sample_ramp_clamped(const ColorStop* stops, int n, float t) {
    t = clamp01(t);
    int idx = n - 2;
    for (int i = 0; i < n - 1; ++i) {
        if (t <= stops[i + 1].pos) { idx = i; break; }
    }
    float p0 = stops[idx].pos;
    float p1 = stops[idx + 1].pos;
    float f = (p1 > p0) ? clamp01((t - p0) / (p1 - p0)) : 0.0f;
    float s = f * f * (3.0f - 2.0f * f);
    return {
        stops[idx].r + (stops[idx + 1].r - stops[idx].r) * s,
        stops[idx].g + (stops[idx + 1].g - stops[idx].g) * s,
        stops[idx].b + (stops[idx + 1].b - stops[idx].b) * s
    };
}

// Maps continuous smooth_val to palette coordinate u.
// Log mode compresses deep-zoom iteration spreads (e.g. 500..15000) into the
// same ~3-6 unit visual range as the 1x overview, preventing color confetti.
MD_INLINE float color_coord(float smooth_val, bool logColor,
                            float density, float phase) {
    float s = smooth_val > 0.0f ? smooth_val : 0.0f;
    float base = logColor ? log2f(1.0f + s) : (s * 0.12f);
    return base * 0.42f * density + phase;
}

MD_INLINE RGBf palette_color_f(int palette, float smooth_val, float dist_px,
                               bool interior, bool logColor,
                               float density, float phase) {
    if (interior) {
        if (palette == 5) return { 0.016f, 0.008f, 0.055f };  // Electric: midnight
        if (palette == 6) return { 0.039f, 0.027f, 0.020f };  // Copper: espresso
        if (palette == 7) return { 0.008f, 0.024f, 0.055f };  // Abyssal: trench
        if (palette == 8) return { 0.953f, 0.929f, 0.875f };  // Sumi Ink: warm ivory
        if (palette == 9) return { 0.012f, 0.016f, 0.039f };  // Distance Glow: dark navy
        return { 0.0f, 0.0f, 0.0f };
    }

    const float TWO_PI = 6.2831853f;
    float u = color_coord(smooth_val, logColor, density, phase);
    // Anchor outer corners at 1x overview (smooth_val ~ 0.6 -> log2(1.6)*0.42 ~ 0.28)
    // near stop 0 so dark-background and parchment-background palettes frame naturally.
    float u0 = u - 0.28f;

    switch (palette) {
    case 0: {
        // [1] HSL Rainbow
        return hsl_to_rgbf(wrap01(u), 0.95f, 0.50f);
    }
    case 1: {
        // [2] Cosine (IQ): a + b*cos(2*pi*(t + d))
        float r = 0.5f + 0.5f * cosf(TWO_PI * (u0 + 0.00f));
        float g = 0.5f + 0.5f * cosf(TWO_PI * (u0 + 0.33f));
        float b = 0.5f + 0.5f * cosf(TWO_PI * (u0 + 0.67f));
        return { r, g, b };
    }
    case 2: {
        // [3] Greyscale: smooth cyclic lightness wave (never blows out to flat
        // white at deep zooms; starts dark on outer background at 1x).
        float v = 0.5f - 0.5f * cosf(TWO_PI * u0);
        v = powf(clamp01(v), 0.85f);
        return { v, v, v };
    }
    case 3: {
        // [4] Ultra Fractal Classic (iconic blue -> cyan -> white -> gold -> dark)
        const ColorStop stops[5] = {
            { 0.0000f, 0.000f, 0.027f, 0.392f },
            { 0.1600f, 0.125f, 0.420f, 0.796f },
            { 0.4200f, 0.929f, 1.000f, 1.000f },
            { 0.6425f, 1.000f, 0.667f, 0.000f },
            { 0.8575f, 0.000f, 0.008f, 0.000f }
        };
        return sample_ramp_cyclic(stops, 5, u0);
    }
    case 4: {
        // [5] Inferno (true blackbody flame: soot -> crimson -> scarlet -> orange -> gold -> white-hot -> ember)
        const ColorStop stops[7] = {
            { 0.00f, 0.012f, 0.003f, 0.002f },  // soot black
            { 0.18f, 0.340f, 0.016f, 0.004f },  // smoldering crimson
            { 0.36f, 0.780f, 0.075f, 0.006f },  // blazing scarlet
            { 0.53f, 0.990f, 0.360f, 0.012f },  // fierce flame orange
            { 0.67f, 1.000f, 0.760f, 0.140f },  // molten amber-gold
            { 0.77f, 1.000f, 0.985f, 0.860f },  // incandescent white-hot core
            { 0.88f, 0.680f, 0.110f, 0.010f }   // cooling ember red-orange
        };
        return sample_ramp_cyclic(stops, 7, u0);
    }
    case 5: {
        // [6] Electric (midnight indigo -> cyan -> white -> neon magenta)
        const ColorStop stops[5] = {
            { 0.00f, 0.024f, 0.031f, 0.133f },
            { 0.22f, 0.000f, 0.680f, 1.000f },
            { 0.44f, 0.922f, 0.988f, 1.000f },
            { 0.66f, 0.922f, 0.118f, 0.706f },
            { 0.84f, 0.255f, 0.039f, 0.471f }
        };
        return sample_ramp_cyclic(stops, 5, u0);
    }
    case 6: {
        // [7] Copper & Patina (espresso -> burnished copper -> ivory -> verdigris)
        const ColorStop stops[5] = {
            { 0.00f, 0.094f, 0.059f, 0.039f },
            { 0.22f, 0.678f, 0.349f, 0.153f },
            { 0.45f, 0.965f, 0.886f, 0.710f },
            { 0.70f, 0.165f, 0.580f, 0.541f },
            { 0.88f, 0.055f, 0.188f, 0.212f }
        };
        return sample_ramp_cyclic(stops, 5, u0);
    }
    case 7: {
        // [8] Abyssal (bioluminescent deep ocean)
        const ColorStop stops[5] = {
            { 0.00f, 0.008f, 0.039f, 0.110f },
            { 0.25f, 0.031f, 0.267f, 0.463f },
            { 0.48f, 0.071f, 0.706f, 0.698f },
            { 0.68f, 0.706f, 1.000f, 0.910f },
            { 0.86f, 0.047f, 0.180f, 0.361f }
        };
        return sample_ramp_cyclic(stops, 5, u0);
    }
    case 8: {
        // [9] Sumi Ink (washi parchment -> slate indigo -> deep ink; ivory interior)
        const ColorStop stops[5] = {
            { 0.00f, 0.949f, 0.922f, 0.863f },
            { 0.35f, 0.729f, 0.698f, 0.635f },
            { 0.65f, 0.243f, 0.298f, 0.376f },
            { 0.88f, 0.086f, 0.110f, 0.165f },
            { 1.00f, 0.045f, 0.055f, 0.085f }
        };
        float s = 0.5f - 0.5f * cosf(TWO_PI * u0);
        return sample_ramp_clamped(stops, 5, s);
    }
    case 9:
    default: {
        // [0] Distance Glow: uses pixel-relative exterior distance estimation
        // so sub-pixel filaments and deep minibrots glow sharply instead of
        // dissolving into noise.
        float d = dist_px > 0.0f ? dist_px : 0.0f;
        // Edge proximity in [0, 1]: 1 right on the boundary/filament, decaying outward.
        float edge = 1.0f / (1.0f + powf(d * 0.55f, 0.62f));
        // Subtle harmonic aurora in the surrounding field so structure reads clearly.
        float w = 0.5f + 0.5f * cosf(TWO_PI * u0);
        RGBf bg = {
            0.025f + 0.065f * w,
            0.055f + 0.140f * (0.5f + 0.5f * cosf(TWO_PI * (u0 + 0.25f))),
            0.145f + 0.220f * (0.5f + 0.5f * cosf(TWO_PI * (u0 + 0.55f)))
        };
        // Luminous edge ramp: deep cyan -> bright gold -> incandescent white
        const ColorStop glowStops[4] = {
            { 0.00f, 0.040f, 0.160f, 0.320f },
            { 0.42f, 0.100f, 0.720f, 0.920f },
            { 0.76f, 1.000f, 0.740f, 0.220f },
            { 1.00f, 1.000f, 0.985f, 0.940f }
        };
        RGBf fg = sample_ramp_clamped(glowStops, 4, edge);
        float blend = clamp01(powf(edge, 0.75f));
        return {
            bg.r * (1.0f - blend) + fg.r * blend,
            bg.g * (1.0f - blend) + fg.g * blend,
            bg.b * (1.0f - blend) + fg.b * blend
        };
    }
    }
}

// Smoothly cross-fade between `paletteA` and `paletteB` by `blend` in [0, 1]
// in gamma-2 linear light so complementary hues stay luminous mid-fade.
// Fast-paths to `palette_color_f` with zero overhead when not blending.
MD_INLINE RGBf palette_color_blended(int paletteA, int paletteB, float blend,
                                     float smooth_val, float dist_px, bool interior,
                                     bool logColor, float colorDensity, float colorPhase) {
    if (blend <= 0.0f || paletteB < 0 || paletteB >= PALETTE_COUNT || paletteB == paletteA) {
        return palette_color_f(paletteA, smooth_val, dist_px, interior,
                               logColor, colorDensity, colorPhase);
    }
    if (blend >= 1.0f) {
        return palette_color_f(paletteB, smooth_val, dist_px, interior,
                               logColor, colorDensity, colorPhase);
    }
    RGBf a = palette_color_f(paletteA, smooth_val, dist_px, interior,
                             logColor, colorDensity, colorPhase);
    RGBf b = palette_color_f(paletteB, smooth_val, dist_px, interior,
                             logColor, colorDensity, colorPhase);
    float om = 1.0f - blend;
    return {
        sqrtf(a.r * a.r * om + b.r * b.r * blend),
        sqrtf(a.g * a.g * om + b.g * b.g * blend),
        sqrtf(a.b * a.b * om + b.b * b.b * blend)
    };
}

// Applies directional normal-mapped 3D surface lighting from unit normal (nx, ny)
// using configurable light azimuth (deg, screen +x right, +y down) and elevation (deg).
MD_INLINE RGBf apply_shading_3d(RGBf c, float nx, float ny,
                                float lightAzDeg = DEFAULT_LIGHT_AZIMUTH,
                                float lightElDeg = DEFAULT_LIGHT_ELEVATION) {
    // Build 3D surface normal N = normalize(nx, ny, 1.15)
    float nz = 1.15f;
    float invN = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
    nx *= invN; ny *= invN; nz *= invN;

    // Directional key light L from azimuth & elevation
    const float kDegToRad = 0.01745329252f;
    float az = lightAzDeg * kDegToRad;
    float el = lightElDeg * kDegToRad;
    float cosEl = cosf(el);
    float lx = cosEl * cosf(az);
    float ly = cosEl * sinf(az);
    float lz = sinf(el);

    float diff = nx * lx + ny * ly + nz * lz;
    if (diff < 0.0f) diff = 0.0f;

    // Blinn-Phong half-vector H = normalize(L + (0, 0, 1))
    float hx = lx;
    float hy = ly;
    float hz = lz + 1.0f;
    float invH = 1.0f / sqrtf(hx * hx + hy * hy + hz * hz);
    hx *= invH; hy *= invH; hz *= invH;
    float nh = nx * hx + ny * hy + nz * hz;
    float spec = nh > 0.0f ? powf(nh, 24.0f) : 0.0f;

    // Slightly deepen ambient shadows and sharpen specular glints at grazing elevations
    // while matching the classic ~0.30 ambient / ~0.35 specular feel at default 49 deg.
    float ambient = 0.16f + 0.19f * lz;
    float shade = ambient + 0.85f * diff;
    float specStrength = 0.35f + 0.25f * (1.0f - lz);
    return {
        clamp01(c.r * shade + spec * specStrength),
        clamp01(c.g * shade + spec * specStrength),
        clamp01(c.b * shade + spec * specStrength)
    };
}

MD_INLINE unsigned int rgbf_to_bgra(RGBf c) {
    unsigned int r = (unsigned int)(clamp01(c.r) * 255.0f + 0.5f);
    unsigned int g = (unsigned int)(clamp01(c.g) * 255.0f + 0.5f);
    unsigned int b = (unsigned int)(clamp01(c.b) * 255.0f + 0.5f);
    return (0xFFu << 24) | (r << 16) | (g << 8) | b;
}
