// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// main.cpp -- Mandelbrot Explorer
//
// Native arm64 Windows 11 app: Win32 window + D3D11 (flip-model swapchain) +
// Dear ImGui HUD, with all Mandelbrot math on the GPU (CUDA). Each render
// writes into a cudaMalloc'd device buffer, which is copied to a pinned host
// buffer and uploaded to a single display texture; the finished frame is then
// composited full-screen through Dear ImGui's own draw list (AddImage), behind
// the HUD. An async render state machine keeps the UI responsive through deep
// double-double renders, always showing the last completed frame.
//
// Self-contained build: static CRT (/MT) + static cudart (-cudart static).
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <windowsx.h>
#include <d3d11.h>
#include <dxgi1_3.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cwchar>
#include <cstdlib>

#include "mandel.h"
#include "png_metadata.h"
#include "third_party/imgui/imgui.h"
#include "third_party/imgui/backends/imgui_impl_win32.h"
#include "third_party/imgui/backends/imgui_impl_dx11.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

// Forward declaration (intentionally commented out in imgui_impl_win32.h;
// per that header we copy it here to avoid dragging <windows.h> into the header).
extern LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

// ---------------------------------------------------------------------------
// Globals (single-window app).
// ---------------------------------------------------------------------------
static HWND          g_hwnd        = nullptr;
static ID3D11Device* g_device      = nullptr;
static ID3D11DeviceContext* g_ctx  = nullptr;
static IDXGIFactory2* g_factory   = nullptr;
static IDXGISwapChain1* g_swap    = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;

// Single display texture + the CUDA device buffer the kernel writes into + a
// pinned host buffer bridging device -> texture. (D3D11 TEXTURE <-> CUDA
// interop is broken on this ARM64/Blackwell/CUDA 13.5 stack -- every texture
// format returns invalid-resource-handle from GetMappedPointer -- so we use
// the proven cudaMalloc + cudaMemcpy path.)
static ID3D11Texture2D* g_tex  = nullptr;
static unsigned int*    g_dev  = nullptr;   // cudaMalloc'd; kernel writes here
static void*            g_host = nullptr;   // pinned (cudaHostAlloc); D2H target
static RenderStats*     g_devStats = nullptr; // cudaMalloc'd; per-frame min/max smooth stats
static SampleField*     g_devField = nullptr; // cudaMalloc'd; cached orbit/normal field for instant recolor
static size_t           g_devFieldCap = 0;    // allocated SampleField count
static int   g_texW = 0, g_texH = 0;
// Persistent SRV over g_tex, used to composite the fractal full-screen through
// Dear ImGui's own draw list (AddImage) -- the one path proven to render on
// this ARM64/Blackwell driver. Created once with the texture, released on destroy.
static ID3D11ShaderResourceView* g_texSrv = nullptr;

// CUDA stream for async renders.
static cudaStream_t g_stream = nullptr;

// Render state machine.
enum RenderState { RS_IDLE, RS_RENDERING };
static RenderState g_state      = RS_IDLE;
static bool  g_haveResult = false;   // g_tex holds a valid frame to show
static double g_renderStart = 0.0;
static double g_renderMs   = 0.0;
static bool  g_lastRenderInteracting = false;

// Snapshot of the view/params for the in-flight render and for the completed
// frame currently stored in g_host, so exported PNG metadata always matches
// the exact pixels written to disk.
static View         g_inflightView     = view_default();
static RenderParams g_inflightParams{};
static bool         g_inflightAutoIter = true;
static View         g_renderedView     = view_default();
static RenderParams g_renderedParams{};
static bool         g_renderedAutoIter = true;
static RenderStats  g_renderedStats{};
static bool         g_haveStats        = false;

struct FieldKey {
    View   view;
    int    wpx;
    int    hpx;
    int    maxIter;
    bool   useDD;
    bool   antialias;
    bool   hasDeriv;
    int    formula;
    int    power;
    bool   julia;
    float  juliaBlend;
    double juliaRe;
    double juliaIm;
};

static bool         g_fieldValid             = false;
static FieldKey     g_fieldKey{};
static bool         g_inflightIsRecolor      = false;
static bool         g_inflightPopulatesField = false;
static FieldKey     g_inflightFieldKey{};
static bool         g_lastRenderWasRecolor   = false;
static char         g_lastRenderError[160]   = "";

// View / controls.
static View  g_view         = view_default();
static int   g_formula      = FORMULA_MANDELBROT;
static int   g_power        = 2;
static bool  g_julia        = false;
static float g_juliaBlend   = 0.0f;   // 4D (z0, c) slice blend in [0, 1]
static int   g_juliaPreset  = 0;      // 0..JULIA_PRESET_COUNT-1, or JULIA_PRESET_COUNT = Custom
static double g_juliaRe     = kJuliaPresets[0].re;
static double g_juliaIm     = kJuliaPresets[0].im;
static View  g_savedParamView    = view_default();
static bool  g_hasSavedParamView = false;
static int   g_palette      = 0;      // 0..PALETTE_COUNT-1 (keys 1-9, 0)
static int   g_prevPalette  = 0;      // source palette during smooth interactive cross-fade
static double g_paletteFadeStart = -1e9;
static float g_paletteBlend = 0.0f;
static constexpr double PALETTE_FADE_SEC = 0.40;
static bool  g_logColor     = true;   // log-scaled coloring for deep zooms
static float g_colorDensity = 1.0f;   // color cycle speed multiplier
static float g_colorPhase   = 0.0f;   // cyclic phase offset [0, 1)
static bool  g_colorCycle   = false;  // live color-phase cycling (key C)
static float g_cycleSpeed   = 0.25f;  // phase cycles per second (negative reverses)
static double g_lastCycleTickSec = 0.0;
static bool  g_phaseSliderActive = false;
static bool  g_shading3D    = false;  // normal-mapped 3D surface lighting
static float g_lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;   // degrees [0, 360)
static float g_lightElevation = DEFAULT_LIGHT_ELEVATION; // degrees [5, 85]
static bool  g_lightOrbit     = false;  // live 60 fps 3D light azimuth orbit
static float g_lightOrbitSpeed = 30.0f; // degrees per second (-180..+180)
static bool  g_lightBreathe   = false;  // live smooth elevation breathing (68 <-> 12 deg)
static float g_lightBreathePhase = 0.0f;// breathing cycle phase in [0, 1)
static double g_lastLightTickSec = 0.0;
static bool  g_lightAzSliderActive = false;
static bool  g_lightElSliderActive = false;
static bool  g_antialias    = false;  // 2x2 rotated-grid supersampling
static bool  g_showLegend   = false;  // bottom horizontal palette legend (key L)
static bool  g_autoIter     = true;
static int   g_manualIter   = 1024;
static int   g_curIter      = 256;
static bool  g_dirty        = true;   // need a (re)render
static double g_lastInputSec = -1e9;
static const char* g_viewInputError = nullptr;

// Switch from 64-bit double to 128-bit double-double below this view width
// (~110 double ULPs per pixel even on a 4K display).
static constexpr double DD_WIDTH_THRESHOLD = 5e-11;

// Input state.
static bool g_lmbDown = false;
static int  g_lastMX = 0, g_lastMY = 0;
static int  g_clientW = 0, g_clientH = 0;
static bool g_deviceRemoved = false;

// High-resolution clock.
static LARGE_INTEGER g_qpcFreq = {};
static double nowSec() {
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)g_qpcFreq.QuadPart;
}

// ---------------------------------------------------------------------------
// Iteration count. Default view (width 3.5) -> 256;
// grows with zoom. While interacting we render at half the iterations for a
// snappy preview, then re-render at full quality once the input settles.
// ---------------------------------------------------------------------------
static int fullIterations() {
    double w = g_view.width; if (w <= 0.0) w = 3.5;
    double z = log10(3.5 / w);
    if (z < 0.0) z = 0.0;
    double it = 256.0 * (1.0 + 2.0 * z + 0.08 * z * z);
    int full = (int)it;
    if (full < 256)   full = 256;
    if (full > 32768) full = 32768;
    return full;
}
static bool interacting() { return (nowSec() - g_lastInputSec) < 0.3; }

// ---------------------------------------------------------------------------
// Zoom / pan math (host, in double-double so center precision never limits
// depth). Screen origin top-left, +y down; the view maps the top row to the
// LOWER imag (standard screen orientation, +y down).
// ---------------------------------------------------------------------------
// Screen -> plane offset mapping (matches the kernel, top row = LOWER imag,
// positive angle rotates the displayed fractal clockwise on screen):
//   d_re =  dx * cos(angle) + dy * sin(angle)
//   d_im = -dx * sin(angle) + dy * cos(angle)
static constexpr double kPi = 3.14159265358979323846;

static double wrapAngleRad(double rad) {
    rad = fmod(rad, 2.0 * kPi);
    if (rad <= -kPi) rad += 2.0 * kPi;
    if (rad >   kPi) rad -= 2.0 * kPi;
    if (fabs(rad) < 1e-12) rad = 0.0;
    return rad;
}

static void rotateByDeg(double deltaDeg) {
    double curDeg = g_view.angle * (180.0 / kPi);
    double nextDeg = round((curDeg + deltaDeg) * 100.0) / 100.0;
    g_view.angle = wrapAngleRad(nextDeg * (kPi / 180.0));
    g_lastInputSec = nowSec();
    g_dirty = true;
}

static void zoomAt(int mx, int my, double factor) {
    int W = g_clientW, H = g_clientH;
    if (W <= 0 || H <= 0) return;
    double w = g_view.width;
    double step = w / W;
    double sx = (mx - 0.5 * W) * step;
    double sy = (my - 0.5 * H) * step;
    double c = cos(g_view.angle), s = sin(g_view.angle);
    double dre =  sx * c + sy * s;
    double dim = -sx * s + sy * c;
    // Target point (kept fixed under the cursor) in dd.
    dd t_re = dd_add(g_view.cx, dd_make(dre));
    dd t_im = dd_add(g_view.cy, dd_make(dim));
    // new_center = target + (center - target)/factor
    double invf = 1.0 / factor;
    g_view.cx = dd_add(t_re, dd_mul(dd_sub(g_view.cx, t_re), dd_make(invf)));
    g_view.cy = dd_add(t_im, dd_mul(dd_sub(g_view.cy, t_im), dd_make(invf)));
    g_view.width *= invf;
    g_lastInputSec = nowSec();
    g_dirty = true;
}

static void panBy(int dx, int dy) {
    int W = g_clientW, H = g_clientH;
    if (W <= 0 || H <= 0) return;
    double step = g_view.width / W;
    double sx = dx * step;
    double sy = dy * step;
    double c = cos(g_view.angle), s = sin(g_view.angle);
    double dre =  sx * c + sy * s;
    double dim = -sx * s + sy * c;
    // Dragging right/down moves the center left/up in rotated plane units.
    g_view.cx = dd_sub(g_view.cx, dd_make(dre));
    g_view.cy = dd_sub(g_view.cy, dd_make(dim));
    g_lastInputSec = nowSec();
    g_dirty = true;
}

// Zoom about the view CENTER (the center stays fixed; only the width changes).
// factor > 1 zooms in, factor < 1 zooms out. Used by the [ and ] keys.
static void zoomCenter(double factor) {
    if (g_view.width <= 0.0 || factor <= 0.0) return;
    g_view.width /= factor;
    g_lastInputSec = nowSec();
    g_dirty = true;
}

static void toggleColorCycle() {
    g_colorCycle = !g_colorCycle;
    g_lastCycleTickSec = g_colorCycle ? nowSec() : 0.0;
    if (g_colorCycle) g_dirty = true;
}

static void adjustCycleSpeed(float delta) {
    float next = roundf((g_cycleSpeed + delta) * 20.0f) / 20.0f;
    if (next < -2.0f) next = -2.0f;
    if (next >  2.0f) next =  2.0f;
    if (fabsf(next) < 1e-4f) next = 0.0f;
    g_cycleSpeed = next;
}

static void resetViewToCurrentFractal() {
    g_view = view_default_for(g_formula, g_power, g_julia);
    g_viewInputError = nullptr;
    g_dirty = true;
    g_lastInputSec = nowSec();
}

static void toggleJuliaMode(bool allowCursorPick) {
    if (!g_julia) {
        g_savedParamView = g_view;
        g_hasSavedParamView = true;
        if (allowCursorPick && g_hwnd && g_clientW > 0 && g_clientH > 0 &&
            (!ImGui::GetCurrentContext() || !ImGui::GetIO().WantCaptureMouse)) {
            POINT p;
            if (GetCursorPos(&p) && ScreenToClient(g_hwnd, &p) &&
                p.x >= 0 && p.x < g_clientW && p.y >= 0 && p.y < g_clientH) {
                double w = g_view.width > 0.0 ? g_view.width : 3.5;
                double step = w / g_clientW;
                double sx = (p.x - 0.5 * g_clientW) * step;
                double sy = (p.y - 0.5 * g_clientH) * step;
                double c = cos(g_view.angle), s = sin(g_view.angle);
                g_juliaRe = (g_view.cx.hi + g_view.cx.lo) + ( sx * c + sy * s);
                g_juliaIm = (g_view.cy.hi + g_view.cy.lo) + (-sx * s + sy * c);
                g_juliaPreset = JULIA_PRESET_COUNT; // Custom
            }
        }
        g_julia = true;
        g_juliaBlend = 1.0f;
        resetViewToCurrentFractal();
    } else {
        g_julia = false;
        g_juliaBlend = 0.0f;
        if (g_hasSavedParamView) {
            g_view = g_savedParamView;
            g_hasSavedParamView = false;
        } else {
            g_view = view_default_for(g_formula, g_power, false);
        }
        g_viewInputError = nullptr;
        g_dirty = true;
        g_lastInputSec = nowSec();
    }
}

// ---------------------------------------------------------------------------
// A / Z : snap the iteration count to the adjacent power of two.
//
// We snap the CURRENT EFFECTIVE count (auto value if Auto is on, else the pinned
// manual value) so the result is always "what I'm looking at, rounded to a power
// of two" — pressing A never surprises you by lowering the count. Supported range
// is the slider's [64, 65536] = [2^6, 2^16]. A walks UP to the next power of two
// above, Z walks DOWN to the next below, so mashing A/Z steps
// 64 -> 128 -> 256 -> ... -> 65536 (and back). Both force "auto iterations" off
// so the pinned value actually takes effect.
// ---------------------------------------------------------------------------
static int currentFullIter() {
    return g_autoIter ? fullIterations() : g_manualIter;
}

static void snapIterUp() {
    int v = currentFullIter();
    int p = 64;
    while (p <= 65536 && p <= v) p *= 2;   // smallest 2^k strictly > v
    if (p > 65536) p = 65536;             // already at the top -> clamp
    g_manualIter = p;
    g_autoIter = false;
    g_dirty = true;
}

static void snapIterDown() {
    int v = currentFullIter();
    int p = 65536;
    while (p >= 64 && p >= v) p /= 2;     // largest 2^k strictly < v
    if (p < 64) p = 64;                   // already at the bottom -> clamp
    g_manualIter = p;
    g_autoIter = false;
    g_dirty = true;
}

// ---------------------------------------------------------------------------
// Graphics setup / teardown.
// ---------------------------------------------------------------------------
static bool createDisplayTexture(int w, int h) {
    // D3D display texture (sampled by the blit).
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w; td.Height = h;
    td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8X8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = 0;
    if (FAILED(g_device->CreateTexture2D(&td, nullptr, &g_tex))) return false;
    D3D11_SHADER_RESOURCE_VIEW_DESC svd{};
    svd.Format = td.Format;
    svd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    svd.Texture2D.MipLevels = 1;
    if (FAILED(g_device->CreateShaderResourceView(g_tex, &svd, &g_texSrv))) return false;
    // CUDA device buffer + pinned host buffer, sized for this client size.
    size_t bytes = (size_t)w * h * 4;
    if (cudaMalloc((void**)&g_dev, bytes) != cudaSuccess) return false;
    if (cudaHostAlloc(&g_host, bytes, cudaHostAllocDefault) != cudaSuccess) return false;
    g_texW = w; g_texH = h;
    return true;
}

static void destroyFieldBuffer() {
    if (g_devField) { cudaFree(g_devField); g_devField = nullptr; }
    g_devFieldCap = 0;
    g_fieldValid = false;
}

static bool ensureFieldBuffer(size_t samples) {
    if (samples <= g_devFieldCap && g_devField) return true;
    destroyFieldBuffer();
    if (cudaMalloc((void**)&g_devField, samples * sizeof(SampleField)) != cudaSuccess) {
        g_devField = nullptr;
        g_devFieldCap = 0;
        return false;
    }
    g_devFieldCap = samples;
    return true;
}

static bool fieldMatches(const View& view, int wpx, int hpx,
                         const RenderParams& params, bool needDeriv) {
    if (!g_fieldValid || !g_devField) return false;
    if (g_fieldKey.wpx != wpx || g_fieldKey.hpx != hpx) return false;
    if (g_fieldKey.maxIter != params.maxIter) return false;
    if (g_fieldKey.useDD != params.useDD) return false;
    if (g_fieldKey.antialias != params.antialias) return false;
    if (needDeriv && !g_fieldKey.hasDeriv) return false;
    if (g_fieldKey.formula != params.formula || g_fieldKey.power != params.power ||
        g_fieldKey.julia != params.julia || g_fieldKey.juliaBlend != params.juliaBlend) return false;
    if (params.juliaBlend > 0.0f &&
        (g_fieldKey.juliaRe != params.juliaRe || g_fieldKey.juliaIm != params.juliaIm))
        return false;
    return g_fieldKey.view.cx.hi == view.cx.hi &&
           g_fieldKey.view.cx.lo == view.cx.lo &&
           g_fieldKey.view.cy.hi == view.cy.hi &&
           g_fieldKey.view.cy.lo == view.cy.lo &&
           g_fieldKey.view.width == view.width &&
           g_fieldKey.view.angle == view.angle;
}

static void destroyDisplayTexture() {
    destroyFieldBuffer();
    if (g_texSrv) { g_texSrv->Release(); g_texSrv = nullptr; }
    if (g_tex)  { g_tex->Release();    g_tex  = nullptr; }
    if (g_dev)  { cudaFree(g_dev);     g_dev  = nullptr; }
    if (g_host) { cudaFreeHost(g_host); g_host = nullptr; }
    g_texW = g_texH = 0;
}

static bool createSwapchain(int w, int h) {
    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.BufferCount = 2;
    scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    scd.Width = w; scd.Height = h;
    if (FAILED(g_factory->CreateSwapChainForHwnd(g_device, g_hwnd, &scd, nullptr, nullptr, &g_swap)))
        return false;
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(g_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb))) return false;
    g_device->CreateRenderTargetView(bb, nullptr, &g_rtv);
    bb->Release();
    return g_rtv != nullptr;
}

static void destroySwapchain() {
    if (g_rtv) { g_rtv->Release(); g_rtv = nullptr; }
    if (g_swap) { g_swap->Release(); g_swap = nullptr; }
}

// Full graphics init for a given client size. Returns false on hard failure.
static bool initGraphics(int w, int h) {
    UINT flags = 0;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
                                 nullptr, 0, D3D11_SDK_VERSION, &g_device, &fl, &g_ctx)))
        return false;
    if (FAILED(CreateDXGIFactory2(0, __uuidof(IDXGIFactory2), (void**)&g_factory)))
        return false;
    if (!createSwapchain(w, h)) return false;
    if (!createDisplayTexture(w, h)) return false;
    if (cudaMalloc((void**)&g_devStats, sizeof(RenderStats)) != cudaSuccess) return false;
    return true;
}

static void shutdownGraphics() {
    if (g_devStats) { cudaFree(g_devStats); g_devStats = nullptr; }
    destroyDisplayTexture();
    destroySwapchain();
    if (g_ctx) { g_ctx->Release(); g_ctx = nullptr; }
    if (g_device) { g_device->Release(); g_device = nullptr; }
    if (g_factory) { g_factory->Release(); g_factory = nullptr; }
}

// ---------------------------------------------------------------------------
// Async render state machine.
// ---------------------------------------------------------------------------
static void launchRender() {
    if (g_state != RS_IDLE) return;
    // Honor the user's manual iteration count when auto is off; only in auto
    // mode do we scale with zoom depth (and drop to a half-iteration preview
    // while the mouse is moving). Likewise, skip 2x2 AA during active drags
    // and settle to full 2x2 once input pauses.
    int full = g_autoIter ? fullIterations() : g_manualIter;
    int it = full;
    bool active = interacting();
    bool interIter = g_autoIter && active;
    bool interAA   = g_antialias && active;
    if (interIter) it = (full / 2) < 32 ? 32 : (full / 2);
    g_curIter = it;
    g_lastRenderInteracting = interIter || interAA;

    bool fadingPal = (g_paletteFadeStart > 0.0 && g_prevPalette != g_palette && g_paletteBlend > 0.0f && g_paletteBlend < 1.0f);

    RenderParams params{};
    params.maxIter      = it;
    params.palette      = fadingPal ? g_prevPalette : g_palette;
    params.paletteB     = fadingPal ? g_palette : -1;
    params.paletteBlend = fadingPal ? g_paletteBlend : 0.0f;
    params.useDD        = (g_view.width < DD_WIDTH_THRESHOLD);
    params.logColor     = g_logColor;
    params.colorDensity = g_colorDensity;
    params.colorPhase   = g_colorPhase;
    params.shading3D      = g_shading3D;
    params.antialias      = g_antialias && !active;
    params.formula        = g_formula;
    params.power          = g_power;
    params.julia          = (g_juliaBlend > 0.0f);
    params.juliaBlend     = g_juliaBlend;
    params.juliaRe        = g_juliaRe;
    params.juliaIm        = g_juliaIm;
    params.lightAzimuth   = g_lightAzimuth;
    params.lightElevation = g_lightElevation;

    bool needDeriv = params.shading3D ||
                     (params.palette == PALETTE_DISTANCE_GLOW) ||
                     (params.paletteBlend > 0.0f && params.paletteB == PALETTE_DISTANCE_GLOW);

    g_inflightView           = g_view;
    g_inflightParams         = params;
    g_inflightAutoIter       = g_autoIter;
    g_inflightIsRecolor      = false;
    g_inflightPopulatesField = false;

    g_renderStart = nowSec();
    g_dirty = false;   // a render is now in flight; stop re-launching every frame
    g_lastRenderError[0] = '\0';

    if (fieldMatches(g_view, g_texW, g_texH, params, needDeriv)) {
        // Fast path: reuse cached GPU orbit/normal field for instant recolor.
        mandel_recolor_field(g_dev, g_devField, g_texW, g_texH, params, (void*)g_stream);
        g_inflightIsRecolor = true;
    } else {
        // Always capture the orbit/normal field on settled renders (including
        // 2x2 AA, which now uses the same two-pass adaptive AA + symmetry path)
        // so pressing C or tweaking color settings never triggers a second
        // orbit render. Falls back to mandel_render if VRAM allocation fails.
        bool captureField = !active;
        size_t fieldSamples = (size_t)g_texW * (size_t)g_texH * (size_t)(params.antialias ? 4 : 1);
        if (captureField && ensureFieldBuffer(fieldSamples)) {
            g_fieldValid = false;
            g_inflightPopulatesField = true;
            g_inflightFieldKey = {
                g_view, g_texW, g_texH, params.maxIter,
                params.useDD, params.antialias, needDeriv,
                params.formula, params.power, params.julia,
                params.juliaBlend, params.juliaRe, params.juliaIm
            };
            mandel_render_field(g_devField, g_texW, g_texH, params, g_view, (void*)g_stream, g_devStats);
            mandel_recolor_field(g_dev, g_devField, g_texW, g_texH, params, (void*)g_stream);
        } else {
            mandel_render(g_dev, g_devStats, g_texW, g_texH, params, g_view, (void*)g_stream);
        }
    }
    cudaGetLastError();   // flush any pending async error so it can't surface later as a false positive
    g_state = RS_RENDERING;
}

static void pollRender() {
    if (g_state != RS_RENDERING) return;
    // Fast cached recolor finishes in ~1 ms; synchronize inline so we never miss
    // the current VSync and drop to 30 fps during smooth color cycling.
    cudaError_t q = g_inflightIsRecolor ? cudaStreamSynchronize(g_stream)
                                        : cudaStreamQuery(g_stream);
    if (q == cudaErrorNotReady) return;   // kernel still running
    bool wasRecolor = g_inflightIsRecolor;
    bool populatedField = g_inflightPopulatesField;
    g_inflightIsRecolor = false;
    g_inflightPopulatesField = false;
    if (q != cudaSuccess) {
        snprintf(g_lastRenderError, sizeof(g_lastRenderError),
                 "CUDA render error: %s", cudaGetErrorString(q));
        g_state = RS_IDLE;
        return;
    }

    size_t bytes = (size_t)g_texW * g_texH * 4;
    cudaError_t cp = cudaMemcpy(g_host, g_dev, bytes, cudaMemcpyDeviceToHost);
    if (cp != cudaSuccess) {
        g_state = RS_IDLE;          // keep showing the old frame
        return;
    }
    if (populatedField) {
        g_fieldKey = g_inflightFieldKey;
        g_fieldValid = true;
    }
    if (!wasRecolor && g_devStats &&
        cudaMemcpy(&g_renderedStats, g_devStats, sizeof(RenderStats),
                   cudaMemcpyDeviceToHost) == cudaSuccess) {
        g_haveStats = true;
    }
    // Upload the finished frame to the display texture (in-order on the
    // immediate context; safe to sample on the next renderFrame).
    g_ctx->UpdateSubresource(g_tex, 0, nullptr, g_host, g_texW * 4,
                             (size_t)g_texW * g_texH * 4);
    g_renderedView         = g_inflightView;
    g_renderedParams       = g_inflightParams;
    g_renderedAutoIter     = g_inflightAutoIter;
    g_haveResult           = true;
    g_lastRenderWasRecolor = wasRecolor;
    g_renderMs             = (nowSec() - g_renderStart) * 1000.0;
    g_state                = RS_IDLE;
    // If we rendered a low-iter preview while interacting, re-render at full
    // quality now that the input has settled.
    if (g_lastRenderInteracting && !interacting()) g_dirty = true;
}

// ---------------------------------------------------------------------------
// Save the displayed frame to PNG with embedded EXIF, XMP/IPTC, and tEXt metadata.
// ---------------------------------------------------------------------------
static void makeCaptureFilename(const SYSTEMTIME& st, char* out, size_t outSize) {
    snprintf(out, outSize, "mandelbrot-%04u%02u%02u-%02u%02u%02u.png",
             st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    if (GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES) {
        for (int n = 1; n < 1000; ++n) {
            char candidate[512];
            snprintf(candidate, sizeof(candidate), "mandelbrot-%04u%02u%02u-%02u%02u%02u-%d.png",
                     st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, n);
            if (GetFileAttributesA(candidate) == INVALID_FILE_ATTRIBUTES) {
                snprintf(out, outSize, "%s", candidate);
                break;
            }
        }
    }
}

static bool savePNG(const char* path, const SYSTEMTIME& localTime) {
    if (!g_haveResult || !g_host) return false;
    int W = g_texW, H = g_texH;
    size_t rowBytes = (size_t)W * 4;
    unsigned char* buf = (unsigned char*)malloc(rowBytes * H);
    if (!buf) return false;
    // g_host holds the last completed frame, tightly packed B8G8R8X8.
    const unsigned char* src = (const unsigned char*)g_host;
    for (int y = 0; y < H; ++y) {
        const unsigned char* s = src + (size_t)y * rowBytes;
        unsigned char* d = buf + (size_t)y * rowBytes;
        for (int x = 0; x < W; ++x) {
            d[x * 4 + 0] = s[x * 4 + 2];  // R
            d[x * 4 + 1] = s[x * 4 + 1];  // G
            d[x * 4 + 2] = s[x * 4 + 0];  // B
            d[x * 4 + 3] = 255;           // A
        }
    }
    int pngLen = 0;
    unsigned char* rawPng = stbi_write_png_to_mem(buf, (int)rowBytes, W, H, 4, &pngLen);
    free(buf);
    if (!rawPng) return false;

    ExportMetadata meta{};
    meta.view      = g_renderedView;
    meta.params    = g_renderedParams;
    meta.autoIter  = g_renderedAutoIter;
    meta.localTime = localTime;

    bool ok = png_meta::writePngWithMetadata(path, rawPng, pngLen, meta);
    STBIW_FREE(rawPng);
    return ok;
}

// ---------------------------------------------------------------------------
// ImGui.
// ---------------------------------------------------------------------------
static void selectPalette(int newPal) {
    if (newPal < 0) newPal = 0;
    if (newPal >= PALETTE_COUNT) newPal = PALETTE_COUNT - 1;
    if (newPal == g_palette) return;
    // Smoothly cross-fade over 0.40s when a cached GPU SampleField is ready
    // (and has derivatives if fading to/from Distance Glow).
    bool needDeriv = g_shading3D || (g_palette == PALETTE_DISTANCE_GLOW) || (newPal == PALETTE_DISTANCE_GLOW);
    if (g_fieldValid && (!needDeriv || g_fieldKey.hasDeriv)) {
        g_prevPalette = g_palette;
        g_paletteFadeStart = nowSec();
        g_paletteBlend = 0.01f;
    } else {
        g_paletteFadeStart = -1e9;
        g_paletteBlend = 0.0f;
    }
    g_palette = newPal;
    g_dirty = true;
}

static void showUI() {
    char centerBuf[128];
    {
        // 17 significant digits of the dd center.
        double re = g_view.cx.hi + g_view.cx.lo;
        double im = g_view.cy.hi + g_view.cy.lo;
        snprintf(centerBuf, sizeof(centerBuf), "%.17g  +  %.17g i", re, im);
    }
    double zoomLevel = 3.5 / (g_view.width > 0 ? g_view.width : 3.5);
    static double centerReInput = -0.75;
    static double centerImInput = 0.0;
    static double zoomInput = 1.0;
    static double juliaReInput = kJuliaPresets[0].re;
    static double juliaImInput = kJuliaPresets[0].im;
    static bool centerReActive = false;
    static bool centerImActive = false;
    static bool zoomActive = false;
    static bool juliaReActive = false;
    static bool juliaImActive = false;

    // Fixed width, height auto-fits the content: the panel always contains every
    // line (wrapped where needed) with no clipping and no scrollbar. Width is
    // pinned (min == max) so nothing can be resized into a clip; AlwaysAutoResize
    // also overrides any smaller size saved in imgui.ini.
    ImGui::SetNextWindowSizeConstraints(ImVec2(560, 0), ImVec2(560, 4000));
    ImGui::Begin("Mandelbrot Explorer", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::Text("Mandelbrot Explorer");
    ImGui::Separator();
    ImGui::Text("Precision:  %s", g_view.width < DD_WIDTH_THRESHOLD ? "double-double (128-bit)" : "double (64-bit)");
    if (zoomLevel >= 1e6)
        ImGui::Text("Zoom level: %.3e x", zoomLevel);
    else
        ImGui::Text("Zoom level: %.3f x", zoomLevel);
    ImGui::Text("Iterations: %d%s", g_curIter, g_autoIter ? " (auto)" : "");
    ImGui::TextWrapped("Center:     %s", centerBuf);
    char timeBuf[128];
    if (g_state == RS_RENDERING)
        snprintf(timeBuf, sizeof(timeBuf), "%s (%.1f ms so far)",
                 g_inflightPopulatesField ? "rendering orbits..." : "rendering...",
                 (nowSec() - g_renderStart) * 1000.0);
    else if (g_lastRenderWasRecolor)
        snprintf(timeBuf, sizeof(timeBuf), "last render: %.1f ms (cached recolor)", g_renderMs);
    else
        snprintf(timeBuf, sizeof(timeBuf), "last render: %.1f ms", g_renderMs);
    ImGui::Text("%s", timeBuf);
    if (g_lastRenderError[0] != '\0') {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.35f, 1.0f));
        ImGui::TextWrapped("%s", g_lastRenderError);
        ImGui::PopStyleColor();
    }
    if (zoomLevel > 1e26) {
        // TextColored does NOT wrap (it would clip at the panel edge), so build a
        // wrapping colored paragraph instead: push the text color, TextWrapped, pop.
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.78f, 0.2f, 1.0f));
        ImGui::TextWrapped("Approaching the 128-bit double-double precision limit (~1e28x): "
            "pixel spacing is nearing ~106-bit resolution, so fine structure may block or flatten.");
        ImGui::PopStyleColor();
    }
    ImGui::Separator();

    // Fractal formula, integer power, and orthogonal Julia mode.
    ImGui::SetNextItemWidth(300);
    if (ImGui::Combo("Formula", &g_formula, kFormulaNames, FORMULA_COUNT)) {
        g_hasSavedParamView = false;
        resetViewToCurrentFractal();
    }
    ImGui::SameLine();
    bool juliaCheck = g_julia;
    if (ImGui::Checkbox("Julia (J)", &juliaCheck)) {
        toggleJuliaMode(false);
    }

    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderInt("Power (d)", &g_power, POWER_MIN, POWER_MAX, "z^%d")) {
        g_hasSavedParamView = false;
        resetViewToCurrentFractal();
    }

    float angleDeg = (float)(g_view.angle * (180.0 / kPi));
    if (fabsf(angleDeg) < 1e-3f) angleDeg = 0.0f;
    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderFloat("Rotation (< / >)", &angleDeg, -180.0f, 180.0f, "%.1f deg")) {
        g_view.angle = wrapAngleRad((double)angleDeg * (kPi / 180.0));
        g_lastInputSec = nowSec();
        g_dirty = true;
    }
    if (fabs(g_view.angle) > 1e-6) {
        ImGui::SameLine();
        if (ImGui::SmallButton("0 deg")) {
            g_view.angle = 0.0;
            g_lastInputSec = nowSec();
            g_dirty = true;
        }
    }

    if (g_julia) {
        static const char* kJuliaPresetLabels[JULIA_PRESET_COUNT + 1] = {
            kJuliaPresets[0].name, kJuliaPresets[1].name,
            kJuliaPresets[2].name, kJuliaPresets[3].name,
            kJuliaPresets[4].name, kJuliaPresets[5].name,
            kJuliaPresets[6].name, kJuliaPresets[7].name,
            "Custom"
        };
        ImGui::SetNextItemWidth(330);
        if (ImGui::Combo("Julia preset", &g_juliaPreset, kJuliaPresetLabels, JULIA_PRESET_COUNT + 1)) {
            if (g_juliaPreset >= 0 && g_juliaPreset < JULIA_PRESET_COUNT) {
                g_juliaRe = kJuliaPresets[g_juliaPreset].re;
                g_juliaIm = kJuliaPresets[g_juliaPreset].im;
                g_juliaBlend = 1.0f;
                resetViewToCurrentFractal();
            }
        }
        ImGui::SetNextItemWidth(240);
        if (ImGui::SliderFloat("4D slice", &g_juliaBlend, 0.0f, 1.0f, "%.2f (Param -> Julia)")) {
            double om = 1.0 - (double)g_juliaBlend;
            g_view.cx = dd_make(om * g_juliaRe);
            g_view.cy = dd_make(om * g_juliaIm);
            g_lastInputSec = nowSec();
            g_dirty = true;
        }
        if (!juliaReActive) juliaReInput = g_juliaRe;
        if (!juliaImActive) juliaImInput = g_juliaIm;
        ImGui::SetNextItemWidth(165);
        if (ImGui::InputDouble("Re##julia", &juliaReInput, 0.0, 0.0, "%.12g",
                               ImGuiInputTextFlags_EnterReturnsTrue)) {
            if (std::isfinite(juliaReInput)) {
                g_juliaRe = juliaReInput;
                g_juliaPreset = JULIA_PRESET_COUNT;
                g_dirty = true;
                g_lastInputSec = nowSec();
            }
        }
        juliaReActive = ImGui::IsItemActive();
        ImGui::SameLine();
        ImGui::SetNextItemWidth(165);
        if (ImGui::InputDouble("Im##julia", &juliaImInput, 0.0, 0.0, "%.12g",
                               ImGuiInputTextFlags_EnterReturnsTrue)) {
            if (std::isfinite(juliaImInput)) {
                g_juliaIm = juliaImInput;
                g_juliaPreset = JULIA_PRESET_COUNT;
                g_dirty = true;
                g_lastInputSec = nowSec();
            }
        }
        juliaImActive = ImGui::IsItemActive();
        ImGui::TextWrapped("Enter to apply Julia c. Press J over parameter view to inspect a cursor point's Julia set.");
    }
    ImGui::Separator();

    if (ImGui::CollapsingHeader("View coordinates")) {
        if (!centerReActive) centerReInput = g_view.cx.hi + g_view.cx.lo;
        ImGui::SetNextItemWidth(240);
        if (ImGui::InputDouble("Center real", &centerReInput, 0.0, 0.0, "%.17g",
                               ImGuiInputTextFlags_EnterReturnsTrue)) {
            if (std::isfinite(centerReInput)) {
                g_view.cx = dd_make(centerReInput);
                g_viewInputError = nullptr;
                g_lastInputSec = nowSec();
                g_dirty = true;
            } else {
                g_viewInputError = "Center real must be a finite number.";
            }
        }
        centerReActive = ImGui::IsItemActive();

        if (!centerImActive) centerImInput = g_view.cy.hi + g_view.cy.lo;
        ImGui::SetNextItemWidth(240);
        if (ImGui::InputDouble("Center imaginary", &centerImInput, 0.0, 0.0, "%.17g",
                               ImGuiInputTextFlags_EnterReturnsTrue)) {
            if (std::isfinite(centerImInput)) {
                g_view.cy = dd_make(centerImInput);
                g_viewInputError = nullptr;
                g_lastInputSec = nowSec();
                g_dirty = true;
            } else {
                g_viewInputError = "Center imaginary must be a finite number.";
            }
        }
        centerImActive = ImGui::IsItemActive();

        if (!zoomActive) zoomInput = zoomLevel;
        ImGui::SetNextItemWidth(240);
        if (ImGui::InputDouble("Zoom level (x)", &zoomInput, 0.0, 0.0, "%.17g",
                               ImGuiInputTextFlags_EnterReturnsTrue)) {
            if (std::isfinite(zoomInput) && zoomInput > 0.0) {
                double width = 3.5 / zoomInput;
                if (std::isfinite(width) && width > 0.0) {
                    g_view.width = width;
                    g_viewInputError = nullptr;
                    g_lastInputSec = nowSec();
                    g_dirty = true;
                } else {
                    g_viewInputError = "Zoom level must produce a finite, positive view width.";
                }
            } else {
                g_viewInputError = "Zoom level must be a positive finite number.";
            }
        }
        zoomActive = ImGui::IsItemActive();
        if (g_viewInputError) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.35f, 1.0f));
            ImGui::TextWrapped("%s", g_viewInputError);
            ImGui::PopStyleColor();
        }
        ImGui::TextWrapped("Press Enter to apply. Zoom level is relative to width 3.5.");
    } else {
        centerReActive = false;
        centerImActive = false;
        zoomActive = false;
    }
    ImGui::Separator();

    ImGui::SetNextItemWidth(260);
    int uiPalette = g_palette;
    if (ImGui::Combo("Palette (1-9, 0)", &uiPalette, kPaletteNames, PALETTE_COUNT)) {
        selectPalette(uiPalette);
    }

    if (ImGui::Checkbox("Log color scale", &g_logColor)) g_dirty = true;
    ImGui::SameLine();
    if (ImGui::Checkbox("3D shading", &g_shading3D)) g_dirty = true;
    ImGui::SameLine();
    if (ImGui::Checkbox("AA 2x2", &g_antialias)) g_dirty = true;

    ImGui::Checkbox("Palette legend (L)", &g_showLegend);
    ImGui::SameLine();
    if (ImGui::Checkbox("Cycle colors (C)", &g_colorCycle)) {
        g_lastCycleTickSec = g_colorCycle ? nowSec() : 0.0;
        if (g_colorCycle) g_dirty = true;
    }

    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderFloat("Color density", &g_colorDensity, 0.2f, 4.0f, "%.2fx",
                           ImGuiSliderFlags_Logarithmic)) g_dirty = true;
    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderFloat("Color phase", &g_colorPhase, 0.0f, 1.0f, "%.2f")) g_dirty = true;
    g_phaseSliderActive = ImGui::IsItemActive();
    ImGui::SetNextItemWidth(200);
    ImGui::SliderFloat("Cycle speed (X/V)", &g_cycleSpeed, -2.0f, 2.0f, "%.2f cyc/s");

    if (g_shading3D) {
        ImGui::SetNextItemWidth(200);
        if (ImGui::SliderFloat("Light azimuth", &g_lightAzimuth, 0.0f, 360.0f, "%.0f deg")) {
            g_dirty = true;
        }
        g_lightAzSliderActive = ImGui::IsItemActive();

        ImGui::SetNextItemWidth(200);
        if (ImGui::SliderFloat("Light elevation", &g_lightElevation, 5.0f, 85.0f, "%.0f deg")) {
            g_dirty = true;
        }
        g_lightElSliderActive = ImGui::IsItemActive();
        if (fabsf(g_lightAzimuth - DEFAULT_LIGHT_AZIMUTH) > 0.5f ||
            fabsf(g_lightElevation - DEFAULT_LIGHT_ELEVATION) > 0.5f) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset light")) {
                g_lightAzimuth = DEFAULT_LIGHT_AZIMUTH;
                g_lightElevation = DEFAULT_LIGHT_ELEVATION;
                g_lightOrbit = false;
                g_lightBreathe = false;
                g_dirty = true;
            }
        }

        if (ImGui::Checkbox("Orbit light", &g_lightOrbit)) {
            if (g_lightOrbit) { g_lastLightTickSec = nowSec(); g_dirty = true; }
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Breathe elevation", &g_lightBreathe)) {
            if (g_lightBreathe) {
                float u = (g_lightElevation - 40.0f) / 28.0f;
                if (u < -1.0f) u = -1.0f;
                if (u >  1.0f) u =  1.0f;
                g_lightBreathePhase = acosf(u) / (float)(2.0 * kPi);
                g_lastLightTickSec = nowSec();
                g_dirty = true;
            }
        }
        if (g_lightOrbit) {
            ImGui::SetNextItemWidth(200);
            ImGui::SliderFloat("Orbit speed", &g_lightOrbitSpeed, -180.0f, 180.0f, "%.0f deg/s");
        }
    } else {
        g_lightAzSliderActive = false;
        g_lightElSliderActive = false;
    }

    if (ImGui::Checkbox("Auto iterations", &g_autoIter)) g_dirty = true;
    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderInt("Iterations", &g_manualIter, 64, 65536)) {
        g_autoIter = false;
        g_dirty = true;
    }

    static char lastSavedMsg[560] = "";
    static double lastSavedSec = -1e9;
    if (ImGui::Button("Save PNG", ImVec2(140, 0))) {
        SYSTEMTIME st{};
        GetLocalTime(&st);
        char path[512];
        makeCaptureFilename(st, path, sizeof(path));
        if (savePNG(path, st)) {
            snprintf(lastSavedMsg, sizeof(lastSavedMsg), "Saved %s", path);
            lastSavedSec = nowSec();
        } else {
            snprintf(lastSavedMsg, sizeof(lastSavedMsg), "Failed to save %s", path);
            lastSavedSec = nowSec();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset view", ImVec2(140, 0))) {
        resetViewToCurrentFractal();
    }
    if ((nowSec() - lastSavedSec) < 5.0 && lastSavedMsg[0] != '\0') {
        ImGui::TextWrapped("%s", lastSavedMsg);
    }
    ImGui::Separator();
    ImGui::TextWrapped("1-9, 0: palettes.  J: Julia (cursor/toggle).  < / >: rotate.  Scroll: zoom.  Drag / Arrows: pan.");
    ImGui::TextWrapped("] / [: 2x zoom.  A / Z: iterations.  C: cycle colors.  X / V: cycle speed.  L: legend.  R: reset.");
    ImGui::TextWrapped("Interior of the set renders in the palette's interior color.");
    ImGui::End();
}

// ---------------------------------------------------------------------------
// Optional horizontal palette legend near the bottom of the window (key L).
// Uses palette_color_f() directly so the gradient stays in exact sync with
// palette, log/linear scale, density, phase, and the GPU's visible smooth
// iteration range.
// ---------------------------------------------------------------------------
static ImU32 rgbfToImCol32(RGBf c) {
    int r = (int)(clamp01(c.r) * 255.0f + 0.5f);
    int g = (int)(clamp01(c.g) * 255.0f + 0.5f);
    int b = (int)(clamp01(c.b) * 255.0f + 0.5f);
    return IM_COL32(r, g, b, 255);
}

static void formatIterLabel(double s, double span, char* buf, size_t n) {
    if (s < 0.0) s = 0.0;
    if (span < 10.0) {
        snprintf(buf, n, "%.1f", s);
    } else if (s < 10000.0 || span < 500.0) {
        snprintf(buf, n, "%.0f", s);
    } else {
        snprintf(buf, n, "%.1fk", s / 1000.0);
    }
}

static void showLegend() {
    float availW = (float)(g_clientW > 0 ? g_clientW : 1280);
    float availH = (float)(g_clientH > 0 ? g_clientH : 800);
    float boxW = availW - 48.0f;
    if (boxW > 860.0f) boxW = 860.0f;
    if (boxW < 380.0f) boxW = 380.0f;

    ImGui::SetNextWindowPos(ImVec2(availW * 0.5f, availH - 18.0f),
                            ImGuiCond_Always, ImVec2(0.5f, 1.0f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(boxW, 0.0f), ImVec2(boxW, 260.0f));
    ImGui::SetNextWindowBgAlpha(0.86f);

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar
                           | ImGuiWindowFlags_NoResize
                           | ImGuiWindowFlags_NoMove
                           | ImGuiWindowFlags_NoCollapse
                           | ImGuiWindowFlags_AlwaysAutoResize
                           | ImGuiWindowFlags_NoSavedSettings
                           | ImGuiWindowFlags_NoFocusOnAppearing;

    if (!ImGui::Begin("##PaletteLegend", nullptr, flags)) {
        ImGui::End();
        return;
    }

    const bool isDistGlow = (g_palette == PALETTE_DISTANCE_GLOW);
    const std::string palName = png_meta::cleanPaletteName(g_palette);
    const float maxIterF = (float)(g_curIter > 0 ? g_curIter : 256);

    // Decode visible exterior smooth iteration range from the GPU stats.
    bool hasVisibleRange = false;
    float visMin = 0.0f;
    float visMax = maxIterF;
    if (g_haveStats && g_renderedStats.exteriorCount > 0u) {
        float mn = 0.0f, mx = 0.0f;
        memcpy(&mn, &g_renderedStats.minSmoothBits, sizeof(float));
        memcpy(&mx, &g_renderedStats.maxSmoothBits, sizeof(float));
        if (std::isfinite(mn) && std::isfinite(mx) && mn >= 0.0f && mx >= mn) {
            visMin = mn;
            visMax = mx;
            hasVisibleRange = true;
        }
    }

    // Determine the exact mapping plotted across t in [0, 1].
    enum LegendMode { LM_DIST_GLOW, LM_LOG_ITER, LM_LINEAR_RANGE, LM_LINEAR_CYCLE };
    LegendMode mode = LM_LOG_ITER;
    double rangeLo = (double)visMin;
    double rangeHi = (double)visMax;
    double cycleIters = 1.0 / (0.12 * 0.42 * (double)(g_colorDensity > 1e-4f ? g_colorDensity : 1.0f));

    if (isDistGlow) {
        mode = LM_DIST_GLOW;
    } else {
        if (!hasVisibleRange) {
            rangeLo = 0.0;
            rangeHi = (double)maxIterF;
        }
        if (rangeHi - rangeLo < 0.5) {
            rangeHi = rangeLo + 1.0;
        }
        if (g_logColor) {
            mode = LM_LOG_ITER;
        } else {
            double cycles = (rangeHi - rangeLo) / cycleIters;
            mode = (cycles <= 4.0) ? LM_LINEAR_RANGE : LM_LINEAR_CYCLE;
        }
    }

    // Header row: palette name + how the palette is derived.
    char headerBuf[256];
    if (mode == LM_DIST_GLOW) {
        snprintf(headerBuf, sizeof(headerBuf),
                 "%s  -  exterior distance to boundary (px)%s",
                 palName.c_str(), g_shading3D ? "  + 3D shading" : "");
    } else if (mode == LM_LOG_ITER) {
        char loB[32], hiB[32];
        formatIterLabel(rangeLo, rangeHi - rangeLo, loB, sizeof(loB));
        formatIterLabel(rangeHi, rangeHi - rangeLo, hiB, sizeof(hiB));
        snprintf(headerBuf, sizeof(headerBuf),
                 "%s  -  log2(1 + iter)  |  %s: %s -> %s iters  |  %.2fx, phase %.2f%s",
                 palName.c_str(),
                 hasVisibleRange ? "visible" : "budget",
                 loB, hiB,
                 g_colorDensity, g_colorPhase,
                 g_shading3D ? "  + 3D" : "");
    } else if (mode == LM_LINEAR_RANGE) {
        char loB[32], hiB[32];
        formatIterLabel(rangeLo, rangeHi - rangeLo, loB, sizeof(loB));
        formatIterLabel(rangeHi, rangeHi - rangeLo, hiB, sizeof(hiB));
        snprintf(headerBuf, sizeof(headerBuf),
                 "%s  -  linear iter  |  %s: %s -> %s iters  |  %.2fx, phase %.2f%s",
                 palName.c_str(),
                 hasVisibleRange ? "visible" : "budget",
                 loB, hiB,
                 g_colorDensity, g_colorPhase,
                 g_shading3D ? "  + 3D" : "");
    } else {
        char loB[32], hiB[32];
        formatIterLabel(rangeLo, rangeHi - rangeLo, loB, sizeof(loB));
        formatIterLabel(rangeHi, rangeHi - rangeLo, hiB, sizeof(hiB));
        snprintf(headerBuf, sizeof(headerBuf),
                 "%s  -  linear (1 repeating cycle = %.1f iters)  |  %s: %s -> %s%s",
                 palName.c_str(), cycleIters,
                 hasVisibleRange ? "visible" : "budget",
                 loB, hiB,
                 g_shading3D ? "  + 3D" : "");
    }
    ImGui::TextUnformatted(headerBuf);

    // Helper: evaluate legend color & sample value at normalized position t in [0, 1].
    const double logLo = log2(1.0 + rangeLo);
    const double logHi = log2(1.0 + rangeHi);
    const float bgSmoothMid = hasVisibleRange ? (0.5f * (visMin + visMax)) : 12.0f;

    auto evalLegendAt = [&](float t, double* outVal) -> RGBf {
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        if (mode == LM_DIST_GLOW) {
            double d = (t >= 1.0f) ? 0.0 : (32.0 * pow(1.0 - (double)t, 3.0));
            if (outVal) *outVal = d;
            return palette_color_f(g_palette, bgSmoothMid, (float)d, false,
                                   g_logColor, g_colorDensity, g_colorPhase);
        }
        double s = 0.0;
        if (mode == LM_LOG_ITER) {
            s = exp2(logLo + (double)t * (logHi - logLo)) - 1.0;
        } else if (mode == LM_LINEAR_RANGE) {
            s = rangeLo + (double)t * (rangeHi - rangeLo);
        } else {
            s = rangeLo + (double)t * cycleIters;
        }
        if (s < 0.0) s = 0.0;
        if (outVal) *outVal = s;
        return palette_color_f(g_palette, (float)s, 1e6f, false,
                               g_logColor, g_colorDensity, g_colorPhase);
    };

    // Layout: horizontal gradient bar on the left, bordered Interior swatch on the right.
    float innerW  = ImGui::GetContentRegionAvail().x;
    float swatchW = 68.0f;
    float gapW    = 16.0f;
    float barW    = innerW - swatchW - gapW;
    if (barW < 180.0f) barW = 180.0f;
    float barH    = 22.0f;
    float tickH   = 5.0f;
    float labelH  = ImGui::GetTextLineHeight();

    ImVec2 origin = ImGui::GetCursorScreenPos();
    ImVec2 barMin = origin;
    ImVec2 barMax(origin.x + barW, origin.y + barH);
    ImVec2 swMin(barMax.x + gapW, origin.y);
    ImVec2 swMax(swMin.x + swatchW, origin.y + barH);

    // Reserve exact space for the bar + ticks + tick labels so ImGui auto-sizes cleanly.
    ImGui::Dummy(ImVec2(innerW, barH + tickH + labelH + 4.0f));

    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Draw smooth gradient bar directly from palette_color_f().
    constexpr int kSegments = 320;
    ImU32 prevCol = rgbfToImCol32(evalLegendAt(0.0f, nullptr));
    float prevX = barMin.x;
    for (int i = 1; i <= kSegments; ++i) {
        float t = (float)i / (float)kSegments;
        float curX = barMin.x + t * barW;
        ImU32 curCol = rgbfToImCol32(evalLegendAt(t, nullptr));
        dl->AddRectFilledMultiColor(ImVec2(prevX, barMin.y), ImVec2(curX, barMax.y),
                                    prevCol, curCol, curCol, prevCol);
        prevX = curX;
        prevCol = curCol;
    }
    dl->AddRect(barMin, barMax, IM_COL32(200, 200, 200, 140));

    // Draw Interior swatch.
    RGBf intRgb = palette_color_f(g_palette, maxIterF, 0.0f, true,
                                  g_logColor, g_colorDensity, g_colorPhase);
    dl->AddRectFilled(swMin, swMax, rgbfToImCol32(intRgb));
    dl->AddRect(swMin, swMax, IM_COL32(200, 200, 200, 180));

    // Draw 5 ticks and labels below the gradient bar.
    const ImU32 tickCol  = IM_COL32(210, 210, 210, 180);
    const ImU32 labelCol = IM_COL32(230, 230, 230, 235);
    const float labelY   = barMax.y + tickH + 2.0f;

    constexpr int kTicks = 5;
    for (int k = 0; k < kTicks; ++k) {
        float t = (float)k / (float)(kTicks - 1);
        float tx = barMin.x + t * barW;
        dl->AddLine(ImVec2(tx, barMax.y), ImVec2(tx, barMax.y + tickH), tickCol, 1.0f);

        double val = 0.0;
        evalLegendAt(t, &val);
        char lbl[48];
        if (mode == LM_DIST_GLOW) {
            if (k == 0)                 snprintf(lbl, sizeof(lbl), "Far (32 px)");
            else if (k == kTicks - 1)   snprintf(lbl, sizeof(lbl), "Boundary (0 px)");
            else if (val >= 10.0)       snprintf(lbl, sizeof(lbl), "%.0f px", val);
            else                        snprintf(lbl, sizeof(lbl), "%.1f px", val);
        } else if (mode == LM_LINEAR_CYCLE) {
            double delta = (double)t * cycleIters;
            if (k == 0)                 snprintf(lbl, sizeof(lbl), "+0 (fewer)");
            else if (k == kTicks - 1)   snprintf(lbl, sizeof(lbl), "+%.1f (1 cycle)", delta);
            else                        snprintf(lbl, sizeof(lbl), "+%.1f", delta);
        } else {
            char num[32];
            formatIterLabel(val, rangeHi - rangeLo, num, sizeof(num));
            if (k == 0)                 snprintf(lbl, sizeof(lbl), "%s (fewer)", num);
            else if (k == kTicks - 1)   snprintf(lbl, sizeof(lbl), "%s (more)", num);
            else                        snprintf(lbl, sizeof(lbl), "%s", num);
        }

        ImVec2 ts = ImGui::CalcTextSize(lbl);
        float lx = tx - ts.x * 0.5f;
        if (k == 0)             lx = barMin.x;
        else if (k == kTicks-1) lx = barMax.x - ts.x;
        dl->AddText(ImVec2(lx, labelY), labelCol, lbl);
    }

    // Label under Interior swatch.
    const char* intLbl = "Interior";
    ImVec2 intTs = ImGui::CalcTextSize(intLbl);
    dl->AddText(ImVec2(swMin.x + (swatchW - intTs.x) * 0.5f, labelY), labelCol, intLbl);

    // Optional hover tooltip inspecting exact color/value under the cursor.
    ImVec2 mp = ImGui::GetMousePos();
    if (ImGui::IsWindowHovered()) {
        if (mp.x >= barMin.x && mp.x <= barMax.x && mp.y >= barMin.y && mp.y <= barMax.y) {
            float t = (mp.x - barMin.x) / barW;
            double val = 0.0;
            RGBf c = evalLegendAt(t, &val);
            int r = (int)(clamp01(c.r) * 255.0f + 0.5f);
            int g = (int)(clamp01(c.g) * 255.0f + 0.5f);
            int b = (int)(clamp01(c.b) * 255.0f + 0.5f);
            if (mode == LM_DIST_GLOW) {
                ImGui::SetTooltip("Distance: %.2f px\nRGB: (%d, %d, %d)", val, r, g, b);
            } else if (mode == LM_LINEAR_CYCLE) {
                ImGui::SetTooltip("Cycle offset: +%.2f iters (smooth %.2f)\nRGB: (%d, %d, %d)",
                                  (double)t * cycleIters, val, r, g, b);
            } else {
                ImGui::SetTooltip("Smooth iterations: %.2f\nRGB: (%d, %d, %d)", val, r, g, b);
            }
        } else if (mp.x >= swMin.x && mp.x <= swMax.x && mp.y >= swMin.y && mp.y <= swMax.y) {
            int r = (int)(clamp01(intRgb.r) * 255.0f + 0.5f);
            int g = (int)(clamp01(intRgb.g) * 255.0f + 0.5f);
            int b = (int)(clamp01(intRgb.b) * 255.0f + 0.5f);
            ImGui::SetTooltip("Interior of the set (>= %d iters)\nRGB: (%d, %d, %d)",
                              g_curIter, r, g, b);
        }
    }

    ImGui::End();
}

// ---------------------------------------------------------------------------
// Per-frame render of the scene: blit the displayed texture, then the HUD.
// ---------------------------------------------------------------------------
static void renderFrame() {
    int W = g_clientW, H = g_clientH;
    if (W <= 0 || H <= 0) { W = 1; H = 1; }

    // Bind the back buffer as the render target for this frame (the ImGui
    // backend does not do this; without it, draws go to a null RT and vanish).
    g_ctx->OMSetRenderTargets(1, &g_rtv, nullptr);

    // Set the render viewport explicitly (ImGui's backend only sets it later,
    // inside RenderDrawData). Without this the blit below draws into a
    // default 0x0 viewport on the first frame and can be clipped away.
    D3D11_VIEWPORT vp{ 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    g_ctx->RSSetViewports(1, &vp);

    float clearCol[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    g_ctx->ClearRenderTargetView(g_rtv, clearCol);

    // ImGui HUD on top.
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    // Composite the fractal full-screen, BEHIND the HUD, through Dear ImGui's
    // own draw pipeline (AddImage on the background draw list). This is the
    // same mechanism that already renders the HUD correctly on this
    // ARM64/Blackwell driver, whereas our raw-blit path above no-ops.
    if (g_haveResult && g_texSrv) {
        ImDrawList* bg = ImGui::GetBackgroundDrawList();
        bg->PushClipRect(ImVec2(0.0f, 0.0f), ImVec2((float)W, (float)H));
        bg->AddImage((ImTextureID)g_texSrv,
                     ImVec2(0.0f, 0.0f), ImVec2((float)W, (float)H),
                     ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                     IM_COL32(255, 255, 255, 255));
        bg->PopClipRect();
    }
    showUI();
    if (g_showLegend) showLegend();
    ImGui::Render();
    ImDrawData* dd = ImGui::GetDrawData();
    ImGui_ImplDX11_RenderDrawData(dd);
}

// ---------------------------------------------------------------------------
// Resize: recreate swapchain + textures + re-register CUDA.
// ---------------------------------------------------------------------------
static void handleResize(int w, int h) {
    if (w <= 0 || h <= 0) return;
    if (w == g_texW && h == g_texH && g_swap) return;

    // If a render is in flight, let the kernel finish, then abandon its frame.
    if (g_state == RS_RENDERING) {
        cudaStreamSynchronize(g_stream);
        g_state = RS_IDLE;
    }
    g_inflightIsRecolor = false;
    g_inflightPopulatesField = false;

    destroyDisplayTexture();
    destroySwapchain();
    if (!createSwapchain(w, h) || !createDisplayTexture(w, h)) {
        g_deviceRemoved = true;  // hard failure -> recreate on next frame
        return;
    }
    g_haveResult = false;
    g_dirty = true;
}

// ---------------------------------------------------------------------------
// Input (called from WM_* handlers).
// ---------------------------------------------------------------------------
static void onWheel(int delta, int mx, int my) {
    double f = (delta > 0) ? 1.5 : (1.0 / 1.5);
    zoomAt(mx, my, f);
}

LRESULT WINAPI wWinProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return (LRESULT)1;

    switch (msg) {
    case WM_SIZE: {
        int w = LOWORD(lp), h = HIWORD(lp);
        g_clientW = w; g_clientH = h;
        if (w && h) handleResize(w, h);
        return 0;
    }
    case WM_MOUSEWHEEL: {
        if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) return 0;
        POINT p; GetCursorPos(&p); ScreenToClient(hwnd, &p);
        onWheel(GET_WHEEL_DELTA_WPARAM(wp), p.x, p.y);
        return 0;
    }
    case WM_LBUTTONDOWN:
        if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) return 0;
        g_lmbDown = true;
        g_lastMX = GET_X_LPARAM(lp); g_lastMY = GET_Y_LPARAM(lp);
        g_lastInputSec = nowSec();
        if (GetCapture() != hwnd) SetCapture(hwnd);
        return 0;
    case WM_LBUTTONUP:
        if (g_lmbDown) {
            g_lmbDown = false;
            if (GetCapture() == hwnd) ReleaseCapture();
        }
        return 0;
    case WM_CAPTURECHANGED:
        if ((HWND)lp != hwnd) g_lmbDown = false;
        return 0;
    case WM_MOUSEMOVE: {
        int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
        if (g_lmbDown) {
            panBy(mx - g_lastMX, my - g_lastMY);
            g_lastMX = mx; g_lastMY = my;
        }
        return 0;
    }
    case WM_KEYDOWN: {
        // Don't hijack digits / hotkeys while the user is typing in a HUD text field.
        if (ImGui::GetCurrentContext() && ImGui::GetIO().WantTextInput) return 0;

        // Number keys 1-9 select palettes 0-8; 0 selects palette 9 (top-10 shortcuts).
        if (wp >= '1' && wp <= '9') {
            selectPalette((int)(wp - '1'));
            return 0;
        }
        if (wp == '0') {
            selectPalette(9);
            return 0;
        }
        if (wp >= VK_NUMPAD1 && wp <= VK_NUMPAD9) {
            selectPalette((int)(wp - VK_NUMPAD1));
            return 0;
        }
        if (wp == VK_NUMPAD0) {
            selectPalette(9);
            return 0;
        }

        // Arrow keys: pan 5% of the view per press (resolution-independent).
        // Convention: the arrow points the direction the VIEW travels (Up looks
        // toward the top of the window). In this app's orientation the top row is
        // the LOWER imag, so Up/Down map to -/+ imaginary as shown. Flip the sign
        // of a panBy() call here if you'd rather have the "push the content" feel.
        if (wp == 'R' || wp == 'r') {
            resetViewToCurrentFractal();
        }
        else if ((wp == 'J' || wp == 'j') && !(lp & (1 << 30))) toggleJuliaMode(true);
        else if (wp == 'A' || wp == 'a') snapIterUp();
        else if (wp == 'Z' || wp == 'z') snapIterDown();
        else if ((wp == 'C' || wp == 'c') && !(lp & (1 << 30))) toggleColorCycle();
        else if (wp == 'X' || wp == 'x') adjustCycleSpeed(-0.05f);
        else if (wp == 'V' || wp == 'v') adjustCycleSpeed(+0.05f);
        else if ((wp == 'L' || wp == 'l') && !(lp & (1 << 30))) g_showLegend = !g_showLegend;
        else if (wp == VK_LEFT)  panBy( (int)(0.05 * g_clientW), 0);
        else if (wp == VK_RIGHT) panBy(-(int)(0.05 * g_clientW), 0);
        else if (wp == VK_UP)    panBy( 0, (int)(0.05 * g_clientH));
        else if (wp == VK_DOWN)  panBy( 0, -(int)(0.05 * g_clientH));
        return 0;
    }
    case WM_CHAR: {
        if (ImGui::GetCurrentContext() && ImGui::GetIO().WantTextInput) return 0;
        // Bracket keys, anchored at the view center:  ]  zoom in 2x,  [  zoom
        // out 2x. Handled here (WM_CHAR, where wParam is the actual character)
        // rather than WM_KEYDOWN, because the physical keys for [ ] are the
        // OEM codes VK_OEM_5/VK_OEM_6, not the ASCII '['(0x5B)/']'(0x5D) — so a
        // WM_KEYDOWN test against ']' would never match. WM_CHAR is delivered by
        // TranslateMessage in the main loop and is layout-robust.
        if (wp == ']') zoomCenter(2.0);
        else if (wp == '[') zoomCenter(0.5);
        else if (wp == ',' || wp == '<') rotateByDeg(-5.0);
        else if (wp == '.' || wp == '>') rotateByDeg(+5.0);
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(hwnd, msg, wp, lp);
}

// ---------------------------------------------------------------------------
// Entry point.
//
// Optional headless mode (renders off-screen and writes a PNG):
//   mandelbrot_app.exe --save out.png [--size WxH] [--iterations N]
//                      [--center re im] [--width w] [--palette 0..9]
//                      [--linear] [--density f] [--phase f] [--3d] [--aa]
// Prints render time to stdout; exit code 0 on success.
// ---------------------------------------------------------------------------
static void w2n(const wchar_t* w, char* out, int n) {
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, n, nullptr, nullptr);
    if (len > 0) out[n - 1] = 0;
}

// Save-mode debug log (visible even when stdout is lost).
static void saveLog(const char* msg) {
    FILE* f = fopen("save_debug.log", "a");
    if (f) { fprintf(f, "%s\n", msg); fclose(f); }
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, LPWSTR, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    QueryPerformanceFrequency(&g_qpcFreq);

    // ---- Command line (MSVC CRT globals for wWinMain) ----
    bool saveMode = false;
    bool hasCustomCenter = false;
    bool hasCustomWidth  = false;
    bool hasCustomAngle  = false;
    char savePathN[512] = "";
    int  saveW = 1280, saveH = 800, saveIter = 0;   // saveIter 0 = auto
    for (int i = 1; i < __argc; ++i) {
        const wchar_t* a = __wargv[i];
        if (wcscmp(a, L"--save") == 0) {
            saveMode = true;
            if (i + 1 < __argc && __wargv[i + 1][0] != L'-') {
                w2n(__wargv[i + 1], savePathN, sizeof(savePathN)); ++i;
            }
        } else if (wcscmp(a, L"--size") == 0 && i + 1 < __argc) {
            swscanf_s(__wargv[i + 1], L"%dx%d", &saveW, &saveH); ++i;
        } else if (wcscmp(a, L"--iterations") == 0 && i + 1 < __argc) {
            saveIter = (int)_wtol(__wargv[i + 1]); ++i;
        } else if (wcscmp(a, L"--formula") == 0 && i + 1 < __argc) {
            const wchar_t* fn = __wargv[++i];
            if (_wcsicmp(fn, L"mandelbrot") == 0 || _wcsicmp(fn, L"multibrot") == 0 || wcscmp(fn, L"0") == 0)
                g_formula = FORMULA_MANDELBROT;
            else if (_wcsicmp(fn, L"tricorn") == 0 || _wcsicmp(fn, L"mandelbar") == 0 || wcscmp(fn, L"1") == 0)
                g_formula = FORMULA_TRICORN;
            else if (_wcsicmp(fn, L"burning_ship") == 0 || _wcsicmp(fn, L"burningship") == 0 ||
                     _wcsicmp(fn, L"burning-ship") == 0 || wcscmp(fn, L"2") == 0)
                g_formula = FORMULA_BURNING_SHIP;
        } else if (wcscmp(a, L"--power") == 0 && i + 1 < __argc) {
            int pw = (int)_wtol(__wargv[++i]);
            if (pw < POWER_MIN) pw = POWER_MIN;
            if (pw > POWER_MAX) pw = POWER_MAX;
            g_power = pw;
        } else if (wcscmp(a, L"--julia") == 0 && i + 2 < __argc) {
            double re = 0.0, im = 0.0;
            swscanf_s(__wargv[i + 1], L"%lf", &re);
            swscanf_s(__wargv[i + 2], L"%lf", &im);
            g_julia = true;
            if (g_juliaBlend <= 0.0f) g_juliaBlend = 1.0f;
            g_juliaRe = re;
            g_juliaIm = im;
            g_juliaPreset = JULIA_PRESET_COUNT;
            i += 2;
        } else if (wcscmp(a, L"--julia-blend") == 0 && i + 1 < __argc) {
            float jb = 0.0f;
            if (swscanf_s(__wargv[++i], L"%f", &jb) == 1 && std::isfinite(jb)) {
                if (jb < 0.0f) jb = 0.0f;
                if (jb > 1.0f) jb = 1.0f;
                g_juliaBlend = jb;
                if (jb > 0.0f) g_julia = true;
            }
        } else if (wcscmp(a, L"--center") == 0 && i + 2 < __argc) {
            double re = 0, im = 0;
            swscanf_s(__wargv[i + 1], L"%lf", &re);
            swscanf_s(__wargv[i + 2], L"%lf", &im);
            g_view.cx = dd_make(re); g_view.cy = dd_make(im);
            hasCustomCenter = true;
            i += 2;
        } else if (wcscmp(a, L"--width") == 0 && i + 1 < __argc) {
            double w = 0;
            if (swscanf_s(__wargv[i + 1], L"%lf", &w) == 1 && w > 0) {
                g_view.width = w;
                hasCustomWidth = true;
            }
            ++i;
        } else if (wcscmp(a, L"--angle") == 0 && i + 1 < __argc) {
            double deg = 0.0;
            if (swscanf_s(__wargv[i + 1], L"%lf", &deg) == 1 && std::isfinite(deg)) {
                g_view.angle = wrapAngleRad(deg * (kPi / 180.0));
                hasCustomAngle = true;
            }
            ++i;
        } else if (wcscmp(a, L"--palette") == 0 && i + 1 < __argc) {
            int p = (int)_wtol(__wargv[i + 1]);
            if (p < 0) p = 0;
            if (p >= PALETTE_COUNT) p = PALETTE_COUNT - 1;
            g_palette = p;
            ++i;
        } else if (wcscmp(a, L"--linear") == 0) {
            g_logColor = false;
        } else if (wcscmp(a, L"--density") == 0 && i + 1 < __argc) {
            float d = 1.0f;
            if (swscanf_s(__wargv[i + 1], L"%f", &d) == 1 && d > 0.0f) g_colorDensity = d;
            ++i;
        } else if (wcscmp(a, L"--phase") == 0 && i + 1 < __argc) {
            float ph = 0.0f;
            if (swscanf_s(__wargv[i + 1], L"%f", &ph) == 1) g_colorPhase = ph;
            ++i;
        } else if (wcscmp(a, L"--3d") == 0) {
            g_shading3D = true;
        } else if (wcscmp(a, L"--light-az") == 0 && i + 1 < __argc) {
            float az = DEFAULT_LIGHT_AZIMUTH;
            if (swscanf_s(__wargv[++i], L"%f", &az) == 1 && std::isfinite(az)) {
                az = fmodf(az, 360.0f);
                if (az < 0.0f) az += 360.0f;
                g_lightAzimuth = az;
            }
        } else if (wcscmp(a, L"--light-el") == 0 && i + 1 < __argc) {
            float el = DEFAULT_LIGHT_ELEVATION;
            if (swscanf_s(__wargv[++i], L"%f", &el) == 1 && std::isfinite(el)) {
                if (el < 5.0f) el = 5.0f;
                if (el > 85.0f) el = 85.0f;
                g_lightElevation = el;
            }
        } else if (wcscmp(a, L"--light") == 0 && i + 2 < __argc) {
            float az = DEFAULT_LIGHT_AZIMUTH, el = DEFAULT_LIGHT_ELEVATION;
            if (swscanf_s(__wargv[i + 1], L"%f", &az) == 1 &&
                swscanf_s(__wargv[i + 2], L"%f", &el) == 1 &&
                std::isfinite(az) && std::isfinite(el)) {
                az = fmodf(az, 360.0f);
                if (az < 0.0f) az += 360.0f;
                if (el < 5.0f) el = 5.0f;
                if (el > 85.0f) el = 85.0f;
                g_lightAzimuth = az;
                g_lightElevation = el;
            }
            i += 2;
        } else if (wcscmp(a, L"--aa") == 0) {
            g_antialias = true;
        }
    }

    if (!hasCustomCenter || !hasCustomWidth || !hasCustomAngle) {
        View dv = view_default_for(g_formula, g_power, g_julia);
        if (!hasCustomCenter) { g_view.cx = dv.cx; g_view.cy = dv.cy; }
        if (!hasCustomWidth)  { g_view.width = dv.width; }
        if (!hasCustomAngle)  { g_view.angle = dv.angle; }
    }

    SYSTEMTIME saveTime{};
    if (saveMode) {
        GetLocalTime(&saveTime);
        if (savePathN[0] == '\0') {
            makeCaptureFilename(saveTime, savePathN, sizeof(savePathN));
        }
    }

    // Window.
    const wchar_t* cls = L"MandelbrotExplorer";
    WNDCLASSEX wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = wWinProc;
    wc.hInstance = hInst;
    // Load the embedded icon (resource 1, from mandel.rc) for the title bar /
    // taskbar. Without this, the zeroed WNDCLASSEX falls back to the generic
    // system icon even though the .exe carries the custom one (Explorer shows
    // it fine, but the live window would not).
    wc.hIcon = (HICON)LoadIconW(hInst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    wc.lpszClassName = cls;
    RegisterClassEx(&wc);

    g_hwnd = CreateWindowEx(0, cls, L"Mandelbrot Explorer", WS_OVERLAPPEDWINDOW,
                            CW_USEDEFAULT, CW_USEDEFAULT, 1920, 1200,
                            nullptr, nullptr, hInst, nullptr);
    if (!g_hwnd) return 1;

    RECT rc; GetClientRect(g_hwnd, &rc);
    g_clientW = rc.right - rc.left; g_clientH = rc.bottom - rc.top;

    // CUDA stream (non-blocking).
    cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);

    int initW = saveMode ? saveW : g_clientW;
    int initH = saveMode ? saveH : g_clientH;
    if (!initGraphics(initW, initH)) {
        if (saveMode) {
            saveLog("save mode: initGraphics failed\n");
            printf("save mode: initGraphics failed\n");
            return 1;
        }
        MessageBoxW(g_hwnd, L"Failed to initialize D3D11/CUDA interop.",
                    L"Mandelbrot Explorer", MB_ICONERROR);
        return 1;
    }
    if (saveMode) saveLog("initGraphics ok");

    if (saveMode) {
        // Headless render + PNG write, then exit.
        AllocConsole();  // GUI-subsystem app: give our status a place to go.
        char lb[512];
        sprintf_s(lb, "save mode start: path=%s size=%dx%d iter=%d cx=%.17g cy=%.17g width=%.6g\n",
                  savePathN, initW, initH, saveIter,
                  (double)g_view.cx.hi, (double)g_view.cy.hi, g_view.width);
        saveLog(lb);
        int it = saveIter > 0 ? saveIter : fullIterations();
        bool useDD = (g_view.width < DD_WIDTH_THRESHOLD);
        {
            int ndev = 0; cudaGetDeviceCount(&ndev);
            for (int i = 0; i < ndev; ++i) {
                cudaDeviceProp prop;
                if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
                    char db[256];
                    snprintf(db, sizeof(db), "cuda dev %d: %s (CC %d.%d)\n", i, prop.name, prop.major, prop.minor);
                    saveLog(db);
                }
            }
        }
        RenderParams params{};
        params.maxIter      = it;
        params.palette      = g_palette;
        params.useDD        = useDD;
        params.logColor     = g_logColor;
        params.colorDensity = g_colorDensity;
        params.colorPhase   = g_colorPhase;
        params.shading3D      = g_shading3D;
        params.antialias      = g_antialias;
        params.formula        = g_formula;
        params.power          = g_power;
        params.julia          = (g_juliaBlend > 0.0f);
        params.juliaBlend     = g_juliaBlend;
        params.juliaRe        = g_juliaRe;
        params.juliaIm        = g_juliaIm;
        params.lightAzimuth   = g_lightAzimuth;
        params.lightElevation = g_lightElevation;

        cudaGetLastError();  // flush any pending async error before timing
        double t0 = nowSec();
        mandel_render(g_dev, g_devStats, initW, initH, params, g_view, (void*)g_stream);
        cudaError_t e = cudaStreamSynchronize(g_stream);
        double ms = (nowSec() - t0) * 1000.0;
        if (e != cudaSuccess) {
            sprintf_s(lb, "render failed: %s\n", cudaGetErrorString(e));
            saveLog(lb); printf("%s", lb); return 1;
        }
        if (g_devStats && cudaMemcpy(&g_renderedStats, g_devStats, sizeof(RenderStats),
                                     cudaMemcpyDeviceToHost) == cudaSuccess) {
            g_haveStats = true;
            float mn = 0.0f, mx = 0.0f;
            memcpy(&mn, &g_renderedStats.minSmoothBits, sizeof(float));
            memcpy(&mx, &g_renderedStats.maxSmoothBits, sizeof(float));
            snprintf(lb, sizeof(lb), "stats: smooth=[%.2f, %.2f] ext=%u int=%u\n",
                     g_renderedStats.exteriorCount ? mn : 0.0f,
                     g_renderedStats.exteriorCount ? mx : 0.0f,
                     g_renderedStats.exteriorCount, g_renderedStats.interiorCount);
            saveLog(lb);
        }
        // Copy the finished frame to the pinned host buffer, then write the PNG.
        size_t bytes = (size_t)initW * initH * 4;
        if (cudaMemcpy(g_host, g_dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            saveLog("save mode: cudaMemcpy D2H failed\n");
            printf("save mode: cudaMemcpy D2H failed\n");
            return 1;
        }
        g_renderedView     = g_view;
        g_renderedParams   = params;
        g_renderedAutoIter = (saveIter <= 0);
        g_haveResult = true;   // savePNG reads g_host
        bool ok = savePNG(savePathN, saveTime);
        sprintf_s(lb, "saved %s (%dx%d, %d iters, %s, %.1f ms) %s\n",
                  savePathN, initW, initH, it, useDD ? "double-double" : "double", ms,
                  ok ? "OK" : "FAILED");
        saveLog(lb); printf("%s", lb);
        cudaStreamDestroy(g_stream);
        shutdownGraphics();
        DestroyWindow(g_hwnd);
        return ok ? 0 : 1;
    }

    // ImGui.
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Replace ImGui's default 13px bitmap font (ProggyClean) with the OS's
    // Segoe UI at a larger size for readability. Must be added before the first
    // NewFrame builds the font atlas.
    io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 22.0f, nullptr,
                                 io.Fonts->GetGlyphRangesDefault());
    ImGui::StyleColorsDark();
    ImGui_ImplWin32_Init(g_hwnd);
    ImGui_ImplDX11_Init(g_device, g_ctx);

    ShowWindow(g_hwnd, nCmdShow);
    UpdateWindow(g_hwnd);

    bool running = true;
    while (running) {
        MSG m;
        while (PeekMessage(&m, nullptr, 0, 0, PM_REMOVE)) {
            if (m.message == WM_QUIT) running = false;
            TranslateMessage(&m);
            DispatchMessage(&m);
        }
        if (!running) break;

        if (g_deviceRemoved) { running = false; break; }   // e.g. resize hard-failed

        // Advance color phase smoothly when live cycling (key C) is enabled.
        // Pause while a full orbit render is in flight so the legend stays in
        // sync with the displayed frame instead of running ahead.
        double now = nowSec();
        bool orbitInFlight = (g_state == RS_RENDERING && !g_inflightIsRecolor);
        if (g_colorCycle && !g_phaseSliderActive && !orbitInFlight) {
            if (g_lastCycleTickSec > 0.0) {
                double dt = now - g_lastCycleTickSec;
                if (dt > 0.1) dt = 0.1;
                if (dt > 0.0 && g_cycleSpeed != 0.0f) {
                    g_colorPhase = wrap01(g_colorPhase + (float)(dt * (double)g_cycleSpeed));
                    g_dirty = true;
                }
            }
            g_lastCycleTickSec = now;
        } else if (g_colorCycle) {
            g_lastCycleTickSec = now;
        } else {
            g_lastCycleTickSec = 0.0;
        }

        // Advance 3D relighting (orbit azimuth / breathe elevation) at 60 fps using
        // the cached GPU SampleField with zero orbit recomputation.
        bool lightAnimActive = g_shading3D && (g_lightOrbit || g_lightBreathe);
        if (lightAnimActive && !orbitInFlight) {
            if (g_lastLightTickSec > 0.0) {
                double dt = now - g_lastLightTickSec;
                if (dt > 0.1) dt = 0.1;
                if (dt > 0.0) {
                    if (g_lightOrbit && !g_lightAzSliderActive && g_lightOrbitSpeed != 0.0f) {
                        float az = fmodf(g_lightAzimuth + (float)(dt * (double)g_lightOrbitSpeed), 360.0f);
                        if (az < 0.0f) az += 360.0f;
                        g_lightAzimuth = az;
                        g_dirty = true;
                    }
                    if (g_lightBreathe && !g_lightElSliderActive) {
                        g_lightBreathePhase = wrap01(g_lightBreathePhase + (float)(dt * 0.10));
                        g_lightElevation = 40.0f + 28.0f * cosf((float)(2.0 * kPi) * g_lightBreathePhase);
                        g_dirty = true;
                    }
                }
            }
            g_lastLightTickSec = now;
        } else if (lightAnimActive) {
            g_lastLightTickSec = now;
        } else {
            g_lastLightTickSec = 0.0;
        }

        // Advance smooth interactive palette cross-fade (0.40s) on cached SampleField.
        if (g_paletteFadeStart > 0.0 && !orbitInFlight) {
            double u = (now - g_paletteFadeStart) / PALETTE_FADE_SEC;
            if (u >= 1.0) {
                g_paletteFadeStart = -1e9;
                g_paletteBlend = 0.0f;
            } else {
                if (u < 0.0) u = 0.0;
                float uf = (float)u;
                g_paletteBlend = uf * uf * (3.0f - 2.0f * uf);
            }
            g_dirty = true;
        }

        // Once mouse/keyboard navigation settles after a fast preview render,
        // kick off the full-quality settled render (and capture SampleField).
        if (g_lastRenderInteracting && !interacting() && g_state == RS_IDLE) {
            g_dirty = true;
        }

        if (g_dirty && g_state == RS_IDLE) launchRender();
        pollRender();
        renderFrame();

        HRESULT hr = g_swap->Present(1, 0);
        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
            // GPU driver reset: the D3D device (and everything built on it,
            // including the ImGui backends) is gone. Clean shutdown is the
            // honest recovery; relaunch to continue.
            running = false;
            break;
        }
    }

    // Shutdown (order matters): UI -> CUDA -> textures -> swapchain -> device.
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    if (g_stream) cudaStreamDestroy(g_stream);
    shutdownGraphics();

    if (g_deviceRemoved)
        MessageBoxW(g_hwnd, L"The graphics device was reset by the driver. Please relaunch the app.",
                    L"Mandelbrot Explorer", MB_ICONERROR);
    return 0;
}
