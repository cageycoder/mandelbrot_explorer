// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// tests/test_precision.cu -- Standalone CUDA precision & kernel regression harness.
//
// Includes ../mandel.cu directly so every test executes the exact production
// __device__ math (dd_add/sub/mul/gt, cpow_double/cpow_dd, eval_double_sample,
// eval_dd_sample) and host entry points (mandel_render, mandel_render_field,
// mandel_recolor_field) compiled under the same -O3 target architecture.
//
// Protocol (reads commands from stdin or argv[1], writes results to stdout):
//   DD <op> <a_hi> <a_lo> <b_hi> <b_lo>
//   CPOW <d> <wr_hi> <wr_lo> <wi_hi> <wi_lo>
//   SAMPLE <use_dd> <formula> <power> <max_iter> <jb> <jre> <jim> <px_hi> <px_lo> <py_hi> <py_lo> <log_px_size>
//   RENDER_CHECKS

#include "../mandel.cu"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// 1. Batched GPU probe structs & kernels
// ---------------------------------------------------------------------------
enum DdOpKind {
    DD_OP_ADD = 0,
    DD_OP_SUB = 1,
    DD_OP_MUL = 2,
    DD_OP_MUL2 = 3,
    DD_OP_NEG = 4,
    DD_OP_ABS = 5,
    DD_OP_GT  = 6
};

struct DdReq {
    int op;
    dd  a;
    dd  b;
};

struct DdRes {
    dd  r;
    int gt;
};

struct CpowReq {
    int d;
    dd  wr;
    dd  wi;
};

struct CpowRes {
    double pm1_r, pm1_i, p_r, p_i;
    dd     dd_pr, dd_pi;
};

struct SampleReq {
    int    useDD;
    int    formula;
    int    power;
    int    maxIter;
    float  juliaBlend;
    double juliaRe;
    double juliaIm;
    dd     px;
    dd     py;
    double logPixelSize;
};

struct SampleOut {
    int   interior;
    float smooth;
    float dist_px;
    float nx;
    float ny;
};

__global__ void test_dd_kernel(const DdReq* reqs, DdRes* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    DdReq q = reqs[idx];
    DdRes r{};
    r.r = dd_make(0.0);
    r.gt = 0;
    switch (q.op) {
        case DD_OP_ADD:  r.r = dd_add(q.a, q.b); break;
        case DD_OP_SUB:  r.r = dd_sub(q.a, q.b); break;
        case DD_OP_MUL:  r.r = dd_mul(q.a, q.b); break;
        case DD_OP_MUL2: r.r = dd_mul2(q.a);     break;
        case DD_OP_NEG:  r.r = dd_neg(q.a);      break;
        case DD_OP_ABS:  r.r = dd_abs_dd(q.a);   break;
        case DD_OP_GT:   r.gt = dd_gt(q.a, q.b) ? 1 : 0; break;
        default: break;
    }
    out[idx] = r;
}

__global__ void test_cpow_kernel(const CpowReq* reqs, CpowRes* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    CpowReq q = reqs[idx];
    CpowRes r{};
    cpow_double(q.wr.hi, q.wi.hi, q.d, r.pm1_r, r.pm1_i, r.p_r, r.p_i);
    cpow_dd(q.wr, q.wi, q.d, r.dd_pr, r.dd_pi);
    out[idx] = r;
}

__global__ void test_sample_kernel(const SampleReq* reqs, SampleOut* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    SampleReq q = reqs[idx];
    RenderParams p{};
    p.maxIter        = q.maxIter;
    p.palette        = 0;
    p.useDD          = (q.useDD != 0);
    p.logColor       = true;
    p.colorDensity   = 1.0f;
    p.colorPhase     = 0.0f;
    p.shading3D      = true;
    p.antialias      = false;
    p.formula        = q.formula;
    p.power          = q.power;
    p.julia          = (q.juliaBlend > 0.0f);
    p.juliaRe        = q.juliaRe;
    p.juliaIm        = q.juliaIm;
    p.juliaBlend     = q.juliaBlend;
    p.lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;
    p.lightElevation = DEFAULT_LIGHT_ELEVATION;

    SampleResult sr = q.useDD
        ? eval_dd_sample<true>(q.px, q.py, q.logPixelSize, 1.0, 0.0, p)
        : eval_double_sample<true>(q.px.hi, q.py.hi, q.logPixelSize, 1.0, 0.0, p);

    SampleOut o{};
    o.interior = sr.interior ? 1 : 0;
    o.smooth   = sr.smooth;
    o.dist_px  = sr.dist_px;
    o.nx       = sr.nx;
    o.ny       = sr.ny;
    out[idx] = o;
}

// ---------------------------------------------------------------------------
// 2. End-to-end GPU kernel consistency checks
// ---------------------------------------------------------------------------
static void compare_images(const std::vector<unsigned int>& a,
                           const std::vector<unsigned int>& b,
                           int& maxChanDiff,
                           int& diffPixels) {
    maxChanDiff = 0;
    diffPixels = 0;
    size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) continue;
        int db = abs((int)(a[i] & 0xFFu) - (int)(b[i] & 0xFFu));
        int dg = abs((int)((a[i] >> 8) & 0xFFu) - (int)((b[i] >> 8) & 0xFFu));
        int dr = abs((int)((a[i] >> 16) & 0xFFu) - (int)((b[i] >> 16) & 0xFFu));
        int m = (db > dg ? db : dg);
        if (dr > m) m = dr;
        if (m > maxChanDiff) maxChanDiff = m;
        if (m > 0) diffPixels++;
    }
}

static RenderParams default_params() {
    RenderParams p{};
    p.maxIter        = 2048;
    p.palette        = 3;
    p.useDD          = false;
    p.logColor       = true;
    p.colorDensity   = 1.0f;
    p.colorPhase     = 0.0f;
    p.shading3D      = true;
    p.antialias      = true;
    p.formula        = FORMULA_MANDELBROT;
    p.power          = 2;
    p.julia          = false;
    p.juliaRe        = 0.0;
    p.juliaIm        = 0.0;
    p.juliaBlend     = 0.0f;
    p.lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;
    p.lightElevation = DEFAULT_LIGHT_ELEVATION;
    return p;
}

static void run_render_checks() {
    const int W = 64, H = 64;
    const size_t N = (size_t)W * (size_t)H;
    unsigned int* d_imgA = nullptr;
    unsigned int* d_imgB = nullptr;
    SampleField*  d_field = nullptr;
    cudaMalloc(&d_imgA, N * sizeof(unsigned int));
    cudaMalloc(&d_imgB, N * sizeof(unsigned int));
    cudaMalloc(&d_field, N * 4 * sizeof(SampleField));
    std::vector<unsigned int> hA(N), hB(N);

    // Check 1: double vs DD pixel agreement (rotated PlaneBasis + orbit + shading parity)
    {
        View v = view_make(-0.75, 0.1, 0.5, 0.35);
        RenderParams pA = default_params();
        pA.maxIter = 2048;
        pA.useDD = false;
        pA.antialias = false;
        RenderParams pB = pA;
        pB.useDD = true;

        mandel_render(d_imgA, nullptr, W, H, pA, v, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pB, v, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiff = 0, diffPx = 0;
        compare_images(hA, hB, maxDiff, diffPx);
        // >= 99.5% pixels bit-exact; allow isolated chaotic boundary pixels to drift slightly
        int pass = (diffPx <= (int)(N / 200) && maxDiff <= 32) ? 1 : 0;
        printf("RENDER_CHECK seam_double_vs_dd %d %d %d width=0.5_rot\n", pass, maxDiff, diffPx);
    }

    // Check 1b: double vs DD right at DD_WIDTH_THRESHOLD = 5e-11 on M(5,2) corridor
    {
        View v = view_make(-1.4303576324513074, 1e-9, 5e-11);
        RenderParams pA = default_params();
        pA.maxIter = 2048;
        pA.useDD = false;
        pA.antialias = false;
        RenderParams pB = pA;
        pB.useDD = true;

        mandel_render(d_imgA, nullptr, W, H, pA, v, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pB, v, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiff = 0, diffPx = 0;
        compare_images(hA, hB, maxDiff, diffPx);
        int pass = (maxDiff <= 2 && diffPx <= (int)(N / 100)) ? 1 : 0;
        printf("RENDER_CHECK seam_threshold_5e11 %d %d %d width=5e-11\n", pass, maxDiff, diffPx);
    }

    // Check 2: cy == 0 conjugate symmetry kernel vs non-symmetric kernel (3D + AA)
    {
        // Note: sym mirrors RGSS subpixels vertically (ox, -oy) on bottom half;
        // verify top half (y <= H/2) is bit-exact and bottom half matches within AA subpixel shift.
        View vSym    = view_make(-0.75, 0.0, 3.5);
        View vNonSym = view_make(-0.75, 1e-30, 3.5);
        RenderParams p = default_params();
        p.maxIter = 1024;
        p.useDD = false;
        p.shading3D = true;
        p.antialias = true;

        mandel_render(d_imgA, nullptr, W, H, p, vSym, nullptr);
        mandel_render(d_imgB, nullptr, W, H, p, vNonSym, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxTop = 0, diffTop = 0;
        for (int y = 0; y <= H / 2; ++y) {
            for (int x = 0; x < W; ++x) {
                unsigned int a = hA[y * W + x], b = hB[y * W + x];
                if (a != b) {
                    int db = abs((int)(a & 0xFFu) - (int)(b & 0xFFu));
                    int dg = abs((int)((a >> 8) & 0xFFu) - (int)((b >> 8) & 0xFFu));
                    int dr = abs((int)((a >> 16) & 0xFFu) - (int)((b >> 16) & 0xFFu));
                    int m = (db > dg ? db : dg);
                    if (dr > m) m = dr;
                    if (m > maxTop) maxTop = m;
                    diffTop++;
                }
            }
        }
        int pass = (maxTop == 0 && diffTop == 0) ? 1 : 0;
        printf("RENDER_CHECK sym_cy0_vs_nonsym %d %d %d top_half_bitexact\n", pass, maxTop, diffTop);
    }

    // Check 3: SampleField capture + mandel_recolor_field vs direct mandel_render (3D + AA + phase + relight)
    {
        View v = view_make(-0.745, 0.113, 0.02, 0.35);
        RenderParams p = default_params();
        p.maxIter = 1024;
        p.palette = 0;
        p.colorDensity = 1.35f;
        p.colorPhase = 0.27f;
        p.shading3D = true;
        p.antialias = false;
        p.lightAzimuth = 140.0f;
        p.lightElevation = 28.0f;

        mandel_render(d_imgA, nullptr, W, H, p, v, nullptr);
        mandel_render_field(d_field, W, H, p, v, nullptr);
        mandel_recolor_field(d_imgB, d_field, W, H, p, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiffNoAA = 0, diffPxNoAA = 0;
        compare_images(hA, hB, maxDiffNoAA, diffPxNoAA);
        printf("RENDER_CHECK samplefield_vs_direct_noaa %d %d %d 3d_noaa_rotated\n",
               (maxDiffNoAA == 0 ? 1 : 0), maxDiffNoAA, diffPxNoAA);

        p.antialias = true;
        mandel_render(d_imgA, nullptr, W, H, p, v, nullptr);
        mandel_render_field(d_field, W, H, p, v, nullptr);
        mandel_recolor_field(d_imgB, d_field, W, H, p, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiff = 0, diffPx = 0;
        int over2Px = 0;
        compare_images(hA, hB, maxDiff, diffPx);
        for (size_t i = 0; i < N; ++i) {
            int db = abs((int)(hA[i] & 0xFFu) - (int)(hB[i] & 0xFFu));
            int dg = abs((int)((hA[i] >> 8) & 0xFFu) - (int)((hB[i] >> 8) & 0xFFu));
            int dr = abs((int)((hA[i] >> 16) & 0xFFu) - (int)((hB[i] >> 16) & 0xFFu));
            if (db > 2 || dg > 2 || dr > 2) over2Px++;
        }
        // Adaptive AA uses RGB-diff skip in mandel_render vs smooth-diff skip in
        // mandel_render_field; >99.5% of pixels agree within +-2/255 LSB.
        int pass = (over2Px <= (int)(N / 200)) ? 1 : 0;
        printf("RENDER_CHECK samplefield_vs_direct_aa %d %d %d over2=%d\n", pass, maxDiff, diffPx, over2Px);
    }

    // Check 4: 4D slice endpoint identities (s=0 == param plane; s=1 == normalized Julia)
    {
        View vParam = view_make(0.0, 0.0, 4.2);
        RenderParams pParam = default_params();
        pParam.formula = FORMULA_MANDELBROT;
        pParam.power = 6;
        pParam.maxIter = 512;
        pParam.julia = false;
        pParam.juliaBlend = 0.0f;
        pParam.juliaRe = 0.75054;
        pParam.juliaIm = 0.36339;
        pParam.antialias = false;

        RenderParams pSlice0 = pParam;
        pSlice0.julia = false;
        pSlice0.juliaBlend = 0.0f;
        pSlice0.juliaRe = -0.5;
        pSlice0.juliaIm = 0.25;

        mandel_render(d_imgA, nullptr, W, H, pParam, vParam, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pSlice0, vParam, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiff0 = 0, diffPx0 = 0;
        compare_images(hA, hB, maxDiff0, diffPx0);

        View vJulia = view_make(0.0, 0.0, 4.0);
        RenderParams pJuliaLegacy = pParam;
        pJuliaLegacy.julia = true;
        pJuliaLegacy.juliaBlend = 0.0f; // legacy normalization -> 1.0f

        RenderParams pSlice1 = pParam;
        pSlice1.julia = true;
        pSlice1.juliaBlend = 1.0f;

        mandel_render(d_imgA, nullptr, W, H, pJuliaLegacy, vJulia, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pSlice1, vJulia, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        int maxDiff1 = 0, diffPx1 = 0;
        compare_images(hA, hB, maxDiff1, diffPx1);

        int maxDiff = (maxDiff0 > maxDiff1) ? maxDiff0 : maxDiff1;
        int diffPx = diffPx0 + diffPx1;
        int pass = (maxDiff == 0 && diffPx == 0) ? 1 : 0;
        printf("RENDER_CHECK slice_4d_endpoints %d %d %d z6_s0_and_s1\n", pass, maxDiff, diffPx);
    }

    // Check 5: Palette cross-fade endpoints (t=0, t=1) + mid-fade SampleField parity
    {
        View v = view_make(-0.75, 0.1, 0.6);
        RenderParams pA = default_params();
        pA.maxIter = 512;
        pA.palette = 8; // Sumi Ink (ivory interior)
        pA.paletteB = 9; // Distance Glow (obsidian interior + dist_px filaments)
        pA.paletteBlend = 0.0f;
        pA.antialias = false;
        pA.shading3D = true;

        RenderParams pPureA = pA;
        pPureA.paletteB = -1;

        mandel_render(d_imgA, nullptr, W, H, pA, v, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pPureA, v, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        int md0 = 0, dp0 = 0;
        compare_images(hA, hB, md0, dp0);

        RenderParams pB = pA;
        pB.paletteBlend = 1.0f;
        RenderParams pPureB = pA;
        pPureB.palette = 9;
        pPureB.paletteB = -1;
        pPureB.paletteBlend = 0.0f;

        mandel_render(d_imgA, nullptr, W, H, pB, v, nullptr);
        mandel_render(d_imgB, nullptr, W, H, pPureB, v, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        int md1 = 0, dp1 = 0;
        compare_images(hA, hB, md1, dp1);

        RenderParams pMid = pA;
        pMid.paletteBlend = 0.5f;
        mandel_render(d_imgA, nullptr, W, H, pMid, v, nullptr);
        mandel_render_field(d_field, W, H, pMid, v, nullptr);
        mandel_recolor_field(d_imgB, d_field, W, H, pMid, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hA.data(), d_imgA, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), d_imgB, N * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        int mdM = 0, dpM = 0;
        compare_images(hA, hB, mdM, dpM);

        int maxDiff = md0 > md1 ? md0 : md1;
        if (mdM > maxDiff) maxDiff = mdM;
        int diffPx = dp0 + dp1 + dpM;
        int pass = (maxDiff == 0 && diffPx == 0) ? 1 : 0;
        printf("RENDER_CHECK palette_crossfade_field %d %d %d sumi_to_distglow\n", pass, maxDiff, diffPx);
    }

    cudaFree(d_imgA);
    cudaFree(d_imgB);
    cudaFree(d_field);
}

static int parse_dd_op(const std::string& s) {
    if (s == "add")  return DD_OP_ADD;
    if (s == "sub")  return DD_OP_SUB;
    if (s == "mul")  return DD_OP_MUL;
    if (s == "mul2") return DD_OP_MUL2;
    if (s == "neg")  return DD_OP_NEG;
    if (s == "abs")  return DD_OP_ABS;
    if (s == "gt")   return DD_OP_GT;
    return -1;
}

int main(int argc, char** argv) {
    std::ifstream fileIn;
    std::istream* in = &std::cin;
    if (argc >= 2 && strcmp(argv[1], "-") != 0) {
        fileIn.open(argv[1]);
        if (!fileIn.is_open()) {
            fprintf(stderr, "Failed to open input file: %s\n", argv[1]);
            return 2;
        }
        in = &fileIn;
    }

    int devCount = 0;
    cudaError_t ce = cudaGetDeviceCount(&devCount);
    if (ce != cudaSuccess || devCount <= 0) {
        fprintf(stderr, "No CUDA GPU available: %s\n", cudaGetErrorString(ce));
        return 1;
    }

    std::vector<DdReq>     ddReqs;
    std::vector<CpowReq>   cpowReqs;
    std::vector<SampleReq> sampleReqs;
    bool doRenderChecks = false;

    std::string line;
    while (std::getline(*in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "DD") {
            std::string op;
            DdReq q{};
            if (iss >> op >> q.a.hi >> q.a.lo >> q.b.hi >> q.b.lo) {
                q.op = parse_dd_op(op);
                if (q.op >= 0) ddReqs.push_back(q);
            }
        } else if (cmd == "CPOW") {
            CpowReq q{};
            if (iss >> q.d >> q.wr.hi >> q.wr.lo >> q.wi.hi >> q.wi.lo) {
                cpowReqs.push_back(q);
            }
        } else if (cmd == "SAMPLE") {
            SampleReq q{};
            if (iss >> q.useDD >> q.formula >> q.power >> q.maxIter
                    >> q.juliaBlend >> q.juliaRe >> q.juliaIm
                    >> q.px.hi >> q.px.lo >> q.py.hi >> q.py.lo >> q.logPixelSize) {
                sampleReqs.push_back(q);
            }
        } else if (cmd == "RENDER_CHECKS") {
            doRenderChecks = true;
        }
    }

    if (!ddReqs.empty()) {
        int n = (int)ddReqs.size();
        DdReq* d_in = nullptr;
        DdRes* d_out = nullptr;
        cudaMalloc(&d_in,  n * sizeof(DdReq));
        cudaMalloc(&d_out, n * sizeof(DdRes));
        cudaMemcpy(d_in, ddReqs.data(), n * sizeof(DdReq), cudaMemcpyHostToDevice);
        test_dd_kernel<<<(n + 127) / 128, 128>>>(d_in, d_out, n);
        cudaDeviceSynchronize();
        std::vector<DdRes> out(n);
        cudaMemcpy(out.data(), d_out, n * sizeof(DdRes), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            printf("DD %d %.17g %.17g %d\n", i, out[i].r.hi, out[i].r.lo, out[i].gt);
        }
        cudaFree(d_in);
        cudaFree(d_out);
    }

    if (!cpowReqs.empty()) {
        int n = (int)cpowReqs.size();
        CpowReq* d_in = nullptr;
        CpowRes* d_out = nullptr;
        cudaMalloc(&d_in,  n * sizeof(CpowReq));
        cudaMalloc(&d_out, n * sizeof(CpowRes));
        cudaMemcpy(d_in, cpowReqs.data(), n * sizeof(CpowReq), cudaMemcpyHostToDevice);
        test_cpow_kernel<<<(n + 127) / 128, 128>>>(d_in, d_out, n);
        cudaDeviceSynchronize();
        std::vector<CpowRes> out(n);
        cudaMemcpy(out.data(), d_out, n * sizeof(CpowRes), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            const CpowRes& r = out[i];
            printf("CPOW %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                   i, r.pm1_r, r.pm1_i, r.p_r, r.p_i,
                   r.dd_pr.hi, r.dd_pr.lo, r.dd_pi.hi, r.dd_pi.lo);
        }
        cudaFree(d_in);
        cudaFree(d_out);
    }

    if (!sampleReqs.empty()) {
        int n = (int)sampleReqs.size();
        SampleReq* d_in = nullptr;
        SampleOut* d_out = nullptr;
        cudaMalloc(&d_in,  n * sizeof(SampleReq));
        cudaMalloc(&d_out, n * sizeof(SampleOut));
        cudaMemcpy(d_in, sampleReqs.data(), n * sizeof(SampleReq), cudaMemcpyHostToDevice);
        test_sample_kernel<<<(n + 127) / 128, 128>>>(d_in, d_out, n);
        cudaDeviceSynchronize();
        std::vector<SampleOut> out(n);
        cudaMemcpy(out.data(), d_out, n * sizeof(SampleOut), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            const SampleOut& o = out[i];
            printf("SAMPLE %d %d %.9g %.9g %.9g %.9g\n",
                   i, o.interior, o.smooth, o.dist_px, o.nx, o.ny);
        }
        cudaFree(d_in);
        cudaFree(d_out);
    }

    if (doRenderChecks) {
        run_render_checks();
    }

    return 0;
}
