// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Kevin Guinn (cageycoder)
// mandel.cu -- CUDA kernels (double + double-double) and the host render entry
// point used by the app (main.cpp).
#include "mandel.h"
#include <cuda_runtime.h>

// High bailout (|z| > 256) makes the continuous potential formula
//   smooth = iter + 3 - log2(log2(|z|))
// effectively C-infinity smooth across iteration boundaries, removing subtle
// ring seams at every zoom depth.
static constexpr double BAILOUT2 = 65536.0;

// Tolerance-based Brent periodicity detection (power-of-two snapshot intervals).
// Orbits inside hyperbolic bulbs converge asymptotically toward an attracting
// cycle; comparing against a snapshot refreshed every 8, 16, 32, ... steps
// catches convergence early without advancing a second orbit (unlike Floyd's).
//   - FP64 tolerance: 1e-14 (~45 ULP at |z| ~ 1; verified against 80-digit
//     Decimal parabolic-cusp orbits up to 31k iters with zero false interiors).
//   - DD pre-filter + tolerance: cheap FP64 fast-reject (< 1e-12 on .hi, wide
//     enough to avoid .hi boundary straddling up to |z| = 256) skips two 128-bit
//     dd_sub calls on >99.9% of iterations before verifying |dx|, |dy| < 1e-26.
static constexpr double PERIOD_TOL_DOUBLE   = 1e-14;
static constexpr double PERIOD_PREFILTER_DD = 1e-12;
static constexpr double PERIOD_TOL_DD       = 1e-26;
static constexpr int    PERIOD_INIT_LIMIT   = 8;
static constexpr int    PERIOD_MAX_LIMIT    = (1 << 20);

__device__ __forceinline__ bool period_match_double(double i, double j, double ox, double oy) {
    return (fabs(i - ox) < PERIOD_TOL_DOUBLE && fabs(j - oy) < PERIOD_TOL_DOUBLE);
}

__device__ __forceinline__ bool period_match_dd(dd i, dd j, dd ox, dd oy) {
    // Cheap FP64 pre-filter: skip two 128-bit dd_sub calls when upper bits disagree.
    if (fabs(i.hi - ox.hi) >= PERIOD_PREFILTER_DD || fabs(j.hi - oy.hi) >= PERIOD_PREFILTER_DD) {
        return false;
    }
    dd dx = dd_sub(i, ox);
    dd dy = dd_sub(j, oy);
    return (fabs(dx.hi) < PERIOD_TOL_DD && fabs(dy.hi) < PERIOD_TOL_DD);
}

// Conservative analytical check for the main cardioid and period-2 bulb.
// `eps` leaves a tiny safety margin inside the boundary so boundary/deep-zoom
// points always run the exact iteration loop.
__device__ __forceinline__ bool in_cardioid_or_bulb(double x, double y, double eps) {
    double xm = x - 0.25;
    double y2 = y * y;
    double q = xm * xm + y2;
    if (q * (q + xm) + eps < 0.25 * y2) return true;
    double xp1 = x + 1.0;
    if (xp1 * xp1 + y2 + eps < 0.0625) return true;
    return false;
}

struct SampleResult {
    RGBf  color;
    RGBf  colorConj; // conjugate pixel (nx, -ny) for cy == 0 real-axis symmetry
    float smooth;
    float dist_px;
    float nx;
    float ny;
    bool  interior;
};

__global__ void mandel_init_stats_kernel(RenderStats* stats) {
    stats->minSmoothBits = 0x7F7FFFFFu;  // FLT_MAX
    stats->maxSmoothBits = 0u;           // +0.0f
    stats->exteriorCount = 0u;
    stats->interiorCount = 0u;
}

struct PlaneBasis {
    double cx, cy;       // center in double (for 64-bit double kernels)
    double rx, ry;       // d(re)/dx, d(re)/dy =  step*cosA, step*sinA
    double ix, iy;       // d(im)/dx, d(im)/dy = -step*sinA, step*cosA
    double cosA, sinA;   // rotation cos/sin for screen-space 3D normal rotation
};

// Shade a single sample from its escape state.
// (gx, gy) is J^T * z (equal to (zi*di + zj*dj, zj*di - zi*dj) for holomorphic
// maps, and exact for non-holomorphic Tricorn / Burning Ship via 2x2 real Jacobian).
__device__ __forceinline__ SampleResult shade_sample(int iter, int maxIter,
                                                     double m2,
                                                     double gx, double gy,
                                                     double log_dz_offset,
                                                     double log_pixel_size,
                                                     double cosA, double sinA,
                                                     const RenderParams& params,
                                                     bool hasDeriv) {
    bool interior = (iter >= maxIter);
    float smooth_val = (float)iter;
    float dist_px = 1e6f;
    float nx = 0.0f, ny = 0.0f;

    if (!interior) {
        int d = (params.power >= POWER_MIN) ? params.power : 2;
        double log2_z = 0.5 * log2(m2);
        double nu = (d == 2) ? log2(log2_z) : (log2(log2_z) / log2((double)d));
        smooth_val = (float)iter - (float)nu;
        if (smooth_val < 0.0f) smooth_val = 0.0f;

        if (hasDeriv) {
            double g2 = gx * gx + gy * gy;
            if (g2 > 0.0 && m2 > 1.0) {
                double log_z = 0.5 * log(m2);
                double log_dz = 0.5 * (log(g2) - log(m2)) + log_dz_offset;
                double log_d_px = log_z + log(log_z) - log_dz - log_pixel_size;
                if (log_d_px < -40.0) log_d_px = -40.0;
                if (log_d_px > 40.0)  log_d_px = 40.0;
                dist_px = (float)exp(log_d_px);

                double inv_norm = rsqrt(g2);
                double pnx = gx * inv_norm;
                double pny = gy * inv_norm;
                // Rotate normal into screen space so 3D upper-left lighting stays
                // stationary as the camera rotates.
                nx = (float)(pnx * cosA - pny * sinA);
                ny = (float)(pnx * sinA + pny * cosA);
            }
        }
    }

    RGBf base = palette_color_blended(params.palette, params.paletteB, params.paletteBlend,
                                      smooth_val, dist_px, interior,
                                      params.logColor, params.colorDensity, params.colorPhase);
    RGBf c = base;
    RGBf cConj = base;
    if (!interior && params.shading3D && hasDeriv) {
        c     = apply_shading_3d(base, nx,  ny, params.lightAzimuth, params.lightElevation);
        cConj = apply_shading_3d(base, nx, -ny, params.lightAzimuth, params.lightElevation);
    }
    return { c, cConj, smooth_val, dist_px, nx, ny, interior };
}

// Complex squaring & multiplication helpers (64-bit double and 128-bit dd).
// Squaring saves a multiply in both precisions (3 dd_mul vs 4 dd_mul in DD).
__device__ __forceinline__ void csqr_double(double ar, double ai, double& rr, double& ri) {
    rr = ar * ar - ai * ai;
    ri = 2.0 * ar * ai;
}

__device__ __forceinline__ void cmul_double(double ar, double ai, double br, double bi,
                                            double& rr, double& ri) {
    rr = ar * br - ai * bi;
    ri = ar * bi + ai * br;
}

__device__ __forceinline__ void csqr_dd(dd ar, dd ai, dd& rr, dd& ri) {
    rr = dd_sub(dd_mul(ar, ar), dd_mul(ai, ai));
    ri = dd_mul2(dd_mul(ar, ai));
}

__device__ __forceinline__ void cmul_dd(dd ar, dd ai, dd br, dd bi, dd& rr, dd& ri) {
    rr = dd_sub(dd_mul(ar, br), dd_mul(ai, bi));
    ri = dd_add(dd_mul(ar, bi), dd_mul(ai, br));
}

// Compute w^(d-1) and w^d in 64-bit double using optimal addition chains for d in [2, 8]
// (matches cpow_dd's structure; fallback binary exponentiation for any d > 8).
__device__ __forceinline__ void cpow_double(double wr, double wi, int d,
                                            double& pm1_r, double& pm1_i,
                                            double& p_r, double& p_i) {
    double w2r, w2i, w3r, w3i, w4r, w4i;
    switch (d) {
        case 2:
            pm1_r = wr; pm1_i = wi;
            csqr_double(wr, wi, p_r, p_i);
            return;
        case 3:
            csqr_double(wr, wi, pm1_r, pm1_i);
            cmul_double(pm1_r, pm1_i, wr, wi, p_r, p_i);
            return;
        case 4:
            csqr_double(wr, wi, w2r, w2i);
            cmul_double(w2r, w2i, wr, wi, pm1_r, pm1_i);
            csqr_double(w2r, w2i, p_r, p_i);
            return;
        case 5:
            csqr_double(wr, wi, w2r, w2i);
            csqr_double(w2r, w2i, pm1_r, pm1_i);
            cmul_double(pm1_r, pm1_i, wr, wi, p_r, p_i);
            return;
        case 6:
            csqr_double(wr, wi, w2r, w2i);
            csqr_double(w2r, w2i, w4r, w4i);
            cmul_double(w4r, w4i, wr, wi, pm1_r, pm1_i);
            cmul_double(w4r, w4i, w2r, w2i, p_r, p_i);
            return;
        case 7:
            csqr_double(wr, wi, w2r, w2i);
            cmul_double(w2r, w2i, wr, wi, w3r, w3i);
            csqr_double(w3r, w3i, pm1_r, pm1_i);
            cmul_double(pm1_r, pm1_i, wr, wi, p_r, p_i);
            return;
        case 8:
            csqr_double(wr, wi, w2r, w2i);
            csqr_double(w2r, w2i, w4r, w4i);
            cmul_double(w2r, w2i, wr, wi, w3r, w3i);
            cmul_double(w4r, w4i, w3r, w3i, pm1_r, pm1_i);
            csqr_double(w4r, w4i, p_r, p_i);
            return;
        default: {
            double rr = 1.0, ri = 0.0;
            double br = wr, bi = wi;
            int e = d - 1;
            while (e > 0) {
                if (e & 1) {
                    double nr, ni;
                    cmul_double(rr, ri, br, bi, nr, ni);
                    rr = nr; ri = ni;
                }
                e >>= 1;
                if (e > 0) {
                    double nr, ni;
                    csqr_double(br, bi, nr, ni);
                    br = nr; bi = ni;
                }
            }
            pm1_r = rr; pm1_i = ri;
            cmul_double(rr, ri, wr, wi, p_r, p_i);
            return;
        }
    }
}

// Compute w^d in 128-bit double-double using the same optimal addition chains
// for d in [2, 8] (minimizing expensive dd_mul counts; fallback binary exp for d > 8).
__device__ __forceinline__ void cpow_dd(dd wr, dd wi, int d, dd& p_r, dd& p_i) {
    dd w2r, w2i, w3r, w3i, w4r, w4i, w6r, w6i;
    switch (d) {
        case 2:
            csqr_dd(wr, wi, p_r, p_i);
            return;
        case 3:
            csqr_dd(wr, wi, w2r, w2i);
            cmul_dd(w2r, w2i, wr, wi, p_r, p_i);
            return;
        case 4:
            csqr_dd(wr, wi, w2r, w2i);
            csqr_dd(w2r, w2i, p_r, p_i);
            return;
        case 5:
            csqr_dd(wr, wi, w2r, w2i);
            csqr_dd(w2r, w2i, w4r, w4i);
            cmul_dd(w4r, w4i, wr, wi, p_r, p_i);
            return;
        case 6:
            csqr_dd(wr, wi, w2r, w2i);
            csqr_dd(w2r, w2i, w4r, w4i);
            cmul_dd(w4r, w4i, w2r, w2i, p_r, p_i);
            return;
        case 7:
            csqr_dd(wr, wi, w2r, w2i);
            cmul_dd(w2r, w2i, wr, wi, w3r, w3i);
            csqr_dd(w3r, w3i, w6r, w6i);
            cmul_dd(w6r, w6i, wr, wi, p_r, p_i);
            return;
        case 8:
            csqr_dd(wr, wi, w2r, w2i);
            csqr_dd(w2r, w2i, w4r, w4i);
            csqr_dd(w4r, w4i, p_r, p_i);
            return;
        default: {
            bool hasRes = false;
            dd rr = dd_make(1.0), ri = dd_make(0.0);
            dd br = wr, bi = wi;
            int e = d;
            while (e > 0) {
                if (e & 1) {
                    if (!hasRes) {
                        rr = br; ri = bi; hasRes = true;
                    } else {
                        dd nr, ni;
                        cmul_dd(rr, ri, br, bi, nr, ni);
                        rr = nr; ri = ni;
                    }
                }
                e >>= 1;
                if (e > 0) {
                    dd nr, ni;
                    csqr_dd(br, bi, nr, ni);
                    br = nr; bi = ni;
                }
            }
            p_r = rr; p_i = ri;
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Single-sample double-precision evaluator.
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__device__ __forceinline__ SampleResult eval_double_sample(double i0, double j0,
                                                           double log_pixel_size,
                                                           double cosA, double sinA,
                                                           const RenderParams& params) {
    const int formula = params.formula;
    const int d = (params.power >= POWER_MIN) ? params.power : 2;
    const double jb = (double)params.juliaBlend;
    const bool isParamOnly = (jb <= 0.0);

    // Fast path for classic Mandelbrot (z^2 + c, parameter plane): preserves
    // exact original instruction count and analytical cardioid/period-2 shortcut.
    if (formula == FORMULA_MANDELBROT && d == 2 && isParamOnly) {
        if (in_cardioid_or_bulb(i0, j0, 1e-12)) {
            RGBf c = palette_color_blended(params.palette, params.paletteB, params.paletteBlend,
                                           (float)params.maxIter, 0.0f, true,
                                           params.logColor, params.colorDensity, params.colorPhase);
            return { c, c, (float)params.maxIter, 0.0f, 0.0f, 0.0f, true };
        }

        double i = 0.0, j = 0.0;
        double di = 0.0, dj = 0.0, log_dz_offset = 0.0;
        double ox = 0.0, oy = 0.0;
        int period_step = 0;
        int period_limit = PERIOD_INIT_LIMIT;

        int iter = 0;
        double m2 = 0.0;
        while (iter < params.maxIter) {
            double i2 = i * i;
            double j2 = j * j;
            m2 = i2 + j2;
            if (m2 > BAILOUT2) break;
            if (NeedDeriv) {
                double next_di = 2.0 * (i * di - j * dj) + (log_dz_offset == 0.0 ? 1.0 : 0.0);
                double next_dj = 2.0 * (i * dj + j * di);
                di = next_di;
                dj = next_dj;
                if (fabs(di) > 1e30 || fabs(dj) > 1e30) {
                    di *= 1e-30;
                    dj *= 1e-30;
                    log_dz_offset += 69.07755278982137; // 30 * ln(10)
                }
            }
            double next_i = i2 - j2 + i0;
            j = 2.0 * i * j + j0;
            i = next_i;
            iter++;

            if (period_match_double(i, j, ox, oy)) {
                iter = params.maxIter;
                break;
            }
            if (++period_step >= period_limit) {
                ox = i;
                oy = j;
                period_step = 0;
                if (period_limit < PERIOD_MAX_LIMIT) period_limit <<= 1;
            }
        }

        double gx = i * di + j * dj;
        double gy = j * di - i * dj;
        return shade_sample(iter, params.maxIter, m2, gx, gy, log_dz_offset,
                            log_pixel_size, cosA, sinA, params, NeedDeriv);
    }

    // General path: Multibrot z^d + c, Tricorn conj(z)^d + c, Burning Ship,
    // Julia sets, and 4D (z0, c) hyperplane slices for jb in [0, 1].
    // Anchored at pivot (z0 = 0, c = c_*) at pixel p_pivot = (1 - jb) * c_*:
    //   delta = p - (1 - jb) * c_*
    //   z0    = jb * delta
    //   c     = c_* + (1 - jb) * delta
    // Exact derivatives w.r.t. p: dz0/dp = jb, dc/dp = 1 - jb.
    const double oneMinusJb = 1.0 - jb;
    const double dRe = i0 - oneMinusJb * params.juliaRe;
    const double dIm = j0 - oneMinusJb * params.juliaIm;
    double i   = jb * dRe;
    double j   = jb * dIm;
    double cre = params.juliaRe + oneMinusJb * dRe;
    double cim = params.juliaIm + oneMinusJb * dIm;

    // Holomorphic derivative (di, dj) for Multibrot; full 2x2 real Jacobian
    // (jxx, jxy, jyx, jyy) for non-holomorphic Tricorn / Burning Ship.
    double di = jb, dj = 0.0;
    double jxx = jb,  jxy = 0.0;
    double jyx = 0.0, jyy = jb;
    double log_dz_offset = 0.0;

    double ox = i, oy = j;
    int period_step = 0;
    int period_limit = PERIOD_INIT_LIMIT;

    int iter = 0;
    double m2 = 0.0;
    const double df = (double)d;
    while (iter < params.maxIter) {
        m2 = i * i + j * j;
        if (m2 > BAILOUT2) break;

        double wr = i, wi = j;
        double sx = 1.0, sy = 1.0;
        if (formula == FORMULA_TRICORN) {
            wi = -j;
            sy = -1.0;
        } else if (formula == FORMULA_BURNING_SHIP) {
            if (i < 0.0) { wr = -i; sx = -1.0; }
            if (j < 0.0) { wi = -j; sy = -1.0; }
        }

        double pm1_r, pm1_i, p_r, p_i;
        cpow_double(wr, wi, d, pm1_r, pm1_i, p_r, p_i);

        if (NeedDeriv) {
            double pr = df * pm1_r;
            double pi = df * pm1_i;
            double addC = (log_dz_offset == 0.0) ? oneMinusJb : 0.0;
            if (formula == FORMULA_MANDELBROT) {
                double next_di = (pr * di - pi * dj) + addC;
                double next_dj = (pr * dj + pi * di);
                di = next_di;
                dj = next_dj;
                if (fabs(di) > 1e30 || fabs(dj) > 1e30) {
                    di *= 1e-30;
                    dj *= 1e-30;
                    log_dz_offset += 69.07755278982137;
                }
            } else {
                double txx = sx * jxx, txy = sx * jxy;
                double tyx = sy * jyx, tyy = sy * jyy;
                double nxx = pr * txx - pi * tyx + addC;
                double nxy = pr * txy - pi * tyy;
                double nyx = pi * txx + pr * tyx;
                double nyy = pi * txy + pr * tyy + addC;
                jxx = nxx; jxy = nxy; jyx = nyx; jyy = nyy;
                if (fabs(jxx) > 1e30 || fabs(jxy) > 1e30 || fabs(jyx) > 1e30 || fabs(jyy) > 1e30) {
                    jxx *= 1e-30; jxy *= 1e-30;
                    jyx *= 1e-30; jyy *= 1e-30;
                    log_dz_offset += 69.07755278982137;
                }
            }
        }

        i = p_r + cre;
        j = p_i + cim;
        iter++;

        if (period_match_double(i, j, ox, oy)) {
            iter = params.maxIter;
            break;
        }
        if (++period_step >= period_limit) {
            ox = i;
            oy = j;
            period_step = 0;
            if (period_limit < PERIOD_MAX_LIMIT) period_limit <<= 1;
        }
    }

    double gx = 0.0, gy = 0.0;
    if (NeedDeriv) {
        if (formula == FORMULA_MANDELBROT) {
            gx = i * di + j * dj;
            gy = j * di - i * dj;
        } else {
            gx = jxx * i + jyx * j;
            gy = jxy * i + jyy * j;
        }
    }
    return shade_sample(iter, params.maxIter, m2, gx, gy, log_dz_offset,
                        log_pixel_size, cosA, sinA, params, NeedDeriv);
}

// ---------------------------------------------------------------------------
// Per-block reduction of visible smooth escape values into d_stats.
// All 256 threads of the 16x16 block MUST call this unconditionally.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void reduce_block_stats(RenderStats* d_stats,
                                                   float localMin, float localMax,
                                                   unsigned int localExt,
                                                   unsigned int localInt) {
    if (!d_stats) return;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ unsigned int s_ext[256];
    __shared__ unsigned int s_int[256];

    s_min[tid] = localMin;
    s_max[tid] = localMax;
    s_ext[tid] = localExt;
    s_int[tid] = localInt;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_min[tid + stride] < s_min[tid]) s_min[tid] = s_min[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
            s_ext[tid] += s_ext[tid + stride];
            s_int[tid] += s_int[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_ext[0] > 0u) {
            atomicMin(&d_stats->minSmoothBits, __float_as_uint(s_min[0]));
            atomicMax(&d_stats->maxSmoothBits, __float_as_uint(s_max[0]));
            atomicAdd(&d_stats->exteriorCount, s_ext[0]);
        }
        if (s_int[0] > 0u) {
            atomicAdd(&d_stats->interiorCount, s_int[0]);
        }
    }
}

// ---------------------------------------------------------------------------
// Double-precision kernel (optional 2x2 rotated-grid supersampling).
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__global__ void mandel_double_kernel(unsigned int* image, RenderStats* d_stats,
                                     int wpx, int hpx,
                                     RenderParams params,
                                     PlaneBasis basis,
                                     double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double halfW = 0.5 * (double)wpx;
        double halfH = 0.5 * (double)hpx;
        RGBf c;
        if (!params.antialias) {
            double px = (double)x - halfW;
            double py = (double)y - halfH;
            double i0 = basis.cx + px * basis.rx + py * basis.ry;
            double j0 = basis.cy + px * basis.ix + py * basis.iy;
            SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                            basis.cosA, basis.sinA, params);
            c = sr.color;
            if (!sr.interior) {
                localMin = sr.smooth;
                localMax = sr.smooth;
                localExt = 1u;
            } else {
                localInt = 1u;
            }
        } else {
            // 2x2 Rotated Grid Super-Sampling (RGSS) for crisp diagonal filaments.
            const double ox[4] = { -0.125,  0.375, -0.375,  0.125 };
            const double oy[4] = { -0.375, -0.125,  0.125,  0.375 };
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int s = 0; s < 4; ++s) {
                double px = (double)x + ox[s] - halfW;
                double py = (double)y + oy[s] - halfH;
                double i0 = basis.cx + px * basis.rx + py * basis.ry;
                double j0 = basis.cy + px * basis.ix + py * basis.iy;
                SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                                basis.cosA, basis.sinA, params);
                r += sr.color.r; g += sr.color.g; b += sr.color.b;
                if (!sr.interior) {
                    if (sr.smooth < localMin) localMin = sr.smooth;
                    if (sr.smooth > localMax) localMax = sr.smooth;
                    localExt++;
                } else {
                    localInt++;
                }
            }
            c = { r * 0.25f, g * 0.25f, b * 0.25f };
        }
        image[y * wpx + x] = rgbf_to_bgra(c);
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

// ---------------------------------------------------------------------------
// Single-sample double-double (128-bit) evaluator for deep zoom.
// Computes i^2 and j^2 once per iteration and uses dd_mul2 for 2*i*j, cutting
// dd_mul count per iteration from 6 down to 3.
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__device__ __forceinline__ SampleResult eval_dd_sample(dd p_re, dd p_im,
                                                       double log_pixel_size,
                                                       double cosA, double sinA,
                                                       const RenderParams& params) {
    const int formula = params.formula;
    const int d = (params.power >= POWER_MIN) ? params.power : 2;
    const double jb = (double)params.juliaBlend;
    const bool isParamOnly = (jb <= 0.0);

    // Fast path for classic Mandelbrot (z^2 + c, parameter plane): keeps the
    // exact 3-dd_mul hot loop and analytical cardioid/period-2 shortcut.
    if (formula == FORMULA_MANDELBROT && d == 2 && isParamOnly) {
        if (in_cardioid_or_bulb(p_re.hi, p_im.hi, 1e-11)) {
            RGBf c = palette_color_blended(params.palette, params.paletteB, params.paletteBlend,
                                           (float)params.maxIter, 0.0f, true,
                                           params.logColor, params.colorDensity, params.colorPhase);
            return { c, c, (float)params.maxIter, 0.0f, 0.0f, 0.0f, true };
        }

        dd i = dd_make(0.0), j = dd_make(0.0);
        double di = 0.0, dj = 0.0, log_dz_offset = 0.0;
        dd ox = dd_make(0.0), oy = dd_make(0.0);
        int period_step = 0;
        int period_limit = PERIOD_INIT_LIMIT;

        int iter = 0;
        double m2_hi = 0.0;
        while (iter < params.maxIter) {
            dd i2 = dd_mul(i, i);
            dd j2 = dd_mul(j, j);
            dd m2 = dd_add(i2, j2);
            m2_hi = m2.hi;
            if (m2_hi > BAILOUT2) break;
            if (NeedDeriv) {
                double zi = i.hi, zj = j.hi;
                double next_di = 2.0 * (zi * di - zj * dj) + (log_dz_offset == 0.0 ? 1.0 : 0.0);
                double next_dj = 2.0 * (zi * dj + zj * di);
                di = next_di;
                dj = next_dj;
                if (fabs(di) > 1e30 || fabs(dj) > 1e30) {
                    di *= 1e-30;
                    dj *= 1e-30;
                    log_dz_offset += 69.07755278982137; // 30 * ln(10)
                }
            }
            dd next_i = dd_add(dd_sub(i2, j2), p_re);
            dd next_j = dd_add(dd_mul2(dd_mul(i, j)), p_im);
            i = next_i;
            j = next_j;
            iter++;

            if (period_match_dd(i, j, ox, oy)) {
                iter = params.maxIter;
                break;
            }
            if (++period_step >= period_limit) {
                ox = i;
                oy = j;
                period_step = 0;
                if (period_limit < PERIOD_MAX_LIMIT) period_limit <<= 1;
            }
        }

        double gx = i.hi * di + j.hi * dj;
        double gy = j.hi * di - i.hi * dj;
        return shade_sample(iter, params.maxIter, m2_hi, gx, gy, log_dz_offset,
                            log_pixel_size, cosA, sinA, params, NeedDeriv);
    }

    // General 128-bit double-double path: Multibrot, Tricorn, Burning Ship,
    // Julia sets, and 4D (z0, c) hyperplane slices for jb in [0, 1].
    const double oneMinusJb = 1.0 - jb;
    dd ddJb   = dd_make(jb);
    dd ddOmJb = dd_make(oneMinusJb);
    dd ddJRe  = dd_make(params.juliaRe);
    dd ddJIm  = dd_make(params.juliaIm);
    dd dRe = dd_sub(p_re, dd_mul(ddOmJb, ddJRe));
    dd dIm = dd_sub(p_im, dd_mul(ddOmJb, ddJIm));
    dd i   = (jb > 0.0) ? dd_mul(ddJb, dRe) : dd_make(0.0);
    dd j   = (jb > 0.0) ? dd_mul(ddJb, dIm) : dd_make(0.0);
    dd cre = (jb >= 1.0) ? ddJRe : dd_add(ddJRe, dd_mul(ddOmJb, dRe));
    dd cim = (jb >= 1.0) ? ddJIm : dd_add(ddJIm, dd_mul(ddOmJb, dIm));

    double di = jb, dj = 0.0;
    double jxx = jb,  jxy = 0.0;
    double jyx = 0.0, jyy = jb;
    double log_dz_offset = 0.0;

    dd ox = i, oy = j;
    int period_step = 0;
    int period_limit = PERIOD_INIT_LIMIT;

    int iter = 0;
    double m2_hi = 0.0;
    const double df = (double)d;
    while (iter < params.maxIter) {
        m2_hi = i.hi * i.hi + j.hi * j.hi;
        if (m2_hi > BAILOUT2) break;

        dd wr = i, wi = j;
        double sx = 1.0, sy = 1.0;
        if (formula == FORMULA_TRICORN) {
            wi = dd_neg(j);
            sy = -1.0;
        } else if (formula == FORMULA_BURNING_SHIP) {
            if (i.hi < 0.0 || (i.hi == 0.0 && i.lo < 0.0)) { wr = dd_neg(i); sx = -1.0; }
            if (j.hi < 0.0 || (j.hi == 0.0 && j.lo < 0.0)) { wi = dd_neg(j); sy = -1.0; }
        }

        if (NeedDeriv) {
            double pm1_r, pm1_i, dummy_r, dummy_i;
            cpow_double(wr.hi, wi.hi, d, pm1_r, pm1_i, dummy_r, dummy_i);
            double pr = df * pm1_r;
            double pi = df * pm1_i;
            double addC = (log_dz_offset == 0.0) ? oneMinusJb : 0.0;
            if (formula == FORMULA_MANDELBROT) {
                double next_di = (pr * di - pi * dj) + addC;
                double next_dj = (pr * dj + pi * di);
                di = next_di;
                dj = next_dj;
                if (fabs(di) > 1e30 || fabs(dj) > 1e30) {
                    di *= 1e-30;
                    dj *= 1e-30;
                    log_dz_offset += 69.07755278982137;
                }
            } else {
                double txx = sx * jxx, txy = sx * jxy;
                double tyx = sy * jyx, tyy = sy * jyy;
                double nxx = pr * txx - pi * tyx + addC;
                double nxy = pr * txy - pi * tyy;
                double nyx = pi * txx + pr * tyx;
                double nyy = pi * txy + pr * tyy + addC;
                jxx = nxx; jxy = nxy; jyx = nyx; jyy = nyy;
                if (fabs(jxx) > 1e30 || fabs(jxy) > 1e30 || fabs(jyx) > 1e30 || fabs(jyy) > 1e30) {
                    jxx *= 1e-30; jxy *= 1e-30;
                    jyx *= 1e-30; jyy *= 1e-30;
                    log_dz_offset += 69.07755278982137;
                }
            }
        }

        dd p_r, p_i;
        cpow_dd(wr, wi, d, p_r, p_i);
        i = dd_add(p_r, cre);
        j = dd_add(p_i, cim);
        iter++;

        if (period_match_dd(i, j, ox, oy)) {
            iter = params.maxIter;
            break;
        }
        if (++period_step >= period_limit) {
            ox = i;
            oy = j;
            period_step = 0;
            if (period_limit < PERIOD_MAX_LIMIT) period_limit <<= 1;
        }
    }

    double gx = 0.0, gy = 0.0;
    if (NeedDeriv) {
        if (formula == FORMULA_MANDELBROT) {
            gx = i.hi * di + j.hi * dj;
            gy = j.hi * di - i.hi * dj;
        } else {
            gx = jxx * i.hi + jyx * j.hi;
            gy = jxy * i.hi + jyy * j.hi;
        }
    }
    return shade_sample(iter, params.maxIter, m2_hi, gx, gy, log_dz_offset,
                        log_pixel_size, cosA, sinA, params, NeedDeriv);
}

// ---------------------------------------------------------------------------
// Double-double kernel for deep zoom (width < ~5e-11).
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__global__ void mandel_dd_kernel(unsigned int* image, RenderStats* d_stats,
                                 int wpx, int hpx,
                                 RenderParams params,
                                 dd i_center, dd j_center,
                                 PlaneBasis basis,
                                 double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double halfW = 0.5 * (double)wpx;
        double halfH = 0.5 * (double)hpx;

        RGBf c;
        if (!params.antialias) {
            double px = (double)x - halfW;
            double py = (double)y - halfH;
            dd i_off = dd_add(dd_mul(dd_make(px), dd_make(basis.rx)),
                              dd_mul(dd_make(py), dd_make(basis.ry)));
            dd j_off = dd_add(dd_mul(dd_make(px), dd_make(basis.ix)),
                              dd_mul(dd_make(py), dd_make(basis.iy)));
            SampleResult sr = eval_dd_sample<NeedDeriv>(dd_add(i_center, i_off),
                                                        dd_add(j_center, j_off),
                                                        log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
            c = sr.color;
            if (!sr.interior) {
                localMin = sr.smooth;
                localMax = sr.smooth;
                localExt = 1u;
            } else {
                localInt = 1u;
            }
        } else {
            const double ox[4] = { -0.125,  0.375, -0.375,  0.125 };
            const double oy[4] = { -0.375, -0.125,  0.125,  0.375 };
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int s = 0; s < 4; ++s) {
                double px = (double)x + ox[s] - halfW;
                double py = (double)y + oy[s] - halfH;
                dd i_off = dd_add(dd_mul(dd_make(px), dd_make(basis.rx)),
                                  dd_mul(dd_make(py), dd_make(basis.ry)));
                dd j_off = dd_add(dd_mul(dd_make(px), dd_make(basis.ix)),
                                  dd_mul(dd_make(py), dd_make(basis.iy)));
                SampleResult sr = eval_dd_sample<NeedDeriv>(dd_add(i_center, i_off),
                                                            dd_add(j_center, j_off),
                                                            log_pixel_size,
                                                            basis.cosA, basis.sinA, params);
                r += sr.color.r; g += sr.color.g; b += sr.color.b;
                if (!sr.interior) {
                    if (sr.smooth < localMin) localMin = sr.smooth;
                    if (sr.smooth > localMax) localMax = sr.smooth;
                    localExt++;
                } else {
                    localInt++;
                }
            }
            c = { r * 0.25f, g * 0.25f, b * 0.25f };
        }
        image[y * wpx + x] = rgbf_to_bgra(c);
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

// ---------------------------------------------------------------------------
// Two-pass adaptive 2x2 RGSS anti-aliasing kernels (double precision).
// Pass 1 evaluates RGSS subpixel 0 and classifies each pixel:
//   0 = interior, 1 = smooth exterior (dist_px > 6), 2 = near boundary/filament.
// Pass 2 skips subpixels 1..3 for pixels whose entire 3x3 neighborhood is
// solid interior (all 0) or flat smooth exterior (all 1, RGB diff <= 2/255),
// eliminating warp-divergent redundant work inside large bulbs and smooth sky
// while keeping full 2x2 RGSS supersampling on every edge and 3D ridge.
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__global__ void mandel_double_aa_pass1(unsigned int* pass1Img, unsigned char* flags,
                                       RenderStats* d_stats,
                                       int wpx, int hpx,
                                       RenderParams params,
                                       PlaneBasis basis,
                                       double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double px = (double)x - 0.125 - 0.5 * (double)wpx;
        double py = (double)y - 0.375 - 0.5 * (double)hpx;
        double i0 = basis.cx + px * basis.rx + py * basis.ry;
        double j0 = basis.cy + px * basis.ix + py * basis.iy;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
        int idx = y * wpx + x;
        pass1Img[idx] = rgbf_to_bgra(sr.color);
        unsigned char fl = sr.interior ? 0u : ((NeedDeriv && sr.dist_px > 6.0f) ? 1u : 2u);
        flags[idx] = fl;
        if (!sr.interior) {
            localMin = sr.smooth;
            localMax = sr.smooth;
            localExt = 1u;
        } else {
            localInt = 1u;
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

__device__ __forceinline__ bool bgra_close(unsigned int a, unsigned int b, int tol) {
    int dr = (int)((a >> 16) & 0xFFu) - (int)((b >> 16) & 0xFFu);
    int dg = (int)((a >> 8)  & 0xFFu) - (int)((b >> 8)  & 0xFFu);
    int db = (int)(a & 0xFFu)         - (int)(b & 0xFFu);
    return (dr >= -tol && dr <= tol && dg >= -tol && dg <= tol && db >= -tol && db <= tol);
}

template <bool NeedDeriv>
__global__ void mandel_double_aa_pass2(unsigned int* image,
                                       const unsigned int* pass1Img,
                                       const unsigned char* flags,
                                       int wpx, int hpx,
                                       RenderParams params,
                                       PlaneBasis basis,
                                       double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= wpx || y >= hpx) return;

    int idx = y * wpx + x;
    unsigned int p0 = pass1Img[idx];
    unsigned char f0 = flags[idx];

    bool skip = false;
    if (x > 0 && x < wpx - 1 && y > 0 && y < hpx - 1) {
        if (f0 == 0u) {
            // Solid interior bulb: skip if entire 3x3 neighborhood is interior.
            unsigned char allOr =
                flags[idx - wpx - 1] | flags[idx - wpx] | flags[idx - wpx + 1] |
                flags[idx - 1]       |                    flags[idx + 1]       |
                flags[idx + wpx - 1] | flags[idx + wpx] | flags[idx + wpx + 1];
            if (allOr == 0u) skip = true;
        } else if (f0 == 1u) {
            // Smooth exterior far from boundary: skip if 3x3 is smooth and flat.
            bool allSmooth =
                flags[idx - wpx - 1] == 1u && flags[idx - wpx] == 1u && flags[idx - wpx + 1] == 1u &&
                flags[idx - 1]       == 1u                           && flags[idx + 1]       == 1u &&
                flags[idx + wpx - 1] == 1u && flags[idx + wpx] == 1u && flags[idx + wpx + 1] == 1u;
            if (allSmooth &&
                bgra_close(p0, pass1Img[idx - wpx - 1], 2) &&
                bgra_close(p0, pass1Img[idx - wpx],     2) &&
                bgra_close(p0, pass1Img[idx - wpx + 1], 2) &&
                bgra_close(p0, pass1Img[idx - 1],       2) &&
                bgra_close(p0, pass1Img[idx + 1],       2) &&
                bgra_close(p0, pass1Img[idx + wpx - 1], 2) &&
                bgra_close(p0, pass1Img[idx + wpx],     2) &&
                bgra_close(p0, pass1Img[idx + wpx + 1], 2)) {
                skip = true;
            }
        }
    }

    if (skip) {
        image[idx] = p0;
        return;
    }

    // Full 2x2 RGSS supersampling: combine Pass 1's subpixel 0 with subpixels 1..3.
    const double ox[3] = {  0.375, -0.375,  0.125 };
    const double oy[3] = { -0.125,  0.125,  0.375 };
    double halfW = 0.5 * (double)wpx;
    double halfH = 0.5 * (double)hpx;
    float r = ((p0 >> 16) & 0xFFu) * (1.0f / 255.0f);
    float g = ((p0 >> 8)  & 0xFFu) * (1.0f / 255.0f);
    float b = (p0 & 0xFFu)         * (1.0f / 255.0f);
    for (int s = 0; s < 3; ++s) {
        double px = (double)x + ox[s] - halfW;
        double py = (double)y + oy[s] - halfH;
        double i0 = basis.cx + px * basis.rx + py * basis.ry;
        double j0 = basis.cy + px * basis.ix + py * basis.iy;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
        r += sr.color.r; g += sr.color.g; b += sr.color.b;
    }
    image[idx] = rgbf_to_bgra({ r * 0.25f, g * 0.25f, b * 0.25f });
}

// ---------------------------------------------------------------------------
// Real-axis conjugate-symmetry (cy == 0) two-pass adaptive 2x2 RGSS kernels.
// Since Mandelbrot orbits satisfy z_n(conj(c)) = conj(z_n(c)) and
// dz_n(conj(c)) = conj(dz_n(c)), each pixel in rows 0..hpx/2 computes BOTH
// (x, y) with normal (nx, +ny) and its mirror (x, hpx - y) with (nx, -ny) —
// preserving exact directional 3D lighting while cutting GPU work in half.
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__global__ void mandel_double_aa_pass1_sym(unsigned int* pass1Img, unsigned char* flags,
                                           RenderStats* d_stats,
                                           int wpx, int hpx,
                                           RenderParams params,
                                           double i_base, double i_span,
                                           double j_base, double j_span,
                                           double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int halfH = hpx / 2;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y <= halfH) {
        double i0 = i_base + ((double)x - 0.125) / wpx * i_span;
        double j0 = j_base + ((double)y - 0.375) / hpx * j_span;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size, 1.0, 0.0, params);
        int idx = y * wpx + x;
        unsigned char fl = sr.interior ? 0u : ((NeedDeriv && sr.dist_px > 6.0f) ? 1u : 2u);
        pass1Img[idx] = rgbf_to_bgra(sr.color);
        flags[idx] = fl;

        bool hasMirror = (y >= 1 && y < halfH);
        if (hasMirror) {
            int ym = hpx - y;
            int idxM = ym * wpx + x;
            pass1Img[idxM] = rgbf_to_bgra(sr.colorConj);
            flags[idxM] = fl;
        }

        unsigned int mult = hasMirror ? 2u : 1u;
        if (!sr.interior) {
            localMin = sr.smooth;
            localMax = sr.smooth;
            localExt = mult;
        } else {
            localInt = mult;
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

template <bool NeedDeriv>
__global__ void mandel_double_aa_pass2_sym(unsigned int* image,
                                           const unsigned int* pass1Img,
                                           const unsigned char* flags,
                                           int wpx, int hpx,
                                           RenderParams params,
                                           double i_base, double i_span,
                                           double j_base, double j_span,
                                           double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int halfH = hpx / 2;
    if (x >= wpx || y > halfH) return;

    int idx = y * wpx + x;
    bool hasMirror = (y >= 1 && y < halfH);
    int ym = hpx - y;
    int idxM = ym * wpx + x;

    unsigned int p0 = pass1Img[idx];
    unsigned int p0M = hasMirror ? pass1Img[idxM] : p0;
    unsigned char f0 = flags[idx];

    auto canSkipAt = [&](int pIdx, int py, unsigned int pix, unsigned char fl) -> bool {
        if (x <= 0 || x >= wpx - 1 || py <= 0 || py >= hpx - 1) return false;
        if (fl == 0u) {
            unsigned char allOr =
                flags[pIdx - wpx - 1] | flags[pIdx - wpx] | flags[pIdx - wpx + 1] |
                flags[pIdx - 1]       |                     flags[pIdx + 1]       |
                flags[pIdx + wpx - 1] | flags[pIdx + wpx] | flags[pIdx + wpx + 1];
            return allOr == 0u;
        } else if (fl == 1u) {
            bool allSmooth =
                flags[pIdx - wpx - 1] == 1u && flags[pIdx - wpx] == 1u && flags[pIdx - wpx + 1] == 1u &&
                flags[pIdx - 1]       == 1u                            && flags[pIdx + 1]       == 1u &&
                flags[pIdx + wpx - 1] == 1u && flags[pIdx + wpx] == 1u && flags[pIdx + wpx + 1] == 1u;
            return allSmooth &&
                bgra_close(pix, pass1Img[pIdx - wpx - 1], 2) &&
                bgra_close(pix, pass1Img[pIdx - wpx],     2) &&
                bgra_close(pix, pass1Img[pIdx - wpx + 1], 2) &&
                bgra_close(pix, pass1Img[pIdx - 1],       2) &&
                bgra_close(pix, pass1Img[pIdx + 1],       2) &&
                bgra_close(pix, pass1Img[pIdx + wpx - 1], 2) &&
                bgra_close(pix, pass1Img[pIdx + wpx],     2) &&
                bgra_close(pix, pass1Img[pIdx + wpx + 1], 2);
        }
        return false;
    };

    bool skip = canSkipAt(idx, y, p0, f0) && (!hasMirror || canSkipAt(idxM, ym, p0M, f0));
    if (skip) {
        image[idx] = p0;
        if (hasMirror) image[idxM] = p0M;
        return;
    }

    const double ox[3] = {  0.375, -0.375,  0.125 };
    const double oy[3] = { -0.125,  0.125,  0.375 };
    float r  = ((p0  >> 16) & 0xFFu) * (1.0f / 255.0f);
    float g  = ((p0  >> 8)  & 0xFFu) * (1.0f / 255.0f);
    float b  = (p0   & 0xFFu)        * (1.0f / 255.0f);
    float rM = ((p0M >> 16) & 0xFFu) * (1.0f / 255.0f);
    float gM = ((p0M >> 8)  & 0xFFu) * (1.0f / 255.0f);
    float bM = (p0M  & 0xFFu)        * (1.0f / 255.0f);
    for (int s = 0; s < 3; ++s) {
        double i0 = i_base + ((double)x + ox[s]) / wpx * i_span;
        double j0 = j_base + ((double)y + oy[s]) / hpx * j_span;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size, 1.0, 0.0, params);
        r  += sr.color.r;     g  += sr.color.g;     b  += sr.color.b;
        rM += sr.colorConj.r; gM += sr.colorConj.g; bM += sr.colorConj.b;
    }
    image[idx] = rgbf_to_bgra({ r * 0.25f, g * 0.25f, b * 0.25f });
    if (hasMirror) {
        image[idxM] = rgbf_to_bgra({ rM * 0.25f, gM * 0.25f, bM * 0.25f });
    }
}

// ---------------------------------------------------------------------------
// Host entry point. `stream` is a cudaStream_t passed as void* so mandel.h
// stays free of CUDA types (callable from cl-compiled main.cpp).
// ---------------------------------------------------------------------------
static unsigned int*  g_aaPass1Buf = nullptr;
static unsigned char* g_aaFlagsBuf = nullptr;
static size_t         g_aaBufCap   = 0;

static bool ensure_aa_scratch(size_t pixels) {
    if (pixels <= g_aaBufCap && g_aaPass1Buf && g_aaFlagsBuf) return true;
    if (g_aaPass1Buf) { cudaFree(g_aaPass1Buf); g_aaPass1Buf = nullptr; }
    if (g_aaFlagsBuf) { cudaFree(g_aaFlagsBuf); g_aaFlagsBuf = nullptr; }
    g_aaBufCap = 0;
    if (cudaMalloc((void**)&g_aaPass1Buf, pixels * sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc((void**)&g_aaFlagsBuf, pixels * sizeof(unsigned char)) != cudaSuccess) {
        if (g_aaPass1Buf) { cudaFree(g_aaPass1Buf); g_aaPass1Buf = nullptr; }
        if (g_aaFlagsBuf) { cudaFree(g_aaFlagsBuf); g_aaFlagsBuf = nullptr; }
        return false;
    }
    g_aaBufCap = pixels;
    return true;
}

void mandel_render(unsigned int* d_image, RenderStats* d_stats, int wpx, int hpx,
                   RenderParams params, View view, void* stream) {
    if (params.formula < 0 || params.formula >= FORMULA_COUNT) params.formula = FORMULA_MANDELBROT;
    if (params.power < POWER_MIN) params.power = POWER_MIN;
    if (params.power > POWER_MAX) params.power = POWER_MAX;
    if (params.julia && params.juliaBlend <= 0.0f) params.juliaBlend = 1.0f;
    if (!params.julia && params.juliaBlend <= 0.0f) params.juliaBlend = 0.0f;
    if (params.juliaBlend < 0.0f) params.juliaBlend = 0.0f;
    if (params.juliaBlend > 1.0f) params.juliaBlend = 1.0f;
    if (params.lightElevation <= 0.0f) {
        params.lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;
        params.lightElevation = DEFAULT_LIGHT_ELEVATION;
    }

    cudaStream_t s = (cudaStream_t)stream;
    if (d_stats) {
        mandel_init_stats_kernel<<<1, 1, 0, s>>>(d_stats);
    }

    dim3 block(16, 16);
    dim3 grid((wpx + block.x - 1) / block.x, (hpx + block.y - 1) / block.y);

    double j_span = view.width * (double)hpx / wpx;
    double pixel_size = view.width / (double)wpx;
    double log_pixel_size = log(pixel_size > 1e-300 ? pixel_size : 1e-300);
    bool needDeriv = params.shading3D ||
                     (params.palette == PALETTE_DISTANCE_GLOW) ||
                     (params.paletteBlend > 0.0f && params.paletteB == PALETTE_DISTANCE_GLOW);

    double cosA = cos(view.angle);
    double sinA = sin(view.angle);
    if (fabs(sinA) < 1e-15) { sinA = 0.0; cosA = (cosA >= 0.0) ? 1.0 : -1.0; }
    PlaneBasis basis{};
    basis.cx   = view.cx.hi;
    basis.cy   = view.cy.hi;
    basis.rx   =  pixel_size * cosA;
    basis.ry   =  pixel_size * sinA;
    basis.ix   = -pixel_size * sinA;
    basis.iy   =  pixel_size * cosA;
    basis.cosA = cosA;
    basis.sinA = sinA;

    if (params.useDD) {
        if (needDeriv) {
            mandel_dd_kernel<true><<<grid, block, 0, s>>>(
                d_image, d_stats, wpx, hpx, params, view.cx, view.cy,
                basis, log_pixel_size);
        } else {
            mandel_dd_kernel<false><<<grid, block, 0, s>>>(
                d_image, d_stats, wpx, hpx, params, view.cx, view.cy,
                basis, log_pixel_size);
        }
    } else {
        double i_base = view.cx.hi - 0.5 * view.width;
        double j_base = view.cy.hi - 0.5 * j_span;
        bool axisAligned = (fabs(sinA) < 1e-12 && cosA > 0.0);
        bool formulaHasRealSym = (params.formula != FORMULA_BURNING_SHIP) &&
                                 (params.juliaBlend <= 0.0f || params.juliaIm == 0.0);
        bool useRealAxisSym = axisAligned && formulaHasRealSym &&
                              (view.cy.hi == 0.0 && view.cy.lo == 0.0 && (hpx % 2) == 0);
        if (params.antialias && ensure_aa_scratch((size_t)wpx * (size_t)hpx)) {
            if (useRealAxisSym) {
                dim3 halfGrid((wpx + block.x - 1) / block.x, ((hpx / 2 + 1) + block.y - 1) / block.y);
                if (needDeriv) {
                    mandel_double_aa_pass1_sym<true><<<halfGrid, block, 0, s>>>(
                        g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                    mandel_double_aa_pass2_sym<true><<<halfGrid, block, 0, s>>>(
                        d_image, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                } else {
                    mandel_double_aa_pass1_sym<false><<<halfGrid, block, 0, s>>>(
                        g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                    mandel_double_aa_pass2_sym<false><<<halfGrid, block, 0, s>>>(
                        d_image, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                }
            } else if (needDeriv) {
                mandel_double_aa_pass1<true><<<grid, block, 0, s>>>(
                    g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                    basis, log_pixel_size);
                mandel_double_aa_pass2<true><<<grid, block, 0, s>>>(
                    d_image, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                    basis, log_pixel_size);
            } else {
                mandel_double_aa_pass1<false><<<grid, block, 0, s>>>(
                    g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                    basis, log_pixel_size);
                mandel_double_aa_pass2<false><<<grid, block, 0, s>>>(
                    d_image, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                    basis, log_pixel_size);
            }
        } else if (needDeriv) {
            mandel_double_kernel<true><<<grid, block, 0, s>>>(
                d_image, d_stats, wpx, hpx, params, basis, log_pixel_size);
        } else {
            mandel_double_kernel<false><<<grid, block, 0, s>>>(
                d_image, d_stats, wpx, hpx, params, basis, log_pixel_size);
        }
    }
}

// ---------------------------------------------------------------------------
// Fixed-viewpoint field capture + rapid GPU recoloring for phase sweeps.
// ---------------------------------------------------------------------------
template <bool NeedDeriv>
__global__ void mandel_double_field_kernel(SampleField* d_field,
                                           RenderStats* d_stats,
                                           int wpx, int hpx,
                                           RenderParams params,
                                           PlaneBasis basis,
                                           double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double halfW = 0.5 * (double)wpx;
        double halfH = 0.5 * (double)hpx;
        size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
        if (!params.antialias) {
            double px = (double)x - halfW;
            double py = (double)y - halfH;
            double i0 = basis.cx + px * basis.rx + py * basis.ry;
            double j0 = basis.cy + px * basis.ix + py * basis.iy;
            SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                            basis.cosA, basis.sinA, params);
            d_field[idx] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
            if (!sr.interior) {
                localMin = sr.smooth;
                localMax = sr.smooth;
                localExt = 1u;
            } else {
                localInt = 1u;
            }
        } else {
            const double ox[4] = { -0.125,  0.375, -0.375,  0.125 };
            const double oy[4] = { -0.375, -0.125,  0.125,  0.375 };
            size_t base = idx * 4;
            for (int s = 0; s < 4; ++s) {
                double px = (double)x + ox[s] - halfW;
                double py = (double)y + oy[s] - halfH;
                double i0 = basis.cx + px * basis.rx + py * basis.ry;
                double j0 = basis.cy + px * basis.ix + py * basis.iy;
                SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                                basis.cosA, basis.sinA, params);
                d_field[base + s] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
                if (!sr.interior) {
                    if (sr.smooth < localMin) localMin = sr.smooth;
                    if (sr.smooth > localMax) localMax = sr.smooth;
                    localExt++;
                } else {
                    localInt++;
                }
            }
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

template <bool NeedDeriv>
__global__ void mandel_dd_field_kernel(SampleField* d_field,
                                       RenderStats* d_stats,
                                       int wpx, int hpx,
                                       RenderParams params,
                                       dd i_center, dd j_center,
                                       PlaneBasis basis,
                                       double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double halfW = 0.5 * (double)wpx;
        double halfH = 0.5 * (double)hpx;
        size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
        if (!params.antialias) {
            double px = (double)x - halfW;
            double py = (double)y - halfH;
            dd i_off = dd_add(dd_mul(dd_make(px), dd_make(basis.rx)),
                              dd_mul(dd_make(py), dd_make(basis.ry)));
            dd j_off = dd_add(dd_mul(dd_make(px), dd_make(basis.ix)),
                              dd_mul(dd_make(py), dd_make(basis.iy)));
            SampleResult sr = eval_dd_sample<NeedDeriv>(dd_add(i_center, i_off),
                                                        dd_add(j_center, j_off),
                                                        log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
            d_field[idx] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
            if (!sr.interior) {
                localMin = sr.smooth;
                localMax = sr.smooth;
                localExt = 1u;
            } else {
                localInt = 1u;
            }
        } else {
            const double ox[4] = { -0.125,  0.375, -0.375,  0.125 };
            const double oy[4] = { -0.375, -0.125,  0.125,  0.375 };
            size_t base = idx * 4;
            for (int s = 0; s < 4; ++s) {
                double px = (double)x + ox[s] - halfW;
                double py = (double)y + oy[s] - halfH;
                dd i_off = dd_add(dd_mul(dd_make(px), dd_make(basis.rx)),
                                  dd_mul(dd_make(py), dd_make(basis.ry)));
                dd j_off = dd_add(dd_mul(dd_make(px), dd_make(basis.ix)),
                                  dd_mul(dd_make(py), dd_make(basis.iy)));
                SampleResult sr = eval_dd_sample<NeedDeriv>(dd_add(i_center, i_off),
                                                            dd_add(j_center, j_off),
                                                            log_pixel_size,
                                                            basis.cosA, basis.sinA, params);
                d_field[base + s] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
                if (!sr.interior) {
                    if (sr.smooth < localMin) localMin = sr.smooth;
                    if (sr.smooth > localMax) localMax = sr.smooth;
                    localExt++;
                } else {
                    localInt++;
                }
            }
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

__device__ __forceinline__ bool smooth_close(float a, float b, float tol) {
    return fabsf(a - b) <= tol;
}

// Two-pass adaptive 2x2 RGSS field capture (double precision).
// Uses palette-independent smooth-delta closeness (<= 0.02) on smooth exterior
// (dist_px > 6) and skips solid interior bulbs, matching mandel_render's speed.
template <bool NeedDeriv>
__global__ void mandel_double_field_aa_pass1(SampleField* d_field,
                                             unsigned int* pass1Smooth,
                                             unsigned char* flags,
                                             RenderStats* d_stats,
                                             int wpx, int hpx,
                                             RenderParams params,
                                             PlaneBasis basis,
                                             double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y < hpx) {
        double px = (double)x - 0.125 - 0.5 * (double)wpx;
        double py = (double)y - 0.375 - 0.5 * (double)hpx;
        double i0 = basis.cx + px * basis.rx + py * basis.ry;
        double j0 = basis.cy + px * basis.ix + py * basis.iy;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
        size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
        d_field[idx * 4 + 0] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
        pass1Smooth[idx] = __float_as_uint(sr.smooth);
        unsigned char fl = sr.interior ? 0u : ((NeedDeriv && sr.dist_px > 6.0f) ? 1u : 2u);
        flags[idx] = fl;
        if (!sr.interior) {
            localMin = sr.smooth;
            localMax = sr.smooth;
            localExt = 1u;
        } else {
            localInt = 1u;
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

template <bool NeedDeriv>
__global__ void mandel_double_field_aa_pass2(SampleField* d_field,
                                             const unsigned int* pass1Smooth,
                                             const unsigned char* flags,
                                             int wpx, int hpx,
                                             RenderParams params,
                                             PlaneBasis basis,
                                             double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= wpx || y >= hpx) return;

    size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
    unsigned char f0 = flags[idx];
    float s0 = __uint_as_float(pass1Smooth[idx]);

    bool skip = false;
    if (x > 0 && x < wpx - 1 && y > 0 && y < hpx - 1) {
        if (f0 == 0u) {
            unsigned char allOr =
                flags[idx - wpx - 1] | flags[idx - wpx] | flags[idx - wpx + 1] |
                flags[idx - 1]       |                    flags[idx + 1]       |
                flags[idx + wpx - 1] | flags[idx + wpx] | flags[idx + wpx + 1];
            if (allOr == 0u) skip = true;
        } else if (f0 == 1u) {
            bool allSmooth =
                flags[idx - wpx - 1] == 1u && flags[idx - wpx] == 1u && flags[idx - wpx + 1] == 1u &&
                flags[idx - 1]       == 1u                           && flags[idx + 1]       == 1u &&
                flags[idx + wpx - 1] == 1u && flags[idx + wpx] == 1u && flags[idx + wpx + 1] == 1u;
            if (allSmooth &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx - wpx - 1]), 0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx - wpx]),     0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx - wpx + 1]), 0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx - 1]),       0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx + 1]),       0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx + wpx - 1]), 0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx + wpx]),     0.02f) &&
                smooth_close(s0, __uint_as_float(pass1Smooth[idx + wpx + 1]), 0.02f)) {
                skip = true;
            }
        }
    }

    size_t base = idx * 4;
    if (skip) {
        SampleField sf0 = d_field[base + 0];
        d_field[base + 1] = sf0;
        d_field[base + 2] = sf0;
        d_field[base + 3] = sf0;
        return;
    }

    const double ox[3] = {  0.375, -0.375,  0.125 };
    const double oy[3] = { -0.125,  0.125,  0.375 };
    double halfW = 0.5 * (double)wpx;
    double halfH = 0.5 * (double)hpx;
    for (int s = 0; s < 3; ++s) {
        double px = (double)x + ox[s] - halfW;
        double py = (double)y + oy[s] - halfH;
        double i0 = basis.cx + px * basis.rx + py * basis.ry;
        double j0 = basis.cy + px * basis.ix + py * basis.iy;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size,
                                                        basis.cosA, basis.sinA, params);
        d_field[base + 1 + s] = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
    }
}

template <bool NeedDeriv>
__global__ void mandel_double_field_aa_pass1_sym(SampleField* d_field,
                                                 unsigned int* pass1Smooth,
                                                 unsigned char* flags,
                                                 RenderStats* d_stats,
                                                 int wpx, int hpx,
                                                 RenderParams params,
                                                 double i_base, double i_span,
                                                 double j_base, double j_span,
                                                 double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int halfH = hpx / 2;

    float localMin = 3.402823466e+38f;
    float localMax = 0.0f;
    unsigned int localExt = 0u;
    unsigned int localInt = 0u;

    if (x < wpx && y <= halfH) {
        double i0 = i_base + ((double)x - 0.125) / wpx * i_span;
        double j0 = j_base + ((double)y - 0.375) / hpx * j_span;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size, 1.0, 0.0, params);
        size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
        SampleField sf = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
        unsigned int smBits = __float_as_uint(sr.smooth);
        unsigned char fl = sr.interior ? 0u : ((NeedDeriv && sr.dist_px > 6.0f) ? 1u : 2u);
        d_field[idx * 4 + 0] = sf;
        pass1Smooth[idx] = smBits;
        flags[idx] = fl;

        bool hasMirror = (y >= 1 && y < halfH);
        if (hasMirror) {
            int ym = hpx - y;
            size_t idxM = (size_t)ym * (size_t)wpx + (size_t)x;
            d_field[idxM * 4 + 0] = { sf.smooth, sf.dist_px, sf.nx, -sf.ny };
            pass1Smooth[idxM] = smBits;
            flags[idxM] = fl;
        }

        unsigned int mult = hasMirror ? 2u : 1u;
        if (!sr.interior) {
            localMin = sr.smooth;
            localMax = sr.smooth;
            localExt = mult;
        } else {
            localInt = mult;
        }
    }

    reduce_block_stats(d_stats, localMin, localMax, localExt, localInt);
}

template <bool NeedDeriv>
__global__ void mandel_double_field_aa_pass2_sym(SampleField* d_field,
                                                 const unsigned int* pass1Smooth,
                                                 const unsigned char* flags,
                                                 int wpx, int hpx,
                                                 RenderParams params,
                                                 double i_base, double i_span,
                                                 double j_base, double j_span,
                                                 double log_pixel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int halfH = hpx / 2;
    if (x >= wpx || y > halfH) return;

    size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
    bool hasMirror = (y >= 1 && y < halfH);
    int ym = hpx - y;
    size_t idxM = (size_t)ym * (size_t)wpx + (size_t)x;

    unsigned char f0 = flags[idx];
    float s0 = __uint_as_float(pass1Smooth[idx]);
    float s0M = hasMirror ? __uint_as_float(pass1Smooth[idxM]) : s0;

    auto canSkipAt = [&](size_t pIdx, int py, float sm, unsigned char fl) -> bool {
        if (x <= 0 || x >= wpx - 1 || py <= 0 || py >= hpx - 1) return false;
        if (fl == 0u) {
            unsigned char allOr =
                flags[pIdx - wpx - 1] | flags[pIdx - wpx] | flags[pIdx - wpx + 1] |
                flags[pIdx - 1]       |                     flags[pIdx + 1]       |
                flags[pIdx + wpx - 1] | flags[pIdx + wpx] | flags[pIdx + wpx + 1];
            return allOr == 0u;
        } else if (fl == 1u) {
            bool allSmooth =
                flags[pIdx - wpx - 1] == 1u && flags[pIdx - wpx] == 1u && flags[pIdx - wpx + 1] == 1u &&
                flags[pIdx - 1]       == 1u                            && flags[pIdx + 1]       == 1u &&
                flags[pIdx + wpx - 1] == 1u && flags[pIdx + wpx] == 1u && flags[pIdx + wpx + 1] == 1u;
            return allSmooth &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx - wpx - 1]), 0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx - wpx]),     0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx - wpx + 1]), 0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx - 1]),       0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx + 1]),       0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx + wpx - 1]), 0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx + wpx]),     0.02f) &&
                smooth_close(sm, __uint_as_float(pass1Smooth[pIdx + wpx + 1]), 0.02f);
        }
        return false;
    };

    size_t base  = idx * 4;
    size_t baseM = idxM * 4;
    bool skip = canSkipAt(idx, y, s0, f0) && (!hasMirror || canSkipAt(idxM, ym, s0M, f0));
    if (skip) {
        SampleField sf0 = d_field[base + 0];
        d_field[base + 1] = sf0;
        d_field[base + 2] = sf0;
        d_field[base + 3] = sf0;
        if (hasMirror) {
            SampleField sf0M = d_field[baseM + 0];
            d_field[baseM + 1] = sf0M;
            d_field[baseM + 2] = sf0M;
            d_field[baseM + 3] = sf0M;
        }
        return;
    }

    const double ox[3] = {  0.375, -0.375,  0.125 };
    const double oy[3] = { -0.125,  0.125,  0.375 };
    for (int s = 0; s < 3; ++s) {
        double i0 = i_base + ((double)x + ox[s]) / wpx * i_span;
        double j0 = j_base + ((double)y + oy[s]) / hpx * j_span;
        SampleResult sr = eval_double_sample<NeedDeriv>(i0, j0, log_pixel_size, 1.0, 0.0, params);
        SampleField sf = { sr.interior ? -1.0f : sr.smooth, sr.dist_px, sr.nx, sr.ny };
        d_field[base + 1 + s] = sf;
        if (hasMirror) {
            d_field[baseM + 1 + s] = { sf.smooth, sf.dist_px, sf.nx, -sf.ny };
        }
    }
}

__global__ void mandel_recolor_field_kernel(unsigned int* image,
                                            const SampleField* d_field,
                                            int wpx, int hpx,
                                            RenderParams params) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= wpx || y >= hpx) return;

    size_t idx = (size_t)y * (size_t)wpx + (size_t)x;
    int samples = params.antialias ? 4 : 1;
    size_t base = idx * (size_t)samples;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int s = 0; s < samples; ++s) {
        SampleField sf = d_field[base + s];
        bool interior = (sf.smooth < 0.0f);
        float sv = interior ? (float)params.maxIter : sf.smooth;
        RGBf c = palette_color_blended(params.palette, params.paletteB, params.paletteBlend,
                                       sv, sf.dist_px, interior,
                                       params.logColor, params.colorDensity, params.colorPhase);
        if (!interior && params.shading3D) {
            c = apply_shading_3d(c, sf.nx, sf.ny, params.lightAzimuth, params.lightElevation);
        }
        r += c.r; g += c.g; b += c.b;
    }
    float inv = 1.0f / (float)samples;
    image[idx] = rgbf_to_bgra({ r * inv, g * inv, b * inv });
}

void mandel_render_field(SampleField* d_field, int wpx, int hpx,
                         RenderParams params, View view, void* stream,
                         RenderStats* d_stats) {
    if (params.formula < 0 || params.formula >= FORMULA_COUNT) params.formula = FORMULA_MANDELBROT;
    if (params.power < POWER_MIN) params.power = POWER_MIN;
    if (params.power > POWER_MAX) params.power = POWER_MAX;
    if (params.julia && params.juliaBlend <= 0.0f) params.juliaBlend = 1.0f;
    if (!params.julia && params.juliaBlend <= 0.0f) params.juliaBlend = 0.0f;
    if (params.juliaBlend < 0.0f) params.juliaBlend = 0.0f;
    if (params.juliaBlend > 1.0f) params.juliaBlend = 1.0f;
    if (params.lightElevation <= 0.0f) {
        params.lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;
        params.lightElevation = DEFAULT_LIGHT_ELEVATION;
    }

    cudaStream_t s = (cudaStream_t)stream;
    if (d_stats) {
        mandel_init_stats_kernel<<<1, 1, 0, s>>>(d_stats);
    }
    dim3 block(16, 16);
    dim3 grid((wpx + block.x - 1) / block.x, (hpx + block.y - 1) / block.y);

    double j_span = view.width * (double)hpx / wpx;
    double pixel_size = view.width / (double)wpx;
    double log_pixel_size = log(pixel_size > 1e-300 ? pixel_size : 1e-300);
    bool needDeriv = params.shading3D ||
                     (params.palette == PALETTE_DISTANCE_GLOW) ||
                     (params.paletteBlend > 0.0f && params.paletteB == PALETTE_DISTANCE_GLOW);

    double cosA = cos(view.angle);
    double sinA = sin(view.angle);
    if (fabs(sinA) < 1e-15) { sinA = 0.0; cosA = (cosA >= 0.0) ? 1.0 : -1.0; }
    PlaneBasis basis{};
    basis.cx   = view.cx.hi;
    basis.cy   = view.cy.hi;
    basis.rx   =  pixel_size * cosA;
    basis.ry   =  pixel_size * sinA;
    basis.ix   = -pixel_size * sinA;
    basis.iy   =  pixel_size * cosA;
    basis.cosA = cosA;
    basis.sinA = sinA;

    if (params.useDD) {
        if (needDeriv) {
            mandel_dd_field_kernel<true><<<grid, block, 0, s>>>(
                d_field, d_stats, wpx, hpx, params, view.cx, view.cy,
                basis, log_pixel_size);
        } else {
            mandel_dd_field_kernel<false><<<grid, block, 0, s>>>(
                d_field, d_stats, wpx, hpx, params, view.cx, view.cy,
                basis, log_pixel_size);
        }
    } else {
        double i_base = view.cx.hi - 0.5 * view.width;
        double j_base = view.cy.hi - 0.5 * j_span;
        bool axisAligned = (fabs(sinA) < 1e-12 && cosA > 0.0);
        bool formulaHasRealSym = (params.formula != FORMULA_BURNING_SHIP) &&
                                 (params.juliaBlend <= 0.0f || params.juliaIm == 0.0);
        bool useRealAxisSym = axisAligned && formulaHasRealSym &&
                              (view.cy.hi == 0.0 && view.cy.lo == 0.0 && (hpx % 2) == 0);
        if (params.antialias && ensure_aa_scratch((size_t)wpx * (size_t)hpx)) {
            if (useRealAxisSym) {
                dim3 halfGrid((wpx + block.x - 1) / block.x, ((hpx / 2 + 1) + block.y - 1) / block.y);
                if (needDeriv) {
                    mandel_double_field_aa_pass1_sym<true><<<halfGrid, block, 0, s>>>(
                        d_field, g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                    mandel_double_field_aa_pass2_sym<true><<<halfGrid, block, 0, s>>>(
                        d_field, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                } else {
                    mandel_double_field_aa_pass1_sym<false><<<halfGrid, block, 0, s>>>(
                        d_field, g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                    mandel_double_field_aa_pass2_sym<false><<<halfGrid, block, 0, s>>>(
                        d_field, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                        i_base, view.width, j_base, j_span, log_pixel_size);
                }
            } else if (needDeriv) {
                mandel_double_field_aa_pass1<true><<<grid, block, 0, s>>>(
                    d_field, g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                    basis, log_pixel_size);
                mandel_double_field_aa_pass2<true><<<grid, block, 0, s>>>(
                    d_field, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                    basis, log_pixel_size);
            } else {
                mandel_double_field_aa_pass1<false><<<grid, block, 0, s>>>(
                    d_field, g_aaPass1Buf, g_aaFlagsBuf, d_stats, wpx, hpx, params,
                    basis, log_pixel_size);
                mandel_double_field_aa_pass2<false><<<grid, block, 0, s>>>(
                    d_field, g_aaPass1Buf, g_aaFlagsBuf, wpx, hpx, params,
                    basis, log_pixel_size);
            }
        } else if (needDeriv) {
            mandel_double_field_kernel<true><<<grid, block, 0, s>>>(
                d_field, d_stats, wpx, hpx, params, basis, log_pixel_size);
        } else {
            mandel_double_field_kernel<false><<<grid, block, 0, s>>>(
                d_field, d_stats, wpx, hpx, params, basis, log_pixel_size);
        }
    }
}

void mandel_recolor_field(unsigned int* d_image, const SampleField* d_field,
                          int wpx, int hpx, RenderParams params, void* stream) {
    if (params.lightElevation <= 0.0f) {
        params.lightAzimuth   = DEFAULT_LIGHT_AZIMUTH;
        params.lightElevation = DEFAULT_LIGHT_ELEVATION;
    }
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(16, 16);
    dim3 grid((wpx + block.x - 1) / block.x, (hpx + block.y - 1) / block.y);
    mandel_recolor_field_kernel<<<grid, block, 0, s>>>(d_image, d_field, wpx, hpx, params);
}
