# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
tests/verify_math.py -- Lightweight precision & math regression test suite for
Mandelbrot Explorer CUDA kernels (double + 128-bit double-double).

Uses Python's built-in `decimal.Decimal` at 80 digits of precision (zero
third-party dependencies) to cross-check GPU outputs from
`tests/test_precision.exe`:

  1. Device `dd` arithmetic (`dd_add`, `dd_sub`, `dd_mul`, `dd_mul2`, `dd_neg`,
     `dd_abs_dd`, `dd_gt`) under `nvcc -O3` (guards against TwoSum magnitude
     ordering & FMA contraction regressions).
  2. `cpow_double` (both w^(d-1) and w^d) and `cpow_dd` across all powers
     d in [2, 8].
  3. Golden orbit & escape-count verification across:
       - Classic Mandelbrot (interior, exterior, parabolic cusp stress cases
         for periodicity false-interior checks, Misiurewicz M_{5,2} & M_{4,1})
       - Higher-power Multibrot (d=3..8), Tricorn, Burning Ship
       - Pure Julia sets and oblique 4D (z_0, c) hyperplane slices
       - Deep-zoom 128-bit DD coordinates (10^10x -> 10^20x) + an 8x8 deep-zoom
         DD reference patch verified pixel-by-pixel against 80-digit Decimal!
  4. Analytical 3D normal `(nx, ny)` verification against central finite
     differences of `smooth` across Mandelbrot, Multibrot d=6, Tricorn,
     Burning Ship, Julia, and 4D slices.
  5. End-to-end GPU render consistency checks (`double` vs `DD` seam at
     `width = 5e-11`, `cy == 0` conjugate symmetry, `SampleField` recolor vs
     direct render, and 4D slice endpoint identities).

Usage:
  python tests\\verify_math.py [--exe tests\\test_precision.exe] [--verbose]
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from decimal import Decimal, getcontext

# 80 decimal digits (~265 bits) -- far beyond 106-bit double-double precision.
getcontext().prec = 80

BAILOUT2_DEC = Decimal("65536")

FORMULA_MANDELBROT = 0
FORMULA_TRICORN = 1
FORMULA_BURNING_SHIP = 2


def dec_to_dd(x: Decimal) -> tuple[float, float]:
    hi = float(x)
    lo = float(x - Decimal.from_float(hi))
    return hi, lo


def dd_to_dec(hi: float, lo: float) -> Decimal:
    return Decimal.from_float(hi) + Decimal.from_float(lo)


def cpow_dec(wr: Decimal, wi: Decimal, d: int) -> tuple[Decimal, Decimal]:
    rr, ri = Decimal(1), Decimal(0)
    br, bi = wr, wi
    e = d
    while e > 0:
        if e & 1:
            rr, ri = rr * br - ri * bi, rr * bi + ri * br
        e >>= 1
        if e > 0:
            br, bi = br * br - bi * bi, Decimal(2) * br * bi
    return rr, ri


def ref_orbit_dec(
    px: Decimal,
    py: Decimal,
    formula: int,
    power: int,
    max_iter: int,
    julia_blend: float,
    julia_re: float,
    julia_im: float,
) -> tuple[bool, float, int]:
    """Arbitrary-precision (80-digit Decimal) reference orbit evaluator.

    Matches the exact pivot-anchored 4D slice definition in mandel.cu without
    any periodicity shortcut so false interiors in GPU periodicity detection
    are caught immediately.
    """
    jb = Decimal.from_float(float(julia_blend))
    om = Decimal(1) - jb
    jre = Decimal.from_float(float(julia_re))
    jim = Decimal.from_float(float(julia_im))

    d_re = px - om * jre
    d_im = py - om * jim
    zr = jb * d_re
    zi = jb * d_im
    cre = jre + om * d_re
    cim = jim + om * d_im

    it = 0
    m2 = Decimal(0)
    while it < max_iter:
        m2 = zr * zr + zi * zi
        if m2 > BAILOUT2_DEC:
            break
        wr, wi = zr, zi
        if formula == FORMULA_TRICORN:
            wi = -zi
        elif formula == FORMULA_BURNING_SHIP:
            if zr < 0:
                wr = -zr
            if zi < 0:
                wi = -zi
        pr, pi = cpow_dec(wr, wi, power)
        zr = pr + cre
        zi = pi + cim
        it += 1

    if it >= max_iter:
        return True, float(max_iter), max_iter

    log2_z = 0.5 * math.log2(float(m2))
    nu = math.log2(log2_z) if power == 2 else (math.log2(log2_z) / math.log2(float(power)))
    smooth = max(0.0, float(it) - nu)
    return False, smooth, it


def fmt_f(x: float) -> str:
    return f"{x:.17g}"


def build_test_plan():
    # ------------------------------------------------------------------
    # 1. GPU double-double arithmetic test cases
    # ------------------------------------------------------------------
    dd_cases = [
        # (name, op, a_dec, b_dec)
        ("add_cancel_small_in_large", "add", Decimal("1") + Decimal("1e-25"), Decimal("-1")),
        ("add_small_plus_large",      "add", Decimal("1e-24"), Decimal("1.5")),
        ("add_large_plus_small",      "add", Decimal("1.5"), Decimal("1e-24")),
        ("add_opposite_sign_close",   "add", Decimal("3.1415926535897932384626433832795"), Decimal("-3.1415926535897931")),
        ("sub_near_equal_hi",         "sub", Decimal("0.74364388703715870475219150611477"), Decimal("0.74364388703715870475219150600000")),
        ("sub_small_minus_large",     "sub", Decimal("1e-27"), Decimal("2.0")),
        ("sub_neg_signs",             "sub", Decimal("-1.4303576324513074123456789012345"), Decimal("-1.4303576324513074000000000000000")),
        ("mul_pi_e",                  "mul", Decimal("3.1415926535897932384626433832795"), Decimal("2.7182818284590452353602874713527")),
        ("mul_fma_split",             "mul", Decimal("1.0000000000000002220446049250313") + Decimal("1e-24"), Decimal("1.0000000000000004440892098500626") - Decimal("3e-25")),
        ("mul_neg_tiny",              "mul", Decimal("-0.74897874301234567890123456789"), Decimal("0.05129616039876543210987654321")),
        ("mul2_exact",                "mul2", Decimal("-1.75551234567890123456789012345"), Decimal("0")),
        ("neg_exact",                 "neg",  Decimal("0.276833481394964123456789012345"), Decimal("0")),
        ("abs_negative",              "abs",  Decimal("-0.123456789012345678901234567890"), Decimal("0")),
        ("abs_positive",              "abs",  Decimal("0.123456789012345678901234567890"), Decimal("0")),
        ("gt_same_hi_lo_greater",     "gt",   Decimal("1.0") + Decimal("2e-25"), Decimal("1.0") + Decimal("1e-25")),
        ("gt_same_hi_lo_less",        "gt",   Decimal("1.0") + Decimal("1e-25"), Decimal("1.0") + Decimal("2e-25")),
        ("gt_equal",                  "gt",   Decimal("1.0") + Decimal("1e-25"), Decimal("1.0") + Decimal("1e-25")),
    ]

    # ------------------------------------------------------------------
    # 2. cpow_double & cpow_dd across all d in [2..8]
    # ------------------------------------------------------------------
    cpow_inputs = [
        ("quad1", Decimal("0.6180339887498948482045868343656"), Decimal("0.7320508075688772935274463415059")),
        ("quad3", Decimal("-0.8414709848078965066525023216303"), Decimal("-0.5403023058681397174009366074430")),
        ("quad4", Decimal("1.1752011936438014568823818505956"), Decimal("-0.4219876543210987654321098765432")),
    ]
    cpow_cases = []
    for label, wr, wi in cpow_inputs:
        for d in range(2, 9):
            cpow_cases.append((f"d{d}_{label}", d, wr, wi))

    # ------------------------------------------------------------------
    # 3. Golden orbit & escape-count cases
    #    (name, use_dd, formula, power, max_iter, jb, jre, jim, px_dec, py_dec, smooth_tol)
    # ------------------------------------------------------------------
    orbit_cases = [
        # Classic Mandelbrot interior / exterior (both double & DD)
        ("m2_origin_interior_d",       0, 0, 2, 1024, 0.0, 0.0, 0.0, Decimal("0"), Decimal("0"), 0.0),
        ("m2_period2_interior_d",      0, 0, 2, 1024, 0.0, 0.0, 0.0, Decimal("-1.0"), Decimal("0"), 0.0),
        ("m2_period3_bulb_interior_d", 0, 0, 2, 2048, 0.0, 0.0, 0.0, Decimal("-0.12"), Decimal("0.74"), 0.0),
        ("m2_period3_bulb_interior_dd",1, 0, 2, 2048, 0.0, 0.0, 0.0, Decimal("-0.12"), Decimal("0.74"), 0.0),
        ("m2_exterior_fast_d",         0, 0, 2, 1024, 0.0, 0.0, 0.0, Decimal("0.5"), Decimal("0.5"), 1e-4),
        ("m2_seahorse_ext_d",          0, 0, 2, 4096, 0.0, 0.0, 0.0, Decimal("-0.7436438870371587"), Decimal("0.13182590420531197"), 2e-3),
        ("m2_seahorse_ext_dd",         1, 0, 2, 4096, 0.0, 0.0, 0.0, Decimal("-0.7436438870371587"), Decimal("0.13182590420531197"), 2e-3),

        # Parabolic cusp stress tests: slow escaping orbits that MUST NOT trigger false periodicity interior!
        ("m2_cusp_0.25_1e-4_d",        0, 0, 2, 2048, 0.0, 0.0, 0.0, Decimal("0.2501"), Decimal("0"), 2e-3),
        ("m2_cusp_0.25_1e-6_d",        0, 0, 2, 8192, 0.0, 0.0, 0.0, Decimal("0.250001"), Decimal("0"), 2e-3),
        ("m2_cusp_0.25_1e-6_dd",       1, 0, 2, 8192, 0.0, 0.0, 0.0, Decimal("0.250001"), Decimal("0"), 2e-3),
        ("m2_neck_-0.75_1e-4i_d",      0, 0, 2, 65536, 0.0, 0.0, 0.0, Decimal("-0.75"), Decimal("0.0001"), 5e-3),
        ("m2_neck_-0.75_1e-4i_dd",     1, 0, 2, 65536, 0.0, 0.0, 0.0, Decimal("-0.75"), Decimal("0.0001"), 5e-3),
        ("m2_misiurewicz_M52_near_d",  0, 0, 2, 4096, 0.0, 0.0, 0.0, Decimal("-1.4303576324513074"), Decimal("1e-7"), 2e-3),
        ("m2_misiurewicz_M41_near_dd", 1, 0, 2, 4096, 0.0, 0.0, 0.0, Decimal("-0.101096363846"), Decimal("0.956286510809") + Decimal("1e-8"), 2e-3),

        # Higher-power Multibrot (d=3..8), Tricorn, Burning Ship (both double & DD)
        ("m3_ext_d",                   0, 0, 3, 2048, 0.0, 0.0, 0.0, Decimal("0.55"), Decimal("0.55"), 1e-3),
        ("m3_ext_dd",                  1, 0, 3, 2048, 0.0, 0.0, 0.0, Decimal("0.55"), Decimal("0.55"), 1e-3),
        ("m4_ext_dd",                  1, 0, 4, 2048, 0.0, 0.0, 0.0, Decimal("-0.68"), Decimal("0.52"), 1e-3),
        ("m5_ext_dd",                  1, 0, 5, 2048, 0.0, 0.0, 0.0, Decimal("0.72"), Decimal("0.31"), 1e-3),
        ("m6_valley_ext_d",            0, 0, 6, 2048, 0.0, 0.0, 0.0, Decimal("0.7372"), Decimal("0.3714"), 2e-3),
        ("m6_valley_ext_dd",           1, 0, 6, 2048, 0.0, 0.0, 0.0, Decimal("0.7372"), Decimal("0.3714"), 2e-3),
        ("m7_ext_dd",                  1, 0, 7, 2048, 0.0, 0.0, 0.0, Decimal("-0.82"), Decimal("0.22"), 1e-3),
        ("m8_ext_d",                   0, 0, 8, 2048, 0.0, 0.0, 0.0, Decimal("0.84"), Decimal("0.21"), 1e-3),
        ("m8_ext_dd",                  1, 0, 8, 2048, 0.0, 0.0, 0.0, Decimal("0.84"), Decimal("0.21"), 1e-3),
        ("tricorn2_ext_d",             0, 1, 2, 2048, 0.0, 0.0, 0.0, Decimal("-0.55"), Decimal("0.62"), 1e-3),
        ("tricorn2_ext_dd",            1, 1, 2, 2048, 0.0, 0.0, 0.0, Decimal("-0.55"), Decimal("0.62"), 1e-3),
        ("tricorn6_ext_dd",            1, 1, 6, 2048, 0.0, 0.0, 0.0, Decimal("0.72"), Decimal("0.42"), 1e-3),
        ("ship2_galleon_ext_d",        0, 2, 2, 2048, 0.0, 0.0, 0.0, Decimal("-1.7555"), Decimal("-0.0410"), 2e-3),
        ("ship2_galleon_ext_dd",       1, 2, 2, 2048, 0.0, 0.0, 0.0, Decimal("-1.7555"), Decimal("-0.0410"), 2e-3),
        ("ship3_ext_dd",               1, 2, 3, 2048, 0.0, 0.0, 0.0, Decimal("-0.92"), Decimal("-0.44"), 1e-3),

        # Julia sets & oblique 4D hyperplane slices (double & DD)
        ("julia2_rabbit_ext_d",        0, 0, 2, 2048, 1.0, -0.1225611668766536, 0.7448617666197442, Decimal("0.35"), Decimal("0.65"), 1e-3),
        ("julia2_rabbit_int_d",        0, 0, 2, 2048, 1.0, -0.1225611668766536, 0.7448617666197442, Decimal("0.0"), Decimal("0.0"), 0.0),
        ("julia6_mandala_ext_d",       0, 0, 6, 2048, 1.0, 0.7505401531, 0.3633901018, Decimal("0.92"), Decimal("0.41"), 1e-3),
        ("slice4d_m2_s05_d",           0, 0, 2, 2048, 0.5, -0.745429, 0.113008, Decimal("-0.12"), Decimal("0.34"), 1e-3),
        ("slice4d_m2_s05_dd",          1, 0, 2, 2048, 0.5, -0.745429, 0.113008, Decimal("-0.12"), Decimal("0.34"), 1e-3),
        ("slice4d_m6_s09_d",           0, 0, 6, 2048, 0.9, 0.7505401531, 0.3633901018, Decimal("0.65"), Decimal("0.55"), 2e-3),
        ("slice4d_m6_s09_dd",          1, 0, 6, 2048, 0.9, 0.7505401531, 0.3633901018, Decimal("0.65"), Decimal("0.55"), 2e-3),
        ("slice4d_tricorn_s04_dd",     1, 1, 2, 2048, 0.4, -0.35, 0.55, Decimal("0.22"), Decimal("0.61"), 1e-3),
        ("slice4d_ship_s06_dd",        1, 2, 2, 2048, 0.6, -1.7555, -0.041, Decimal("-0.55"), Decimal("-0.35"), 1e-3),

        # Deep-zoom 128-bit DD coordinates far past 64-bit double precision (10^10x -> 10^20x!)
        # Elephant Valley minibrot (~9.72B x) & nearby filament
        ("dd_elephant_ext",            1, 0, 2, 16384, 0.0, 0.0, 0.0,
         Decimal("0.276833481394964") + Decimal("2.1e-10"), Decimal("0.007241771799629") + Decimal("1.3e-10"), 5e-3),
        # West Needle lightning dive (~7.29e17x -- completely impossible in FP64!)
        ("dd_west_needle_1e17_int",    1, 0, 2, 4096, 0.0, 0.0, 0.0,
         Decimal("-1.7497591451303665217805725600"), Decimal("0.0"), 0.0),
        ("dd_west_needle_1e17_extA",   1, 0, 2, 4096, 0.0, 0.0, 0.0,
         Decimal("-1.7497591451303665217805725600") + Decimal("1.7e-18"), Decimal("2.3e-18"), 5e-3),
        ("dd_west_needle_1e17_extB",   1, 0, 2, 4096, 0.0, 0.0, 0.0,
         Decimal("-1.7497591451303665217805725600") - Decimal("3.1e-18"), Decimal("1.9e-18"), 5e-3),
        # Ultra-deep 10^21x DD probe along the West Needle
        ("dd_west_needle_1e21_ext",    1, 0, 2, 4096, 0.0, 0.0, 0.0,
         Decimal("-1.7497591451303665217805725600") + Decimal("4.2e-21"), Decimal("7.5e-21"), 5e-3),
    ]

    # Deep-zoom 6x6 DD reference render patch (width = 6e-18, centered on West Needle starburst)
    # Every pixel is cross-checked directly against 80-digit Decimal!
    patch_cx = Decimal("-1.7497591451303665217805725600")
    patch_cy = Decimal("0.0")
    patch_step = Decimal("1.2e-18")
    for gy in range(-3, 3):
        for gx in range(-3, 3):
            px = patch_cx + Decimal(gx) * patch_step + Decimal("0.5") * patch_step
            py = patch_cy + Decimal(gy) * patch_step + Decimal("0.5") * patch_step
            orbit_cases.append((
                f"dd_patch_{gx+3}_{gy+3}",
                1, 0, 2, 4096, 0.0, 0.0, 0.0,
                px, py, 5e-3,
            ))

    # ------------------------------------------------------------------
    # 4. Analytical 3D normal finite-difference verification cases
    #    (name, formula, power, max_iter, jb, jre, jim, px, py, h)
    #    GPU analytical (nx, ny) is compared against 80-digit Decimal central
    #    finite differences of smooth(p), eliminating float32 quantization noise.
    # ------------------------------------------------------------------
    normal_cases = [
        ("norm_m2",           0, 2, 2048, 0.0, 0.0, 0.0, -0.74,   0.14,   1e-6),
        ("norm_m6",           0, 6, 2048, 0.0, 0.0, 0.0,  0.76,   0.38,   1e-6),
        ("norm_tricorn2",     1, 2, 2048, 0.0, 0.0, 0.0, -0.55,   0.62,   1e-6),
        ("norm_tricorn3",     1, 3, 2048, 0.0, 0.0, 0.0,  0.85,   0.75,   1e-6),
        ("norm_ship2",        2, 2, 2048, 0.0, 0.0, 0.0, -1.756, -0.045,  1e-6),
        ("norm_ship3",        2, 3, 2048, 0.0, 0.0, 0.0, -0.92,  -0.44,   1e-6),
        ("norm_julia6",       0, 6, 2048, 1.0, 0.7505401531, 0.3633901018, 0.92, 0.41, 1e-6),
        ("norm_slice4d_m2",   0, 2, 2048, 0.5, -0.745429, 0.113008, -0.45, 0.55, 1e-6),
        ("norm_slice4d_m6",   0, 6, 2048, 0.85, 0.7505401531, 0.3633901018, 0.65, 0.55, 1e-6),
        ("norm_slice4d_ship", 2, 2, 2048, 0.6, -1.7555, -0.041, -0.55, -0.35, 1e-6),
    ]

    return dd_cases, cpow_cases, orbit_cases, normal_cases


def run_suite(exe_path: str, verbose: bool = False) -> int:
    dd_cases, cpow_cases, orbit_cases, normal_cases = build_test_plan()

    lines: list[str] = []
    # Emit DD requests
    for _, op, a_dec, b_dec in dd_cases:
        ah, al = dec_to_dd(a_dec)
        bh, bl = dec_to_dd(b_dec)
        lines.append(f"DD {op} {fmt_f(ah)} {fmt_f(al)} {fmt_f(bh)} {fmt_f(bl)}")

    # Emit CPOW requests
    for _, d, wr, wi in cpow_cases:
        wrh, wrl = dec_to_dd(wr)
        wih, wil = dec_to_dd(wi)
        lines.append(f"CPOW {d} {fmt_f(wrh)} {fmt_f(wrl)} {fmt_f(wih)} {fmt_f(wil)}")

    # Emit SAMPLE requests (first orbit_cases, then 5 probes per normal_case: center, +x, -x, +y, -y)
    log_px_default = math.log(1e-6)
    for _, use_dd, formula, power, max_iter, jb, jre, jim, px, py, _ in orbit_cases:
        pxh, pxl = dec_to_dd(px)
        pyh, pyl = dec_to_dd(py)
        lines.append(
            f"SAMPLE {use_dd} {formula} {power} {max_iter} {fmt_f(jb)} "
            f"{fmt_f(jre)} {fmt_f(jim)} {fmt_f(pxh)} {fmt_f(pxl)} {fmt_f(pyh)} {fmt_f(pyl)} {fmt_f(log_px_default)}"
        )

    normal_sample_offset = len(orbit_cases)
    for _, formula, power, max_iter, jb, jre, jim, px, py, _ in normal_cases:
        lines.append(
            f"SAMPLE 0 {formula} {power} {max_iter} {fmt_f(jb)} "
            f"{fmt_f(jre)} {fmt_f(jim)} {fmt_f(px)} 0 {fmt_f(py)} 0 {fmt_f(log_px_default)}"
        )

    lines.append("RENDER_CHECKS")
    payload = "\n".join(lines) + "\n"

    proc = subprocess.run(
        [exe_path],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"ERROR: {exe_path} exited with code {proc.returncode}")
        if proc.stderr:
            print(proc.stderr)
        return 1

    dd_out: dict[int, tuple[float, float, int]] = {}
    cpow_out: dict[int, tuple[float, ...]] = {}
    sample_out: dict[int, tuple[int, float, float, float, float]] = {}
    render_checks: list[tuple[str, int, int, int, str]] = []

    for raw in proc.stdout.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "DD":
            dd_out[int(parts[1])] = (float(parts[2]), float(parts[3]), int(parts[4]))
        elif tag == "CPOW":
            cpow_out[int(parts[1])] = tuple(float(x) for x in parts[2:10])
        elif tag == "SAMPLE":
            sample_out[int(parts[1])] = (
                int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            )
        elif tag == "RENDER_CHECK":
            render_checks.append((parts[1], int(parts[2]), int(parts[3]), int(parts[4]), parts[5]))

    failures: list[str] = []
    passed = 0
    total = 0

    # --- 1. Check DD arithmetic ---
    dd_max_rel = Decimal(0)
    for idx, (name, op, a_dec, b_dec) in enumerate(dd_cases):
        total += 1
        # Use the exact dd-rounded inputs passed to GPU as the reference operands!
        ah, al = dec_to_dd(a_dec)
        bh, bl = dec_to_dd(b_dec)
        a_in = dd_to_dec(ah, al)
        b_in = dd_to_dec(bh, bl)
        r_hi, r_lo, gt = dd_out[idx]
        if op == "gt":
            expected_gt = 1 if a_in > b_in else 0
            ok = (gt == expected_gt)
            if not ok:
                failures.append(f"[DD] {name}: got gt={gt}, expected {expected_gt}")
            else:
                passed += 1
                if verbose:
                    print(f"  PASS [DD] {name}: gt={gt}")
            continue

        if op == "add":
            ref = a_in + b_in
        elif op == "sub":
            ref = a_in - b_in
        elif op == "mul":
            ref = a_in * b_in
        elif op == "mul2":
            ref = a_in * Decimal(2)
        elif op == "neg":
            ref = -a_in
        elif op == "abs":
            ref = abs(a_in)
        else:
            raise ValueError(op)

        got = dd_to_dec(r_hi, r_lo)
        scale = max(abs(ref), abs(a_in), abs(b_in), Decimal("1e-30"))
        rel_err = abs(got - ref) / scale
        if rel_err > dd_max_rel:
            dd_max_rel = rel_err
        tol = Decimal("1e-30")
        if rel_err <= tol:
            passed += 1
            if verbose:
                print(f"  PASS [DD] {name}: rel_err={float(rel_err):.2e}")
        else:
            failures.append(f"[DD] {name}: rel_err={float(rel_err):.3e} > {float(tol):.1e} (got={got}, ref={ref})")

    # --- 2. Check cpow_double & cpow_dd ---
    cpow_d_max = 0.0
    cpow_dd_max = Decimal(0)
    for idx, (name, d, wr_dec, wi_dec) in enumerate(cpow_cases):
        total += 1
        wrh, wrl = dec_to_dd(wr_dec)
        wih, wil = dec_to_dd(wi_dec)
        wr_in = dd_to_dec(wrh, wrl)
        wi_in = dd_to_dec(wih, wil)

        pm1_r, pm1_i, p_r, p_i, dd_pr_hi, dd_pr_lo, dd_pi_hi, dd_pi_lo = cpow_out[idx]

        # Double reference from (wrh, wih)
        ref_pm1_r_d, ref_pm1_i_d = cpow_dec(Decimal.from_float(wrh), Decimal.from_float(wih), d - 1)
        ref_p_r_d, ref_p_i_d = cpow_dec(Decimal.from_float(wrh), Decimal.from_float(wih), d)
        err_d = max(
            abs(pm1_r - float(ref_pm1_r_d)),
            abs(pm1_i - float(ref_pm1_i_d)),
            abs(p_r - float(ref_p_r_d)),
            abs(p_i - float(ref_p_i_d)),
        )
        scale_d = max(1.0, math.hypot(float(ref_p_r_d), float(ref_p_i_d)))
        rel_d = err_d / scale_d
        if rel_d > cpow_d_max:
            cpow_d_max = rel_d

        # DD reference from (wr_in, wi_in)
        ref_pr_dd, ref_pi_dd = cpow_dec(wr_in, wi_in, d)
        got_pr_dd = dd_to_dec(dd_pr_hi, dd_pr_lo)
        got_pi_dd = dd_to_dec(dd_pi_hi, dd_pi_lo)
        scale_dd = max(Decimal(1), abs(ref_pr_dd) + abs(ref_pi_dd))
        rel_dd = max(abs(got_pr_dd - ref_pr_dd), abs(got_pi_dd - ref_pi_dd)) / scale_dd
        if rel_dd > cpow_dd_max:
            cpow_dd_max = rel_dd

        if rel_d <= 1e-14 and rel_dd <= Decimal("1e-29"):
            passed += 1
            if verbose:
                print(f"  PASS [CPOW] {name}: rel_d={rel_d:.2e}, rel_dd={float(rel_dd):.2e}")
        else:
            failures.append(
                f"[CPOW] {name}: rel_d={rel_d:.3e} (lim 1e-14), rel_dd={float(rel_dd):.3e} (lim 1e-29)"
            )

    # --- 3. Check golden orbits & deep-zoom DD patch ---
    orbit_max_smooth = 0.0
    for idx, (name, use_dd, formula, power, max_iter, jb, jre, jim, px, py, smooth_tol) in enumerate(orbit_cases):
        total += 1
        pxh, pxl = dec_to_dd(px)
        pyh, pyl = dec_to_dd(py)
        px_ref = dd_to_dec(pxh, pxl) if use_dd else Decimal.from_float(pxh)
        py_ref = dd_to_dec(pyh, pyl) if use_dd else Decimal.from_float(pyh)

        ref_int, ref_smooth, ref_iter = ref_orbit_dec(
            px_ref, py_ref, formula, power, max_iter, jb, jre, jim
        )
        got_int_i, got_smooth, _, _, _ = sample_out[idx]
        got_int = (got_int_i != 0)

        if got_int != ref_int:
            failures.append(
                f"[ORBIT] {name}: interior mismatch (gpu={got_int}, smooth={got_smooth:.4f}; "
                f"ref={ref_int}, ref_iter={ref_iter}, ref_smooth={ref_smooth:.4f})"
            )
            continue

        if ref_int:
            passed += 1
            if verbose:
                print(f"  PASS [ORBIT] {name}: interior")
        else:
            diff = abs(got_smooth - ref_smooth)
            if diff > orbit_max_smooth:
                orbit_max_smooth = diff
            if diff <= smooth_tol:
                passed += 1
                if verbose:
                    print(f"  PASS [ORBIT] {name}: smooth={got_smooth:.6f} (ref={ref_smooth:.6f}, diff={diff:.2e})")
            else:
                failures.append(
                    f"[ORBIT] {name}: smooth diff={diff:.5f} > {smooth_tol:.5f} "
                    f"(gpu={got_smooth:.6f}, ref={ref_smooth:.6f})"
                )

    # --- 4. Check analytical 3D normals vs 80-digit Decimal central finite differences ---
    max_angle_deg = 0.0
    for idx, (name, formula, power, max_iter, jb, jre, jim, px, py, h) in enumerate(normal_cases):
        total += 1
        c_int, _, _, nx, ny = sample_out[normal_sample_offset + idx]
        px_d = Decimal.from_float(px)
        py_d = Decimal.from_float(py)
        h_d = Decimal.from_float(h)
        xp_int, s_xp, _ = ref_orbit_dec(px_d + h_d, py_d, formula, power, max_iter, jb, jre, jim)
        xm_int, s_xm, _ = ref_orbit_dec(px_d - h_d, py_d, formula, power, max_iter, jb, jre, jim)
        yp_int, s_yp, _ = ref_orbit_dec(px_d, py_d + h_d, formula, power, max_iter, jb, jre, jim)
        ym_int, s_ym, _ = ref_orbit_dec(px_d, py_d - h_d, formula, power, max_iter, jb, jre, jim)

        if c_int != 0 or xp_int or xm_int or yp_int or ym_int:
            failures.append(f"[NORMAL] {name}: probe hit interior (pick exterior point)")
            continue

        # Smooth escape count decreases as |z| grows away from the set, whereas
        # the outward normal points along grad(|z|), i.e., -grad(smooth).
        gx = -(s_xp - s_xm) / (2.0 * h)
        gy = -(s_yp - s_ym) / (2.0 * h)
        gn = math.hypot(gx, gy)
        an = math.hypot(nx, ny)
        if gn <= 0.0 or an <= 0.0:
            failures.append(f"[NORMAL] {name}: degenerate gradient (gn={gn}, an={an})")
            continue

        dot = max(-1.0, min(1.0, (nx * gx + ny * gy) / (an * gn)))
        angle_deg = math.degrees(math.acos(dot))
        if angle_deg > max_angle_deg:
            max_angle_deg = angle_deg

        if angle_deg <= 0.5:
            passed += 1
            if verbose:
                print(f"  PASS [NORMAL] {name}: angle_err={angle_deg:.4f} deg")
        else:
            failures.append(
                f"[NORMAL] {name}: angle_err={angle_deg:.3f} deg > 0.5 deg "
                f"(analytic=({nx:.5f},{ny:.5f}), fd=({gx/gn:.5f},{gy/gn:.5f}))"
            )

    if proc.stderr and (verbose or failures):
        print("\n[GPU harness stderr]")
        print(proc.stderr.rstrip())

    # --- 5. End-to-end GPU render consistency checks ---
    for name, ok, max_diff, diff_px, detail in render_checks:
        total += 1
        if ok:
            passed += 1
            if verbose:
                print(f"  PASS [RENDER] {name}: max_diff={max_diff}, diff_px={diff_px} ({detail})")
        else:
            failures.append(f"[RENDER] {name}: FAILED (max_diff={max_diff}, diff_px={diff_px}, {detail})")

    # --- Summary ---
    print("Precision & Math Regression Suite Summary")
    print(f"  DD arithmetic ({len(dd_cases):2d} cases)  : max rel err = {float(dd_max_rel):.3e}")
    print(f"  cpow d=2..8   ({len(cpow_cases):2d} cases)  : max double err = {cpow_d_max:.3e} | max dd err = {float(cpow_dd_max):.3e}")
    print(f"  Orbits & DD   ({len(orbit_cases):2d} cases)  : max smooth diff = {orbit_max_smooth:.3e} (incl. 6x6 patch @ 1e-18)")
    print(f"  3D normals    ({len(normal_cases):2d} cases)  : max FD angle err = {max_angle_deg:.4f} deg")
    print(f"  Render checks ({len(render_checks):2d} cases)  : seam, cy=0 sym, SampleField, 4D endpoints")
    print(f"Result: {passed}/{total} passed")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Run GPU precision & math regression tests against 80-digit Decimal.")
    p.add_argument("--exe", default=os.path.join("tests", "test_precision.exe"), help="Path to test_precision.exe")
    p.add_argument("--verbose", "-v", action="store_true", help="Print per-case results")
    args = p.parse_args()

    if not os.path.exists(args.exe):
        print(f"ERROR: {args.exe} not found. Build it first with tests\\build_tests_arm64.bat (or build_tests_x86-64.bat).")
        return 2

    return run_suite(args.exe, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
