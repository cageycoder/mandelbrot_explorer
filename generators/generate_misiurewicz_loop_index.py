# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_misiurewicz_loop_index.py -- Generate a mathematically exact, endless
non-reversing Misiurewicz Droste zoom loop coordinate index (JSON).

Targets the real-axis period-2 band-merging Misiurewicz point M(5, 2):
    z_7(c) = z_5(c),  c0 = -1.43035763245130739897493007239025... + 0i

Why M(5, 2) produces a pixel-exact infinite loop with zero camera rotation:
  - Its repelling 2-cycle has a purely real negative multiplier
    lambda = -1.7214305298052295958997..., so every even power lambda^(2n)
    is strictly positive real (0.000000 deg rotation error).
  - Zooming in by |lambda|^m adds an exact +2*m iterations to every exterior
    pixel in the asymptotic neighborhood of c0.
  - In linear color mode (--linear), color_coord = smooth * 0.0504 * density + phase,
    so choosing density = K / (2 * m * 0.0504) shifts every pixel's palette
    coordinate by an exact integer K across one loop — making frame N match
    frame 1 in both geometry and color for a true endless Droste fall.
  - Sits on the real axis (cy = 0), unlocking the 2x conjugate-symmetry GPU
    fast path in mandel.cu.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# Linear color slope in mandel.h: color_coord = smooth * 0.12 * 0.42 * density + phase
LINEAR_COLOR_SLOPE = 0.12 * 0.42  # 0.0504


def solve_m52() -> tuple[Decimal, Decimal]:
    """Compute M(5, 2) (c0 and its 2-cycle multiplier lambda) to 60 digits."""
    c = Decimal("-1.43035763245")
    k, p = 5, 2
    for _ in range(100):
        z = dz = zk = dzk = Decimal(0)
        for n in range(1, k + p + 1):
            dz = 2 * z * dz + 1
            z = z * z + c
            if n == k:
                zk, dzk = z, dz
        c -= (z - zk) / (dz - dzk)

    z = Decimal(0)
    lam = Decimal(1)
    for n in range(1, k + p + 1):
        z = z * z + c
        if k <= n < k + p:
            lam *= 2 * z
    return c, lam


def to_dd(val: Decimal) -> tuple[float, float]:
    """Split a high-precision Decimal into a double-double (hi, lo) pair."""
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def generate_index(
    out_path: str,
    frame_count: int = 720,
    steps: int = 8,
    start_width: float = 1.0e-5,
    color_cycles: int = 1,
    extra_phase_cycles: float = 0.0,
    fps: int = 60,
    iterations: int = 2048,
    palette: int = 4,
) -> dict:
    if steps < 2 or (steps % 2) != 0:
        raise ValueError("steps must be a positive even integer (e.g. 4, 6, 8) for 0-degree rotation")

    c0, lam = solve_m52()
    abs_lam = abs(lam)
    zoom_factor = float(abs_lam ** steps)
    iter_shift = 2 * steps  # period p = 2 -> exact +2*steps escape-iteration shift
    exact_density = color_cycles / (iter_shift * LINEAR_COLOR_SLOPE)

    cx_hi, cx_lo = to_dd(c0)
    ln_zoom = math.log(zoom_factor)

    frames = []
    for i in range(frame_count):
        # Strictly periodic u in [0, 1): frame 0 at start_width, frame N wraps
        # back to start_width / zoom_factor == start_width geometrically & chromatically.
        u = i / frame_count
        w = start_width * math.exp(-u * ln_zoom)
        phase = (u * extra_phase_cycles) % 1.0
        frames.append({
            "index": i + 1,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": 0.0,
            "cy_lo": 0.0,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iterations,
            "color_phase": round(phase, 6),
        })

    doublings = math.log2(zoom_factor)
    duration = frame_count / fps

    data = {
        "version": 1,
        "description": (
            f"Misiurewicz M(5,2) endless Droste zoom loop: exact {zoom_factor:.3f}x "
            f"(lambda^{steps}, +{iter_shift} linear iters = {color_cycles} exact palette cycle) "
            f"per {duration:.1f}s with zero reverse and zero rotation"
        ),
        "loop_mode": "endless_droste_misiurewicz",
        "misiurewicz_point": "M(5,2)",
        "center_re_hi": cx_hi,
        "center_re_lo": cx_lo,
        "center_im": 0.0,
        "multiplier_lambda": float(lam),
        "steps": steps,
        "zoom_factor_per_loop": zoom_factor,
        "doublings_per_loop": round(doublings, 4),
        "doublings_per_sec": round(doublings / duration, 4),
        "exact_iter_shift_per_loop": iter_shift,
        "frame_count": frame_count,
        "default_fps": fps,
        "duration_sec_at_default_fps": round(duration, 3),
        "start_width": start_width,
        "end_width": start_width / zoom_factor,
        "render_defaults": {
            "palette": palette,
            "palette_name": "Inferno" if palette == 4 else ("Electric" if palette == 5 else "Custom"),
            "log_color": False,
            "color_density": round(exact_density, 6),
            "color_phase": 0.0,
            "shading_3d": True,
            "antialias": True,
            "iterations": iterations,
        },
        "frames": frames,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return data


def main():
    p = argparse.ArgumentParser(description="Generate endless Misiurewicz M(5,2) Droste zoom loop JSON index.")
    p.add_argument("--out", default="animation/misiurewicz_loop_frames.json", help="Output JSON path")
    p.add_argument("--frames", type=int, default=720, help="Frames per seamless loop (default: 720 = 12s @ 60fps)")
    p.add_argument("--steps", type=int, default=8, help="Even multiplier power m (default: 8 -> 77.11x zoom, +16 iters)")
    p.add_argument("--start-width", type=float, default=1.0e-5, help="Starting view width (default: 1e-5 = 350,000x zoom)")
    p.add_argument("--color-cycles", type=int, default=1, help="Exact linear palette cycles per loop (default: 1)")
    p.add_argument("--extra-phase-cycles", type=float, default=0.0, help="Additional color-phase drift cycles per loop (default: 0.0)")
    p.add_argument("--fps", type=int, default=60, help="Default FPS metadata (default: 60)")
    p.add_argument("--iterations", type=int, default=2048, help="Iteration count per frame (default: 2048)")
    p.add_argument("--palette", type=int, default=4, help="Recommended palette index (default: 4 = Inferno)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        frame_count=args.frames,
        steps=args.steps,
        start_width=args.start_width,
        color_cycles=args.color_cycles,
        extra_phase_cycles=args.extra_phase_cycles,
        fps=args.fps,
        iterations=args.iterations,
        palette=args.palette,
    )
    rd = data["render_defaults"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  M(5,2) : c = {data['center_re_hi']:.16f} (lo={data['center_re_lo']:+.3e}), lambda = {data['multiplier_lambda']:.10f}")
    print(f"  Zoom   : {data['zoom_factor_per_loop']:.4f}x per loop ({data['doublings_per_loop']:.2f} doublings, {data['doublings_per_sec']:.2f} doublings/s)")
    print(f"  Range  : width {data['start_width']:.3e} ({3.5/data['start_width']:.0f}x) -> {data['end_width']:.3e} ({3.5/data['end_width']:.0f}x)")
    print(f"  Color  : --linear --density {rd['color_density']:.6f} (exact +{data['exact_iter_shift_per_loop']} iters = {args.color_cycles} cycle)")


if __name__ == "__main__":
    main()
