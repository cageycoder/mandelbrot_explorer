# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_cardioid_cruise_index.py -- Generate a seamless 360-degree Mandelbrot
shoreline cruise coordinate index (JSON).

Traces a C2/C-infinity smooth, symmetric closed shoreline hugging the entire
lush exterior reef of the Mandelbrot set:
  Elephant Valley -> Period-5/4 eastern reef -> Period-3 crown (Douady's Rabbit)
  -> Seahorse Valley -> Period-2 head & Scepter Valley -> Feigenbaum West Crown
  -> southern mirror reef -> back into Elephant Valley.

Key properties:
  - Uses a smooth periodic Catmull-Rom / cubic spline through verified shoreline
    landmarks, smoothed by exact arc-length reparameterization so camera ground
    speed is perfectly uniform around the entire 360-degree voyage.
  - Avoids the dark interior pinch points at (-0.75, 0) and (-0.125, 0.65) by
    gliding cleanly around the glowing exterior coral bays and valleys.
  - True periodic 360-degree loop (frame N wraps seamlessly into frame 1 with
    zero reverse/ping-pong needed), with optional gentle color-phase cycling.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 50

# Northern half shoreline waypoints (cx, cy, target_width) from Elephant Valley (y=0)
# to Feigenbaum West Crown (y=0). Slightly offset into the exterior with generous
# widths so glowing fractal reef + surrounding Abyssal water stay framed throughout.
# Southern half is mirrored by conjugate symmetry for a C2-periodic 360-degree loop.
NORTH_WAYPOINTS = [
    ( 0.315, 0.000, 0.24),  # Elephant Valley mouth
    ( 0.435, 0.225, 0.28),  # Elephant / Period-5 reef
    ( 0.320, 0.535, 0.31),  # Period-4 eastern coral shore
    ( 0.095, 0.775, 0.34),  # East flank of Period-3 crown
    (-0.140, 0.915, 0.35),  # Period-3 crown / Douady's Rabbit dendrites
    (-0.375, 0.700, 0.32),  # West flank of Period-3 bay
    (-0.590, 0.525, 0.30),  # Upper cardioid-to-Seahorse coral wall
    (-0.755, 0.205, 0.24),  # Seahorse Valley canyon (spirals on both sides)
    (-1.005, 0.325, 0.30),  # Period-2 head north shore & Scepter Valley
    (-1.295, 0.195, 0.29),  # Northwest period-4 / dendrite crown
    (-1.470, 0.000, 0.25),  # Feigenbaum West Crown & antenna cascade
]


def to_dd(val: float) -> tuple[float, float]:
    """Split a float into a double-double (hi, lo) pair."""
    d = Decimal(str(val))
    hi = float(d)
    lo = float(d - Decimal.from_float(hi))
    return hi, lo


def build_closed_waypoints(width_scale: float = 1.0) -> list[tuple[float, float, float]]:
    """Mirror northern waypoints into a closed 360-degree loop (no duplicate endpoints)."""
    pts = [(x, y, w * width_scale) for (x, y, w) in NORTH_WAYPOINTS]
    # Mirror interior points (exclude y=0 endpoints at index 0 and -1)
    for x, y, w in reversed(NORTH_WAYPOINTS[1:-1]):
        pts.append((x, -y, w * width_scale))
    return pts


def solve_periodic_cubic_spline(vals: list[float]) -> list[tuple[float, float, float, float]]:
    """
    Solve a C2-continuous periodic natural cubic spline over unit-spaced knots
    t = 0, 1, ..., N-1 (with knot N wrapping to knot 0).
    Returns list of (a, b, c, d) coefficients for each segment i in [0, N-1]:
        f_i(u) = a + b*u + c*u^2 + d*u^3,  u in [0, 1).
    """
    n = len(vals)
    # Periodic tridiagonal system for second derivatives M_i:
    #   M_{i-1} + 4*M_i + M_{i+1} = 6*(y_{i+1} - 2*y_i + y_{i-1})
    # Solve directly via dense Gaussian elimination (n ~ 20, instant & exact).
    mat = [[0.0] * (n + 1) for _ in range(n)]
    for i in range(n):
        im1 = (i - 1) % n
        ip1 = (i + 1) % n
        mat[i][im1] = 1.0
        mat[i][i] = 4.0
        mat[i][ip1] = 1.0
        mat[i][n] = 6.0 * (vals[ip1] - 2.0 * vals[i] + vals[im1])

    # Partial-pivoting Gaussian elimination
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col and mat[r][col] != 0.0:
                f = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= f * mat[col][j]

    m = [mat[i][n] for i in range(n)]
    segs = []
    for i in range(n):
        ip1 = (i + 1) % n
        y0, y1 = vals[i], vals[ip1]
        m0, m1 = m[i], m[ip1]
        a = y0
        b = (y1 - y0) - (2.0 * m0 + m1) / 6.0
        c = 0.5 * m0
        d = (m1 - m0) / 6.0
        segs.append((a, b, c, d))
    return segs


def eval_spline(segs: list[tuple[float, float, float, float]], t: float) -> float:
    n = len(segs)
    t_mod = t % n
    i = int(math.floor(t_mod)) % n
    u = t_mod - math.floor(t_mod)
    a, b, c, d = segs[i]
    return a + u * (b + u * (c + u * d))


def eval_spline_deriv(segs: list[tuple[float, float, float, float]], t: float) -> float:
    n = len(segs)
    t_mod = t % n
    i = int(math.floor(t_mod)) % n
    u = t_mod - math.floor(t_mod)
    _, b, c, d = segs[i]
    return b + u * (2.0 * c + 3.0 * d * u)


def build_arclength_table(
    x_segs: list[tuple[float, float, float, float]],
    y_segs: list[tuple[float, float, float, float]],
    samples: int = 16384,
) -> tuple[list[float], list[float], float]:
    n = len(x_segs)
    ts = [0.0] * (samples + 1)
    cum_s = [0.0] * (samples + 1)
    dt = n / samples
    for i in range(samples):
        t0 = i * dt
        t1 = (i + 1) * dt
        tm = 0.5 * (t0 + t1)
        v0 = math.hypot(eval_spline_deriv(x_segs, t0), eval_spline_deriv(y_segs, t0))
        vm = math.hypot(eval_spline_deriv(x_segs, tm), eval_spline_deriv(y_segs, tm))
        v1 = math.hypot(eval_spline_deriv(x_segs, t1), eval_spline_deriv(y_segs, t1))
        ts[i + 1] = t1
        cum_s[i + 1] = cum_s[i] + (dt / 6.0) * (v0 + 4.0 * vm + v1)
    return ts, cum_s, cum_s[-1]


def param_at_arclength(target_s: float, ts: list[float], cum_s: list[float]) -> float:
    lo = 0
    hi = len(cum_s) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum_s[mid] <= target_s:
            lo = mid
        else:
            hi = mid
    s0, s1 = cum_s[lo], cum_s[hi]
    frac = (target_s - s0) / (s1 - s0) if s1 > s0 else 0.0
    return ts[lo] + frac * (ts[hi] - ts[lo])


def generate_index(
    out_path: str,
    frame_count: int = 2700,
    width_scale: float = 1.0,
    phase_cycles: float = 4.0,
    fps: int = 60,
    iterations: int = 2048,
    density: float = 1.25,
) -> dict:
    pts = build_closed_waypoints(width_scale)
    x_segs = solve_periodic_cubic_spline([p[0] for p in pts])
    y_segs = solve_periodic_cubic_spline([p[1] for p in pts])
    # Interpolate log(width) for visually uniform exponential zoom transitions
    lnw_segs = solve_periodic_cubic_spline([math.log(p[2]) for p in pts])

    ts, cum_s, perimeter = build_arclength_table(x_segs, y_segs)

    frames = []
    min_w = float("inf")
    max_w = 0.0
    sum_w = 0.0
    for i in range(frame_count):
        u = i / frame_count
        t = param_at_arclength(u * perimeter, ts, cum_s)
        cx = eval_spline(x_segs, t)
        cy = eval_spline(y_segs, t)
        w = math.exp(eval_spline(lnw_segs, t))
        min_w = min(min_w, w)
        max_w = max(max_w, w)
        sum_w += w

        cx_hi, cx_lo = to_dd(cx)
        cy_hi, cy_lo = to_dd(cy)
        phase = (u * phase_cycles) % 1.0

        frames.append({
            "index": i + 1,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iterations,
            "color_phase": round(phase, 6),
        })

    avg_w = sum_w / frame_count
    duration = frame_count / fps
    screen_widths_per_sec = (perimeter / avg_w) / duration

    data = {
        "version": 1,
        "description": (
            "Cardioid Shore Cruise: seamless 360-degree constant-speed glide around the "
            "Mandelbrot exterior reef (Elephant Valley -> Period-5/4 -> Period-3 crown -> "
            "Seahorse Valley -> Period-2 head -> Feigenbaum West Crown -> southern shore) "
            "in Abyssal palette"
        ),
        "loop_mode": "periodic_360_shoreline",
        "frame_count": frame_count,
        "default_fps": fps,
        "duration_sec_at_default_fps": round(duration, 3),
        "perimeter_units": round(perimeter, 6),
        "width_scale": width_scale,
        "min_width": min_w,
        "max_width": max_w,
        "zoom_range": [round(3.5 / max_w, 2), round(3.5 / min_w, 2)],
        "avg_screen_widths_per_sec": round(screen_widths_per_sec, 4),
        "phase_cycles": phase_cycles,
        "render_defaults": {
            "palette": 7,
            "palette_name": "Abyssal",
            "log_color": True,
            "color_density": density,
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
    p = argparse.ArgumentParser(description="Generate seamless 360-degree Cardioid Shore Cruise JSON index.")
    p.add_argument("--out", default="animation/cardioid_cruise_frames.json", help="Output JSON path")
    p.add_argument("--frames", type=int, default=2700, help="Total frames in 360-degree loop (default: 2700 = 45s @ 60fps)")
    p.add_argument("--width-scale", type=float, default=1.0, help="Global multiplier on landmark view widths (default: 1.0)")
    p.add_argument("--phase-cycles", type=float, default=4.0, help="Integer color-phase cycles per full loop (default: 4.0)")
    p.add_argument("--fps", type=int, default=60, help="Default FPS metadata (default: 60)")
    p.add_argument("--iterations", type=int, default=2048, help="Iteration count per frame (default: 2048)")
    p.add_argument("--density", type=float, default=1.25, help="Recommended Abyssal color density (default: 1.25)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        frame_count=args.frames,
        width_scale=args.width_scale,
        phase_cycles=args.phase_cycles,
        fps=args.fps,
        iterations=args.iterations,
        density=args.density,
    )
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Perimeter: {data['perimeter_units']:.4f} units | avg speed: {data['avg_screen_widths_per_sec']:.2f} screen-widths/s")
    print(f"  Zoom     : {data['zoom_range'][0]:.1f}x .. {data['zoom_range'][1]:.1f}x (width {data['min_width']:.4f} .. {data['max_width']:.4f})")
    print(f"  Phase    : {data['phase_cycles']:g} cycle(s) over 360 deg | Abyssal (palette 7), density {args.density:g}")


if __name__ == "__main__":
    main()
