# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_spiral_droste_index.py -- Generate a mathematically exact, endlessly
spiraling, non-reversing Misiurewicz Droste loop coordinate index (JSON) in
Cosine (IQ) (`--palette 1 --linear`).

Targets the classic off-axis period-1 Misiurewicz spiral M(4,1) off Douady's
Rabbit (where z_5(c_0) = z_4(c_0), strictly preperiodic onto the repelling
fixed point):
    c_0 = -0.101096363845622161025785445738622565463805442826253483876933
        +  0.956286510809141500771096057729977435809833336510529170034316 i

Its complex multiplier is:
    lambda = 2 * z_4(c_0)
    |lambda|    = 1.328330115300301
    arg(lambda) = +119.553106805173 deg

By Tan Lei's theorem, zooming into c_0 by |lambda|^m while rotating the camera
by m * arg(lambda) (modulo 360 deg!) maps the local Mandelbrot geometry back
onto itself while adding exact +m iterations to every exterior point.

Because 36 * 119.5531 deg = 4303.912 deg == -16.088 deg (mod 360 deg), using
m = 36 steps with 1 full clockwise barrel-roll (+343.912 deg total) produces a
huge, unmistakable 27,480x zoom (14.75 doublings, ~0.98 doublings/s) paired with
a slow, cinematic 22.9 deg/s corkscrew turn over 15.0s @ 60 fps. With linear
coloring at:
    density = 4 / (36 * 0.12 * 0.42) = 2.204585537918871
frame 900 wraps straight into frame 1 in scale, rotation, 3D lighting, and
color with zero ping-pong reverse and zero seam (--no-mirror-loop recommended).
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# Exact 60-digit off-axis Misiurewicz point M(4,1): z_5(c_0) = z_4(c_0)
TARGET_CX = Decimal("-0.101096363845622161025785445738622565463805442826253483876933")
TARGET_CY = Decimal("0.956286510809141500771096057729977435809833336510529170034316")

# Complex multiplier lambda = 2 * z_4(c_0)
LAMBDA_ABS = 1.328330115300301
LAMBDA_ARG_DEG = 119.553106805173

# Linear color coordinate in mandel.h: u = smooth * 0.12 * 0.42 * density + phase
LINEAR_COLOR_COEFF = 0.12 * 0.42  # 0.0504


def to_dd(val: Decimal) -> tuple[float, float]:
    """Split a high-precision Decimal into a double-double (hi, lo) pair."""
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def generate_index(
    out_path: str,
    total_frames: int = 900,
    fps: int = 60,
    steps_per_loop: int = 36,
    extra_turns: int = 1,
    color_cycles: int = 4,
    start_width: float = 1.0e-4,
    iterations: int = 2048,
) -> dict:
    cx_hi, cx_lo = to_dd(TARGET_CX)
    cy_hi, cy_lo = to_dd(TARGET_CY)

    zoom_factor = LAMBDA_ABS ** steps_per_loop
    # Exact multiplier phase reduced to (-180, 180], plus `extra_turns` full 360-deg turns.
    base_angle_deg = ((steps_per_loop * LAMBDA_ARG_DEG + 180.0) % 360.0) - 180.0
    total_angle_deg = base_angle_deg + 360.0 * extra_turns
    exact_linear_density = color_cycles / (steps_per_loop * LINEAR_COLOR_COEFF)

    frames = []
    for k in range(total_frames):
        u = k / total_frames  # [0, 1) -> frame N wraps straight into frame 1
        w = start_width * (zoom_factor ** (-u))
        ang_deg = total_angle_deg * u
        frames.append({
            "index": k + 1,
            "segment": "spiral_droste_loop",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "angle_deg": round(ang_deg, 6),
            "iterations": iterations,
            "color_phase": 0.0,
        })

    end_width = start_width / zoom_factor
    total_doublings = math.log2(zoom_factor)
    dur = total_frames / fps

    data = {
        "version": 1,
        "description": (
            f"Spiraling Misiurewicz M(4,1) Droste loop: "
            f"{zoom_factor:.2f}x zoom ({total_doublings:.2f} doublings) + "
            f"{total_angle_deg:+.2f} deg corkscrew rotation ({steps_per_loop} steps, "
            f"+{color_cycles} exact linear Cosine IQ cycles, {total_frames} frames @ {fps} fps)"
        ),
        "loop_mode": "misiurewicz_spiral_droste",
        "frame_count": len(frames),
        "default_fps": fps,
        "duration_sec_at_default_fps": round(dur, 3),
        "misiurewicz": {
            "point": "M(4,1)",
            "cx": str(TARGET_CX),
            "cy": str(TARGET_CY),
            "lambda_abs": LAMBDA_ABS,
            "lambda_arg_deg": LAMBDA_ARG_DEG,
            "steps_per_loop": steps_per_loop,
            "extra_turns": extra_turns,
            "zoom_factor_per_loop": round(zoom_factor, 6),
            "zoom_doublings_per_loop": round(total_doublings, 4),
            "zoom_doublings_per_sec": round(total_doublings / dur, 4),
            "rotation_deg_per_loop": round(total_angle_deg, 6),
            "rotation_deg_per_sec": round(total_angle_deg / dur, 4),
            "exact_linear_density": round(exact_linear_density, 6),
            "start_width": start_width,
            "end_width": end_width,
        },
        "render_defaults": {
            "palette": 1,
            "palette_name": "Cosine (IQ)",
            "log_color": False,
            "color_density": round(exact_linear_density, 6),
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
    p = argparse.ArgumentParser(
        description="Generate a seamless spiraling Misiurewicz M(4,1) Droste loop JSON index."
    )
    p.add_argument("--out", default="animation/spiral_droste_frames.json", help="Output JSON path")
    p.add_argument("--frames", type=int, default=900, help="Total frames per loop (default: 900 = 15s @ 60fps)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--steps", type=int, default=36, help="Multiplier steps per loop (default: 36 -> 27,480x zoom)")
    p.add_argument("--turns", type=int, default=1, help="Additional full 360-deg turns per loop (default: 1 -> +343.9 deg)")
    p.add_argument("--color-cycles", type=int, default=4, help="Exact integer linear palette cycles per loop (default: 4)")
    p.add_argument("--start-width", type=float, default=1.0e-4, help="Starting view width (default: 1.0e-4 = 35k x)")
    p.add_argument("--iterations", type=int, default=2048, help="Fixed iteration budget (default: 2048)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        total_frames=args.frames,
        fps=args.fps,
        steps_per_loop=args.steps,
        extra_turns=args.turns,
        color_cycles=args.color_cycles,
        start_width=args.start_width,
        iterations=args.iterations,
    )
    m = data["misiurewicz"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Target  : M(4,1) c = {float(TARGET_CX):.15f} + {float(TARGET_CY):.15f}i")
    print(f"  Loop    : {m['zoom_factor_per_loop']:.2f}x zoom ({m['zoom_doublings_per_loop']:.2f} doublings, "
          f"{m['zoom_doublings_per_sec']:.2f} dbl/s), {m['rotation_deg_per_loop']:+.3f} deg ({m['rotation_deg_per_sec']:+.2f} deg/s)")
    print(f"  Span    : width {m['start_width']:.3e} -> {m['end_width']:.3e} "
          f"({3.5/m['start_width']/1e3:.1f}k x -> {3.5/m['end_width']/1e6:.2f}M x)")
    print(f"  Render  : --palette 1 --linear --density {m['exact_linear_density']:.6f} --3d --aa --no-mirror-loop")


if __name__ == "__main__":
    main()
