# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_bulb_zoom_index.py -- Generate a seamless, loopable Mandelbrot zoom
coordinate index (JSON) along the Feigenbaum period-doubling bulb cascade.

Starts with the "head" (period-2 bulb) occupying most of the frame and smoothly
pans & zooms through 6 deeper instances of that circular feature (periods 4, 8,
16, 32, 64, 128) toward the Feigenbaum accumulation point, then smoothly reverses
back to frame 1 with C-infinity periodic cosine easing so continuous playback
loops without any jump or duplicate-frame stutter.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

# High-precision Feigenbaum constants (50 decimal digits -> exact double-double split)
getcontext().prec = 50
FEIGENBAUM_POINT = Decimal("-1.401155189092050600537654297057774746273452")
FEIGENBAUM_DELTA = Decimal("4.669201609102990671853203820466201617258186")


def to_dd(val: Decimal) -> tuple[float, float]:
    """Split a high-precision Decimal into a double-double (hi, lo) pair."""
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def generate_index(
    out_path: str,
    frame_count: int = 1200,
    generations: float = 6.0,
    start_cx: float = -1.30,
    start_cy: float = 0.0,
    start_width: float = 1.45,
    default_fps: int = 60,
    recommended_iterations_4k: int = 8192,
) -> dict:
    cx0 = Decimal(str(start_cx))
    cy0 = Decimal(str(start_cy))
    w0 = Decimal(str(start_width))
    ln_delta = FEIGENBAUM_DELTA.ln()
    dcx = cx0 - FEIGENBAUM_POINT
    gen_dec = Decimal(str(generations))

    frames = []
    for i in range(frame_count):
        # Periodic phase theta in [0, 2*pi): frame 0 -> u=0 (head),
        # frame N/2 -> u=1 (deepest bulb), frame N-1 -> smoothly approaches frame 0.
        theta = (2.0 * math.pi * i) / frame_count
        u = 0.5 * (1.0 - math.cos(theta))  # C-infinity periodic in [0, 1]
        g = Decimal(str(u)) * gen_dec
        scale = (-g * ln_delta).exp()      # delta^(-g)

        cx = FEIGENBAUM_POINT + dcx * scale
        cy = cy0 * scale
        w = w0 * scale

        cx_hi, cx_lo = to_dd(cx)
        cy_hi, cy_lo = to_dd(cy)
        w_f = float(w)
        zoom = 3.5 / w_f

        frames.append({
            "index": i + 1,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w_f,
            "zoom": zoom,
            "generation": round(float(g), 6),
        })

    deepest = frames[frame_count // 2]
    data = {
        "version": 1,
        "description": (
            f"Mandelbrot Feigenbaum period-doubling smooth zoom loop "
            f"(period-2 head -> {generations:g} deeper circular bulbs -> head)"
        ),
        "target_feigenbaum_re": float(FEIGENBAUM_POINT),
        "feigenbaum_delta": float(FEIGENBAUM_DELTA),
        "generations": generations,
        "loop_mode": "pingpong_cosine",
        "frame_count": frame_count,
        "default_fps": default_fps,
        "duration_sec_at_default_fps": round(frame_count / default_fps, 3),
        "start_view": {
            "cx": start_cx,
            "cy": start_cy,
            "width": start_width,
            "zoom": 3.5 / start_width,
        },
        "deepest_view": {
            "frame_index": deepest["index"],
            "cx_hi": deepest["cx_hi"],
            "cx_lo": deepest["cx_lo"],
            "cy_hi": deepest["cy_hi"],
            "cy_lo": deepest["cy_lo"],
            "width": deepest["width"],
            "zoom": deepest["zoom"],
        },
        "render_defaults": {
            "palette": 3,
            "palette_name": "Ultra Fractal",
            "log_color": True,
            "color_density": 1.0,
            "color_phase": 0.0,
            "shading_3d": True,
            "antialias": True,
            "recommended_iterations_4k": recommended_iterations_4k,
        },
        "frames": frames,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return data


def main():
    p = argparse.ArgumentParser(description="Generate Mandelbrot zoom animation coordinate JSON.")
    p.add_argument("--out", default="animation/frames.json", help="Output JSON path")
    p.add_argument("--frames", type=int, default=1200, help="Total frame count (default: 1200)")
    p.add_argument("--generations", type=float, default=6.0, help="Deeper circular bulb generations (default: 6.0)")
    p.add_argument("--start-cx", type=float, default=-1.30, help="Start center Re (default: -1.30)")
    p.add_argument("--start-cy", type=float, default=0.0, help="Start center Im (default: 0.0)")
    p.add_argument("--start-width", type=float, default=1.45, help="Start view width (default: 1.45, ~2.41x zoom)")
    p.add_argument("--fps", type=int, default=60, help="Default FPS metadata (default: 60)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        frame_count=args.frames,
        generations=args.generations,
        start_cx=args.start_cx,
        start_cy=args.start_cy,
        start_width=args.start_width,
        default_fps=args.fps,
    )
    sv = data["start_view"]
    dv = data["deepest_view"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Start   (frame 0001): cx={sv['cx']:.12f}, width={sv['width']:.6g} ({sv['zoom']:.2f}x)")
    print(f"  Deepest (frame {dv['frame_index']:04d}): cx={dv['cx_hi']:.15f}, width={dv['width']:.6g} ({dv['zoom']:.1f}x)")
    f1, f2, fn = data["frames"][0], data["frames"][1], data["frames"][-1]
    print(f"  Loop check: frame 0002 width={f2['width']:.12g} vs frame {fn['index']:04d} width={fn['width']:.12g} (diff={abs(f2['width']-fn['width']):.2e})")


if __name__ == "__main__":
    main()
