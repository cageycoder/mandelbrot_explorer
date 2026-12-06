# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_seahorse_minibrot_index.py -- Generate a seamless, loopable Mandelbrot
zoom + color-phase sweep coordinate index (JSON) from the 0.92x default overview
into an 8.29M x Copper & Patina Seahorse Valley minibrot.

Motion profile:
  1. Zoom In  : C2-smooth ramp-in -> constant-log-speed cruise -> smooth ramp-out
                using exact exponential-homothety center tracking so the target
                minibrot glides smoothly into frame with zero lateral whip-pan.
  2. Phase Hold: Maintains the exact 8.29M x viewpoint while stepping color_phase
                 by +0.005 per frame through one complete [0.00 -> 1.00] cycle.
  3. Zoom Out : Exact reverse of Zoom In back to frame 1 with zero duplicate
                frames at any transition or at the continuous loop seam.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 50

# Default view at 0.92x (default center (-0.75, 0), width = 3.5 / 0.92)
START_CX = Decimal("-0.75")
START_CY = Decimal("0.0")
START_ZOOM = Decimal("0.92")
START_WIDTH = Decimal("3.5") / START_ZOOM

# Exact double-double target view (8.29M x Seahorse Valley minibrot)
TARGET_CX = Decimal("-0.74897874299181855") + Decimal("-2.2998295426846654e-11")
TARGET_CY = Decimal("0.051296160342469498") + Decimal("-3.5789302197716463e-12")
TARGET_WIDTH = Decimal("4.220427252447735e-07")


def to_dd(val: Decimal) -> tuple[float, float]:
    """Split a high-precision Decimal into a double-double (hi, lo) pair."""
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def smooth_cruise_u(t: float, ramp_frac: float = 0.15) -> float:
    """
    C2-smooth progress u(t) in [0, 1] for t in [0, 1]:
      - [0, r]       : cosine-ramped acceleration from 0 to cruise velocity
      - [r, 1 - r]   : steady constant log-zoom cruise velocity
      - [1 - r, 1]   : cosine-ramped deceleration from cruise velocity to 0
    Satisfies u(0)=0, u(1)=1, u'(0)=u'(1)=0, u''(0)=u''(1)=0.
    """
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    r = max(1e-6, min(0.5, ramp_frac))
    denom = 1.0 - r
    if t < r:
        return (0.5 * t - (r / (2.0 * math.pi)) * math.sin(math.pi * t / r)) / denom
    if t <= 1.0 - r:
        return (t - 0.5 * r) / denom
    s = 1.0 - t
    return 1.0 - (0.5 * s - (r / (2.0 * math.pi)) * math.sin(math.pi * s / r)) / denom


def make_view(u: float) -> tuple[float, float, float, float, float]:
    """Return (cx_hi, cx_lo, cy_hi, cy_lo, width) at normalized zoom progress u in [0, 1]."""
    if u <= 0.0:
        cx, cy, w = START_CX, START_CY, START_WIDTH
    elif u >= 1.0:
        cx, cy, w = TARGET_CX, TARGET_CY, TARGET_WIDTH
    else:
        ln_ratio = (TARGET_WIDTH / START_WIDTH).ln()
        w = START_WIDTH * (Decimal(str(u)) * ln_ratio).exp()
        # Exponential homothety: keeps target fixed in screen-space proportions
        # while hitting exact START at u=0 and exact TARGET at u=1.
        s = (w - TARGET_WIDTH) / (START_WIDTH - TARGET_WIDTH)
        cx = TARGET_CX + (START_CX - TARGET_CX) * s
        cy = TARGET_CY + (START_CY - TARGET_CY) * s
    cx_hi, cx_lo = to_dd(cx)
    cy_hi, cy_lo = to_dd(cy)
    return cx_hi, cx_lo, cy_hi, cy_lo, float(w)


def generate_index(
    out_path: str,
    zoom_frames: int = 960,
    ramp_frac: float = 0.15,
    phase_step: float = 0.005,
    fps: int = 60,
    iterations: int = 32768,
) -> dict:
    phase_steps = int(round(1.0 / phase_step))
    zoom_in_views = [make_view(smooth_cruise_u(k / zoom_frames, ramp_frac)) for k in range(zoom_frames + 1)]
    deep_view = zoom_in_views[-1]

    frames = []
    idx = 1

    # 1. Zoom In: k = 0 .. zoom_frames (inclusive -> ends at exact target view, phase 0.00)
    for k, (cx_hi, cx_lo, cy_hi, cy_lo, w) in enumerate(zoom_in_views):
        frames.append({
            "index": idx,
            "segment": "zoom_in",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iterations,
            "color_phase": 0.0,
        })
        idx += 1

    # 2. Color Phase Cycle at deep viewpoint: +0.01 per frame (0.01 .. 0.99, then 0.00)
    cx_hi, cx_lo, cy_hi, cy_lo, w = deep_view
    for p in range(1, phase_steps + 1):
        ph = 0.0 if p == phase_steps else round(p * phase_step, 6)
        frames.append({
            "index": idx,
            "segment": "phase_cycle",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iterations,
            "color_phase": ph,
        })
        idx += 1

    # 3. Zoom Out: exact reverse k = zoom_frames - 1 .. 1 (wraps seamlessly into frame 1)
    for k in range(zoom_frames - 1, 0, -1):
        cx_hi, cx_lo, cy_hi, cy_lo, w = zoom_in_views[k]
        frames.append({
            "index": idx,
            "segment": "zoom_out",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iterations,
            "color_phase": 0.0,
        })
        idx += 1

    total_doublings = math.log2(float(START_WIDTH / TARGET_WIDTH))
    cruise_doublings_per_sec = total_doublings / ((zoom_frames / fps) * (1.0 - ramp_frac))

    data = {
        "version": 1,
        "description": (
            "Seahorse Valley Copper & Patina minibrot zoom loop: "
            f"0.92x default overview -> 8.29M x minibrot -> full color-phase sweep (+{phase_step:g}/frame) -> 0.92x"
        ),
        "loop_mode": "zoom_phase_pingpong",
        "frame_count": len(frames),
        "zoom_frames_one_way": zoom_frames,
        "phase_cycle_frames": phase_steps,
        "ramp_fraction": ramp_frac,
        "default_fps": fps,
        "duration_sec_at_default_fps": round(len(frames) / fps, 3),
        "cruise_zoom_doublings_per_sec": round(cruise_doublings_per_sec, 4),
        "cruise_zoom_factor_per_sec": round(2.0 ** cruise_doublings_per_sec, 4),
        "start_view": {
            "cx": float(START_CX),
            "cy": float(START_CY),
            "width": float(START_WIDTH),
            "zoom": float(START_ZOOM),
        },
        "deepest_view": {
            "frame_index": zoom_frames + 1,
            "phase_end_frame_index": zoom_frames + 1 + phase_steps,
            "cx_hi": deep_view[0],
            "cx_lo": deep_view[1],
            "cy_hi": deep_view[2],
            "cy_lo": deep_view[3],
            "width": deep_view[4],
            "zoom": 3.5 / deep_view[4],
        },
        "render_defaults": {
            "palette": 6,
            "palette_name": "Copper & Patina",
            "log_color": True,
            "color_density": 1.6,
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
    p = argparse.ArgumentParser(description="Generate Seahorse minibrot zoom + phase-cycle JSON index.")
    p.add_argument("--out", default="animation/seahorse_minibrot_frames.json", help="Output JSON path")
    p.add_argument("--zoom-frames", type=int, default=960, help="Frames per one-way zoom (default: 960 = 16s @ 60fps)")
    p.add_argument("--ramp-frac", type=float, default=0.15, help="Smooth accel/decel ramp fraction (default: 0.15)")
    p.add_argument("--phase-step", type=float, default=0.005, help="Color phase step per frame at deep view (default: 0.005)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--iterations", type=int, default=32768, help="Iteration count per frame (default: 32768)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        zoom_frames=args.zoom_frames,
        ramp_frac=args.ramp_frac,
        phase_step=args.phase_step,
        fps=args.fps,
        iterations=args.iterations,
    )
    sv = data["start_view"]
    dv = data["deepest_view"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Zoom-in : frames 0001..{dv['frame_index']:04d} ({args.zoom_frames / args.fps:.2f}s) | "
          f"cruise = {data['cruise_zoom_doublings_per_sec']:.2f} doublings/s ({data['cruise_zoom_factor_per_sec']:.2f}x/s)")
    print(f"  Phase   : frames {dv['frame_index'] + 1:04d}..{dv['phase_end_frame_index']:04d} "
          f"({data['phase_cycle_frames'] / args.fps:.2f}s, +{args.phase_step:g}/frame)")
    print(f"  Zoom-out: frames {dv['phase_end_frame_index'] + 1:04d}..{data['frame_count']:04d} "
          f"({(args.zoom_frames - 1) / args.fps:.2f}s)")
    print(f"  Start   : cx={sv['cx']:.6f}, cy={sv['cy']:.6f}, width={sv['width']:.8f} ({sv['zoom']:.2f}x)")
    print(f"  Target  : cx={dv['cx_hi']:.15f}, cy={dv['cy_hi']:.15f}, width={dv['width']:.8e} ({dv['zoom']:.2f}x)")


if __name__ == "__main__":
    main()
