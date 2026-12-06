# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_burning_ship_relight_index.py -- Generate a seamless, loopable Burning
Ship Armada approach + 3D relighting spotlight showcase coordinate index (JSON)
in monochrome Greyscale (`--formula burning_ship --palette 2`).

Showcases the Burning Ship fractal and dynamic GPU SampleField 3D relighting
(orbiting light azimuth + dramatic grazing-to-overhead elevation breathing):
  1. Approach (8.0s) : C2-smooth ease-in -> cruise -> ease-out from the full
                       Burning Ship overview (-0.45 - 0.45i, width 4.4) into
                       the Western Armada Ghost Galleon (-1.7555 - 0.0410i,
                       width 0.165, 26.7x zoom) while shifting the key light
                       from high upper-left moonlight (225 deg, 58 deg) down to
                       storm-horizon light (135 deg, 22 deg).
  2. Spotlight Hold (12.0s) : Anchored on the Ghost Galleon -- 100% accelerated
                       by GPU SampleField re-shading with zero orbit
                       recomputation! Performs a C-infinity eased 360-degree
                       clockwise lighthouse orbit (135 -> 495 deg) while
                       breathing elevation smoothly between 9 deg grazing
                       raking light and 68 deg high moonlight:
                         el(t) = 27 - 23*cos(2*pi*t) + 18*cos(4*pi*t)
  3. Pullback (8.0s) : Exact reverse of Approach -- 100% replayed losslessly
                       from QOI cache in mandel_anim.exe with zero duplicate
                       frames at any transition or loop seam.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 50

# Burning Ship overview -> Western Armada Ghost Galleon (twin gothic masts + mercury horizon)
START_CX = Decimal("-0.45")
START_CY = Decimal("-0.45")
START_WIDTH = Decimal("4.4")

TARGET_CX = Decimal("-1.7555")
TARGET_CY = Decimal("-0.0410")
TARGET_WIDTH = Decimal("0.165")

START_LIGHT_AZ = 225.0
START_LIGHT_EL = 58.0
HOLD_BASE_AZ = 135.0
HOLD_BASE_EL = 22.0


def to_dd(val: Decimal) -> tuple[float, float]:
    """Split a high-precision Decimal into a double-double (hi, lo) pair."""
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def smooth_cruise_u(t: float, ramp_frac: float = 0.20) -> float:
    """C2-smooth ramp-in -> constant-log-speed cruise -> ramp-out in [0, 1]."""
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
    """Return (cx_hi, cx_lo, cy_hi, cy_lo, width) with smooth homothety center tracking."""
    if u <= 0.0:
        cx, cy, w = START_CX, START_CY, START_WIDTH
    elif u >= 1.0:
        cx, cy, w = TARGET_CX, TARGET_CY, TARGET_WIDTH
    else:
        ln_ratio = (TARGET_WIDTH / START_WIDTH).ln()
        w = START_WIDTH * (Decimal(str(u)) * ln_ratio).exp()
        s = (w - TARGET_WIDTH) / (START_WIDTH - TARGET_WIDTH)
        cx = TARGET_CX + (START_CX - TARGET_CX) * s
        cy = TARGET_CY + (START_CY - TARGET_CY) * s
    cx_hi, cx_lo = to_dd(cx)
    cy_hi, cy_lo = to_dd(cy)
    return cx_hi, cx_lo, cy_hi, cy_lo, float(w)


def iter_for_u(u: float, min_iter: int, max_iter: int) -> int:
    """Smoothly ramp iteration budget with zoom progress (rounded to multiple of 64)."""
    val = min_iter + (max_iter - min_iter) * (u ** 1.2)
    return max(min_iter, min(max_iter, int(round(val / 64.0)) * 64))


def generate_index(
    out_path: str,
    zoom_frames: int = 480,
    hold_frames: int = 720,
    ramp_frac: float = 0.20,
    fps: int = 60,
    min_iterations: int = 512,
    max_iterations: int = 2048,
    density: float = 1.35,
) -> dict:
    zoom_in_entries = []
    for k in range(zoom_frames + 1):
        u = smooth_cruise_u(k / zoom_frames, ramp_frac)
        cx_hi, cx_lo, cy_hi, cy_lo, w = make_view(u)
        iters = iter_for_u(u, min_iterations, max_iterations)
        # Smoothly ease key light from high upper-left moonlight into storm-horizon angle
        s_light = 0.5 * (1.0 - math.cos(math.pi * (k / zoom_frames)))
        az = (START_LIGHT_AZ + (HOLD_BASE_AZ - START_LIGHT_AZ) * s_light) % 360.0
        el = START_LIGHT_EL + (HOLD_BASE_EL - START_LIGHT_EL) * s_light
        zoom_in_entries.append((cx_hi, cx_lo, cy_hi, cy_lo, w, iters, round(az, 4), round(el, 4)))

    deep_cx_hi, deep_cx_lo, deep_cy_hi, deep_cy_lo, deep_w, deep_iters, _, _ = zoom_in_entries[-1]

    frames = []
    idx = 1

    # 1. Approach: k = 0 .. zoom_frames (ends anchored on Ghost Galleon at 135 deg, 22 deg)
    for cx_hi, cx_lo, cy_hi, cy_lo, w, iters, az, el in zoom_in_entries:
        frames.append({
            "index": idx,
            "segment": "approach",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": round(3.5 / w, 6),
            "iterations": iters,
            "color_phase": 0.0,
            "light_az": az,
            "light_el": el,
        })
        idx += 1

    # 2. 3D Spotlight Hold: j = 1 .. hold_frames - 1 (100% GPU SampleField re-shaded!)
    #    - Azimuth : C-infinity smooth 360-deg clockwise orbit (zero start/end angular velocity)
    #    - Elevation: C-infinity breath 22 -> 9 (raking) -> 68 (high moonlight) -> 9 (raking) -> 22
    hold_emitted = max(0, hold_frames - 1)
    for j in range(1, hold_frames):
        t = j / hold_frames
        u_az = t - math.sin(2.0 * math.pi * t) / (2.0 * math.pi)
        az = (HOLD_BASE_AZ + 360.0 * u_az) % 360.0
        el = 27.0 - 23.0 * math.cos(2.0 * math.pi * t) + 18.0 * math.cos(4.0 * math.pi * t)
        frames.append({
            "index": idx,
            "segment": "spotlight_hold",
            "cx_hi": deep_cx_hi,
            "cx_lo": deep_cx_lo,
            "cy_hi": deep_cy_hi,
            "cy_lo": deep_cy_lo,
            "width": deep_w,
            "zoom": round(3.5 / deep_w, 6),
            "iterations": deep_iters,
            "color_phase": 0.0,
            "light_az": round(az, 4),
            "light_el": round(el, 4),
        })
        idx += 1

    # 3. Pullback: exact reverse k = zoom_frames - 1 .. 1 (100% lossless QOI replay!)
    for k in range(zoom_frames - 1, 0, -1):
        cx_hi, cx_lo, cy_hi, cy_lo, w, iters, az, el = zoom_in_entries[k]
        frames.append({
            "index": idx,
            "segment": "pullback",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": round(3.5 / w, 6),
            "iterations": iters,
            "color_phase": 0.0,
            "light_az": az,
            "light_el": el,
        })
        idx += 1

    total_doublings = math.log2(float(START_WIDTH / TARGET_WIDTH))

    data = {
        "version": 1,
        "description": (
            "Burning Ship Ghost Galleon Greyscale 3D Relighting Showcase: "
            "full Burning Ship approach -> 12s 360-deg lighthouse orbit + "
            "9..68 deg grazing-to-moonlight elevation breath -> QOI pullback"
        ),
        "loop_mode": "approach_spotlight_hold_pullback",
        "frame_count": len(frames),
        "zoom_frames_one_way": zoom_frames,
        "hold_frames": hold_emitted,
        "default_fps": fps,
        "duration_sec_at_default_fps": round(len(frames) / fps, 3),
        "total_zoom_doublings": round(total_doublings, 4),
        "render_defaults": {
            "formula": "burning_ship",
            "power": 2,
            "julia": False,
            "palette": 2,
            "palette_name": "Greyscale",
            "log_color": True,
            "color_density": density,
            "color_phase": 0.0,
            "shading_3d": True,
            "antialias": True,
            "min_iterations": min_iterations,
            "max_iterations": max_iterations,
        },
        "frames": frames,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return data


def main():
    p = argparse.ArgumentParser(
        description="Generate Burning Ship Ghost Galleon Greyscale 3D relighting showcase JSON index."
    )
    p.add_argument("--out", default="animation/burning_ship_relight_frames.json", help="Output JSON path")
    p.add_argument("--zoom-frames", type=int, default=480, help="Frames per approach/pullback (default: 480 = 8s @ 60fps)")
    p.add_argument("--hold-frames", type=int, default=720, help="Spotlight hold period in frames (default: 720 = 12s @ 60fps)")
    p.add_argument("--ramp-frac", type=float, default=0.20, help="Smooth accel/decel ramp fraction (default: 0.20)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--min-iterations", type=int, default=512, help="Iterations at overview start (default: 512)")
    p.add_argument("--max-iterations", type=int, default=2048, help="Iterations at Ghost Galleon hold (default: 2048)")
    p.add_argument("--density", type=float, default=1.35, help="Recommended Greyscale color density (default: 1.35)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        zoom_frames=args.zoom_frames,
        hold_frames=args.hold_frames,
        ramp_frac=args.ramp_frac,
        fps=args.fps,
        min_iterations=args.min_iterations,
        max_iterations=args.max_iterations,
        density=args.density,
    )
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Approach : frames 0001..{args.zoom_frames + 1:04d} ({args.zoom_frames / args.fps:.2f}s, {data['total_zoom_doublings']:.2f} doublings)")
    print(f"  Spotlight: frames {args.zoom_frames + 2:04d}..{args.zoom_frames + 1 + data['hold_frames']:04d} "
          f"({data['hold_frames'] / args.fps:.2f}s, 360-deg azimuth + 9..68 deg elevation breath, GPU SampleField)")
    print(f"  Pullback : frames {args.zoom_frames + 2 + data['hold_frames']:04d}..{data['frame_count']:04d} "
          f"({(args.zoom_frames - 1) / args.fps:.2f}s, exact QOI mirror)")
    print(f"  Render   : --formula burning_ship --palette 2 --density {args.density} --3d --aa")


if __name__ == "__main__":
    main()
