# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_dd_palette_tour_index.py -- Generate a seamless, loopable 128-bit
double-double All-10-Palette Grand Gallery Tour coordinate index (JSON)
anchored on the 8.75e22x Seahorse Filigree Rose (40,960 iterations).

Mathematical & rendering concept:
  At width = 4.0e-23 (8.75 x 10^22 x zoom, 40,960 iterations), each pixel
  requires deep 128-bit double-double arithmetic that would take hours to
  animate as a zoom. Instead, mandel_anim.exe computes the GPU SampleField
  ({ smooth, dist_px, nx, ny }) ONCE on frame 1 and re-shades all remaining
  2,399 frames in milliseconds — smoothly cross-fading through all 10 built-in
  palettes (including Sumi Ink's warm ivory interior and Distance Glow's
  exterior filaments) in gamma-2 linear light at constant color_density (2.05)
  while slowly orbiting the 3D spotlight (2 full 360-deg revolutions), breathing
  elevation (58 <-> 22 deg), and gently drifting color_phase (+2 closed-loop cycles).

Choreography (120.0s / 2:00 @ 60 fps, 7,200 frames):
  10 palette chapters x 12.0s (9.0s pure hold + 3.0s C2 quintic cross-fade,
  giving every palette >= 10s for native YouTube chapter markers):
    Copper & Patina -> Sumi Ink -> Inferno -> Abyssal -> Electric ->
    HSL Rainbow -> Cosine (IQ) -> Ultra Fractal -> Greyscale ->
    Distance Glow -> Copper & Patina (seamless closed loop)
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# 8.75e22x Seahorse Filigree Rose (twin central minibrot eyes + concentric spiral lace)
TARGET_CX = Decimal("-0.743643887037158704752191506114774")
TARGET_CY = Decimal("0.131825904205311970493132056385139")
TARGET_WIDTH = 4.0e-23

BASE_LIGHT_AZ = 225.0
BASE_PHASE = 0.12

# Curated 10-palette tour order: (palette_index, human_name)
# Note: keep color_density constant across the entire tour! At ~40,000 iters,
# log2(1 + smooth) * 0.42 is ~6.3, so even a small change in color_density
# during a cross-fade would shift u by multiple full cycles and cause rapid
# strobe flashes. Constant density = 2.05 keeps every transition velvety smooth.
TOUR_DENSITY = 2.05
PALETTE_TOUR = [
    (6, "Copper & Patina"),
    (8, "Sumi Ink"),
    (4, "Inferno"),
    (7, "Abyssal"),
    (5, "Electric"),
    (0, "HSL Rainbow"),
    (1, "Cosine (IQ)"),
    (3, "Ultra Fractal"),
    (2, "Greyscale"),
    (9, "Distance Glow"),
]


def to_dd(val: Decimal) -> tuple[float, float]:
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def smootherstep(t: float) -> float:
    """C2 quintic smootherstep on [0, 1]."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def generate_index(
    out_path: str,
    hold_frames: int = 540,
    fade_frames: int = 180,
    fps: int = 60,
    iterations: int = 40960,
    density: float = TOUR_DENSITY,
    phase_cycles: float = 2.0,
    light_orbits: float = 2.0,
) -> dict:
    cx_hi, cx_lo = to_dd(TARGET_CX)
    cy_hi, cy_lo = to_dd(TARGET_CY)

    seg_frames = hold_frames + fade_frames
    n_pal = len(PALETTE_TOUR)
    total_frames = n_pal * seg_frames

    frames = []
    for i in range(total_frames):
        t = i / total_frames
        two_pi = 2.0 * math.pi

        seg_idx = i // seg_frames
        in_seg = i % seg_frames

        pal_a, name_a = PALETTE_TOUR[seg_idx]
        pal_b, name_b = PALETTE_TOUR[(seg_idx + 1) % n_pal]

        if in_seg < hold_frames:
            blend = 0.0
            eff_pal_b = pal_a
            seg_label = f"hold_{name_a.lower().replace(' ', '_').replace('&', 'and')}"
        else:
            # Smoothly transition across fade_frames so next segment's frame 0 lands at 1.0
            u = (in_seg - hold_frames + 1) / (fade_frames + 1)
            blend = smootherstep(u)
            eff_pal_b = pal_b
            seg_label = f"fade_{pal_a}_to_{pal_b}"

        laz = (BASE_LIGHT_AZ + 360.0 * light_orbits * t) % 360.0
        lel = 40.0 + 18.0 * math.cos(two_pi * light_orbits * t)  # 58 -> 22 -> 58 deg
        ph = (BASE_PHASE + phase_cycles * t) % 1.0

        frames.append({
            "index": i + 1,
            "segment": seg_label,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": TARGET_WIDTH,
            "zoom": 3.5 / TARGET_WIDTH,
            "iterations": iterations,
            "palette": pal_a,
            "palette_b": eff_pal_b,
            "palette_blend": round(blend, 6),
            "color_density": round(density, 4),
            "color_phase": round(ph, 6),
            "light_az": round(laz, 4),
            "light_el": round(lel, 4),
        })

    data = {
        "version": 1,
        "description": (
            "128-bit Double-Double Seahorse Filigree Rose (8.75e22x zoom, 40,960 iters) "
            "All-10-Palette Grand Gallery Tour: single GPU SampleField capture cross-fading "
            "smoothly through all 10 palettes with orbiting 3D spotlight, breathing elevation, "
            "and gentle color-phase drift."
        ),
        "loop_mode": "static_samplefield_palette_tour",
        "frame_count": len(frames),
        "default_fps": fps,
        "duration_sec_at_default_fps": round(len(frames) / fps, 3),
        "palette_order": [name for _, name in PALETTE_TOUR],
        "render_defaults": {
            "formula": "mandelbrot",
            "power": 2,
            "log_color": True,
            "color_density": density,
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
        description="Generate 8.75e22x 128-bit DD Filigree Rose All-10-Palette Tour JSON index."
    )
    p.add_argument("--out", default="animation/dd_palette_tour_frames.json", help="Output JSON path")
    p.add_argument("--hold-frames", type=int, default=540, help="Pure palette hold frames per chapter (default: 540 = 9.0s)")
    p.add_argument("--fade-frames", type=int, default=180, help="Cross-fade frames between palettes (default: 180 = 3.0s)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--iterations", type=int, default=40960, help="128-bit DD iteration budget (default: 40960)")
    p.add_argument("--density", type=float, default=TOUR_DENSITY, help="Constant color density across all palettes (default: 2.05)")
    p.add_argument("--phase-cycles", type=float, default=2.0, help="Total closed-loop color-phase cycles (default: 2.0)")
    p.add_argument("--light-orbits", type=float, default=2.0, help="Total 360-deg 3D spotlight orbits (default: 2.0)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        hold_frames=args.hold_frames,
        fade_frames=args.fade_frames,
        fps=args.fps,
        iterations=args.iterations,
        density=args.density,
        phase_cycles=args.phase_cycles,
        light_orbits=args.light_orbits,
    )
    seg_sec = (args.hold_frames + args.fade_frames) / args.fps
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  View       : width={TARGET_WIDTH:.2e} ({3.5 / TARGET_WIDTH:.2e}x zoom), {args.iterations} iters (128-bit DD)")
    print(f"  Tour order : {' -> '.join(data['palette_order'])} -> {data['palette_order'][0]}")
    print(f"  Per chapter: {args.hold_frames / args.fps:.2f}s hold + {args.fade_frames / args.fps:.2f}s cross-fade ({seg_sec:.2f}s total)")
    print(f"  Render     : --3d --aa --no-mirror-loop (1 GPU SampleField capture + {data['frame_count'] - 1:,} instant recolors)")
    print("  YouTube Chapters:")
    for idx_ch, name in enumerate(data["palette_order"]):
        sec = int(round(idx_ch * seg_sec))
        print(f"    {sec // 60}:{sec % 60:02d} {name}")


if __name__ == "__main__":
    main()
