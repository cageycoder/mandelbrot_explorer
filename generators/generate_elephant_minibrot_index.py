# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_elephant_minibrot_index.py -- Generate a seamless, loopable Mandelbrot
deep-dive + color-phase cycling coordinate index (JSON) starting deep inside
Elephant Valley (800x zoom, Hokusai curled ink wave) and plunging to a nested
period-216 minibrot at 9.72 billion x zoom in Sumi Ink.

Motion & color-phase profile:
  1. Zoom In   : C2-smooth ramp-in -> constant-log-speed cruise -> smooth ramp-out
                 from 800x (width 0.004375) down to 9.72B x (width 3.6e-10,
                 23.53 doublings) while advancing color_phase smoothly forward
                 by `zoom_phase_cycles` (default 2.0 cycles).
  2. Phase Hold: Anchored at the exact 9.72B x viewpoint, performs a C-infinity
                 cosine forward-and-reverse sweep (0 -> +hold_cycles -> 0) so
                 the phase turnaround lives cleanly inside the hold — 100%
                 accelerated by GPU SampleField recoloring.
  3. Zoom Out  : Exact reverse of Zoom In (both view and color_phase, ebbing
                 smoothly back to 800x / phase 0) — 100% replayed losslessly
                 from QOI cache in mandel_anim.exe with zero duplicate frames
                 at any transition or at the continuous loop seam.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# Exact 60-digit nested period-216 Elephant Valley minibrot (z_216(c) = 0)
TARGET_CX = Decimal("0.276833481394963873892375322715052345579305913282608903821981")
TARGET_CY = Decimal("0.00724177179962934573942910122641547726750764592266199263976956")
TARGET_WIDTH = Decimal("3.6e-10")  # ~9.72 billion x zoom (stays crisp in 64-bit double)

# Deep start inside Elephant Valley (800x zoom: curled Hokusai ink wave + central minibrot)
START_CX = TARGET_CX
START_CY = TARGET_CY
START_ZOOM = Decimal("800")
START_WIDTH = Decimal("3.5") / START_ZOOM  # 0.004375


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
        s = (w - TARGET_WIDTH) / (START_WIDTH - TARGET_WIDTH)
        cx = TARGET_CX + (START_CX - TARGET_CX) * s
        cy = TARGET_CY + (START_CY - TARGET_CY) * s
    cx_hi, cx_lo = to_dd(cx)
    cy_hi, cy_lo = to_dd(cy)
    return cx_hi, cx_lo, cy_hi, cy_lo, float(w)


def iter_for_u(u: float, min_iter: int, max_iter: int) -> int:
    """Smoothly ramp iteration budget with zoom progress u in [0, 1] (rounded to multiple of 64)."""
    val = min_iter + (max_iter - min_iter) * (u ** 1.35)
    return max(min_iter, min(max_iter, int(round(val / 64.0)) * 64))


def generate_index(
    out_path: str,
    zoom_frames: int = 900,
    ramp_frac: float = 0.15,
    zoom_phase_cycles: float = 2.0,
    hold_frames: int = 360,
    hold_phase_cycles: float = 1.0,
    fps: int = 60,
    min_iterations: int = 8192,
    max_iterations: int = 24576,
    density: float = 1.15,
) -> dict:
    zoom_in_entries = []
    for k in range(zoom_frames + 1):
        u = smooth_cruise_u(k / zoom_frames, ramp_frac)
        cx_hi, cx_lo, cy_hi, cy_lo, w = make_view(u)
        iters = iter_for_u(u, min_iterations, max_iterations)
        ph = (u * zoom_phase_cycles) % 1.0
        if k == zoom_frames and abs(zoom_phase_cycles - round(zoom_phase_cycles)) < 1e-9:
            ph = 0.0
        zoom_in_entries.append((cx_hi, cx_lo, cy_hi, cy_lo, w, iters, round(ph, 6)))

    deep_cx_hi, deep_cx_lo, deep_cy_hi, deep_cy_lo, deep_w, deep_iters, deep_base_ph = zoom_in_entries[-1]

    frames = []
    idx = 1

    # 1. Zoom In: k = 0 .. zoom_frames (inclusive -> ends at exact target view & deep_base_ph)
    for cx_hi, cx_lo, cy_hi, cy_lo, w, iters, ph in zoom_in_entries:
        frames.append({
            "index": idx,
            "segment": "zoom_in",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iters,
            "color_phase": ph,
        })
        idx += 1

    # 2. Deep Hold: C-infinity cosine forward-and-reverse sweep (0 -> +hold_cycles -> 0)
    #    j = 1 .. hold_frames - 1 avoids duplicating the anchor frame at either end.
    hold_emitted = max(0, hold_frames - 1)
    for j in range(1, hold_frames):
        s = 0.5 * (1.0 - math.cos((2.0 * math.pi * j) / hold_frames))
        ph = (deep_base_ph + s * hold_phase_cycles) % 1.0
        frames.append({
            "index": idx,
            "segment": "phase_hold_pingpong",
            "cx_hi": deep_cx_hi,
            "cx_lo": deep_cx_lo,
            "cy_hi": deep_cy_hi,
            "cy_lo": deep_cy_lo,
            "width": deep_w,
            "zoom": 3.5 / deep_w,
            "iterations": deep_iters,
            "color_phase": round(ph, 6),
        })
        idx += 1

    # 3. Zoom Out: exact reverse k = zoom_frames - 1 .. 1 (100% lossless QOI replay!)
    for k in range(zoom_frames - 1, 0, -1):
        cx_hi, cx_lo, cy_hi, cy_lo, w, iters, ph = zoom_in_entries[k]
        frames.append({
            "index": idx,
            "segment": "zoom_out",
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": 3.5 / w,
            "iterations": iters,
            "color_phase": ph,
        })
        idx += 1

    total_doublings = math.log2(float(START_WIDTH / TARGET_WIDTH))
    cruise_doublings_per_sec = total_doublings / ((zoom_frames / fps) * (1.0 - ramp_frac))

    data = {
        "version": 1,
        "description": (
            "Elephant Valley Sumi Ink deep dive: "
            f"800x curled ink wave -> 9.72B x nested period-216 minibrot "
            f"(+{zoom_phase_cycles:g} phase cycles in) -> forward+reverse hold "
            f"(+/-{hold_phase_cycles:g} cycle) -> exact reverse out to 800x"
        ),
        "loop_mode": "zoom_phase_pingpong_with_hold_reversal",
        "frame_count": len(frames),
        "zoom_frames_one_way": zoom_frames,
        "hold_frames": hold_emitted,
        "ramp_fraction": ramp_frac,
        "zoom_phase_cycles": zoom_phase_cycles,
        "hold_phase_cycles": hold_phase_cycles,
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
            "hold_end_frame_index": zoom_frames + 1 + hold_emitted,
            "cx_hi": deep_cx_hi,
            "cx_lo": deep_cx_lo,
            "cy_hi": deep_cy_hi,
            "cy_lo": deep_cy_lo,
            "width": deep_w,
            "zoom": 3.5 / deep_w,
        },
        "render_defaults": {
            "palette": 8,
            "palette_name": "Sumi Ink",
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
    p = argparse.ArgumentParser(description="Generate Elephant Valley Sumi Ink 800x->9.72B x deep-dive JSON index.")
    p.add_argument("--out", default="animation/elephant_minibrot_frames.json", help="Output JSON path")
    p.add_argument("--zoom-frames", type=int, default=900, help="Frames per one-way zoom (default: 900 = 15s @ 60fps)")
    p.add_argument("--ramp-frac", type=float, default=0.15, help="Smooth accel/decel ramp fraction (default: 0.15)")
    p.add_argument("--zoom-phase-cycles", type=float, default=2.0, help="Forward color-phase cycles during zoom-in (default: 2.0)")
    p.add_argument("--hold-frames", type=int, default=360, help="Forward+reverse hold period in frames (default: 360 = 6s @ 60fps)")
    p.add_argument("--hold-phase-cycles", type=float, default=1.0, help="Forward+reverse phase amplitude during hold (default: 1.0)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--min-iterations", type=int, default=8192, help="Iterations at 800x start (default: 8192)")
    p.add_argument("--max-iterations", type=int, default=24576, help="Iterations at 9.72B x target (default: 24576)")
    p.add_argument("--density", type=float, default=1.15, help="Recommended Sumi Ink color density (default: 1.15)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        zoom_frames=args.zoom_frames,
        ramp_frac=args.ramp_frac,
        zoom_phase_cycles=args.zoom_phase_cycles,
        hold_frames=args.hold_frames,
        hold_phase_cycles=args.hold_phase_cycles,
        fps=args.fps,
        min_iterations=args.min_iterations,
        max_iterations=args.max_iterations,
        density=args.density,
    )
    sv = data["start_view"]
    dv = data["deepest_view"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Zoom-in : frames 0001..{dv['frame_index']:04d} ({args.zoom_frames / args.fps:.2f}s) | "
          f"cruise = {data['cruise_zoom_doublings_per_sec']:.2f} doublings/s, +{args.zoom_phase_cycles:g} phase cycles")
    print(f"  Hold    : frames {dv['frame_index'] + 1:04d}..{dv['hold_end_frame_index']:04d} "
          f"({data['hold_frames'] / args.fps:.2f}s, cosine 0 -> +{args.hold_phase_cycles:g} -> 0)")
    print(f"  Zoom-out: frames {dv['hold_end_frame_index'] + 1:04d}..{data['frame_count']:04d} "
          f"({(args.zoom_frames - 1) / args.fps:.2f}s, exact QOI mirror)")
    print(f"  Start   : cx={sv['cx']:.9f}, cy={sv['cy']:.9f}, width={sv['width']:.8f} ({sv['zoom']:.1f}x, {args.min_iterations} iters)")
    print(f"  Target  : cx={dv['cx_hi']:.15f}, cy={dv['cy_hi']:.15f}, width={dv['width']:.3e} ({dv['zoom']/1e9:.2f}B x, {args.max_iterations} iters)")


if __name__ == "__main__":
    main()
