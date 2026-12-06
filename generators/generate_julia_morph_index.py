# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_julia_morph_index.py -- Generate a seamless, non-reversing 360-degree
Julia set c-orbit morph coordinate index (JSON) in Electric (`--palette 5`).

Orbits the Julia constant c(theta) smoothly along a sculpted curve hugging the
exterior of the Mandelbrot main cardioid:
    c0(theta) = 0.5 * exp(i * theta) - 0.25 * exp(2i * theta)
    c(theta)  = -0.25 + scale * (c0(theta) + 0.25)

With scale = 1.08, a single continuous 360-degree revolution flows through:
  - 0 deg   : Electric Cauliflower (concentric cusp spirals)
  - 45 deg  : Twin Neon Vortices (S-curve Elephant filigree)
  - 90 deg  : Period-4 Star Blossom
  - 120 deg : Douady's Rabbit (3-lobed connected interior)
  - 150 deg : Electric Snowflake Galaxies (Seahorse rosettes)
  - 180 deg : San Marco Basilica (period-2 cathedral arches)
  - 225 deg : Starburst Filigree (southern rosettes)
  - 300 deg : Dragon Lightning Ribbon -> seamlessly back to 0 deg

Motion & color-phase profile:
  - Blended arc-length parameterization in c-space keeps the morph speed smooth
    around the entire loop without stalling at the theta = 0 cardioid cusp or
    rushing across the western arch.
  - Constant centered view (0 + 0i, width 4.3) frames every orientation cleanly
    inside 16:9 with zero cropping.
  - Advances color_phase by an exact integer number of cycles (default +3.0)
    so frame N wraps straight into frame 1 in both geometry and color with zero
    ping-pong reverse needed (--no-mirror-loop recommended in mandel_anim.exe).
"""

import argparse
import bisect
import json
import math


def cardioid_orbit(theta: float, scale: float) -> tuple[float, float]:
    """Return (c_re, c_im) at cardioid angle theta (radians) scaled outward from -0.25."""
    c0_re = 0.5 * math.cos(theta) - 0.25 * math.cos(2.0 * theta)
    c0_im = 0.5 * math.sin(theta) - 0.25 * math.sin(2.0 * theta)
    return (-0.25 + scale * (c0_re + 0.25), scale * c0_im)


def build_blended_arclen_table(scale: float, samples: int = 8192, cusp_floor: float = 0.35):
    """
    Build a cumulative blended-arc-length lookup table over theta in [0, 2*pi].
    The cusp floor prevents stalling where |dc/dtheta| -> 0 at theta = 0 while
    keeping morph velocity balanced across all other angles.
    """
    thetas = [2.0 * math.pi * i / samples for i in range(samples + 1)]
    pts = [cardioid_orbit(th, scale) for th in thetas]
    seg_lens = [
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(samples)
    ]
    mean_len = sum(seg_lens) / len(seg_lens)
    floor_len = cusp_floor * mean_len

    cum = [0.0] * (samples + 1)
    for i, dl in enumerate(seg_lens):
        cum[i + 1] = cum[i] + math.hypot(dl, floor_len)
    total = cum[-1]
    cum_norm = [v / total for v in cum]
    return thetas, cum_norm


def theta_for_u(u: float, thetas: list[float], cum_norm: list[float]) -> float:
    """Invert cumulative normalized table for u in [0, 1)."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 2.0 * math.pi
    idx = bisect.bisect_right(cum_norm, u) - 1
    idx = max(0, min(len(thetas) - 2, idx))
    c0 = cum_norm[idx]
    c1 = cum_norm[idx + 1]
    frac = (u - c0) / (c1 - c0) if c1 > c0 else 0.0
    return thetas[idx] + frac * (thetas[idx + 1] - thetas[idx])


def generate_index(
    out_path: str,
    total_frames: int = 1800,
    fps: int = 60,
    scale: float = 1.08,
    width: float = 4.3,
    iterations: int = 1024,
    phase_cycles: float = 3.0,
    density: float = 1.15,
    cusp_floor: float = 0.35,
) -> dict:
    thetas, cum_norm = build_blended_arclen_table(scale=scale, cusp_floor=cusp_floor)

    frames = []
    for k in range(total_frames):
        u = k / total_frames
        th = theta_for_u(u, thetas, cum_norm)
        jre, jim = cardioid_orbit(th, scale)
        ph = (u * phase_cycles) % 1.0
        frames.append({
            "index": k + 1,
            "segment": "julia_orbit_360",
            "theta_deg": round(math.degrees(th), 4),
            "cx_hi": 0.0,
            "cx_lo": 0.0,
            "cy_hi": 0.0,
            "cy_lo": 0.0,
            "width": width,
            "zoom": round(3.5 / width, 6),
            "iterations": iterations,
            "color_phase": round(ph, 6),
            "julia_re": round(jre, 15),
            "julia_im": round(jim, 15),
        })

    data = {
        "version": 1,
        "description": (
            f"360-degree Cardioid-Boundary Julia Morph (scale={scale:g}, "
            f"Electric palette 5, +{phase_cycles:g} closed-loop phase cycles, "
            f"{total_frames} frames @ {fps} fps, seamless non-reversing loop)"
        ),
        "loop_mode": "closed_orbit_360",
        "frame_count": len(frames),
        "default_fps": fps,
        "duration_sec_at_default_fps": round(len(frames) / fps, 3),
        "orbit_params": {
            "curve": "c(theta) = -0.25 + scale * (0.5*exp(i*theta) - 0.25*exp(2i*theta) + 0.25)",
            "scale": scale,
            "cusp_speed_floor": cusp_floor,
            "phase_cycles": phase_cycles,
        },
        "render_defaults": {
            "formula": "mandelbrot",
            "power": 2,
            "julia": True,
            "palette": 5,
            "palette_name": "Electric",
            "log_color": True,
            "color_density": density,
            "color_phase": 0.0,
            "shading_3d": True,
            "antialias": True,
            "iterations": iterations,
            "width": width,
        },
        "frames": frames,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return data


def main():
    p = argparse.ArgumentParser(
        description="Generate a seamless 360-degree Electric Julia c-orbit morph JSON index."
    )
    p.add_argument("--out", default="animation/julia_morph_frames.json", help="Output JSON path")
    p.add_argument("--frames", type=int, default=1800, help="Total frames per 360-deg loop (default: 1800 = 30s @ 60fps)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--scale", type=float, default=1.08, help="Outward cardioid scale from -0.25 (default: 1.08)")
    p.add_argument("--width", type=float, default=4.3, help="View width in complex plane (default: 4.3)")
    p.add_argument("--iterations", type=int, default=1024, help="Fixed iteration budget (default: 1024)")
    p.add_argument("--phase-cycles", type=float, default=3.0, help="Closed-loop integer color-phase cycles (default: 3.0)")
    p.add_argument("--density", type=float, default=1.15, help="Recommended Electric color density (default: 1.15)")
    p.add_argument("--cusp-floor", type=float, default=0.35, help="Cusp speed floor ratio (default: 0.35)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        total_frames=args.frames,
        fps=args.fps,
        scale=args.scale,
        width=args.width,
        iterations=args.iterations,
        phase_cycles=args.phase_cycles,
        density=args.density,
        cusp_floor=args.cusp_floor,
    )
    f0 = data["frames"][0]
    fmid = data["frames"][len(data["frames"]) // 2]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Orbit   : cardioid scale={args.scale:g}, width={args.width:g}, iters={args.iterations}, +{args.phase_cycles:g} Electric cycles")
    print(f"  Frame 1 : theta={f0['theta_deg']} deg, c={f0['julia_re']:+.6f} {f0['julia_im']:+.6f}i (Cauliflower)")
    print(f"  Midpoint: theta={fmid['theta_deg']} deg, c={fmid['julia_re']:+.6f} {fmid['julia_im']:+.6f}i (San Marco)")


if __name__ == "__main__":
    main()
