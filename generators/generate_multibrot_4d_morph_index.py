# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kevin Guinn (cageycoder)
"""
generate_multibrot_4d_morph_index.py -- Generate a seamless, loopable 4D
hyperplane slice morph between the 5-fold Pentagonal Multibrot (z^6 + c)
parameter plane and its 6-fold Stained-Glass Rainbow Mandala Julia set in
HSL Rainbow (`--formula mandelbrot --power 6 --palette 0`).

Mathematical concept:
  Both the Multibrot set (z_0 = 0, c = p) and a Julia set (z_0 = p, c = c_*)
  are perpendicular 2D slices through the same 4-dimensional fractal in
  (z_0, c) in C^2. Using `julia_blend` s in [0, 1] anchored at the critical
  pivot (z_0 = 0, c = c_*) at pixel p_pivot = (1 - s) * c_*:
      delta = p - (1 - s) * c_*
      z_0   = s * delta
      c     = c_* + (1 - s) * delta
  rotating s smoothly from 0 -> 1 physically tilts the 2D viewing slice through
  4D space, cracking open the 5-fold pentagonal Multibrot valley and blooming
  it into a radiant 6-fold rainbow Julia mandala with exact analytical 3D
  normals on every intermediate frame.

4-Act Choreography (36.98s @ 60 fps, 2,219 frames):
  1. Valley Dive (6.0s)   : Full 5-fold Pentagonal Multibrot (width 4.2) ->
                            nested period-8 pentagonal minibrot crown
                            (+0.737140 + 0.371200i, width 1.8e-3, +1 phase).
  2. 4D Bloom (8.0s)      : Pulls out to width 4.0 while sweeping julia_blend
                            0 -> 1 along a perceptual power curve (spending
                            generous time in the dramatic s = 0.75..1.00 bloom),
                            gliding c_* onto +0.750540 + 0.363390i and tilting
                            the camera +30 deg (+1.5 phase cycles).
  3. Mandala Kaleidoscope : Fully in the z^6 Julia plane (s = 1.0, 9.0s),
                            morphs c along a smooth closed loop near the cusp
                            with a gentle +60 deg cosine swing, +2 rainbow
                            cycles, a full 360-deg 3D spotlight orbit, and
                            48 -> 16 -> 48 deg elevation breathing.
  4. 4D Fold-Back & Exit  : Exact reverse of Acts 2 & 1 -- 100% replayed
                            losslessly from QOI cache in mandel_anim.exe.
"""

import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 50

# Full 5-fold Pentagonal Multibrot overview -> nested p=8 pentagonal minibrot crown
START_CX = Decimal("0.0")
START_CY = Decimal("0.0")
START_WIDTH = Decimal("4.2")

VALLEY_CX = Decimal("0.737140278726")
VALLEY_CY = Decimal("0.371200454051")
VALLEY_WIDTH = Decimal("0.0018")

# 6-fold Stained-Glass Rainbow Mandala Julia constant (right off the same z^6 valley)
JULIA_RE = 0.7505401531
JULIA_IM = 0.3633901018
JULIA_WIDTH = 4.0

BASE_LIGHT_AZ = 225.0
BASE_LIGHT_EL = 48.0


def to_dd(val: Decimal) -> tuple[float, float]:
    hi = float(val)
    lo = float(val - Decimal.from_float(hi))
    return hi, lo


def smooth_step(t: float) -> float:
    """C2 quintic smootherstep on [0, 1]."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def smooth_cruise_u(t: float, ramp_frac: float = 0.18) -> float:
    """C2-smooth accel -> constant-log-zoom cruise -> decel in [0, 1]."""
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


def generate_index(
    out_path: str,
    dive_frames: int = 360,
    bloom_frames: int = 480,
    mandala_frames: int = 540,
    fps: int = 60,
    min_iterations: int = 1024,
    max_iterations: int = 2048,
    density: float = 1.20,
) -> dict:
    # Build forward half (Acts 1 + 2): frames 0 .. dive_frames + bloom_frames
    forward_entries = []

    # Act 1: Pentagonal Multibrot -> nested p=8 pentagonal minibrot valley (s = 0.0)
    ln_dive = (VALLEY_WIDTH / START_WIDTH).ln()
    for k in range(dive_frames + 1):
        u = smooth_cruise_u(k / dive_frames, 0.18)
        w_dec = START_WIDTH * (Decimal(str(u)) * ln_dive).exp()
        s_hom = (w_dec - VALLEY_WIDTH) / (START_WIDTH - VALLEY_WIDTH)
        cx_dec = VALLEY_CX + (START_CX - VALLEY_CX) * s_hom
        cy_dec = VALLEY_CY + (START_CY - VALLEY_CY) * s_hom
        cx_hi, cx_lo = to_dd(cx_dec)
        cy_hi, cy_lo = to_dd(cy_dec)
        iters = int(round((min_iterations + (max_iterations - min_iterations) * (u ** 1.2)) / 64.0)) * 64
        ph = (u * 1.0) % 1.0
        if k == dive_frames:
            ph = 0.0
        forward_entries.append((
            "valley_dive",
            cx_hi, cx_lo, cy_hi, cy_lo,
            float(w_dec), 0.0, iters, round(ph, 6),
            float(VALLEY_CX), float(VALLEY_CY), 0.0,
            BASE_LIGHT_AZ, BASE_LIGHT_EL,
        ))

    # Act 2: 4D Hyperplane Bloom (s: 0 -> 1, width: VALLEY_WIDTH -> JULIA_WIDTH)
    # Use perceptual power curve s = 1 - (1 - u)^2.6 so the dramatic s = 0.75..1.00
    # 4D fracture-and-bloom unfolds with unhurried visual clarity.
    ln_bloom = math.log(JULIA_WIDTH / float(VALLEY_WIDTH))
    v_re, v_im = float(VALLEY_CX), float(VALLEY_CY)
    for k in range(1, bloom_frames + 1):
        t = k / bloom_frames
        u = smooth_step(t)
        jb = 1.0 - ((1.0 - u) ** 2.6)
        if k == bloom_frames:
            jb = 1.0
        # Expand width smoothly; reach near full width by the time jb enters 0.75..1.00
        u_w = 1.0 - ((1.0 - u) ** 1.9)
        w = float(VALLEY_WIDTH) * math.exp(u_w * ln_bloom)
        # Keep the 4D pivot locked on the p=8 pentagonal minibrot while zoomed in,
        # then glide smoothly to (JULIA_RE, JULIA_IM) once width has expanded past ~0.1.
        u_c = smooth_step((u - 0.25) / 0.75)
        jre = v_re + (JULIA_RE - v_re) * u_c
        jim = v_im + (JULIA_IM - v_im) * u_c
        # Keep the 4D critical pivot (z0 = 0, c = c_*) locked dead-center!
        om = 1.0 - jb
        cx = om * jre
        cy = om * jim
        ang = 30.0 * u
        ph = (1.5 * u) % 1.0
        iters = int(round((max_iterations + (min_iterations - max_iterations) * u) / 64.0)) * 64
        forward_entries.append((
            "4d_bloom",
            cx, 0.0, cy, 0.0,
            w, round(ang, 4), iters, round(ph, 6),
            round(jre, 12), round(jim, 12), round(jb, 6),
            BASE_LIGHT_AZ, BASE_LIGHT_EL,
        ))

    frames = []
    idx = 1

    # Emit Acts 1 & 2
    for seg, cx_hi, cx_lo, cy_hi, cy_lo, w, ang, iters, ph, jre, jim, jb, laz, lel in forward_entries:
        frames.append({
            "index": idx,
            "segment": seg,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": round(3.5 / w, 6),
            "angle_deg": ang,
            "iterations": iters,
            "color_phase": ph,
            "julia_re": jre,
            "julia_im": jim,
            "julia_blend": jb,
            "light_az": laz,
            "light_el": lel,
        })
        idx += 1

    # Act 3: 6-Fold Rainbow Mandala Kaleidoscope (j = 1 .. mandala_frames - 1)
    # Closed smooth loop returning cleanly to the exact Act-2 endpoint so Act 4
    # replays Acts 2 & 1 in exact reverse via lossless QOI cache!
    base_ph = forward_entries[-1][8]
    mandala_emitted = max(0, mandala_frames - 1)
    for j in range(1, mandala_frames):
        t = j / mandala_frames
        two_pi_t = 2.0 * math.pi * t
        # Smooth closed figure-8 / cusp loop around (JULIA_RE, JULIA_IM)
        # Starts and ends at (JULIA_RE, JULIA_IM) with zero positional jump.
        jre = JULIA_RE + 0.032 * (1.0 - math.cos(two_pi_t)) * 0.5 - 0.018 * math.sin(two_pi_t)
        jim = JULIA_IM + 0.055 * math.sin(two_pi_t)
        # Gentle 60-deg cosine swing (exact 6-fold symmetry span)
        ang = 30.0 + 30.0 * (1.0 - math.cos(two_pi_t))
        # Full 360-deg smooth clockwise 3D spotlight orbit + elevation dip to 16 deg
        u_az = t - math.sin(two_pi_t) / (2.0 * math.pi)
        laz = (BASE_LIGHT_AZ + 360.0 * u_az) % 360.0
        lel = 32.0 + 16.0 * math.cos(two_pi_t)  # 48 -> 16 -> 48 deg
        # +2 full rainbow phase cycles
        ph = (base_ph + 2.0 * t) % 1.0
        frames.append({
            "index": idx,
            "segment": "mandala_kaleidoscope",
            "cx_hi": 0.0,
            "cx_lo": 0.0,
            "cy_hi": 0.0,
            "cy_lo": 0.0,
            "width": JULIA_WIDTH,
            "zoom": round(3.5 / JULIA_WIDTH, 6),
            "angle_deg": round(ang, 4),
            "iterations": min_iterations,
            "color_phase": round(ph, 6),
            "julia_re": round(jre, 12),
            "julia_im": round(jim, 12),
            "julia_blend": 1.0,
            "light_az": round(laz, 4),
            "light_el": round(lel, 4),
        })
        idx += 1

    # Act 4: Exact mirror of Acts 2 & 1 (k = len - 2 .. 1 -> 100% lossless QOI replay!)
    for k in range(len(forward_entries) - 2, 0, -1):
        seg, cx_hi, cx_lo, cy_hi, cy_lo, w, ang, iters, ph, jre, jim, jb, laz, lel = forward_entries[k]
        rev_seg = "4d_foldback" if seg == "4d_bloom" else "valley_pullback"
        frames.append({
            "index": idx,
            "segment": rev_seg,
            "cx_hi": cx_hi,
            "cx_lo": cx_lo,
            "cy_hi": cy_hi,
            "cy_lo": cy_lo,
            "width": w,
            "zoom": round(3.5 / w, 6),
            "angle_deg": ang,
            "iterations": iters,
            "color_phase": ph,
            "julia_re": jre,
            "julia_im": jim,
            "julia_blend": jb,
            "light_az": laz,
            "light_el": lel,
        })
        idx += 1

    data = {
        "version": 1,
        "description": (
            "Multibrot z^6 4D Hyperplane Slice Morph in HSL Rainbow: "
            "5-fold Pentagonal Multibrot -> nested p=8 minibrot valley -> "
            "4D (z0, c) hyperplane bloom into 6-fold Rainbow Mandala Julia -> "
            "mandala kaleidoscope + 360-deg 3D spotlight -> QOI 4D fold-back & pullback"
        ),
        "loop_mode": "4d_hyperplane_morph_loop",
        "frame_count": len(frames),
        "default_fps": fps,
        "duration_sec_at_default_fps": round(len(frames) / fps, 3),
        "acts": {
            "dive_frames": dive_frames,
            "bloom_frames": bloom_frames,
            "mandala_frames": mandala_emitted,
            "mirror_frames": len(forward_entries) - 2,
        },
        "render_defaults": {
            "formula": "mandelbrot",
            "power": 6,
            "palette": 0,
            "palette_name": "HSL Rainbow",
            "log_color": True,
            "color_density": density,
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
        description="Generate z^6 5-Fold Pentagonal Multibrot <-> 6-Fold Rainbow Mandala 4D morph JSON index."
    )
    p.add_argument("--out", default="animation/multibrot_4d_morph_frames.json", help="Output JSON path")
    p.add_argument("--dive-frames", type=int, default=360, help="Act 1 dive frames (default: 360 = 6s)")
    p.add_argument("--bloom-frames", type=int, default=480, help="Act 2 4D bloom frames (default: 480 = 8s)")
    p.add_argument("--mandala-frames", type=int, default=540, help="Act 3 Julia mandala frames (default: 540 = 9s)")
    p.add_argument("--fps", type=int, default=60, help="Target FPS metadata (default: 60)")
    p.add_argument("--min-iterations", type=int, default=1024, help="Overview/Julia iterations (default: 1024)")
    p.add_argument("--max-iterations", type=int, default=2048, help="Deep valley iterations (default: 2048)")
    p.add_argument("--density", type=float, default=1.20, help="Recommended HSL Rainbow density (default: 1.20)")
    args = p.parse_args()

    data = generate_index(
        out_path=args.out,
        dive_frames=args.dive_frames,
        bloom_frames=args.bloom_frames,
        mandala_frames=args.mandala_frames,
        fps=args.fps,
        min_iterations=args.min_iterations,
        max_iterations=args.max_iterations,
        density=args.density,
    )
    a = data["acts"]
    print(f"Wrote {args.out}: {data['frame_count']} frames ({data['duration_sec_at_default_fps']}s @ {data['default_fps']} fps)")
    print(f"  Act 1 Dive   : {a['dive_frames'] / args.fps:.2f}s (5-fold z^6 overview -> p=8 minibrot valley)")
    print(f"  Act 2 4D Bloom: {a['bloom_frames'] / args.fps:.2f}s (julia_blend 0 -> 1, 5-fold -> 6-fold Rainbow Mandala)")
    print(f"  Act 3 Mandala: {a['mandala_frames'] / args.fps:.2f}s (6-fold cusp morph + 360-deg 3D spotlight + 2 rainbow cycles)")
    print(f"  Act 4 Mirror : {a['mirror_frames'] / args.fps:.2f}s (exact QOI 4D fold-back + pullback)")
    print(f"  Render       : --formula mandelbrot --power 6 --palette 0 --density {args.density} --3d --aa")


if __name__ == "__main__":
    main()
