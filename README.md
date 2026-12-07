# Mandelbrot Explorer

An interactive Mandelbrot-set explorer: a native **Windows** desktop app with a live HUD,
all the heavy fractal math running on the **GPU (CUDA)**, and **automatic precision
switching** so the set's self-similarity stays resolvable as you zoom far past the reach
of ordinary 64-bit floating point. It has been built and verified on two Windows 11
reference systems — an **x86-64 / Ampere (`sm_86`)** host and an **arm64 / Blackwell
(`sm_121`)** host — and is designed to build cleanly on any Windows PC with a CUDA-capable
NVIDIA GPU.

See [DEPENDENCIES.md](DEPENDENCIES.md) for the full list of toolchain prerequisites (CUDA
Toolkit, MSVC, Windows SDK) and instructions for populating `third_party/` (Dear ImGui and
`stb_image_write.h`) if not bundled in your checkout.

## Contents

- [What it does](#what-it-does)
- [Build](#build)
  - [Adapting the build scripts to your machine](#adapting-the-build-scripts-to-your-machine)
- [Run](#run)
  - [Controls](#controls)
  - [Headless mode](#headless-mode)
  - [Reading embedded PNG metadata](#reading-embedded-png-metadata)
  - [Batch animation rendering (NVENC HEVC MP4 and PNG sequences)](#batch-animation-rendering-nvenc-hevc-mp4-and-png-sequences)
- [How it works](#how-it-works)
  - [Double-double: getting more than 64 bits](#double-double-getting-more-than-64-bits)
  - [Precision and math regression tests](#precision-and-math-regression-tests)
- [File layout](#file-layout)
- [Notes and known quirks](#notes-and-known-quirks)
- [About the Misiurewicz Droste Loop](#about-the-misiurewicz-droste-loop)
- [About the 4D Hyperplane Slice](#about-the-4d-hyperplane-slice)
- [Ideas for later](#ideas-for-later)
- [License](#license)

---

## What it does

- **Zoom to the pixel, anchored under your cursor, with full camera rotation.** Scroll to
  zoom (1.5× per notch), left-drag or arrow keys to pan, `]`/`[` for a 2× zoom at center,
  `,`/`.` (`<`/`>`) or the **Rotation** slider to rotate the viewport cleanly (keeping 3D
  lighting stationary in screen space and mouse navigation aligned 1:1), and `R` to reset.
  The point under the cursor stays fixed while you zoom, even at the corners of the window.
- **Adaptive iteration count.** The number of iterations grows with how deep you've zoomed,
  so fine detail has the iterations it needs to resolve. While you're actively moving the
  mouse it renders a **half-iteration preview** for responsiveness, then quietly re-renders
  at full quality once you stop.
- **Two precisions, switched automatically.** 64-bit `double` when the view is wide,
  128-bit **double-double** once the view gets narrow enough that `double` can no longer
  place points to a fraction of a pixel. The HUD tells you which one is active.
- **Multiple escape-time fractal families, orthogonal Julia mode (`J`), and 4D hyperplane slicing.**
  Switch live between **Mandelbrot / Multibrot ($z^d + c$)**, **Tricorn / Mandelbar ($\bar{z}^d + c$)**,
  and **Burning Ship ($(|\text{Re } z| + i|\text{Im } z|)^d + c$)** across integer powers
  $d \in [2, 8]$, plus **Julia sets** for every family (curated presets, custom `Re`/`Im`, or
  press **`J`** over any point in parameter mode to jump straight into its Julia set). Drag the
  **`4D slice`** slider (`0.00–1.00`) to tilt the 2D viewing plane continuously through 4D
  $(z_0, c) \in \mathbb{C}^2$ space, morphing any parameter-plane fractal smoothly into its
  Julia set (see [About the 4D Hyperplane Slice](#about-the-4d-hyperplane-slice)).
  All families and 4D slices support both 64-bit `double` and 128-bit double-double precision,
  generalized $\log_d$ smooth coloring, and exact analytical derivatives / 2×2 real Jacobians for
  3D shading and Distance Glow.
- **Top-10 palettes + smooth cross-fade switching (`1`–`9`, `0`).** HSL Rainbow, Cosine (IQ),
  Greyscale, Ultra Fractal, Inferno (blackbody flame), Electric, Copper & Patina, Abyssal,
  Sumi Ink (with warm ivory interior), and Distance Glow (exterior distance estimation for
  sub-pixel filaments). Switching palettes on any settled view cross-fades smoothly in gamma-2
  linear light over `0.40s` at 60 fps on the cached GPU `SampleField` with zero orbit
  recomputation.
- **Deep-zoom coloring, 3D relighting & quality.** Log-scaled color mapping (prevents rainbow
  confetti at deep zooms), live **Color density** and **Color phase** sliders, live **60 fps
  color-phase cycling (`C`)** and **interactive 3D relighting** (adjustable **Light azimuth**
  `0°–360°`, **Light elevation** `5°–85°` from grazing raking light to high overhead, plus live
  **Orbit light** and **Breathe elevation** — all running at 60 fps on the cached GPU
  orbit/normal field with zero orbit recomputation), optional **2×2 rotated-grid anti-aliasing**,
  high bailout (`|z| > 256`) for seam-free gradients, an optional bottom **palette legend (`L`)**
  tracked to the visible GPU iteration range, and an optimized double-double kernel.
- **Save PNG** of whatever is on screen, plus a **headless render mode** for single-frame
  batch work and a dedicated **CUDA animation renderer** (`mandel_anim.exe`) that reads
  reusable JSON coordinate indices and pipes frames straight to `ffmpeg` (`hevc_nvenc`) for
  4K60 HEVC MP4s or sequential PNGs.
- **Accelerated GPU rendering.** Tolerance-based Brent periodicity detection (early interior
  bailout), optimal addition-chain complex powers (`d = 2..8`), two-pass adaptive 2×2 RGSS
  anti-aliasing, and real-axis conjugate symmetry (when `cy == 0`, preserving exact directional
  3D lighting) speed up both interactive and batch renders.
- **Owns its own identity.** A custom Mandelbrot-set icon (rendered by the app itself at
  512 iterations) is embedded in the `.exe`, so it shows in the title bar, the taskbar,
  and Explorer — you can tell which window is which.
- **Responsive by design.** A render runs asynchronously on the GPU; the UI stays alive
  and always shows the last completed frame, even while a deep 16k-iteration
  double-double render is still in flight.

## Build

Everything is built with **one optional `rc.exe` step plus a single `nvcc` invocation** (no
CMake, no project files). The `rc` step compiles the app's Mandelbrot icon into a `.res`
resource; the `nvcc` step compiles the C++ host code and `.cu` kernels together and links
statically against the CRT and CUDA runtime.

Two pairs of example build scripts are included for the two tested reference systems:

| Reference System | Interactive App (`mandelbrot_app.exe`) | Animation Renderer (`mandel_anim.exe`) | Target GPU / Arch |
| --- | --- | --- | --- |
| **x86-64 / Ampere host** | `build_x86-64.bat` | `build_anim_x86-64.bat` | NVIDIA Ampere (`-arch=sm_86`) |
| **ARM64 / Blackwell host** | `build_arm64.bat` | `build_anim_arm64.bat` | NVIDIA Blackwell (`-arch=sm_121`) |

Open a terminal in this directory and run the script matching your platform (after adjusting
paths and `-arch` if your machine differs — see below):

```bat
:: Example on x86-64 / Ampere
build_x86-64.bat
build_anim_x86-64.bat

:: Example on arm64 / Blackwell
build_arm64.bat
build_anim_arm64.bat
```

Key build flags:

| Flag | Why |
| --- | --- |
| `-arch=sm_XX` | Target your GPU's CUDA compute capability (e.g. `sm_86` for Ampere, `sm_89` for Ada Lovelace, `sm_121` for Blackwell). |
| `-O3` | Optimize the kernel hot loop. |
| `-Xcompiler /MT` | **Static** C runtime — the `.exe` doesn't need a Visual C++ redistributable installed. |
| `-cudart static` | **Static** CUDA runtime — the only thing the built `.exe` needs from the machine is the NVIDIA driver. |
| `-ld3d11 -ldxgi -ld3dcompiler -luser32 -lgdi32 -lole32` | Windows graphics + windowing libraries linked by `mandelbrot_app.exe` and Dear ImGui (`d3dcompiler` is needed because the DX11 backend calls `D3DCompile` at startup). |

Output: `mandelbrot_app.exe` (double-clickable, self-contained) and `mandel_anim.exe` (headless
CUDA animation renderer).

### Adapting the build scripts to your machine

Before building, make sure the prerequisites in [DEPENDENCIES.md](DEPENDENCIES.md) are
installed (CUDA Toolkit, MSVC Build Tools, Windows SDK, and the `third_party/` headers).
Then copy the closest `.bat` script and update the toolchain paths and `-arch` flag at the top:

| Variable / Flag | What it is | Set it to |
| --- | --- | --- |
| `CUDA_PATH` | CUDA Toolkit root | your toolkit directory (e.g. `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`) |
| `MSVC_PATH` | MSVC compiler directory for your target arch | x86-64: `...\VC\Tools\MSVC\<ver>\bin\Hostx64\x64`; arm64: `...\Hostarm64\arm64` |
| `CUDA_LIB_PATH` | CUDA library directory | `%CUDA_PATH%\lib\x64` (x86-64) or `%CUDA_PATH%\lib\arm64` (arm64) |
| `RC_EXE` | Windows SDK `rc.exe` *(optional)* | `...\Windows Kits\10\bin\<sdk-ver>\<arch>\rc.exe` (`x64` or `arm64`) |
| `-arch=sm_XX` | GPU compute capability | your GPU's compute capability (see below) |

The icon step is optional: if `rc.exe` isn't found, the script skips it and builds
`mandelbrot_app.exe` without the custom icon (it still runs normally with the default system
icon).

### Determining your GPU's CUDA compute capability (`-arch=sm_XX`)

Query your installed GPU directly with `nvidia-smi`:

```powershell
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

Strip the decimal point from the reported `compute_cap` to get the `-arch` flag (for example,
`8.6` → `-arch=sm_86`, `8.9` → `-arch=sm_89`, `12.1` → `-arch=sm_121`). Common NVIDIA
architectures:

| Architecture | Example GPUs | `compute_cap` | `nvcc` Flag |
| --- | --- | --- | --- |
| **Turing** | RTX 20-series, GTX 16-series | `7.5` | `-arch=sm_75` |
| **Ampere** | RTX 30-series (e.g. RTX 3050 Ti, 3080, 3090) | `8.6` | `-arch=sm_86` |
| **Ada Lovelace** | RTX 40-series (e.g. RTX 4070, 4080, 4090) | `8.9` | `-arch=sm_89` |
| **Hopper** | H100 / H200 | `9.0` | `-arch=sm_90` |
| **Blackwell** | RTX 50-series / RTX Spark N1X | `12.0` / `12.1` | `-arch=sm_120` / `-arch=sm_121` |

You can also list every target supported by your installed CUDA Toolkit with:

```powershell
nvcc --list-gpu-code
```

If you want a single binary that also JIT-compiles forward to newer GPUs, pass a virtual
architecture alongside your native target, e.g.
`-gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86`.

## Run

```bat
mandelbrot_app.exe
```

It opens a 1920×1200 window showing the default view (center −0.75 + 0i, width 3.5) with
the HSL rainbow palette. The HUD (top-left) shows live status and the controls.

### Controls

| Input | Action |
| --- | --- |
| **Mouse wheel** | Zoom in/out, anchored at the cursor (1.5× per notch). |
| **Left-drag** | Pan the view 1:1 with the cursor. |
| **Arrow keys** | Pan 5% of the view per press (Up/Down/Left/Right). |
| **`]` / `[`** | 2× zoom in / out at the center. |
| **`,` / `.`** (`<` / `>`) | Rotate camera counter-clockwise / clockwise by `5°` (both unshifted `,`/`.` and shifted `<`/`>` work; 3D lighting stays fixed in screen space and pan/zoom track the rotated view). |
| **`A` / `Z`** | Step the manual iteration count up / down to the next power of two (64–65536). |
| **`1`–`9`, `0`** | Smoothly switch between the top-10 palettes (`0.40s` gamma-2 linear-light cross-fade on cached views; top row or numpad; ignored while typing in a text box). |
| **`J`** | Toggle **Julia mode** — pressing `J` with the cursor over the fractal in parameter mode opens the Julia set for the exact complex point under the cursor (and restores your saved view when toggled back). |
| **`C`** | Toggle live 60 fps color-phase cycling (recolors the cached GPU orbit/normal field without recomputing orbits). |
| **`X` / `V`** | Decrease / increase live color-cycling speed in `0.05 cyc/s` steps (`-2` to `+2` cyc/s; crosses `0` to reverse direction). |
| **`L`** | Toggle the horizontal bottom palette legend overlay (defaults off; never burned into exported PNGs). |
| **`R`** | Reset to the default view for the active formula, power, and Julia mode. |
| **Formula / Power (`d`) / Julia** | Choose between **Mandelbrot / Multibrot**, **Tricorn / Mandelbar**, and **Burning Ship**, set integer exponent `d` (`2–8`), or enable Julia mode with curated presets and editable `Re`/`Im` inputs. Switching formula, power, or Julia preset reloads to a tailored default view. |
| **4D slice** *(when Julia is on)* | Scrub `julia_blend` continuously across `0.00..1.00` (`0.00` = parameter plane, `1.00` = pure Julia set, intermediate values = diagonal 2D slices through 4D $(z_0, c) \in \mathbb{C}^2$ space) while keeping the critical pivot $(z_0 = 0, c = c_{\ast})$ locked at screen center. |
| **Rotation (`< / >`)** | Rotate the camera continuously across `-180°..180°` (with a quick `0 deg` reset button whenever non-zero). |
| **View coordinates** *(collapsible)* | Expand to enter exact center real, center imaginary, or zoom level relative to width `3.5` (press Enter to apply). |
| **Palette** combo | Switch coloring among the top-10 palettes. |
| **Log color scale / 3D shading / AA 2×2** | Toggle logarithmic deep-zoom color mapping, normal-mapped 3D lighting, and 2×2 supersampling (skips AA while actively dragging/scrolling, then settles). |
| **Palette legend (L) / Cycle colors (C)** | Toggle the bottom horizontal legend bar (tracked to visible min–max iterations, 1 repeating cycle in Linear mode, or pixel distance for Distance Glow) and live GPU-cached color-phase cycling. |
| **Color density / phase / Cycle speed (X/V)** | Adjust color cycle frequency (`0.2×–4×`), cyclic phase offset (`0–1`), and live cycling speed (`-2` to `+2` cycles/sec; negative reverses direction). |
| **Light azimuth / elevation / Orbit / Breathe** *(when 3D shading is on)* | Relight the cached GPU surface normals live at 60 fps without recomputing orbits: drag **Light azimuth** (`0°–360°`) and **Light elevation** (`5°–85°`, low angles give dramatic metallic raking light), or toggle **Orbit light** and **Breathe elevation** (`68° ↔ 12°`). |
| **Auto iterations** + slider | Keep the automatic count, or pin a manual count (64–65536). |
| **Save PNG** | Write the current frame to `mandelbrot-YYYYMMDD-HHMMSS.png` with embedded EXIF, XMP/IPTC, and PNG text metadata (formula, power, Julia constant, center, zoom, width, iterations, palette, precision, and render flags). |
| **Reset view** | Back to the default view for the current fractal. |

### Headless mode

The same binary can render off-screen and write a PNG, with no window:

```bat
mandelbrot_app.exe --save out.png [--size WxH] [--iterations N]
                   [--formula mandelbrot|tricorn|burning_ship] [--power 2..8]
                   [--julia re im] [--julia-blend f] [--center re im] [--width w] [--angle deg]
                   [--palette 0..9] [--linear] [--density f] [--phase f]
                   [--3d] [--light-az deg] [--light-el deg] [--light az el] [--aa]
```

Examples:

```bat
:: A standard render at 1500x1500, 256 iterations
mandelbrot_app.exe --save render.png --size 1500x1500 --iterations 256

:: Deep into the "seahorse valley" at double-double precision with Distance Glow + 2x2 AA
mandelbrot_app.exe --save valley.png --size 2000x2000 --iterations 8000 ^
                   --center -0.7436438870371587 0.13182590420531197 --width 0.000000000008 ^
                   --palette 9 --aa

:: Burning Ship in Inferno with 3D shading + 2x2 AA (auto-frames Burning Ship default view)
mandelbrot_app.exe --save ship.png --size 1920x1080 --formula burning_ship --palette 4 --3d --aa

:: Multibrot z^6 4D hyperplane slice mid-bloom (s = 0.90) in HSL Rainbow
mandelbrot_app.exe --save slice_4d.png --size 1920x1080 --formula mandelbrot --power 6 ^
                   --julia 0.7505401531 0.3633901018 --julia-blend 0.90 ^
                   --center 0.07505401531 0.03633901018 --width 3.8 --palette 0 --density 1.2 --3d --aa
```

It prints the render time to stdout (and also appends to `save_debug.log`) and exits 0 on
success. Omit the filename after `--save` to use the default `mandelbrot-YYYYMMDD-HHMMSS.png`
naming. `--width` below 5e-11 automatically engages the double-double kernel — you don't
have to think about it.

### Reading embedded PNG metadata

Every exported PNG embeds EXIF (`eXIf`), XMP/IPTC (`iTXt`), and native PNG `tEXt` metadata
capturing the view center (including lossless double-double `hi`/`lo` components), zoom level,
width, iteration count, palette, and shading/AA settings.

You can inspect the JSON metadata from any exported PNG directly in PowerShell using Windows'
built-in Shell property system (no external tools required):

```powershell
$f = Get-Item .\mandelbrot-20261201-194729.png
$m = (New-Object -ComObject Shell.Application).Namespace($f.DirectoryName).ParseName($f.Name).ExtendedProperty('System.Comment') | ConvertFrom-Json
$m
```

To summarize all saved captures in the current folder as a table:

```powershell
$sh = New-Object -ComObject Shell.Application
Get-ChildItem .\mandelbrot-*.png | ForEach-Object {
    $c = $sh.Namespace($_.DirectoryName).ParseName($_.Name).ExtendedProperty('System.Comment')
    if ($c) {
        $d = $c | ConvertFrom-Json
        [pscustomobject]@{
            File       = $_.Name
            CenterRe   = $d.center_re
            CenterIm   = $d.center_im
            Zoom       = $d.zoom
            Iterations = $d.iterations
            Palette    = $d.palette
        }
    }
} | Format-Table -AutoSize
```

You can also feed a parsed capture straight back into headless mode (for example, to re-render
an interactive capture at 4K resolution):

```powershell
$argsList = @(
    '--save', 'render_4k.png', '--size', '3840x2160',
    '--center', $m.center_re, $m.center_im, '--width', $m.width,
    '--iterations', $m.iterations, '--palette', $m.palette_index,
    '--density', $m.color_density, '--phase', $m.color_phase
)
if ($m.formula)        { $argsList += @('--formula', $m.formula) }
if ($m.power)          { $argsList += @('--power', $m.power) }
if ($m.julia)          { $argsList += @('--julia', $m.julia_re, $m.julia_im) }
if ($null -ne $m.julia_blend -and $m.julia_blend -gt 0 -and $m.julia_blend -lt 1) {
    $argsList += @('--julia-blend', $m.julia_blend)
}
if ($m.angle_deg)      { $argsList += @('--angle', $m.angle_deg) }
if (-not $m.log_color) { $argsList += '--linear' }
if ($m.shading_3d) {
    $argsList += '--3d'
    if ($null -ne $m.light_azimuth_deg -and $null -ne $m.light_elevation_deg) {
        $argsList += @('--light', $m.light_azimuth_deg, $m.light_elevation_deg)
    }
}
if ($m.antialias_2x2)  { $argsList += '--aa' }
.\mandelbrot_app.exe @argsList
```

### Batch animation rendering (NVENC HEVC MP4 and PNG sequences)

For multi-frame zoom animations (up to 4K UHD at 60 fps), `mandel_anim.exe` is a standalone
headless CUDA console renderer that reuses `mandel.h` and `mandel.cu` directly — with zero
Win32/D3D11 per-frame overhead, double-buffered pinned host transfers overlapped with I/O,
and direct raw-BGRA piping into `ffmpeg` (`hevc_nvenc`).

Rendered showcase videos derived from the bundled generators are posted in this
[YouTube playlist](https://youtube.com/playlist?list=PLIF_FNl7cTeE&si=nWisT24kGrVwRrY0).

#### 1. Build the animation renderer

```bat
build_anim_arm64.bat     # arm64 (Blackwell sm_121)
build_anim_x86-64.bat    # x86-64 (Ampere sm_86)
```

Output: `mandel_anim.exe` (untracked via `.gitignore`; edit `-arch` and toolkit paths in either
script to match your GPU/machine).

#### 2. Generate a reusable coordinate index (JSON)

Keep generated indices, keyframes, and video blobs inside the untracked `animation/`
directory. Eleven coordinate-index generators are bundled under `generators/` (covering all ten
built-in palettes individually plus an all-10-palette grand gallery tour):

- **`generators/generate_bulb_zoom_index.py`** — builds a 1200-frame, $C^\infty$-smooth cosine ping-pong
  loop that starts on the period-2 "head" (`-1.30 + 0i`, width `1.45`, ~`2.41×` zoom), pans and
  zooms through 6 deeper circular bulbs along the Feigenbaum period-doubling cascade (to
  period-128 at `25,012×`), and smoothly returns to frame 1 with no jump or duplicate frame at
  the loop seam.
- **`generators/generate_seahorse_minibrot_index.py`** — builds a 2120-frame (`35.33s` @ 60 fps) loop from
  the `0.92×` default overview (`-0.75 + 0i`, width `3.804`) into an `8.29M×` Seahorse Valley
  minibrot (`-0.7489787430 + 0.0512961603i`, Copper & Patina palette `6`, density `1.6`,
  `32,768` iterations) using $C^2$-smooth ease-in/cruise/ease-out homothety tracking, holds at
  full depth for a complete color-phase cycle (`+0.005/frame`, 200 frames), and smoothly reverses
  back to `0.92×`.
- **`generators/generate_cardioid_cruise_index.py`** — builds a 2700-frame (`45.0s` @ 60 fps) seamless
  360° constant-arc-length shoreline cruise around the Mandelbrot exterior reef (Elephant Valley
  → Period-5/4 eastern shore → Period-3 crown / Douady's Rabbit → Seahorse Valley canyon →
  Period-2 head & Scepter Valley → Feigenbaum West Crown → southern mirror reef → Elephant
  Valley) at `9.9×–14.6×` zoom (`2,048` iterations) with 4 closed-loop **Abyssal** (`palette 7`,
  density `1.25`) color-phase cycles and zero ping-pong reverse needed.
- **`generators/generate_misiurewicz_loop_index.py`** — builds a 720-frame (`12.0s` @ 60 fps) mathematically
  exact, non-reversing **Droste zoom loop** centered on the real-axis
  [Misiurewicz point](https://en.wikipedia.org/wiki/Misiurewicz_point) $M_{5,2}$
  (`-1.4303576324513074 + 0i`), zooming by $\lambda^8 = 77.1109\times$ (`350k× → 27.0M×`,
  `--linear --density 1.240079`) in blackbody flame **Inferno** (`palette 4`) so frame 720 wraps
  straight into frame 1 in both geometry and color with zero reverse and zero rotation
  (see [About the Misiurewicz Droste Loop](#about-the-misiurewicz-droste-loop)).
- **`generators/generate_elephant_minibrot_index.py`** — builds a 2159-frame (`35.98s` @ 60 fps) deep dive
  starting inside Elephant Valley (`800×` curled Hokusai ink wave) down to a nested period-216
  minibrot at `9.72 billion ×` (`0.276833481394964 + 0.007241771799629i`, **Sumi Ink**
  `palette 8`, density `1.15`, adaptive `8,192 → 24,576` iterations) with `+2` smooth color-phase
  cycles on zoom-in, a `6.0s` $C^\infty$ cosine forward-and-reverse phase sweep anchored at full
  depth (`359` GPU phase-recolor frames), and exact mirror zoom-out (`899` lossless QOI replay
  frames).
- **`generators/generate_lightning_dive_index.py`** — builds a 2699-frame (`44.98s` @ 60 fps) 128-bit
  double-double deep dive along the West Needle starburst corridor (`1e6×` golden starburst
  filament → seamless 64-bit `double` to 128-bit `double-double` handoff at frame `505` /
  `width < 5e-11` → `2.33e15×` 4-nebula starburst → `7.29e17×` period-125 golden lightning-corona
  minibrot across `39.41` doublings, **Distance Glow** `palette 9`, density `1.0`, adaptive
  `2,048 → 4,096` iterations) with `+3` aurora phase cycles on zoom-in, a `5.0s` GPU-recolored
  $C^\infty$ cosine forward-and-reverse aurora hold (`299` frames), and exact mirror zoom-out
  (`1,199` lossless QOI replay frames).
- **`generators/generate_julia_morph_index.py`** — builds an 1800-frame (`30.0s` @ 60 fps) seamless,
  non-reversing 360° **Julia `c`-orbit morph** (`c(θ) = -0.25 + 1.08·(½e^(iθ) − ¼e^(2iθ) + 0.25)`)
  hugging the Mandelbrot main cardioid with blended arc-length pacing so the Julia set flows
  continuously through Electric Cauliflower → Twin Vortices → Period-4 Star → Douady's Rabbit →
  Snowflake Galaxies → San Marco Basilica → Starburst Filigree → Dragon Ribbon (`width 4.3`,
  `1,024` iterations, **Electric** `palette 5`, density `1.15`, `+3` closed-loop phase cycles).
- **`generators/generate_spiral_droste_index.py`** — builds a 900-frame (`15.0s` @ 60 fps)
  mathematically exact, endlessly **spiraling Misiurewicz Droste loop** centered on the off-axis
  3-armed crystalline snowflake point $M_{4,1}$ (`-0.101096363846 + 0.956286510809i`,
  $|\lambda| = 1.328330$, $\arg\lambda = +119.553^\circ$), zooming `27,480×` (`35k× → 962M×`,
  `14.75` doublings over `36` multiplier steps) while executing 1 smooth clockwise corkscrew
  revolution (`+343.91°`, `22.9°/s`) in linear **Cosine (IQ)** (`palette 1`, `--linear --density 2.204586`)
  so frame 900 wraps straight into frame 1 in scale, rotation, 3D lighting, and color.
- **`generators/generate_burning_ship_relight_index.py`** — builds a 1679-frame (`27.98s` @ 60 fps)
  monochrome **Burning Ship Ghost Galleon 3D relighting showcase** (`--formula burning_ship`,
  **Greyscale** `palette 2`, density `1.35`, adaptive `512 → 2,048` iterations): approaches from
  the wide Burning Ship (`width 4.4`) into the Western Armada Ghost Galleon (`-1.7555 - 0.0410i`,
  `width 0.165`) over `8s`, holds for a `12s` GPU `SampleField` 3D spotlight sweep (`719` frames
  re-shaded in seconds — full `360°` clockwise azimuth orbit + $C^\infty$ `9° ↔ 68°` grazing-to-moonlight
  elevation breathing), and pulls back smoothly via lossless QOI replay (`479` frames).
- **`generators/generate_multibrot_4d_morph_index.py`** — builds a 2219-frame (`36.98s` @ 60 fps)
  **`z^6` 4D hyperplane slice morph** (`--formula mandelbrot --power 6`, **HSL Rainbow** `palette 0`,
  density `1.20`, adaptive `1,024 ↔ 2,048` iterations): dives from the full 5-fold Pentagonal
  Multibrot (`width 4.2`) into a nested period-8 pentagonal minibrot crown (`+0.737140 + 0.371200i`,
  `width 1.8e-3`) over `6s`, sweeps `julia_blend` $s: 0 \to 1$ along a nonlinear power curve
  ($s = 1 - (1 - u)^{2.6}$) over `8s` to fracture the 5-fold valley through 4D $(z_0, c) \in \mathbb{C}^2$
  space and bloom it into the 6-fold Rainbow Mandala Julia set (`+0.750540 + 0.363390i`, `width 4.0`),
  breathes the 6-fold mandala around a closed cusp loop with a `+60°` cosine tilt, `360°` 3D
  spotlight orbit (`48° → 16° → 48°` elevation), and `+2` rainbow cycles over `9s`, and folds
  back seamlessly via lossless QOI replay (`839` frames; see
  [About the 4D Hyperplane Slice](#about-the-4d-hyperplane-slice)).
- **`generators/generate_dd_palette_tour_index.py`** — builds a 7,200-frame (`120.0s` / `2:00` @ 60 fps)
  **128-bit double-double All-10-Palette Grand Gallery Tour** anchored on the `8.75 × 10²² ×`
  Seahorse Filigree Rose (`width = 4.0e-23`, `40,960` iterations, constant `color_density = 2.05`):
  computes ONE GPU `SampleField` capture on frame 1 and re-shades all remaining `7,199` frames
  in milliseconds, gliding smoothly through all 10 palettes (`9.0s` hold + `3.0s` $C^2$ quintic
  gamma-2 cross-fade = `12.0s` per palette, sized for native YouTube chapter markers) while
  orbiting the 3D spotlight (`2 × 360°`, `58° ↔ 22°` elevation breath) and gently drifting
  `color_phase` (`+2` closed-loop cycles).

```powershell
mkdir animation -Force | Out-Null
python generators\generate_bulb_zoom_index.py --out animation\frames.json
python generators\generate_seahorse_minibrot_index.py --out animation\seahorse_minibrot_frames.json
python generators\generate_cardioid_cruise_index.py --out animation\cardioid_cruise_frames.json
python generators\generate_misiurewicz_loop_index.py --out animation\misiurewicz_loop_frames.json
python generators\generate_elephant_minibrot_index.py --out animation\elephant_minibrot_frames.json
python generators\generate_lightning_dive_index.py --out animation\lightning_dive_frames.json
python generators\generate_julia_morph_index.py --out animation\julia_morph_frames.json
python generators\generate_spiral_droste_index.py --out animation\spiral_droste_frames.json
python generators\generate_burning_ship_relight_index.py --out animation\burning_ship_relight_frames.json
python generators\generate_multibrot_4d_morph_index.py --out animation\multibrot_4d_morph_frames.json
python generators\generate_dd_palette_tour_index.py --out animation\dd_palette_tour_frames.json
```

Each frame entry stores lossless double-double center coordinates (`cx_hi`/`cx_lo`,
`cy_hi`/`cy_lo`), `width`, `zoom`, and optional per-frame `iterations` / `color_phase`, so the
exact same JSON index can be re-rendered from a fast 240p dry-run all the way up to 4K UHD
without recalculating positions. Future zoom paths can be added as sibling
`generators/generate_<feature>_index.py` scripts using the same JSON schema.

#### 3. Render to HEVC MP4 (NVENC) and/or sequential PNGs

```powershell
# Bulb zoom: fast 240p dry-run POC (426x240, 60 fps, Ultra Fractal + 3D + AA)
.\mandel_anim.exe --index animation\frames.json --size 426x240 --iterations 4096 `
    --palette 3 --3d --aa --mp4 animation\mandelbrot_240p_poc.mp4 --fps 60 --cq 18 --preset p6

# Bulb zoom: full 4K60 UHD (3840x2160, 8192 iterations)
.\mandel_anim.exe --index animation\frames.json --size 3840x2160 --iterations 8192 `
    --palette 3 --3d --aa --mp4 animation\mandelbrot_4k.mp4 --fps 60 --cq 16 --preset p6

# Seahorse minibrot + color-phase sweep: full 4K60 UHD (Copper & Patina, density 1.6, 32768 iters)
.\mandel_anim.exe --index animation\seahorse_minibrot_frames.json --size 3840x2160 --iterations 32768 `
    --palette 6 --density 1.6 --3d --aa --mp4 animation\seahorse_minibrot_4k.mp4 --fps 60 --cq 16 --preset p6

# Cardioid Shore Cruise: full 4K60 UHD 360-degree loop (Abyssal, density 1.25, 2048 iters)
.\mandel_anim.exe --index animation\cardioid_cruise_frames.json --size 3840x2160 `
    --palette 7 --density 1.25 --3d --aa --mp4 animation\cardioid_cruise_4k.mp4 --fps 60 --cq 16 --preset p6 --no-mirror-loop

# Misiurewicz M(5,2) Endless Droste Loop: full 4K60 UHD (Inferno, linear density 1.240079, 2048 iters)
.\mandel_anim.exe --index animation\misiurewicz_loop_frames.json --size 3840x2160 `
    --palette 4 --linear --density 1.240079 --3d --aa --mp4 animation\misiurewicz_loop_4k.mp4 --fps 60 --cq 16 --preset p6 --no-mirror-loop

# Elephant Valley Deep Dive: full 4K60 UHD (Sumi Ink, density 1.15, 800x -> 9.72B x, adaptive iters)
.\mandel_anim.exe --index animation\elephant_minibrot_frames.json --size 3840x2160 `
    --palette 8 --density 1.15 --3d --aa --mp4 animation\elephant_minibrot_4k.mp4 --fps 60 --cq 16 --preset p6

# West Needle Lightning Dive: full 4K60 UHD 128-bit DD (Distance Glow, 1e6x -> 7.29e17x, adaptive iters)
.\mandel_anim.exe --index animation\lightning_dive_frames.json --size 3840x2160 `
    --palette 9 --density 1.0 --3d --aa --mp4 animation\lightning_dive_4k.mp4 --fps 60 --cq 16 --preset p6

# Electric Julia c-Orbit Morph: full 4K60 UHD 360-degree loop (Electric, density 1.15, 1024 iters)
.\mandel_anim.exe --index animation\julia_morph_frames.json --size 3840x2160 `
    --palette 5 --density 1.15 --3d --aa --mp4 animation\julia_morph_4k.mp4 --fps 60 --cq 16 --preset p6 --no-mirror-loop

# Spiraling Misiurewicz M(4,1) Droste Loop: full 4K60 UHD (Cosine IQ, linear density 2.204586, 2048 iters)
.\mandel_anim.exe --index animation\spiral_droste_frames.json --size 3840x2160 `
    --palette 1 --linear --density 2.204586 --3d --aa --mp4 animation\spiral_droste_4k.mp4 --fps 60 --cq 16 --preset p6 --no-mirror-loop

# Burning Ship Ghost Galleon 3D Relighting Showcase: full 4K60 UHD (Greyscale, density 1.35, 3D spotlight hold)
.\mandel_anim.exe --index animation\burning_ship_relight_frames.json --size 3840x2160 `
    --formula burning_ship --palette 2 --density 1.35 --3d --aa --mp4 animation\burning_ship_relight_4k.mp4 --fps 60 --cq 16 --preset p6

# Multibrot z^6 4D Hyperplane Slice Morph: full 4K60 UHD (HSL Rainbow, 5-fold -> 6-fold mandala + 3D spotlight)
.\mandel_anim.exe --index animation\multibrot_4d_morph_frames.json --size 3840x2160 `
    --formula mandelbrot --power 6 --palette 0 --density 1.20 --3d --aa --mp4 animation\multibrot_4d_morph_4k.mp4 --fps 60 --cq 16 --preset p6

# 128-bit DD All-10-Palette Grand Gallery Tour: full 4K60 UHD (8.75e22x Filigree Rose, 40960 iters, 1 capture + 7199 GPU recolors)
.\mandel_anim.exe --index animation\dd_palette_tour_frames.json --size 3840x2160 `
    --3d --aa --no-mirror-loop --mp4 animation\dd_palette_tour_4k.mp4 --fps 60 --cq 16 --preset p6

# Loop playback check with ffplay (infinite loop)
ffplay animation\dd_palette_tour_4k.mp4 -loop 0
```

To also save sequential PNG frames (`<prefix>-0001.png`, ...), pass `--frames-dir <dir>`
(optionally with `--prefix name` and `--every N` to export every Nth keyframe alongside the
MP4). Key `mandel_anim.exe` options:

| Option | Purpose |
| --- | --- |
| `--index PATH` | Coordinate index JSON file (required). |
| `--size WxH` | Output resolution (default `426x240`; even dimensions required for HEVC). |
| `--iterations N` | Fixed iteration budget applied across all frames (default `4096`; `8192` recommended for 1080p/4K bulb zoom). |
| `--formula NAME` / `--power N` / `--julia RE IM` / `--julia-blend F` | Select fractal family (`mandelbrot`, `tricorn`, `burning_ship`), integer exponent (`2..8`), optional Julia constant `c = RE + i·IM`, and 4D hyperplane slice angle `F` in `[0, 1]` (`0` = parameter plane, `1` = Julia set; JSON frames may also specify per-frame `julia_re`/`julia_im`/`julia_blend` for Julia and 4D morph animations). |
| `--angle DEG` | Clockwise camera rotation in degrees (default `0.0`; JSON frames may also specify per-frame `angle_deg` or `angle_rad` for spiraling dives and rotated Droste loops). |
| `--palette 0..9` / `--linear` / `--density F` / `--phase F` | Color controls matching `mandelbrot_app.exe` (default palette `3` = Ultra Fractal). JSON frames may also specify per-frame `palette`, `palette_b`, `palette_blend` (`0..1` gamma-2 linear-light cross-fade), and `color_density` — all running on the fast cached GPU `SampleField` recolor path. |
| `--3d` / `--no-3d`, `--aa` / `--no-aa` | Toggle 3D normal-map shading and 2×2 RGSS anti-aliasing (both default on). |
| `--light-az DEG` / `--light-el DEG` / `--light AZ EL` | Configure 3D key-light azimuth (`0°–360°`, default `225°`) and elevation (`5°–85°`, default `49°`). JSON frames may also specify per-frame `light_az`/`light_el` — static-viewpoint relighting sweeps automatically reuse the cached GPU `SampleField` for millisecond re-shading. |
| `--mp4 PATH` | Pipe raw BGRA frames directly to `ffmpeg` (`hevc_nvenc`, `yuv420p`, `hvc1`, `+faststart`). |
| `--fps N` / `--cq N` / `--preset p1..p7` | Video framerate (default from JSON or `60`), NVENC constant-quality target (default `18`), and preset (default `p6`). |
| `--mirror-loop` / `--no-mirror-loop` | Auto-detect duplicate/reversed frames (e.g., ping-pong zoom-outs) and replay them losslessly from a temporary QOI cache instead of re-rendering on GPU (default on). Consecutive static-viewpoint phase sweeps also automatically cache the GPU orbit/normal field and recolor in milliseconds. |
| `--frames-dir DIR` / `--prefix NAME` / `--every N` | Export sequential PNGs (`<prefix>-0001.png`, every Nth frame). |
| `--start N` / `--end N` | Render a 1-based frame subset (useful for single-frame benchmarks). |

---

## How it works

This is the part that's interesting. The app is a thin host around a GPU kernel; the
"interesting" decisions are *where the math runs* and *how much precision to use*.

### The overall data flow

```text
 your mouse / wheel
        │
        ▼
  camera state (View)  ──►  launchRender()  ──►  CUDA kernel on the GPU
        │                                            (one thread per pixel)
        │                                            writes RGBA pixels into
        │                                            a device buffer (g_dev)
        │                                            │
   pollRender() polls the CUDA stream ◄──────────────┘
        │  (kernel finished?)
        ▼
  cudaMemcpy  device buffer ──► pinned host buffer (g_host)
        │
        ▼
  D3D UpdateSubresource  ──►  a D3D11 texture (g_tex)
        │
        ▼
  Dear ImGui draws the texture full-screen (AddImage) behind the HUD
        │
        ▼
   Present() to the swapchain  ──►  your screen
```

The important thing to notice: **the fractal is computed entirely on the GPU and never
recomputed on the CPU.** The CPU only does camera math, UI, and the bookkeeping of moving
one finished frame from the GPU to the screen.

### Why not just let CUDA write straight into the D3D texture?

That's the *natural* design, and this app *tried* it: D3D11↔CUDA interop
(`cudaGraphicsD3D11RegisterResource` + mapped pointer). On the Windows 11 arm64 + Blackwell +
CUDA 13.5 reference stack, registering the texture and calling for the mapped pointer returned
an *invalid resource handle* across texture formats. Rather than fight a driver-specific
interop bug, the app uses a portable path verified on both x86-64 and arm64:

1. `cudaMalloc` a plain device buffer (`g_dev`) — the kernel writes into it.
2. `cudaMemcpy` it to a **pinned** host buffer (`g_host`, via `cudaHostAlloc`) — pinned
   memory is page-locked, which makes the device→host copy much faster than an ordinary
   heap buffer.
3. `UpdateSubresource` uploads that buffer into a D3D11 texture (`g_tex`).
4. Dear ImGui composites `g_tex` full-screen through its own draw list
   (`AddImage` on the background draw list), right under the HUD.

The extra copy costs a little, but it's robust, and the copy happens *once per finished
frame*, not per pixel, so it never shows up in the render time. See the note in
`main.cpp` around the `g_dev`/`g_host` globals.

### The render state machine (why the UI never freezes)

Rendering is asynchronous, driven by two functions in `main.cpp`:

- **`launchRender()`** — only runs when idle. It launches the kernel on a *non-blocking*
  CUDA stream and immediately returns. Launching a GPU kernel is cheap; the GPU does the
  real work in the background while the CPU keeps handling input and drawing.
- **`pollRender()`** — called every frame. It asks `cudaStreamQuery` whether the in-flight
  kernel is done. If not, it does nothing (the *previous* frame keeps showing). When it
  finishes, it copies the result up to the display texture and marks a new frame as
  available.

Because the UI and the render are decoupled like this, you can keep moving the mouse and
the window stays responsive even while a deep double-double render with 16,000 iterations
is still grinding away on the GPU. You always see the last frame that finished. This is
the same "render in a background task, show the last good frame" pattern game engines use.

### The math: what the kernel actually computes

For each point `c` in the complex plane, the Mandelbrot test iterates

```text
z₀ = 0
zₙ₊₁ = zₙ² + c
```

and asks: does `z` stay bounded, or does it run off to infinity? A cheap, exact-in-practice
test is: if `|z|` ever exceeds 2, the orbit is escaping — that point is **outside** the
set. If it never exceeds 2 within `maxIter` iterations, we call it **interior** (in the
set). That's the whole algorithm; the GPU just runs it for every pixel at once.

**Smooth coloring.** If you colored each pixel purely by *which iteration* it escaped on,
you'd get hard bands (equal iteration counts form ring-like regions). Instead we compute a
**fractional** escape count — the idea is that a point that escapes between iteration `n`
and `n+1` gets a value in `(n, n+1)`:

```text
smooth = iter - log₂( log₂(|z|) )
```

where `|z|` is the magnitude of the *first* value that escaped. Points that escaped
"early" in an iteration (small `|z|`) get a value close to the lower end; points that
escaped "late" get closer to the upper end. This turns the banded rings into continuous
gradients. (You'll see this exact expression in both kernels in `mandel.cu`.)

**Palettes & shading** then map that smooth value (with optional logarithmic scaling for deep
zooms) — plus overflow-safe derivative distance estimates and surface normals when needed — to an
RGB color; see `palette_color_f` and `apply_shading_3d` in `mandel.h`. Both kernels also use a
high bailout (`|z| > 256`) so the continuous potential formula stays seam-free across iteration
rings.

### The two kernels, and a subtle correctness point

`mandel.cu` contains two kernels with identical structure but different arithmetic:

- **`mandel_double_kernel`** — 64-bit `double` math.
- **`mandel_dd_kernel`** — 128-bit double-double math, for deep zoom.

Both do the same thing per pixel: compute `c` from the pixel's (x,y), run the iteration
loop, compute the smooth value, look up the palette color, pack it into a single 32-bit
`B8G8R8X8` pixel, and store it at `image[y*width + x]`.

One detail worth calling out, because it's a classic bug in exactly this loop. The update
`z' = z² + c` is *simultaneous* — the new real and imaginary parts are both computed from
the **old** `(i, j)`. You must not compute `i` first and then reuse the *new* `i` when
computing `j`; that changes the math. The kernels get this right:

```cpp
// double kernel
double next_i = i * i - j * j + i0;   // computed from OLD i, j
j = 2.0 * i * j + j0;                 // still OLD i (i not updated yet)
i = next_i;                           // update last
```

The double-double kernel does the same with `next_i`/`next_j` held in temporaries before
either is assigned. (If you ever rewrite this loop, preserve that ordering.)

### Kernel & animation optimizations

Both `mandelbrot_app.exe` and `mandel_anim.exe` share three GPU speedups in `mandel.cu`, plus
a fourth animation-level speedup in `mandel_anim.cpp`:

- **Tolerance-based Brent periodicity detection + optimal complex powers.** Interior points
  inside any hyperbolic bulb converge asymptotically toward an attracting periodic cycle.
  Comparing each iterate against a single saved snapshot refreshed at exponentially growing
  power-of-two intervals (`8, 16, 32, ...` — Brent's cycle-detection schedule adapted with an
  epsilon tolerance so attracting orbits exit before exhausting `maxIter`) avoids running a
  second orbit. Both `double` (`1e-14`) and `DD` (`1e-26`, guarded by a cheap `< 1e-12` FP64
  `.hi` fast-reject pre-filter to skip two 128-bit `dd_sub` calls on >99.9% of iterations) share
  inline helpers in `mandel.cu`. Higher-power `cpow_double` and `cpow_dd` (`d ∈ [2, 8]`) share
  matching optimal addition chains to minimize complex multiplies (cutting 128-bit `dd_mul`
  counts by 22–40% for `d = 4..8`), and derivative rescaling checks `fabs(di) > 1e30 || fabs(dj) > 1e30`
  directly, avoiding 3 FP64 ops per iteration.
- **Two-pass adaptive 2×2 RGSS anti-aliasing** (`mandel_double_aa_pass1` / `pass2`). Pass 1
  evaluates subpixel 0 and classifies each pixel as interior, smooth exterior (`dist_px > 6`),
  or boundary/filament. Pass 2 skips subpixels `1..3` whenever a pixel's entire 3×3
  neighborhood is solid interior or flat smooth exterior (within ±2/255), keeping full 4×
  RGSS supersampling on every edge, filament, and 3D ridge while eliminating warp-divergent
  redundant work inside large bulbs.
- **Real-axis conjugate symmetry** (`mandel_double_aa_pass1_sym` / `pass2_sym`). When a view
  is centered on the real axis (`cy == 0`), Mandelbrot orbits satisfy $z_n(\bar{c}) = \overline{z_n(c)}$
  and $dz_n(\bar{c}) = \overline{dz_n(c)}$. Each top-half thread computes both `(x, y)` with
  normal `(nx, +ny)` and its mirror `(x, h − y)` with `(nx, −ny)` from a single orbit,
  preserving exact directional upper-left 3D lighting at half the GPU cost.
- **Static-viewpoint GPU field caching & interactive color cycling** (`mandel.cu`, `main.cpp`,
  `mandel_anim.cpp`). On every settled view in `mandelbrot_app.exe` (and across consecutive
  static-viewpoint animation frames in `mandel_anim.exe`), `mandel_render_field` evaluates the
  orbit and surface-normal `SampleField` once in GPU VRAM — using the same two-pass adaptive
  2×2 RGSS anti-aliasing and real-axis conjugate symmetry as `mandel_render`, plus optional
  `RenderStats` for the `L` palette legend. Once cached, pressing **`C`** for live color-phase
  cycling (adjustable from `-2` to `+2` cycles/sec via **Cycle speed**, paused automatically
  while dragging the phase slider or computing a new orbit field), switching palettes (`1`–`9`),
  toggling log color, or scrubbing **Color density** / **Color phase** runs `mandel_recolor_field`
  in a few milliseconds — independent of zoom depth, iteration count (even 64k), or 128-bit
  double-double precision.
- **Lossless QOI frame reuse** (`mandel_anim.cpp`). For ping-pong or repeated animation views,
  unique frames are compressed losslessly with an embedded QOI codec on a background I/O thread
  overlapped with double-buffered GPU rendering, then replayed in reverse into the same
  single-pass `hevc_nvenc` MP4 before cleaning up the temporary cache.

### Double-double: getting more than 64 bits

This is the feature that makes deep zoom meaningful. A 64-bit `double` holds about **15–16
significant decimal digits**. When your view is, say, 1e-11 units wide, each pixel is
~1e-14 apart — you need to be able to *place* points to better than that. `double` is
running out of room, and worse: the error is *coherent* (the same rounding happens for
nearby pixels), so instead of crisp detail you get the whole region collapsing into a
smudge or a fake flat color.

**Double-double** (`dd` in `mandel.h`) stores a number as a *pair* of doubles, `hi + lo`,
where `lo` carries the bits that `hi` had to round away. Together they give about
**106 bits ≈ 31–32 decimal digits**. Roughly one extra digit of precision buys one more
order of magnitude of usable zoom, so DD extends the range by about another 15–20 orders —
from the ~1e-11 wall where `double` starts to smudge down to a view width around 1e-30.

The arithmetic is the interesting bit, and it's all in `mandel.h`:

- **`dd_add` / `dd_sub`** use exact Knuth **error-free transformations** (`TwoSum`/`TwoDiff`,
  valid regardless of operand magnitude) followed by `QuickTwoSum` renormalization, guarded on
  device with IEEE round-to-nearest intrinsics (`__dadd_rn`/`__dsub_rn`/`__dmul_rn`) so
  `nvcc -O3` cannot contract away the rounding error terms at deep (`>10¹⁴×`) zooms.
- **`dd_mul`** uses `fma` (`TwoProd`) to split `a.hi·b.hi` with exact rounding error, folds
  the cross terms `a.hi·b.lo + a.lo·b.hi`, and renormalizes with `QuickTwoSum`.
- **`dd_gt`** compares lexicographically (`hi` first, then `lo`), which is an *exact*
  `>` for the non-negative magnitudes the kernel uses — so the escape test `|z|² > 4`
  is exact even at 128 bits.

Because the center is stored as a `dd` too (`View.cx`/`View.cy` are `dd`, not `double`),
the *camera itself* never becomes the precision limit — you can keep zooming until the
DD kernel hits its own (far, far) wall.

**Why switch at `width < 5e-11`?** It's a deterministic threshold (`DD_WIDTH_THRESHOLD = 5e-11`)
shared by `main.cpp` and `mandel_anim.cpp`: `useDD = (width < DD_WIDTH_THRESHOLD)`. Above it,
`double` is more than accurate enough and much faster (one 64-bit op vs. several 128-bit ops
per multiply/add). Below it, `double` would produce the coherent-rounding smudge, so we pay
the cost of DD. The threshold is a function of the view only, so it flips cleanly and
predictably — the HUD shows the transition once as you cross it, and animated dives cross it
with zero visible seam.

### The camera math

The view is `View { dd cx, cy; double width }` — center as double-double, horizontal span
as a `double`. The screen-to-plane mapping (screen origin top-left, +y down) is:

```text
real = cx + (mx - W/2) * (width / W)
imag = cy + (my - H/2) * (width / W)
```

(the top row maps to the *lower* imaginary value — the standard screen orientation with +y down).

**Zoom-at-cursor** (`zoomAt` in `main.cpp`) keeps the point under the mouse fixed:

```text
target     = center + offset(cursor)          // the plane point under the cursor
new_center = target + (center - target) / f    // move center away from target by 1/f
new_width  = width / f
```

That one line — `new_center = target + (center - target)/f` — is the whole trick: every
point in the plane is rescaled about `target`, so `target` (the cursor's point) is
invariant. Panning (`panBy`) is just the center shifting by the negative of the drag in
plane units.

### Iteration count

`fullIterations()` scales the budget with zoom depth:

```text
iters = 256 * (1 + 2·log₁₀(3.5 / width))     clamped to [256, 16384]
```

At the default width 3.5 that's 256; ~2,500 at 100× zoom;
capping at 16,384 around 1e11×. While you're interacting (last mouse input within 0.3 s),
`launchRender()` renders at **half** the iterations for a snappy preview, and
`pollRender()` schedules a full-quality re-render once the input settles.

### Precision and math regression tests

A lightweight standalone CUDA + Python regression suite lives under `tests/` to verify GPU math
under `nvcc -O3` against 80-digit Python `decimal.Decimal` references (zero third-party Python
packages required):

```bat
tests\build_tests_arm64.bat     # or tests\build_tests_x86-64.bat
python tests\verify_math.py
```

`tests/test_precision.cu` includes `mandel.cu` directly and checks 134 cases in ~1 second:
17 device `dd` arithmetic edge cases (`TwoSum`/`TwoDiff` magnitude ordering, cancellation, FMA
split preservation), 21 `cpow_double`/`cpow_dd` checks across `d = 2..8`, 79 golden orbit &
escape-count checks (including parabolic-cusp periodicity stress tests up to 31k iterations,
all 3 fractal families, 4D slices, deep-zoom DD up to $10^{21}\times$, and a $6 \times 6$ DD
reference patch at `width = 6e-18`), 10 analytical 3D normal checks vs 80-digit central finite
differences, and 7 end-to-end GPU render consistency checks (`double`↔`DD` parity & `5e-11`
threshold seam, `cy == 0` symmetry, `SampleField` recolor, 4D slice endpoints, and palette
cross-fade parity).

---

## File layout

| File | What it is |
| --- | --- |
| `main.cpp` | The host app: Win32 window, D3D11 setup, the ImGui HUD, all input, the async render state machine, camera math, PNG save, and the headless `--save` mode. |
| `png_metadata.h` | Zero-dependency PNG ancillary chunk writer (`eXIf`, XMP/IPTC `iTXt`, and `tEXt`) that embeds view coordinates, zoom, and render settings into exported PNGs. |
| `mandel.h` | Shared host+device code: the double-double type and arithmetic, the `View` camera struct, and the palettes. Written so it compiles cleanly under **both** `cl` (host) and `nvcc` (device) via `#ifdef __CUDACC__`. |
| `mandel.cu` | The CUDA kernels (`mandel_double_kernel`, `mandel_dd_kernel`, two-pass adaptive 2×2 RGSS AA, real-axis conjugate-symmetry kernels, Brent periodicity detection, and fixed-viewpoint `SampleField` capture/recolor kernels) plus the `mandel_render`, `mandel_render_field`, and `mandel_recolor_field` host entry points. |
| `mandel_anim.cpp` | Standalone headless CUDA batch animation renderer: reads JSON frame indices, overlaps GPU rendering with background I/O, caches static-viewpoint orbit fields for millisecond GPU color-phase sweeps, reuses duplicate/reverse frames via lossless QOI caching, pipes raw BGRA directly to `ffmpeg` (`hevc_nvenc`), and optionally writes sequential PNGs. |
| `generators/generate_bulb_zoom_index.py` | Generates a 1200-frame, $C^\infty$-loopable JSON coordinate index along the Feigenbaum period-doubling bulb cascade (`animation/frames.json`). |
| `generators/generate_seahorse_minibrot_index.py` | Generates a 2120-frame loopable JSON index from the `0.92×` overview into an `8.29M×` Seahorse Valley Copper & Patina minibrot with a `+0.005/frame` color-phase sweep and reverse zoom-out (`animation/seahorse_minibrot_frames.json`). |
| `generators/generate_cardioid_cruise_index.py` | Generates a 2700-frame seamless 360° constant-speed shoreline cruise around the Mandelbrot exterior reef with 4 closed-loop Abyssal color-phase cycles (`animation/cardioid_cruise_frames.json`). |
| `generators/generate_misiurewicz_loop_index.py` | Generates a 720-frame mathematically exact, non-reversing Droste zoom loop centered on the real-axis Misiurewicz point $M_{5,2}$ (`animation/misiurewicz_loop_frames.json`). |
| `generators/generate_elephant_minibrot_index.py` | Generates a 2159-frame Sumi Ink deep dive from `800×` inside Elephant Valley to a `9.72B×` nested period-216 minibrot with continuous phase cycling, a forward+reverse hold sweep, and QOI-cached mirror zoom-out (`animation/elephant_minibrot_frames.json`). |
| `generators/generate_lightning_dive_index.py` | Generates a 2699-frame Distance Glow 128-bit double-double deep dive along the West Needle starburst corridor (`1e6× → 7.29e17×`, crossing the `double → DD` threshold at frame 505) into a period-125 golden lightning-corona minibrot (`animation/lightning_dive_frames.json`). |
| `generators/generate_julia_morph_index.py` | Generates an 1800-frame seamless 360° Electric Julia `c`-orbit morph around the Mandelbrot main cardioid boundary with blended arc-length pacing and `+3` closed-loop phase cycles (`animation/julia_morph_frames.json`). |
| `generators/generate_spiral_droste_index.py` | Generates a 900-frame mathematically exact spiraling Misiurewicz $M_{4,1}$ Droste loop (`27,480×` zoom + `+343.91°` clockwise corkscrew turn in linear Cosine IQ, `animation/spiral_droste_frames.json`). |
| `generators/generate_burning_ship_relight_index.py` | Generates a 1679-frame Greyscale Burning Ship Ghost Galleon approach + `12s` GPU `SampleField` 3D relighting spotlight hold (`360°` azimuth orbit + `9° ↔ 68°` elevation breath) + QOI pullback (`animation/burning_ship_relight_frames.json`). |
| `generators/generate_multibrot_4d_morph_index.py` | Generates a 2219-frame HSL Rainbow `z^6` 4D hyperplane slice morph from the 5-fold Pentagonal Multibrot through a period-8 minibrot crown into a 6-fold Rainbow Mandala Julia kaleidoscope + `360°` 3D spotlight + QOI 4D fold-back (`animation/multibrot_4d_morph_frames.json`). |
| `generators/generate_dd_palette_tour_index.py` | Generates a 7200-frame (`2:00` @ 60 fps) 128-bit DD `8.75e22x` Seahorse Filigree Rose All-10-Palette Grand Gallery Tour (`40,960` iters, `1` GPU `SampleField` capture + `7,199` cross-fade/relighting recolors, `animation/dd_palette_tour_frames.json`). |
| `build_arm64.bat` | Single-command build of `mandelbrot_app.exe` for arm64 (`sm_121`). |
| `build_x86-64.bat` | Single-command build of `mandelbrot_app.exe` for x86-64 (`sm_86`). |
| `build_anim_arm64.bat` | Single-command build of `mandel_anim.exe` for arm64 (`sm_121`). |
| `build_anim_x86-64.bat` | Single-command build of `mandel_anim.exe` for x86-64 (`sm_86`). |
| `tests/test_precision.cu` | Standalone CUDA precision & kernel regression harness (includes `mandel.cu` directly to verify GPU `dd` arithmetic, `cpow_*`, orbits, 3D normals, and render parity under `-O3`). |
| `tests/verify_math.py` | Zero-dependency 80-digit `decimal.Decimal` Python runner that drives `tests/test_precision.exe` across 134 golden math, deep-zoom DD, and kernel consistency checks. |
| `tests/build_tests_arm64.bat` / `x86-64.bat` | Single-command builds of `tests/test_precision.exe` for arm64 (`sm_121`) and x86-64 (`sm_86`). |
| `docs/4d_slice_diagram.svg` | Vector geometric diagram of the 4D $(z_0, c) \in \mathbb{C}^2$ hyperplane slice embedded in `README.md`. |
| `docs/4d_slice_progression.jpg` | 5-panel `z^6` progression (`s = 0.00 → 1.00`) rendered directly by `mandelbrot_app.exe` and embedded in `README.md`. |
| `LICENSE` | MIT License for Mandelbrot Explorer's source code, scripts, and documentation. |
| `animation/` | Untracked working directory (`.gitignore`) for generated JSON coordinate indices, sample keyframes, and rendered MP4 videos. |
| `mandel.rc` | Resource script: tells `rc.exe` to embed `mandel.ico` as the app icon (ID 1). |
| `mandel.ico` | The multi-size icon (256/48/32/16) embedded in the `.exe`. |
| `make_ico.ps1` | Rebuilds `mandel.ico` from `icon_512.png` (PowerShell/.NET, no external tools). |
| `icon_512.png` | The 512×512 master image the icon is downscaled from (a full-set render). |
| `mandelbrot_app.exe` | The output (rebuild to regenerate). |
| `third_party/imgui/` | Dear ImGui: immediate-mode UI + Win32 and D3D11 backends (see [DEPENDENCIES.md](DEPENDENCIES.md) to populate from upstream if omitted). |
| `third_party/stb/stb_image_write.h` | Single-header PNG writer used for Save PNG and sequential frame export (see [DEPENDENCIES.md](DEPENDENCIES.md)). |

### Where to start reading

1. **`mandel.h`** — smallest file; the `dd` type, the `View` struct, and `palette_color`
   will make the rest legible.
2. **`mandel.cu`** — the actual fractal. Two kernels, read top to bottom; it's the clearest
   statement of the algorithm.
3. **`main.cpp`** — start at `wWinMain` (the entry point, near the bottom) and follow the
   main loop: `launchRender` → `pollRender` → `renderFrame`. Then look at `zoomAt`/`panBy`
   for the camera, and the `WM_*` handlers for input.

## Notes and known quirks

- **DPI awareness** is set to Per-Monitor v2 at startup, so the window and the fractal
  don't get blurry-scaled on high-DPI displays.
- **GPU driver reset** is handled: if `Present` reports the device was removed/reset, the
  app exits cleanly with a message telling you to relaunch (the honest recovery for a
  driver reset, rather than trying to resurrect a half-dead device).
- **GPU compute capability**: the included `.bat` scripts target the two tested reference
  systems (`sm_86` on x86-64 Ampere and `sm_121` on arm64 Blackwell). On any other NVIDIA GPU,
  run `nvidia-smi --query-gpu=name,compute_cap --format=csv` and update `-arch=sm_XX` to match.
- **Portable GPU→display transfer**: the D3D11↔CUDA *interop* path is avoided on purpose (see
  above); the `cudaMalloc` + pinned `cudaMemcpy` + `UpdateSubresource` path works reliably on
  both x86-64 and arm64 Windows stacks.

## About the Misiurewicz Droste Loop

The [Droste effect](https://en.wikipedia.org/wiki/Droste_effect) (*mise en abyme*) is a recursive visual illusion in which an image contains a smaller copy of itself, which contains an even smaller copy, continuing infinitely — named after the classic Dutch Droste cocoa tin. In a video zoom, this creates an endless, hypnotic fall that never reverses and never reveals a seam.

A [Misiurewicz point](https://en.wikipedia.org/wiki/Misiurewicz_point) on the boundary of the Mandelbrot set is a parameter $c_0$ whose critical orbit ($z_0 = 0, z_{n+1} = z_n^2 + c_0$) is **strictly preperiodic**: after $k$ initial steps it lands on a repelling periodic cycle of period $p$ and stays there forever. By Tan Lei's theorem, the Mandelbrot set near $c_0$ is asymptotically self-similar under scaling and rotation by the cycle's complex multiplier $\lambda$.

`generators/generate_misiurewicz_loop_index.py` targets the real-axis band-merging point **$M_{5,2}$** ($c_0 \approx -1.4303576324513074 + 0i$, where $z_7 = z_5$). Because $c_0$ lies on the real axis, its multiplier $\lambda \approx -1.7214305298$ is purely real, so every even power $\lambda^{2n}$ scales with **exact $0^\circ$ rotation**. Zooming in by $\lambda^8 \approx 77.1109\times$ adds exactly $+16$ iterations to every exterior point; paired with linear coloring (`--linear --density 1.240079`), every pixel shifts by an exact integer palette cycle (`+1.0`), making the final frame match frame 1 in both geometry and color.

With camera rotation (`View.angle`), `generators/generate_spiral_droste_index.py` generalizes the same principle to the off-axis 3-armed crystalline spiral **$M_{4,1}$** ($c_0 \approx -0.101096363846 + 0.956286510809i$, where $z_5 = z_4$ and $\lambda \approx 1.328330 \thinspace e^{+i \thinspace 119.553^\circ}$). Because $36 \times 119.553^\circ \equiv -16.088^\circ \pmod{360^\circ}$, zooming in by $|\lambda|^{36} \approx 27{,}480\times$ while rolling the camera by $+343.912^\circ$ (`1` full clockwise turn) aligns every arm, 3D highlight, and linear Cosine (IQ) color contour (`+4` exact cycles at `--density 2.204586`) back onto frame 1 with zero seam.

## About the 4D Hyperplane Slice

At first glance, a **Mandelbrot / Multibrot set** and a **Julia set** feel like completely different pictures: one scans the constant $c$ while always starting at $z_0 = 0$, and the other freezes $c = c_{\ast}$ while scanning the starting point $z_0$. In reality, both are **perpendicular 2D cross-sections of the exact same 4-dimensional fractal** living in $\mathbb{C}^2 \cong \mathbb{R}^4$:

$$
\mathcal{F}_d = \left\lbrace (z_0, c) \in \mathbb{C}^2 \colon z_{n+1} = z_n^d + c \text{ remains bounded as } n \to \infty \right\rbrace
$$

- Slicing $\mathcal{F}_d$ along the horizontal 2D plane $z_0 = 0$ gives the **parameter plane** (Mandelbrot / Multibrot / Tricorn / Burning Ship).
- Slicing $\mathcal{F}_d$ along the vertical 2D plane $c = c_{\ast}$ gives the **dynamical plane** (the Julia set for $c_{\ast}$).
- The two perpendicular planes intersect at a single shared point in $\mathbb{C}^2$: the **critical point** $(z_0, c) = (0, c_{\ast})$.

![4D hyperplane slice geometry in C^2](docs/4d_slice_diagram.svg)

### Pivot-anchored 4D slicing (`julia_blend` $s \in [0, 1]$)

Instead of fading two unrelated renders together in image space, `mandel.cu` physically **tilts the 2D viewing hyperplane through 4D $(z_0, c)$ space** around that shared intersection $(0, c_{\ast})$. For any screen coordinate $p \in \mathbb{C}$ and blend parameter $s \in [0, 1]$, we place the critical pivot at $p_{\text{pivot}} = (1 - s) c_{\ast}$ and map each pixel to:

$$
\Delta = p - (1 - s) c_{\ast}, \qquad z_0(p) = s \Delta, \qquad c(p) = c_{\ast} + (1 - s) \Delta
$$

Notice how cleanly both endpoints fall out with zero discontinuity:

- **$s = 0$ (parameter plane):** $p_{\text{pivot}} = c_{\ast}$, so $\Delta = p - c_{\ast}$, giving $z_0 = 0$ and $c = p$ — the exact Multibrot plane, already centered on $c_{\ast}$ if your camera sits at $p_{\text{pivot}}$.
- **$s = 1$ (Julia plane):** $p_{\text{pivot}} = 0$, so $\Delta = p$, giving $z_0 = p$ and $c = c_{\ast}$ — the exact Julia set for $c_{\ast}$, centered at the origin.
- **$0 < s < 1$ (oblique 4D slice):** a diagonal 2D complex plane cutting through $\mathbb{C}^2$ that stays anchored on $(0, c_{\ast})$ at screen center (in the interactive HUD, dragging **`4D slice`** automatically slides the camera center along $(1 - s) c_{\ast}$ so the fractal morphs in place instead of flying off-screen).

### Exact analytical 3D normals on every 4D slice

Because $z_0(p)$ and $c(p)$ are both linear functions of the screen pixel $p$, the chain rule gives the exact derivative with respect to screen position on every intermediate 4D slice:

$$
\frac{\partial z_0}{\partial p} = s, \qquad \frac{\partial c}{\partial p} = 1 - s, \qquad \frac{\partial z_{n+1}}{\partial p} = d z_n^{d-1} \frac{\partial z_n}{\partial p} + (1 - s)
$$

(with the equivalent $2 \times 2$ real Jacobian for the non-holomorphic Tricorn and Burning Ship formulas, and full 128-bit double-double support when zoomed past `width < 5e-11`). That means 3D normal-mapped lighting and Distance Glow remain analytically exact across the entire 4D transition — no finite-difference stepping or shimmering artifacts.

### Why `z^6` morphs from 5-fold to 6-fold symmetry

`generators/generate_multibrot_4d_morph_index.py` uses exponent $d = 6$ on both ends of the morph because higher powers make the 4D topology shift unmistakable:

- **5-fold parameter plane ($s = 0$):** Rotating $c \mapsto e^{2\pi i/(d-1)} c$ conjugates the entire orbit $z_n \mapsto e^{2\pi i/(d-1)} z_n$, giving the $z^6 + c$ Multibrot exact **$(d - 1) = 5$-fold** pentagonal symmetry.
- **6-fold Julia plane ($s = 1$):** Rotating $z_0 \mapsto e^{2\pi i/d} z_0$ leaves $z_1 = z_0^d + c_{\ast}$ strictly invariant, giving its Julia set exact **$d = 6$-fold** hexagonal mandala symmetry.
- **Why the bloom accelerates near $s \in [0.75, 1.00]$:** After the first step, $z_1 = (s \Delta)^6 + c_{\ast} + (1 - s) \Delta$. Because the sixth power $|s \Delta|^6$ stays tiny compared to the linear $(1 - s) \Delta$ term whenever $|s \Delta| < 1$, the slice looks mostly Multibrot-like through small $s$, then dramatically fractures and blooms into 6-fold petals once $s$ crosses `~0.75` at near full view width. To pace that transformation evenly to the eye, Act 2 sweeps $s = 1 - (1 - u)^{2.6}$ while keeping the 4D pivot locked on the period-8 pentagonal minibrot (`+0.737140 + 0.371200i`) during the early expansion before gliding onto the 6-fold stained-glass mandala constant (`+0.750540 + 0.363390i`).

![z^6 4D hyperplane slice progression from 5-fold Multibrot to 6-fold Julia mandala](docs/4d_slice_progression.jpg)

*Direct renders from `mandelbrot_app.exe` (`--formula mandelbrot --power 6 --palette 0 --density 1.20 --3d --aa`) anchored at $c_{\ast} = 0.750540 + 0.363390i$ showing the 5-fold Multibrot (`s = 0.00`) fracturing across intermediate 4D slices (`s = 0.72, 0.88, 0.96`) into the 6-fold Rainbow Mandala Julia (`s = 1.00`).*

## Ideas for later

- **3D IFS iterators & raymarched 3D fractals:** 3D Iterated Function Systems (IFS), Mandelbulb,
  Mandelbox, and Quaternion Julia sets rendered via GPU sphere-tracing / distance estimation
  with free 3D camera orbit and directional lighting.
- **Perturbation theory & series approximation:** extend zoom depth far beyond the `~1e-30`
  double-double precision ceiling by computing one arbitrary-precision reference orbit on the
  CPU and perturbing neighboring pixels in FP64/float on the GPU.
- **Root-finding & rational fractal families:** Newton, Nova, Phoenix, and Magnet maps (coloring
  by converged root basin + convergence speed) alongside continuous / fractional Multibrot
  exponents (`z^d + c` for real `d`) and animated Julia `c`-path morphs.
- **In-HUD arbitrary-resolution export:** choose a custom export resolution directly from the
  Save PNG dialog (headless `--save --size WxH` already supports arbitrary sizes).

## License

This project is licensed under the [MIT License](LICENSE). Third-party dependencies fetched
separately per [DEPENDENCIES.md](DEPENDENCIES.md) (Dear ImGui, `stb_image_write.h`, and optional
`ffmpeg`) remain subject to their own upstream licenses.
