# Dependencies

This document lists everything required to build and run **Mandelbrot Explorer** (`mandelbrot_app.exe`) and its headless batch animation renderer (`mandel_anim.exe`) on Windows, including the native toolchain, third-party C/C++ libraries, and optional workflow tools.

Because both executables link statically against the Microsoft C Runtime (`/MT`) and CUDA Runtime (`-cudart static`), **end users running pre-built `.exe` binaries only need an NVIDIA GPU driver** (plus optional `ffmpeg` on `PATH` for direct MP4 encoding).

---

## 1. Build Toolchain Prerequisites

Building from source uses single-invocation `.bat` scripts (no CMake or Visual Studio solution files). You need the following three Windows toolchains installed:

### NVIDIA CUDA Toolkit
* **Source**: [https://developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)
* **Tested version**: `v13.5` (earlier or later CUDA toolkits also work as long as they support your GPU's compute capability and your installed MSVC version)
* **Provides**: `nvcc.exe`, CUDA device/runtime headers, and static runtime library (`cudart_static.lib` under `lib\x64` or `lib\arm64`).

### Microsoft Visual Studio / Build Tools for Visual Studio (MSVC)
* **Source**: [https://visualstudio.microsoft.com/downloads/](https://visualstudio.microsoft.com/downloads/) (Visual Studio 2022 Community or Build Tools for Visual Studio 2022)
* **Tested version**: MSVC `14.44.35207`
* **Required components**:
  * **Desktop development with C++** workload (provides `cl.exe`, `link.exe`, and the static CRT libraries for `/MT`).
  * For Windows on Arm (`arm64`) builds, also include the **MSVC ARM64 build tools** component (`bin\Hostarm64\arm64`).
  * For `x86-64` builds, use the `x64` host/target tools (`bin\Hostx64\x64`).

### Windows 10 / 11 SDK
* **Source**: Installed automatically with the Visual Studio "Desktop development with C++" workload, or standalone from [https://developer.microsoft.com/windows/downloads/windows-sdk/](https://developer.microsoft.com/windows/downloads/windows-sdk/)
* **Tested version**: `10.0.26100.0` (any recent Windows 10/11 SDK works)
* **Provides**:
  * Headers and import libraries for Direct3D 11, DXGI, D3DCompiler, and Win32 (`d3d11`, `dxgi`, `d3dcompiler`, `user32`, `gdi32`, `ole32`) — required by `mandelbrot_app.exe`.
  * Resource compiler `rc.exe` (`bin\<version>\<arch>\rc.exe`) — **optional**; compiles `mandel.rc` + `mandel.ico` into `mandel.res` to embed the custom taskbar/title-bar icon. If `rc.exe` is not found, the build script skips it and still builds a working `.exe`.

---

## 2. Third-Party C/C++ Libraries (`third_party/`)

The build scripts expect two permissive, open-source C/C++ libraries under `third_party/`. If you cloned a repository snapshot that omits `third_party/` (to avoid redistributing third-party source trees), fetch them directly from their upstream repositories as shown below.

### Dear ImGui *(required for `mandelbrot_app.exe` only)*
* **Source**: [https://github.com/ocornut/imgui](https://github.com/ocornut/imgui)
* **Tested version**: `v1.93.1`
* **License**: MIT License
* **Usage**: Immediate-mode HUD overlay (sliders, palette picker, coordinate inputs, and DirectX 11 / Win32 backends). Not needed to build `mandel_anim.exe`.
* **Expected location**: `third_party/imgui/`
  * Compiled sources: `imgui.cpp`, `imgui_demo.cpp`, `imgui_draw.cpp`, `imgui_tables.cpp`, `imgui_widgets.cpp`, `backends/imgui_impl_win32.cpp`, `backends/imgui_impl_dx11.cpp` (plus their accompanying headers).

### stb_image_write.h *(required for PNG export in both apps)*
* **Source**: [https://github.com/nothings/stb](https://github.com/nothings/stb) (`stb_image_write.h`)
* **Tested version**: `v1.19`
* **License**: Dual-licensed — Public Domain (Unlicense) or MIT License
* **Usage**: Single-header PNG encoder used by `mandelbrot_app.exe` (Save PNG and headless `--save`) and `mandel_anim.exe` (`--frames-dir`).
* **Expected location**: `third_party/stb/stb_image_write.h`

### Populating `third_party/` from upstream (PowerShell)

If `third_party/` is not included in your checkout, run the following from this directory:

```powershell
# 1. Dear ImGui (tested with v1.93.1)
git clone --depth 1 --branch v1.93.1 https://github.com/ocornut/imgui.git third_party\imgui

# 2. stb_image_write.h (single header from nothings/stb)
New-Item -ItemType Directory -Force -Path third_party\stb | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h" `
    -OutFile "third_party\stb\stb_image_write.h"
```

---

## 3. Optional Runtime & Workflow Dependencies

### NVIDIA GPU Driver *(required at runtime)*
* Any current NVIDIA GeForce / RTX / Workstation Windows driver compatible with the CUDA toolkit version used to build the executables.

### FFmpeg with NVENC *(optional — required for direct MP4 animation output)*
* **Source**: [https://ffmpeg.org/](https://ffmpeg.org/) (on Windows, e.g. `winget install Gyan.FFmpeg`)
* **License**: LGPL v2.1+ / GPL v2+ (depending on build configuration)
* **Requirement**: An `ffmpeg` binary on `PATH` compiled with NVIDIA NVENC (`hevc_nvenc`) support (verify via `ffmpeg -hide_banner -encoders | Select-String nvenc`).
* **Usage**: Invoked via stdin pipe by `mandel_anim.exe --mp4` to hardware-encode raw BGRA frames directly into HEVC MP4 videos. Also provides `ffplay` for seamless loop playback checks. Not required for `mandelbrot_app.exe` or exporting PNG sequences via `mandel_anim.exe --frames-dir`.

### Python 3 *(optional — coordinate index generators)*
* **Source**: [https://www.python.org/](https://www.python.org/)
* **Requirement**: Python 3.10+ (standard library only — no third-party `pip` packages needed).
* **Usage**: Runs `generate_bulb_zoom_index.py` and `generate_seahorse_minibrot_index.py` to generate reusable JSON coordinate indices for `mandel_anim.exe`.

### Windows PowerShell / .NET *(built into Windows)*
* **Usage**: Only needed if you regenerate `mandel.ico` from `icon_512.png` using `make_ico.ps1`.

---

## 4. Tested Reference Environments

All components above have been built and verified on two Windows 11 reference systems:

| Reference System | Architecture | GPU & Compute Capability | Toolchain |
| --- | --- | --- | --- |
| **x86-64 / Ampere host** | Windows 11 `x86-64` | NVIDIA GeForce RTX 3050 Ti Laptop GPU (`8.6` / `sm_86`) | CUDA `13.5`, MSVC `14.44`, Windows SDK `10.0.26100.0` |
| **ARM64 / Blackwell host** | Windows 11 `arm64` | NVIDIA RTX Spark N1X (`12.1` / `sm_121`) | CUDA `13.5`, MSVC `14.44`, Windows SDK `10.0.26100.0` |

Both Dear ImGui (Win32 + D3D11 backends) and `stb_image_write.h` are architecture-neutral C/C++ sources and build identically across `x86-64` and `arm64`. For security, verify upstream tags or file checksums when downloading third-party libraries directly from GitHub.
