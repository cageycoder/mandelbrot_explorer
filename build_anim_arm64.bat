@echo off
setlocal
pushd "%~dp0"

:: Build mandel_anim.exe -- headless CUDA batch animation renderer for arm64 (Blackwell sm_121).
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "NVCC_PATH=%CUDA_PATH%\bin"
if not defined MSVC_PATH set "MSVC_PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostarm64\arm64"
set "CUDA_LIB_PATH=%CUDA_PATH%\lib\arm64"

:: ---------------------------------------------------------------------------
:: Preflight prerequisite checks (toolchain + third_party\stb)
:: ---------------------------------------------------------------------------
set "MISSING="

if not exist "%NVCC_PATH%\nvcc.exe" (
    echo [MISSING] CUDA compiler ^(nvcc.exe^) not found at: "%NVCC_PATH%\nvcc.exe"
    echo           Install the NVIDIA CUDA Toolkit or update CUDA_PATH at the top of this script.
    set "MISSING=1"
)
if not exist "%CUDA_LIB_PATH%\cudart_static.lib" (
    echo [MISSING] CUDA static runtime library not found at: "%CUDA_LIB_PATH%\cudart_static.lib"
    echo           Check that CUDA_PATH points to an installation with ARM64 CUDA libraries.
    set "MISSING=1"
)
if not exist "%MSVC_PATH%\cl.exe" (
    echo [MISSING] MSVC C++ compiler ^(cl.exe^) not found at: "%MSVC_PATH%\cl.exe"
    echo           Install Visual Studio 2022 / Build Tools ^(C++ + ARM64 build tools^) or update MSVC_PATH.
    set "MISSING=1"
)
if not exist "third_party\stb\stb_image_write.h" (
    echo [MISSING] stb_image_write.h not found at: "third_party\stb\stb_image_write.h"
    echo           stb_image_write.h is not bundled in public checkouts; populate third_party\stb\ per DEPENDENCIES.md.
    set "MISSING=1"
)

if defined MISSING (
    echo.
    echo ============================================================================
    echo  Cannot build mandel_anim.exe -- missing prerequisite^(s^) listed above.
    echo.
    echo  Please review the documentation before building:
    echo    * DEPENDENCIES.md -- installing CUDA, MSVC, and fetching
    echo                         third_party\stb\stb_image_write.h.
    echo    * README.md       -- adapting CUDA_PATH, MSVC_PATH, and -arch=sm_XX
    echo                         in this script to match your machine and GPU.
    echo ============================================================================
    popd
    exit /b 1
)

set "PATH=%NVCC_PATH%;%MSVC_PATH%;%PATH%"
set "LIB=%CUDA_LIB_PATH%;%LIB%"

echo Building mandel_anim.exe (arm64, Blackwell sm_121, static CRT + static cudart)...
"%NVCC_PATH%\nvcc" -O3 -arch=sm_121 -Xcompiler /MT -cudart static ^
    mandel_anim.cpp mandel.cu -o mandel_anim.exe

set "BUILD_RC=%ERRORLEVEL%"
if %BUILD_RC% EQU 0 (
    echo Build successful.
) else (
    echo Build failed with error code %BUILD_RC%.
    echo See README.md and DEPENDENCIES.md for toolchain paths and -arch=sm_XX configuration.
)
popd
exit /b %BUILD_RC%
