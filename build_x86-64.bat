@echo off
setlocal
pushd "%~dp0"

:: Mandelbrot Explorer -- build the self-contained x86-64 app for Ampere (8.6).
:: Single nvcc invocation compiles main.cpp + mandel.cu + ImGui and links
:: against the static CRT + static cudart, so the exe needs only the driver.
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "NVCC_PATH=%CUDA_PATH%\bin"
if not defined MSVC_PATH set "MSVC_PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"
set "CUDA_LIB_PATH=%CUDA_PATH%\lib\x64"
if not defined RC_EXE set "RC_EXE=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\rc.exe"

:: ---------------------------------------------------------------------------
:: Preflight prerequisite checks (toolchain + third_party sources)
:: ---------------------------------------------------------------------------
set "MISSING="
set "IMGUI_MISSING="

if not exist "%NVCC_PATH%\nvcc.exe" (
    echo [MISSING] CUDA compiler ^(nvcc.exe^) not found at: "%NVCC_PATH%\nvcc.exe"
    echo           Install the NVIDIA CUDA Toolkit or update CUDA_PATH at the top of this script.
    set "MISSING=1"
)
if not exist "%CUDA_LIB_PATH%\cudart_static.lib" (
    echo [MISSING] CUDA static runtime library not found at: "%CUDA_LIB_PATH%\cudart_static.lib"
    echo           Check that CUDA_PATH points to an installation with x64 CUDA libraries.
    set "MISSING=1"
)
if not exist "%MSVC_PATH%\cl.exe" (
    echo [MISSING] MSVC C++ compiler ^(cl.exe^) not found at: "%MSVC_PATH%\cl.exe"
    echo           Install Visual Studio 2022 / Build Tools ^(Desktop development with C++^) or update MSVC_PATH.
    set "MISSING=1"
)

if not exist "third_party\imgui\" (
    echo [MISSING] Dear ImGui not found at: "third_party\imgui\"
    set "IMGUI_MISSING=1"
    set "MISSING=1"
) else (
    for %%F in (
        third_party\imgui\imgui.h
        third_party\imgui\imgui.cpp
        third_party\imgui\imgui_demo.cpp
        third_party\imgui\imgui_draw.cpp
        third_party\imgui\imgui_tables.cpp
        third_party\imgui\imgui_widgets.cpp
        third_party\imgui\backends\imgui_impl_win32.cpp
        third_party\imgui\backends\imgui_impl_dx11.cpp
    ) do (
        if not exist "%%F" (
            echo [MISSING] Dear ImGui file not found: "%%F"
            set "IMGUI_MISSING=1"
            set "MISSING=1"
        )
    )
)
if defined IMGUI_MISSING (
    echo           Dear ImGui is not bundled in public checkouts; populate third_party\imgui\ per DEPENDENCIES.md.
)

if not exist "third_party\stb\stb_image_write.h" (
    echo [MISSING] stb_image_write.h not found at: "third_party\stb\stb_image_write.h"
    echo           stb_image_write.h is not bundled in public checkouts; populate third_party\stb\ per DEPENDENCIES.md.
    set "MISSING=1"
)

if defined MISSING (
    echo.
    echo ============================================================================
    echo  Cannot build mandelbrot_app.exe -- missing prerequisite^(s^) listed above.
    echo.
    echo  Please review the documentation before building:
    echo    * DEPENDENCIES.md -- installing CUDA, MSVC, Windows SDK, and fetching
    echo                         third_party\ ^(Dear ImGui + stb_image_write.h^).
    echo    * README.md       -- adapting CUDA_PATH, MSVC_PATH, and -arch=sm_XX
    echo                         in this script to match your machine and GPU.
    echo ============================================================================
    popd
    exit /b 1
)

set "PATH=%NVCC_PATH%;%MSVC_PATH%;%PATH%"
set "LIB=%CUDA_LIB_PATH%;%LIB%"

:: Compile the icon resource (mandel.rc -> mandel.res) with the SDK's rc.exe,
:: so the .exe carries its own Mandelbrot icon in the title bar / taskbar.
set "RES_FILE="
if exist "%RC_EXE%" (
    "%RC_EXE%" /nologo /fo mandel.res mandel.rc
    if errorlevel 1 (
        echo Resource compile failed.
        popd
        exit /b 1
    )
    set "RES_FILE=mandel.res"
) else (
    echo Note: rc.exe not found at "%RC_EXE%" -- building without the custom icon ^(optional; see DEPENDENCIES.md^).
)

echo Building mandelbrot_app.exe (x86-64, Ampere sm_86, static CRT + static cudart)...
"%NVCC_PATH%\nvcc" -O3 -arch=sm_86 -Xcompiler /MT -cudart static ^
    -Ithird_party\imgui ^
    main.cpp mandel.cu %RES_FILE% ^
    third_party\imgui\imgui.cpp ^
    third_party\imgui\imgui_demo.cpp ^
    third_party\imgui\imgui_draw.cpp ^
    third_party\imgui\imgui_tables.cpp ^
    third_party\imgui\imgui_widgets.cpp ^
    third_party\imgui\backends\imgui_impl_win32.cpp ^
    third_party\imgui\backends\imgui_impl_dx11.cpp ^
    -o mandelbrot_app.exe ^
    -ld3d11 -ldxgi -ld3dcompiler -luser32 -lgdi32 -lole32

set "BUILD_RC=%ERRORLEVEL%"
if %BUILD_RC% EQU 0 (
    echo Build successful.
) else (
    echo Build failed with error code %BUILD_RC%.
    echo See README.md and DEPENDENCIES.md for toolchain paths and -arch=sm_XX configuration.
)
popd
exit /b %BUILD_RC%
