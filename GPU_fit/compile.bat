@echo off
REM  compile.bat — Build CUDA DLLs for SiLM Toolkit
REM  Double-click to run. Window stays open.
REM  Builds: silm_gauss_fit.dll, gaussfit_Nbg.dll, silm_lse_zrange.dll, gmm_align.dll


if not defined _INNER (
    set _INNER=1
    cmd /k call "%~f0" %*
    exit /b
)

cd /d "%~dp0"
echo.
echo ====================================================
echo   SiLM CUDA DLL Builder
echo ====================================================
echo   Working directory: %CD%
echo.

REM === Step 1: Find cl.exe ===
echo [Step 1] Looking for C++ compiler...
where cl.exe >nul 2>&1 && goto FOUND_CL
if exist "C:\Program Files\Microsoft Visual Studio\2026\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2026\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2026\Professional\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2026\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2026\Enterprise\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2026\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2026\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2026\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2025\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2025\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2025\Professional\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2025\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2025\Enterprise\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2025\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2025\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2025\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && goto CHECK_CL
echo   [ERROR] Visual Studio with C++ NOT FOUND.
echo   Install: https://visualstudio.microsoft.com/downloads/
echo   Check "Desktop development with C++" during install.
goto END
:CHECK_CL
where cl.exe >nul 2>&1
if errorlevel 1 echo   [ERROR] cl.exe not available. && goto END
:FOUND_CL
echo   [OK] cl.exe ready
echo.

REM === Step 2: Find nvcc ===
echo [Step 2] Looking for CUDA compiler...
where nvcc >nul 2>&1 && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin;%PATH%" && goto FOUND_NVCC
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\nvcc.exe" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin;%PATH%" && goto FOUND_NVCC
echo   [ERROR] CUDA Toolkit NOT FOUND.
echo   Download: https://developer.nvidia.com/cuda-downloads
goto END
:FOUND_NVCC
echo   [OK] nvcc found
echo.
nvcc --version
echo.

REM === Step 3: Show info ===
echo [Step 3] Version check:
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>nul
nvidia-smi 2>nul | findstr /i "CUDA Version"
echo.
echo   NOTE: DLLs require target machine driver to support
echo   this CUDA version. "error code 35" = update driver.
echo.

REM === Step 4: Test supported architectures ===
echo [Step 4] Testing GPU architectures...
echo.

echo __global__ void _t(){} > "%TEMP%\_silm_test.cu"

set "G50="
set "G52="
set "G60="
set "G61="
set "G70="
set "G75="
set "G80="
set "G86="
set "G89="
set "G90="
set "G100="
set "G120="

nvcc -c -gencode arch=compute_50,code=sm_50 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G50=-gencode arch=compute_50,code=sm_50"
if defined G50 (echo   [OK] sm_50  Maxwell   GTX 900) else (echo   [ - ] sm_50  Maxwell   - not supported)

nvcc -c -gencode arch=compute_52,code=sm_52 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G52=-gencode arch=compute_52,code=sm_52"
if defined G52 (echo   [OK] sm_52  Maxwell   GTX 980) else (echo   [ - ] sm_52  Maxwell   - not supported)

nvcc -c -gencode arch=compute_60,code=sm_60 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G60=-gencode arch=compute_60,code=sm_60"
if defined G60 (echo   [OK] sm_60  Pascal    P100) else (echo   [ - ] sm_60  Pascal    - not supported)

nvcc -c -gencode arch=compute_61,code=sm_61 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G61=-gencode arch=compute_61,code=sm_61"
if defined G61 (echo   [OK] sm_61  Pascal    GTX 1060-1080) else (echo   [ - ] sm_61  Pascal    - not supported)

nvcc -c -gencode arch=compute_70,code=sm_70 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G70=-gencode arch=compute_70,code=sm_70"
if defined G70 (echo   [OK] sm_70  Volta     V100) else (echo   [ - ] sm_70  Volta     - not supported)

nvcc -c -gencode arch=compute_75,code=sm_75 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G75=-gencode arch=compute_75,code=sm_75"
if defined G75 (echo   [OK] sm_75  Turing    RTX 2060-2080) else (echo   [ - ] sm_75  Turing    - not supported)

nvcc -c -gencode arch=compute_80,code=sm_80 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G80=-gencode arch=compute_80,code=sm_80"
if defined G80 (echo   [OK] sm_80  Ampere    A100) else (echo   [ - ] sm_80  Ampere    - not supported)

nvcc -c -gencode arch=compute_86,code=sm_86 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G86=-gencode arch=compute_86,code=sm_86"
if defined G86 (echo   [OK] sm_86  Ampere    RTX 3060-3090) else (echo   [ - ] sm_86  Ampere    - not supported)

nvcc -c -gencode arch=compute_89,code=sm_89 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G89=-gencode arch=compute_89,code=sm_89"
if defined G89 (echo   [OK] sm_89  Ada       RTX 4060-4090) else (echo   [ - ] sm_89  Ada       - not supported)

nvcc -c -gencode arch=compute_90,code=sm_90 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G90=-gencode arch=compute_90,code=sm_90"
if defined G90 (echo   [OK] sm_90  Hopper    H100) else (echo   [ - ] sm_90  Hopper    - not supported)

nvcc -c -gencode arch=compute_100,code=sm_100 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G100=-gencode arch=compute_100,code=sm_100"
if defined G100 (echo   [OK] sm_100 Blackwell B200) else (echo   [ - ] sm_100 Blackwell - not supported)

nvcc -c -gencode arch=compute_120,code=sm_120 "%TEMP%\_silm_test.cu" -o "%TEMP%\_t.obj" >nul 2>&1
if not errorlevel 1 set "G120=-gencode arch=compute_120,code=sm_120"
if defined G120 (echo   [OK] sm_120 Blackwell RTX 5060-5090) else (echo   [ - ] sm_120 Blackwell - not supported)

del "%TEMP%\_silm_test.cu" "%TEMP%\_t.obj" 2>nul
echo.

REM Combine supported architectures
set "GENC=%G50% %G52% %G60% %G61% %G70% %G75% %G80% %G86% %G89% %G90% %G100% %G120%"

REM Also embed PTX for the newest supported architecture, so the DLLs can be
REM JIT-compiled by the driver on GPUs newer than this CUDA Toolkit knows.
set "PTX="
if defined G50  set "PTX=-gencode arch=compute_50,code=compute_50"
if defined G52  set "PTX=-gencode arch=compute_52,code=compute_52"
if defined G60  set "PTX=-gencode arch=compute_60,code=compute_60"
if defined G61  set "PTX=-gencode arch=compute_61,code=compute_61"
if defined G70  set "PTX=-gencode arch=compute_70,code=compute_70"
if defined G75  set "PTX=-gencode arch=compute_75,code=compute_75"
if defined G80  set "PTX=-gencode arch=compute_80,code=compute_80"
if defined G86  set "PTX=-gencode arch=compute_86,code=compute_86"
if defined G89  set "PTX=-gencode arch=compute_89,code=compute_89"
if defined G90  set "PTX=-gencode arch=compute_90,code=compute_90"
if defined G100 set "PTX=-gencode arch=compute_100,code=compute_100"
if defined G120 set "PTX=-gencode arch=compute_120,code=compute_120"
set "GENC=%GENC% %PTX%"

REM Trim leading spaces
if "%GENC: =%"=="" (
    echo   [ERROR] No GPU architectures supported!
    echo   Your CUDA Toolkit may be too old or broken.
    goto END
)

REM === Step 5: Compile ===
echo [Step 5] Compiling DLLs...
echo.

set NF=-O3 --shared --compiler-options /MD

echo   [1/4] silm_gauss_fit.dll ...
nvcc %NF% %GENC% -o silm_gauss_fit.dll silm_gauss_fit.cu
if errorlevel 1 (
    echo   [FAILED] See error above.
    goto END
)
echo   [OK]
echo.

echo   [2/4] gaussfit_Nbg.dll ...
nvcc %NF% %GENC% -o gaussfit_Nbg.dll gaussfit_Nbg.cu
if errorlevel 1 (
    echo   [FAILED] See error above.
    goto END
)
echo   [OK]
echo.

echo   [3/4] silm_lse_zrange.dll ...
nvcc %NF% %GENC% -o silm_lse_zrange.dll silm_lse_zrange.cu
if errorlevel 1 (
    echo   [FAILED] See error above.
    goto END
)
echo   [OK]
echo.

echo   [4/4] gmm_align.dll ...
nvcc %NF% %GENC% -o gmm_align.dll gmm_align.cu
if errorlevel 1 (
    echo   [FAILED] See error above.
    goto END
)
echo   [OK]
echo.

echo ====================================================
echo   SUCCESS - All 4 DLLs built!
echo ====================================================
echo.
dir /b *.dll 2>nul
echo.
echo   Copy these DLLs next to the Python scripts.
echo   (gmm_align.dll is used by multi_fov_align_gmm.py)
echo ====================================================

:END
echo.
