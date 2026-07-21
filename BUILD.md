# Building the CUDA DLLs

This guide covers how to compile the four CUDA shared libraries required by the SiLM toolkit.

> **Note:** All CUDA source files and build scripts are in the `GPU_fit/` subdirectory. Run all build commands from within `GPU_fit/`. After building, the Python scripts in the parent directory (`silm_pipeline.py` and `multi_fov_align.py`) will automatically find the DLLs here.

## Overview

| Library | Source | Function | Exported Symbol |
|---------|--------|----------|-----------------|
| `silm_gauss_fit.dll` | `silm_gauss_fit.cu` | 2D Gaussian MLE fitting (x, y, N, bg, σx, σy) | `gaussfit_mle_sigmaxy` |
| `gaussfit_Nbg.dll` | `gaussfit_Nbg.cu` | Fixed-position N/bg Poisson MLE fitting | `fit_Nbg_cuda` |
| `silm_lse_zrange.dll` | `silm_lse_zrange.cu` | SiLM z-axis lse with multi-start LM | `pysilmfitz`, `addone` |
| `gmm_align.dll` | `gmm_align.cu` | GMM point-cloud multi-FOV registration | `gmm_align_cuda` |

## Prerequisites

### 1. NVIDIA GPU

Any CUDA-capable GPU with Compute Capability 6.0+ (Pascal or newer).

Common GPUs and their Compute Capabilities:

| GPU | Compute Capability | `sm_` flag |
|-----|-------------------|------------|
| GTX 1060/1070/1080 | 6.1 | `sm_61` |
| RTX 2060/2070/2080 | 7.5 | `sm_75` |
| RTX 3060/3070/3080/3090 | 8.6 | `sm_86` |
| RTX 4060/4070/4080/4090 | 8.9 | `sm_89` |
| A100 | 8.0 | `sm_80` |
| H100 | 9.0 | `sm_90` |

To check your GPU:
```bash
nvidia-smi
# or
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

### 2. CUDA Toolkit

**Version:** 11.0 or later (12.x recommended)

**Download:** https://developer.nvidia.com/cuda-downloads

**Verify installation:**
```bash
nvcc --version
# Should output something like: Cuda compilation tools, release 12.4, V12.4.131
```

### 3. C++ Compiler

| Platform | Compiler | Notes |
|----------|----------|-------|
| **Windows** | Visual Studio 2019/2022 Build Tools | CUDA on Windows requires MSVC. Install "Desktop development with C++" workload. |
| **Linux** | GCC 9+ | Usually pre-installed. Install via `sudo apt install build-essential` |

**Important (Windows):** Run the build commands from a **"x64 Native Tools Command Prompt for VS"** or a terminal where `cl.exe` is in PATH. The easiest way:
1. Open Start Menu → search for **"x64 Native Tools Command Prompt"**
2. Navigate to the project directory
3. Run the build command

---

## Build Instructions

### Option A: Quick Build (Windows — `compile.bat`)

```cmd
compile.bat
```

> **Note (PowerShell):** If using PowerShell, run `.\compile.bat` instead of `compile.bat`.

Auto-detects your GPU architecture. To force a specific architecture:
```cmd
compile.bat sm_86
```

### Option B: Quick Build (Linux — `make`)

```bash
make
```

Specify architectures:
```bash
make SMS="75 86 89"
```

Run a quick GPU test:
```bash
make test
```

### Option C: CMake (Cross-platform)

```bash
mkdir build && cd build

# Auto-detect GPU architecture
cmake .. -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build . --config Release

# Or specify manually
cmake .. -DCMAKE_CUDA_ARCHITECTURES="75;86;89"
cmake --build . --config Release
```

### Option D: Manual `nvcc` Commands

If you prefer to run `nvcc` directly:

**Windows:**
```cmd
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o silm_gauss_fit.dll silm_gauss_fit.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o gaussfit_Nbg.dll gaussfit_Nbg.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o silm_lse_zrange.dll silm_lse_zrange.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o gmm_align.dll gmm_align.cu
```

**Linux:**
```bash
nvcc -O3 --shared --compiler-options '-fPIC' -gencode arch=compute_86,code=sm_86 -o silm_gauss_fit.so silm_gauss_fit.cu
nvcc -O3 --shared --compiler-options '-fPIC' -gencode arch=compute_86,code=sm_86 -o gaussfit_Nbg.so gaussfit_Nbg.cu
nvcc -O3 --shared --compiler-options '-fPIC' -gencode arch=compute_86,code=sm_86 -o silm_lse_zrange.so silm_lse_zrange.cu
nvcc -O3 --shared --compiler-options '-fPIC' -gencode arch=compute_86,code=sm_86 -o gmm_align.so gmm_align.cu
```

Replace `sm_86` with your GPU's compute capability.

### Multi-architecture Build

To build a single DLL that runs on multiple GPU generations:
```cmd
nvcc -O3 --shared --compiler-options /MD ^
    -gencode arch=compute_60,code=sm_60 ^
    -gencode arch=compute_70,code=sm_70 ^
    -gencode arch=compute_75,code=sm_75 ^
    -gencode arch=compute_80,code=sm_80 ^
    -gencode arch=compute_86,code=sm_86 ^
    -gencode arch=compute_89,code=sm_89 ^
    -o silm_gauss_fit.dll silm_gauss_fit.cu
```

This increases file size but ensures compatibility across GPUs.

---

## Verification

### Quick GPU Test

After building, verify the DLLs work (run from `GPU_fit/` directory):

```python
import ctypes

# Test silm_lse_zrange (has addone test function)
lib = ctypes.CDLL('./silm_lse_zrange.dll')  # or .so on Linux
arr = (ctypes.c_uint * 1)(41)
lib.addone(arr, 0)
assert arr[0] == 42, f"GPU test failed: expected 42, got {arr[0]}"
print(f"GPU test PASSED: 41 + 1 = {arr[0]}")

# Test silm_gauss_fit (has query_cuda_devices)
lib2 = ctypes.CDLL('./silm_gauss_fit.dll')
n = lib2.query_cuda_devices()
print(f"CUDA devices found: {n}")
```

### Full Pipeline Test

Run the provided test script:
```bash
python test_cuda_dlls.py
```

---

## Troubleshooting

### `nvcc` not found
- **Windows:** Ensure CUDA Toolkit `bin/` directory is in PATH: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`
- **Linux:** `export PATH=/usr/local/cuda/bin:$PATH`

### `cl.exe` not found (Windows)
- Open "x64 Native Tools Command Prompt for VS 2022" instead of regular cmd
- Or run `vcvarsall.bat x64` before building

### `unsupported gpu architecture 'compute_XX'`
- Your CUDA Toolkit version doesn't support the specified architecture
- CUDA 11.x supports up to `sm_86`; CUDA 12.x supports up to `sm_90`
- Update CUDA Toolkit or use a lower `sm_` value

### DLL loads but crashes or gives wrong results
- Architecture mismatch: the DLL was compiled for a different GPU
- Rebuild with `-gencode arch=compute_XX,code=sm_XX` matching your GPU
- Run the addone test first to verify basic GPU execution

### `cudart64_XXX.dll` not found at runtime
- CUDA runtime DLL not in PATH
- Add CUDA `bin/` to PATH: `set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin;%PATH%`

### Linux: `cannot open shared object file`
- Set library path: `export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH`
- Or copy `.so` files to a directory in your library search path

### Performance tips
- Use the **specific** `sm_XX` for your GPU (not a broad multi-arch build) for best performance
- The `silm_lse_zrange` kernel benefits most from high-SM GPUs due to register pressure
- For very large datasets (>1M spots), ensure sufficient GPU memory

---

## Architecture of the CUDA Kernels

### `silm_gauss_fit.cu` — 2D Gaussian MLE

Each CUDA thread fits one PSF sub-image using Levenberg-Marquardt optimization with Poisson likelihood. The 6-parameter model `(x, y, N, bg, σx, σy)` is initialized via center-of-mass and iteratively refined. CRLB is computed from the Fisher information matrix using 6×6 Gaussian elimination.

### `gaussfit_Nbg.cu` — N/bg Fitting

Given known PSF shape `(x, y, σx, σy)`, each thread fits only `N` (photon count) and `bg` (background) per patch. Uses integrated Gaussian pixel values (erf-based) for accurate sub-pixel modeling. 2×2 Fisher matrix is inverted analytically.

### `silm_lse_zrange.cu` — SiLM z-Fitting

Fits the SiLM interference model `I(θ) = A·[1 + |r|² + 2|r|·cos(φz + arg(r))]` per molecule. Uses N_DENSE_STARTS (default: 100) uniformly-spaced start points in `[zmin, zmax]` to avoid local minima. Each start runs independent LM optimization. The global best result is kept. 2×2 CRLB computed identically to the N/bg fitter.

### `gmm_align.cu` — GMM Point-Cloud Registration

Registers per-FOV single-molecule point clouds onto a reference FOV by maximizing a Gaussian-Mixture-Model overlap objective. Point clouds are split into fixed-size frame groups (e.g. 200 frames per group); one CUDA block processes one group, running gradient-based optimization with annealing over the 5 alignment parameters `(dx, dy, x_scale, y_scale, angle)`. Used by `multi_fov_align.py`; a `scipy.optimize` CPU fallback (`gmm_align_cpu`) is available when the DLL is missing.
