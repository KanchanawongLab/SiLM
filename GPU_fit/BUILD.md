# Building the CUDA DLLs (Windows)

This guide covers how to compile the four CUDA DLLs required by the SiLM toolkit.

> **Platform:** Windows only. The toolkit loads `.dll` files through `ctypes` and the
> build scripts assume MSVC + `nvcc`.

> **Note:** All CUDA source files and the build script live in this `GPU_fit/`
> directory. Run every build command from inside `GPU_fit/`. After building, the
> Python scripts in the parent directory (`multi_fov_align.py`, `silm_pipeline.py`)
> find the DLLs here automatically.

## Overview

| DLL | Source | Function | Exported symbols |
|-----|--------|----------|------------------|
| `silm_gauss_fit.dll` | `silm_gauss_fit.cu` | 2D Gaussian MLE fitting (x, y, N, bg, σx, σy) | `gaussfit_mle_sigmaxy`, `query_cuda_devices` |
| `gaussfit_Nbg.dll` | `gaussfit_Nbg.cu` | Fixed-position N/bg Poisson MLE fitting | `fit_Nbg_cuda`, `get_device_count` |
| `silm_lse_zrange.dll` | `silm_lse_zrange.cu` | SiLM z-axis LSE fitting with multi-start LM | `pysilmfitz`, `refit_z_perpoint`, `addone` |
| `gmm_align.dll` | `gmm_align.cu` | GMM point-cloud multi-FOV registration | `gmm_align_cuda`, `addone`, `query_cuda_devices` |

> Only `silm_lse_zrange.dll` and `gmm_align.dll` export the `addone` GPU-connectivity
> test. `silm_gauss_fit.dll` exposes `query_cuda_devices` and `gaussfit_Nbg.dll`
> exposes `get_device_count` for the same purpose.

## Prerequisites

### 1. NVIDIA GPU

Any CUDA-capable GPU with Compute Capability 5.0+ (Maxwell or newer).

Common GPUs and their Compute Capabilities:

| GPU | Compute Capability | `sm_` flag |
|-----|-------------------|------------|
| GTX 900 series | 5.0 / 5.2 | `sm_50` / `sm_52` |
| GTX 1060/1070/1080 | 6.1 | `sm_61` |
| RTX 2060/2070/2080 | 7.5 | `sm_75` |
| RTX 3060/3070/3080/3090 | 8.6 | `sm_86` |
| RTX 4060/4070/4080/4090 | 8.9 | `sm_89` |
| RTX 5060–5090 (Blackwell) | 12.0 | `sm_120` (CUDA 12.8+) |
| A100 | 8.0 | `sm_80` |
| H100 | 9.0 | `sm_90` |

To check your GPU:
```cmd
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

### 2. CUDA Toolkit

**Version:** 11.0 or later (12.x recommended)

**Download:** https://developer.nvidia.com/cuda-downloads

**Verify installation:**
```cmd
nvcc --version
REM  Should output something like: Cuda compilation tools, release 12.4, V12.4.131
```

### 3. C++ Compiler

CUDA on Windows requires MSVC. Install **Visual Studio 2019/2022 Build Tools**
with the "Desktop development with C++" workload.

`compile.bat` locates `vcvars64.bat` automatically, so a normal `cmd` window is
usually enough. If you build manually with `nvcc`, start from an
**"x64 Native Tools Command Prompt for VS"** so that `cl.exe` is on `PATH`:

1. Start Menu → search for **"x64 Native Tools Command Prompt"**
2. `cd` into the `GPU_fit/` directory
3. Run the build command

---

## Build Instructions

### Option A: `compile.bat` (recommended)

```cmd
cd GPU_fit
compile.bat
```

The script locates `cl.exe` and `nvcc`, probes which `sm_` architectures your CUDA
Toolkit accepts, and then builds all four DLLs for every supported architecture.
You can also double-click it in Explorer — the window stays open so you can read
the log.

> **Note (PowerShell):** run `.\compile.bat` instead of `compile.bat`.

### Option B: Manual `nvcc` Commands

From an "x64 Native Tools Command Prompt", inside `GPU_fit/`:

```cmd
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o silm_gauss_fit.dll silm_gauss_fit.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o gaussfit_Nbg.dll gaussfit_Nbg.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o silm_lse_zrange.dll silm_lse_zrange.cu
nvcc -O3 --shared --compiler-options /MD -gencode arch=compute_86,code=sm_86 -o gmm_align.dll gmm_align.cu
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

This increases file size but ensures compatibility across GPUs. `compile.bat`
already does this for you.

---

## Verification

### Quick GPU Test

After building, verify the DLLs work (run from the `GPU_fit/` directory):

```python
import ctypes

# silm_lse_zrange exports the addone test kernel
lib = ctypes.CDLL('./silm_lse_zrange.dll')
arr = (ctypes.c_uint * 1)(41)
lib.addone(arr, 0)
assert arr[0] == 42, f"GPU test failed: expected 42, got {arr[0]}"
print(f"GPU test PASSED: 41 + 1 = {arr[0]}")

# silm_gauss_fit exports query_cuda_devices
lib2 = ctypes.CDLL('./silm_gauss_fit.dll')
n = lib2.query_cuda_devices()
print(f"CUDA devices found: {n}")
```

### Full Test Suite

Run the provided test script from inside `GPU_fit/`:
```cmd
cd GPU_fit
python test_cuda_dlls.py
```

It loads all four DLLs and checks `addone`, a synthetic Gaussian fit, an N/bg fit,
and GMM registration.

---

## Troubleshooting

### `nvcc` not found
Ensure the CUDA Toolkit `bin/` directory is on `PATH`:
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`

### `cl.exe` not found
- Open "x64 Native Tools Command Prompt for VS 2022" instead of a regular `cmd`
- Or run `vcvars64.bat` (or `vcvarsall.bat x64`) before building
- `compile.bat` attempts this automatically for VS 2019–2026 installs

### `unsupported gpu architecture 'compute_XX'`
- Your CUDA Toolkit version doesn't support the specified architecture
- CUDA 11.x supports up to `sm_86`; CUDA 12.x supports up to `sm_90`
- Update the CUDA Toolkit or use a lower `sm_` value

### DLL loads but crashes or gives wrong results
- Architecture mismatch: the DLL was compiled for a different GPU
- Rebuild with `-gencode arch=compute_XX,code=sm_XX` matching your GPU
- Run the `addone` test first to verify basic GPU execution

### `cudart64_XXX.dll` not found at runtime
- The CUDA runtime DLL is not on `PATH`
- Add CUDA `bin/` to `PATH`:
  `set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin;%PATH%`

### `error code 35` at runtime
The GPU driver on the machine is older than the CUDA version the DLLs were built
against. Update the NVIDIA driver, or rebuild with an older CUDA Toolkit.

### Performance tips
- Use the **specific** `sm_XX` for your GPU (not a broad multi-arch build) for best performance
- The `silm_lse_zrange` kernel benefits most from high-SM GPUs due to register pressure
- For very large datasets (>1M spots), ensure sufficient GPU memory

---

## Architecture of the CUDA Kernels

### `silm_gauss_fit.cu` — 2D Gaussian MLE

Each CUDA thread fits one PSF sub-image using Levenberg-Marquardt optimization with Poisson likelihood. The 6-parameter model `(x, y, N, bg, σx, σy)` is initialized via center-of-mass and iteratively refined. CRLB is computed from the Fisher information matrix using 6×6 Gaussian elimination.

### `gaussfit_Nbg.cu` — N/bg Fitting

Given known PSF shape `(x, y, σx, σy)`, each thread fits only `N` (photon count) and `bg` (background) per patch. Uses integrated Gaussian pixel values (erf-based) for accurate sub-pixel modeling. The 2×2 Fisher matrix is inverted analytically.

### `silm_lse_zrange.cu` — SiLM z-Fitting

Fits the SiLM interference model `I(θ) = A·[1 + |r|² + 2|r|·cos(φz + arg(r))]` per
molecule using **least squares (LSE)**, not Poisson MLE — an earlier MLE version is
kept only as commented reference in the source header. The number of multi-start
points is a runtime argument, `n_z_starts`:

- `n_z_starts <= 1` — a single LM fit from the midpoint of `[zmin, zmax]`
- `n_z_starts >= 2` — that many uniformly spaced starts in `[zmin, zmax]`, each run
  through independent LM, keeping the global LSE-best

`silm_pipeline.py` defaults to `n_z_starts = 100` and exposes it in the GUI and as
`--n_z_starts`. Output is `fitresult = [z_nm, A_scale]` and
`fiterror = [LSE residual, CRLB_var_z, CRLB_var_A]`.

### `gmm_align.cu` — GMM Point-Cloud Registration

Registers per-FOV single-molecule point clouds onto a reference FOV by maximizing a Gaussian-Mixture-Model overlap objective. Point clouds are split into fixed-size frame groups (e.g. 200 frames per group); one CUDA block processes one group, running gradient-based optimization with annealing over the 5 alignment parameters `(dx, dy, x_scale, y_scale, angle)`. Used by `multi_fov_align.py`; a `scipy.optimize` CPU fallback (`gmm_align_cpu`) is available when the DLL is missing.
