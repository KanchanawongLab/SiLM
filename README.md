# SiLM Toolkit

A comprehensive Python toolkit for **Silicon-assisted Interferometric Localization Microscopy (SiLM)** analysis. 
This pipeline provides: 
1. GUI-driven interface for visualizing surface-generated structured illumination field above Si/SiO2 substrate (silm_field_simulator.py)
see: SiLM_Field_Simulator_Manual.pdf
2. GUI-driven interface for end-to-end processing from multi-FOV image alignment to 3D super-resolution localization. 
see: SiLM_Operation_Manual.pdf

For sample data: https://zenodo.org/records/22985803


---

## Overview

This toolkit implements a complete workflow for SiLM-based 3D super-resolution imaging:

1. **SiLM Field Simulator** — GUI-driven tool for visualizing structured illumination field as a function of experimental parameters
2. **Multi-FOV Alignment** — Sub-pixel registration of 3 or 4 field-of-view images via Gaussian-Mixture-Model (GMM) point-cloud alignment
3. **Peak Detection** — Automated single-molecule peak detection with interactive parameter tuning
4. **SiLM Pipeline** — Gaussian-based localization analysis, per-FOV photon estimation, and SiLM z-axis localization via LSE
5. **Multi-Dataset Viewer** — Interactive visualization with RCC drift correction, CUDA-accelerated z-refitting, and cross-section analysis

## Quick Start

Download and unzip the package anywhere, then:

```cmd
:: 1 — create the Python environment
cd path\to\SiLM
conda env create -f environment.yml
conda activate silm

:: 2 — build the CUDA DLLs (skip if the included ones already work)
cd GPU_fit
compile.bat

:: 3 — check that the GPU is working
python test_cuda_dlls.py

:: 4 — Structured illumination field visualization: run the Field simulator
python silm_field_simulator.py

:: 5 — Processing: run the pipeline, one step at a time
cd ..
python multi_fov_align.py
python silm_spot_detection.py
python silm_pipeline.py
python silm_viewer.py
```

Each script opens its own dialogs, so no arguments are needed. Details for every
step are in [Installation](#installation) and [Usage](#usage) below.

## Features

- **Flexible FOV support**: Automatically handles 3 or 4 FOV configurations
- **GMM point-cloud alignment**: GPU-accelerated Gaussian-Mixture-Model registration of per-FOV localizations, with quintic B-spline warping
- **CUDA acceleration**: GPU-accelerated Gaussian MLE, N/bg fitting, SiLM z-fitting, and GMM point-cloud registration via custom DLLs
- **Interactive GUIs**: Tkinter/Qt5 parameter dialogs, OpenCV-based FOV selection, Matplotlib-based previews
- **Drift correction**: Redundant Cross-Correlation (RCC) for sub-pixel XY drift correction
- **Comprehensive output**: TIFF stacks, CSV parameters, NPY data files, and diagnostic plots

## Modules

### `multi_fov_align.py`
Multi-FOV image alignment pipeline using GMM point-cloud registration.

**Key features:**
- Coarse alignment via interactive circular-frame FOV center selection + crop
- Per-FOV single-molecule spot detection with background-region subtraction
- CUDA Gaussian MLE fitting (`silm_gauss_fit.dll`) to build per-FOV 2D point clouds
- Fine alignment by maximizing a Gaussian-Mixture-Model objective on the GPU
  (`gmm_align.dll`), one group of frames at a time — with a `scipy` CPU fallback
- Cubic-spline interpolation of per-group parameters to every frame
- Quintic B-spline warping, pixel-sum combined FOV output
- MAD-based outlier detection and correction

**Required CUDA DLLs:** `silm_gauss_fit.dll`, `gmm_align.dll` (auto-loaded from `GPU_fit/`).

### `multi_fov_align_lib.py`
Support library imported by `multi_fov_align.py` — not run directly.

**Contents:**
- Transform backends: `spline_warp_2d` (quintic B-spline), `fourier_affine_2d`, `fourier_shift_2d`
- `InteractiveFOVSelector` — OpenCV FOV centre selection with contrast controls
- `compute_crop_regions`, `fix_outlier_params` (MAD-based outlier correction)
- `ParameterDialog`, `SaveOptionsDialog`, `SpotDetector`, `RobustAlignmentEngine`, `AlignmentPipeline`

### `silm_spot_detection.py`
Automated spot detection and ROI extraction tool.

**Key features:**
- Picasso-like net gradient detection algorithm
- Non-maximum suppression (NMS) for spot filtering
- Interactive preview with real-time parameter adjustment
- Per-FOV ROI cropping with boundary handling
- Photon conversion with configurable camera parameters

### `silm_pipeline.py`
Integrated SiLM processing pipeline.

**Key features:**
- 2D Gaussian MLE fitting (x, y, σx, σy, N, bg)
- Per-FOV photon estimation: Gaussian N/bg DLL fitting or ROI sum mode
- Beta correction for inter-FOV photon calibration
- SiLM LSE z-fitting with Levenberg-Marquardt optimization
- Fresnel optics computation for TE-polarized light
- Comprehensive diagnostic visualization (6-panel overview)

### `silm_viewer.py`
PyQt5-based interactive viewer for multi-dataset SiLM results.

**Key features:**
- Load and visualize 2–3 datasets simultaneously
- RCC drift correction with configurable window size
- Per-dataset CUDA z-refitting with adjustable parameters
- Cross-dataset alignment via cross-correlation
- Lasso selection for point deletion, refitting, and inspection
- Z-range filtering and photon-based filtering
- Comprehensive save with all original data fields preserved

### `silm_field_simulator.py`
PyQt5-based interactive viewer for SiLM structured illumination field.

**Key features:**
- Simulate structured illumination field as a function of experimental parameters
- Calculate Simplified CRLBz as proxy for axial imaging precision
- Calculate structured illumination fields for user-specified sets of multiple angles


## Installation

### Prerequisites

- **Windows** (the toolkit is Windows-only — all GPU fitting goes through `.dll` files)
- Python 3.9+ (3.10 recommended; numpy 1.26 and scipy 1.13 need ≥ 3.9)
- NVIDIA GPU (Compute Capability 5.0+) with an up-to-date NVIDIA driver.
  The included DLLs link the CUDA runtime statically, so the CUDA Toolkit is
  **not** needed just to run them.
- To rebuild the DLLs only: CUDA Toolkit 11.0+ and Visual Studio 2019/2022
  Build Tools with "Desktop development with C++".
  RTX 50-series (Blackwell, sm_120) GPUs need a rebuild with CUDA 12.8 or newer —
  the included DLLs cover sm_50 to sm_90.

### Python Dependencies

Unzip the package to a path without spaces or non-ASCII characters, open a
Command Prompt in that folder, and create the environment:

```cmd
conda env create -f environment.yml
conda activate silm
```

or, equivalently:

```cmd
conda create -n silm python=3.10
conda activate silm
pip install -r requirements.txt
```

### Building the CUDA Libraries

The pipeline requires four CUDA-accelerated DLLs. Source code and the build script are in the `GPU_fit/` subdirectory. Pre-built DLLs are included in `GPU_fit/` and work on most recent NVIDIA GPUs. Rebuild them only if `test_cuda_dlls.py` fails or you hit a CUDA architecture error.

| DLL | Source | Function |
|-----|--------|----------|
| `silm_gauss_fit.dll` | `GPU_fit/silm_gauss_fit.cu` | 2D Gaussian MLE fitting (x, y, N, bg, σx, σy) |
| `gaussfit_Nbg.dll` | `GPU_fit/gaussfit_Nbg.cu` | Fixed-position N/bg Poisson MLE fitting |
| `silm_lse_zrange.dll` | `GPU_fit/silm_lse_zrange.cu` | SiLM z-axis LSE fitting with multi-start LM |
| `gmm_align.dll` | `GPU_fit/gmm_align.cu` | GMM point-cloud multi-FOV registration |

> `silm_gauss_fit` and `gmm_align` are used by `multi_fov_align.py`; `silm_gauss_fit`, `gaussfit_Nbg`, and `silm_lse_zrange` are used by `silm_pipeline.py`.

**Requirements:** NVIDIA GPU + CUDA Toolkit 11.0+ + MSVC (Visual Studio Build Tools)

**Build:**
```cmd
cd GPU_fit
compile.bat
```

`compile.bat` finds `cl.exe` and `nvcc`, probes which GPU architectures your CUDA Toolkit supports, and builds all four DLLs. You can also double-click it in Explorer.

> **Note (PowerShell):** run `.\compile.bat` instead of `compile.bat`.

The rebuilt `.dll` files overwrite the ones in `GPU_fit/`. The Python scripts load them from there automatically — `multi_fov_align.py` loads them silently with no file dialog, while `silm_pipeline.py` also accepts explicit `--gauss_dll` / `--nbg_dll` / `--silm_dll` paths.

For GPU architecture selection, manual `nvcc` commands, and troubleshooting, see **[GPU_fit/BUILD.md](GPU_fit/BUILD.md)**.

**Verify your build:**
```cmd
cd GPU_fit
python test_cuda_dlls.py
```

## Usage

### Step 1: Multi-FOV Alignment

```cmd
python multi_fov_align.py
```

1. A parameter dialog opens — set image dimensions, crop size, group size (frames per alignment group), camera/PSF parameters, rotation and scale toggles, and output options
2. Select the input `.dat` file (raw binary uint16 image stack)
3. Interactively adjust FOV centers using the OpenCV preview
4. Tune per-FOV spot detection, then run alignment
5. Outputs: aligned TIFF stacks, parameter CSV, spline curves, verification plots

### Step 2: Single-molecule peak detection

```cmd
python silm_spot_detection.py
```

1. Select the folder containing aligned FOV TIFF files
2. Preview frames across all FOVs
3. Set camera parameters (EM Gain, Baseline, QE, Sensitivity)
4. Interactively tune detection parameters (box size, threshold, ROI size)
5. Outputs: `detections.npy`, per-FOV `rois_fovN.npy/.tif`

### Step 3: SiLM Pipeline

```cmd
python silm_pipeline.py
```

Or with command-line arguments:

```cmd
python silm_pipeline.py ^
    --gauss_dll GPU_fit\silm_gauss_fit.dll ^
    --nbg_dll   GPU_fit\gaussfit_Nbg.dll ^
    --silm_dll  GPU_fit\silm_lse_zrange.dll ^
    --data_dir  path\to\detection_results ^
    --roi_sum ^
    --n_z_starts 100
```

| Flag | Meaning |
|------|---------|
| `--gauss_dll`, `--nbg_dll`, `--silm_dll` | Explicit DLL paths (otherwise auto-detected from `GPU_fit/`) |
| `--data_dir` | Folder holding `detections.npy` and `rois_fov*.npy` from Step 2 |
| `--roi_sum` | Use ROI sum mode (`N = Σ(patch − min)`) instead of the N/bg DLL |
| `--n_z_starts` | Number of z multi-start points; `0` or `1` = single fit at the midpoint, `>=2` = spread starts and keep the global best (default 100) |

> **Which photon mode?** The default (Gaussian N/bg fit per FOV) is the accurate one.
> ROI-sum mode (`--roi_sum`) subtracts the patch minimum as background, which
> leaves a residual background in every channel; on simulated data it gave
> several-fold larger z errors. Use it only for quick checks.

### Step 4: Visualization & Analysis

```cmd
python silm_viewer.py
```

Load `.npy` result files and interactively explore the data with drift correction, z-refitting, and cross-section tools.

**z-refit backend.** On start-up the viewer uses `GPU_fit/silm_lse_zrange.dll` for
refitting if that DLL provides `refit_z_perpoint`; otherwise it falls back to a
CPU (numba) implementation of the same algorithm (`silm_zfit_cpu.py`), which gives
identical results, only slower. The DLL shipped in this release was built before
`refit_z_perpoint` was added — run `GPU_fit\compile.bat` once to get GPU refitting.
The refit uses the angles typed in the viewer's optics panel and the per-dataset
z zones, so set them to match your experiment.

## Testing

```cmd
:: GPU: every DLL is checked against simulated data with a known answer
cd GPU_fit
python test_cuda_dlls.py

:: CPU only (no GPU needed): z-fit and multi-FOV alignment maths
cd ..
python tests\test_cpu.py
```

## Data Format

### Input
- **Raw images**: Binary `.dat` files (uint16, row-major, frame × height × width)
- **Detection results**: `detections.npy` with columns `[frame, x, y]`
- **ROI patches**: `rois_fovN.npy` with shape `(n_spots, roi_size, roi_size)`

### Output
- **Aligned stacks**: `FOV*_spline_align.tif` (uint16 TIFF); optionally `FOV*_batch_aligned.tif`
- **Combined FOV**: `combined_sum.tif` (pixel-sum overlay), plus `combined_sum_uint32.tif` and `combined_sum_norm16.tif`
- **Point clouds**: `point_clouds.npz` (per-FOV localizations, for traceability)
- **Parameters**: `align_params.csv`, `group_params.csv`
- **Results**: `full_results.npy` (dict with all localization data), `full_results.csv`

### Coordinate Convention
- `x` = column index (horizontal, 0 = left, increases rightward)
- `y` = row index (vertical, 0 = top, increases downward)
- `numpy` access: `image[y, x]`
- Compatible with Picasso / ThunderSTORM conventions

## SiLM Physics

The SiLM interference model for TE-polarized light:

```
I(θ) = A · [1 + |rTE|² + 2|rTE| · cos(φ·z + arg(rTE))]
```

where:
- `I(θ)` — Observed photon count
- `A` — Amplitude scaling factor
- `rTE` — Fresnel reflection coefficient (complex)
- `φ = 4πn·cos(θ)/λ` — z-dependent phase factor
- `z` — axial distance from the silicon oxide surface

Default optical parameters (λ = 639 nm):
- `n_medium = 1.331` (water)
- `n_oxide = 1.456` (SiO₂)
- `n_silicon = 3.856` (Si)
- `d_oxide = 481 nm`

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{silm_toolkit,
  title={Chip-Based 3D Interferometric Nanoscopy},
  url={https://github.com/KanchanawongLab/SiLM},
  year={2026}
}
```

## Acknowledgments

- SiLM methodology based on Fresnel optics for TE-polarized standing wave interference, inspired by VIA-FLIC method developed by Steve Boxer, Stanford University; and SAIM developed by Matthew Paszek (Cornell) and Valerie Weaver (UCSF).
- 3-phase interferometric analysis is inspired by iPALM, developed by Harald Hess and Gleb Shtengel, HHMI Janelia Research Campus.
- Spot detection algorithm is inspired by the Picasso framework developed by Ralph Jungmann, Max Planck Institute of Biochemistry [Picasso](https://github.com/jungmannlab/picasso) 
- RCC drift correction based on redundant cross-correlation methods from Bo Huang group, UCSF [Wang et al. Optics Express 2014]
