# SiLM Toolkit

A comprehensive Python toolkit for **Silicon-assisted Interferometric Localization Microscopy (SiLM)** analysis. This pipeline provides end-to-end processing from multi-FOV image alignment to 3D super-resolution localization.

---

## Overview

This toolkit implements a complete workflow for SiLM-based 3D super-resolution imaging:

1. **Multi-FOV Alignment** — Sub-pixel registration of 3 or 4 field-of-view images using high-fidelity interpolation
2. **Spot Detection** — Automated single-molecule spot detection with interactive parameter tuning
3. **SiLM Pipeline** — Gaussian MLE fitting, per-FOV photon estimation, and SiLM z-axis localization via LSE
4. **Multi-Dataset Viewer** — Interactive visualization with RCC drift correction, CUDA-accelerated z-refitting, and cross-section analysis
5. **Public SiLM** - A graphical user interface (GUI) designed for: Calculating theoretical intensity curves. Computing the Cramér–Rao Lower Bound (CRLB) for localization precision in SiLM.
6. **Raw data** - Raw data for testing and analysis can be found at: https://zenodo.org/records/15487082.
## Features

- **Flexible FOV support**: Automatically handles 3 or 4 FOV configurations
- **High-fidelity transforms**: Three transform modes — quintic B-spline, Fourier affine, Fourier shift
- **CUDA acceleration**: GPU-accelerated Gaussian MLE, N/bg fitting, and SiLM z-fitting via custom DLLs
- **Interactive GUIs**: Tkinter/Qt5 parameter dialogs, OpenCV-based FOV selection, Matplotlib-based previews
- **Drift correction**: Redundant Cross-Correlation (RCC) for sub-pixel XY drift correction
- **Comprehensive output**: TIFF stacks, CSV parameters, NPY data files, and diagnostic plots

## Modules

### `multi_fov_align.py`
Multi-FOV image alignment pipeline with three high-quality interpolation modes.

**Key features:**
- Phase correlation + spot matching + ECC refinement alignment
- Toggleable rotation and scale computation
- Cubic spline interpolation for per-frame parameter estimation
- Pixel-sum combined FOV output
- Outlier detection and correction (MAD-based)

**Transform modes:**
| Mode | Description | Best For |
|------|-------------|----------|
| `spline_warp` | 2D quintic B-spline (recommended) | General use, ~97% peak retention |
| `fourier_affine` | Fourier triple-shear rotation + shift | Theoretically optimal quality |
| `fourier_shift` | Fourier sub-pixel translation only | Pure translation scenarios |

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

## Installation

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA Toolkit (for DLL-based fitting)
- Windows recommended (DLL support); Linux possible with .so equivalents

### Python Dependencies

```bash
conda create -n silm python=3.10
conda activate silm
pip install -r requirements.txt
```

### Building the CUDA Libraries

The pipeline requires three CUDA-accelerated shared libraries. Source code and build scripts are in the `GPU_fit/` subdirectory.
The software has been successfully compiled and tested on **Windows** and is **strongly recommended** for use on this platform
| Library | Source | Function |
|---------|--------|----------|
| `silm_gauss_fit` | `GPU_fit/silm_gauss_fit.cu` | 2D Gaussian MLE fitting (x, y, N, bg, σx, σy) |
| `gaussfit_Nbg` | `GPU_fit/gaussfit_Nbg.cu` | Fixed-position N/bg Poisson MLE fitting |
| `silm_lse_zrange` | `GPU_fit/silm_lse_zrange.cu` | SiLM z-axis lse with multi-start LM |

**Requirements:** NVIDIA GPU + CUDA Toolkit 11.0+ + C++ compiler (MSVC on Windows, GCC on Linux)

**Quick build (Windows):**
```cmd
cd GPU_fit
compile.bat          # auto-detects GPU architecture
```

> **Note (PowerShell):** If using PowerShell, run `.\compile.bat` instead of `compile.bat`.

**Quick build (Linux):**
```bash
cd GPU_fit
make                 # builds all 3 .so files
make test            # verify GPU execution
```

**CMake (cross-platform):**
```bash
cd GPU_fit
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build . --config Release
```

After building, the resulting `.dll` (Windows) or `.so` (Linux) files will be in the `GPU_fit/` directory. The Python scripts automatically search `GPU_fit/` for DLLs; manual file dialogs are also available.

For detailed build instructions, GPU architecture selection, troubleshooting, and manual `nvcc` commands, see **[GPU_fit/BUILD.md](GPU_fit/BUILD.md)**.

**Verify your build:**
```bash
cd GPU_fit
python test_cuda_dlls.py
```

## Usage

### Step 1: Multi-FOV Alignment

```bash
python multi_fov_align.py
```

1. A parameter dialog opens — set image dimensions, crop size, alignment interval, and transform mode
2. Select the input `.dat` file (raw binary uint16 image stack)
3. Interactively adjust FOV centers using the OpenCV preview
4. Choose save options and run alignment
5. Outputs: aligned TIFF stacks, parameter CSV, spline curves, verification plots

### Step 2: Spot Detection

```bash
python silm_spot_detection.py
```

1. Select the folder containing aligned FOV TIFF files
2. Preview frames across all FOVs
3. Set camera parameters (EM Gain, Baseline, QE, Sensitivity)
4. Interactively tune detection parameters (box size, threshold, ROI size)
5. Outputs: `detections.npy`, per-FOV `rois_fovN.npy/.tif`

### Step 3: SiLM Pipeline

```bash
python silm_pipeline.py
```

Or with command-line arguments:

```bash
python silm_pipeline.py \
    --gauss_dll GPU_fit/silm_gauss_fit.dll \
    --nbg_dll   GPU_fit/gaussfit_Nbg.dll \
    --silm_dll  GPU_fit/silm_lse_zrange.dll \
    --data_dir  path/to/detection_results \
    --roi_sum   # optional: use ROI sum mode instead of N/bg DLL
```

### Step 4: Visualization & Analysis

```bash
python silm_viewer.py
```

Load `.npy` result files and interactively explore the data with drift correction, z-refitting, and cross-section tools.

## Data Format

### Input
- **Raw images**: Binary `.dat` files (uint16, row-major, frame × height × width)
- **Detection results**: `detections.npy` with columns `[frame, x, y]`
- **ROI patches**: `rois_fovN.npy` with shape `(n_spots, roi_size, roi_size)`

### Output
- **Aligned stacks**: `FOV*_spline_align.tif` (uint16 TIFF)
- **Combined FOV**: `combined_sum.tif` (pixel-sum overlay)
- **Parameters**: `align_params.csv`, `residual_params.csv`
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
  url={https://github.com/KanchanawongLab/silm-toolkit},
  year={2025}
}
```

## Acknowledgments

- SiLM methodology based on Fresnel optics for TE-polarized standing wave interference
- Spot detection algorithm inspired by the [Picasso](https://github.com/jungmannlab/picasso) framework
- RCC drift correction based on redundant cross-correlation methods

