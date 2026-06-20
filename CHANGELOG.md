# Changelog

All notable changes to this project will be documented in this file.

## [2.1.0] - 2025

### Changed
- Moved all CUDA source files (`.cu`) and build scripts (`compile.bat`, `Makefile`, `CMakeLists.txt`, `BUILD.md`) into `GPU_fit/` subdirectory for cleaner project layout
- Python pipeline now auto-searches `GPU_fit/` subdirectory for compiled DLLs
- File dialog defaults to `GPU_fit/` when manually selecting DLLs
- Renamed `silm_mle_zrange.cu` → `silm_lse_zrange.cu` to reflect the LSE fitting method
- Updated all documentation to reflect the new directory structure

## [2.0.0] - 2025

### Changed
- Translated all code comments, UI labels, and documentation to English
- Renamed source files for cleaner module names
- Unified coordinate conventions across all modules

### Features (carried from previous versions)

#### Multi-FOV Alignment (`multi_fov_align.py`)
- Three high-fidelity transform modes: B-spline, Fourier affine, Fourier shift
- Toggleable rotation (angle) and scale computation
- Pixel-sum combined FOV output
- MAD-based outlier detection and correction
- Interactive FOV center selection with contrast controls
- Cubic spline interpolation for per-frame parameters

#### Spot Detection (`silm_spot_detection.py`)
- Auto-detection of 3 or 4 FOV TIFF files
- Interactive frame preview with separate per-FOV windows
- Real-time detection parameter tuning with sliders
- Configurable ROI size for cropping

#### SiLM Pipeline (`silm_pipeline.py`)
- 3/4 FOV auto-detection and compatibility
- ROI sum mode (N = Σ(patch − min)) as alternative to N/bg DLL fitting
- Beta correction for inter-FOV photon calibration
- 6-panel diagnostic visualization
- Both NPY and CSV output formats

#### Multi-Dataset Viewer (`silm_viewer.py`)
- Support for 2–3 simultaneous datasets
- RCC drift correction with progress tracking
- Per-dataset CUDA z-refitting
- Lasso selection with delete/refit/inspect actions
- Cross-section analysis with undo support
- Comprehensive save preserving all original data fields

## [1.0.0] - 2024

- Initial release with Chinese documentation

