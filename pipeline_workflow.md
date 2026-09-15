# Pipeline Workflow Guide

This document describes the complete SiLM data processing workflow from raw image acquisition to 3D super-resolution localization.

## Prerequisites

### Hardware
- NVIDIA GPU with CUDA support (Compute Capability 5.0+)
- Sufficient RAM for image stack processing (recommended: 16 GB+)

### Software
- Windows (the toolkit is Windows-only — GPU fitting is loaded from `.dll` files)
- Python 3.8 or later
- CUDA Toolkit 11.0+ installed and on `PATH`
- Four CUDA DLLs (see [DLL Setup](#dll-setup))

### DLL Setup

All CUDA source files and the `compile.bat` build script are in the `GPU_fit/` subdirectory. Pre-built DLLs are included in the package; rebuild them if they do not match your GPU or CUDA version (see [GPU_fit/BUILD.md](GPU_fit/BUILD.md)).

| DLL File | Location | Purpose | Interface |
|----------|----------|---------|-----------|
| `silm_gauss_fit.dll` | `GPU_fit/` | 2D Gaussian MLE fitting | `gaussfit_mle_sigmaxy(data, fit, err, n, sz, sigma, iters)` |
| `gaussfit_Nbg.dll` | `GPU_fit/` | Fixed-position N/bg fitting | `fit_Nbg_cuda(patches, x, y, sx, sy, n, H, W, iters, N, bg, ...)` |
| `silm_lse_zrange.dll` | `GPU_fit/` | SiLM z-axis LSE fitting | `pysilmfitz(data, absr, angr, zf, n, M, iters, res, err, mode, zrange, interval, n_z_starts)` |
| `gmm_align.dll` | `GPU_fit/` | GMM point-cloud multi-FOV registration | `gmm_align_cuda(ref_xy_sxsy, ref_off, mov_xy, mov_off, params_out, obj_out, n_groups, ...)` |

`silm_lse_zrange.dll` and `gmm_align.dll` export an `addone` function for GPU connectivity testing; `silm_gauss_fit.dll` exports `query_cuda_devices` and `gaussfit_Nbg.dll` exports `get_device_count` for the same purpose. The Python scripts automatically load the required DLLs from `GPU_fit/`: `multi_fov_align.py` uses `silm_gauss_fit.dll` + `gmm_align.dll`; `silm_pipeline.py` uses `silm_gauss_fit.dll` + `gaussfit_Nbg.dll` + `silm_lse_zrange.dll`.

---

## Step 1: Multi-FOV Alignment

**Script:** `multi_fov_align.py`

**Required DLLs:** `silm_gauss_fit.dll`, `gmm_align.dll` (auto-loaded from `GPU_fit/`). If `gmm_align.dll` is missing, a slower `scipy` CPU fallback is used; `silm_gauss_fit.dll` is mandatory.

### Input
- Raw binary `.dat` file: uint16, dimensions = frames × height × width (row-major)

### Workflow

1. **Parameter Dialog** — Configure:
   - Image dimensions (channels, width, height)
   - Crop size, group size (frames per alignment group), outlier threshold
   - Rotation and scale toggles

2. **File Selection** — Choose input `.dat` and output directory

3. **Interactive FOV Selection** — OpenCV window with:
   - Draggable circles for FOV center positioning (coarse alignment + crop)
   - Contrast controls (Low%, High%, Gamma, CLAHE)
   - Keyboard: U/D = adjust radius, Q = confirm

4. **Per-FOV Spot Detection** — One FOV at a time, with background-region
   subtraction and live slider tuning (can step back to re-detect a FOV)

5. **Gaussian MLE Fitting** — Crop detected spots and call `silm_gauss_fit.dll`
   to obtain `(x, y, σx, σy)` per spot → per-FOV 2D point clouds

6. **GMM Registration** — Split each FOV into fixed-size frame groups
   (e.g. 200 frames/group). For every group, register FOV1/FOV3[/FOV4] onto the
   reference FOV2 by maximizing the GMM objective on the GPU via `gmm_align.dll`
   (one CUDA block per group), yielding per-group `(dx, dy, x_scale, y_scale, angle)`

7. **Outlier Correction** — MAD-based detection with neighbor interpolation

8. **Spline Warp + Output** — Cubic-spline interpolate group parameters to every
   frame, warp FOV1/FOV3[/FOV4] with quintic B-spline interpolation, and write outputs

### Output Files
```
output_dir/
├── FOV1_batch_aligned.tif
├── FOV2_batch_aligned.tif
├── FOV3_batch_aligned.tif
├── FOV1_spline_align.tif
├── FOV2_spline_align.tif
├── FOV3_spline_align.tif
├── combined_sum.tif
├── combined_sum_uint32.tif
├── combined_sum_norm16.tif
├── align_params.csv        # per-frame parameters
├── group_params.csv        # per-group parameters (traceability)
├── point_clouds.npz        # per-FOV localizations (traceability)
├── spline_params.png
├── verify_FOV*_frame_*.png
└── overlay_*.png
```

---

## Step 2: Spot Detection

**Script:** `silm_spot_detection.py`

### Input
- Aligned TIFF stacks from Step 1: `FOV*_spline_align.tif`

### Workflow

1. **Folder Selection** — Auto-detects 3 or 4 FOV files

2. **Frame Preview** — Separate windows per FOV with frame navigation

3. **Photon Conversion** — Configure camera parameters:
   - EM Gain, Baseline, QE, Sensitivity
   - Formula: `photons = sensitivity × (FOV − baseline) / EM_gain / QE`

4. **Interactive Detection** — Sliders for:
   - Box size (detection neighborhood)
   - Threshold (minimum net gradient)
   - Frame selection
   - ROI size (for cropping)

5. **Full Detection Run** — Process all frames with configured parameters

6. **ROI Cropping** — Extract patches from each FOV at detected positions

### Detection Algorithm
```
1. Compute local_sum = convolve(image, ones(box_size))
2. Compute bg_mean = convolve(image, ones(bg_size)) / bg_size²
3. net_gradient = local_sum - bg_mean × box_size²
4. Find local maxima where net_gradient > threshold
5. Apply non-maximum suppression (NMS)
```

### Output Files
```
detection_results/
├── detections.npy        # (n_spots, 3): [frame, x, y]
├── rois_fov1.npy         # (n_spots, roi_size, roi_size)
├── rois_fov1.tif
├── rois_fov2.npy
├── rois_fov2.tif
├── rois_fov3.npy
├── rois_fov3.tif
├── [rois_fov4.npy]       # if 4 FOVs
├── [rois_fov4.tif]
└── preview.png
```

---

## Step 3: SiLM Pipeline

**Script:** `silm_pipeline.py`

### Input
- Detection results from Step 2
- Three CUDA DLLs from `GPU_fit/`: `silm_gauss_fit.dll`, `gaussfit_Nbg.dll`, `silm_lse_zrange.dll`

### Workflow

1. **Load Data** — Auto-detect FOV count from available `rois_fov*.npy` files

2. **Gaussian MLE Fitting** — Fit summed ROIs for position and shape:
   - Output: x, y, σx, σy, N, bg, log-likelihood, CRLBs

3. **Per-FOV Photon Estimation** — Two modes:
   - **Gaussian N/bg mode**: Fix (x, y, σx, σy) from step 2, fit N and bg per FOV
   - **ROI sum mode**: N = Σ(patch − min(patch)), bg = min(patch) × pixels

4. **Beta Correction** — Scale photon counts per FOV: `N_corr = N × beta`

5. **SiLM z-Fitting** — Least-squares (LSE) fitting with multi-start Levenberg-Marquardt:
   - Fresnel reflection coefficient computation
   - `n_z_starts` uniformly spaced starts across `[zmin, zmax]` (default 100); set to 0 or 1 for a single fit from the midpoint
   - Output: z (nm), A_scale, LSE residual, CRLB(z), CRLB(A)

6. **Visualization** — 6-panel overview:
   - (a) XY scatter colored by z
   - (b) z histogram
   - (c) SiLM interference model curves
   - (d) N1 vs N2 scatter
   - (e) CRLB(z) distribution
   - (f) N_total distribution

### Output Files
```
silm_results/
├── full_results.npy      # Complete results dictionary
├── full_results.csv      # Tabular format
└── pipeline_overview.png # 6-panel diagnostic figure
```

---

## Step 4: Interactive Viewer

**Script:** `silm_viewer.py`

### Input
- `.npy` result files from Step 3

### Features

- **Multi-dataset loading**: Load 2–3 datasets with independent controls
- **RCC drift correction**: Redundant cross-correlation with configurable window
- **Z-filtering**: Exclude points outside specified z-ranges
- **Photon filtering**: Filter by N_total thresholds
- **Cross-dataset alignment**: Automatic XY alignment between datasets
- **CUDA z-refitting**: Re-fit z-values with adjusted optical parameters
- **Cross-section analysis**: Interactive XZ/YZ views with lasso selection
- **Point operations**: Delete, refit, or inspect selected points
- **Undo support**: Revert deletions and refits within cross-section dialogs

---

## Tips and Troubleshooting

### Memory Management
- For large datasets (>10,000 frames), use batch processing with appropriate batch sizes
- The alignment pipeline reads data in batches to limit RAM usage

### CUDA Issues
- Ensure `cudart64_*.dll` is on your system `PATH`
- Verify GPU architecture matches the DLL compilation target
- Run `GPU_fit/test_cuda_dlls.py` to verify GPU connectivity and fitting for all four DLLs
- CUDA `error code 35` means the GPU driver is older than the CUDA version the DLLs were built against

### Alignment Quality
- Warping uses quintic B-spline interpolation throughout (peak retention ≈97%)
- Disable rotation/scale if only translation drift is expected
- Increase the group size (frames per alignment group) for faster processing, at the cost of temporal resolution
- Lower the outlier threshold (e.g., 2.0σ) for noisy datasets
- If `gmm_align.dll` is missing the `scipy` CPU fallback is used — same result, much slower

### Detection Tuning
- Higher threshold → fewer false positives, may miss dim spots
- Larger box size → better for larger PSFs
- ROI size should be ~2× the PSF FWHM
