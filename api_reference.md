# API Reference

## multi_fov_align.py

### Transform Functions

#### `fourier_shift_2d(image, tx, ty)`
Fourier-domain sub-pixel shift with zero-padding to eliminate periodic boundary artifacts.

**Parameters:**
- `image` — 2D numpy array (uint16)
- `tx, ty` — Translation in pixels (float)

**Returns:** Shifted image (uint16)

#### `fourier_rotate_2d(img, angle)`
Triple-shear Fourier rotation about image center.

**Parameters:**
- `img` — 2D numpy array
- `angle` — Rotation angle in radians

**Returns:** Rotated image (float64)

#### `spline_warp_2d(image, params, output_shape=None, order=5)`
2D B-spline interpolation affine transform.

**Parameters:**
- `image` — Input image (uint16)
- `params` — Dict with keys: `tx`, `ty`, `angle`, `scale`
- `output_shape` — Output dimensions (default: same as input)
- `order` — Spline order (default: 5)

**Returns:** Transformed image (uint16)

#### `apply_transform_by_mode(image, params, mode, output_shape=None)`
Unified interface for all transform modes.

**Parameters:**
- `mode` — One of: `'spline_warp'`, `'fourier_affine'`, `'fourier_shift'`

**Returns:** `(transformed_image, residual_params)`

#### `transform_coordinates(x, y, params)`
Transform localization coordinates from moving to reference coordinate system.

### Classes

#### `RobustAlignmentEngine`
Core alignment engine with phase correlation, spot matching, and ECC refinement.

**Constructor:** `RobustAlignmentEngine(spot_threshold_pct=50, enable_angle=True, enable_scale=True)`

**Methods:**
- `align(ref, mov, verbose=True)` → `(matrix, params_dict, method_string)`
- `decompose_matrix(M)` → `{'tx', 'ty', 'angle', 'scale'}`
- `compose_matrix(params)` → 2×3 affine matrix

#### `AlignmentPipeline`
Main pipeline orchestrating the complete alignment workflow.

**Constructor:** `AlignmentPipeline(params_dict)`

**Methods:**
- `run()` — Execute the full pipeline

---

## silm_spot_detection.py

### Functions

#### `detect_spots_single_frame(image, box_size, min_net_gradient)`
Detect spots in a single frame using net gradient thresholding.

**Returns:** `(n, 2)` array of `[x, y]` coordinates

#### `detect_all_frames(fov_sum, box_size, threshold)`
Run detection across all frames.

**Returns:** `(n, 3)` array of `[frame, x, y]`

#### `crop_rois(stack, detections, box_size)`
Extract ROI patches at detected positions.

**Returns:** `(n, box_size, box_size)` float32 array

#### `convert_to_photons(fov, sensitivity, baseline, em_gain, qe)`
Convert raw camera counts to photon estimates.

---

## silm_pipeline.py

### DLL Wrapper Classes

#### `GaussFitterDLL(dll_path)`
2D Gaussian MLE fitter.

**Methods:**
- `fit(stack, psf_sigma=1.3, iterations=200)` → dict with keys: `x`, `y`, `N`, `bg`, `sigma_x`, `sigma_y`, `logL`, `crlb_*`

#### `NbgFitterDLL(dll_path)`
Fixed-position N/bg fitter.

**Methods:**
- `fit(patches, x, y, sx, sy, iterations=200)` → dict with keys: `N`, `bg`, `crlb_N`, `crlb_bg`, `llr`

#### `SiLMZFitterDLL(dll_path, iterations=100, fit_mode=1)`
SiLM Poisson MLE z-fitter.

**Methods:**
- `fit(Fsimarr, anglerTE, absrTE, zfact, zmin, zmax)` → `(fitresult, fiterror)`
  - `fitresult`: `(n, 2)` — `[z_nm, A_scale]`
  - `fiterror`: `(n, 3)` — `[residual, CRLB_var_z, CRLB_var_I]`

### Optics Functions

#### `compute_silm_optics(thetalist_deg, wavelength_nm, thickness_nm)`
Compute SiLM Fresnel reflection parameters.

**Returns:** `(absrTE, anglerTE, zfact)` — all float32 arrays of shape `(M,)`

#### `compute_N_by_roi_sum(patches)`
ROI sum mode photon estimation.

**Returns:** `(N, bg)` — float32 arrays of shape `(n,)`

---

## silm_viewer.py

### Core Functions

#### `compute_drift_xy(frames, x, y, window_size, pixel_size_xy, ...)`
RCC-based XY drift computation.

**Returns:** `(drift_x, drift_y, all_frames)`

#### `align_two_clouds(x1, y1, x2, y2, pixel_size=50.0, upsample_factor=100)`
Cross-correlation alignment between two point clouds.

**Returns:** `(dx_nm, dy_nm, cc_value)`

#### `compute_silm_params(angles_deg, wavelength, n_med, n_ox, n_si, d_ox)`
SiLM Fresnel optics computation (standalone version).

**Returns:** `(absrTE, anglerTE, zfact)`

### Main Window

#### `MainWindow` (QMainWindow)
The primary application window supporting:
- Multi-dataset loading and management
- Independent RCC, z-filter, photon-filter controls per dataset
- Merged and aligned visualization panels
- Cross-section analysis tools
- Comprehensive save functionality

