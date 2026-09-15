# API Reference

> Windows only — all DLL wrappers load `.dll` files via `ctypes`.

## multi_fov_align.py

GMM point-cloud multi-FOV alignment. Requires two CUDA DLLs (`silm_gauss_fit.dll`,
`gmm_align.dll`), auto-loaded from `GPU_fit/`.

### DLL Wrapper Classes

#### `GaussFitDLL(dll_path)`
Wraps `silm_gauss_fit.dll` (`gaussfit_mle_sigmaxy`) for 2D Gaussian MLE fitting.

**Methods:**
- `fit(rois, psf_sigma=1.3, iterations=200)` → dict with keys: `x`, `y`, `N`, `bg`, `sigma_x`, `sigma_y`, `logL`
  - `rois` — `(n, sz, sz)` float32 array (single `(sz, sz)` patch also accepted)

#### `GMMAlignDLL(dll_path)`
Wraps `gmm_align.dll` (`gmm_align_cuda`) for batched per-group GMM registration on the GPU.

**Methods:**
- `align(ref_groups, mov_groups, n_iters=400, enable_angle=True, enable_scale=True, ...)` → `(G, 5)` float32 array
  - `ref_groups[g]` = `(x, y, sx, sy)` reference cloud for group `g`
  - `mov_groups[g]` = `(x, y)` moving cloud for group `g`
  - Returns per-group parameters `[dx, dy, x_scale, y_scale, angle]`
  - Bounds: `scale_lo/hi`, `trans_lo/hi`, `angle_lo/hi` (radians)

### Functions

#### `gmm_align_cpu(ref_groups, mov_groups, enable_angle=True, enable_scale=True, ...)`
CPU fallback for `GMMAlignDLL.align` using `scipy.optimize.minimize` (bounded L-BFGS-B with analytic gradient). Groups are solved sequentially and warm-started from the previous group.

**Returns:** `(G, 5)` float32 array of per-group `[dx, dy, x_scale, y_scale, angle]`

#### `warp_fov_doc(image, params, order=5, convention='exact')`
Warp a FOV image using the inverse affine mapping from the alignment model.

**Parameters:**
- `image` — 2D numpy array (uint16)
- `params` — dict with keys: `dx`, `dy`, `x_scale`, `y_scale`, `angle`
- `order` — spline order (default: 5)
- `convention` — `'exact'` (inverse of the forward model) or `'doc'`

**Returns:** Warped image (uint16)

### Classes

#### `ParameterDialog`
Tkinter dialog collecting image dimensions, I/O batch size, crop/group sizes, FOV count and
centres, camera parameters, PSF/fit settings, rotation and scale toggles, outlier threshold,
and output options (batch TIFF, verification plots, BigTIFF).

> `multi_fov_align_lib.py` defines a separate, older `ParameterDialog` used by its
> standalone `AlignmentPipeline`. The two are not interchangeable.

#### `GMMAlignPipeline`
Main pipeline orchestrating the complete GMM alignment workflow (FOV selection → spot detection → Gaussian fit → GMM registration → spline warp → output).

**Constructor:** `GMMAlignPipeline(params_dict)`

**Methods:**
- `run()` — Execute the full pipeline

---

## multi_fov_align_lib.py

Support library imported by `multi_fov_align.py`. Not intended to be run directly
(it does have a `main()` for the legacy standalone alignment pipeline).

### Transform Functions

#### `spline_warp_2d(image, params, output_shape=None, order=5)`
Quintic B-spline affine warp. The transform backend used by the current pipeline.

#### `fourier_affine_2d(image, params, output_shape=None)`
Fourier triple-shear rotation plus frequency-domain shift.

#### `fourier_shift_2d(image, tx, ty)`
Pure Fourier sub-pixel translation.

#### `apply_transform_by_mode(image, params, mode, output_shape=None)`
Dispatch to one of the three backends; `mode` ∈ `'spline_warp'`, `'fourier_affine'`, `'fourier_shift'`.

#### `transform_coordinates(x, y, params)`
Apply the forward affine model to point coordinates.

### Utilities

#### `compute_crop_regions(fov_centers, crop_size, img_h, img_w)`
Convert FOV centres into clipped crop rectangles.

#### `fix_outlier_params(batch_params, threshold_sigma, label_name="")`
MAD-based outlier detection with neighbour interpolation.

### Classes

- `InteractiveFOVSelector` — OpenCV FOV-centre selection with contrast controls (used by `multi_fov_align.py`)
- `ParameterDialog`, `SaveOptionsDialog` — Tkinter dialogs for the legacy pipeline
- `IntensityNormalizer`, `SpotDetector`, `RobustAlignmentEngine`, `AlignmentPipeline` — legacy standalone alignment pipeline

---

## silm_spot_detection.py

### Functions

#### `detect_spots_single_frame(image, box_size, min_net_gradient, min_distance=None)`
Detect spots in a single frame using net gradient thresholding.

**Returns:** `(n, 2)` array of `[x, y]` coordinates

#### `detect_all_frames(fov_sum, box_size, threshold, min_distance=None)`
Run detection across all frames.

**Returns:** `(n, 3)` array of `[frame, x, y]`

#### `crop_rois(stack, detections, box_size)`
Extract ROI patches at detected positions.

**Returns:** `(n, box_size, box_size)` float32 array

#### `convert_to_photons(fov, sensitivity, baseline, em_gain, qe, clip_negative=True)`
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

#### `SiLMZFitterDLL(dll_path, iterations=100, fit_mode=1, n_z_starts=100)`
SiLM least-squares (LSE) z-fitter with multi-start Levenberg-Marquardt.

- `n_z_starts <= 1` — a single LM fit from the midpoint of `[zmin, zmax]`
- `n_z_starts >= 2` — that many uniformly spaced starts, keeping the global LSE-best

**Methods:**
- `fit(Fsimarr, anglerTE, absrTE, zfact, zmin, zmax)` → `(fitresult, fiterror)`
  - `fitresult`: `(n, 2)` — `[z_nm, A_scale]`
  - `fiterror`: `(n, 3)` — `[LSE residual, CRLB_var_z, CRLB_var_A]`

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

#### `compute_drift_xy(frames, x, y, window_size, pixel_size_xy, frame_range=None, upsample_factor=100, progress_cb=None)`
RCC-based XY drift computation.

**Returns:** `(drift_x, drift_y, all_frames)`

#### `align_two_clouds(x1, y1, x2, y2, pixel_size=50.0, upsample_factor=100)`
Cross-correlation alignment between two point clouds.

**Returns:** `(dx_nm, dy_nm, cc_value)`

#### `compute_silm_params(angles_deg, wavelength=639.0, n_med=1.331, n_ox=1.456, n_si=3.856, d_ox=481.0)`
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
