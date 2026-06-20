"""
Multi-FOV Alignment v4 — High-Fidelity Interpolation (Flexible 3/4 FOV)
Multi-FOV Alignment Pipeline — High-Fidelity Interpolation (Flexible 3/4 FOV)

★ Supports 3 or 4 FOV alignment, FOV2 as reference
★ New: post-alignment overlay (pixel sum) combined FOV output
★ New: toggleable rotation (angle) and scaling (scale) computation

★ Three high-quality transform modes (solving warpAffine blurring):
  1. spline_warp    — 2D quintic B-spline interpolation, full affine, peak retention ≈97% (recommended)
  2. fourier_affine — Fourier triple-shear rotation + frequency-domain shift, theoretically optimal
  3. fourier_shift  — Fourier sub-pixel shift only, rotation/scale stored as residual (pure translation)

Dependencies: numpy opencv-python tifffile scipy matplotlib
"""
# Author: LI Hangfeng



import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import cv2
from scipy.interpolate import CubicSpline
from scipy.ndimage import (gaussian_filter, maximum_filter, label,
                           center_of_mass, map_coordinates, zoom as ndizoom)
from scipy.spatial import cKDTree
import tifffile
import os
import random
import matplotlib
import matplotlib.pyplot as plt
import traceback



def _screen_scale():
    """Get scale factor based on screen size (reference: 1920x1080)."""
    try:
        _r = tk.Tk(); _r.withdraw()
        sw = _r.winfo_screenwidth(); sh = _r.winfo_screenheight()
        _r.destroy()
        return min(sw / 1920, sh / 1080, 1.0)
    except Exception:
        return 1.0

_SSCALE = _screen_scale()


# =============================================================================
# Transform Modes
# =============================================================================
TRANSFORM_MODES = {
    'spline_warp':    '2D Quintic B-spline (full affine, recommended)',
    'fourier_affine': 'Fourier triple-shear rotation + shift (theoretically optimal)',
    'fourier_shift':  'Fourier sub-pixel shift (translation only, rotation/scale as residual)',
}


# =============================================================================
# High-Fidelity Transform Functions
# =============================================================================

# ---------- Fourier shift ----------
def fourier_shift_2d(image, tx, ty):
    """Fourier sub-pixel shift (mathematically lossless, zero-padding to eliminate periodic boundary artifacts)."""
    h, w = image.shape
    img_f = image.astype(np.float64)
    pad_y = min(max(int(np.ceil(abs(ty))) + 16, 16), h)
    pad_x = min(max(int(np.ceil(abs(tx))) + 16, 16), w)
    padded = np.pad(img_f, ((pad_y, pad_y), (pad_x, pad_x)),
                    mode='constant', constant_values=0)
    ph, pw = padded.shape
    fy = np.fft.fftfreq(ph).reshape(-1, 1)
    fx = np.fft.fftfreq(pw).reshape(1, -1)
    phase = np.exp(2j * np.pi * (fx * tx + fy * ty))
    shifted = np.real(np.fft.ifft2(np.fft.fft2(padded) * phase))
    result = shifted[pad_y:pad_y + h, pad_x:pad_x + w]
    return np.clip(result, 0, 65535).astype(np.uint16)


# ---------- Fourier triple-shear rotation ----------
def _fourier_shear_rows(img, amount, cy):
    h, w = img.shape
    fx = np.fft.fftfreq(w).reshape(1, -1)
    rows = np.arange(h, dtype=np.float64).reshape(-1, 1)
    shifts = amount * (rows - cy)
    F = np.fft.fft(img, axis=1)
    return np.real(np.fft.ifft(F * np.exp(2j * np.pi * fx * shifts), axis=1))


def _fourier_shear_cols(img, amount, cx):
    h, w = img.shape
    fy = np.fft.fftfreq(h).reshape(-1, 1)
    cols = np.arange(w, dtype=np.float64).reshape(1, -1)
    shifts = amount * (cols - cx)
    F = np.fft.fft(img, axis=0)
    return np.real(np.fft.ifft(F * np.exp(2j * np.pi * fy * shifts), axis=0))


def fourier_rotate_2d(img, angle):
    """Triple-shear Fourier rotation (about image center, theoretically exact)."""
    if abs(angle) < 1e-10:
        return img.copy()
    h, w = img.shape
    t = -np.tan(angle / 2.0)
    s = np.sin(angle)
    max_shift = max(abs(t) * h, abs(s) * w) / 2
    pad = int(np.ceil(max_shift)) + 8
    padded = np.pad(img, pad, mode='constant', constant_values=0)
    ph, pw = padded.shape
    cy, cx = ph / 2.0, pw / 2.0
    result = _fourier_shear_rows(padded, t, cy)
    result = _fourier_shear_cols(result, s, cx)
    result = _fourier_shear_rows(result, t, cy)
    return result[pad:pad + h, pad:pad + w]


def _compute_effective_translation(tx, ty, angle, scale, cx, cy):
    ca, sa = np.cos(angle), np.sin(angle)
    inv_s = 1.0 / scale if abs(scale) > 1e-12 else 1.0
    dtx = tx - cx
    dty = ty - cy
    rx = ca * dtx + sa * dty
    ry = -sa * dtx + ca * dty
    return cx + inv_s * rx, cy + inv_s * ry


def fourier_affine_2d(image, params, output_shape=None):
    """Fourier-domain full affine transform."""
    h, w = image.shape
    if output_shape is None:
        output_shape = (h, w)
    oh, ow = output_shape
    tx, ty = params['tx'], params['ty']
    angle = params['angle']
    scale = params['scale']

    img = image.astype(np.float64)
    cx, cy = w / 2.0, h / 2.0
    tx_eff, ty_eff = _compute_effective_translation(tx, ty, angle, scale, cx, cy)

    if abs(scale - 1.0) > 1e-6:
        zoomed = ndizoom(img, 1.0 / scale, order=5)
        zh, zw = zoomed.shape
        tmp = np.zeros((h, w), dtype=np.float64)
        sy = max(0, (zh - h) // 2); dy = max(0, (h - zh) // 2)
        sx = max(0, (zw - w) // 2); dx = max(0, (w - zw) // 2)
        ch_ = min(h - dy, zh - sy); cw_ = min(w - dx, zw - sx)
        tmp[dy:dy + ch_, dx:dx + cw_] = zoomed[sy:sy + ch_, sx:sx + cw_]
        img = tmp

    img = fourier_rotate_2d(img, angle)

    pad_y = min(max(int(np.ceil(abs(ty_eff))) + 16, 16), h)
    pad_x = min(max(int(np.ceil(abs(tx_eff))) + 16, 16), w)
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x)), mode='constant')
    ph, pw = padded.shape
    fy = np.fft.fftfreq(ph).reshape(-1, 1)
    fx = np.fft.fftfreq(pw).reshape(1, -1)
    shifted = np.real(np.fft.ifft2(
        np.fft.fft2(padded) * np.exp(2j * np.pi * (fx * tx_eff + fy * ty_eff))))
    img = shifted[pad_y:pad_y + h, pad_x:pad_x + w]

    result = np.zeros((oh, ow), dtype=np.float64)
    ch_ = min(oh, h); cw_ = min(ow, w)
    result[:ch_, :cw_] = img[:ch_, :cw_]
    return np.clip(result, 0, 65535).astype(np.uint16)


# ---------- 2D Quintic B-spline ----------
def spline_warp_2d(image, params, output_shape=None, order=5):
    """2D B-spline interpolation affine transform."""
    h, w = image.shape
    if output_shape is None:
        output_shape = (h, w)
    oh, ow = output_shape
    M = RobustAlignmentEngine.compose_matrix(params).astype(np.float64)
    out_rows, out_cols = np.mgrid[0:oh, 0:ow].astype(np.float64)
    src_cols = M[0, 0] * out_cols + M[0, 1] * out_rows + M[0, 2]
    src_rows = M[1, 0] * out_cols + M[1, 1] * out_rows + M[1, 2]
    result = map_coordinates(
        image.astype(np.float64),
        [src_rows, src_cols],
        order=order, mode='constant', cval=0.0, prefilter=True)
    return np.clip(result, 0, 65535).astype(np.uint16)


# ---------- Unified interface ----------
def apply_transform_by_mode(image, params, mode, output_shape=None):
    """Apply transform by mode. Returns (transformed_image, residual_params)"""
    tx, ty, angle, scale = params['tx'], params['ty'], params['angle'], params['scale']
    if output_shape is None:
        output_shape = image.shape

    if mode == 'spline_warp':
        out = spline_warp_2d(image, params, output_shape)
        residual = {'tx': 0.0, 'ty': 0.0, 'angle': 0.0, 'scale': 1.0}
        return out, residual

    elif mode == 'fourier_affine':
        out = fourier_affine_2d(image, params, output_shape)
        residual = {'tx': 0.0, 'ty': 0.0, 'angle': 0.0, 'scale': 1.0}
        return out, residual

    elif mode == 'fourier_shift':
        out = fourier_shift_2d(image, tx, ty)
        if output_shape != image.shape:
            oh, ow = output_shape
            tmp = np.zeros((oh, ow), dtype=np.uint16)
            ch_ = min(oh, out.shape[0]); cw_ = min(ow, out.shape[1])
            tmp[:ch_, :cw_] = out[:ch_, :cw_]
            out = tmp
        residual = {'tx': 0.0, 'ty': 0.0, 'angle': angle, 'scale': scale}
        return out, residual

    else:
        raise ValueError(f"Unknown transform mode: {mode}")


def transform_coordinates(x, y, params):
    """Transform localization coordinates from mov to ref coordinate system."""
    tx, ty = params['tx'], params['ty']
    a, s = params['angle'], params['scale']
    ca, sa = np.cos(a), np.sin(a)
    x_t, y_t = x - tx, y - ty
    inv_s = 1.0 / s if abs(s) > 1e-12 else 1.0
    return inv_s * (ca * x_t + sa * y_t), inv_s * (-sa * x_t + ca * y_t)


# =============================================================================
# Parameter Dialog (supports 3/4 FOV, with angle/scale toggles)
# =============================================================================
class ParameterDialog:
    def __init__(self):
        self.result = None
        self.root = tk.Tk()
        self.root.title("Settings — FOV Alignment v4 High-Fidelity (3/4 FOV)")
        self.root.resizable(True, True)
        self._center_window(640, 800)
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.root.mainloop()

    def _center_window(self, w, h):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        # Scale to fit screen (reference: 1920x1080)
        scale = min(sw / 1920, sh / 1080, 1.0)
        w = int(w * scale)
        h = int(h * scale)
        self.root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _build_ui(self):
        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill='both', expand=True)

        ttk.Label(frame, text="Image Parameters (v4 High-Fidelity Interpolation, 3/4 FOV)",
                  font=('Arial', 13, 'bold')).grid(
            row=0, column=0, columnspan=4, pady=(0, 10))

        # --- Basic Parameters ---
        ttk.Label(frame, text="Basic Parameters", font=('Arial', 11, 'bold')).grid(
            row=1, column=0, columnspan=4, sticky='w', pady=(5, 3))

        for i, (lb, dv) in enumerate([
            ("Channels:", "10000"), ("Image Width:", "512"), ("Image Height:", "512")]):
            ttk.Label(frame, text=lb).grid(row=2+i, column=0, sticky='e', padx=5, pady=3)
        self.basic_vars_l = []
        for i, dv in enumerate(["10000", "512", "512"]):
            var = tk.StringVar(value=dv)
            ttk.Entry(frame, textvariable=var, width=10).grid(row=2+i, column=1, sticky='w', padx=5)
            self.basic_vars_l.append(var)

        for i, (lb, dv) in enumerate([
            ("I/O Batch:", "200"), ("Crop Size:", "180"), ("Spot Thr %:", "50")]):
            ttk.Label(frame, text=lb).grid(row=2+i, column=2, sticky='e', padx=5, pady=3)
        self.basic_vars_r = []
        for i, dv in enumerate(["200", "180", "50"]):
            var = tk.StringVar(value=dv)
            ttk.Entry(frame, textvariable=var, width=10).grid(row=2+i, column=3, sticky='w', padx=5)
            self.basic_vars_r.append(var)

        # --- Alignment Parameters ---
        ttk.Separator(frame, orient='horizontal').grid(
            row=5, column=0, columnspan=4, sticky='ew', pady=8)
        ttk.Label(frame, text="Alignment Parameters", font=('Arial', 11, 'bold')).grid(
            row=6, column=0, columnspan=4, sticky='w', pady=(0, 3))

        ttk.Label(frame, text="Align Interval (frames):").grid(row=7, column=0, sticky='e', padx=5)
        self.var_align_every = tk.StringVar(value="200")
        ttk.Entry(frame, textvariable=self.var_align_every, width=10).grid(row=7, column=1, sticky='w', padx=5)

        ttk.Label(frame, text="Outlier Threshold (σ):").grid(row=7, column=2, sticky='e', padx=5)
        self.var_outlier_thresh = tk.StringVar(value="3.0")
        ttk.Entry(frame, textvariable=self.var_outlier_thresh, width=10).grid(row=7, column=3, sticky='w', padx=5)

        # --- ★ Rotation/Scale Toggles (new) ---
        ttk.Separator(frame, orient='horizontal').grid(
            row=8, column=0, columnspan=4, sticky='ew', pady=8)
        ttk.Label(frame, text="★ Alignment Component Toggles",
                  font=('Arial', 11, 'bold'), foreground='#006600').grid(
            row=9, column=0, columnspan=4, sticky='w', pady=(0, 3))

        self.var_enable_angle = tk.BooleanVar(value=True)
        self.var_enable_scale = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Compute rotation (angle)  — disabled means angle=0",
                        variable=self.var_enable_angle).grid(
            row=10, column=0, columnspan=4, sticky='w', padx=20, pady=2)
        ttk.Checkbutton(frame, text="Compute scale factor  — disabled means scale=1",
                        variable=self.var_enable_scale).grid(
            row=11, column=0, columnspan=4, sticky='w', padx=20, pady=2)

        # --- Transform Mode ---
        ttk.Separator(frame, orient='horizontal').grid(
            row=12, column=0, columnspan=4, sticky='ew', pady=8)
        ttk.Label(frame, text="★ Image Transform Mode",
                  font=('Arial', 11, 'bold'), foreground='#CC3300').grid(
            row=13, column=0, columnspan=4, sticky='w', pady=(0, 3))

        self.var_transform_mode = tk.StringVar(value='spline_warp')
        for i, (key, desc) in enumerate(TRANSFORM_MODES.items()):
            ttk.Radiobutton(frame, text=desc,
                            variable=self.var_transform_mode, value=key).grid(
                row=14+i, column=0, columnspan=4, sticky='w', padx=20, pady=1)

        # --- Number of FOVs Selection ---
        ttk.Separator(frame, orient='horizontal').grid(
            row=17, column=0, columnspan=4, sticky='ew', pady=8)

        fov_num_frame = ttk.Frame(frame)
        fov_num_frame.grid(row=18, column=0, columnspan=4, sticky='w', pady=(0, 3))
        ttk.Label(fov_num_frame, text="Number of FOVs",
                  font=('Arial', 11, 'bold')).pack(side='left')
        self.var_num_fovs = tk.IntVar(value=3)
        ttk.Radiobutton(fov_num_frame, text="3 FOV", variable=self.var_num_fovs,
                        value=3, command=self._toggle_fov4).pack(side='left', padx=(15, 5))
        ttk.Radiobutton(fov_num_frame, text="4 FOV", variable=self.var_num_fovs,
                        value=4, command=self._toggle_fov4).pack(side='left', padx=5)

        # --- FOV Centers ---
        ttk.Label(frame, text="FOV Center Coordinates (x, y)",
                  font=('Arial', 11, 'bold')).grid(
            row=19, column=0, columnspan=4, sticky='w', pady=(5, 3))

        fov_defaults = [(400, 414), (261, 273), (119, 130), (82, 106)]
        fov_labels = ["FOV1:", "FOV2 (ref):", "FOV3:", "FOV4:"]
        self.fov_vars = []
        self.fov4_widgets = []
        for i, (dx, dy) in enumerate(fov_defaults):
            ttk.Label(frame, text=fov_labels[i]).grid(row=20+i, column=0, sticky='e', padx=5, pady=3)
            xv, yv = tk.StringVar(value=str(dx)), tk.StringVar(value=str(dy))
            lx = ttk.Label(frame, text="x=")
            lx.grid(row=20+i, column=1, sticky='w', padx=(5, 0))
            ex = ttk.Entry(frame, textvariable=xv, width=7)
            ex.grid(row=20+i, column=1, sticky='e', padx=5)
            ly = ttk.Label(frame, text="y=")
            ly.grid(row=20+i, column=2, sticky='w', padx=(5, 0))
            ey = ttk.Entry(frame, textvariable=yv, width=7)
            ey.grid(row=20+i, column=2, sticky='e', padx=5)
            self.fov_vars.append((xv, yv))
            if i == 3:
                self.fov4_widgets = [lx, ex, ly, ey]

        # Store FOV4 label separately
        self.fov4_label = frame.grid_slaves(row=23, column=0)

        # Initially hide FOV4 if num_fovs == 3
        self._toggle_fov4()

        ttk.Label(frame, text="Tip: Disabling rotation/scale speeds up alignment and reduces degrees of freedom, suitable for translation-only scenarios",
                  foreground='#0066AA', wraplength=560).grid(
            row=25, column=0, columnspan=4, pady=(8, 0))

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=26, column=0, columnspan=4, pady=12)
        ttk.Button(btn_frame, text="OK", command=self._on_ok, width=12).pack(side='left', padx=10)
        ttk.Button(btn_frame, text="Cancel", command=self._on_cancel, width=12).pack(side='left', padx=10)

    def _toggle_fov4(self):
        show = self.var_num_fovs.get() == 4
        for w in self.fov4_widgets:
            if show:
                w.grid()
            else:
                w.grid_remove()
        for w in self.fov4_label:
            if show:
                w.grid()
            else:
                w.grid_remove()

    def _on_ok(self):
        try:
            ae = int(self.var_align_every.get())
            ot = float(self.var_outlier_thresh.get())
            if ae < 1: raise ValueError("Align interval must be >= 1")
            if ot < 0: raise ValueError("Outlier threshold must be >= 0")
            num_fovs = self.var_num_fovs.get()
            self.result = {
                'ch': int(self.basic_vars_l[0].get()),
                'w': int(self.basic_vars_l[1].get()),
                'h': int(self.basic_vars_l[2].get()),
                'batch_size': int(self.basic_vars_r[0].get()),
                'crop_size': int(self.basic_vars_r[1].get()),
                'spot_threshold_pct': float(self.basic_vars_r[2].get()),
                'align_every': ae,
                'outlier_threshold': ot,
                'transform_mode': self.var_transform_mode.get(),
                'enable_angle': self.var_enable_angle.get(),
                'enable_scale': self.var_enable_scale.get(),
                'num_fovs': num_fovs,
                'fov_centers': [
                    (int(self.fov_vars[i][0].get()), int(self.fov_vars[i][1].get()))
                    for i in range(num_fovs)],
            }
            self.root.destroy()
        except ValueError as e:
            messagebox.showerror("Error", str(e))

    def _on_cancel(self):
        self.result = None
        self.root.destroy()


# =============================================================================
# Save Options Dialog
# =============================================================================
class SaveOptionsDialog:
    def __init__(self, num_fovs=3):
        self.num_fovs = num_fovs
        self.result = None
        self.root = tk.Tk()
        self.root.title("Save Options")
        self.root.resizable(True, True)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        scale = min(sw / 1920, sh / 1080, 1.0)
        ww, wh = int(500 * scale), int(440 * scale)
        self.root.geometry(f"{ww}x{wh}+{(sw-ww)//2}+{(sh-wh)//2}")
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.root.mainloop()

    def _build_ui(self):
        f = ttk.Frame(self.root, padding=20)
        f.pack(fill='both', expand=True)
        ttk.Label(f, text=f"Select Output ({self.num_fovs} FOV)", font=('Arial', 13, 'bold')).pack(pady=(0, 12))
        self.vars = {}
        for key, txt, dfl in [
            ('save_batch_aligned', f'Batch alignment (FOV*_batch_aligned.tif)', True),
            ('save_spline_aligned', f'Spline per-frame alignment (FOV*_spline_align.tif)', True),
            ('save_combined', '★ Combined FOV overlay (combined_sum.tif, pixel sum)', True),
            ('save_spline_plot', 'Parameter curve plot (spline_params.png)', True),
            ('save_verify_plots', 'Verification plots (verify_*.png)', True),
            ('save_params_csv', 'Full transform parameter CSV', True),
            ('save_residual_csv', 'Residual parameter CSV (for coordinate post-processing)', False),
        ]:
            v = tk.BooleanVar(value=dfl)
            ttk.Checkbutton(f, text=txt, variable=v).pack(anchor='w', pady=2, padx=10)
            self.vars[key] = v
        ttk.Separator(f, orient='horizontal').pack(fill='x', pady=8)
        self.var_fmt = tk.StringVar(value='tif')
        ff = ttk.Frame(f)
        ff.pack(anchor='w', padx=10)
        ttk.Label(ff, text="TIF Format:").pack(side='left')
        ttk.Radiobutton(ff, text="TIFF", variable=self.var_fmt, value='tif').pack(side='left', padx=6)
        ttk.Radiobutton(ff, text="BigTIFF (>4GB)", variable=self.var_fmt, value='bigtiff').pack(side='left', padx=6)
        bf = ttk.Frame(f)
        bf.pack(pady=12)
        ttk.Button(bf, text="OK", command=self._ok, width=10).pack(side='left', padx=8)
        ttk.Button(bf, text="Skip", command=self._skip, width=10).pack(side='left', padx=8)
        ttk.Button(bf, text="Cancel", command=self._on_cancel, width=10).pack(side='left', padx=8)

    def _ok(self):
        self.result = {k: v.get() for k, v in self.vars.items()}
        self.result['tif_format'] = self.var_fmt.get()
        self.root.destroy()

    def _skip(self):
        self.result = {k: False for k in self.vars}
        self.result['tif_format'] = 'tif'
        self.root.destroy()

    def _on_cancel(self):
        self.result = None
        self.root.destroy()


# =============================================================================
# Interactive FOV Center Selector (supports 3/4 FOV)
# =============================================================================
class InteractiveFOVSelector:
    ALL_COLORS = [(255, 100, 100), (100, 255, 100), (100, 100, 255), (255, 200, 50)]
    ALL_LABELS = ["FOV1", "FOV2 (ref)", "FOV3", "FOV4"]

    def __init__(self, dat_file, img_w, img_h, initial_centers, initial_crop_size):
        self.dat_file, self.img_w, self.img_h = dat_file, img_w, img_h
        self.num_fovs = len(initial_centers)
        self.circle_centers = list(initial_centers)
        self.circle_radius = initial_crop_size // 2
        self.dragging_idx = -1
        self.pct_low, self.pct_high = 1, 100
        self.gamma_x10, self.clahe_x10 = 10, 0
        with open(dat_file, "rb") as f:
            raw = np.fromfile(f, dtype=np.uint16, count=img_h * img_w)
        self.frame_f = raw.reshape((img_h, img_w)).astype(np.float64)
        self.base_image = None
        self._update_base()

    def _update_base(self):
        vmin = np.percentile(self.frame_f, self.pct_low)
        vmax = np.percentile(self.frame_f, self.pct_high)
        if vmax - vmin < 1e-6: vmax = vmin + 1.0
        n = np.clip((self.frame_f - vmin) / (vmax - vmin), 0, 1)
        g = max(0.01, self.gamma_x10 / 10.0)
        u8 = (np.power(n, g) * 255).astype(np.uint8)
        cl = self.clahe_x10 / 10.0
        if cl > 0.05:
            u8 = cv2.createCLAHE(clipLimit=cl, tileGridSize=(8, 8)).apply(u8)
        self.base_image = cv2.merge([u8, u8, u8])

    def _on_pct_low(self, v):
        self.pct_low = v
        if self.pct_low >= self.pct_high: self.pct_high = min(100, self.pct_low + 1)
        self._update_base()

    def _on_pct_high(self, v):
        self.pct_high = v
        if self.pct_high <= self.pct_low: self.pct_low = max(0, self.pct_high - 1)
        self._update_base()

    def _on_gamma(self, v):
        self.gamma_x10 = max(1, v); self._update_base()

    def _on_clahe(self, v):
        self.clahe_x10 = v; self._update_base()

    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for i, (cx, cy) in enumerate(self.circle_centers):
                if np.sqrt((cx - x)**2 + (cy - y)**2) < self.circle_radius:
                    self.dragging_idx = i; break
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging_idx >= 0:
            self.circle_centers[self.dragging_idx] = (
                max(0, min(x, self.img_w - 1)), max(0, min(y, self.img_h - 1)))
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging_idx = -1

    def run(self):
        root = tk.Tk(); root.title("Instructions"); root.resizable(False, False)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        scale = min(sw / 1920, sh / 1080, 1.0)
        ww, wh = int(520 * scale), int(200 * scale)
        root.geometry(f"{ww}x{wh}+{(sw-ww)//2}+{(sh-wh)//2}")
        tk.Label(root, text=(
            f"Drag circles to move FOV centers ({self.num_fovs} FOV)\n"
            "U/D = adjust radius    Q = OK\n"
            "Trackbars adjust contrast: Low%, High%, Gamma, CLAHE"),
            justify='left', font=('Consolas', 11)).pack(padx=20, pady=15)
        tk.Button(root, text="Got it", command=root.destroy, width=10).pack(pady=5)
        root.mainloop()

        win = "FOV Center Selector | Q=confirm"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(self.img_w, int(sw * 0.6)), min(self.img_h, int(sh * 0.8)))
        cv2.setMouseCallback(win, self._mouse_cb)
        cv2.createTrackbar("Low%", win, self.pct_low, 49, self._on_pct_low)
        cv2.createTrackbar("High%", win, self.pct_high, 100, self._on_pct_high)
        cv2.createTrackbar("Gamma(x10)", win, self.gamma_x10, 50, self._on_gamma)
        cv2.createTrackbar("CLAHE(x10)", win, self.clahe_x10, 40, self._on_clahe)

        while True:
            disp = self.base_image.copy()
            for i in range(self.num_fovs):
                cx, cy = self.circle_centers[i]
                c = self.ALL_COLORS[i]
                cv2.circle(disp, (cx, cy), self.circle_radius, c, 2)
                cv2.line(disp, (cx-8, cy), (cx+8, cy), c, 1)
                cv2.line(disp, (cx, cy-8), (cx, cy+8), c, 1)
                ly = cy - self.circle_radius - 8
                if ly < 15: ly = cy + self.circle_radius + 20
                cv2.putText(disp, f"{self.ALL_LABELS[i]} ({cx},{cy})",
                            (cx-40, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
            cv2.imshow(win, disp)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('u'): self.circle_radius += 5
            elif key == ord('d'): self.circle_radius = max(5, self.circle_radius - 5)
            elif key == ord('q'): break

        cv2.destroyAllWindows()
        for _ in range(5): cv2.waitKey(1)
        print(f"  FOV centers: {self.circle_centers}, radius: {self.circle_radius}")
        return self.circle_centers, self.circle_radius


# =============================================================================
# Intensity Normalization + Spot Detection
# =============================================================================
class IntensityNormalizer:
    @staticmethod
    def full_normalize(img):
        f = img.astype(np.float64)
        vmin, vmax = np.percentile(f, 1), np.percentile(f, 99.5)
        if vmax - vmin < 1e-6: return np.zeros(img.shape, dtype=np.uint8)
        u8 = (np.clip((f - vmin) / (vmax - vmin), 0, 1) * 255).astype(np.uint8)
        return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(u8)


class SpotDetector:
    @staticmethod
    def detect_spots_subpixel(img, threshold_pct=50, min_distance=5,
                               sigma_detect=1.5, roi_half=4):
        f = img.astype(np.float64)
        sm = gaussian_filter(f, sigma=sigma_detect)
        mask = sm > np.percentile(sm, threshold_pct)
        peaks = (sm == maximum_filter(sm, size=min_distance*2+1)) & mask
        coords = np.argwhere(peaks)
        if len(coords) == 0: return np.array([]).reshape(0, 2)
        h, w = f.shape
        refined = []
        for py, px in coords:
            y0, y1 = max(0, py-roi_half), min(h, py+roi_half+1)
            x0, x1 = max(0, px-roi_half), min(w, px+roi_half+1)
            roi = f[y0:y1, x0:x1] - np.min(f[y0:y1, x0:x1])
            total = roi.sum()
            if total < 1e-6: refined.append((float(py), float(px))); continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            refined.append((np.sum(yy*roi)/total, np.sum(xx*roi)/total))
        return np.array(refined)


# =============================================================================
# Alignment Engine (with enable_angle / enable_scale support)
# =============================================================================
class RobustAlignmentEngine:
    def __init__(self, spot_threshold_pct=50, enable_angle=True, enable_scale=True):
        self.spot_threshold_pct = spot_threshold_pct
        self.enable_angle = enable_angle
        self.enable_scale = enable_scale
        self.normalizer = IntensityNormalizer()
        self.detector = SpotDetector()

    def _mask_params(self, params):
        """Apply enable_angle / enable_scale toggles, force zero/one."""
        p = params.copy()
        if not self.enable_angle:
            p['angle'] = 0.0
        if not self.enable_scale:
            p['scale'] = 1.0
        return p

    def _mask_matrix(self, M):
        """Decompose matrix parameters, apply mask, recompose matrix."""
        p = self.decompose_matrix(M)
        p = self._mask_params(p)
        return self.compose_matrix(p), p

    def _get_ecc_motion_type(self):
        """Select ECC motion model based on toggles.
        - angle=off, scale=off → TRANSLATION (shift only, 2 DOF)
        - angle=on,  scale=off → EUCLIDEAN  (shift+rotation, 3 DOF)
        - angle=on,  scale=on  → EUCLIDEAN  (shift+rotation+implicit scale, refined by spots)
        - angle=off, scale=on  → EUCLIDEAN  (use EUCLIDEAN, then mask angle)
        Note: OpenCV ECC has no "shift+scale without rotation" mode, so use EUCLIDEAN then mask.
        """
        if not self.enable_angle and not self.enable_scale:
            return cv2.MOTION_TRANSLATION
        else:
            return cv2.MOTION_EUCLIDEAN

    def align(self, ref, mov, verbose=True):
        ref_n = self.normalizer.full_normalize(ref)
        mov_n = self.normalizer.full_normalize(mov)
        if verbose:
            print(f"      Normalize: ref=[{ref.min():.0f},{ref.max():.0f}] mov=[{mov.min():.0f},{mov.max():.0f}]")
            flags = []
            flags.append(f"angle={'ON' if self.enable_angle else 'OFF'}")
            flags.append(f"scale={'ON' if self.enable_scale else 'OFF'}")
            print(f"      Toggles: {', '.join(flags)}")

        tx_ph, ty_ph = self._phase_corr(ref_n, mov_n)
        if verbose: print(f"      Phase correlation: tx={tx_ph:.2f}, ty={ty_ph:.2f}")

        M_sp, p_sp, nm = self._spot_match(ref, mov, ref_n, mov_n, tx_ph, ty_ph, verbose)
        # mask angle/scale
        p_sp = self._mask_params(p_sp)
        M_sp = self.compose_matrix(p_sp)

        if nm >= 5:
            M_e, p_e = self._ecc(ref_n, mov_n, M_sp, verbose)
            if M_e is not None:
                p_e = self._mask_params(p_e)
                M_e = self.compose_matrix(p_e)
                return M_e, p_e, f"spot({nm})+ECC"
            return M_sp, p_sp, f"spot({nm})"

        if verbose: print(f"      Insufficient spots ({nm}), using phase+ECC")
        M_ph = np.eye(2, 3, dtype=np.float32); M_ph[0,2]=tx_ph; M_ph[1,2]=ty_ph
        M_e, p_e = self._ecc(ref_n, mov_n, M_ph, verbose)
        if M_e is not None:
            p_e = self._mask_params(p_e)
            M_e = self.compose_matrix(p_e)
            return M_e, p_e, "phase+ECC"
        p_ph = {'tx': tx_ph, 'ty': ty_ph, 'angle': 0.0, 'scale': 1.0}
        return M_ph, p_ph, "phase_only"

    def _phase_corr(self, ref_u8, mov_u8):
        h, w = ref_u8.shape
        win = np.outer(np.hanning(h), np.hanning(w))
        Fr = np.fft.fft2(ref_u8.astype(np.float64) * win)
        Fm = np.fft.fft2(mov_u8.astype(np.float64) * win)
        cross = Fr * np.conj(Fm)
        mag = np.abs(cross); mag[mag<1e-10]=1e-10
        corr = np.real(np.fft.ifft2(cross / mag))
        py, px = np.unravel_index(np.argmax(corr), corr.shape)
        if py > h//2: py -= h
        if px > w//2: px -= w
        return float(px), float(py)

    def _spot_match(self, ref_raw, mov_raw, ref_n, mov_n, tx_i, ty_i, verbose):
        sr = self.detector.detect_spots_subpixel(ref_raw, self.spot_threshold_pct)
        sm = self.detector.detect_spots_subpixel(mov_raw, self.spot_threshold_pct)
        if verbose: print(f"      Spots: ref={len(sr)}, mov={len(sm)}")
        zero = (np.eye(2,3,dtype=np.float32), {'tx':0.,'ty':0.,'angle':0.,'scale':1.})
        if len(sr)<5 or len(sm)<5: return *zero, 0
        sms = sm.copy(); sms[:,0]+=ty_i; sms[:,1]+=tx_i
        tree = cKDTree(sr); d, idx = tree.query(sms, k=1)
        valid = d < 5.0
        if np.sum(valid)<4: valid = d < 10.0
        nm = int(np.sum(valid))
        if nm < 4: return *zero, nm
        pr = sr[idx[valid]][:,::-1].astype(np.float32).reshape(-1,1,2)
        pm = sm[valid][:,::-1].astype(np.float32).reshape(-1,1,2)

        # Select estimation method based on toggles
        if self.enable_angle or self.enable_scale:
            # Use estimateAffinePartial2D (shift+rotation+uniform scale)
            M, inl = cv2.estimateAffinePartial2D(pm, pr, method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0)
        else:
            # Translation only: use estimateAffinePartial2D then mask
            M, inl = cv2.estimateAffinePartial2D(pm, pr, method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0)

        if M is None: return *zero, 0
        ni = int(inl.sum()) if inl is not None else nm
        if verbose: print(f"      Matching: {nm} pairs, {ni} inliers")
        return M, self.decompose_matrix(M), ni

    def _ecc(self, ref_u8, mov_u8, M_init, verbose):
        try:
            motion_type = self._get_ecc_motion_type()
            if motion_type == cv2.MOTION_TRANSLATION:
                # MOTION_TRANSLATION needs 2x3 matrix, but only optimizes tx/ty
                w = np.eye(2, 3, dtype=np.float32)
                w[0, 2] = M_init[0, 2]
                w[1, 2] = M_init[1, 2]
            else:
                w = M_init.copy().astype(np.float32)

            cc, r = cv2.findTransformECC(ref_u8, mov_u8, w, motion_type,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 5000, 1e-9), None, 5)
            if verbose:
                motion_name = {cv2.MOTION_TRANSLATION: 'TRANSLATION',
                               cv2.MOTION_EUCLIDEAN: 'EUCLIDEAN'}
                print(f"      ECC ({motion_name.get(motion_type, '?')}): cc={cc:.6f}")
            return r, self.decompose_matrix(r)
        except cv2.error as e:
            if verbose: print(f"      ECC failed: {e}")
            return None, None

    @staticmethod
    def decompose_matrix(M):
        return {'tx':float(M[0,2]),'ty':float(M[1,2]),
                'angle':float(np.arctan2(M[1,0],M[0,0])),
                'scale':float(np.sqrt(M[0,0]**2+M[1,0]**2))}

    @staticmethod
    def compose_matrix(params):
        a, s = params['angle'], params['scale']
        M = np.zeros((2, 3), dtype=np.float32)
        M[0,0]=s*np.cos(a); M[0,1]=-s*np.sin(a); M[0,2]=params['tx']
        M[1,0]=s*np.sin(a); M[1,1]=s*np.cos(a);  M[1,2]=params['ty']
        return M


# =============================================================================
# Helpers
# =============================================================================
def compute_crop_regions(fov_centers, crop_size, img_h, img_w):
    half = crop_size // 2
    regions = []
    for cx, cy in fov_centers:
        ys = max(0, cy - half); ye = ys + crop_size
        if ye > img_h: ye = img_h; ys = ye - crop_size
        xs = max(0, cx - half); xe = xs + crop_size
        if xe > img_w: xe = img_w; xs = xe - crop_size
        regions.append((ys, ye, xs, xe))
    return regions


def fix_outlier_params(batch_params, threshold_sigma, label_name=""):
    if threshold_sigma <= 0 or len(batch_params) < 3:
        return [p.copy() for p in batch_params], 0
    fixed = [p.copy() for p in batch_params]
    n_fixed = 0
    for key in ['tx', 'ty', 'angle', 'scale']:
        vals = np.array([p[key] for p in batch_params], dtype=np.float64)
        n = len(vals)
        med = np.median(vals)
        mad = np.median(np.abs(vals - med)) * 1.4826
        if mad < 1e-12: mad = np.std(vals)
        if mad < 1e-12: continue
        thr = threshold_sigma * mad
        is_out = np.abs(vals - med) > thr
        if not np.any(is_out): continue
        for i in range(n):
            if not is_out[i]: continue
            lv = next((vals[j] for j in range(i-1, -1, -1) if not is_out[j]), None)
            rv = next((vals[j] for j in range(i+1, n) if not is_out[j]), None)
            if lv is not None and rv is not None: nv = (lv + rv) / 2
            elif lv is not None: nv = lv
            elif rv is not None: nv = rv
            else: continue
            old = vals[i]; vals[i] = nv; fixed[i][key] = float(nv); n_fixed += 1
            print(f"      [Correction] {label_name} {key}[{i}]: {old:.6f} → {nv:.6f}")
    return fixed, n_fixed


# =============================================================================
# Main Pipeline (supports 3/4 FOV, angle/scale toggles)
# =============================================================================
class AlignmentPipeline:
    """
    General N-FOV alignment pipeline (N=3 or 4).
    FOV numbering: FOV1, FOV2 (reference), FOV3 [, FOV4]
    Reference index ref_idx = 1 (FOV2), others are moving FOVs.
    """

    REF_IDX = 1  # FOV2 is the reference

    def __init__(self, params):
        self.ch = params['ch']
        self.w, self.h = params['w'], params['h']
        self.batch_size = params['batch_size']
        self.crop_size = params['crop_size']
        self.fov_centers = params['fov_centers']
        self.num_fovs = params.get('num_fovs', len(self.fov_centers))
        self.spot_threshold_pct = params.get('spot_threshold_pct', 50)
        self.align_every = params.get('align_every', self.batch_size)
        self.outlier_threshold = params.get('outlier_threshold', 3.0)
        self.transform_mode = params.get('transform_mode', 'spline_warp')
        self.enable_angle = params.get('enable_angle', True)
        self.enable_scale = params.get('enable_scale', True)
        self.dat_file = self.output_dir = self.save_options = None
        self.engine = RobustAlignmentEngine(
            self.spot_threshold_pct,
            enable_angle=self.enable_angle,
            enable_scale=self.enable_scale)

        # moving FOV indices (all except ref)
        self.mov_indices = [i for i in range(self.num_fovs) if i != self.REF_IDX]

        # sample params per moving FOV: {mov_idx: [param_dict, ...]}
        self.sample_params = {i: [] for i in self.mov_indices}
        self.sample_methods = {i: [] for i in self.mov_indices}
        self.scf = []  # center frames (shared across all FOVs)

        # results (filled during spline align)
        self.result_fovs = {}  # {fov_idx: ndarray}

    def _fov_name(self, idx):
        """FOV display name."""
        suffix = " (ref)" if idx == self.REF_IDX else ""
        return f"FOV{idx+1}{suffix}"

    def run(self):
        print("=" * 60)
        print(f"  Multi-FOV Alignment v4 — {TRANSFORM_MODES[self.transform_mode]}")
        print(f"  Number of FOVs: {self.num_fovs}  Reference: FOV{self.REF_IDX+1}")
        angle_str = "ON" if self.enable_angle else "OFF (fixed 0)"
        scale_str = "ON" if self.enable_scale else "OFF (fixed 1)"
        print(f"  Rotation: {angle_str}  Scale: {scale_str}")
        print("=" * 60)
        if not self._select_file(): return
        if not self._select_output(): return
        self._interactive_fov()
        self._compute_params()
        self._fix_outliers()
        if not self._save_dialog(): return
        self._batch_align()
        self._spline_align()
        self._save_combined()
        self._verify()
        print("\n" + "=" * 60 + "\n  Done!\n" + "=" * 60)

    def _select_file(self):
        root = tk.Tk(); root.withdraw()
        self.dat_file = filedialog.askopenfilename(title="Select .dat file",
                            filetypes=[("DAT","*.dat"),("All","*.*")])
        root.destroy()
        if not self.dat_file: return False
        print(f"  File: {self.dat_file}")
        fs = os.path.getsize(self.dat_file)
        exp = self.ch * self.h * self.w * 2
        if fs < exp:
            self.ch = fs // (self.h * self.w * 2)
            print(f"  [Warning] Actual frames: {self.ch}")
        return True

    def _select_output(self):
        root = tk.Tk(); root.withdraw()
        self.output_dir = filedialog.askdirectory(title="Save Directory",
                            initialdir=os.path.dirname(self.dat_file))
        root.destroy()
        if not self.output_dir: return False
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"  Directory: {self.output_dir}")
        return True

    def _interactive_fov(self):
        sel = InteractiveFOVSelector(self.dat_file, self.w, self.h,
                                     self.fov_centers, self.crop_size)
        centers, radius = sel.run()
        self.fov_centers = [(int(c[0]), int(c[1])) for c in centers]
        nc = radius * 2
        if nc != self.crop_size:
            print(f"  Crop size: {self.crop_size} → {nc}")
            self.crop_size = nc

    def _save_dialog(self):
        d = SaveOptionsDialog(num_fovs=self.num_fovs)
        if d.result is None: return False
        self.save_options = d.result
        return True

    # ----- Compute Alignment Parameters -----
    def _compute_params(self):
        angle_str = "ON" if self.enable_angle else "OFF"
        scale_str = "ON" if self.enable_scale else "OFF"
        print(f"\n[Computing Alignment Parameters] every {self.align_every} frames, mode={self.transform_mode}, "
              f"{self.num_fovs} FOV, angle={angle_str}, scale={scale_str}")
        cr = compute_crop_regions(self.fov_centers, self.crop_size, self.h, self.w)
        starts = list(range(0, self.ch, self.align_every))
        fsz = self.h * self.w
        for si, s0 in enumerate(starts):
            s1 = min(s0 + self.align_every, self.ch)
            act = s1 - s0; ctr = s0 + act // 2
            print(f"\n  ━━ Sample {si+1}/{len(starts)} (frames {s0}-{s1-1}, center={ctr}) ━━")
            with open(self.dat_file, "rb") as f:
                f.seek(s0 * self.h * self.w * 2)
                bd = np.fromfile(f, dtype=np.uint16, count=act*fsz).reshape(act, self.h, self.w)
            # crop each FOV
            crops = [bd[:, ys:ye, xs:xe] for ys, ye, xs, xe in cr]
            means = [np.mean(c, axis=0).astype(np.float32) for c in crops]
            ref_mean = means[self.REF_IDX]

            self.scf.append(ctr)
            for mi in self.mov_indices:
                print(f"    [{self._fov_name(mi)}→{self._fov_name(self.REF_IDX)}]")
                _, p, mt = self.engine.align(ref_mean, means[mi])
                print(f"      tx={p['tx']:.3f} ty={p['ty']:.3f} "
                      f"ang={np.degrees(p['angle']):.4f}° sc={p['scale']:.6f} [{mt}]")
                self.sample_params[mi].append(p)
                self.sample_methods[mi].append(mt)
            del bd, crops

    def _fix_outliers(self):
        print(f"\n[Outlier correction] σ={self.outlier_threshold}")
        if self.outlier_threshold <= 0: return print("  Disabled")
        if len(self.scf) < 3: return print("  Fewer than 3 points")
        total_fixed = 0
        for mi in self.mov_indices:
            self.sample_params[mi], nf = fix_outlier_params(
                self.sample_params[mi], self.outlier_threshold, self._fov_name(mi))
            total_fixed += nf
        print(f"  Total corrections: {total_fixed}" if total_fixed > 0 else "  No outliers")

    # ----- Batch alignment -----
    def _batch_align(self):
        if not self.save_options.get('save_batch_aligned'):
            return print("\n[Batch alignment] Skip")
        print(f"\n[Batch alignment] {self.transform_mode}")
        cr = compute_crop_regions(self.fov_centers, self.crop_size, self.h, self.w)
        starts = list(range(0, self.ch, self.align_every))
        fsz = self.h * self.w; cs = self.crop_size

        # accumulators: {fov_idx: [batch_array, ...]}
        accum = {i: [] for i in range(self.num_fovs)}
        for si, s0 in enumerate(starts):
            s1 = min(s0 + self.align_every, self.ch); act = s1 - s0
            with open(self.dat_file, "rb") as f:
                f.seek(s0 * self.h * self.w * 2)
                bd = np.fromfile(f, dtype=np.uint16, count=act*fsz).reshape(act, self.h, self.w)
            stk = [bd[:, ys:ye, xs:xe].copy() for ys, ye, xs, xe in cr]
            del bd

            for fi_idx in range(self.num_fovs):
                if fi_idx == self.REF_IDX:
                    accum[fi_idx].append(stk[fi_idx])
                else:
                    out = np.zeros_like(stk[fi_idx])
                    for fi in range(act):
                        out[fi], _ = apply_transform_by_mode(
                            stk[fi_idx][fi], self.sample_params[fi_idx][si],
                            self.transform_mode, (cs, cs))
                    accum[fi_idx].append(out)
            print(f"  {min(s1, self.ch)}/{self.ch}", end='\r')
        print()
        bt = self.save_options.get('tif_format', 'tif') == 'bigtiff'
        for fi_idx in range(self.num_fovs):
            data = np.concatenate(accum[fi_idx])
            p = os.path.join(self.output_dir, f"FOV{fi_idx+1}_batch_aligned.tif")
            tifffile.imwrite(p, data, photometric='minisblack', bigtiff=bt)
            print(f"  {p} {data.shape}")

    # ----- Spline Per-Frame -----
    def _spline_align(self):
        need = (self.save_options.get('save_spline_aligned') or
                self.save_options.get('save_verify_plots') or
                self.save_options.get('save_combined'))
        if not need: return print("\n[Spline per-frame] Skip")
        print(f"\n[Spline per-frame] {self.transform_mode}")
        nodes = np.array(self.scf, dtype=np.float64)
        frames = np.arange(self.ch, dtype=np.float64)

        # Build per-frame params for each moving FOV
        fov_fp = {}  # {mov_idx: [param_dict_per_frame]}
        for mi in self.mov_indices:
            bp = self.sample_params[mi]
            if len(bp) < 2:
                fov_fp[mi] = [bp[0].copy()] * self.ch
            else:
                arrs = {k: np.array([p[k] for p in bp]) for k in ['tx','ty','angle','scale']}
                bc = 'clamped' if len(nodes) >= 3 else 'natural'
                spl = {k: CubicSpline(nodes, v, bc_type=bc) for k, v in arrs.items()}
                fov_fp[mi] = [{k: float(spl[k](f)) for k in ['tx','ty','angle','scale']}
                              for f in frames]
                print(f"  FOV{mi+1}: Spline {len(nodes)} nodes")

        if self.save_options.get('save_spline_plot'):
            self._plot_spline(nodes, frames, fov_fp)
        if self.save_options.get('save_params_csv'):
            self._save_csv(fov_fp, 'align_params.csv')

        cr = compute_crop_regions(self.fov_centers, self.crop_size, self.h, self.w)
        cs = self.crop_size; fsz = self.h * self.w; pbs = min(self.batch_size, 200)

        # Allocate result arrays
        results = {i: np.zeros((self.ch, cs, cs), dtype=np.uint16) for i in range(self.num_fovs)}
        residuals = {mi: [None] * self.ch for mi in self.mov_indices}

        for s0 in range(0, self.ch, pbs):
            s1 = min(s0 + pbs, self.ch); act = s1 - s0
            with open(self.dat_file, "rb") as f:
                f.seek(s0 * self.h * self.w * 2)
                bd = np.fromfile(f, dtype=np.uint16, count=act*fsz).reshape(act, self.h, self.w)
            for li in range(act):
                gi = s0 + li
                for fi_idx in range(self.num_fovs):
                    ys, ye, xs, xe = cr[fi_idx]
                    crop = bd[li, ys:ye, xs:xe]
                    if fi_idx == self.REF_IDX:
                        results[fi_idx][gi] = crop
                    else:
                        results[fi_idx][gi], res = apply_transform_by_mode(
                            crop, fov_fp[fi_idx][gi], self.transform_mode, (cs, cs))
                        residuals[fi_idx][gi] = res
            print(f"  {min(s1, self.ch)}/{self.ch}", end='\r')
            del bd
        print()

        if self.save_options.get('save_residual_csv'):
            self._save_residual_csv(residuals)

        if self.save_options.get('save_spline_aligned'):
            bt = self.save_options.get('tif_format', 'tif') == 'bigtiff'
            for fi_idx in range(self.num_fovs):
                nm = f"FOV{fi_idx+1}_spline_align"
                p = os.path.join(self.output_dir, f"{nm}.tif")
                tifffile.imwrite(p, results[fi_idx], photometric='minisblack', bigtiff=bt)
                print(f"  {p} {results[fi_idx].shape}")

        self.result_fovs = results

    # ----- ★ Combined overlay -----
    def _save_combined(self):
        if not self.save_options.get('save_combined'):
            return print("\n[Combined overlay] Skip")
        if not self.result_fovs:
            return print("\n[Combined overlay] No alignment results, skipping")
        print(f"\n[Combined overlay] {self.num_fovs} FOV pixel sum")

        cs = self.crop_size
        # Use uint32 accumulation to avoid overflow, clip to uint16
        combined = np.zeros((self.ch, cs, cs), dtype=np.uint32)
        for fi_idx in range(self.num_fovs):
            combined += self.result_fovs[fi_idx].astype(np.uint32)

        # Clip: if sum exceeds uint16 range, provide two output formats
        max_val = combined.max()
        print(f"  Combined value range: [0, {max_val}]")

        bt = self.save_options.get('tif_format', 'tif') == 'bigtiff'

        if max_val <= 65535:
            # Save directly as uint16
            out = combined.astype(np.uint16)
            p = os.path.join(self.output_dir, 'combined_sum.tif')
            tifffile.imwrite(p, out, photometric='minisblack', bigtiff=bt)
            print(f"  {p} {out.shape} (uint16)")
        else:
            # Save uint32 raw sum
            p32 = os.path.join(self.output_dir, 'combined_sum_uint32.tif')
            tifffile.imwrite(p32, combined, photometric='minisblack', bigtiff=bt)
            print(f"  {p32} {combined.shape} (uint32, lossless sum)")

            # Also save normalized uint16 version (for preview)
            norm = (combined.astype(np.float64) / max_val * 65535).astype(np.uint16)
            p16 = os.path.join(self.output_dir, 'combined_sum_norm16.tif')
            tifffile.imwrite(p16, norm, photometric='minisblack', bigtiff=bt)
            print(f"  {p16} {norm.shape} (uint16 normalized preview)")

    def _plot_spline(self, nodes, frames, fov_fp):
        n_mov = len(self.mov_indices)
        fig, axes = plt.subplots(n_mov, 4, figsize=(18 * _SSCALE, 4 * n_mov * _SSCALE))
        if n_mov == 1:
            axes = axes.reshape(1, -1)
        angle_str = "ON" if self.enable_angle else "OFF"
        scale_str = "ON" if self.enable_scale else "OFF"
        fig.suptitle(f'Spline Parameters [{self.transform_mode}] ({self.num_fovs} FOV) '
                     f'angle={angle_str} scale={scale_str}', fontsize=14)

        colors = ['blue', 'green', 'orange', 'purple']
        for row, mi in enumerate(self.mov_indices):
            bp = self.sample_params[mi]
            fl = f"FOV{mi+1}→FOV{self.REF_IDX+1}"
            clr = colors[row % len(colors)]
            for col, (pn, pl) in enumerate(zip(['tx','ty','angle','scale'],
                                                ['tx(px)','ty(px)','angle(°)','scale'])):
                ax = axes[row, col]
                nv = np.array([p[pn] for p in bp])
                fv = np.array([p[pn] for p in fov_fp[mi]])
                if pn == 'angle': nv, fv = np.degrees(nv), np.degrees(fv)
                ax.plot(frames, fv, '-', color=clr, lw=0.8, alpha=0.7, label='Spline')
                ax.plot(nodes, nv, 'ro', ms=5, label=' nodes')
                ax.set_xlabel('Frame'); ax.set_ylabel(pl); ax.set_title(f'{fl} {pl}')
                ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(self.output_dir, 'spline_params.png')
        plt.savefig(p, dpi=150); plt.close(); print(f"  Curve: {p}")

    def _save_csv(self, fov_fp, fname):
        p = os.path.join(self.output_dir, fname)
        with open(p, 'w') as f:
            # header
            cols = ["frame"]
            for mi in self.mov_indices:
                prefix = f"fov{mi+1}"
                cols += [f"{prefix}_tx", f"{prefix}_ty",
                         f"{prefix}_angle_deg", f"{prefix}_scale"]
            f.write(",".join(cols) + "\n")
            for i in range(self.ch):
                row = [str(i)]
                for mi in self.mov_indices:
                    pi = fov_fp[mi][i]
                    row += [f"{pi['tx']:.6f}", f"{pi['ty']:.6f}",
                            f"{np.degrees(pi['angle']):.6f}", f"{pi['scale']:.8f}"]
                f.write(",".join(row) + "\n")
        print(f"  Params: {p}")

    def _save_residual_csv(self, residuals):
        p = os.path.join(self.output_dir, 'residual_params.csv')
        with open(p, 'w') as f:
            f.write(f"# Residual parameters (mode: {self.transform_mode})\n")
            cols = ["frame"]
            for mi in self.mov_indices:
                prefix = f"fov{mi+1}_res"
                cols += [f"{prefix}_tx", f"{prefix}_ty",
                         f"{prefix}_angle_deg", f"{prefix}_scale"]
            f.write(",".join(cols) + "\n")
            for i in range(self.ch):
                row = [str(i)]
                for mi in self.mov_indices:
                    a = residuals[mi][i] or {'tx':0,'ty':0,'angle':0,'scale':1}
                    row += [f"{a['tx']:.6f}", f"{a['ty']:.6f}",
                            f"{np.degrees(a['angle']):.6f}", f"{a['scale']:.8f}"]
                f.write(",".join(row) + "\n")
        print(f"  Residuals: {p}")

    # ----- Verification -----
    def _verify(self):
        if not self.save_options.get('save_verify_plots'):
            return print("\n[Verification] Skip")
        if not self.result_fovs:
            return print("\n[Verification] No results")
        print(f"\n[Verification]")
        rf = random.randint(0, self.ch - 1); print(f"  Frame: {rf}")
        with open(self.dat_file, "rb") as f:
            f.seek(rf * self.h * self.w * 2)
            orig = np.fromfile(f, dtype=np.uint16, count=self.h*self.w).reshape(self.h, self.w)
        cr = compute_crop_regions(self.fov_centers, self.crop_size, self.h, self.w)
        orig_fovs = [orig[ys:ye, xs:xe] for ys, ye, xs, xe in cr]
        al = [self.result_fovs[i][rf] for i in range(self.num_fovs)]

        # per-FOV comparison
        for i in range(self.num_fovs):
            title = self._fov_name(i)
            fig, axes = plt.subplots(1, 2, figsize=(10 * _SSCALE, 5 * _SSCALE))
            fig.suptitle(f'{title} #{rf} [{self.transform_mode}]', fontsize=14)
            for j, (im, t) in enumerate([(orig_fovs[i], 'Original'),
                                          (al[i], self.transform_mode)]):
                v1, v2 = np.percentile(im, 1), np.percentile(im, 99.5)
                axes[j].imshow(im, cmap='gray', vmin=v1, vmax=v2)
                axes[j].set_title(t); axes[j].axis('off')
            plt.tight_layout()
            sp = os.path.join(self.output_dir, f'verify_FOV{i+1}_frame_{rf}.png')
            plt.savefig(sp, dpi=150); print(f"  {sp}")

        # overlay (use first 3 channels for RGB, or adapt for 4)
        fig, ax = plt.subplots(figsize=(8 * _SSCALE, 8 * _SSCALE))
        chs = []
        for fov in al:
            f_ = fov.astype(np.float32)
            lo, hi = np.percentile(f_, 1), np.percentile(f_, 99.5)
            if hi - lo < 1: hi = lo + 1
            chs.append(np.clip((f_ - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))

        if self.num_fovs == 3:
            overlay = np.stack(chs, axis=-1)  # R=FOV1, G=FOV2, B=FOV3
            label_str = "R=FOV1 G=FOV2 B=FOV3"
        elif self.num_fovs == 4:
            # 4 FOV: R=FOV1+FOV4, G=FOV2, B=FOV3
            r_ch = np.clip(chs[0].astype(np.uint16) + chs[3].astype(np.uint16),
                           0, 255).astype(np.uint8)
            overlay = np.stack([r_ch, chs[1], chs[2]], axis=-1)
            label_str = "R=FOV1+FOV4 G=FOV2 B=FOV3"
        else:
            overlay = np.stack(chs[:3], axis=-1)
            label_str = "R/G/B = first 3 FOVs"

        ax.imshow(overlay)
        ax.set_title(f'Overlay {label_str} #{rf}'); ax.axis('off')
        plt.tight_layout()
        op = os.path.join(self.output_dir, f'overlay_{rf}.png')
        plt.savefig(op, dpi=150); print(f"  Overlay: {op}")

        # NCC
        print("  NCC:")
        for i in range(self.num_fovs):
            for j in range(i + 1, self.num_fovs):
                a = al[i].astype(np.float64); b = al[j].astype(np.float64)
                an = (a - a.mean()) / (a.std() + 1e-10)
                bn = (b - b.mean()) / (b.std() + 1e-10)
                print(f"    FOV{i+1} vs FOV{j+1}: {np.mean(an*bn):.6f}")
        plt.show()


# =============================================================================
# Entry Point
# =============================================================================
def main():
    print("=" * 60)
    print("  Multi-FOV Alignment v4 (High-Fidelity, 3/4 FOV)")
    print("=" * 60)
    dlg = ParameterDialog()
    if dlg.result is None: return print("Cancel。")
    p = dlg.result
    print(f"  {p['ch']}Frame {p['w']}x{p['h']}  crop{p['crop_size']}  interval{p['align_every']}")
    print(f"  ★ Mode: {TRANSFORM_MODES[p['transform_mode']]}")
    print(f"  ★ FOV count: {p['num_fovs']}")
    angle_str = "ON" if p['enable_angle'] else "OFF (fixed 0)"
    scale_str = "ON" if p['enable_scale'] else "OFF (fixed 1)"
    print(f"  ★ Rotation: {angle_str}  Scale: {scale_str}")
    print(f"  Outlier: {p['outlier_threshold']}σ  Spots: {p['spot_threshold_pct']}%")
    for i, (cx, cy) in enumerate(p['fov_centers']):
        ref_tag = ' (ref)' if i == 1 else ''
        print(f"  FOV{i+1}{ref_tag}: ({cx},{cy})")
    try:
        AlignmentPipeline(p).run()
    except Exception as e:
        print(f"\n[Error] {e}"); traceback.print_exc()
        messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    main()
