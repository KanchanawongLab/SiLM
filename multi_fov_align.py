"""
multi_fov_align.py — Point-Cloud (GMM) Multi-FOV Alignment (3/4 FOV)
========================================================================

Fine alignment of 3 or 4 FOVs:

  Coarse alignment  : manual circular-frame FOV centre selection + crop
                      (identical to multi_fov_align.py).
  Fine alignment    : between two-dimensional point clouds.

Workflow
--------
  1.  Parameter dialog + select .dat file + output directory.
  2.  Interactive FOV centre selection  (reuses InteractiveFOVSelector).
  3.  Per-FOV spot detection — ONE FOV AT A TIME, with a background-region
      subtraction (draw a region; per-frame region mean is subtracted) and
      live slider tuning.  You can go BACK to the previous FOV to re-detect.
  4.  Crop the detected spots and call the CUDA Gaussian fit DLL
      (silm_gauss_fit.dll) to obtain the (x, y, sigma_x, sigma_y) of every
      spot in every FOV  ->  per-FOV 2-D point clouds.
  5.  Split every FOV into 200-frame (configurable) point-cloud groups
      (e.g. 30000 frames / 200 = 150 groups per FOV).
  6.  For every group, register FOV1/FOV3[/FOV4] onto the reference FOV2 by
      MAXIMISING the Gaussian-Mixture-Model objective (Pmax) — done on the
      GPU by gmm_align.dll (one CUDA block per group).  This yields the
      per-200-frame alignment parameters (dx, dy, x_scale, y_scale, angle).
      A scipy.optimize.minimize CPU fallback is provided when the DLL is
      unavailable.
  6b. ROBUST POST-PROCESSING of the per-group parameters (new):
        (a) reject groups whose point clouds are too sparse to register,
        (b) reject parameters pinned to the optimiser bounds (non-convergence),
        (c) reject local (Hampel / rolling-median) outliers,
        rejected entries are repaired by interpolation from valid neighbours.
  7.  Smooth-spline interpolate the group parameters to every frame (penalised
      smoothing spline, strength auto-scaled by the sequence's own noise level;
      set Smoothing = 0 for the classic exact cubic interpolation), then warp
      FOV1/FOV3[/FOV4] with Spline interpolation using the exact inverse
      mapping.

Outputs (filenames identical to multi_fov_align.py)
---------------------------------------------------
  FOV*_spline_align.tif   aligned per-frame stacks
  FOV*_batch_aligned.tif  (optional) per-group constant-parameter stacks
  combined_sum.tif        pixel-sum overlay of the aligned FOVs
  align_params.csv        per-frame parameters
  spline_params.png       parameter curves (repaired groups marked with a red x)
  verify_*/overlay_*      verification plots
  point_clouds.npz        (traceability) per-FOV localisations
  group_params.csv        (traceability) per-group parameters + repair flags

Dependencies: numpy scipy opencv-python tifffile matplotlib  (+ CUDA DLLs)
Author: LI Hangfeng
"""

import os
import sys
import ctypes
from ctypes import POINTER, c_float, c_int
import traceback
import time

import numpy as np
import cv2
import tifffile
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RectangleSelector
from matplotlib.patches import Rectangle
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# --- make sibling project modules importable ---------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from multi_fov_align_lib import (InteractiveFOVSelector, compute_crop_regions)
from silm_spot_detection import (detect_spots_single_frame, convert_to_photons,
                                 crop_rois, _normalize_region)


# =============================================================================
# Screen scale helper
# =============================================================================
def _screen_scale():
    try:
        r = tk.Tk(); r.withdraw()
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        return min(sw / 1920, sh / 1080, 1.0)
    except Exception:
        return 1.0

_SSCALE = _screen_scale()

REF_IDX = 1  # FOV2 is the reference (0-based)


# =============================================================================
# Overall progress bar (console, single line, with percentage and ETA)
# =============================================================================
# (key, label, weight). The weights are the approximate share of the total
# run time of each stage; tune them to your machine / data if the percentage
# advances unevenly.
PROGRESS_STAGES = [
    ('fit',  'Detect+Fit',       0.45),
    ('gmm',  'GMM registration', 0.10),
    ('post', 'Outliers+Spline',  0.03),
    ('warp', 'Warp+Save',        0.42),
]


def _hms(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600:d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


class _BarAwareStream:
    """stdout proxy: normal print() output is written above the progress bar
    (the bar line is erased first and redrawn after every completed line)."""

    def __init__(self, bar, stream):
        self._bar = bar; self._stream = stream

    def write(self, s):
        if not s:
            return 0
        self._bar._clear()
        n = self._stream.write(s)
        if s.endswith('\n'):
            self._bar._render(force=True)
        return n

    def flush(self):
        self._stream.flush()

    def __getattr__(self, k):
        return getattr(self._stream, k)


class TotalProgress:
    """One overall progress bar spanning several weighted stages.

        with TotalProgress(PROGRESS_STAGES) as pb:
            pb.begin('fit', n_units); ... pb.advance() ...
            pb.begin('gmm', n_units); ...
    """

    def __init__(self, stages, bar_width=30, min_interval=0.25):
        self.stages = list(stages)
        self.keys = [s[0] for s in self.stages]
        self.wsum = float(sum(s[2] for s in self.stages)) or 1.0
        self.bar_width = bar_width
        self.min_interval = min_interval
        self.idx = -1; self.done_w = 0.0
        self.total = 1; self.count = 0
        self.t0 = None; self._last_t = 0.0
        self._last_len = 0; self._visible = False
        self._stream = None

    # ---- context manager: install / remove the stdout proxy ----
    def __enter__(self):
        self._stream = sys.stdout
        sys.stdout = _BarAwareStream(self, self._stream)
        self.t0 = time.time()
        return self

    def __exit__(self, et, ev, tb):
        if et is None:                       # completed normally -> 100 %
            self.idx = len(self.stages) - 1
            self.done_w = self.wsum - self.stages[-1][2]
            self.count = self.total
        self._render(force=True)
        self._stream.write('\n'); self._stream.flush()
        self._visible = False
        sys.stdout = self._stream
        return False

    # ---- API ----
    def begin(self, key, total):
        i = self.keys.index(key)
        self.done_w = float(sum(self.stages[j][2] for j in range(i)))
        self.idx = i; self.total = max(int(total), 1); self.count = 0
        self._render(force=True)

    def advance(self, n=1):
        self.count = min(self.count + n, self.total)
        self._render()

    def fraction(self):
        if self.idx < 0:
            return 0.0
        w = self.stages[self.idx][2]
        return min((self.done_w + w * self.count / self.total) / self.wsum, 1.0)

    # ---- drawing ----
    def _clear(self):
        if self._visible and self._stream is not None:
            self._stream.write('\r' + ' ' * self._last_len + '\r')
            self._visible = False

    def _render(self, force=False):
        if self._stream is None or self.idx < 0:
            return
        now = time.time()
        if not force and now - self._last_t < self.min_interval:
            return
        self._last_t = now
        f = self.fraction()
        nfill = int(round(f * self.bar_width))
        bar = '#' * nfill + '-' * (self.bar_width - nfill)
        el = now - self.t0
        eta = _hms(el * (1.0 - f) / f) if f > 0.005 else '--:--:--'
        label = self.stages[self.idx][1]
        line = (f"[Total] {100.0 * f:5.1f}% |{bar}| "
                f"{self.idx + 1}/{len(self.stages)} {label} "
                f"{self.count}/{self.total}  elapsed {_hms(el)}  ETA ~{eta}")
        self._stream.write('\r' + line.ljust(self._last_len))
        self._stream.flush()
        self._last_len = len(line); self._visible = True


class _NullProgress:
    """No-op stand-in used when no progress bar is active."""
    def begin(self, key, total): pass
    def advance(self, n=1): pass


# =============================================================================
# DLL wrappers
# =============================================================================
_FP = POINTER(c_float)
_IP = POINTER(c_int)


def _fp(a):
    return np.ascontiguousarray(a, np.float32).ctypes.data_as(_FP)


def _ip(a):
    return np.ascontiguousarray(a, np.int32).ctypes.data_as(_IP)


def _setup_cuda_paths(dll_path):
    """Add likely CUDA runtime directories so the DLL can find cudart."""
    import glob
    dirs = {os.path.dirname(os.path.abspath(dll_path))}
    for k in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(k, "")
        if root and os.path.isdir(os.path.join(root, "bin")):
            dirs.add(os.path.join(root, "bin"))
    if sys.platform == "win32":
        base = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
        if os.path.isdir(base):
            for ver in sorted(os.listdir(base), reverse=True):
                b = os.path.join(base, ver, "bin")
                if os.path.isdir(b):
                    dirs.add(b); break
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p and glob.glob(os.path.join(p, "cudart64_*.dll")):
            dirs.add(p)
    for d in dirs:
        if d and os.path.isdir(d):
            try:
                if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(d)
                else:
                    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            except OSError:
                pass


def _find_dll(name):
    """Search ./GPU_fit first, then script dir and cwd, for a DLL/so."""
    exts = [name, name.replace('.dll', '.so')]
    cands = []
    # GPU_fit (next to this script) is the preferred location for all DLLs.
    for base in (os.path.join(_HERE, "GPU_fit"), _HERE, os.getcwd()):
        for e in exts:
            cands.append(os.path.join(base, e))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


class GaussFitDLL:
    """Wraps silm_gauss_fit.dll : gaussfit_mle_sigmaxy."""

    def __init__(self, dll_path):
        _setup_cuda_paths(dll_path)
        self.lib = ctypes.CDLL(os.path.abspath(dll_path))
        self.lib.gaussfit_mle_sigmaxy.restype = c_int
        self.lib.gaussfit_mle_sigmaxy.argtypes = [
            _FP, _FP, _FP, c_int, c_int, c_float, c_int]

    def fit(self, rois, psf_sigma=1.3, iterations=200):
        rois = np.ascontiguousarray(rois, np.float32)
        if rois.ndim == 2:
            rois = rois[None]
        n, sz, _ = rois.shape
        fit_out = np.zeros((n, 6), np.float32)
        err_out = np.zeros((n, 7), np.float32)
        ret = self.lib.gaussfit_mle_sigmaxy(
            _fp(rois), _fp(fit_out), _fp(err_out),
            c_int(n), c_int(sz), c_float(psf_sigma), c_int(iterations))
        if ret != 0:
            raise RuntimeError(f"gaussfit_mle_sigmaxy CUDA error code {ret}")
        return {"x": fit_out[:, 0], "y": fit_out[:, 1],
                "N": fit_out[:, 2], "bg": fit_out[:, 3],
                "sigma_x": fit_out[:, 4], "sigma_y": fit_out[:, 5],
                "logL": err_out[:, 0]}


class GMMAlignDLL:
    """Wraps gmm_align.dll : gmm_align_cuda (batched per-group registration)."""

    def __init__(self, dll_path):
        _setup_cuda_paths(dll_path)
        self.lib = ctypes.CDLL(os.path.abspath(dll_path))
        self.lib.gmm_align_cuda.restype = c_int
        self.lib.gmm_align_cuda.argtypes = [
            _FP, _FP, _FP, _FP, _IP,       # ref x,y,sx,sy, ref_off
            _FP, _FP, _IP,                 # mov x,y, mov_off
            _FP, _FP,                      # params_out, obj_out
            c_int, c_int, c_int,           # n_groups, n_ref_total, n_mov_total
            c_int, c_int, c_int,           # n_iters, enable_angle, enable_scale
            c_float, c_float, c_float, c_float,  # anneal0, lr_t, lr_s, lr_a
            c_float, c_float,              # scale_lo, scale_hi
            c_float, c_float,              # trans_lo, trans_hi
            c_float, c_float]              # angle_lo, angle_hi (rad)

    def align(self, ref_groups, mov_groups, n_iters=400, enable_angle=True,
              enable_scale=True, anneal0=8.0,
              lr_trans=0.5, lr_scale=0.01, lr_angle=0.01,
              scale_lo=0.99, scale_hi=1.01, trans_lo=-4.0, trans_hi=4.0,
              angle_lo=-0.001745, angle_hi=0.001745):
        """ref_groups[g] = (x,y,sx,sy) ; mov_groups[g] = (x,y). Returns [G,5]."""
        G = len(ref_groups)
        rx, ry, rsx, rsy, roff = [], [], [], [], [0]
        mx, my, moff = [], [], [0]
        for g in range(G):
            r = ref_groups[g]; m = mov_groups[g]
            rx.append(r[0]); ry.append(r[1]); rsx.append(r[2]); rsy.append(r[3])
            mx.append(m[0]); my.append(m[1])
            roff.append(roff[-1] + len(r[0]))
            moff.append(moff[-1] + len(m[0]))
        rx = np.concatenate(rx) if rx else np.zeros(0, np.float32)
        ry = np.concatenate(ry) if ry else np.zeros(0, np.float32)
        rsx = np.concatenate(rsx) if rsx else np.zeros(0, np.float32)
        rsy = np.concatenate(rsy) if rsy else np.zeros(0, np.float32)
        mx = np.concatenate(mx) if mx else np.zeros(0, np.float32)
        my = np.concatenate(my) if my else np.zeros(0, np.float32)
        roff = np.asarray(roff, np.int32); moff = np.asarray(moff, np.int32)

        params = np.zeros((G, 5), np.float32)
        obj = np.zeros(G, np.float32)
        ret = self.lib.gmm_align_cuda(
            _fp(rx), _fp(ry), _fp(rsx), _fp(rsy), _ip(roff),
            _fp(mx), _fp(my), _ip(moff),
            _fp(params), _fp(obj),
            c_int(G), c_int(len(rx)), c_int(len(mx)),
            c_int(n_iters), c_int(int(enable_angle)), c_int(int(enable_scale)),
            c_float(anneal0), c_float(lr_trans), c_float(lr_scale), c_float(lr_angle),
            c_float(scale_lo), c_float(scale_hi),
            c_float(trans_lo), c_float(trans_hi),
            c_float(angle_lo), c_float(angle_hi))
        if ret != 0:
            raise RuntimeError(f"gmm_align_cuda CUDA error code {ret}")
        return params, obj


# =============================================================================
# GMM objective (forward transform per alignment.docx) — for CPU fallback & QA
# =============================================================================
def _forward(x1, y1, p):
    dx, dy, xs, ys, ang = p
    ca, sa = np.cos(ang), np.sin(ang)
    u = xs * x1 + dx
    v = ys * y1 + dy
    return u * ca + v * sa, -u * sa + v * ca


def _neg_gmm(p, x1, y1, x0, y0, sx0, sy0, f=1.0):
    xp, yp = _forward(x1, y1, p)
    sxe = sx0 * f; sye = sy0 * f
    we = 1.0 / (2 * np.pi * sxe * sye)
    ax = (xp[:, None] - x0[None, :]) / sxe[None, :]
    ay = (yp[:, None] - y0[None, :]) / sye[None, :]
    return -(we[None, :] * np.exp(-0.5 * (ax * ax + ay * ay))).sum()


def _neg_gmm_val_grad(p, x1, y1, x0, y0, sx0, sy0, f=1.0):
    """Negative GMM objective and its analytic gradient (for L-BFGS-B)."""
    dx, dy, xs, ys, ang = p
    ca, sa = np.cos(ang), np.sin(ang)
    xp, yp = _forward(x1, y1, p)
    sxe = sx0 * f; sye = sy0 * f
    we = 1.0 / (2 * np.pi * sxe * sye)
    axm = xp[:, None] - x0[None, :]
    aym = yp[:, None] - y0[None, :]
    g = we[None, :] * np.exp(-0.5 * ((axm / sxe[None, :]) ** 2 +
                                     (aym / sye[None, :]) ** 2))
    obj = g.sum()
    Gx = (-g * axm / (sxe[None, :] ** 2)).sum(1)
    Gy = (-g * aym / (sye[None, :] ** 2)).sum(1)
    A = Gx * ca - Gy * sa
    B = Gx * sa + Gy * ca
    grad = np.array([A.sum(), B.sum(),
                     np.sum(x1 * A), np.sum(y1 * B),
                     np.sum(Gx * yp - Gy * xp)])
    return -obj, -grad          # minimise the negative


def gmm_align_cpu(ref_groups, mov_groups, enable_angle=True, enable_scale=True,
                  anneal_steps=(8.0, 4.0, 2.0, 1.0),
                  scale_lo=0.99, scale_hi=1.01, trans_lo=-4.0, trans_hi=4.0,
                  angle_lo=-0.001745, angle_hi=0.001745, progress=None):
    """
    scipy.optimize.minimize (L-BFGS-B, bounded, analytic gradient) fallback
    following alignment.docx.  Groups are solved sequentially and warm-started
    from the previous group (parameters drift smoothly in time).  All
    parameters are hard-bounded (dx,dy in [trans_lo,trans_hi], scale in
    [scale_lo,scale_hi], angle in [angle_lo,angle_hi]) to prevent the GMM
    degeneracies.  `progress(n)` (optional) is called once per solved group.
    Returns [G, 5].
    """
    G = len(ref_groups)
    out = np.zeros((G, 5), np.float32)
    sb = (1.0, 1.0) if not enable_scale else (scale_lo, scale_hi)
    ab = (0.0, 0.0) if not enable_angle else (angle_lo, angle_hi)
    bounds = [(trans_lo, trans_hi), (trans_lo, trans_hi), sb, sb, ab]

    def _clip_init(p):
        return np.array([min(max(p[j], bounds[j][0]), bounds[j][1]) for j in range(5)])
    prev = None
    for g in range(G):
        x0, y0, sx0, sy0 = [np.asarray(a, np.float64) for a in ref_groups[g]]
        x1, y1 = [np.asarray(a, np.float64) for a in mov_groups[g]]
        if len(x0) < 3 or len(x1) < 3:
            out[g] = prev if prev is not None else [0, 0, 1, 1, 0]
            if progress is not None:
                progress(1)
            continue
        cen = _clip_init(np.array([x0.mean() - x1.mean(), y0.mean() - y1.mean(),
                                   1.0, 1.0, 0.0]))
        p = _clip_init(prev.copy()) if prev is not None else cen
        for f in anneal_steps:
            res = minimize(_neg_gmm_val_grad, p, jac=True,
                           args=(x1, y1, x0, y0, sx0, sy0, f),
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 500, "ftol": 1e-10})
            p = res.x
        # if the warm-started solve looks worse than a fresh centroid start, retry
        if prev is not None:
            v_prev = _neg_gmm(p, x1, y1, x0, y0, sx0, sy0, 1.0)
            p2 = cen.copy()
            for f in anneal_steps:
                res = minimize(_neg_gmm_val_grad, p2, jac=True,
                               args=(x1, y1, x0, y0, sx0, sy0, f),
                               method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": 500, "ftol": 1e-10})
                p2 = res.x
            if _neg_gmm(p2, x1, y1, x0, y0, sx0, sy0, 1.0) < v_prev:
                p = p2
        if not enable_angle:
            p[4] = 0.0
        if not enable_scale:
            p[2] = 1.0; p[3] = 1.0
        out[g] = p
        prev = p.copy()
        if progress is not None:
            progress(1)
    return out


# =============================================================================
# Warp: inverse mapping + Spline interpolation (alignment.docx)
#
# The GMM objective uses the docx FORWARD model
#   x' =  (x_scale*x + dx)*cos(a) + (y_scale*y + dy)*sin(a)
#   y' = -(x_scale*x + dx)*sin(a) + (y_scale*y + dy)*cos(a)
# To place the aligned FOV faithfully we invert exactly that forward model
# (convention='exact', default). This is self-consistent to machine precision:
#   forward(inverse(X,Y)) == (X,Y).
#   x1 = ( X*cos - Y*sin - dx) / x_scale
#   y1 = ( X*sin + Y*cos - dy) / y_scale
# convention='doc' uses the literal docx inverse
#   x1 = (X*cos - Y*sin)/x_scale - dx ;  y1 = (X*sin + Y*cos)/y_scale - dy
# (which differs from the exact inverse by a sub-pixel, scale-dependent offset
#  because the docx applies dx/dy in a different order than its forward form).
# =============================================================================
def warp_fov_doc(image, params, order=5, convention='exact'):
    h, w = image.shape
    dx, dy = params['dx'], params['dy']
    xs, ys = params['x_scale'], params['y_scale']
    a = params['angle']
    ca, sa = np.cos(a), np.sin(a)
    ynew, xnew = np.mgrid[0:h, 0:w].astype(np.float64)
    if convention == 'doc':
        src_col = (xnew * ca - ynew * sa) / xs - dx
        src_row = (xnew * sa + ynew * ca) / ys - dy
    else:  # exact inverse of the docx forward model
        src_col = (xnew * ca - ynew * sa - dx) / xs
        src_row = (xnew * sa + ynew * ca - dy) / ys
    out = map_coordinates(image.astype(np.float64), [src_row, src_col],
                          order=order, mode='constant', cval=0.0, prefilter=True)
    return np.clip(out, 0, 65535).astype(np.uint16)


# =============================================================================
# Robust parameter post-processing: outlier rejection + smoothing
# =============================================================================
def _robust_sigma(v):
    """Noise level of a 1-D sequence, estimated from 2nd differences (robust
    to smooth drift: differencing removes any locally-linear trend)."""
    v = np.asarray(v, float)
    if len(v) < 5:
        return max(np.std(v), 1e-9)
    d2 = np.diff(v, 2)
    mad = np.median(np.abs(d2 - np.median(d2))) * 1.4826
    return max(mad / np.sqrt(6.0), 1e-9)


def _hampel_mask(v, window=15, n_sigma=3.0):
    """Local rolling-median outlier mask (tolerates slow real drift)."""
    v = np.asarray(v, float); n = len(v)
    mask = np.zeros(n, bool)
    if n < 5:
        return mask
    half = max(2, int(window) // 2)
    gmad = np.median(np.abs(v - np.median(v))) * 1.4826
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        w = np.delete(v[lo:hi], i - lo)          # exclude the point itself
        med = np.median(w)
        mad = np.median(np.abs(w - med)) * 1.4826
        if mad < 1e-12:
            mad = gmad
        if mad < 1e-12:
            continue
        if abs(v[i] - med) > n_sigma * mad:
            mask[i] = True
    return mask


def _fill_invalid(v, bad, fallback=0.0):
    """Linearly interpolate / edge-extrapolate over the flagged positions."""
    v = np.asarray(v, float).copy()
    good = ~np.asarray(bad, bool)
    if not good.any():
        v[:] = fallback
        return v
    idx = np.arange(len(v))
    v[~good] = np.interp(idx[~good], idx[good], v[good])
    return v


def _smooth_curve(nodes, values, frames, strength=1.0, lo=None, hi=None):
    """
    Group values -> per-frame curve.
      strength == 0 : exact cubic interpolation through every node (old behaviour)
      strength  > 0 : penalised smoothing spline; the penalty is scaled by the
                      sequence's own noise level, so `strength` is unit-free
                      (1 = follow the data to within its noise, 5 = very stiff).
    """
    nodes = np.asarray(nodes, float); values = np.asarray(values, float)
    n = len(nodes)
    if n == 0:
        return np.zeros(len(frames))
    if n == 1:
        return np.full(len(frames), values[0])
    out = None
    if n >= 5 and strength > 0:
        try:
            from scipy.interpolate import UnivariateSpline
            s = strength * n * _robust_sigma(values) ** 2
            out = UnivariateSpline(nodes, values, k=3, s=s)(frames)
        except Exception:
            out = None
    if out is None:
        bc = 'clamped' if n >= 3 else 'natural'
        out = CubicSpline(nodes, values, bc_type=bc)(frames)
    if lo is not None or hi is not None:
        out = np.clip(out, lo, hi)
    return out


# =============================================================================
# Parameter dialog
# =============================================================================
class ParameterDialog:
    def __init__(self):
        self.result = None
        self.root = tk.Tk()
        self.root.title("Settings — GMM Point-Cloud FOV Alignment (3/4 FOV)")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        sc = min(sw / 1920, sh / 1080, 1.0)
        ww, wh = int(660 * sc), int(960 * sc)
        self.root.geometry(f"{ww}x{wh}+{(sw-ww)//2}+{max((sh-wh)//2, 0)}")
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)
        self.root.mainloop()

    def _row(self, parent, r, label, default, width=10):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky='e', padx=5, pady=2)
        v = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=v, width=width).grid(row=r, column=1, sticky='w', padx=5)
        return v

    def _row2(self, parent, r, label, default, width=10):
        ttk.Label(parent, text=label).grid(row=r, column=2, sticky='e', padx=5, pady=2)
        v = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=v, width=width).grid(row=r, column=3, sticky='w', padx=5)
        return v

    def _build(self):
        f = ttk.Frame(self.root, padding=14)
        f.pack(fill='both', expand=True)
        R = 0
        ttk.Label(f, text="Point-Cloud (GMM) Alignment",
                  font=('Arial', 12, 'bold')).grid(row=R, column=0, columnspan=4, pady=(0, 8)); R += 1

        ttk.Label(f, text="Image", font=('Arial', 10, 'bold')).grid(
            row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_ch = self._row(f, R, "Frames:", 30000); self.v_w = self._row2(f, R, "Width:", 512); R += 1
        self.v_h = self._row(f, R, "Height:", 512); self.v_batch = self._row2(f, R, "I/O Batch:", 200); R += 1
        self.v_crop = self._row(f, R, "Crop Size:", 180)
        self.v_every = self._row2(f, R, "Group / align every (frames):", 200); R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        ttk.Label(f, text="FOV count & centres", font=('Arial', 10, 'bold')).grid(
            row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_nfov = tk.IntVar(value=3)
        fr = ttk.Frame(f); fr.grid(row=R, column=0, columnspan=4, sticky='w'); R += 1
        ttk.Radiobutton(fr, text="3 FOV", variable=self.v_nfov, value=3, command=self._toggle_fov4).pack(side='left', padx=6)
        ttk.Radiobutton(fr, text="4 FOV", variable=self.v_nfov, value=4, command=self._toggle_fov4).pack(side='left', padx=6)
        defaults = [(400, 414), (261, 273), (119, 130), (82, 106)]
        labels = ["FOV1:", "FOV2 (ref):", "FOV3:", "FOV4:"]
        self.fov_vars = []; self.fov4_widgets = []
        for i, (dx, dy) in enumerate(defaults):
            lb = ttk.Label(f, text=labels[i]); lb.grid(row=R, column=0, sticky='e', padx=5)
            xv, yv = tk.StringVar(value=str(dx)), tk.StringVar(value=str(dy))
            ex = ttk.Entry(f, textvariable=xv, width=7); ex.grid(row=R, column=1, sticky='w', padx=2)
            ey = ttk.Entry(f, textvariable=yv, width=7); ey.grid(row=R, column=2, sticky='w', padx=2)
            self.fov_vars.append((xv, yv))
            if i == 3:
                self.fov4_widgets += [lb, ex, ey]
            R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        ttk.Label(f, text="Camera (photon conversion for detection)",
                  font=('Arial', 10, 'bold')).grid(row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_emg = self._row(f, R, "EM Gain:", 200.0); self.v_bl = self._row2(f, R, "Baseline:", 200.0); R += 1
        self.v_qe = self._row(f, R, "QE:", 1.0); self.v_sens = self._row2(f, R, "Sensitivity:", 15.13); R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        ttk.Label(f, text="Gaussian Localization Analysis (silm_gauss_fit.dll)",
                  font=('Arial', 10, 'bold')).grid(row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_psf = self._row(f, R, "PSF sigma init:", 1.3); self.v_fititer = self._row2(f, R, "Fit iters:", 200); R += 1
        self.v_smin = self._row(f, R, "sigma min (px):", 0.6); self.v_smax = self._row2(f, R, "sigma max (px):", 5.0); R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        ttk.Label(f, text="GMM registration (gmm_align.dll)",
                  font=('Arial', 10, 'bold')).grid(row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_giter = self._row(f, R, "GMM iters:", 400); self.v_anneal = self._row2(f, R, "sigma anneal x:", 8.0); R += 1
        self.v_slo = self._row(f, R, "scale min:", 0.99); self.v_shi = self._row2(f, R, "scale max:", 1.01); R += 1
        self.v_tlo = self._row(f, R, "dx/dy min (px):", -4.0); self.v_thi = self._row2(f, R, "dx/dy max (px):", 4.0); R += 1
        self.v_alo = self._row(f, R, "angle min (deg):", -0.1); self.v_ahi = self._row2(f, R, "angle max (deg):", 0.1); R += 1

        self.v_angle = tk.BooleanVar(value=True); self.v_scale = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Compute rotation (angle)", variable=self.v_angle).grid(
            row=R, column=0, columnspan=2, sticky='w', padx=10)
        ttk.Checkbutton(f, text="Compute scale (x/y)", variable=self.v_scale).grid(
            row=R, column=2, columnspan=2, sticky='w', padx=10); R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        ttk.Label(f, text="Outlier rejection & smoothing (per-group parameters)",
                  font=('Arial', 10, 'bold')).grid(row=R, column=0, columnspan=4, sticky='w'); R += 1
        self.v_owin = self._row(f, R, "Outlier window (groups):", 15)
        self.v_onsig = self._row2(f, R, "Outlier MAD x:", 3.0); R += 1
        self.v_minspots = self._row(f, R, "Min spots / group:", 50)
        self.v_smooth = self._row2(f, R, "Smoothing (0=exact):", 1.0); R += 1

        ttk.Separator(f, orient='horizontal').grid(row=R, column=0, columnspan=4, sticky='ew', pady=6); R += 1
        self.v_batch_out = tk.BooleanVar(value=False)
        self.v_verify = tk.BooleanVar(value=True)
        self.v_bigtiff = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Also save per-group batch_aligned.tif", variable=self.v_batch_out).grid(
            row=R, column=0, columnspan=4, sticky='w', padx=10); R += 1
        ttk.Checkbutton(f, text="Save verification plots", variable=self.v_verify).grid(
            row=R, column=0, columnspan=2, sticky='w', padx=10)
        ttk.Checkbutton(f, text="BigTIFF (>4GB)", variable=self.v_bigtiff).grid(
            row=R, column=2, columnspan=2, sticky='w', padx=10); R += 1

        bf = ttk.Frame(f); bf.grid(row=R, column=0, columnspan=4, pady=10)
        ttk.Button(bf, text="OK", width=12, command=self._ok).pack(side='left', padx=8)
        ttk.Button(bf, text="Cancel", width=12, command=self._cancel).pack(side='left', padx=8)
        self._toggle_fov4()

    def _toggle_fov4(self):
        show = self.v_nfov.get() == 4
        for w in self.fov4_widgets:
            (w.grid() if show else w.grid_remove())

    def _ok(self):
        try:
            n = self.v_nfov.get()
            self.result = {
                'ch': int(self.v_ch.get()), 'w': int(self.v_w.get()), 'h': int(self.v_h.get()),
                'batch_size': int(self.v_batch.get()), 'crop_size': int(self.v_crop.get()),
                'align_every': int(self.v_every.get()), 'num_fovs': n,
                'fov_centers': [(int(self.fov_vars[i][0].get()), int(self.fov_vars[i][1].get()))
                                for i in range(n)],
                'em_gain': float(self.v_emg.get()), 'baseline': float(self.v_bl.get()),
                'qe': float(self.v_qe.get()), 'sensitivity': float(self.v_sens.get()),
                'psf_sigma': float(self.v_psf.get()), 'fit_iters': int(self.v_fititer.get()),
                'sigma_min': float(self.v_smin.get()), 'sigma_max': float(self.v_smax.get()),
                'gmm_iters': int(self.v_giter.get()), 'anneal0': float(self.v_anneal.get()),
                'scale_lo': float(self.v_slo.get()), 'scale_hi': float(self.v_shi.get()),
                'trans_lo': float(self.v_tlo.get()), 'trans_hi': float(self.v_thi.get()),
                'angle_lo_deg': float(self.v_alo.get()), 'angle_hi_deg': float(self.v_ahi.get()),
                'enable_angle': self.v_angle.get(), 'enable_scale': self.v_scale.get(),
                'out_win': int(self.v_owin.get()), 'out_nsig': float(self.v_onsig.get()),
                'min_spots': int(self.v_minspots.get()), 'smooth': float(self.v_smooth.get()),
                'save_batch': self.v_batch_out.get(), 'save_verify': self.v_verify.get(),
                'bigtiff': self.v_bigtiff.get(),
            }
            self.root.destroy()
        except ValueError as e:
            messagebox.showerror("Error", str(e))

    def _cancel(self):
        self.result = None
        self.root.destroy()


# =============================================================================
# Per-FOV interactive detection (with background region + Back / Next / Cancel)
# =============================================================================
def interactive_detect_fov(get_frame, n_frames, h, w, fov_name, init_cfg, allow_back):
    """
    get_frame(idx) -> photon-domain 2-D float array of that FOV frame.
    Returns (action, cfg) where action in {'next','back','cancel'} and
    cfg = dict(box_size, min_distance, threshold, roi_size, region).
    """
    cfg = dict(box_size=7, min_distance=3, threshold=500.0, roi_size=11, region=None)
    cfg.update({k: v for k, v in (init_cfg or {}).items() if v is not None})
    state = {"action": None, "region": cfg["region"]}

    f0 = get_frame(0)
    max_thresh = max(np.std(f0) * 50, 5000)

    fig, (ax_img, ax_zoom) = plt.subplots(1, 2, figsize=(14 * _SSCALE, 7 * _SSCALE))
    plt.subplots_adjust(bottom=0.46, top=0.93)
    fig.suptitle(f"{fov_name} — spot detection   (draw a background region to subtract)",
                 fontsize=12, fontweight='bold')

    def _disp(fi):
        frame = get_frame(fi).astype(np.float64)
        if state["region"] is not None:
            x0, y0, x1, y1 = state["region"]
            m = frame[y0:y1 + 1, x0:x1 + 1].mean()
            frame = np.maximum(frame - m, 0.0)
        return frame

    im = ax_img.imshow(_disp(0), cmap="gray", interpolation="nearest",
                       vmin=np.percentile(f0, 1), vmax=np.percentile(f0, 99.5))
    ax_zoom.set_title("Zoom (right-click a spot)")

    ax_box = plt.axes([0.10, 0.38, 0.55, 0.022]); ax_md = plt.axes([0.10, 0.335, 0.55, 0.022])
    ax_thr = plt.axes([0.10, 0.29, 0.55, 0.022]); ax_frm = plt.axes([0.10, 0.245, 0.55, 0.022])
    ax_roi = plt.axes([0.10, 0.20, 0.55, 0.022])
    s_box = Slider(ax_box, "Box Size", 3, 21, valinit=cfg["box_size"], valfmt='%0.0f')
    s_md = Slider(ax_md, "Min Distance", 1, 15, valinit=cfg["min_distance"], valfmt='%0.0f')
    s_thr = Slider(ax_thr, "Threshold", 0, max_thresh, valinit=cfg["threshold"])
    s_frm = Slider(ax_frm, "Frame", 0, max(n_frames - 1, 1), valinit=0, valfmt='%0.0f')
    s_roi = Slider(ax_roi, "ROI Size", 5, 31, valinit=cfg["roi_size"], valfmt='%0.0f')

    ax_next = plt.axes([0.78, 0.36, 0.14, 0.055]); btn_next = Button(ax_next, "Confirm / Next")
    ax_back = plt.axes([0.78, 0.29, 0.14, 0.055]); btn_back = Button(ax_back, "◄ Back")
    ax_clr = plt.axes([0.78, 0.22, 0.14, 0.055]); btn_clr = Button(ax_clr, "Clear Region")
    ax_can = plt.axes([0.78, 0.15, 0.14, 0.055]); btn_can = Button(ax_can, "Cancel")
    if not allow_back:
        btn_back.ax.set_visible(False)

    count_txt = fig.text(0.78, 0.43, "Spots: 0", fontsize=11, fontweight='bold')
    reg_txt = fig.text(0.10, 0.14, "Region: (none — LEFT-drag to select, RIGHT-click to zoom)",
                       fontsize=9, color='darkred')
    rects = []; region_patch = [None]

    def _readcfg():
        bs = int(round(s_box.val));  bs += (bs % 2 == 0)
        rs = int(round(s_roi.val));  rs += (rs % 2 == 0)
        cfg.update(box_size=bs, min_distance=max(1, int(round(s_md.val))),
                   threshold=float(s_thr.val), roi_size=rs)
        return int(round(s_frm.val))

    def _update(_=None):
        fi = _readcfg()
        frame = _disp(fi)
        im.set_data(frame)
        im.set_clim(np.percentile(frame, 1), np.percentile(frame, 99.5))
        for r in rects:
            try: r.remove()
            except Exception: pass
        rects.clear()
        coords = detect_spots_single_frame(frame, cfg["box_size"], cfg["threshold"],
                                           min_distance=cfg["min_distance"])
        hr = cfg["roi_size"] // 2
        for cx, cy in coords:
            rect = Rectangle((cx - hr, cy - hr), cfg["roi_size"], cfg["roi_size"],
                             lw=1, edgecolor="lime", facecolor="none")
            ax_img.add_patch(rect); rects.append(rect)
        count_txt.set_text(f"Spots: {len(coords)}   (frame {fi})")
        fig.canvas.draw_idle()

    for s in (s_box, s_md, s_thr, s_frm, s_roi):
        s.on_changed(_update)

    def _on_select(ec, er):
        if None in (ec.xdata, er.xdata, ec.ydata, er.ydata):
            return
        reg = _normalize_region((ec.xdata, ec.ydata, er.xdata, er.ydata), h, w)
        if reg is None:
            return
        state["region"] = reg
        if region_patch[0] is not None:
            try: region_patch[0].remove()
            except Exception: pass
        x0, y0, x1, y1 = reg
        patch = Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, lw=1.5,
                          edgecolor="cyan", facecolor="none", linestyle="--")
        ax_img.add_patch(patch); region_patch[0] = patch
        reg_txt.set_text(f"Region: ({x0},{y0})->({x1},{y1})  subtracting per-frame mean")
        _update()

    try:
        selector = RectangleSelector(ax_img, _on_select, useblit=True, button=[1],
                                     minspanx=2, minspany=2, spancoords='pixels',
                                     interactive=True,
                                     props=dict(facecolor='cyan', edgecolor='cyan',
                                                alpha=0.15, linestyle='--'))
    except TypeError:
        selector = RectangleSelector(ax_img, _on_select, drawtype='box', useblit=True,
                                     button=[1], minspanx=2, minspany=2,
                                     spancoords='pixels', interactive=True)

    def _on_click(event):
        if event.inaxes == ax_img and event.button == 3 and event.xdata is not None:
            hr = cfg["roi_size"] // 2
            cx, cy = int(round(event.xdata)), int(round(event.ydata))
            frame = _disp(int(round(s_frm.val)))
            roi = frame[max(cy - hr, 0):cy + hr + 1, max(cx - hr, 0):cx + hr + 1]
            ax_zoom.clear(); ax_zoom.imshow(roi, cmap="hot", interpolation="nearest")
            ax_zoom.set_title(f"Zoom @ ({cx},{cy})"); fig.canvas.draw_idle()
    fig.canvas.mpl_connect("button_release_event", _on_click)

    def _finish(action):
        _readcfg(); cfg["region"] = state["region"]
        state["action"] = action; plt.close(fig)

    btn_next.on_clicked(lambda e: _finish('next'))
    btn_back.on_clicked(lambda e: _finish('back'))
    btn_can.on_clicked(lambda e: _finish('cancel'))

    def _clear(_e):
        state["region"] = None
        if region_patch[0] is not None:
            try: region_patch[0].remove()
            except Exception: pass
            region_patch[0] = None
        reg_txt.set_text("Region: (none)")
        _update()
    btn_clr.on_clicked(_clear)

    _update()
    plt.show(block=True)
    if state["action"] is None:
        state["action"] = 'cancel'
    return state["action"], dict(cfg)


# =============================================================================
# Main pipeline
# =============================================================================
class GMMAlignPipeline:
    def __init__(self, p):
        self.p = p
        self.ch = p['ch']; self.w = p['w']; self.h = p['h']
        self.batch = p['batch_size']; self.crop = p['crop_size']
        self.every = p['align_every']; self.num_fovs = p['num_fovs']
        self.centers = p['fov_centers']
        self.mov_indices = [i for i in range(self.num_fovs) if i != REF_IDX]
        self.dat = None; self.outdir = None
        self.crop_regions = None  # [(ys,ye,xs,xe), ...] per FOV
        self.clouds = {}         # {fov_idx: dict(frame,x,y,sx,sy)}
        self.det_cfg = {}        # {fov_idx: cfg}
        self.gfit = None; self.gmm = None
        self.group_counts = {}   # {mov_idx: [G,2] (n_ref, n_mov) per group}
        self.group_bad = {}      # {mov_idx: [G,5] bool outlier flags}
        self.group_raw = {}      # {mov_idx: [G,5] parameters before repair}
        self.pb = _NullProgress()  # overall progress bar (set in run())

    # ---- I/O ----
    def _select(self):
        r = tk.Tk(); r.withdraw()
        self.dat = filedialog.askopenfilename(title="Select .dat file",
                                              filetypes=[("DAT", "*.dat"), ("All", "*.*")])
        if not self.dat:
            r.destroy(); return False
        self.outdir = filedialog.askdirectory(title="Output directory",
                                              initialdir=os.path.dirname(self.dat))
        r.destroy()
        if not self.outdir:
            return False
        os.makedirs(self.outdir, exist_ok=True)
        fs = os.path.getsize(self.dat); exp = self.ch * self.h * self.w * 2
        if fs < exp:
            self.ch = fs // (self.h * self.w * 2)
            print(f"  [warn] actual frames = {self.ch}")
        print(f"  file: {self.dat}\n  out : {self.outdir}\n  frames: {self.ch}")
        return True

    def _load_dlls(self):
        # DLLs are loaded automatically from the GPU_fit folder next to this
        # script (falling back to the script dir / cwd). No manual file dialog.
        gpu_dir = os.path.join(_HERE, "GPU_fit")
        gp = _find_dll("silm_gauss_fit.dll")
        mp = _find_dll("gmm_align.dll")
        print(f"  [dll]   looking in: {gpu_dir}")
        try:
            self.gfit = GaussFitDLL(gp) if gp else None
            print(f"  [gauss] {gp}" if gp else "  [gauss] MISSING")
        except Exception as e:
            self.gfit = None; print(f"  [gauss] load failed: {e}")
        try:
            self.gmm = GMMAlignDLL(mp) if mp else None
            print(f"  [gmm]   {mp}" if mp else "  [gmm]   MISSING -> CPU fallback")
        except Exception as e:
            self.gmm = None; print(f"  [gmm]   load failed ({e}) -> CPU fallback")
        if self.gfit is None:
            r = tk.Tk(); r.withdraw()
            messagebox.showerror(
                "DLL not found",
                "silm_gauss_fit.dll is required for spot fitting but was not found.\n\n"
                f"Place all DLLs (silm_gauss_fit.dll, gmm_align.dll, ...) in:\n{gpu_dir}")
            r.destroy()
            return False
        return True

    def _interactive_fov(self):
        sel = InteractiveFOVSelector(self.dat, self.w, self.h, self.centers, self.crop)
        centers, radius = sel.run()
        self.centers = [(int(c[0]), int(c[1])) for c in centers]
        self.crop = radius * 2
        self.crop_regions = compute_crop_regions(self.centers, self.crop, self.h, self.w)
        print(f"  centers: {self.centers}  crop: {self.crop}")

    # ---- on-demand disk reads (no full-stack caching) ----
    def _read_block(self, fh, s0, act):
        """Read `act` raw frames starting at s0 -> (act, h, w) uint16."""
        fsz = self.h * self.w
        fh.seek(s0 * fsz * 2)
        return np.fromfile(fh, np.uint16, act * fsz).reshape(act, self.h, self.w)

    def _crop_uint16(self, fov_idx, fi):
        """Read a single frame from disk and crop the given FOV -> uint16 (cs,cs)."""
        fsz = self.h * self.w
        with open(self.dat, "rb") as fh:
            fh.seek(fi * fsz * 2)
            frame = np.fromfile(fh, np.uint16, fsz).reshape(self.h, self.w)
        ys, ye, xs, xe = self.crop_regions[fov_idx]
        return frame[ys:ye, xs:xe]

    def _photon_frame(self, fov_idx, fi):
        raw = self._crop_uint16(fov_idx, fi).astype(np.float32)
        return convert_to_photons(raw, self.p['sensitivity'], self.p['baseline'],
                                  self.p['em_gain'], self.p['qe'], clip_negative=True)

    def _photons_block(self, block, fov_idx):
        """Vectorised photon conversion of a whole cropped block -> (act,cs,cs)."""
        ys, ye, xs, xe = self.crop_regions[fov_idx]
        crop = block[:, ys:ye, xs:xe].astype(np.float32)
        return convert_to_photons(crop, self.p['sensitivity'], self.p['baseline'],
                                  self.p['em_gain'], self.p['qe'], clip_negative=True)

    # ---- Detection (per FOV, with back/next) ----
    def _detect(self):
        print("\n[Detection] per-FOV, use Back/Next to redo a previous FOV")
        names = [f"FOV{i+1}" + (" (ref)" if i == REF_IDX else "") for i in range(self.num_fovs)]
        i = 0
        while i < self.num_fovs:
            fov = i
            get_frame = lambda fi, fov=fov: self._photon_frame(fov, fi)
            action, cfg = interactive_detect_fov(
                get_frame, self.ch, self.crop, self.crop, names[fov],
                self.det_cfg.get(fov), allow_back=(i > 0))
            if action == 'cancel':
                return False
            self.det_cfg[fov] = cfg
            i = i - 1 if action == 'back' else i + 1
        return True

    def _fit_clouds(self):
        print("\n[Detect + Fit] single pass over .dat (crop like project) -> batched GPU fit")
        smin, smax = self.p['sigma_min'], self.p['sigma_max']
        fit_chunk = int(self.p.get('fit_chunk', 200000))   # spots per GPU call
        cs = self.crop

        # per-FOV output accumulators and rolling ROI buffers
        out = {i: dict(frame=[], x=[], y=[], sx=[], sy=[]) for i in range(self.num_fovs)}
        buf = {i: dict(rois=[], fr=[], cx=[], cy=[], n=0) for i in range(self.num_fovs)}

        def _flush(i):
            b = buf[i]
            if b['n'] == 0:
                return
            rois = np.concatenate(b['rois'], axis=0)
            fr = np.concatenate(b['fr']); cx = np.concatenate(b['cx']); cy = np.concatenate(b['cy'])
            rs = self.det_cfg[i]['roi_size']; half = rs // 2
            r = self.gfit.fit(rois, psf_sigma=self.p['psf_sigma'], iterations=self.p['fit_iters'])
            gx = cx - half + r['x']; gy = cy - half + r['y']
            sx = r['sigma_x']; sy = r['sigma_y']
            ok = ((sx >= smin) & (sx <= smax) & (sy >= smin) & (sy <= smax) &
                  (r['x'] > 0.5) & (r['x'] < rs - 1.5) &
                  (r['y'] > 0.5) & (r['y'] < rs - 1.5) &
                  (gx >= 0) & (gx < cs) & (gy >= 0) & (gy < cs))
            out[i]['frame'].append(fr[ok]); out[i]['x'].append(gx[ok]); out[i]['y'].append(gy[ok])
            out[i]['sx'].append(sx[ok]); out[i]['sy'].append(sy[ok])
            buf[i] = dict(rois=[], fr=[], cx=[], cy=[], n=0)

        with open(self.dat, "rb") as fh:
            for s0 in range(0, self.ch, self.batch):
                s1 = min(s0 + self.batch, self.ch); act = s1 - s0
                block = self._read_block(fh, s0, act)
                for i in range(self.num_fovs):
                    cfg = self.det_cfg[i]
                    bs, thr, md = cfg['box_size'], cfg['threshold'], cfg['min_distance']
                    rs = cfg['roi_size']; half = rs // 2; region = cfg['region']
                    ph = self._photons_block(block, i)   # (act,cs,cs) vectorised
                    if region is not None:
                        x0, y0, x1, y1 = region
                        means = ph[:, y0:y1 + 1, x0:x1 + 1].mean(axis=(1, 2))
                        ph = np.maximum(ph - means[:, None, None], 0.0)
                    for li in range(act):
                        self.pb.advance()
                        fi = s0 + li
                        frame = ph[li]
                        coords = detect_spots_single_frame(frame, bs, thr, min_distance=md)
                        if len(coords) == 0:
                            continue
                        nrois = np.zeros((len(coords), rs, rs), np.float32)
                        for k, (cx, cy) in enumerate(coords):
                            ix, iy = int(round(cx)), int(round(cy))
                            sy0, sy1 = max(iy - half, 0), min(iy + half + 1, cs)
                            sx0, sx1 = max(ix - half, 0), min(ix + half + 1, cs)
                            dy0 = sy0 - (iy - half); dx0 = sx0 - (ix - half)
                            nrois[k, dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = frame[sy0:sy1, sx0:sx1]
                        b = buf[i]
                        b['rois'].append(nrois); b['fr'].append(np.full(len(coords), fi, np.int32))
                        b['cx'].append(coords[:, 0]); b['cy'].append(coords[:, 1]); b['n'] += len(coords)
                        if b['n'] >= fit_chunk:
                            _flush(i)
                del block
        for i in range(self.num_fovs):
            _flush(i)

        cat = lambda L: (np.concatenate(L) if L else np.zeros(0, np.float32))
        for i in range(self.num_fovs):
            self.clouds[i] = dict(frame=cat(out[i]['frame']).astype(np.int32),
                                  x=cat(out[i]['x']).astype(np.float32), y=cat(out[i]['y']).astype(np.float32),
                                  sx=cat(out[i]['sx']).astype(np.float32), sy=cat(out[i]['sy']).astype(np.float32))
            print(f"  FOV{i+1}: {len(self.clouds[i]['x'])} localisations")
        np.savez(os.path.join(self.outdir, "point_clouds.npz"),
                 **{f"fov{i+1}_{k}": self.clouds[i][k]
                    for i in range(self.num_fovs) for k in ('frame', 'x', 'y', 'sx', 'sy')})

    # ---- grouping ----
    def _group_indices(self):
        starts = list(range(0, self.ch, self.every))
        self.starts = starts
        self.centers_frame = [s0 + (min(s0+self.every, self.ch) - s0)//2 for s0 in starts]
        return starts

    def _group_cloud(self, fov_idx, s0, s1):
        c = self.clouds[fov_idx]
        m = (c['frame'] >= s0) & (c['frame'] < s1)
        return c['x'][m], c['y'][m], c['sx'][m], c['sy'][m]

    # ---- registration ----
    def _register(self):
        print("\n[GMM registration] per-group, per moving FOV")
        starts = self._group_indices()
        G = len(starts)
        self.group_params = {mi: np.zeros((G, 5), np.float32) for mi in self.mov_indices}
        for mi in self.mov_indices:
            ref_groups, mov_groups, counts = [], [], []
            for s0 in starts:
                s1 = min(s0 + self.every, self.ch)
                rx, ry, rsx, rsy = self._group_cloud(REF_IDX, s0, s1)
                mx, my, _, _ = self._group_cloud(mi, s0, s1)
                ref_groups.append((rx, ry, rsx, rsy))
                mov_groups.append((mx, my))
                counts.append((len(rx), len(mx)))
            self.group_counts[mi] = np.asarray(counts, np.int32)
            bnd = dict(scale_lo=self.p['scale_lo'], scale_hi=self.p['scale_hi'],
                       trans_lo=self.p['trans_lo'], trans_hi=self.p['trans_hi'],
                       angle_lo=np.radians(self.p['angle_lo_deg']),
                       angle_hi=np.radians(self.p['angle_hi_deg']))
            if self.gmm is not None:
                try:
                    params, _ = self.gmm.align(
                        ref_groups, mov_groups, n_iters=self.p['gmm_iters'],
                        enable_angle=self.p['enable_angle'], enable_scale=self.p['enable_scale'],
                        anneal0=self.p['anneal0'], **bnd)
                    self.pb.advance(G)          # one DLL call solves all groups
                except Exception as e:
                    print(f"  [gmm] GPU failed ({e}); using CPU fallback for FOV{mi+1}")
                    params = gmm_align_cpu(ref_groups, mov_groups,
                                           self.p['enable_angle'], self.p['enable_scale'],
                                           progress=self.pb.advance, **bnd)
            else:
                params = gmm_align_cpu(ref_groups, mov_groups,
                                       self.p['enable_angle'], self.p['enable_scale'],
                                       progress=self.pb.advance, **bnd)
            self.group_params[mi] = params
            med = np.median(params, axis=0)
            print(f"  FOV{mi+1}->FOV{REF_IDX+1}: median dx={med[0]:.2f} dy={med[1]:.2f} "
                  f"xs={med[2]:.4f} ys={med[3]:.4f} ang={np.degrees(med[4]):.3f} deg")

    # ---- outlier rejection ----
    def _fix_outliers(self):
        """
        Three-stage rejection, per moving FOV and per parameter:
          (a) groups whose point clouds are too sparse to register reliably
          (b) parameters sitting on the optimiser bounds (= non-convergence)
          (c) local (Hampel) outliers w.r.t. a rolling median
        Flagged entries are replaced by linear interpolation from their
        nearest valid neighbours; the flags are kept for plotting / CSV.
        """
        win = int(self.p.get('out_win', 15))
        nsig = float(self.p.get('out_nsig', 3.0))
        nmin = int(self.p.get('min_spots', 50))
        lims = [(self.p['trans_lo'], self.p['trans_hi']),
                (self.p['trans_lo'], self.p['trans_hi']),
                (self.p['scale_lo'], self.p['scale_hi']),
                (self.p['scale_lo'], self.p['scale_hi']),
                (np.radians(self.p['angle_lo_deg']), np.radians(self.p['angle_hi_deg']))]
        defaults = [0.0, 0.0, 1.0, 1.0, 0.0]
        active = [True, True, bool(self.p['enable_scale']), bool(self.p['enable_scale']),
                  bool(self.p['enable_angle'])]
        names = ['dx', 'dy', 'x_scale', 'y_scale', 'angle']

        print("\n[Outlier rejection] per-group parameters")
        for mi in self.mov_indices:
            P = self.group_params[mi].astype(np.float64)
            self.group_raw[mi] = P.copy()
            n = len(P)
            bad = np.zeros((n, 5), bool)
            if n < 5:
                self.group_bad[mi] = bad
                print(f"  FOV{mi+1}: only {n} group(s) — rejection skipped")
                continue

            # (a) sparse groups
            cnt = self.group_counts.get(mi)
            if cnt is not None and len(cnt) == n:
                sparse = (cnt[:, 0] < nmin) | (cnt[:, 1] < nmin)
                if sparse.sum() < 0.5 * n:          # don't reject everything
                    bad |= sparse[:, None]
                    if sparse.any():
                        print(f"  FOV{mi+1}: {int(sparse.sum())} sparse group(s) "
                              f"(<{nmin} spots) rejected")
                elif sparse.any():
                    print(f"  [warn] FOV{mi+1}: {int(sparse.sum())}/{n} groups below "
                          f"{nmin} spots — threshold ignored (lower 'Min spots / group')")

            # (b) parameters pinned to the bounds
            for c in range(5):
                if not active[c]:
                    continue
                loc, hic = lims[c]
                tol = 1e-3 * max(hic - loc, 1e-12)
                hit = (P[:, c] <= loc + tol) | (P[:, c] >= hic - tol)
                if 0 < hit.sum() < 0.3 * n:         # a few = failure, many = wrong bounds
                    bad[:, c] |= hit
                    print(f"  FOV{mi+1} {names[c]:8s}: {int(hit.sum())} group(s) on the bound")
                elif hit.sum() >= 0.3 * n:
                    print(f"  [warn] FOV{mi+1} {names[c]}: {int(hit.sum())}/{n} groups "
                          f"on the bound — widen the limits in the dialog")

            # (c) local outliers, two passes (a big spike inflates the first MAD)
            for _ in range(2):
                for c in range(5):
                    if not active[c]:
                        continue
                    v = _fill_invalid(P[:, c], bad[:, c], defaults[c])
                    bad[:, c] |= _hampel_mask(v, win, nsig)
                    P[:, c] = _fill_invalid(v, bad[:, c], defaults[c])

            for c in range(5):
                if not active[c]:
                    P[:, c] = defaults[c]
                else:
                    P[:, c] = np.clip(P[:, c], lims[c][0], lims[c][1])
                if bad[:, c].any():
                    print(f"  FOV{mi+1} {names[c]:8s}: {int(bad[:, c].sum())}/{n} "
                          f"group(s) replaced ({100.0*bad[:, c].sum()/n:.1f}%)")
            self.group_params[mi] = P.astype(np.float32)
            self.group_bad[mi] = bad

    def _save_group_csv(self):
        path = os.path.join(self.outdir, "group_params.csv")
        with open(path, "w") as f:
            cols = ["group", "center_frame"]
            for mi in self.mov_indices:
                cols += [f"fov{mi+1}_n_ref", f"fov{mi+1}_n_mov",
                         f"fov{mi+1}_dx", f"fov{mi+1}_dy", f"fov{mi+1}_angle_deg",
                         f"fov{mi+1}_x_scale", f"fov{mi+1}_y_scale",
                         f"fov{mi+1}_repaired"]
            f.write(",".join(cols) + "\n")
            for gi, cf in enumerate(self.centers_frame):
                row = [str(gi), str(cf)]
                for mi in self.mov_indices:
                    dx, dy, xs, ys, a = self.group_params[mi][gi]
                    cnt = self.group_counts.get(mi)
                    nr, nm = (cnt[gi] if cnt is not None and gi < len(cnt) else (-1, -1))
                    bad = self.group_bad.get(mi)
                    rep = int(bad[gi].any()) if bad is not None and gi < len(bad) else 0
                    row += [str(int(nr)), str(int(nm)),
                            f"{dx:.6f}", f"{dy:.6f}", f"{np.degrees(a):.6f}",
                            f"{xs:.8f}", f"{ys:.8f}", str(rep)]
                f.write(",".join(row) + "\n")
        print(f"  group params -> {path}")

    # ---- spline to per-frame ----
    def _spline(self):
        nodes = np.array(self.centers_frame, np.float64)
        frames = np.arange(self.ch, dtype=np.float64)
        strength = float(self.p.get('smooth', 1.0))
        lims = [(self.p['trans_lo'], self.p['trans_hi']),
                (self.p['trans_lo'], self.p['trans_hi']),
                (self.p['scale_lo'], self.p['scale_hi']),
                (self.p['scale_lo'], self.p['scale_hi']),
                (np.radians(self.p['angle_lo_deg']), np.radians(self.p['angle_hi_deg']))]
        self.frame_params = {}
        print(f"\n[Spline] smoothing strength = {strength} "
              f"({'exact interpolation' if strength <= 0 else 'penalised smoothing spline'})")
        for mi in self.mov_indices:
            P = self.group_params[mi]
            fp = np.zeros((self.ch, 5))
            for c in range(5):
                fp[:, c] = _smooth_curve(nodes, P[:, c], frames, strength,
                                         lims[c][0], lims[c][1])
            if not self.p['enable_angle']:
                fp[:, 4] = 0.0
            if not self.p['enable_scale']:
                fp[:, 2] = 1.0; fp[:, 3] = 1.0
            self.frame_params[mi] = fp
            d = np.abs(np.diff(fp[:, :2], axis=0)).max() if self.ch > 1 else 0.0
            rng = fp[:, :2].max(axis=0) - fp[:, :2].min(axis=0)
            print(f"  FOV{mi+1}: max frame-to-frame shift change = {d*1000:.3f} milli-px, "
                  f"total dx/dy range = {rng[0]:.3f}/{rng[1]:.3f} px")
        self._save_frame_csv()
        self._plot_params(nodes)

    def _save_frame_csv(self):
        path = os.path.join(self.outdir, "align_params.csv")
        with open(path, "w") as f:
            cols = ["frame"]
            for mi in self.mov_indices:
                cols += [f"fov{mi+1}_tx", f"fov{mi+1}_ty", f"fov{mi+1}_angle_deg",
                         f"fov{mi+1}_x_scale", f"fov{mi+1}_y_scale", f"fov{mi+1}_scale"]
            f.write(",".join(cols) + "\n")
            for fr in range(self.ch):
                row = [str(fr)]
                for mi in self.mov_indices:
                    dx, dy, xs, ys, a = self.frame_params[mi][fr]
                    row += [f"{dx:.6f}", f"{dy:.6f}", f"{np.degrees(a):.6f}",
                            f"{xs:.8f}", f"{ys:.8f}", f"{np.sqrt(abs(xs*ys)):.8f}"]
                f.write(",".join(row) + "\n")
        print(f"  per-frame params -> {path}")

    def _plot_params(self, nodes):
        nmov = len(self.mov_indices)
        fig, axes = plt.subplots(nmov, 5, figsize=(20*_SSCALE, 3.2*nmov*_SSCALE), squeeze=False)
        frames = np.arange(self.ch)
        titles = ['dx (px)', 'dy (px)', 'x_scale', 'y_scale', 'angle (deg)']
        for r, mi in enumerate(self.mov_indices):
            P = self.group_params[mi]
            raw = self.group_raw.get(mi, P)
            fp = self.frame_params[mi]
            bad = self.group_bad.get(mi, np.zeros(P.shape, bool))
            for c in range(5):
                ax = axes[r][c]
                yv = fp[:, c].copy(); nv = P[:, c].copy(); rv = raw[:, c].copy()
                if c == 4:
                    yv = np.degrees(yv); nv = np.degrees(nv); rv = np.degrees(rv)
                m = bad[:, c]
                if m.any():
                    ax.plot(nodes[m], rv[m], '.', ms=5, color='0.7', label='raw (rejected)')
                ax.plot(nodes[~m], nv[~m], 'o', ms=4, color='C2', label='groups')
                if m.any():
                    ax.plot(nodes[m], nv[m], 'x', ms=7, color='r', mew=1.6, label='repaired')
                ax.plot(frames, yv, '-', lw=1.2, color='C0', label='smoothed')
                ax.set_title(f"FOV{mi+1}->FOV{REF_IDX+1} {titles[c]}", fontsize=9)
                ax.grid(alpha=0.3); ax.legend(fontsize=7)
        plt.tight_layout()
        p = os.path.join(self.outdir, "spline_params.png")
        plt.savefig(p, dpi=150); plt.close(); print(f"  curves -> {p}")

    # ---- warp & save ----
    def _warp_save(self):
        print("\n[Warp] re-read .dat in batches, Spline warp (exact inverse of docx model)")
        cs = self.crop; bt = self.p['bigtiff']
        import random
        rf = random.randint(0, self.ch - 1)
        verify_frames = {}
        comb = np.zeros((self.ch, cs, cs), np.uint32)

        # incremental TIFF writers (bounded memory — no full-stack allocation).
        # NOTE: frames are written ONE AT A TIME with contiguous=True so that all
        # batches land in a single TIFF series. Writing a whole batch per
        # write() call (the previous behaviour) makes tifffile record only the
        # first batch's shape as the series length, so imread() later truncates
        # the stack to that first batch (the "only 200 of 30000 frames" bug).
        writers = {i: tifffile.TiffWriter(
                        os.path.join(self.outdir, f"FOV{i+1}_spline_align.tif"), bigtiff=bt)
                   for i in range(self.num_fovs)}
        bwriters = {}
        if self.p['save_batch']:
            bwriters = {i: tifffile.TiffWriter(
                            os.path.join(self.outdir, f"FOV{i+1}_batch_aligned.tif"), bigtiff=bt)
                        for i in range(self.num_fovs)}

        with open(self.dat, "rb") as fh:
            for s0 in range(0, self.ch, self.batch):
                s1 = min(s0 + self.batch, self.ch); act = s1 - s0
                block = self._read_block(fh, s0, act)
                for i in range(self.num_fovs):
                    ys, ye, xs, xe = self.crop_regions[i]
                    crop_block = np.ascontiguousarray(block[:, ys:ye, xs:xe])  # uint16 (act,cs,cs)
                    aligned = np.zeros((act, cs, cs), np.uint16)
                    baligned = np.zeros((act, cs, cs), np.uint16) if self.p['save_batch'] else None
                    if i == REF_IDX:
                        aligned[:] = crop_block
                        if baligned is not None:
                            baligned[:] = crop_block
                    else:
                        for li in range(act):
                            fi = s0 + li
                            dx, dy, sx, sy, a = self.frame_params[i][fi]
                            self.pb.advance()
                            aligned[li] = warp_fov_doc(crop_block[li],
                                dict(dx=dx, dy=dy, x_scale=sx, y_scale=sy, angle=a), order=5)
                            if baligned is not None:
                                gi = fi // self.every
                                gi = min(gi, len(self.group_params[i]) - 1)
                                dxg, dyg, sxg, syg, ag = self.group_params[i][gi]
                                baligned[li] = warp_fov_doc(crop_block[li],
                                    dict(dx=dxg, dy=dyg, x_scale=sxg, y_scale=syg, angle=ag), order=5)
                    # write frame-by-frame, contiguous -> one clean TIFF series
                    for li in range(act):
                        writers[i].write(aligned[li], photometric='minisblack',
                                         contiguous=True)
                        if baligned is not None:
                            bwriters[i].write(baligned[li],
                                              photometric='minisblack',
                                              contiguous=True)
                    comb[s0:s1] += aligned.astype(np.uint32)
                    if s0 <= rf < s1:
                        verify_frames[i] = aligned[rf - s0].copy()
                del block
        for i in range(self.num_fovs):
            writers[i].close()
            if bwriters:
                bwriters[i].close()
        for i in range(self.num_fovs):
            print(f"  FOV{i+1}_spline_align.tif  ({self.ch}, {cs}, {cs})")

        # combined sum
        mx = comb.max()
        if mx <= 65535:
            tifffile.imwrite(os.path.join(self.outdir, "combined_sum.tif"),
                             comb.astype(np.uint16), photometric='minisblack', bigtiff=bt)
        else:
            tifffile.imwrite(os.path.join(self.outdir, "combined_sum_uint32.tif"),
                             comb, photometric='minisblack', bigtiff=bt)
            norm = (comb.astype(np.float64) / mx * 65535).astype(np.uint16)
            tifffile.imwrite(os.path.join(self.outdir, "combined_sum_norm16.tif"),
                             norm, photometric='minisblack', bigtiff=bt)
        del comb
        print("  combined_sum saved")
        return verify_frames, rf

    def _verify(self, frames, rf):
        # ---- one separate figure per FOV (aligned random frame) ----
        for i in range(self.num_fovs):
            f_ = frames[i].astype(np.float32)
            lo, hi = np.percentile(f_, 1), np.percentile(f_, 99.5)
            if hi - lo < 1:
                hi = lo + 1
            tag = f"FOV{i+1}" + (" (ref)" if i == REF_IDX else "")
            fig = plt.figure(f"{tag} aligned  frame {rf}", figsize=(5 * _SSCALE, 5 * _SSCALE))
            ax = fig.add_subplot(111)
            ax.imshow(f_, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{tag}  aligned  (frame {rf})"); ax.axis('off')
            fig.tight_layout()
            fig.savefig(os.path.join(self.outdir, f"verify_FOV{i+1}_frame_{rf}.png"), dpi=150)

        # ---- overlay + NCC (saved) ----
        chs = []
        for i in range(self.num_fovs):
            f_ = frames[i].astype(np.float32)
            lo, hi = np.percentile(f_, 1), np.percentile(f_, 99.5)
            if hi - lo < 1:
                hi = lo + 1
            chs.append(np.clip((f_ - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))
        if self.num_fovs >= 3:
            overlay = np.stack(chs[:3], -1); label = "R/G/B = FOV1/FOV2/FOV3"
        else:
            overlay = np.stack([chs[0], chs[min(1, len(chs)-1)], np.zeros_like(chs[0])], -1)
            label = "R/G = FOV1/FOV2"
        figo = plt.figure(f"Overlay frame {rf}", figsize=(6 * _SSCALE, 6 * _SSCALE))
        axo = figo.add_subplot(111)
        axo.imshow(overlay); axo.set_title(f"Overlay {label}  frame {rf}"); axo.axis('off')
        figo.tight_layout()
        figo.savefig(os.path.join(self.outdir, f"overlay_{rf}.png"), dpi=150)
        print(f"  verify frame = {rf}  (per-FOV figures + overlay saved)")
        print("  NCC:")
        for i in range(self.num_fovs):
            for j in range(i + 1, self.num_fovs):
                a = frames[i].astype(np.float64); b = frames[j].astype(np.float64)
                an = (a - a.mean()) / (a.std() + 1e-10)
                bn = (b - b.mean()) / (b.std() + 1e-10)
                print(f"    FOV{i+1} vs FOV{j+1}: {np.mean(an * bn):.6f}")
        plt.show()   # show the per-FOV figures on screen

    # ---- run ----
    def run(self):
        print("=" * 60)
        print("  Multi-FOV Alignment — Point-Cloud GMM")
        print("=" * 60)
        if not self._select():
            return print("Cancelled.")
        if not self._load_dlls():
            return
        self._interactive_fov()
        if not self._detect():
            return print("Cancelled during detection.")
        # ---- long, non-interactive part: one overall progress bar ----
        n_groups = -(-self.ch // self.every)
        n_mov = len(self.mov_indices)
        with TotalProgress(PROGRESS_STAGES) as pb:
            self.pb = pb
            try:
                pb.begin('fit', self.ch * self.num_fovs)
                self._fit_clouds()
                pb.begin('gmm', n_groups * n_mov)
                self._register()
                pb.begin('post', 2)
                self._fix_outliers()
                self._save_group_csv()
                pb.advance()
                self._spline()
                pb.advance()
                pb.begin('warp', self.ch * n_mov)
                verify_frames, rf = self._warp_save()
            finally:
                self.pb = _NullProgress()
        # verification figures are shown after the bar has finished
        self._verify(verify_frames, rf)
        print("\n" + "=" * 60 + "\n  Done!\n" + "=" * 60)


def main():
    dlg = ParameterDialog()
    if dlg.result is None:
        return print("Cancelled.")
    try:
        GMMAlignPipeline(dlg.result).run()
    except Exception as e:
        print(f"\n[Error] {e}"); traceback.print_exc()
        try:
            messagebox.showerror("Error", str(e))
        except Exception:
            pass


if __name__ == "__main__":
    main()
