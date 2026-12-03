#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
silm_viewer.py
────────────────────
Multi-file SiLM viewer with RCC drift correction, z-filtering,
per-dataset CUDA refit, and cross-section tools.

v4: + cross-section delete/refit with propagation back to dataset,
    comprehensive save with all original fields, 2-or-3 DS support.
v4.1: Fix progressive plot shrinking on display update (fig.clf approach).
"""
# Author: LI Hangfeng



import sys, os, ctypes, re
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QScrollArea, QGroupBox, QFormLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QMessageBox, QSizePolicy, QDialog,
    QFrame, QSplitter, QTabWidget, QComboBox, QCheckBox,
    QProgressBar, QTextEdit, QGridLayout, QRadioButton, QButtonGroup,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QColor, QFont

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavToolbar,
)
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from matplotlib.widgets import LassoSelector
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════
def _fv(widget, fallback=0.0):
    try: return float(widget.text().strip().replace(',', '.'))
    except ValueError: return fallback

def _hline():
    ln = QFrame(); ln.setFrameShape(QFrame.HLine); ln.setFrameShadow(QFrame.Sunken)
    return ln

def _field_names(raw):
    if raw is None: return "(not loaded)"
    if isinstance(raw, dict): return list(raw.keys())
    if hasattr(raw, 'dtype') and raw.dtype.names: return list(raw.dtype.names)
    return f"type={type(raw).__name__}, shape={getattr(raw,'shape','?')}"

def _screen_scale():
    """Get scale factor based on screen size (reference: 1920x1080)."""
    try:
        app = QApplication.instance()
        if app is None:
            return 1.0
        screen = app.primaryScreen()
        if screen is None:
            return 1.0
        geom = screen.availableGeometry()
        return min(geom.width() / 1920, geom.height() / 1080, 1.0)
    except Exception:
        return 1.0


def _add_cuda_to_path():
    if sys.platform != 'win32': return
    for ver in ('12.4','12.3','12.2','12.1','12.0','11.8','11.7','11.6','11.0'):
        p = rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v{ver}\bin"
        if os.path.isdir(p) and p not in os.environ.get('PATH', ''):
            os.environ['PATH'] = p + os.pathsep + os.environ.get('PATH', '')
            break

def parse_range_list(text):
    text = text.strip()
    pairs = re.findall(r'\(\s*([\d.\-+eE]+)\s*,\s*([\d.\-+eE]+)\s*\)', text)
    return [(float(a), float(b)) for a, b in pairs]

def in_any_range(values, ranges):
    mask = np.zeros(len(values), dtype=bool)
    for lo, hi in ranges:
        mask |= (values >= lo) & (values <= hi)
    return mask


# ═══════════════════════════════════════════════════════════════
#  SiLM Fresnel optics
# ═══════════════════════════════════════════════════════════════
def compute_silm_params(angles_deg, wavelength=639.0,
                        n_med=1.331, n_ox=1.456, n_si=3.856, d_ox=481.0):
    angles = np.deg2rad(np.asarray(angles_deg, dtype=float))
    n_Si = complex(n_si, 0.0)
    absr, angr, zf = [], [], []
    for th in angles:
        c_med = np.cos(th); s_med = np.sin(th)
        s_ox = n_med * s_med / n_ox
        c_ox = np.sqrt(complex(1 - s_ox**2))
        s_si = n_med * s_med / n_Si
        c_si = np.sqrt(1 - s_si**2)
        r12 = (n_med*c_med - n_ox*c_ox) / (n_med*c_med + n_ox*c_ox)
        r23 = (n_ox*c_ox - n_Si*c_si) / (n_ox*c_ox + n_Si*c_si)
        delta = 2*np.pi * n_ox * c_ox * d_ox / wavelength
        r = (r12 + r23*np.exp(2j*delta)) / (1 + r12*r23*np.exp(2j*delta))
        absr.append(abs(r)); angr.append(float(np.angle(r)))
        zf.append(float(4*np.pi * n_med * np.cos(th) / wavelength))
    return (np.array(absr, np.float32), np.array(angr, np.float32),
            np.array(zf, np.float32))


# ═══════════════════════════════════════════════════════════════
#  DLL wrapper
# ═══════════════════════════════════════════════════════════════
class RefitZDLL:
    def __init__(self, dll_path):
        _add_cuda_to_path()
        self.lib = ctypes.CDLL(dll_path)
        L = self.lib
        if not hasattr(L, 'refit_z_perpoint'):
            raise RuntimeError(
                f"{os.path.basename(dll_path)} does not export refit_z_perpoint.\n"
                "Rebuild GPU_fit/silm_lse_zrange.dll with compile.bat "
                "(the current source includes it), or keep using the CPU refit.")
        L.refit_z_perpoint.restype = None
        L.refit_z_perpoint.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        L.addone.restype = None
        L.addone.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
        arr = (ctypes.c_uint * 1)(0)
        L.addone(arr, 0)
        if arr[0] != 1:
            raise RuntimeError("DLL addone test failed")

    def fit(self, data, absrTE, anglerTE, zfact,
            zmin_arr, zmax_arr, n_starts=50, iterations=200):
        sz_mea, sz_angle = data.shape
        # The angle boxes always hold 4 values; use only as many as the data
        # has channels (3-FOV data -> first 3 angles).
        if len(absrTE) < sz_angle:
            raise ValueError(f"{sz_angle} photon channels but only {len(absrTE)} angles")
        absrTE, anglerTE, zfact = absrTE[:sz_angle], anglerTE[:sz_angle], zfact[:sz_angle]
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        d = f32(data); ar = f32(absrTE); an = f32(anglerTE); zf_ = f32(zfact)
        zn = f32(zmin_arr); zx = f32(zmax_arr)
        res = np.zeros(sz_mea * 2, dtype=np.float32)
        err = np.zeros(sz_mea * 3, dtype=np.float32)
        self.lib.refit_z_perpoint(
            ptr(d), ptr(ar), ptr(an), ptr(zf_),
            ctypes.c_size_t(sz_mea), ctypes.c_size_t(sz_angle),
            ctypes.c_size_t(int(iterations)),
            ptr(res), ptr(err), ctypes.c_int(int(n_starts)),
            ptr(zn), ptr(zx))
        return res.reshape(sz_mea, 2), err.reshape(sz_mea, 3)


def _default_refit_backend():
    """GPU refit if GPU_fit/silm_lse_zrange.dll provides it, else CPU (numba)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if sys.platform == 'win32':
        for d in (os.path.join(here, 'GPU_fit'), os.path.join(os.getcwd(), 'GPU_fit')):
            path = os.path.join(d, 'silm_lse_zrange.dll')
            if os.path.isfile(path):
                try:
                    return RefitZDLL(path), f"GPU: {os.path.basename(path)} (auto)"
                except Exception as e:
                    print(f"[Refit] GPU DLL not usable ({e}); using CPU refit.")
                    break
    try:
        from silm_zfit_cpu import RefitZCPU
        return RefitZCPU(), "CPU (numba) — load a DLL for GPU speed"
    except Exception as e:
        print(f"[Refit] CPU refit unavailable: {e}")
        return None, "(no DLL)"


# ═══════════════════════════════════════════════════════════════
#  RCC core (XY only)
# ═══════════════════════════════════════════════════════════════
def _upsampled_dft(cc_freq, region_size, upsample_factor, row_offset, col_offset):
    nr, nc = cc_freq.shape
    col_k = np.exp(-1j*2*np.pi/(nc*upsample_factor) *
        np.fft.ifftshift(np.arange(nc)-nc//2)[:,None] *
        (np.arange(region_size)+col_offset)[None,:])
    row_k = np.exp(-1j*2*np.pi/(nr*upsample_factor) *
        (np.arange(region_size)+row_offset)[:,None] *
        np.fft.ifftshift(np.arange(nr)-nr//2)[None,:])
    return row_k @ cc_freq @ col_k

def _cross_correlation_2d(img1, img2, upsample_factor=100):
    img1 = img1 - img1.mean(); img2 = img2 - img2.mean()
    n1 = np.sqrt(np.sum(img1**2)); n2 = np.sqrt(np.sum(img2**2))
    if n1 < 1e-10 or n2 < 1e-10: return 0., 0., 0.
    img1 /= n1; img2 /= n2
    shape = img1.shape
    f1 = np.fft.fft2(img1); f2 = np.fft.fft2(img2)
    cc_freq = np.conj(f1) * f2
    cc = np.fft.ifft2(cc_freq).real
    peak = np.unravel_index(np.argmax(cc), shape)
    d0 = float(peak[0]); d1 = float(peak[1])
    if d0 > shape[0]//2: d0 -= shape[0]
    if d1 > shape[1]//2: d1 -= shape[1]
    if upsample_factor <= 1: return d0, d1, cc[peak]
    region = int(np.ceil(upsample_factor * 1.5))
    d0u = round(d0 * upsample_factor); d1u = round(d1 * upsample_factor)
    r0 = d0u - region//2; c0 = d1u - region//2
    cc_up = _upsampled_dft(cc_freq, region, upsample_factor, r0, c0).real
    pu = np.unravel_index(np.argmax(cc_up), cc_up.shape)
    d0 = (r0 + pu[0]) / upsample_factor
    d1 = (c0 + pu[1]) / upsample_factor
    return d0, d1, cc_up[pu] / (upsample_factor**2)

def _build_2d_histogram(a, b, pixel_size, a_range, b_range, smooth_sigma=1.0):
    a_bins = np.arange(a_range[0], a_range[1] + pixel_size, pixel_size)
    b_bins = np.arange(b_range[0], b_range[1] + pixel_size, pixel_size)
    hist, _, _ = np.histogram2d(a, b, bins=[a_bins, b_bins])
    if smooth_sigma > 0: hist = gaussian_filter(hist, sigma=smooth_sigma)
    return hist

def _rcc_solve_drift(n_seg, pair_shifts):
    if not pair_shifts: return np.zeros(n_seg)
    nu = n_seg - 1
    A = np.zeros((len(pair_shifts), nu))
    b = np.zeros(len(pair_shifts)); w = np.zeros(len(pair_shifts))
    for k, (i, j, sv, wt) in enumerate(pair_shifts):
        if j > 0: A[k, j-1] = 1.
        if i > 0: A[k, i-1] = -1.
        b[k] = sv; w[k] = wt
    W = np.diag(w)
    try: dp, _, _, _ = np.linalg.lstsq(W @ A, W @ b, rcond=None)
    except: dp = np.zeros(nu)
    d = np.zeros(n_seg); d[1:] = dp
    return d

def compute_drift_xy(frames, x, y, window_size, pixel_size_xy,
                     frame_range=None, upsample_factor=100, progress_cb=None):
    if frame_range is None:
        frame_min, frame_max = int(frames.min()), int(frames.max())
    else:
        frame_min, frame_max = frame_range
    seg_edges = np.arange(frame_min, frame_max + 1, window_size)
    if seg_edges[-1] < frame_max:
        seg_edges = np.append(seg_edges, frame_max + 1)
    n_seg = len(seg_edges) - 1
    seg_centers = 0.5 * (seg_edges[:-1] + seg_edges[1:])
    if n_seg < 2:
        af = np.arange(frame_min, frame_max + 1)
        return np.zeros(len(af)), np.zeros(len(af)), af
    pad = pixel_size_xy * 5
    x_range = (x.min() - pad, x.max() + pad)
    y_range = (y.min() - pad, y.max() + pad)
    seg_imgs, seg_counts = [], []
    for k in range(n_seg):
        mask = (frames >= seg_edges[k]) & (frames < seg_edges[k+1])
        cnt = int(np.sum(mask)); seg_counts.append(cnt)
        if cnt < 10:
            nx = max(1, int((x_range[1]-x_range[0])/pixel_size_xy))
            ny = max(1, int((y_range[1]-y_range[0])/pixel_size_xy))
            seg_imgs.append(np.zeros((nx, ny)))
            continue
        seg_imgs.append(_build_2d_histogram(
            x[mask], y[mask], pixel_size_xy, x_range, y_range))
    total = n_seg * (n_seg - 1) // 2
    px, py = [], []
    done = 0
    for i in range(n_seg):
        for j in range(i+1, n_seg):
            done += 1
            if progress_cb and total > 0: progress_cb(int(100 * done / total))
            if seg_counts[i] < 10 or seg_counts[j] < 10: continue
            dx, dy, ccv = _cross_correlation_2d(
                seg_imgs[i], seg_imgs[j], upsample_factor)
            dx_nm = dx * pixel_size_xy; dy_nm = dy * pixel_size_xy
            if ccv > 0.01:
                px.append((i, j, dx_nm, ccv))
                py.append((i, j, dy_nm, ccv))
    dsx = _rcc_solve_drift(n_seg, px)
    dsy = _rcc_solve_drift(n_seg, py)
    af = np.arange(frame_min, frame_max + 1)
    drift_x = interp1d(seg_centers, dsx, kind='linear',
                       fill_value='extrapolate')(af)
    drift_y = interp1d(seg_centers, dsy, kind='linear',
                       fill_value='extrapolate')(af)
    return drift_x, drift_y, af


# ═══════════════════════════════════════════════════════════════
#  Cross-correlation alignment between two point clouds
# ═══════════════════════════════════════════════════════════════
def align_two_clouds(x1, y1, x2, y2, pixel_size=50.0, upsample_factor=100):
    all_x = np.concatenate([x1, x2]); all_y = np.concatenate([y1, y2])
    pad = pixel_size * 5
    x_range = (all_x.min() - pad, all_x.max() + pad)
    y_range = (all_y.min() - pad, all_y.max() + pad)
    h1 = _build_2d_histogram(x1, y1, pixel_size, x_range, y_range, smooth_sigma=1.5)
    h2 = _build_2d_histogram(x2, y2, pixel_size, x_range, y_range, smooth_sigma=1.5)
    dx, dy, ccv = _cross_correlation_2d(h1, h2, upsample_factor)
    return dx * pixel_size, dy * pixel_size, ccv


# ═══════════════════════════════════════════════════════════════
#  Worker threads
# ═══════════════════════════════════════════════════════════════
class RCCWorker(QThread):
    finished = pyqtSignal(object, object, object)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, frames, x, y, window_size, pixel_size_xy):
        super().__init__()
        self.frames = frames; self.x = x; self.y = y
        self.window_size = window_size; self.pixel_size_xy = pixel_size_xy

    def run(self):
        try:
            dx, dy, af = compute_drift_xy(
                self.frames, self.x, self.y,
                self.window_size, self.pixel_size_xy,
                progress_cb=self.progress.emit)
            self.finished.emit(dx, dy, af)
        except Exception as e:
            self.error.emit(str(e))


class RefitWorker(QThread):
    finished = pyqtSignal(int, object, object)
    error = pyqtSignal(str)

    def __init__(self, dll, ds_idx, data, absrTE, anglerTE, zfact,
                 zmin_arr, zmax_arr, n_starts, iterations):
        super().__init__()
        self.dll = dll; self.ds_idx = ds_idx; self.data = data
        self.absrTE = absrTE; self.anglerTE = anglerTE; self.zfact = zfact
        self.zmin_arr = zmin_arr; self.zmax_arr = zmax_arr
        self.n_starts = n_starts; self.iterations = iterations

    def run(self):
        try:
            res, err = self.dll.fit(
                self.data, self.absrTE, self.anglerTE, self.zfact,
                self.zmin_arr, self.zmax_arr,
                n_starts=self.n_starts, iterations=self.iterations)
            self.finished.emit(self.ds_idx, res, err)
        except Exception as e:
            self.error.emit(str(e))


# ═══════════════════════════════════════════════════════════════
#  Lasso Action Choice Dialog
# ═══════════════════════════════════════════════════════════════
class LassoActionDialog(QDialog):
    """Small dialog to choose what to do with lasso-selected points."""
    def __init__(self, n_selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Lasso Action")
        self.setFixedWidth(int(320 * _screen_scale()))
        self.choice = None  # 'delete', 'refit', 'inspect', or None

        vl = QVBoxLayout(self)
        lbl = QLabel(f"<b>{n_selected:,}</b> points selected.\nWhat do you want to do?")
        lbl.setStyleSheet("font-size:12px; padding:8px;")
        lbl.setWordWrap(True)
        vl.addWidget(lbl)

        btn_delete = QPushButton("🗑  Delete these points")
        btn_delete.setStyleSheet(
            "background:#C62828;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:12px;")
        btn_delete.clicked.connect(lambda: self._choose('delete'))
        vl.addWidget(btn_delete)

        btn_refit = QPushButton("🔬  Refit these points (CUDA)")
        btn_refit.setStyleSheet(
            "background:#E65100;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:12px;")
        btn_refit.clicked.connect(lambda: self._choose('refit'))
        vl.addWidget(btn_refit)

        btn_inspect = QPushButton("📋  Inspect only (table + histograms)")
        btn_inspect.setStyleSheet(
            "background:#1565C0;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:12px;")
        btn_inspect.clicked.connect(lambda: self._choose('inspect'))
        vl.addWidget(btn_inspect)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("padding:6px; font-size:11px;")
        btn_cancel.clicked.connect(self.reject)
        vl.addWidget(btn_cancel)

    def _choose(self, action):
        self.choice = action
        self.accept()


# ═══════════════════════════════════════════════════════════════
#  Dialogs
# ═══════════════════════════════════════════════════════════════
class DriftCurveDialog(QDialog):
    def __init__(self, all_frames, drift_x, drift_y, title_extra="", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"RCC Drift Curves (XY) {title_extra}")
        sc = _screen_scale(); self.resize(int(900 * sc), int(350 * sc))
        vl = QVBoxLayout(self)
        fig = Figure(figsize=(9 * _screen_scale(), 3 * _screen_scale()), dpi=100)
        canvas = FigureCanvas(fig)
        vl.addWidget(NavToolbar(canvas, self)); vl.addWidget(canvas)
        for i, (d, c, lbl) in enumerate([
            (drift_x, '#e53935', 'X drift (nm)'),
            (drift_y, '#1e88e5', 'Y drift (nm)')]):
            ax = fig.add_subplot(1, 2, i+1)
            ax.plot(all_frames, d, color=c, lw=1.2)
            ax.set_xlabel('Frame'); ax.set_ylabel(lbl)
            ax.set_title(lbl); ax.grid(alpha=.3)
        fig.tight_layout(); canvas.draw()
        btn = QPushButton("Close"); btn.clicked.connect(self.accept)
        vl.addWidget(btn)


class CrossSectionDialog(QDialog):
    # Signals to propagate changes back to MainWindow
    points_deleted = pyqtSignal(object, object)   # (ds_indices, orig_indices)
    points_refitted = pyqtSignal(object, object, object)  # (ds_indices, orig_indices, new_z)

    def __init__(self, x_long, y_short, z_sel, z_min, z_max,
                 title_extra="", parent=None,
                 extra_sigma_x=None, extra_sigma_y=None,
                 extra_frame=None, extra_N_total=None,
                 extra_x_nm=None, extra_y_nm=None,
                 extra_N_data=None, extra_num_fovs=3,
                 extra_dll=None, extra_optics=None,
                 extra_orig_indices=None, extra_ds_indices=None):
        super().__init__(parent)
        n = len(z_sel)
        self.setWindowTitle(f"Cross-section  {title_extra}  ({n:,} mols)")
        sc = _screen_scale(); self.resize(int(1200 * sc), int(600 * sc))

        # Store all data for lasso selection
        self._x_long = x_long
        self._y_short = y_short
        self._z = z_sel.copy()
        self._z_orig = z_sel.copy()
        self._z_min = z_min; self._z_max = z_max
        self._sigma_x = extra_sigma_x
        self._sigma_y = extra_sigma_y
        self._frame = extra_frame
        self._N_total = extra_N_total
        self._orig_x = extra_x_nm
        self._orig_y = extra_y_nm
        self._N_data = extra_N_data
        self._num_fovs = extra_num_fovs
        self._dll = extra_dll
        self._optics = extra_optics or {}
        self._has_extra = (extra_sigma_x is not None)

        # Index tracking for propagation back to Dataset
        self._orig_indices = extra_orig_indices  # indices into original DS arrays
        self._ds_indices = extra_ds_indices      # which DS each point belongs to

        # Persistent refit params
        self._last_refit_params = dict(self._optics)

        # Refit undo stack
        self._refit_undo_stack = []

        # Delete undo stack: list of (local_indices, snapshot_dict)
        self._delete_undo_stack = []

        # Highlight markers
        self._highlight_xz = None
        self._highlight_yz = None

        # Alive mask: tracks which points are still alive (not deleted)
        self._alive = np.ones(n, dtype=bool)

        vl = QVBoxLayout(self)

        # Instruction label
        lbl_instr = QLabel(
            "💡 Left-drag on XZ/YZ → lasso select → Delete / Refit / Inspect")
        lbl_instr.setStyleSheet(
            "font-size:10px; color:#1565C0; font-weight:bold;")
        vl.addWidget(lbl_instr)

        self.fig = Figure(figsize=(12 * _screen_scale(), 5 * _screen_scale()), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        vl.addWidget(NavToolbar(self.canvas, self)); vl.addWidget(self.canvas)

        self._scatter_s = max(1, min(10, 20000 // max(n, 1)))
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122)
        self._draw_scatters()

        sm = cm.ScalarMappable(
            norm=mcolors.Normalize(vmin=z_min, vmax=z_max),
            cmap=matplotlib.colormaps['hsv']); sm.set_array([])
        self.fig.colorbar(sm, ax=[self.ax1, self.ax2],
                          label='z (nm)', fraction=.03, pad=.02)
        self.fig.tight_layout(); self.canvas.draw()

        # Lasso selectors
        self._lasso_xz = LassoSelector(
            self.ax1, self._on_lasso_xz, button=[1], useblit=True)
        self._lasso_yz = LassoSelector(
            self.ax2, self._on_lasso_yz, button=[1], useblit=True)

        # Bottom bar
        hl_bot = QHBoxLayout()
        self._lbl_status = QLabel(f"{n:,} points in cross-section")
        self._lbl_status.setStyleSheet("font-size:10px; color:#555;")
        hl_bot.addWidget(self._lbl_status)

        self.btn_undo_refit = QPushButton("↩ Undo last refit")
        self.btn_undo_refit.setStyleSheet(
            "font-size:10px; color:#C62828; font-weight:bold;")
        self.btn_undo_refit.setEnabled(False)
        self.btn_undo_refit.clicked.connect(self._undo_refit)
        hl_bot.addWidget(self.btn_undo_refit)

        self.btn_undo_delete = QPushButton("↩ Undo last delete")
        self.btn_undo_delete.setStyleSheet(
            "font-size:10px; color:#C62828; font-weight:bold;")
        self.btn_undo_delete.setEnabled(False)
        self.btn_undo_delete.clicked.connect(self._undo_delete)
        hl_bot.addWidget(self.btn_undo_delete)

        self.btn_reset_refit = QPushButton("Reset all refits")
        self.btn_reset_refit.setStyleSheet("font-size:10px;")
        self.btn_reset_refit.clicked.connect(self._reset_all_refits)
        hl_bot.addWidget(self.btn_reset_refit)

        hl_bot.addStretch()
        btn = QPushButton("Close"); btn.clicked.connect(self.accept)
        hl_bot.addWidget(btn)
        vl.addLayout(hl_bot)

        self._inspectors = []

    # ── drawing helpers ──────────────────────────────────────
    def _draw_scatters(self):
        alive = self._alive
        for ax, data_x, xlabel, title in [
            (self.ax1, self._x_long[alive], 'Long axis (nm)', 'XZ  (drag to lasso)'),
            (self.ax2, self._y_short[alive], 'Short axis (nm)', 'YZ  (drag to lasso)'),
        ]:
            ax.cla()
            z_alive = self._z[alive]
            norm = mcolors.Normalize(vmin=self._z_min, vmax=self._z_max)
            colors = matplotlib.colormaps['hsv'](
                norm(np.clip(z_alive, self._z_min, self._z_max)))
            ax.scatter(data_x, z_alive, c=colors, s=self._scatter_s,
                       alpha=0.7, linewidths=0, rasterized=True)
            ax.set_xlabel(xlabel); ax.set_ylabel('z (nm)')
            ax.set_ylim(self._z_min, self._z_max)
            n_alive = int(alive.sum())
            ax.set_title(f"{title}  ({n_alive:,} pts)"); ax.grid(alpha=.3)

    def _refresh_plot(self):
        self._draw_scatters()
        self.fig.tight_layout(); self.canvas.draw()
        self._lasso_xz = LassoSelector(
            self.ax1, self._on_lasso_xz, button=[1], useblit=True)
        self._lasso_yz = LassoSelector(
            self.ax2, self._on_lasso_yz, button=[1], useblit=True)

    # ── lasso ────────────────────────────────────────────────
    def _on_lasso_xz(self, verts):
        self._do_lasso(verts, self._x_long, 'XZ')

    def _on_lasso_yz(self, verts):
        self._do_lasso(verts, self._y_short, 'YZ')

    def _do_lasso(self, verts, axis_data_full, which):
        if len(verts) < 3: return
        path = MplPath(verts)
        # Only test alive points
        alive = self._alive
        alive_indices = np.where(alive)[0]
        axis_data = axis_data_full[alive]
        z_data = self._z[alive]
        pts = np.column_stack([axis_data, z_data])
        inside = path.contains_points(pts)
        n_sel = int(inside.sum())
        self._lbl_status.setText(
            f"Lasso ({which}): {n_sel:,} / {int(alive.sum()):,} selected")
        if n_sel == 0:
            QMessageBox.information(self, "Empty",
                                    "No points inside lasso."); return

        # Map back to full array indices
        selected_full_indices = alive_indices[inside]

        # Show action choice dialog
        dlg = LassoActionDialog(n_sel, parent=self)
        if dlg.exec_() != QDialog.Accepted or dlg.choice is None:
            return

        if dlg.choice == 'delete':
            self._delete_points(selected_full_indices)
        elif dlg.choice == 'refit':
            self._open_inspector(selected_full_indices, allow_refit=True)
        elif dlg.choice == 'inspect':
            self._open_inspector(selected_full_indices, allow_refit=False)

    def _delete_points(self, full_indices):
        """Mark points as deleted, emit signal, refresh plot."""
        n_del = len(full_indices)
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete {n_del:,} points permanently?\n"
            f"(You can undo within this dialog, and changes are saved on Close.)",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        # Save undo snapshot
        self._delete_undo_stack.append(full_indices.copy())

        # Mark as dead
        self._alive[full_indices] = False

        # Emit to MainWindow
        if self._ds_indices is not None and self._orig_indices is not None:
            self.points_deleted.emit(
                self._ds_indices[full_indices].copy(),
                self._orig_indices[full_indices].copy())

        n_alive = int(self._alive.sum())
        self._lbl_status.setText(
            f"Deleted {n_del:,} pts  |  {n_alive:,} remaining  "
            f"(undo stack: {len(self._delete_undo_stack)})")
        self.btn_undo_delete.setEnabled(True)
        self._refresh_plot()

    def _undo_delete(self):
        if not self._delete_undo_stack:
            QMessageBox.information(self, "Nothing", "Nothing to undo."); return
        full_indices = self._delete_undo_stack.pop()
        self._alive[full_indices] = True

        # Emit un-delete to MainWindow
        if self._ds_indices is not None and self._orig_indices is not None:
            # Re-enable points: we emit with negative signal
            # We'll use a special method on MainWindow
            parent = self.parent()
            while parent and not isinstance(parent, QMainWindow):
                parent = parent.parent()
            if parent and hasattr(parent, '_on_cs_undelete'):
                parent._on_cs_undelete(
                    self._ds_indices[full_indices],
                    self._orig_indices[full_indices])

        self.btn_undo_delete.setEnabled(len(self._delete_undo_stack) > 0)
        n_alive = int(self._alive.sum())
        self._lbl_status.setText(
            f"Undo delete done.  {n_alive:,} alive.  "
            f"Remaining undo steps: {len(self._delete_undo_stack)}")
        self._refresh_plot()

    def _open_inspector(self, full_indices, allow_refit=True):
        """Open PointInspectorDialog for the given full_indices."""
        data = {
            'x_long': self._x_long[full_indices],
            'y_short': self._y_short[full_indices],
            'z': self._z[full_indices],
            'indices': full_indices,
        }
        if self._sigma_x is not None: data['sigma_x'] = self._sigma_x[full_indices]
        if self._sigma_y is not None: data['sigma_y'] = self._sigma_y[full_indices]
        if self._frame is not None: data['frame'] = self._frame[full_indices]
        if self._N_total is not None: data['N_total'] = self._N_total[full_indices]
        if self._orig_x is not None: data['x_nm'] = self._orig_x[full_indices]
        if self._orig_y is not None: data['y_nm'] = self._orig_y[full_indices]
        if self._N_data is not None:
            data['N_data'] = self._N_data[full_indices]
            data['num_fovs'] = self._num_fovs
        # Pass dataset-level indices
        if self._orig_indices is not None:
            data['orig_indices'] = self._orig_indices[full_indices]
        if self._ds_indices is not None:
            data['ds_indices'] = self._ds_indices[full_indices]

        dlg = PointInspectorDialog(
            data, self._z_min, self._z_max,
            which="XZ/YZ", parent=self,
            dll=self._dll if allow_refit else None,
            optics_defaults=self._last_refit_params)
        dlg.highlight_point.connect(self._on_highlight)
        dlg.clear_highlight.connect(self._on_clear_highlight)
        if allow_refit:
            dlg.refit_applied.connect(self._on_inspector_refit)
        dlg.params_changed.connect(self._on_params_changed)
        self._inspectors.append(dlg)
        dlg.show()

    # ── refit callback from inspector ────────────────────────
    def _on_params_changed(self, params_dict):
        self._last_refit_params.update(params_dict)

    def _on_inspector_refit(self, indices_arr, new_z_arr):
        """Called when PointInspectorDialog refits points."""
        old_z = self._z[indices_arr].copy()
        self._refit_undo_stack.append((indices_arr.copy(), old_z))
        self._z[indices_arr] = new_z_arr
        self.btn_undo_refit.setEnabled(True)
        n_refitted = len(indices_arr)
        self._lbl_status.setText(
            f"Refit applied: {n_refitted:,} pts updated  "
            f"(undo stack: {len(self._refit_undo_stack)})")

        # Propagate to MainWindow
        if self._ds_indices is not None and self._orig_indices is not None:
            self.points_refitted.emit(
                self._ds_indices[indices_arr].copy(),
                self._orig_indices[indices_arr].copy(),
                new_z_arr.copy())

        self._refresh_plot()

    def _undo_refit(self):
        if not self._refit_undo_stack:
            QMessageBox.information(self, "Nothing", "Nothing to undo."); return
        indices_arr, old_z = self._refit_undo_stack.pop()
        self._z[indices_arr] = old_z
        self.btn_undo_refit.setEnabled(len(self._refit_undo_stack) > 0)
        self._lbl_status.setText(
            f"Undo done.  Remaining undo steps: {len(self._refit_undo_stack)}")

        # Propagate undo to MainWindow (restore old z)
        if self._ds_indices is not None and self._orig_indices is not None:
            self.points_refitted.emit(
                self._ds_indices[indices_arr].copy(),
                self._orig_indices[indices_arr].copy(),
                old_z.copy())

        self._refresh_plot()

    def _reset_all_refits(self):
        if not self._refit_undo_stack:
            QMessageBox.information(self, "Nothing", "No refits to reset."); return
        # Collect all refitted indices and restore original z
        all_indices = set()
        for indices_arr, _ in self._refit_undo_stack:
            all_indices.update(indices_arr.tolist())
        all_indices = np.array(sorted(all_indices))
        self._z[all_indices] = self._z_orig[all_indices]

        # Propagate reset to MainWindow
        if self._ds_indices is not None and self._orig_indices is not None:
            self.points_refitted.emit(
                self._ds_indices[all_indices].copy(),
                self._orig_indices[all_indices].copy(),
                self._z_orig[all_indices].copy())

        self._refit_undo_stack.clear()
        self.btn_undo_refit.setEnabled(False)
        self._lbl_status.setText("All refits reset to original z values.")
        self._refresh_plot()

    # ── highlight ────────────────────────────────────────────
    def _on_highlight(self, idx):
        if idx < 0 or idx >= len(self._z): return
        xl = self._x_long[idx]; ys = self._y_short[idx]; zv = self._z[idx]
        self._remove_highlights()
        self._highlight_xz, = self.ax1.plot(
            xl, zv, 'o', ms=14, mfc='none', mec='lime', mew=2.5, zorder=99)
        self._highlight_xz2, = self.ax1.plot(
            xl, zv, 'o', ms=7, mfc='lime', mec='black', mew=0.8, zorder=100)
        self._highlight_yz, = self.ax2.plot(
            ys, zv, 'o', ms=14, mfc='none', mec='lime', mew=2.5, zorder=99)
        self._highlight_yz2, = self.ax2.plot(
            ys, zv, 'o', ms=7, mfc='lime', mec='black', mew=0.8, zorder=100)
        self.canvas.draw_idle()

    def _on_clear_highlight(self):
        self._remove_highlights(); self.canvas.draw_idle()

    def _remove_highlights(self):
        for attr in ('_highlight_xz', '_highlight_xz2',
                     '_highlight_yz', '_highlight_yz2'):
            h = getattr(self, attr, None)
            if h is not None:
                try: h.remove()
                except: pass
            setattr(self, attr, None)


class PointInspectorDialog(QDialog):
    """Shows histograms + data table for lasso-selected points."""

    highlight_point = pyqtSignal(int)
    clear_highlight = pyqtSignal()
    refit_applied = pyqtSignal(object, object)  # (indices, new_z)
    params_changed = pyqtSignal(dict)

    def __init__(self, data, z_min, z_max, which="", parent=None,
                 dll=None, optics_defaults=None):
        super().__init__(parent)
        self.setWindowFlags(self.windowFlags() | Qt.Window)
        n = len(data['z'])
        self.setWindowTitle(f"Point Inspector ({which})  —  {n:,} points")
        sc = _screen_scale(); self.resize(int(1400 * sc), int(900 * sc))
        self._data = data
        self._indices = data.get('indices', np.arange(n))
        self._last_hover_row = -1
        self._dll = dll
        self._optics = optics_defaults or {}
        self._z_min = z_min; self._z_max = z_max
        self._n = n

        main_vl = QVBoxLayout(self)

        splitter = QSplitter(Qt.Vertical)
        main_vl.addWidget(splitter)

        # ── Top: histograms ──────────────────────────────────
        hist_widget = QWidget()
        hist_vl = QVBoxLayout(hist_widget)
        hist_vl.setContentsMargins(0, 0, 0, 0)
        self.hist_fig = Figure(figsize=(13 * _screen_scale(), 3.5 * _screen_scale()), dpi=100)
        self.hist_canvas = FigureCanvas(self.hist_fig)
        hist_vl.addWidget(NavToolbar(self.hist_canvas, self))
        hist_vl.addWidget(self.hist_canvas)
        splitter.addWidget(hist_widget)

        sigma_x = data.get('sigma_x')
        sigma_y = data.get('sigma_y')
        if sigma_x is not None and sigma_y is not None:
            delta = sigma_x - sigma_y
            datasets_h = [
                (sigma_x,   'σ_x (nm)',             '#E65100', 100),
                (sigma_y,   'σ_y (nm)',             '#2E7D32', 100),
                (delta,     'Δσ = σ_x − σ_y (nm)', '#6A1B9A', 100),
            ]
            for i, (arr, label, color, nbins) in enumerate(datasets_h):
                ax = self.hist_fig.add_subplot(1, 3, i + 1)
                finite = arr[np.isfinite(arr)]
                if len(finite) == 0:
                    ax.set_title(f"{label}  (no data)"); continue
                lo, hi = np.percentile(finite, [0.5, 99.5])
                ax.hist(finite, bins=nbins, range=(lo, hi), color=color,
                        alpha=0.75, edgecolor='none')
                ax.set_xlabel(label); ax.set_ylabel('Count')
                ax.set_title(f"{label}  (n={len(finite):,})")
                med = np.median(finite)
                ax.axvline(med, color='red', lw=1, ls='--',
                           label=f'med={med:.1f}')
                ax.legend(fontsize=7); ax.grid(alpha=.25)
        else:
            ax = self.hist_fig.add_subplot(111)
            ax.text(0.5, 0.5, "No sigma data available",
                    ha='center', va='center', transform=ax.transAxes)
        self.hist_fig.tight_layout(); self.hist_canvas.draw()

        # ── Middle: data table ───────────────────────────────
        table_widget = QWidget()
        table_vl = QVBoxLayout(table_widget)
        table_vl.setContentsMargins(0, 0, 0, 0)
        lbl_t = QLabel(
            f"📋 {n:,} points — hover rows to highlight on cross-section")
        lbl_t.setStyleSheet(
            "font-size:11px; font-weight:bold; color:#1565C0; padding:3px;")
        table_vl.addWidget(lbl_t)

        col_names = []
        col_data = []
        for key, label in [
            ('frame', 'Frame'), ('x_nm', 'x (nm)'), ('y_nm', 'y (nm)'),
            ('z', 'z (nm)'), ('x_long', 'Long axis'), ('y_short', 'Short axis'),
            ('sigma_x', 'σ_x (nm)'), ('sigma_y', 'σ_y (nm)'),
            ('N_total', 'N_total'),
        ]:
            if key in data and data[key] is not None:
                col_names.append(label)
                col_data.append(data[key])

        if 'sigma_x' in data and 'sigma_y' in data:
            col_names.append('Δσ (nm)')
            col_data.append(data['sigma_x'] - data['sigma_y'])

        N_data = data.get('N_data')
        num_fovs = data.get('num_fovs', 0)
        if N_data is not None and len(N_data) > 0:
            for fi in range(N_data.shape[1]):
                col_names.append(f'N{fi+1}_corr')
                col_data.append(N_data[:, fi])

        self.table = QTableWidget(n, len(col_names))
        self.table.setHorizontalHeaderLabels(col_names)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMouseTracking(True)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet("""
            QTableWidget {
                font-size: 11px;
                gridline-color: #ddd;
            }
            QTableWidget::item:hover {
                background-color: #BBDEFB;
            }
            QTableWidget::item:selected {
                background-color: #64B5F6;
                color: black;
            }
            QHeaderView::section {
                font-size: 10px;
                font-weight: bold;
                padding: 3px;
                background: #E3F2FD;
                border: 1px solid #BBDEFB;
            }
        """)

        for row_i in range(n):
            for col_i, arr in enumerate(col_data):
                val = arr[row_i]
                if col_names[col_i] == 'Frame':
                    item = QTableWidgetItem(f"{int(val)}")
                elif col_names[col_i].startswith('N'):
                    item = QTableWidgetItem(f"{val:.1f}")
                else:
                    item = QTableWidgetItem(f"{val:.2f}")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row_i, col_i, item)

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.cellEntered.connect(self._on_cell_entered)
        self.table.viewport().installEventFilter(self)

        table_vl.addWidget(self.table)
        splitter.addWidget(table_widget)

        # ── Bottom: Refit panel ──────────────────────────────
        refit_widget = QWidget()
        refit_vl = QVBoxLayout(refit_widget)
        refit_vl.setContentsMargins(4, 4, 4, 4)

        lbl_rf = QLabel("🔬 Refit selected points (CUDA)")
        lbl_rf.setStyleSheet(
            "font-size:11px; font-weight:bold; color:#E65100; padding:2px;")
        refit_vl.addWidget(lbl_rf)

        grid = QGridLayout(); grid.setSpacing(4)
        grid.addWidget(QLabel("Angles (°):"), 0, 0)
        self._angle_edits = []
        default_angles = self._optics.get('angles', [5, 23, 32, 38])
        for j in range(4):
            e = QLineEdit(str(default_angles[j] if j < len(default_angles)
                              else 0))
            e.setFixedWidth(50); e.setStyleSheet("font-size:10px;")
            grid.addWidget(QLabel(f"θ{j+1}:"), 0, 1 + j*2)
            grid.addWidget(e, 0, 2 + j*2)
            self._angle_edits.append(e)

        params_row1 = [
            ('λ (nm):', 'wavelength', '639'),
            ('n_med:', 'n_med', '1.331'),
            ('n_SiO₂:', 'n_ox', '1.456'),
            ('n_Si:', 'n_si', '3.856'),
            ('d_SiO₂:', 'd_ox', '481'),
        ]
        self._optics_edits = {}
        for j, (lbl, key, default) in enumerate(params_row1):
            val = str(self._optics.get(key, default))
            grid.addWidget(QLabel(lbl), 1, j*2)
            e = QLineEdit(val); e.setFixedWidth(55)
            e.setStyleSheet("font-size:10px;")
            grid.addWidget(e, 1, j*2 + 1)
            self._optics_edits[key] = e

        grid.addWidget(QLabel("z_min:"), 2, 0)
        self._edit_zmin = QLineEdit(str(self._optics.get('z_fit_min', 0)))
        self._edit_zmin.setFixedWidth(55); self._edit_zmin.setStyleSheet("font-size:10px;")
        grid.addWidget(self._edit_zmin, 2, 1)

        grid.addWidget(QLabel("z_max:"), 2, 2)
        self._edit_zmax = QLineEdit(str(self._optics.get('z_fit_max', 1200)))
        self._edit_zmax.setFixedWidth(55); self._edit_zmax.setStyleSheet("font-size:10px;")
        grid.addWidget(self._edit_zmax, 2, 3)

        grid.addWidget(QLabel("n_starts:"), 2, 4)
        self._edit_nstarts = QLineEdit(str(self._optics.get('n_starts', 50)))
        self._edit_nstarts.setFixedWidth(45); self._edit_nstarts.setStyleSheet("font-size:10px;")
        grid.addWidget(self._edit_nstarts, 2, 5)

        grid.addWidget(QLabel("iters:"), 2, 6)
        self._edit_iters = QLineEdit(str(self._optics.get('iterations', 200)))
        self._edit_iters.setFixedWidth(45); self._edit_iters.setStyleSheet("font-size:10px;")
        grid.addWidget(self._edit_iters, 2, 7)

        refit_vl.addLayout(grid)

        hl_refit = QHBoxLayout()
        self.btn_refit = QPushButton("▶ Refit these points (CUDA)")
        self.btn_refit.setStyleSheet(
            "background:#E65100;color:white;font-weight:bold;"
            "padding:6px;border-radius:4px;")
        has_N = (N_data is not None and len(N_data) > 0)
        self.btn_refit.setEnabled(has_N and self._dll is not None)
        if not has_N:
            self.btn_refit.setToolTip("No N_data available for refit")
        elif self._dll is None:
            self.btn_refit.setToolTip("Load silm_lse_zrange.dll first in main window")
        self.btn_refit.clicked.connect(self._run_refit)
        hl_refit.addWidget(self.btn_refit)

        self._lbl_refit = QLabel("")
        self._lbl_refit.setStyleSheet("font-size:10px; color:#555;")
        self._lbl_refit.setWordWrap(True)
        hl_refit.addWidget(self._lbl_refit, 1)
        refit_vl.addLayout(hl_refit)

        splitter.addWidget(refit_widget)
        splitter.setSizes([250, 400, 150])

        hl_bot = QHBoxLayout()
        btn_copy = QPushButton("📋 Copy table to clipboard")
        btn_copy.setStyleSheet("font-size:10px;")
        btn_copy.clicked.connect(self._copy_to_clipboard)
        hl_bot.addWidget(btn_copy)
        hl_bot.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        hl_bot.addWidget(btn_close)
        main_vl.addLayout(hl_bot)

    def _on_cell_entered(self, row, col):
        if row == self._last_hover_row: return
        self._last_hover_row = row
        if row < len(self._indices):
            self.highlight_point.emit(int(self._indices[row]))

    def eventFilter(self, obj, event):
        from PyQt5.QtCore import QEvent
        if obj == self.table.viewport() and event.type() == QEvent.Leave:
            self._last_hover_row = -1
            self.clear_highlight.emit()
        return super().eventFilter(obj, event)

    def _collect_current_params(self):
        try:
            return {
                'angles': [float(e.text()) for e in self._angle_edits],
                'wavelength': float(self._optics_edits['wavelength'].text()),
                'n_med': float(self._optics_edits['n_med'].text()),
                'n_ox': float(self._optics_edits['n_ox'].text()),
                'n_si': float(self._optics_edits['n_si'].text()),
                'd_ox': float(self._optics_edits['d_ox'].text()),
                'z_fit_min': float(self._edit_zmin.text()),
                'z_fit_max': float(self._edit_zmax.text()),
                'n_starts': int(float(self._edit_nstarts.text())),
                'iterations': int(float(self._edit_iters.text())),
            }
        except ValueError:
            return {}

    def _run_refit(self):
        N_data = self._data.get('N_data')
        if N_data is None or self._dll is None:
            QMessageBox.warning(self, "Cannot refit",
                                "N_data or DLL not available."); return
        try:
            angles = [float(e.text()) for e in self._angle_edits]
            wl = float(self._optics_edits['wavelength'].text())
            n_med = float(self._optics_edits['n_med'].text())
            n_ox = float(self._optics_edits['n_ox'].text())
            n_si = float(self._optics_edits['n_si'].text())
            d_ox = float(self._optics_edits['d_ox'].text())
            z_lo = float(self._edit_zmin.text())
            z_hi = float(self._edit_zmax.text())
            n_starts = max(1, int(float(self._edit_nstarts.text())))
            iterations = max(1, int(float(self._edit_iters.text())))
        except ValueError as e:
            QMessageBox.warning(self, "Bad params", str(e)); return

        self.params_changed.emit(self._collect_current_params())

        n = len(N_data)
        try:
            absrTE, anglerTE, zfact = compute_silm_params(
                angles, wavelength=wl, n_med=n_med,
                n_ox=n_ox, n_si=n_si, d_ox=d_ox)
        except Exception as e:
            QMessageBox.warning(self, "Optics error", str(e)); return

        zmin_arr = np.full(n, max(z_lo, 0.0), dtype=np.float32)
        zmax_arr = np.full(n, z_hi, dtype=np.float32)

        self._lbl_refit.setText(
            f"⏳ Refitting {n:,} pts on GPU  "
            f"(n_starts={n_starts}, iters={iterations}) …")
        self.btn_refit.setEnabled(False)

        self._refit_worker = RefitWorker(
            self._dll, 0, N_data, absrTE, anglerTE, zfact,
            zmin_arr, zmax_arr, n_starts, iterations)
        self._refit_worker.finished.connect(self._on_refit_done)
        self._refit_worker.error.connect(self._on_refit_error)
        self._refit_worker.start()

    def _on_refit_done(self, _ds_idx, fitresult, fiterror):
        self.btn_refit.setEnabled(True)
        new_z = fitresult[:, 0].astype(np.float64)
        crlb = float(np.mean(np.sqrt(np.abs(fiterror[:, 1]))))
        self._lbl_refit.setText(
            f"✔ Done: z̄={new_z.mean():.1f} ± {new_z.std():.1f} nm,  "
            f"CRLB={crlb:.1f} nm  |  ↩ Undo on cross-section to revert.")

        self.refit_applied.emit(self._indices.copy(), new_z)

        self._data['z'] = new_z
        z_col_idx = None
        for c in range(self.table.columnCount()):
            if self.table.horizontalHeaderItem(c).text() == 'z (nm)':
                z_col_idx = c; break
        if z_col_idx is not None:
            for r in range(min(self._n, len(new_z))):
                item = QTableWidgetItem(f"{new_z[r]:.2f}")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setBackground(QColor(255, 243, 224))
                self.table.setItem(r, z_col_idx, item)

    def _on_refit_error(self, msg):
        self.btn_refit.setEnabled(True)
        self._lbl_refit.setText(f"❌ Refit error: {msg}")

    def _copy_to_clipboard(self):
        lines = []
        headers = []
        for c in range(self.table.columnCount()):
            headers.append(self.table.horizontalHeaderItem(c).text())
        lines.append('\t'.join(headers))
        for r in range(self.table.rowCount()):
            row_data = []
            for c in range(self.table.columnCount()):
                item = self.table.item(r, c)
                row_data.append(item.text() if item else '')
            lines.append('\t'.join(row_data))
        QApplication.clipboard().setText('\n'.join(lines))
        QMessageBox.information(
            self, "Copied",
            f"Copied {self.table.rowCount()} rows to clipboard.")

    def closeEvent(self, event):
        self.params_changed.emit(self._collect_current_params())
        self.clear_highlight.emit()
        super().closeEvent(event)


class DistributionDialog(QDialog):
    def __init__(self, ds_label, N_total, sigma_x, sigma_y, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Distributions — {ds_label}")
        sc = _screen_scale(); self.resize(int(1200 * sc), int(700 * sc))
        vl = QVBoxLayout(self)
        fig = Figure(figsize=(12 * _screen_scale(), 6.5 * _screen_scale()), dpi=100)
        canvas = FigureCanvas(fig)
        vl.addWidget(NavToolbar(canvas, self)); vl.addWidget(canvas)
        delta_sig = sigma_x - sigma_y
        datasets = [
            (N_total,   'N_total (photons)',    '#1565C0', 200),
            (sigma_x,   'σ_x (nm)',             '#E65100', 200),
            (sigma_y,   'σ_y (nm)',             '#2E7D32', 200),
            (delta_sig, 'Δσ = σ_x − σ_y (nm)', '#6A1B9A', 200),
        ]
        for i, (data, label, color, nbins) in enumerate(datasets):
            ax = fig.add_subplot(2, 2, i + 1)
            finite = data[np.isfinite(data)]
            if len(finite) == 0:
                ax.set_title(f"{label}  (no data)"); continue
            lo, hi = np.percentile(finite, [0.5, 99.5])
            ax.hist(finite, bins=nbins, range=(lo, hi), color=color,
                    alpha=0.75, edgecolor='none')
            ax.set_xlabel(label); ax.set_ylabel('Count')
            ax.set_title(f"{label}  (n={len(finite):,})")
            med = np.median(finite); mn = np.mean(finite)
            ax.axvline(med, color='red', lw=1, ls='--', label=f'median={med:.1f}')
            ax.axvline(mn,  color='k',   lw=1, ls=':',  label=f'mean={mn:.1f}')
            ax.legend(fontsize=7, loc='upper right'); ax.grid(alpha=.25)
        fig.tight_layout(); canvas.draw()
        btn = QPushButton("Close"); btn.clicked.connect(self.accept)
        vl.addWidget(btn)


# ═══════════════════════════════════════════════════════════════
#  Manual Alignment Dialog
# ═══════════════════════════════════════════════════════════════
class ManualAlignDialog(QDialog):
    applied = pyqtSignal(list)

    DS_COLORS = ['#e53935', '#1e88e5', '#43a047']
    MAX_PREVIEW = 8000

    def __init__(self, ds_data, z_min, z_max, parent=None):
        super().__init__(parent)
        self.setWindowTitle(
            "Manual Alignment — middle-drag: move  |  right-drag: cross-section")
        sc = _screen_scale(); self.resize(int(1200 * sc), int(950 * sc))
        self.ds_data = ds_data
        self.n_ds = len(ds_data)
        self.offsets = [[0.0, 0.0] for _ in range(self.n_ds)]
        self.z_min = z_min; self.z_max = z_max

        # Subsampled preview for the main alignment scatter
        self._preview = []
        for x, y, z, lbl in ds_data:
            if len(x) > self.MAX_PREVIEW:
                idx = np.random.choice(len(x), self.MAX_PREVIEW, replace=False)
                self._preview.append((x[idx], y[idx], z[idx]))
            else:
                self._preview.append((x.copy(), y.copy(), z.copy()))

        self._dragging = False
        self._drag_start = None
        self._active_ds = 0

        # ── Cross-section state ──────────────────────────────
        self._cs_p1 = None          # box endpoint 1 (absolute coords)
        self._cs_p2 = None          # box endpoint 2
        self._cs_half_w = 500.0
        self._cs_defining = False   # True while right-dragging to define box
        self._cs_drag_start = None  # temporary start point during definition
        self._cs_preview_artists = []  # temp artists while defining

        # Debounce timer: cross-section updates at most every 120 ms
        self._cs_timer = QTimer()
        self._cs_timer.setSingleShot(True)
        self._cs_timer.setInterval(120)
        self._cs_timer.timeout.connect(self._update_cross_section)

        # ── Layout ───────────────────────────────────────────
        vl = QVBoxLayout(self)

        # ── Top: DS selection + offset fields ────────────────
        hl_top = QHBoxLayout()
        hl_top.addWidget(QLabel("Move DS:"))
        self.bg = QButtonGroup(self)
        self._offset_edits = []
        for i in range(self.n_ds):
            rb = QRadioButton(f"DS{ds_data[i][3]}")
            rb.setStyleSheet(
                f"color: {self.DS_COLORS[i % 3]}; font-weight:bold;")
            if i == 0: rb.setChecked(True)
            self.bg.addButton(rb, i)
            hl_top.addWidget(rb)
            hl_top.addWidget(QLabel(f"  Δx:"))
            ex = QLineEdit("0.0"); ex.setFixedWidth(65)
            hl_top.addWidget(ex)
            hl_top.addWidget(QLabel("Δy:"))
            ey = QLineEdit("0.0"); ey.setFixedWidth(65)
            hl_top.addWidget(ey)
            self._offset_edits.append((ex, ey))
        self.bg.idClicked.connect(
            lambda id_: setattr(self, '_active_ds', id_))
        hl_top.addStretch()
        btn_apply_fields = QPushButton("Set from fields")
        btn_apply_fields.clicked.connect(self._apply_from_fields)
        hl_top.addWidget(btn_apply_fields)
        vl.addLayout(hl_top)

        # ── Splitter: main plot (top) + cross-section (bottom) ──
        splitter = QSplitter(Qt.Vertical)

        # ── Main alignment plot ──────────────────────────────
        main_w = QWidget()
        main_vl = QVBoxLayout(main_w)
        main_vl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(10 * _screen_scale(), 5 * _screen_scale()), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavToolbar(self.canvas, self)
        main_vl.addWidget(self.tb)
        main_vl.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111)
        splitter.addWidget(main_w)

        # ── Cross-section panel ──────────────────────────────
        cs_w = QWidget()
        cs_vl = QVBoxLayout(cs_w)
        cs_vl.setContentsMargins(2, 2, 2, 2)
        cs_vl.setSpacing(2)

        # Controls row
        cs_hl = QHBoxLayout(); cs_hl.setSpacing(4)
        lbl_hint = QLabel(
            "📏 Right-drag on plot to define cross-section box  |")
        lbl_hint.setStyleSheet(
            "font-size:10px; color:#1565C0; font-weight:bold;")
        cs_hl.addWidget(lbl_hint)
        cs_hl.addWidget(QLabel("Half-width:"))
        self._cs_hw_edit = QLineEdit("500")
        self._cs_hw_edit.setFixedWidth(60)
        self._cs_hw_edit.setStyleSheet("font-size:10px;")
        self._cs_hw_edit.editingFinished.connect(self._on_cs_hw_changed)
        cs_hl.addWidget(self._cs_hw_edit)
        cs_hl.addWidget(QLabel("nm"))
        btn_clear_cs = QPushButton("✕ Clear")
        btn_clear_cs.setStyleSheet("font-size:10px;")
        btn_clear_cs.clicked.connect(self._clear_cross_section)
        cs_hl.addWidget(btn_clear_cs)
        self._cs_lbl = QLabel("")
        self._cs_lbl.setStyleSheet("font-size:10px; color:#555;")
        cs_hl.addWidget(self._cs_lbl, 1)
        cs_vl.addLayout(cs_hl)

        # Cross-section figure (XZ + YZ, colored by dataset)
        self.cs_fig = Figure(figsize=(10 * _screen_scale(), 3 * _screen_scale()), dpi=100)
        self.cs_canvas = FigureCanvas(self.cs_fig)
        self.cs_canvas.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        cs_vl.addWidget(self.cs_canvas)
        self.cs_ax1 = self.cs_fig.add_subplot(121)
        self.cs_ax2 = self.cs_fig.add_subplot(122)
        self._cs_draw_empty()

        splitter.addWidget(cs_w)
        splitter.setSizes([550, 300])
        vl.addWidget(splitter, 1)

        # ── Connect mouse events ─────────────────────────────
        self.canvas.mpl_connect('button_press_event', self._on_press)
        self.canvas.mpl_connect('motion_notify_event', self._on_move)
        self.canvas.mpl_connect('button_release_event', self._on_release)

        # ── Bottom buttons ───────────────────────────────────
        hl_bot = QHBoxLayout()
        btn_reset = QPushButton("Reset offsets")
        btn_reset.clicked.connect(self._reset_offsets)
        hl_bot.addWidget(btn_reset)
        hl_bot.addStretch()
        btn_apply = QPushButton("✔ Apply alignment")
        btn_apply.setStyleSheet(
            "background:#2E7D32;color:white;padding:6px;"
            "border-radius:4px;font-weight:bold;")
        btn_apply.clicked.connect(self._do_apply)
        hl_bot.addWidget(btn_apply)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        hl_bot.addWidget(btn_cancel)
        vl.addLayout(hl_bot)

        self._redraw()

    # ── Main plot drawing ────────────────────────────────────
    def _redraw(self):
        self.ax.cla()
        for i, (px, py, pz) in enumerate(self._preview):
            dx, dy = self.offsets[i]
            c = self.DS_COLORS[i % 3]
            lbl = self.ds_data[i][3]
            s = max(0.5, min(3, 15000 / max(len(px), 1)))
            self.ax.scatter(px + dx, py + dy, s=s, alpha=0.5, color=c,
                            linewidths=0, rasterized=True, label=f"{lbl}")
        self.ax.set_aspect('equal')
        self.ax.legend(fontsize=8, markerscale=5)
        self.ax.set_xlabel("x (nm)"); self.ax.set_ylabel("y (nm)")
        off_str = "  ".join(
            [f"DS{self.ds_data[i][3]}:({self.offsets[i][0]:.1f},"
             f"{self.offsets[i][1]:.1f})"
             for i in range(self.n_ds)])
        self.ax.set_title(f"Manual Alignment  {off_str}", fontsize=9)
        self.ax.grid(alpha=.2)
        # Draw cross-section box if defined
        self._draw_cs_box_on_plot()
        self.fig.tight_layout(); self.canvas.draw()
        # Schedule a debounced cross-section update
        self._schedule_cs_update()

    # ── Mouse events ─────────────────────────────────────────
    def _on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        # Middle-click: alignment drag
        if event.button == 2:
            if self.tb.mode != '': return
            self._dragging = True
            self._drag_start = (event.xdata, event.ydata)
            self.canvas.setCursor(Qt.ClosedHandCursor)
        # Right-click: define cross-section box
        elif event.button == 3:
            if self.tb.mode != '': return
            self._cs_defining = True
            self._cs_drag_start = np.array([event.xdata, event.ydata])

    def _on_move(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        # Alignment drag (middle-click)
        if self._dragging:
            dx = event.xdata - self._drag_start[0]
            dy = event.ydata - self._drag_start[1]
            i = self._active_ds
            self.offsets[i][0] += dx
            self.offsets[i][1] += dy
            self._drag_start = (event.xdata, event.ydata)
            self._sync_fields()
            self._redraw()
        # Cross-section definition preview (right-click)
        elif self._cs_defining and self._cs_drag_start is not None:
            p2 = np.array([event.xdata, event.ydata])
            self._draw_cs_preview(self._cs_drag_start, p2)

    def _on_release(self, event):
        # Alignment drag release
        if event.button == 2 and self._dragging:
            self._dragging = False
            self.canvas.setCursor(Qt.ArrowCursor)
        # Cross-section definition release
        elif event.button == 3 and self._cs_defining:
            self._cs_defining = False
            if (event.xdata is None or event.inaxes != self.ax
                    or self._cs_drag_start is None):
                self._remove_cs_preview()
                return
            p1 = self._cs_drag_start
            p2 = np.array([event.xdata, event.ydata])
            self._cs_drag_start = None
            self._remove_cs_preview()
            # Require minimum drag distance
            if np.linalg.norm(p2 - p1) < 50:
                return
            self._cs_p1 = p1; self._cs_p2 = p2
            self._redraw()
            self._update_cross_section()

    # ── Field helpers ────────────────────────────────────────
    def _sync_fields(self):
        for i in range(self.n_ds):
            self._offset_edits[i][0].setText(f"{self.offsets[i][0]:.1f}")
            self._offset_edits[i][1].setText(f"{self.offsets[i][1]:.1f}")

    def _apply_from_fields(self):
        for i in range(self.n_ds):
            try: self.offsets[i][0] = float(self._offset_edits[i][0].text())
            except: pass
            try: self.offsets[i][1] = float(self._offset_edits[i][1].text())
            except: pass
        self._redraw()

    def _reset_offsets(self):
        for i in range(self.n_ds):
            self.offsets[i] = [0.0, 0.0]
        self._sync_fields()
        self._redraw()

    def _do_apply(self):
        self.applied.emit([list(o) for o in self.offsets])
        self.accept()

    # ═══════════════════════════════════════════════════════════
    #  Cross-section helpers
    # ═══════════════════════════════════════════════════════════
    def _draw_cs_box_on_plot(self):
        """Draw the persistent cross-section box on the main plot."""
        if self._cs_p1 is None or self._cs_p2 is None:
            return
        box = OrientedBox(self._cs_p1, self._cs_p2, self._cs_half_w)
        if not box.valid:
            return
        corners = box.corners()
        patch = MplPolygon(
            corners, closed=True, fill=True, facecolor='yellow',
            edgecolor='yellow', alpha=0.10, linewidth=2,
            linestyle='--', transform=self.ax.transData)
        self.ax.add_patch(patch)
        # Center line
        self.ax.plot(
            [self._cs_p1[0], self._cs_p2[0]],
            [self._cs_p1[1], self._cs_p2[1]],
            color='yellow', lw=1.5, alpha=0.8, ls='-')
        # Mark start with a small dot
        self.ax.plot(self._cs_p1[0], self._cs_p1[1], 'o',
                     color='yellow', ms=5, mec='black', mew=0.5, zorder=50)

    def _draw_cs_preview(self, p1, p2):
        """Draw a temporary box preview during right-click drag."""
        self._remove_cs_preview()
        box = OrientedBox(p1, p2, self._cs_half_w)
        if not box.valid:
            return
        corners = box.corners()
        patch = MplPolygon(
            corners, closed=True, fill=True, facecolor='yellow',
            edgecolor='yellow', alpha=0.12, linewidth=1.5,
            linestyle='--', transform=self.ax.transData)
        self.ax.add_patch(patch)
        self._cs_preview_artists.append(patch)
        line, = self.ax.plot(
            [p1[0], p2[0]], [p1[1], p2[1]],
            color='yellow', lw=1.5, alpha=0.7, ls='--')
        self._cs_preview_artists.append(line)
        self.canvas.draw_idle()

    def _remove_cs_preview(self):
        for art in self._cs_preview_artists:
            try: art.remove()
            except: pass
        self._cs_preview_artists.clear()

    def _on_cs_hw_changed(self):
        try:
            self._cs_half_w = max(1.0, float(self._cs_hw_edit.text()))
        except ValueError:
            return
        if self._cs_p1 is not None:
            self._redraw()
            self._update_cross_section()

    def _clear_cross_section(self):
        self._cs_p1 = None; self._cs_p2 = None
        self._cs_lbl.setText("")
        self._cs_draw_empty()
        self._redraw()

    def _schedule_cs_update(self):
        """Request a debounced cross-section update."""
        if self._cs_p1 is not None and self._cs_p2 is not None:
            if not self._cs_timer.isActive():
                self._cs_timer.start()

    def _cs_draw_empty(self):
        """Draw placeholder text in the cross-section panel."""
        for ax, title in [(self.cs_ax1, "XZ cross-section"),
                          (self.cs_ax2, "YZ cross-section")]:
            ax.cla()
            ax.text(0.5, 0.5,
                    "Right-drag on alignment plot\n"
                    "to define cross-section",
                    ha='center', va='center',
                    transform=ax.transAxes, fontsize=10, color='#888')
            ax.set_title(title, fontsize=9)
        self.cs_fig.tight_layout()
        self.cs_canvas.draw()

    def _update_cross_section(self):
        """Recompute cross-section with current offsets and redraw."""
        if self._cs_p1 is None or self._cs_p2 is None:
            return
        box = OrientedBox(self._cs_p1, self._cs_p2, self._cs_half_w)
        if not box.valid:
            return

        all_long, all_short, all_z, all_ds = [], [], [], []
        total = 0

        for i, (x_full, y_full, z_full, _lbl) in enumerate(self.ds_data):
            dx, dy = self.offsets[i]
            mask, proj_long, proj_short = box.select(
                x_full + dx, y_full + dy)
            n_sel = int(mask.sum())
            if n_sel == 0:
                continue
            all_long.append(proj_long[mask])
            all_short.append(proj_short[mask])
            all_z.append(z_full[mask])
            all_ds.append(np.full(n_sel, i, dtype=np.int32))
            total += n_sel

        if total == 0:
            for ax, tag in [(self.cs_ax1, 'XZ'), (self.cs_ax2, 'YZ')]:
                ax.cla()
                ax.set_title(f"{tag}  (0 pts in box)", fontsize=9)
                ax.grid(alpha=.25)
            self.cs_fig.tight_layout()
            self.cs_canvas.draw_idle()
            self._cs_lbl.setText("0 pts in box")
            return

        long_a = np.concatenate(all_long)
        short_a = np.concatenate(all_short)
        z_a = np.concatenate(all_z)
        ds_a = np.concatenate(all_ds)

        s = max(0.3, min(5, 12000 / max(total, 1)))

        # ── XZ colored by dataset ────────────────────────────
        self.cs_ax1.cla()
        for i in range(self.n_ds):
            sel = (ds_a == i)
            if not np.any(sel): continue
            c = self.DS_COLORS[i % 3]
            lbl = self.ds_data[i][3]
            self.cs_ax1.scatter(
                long_a[sel], z_a[sel], s=s, alpha=0.5, color=c,
                linewidths=0, rasterized=True,
                label=f"{lbl} ({int(sel.sum()):,})")
        self.cs_ax1.set_xlabel('Long axis (nm)', fontsize=8)
        self.cs_ax1.set_ylabel('z (nm)', fontsize=8)
        self.cs_ax1.set_ylim(self.z_min, self.z_max)
        self.cs_ax1.legend(fontsize=7, markerscale=3, loc='upper right')
        self.cs_ax1.set_title(f"XZ  ({total:,} pts)", fontsize=9)
        self.cs_ax1.grid(alpha=.25)

        # ── YZ colored by dataset ────────────────────────────
        self.cs_ax2.cla()
        for i in range(self.n_ds):
            sel = (ds_a == i)
            if not np.any(sel): continue
            c = self.DS_COLORS[i % 3]
            lbl = self.ds_data[i][3]
            self.cs_ax2.scatter(
                short_a[sel], z_a[sel], s=s, alpha=0.5, color=c,
                linewidths=0, rasterized=True,
                label=f"{lbl}")
        self.cs_ax2.set_xlabel('Short axis (nm)', fontsize=8)
        self.cs_ax2.set_ylabel('z (nm)', fontsize=8)
        self.cs_ax2.set_ylim(self.z_min, self.z_max)
        self.cs_ax2.set_title("YZ", fontsize=9)
        self.cs_ax2.grid(alpha=.25)

        self.cs_fig.tight_layout()
        self.cs_canvas.draw_idle()

        self._cs_lbl.setText(f"{total:,} pts  |  "
                             f"box length {box.L:.0f} nm, "
                             f"width {2*self._cs_half_w:.0f} nm")


# ═══════════════════════════════════════════════════════════════
#  Oriented box geometry
# ═══════════════════════════════════════════════════════════════
class OrientedBox:
    def __init__(self, p1, p2, half_w):
        self.p1 = np.asarray(p1, float); self.p2 = np.asarray(p2, float)
        self.half_w = float(half_w)
        diff = self.p2 - self.p1; L = np.linalg.norm(diff)
        if L < 1e-9: self.valid = False; return
        self.valid = True; self.L = L
        self.v_long = diff / L
        self.v_short = np.array([-self.v_long[1], self.v_long[0]])

    def corners(self):
        if not self.valid: return None
        c1 = self.p1 + self.half_w * self.v_short
        c2 = self.p1 - self.half_w * self.v_short
        c3 = self.p2 - self.half_w * self.v_short
        c4 = self.p2 + self.half_w * self.v_short
        return np.array([c1, c4, c3, c2])

    def select(self, x, y):
        dx = x - self.p1[0]; dy = y - self.p1[1]
        pl = dx * self.v_long[0] + dy * self.v_long[1]
        ps = dx * self.v_short[0] + dy * self.v_short[1]
        mask = (pl >= 0) & (pl <= self.L) & (ps >= -self.half_w) & (ps <= self.half_w)
        return mask, pl, ps


# ═══════════════════════════════════════════════════════════════
#  Plot panel  (FIX: use fig.clf() to prevent progressive shrinking)
# ═══════════════════════════════════════════════════════════════
class PlotPanel(QWidget):
    status_msg = pyqtSignal(str)
    rcc_roi_selected = pyqtSignal(float, float, float, float)

    def __init__(self, title="XY", parent=None):
        super().__init__(parent)
        self.plot_title = title
        self._x = self._y = self._z = None
        self._z_range = (0.0, 1200.0)
        self._half_w = 500.0
        self._selector_on = False
        self._rcc_roi_mode = False
        self._drag_p1 = None; self._drag_patch = None
        self._rcc_drag_p1 = None; self._rcc_patch = None
        self._cid_press = self._cid_move = self._cid_rel = None
        self._extra = {}
        self._main_ref = None

        vl = QVBoxLayout(self); vl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavToolbar(self.canvas, self)
        vl.addWidget(self.tb); vl.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111)
        self._cbar = None
        self._draw_empty()

    # ── FIX: clear entire figure and recreate axes ───────────
    def _draw_empty(self):
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        self._cbar = None
        self.ax.set_title(self.plot_title + "  (no data)")
        self.ax.set_xlabel("x (nm)"); self.ax.set_ylabel("y (nm)")
        self.fig.tight_layout(); self.canvas.draw()

    def update_plot(self, x, y, z, z_min, z_max, pt_size, title_extra="",
                   extra_data=None):
        self._x = x; self._y = y; self._z = z
        self._z_range = (z_min, z_max)
        self._extra = extra_data if extra_data is not None else {}
        if len(z) == 0:
            self._draw_empty(); return
        # FIX: Clear entire figure and recreate axes each time.
        # This prevents the progressive shrinking caused by
        # colorbar.remove() not fully restoring axes geometry.
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        self._cbar = None
        sc = self.ax.scatter(
            x, y, c=np.clip(z, z_min, z_max),
            cmap='hsv', vmin=z_min, vmax=z_max,
            s=pt_size, alpha=0.7, linewidths=0, rasterized=True)
        self.ax.set_aspect('equal')
        self.ax.set_xlabel("x (nm)"); self.ax.set_ylabel("y (nm)")
        self.ax.set_title(f"{self.plot_title}  {title_extra}  ({len(z):,} pts)")
        self.ax.grid(alpha=.25)
        self._cbar = self.fig.colorbar(sc, ax=self.ax, label='z (nm)',
                                       fraction=.046, pad=.04)
        self.fig.tight_layout(); self.canvas.draw()
        if self._selector_on or self._rcc_roi_mode:
            self._connect_events()

    def set_half_width(self, hw): self._half_w = float(hw)

    def enable_selector(self, enable):
        self._selector_on = enable
        if enable:
            self._connect_events(); self.canvas.setCursor(Qt.CrossCursor)
        else:
            self._remove_patch()
            if not self._rcc_roi_mode:
                self._disconnect_events(); self.canvas.setCursor(Qt.ArrowCursor)
            self.canvas.draw_idle()

    def enable_rcc_roi(self, enable):
        self._rcc_roi_mode = enable
        if enable:
            self._connect_events(); self.canvas.setCursor(Qt.CrossCursor)
        else:
            self._rcc_drag_p1 = None; self._remove_rcc_patch()
            if not self._selector_on:
                self._disconnect_events(); self.canvas.setCursor(Qt.ArrowCursor)

    def _connect_events(self):
        self._disconnect_events()
        self._cid_press = self.canvas.mpl_connect('button_press_event', self._on_press)
        self._cid_move = self.canvas.mpl_connect('motion_notify_event', self._on_move)
        self._cid_rel = self.canvas.mpl_connect('button_release_event', self._on_release)

    def _disconnect_events(self):
        for a in ('_cid_press', '_cid_move', '_cid_rel'):
            cid = getattr(self, a, None)
            if cid is not None:
                try: self.canvas.mpl_disconnect(cid)
                except: pass
            setattr(self, a, None)

    def _on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None: return
        if event.button == 1 and self._rcc_roi_mode:
            self._rcc_drag_p1 = np.array([event.xdata, event.ydata])
            self._remove_rcc_patch(); return
        if event.button == 2 and self._selector_on:
            self._drag_p1 = np.array([event.xdata, event.ydata])
            self._remove_patch()

    def _on_move(self, event):
        if event.inaxes != self.ax or event.xdata is None: return
        if self._rcc_drag_p1 is not None and self._rcc_roi_mode:
            self._draw_rcc_preview(self._rcc_drag_p1,
                                   np.array([event.xdata, event.ydata]))
        if self._drag_p1 is not None and self._selector_on:
            self._draw_preview(self._drag_p1, np.array([event.xdata, event.ydata]))

    def _on_release(self, event):
        if event.button == 1 and self._rcc_roi_mode and self._rcc_drag_p1 is not None:
            p1 = self._rcc_drag_p1; self._rcc_drag_p1 = None
            if event.xdata is None: self._remove_rcc_patch(); return
            p2 = np.array([event.xdata, event.ydata])
            x1, x2 = min(p1[0], p2[0]), max(p1[0], p2[0])
            y1, y2 = min(p1[1], p2[1]), max(p1[1], p2[1])
            self._draw_rcc_preview(p1, p2)
            self.rcc_roi_selected.emit(x1, x2, y1, y2)
            return
        if event.button != 2 or self._drag_p1 is None: return
        if event.xdata is None: self._drag_p1 = None; return
        p2 = np.array([event.xdata, event.ydata])
        p1 = self._drag_p1; self._drag_p1 = None
        box = OrientedBox(p1, p2, self._half_w)
        if not box.valid: self._remove_patch(); return
        self._draw_preview(p1, p2)
        if self._x is None: return
        mask, proj_long, proj_short = box.select(self._x, self._y)
        n = int(mask.sum())
        self.status_msg.emit(f"[{self.plot_title}] Selected {n:,} mols")
        if n == 0:
            QMessageBox.information(self, "Empty", "No molecules selected."); return
        z_min, z_max = self._z_range
        ex = self._extra
        ex_kwargs = {}
        for key, kwarg in [('sigma_x', 'extra_sigma_x'), ('sigma_y', 'extra_sigma_y'),
                           ('frame', 'extra_frame'), ('N_total', 'extra_N_total')]:
            arr = ex.get(key)
            if arr is not None and len(arr) == len(self._x):
                ex_kwargs[kwarg] = arr[mask]
        if self._x is not None and len(self._x) > 0:
            ex_kwargs['extra_x_nm'] = self._x[mask]
            ex_kwargs['extra_y_nm'] = self._y[mask]
        N_data = ex.get('N_data')
        if N_data is not None and len(N_data) == len(self._x):
            ex_kwargs['extra_N_data'] = N_data[mask]
            ex_kwargs['extra_num_fovs'] = ex.get('num_fovs', 3)

        # Pass orig_indices and ds_indices for propagation
        orig_idx = ex.get('orig_indices')
        ds_idx_arr = ex.get('ds_indices')
        if orig_idx is not None and len(orig_idx) == len(self._x):
            ex_kwargs['extra_orig_indices'] = orig_idx[mask]
        if ds_idx_arr is not None and len(ds_idx_arr) == len(self._x):
            ex_kwargs['extra_ds_indices'] = ds_idx_arr[mask]

        # DLL and optics
        main = self._main_ref
        if main is not None:
            ex_kwargs['extra_dll'] = main.dll
            ds_idx = ex.get('_ds_idx', 0)
            ex_kwargs['extra_optics'] = main._get_optics_defaults(ds_idx)
        else:
            if ex.get('dll') is not None:
                ex_kwargs['extra_dll'] = ex['dll']
            if ex.get('optics') is not None:
                ex_kwargs['extra_optics'] = ex['optics']

        dlg = CrossSectionDialog(
            proj_long[mask], proj_short[mask], self._z[mask],
            z_min, z_max, title_extra=f"[{self.plot_title}]", parent=self,
            **ex_kwargs)

        # Connect propagation signals to MainWindow
        if main is not None:
            dlg.points_deleted.connect(main._on_cs_delete)
            dlg.points_refitted.connect(main._on_cs_refit)

        dlg.exec_()

        # Refresh display after cross-section closes (deletions/refits may have happened)
        if main is not None:
            main._update_display()

    def _draw_rcc_preview(self, p1, p2):
        self._remove_rcc_patch()
        corners = np.array([[p1[0],p1[1]],[p2[0],p1[1]],[p2[0],p2[1]],[p1[0],p2[1]]])
        self._rcc_patch = MplPolygon(
            corners, closed=True, fill=True, facecolor='cyan',
            edgecolor='cyan', alpha=0.15, linewidth=1.5,
            transform=self.ax.transData)
        self.ax.add_patch(self._rcc_patch); self.canvas.draw_idle()

    def _remove_rcc_patch(self):
        if self._rcc_patch is not None:
            try: self._rcc_patch.remove()
            except: pass
            self._rcc_patch = None
        self.canvas.draw_idle()

    def _draw_preview(self, p1, p2):
        box = OrientedBox(p1, p2, self._half_w)
        if not box.valid: return
        corners = box.corners()
        self._remove_patch()
        self._drag_patch = MplPolygon(
            corners, closed=True, fill=False, edgecolor='yellow',
            linewidth=1.5, linestyle='--', transform=self.ax.transData)
        self.ax.add_patch(self._drag_patch); self.canvas.draw_idle()

    def _remove_patch(self):
        if self._drag_patch is not None:
            try: self._drag_patch.remove()
            except: pass
            self._drag_patch = None
        self.canvas.draw_idle()


# ═══════════════════════════════════════════════════════════════
#  Dataset container
# ═══════════════════════════════════════════════════════════════
class Dataset:
    def __init__(self):
        self.path = None
        self.x_nm = None; self.y_nm = None
        self.sigma_x = None; self.sigma_y = None
        self.frame = None; self.N_total = None
        self.N_data = None
        self.num_fovs = 3
        self.z_poly = None
        # RCC corrected
        self.x_corr = None; self.y_corr = None
        # Alignment offset
        self.x_align = 0.0; self.y_align = 0.0
        # Refit (batch)
        self.z_refit = None
        self._fiterror = None
        self._refit_mask = None
        # RCC counter
        self.rcc_count = 0
        # ── NEW: manual delete mask and z override ──
        self.manual_delete = None  # bool array, True = keep
        self.z_override = None     # float array, NaN = no override
        # Store raw loaded data for comprehensive save
        self.raw_dict = None

    @property
    def n(self):
        return len(self.x_nm) if self.x_nm is not None else 0

    def cur_x(self):
        return self.x_corr if self.x_corr is not None else self.x_nm
    def cur_y(self):
        return self.y_corr if self.y_corr is not None else self.y_nm

    def aligned_x(self):
        return self.cur_x() + self.x_align
    def aligned_y(self):
        return self.cur_y() + self.y_align

    def cur_z(self):
        """Current z: z_poly with z_override applied on top."""
        base = self.z_poly
        if self.z_override is not None:
            omask = np.isfinite(self.z_override)
            if np.any(omask):
                result = base.copy()
                result[omask] = self.z_override[omask]
                return result
        return base

    def effective_z(self):
        """Final z: cur_z() but also considering batch refit."""
        z = self.cur_z()
        # If batch refit exists, overlay it
        if self.z_refit is not None and self._refit_mask is not None:
            z = z.copy()
            z[self._refit_mask] = self.z_refit
        # Then overlay manual z_override (highest priority)
        if self.z_override is not None:
            omask = np.isfinite(self.z_override)
            if np.any(omask):
                z = z if z is not self.z_poly else z.copy()
                z[omask] = self.z_override[omask]
        return z


# ═══════════════════════════════════════════════════════════════
#  MainWindow
# ═══════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    NUM_DS = 3

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SiLM Multi-Viewer  (RCC / Align / Z-filter / Refit / Delete)")
        sc = _screen_scale(); self.resize(int(1800 * sc), int(950 * sc))

        self.datasets = [Dataset() for _ in range(self.NUM_DS)]
        self.dll, self._dll_label = _default_refit_backend()
        self.worker = None
        self.rcc_worker = None

        self._rcc_roi = {}
        self._rcc_drift = {}
        self._rcc_merge_info = None
        self._rcc_undo_stack = []

        self._photon_mask = [None]*3
        self._zfilt_mask = [None]*3

        self._build_ui()
        self.statusBar().showMessage("Ready — load 2–3 .npy files to begin.")

    # ──────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4); root.setSpacing(4)

        root.addWidget(self._make_param_panel())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._make_source_tab(), "Source / Corrected")
        self.tabs.addTab(self._make_refit_tab(), "Refitted")
        self.tabs.addTab(self._make_merged_tab(), "Merged (RCC)")
        self.tabs.addTab(self._make_aligned_tab(), "Aligned")
        root.addWidget(self.tabs, 1)

    def _make_source_tab(self):
        w = QWidget(); hl = QHBoxLayout(w); hl.setSpacing(2)
        self.panels_src = []
        for i in range(3):
            p = PlotPanel(f"DS{i+1}")
            p._main_ref = self
            p.status_msg.connect(self.statusBar().showMessage)
            p.rcc_roi_selected.connect(lambda x1,x2,y1,y2, idx=i:
                                       self._on_src_roi_selected(idx, x1,x2,y1,y2))
            self.panels_src.append(p); hl.addWidget(p)
        return w

    def _make_refit_tab(self):
        w = QWidget(); hl = QHBoxLayout(w); hl.setSpacing(2)
        self.panels_refit = []
        for i in range(3):
            p = PlotPanel(f"DS{i+1} Refit")
            p._main_ref = self
            p.status_msg.connect(self.statusBar().showMessage)
            self.panels_refit.append(p); hl.addWidget(p)
        return w

    def _make_merged_tab(self):
        w = QWidget(); vl = QVBoxLayout(w)
        self.panel_merged = PlotPanel("Merged")
        self.panel_merged._main_ref = self
        self.panel_merged.status_msg.connect(self.statusBar().showMessage)
        self.panel_merged.rcc_roi_selected.connect(
            lambda x1,x2,y1,y2: self._on_merged_roi_selected(x1,x2,y1,y2))
        vl.addWidget(self.panel_merged); return w

    def _make_aligned_tab(self):
        w = QWidget(); vl = QVBoxLayout(w)
        self.panel_aligned = PlotPanel("Aligned")
        self.panel_aligned._main_ref = self
        self.panel_aligned.status_msg.connect(self.statusBar().showMessage)
        vl.addWidget(self.panel_aligned); return w

    # ── Parameter panel ──────────────────────────────────────
    def _make_param_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True); scroll.setFixedWidth(int(370 * _screen_scale()))
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        vl = QVBoxLayout(body)
        vl.setSpacing(4); vl.setContentsMargins(6, 6, 6, 6)

        # ── 1. File loading ──────────────────────────────────
        g = QGroupBox("1. Load 2–3 NPY files"); fl = QFormLayout(g)
        self.btn_load = []; self.lbl_load = []
        for i in range(3):
            btn = QPushButton(f"Load DS{i+1} …")
            btn.clicked.connect(lambda _, idx=i: self._load_npy(idx))
            lbl = QLabel("(none)"); lbl.setWordWrap(True)
            lbl.setStyleSheet("font-size:10px; color:#555;")
            fl.addRow(btn); fl.addRow(lbl)
            self.btn_load.append(btn); self.lbl_load.append(lbl)
        vl.addWidget(g)

        # ── 2. Display ───────────────────────────────────────
        g_disp = QGroupBox("2. Display")
        fl_d = QFormLayout(g_disp); fl_d.setSpacing(3)
        self.edit_zmin = QLineEdit("0"); self.edit_zmax = QLineEdit("1200")
        self.edit_pts = QLineEdit("1")
        fl_d.addRow("z_min:", self.edit_zmin); fl_d.addRow("z_max:", self.edit_zmax)
        fl_d.addRow("Pt size:", self.edit_pts)
        self.combo_display = QComboBox()
        self.combo_display.addItems(["Original z", "RCC corrected", "Refitted"])
        fl_d.addRow("Show:", self.combo_display)
        btn_upd = QPushButton("Update display")
        btn_upd.setStyleSheet("background:#2E7D32;color:white;padding:5px;border-radius:4px;")
        btn_upd.clicked.connect(self._update_display)
        fl_d.addRow(btn_upd)
        vl.addWidget(g_disp)

        # ── 3. Photon & Sigma filter ─────────────────────────
        g_ph = QGroupBox("3. Photon & Sigma filter (per-DS)")
        vl_ph = QVBoxLayout(g_ph); vl_ph.setSpacing(2)
        self.filt_edits = []
        for i in range(3):
            lbl_ds = QLabel(f"── DS{i+1} ──")
            lbl_ds.setStyleSheet("font-size:10px; font-weight:bold; color:#1565C0;")
            vl_ph.addWidget(lbl_ds)
            fe = {}
            for key, label, lo_def, hi_def in [
                ('n', 'N_total', '0', '1e9'), ('sx', 'σ_x', '0', '1e9'),
                ('sy', 'σ_y', '0', '1e9'), ('ds', 'Δσ', '-1e9', '1e9')]:
                fe[f'chk_{key}'] = QCheckBox(label)
                fe[f'chk_{key}'].setStyleSheet("font-size:10px;")
                fe[f'{key}_lo'] = QLineEdit(lo_def); fe[f'{key}_hi'] = QLineEdit(hi_def)
                hl = QHBoxLayout(); hl.setSpacing(2)
                hl.addWidget(fe[f'chk_{key}'])
                for w in (fe[f'{key}_lo'], fe[f'{key}_hi']):
                    w.setFixedWidth(55); w.setStyleSheet("font-size:10px;")
                hl.addWidget(fe[f'{key}_lo']); hl.addWidget(QLabel("–"))
                hl.addWidget(fe[f'{key}_hi']); hl.addStretch()
                vl_ph.addLayout(hl)
            fe['lbl'] = QLabel(""); fe['lbl'].setWordWrap(True)
            fe['lbl'].setStyleSheet("font-size:9px; color:#555;")
            vl_ph.addWidget(fe['lbl'])
            fe['btn_dist'] = QPushButton(f"📊 DS{i+1} distributions")
            fe['btn_dist'].setStyleSheet("font-size:10px;")
            fe['btn_dist'].clicked.connect(lambda _, idx=i: self._show_distribution(idx))
            vl_ph.addWidget(fe['btn_dist'])
            self.filt_edits.append(fe)
        btn_apply_all = QPushButton("Apply filters (all DS)")
        btn_apply_all.setStyleSheet("background:#2E7D32;color:white;padding:5px;border-radius:4px;")
        btn_apply_all.clicked.connect(self._apply_photon_filter)
        vl_ph.addWidget(btn_apply_all)
        btn_reset_filt = QPushButton("Reset all filters")
        btn_reset_filt.setStyleSheet("font-size:10px;")
        btn_reset_filt.clicked.connect(self._reset_photon_filter)
        vl_ph.addWidget(btn_reset_filt)
        vl.addWidget(g_ph)

        # ── 4. RCC ───────────────────────────────────────────
        g_rcc = QGroupBox("4. RCC Drift Correction (XY)")
        vl_rcc = QVBoxLayout(g_rcc); vl_rcc.setSpacing(3)
        fl_r = QFormLayout(); fl_r.setSpacing(3)
        self.edit_rcc_window = QLineEdit("500")
        self.edit_rcc_pixel = QLineEdit("100")
        fl_r.addRow("Window (frames):", self.edit_rcc_window)
        fl_r.addRow("Pixel (nm):", self.edit_rcc_pixel)
        self.chk_rcc_phot_before = QCheckBox("Apply photon filter BEFORE RCC")
        self.chk_rcc_phot_before.setChecked(True)
        fl_r.addRow(self.chk_rcc_phot_before)
        vl_rcc.addLayout(fl_r)
        vl_rcc.addWidget(_hline())

        hl_tgt = QHBoxLayout()
        hl_tgt.addWidget(QLabel("Target:"))
        self.combo_rcc_target = QComboBox()
        self.combo_rcc_target.addItems(["DS1", "DS2", "DS3", "Merged (all)"])
        self.combo_rcc_target.setCurrentIndex(3)
        self.combo_rcc_target.currentIndexChanged.connect(self._on_rcc_target_changed)
        hl_tgt.addWidget(self.combo_rcc_target)
        vl_rcc.addLayout(hl_tgt)

        self.btn_rcc_roi = QPushButton("Select ROI (left-drag)")
        self.btn_rcc_roi.setCheckable(True)
        self.btn_rcc_roi.toggled.connect(self._toggle_rcc_roi)
        vl_rcc.addWidget(self.btn_rcc_roi)
        self.lbl_rcc_roi = QLabel("ROI: (all)")
        self.lbl_rcc_roi.setStyleSheet("font-size:10px;"); self.lbl_rcc_roi.setWordWrap(True)
        vl_rcc.addWidget(self.lbl_rcc_roi)

        self.btn_merge_show = QPushButton("Merge & show")
        self.btn_merge_show.setStyleSheet("background:#1565C0;color:white;padding:5px;border-radius:4px;")
        self.btn_merge_show.clicked.connect(self._merge_and_show)
        vl_rcc.addWidget(self.btn_merge_show)

        self.btn_run_rcc = QPushButton("▶ Run RCC")
        self.btn_run_rcc.setStyleSheet(
            "background:#E65100;color:white;font-weight:bold;padding:6px;border-radius:4px;")
        self.btn_run_rcc.clicked.connect(self._run_rcc)
        vl_rcc.addWidget(self.btn_run_rcc)

        self.btn_show_drift = QPushButton("Show drift curves")
        self.btn_show_drift.setEnabled(False)
        self.btn_show_drift.clicked.connect(self._show_drift_curves)
        vl_rcc.addWidget(self.btn_show_drift)

        self.btn_apply_rcc = QPushButton("✔ Apply correction (cumulative)")
        self.btn_apply_rcc.setEnabled(False)
        self.btn_apply_rcc.setStyleSheet("background:#558B2F;color:white;padding:5px;border-radius:4px;")
        self.btn_apply_rcc.clicked.connect(self._apply_rcc)
        vl_rcc.addWidget(self.btn_apply_rcc)

        self.btn_undo_rcc = QPushButton("↩ Undo last RCC apply")
        self.btn_undo_rcc.setEnabled(False)
        self.btn_undo_rcc.setStyleSheet("font-size:10px;")
        self.btn_undo_rcc.clicked.connect(self._undo_rcc)
        vl_rcc.addWidget(self.btn_undo_rcc)

        self.btn_reset_rcc = QPushButton("Reset all RCC (use originals)")
        self.btn_reset_rcc.clicked.connect(self._reset_rcc)
        vl_rcc.addWidget(self.btn_reset_rcc)

        self.lbl_rcc_iter = QLabel("")
        self.lbl_rcc_iter.setStyleSheet("font-size:10px; color:#1565C0; font-weight:bold;")
        self.lbl_rcc_iter.setWordWrap(True)
        vl_rcc.addWidget(self.lbl_rcc_iter)
        self.lbl_rcc = QLabel(""); self.lbl_rcc.setWordWrap(True)
        self.lbl_rcc.setStyleSheet("font-size:10px;")
        vl_rcc.addWidget(self.lbl_rcc)
        vl.addWidget(g_rcc)

        # ── 5. Z-filter ─────────────────────────────────────
        g_zf = QGroupBox("5. Z-filter (delete & keep zones)")
        vl_zf = QVBoxLayout(g_zf)
        self.edit_zdel = []
        for i in range(3):
            lbl = QLabel(f"DS{i+1} delete zones:")
            lbl.setStyleSheet("font-size:10px; font-weight:bold;")
            vl_zf.addWidget(lbl)
            ed = QLineEdit(); ed.setPlaceholderText("e.g. [(0,60),(109,159)]")
            ed.setStyleSheet("font-size:10px;")
            vl_zf.addWidget(ed); self.edit_zdel.append(ed)
        lbl_k = QLabel("Keep zones (restore):")
        lbl_k.setStyleSheet("font-size:10px; font-weight:bold;")
        vl_zf.addWidget(lbl_k)
        self.edit_zkeep = QLineEdit()
        self.edit_zkeep.setPlaceholderText("e.g. [(19,55),(259,270)]")
        self.edit_zkeep.setStyleSheet("font-size:10px;")
        vl_zf.addWidget(self.edit_zkeep)
        btn_zf = QPushButton("Apply z-filter")
        btn_zf.setStyleSheet("background:#6A1B9A;color:white;padding:5px;border-radius:4px;")
        btn_zf.clicked.connect(self._apply_z_filter)
        vl_zf.addWidget(btn_zf)
        self.btn_reset_zf = QPushButton("Reset z-filter")
        self.btn_reset_zf.clicked.connect(self._reset_z_filter)
        vl_zf.addWidget(self.btn_reset_zf)
        self.lbl_zfilt = QLabel(""); self.lbl_zfilt.setWordWrap(True)
        self.lbl_zfilt.setStyleSheet("font-size:10px;")
        vl_zf.addWidget(self.lbl_zfilt)
        vl.addWidget(g_zf)

        # ── 6. SiLM optics ───────────────────────────────────
        g_op = QGroupBox("6. SiLM Optics (for refit)")
        vl_op = QVBoxLayout(g_op); vl_op.setSpacing(3)
        default_angles = [["5","23","32","38"],["8","23","38","44"],["8","32","47","53"]]
        self.edit_angles = []
        for i in range(3):
            lbl = QLabel(f"DS{i+1} angles (°):")
            lbl.setStyleSheet("font-size:10px; font-weight:bold;")
            vl_op.addWidget(lbl)
            hl_a = QHBoxLayout(); hl_a.setSpacing(3)
            angle_edits = []
            for j in range(4):
                e = QLineEdit(default_angles[i][j])
                e.setFixedWidth(42); e.setStyleSheet("font-size:10px;")
                hl_a.addWidget(QLabel(f"θ{j+1}:")); hl_a.addWidget(e)
                angle_edits.append(e)
            hl_a.addStretch(); vl_op.addLayout(hl_a)
            self.edit_angles.append(angle_edits)
        fl_mat = QFormLayout(); fl_mat.setSpacing(3)
        self.edit_wl = QLineEdit("639"); self.edit_nmed = QLineEdit("1.331")
        self.edit_nox = QLineEdit("1.456"); self.edit_nsi = QLineEdit("3.856")
        self.edit_dox = QLineEdit("481")
        fl_mat.addRow("λ (nm):", self.edit_wl); fl_mat.addRow("n_med:", self.edit_nmed)
        fl_mat.addRow("n_SiO₂:", self.edit_nox); fl_mat.addRow("n_Si:", self.edit_nsi)
        fl_mat.addRow("d_SiO₂:", self.edit_dox)
        vl_op.addLayout(fl_mat)
        self.btn_dll = QPushButton("Load refit DLL (silm_lse_zrange.dll) …")
        self.btn_dll.clicked.connect(self._load_dll)
        vl_op.addWidget(self.btn_dll)
        self.lbl_dll = QLabel(self._dll_label); self.lbl_dll.setWordWrap(True)
        self.lbl_dll.setStyleSheet("font-size:10px;")
        vl_op.addWidget(self.lbl_dll)
        vl.addWidget(g_op)

        # ── 7. Refit ─────────────────────────────────────────
        g_ref = QGroupBox("7. Refit (per-DS, sigma-based CUDA)")
        vl_ref = QVBoxLayout(g_ref)
        self.edit_nst = QLineEdit("50"); self.edit_iter = QLineEdit("200")
        hl_ri = QHBoxLayout()
        hl_ri.addWidget(QLabel("n_starts:")); hl_ri.addWidget(self.edit_nst)
        hl_ri.addWidget(QLabel("iters:")); hl_ri.addWidget(self.edit_iter)
        vl_ref.addLayout(hl_ri)
        self.refit_edits = []
        defaults = [("-150","-50","0","600"),("-80","80","200","1000"),("50","150","600","1200")]
        for i in range(3):
            lbl = QLabel(f"DS{i+1} refit zones:")
            lbl.setStyleSheet("font-size:10px; font-weight:bold;")
            vl_ref.addWidget(lbl)
            ds_zones = []
            for j in range(3):
                hl = QHBoxLayout(); hl.setSpacing(2); d = defaults[j]
                e_sl = QLineEdit(d[0]); e_sh = QLineEdit(d[1])
                e_zl = QLineEdit(d[2]); e_zh = QLineEdit(d[3])
                for e in (e_sl,e_sh,e_zl,e_zh):
                    e.setFixedWidth(55); e.setStyleSheet("font-size:10px;")
                hl.addWidget(QLabel("Δσ∈")); hl.addWidget(e_sl)
                hl.addWidget(QLabel(",")); hl.addWidget(e_sh)
                hl.addWidget(QLabel("z∈")); hl.addWidget(e_zl)
                hl.addWidget(QLabel(",")); hl.addWidget(e_zh)
                vl_ref.addLayout(hl); ds_zones.append((e_sl,e_sh,e_zl,e_zh))
            self.refit_edits.append(ds_zones)
        self.btn_refit_all = QPushButton("Refit all 3 (CUDA)")
        self.btn_refit_all.setStyleSheet(
            "background:#1565C0;color:white;font-weight:bold;padding:7px;border-radius:4px;")
        self.btn_refit_all.clicked.connect(self._run_refit_all)
        vl_ref.addWidget(self.btn_refit_all)
        self.lbl_refit = QLabel(""); self.lbl_refit.setWordWrap(True)
        self.lbl_refit.setStyleSheet("font-size:10px;")
        vl_ref.addWidget(self.lbl_refit)
        vl.addWidget(g_ref)

        # ── 8. Alignment ─────────────────────────────────────
        g_al = QGroupBox("8. Alignment (inter-dataset)")
        vl_al = QVBoxLayout(g_al); vl_al.setSpacing(3)

        lbl_al = QLabel("Align 2–3 point clouds to each other (after RCC).")
        lbl_al.setStyleSheet("font-size:10px; color:#555;"); lbl_al.setWordWrap(True)
        vl_al.addWidget(lbl_al)

        fl_al = QFormLayout(); fl_al.setSpacing(3)
        self.combo_align_ref = QComboBox()
        self.combo_align_ref.addItems(["DS1", "DS2", "DS3"])
        fl_al.addRow("Reference DS:", self.combo_align_ref)
        self.edit_align_pixel = QLineEdit("50")
        fl_al.addRow("Pixel (nm):", self.edit_align_pixel)
        vl_al.addLayout(fl_al)

        self.btn_auto_align = QPushButton("🔄 Auto-align (cross-correlation)")
        self.btn_auto_align.setStyleSheet(
            "background:#00695C;color:white;font-weight:bold;padding:6px;border-radius:4px;")
        self.btn_auto_align.clicked.connect(self._auto_align)
        vl_al.addWidget(self.btn_auto_align)

        self.btn_manual_align = QPushButton("✋ Manual align (drag clouds)")
        self.btn_manual_align.setStyleSheet(
            "background:#4527A0;color:white;font-weight:bold;padding:6px;border-radius:4px;")
        self.btn_manual_align.clicked.connect(self._manual_align)
        vl_al.addWidget(self.btn_manual_align)

        self.btn_show_aligned = QPushButton("Show aligned combined plot")
        self.btn_show_aligned.setStyleSheet(
            "background:#1565C0;color:white;padding:5px;border-radius:4px;")
        self.btn_show_aligned.clicked.connect(self._show_aligned)
        vl_al.addWidget(self.btn_show_aligned)

        self.btn_reset_align = QPushButton("Reset alignment offsets")
        self.btn_reset_align.setStyleSheet("font-size:10px;")
        self.btn_reset_align.clicked.connect(self._reset_align)
        vl_al.addWidget(self.btn_reset_align)

        self.lbl_align = QLabel(""); self.lbl_align.setWordWrap(True)
        self.lbl_align.setStyleSheet("font-size:10px;")
        vl_al.addWidget(self.lbl_align)
        vl.addWidget(g_al)

        # ── 9. Cross-section ─────────────────────────────────
        g_cs = QGroupBox("9. Cross-section (middle-mouse drag)")
        fl_cs = QFormLayout(g_cs); fl_cs.setSpacing(3)
        self.edit_half_w = QLineEdit("500")
        fl_cs.addRow("Half-width (nm):", self.edit_half_w)
        self.edit_half_w.textChanged.connect(self._sync_half_width)
        self.btn_sel_src = QPushButton("Enable on Source plots")
        self.btn_sel_src.setCheckable(True)
        self.btn_sel_src.toggled.connect(self._toggle_sel_src)
        fl_cs.addRow(self.btn_sel_src)
        self.btn_sel_ref = QPushButton("Enable on Refit plots")
        self.btn_sel_ref.setCheckable(True)
        self.btn_sel_ref.toggled.connect(self._toggle_sel_refit)
        fl_cs.addRow(self.btn_sel_ref)
        self.btn_sel_merged = QPushButton("Enable on Merged plot")
        self.btn_sel_merged.setCheckable(True)
        self.btn_sel_merged.toggled.connect(self._toggle_sel_merged)
        fl_cs.addRow(self.btn_sel_merged)
        self.btn_sel_aligned = QPushButton("Enable on Aligned plot")
        self.btn_sel_aligned.setCheckable(True)
        self.btn_sel_aligned.toggled.connect(self._toggle_sel_aligned)
        fl_cs.addRow(self.btn_sel_aligned)

        # Manual delete/refit info
        self.lbl_cs_info = QLabel("")
        self.lbl_cs_info.setWordWrap(True)
        self.lbl_cs_info.setStyleSheet("font-size:9px; color:#C62828;")
        fl_cs.addRow(self.lbl_cs_info)

        btn_reset_manual = QPushButton("Reset all manual deletes & z-overrides")
        btn_reset_manual.setStyleSheet("font-size:10px; color:#C62828;")
        btn_reset_manual.clicked.connect(self._reset_manual_edits)
        fl_cs.addRow(btn_reset_manual)
        vl.addWidget(g_cs)

        # ── 10. Save ─────────────────────────────────────────
        g_sv = QGroupBox("10. Save")
        fl_sv = QFormLayout(g_sv)
        self.btn_save = QPushButton("Save all results …")
        self.btn_save.setStyleSheet(
            "background:#6A1B9A;color:white;padding:6px;border-radius:4px;font-weight:bold;")
        self.btn_save.clicked.connect(self._save_results)
        fl_sv.addRow(self.btn_save)
        self.lbl_save = QLabel(""); self.lbl_save.setWordWrap(True)
        self.lbl_save.setStyleSheet("font-size:10px;")
        fl_sv.addRow(self.lbl_save)
        vl.addWidget(g_sv)

        vl.addStretch(1)
        scroll.setWidget(body)
        self._on_rcc_target_changed()
        return scroll

    # ══════════════════════════════════════════════════════════
    #  Helpers
    # ══════════════════════════════════════════════════════════
    def _combined_mask(self, idx):
        ds = self.datasets[idx]; n = ds.n
        mask = np.ones(n, dtype=bool)
        pm = self._photon_mask[idx]
        if pm is not None and len(pm) == n: mask &= pm
        zm = self._zfilt_mask[idx]
        if zm is not None and len(zm) == n: mask &= zm
        # Apply manual delete mask
        if ds.manual_delete is not None and len(ds.manual_delete) == n:
            mask &= ds.manual_delete
        return mask

    def _update_cs_info(self):
        """Update the cross-section info label with delete/override counts."""
        parts = []
        for i, ds in enumerate(self.datasets):
            if ds.x_nm is None: continue
            n_del = 0; n_ovr = 0
            if ds.manual_delete is not None:
                n_del = int((~ds.manual_delete).sum())
            if ds.z_override is not None:
                n_ovr = int(np.isfinite(ds.z_override).sum())
            if n_del > 0 or n_ovr > 0:
                parts.append(f"DS{i+1}: {n_del} deleted, {n_ovr} z-overridden")
        self.lbl_cs_info.setText("\n".join(parts) if parts else "")

    # ══════════════════════════════════════════════════════════
    #  Cross-section propagation handlers
    # ══════════════════════════════════════════════════════════
    def _on_cs_delete(self, ds_indices, orig_indices):
        """Handle delete from cross-section dialog."""
        ds_indices = np.asarray(ds_indices, dtype=int)
        orig_indices = np.asarray(orig_indices, dtype=int)
        for ds_idx in np.unique(ds_indices):
            ds = self.datasets[ds_idx]
            if ds.manual_delete is None: continue
            pts = orig_indices[ds_indices == ds_idx]
            ds.manual_delete[pts] = False
        self._update_cs_info()

    def _on_cs_undelete(self, ds_indices, orig_indices):
        """Handle undo-delete from cross-section dialog."""
        ds_indices = np.asarray(ds_indices, dtype=int)
        orig_indices = np.asarray(orig_indices, dtype=int)
        for ds_idx in np.unique(ds_indices):
            ds = self.datasets[ds_idx]
            if ds.manual_delete is None: continue
            pts = orig_indices[ds_indices == ds_idx]
            ds.manual_delete[pts] = True
        self._update_cs_info()

    def _on_cs_refit(self, ds_indices, orig_indices, new_z):
        """Handle z-override from cross-section refit."""
        ds_indices = np.asarray(ds_indices, dtype=int)
        orig_indices = np.asarray(orig_indices, dtype=int)
        new_z = np.asarray(new_z, dtype=np.float64)
        for ds_idx in np.unique(ds_indices):
            ds = self.datasets[ds_idx]
            if ds.z_override is None: continue
            sel = (ds_indices == ds_idx)
            pts = orig_indices[sel]
            ds.z_override[pts] = new_z[sel]
        self._update_cs_info()

    def _reset_manual_edits(self):
        """Reset all manual deletes and z-overrides."""
        for ds in self.datasets:
            if ds.manual_delete is not None:
                ds.manual_delete[:] = True
            if ds.z_override is not None:
                ds.z_override[:] = np.nan
        self._update_cs_info()
        self._update_display()
        self.statusBar().showMessage("All manual deletes and z-overrides reset.")

    # ══════════════════════════════════════════════════════════
    #  File loading
    # ══════════════════════════════════════════════════════════
    def _load_npy(self, idx):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Load DS{idx+1} (.npy)", "", "NumPy (*.npy);;All (*)")
        if not path: return
        raw = None
        try:
            raw = np.load(path, allow_pickle=True)
            if raw.ndim == 0: raw = raw.item()
            def g(k):
                if isinstance(raw, dict):
                    return np.asarray(raw[k], dtype=np.float64).ravel()
                if hasattr(raw, 'dtype') and raw.dtype.names and k in raw.dtype.names:
                    return np.asarray(raw[k], dtype=np.float64).ravel()
                raise KeyError(f"'{k}' not found. Available: {_field_names(raw)}")
            def _try(*keys):
                for k in keys:
                    try: return g(k)
                    except: pass
                raise KeyError(f'None of {keys} found')
            def _opt(k, fb=None):
                try: return g(k)
                except: return fb

            ds = self.datasets[idx]; ds.path = path
            ds.x_nm = g('x_nm'); ds.y_nm = g('y_nm')
            ds.sigma_x = g('sigma_x_nm'); ds.sigma_y = g('sigma_y_nm')
            ds.z_poly = g('z_nm')
            ds.frame = _opt('frame')
            if ds.frame is None:
                ds.frame = np.zeros(len(ds.x_nm), dtype=np.float64)
            N1 = _try('N1_corr','N1'); N2 = _try('N2_corr','N2')
            N3 = _try('N3_corr','N3')
            N4 = None
            try: N4 = _try('N4_corr','N4')
            except: pass
            num_fovs = 4 if N4 is not None else 3
            N_list = [N1,N2,N3]+([N4] if N4 is not None else [])
            ds.num_fovs = num_fovs
            ds.N_total = _opt('N_total')
            if ds.N_total is None: ds.N_total = sum(N_list)

            all_arrs = [ds.x_nm,ds.y_nm,ds.sigma_x,ds.sigma_y,
                        ds.z_poly,ds.frame,ds.N_total]+N_list
            n_min = min(len(a) for a in all_arrs)
            ds.x_nm=ds.x_nm[:n_min]; ds.y_nm=ds.y_nm[:n_min]
            ds.sigma_x=ds.sigma_x[:n_min]; ds.sigma_y=ds.sigma_y[:n_min]
            ds.z_poly=ds.z_poly[:n_min]; ds.frame=ds.frame[:n_min]
            ds.N_total=ds.N_total[:n_min]
            N_list=[a[:n_min] for a in N_list]
            ds.N_data=np.column_stack(N_list).astype(np.float32)

            ds.x_corr=ds.y_corr=None; ds.x_align=0.0; ds.y_align=0.0
            ds.z_refit=ds._fiterror=ds._refit_mask=None; ds.rcc_count=0
            # Initialize manual delete mask and z override
            ds.manual_delete = np.ones(n_min, dtype=bool)
            ds.z_override = np.full(n_min, np.nan, dtype=np.float64)
            # Store raw dict for comprehensive save
            ds.raw_dict = raw

            self._photon_mask[idx]=None; self._zfilt_mask[idx]=None
            self._rcc_roi.pop(idx,None); self._rcc_drift.pop(idx,None)
            self._rcc_roi.pop('merged',None); self._rcc_drift.pop('merged',None)
            self._rcc_merge_info=None; self._rcc_undo_stack.clear()
            self.btn_undo_rcc.setEnabled(False)

            self.lbl_load[idx].setText(
                f"{os.path.basename(path)}\n{n_min:,} mols  ({num_fovs} FOV)\n"
                f"z: {ds.z_poly.min():.1f}–{ds.z_poly.max():.1f} nm\n"
                f"N_total: {ds.N_total.min():.0f}–{ds.N_total.max():.0f}")
            self.statusBar().showMessage(f"DS{idx+1}: loaded {n_min:,} molecules")
            self._update_rcc_ui(); self._update_cs_info(); self._update_display()
        except Exception as e:
            extra=""
            try: extra=f"\nFields: {_field_names(raw)}"
            except: pass
            QMessageBox.critical(self,"Load error",str(e)+extra)

    # ══════════════════════════════════════════════════════════
    #  DLL
    # ══════════════════════════════════════════════════════════
    def _load_dll(self):
        path, _ = QFileDialog.getOpenFileName(
            self,"Load refit DLL","","DLL (*.dll);;SO (*.so);;All (*)")
        if not path: return
        try:
            self.dll = RefitZDLL(path)
            self.lbl_dll.setText(f"OK: {os.path.basename(path)}")
            self.statusBar().showMessage("DLL loaded, GPU test passed.")
        except Exception as e:
            self.dll=None; QMessageBox.critical(self,"DLL error",str(e))

    # ══════════════════════════════════════════════════════════
    #  Photon filter
    # ══════════════════════════════════════════════════════════
    def _apply_photon_filter(self):
        for i, ds in enumerate(self.datasets):
            fe = self.filt_edits[i]
            if ds.x_nm is None: self._photon_mask[i]=None; continue
            m = np.ones(ds.n, dtype=bool)
            if fe['chk_n'].isChecked() and ds.N_total is not None:
                lo=_fv(fe['n_lo'],0); hi=_fv(fe['n_hi'],1e9)
                m &= (ds.N_total>=lo)&(ds.N_total<=hi)
            if fe['chk_sx'].isChecked() and ds.sigma_x is not None:
                lo=_fv(fe['sx_lo'],0); hi=_fv(fe['sx_hi'],1e9)
                m &= (ds.sigma_x>=lo)&(ds.sigma_x<=hi)
            if fe['chk_sy'].isChecked() and ds.sigma_y is not None:
                lo=_fv(fe['sy_lo'],0); hi=_fv(fe['sy_hi'],1e9)
                m &= (ds.sigma_y>=lo)&(ds.sigma_y<=hi)
            if fe['chk_ds'].isChecked() and ds.sigma_x is not None:
                lo=_fv(fe['ds_lo'],-1e9); hi=_fv(fe['ds_hi'],1e9)
                dsig=ds.sigma_x-ds.sigma_y; m &= (dsig>=lo)&(dsig<=hi)
            self._photon_mask[i]=m
            fe['lbl'].setText(f"{int(m.sum()):,} / {ds.n:,} kept")
        self._update_display()

    def _reset_photon_filter(self):
        for i in range(3):
            self._photon_mask[i]=None; fe=self.filt_edits[i]
            for k in ('chk_n','chk_sx','chk_sy','chk_ds'): fe[k].setChecked(False)
            fe['lbl'].setText("")
        self._update_display()

    def _show_distribution(self, idx):
        ds = self.datasets[idx]
        if ds.x_nm is None:
            QMessageBox.warning(self,"No data",f"DS{idx+1} not loaded."); return
        dlg = DistributionDialog(f"DS{idx+1}",ds.N_total,ds.sigma_x,ds.sigma_y,parent=self)
        dlg.exec_()

    # ══════════════════════════════════════════════════════════
    #  RCC — target management
    # ══════════════════════════════════════════════════════════
    def _current_rcc_target(self):
        idx = self.combo_rcc_target.currentIndex()
        return idx if idx < 3 else 'merged'

    def _on_rcc_target_changed(self, _=None):
        tgt = self._current_rcc_target()
        self.btn_merge_show.setVisible(tgt == 'merged')
        roi = self._rcc_roi.get(tgt)
        if roi:
            x1,x2,y1,y2 = roi
            self.lbl_rcc_roi.setText(f"ROI: x=[{x1:.0f},{x2:.0f}] y=[{y1:.0f},{y2:.0f}]")
        else:
            self.lbl_rcc_roi.setText("ROI: (all)")
        if self.btn_rcc_roi.isChecked(): self.btn_rcc_roi.setChecked(False)
        self._update_rcc_ui()

    def _update_rcc_ui(self):
        tgt = self._current_rcc_target()
        has_drift = tgt in self._rcc_drift
        self.btn_show_drift.setEnabled(has_drift)
        self.btn_apply_rcc.setEnabled(has_drift)
        self.btn_undo_rcc.setEnabled(len(self._rcc_undo_stack) > 0)
        counts = []
        for i, ds in enumerate(self.datasets):
            if ds.x_nm is not None: counts.append(f"DS{i+1}: {ds.rcc_count}×")
        self.lbl_rcc_iter.setText("RCC applied:  "+"  ".join(counts) if counts else "")

    def _toggle_rcc_roi(self, on):
        self.btn_rcc_roi.setText('✕ Cancel ROI' if on else 'Select ROI (left-drag)')
        tgt = self._current_rcc_target()
        if tgt == 'merged':
            self.panel_merged.enable_rcc_roi(on)
            for p in self.panels_src: p.enable_rcc_roi(False)
            if on: self.tabs.setCurrentIndex(2)
        else:
            for i, p in enumerate(self.panels_src):
                p.enable_rcc_roi(on and i == tgt)
            self.panel_merged.enable_rcc_roi(False)
            if on: self.tabs.setCurrentIndex(0)

    def _on_src_roi_selected(self, ds_idx, x1, x2, y1, y2):
        tgt = self._current_rcc_target()
        if tgt != ds_idx: return
        self._rcc_roi[ds_idx] = (x1,x2,y1,y2)
        self.lbl_rcc_roi.setText(f"ROI: x=[{x1:.0f},{x2:.0f}] y=[{y1:.0f},{y2:.0f}]")
        self.btn_rcc_roi.setChecked(False)

    def _on_merged_roi_selected(self, x1, x2, y1, y2):
        if self._current_rcc_target() != 'merged': return
        self._rcc_roi['merged'] = (x1,x2,y1,y2)
        self.lbl_rcc_roi.setText(f"ROI: x=[{x1:.0f},{x2:.0f}] y=[{y1:.0f},{y2:.0f}]")
        self.btn_rcc_roi.setChecked(False)

    # ══════════════════════════════════════════════════════════
    #  RCC — Merge
    # ══════════════════════════════════════════════════════════
    def _get_merged_data(self, use_photon_filter=True):
        xs,ys,zs,fs = [],[],[],[]
        lengths=[]; offsets=[]; offset=0
        for i, ds in enumerate(self.datasets):
            if ds.z_poly is None:
                lengths.append(0); offsets.append(0); continue
            if use_photon_filter: mask=self._combined_mask(i)
            else:
                mask=np.ones(ds.n,dtype=bool)
                zm=self._zfilt_mask[i]
                if zm is not None and len(zm)==ds.n: mask &= zm
                if ds.manual_delete is not None and len(ds.manual_delete)==ds.n:
                    mask &= ds.manual_delete
            n=int(mask.sum())
            if n==0: lengths.append(0); offsets.append(offset); continue
            x=ds.cur_x()[mask]; y=ds.cur_y()[mask]; z=ds.cur_z()[mask]
            f=ds.frame[mask].copy()
            f_min=f.min(); f_range=f.max()-f_min+1
            f=f-f_min+offset; offsets.append(offset); offset+=f_range
            xs.append(x); ys.append(y); zs.append(z); fs.append(f)
            lengths.append(n)
        if not xs: return None,None,None,None,[0]*3,[0]*3
        return (np.concatenate(fs),np.concatenate(xs),np.concatenate(ys),
                np.concatenate(zs),lengths,offsets)

    def _merge_and_show(self):
        use_phot=self.chk_rcc_phot_before.isChecked()
        frames,x,y,z,lengths,offsets=self._get_merged_data(use_phot)
        if frames is None or len(frames)==0:
            QMessageBox.warning(self,"No data","No data to merge."); return
        z_min=_fv(self.edit_zmin,0); z_max=_fv(self.edit_zmax,1200)
        pts=max(0.1,_fv(self.edit_pts,1))
        extra = self._collect_merged_extra(use_phot)
        self.panel_merged.update_plot(
            x,y,z,z_min,z_max,pts,
            title_extra=f"[{len(x):,} pts, {sum(1 for l in lengths if l>0)} DS]",
            extra_data=extra)
        self.tabs.setCurrentIndex(2)

    def _collect_merged_extra(self, use_phot):
        sxs, sys_, frs, nts, nds = [], [], [], [], []
        all_orig_indices = []; all_ds_indices = []
        any_ndata = False
        num_fovs_out = 3
        for i, ds in enumerate(self.datasets):
            if ds.z_poly is None: continue
            if use_phot: mask = self._combined_mask(i)
            else:
                mask = np.ones(ds.n, dtype=bool)
                zm = self._zfilt_mask[i]
                if zm is not None and len(zm) == ds.n: mask &= zm
                if ds.manual_delete is not None and len(ds.manual_delete)==ds.n:
                    mask &= ds.manual_delete
            n = int(mask.sum())
            if n == 0: continue
            sxs.append(ds.sigma_x[mask]); sys_.append(ds.sigma_y[mask])
            frs.append(ds.frame[mask])
            nts.append(ds.N_total[mask] if ds.N_total is not None else np.zeros(n))
            # Track original indices
            all_orig_indices.append(np.where(mask)[0])
            all_ds_indices.append(np.full(n, i, dtype=np.int32))
            if ds.N_data is not None:
                nds.append(ds.N_data[mask])
                any_ndata = True
                num_fovs_out = max(num_fovs_out, ds.num_fovs)
            else:
                nds.append(None)
        if not sxs: return {}
        merged_N = None
        if any_ndata:
            parts = []
            for nd_part in nds:
                if nd_part is None: continue
                if nd_part.shape[1] < num_fovs_out:
                    pad = np.zeros((len(nd_part), num_fovs_out - nd_part.shape[1]),
                                   dtype=np.float32)
                    parts.append(np.hstack([nd_part, pad]))
                else:
                    parts.append(nd_part[:, :num_fovs_out])
            if parts: merged_N = np.concatenate(parts)
        return {
            'sigma_x': np.concatenate(sxs), 'sigma_y': np.concatenate(sys_),
            'frame': np.concatenate(frs), 'N_total': np.concatenate(nts),
            'N_data': merged_N, 'num_fovs': num_fovs_out, '_ds_idx': 0,
            'orig_indices': np.concatenate(all_orig_indices) if all_orig_indices else None,
            'ds_indices': np.concatenate(all_ds_indices) if all_ds_indices else None,
        }

    # ══════════════════════════════════════════════════════════
    #  RCC — Run
    # ══════════════════════════════════════════════════════════
    def _run_rcc(self):
        tgt=self._current_rcc_target()
        window=max(2,int(_fv(self.edit_rcc_window,500)))
        pixel=max(1.0,_fv(self.edit_rcc_pixel,100.0))
        use_phot=self.chk_rcc_phot_before.isChecked()
        if tgt=='merged': self._run_rcc_merged(window,pixel,use_phot)
        else: self._run_rcc_single(tgt,window,pixel,use_phot)

    def _run_rcc_single(self, ds_idx, window, pixel, use_phot):
        ds=self.datasets[ds_idx]
        if ds.z_poly is None:
            QMessageBox.warning(self,"No data",f"DS{ds_idx+1} not loaded."); return
        if use_phot: mask=self._combined_mask(ds_idx)
        else:
            mask=np.ones(ds.n,dtype=bool)
            zm=self._zfilt_mask[ds_idx]
            if zm is not None and len(zm)==ds.n: mask &= zm
            if ds.manual_delete is not None and len(ds.manual_delete)==ds.n:
                mask &= ds.manual_delete
        x=ds.cur_x()[mask]; y=ds.cur_y()[mask]; frames=ds.frame[mask]
        if len(x)<20:
            QMessageBox.warning(self,"Too few",f"DS{ds_idx+1}: only {len(x)} pts."); return
        roi=self._rcc_roi.get(ds_idx)
        if roi is not None:
            x1,x2,y1,y2=roi
            roi_mask=(x>=x1)&(x<=x2)&(y>=y1)&(y<=y2)
        else: roi_mask=np.ones(len(x),dtype=bool)
        n_rcc=int(roi_mask.sum())
        if n_rcc<20:
            QMessageBox.warning(self,"Too few",f"Only {n_rcc} in ROI."); return
        self._rcc_running_target=ds_idx; self._rcc_running_use_phot=use_phot
        self.btn_run_rcc.setEnabled(False); self.btn_run_rcc.setText("Running…")
        self.lbl_rcc.setText(f"RCC on DS{ds_idx+1}: {n_rcc:,} mols…")
        self.rcc_worker=RCCWorker(frames[roi_mask],x[roi_mask],y[roi_mask],window,pixel)
        self.rcc_worker.progress.connect(lambda p: self.lbl_rcc.setText(f"RCC DS{ds_idx+1}… {p}%"))
        self.rcc_worker.finished.connect(self._on_rcc_done)
        self.rcc_worker.error.connect(self._on_rcc_error)
        self.rcc_worker.start()

    def _run_rcc_merged(self, window, pixel, use_phot):
        frames,x,y,z,lengths,offsets=self._get_merged_data(use_phot)
        if frames is None or len(frames)<20:
            QMessageBox.warning(self,"Too few","Not enough data for RCC."); return
        roi=self._rcc_roi.get('merged')
        if roi is not None:
            x1,x2,y1,y2=roi; roi_mask=(x>=x1)&(x<=x2)&(y>=y1)&(y<=y2)
        else: roi_mask=np.ones(len(x),dtype=bool)
        n_rcc=int(roi_mask.sum())
        if n_rcc<20:
            QMessageBox.warning(self,"Too few",f"Only {n_rcc} in ROI."); return
        self._rcc_running_target='merged'; self._rcc_running_use_phot=use_phot
        self._rcc_merge_info={'lengths':lengths,'offsets':offsets,'all_frames_full':frames}
        self.btn_run_rcc.setEnabled(False); self.btn_run_rcc.setText("Running…")
        self.lbl_rcc.setText(f"RCC Merged: {n_rcc:,} mols…")
        self.rcc_worker=RCCWorker(frames[roi_mask],x[roi_mask],y[roi_mask],window,pixel)
        self.rcc_worker.progress.connect(lambda p: self.lbl_rcc.setText(f"RCC Merged… {p}%"))
        self.rcc_worker.finished.connect(self._on_rcc_done)
        self.rcc_worker.error.connect(self._on_rcc_error)
        self.rcc_worker.start()

    def _on_rcc_done(self, drift_x, drift_y, all_frames):
        tgt=self._rcc_running_target
        self._rcc_drift[tgt]=(drift_x,drift_y,all_frames)
        self.btn_run_rcc.setEnabled(True); self.btn_run_rcc.setText("▶ Run RCC")
        self._update_rcc_ui()
        tgt_name=f"DS{tgt+1}" if isinstance(tgt,int) else "Merged"
        self.lbl_rcc.setText(
            f"{tgt_name} done. X: {drift_x.min():.1f}…{drift_x.max():.1f}  "
            f"Y: {drift_y.min():.1f}…{drift_y.max():.1f} nm\n"
            f"Click 'Apply correction' to update.")

    def _on_rcc_error(self, msg):
        self.btn_run_rcc.setEnabled(True); self.btn_run_rcc.setText("▶ Run RCC")
        QMessageBox.critical(self,"RCC error",msg)

    def _show_drift_curves(self):
        tgt=self._current_rcc_target()
        if tgt not in self._rcc_drift: return
        dx,dy,af=self._rcc_drift[tgt]
        tgt_name=f"DS{tgt+1}" if isinstance(tgt,int) else "Merged"
        dlg=DriftCurveDialog(af,dx,dy,title_extra=f"[{tgt_name}]",parent=self)
        dlg.exec_()

    # ══════════════════════════════════════════════════════════
    #  RCC — Apply + Undo
    # ══════════════════════════════════════════════════════════
    def _save_rcc_snapshot(self):
        snap = []
        for ds in self.datasets:
            snap.append((
                ds.x_corr.copy() if ds.x_corr is not None else None,
                ds.y_corr.copy() if ds.y_corr is not None else None,
                ds.rcc_count,
                ds.z_refit,
                ds._fiterror,
                ds._refit_mask,
            ))
        self._rcc_undo_stack.append(snap)

    def _apply_rcc(self):
        tgt=self._current_rcc_target()
        if tgt not in self._rcc_drift: return
        drift_x,drift_y,all_frames=self._rcc_drift[tgt]
        fmin=int(all_frames[0])

        self._save_rcc_snapshot()

        if isinstance(tgt, int):
            ds=self.datasets[tgt]
            if ds.z_poly is None: return
            f=ds.frame; fi=np.clip((f-f.min()).astype(int),0,len(drift_x)-1)
            base_x=ds.cur_x().copy(); base_y=ds.cur_y().copy()
            ds.x_corr=base_x-drift_x[fi]; ds.y_corr=base_y-drift_y[fi]
            ds.rcc_count+=1
            ds.z_refit=None; ds._fiterror=None; ds._refit_mask=None
            self.lbl_rcc.setText(
                f"DS{tgt+1}: correction applied (#{ds.rcc_count}).")
        else:
            if self._rcc_merge_info is None:
                QMessageBox.warning(self,"Error","No merge info."); return
            offsets=self._rcc_merge_info['offsets']
            for i, ds in enumerate(self.datasets):
                if ds.z_poly is None: continue
                f=ds.frame.copy(); f_min_ds=f.min()
                f_shifted_all=f-f_min_ds+offsets[i]
                fi=np.clip((f_shifted_all-fmin).astype(int),0,len(drift_x)-1)
                base_x=ds.cur_x().copy(); base_y=ds.cur_y().copy()
                ds.x_corr=base_x-drift_x[fi]; ds.y_corr=base_y-drift_y[fi]
                ds.rcc_count+=1
                ds.z_refit=None; ds._fiterror=None; ds._refit_mask=None
            self.lbl_rcc.setText("Merged correction applied to all DS.")

        del self._rcc_drift[tgt]
        self.combo_display.setCurrentIndex(1)
        self._update_rcc_ui(); self._update_display()
        self.statusBar().showMessage("RCC applied. Use Undo to revert if needed.")

    def _undo_rcc(self):
        if not self._rcc_undo_stack:
            QMessageBox.information(self,"Nothing","No RCC to undo."); return
        snap = self._rcc_undo_stack.pop()
        for i, ds in enumerate(self.datasets):
            prev_xc, prev_yc, prev_cnt, prev_zr, prev_fe, prev_rm = snap[i]
            ds.x_corr = prev_xc
            ds.y_corr = prev_yc
            ds.rcc_count = prev_cnt
            ds.z_refit = prev_zr
            ds._fiterror = prev_fe
            ds._refit_mask = prev_rm
        self._update_rcc_ui(); self._update_display()
        self.lbl_rcc.setText("Undone last RCC apply.")
        self.statusBar().showMessage(
            f"RCC undone. {len(self._rcc_undo_stack)} undo steps remaining.")

    def _reset_rcc(self):
        for ds in self.datasets:
            ds.x_corr=ds.y_corr=None; ds.z_refit=None; ds.rcc_count=0
        self._rcc_roi.clear(); self._rcc_drift.clear()
        self._rcc_merge_info=None; self._rcc_undo_stack.clear()
        self._update_rcc_ui(); self.lbl_rcc.setText("All RCC reset.")
        self.lbl_rcc_roi.setText("ROI: (all)")
        self.combo_display.setCurrentIndex(0); self._update_display()

    # ══════════════════════════════════════════════════════════
    #  Alignment
    # ══════════════════════════════════════════════════════════
    def _get_ds_cloud(self, idx):
        ds = self.datasets[idx]
        if ds.z_poly is None: return None, None, None
        mask = self._combined_mask(idx)
        x = ds.aligned_x()[mask]; y = ds.aligned_y()[mask]; z = ds.cur_z()[mask]
        return x, y, z

    def _auto_align(self):
        ref_idx = self.combo_align_ref.currentIndex()
        ds_ref = self.datasets[ref_idx]
        if ds_ref.z_poly is None:
            QMessageBox.warning(self,"No data",f"Reference DS{ref_idx+1} not loaded."); return

        pixel = max(5.0, _fv(self.edit_align_pixel, 50.0))
        mask_ref = self._combined_mask(ref_idx)
        xr = ds_ref.cur_x()[mask_ref]; yr = ds_ref.cur_y()[mask_ref]

        info_lines = [f"Reference: DS{ref_idx+1}"]
        for i, ds in enumerate(self.datasets):
            if i == ref_idx or ds.z_poly is None:
                ds.x_align = 0.0; ds.y_align = 0.0; continue
            mask_i = self._combined_mask(i)
            xi = ds.cur_x()[mask_i]; yi = ds.cur_y()[mask_i]
            if len(xi) < 10: continue
            try:
                dx, dy, ccv = align_two_clouds(xr, yr, xi, yi,
                                               pixel_size=pixel, upsample_factor=100)
                ds.x_align = -dx; ds.y_align = -dy
                info_lines.append(f"DS{i+1}: Δx={-dx:.1f}  Δy={-dy:.1f}  cc={ccv:.3f}")
            except Exception as e:
                info_lines.append(f"DS{i+1}: error — {e}")

        ds_ref.x_align = 0.0; ds_ref.y_align = 0.0

        self.lbl_align.setText("\n".join(info_lines))
        self.statusBar().showMessage("Auto-alignment done.")
        self._show_aligned()

    def _manual_align(self):
        ds_data = []
        ds_indices = []
        for i, ds in enumerate(self.datasets):
            if ds.z_poly is None: continue
            mask = self._combined_mask(i)
            x = ds.cur_x()[mask] + ds.x_align
            y = ds.cur_y()[mask] + ds.y_align
            z = ds.cur_z()[mask]
            ds_data.append((x, y, z, f"DS{i+1}"))
            ds_indices.append(i)

        if not ds_data:
            QMessageBox.warning(self,"No data","No datasets loaded."); return

        z_min = _fv(self.edit_zmin, 0); z_max = _fv(self.edit_zmax, 1200)
        dlg = ManualAlignDialog(ds_data, z_min, z_max, parent=self)

        def on_apply(offsets):
            for j, idx in enumerate(ds_indices):
                self.datasets[idx].x_align += offsets[j][0]
                self.datasets[idx].y_align += offsets[j][1]
            info = "  ".join(
                [f"DS{idx+1}:({self.datasets[idx].x_align:.1f},{self.datasets[idx].y_align:.1f})"
                 for idx in ds_indices])
            self.lbl_align.setText(f"Manual offsets: {info}")
            self.statusBar().showMessage("Manual alignment applied.")
            self._show_aligned()

        dlg.applied.connect(on_apply)
        dlg.exec_()

    def _show_aligned(self):
        all_x, all_y, all_z = [], [], []
        all_sx, all_sy, all_fr, all_nt, all_nd = [], [], [], [], []
        all_orig_indices = []; all_ds_indices = []
        any_ndata = False
        num_fovs_out = 3
        for i, ds in enumerate(self.datasets):
            if ds.z_poly is None: continue
            mask = self._combined_mask(i)
            n = int(mask.sum())
            if n == 0: continue
            all_x.append(ds.aligned_x()[mask])
            all_y.append(ds.aligned_y()[mask])
            all_z.append(ds.cur_z()[mask])
            all_sx.append(ds.sigma_x[mask])
            all_sy.append(ds.sigma_y[mask])
            all_fr.append(ds.frame[mask])
            all_nt.append(ds.N_total[mask] if ds.N_total is not None
                          else np.zeros(n))
            all_orig_indices.append(np.where(mask)[0])
            all_ds_indices.append(np.full(n, i, dtype=np.int32))
            if ds.N_data is not None:
                all_nd.append(ds.N_data[mask])
                any_ndata = True
                num_fovs_out = max(num_fovs_out, ds.num_fovs)
            else:
                all_nd.append(None)
        if not all_x:
            QMessageBox.warning(self,"No data","Nothing to show."); return
        x = np.concatenate(all_x); y = np.concatenate(all_y); z = np.concatenate(all_z)
        merged_N = None
        if any_ndata:
            parts = []
            for nd_part in all_nd:
                if nd_part is None: continue
                if nd_part.shape[1] < num_fovs_out:
                    pad = np.zeros((len(nd_part), num_fovs_out - nd_part.shape[1]),
                                   dtype=np.float32)
                    parts.append(np.hstack([nd_part, pad]))
                else:
                    parts.append(nd_part[:, :num_fovs_out])
            if parts: merged_N = np.concatenate(parts)
        extra = {
            'sigma_x': np.concatenate(all_sx), 'sigma_y': np.concatenate(all_sy),
            'frame': np.concatenate(all_fr), 'N_total': np.concatenate(all_nt),
            'N_data': merged_N, 'num_fovs': num_fovs_out, '_ds_idx': 0,
            'orig_indices': np.concatenate(all_orig_indices) if all_orig_indices else None,
            'ds_indices': np.concatenate(all_ds_indices) if all_ds_indices else None,
        }
        z_min = _fv(self.edit_zmin, 0); z_max = _fv(self.edit_zmax, 1200)
        pts = max(0.1, _fv(self.edit_pts, 1))
        self.panel_aligned.update_plot(
            x, y, z, z_min, z_max, pts,
            title_extra=f"[{len(x):,} pts aligned]",
            extra_data=extra)
        self.tabs.setCurrentIndex(3)

    def _reset_align(self):
        for ds in self.datasets:
            ds.x_align = 0.0; ds.y_align = 0.0
        self.lbl_align.setText("Alignment offsets reset to 0.")
        self._show_aligned()

    # ══════════════════════════════════════════════════════════
    #  Z-filter
    # ══════════════════════════════════════════════════════════
    def _apply_z_filter(self):
        for i, ds in enumerate(self.datasets):
            if ds.z_poly is None: self._zfilt_mask[i]=None; continue
            z=ds.z_poly; mask=np.ones(ds.n,dtype=bool)
            del_ranges=parse_range_list(self.edit_zdel[i].text())
            if del_ranges: mask &= ~in_any_range(z,del_ranges)
            self._zfilt_mask[i]=mask
        keep_ranges=parse_range_list(self.edit_zkeep.text())
        if keep_ranges:
            for i, ds in enumerate(self.datasets):
                if ds.z_poly is None or self._zfilt_mask[i] is None: continue
                self._zfilt_mask[i] |= in_any_range(ds.z_poly,keep_ranges)
        for i, ds in enumerate(self.datasets):
            if self._zfilt_mask[i] is not None:
                info = f"DS{i+1}: {int(self._zfilt_mask[i].sum()):,}/{ds.n:,}"
        self.lbl_zfilt.setText("  |  ".join(
            [f"DS{i+1}: {int(self._zfilt_mask[i].sum()):,}/{self.datasets[i].n:,}"
             for i in range(3) if self._zfilt_mask[i] is not None]))
        self._update_display()

    def _reset_z_filter(self):
        for i in range(3): self._zfilt_mask[i]=None
        self.lbl_zfilt.setText("Reset."); self._update_display()

    # ══════════════════════════════════════════════════════════
    #  Refit
    # ══════════════════════════════════════════════════════════
    def _get_angles(self, ds_idx):
        return [_fv(e,0) for e in self.edit_angles[ds_idx]]

    def _run_refit_all(self):
        if self.dll is None:
            QMessageBox.warning(self,"No refit backend","Load silm_lse_zrange.dll (or refit_z.dll) first."); return
        if not any(ds.z_poly is not None for ds in self.datasets):
            QMessageBox.warning(self,"No data","Load data first."); return
        n_starts=max(1,int(_fv(self.edit_nst,50)))
        iterations=max(1,int(_fv(self.edit_iter,200)))
        self._refit_queue=[i for i,ds in enumerate(self.datasets)
                           if ds.z_poly is not None and ds.N_data is not None]
        if not self._refit_queue:
            QMessageBox.warning(self,"Nothing","No datasets to refit."); return
        self._refit_shared=(n_starts,iterations)
        self.btn_refit_all.setEnabled(False); self.btn_refit_all.setText("Refitting…")
        self.lbl_refit.setText(f"Queue: DS {[q+1 for q in self._refit_queue]}")
        self._run_next_refit()

    def _run_next_refit(self):
        if not self._refit_queue:
            self.btn_refit_all.setEnabled(True)
            self.btn_refit_all.setText("Refit all 3 (CUDA)")
            self.lbl_refit.setText(self.lbl_refit.text()+"\nAll done.")
            self._update_refit_display(); return
        idx=self._refit_queue.pop(0); ds=self.datasets[idx]
        n_starts,iterations=self._refit_shared
        try:
            angles=self._get_angles(idx)[:ds.num_fovs]
            absrTE,anglerTE,zfact=compute_silm_params(
                angles,wavelength=_fv(self.edit_wl,639),n_med=_fv(self.edit_nmed,1.331),
                n_ox=_fv(self.edit_nox,1.456),n_si=_fv(self.edit_nsi,3.856),
                d_ox=_fv(self.edit_dox,481))
        except Exception as e:
            self.lbl_refit.setText(self.lbl_refit.text()+f"\nDS{idx+1}: optics error — {e}")
            self._run_next_refit(); return
        delta_sig=ds.sigma_x-ds.sigma_y; mask_active=self._combined_mask(idx)
        zmin_arr=np.full(ds.n,np.nan,dtype=np.float32)
        zmax_arr=np.full(ds.n,np.nan,dtype=np.float32); assigned=np.zeros(ds.n,dtype=bool)
        for j,(e_sl,e_sh,e_zl,e_zh) in enumerate(self.refit_edits[idx]):
            sig_lo=_fv(e_sl,-999); sig_hi=_fv(e_sh,999)
            z_lo=_fv(e_zl,0); z_hi=_fv(e_zh,1200)
            in_zone=(delta_sig>=sig_lo)&(delta_sig<=sig_hi)&mask_active
            zmin_arr[in_zone]=z_lo; zmax_arr[in_zone]=z_hi; assigned|=in_zone
        valid=assigned&np.isfinite(zmin_arr)&(zmax_arr>0); n_fit=int(valid.sum())
        if n_fit==0:
            self.lbl_refit.setText(self.lbl_refit.text()+f"\nDS{idx+1}: 0 pts (skipped)")
            self._run_next_refit(); return
        zmin_arr=np.maximum(zmin_arr[valid],0.0).astype(np.float32)
        zmax_arr=zmax_arr[valid].astype(np.float32); ds._refit_mask=valid
        self.lbl_refit.setText(self.lbl_refit.text()+f"\nDS{idx+1}: fitting {n_fit:,} pts…")
        self.worker=RefitWorker(self.dll,idx,ds.N_data[valid],absrTE,anglerTE,zfact,
                                zmin_arr,zmax_arr,n_starts,iterations)
        self.worker.finished.connect(self._on_refit_done)
        self.worker.error.connect(self._on_refit_error); self.worker.start()

    def _on_refit_done(self, ds_idx, fitresult, fiterror):
        ds=self.datasets[ds_idx]; ds.z_refit=fitresult[:,0].astype(np.float64)
        ds._fiterror=fiterror; n=len(ds.z_refit)
        crlb=float(np.mean(np.sqrt(np.abs(fiterror[:,1]))))
        self.lbl_refit.setText(self.lbl_refit.text()+
            f"\n  → {n:,} pts  z̄={ds.z_refit.mean():.1f}±{ds.z_refit.std():.1f}  CRLB={crlb:.1f}")
        self._run_next_refit()

    def _on_refit_error(self, msg):
        self.btn_refit_all.setEnabled(True); self.btn_refit_all.setText("Refit all 3 (CUDA)")
        QMessageBox.critical(self,"Refit error",msg)

    # ══════════════════════════════════════════════════════════
    #  Display
    # ══════════════════════════════════════════════════════════
    def _get_display_data(self, idx):
        ds=self.datasets[idx]
        if ds.z_poly is None: return None,None,None,"no data",None
        mode=self.combo_display.currentIndex()
        mask = self._combined_mask(idx)
        orig_indices = np.where(mask)[0]

        if mode==1 and ds.x_corr is not None:
            x=ds.x_corr; y=ds.y_corr; tag=f"RCC×{ds.rcc_count}"
        else: x=ds.x_nm; y=ds.y_nm; tag="orig"

        if mode==2 and ds.z_refit is not None and ds._refit_mask is not None:
            vm=ds._refit_mask & mask  # combine with manual_delete etc.
            vm_indices = np.where(vm)[0]
            x_out = x[vm]; y_out = y[vm]
            # z: use batch refit, but overlay manual z_override
            z_full = ds.z_poly.copy()
            z_full[ds._refit_mask] = ds.z_refit
            if ds.z_override is not None:
                omask = np.isfinite(ds.z_override)
                z_full[omask] = ds.z_override[omask]
            z_out = z_full[vm]
            tag = "refit"
            extra = {'sigma_x': ds.sigma_x[vm], 'sigma_y': ds.sigma_y[vm],
                     'frame': ds.frame[vm],
                     'N_total': ds.N_total[vm] if ds.N_total is not None else None,
                     'N_data': ds.N_data[vm] if ds.N_data is not None else None,
                     'num_fovs': ds.num_fovs, '_ds_idx': idx,
                     'orig_indices': vm_indices,
                     'ds_indices': np.full(int(vm.sum()), idx, dtype=np.int32)}
            return x_out, y_out, z_out, tag, extra

        # Use effective z (z_poly + z_override)
        z = ds.cur_z()
        extra = {'sigma_x': ds.sigma_x[mask], 'sigma_y': ds.sigma_y[mask],
                 'frame': ds.frame[mask],
                 'N_total': ds.N_total[mask] if ds.N_total is not None else None,
                 'N_data': ds.N_data[mask] if ds.N_data is not None else None,
                 'num_fovs': ds.num_fovs, '_ds_idx': idx,
                 'orig_indices': orig_indices,
                 'ds_indices': np.full(int(mask.sum()), idx, dtype=np.int32)}
        return x[mask], y[mask], z[mask], tag, extra

    def _get_optics_defaults(self, ds_idx=0):
        angles = self._get_angles(ds_idx) if ds_idx < 3 else [5, 23, 32, 38]
        return {
            'angles': angles,
            'wavelength': _fv(self.edit_wl, 639),
            'n_med': _fv(self.edit_nmed, 1.331),
            'n_ox': _fv(self.edit_nox, 1.456),
            'n_si': _fv(self.edit_nsi, 3.856),
            'd_ox': _fv(self.edit_dox, 481),
            'n_starts': max(1, int(_fv(self.edit_nst, 50))),
            'iterations': max(1, int(_fv(self.edit_iter, 200))),
            'z_fit_min': _fv(self.edit_zmin, 0),
            'z_fit_max': _fv(self.edit_zmax, 1200),
        }

    def _update_display(self):
        z_min=_fv(self.edit_zmin,0); z_max=_fv(self.edit_zmax,1200)
        pts=max(0.1,_fv(self.edit_pts,1))
        for i in range(3):
            x,y,z,tag,extra=self._get_display_data(i)
            if x is None: self.panels_src[i]._draw_empty()
            else:
                self.panels_src[i].update_plot(x,y,z,z_min,z_max,pts,
                    title_extra=f"[{len(z):,} {tag}]",
                    extra_data=extra)
        self._update_refit_display()

    def _update_refit_display(self):
        z_min=_fv(self.edit_zmin,0); z_max=_fv(self.edit_zmax,1200)
        pts=max(0.1,_fv(self.edit_pts,1))
        for i in range(3):
            ds=self.datasets[i]
            if ds.z_refit is None or ds._refit_mask is None:
                self.panels_refit[i]._draw_empty(); continue
            vm=ds._refit_mask & self._combined_mask(i)
            vm_indices = np.where(vm)[0]
            if ds.x_corr is not None: x=ds.x_corr[vm]; y=ds.y_corr[vm]
            else: x=ds.x_nm[vm]; y=ds.y_nm[vm]
            # Effective z for refit display
            z_full = ds.z_poly.copy()
            z_full[ds._refit_mask] = ds.z_refit
            if ds.z_override is not None:
                omask = np.isfinite(ds.z_override)
                z_full[omask] = ds.z_override[omask]
            z_out = z_full[vm]
            extra = {'sigma_x': ds.sigma_x[vm], 'sigma_y': ds.sigma_y[vm],
                     'frame': ds.frame[vm],
                     'N_total': ds.N_total[vm] if ds.N_total is not None else None,
                     'N_data': ds.N_data[vm] if ds.N_data is not None else None,
                     'num_fovs': ds.num_fovs, '_ds_idx': i,
                     'orig_indices': vm_indices,
                     'ds_indices': np.full(int(vm.sum()), i, dtype=np.int32)}
            self.panels_refit[i].update_plot(x, y, z_out, z_min, z_max, pts,
                title_extra=f"[{len(z_out):,} refit]",
                extra_data=extra)

    # ══════════════════════════════════════════════════════════
    #  Cross-section toggle
    # ══════════════════════════════════════════════════════════
    def _sync_half_width(self):
        hw=max(1.0,_fv(self.edit_half_w,500.0))
        for p in self.panels_src+self.panels_refit+[self.panel_merged,self.panel_aligned]:
            p.set_half_width(hw)

    def _toggle_sel_src(self, on):
        self.btn_sel_src.setText("Disable Source select" if on else "Enable on Source plots")
        hw = max(1, _fv(self.edit_half_w, 500))
        for p in self.panels_src: p.set_half_width(hw); p.enable_selector(on)

    def _toggle_sel_refit(self, on):
        self.btn_sel_ref.setText("Disable Refit select" if on else "Enable on Refit plots")
        hw = max(1, _fv(self.edit_half_w, 500))
        for p in self.panels_refit: p.set_half_width(hw); p.enable_selector(on)

    def _toggle_sel_merged(self, on):
        self.btn_sel_merged.setText("Disable Merged select" if on else "Enable on Merged plot")
        self.panel_merged.set_half_width(max(1, _fv(self.edit_half_w, 500)))
        self.panel_merged.enable_selector(on)

    def _toggle_sel_aligned(self, on):
        self.btn_sel_aligned.setText("Disable Aligned select" if on else "Enable on Aligned plot")
        self.panel_aligned.set_half_width(max(1, _fv(self.edit_half_w, 500)))
        self.panel_aligned.enable_selector(on)

    # ══════════════════════════════════════════════════════════
    #  Save — comprehensive with all original fields
    # ══════════════════════════════════════════════════════════
    def _save_results(self):
        loaded_ds = [(i, ds) for i, ds in enumerate(self.datasets)
                     if ds.z_poly is not None]
        if not loaded_ds:
            QMessageBox.warning(self,"Nothing","No data to save."); return
        dirpath = QFileDialog.getExistingDirectory(
            self,"Select output folder",
            os.path.dirname(self.datasets[0].path or "."))
        if not dirpath: return
        saved = []
        merged_parts = []

        for i, ds in loaded_ds:
            mask = self._combined_mask(i)  # includes photon, zfilt, manual_delete
            n_out = int(mask.sum())
            if n_out == 0: continue

            # Compute effective z: z_poly → batch refit overlay → z_override overlay
            z_eff = ds.effective_z()

            # Corrected XY (with RCC + alignment)
            use_corr = ds.x_corr is not None
            x_out = ds.aligned_x()[mask]
            y_out = ds.aligned_y()[mask]

            out = {}

            # ── Copy ALL fields from raw_dict ──
            # This ensures we don't lose any original columns (bg, etc.)
            raw = ds.raw_dict
            if raw is not None:
                if isinstance(raw, dict):
                    raw_keys = list(raw.keys())
                elif hasattr(raw, 'dtype') and raw.dtype.names:
                    raw_keys = list(raw.dtype.names)
                else:
                    raw_keys = []
                for k in raw_keys:
                    try:
                        arr = np.asarray(raw[k]).ravel()
                        if len(arr) >= ds.n:
                            arr = arr[:ds.n]  # truncate to matched length
                            out[k] = arr[mask]
                    except:
                        pass

            # ── Override with corrected values ──
            out['x_nm'] = x_out
            out['y_nm'] = y_out
            out['z_nm'] = z_eff[mask]
            out['z_orig_nm'] = ds.z_poly[mask]
            out['sigma_x_nm'] = ds.sigma_x[mask]
            out['sigma_y_nm'] = ds.sigma_y[mask]
            out['frame'] = ds.frame[mask]
            if ds.N_total is not None:
                out['N_total'] = ds.N_total[mask]
            if ds.N_data is not None:
                for j in range(ds.num_fovs):
                    out[f'N{j+1}_corr'] = ds.N_data[mask, j]

            # ── Metadata ──
            out['has_rcc'] = use_corr
            out['rcc_iterations'] = ds.rcc_count
            out['align_offset_x'] = ds.x_align
            out['align_offset_y'] = ds.y_align
            out['angles_deg'] = self._get_angles(i)
            if ds.z_override is not None:
                ovr = ds.z_override[mask]
                n_overridden = int(np.isfinite(ovr).sum())
                out['n_z_overridden'] = n_overridden
                out['z_override_mask'] = np.isfinite(ovr)
            n_deleted = int((~ds.manual_delete).sum()) if ds.manual_delete is not None else 0
            out['n_manually_deleted'] = n_deleted

            # Batch refit info
            has_refit = ds.z_refit is not None and ds._refit_mask is not None
            out['has_batch_refit'] = has_refit
            if has_refit and ds._fiterror is not None:
                rm = ds._refit_mask
                for ci, ck in enumerate(['lse_residual', 'crlb_var_z_nm2']):
                    ef = np.full(ds.n, np.nan)
                    ef[rm] = ds._fiterror[:, ci]
                    out[ck] = ef[mask]
                out['crlb_z_nm'] = np.sqrt(np.abs(
                    out.get('crlb_var_z_nm2', np.zeros(n_out))))

            fname = f"ds{i+1}_corrected.npy"
            np.save(os.path.join(dirpath, fname), out)
            saved.append(fname)

            # Collect for merged save
            merged_parts.append({
                'x_nm': x_out, 'y_nm': y_out,
                'z_nm': z_eff[mask], 'z_orig_nm': ds.z_poly[mask],
                'sigma_x_nm': ds.sigma_x[mask],
                'sigma_y_nm': ds.sigma_y[mask],
                'frame': ds.frame[mask],
                'N_total': ds.N_total[mask] if ds.N_total is not None
                           else np.zeros(n_out),
                'ds_index': np.full(n_out, i, dtype=np.int32),
            })

        # ── Save merged / aligned ──
        if merged_parts:
            all_arrs = {k: [] for k in merged_parts[0]}
            offset = 0
            for part in merged_parts:
                n = len(part['x_nm'])
                if n == 0: continue
                for k in all_arrs:
                    if k == 'frame':
                        f = part['frame'].copy()
                        f = f - f.min() + offset
                        offset += f.max() - f.min() + 1
                        all_arrs[k].append(f)
                    else:
                        all_arrs[k].append(part[k])
            merged = {k: np.concatenate(v) for k, v in all_arrs.items() if v}
            np.save(os.path.join(dirpath, "merged_aligned_all.npy"), merged)
            saved.append("merged_aligned_all.npy")

        self.lbl_save.setText(
            f"Saved {len(saved)} files:\n" + "\n".join(saved))
        self.statusBar().showMessage(
            f"Saved {len(saved)} files to {dirpath}")


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    pal = app.palette()
    pal.setColor(pal.Window,          QColor(245,245,248))
    pal.setColor(pal.WindowText,      QColor(20,20,20))
    pal.setColor(pal.Base,            QColor(255,255,255))
    pal.setColor(pal.AlternateBase,   QColor(235,235,240))
    pal.setColor(pal.Button,          QColor(230,230,235))
    pal.setColor(pal.ButtonText,      QColor(20,20,20))
    pal.setColor(pal.Highlight,       QColor(21,101,192))
    pal.setColor(pal.HighlightedText, QColor(255,255,255))
    app.setPalette(pal)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
