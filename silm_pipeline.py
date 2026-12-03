"""
silm_pipeline.py  (3/4 FOV Compatible)
=========================================
Integrated pipeline: Detection results → Gaussian MLE fitting → Per-FOV photon fitting → SiLM z-axis localization

★ Auto-detects rois_fov4.npy existence, compatible with 3 or 4 FOVs
★ CUDA DLL (silm_lse_zrange.dll) sz_angle parameter natively supports any number of channels,
  no recompilation needed.
★ ROI sum mode — N = sum(patch - min(patch)), toggleable in parameter dialog
★ NEW: configurable number of z multi-start points (n_z_starts)
       n_z_starts >= 2  -> uniformly spread N initial z values in [zmin, zmax],
                           run LM from each, keep the global best (Poisson MLE NLL).
       n_z_starts == 0  -> "no spreading": single LM fit from the midpoint of
                           [zmin, zmax].
       n_z_starts == 1  -> identical to 0 (single fit at midpoint).
       Configurable via GUI ("z N-Starts (0=single fit)") or CLI (--n_z_starts).
★ ROI loading: only .npy files are loaded (rois_fov1.npy, rois_fov2.npy, ...).

DLL list (built from CUDA sources in GPU_fit/ subdirectory):
  silm_gauss_fit.dll   — 2D Gaussian MLE  (x, y, σx, σy, N, bg)
  gaussfit_Nbg.dll     — Fixed position, fit N/bg
  silm_lse_zrange.dll  — SiLM LSE z fitting (NEW signature: trailing
                          int n_z_starts argument)

Usage:
  python silm_pipeline.py
  python silm_pipeline.py --gauss_dll GPU_fit/silm_gauss_fit.dll
                               --nbg_dll   GPU_fit/gaussfit_Nbg.dll
                               --silm_dll  GPU_fit/silm_lse_zrange.dll
                               --roi_sum                  # Enable ROI sum mode
                               --n_z_starts 0             # No spreading, single fit
                               --n_z_starts 100           # Spread 100 starts (default)
"""
# Author: LI Hangfeng



import argparse
import ctypes
from ctypes import POINTER, c_float, c_int, c_size_t, c_uint
import csv
import glob
import math
import os
import sys
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ╔══════════════════════════════════════════════════════════════╗
# ║  Step 0 — CUDA Path Search & Safe DLL Loading              ║
# ╚══════════════════════════════════════════════════════════════╝

def setup_cuda_search_paths(dll_path: str = ""):
    dirs_to_add = set()
    if dll_path:
        dirs_to_add.add(os.path.dirname(os.path.abspath(dll_path)))
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_key, "")
        if root:
            bin_dir = os.path.join(root, "bin")
            if os.path.isdir(bin_dir):
                dirs_to_add.add(bin_dir)
    if sys.platform == "win32":
        for pf in [r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
                   r"C:\Program Files (x86)\NVIDIA GPU Computing Toolkit\CUDA"]:
            if os.path.isdir(pf):
                for ver in sorted(os.listdir(pf), reverse=True):
                    bin_dir = os.path.join(pf, ver, "bin")
                    if os.path.isdir(bin_dir):
                        dirs_to_add.add(bin_dir)
                        break
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if glob.glob(os.path.join(p, "cudart64_*.dll")):
            dirs_to_add.add(p)
    added = []
    for d in dirs_to_add:
        if not d or not os.path.isdir(d):
            continue
        try:
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
            else:
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            added.append(d)
        except OSError:
            pass
    return added


def load_dll_safe(dll_path: str, label: str) -> ctypes.CDLL:
    dll_path = os.path.abspath(dll_path)
    if not os.path.isfile(dll_path):
        print(f"\n[Error] Cannot find {label}: {dll_path}")
        sys.exit(1)
    cuda_dirs = setup_cuda_search_paths(dll_path)
    if cuda_dirs:
        print(f"  [CUDA] Search path: {cuda_dirs[0]}")
    try:
        lib = ctypes.CDLL(dll_path)
        print(f"  [{label}] Loaded: {os.path.basename(dll_path)}")
        return lib
    except OSError as e:
        print(f"\n[Error] Failed to load {label}: {e}")
        print("  1. Confirm CUDA Toolkit is installed (cudart64_*.dll in PATH)")
        print("  2. Confirm DLL and Python are both 64-bit")
        print("  3. Confirm GPU sm_xx architecture matches compilation")
        sys.exit(1)


_FP = POINTER(c_float)

def _ptr(arr: np.ndarray) -> _FP:
    return np.ascontiguousarray(arr, np.float32).ctypes.data_as(_FP)


# Common CUDA error codes → human-readable fix instructions
_CUDA_ERRORS = {
    2:  "cudaErrorMemoryAllocation — GPU out of memory. Try smaller batch or close other GPU apps.",
    35: "cudaErrorInsufficientDriver — GPU driver is too old for this CUDA version.\n"
        "         Fix: Update your NVIDIA driver at https://www.nvidia.com/drivers\n"
        "         Or: Recompile the DLLs on THIS machine with its own CUDA Toolkit.",
    46: "cudaErrorDeviceAlreadyInUse — GPU is locked by another process.",
    71: "cudaErrorLaunchFailure — GPU kernel crashed. Possible hardware issue or bad data.",
    98: "cudaErrorInvalidDevice — No compatible GPU found.",
    100:"cudaErrorNoDevice — No CUDA-capable GPU detected.",
    101:"cudaErrorDeviceUninitialized — CUDA driver not initialized.",
    999:"cudaErrorUnknown — Unknown CUDA error.",
}

def _cuda_check(ret, func_name):
    """Raise informative error if CUDA function returned non-zero."""
    if ret == 0:
        return
    msg = _CUDA_ERRORS.get(ret, f"CUDA error (code {ret})")
    raise RuntimeError(
        f"{func_name} failed with error code {ret}:\n"
        f"         {msg}"
    )


# ╔══════════════════════════════════════════════════════════════╗
# ║  DLL Wrapper 1: silm_gauss_fit.dll                         ║
# ╚══════════════════════════════════════════════════════════════╝

class GaussFitterDLL:
    """2D Gaussian MLE, 6 params: x, y, N, bg, σx, σy"""

    def __init__(self, dll_path: str):
        self._use_wrapper = False
        try:
            dll_dir = os.path.dirname(os.path.abspath(dll_path))
            if dll_dir not in sys.path:
                sys.path.insert(0, dll_dir)
            from silm_gauss_fit import GaussFitter as _GF
            self._wrapper = _GF(dll_path=dll_path)
            self._use_wrapper = True
            print(f"  [GaussFitter] Python wrapper loaded successfully")
            return
        except Exception as e:
            print(f"  [GaussFitter] Wrapper unavailable ({e}), using direct ctypes ...")

        lib = load_dll_safe(dll_path, "silm_gauss_fit.dll")
        self._fit_func = lib.gaussfit_mle_sigmaxy
        self._fit_func.restype = c_int
        self._fit_func.argtypes = [
            _FP, _FP, _FP, c_int, c_int, c_float, c_int,
        ]

    def fit(self, stack, psf_sigma=1.3, iterations=200):
        if self._use_wrapper:
            r = self._wrapper.fit(stack, psf_sigma=psf_sigma,
                                  iterations=iterations)
            return {
                "x": r.x, "y": r.y, "N": r.N, "bg": r.bg,
                "sigma_x": r.sigma_x, "sigma_y": r.sigma_y,
                "logL": r.log_likelihood,
                "crlb_x": r.crlb_x, "crlb_y": r.crlb_y,
                "crlb_N": r.crlb_N, "crlb_bg": r.crlb_bg,
                "crlb_sx": r.crlb_sx, "crlb_sy": r.crlb_sy,
            }
        stack = np.asarray(stack, np.float32)
        if stack.ndim == 2:
            stack = stack[np.newaxis]
        n, sz, _ = stack.shape
        fit_out = np.zeros((n, 6), np.float32)
        err_out = np.zeros((n, 7), np.float32)
        ret = self._fit_func(
            _ptr(stack), _ptr(fit_out), _ptr(err_out),
            c_int(n), c_int(sz), c_float(psf_sigma), c_int(iterations))
        _cuda_check(ret, "gaussfit_mle_sigmaxy")
        return {
            "x": fit_out[:, 0], "y": fit_out[:, 1],
            "N": fit_out[:, 2], "bg": fit_out[:, 3],
            "sigma_x": fit_out[:, 4], "sigma_y": fit_out[:, 5],
            "logL": err_out[:, 0],
            "crlb_x": err_out[:, 1], "crlb_y": err_out[:, 2],
            "crlb_N": err_out[:, 3], "crlb_bg": err_out[:, 4],
            "crlb_sx": err_out[:, 5], "crlb_sy": err_out[:, 6],
        }


# ╔══════════════════════════════════════════════════════════════╗
# ║  DLL Wrapper 2: gaussfit_Nbg.dll                           ║
# ╚══════════════════════════════════════════════════════════════╝

class NbgFitterDLL:
    """Fixed x, y, σx, σy; fit N and bg"""

    def __init__(self, dll_path: str):
        lib = load_dll_safe(dll_path, "gaussfit_Nbg.dll")
        lib.fit_Nbg_cuda.restype = c_int
        lib.fit_Nbg_cuda.argtypes = [
            _FP, _FP, _FP, _FP, _FP,
            c_int, c_int, c_int, c_int,
            _FP, _FP, _FP, _FP, _FP,
        ]
        self._lib = lib

    def fit(self, patches, x, y, sx, sy, iterations=200):
        n, H, W = patches.shape
        N_f    = np.zeros(n, np.float32)
        bg_f   = np.zeros(n, np.float32)
        crlb_N = np.zeros(n, np.float32)
        crlb_bg= np.zeros(n, np.float32)
        llr    = np.zeros(n, np.float32)
        ret = self._lib.fit_Nbg_cuda(
            _ptr(np.ascontiguousarray(patches, np.float32)),
            _ptr(np.ascontiguousarray(x,  np.float32)),
            _ptr(np.ascontiguousarray(y,  np.float32)),
            _ptr(np.ascontiguousarray(sx, np.float32)),
            _ptr(np.ascontiguousarray(sy, np.float32)),
            c_int(n), c_int(H), c_int(W), c_int(iterations),
            _ptr(N_f), _ptr(bg_f), _ptr(crlb_N), _ptr(crlb_bg), _ptr(llr))
        _cuda_check(ret, "fit_Nbg_cuda")
        return {"N": N_f, "bg": bg_f,
                "crlb_N": crlb_N, "crlb_bg": crlb_bg, "llr": llr}


# ╔══════════════════════════════════════════════════════════════╗
# ║  DLL Wrapper 3: silm_lse_zrange.dll                        ║
# ╠══════════════════════════════════════════════════════════════╣
# ║  CUDA kernel uses sz_angle as channel count,               ║
# ║  natively supports 3, 4, or any number of angles.          ║
# ╚══════════════════════════════════════════════════════════════╝

class SiLMZFitterDLL:
    """
    Wrapper for silm_lse_zrange.dll (Poisson MLE + Levenberg-Marquardt)

    fitresult_z_L: (n, 2)  [z_nm, A_scale]
    fiterror_z_L:  (n, 3)  [residual, CRLB_var_z, CRLB_var_I]

    n_z_starts (NEW):
        Number of multi-start points uniformly distributed in [zmin, zmax].
          n_z_starts >= 2 : run LM from each start, keep the global best
                            (Poisson MLE NLL) — global optimum search.
          n_z_starts == 0 or 1 : "no spreading" — a single LM fit from the
                            midpoint of [zmin, zmax].
        Default: 100  (matches the previous hard-coded N_DENSE_STARTS).
    """

    def __init__(self, dll_path: str, iterations: int = 100, fit_mode: int = 1,
                 n_z_starts: int = 100):
        lib = load_dll_safe(dll_path, "silm_lse_zrange.dll")
        self._lib = lib
        self.iterations = int(iterations)
        self.fit_mode   = int(fit_mode)
        self.n_z_starts = int(n_z_starts)

        # GPU connectivity test
        lib.addone.restype  = None
        lib.addone.argtypes = [POINTER(c_uint), c_int]
        test_arr = (c_uint * 3)(5, 2, 26)
        lib.addone(test_arr, c_int(2))
        if test_arr[2] != 27:
            print(f"  [Warning] addone GPU test abnormal: arr[2]={test_arr[2]} (expected 27)")
        else:
            print(f"  [silm_lse_zrange] GPU test passed (arr[2]={test_arr[2]})")

        lib.pysilmfitz.restype  = None
        lib.pysilmfitz.argtypes = [
            _FP, _FP, _FP, _FP,
            c_size_t, c_size_t, c_size_t,
            _FP, _FP, c_size_t,
            POINTER(c_int), _FP,
            c_int,                          # NEW: n_z_starts
        ]

        # Friendly mode banner
        if self.n_z_starts <= 1:
            print(f"  [silm_lse_zrange] z init mode: SINGLE fit "
                  f"(n_z_starts={self.n_z_starts}, start = midpoint of [zmin, zmax])")
        else:
            print(f"  [silm_lse_zrange] z init mode: MULTI-START global search "
                  f"(n_z_starts={self.n_z_starts} uniformly spread in [zmin, zmax])")

    def fit(self, Fsimarr, anglerTE, absrTE, zfact, zmin: float, zmax: float):
        """
        Parameters:
            Fsimarr  : (n, M) float32 — Photon counts per angle (M=3 or 4)
            anglerTE : (M,)   float32 — arg(rTE) [rad]
            absrTE   : (M,)   float32 — |rTE|
            zfact    : (M,)   float32 — 4πn cosθ/λ [rad/nm]
            zmin, zmax       float   — Fitting range [nm]

        Returns:
            fitresult_z_L : (n, 2) — [z_nm, I_photons]
            fiterror_z_L  : (n, 3) — [residual, CRLB_var_z(nm²), CRLB_var_I]
        """
        n_real, sz_angle = Fsimarr.shape
        if n_real == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32)

        # Pad to a multiple of the CUDA block size (128).  DLLs built from
        # older source had no bounds check in the kernel, so the last block
        # read/wrote past the end of the arrays.  Padding with copies of the
        # first spot keeps every thread in bounds; extra rows are dropped.
        BLOCK = 128
        pad = (-n_real) % BLOCK
        if pad:
            Fsimarr = np.concatenate(
                [Fsimarr, np.repeat(Fsimarr[:1], pad, axis=0)], axis=0)
        sz_mea = n_real + pad

        interval = float((zmax - zmin) / (math.pi + 3.0))
        zrange   = np.array([
            int(np.floor(zmin / interval)),
            int(np.ceil(zmax  / interval))
        ], dtype=np.int32)

        zrange_p   = zrange.ctypes.data_as(POINTER(c_int))
        interval_a = np.array([interval], dtype=np.float32)
        interval_p = interval_a.ctypes.data_as(_FP)

        Fsimarr_c  = np.ascontiguousarray(Fsimarr,  np.float32)
        absrTE_c   = np.ascontiguousarray(absrTE,   np.float32)
        anglerTE_c = np.ascontiguousarray(anglerTE, np.float32)
        zfact_c    = np.ascontiguousarray(zfact,    np.float32)

        fitresult_z = np.zeros(sz_mea * 2, np.float32)
        fiterror_z  = np.zeros(sz_mea * 3, np.float32)

        self._lib.pysilmfitz(
            _ptr(Fsimarr_c),
            _ptr(absrTE_c),
            _ptr(anglerTE_c),
            _ptr(zfact_c),
            c_size_t(sz_mea),
            c_size_t(sz_angle),
            c_size_t(self.iterations),
            _ptr(fitresult_z),
            _ptr(fiterror_z),
            c_size_t(self.fit_mode),
            zrange_p,
            interval_p,
            c_int(self.n_z_starts),         # NEW
        )

        return (fitresult_z.reshape(sz_mea, 2)[:n_real],
                fiterror_z.reshape(sz_mea, 3)[:n_real])


# ╔══════════════════════════════════════════════════════════════╗
# ║  SiLM Optical Parameters                                   ║
# ╚══════════════════════════════════════════════════════════════╝

def compute_silm_optics(thetalist_deg, wavelength_nm, thickness_nm):
    """
    Returns absrTE, anglerTE, zfact — all float32 ndarray, shape (M,)
    M = len(thetalist_deg), supports 3, 4, or any number of angles.
    """
    lam  = wavelength_nm * 1e-9
    d_ox = thickness_nm  * 1e-9
    wl   = wavelength_nm

    if   abs(wl - 639.0) < 5: n, n_ox, n_si = 1.331, 1.456, 3.856
    elif abs(wl - 488.0) < 5: n, n_ox, n_si = 1.331, 1.463, 4.367
    elif abs(wl - 561.0) < 5: n, n_ox, n_si = 1.331, 1.459, 4.049
    else:
        n, n_ox, n_si = 1.331, 1.456, 3.856
        print(f"  [Warning] Wavelength {wl}nm using default refractive indices")

    k_ox = 2 * math.pi * n_ox / lam
    M = len(thetalist_deg)

    absrTE   = np.zeros(M, np.float32)
    anglerTE = np.zeros(M, np.float32)
    zfact    = np.zeros(M, np.float32)

    for i, th_deg in enumerate(thetalist_deg):
        th = th_deg / 180.0 * math.pi
        sin_ox = n * np.sin(th) / n_ox
        sin_si = n * np.sin(th) / n_si
        cos_th = np.sqrt(1 - np.sin(th)**2 + 0j)
        cos_ox = np.sqrt(1 - sin_ox**2 + 0j)
        cos_si = np.sqrt(1 - sin_si**2 + 0j)

        p0, p1, p2 = n_si*cos_si, n_ox*cos_ox, n*cos_th
        ph_ox = k_ox * d_ox * cos_ox
        M11 = np.cos(ph_ox);  M22 = M11
        M12 = -1j / p1 * np.sin(ph_ox)
        M21 = -1j * p1 * np.sin(ph_ox)

        num = (M11 + p0*M12)*p2 - (M21 + M22*p0)
        den = (M11 + M12*p0)*p2 + (M21 + M22*p0)
        r_TE = num / den

        absrTE[i]   = float(abs(r_TE))
        anglerTE[i] = float(np.angle(r_TE))
        zfact[i]    = float((4*math.pi/lam * n * math.cos(th) * 1e-9).real)

    return absrTE, anglerTE, zfact


# ╔══════════════════════════════════════════════════════════════╗
# ║  ROI Sum Mode: N = sum(patch - min(patch))                 ║
# ╚══════════════════════════════════════════════════════════════╝

def compute_N_by_roi_sum(patches):
    """
    For each ROI patch, subtract the minimum value then sum, as photon count N.
    Background estimated as patch minimum × pixel count.

    Parameters:
        patches : (n, H, W) float32 — ROI patches

    Returns:
        N  : (n,) float32 — Photon count
        bg : (n,) float32 — Estimated background (= min × H × W)
    """
    n, H, W = patches.shape
    # Minimum value of each patch
    patch_min = patches.reshape(n, -1).min(axis=1)       # (n,)
    # Sum after subtracting minimum
    N  = (patches.reshape(n, -1) - patch_min[:, None]).sum(axis=1)  # (n,)
    bg = patch_min * (H * W)
    return N.astype(np.float32), bg.astype(np.float32)


# ╔══════════════════════════════════════════════════════════════╗
# ║  GUI Dialogs                                                ║
# ╚══════════════════════════════════════════════════════════════╝

def _tk_root():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return root


def select_folder(title="Select folder"):
    from tkinter import filedialog
    root = _tk_root()
    folder = filedialog.askdirectory(title=title, parent=root)
    root.destroy()
    return folder


def get_silm_parameters(num_fovs=3):
    """
    Pop up parameter dialog, dynamically generating angle and beta fields based on num_fovs.
    New: ROI sum mode checkbox
    """
    import tkinter as tk
    from tkinter import messagebox

    # Dynamically build defaults
    defaults = {}
    angle_defaults = ["16.0", "36.0", "48.0", "56.0"]
    for i in range(num_fovs):
        defaults[f"Angle{i+1} (°)"] = angle_defaults[i] if i < len(angle_defaults) else "0.0"
    defaults["Oxide Thickness (nm)"] = "481.0"
    defaults["Wavelength (nm)"] = "639.0"
    defaults["Pixel Size (nm)"] = "133.33"
    defaults["z Min (nm)"] = "0.0"
    defaults["z Max (nm)"] = "250.0"
    defaults["z N-Starts (0=single fit)"] = "100"
    defaults["LM Iterations"] = "100"
    defaults["PSF Sigma Initial Guess"] = "1.3"
    defaults["Gauss Iterations"] = "200"
    for i in range(num_fovs):
        defaults[f"beta{i+1} (FOV{i+1}correction)"] = "1.0"

    result = {}
    confirmed = [False]

    win = tk.Tk()
    win.title(f"SiLM + Gaussian Fit Parameters ({num_fovs} FOV)")
    win.resizable(True, True)
    win.attributes("-topmost", True)
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    scale = min(sw / 1920, sh / 1080, 1.0)
    # +1 row for checkbox
    n_rows = len(defaults) + 4
    ww = int(440 * scale)
    wh = int(min(40 * n_rows + 80, 760) * scale)
    win.geometry(f"{ww}x{wh}+{(sw-ww)//2}+{(sh-wh)//2}")

    frame = tk.Frame(win, padx=15, pady=10)
    frame.pack(fill="both", expand=True)
    tk.Label(frame, text=f"SiLM & Gaussian Fit Parameter Settings ({num_fovs} FOV)",
             font=("Arial", 13, "bold")).grid(
        row=0, column=0, columnspan=2, pady=(0, 12))

    entries = {}
    for i, (label, default) in enumerate(defaults.items()):
        tk.Label(frame, text=label + ":", anchor="e", width=24).grid(
            row=i+1, column=0, padx=5, pady=2, sticky="e")
        var = tk.StringVar(value=default)
        tk.Entry(frame, textvariable=var, width=14).grid(
            row=i+1, column=1, padx=5, pady=2)
        entries[label] = var

    # ── ROI Sum Mode Checkbox ──────────────────────────────────────
    roi_sum_var = tk.BooleanVar(value=False)
    chk_row = len(defaults) + 1
    tk.Checkbutton(
        frame,
        text="ROI Sum Mode  (N = Σ(patch − min), skip N/bg DLL fitting)",
        variable=roi_sum_var,
        font=("Arial", 10),
        fg="#c0392b",
    ).grid(row=chk_row, column=0, columnspan=2, pady=(8, 2), sticky="w")

    tk.Label(frame,
             text="I(θ) = A·[1+|rTE|²+2|rTE|cos(φ·z+arg(rTE))]",
             fg="gray", font=("Consolas", 9)).grid(
        row=chk_row+1, column=0, columnspan=2, pady=(4, 2))

    def _ok():
        try:
            for lab, var in entries.items():
                result[lab] = float(var.get())
            confirmed[0] = True
            win.destroy()
        except ValueError:
            messagebox.showerror("Input Error", "All fields must be numeric.", parent=win)

    def _cancel():
        win.destroy()

    bf = tk.Frame(frame)
    bf.grid(row=chk_row+2, column=0, columnspan=2, pady=12)
    tk.Button(bf, text="OK", width=10, command=_ok).pack(side="left", padx=8)
    tk.Button(bf, text="Cancel", width=10, command=_cancel).pack(side="left", padx=8)
    win.protocol("WM_DELETE_WINDOW", _cancel)
    win.mainloop()

    if not confirmed[0]:
        print("Parameter input cancelled.")
        sys.exit(0)

    angles = [result[f"Angle{i+1} (°)"] for i in range(num_fovs)]
    betas  = {f"beta{i+1}": result[f"beta{i+1} (FOV{i+1}correction)"]
              for i in range(num_fovs)}

    out = {
        "angles":     angles,
        "thickness":  result["Oxide Thickness (nm)"],
        "wavelength": result["Wavelength (nm)"],
        "pixel_size": result["Pixel Size (nm)"],
        "z1":         result["z Min (nm)"],
        "z2":         result["z Max (nm)"],
        "n_z_starts": int(result["z N-Starts (0=single fit)"]),
        "silm_iters": int(result["LM Iterations"]),
        "psf_sigma":  result["PSF Sigma Initial Guess"],
        "gauss_iters":int(result["Gauss Iterations"]),
        "roi_sum_mode": roi_sum_var.get(),      # ★ New
    }
    out.update(betas)
    return out


def select_dll_files():
    from tkinter import filedialog
    dlls = {}
    labels = [
        ("silm_gauss_fit.dll", "Select silm_gauss_fit.dll (Gaussian MLE fitting)"),
        ("gaussfit_Nbg.dll",   "Select gaussfit_Nbg.dll   (N/bg fitting)"),
        ("silm_lse_zrange.dll","Select silm_lse_zrange.dll (SiLM z MLE fitting)"),
    ]
    # Default to GPU_fit/ subdirectory if it exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    initial_dir = os.path.join(script_dir, "GPU_fit")
    if not os.path.isdir(initial_dir):
        initial_dir = script_dir
    for key, title in labels:
        root = _tk_root()
        path = filedialog.askopenfilename(
            title=title,
            initialdir=initial_dir,
            filetypes=[("DLL/SO", "*.dll;*.so"), ("All", "*.*")],
            parent=root)
        root.destroy()
        if not path:
            print(f"  Not selected: {key}, exiting.")
            sys.exit(0)
        dlls[key] = path
        initial_dir = os.path.dirname(path)  # remember last selection dir
    return dlls


# ╔══════════════════════════════════════════════════════════════╗
# ║  Main Pipeline (3/4 FOV Auto-Detection)                     ║
# ╚══════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(description="SiLM Integrated Pipeline (3/4 FOV)")
    parser.add_argument("--gauss_dll", default=None)
    parser.add_argument("--nbg_dll",   default=None)
    parser.add_argument("--silm_dll",  default=None)
    parser.add_argument("--data_dir",  default=None)
    parser.add_argument("--roi_sum",   action="store_true",
                        help="Enable ROI sum mode (N = Σ(patch−min)), skip N/bg DLL")
    parser.add_argument("--n_z_starts", type=int, default=None,
                        help="Number of z multi-start points. "
                             "0 or 1 = single fit at midpoint of [zmin, zmax] "
                             "(no global search); >=2 = uniformly spread N "
                             "starts and keep global best. "
                             "Overrides the GUI value when given.")
    args = parser.parse_args()

    print("=" * 70)
    print("  SiLM Integrated Pipeline  (3/4 FOV Compatible)")
    print("=" * 70)

    # ── Step 0: DLL Selection ────────────────────────────────────────
    print("\n[Step 0] CUDA Dependency Check & DLL Selection")

    if args.gauss_dll and args.nbg_dll and args.silm_dll:
        dll_paths = {
            "silm_gauss_fit.dll":  args.gauss_dll,
            "gaussfit_Nbg.dll":    args.nbg_dll,
            "silm_lse_zrange.dll": args.silm_dll,
        }
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dll_paths = {}
        # Search order: GPU_fit/ subdirectory (preferred), then current dir, then script dir
        gpu_fit_dirs = [
            os.path.join(os.getcwd(), "GPU_fit"),
            os.path.join(script_dir, "GPU_fit"),
            os.getcwd(),
            script_dir,
        ]
        for name in ["silm_gauss_fit.dll", "gaussfit_Nbg.dll", "silm_lse_zrange.dll"]:
            for d in gpu_fit_dirs:
                c = os.path.join(d, name)
                if os.path.isfile(c):
                    dll_paths[name] = c
                    break
        if len(dll_paths) < 3:
            print("  DLLs not found in GPU_fit/ or current directory, please select manually...")
            dll_paths.update(select_dll_files())

    for name, path in dll_paths.items():
        print(f"    {name}: {path}")
    for path in dll_paths.values():
        setup_cuda_search_paths(path)

    # ── Step 1: Load Detection Results (auto-detect 3/4 FOV) ──────────────────
    # ★ Only .npy files are loaded (rois_fov1.npy, rois_fov2.npy, ...).
    print("\n[Step 1] Loading detection results (.npy only)...")
    if args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = select_folder("Select detection_results folder")
        if not data_dir:
            sys.exit(0)

    detections = np.load(os.path.join(data_dir, "detections.npy"))
    n_spots = len(detections)
    print(f"  detections: {detections.shape}  ({n_spots} spots)")
    if n_spots == 0:
        print("  [Error] detections.npy contains no spots — lower the detection "
              "threshold in silm_spot_detection.py and run it again.")
        sys.exit(1)

    # Auto-detect FOV count — .npy only
    rois = {}
    for fov_idx in [1, 2, 3, 4]:
        key = f"fov{fov_idx}"
        npy = os.path.join(data_dir, f"rois_{key}.npy")
        if os.path.exists(npy):
            rois[key] = np.load(npy).astype(np.float32)
            print(f"  rois_{key}.npy: {rois[key].shape}")
        elif fov_idx <= 3:
            # FOV1/2/3 are required, FOV4 is optional
            print(f"  [Error] Missing required file: rois_{key}.npy in {data_dir}")
            sys.exit(1)
        # fov4 is optional — silently skip if .npy not present

    fov_keys = sorted(rois.keys())  # ["fov1", "fov2", "fov3"] or +["fov4"]
    num_fovs = len(fov_keys)
    print(f"  → {num_fovs}-FOV mode")

    roi_sz     = rois["fov1"].shape[1]
    roi_center = (roi_sz - 1) / 2.0
    rois_sum   = sum(rois[k] for k in fov_keys).astype(np.float32)

    # ── Parameter Dialog (dynamic N angles + N betas) ─────────────────────────
    print(f"\n[Parameter Settings] Opening parameter dialog ({num_fovs} FOV)...")
    params = get_silm_parameters(num_fovs=num_fovs)

    angles     = params["angles"]          # list of num_fovs floats
    thickness  = params["thickness"]
    wavelength = params["wavelength"]
    pixel_nm   = params["pixel_size"]
    z1, z2     = params["z1"], params["z2"]
    silm_iters = params["silm_iters"]
    psf_sigma  = params["psf_sigma"]
    gauss_iters= params["gauss_iters"]

    # ★ ROI sum mode: CLI --roi_sum or GUI checkbox, either enables it
    roi_sum_mode = args.roi_sum or params.get("roi_sum_mode", False)

    # ★ NEW: number of z multi-start points (CLI overrides GUI if provided)
    if args.n_z_starts is not None:
        n_z_starts = int(args.n_z_starts)
    else:
        n_z_starts = int(params.get("n_z_starts", 100))

    # beta dict: {"beta1": float, "beta2": float, ...}
    betas = {f"beta{i+1}": params[f"beta{i+1}"] for i in range(num_fovs)}
    beta_list = [betas[f"beta{i+1}"] for i in range(num_fovs)]

    print(f"  Angle: {angles}°  Thickness: {thickness}nm  Wavelength: {wavelength}nm")
    print(f"  Pixel: {pixel_nm}nm  z range: [{z1}, {z2}]nm")
    if n_z_starts <= 1:
        print(f"  ★ z init: SINGLE fit (n_z_starts={n_z_starts}, "
              f"start = midpoint of [{z1}, {z2}]nm)")
    else:
        print(f"  ★ z init: MULTI-START global search "
              f"(n_z_starts={n_z_starts} uniformly spread in [{z1}, {z2}]nm)")
    beta_str = "  ".join([f"beta{i+1}={beta_list[i]:.4f}" for i in range(num_fovs)])
    print(f"  Photon correction factors: {beta_str}")
    mode_label = "ROI sum (N=Σ(patch−min))" if roi_sum_mode else "Gaussian N/bg DLL fitting"
    print(f"  ★ Photon estimation mode: {mode_label}")

    # ── Step 2: Gaussian MLE Fitting ────────────────────────────────
    print("\n[Step 2] Gaussian MLE Fitting (silm_gauss_fit.dll)...")
    gauss_fitter = GaussFitterDLL(dll_paths["silm_gauss_fit.dll"])

    t0 = time.perf_counter()
    gr = gauss_fitter.fit(rois_sum, psf_sigma=psf_sigma, iterations=gauss_iters)
    print(f"  Time: {time.perf_counter()-t0:.2f}s")

    x_local, y_local = gr["x"], gr["y"]
    sigma_x, sigma_y = gr["sigma_x"], gr["sigma_y"]
    N_total, bg_total = gr["N"], gr["bg"]
    logL_gauss        = gr["logL"]
    crlb_x, crlb_y   = gr["crlb_x"], gr["crlb_y"]

    x_px_global = detections[:, 1] + (x_local - roi_center)
    y_px_global = detections[:, 2] + (y_local - roi_center)
    frames      = detections[:, 0].astype(np.int32)

    x_nm = x_px_global * pixel_nm;   y_nm = y_px_global * pixel_nm
    sigma_x_nm = sigma_x * pixel_nm; sigma_y_nm = sigma_y * pixel_nm
    crlb_x_nm  = np.sqrt(np.abs(crlb_x)) * pixel_nm
    crlb_y_nm  = np.sqrt(np.abs(crlb_y)) * pixel_nm

    print(f"  x_local mean: {x_local.mean():.2f} (center: {roi_center:.1f})")
    print(f"  σx={sigma_x_nm.mean():.1f}nm  σy={sigma_y_nm.mean():.1f}nm")
    print(f"  N_total mean: {N_total.mean():.1f}")

    # ── Step 3: Per-FOV Photon Count Estimation ───────────────────────────────
    if roi_sum_mode:
        # ═══════════════════════════════════════════════════════════
        # ★ ROI Sum Mode: N = Σ(patch - min(patch))
        # ═══════════════════════════════════════════════════════════
        print(f"\n[Step 3] Per-FOV Photon count — ROI Sum Mode ({num_fovs} FOV)")
        print(f"  Formula: N = Σ(patch − min(patch)),  bg = min(patch) × H × W")

        N_per_fov  = {}
        bg_per_fov = {}
        for key in fov_keys:
            t0 = time.perf_counter()
            N_per_fov[key], bg_per_fov[key] = compute_N_by_roi_sum(rois[key])
            print(f"  {key}: Time: {time.perf_counter()-t0:.4f}s  "
                  f"N={N_per_fov[key].mean():.1f}  "
                  f"bg={bg_per_fov[key].mean():.1f}")

    else:
        # ═══════════════════════════════════════════════════════════
        # Original mode: Gaussian N/bg DLL fitting
        # ═══════════════════════════════════════════════════════════
        print(f"\n[Step 3] Per-FOV N/bg Fitting (gaussfit_Nbg.dll)... ({num_fovs} FOV)")
        nbg_fitter = NbgFitterDLL(dll_paths["gaussfit_Nbg.dll"])

        fov_res = {}
        for key in fov_keys:
            t0 = time.perf_counter()
            fov_res[key] = nbg_fitter.fit(
                rois[key], x_local, y_local, sigma_x, sigma_y,
                iterations=gauss_iters)
            print(f"  {key}: Time: {time.perf_counter()-t0:.2f}s  "
                  f"N={fov_res[key]['N'].mean():.1f}")

        N_per_fov  = {k: fov_res[k]["N"]  for k in fov_keys}
        bg_per_fov = {k: fov_res[k]["bg"] for k in fov_keys}

    # Total check
    N_sum_check = sum(N_per_fov[k] for k in fov_keys)
    ratio = np.median(N_sum_check / (N_total + 1e-6))
    fov_sum_label = "+".join([f"N{i+1}" for i in range(num_fovs)])
    print(f"  {fov_sum_label} / N_total median ratio: {ratio:.3f} (ideal ≈ 1.0)")

    # ── Beta Correction ─────────────────────────────────────────────────
    N_corr = {}
    for i, key in enumerate(fov_keys):
        N_corr[key] = N_per_fov[key] * beta_list[i]

    print(f"\n  [Beta correction]", end="")
    for i, key in enumerate(fov_keys):
        print(f"  N{i+1}×{beta_list[i]:.4f}", end="")
    print()

    print(f"  Pre-correction mean:", end="")
    for i, key in enumerate(fov_keys):
        print(f"  N{i+1}={N_per_fov[key].mean():.1f}", end="")
    print()

    print(f"  Post-correction mean:", end="")
    for i, key in enumerate(fov_keys):
        print(f"  N{i+1}={N_corr[key].mean():.1f}", end="")
    print()

    # ── Step 4: SiLM z Fitting ──────────────────────────────────────
    print(f"\n[Step 4] SiLM z Fitting ({num_fovs} Angle, silm_lse_zrange.dll)...")

    absrTE, anglerTE, zfact = compute_silm_optics(angles, wavelength, thickness)
    print("  Optical parameters:")
    for i, th in enumerate(angles):
        print(f"    θ={th:.1f}°  |rTE|={absrTE[i]:.4f}  "
              f"arg={np.degrees(anglerTE[i]):+.2f}°  "
              f"zfact={zfact[i]:.6f} rad/nm")

    interval_preview = (z2 - z1) / (math.pi + 3.0)
    n_starts = int(np.ceil(z2/interval_preview)) - int(np.floor(z1/interval_preview))
    print(f"  interval={interval_preview:.3f}nm  n_starts={n_starts}")

    # Input data: (n_spots, num_fovs) — N-channel photon counts (beta-corrected)
    Fsimarr = np.column_stack([N_corr[k] for k in fov_keys]).astype(np.float32)
    print(f"  Fsimarr: {Fsimarr.shape}  (n_spots × {num_fovs} angles)")
    print(f"  Mean: {Fsimarr.mean():.1f} ph (after beta correction)")

    silm_fitter = SiLMZFitterDLL(
        dll_paths["silm_lse_zrange.dll"],
        iterations=silm_iters,
        fit_mode=1,
        n_z_starts=n_z_starts,
    )

    t0 = time.perf_counter()
    fitresult_z_L, fiterror_z_L = silm_fitter.fit(
        Fsimarr, anglerTE, absrTE, zfact, z1, z2)
    dt = time.perf_counter() - t0
    print(f"  Time: {dt:.2f}s  ({dt/n_spots*1e6:.1f} µs/spot)")

    z_fit  = fitresult_z_L[:, 0]
    A_fit  = fitresult_z_L[:, 1]
    crlb_z = np.sqrt(np.maximum(fiterror_z_L[:, 1], 0.0))

    z_in_range = (z_fit >= z1) & (z_fit <= z2)
    print(f"  z mean: {z_fit[z_in_range].mean():.2f}nm  "
          f"std: {z_fit[z_in_range].std():.2f}nm  "
          f"in-range ratio: {z_in_range.mean()*100:.1f}%")
    print(f"  CRLB(z) median: {np.median(crlb_z):.2f}nm")

    # ── Step 5: Save Results ─────────────────────────────────────────
    print("\n[Step 5] Saving results...")
    out_dir = os.path.join(data_dir, "silm_results")
    os.makedirs(out_dir, exist_ok=True)

    # Build npy result dictionary
    npy_dict = {
        "frame": frames,
        "x_nm": x_nm, "y_nm": y_nm, "z_nm": z_fit,
        "sigma_x_nm": sigma_x_nm, "sigma_y_nm": sigma_y_nm,
        "N_total": N_total, "bg_total": bg_total,
        "crlb_x_nm": crlb_x_nm, "crlb_y_nm": crlb_y_nm, "crlb_z_nm": crlb_z,
        "logL": logL_gauss,
        "x_px": x_px_global, "y_px": y_px_global,
        "sigma_x_px": sigma_x, "sigma_y_px": sigma_y,
        "pixel_size_nm": pixel_nm,
        "num_fovs": num_fovs,
        "roi_sum_mode": roi_sum_mode,                     # ★ Record the mode used
        "n_z_starts": n_z_starts,                          # ★ Record multi-start count
    }
    for i, key in enumerate(fov_keys):
        idx = i + 1
        npy_dict[f"N{idx}"]      = N_per_fov[key]
        npy_dict[f"bg{idx}"]     = bg_per_fov[key]
        npy_dict[f"N{idx}_corr"] = N_corr[key]
        npy_dict[f"beta{idx}"]   = beta_list[i]

    np.save(os.path.join(out_dir, "full_results.npy"), npy_dict)

    # CSV
    header = ["frame", "x_nm", "y_nm", "z_nm",
              "sigma_x_nm", "sigma_y_nm", "N_total", "bg_total"]
    for i in range(num_fovs):
        header += [f"N{i+1}", f"bg{i+1}"]
    for i in range(num_fovs):
        header += [f"N{i+1}_corr"]
    for i in range(num_fovs):
        header += [f"beta{i+1}"]
    header += ["crlb_x_nm", "crlb_y_nm", "crlb_z_nm", "logL",
               "x_px", "y_px", "sigma_x_px", "sigma_y_px",
               "roi_sum_mode"]                                   # ★ New column

    csv_path = os.path.join(out_dir, "full_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(n_spots):
            row = [
                int(frames[i]),
                f"{x_nm[i]:.2f}", f"{y_nm[i]:.2f}", f"{z_fit[i]:.3f}",
                f"{sigma_x_nm[i]:.2f}", f"{sigma_y_nm[i]:.2f}",
                f"{N_total[i]:.1f}", f"{bg_total[i]:.2f}",
            ]
            for k in fov_keys:
                row += [f"{N_per_fov[k][i]:.1f}", f"{bg_per_fov[k][i]:.2f}"]
            for k in fov_keys:
                row += [f"{N_corr[k][i]:.1f}"]
            for b in beta_list:
                row += [f"{b:.4f}"]
            row += [
                f"{crlb_x_nm[i]:.2f}", f"{crlb_y_nm[i]:.2f}", f"{crlb_z[i]:.3f}",
                f"{logL_gauss[i]:.2f}",
                f"{x_px_global[i]:.4f}", f"{y_px_global[i]:.4f}",
                f"{sigma_x[i]:.4f}", f"{sigma_y[i]:.4f}",
                int(roi_sum_mode),                                # ★ 0 or 1
            ]
            w.writerow(row)
    print(f"  CSV:  {csv_path}")
    print(f"  NPY:  {os.path.join(out_dir, 'full_results.npy')}")

    # ── Step 6: Visualization ───────────────────────────────────────────
    print("\n[Step 6] Visualization...")
    beta_str_plot = ",".join([f"{b:.2f}" for b in beta_list])
    angle_str_plot = str([f"{a:.0f}°" for a in angles])
    mode_tag = "ROI-sum" if roi_sum_mode else "Gauss-Nbg"

    # Scale figure to screen
    try:
        import tkinter as _tk; _r = _tk.Tk(); _r.withdraw()
        _sc = min(_r.winfo_screenwidth() / 1920, _r.winfo_screenheight() / 1080, 1.0)
        _r.destroy()
    except Exception:
        _sc = 1.0
    fig = plt.figure(figsize=(18 * _sc, 14 * _sc))
    fig.suptitle(
        f"SiLM (LSE z-fit, {num_fovs} FOV, {mode_tag})  |  {n_spots} spots  "
        f"|  λ={wavelength:.0f}nm  SiO₂={thickness:.0f}nm  "
        f"θ={angle_str_plot}  "
        f"β=[{beta_str_plot}]",
        fontsize=12, fontweight="bold")

    # (a) x-y, color=z
    ax1 = fig.add_subplot(2, 3, 1)
    sc = ax1.scatter(x_nm, y_nm, c=np.clip(z_fit, z1, z2),
                     cmap="turbo", s=2, alpha=0.5, linewidths=0)
    fig.colorbar(sc, ax=ax1, label="z (nm)", shrink=0.8)
    ax1.set_xlabel("x (nm)"); ax1.set_ylabel("y (nm)")
    ax1.set_title("(a) x-y  (color=z)"); ax1.set_aspect("equal"); ax1.invert_yaxis()

    # (b) z histogram
    ax2 = fig.add_subplot(2, 3, 2)
    z_v = z_fit[z_in_range]
    ax2.hist(z_v, bins=60, color="#00b4d8", edgecolor="white", lw=0.3)
    ax2.axvline(np.median(z_v), color="red", lw=1.5, ls="--",
                label=f"median={np.median(z_v):.1f}nm")
    ax2.set_xlabel("z (nm)"); ax2.set_ylabel("Count")
    ax2.set_title("(b) z Distribution"); ax2.legend()

    # (c) SiLM model curves (N curves)
    ax3 = fig.add_subplot(2, 3, 3)
    z_ax = np.linspace(z1, z2, 400)
    colors_m = ["#e63946", "#2a9d8f", "#e9c46a", "#7209b7"]
    for m in range(num_fovs):
        col = colors_m[m % len(colors_m)]
        curve = 1 + absrTE[m]**2 + 2*absrTE[m]*np.cos(zfact[m]*z_ax + anglerTE[m])
        ax3.plot(z_ax, curve, color=col, lw=1.8,
                 label=f"θ={angles[m]:.0f}°  |r|={absrTE[m]:.3f}")
    ax3.set_xlabel("z (nm)"); ax3.set_ylabel("Modulation")
    ax3.set_title("(c) SiLM Interference Model"); ax3.legend(fontsize=8)

    # (d) N1 vs N2 (color=z)
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.scatter(N_corr["fov1"], N_corr["fov2"],
                c=np.clip(z_fit, z1, z2),
                cmap="turbo", s=2, alpha=0.3, linewidths=0)
    ax4.set_xlabel("N1_corr (photons)"); ax4.set_ylabel("N2_corr (photons)")
    ax4.set_title(f"(d) N1 vs N2  ({mode_tag}, color=z)")

    # (e) CRLB(z) distribution
    ax5 = fig.add_subplot(2, 3, 5)
    crlb_v = crlb_z[crlb_z > 0]
    if len(crlb_v):
        ax5.hist(crlb_v, bins=50, color="#ffd166", edgecolor="white", lw=0.3)
        ax5.axvline(np.median(crlb_v), color="red", lw=1.5, ls="--",
                    label=f"median={np.median(crlb_v):.2f}nm")
        ax5.set_xlabel("CRLB(z) (nm)"); ax5.set_ylabel("Count")
        ax5.set_title("(e) CRLB(z) Distribution"); ax5.legend()

    # (f) N_total distribution
    ax6 = fig.add_subplot(2, 3, 6)
    N_v = N_total[(N_total > 0) & (N_total < np.percentile(N_total, 99))]
    ax6.hist(N_v, bins=60, color="#69ff47", edgecolor="white", lw=0.3)
    ax6.set_xlabel("N_total (photons)"); ax6.set_ylabel("Count")
    ax6.set_title(f"(f) N_total  (median={np.median(N_total):.0f})")

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "pipeline_overview.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"  Figure: {fig_path}")
    plt.show()

    print(f"\n{'='*70}")
    print(f"  Done!  Total spots: {n_spots}  FOV count: {num_fovs}  "
          f"Mode: {mode_tag}  Output: {out_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
