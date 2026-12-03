"""
run_demo.py — one-command demo of the SiLM analysis on simulated data.

    conda activate silm_toolkit
    python demo/run_demo.py

What it does (no dialogs, no user input):
  1. Creates the simulated 3-FOV dataset in demo/data/ (demo/make_demo_data.py).
  2. Step 2 — silm_spot_detection.py: photon conversion, spot detection, ROI cropping.
  3. Step 3 — silm_pipeline.py: Gaussian MLE (x, y), per-FOV N/bg fit, SiLM z fit,
     using the CUDA DLLs in GPU_fit/.
  4. Compares the localizations with the known ground truth and prints a report.

The processing is done by the toolkit's own main() functions; only their
parameter dialogs are answered automatically with the values in DEMO_SETTINGS.

Output: demo/data/detection_results/ (detections, ROIs) and
        demo/data/detection_results/silm_results/ (full_results.npy/.csv, figures),
        demo/data/demo_report.txt (the summary printed at the end).

Options:
  --dll_dir PATH   folder with the CUDA DLLs (default: GPU_fit next to this repo)
  --keep_data      reuse demo/data/ if it already exists
"""
# Author: LI Hangfeng

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")                  # figures are saved to disk, not shown
import matplotlib.pyplot as plt        # noqa: E402
plt.show = lambda *a, **k: None

import numpy as np                     # noqa: E402

# Answers to the dialogs of Step 2 and Step 3 for the demo data
DEMO_SETTINGS = {
    "box_size": 7,            # detection box (px)
    "threshold": 400.0,       # net-gradient threshold
    "roi_size": 9,            # ROI cropped around each spot (px)
    "min_distance": 3,        # non-maximum suppression distance (px)
    "z_range_nm": (0.0, 300.0),
    "n_z_starts": 100,
    "silm_iters": 100,
    "gauss_iters": 200,
}


def system_report():
    import importlib
    lines = [f"OS        : {platform.platform()}",
             f"CPU       : {platform.processor() or platform.machine()}",
             f"Python    : {platform.python_version()}"]
    for mod in ("numpy", "scipy", "matplotlib", "cv2", "tifffile", "PyQt5.QtCore", "numba"):
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", None) or getattr(m, "PYQT_VERSION_STR", "?")
            lines.append(f"{mod.split('.')[0]:<10}: {v}")
        except Exception as e:
            lines.append(f"{mod:<10}: NOT AVAILABLE ({e})")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        gpu = out.stdout.strip() or "nvidia-smi gave no output"
    except Exception:
        gpu = "nvidia-smi not found"
    lines.append(f"GPU       : {gpu}")
    return "\n".join(lines)


def match_to_truth(res, truth, max_dist_px=1.0):
    fr, x, y, z = res["frame"], res["x_px"], res["y_px"], res["z_nm"]
    dz, dxy = [], []
    for f in np.unique(fr):
        T = truth[truth[:, 0] == f]
        idx = np.where(fr == f)[0]
        if not len(T) or not len(idx):
            continue
        d2 = (x[idx, None] - T[None, :, 1]) ** 2 + (y[idx, None] - T[None, :, 2]) ** 2
        j = d2.argmin(1)
        best = d2[np.arange(len(idx)), j]
        ok = best < max_dist_px ** 2
        dz += list(z[idx[ok]] - T[j[ok], 3])
        dxy += list(np.sqrt(best[ok]))
    return np.array(dz), np.array(dxy)


def main():
    ap = argparse.ArgumentParser(description="SiLM toolkit demo on simulated data")
    ap.add_argument("--dll_dir", default=os.path.join(REPO, "GPU_fit"))
    ap.add_argument("--keep_data", action="store_true")
    args = ap.parse_args()

    data_dir = os.path.join(HERE, "data")
    t_all = time.time()
    timings = {}
    print("=" * 64)
    print(" SiLM toolkit demo")
    print("=" * 64)
    sysinfo = system_report()
    print(sysinfo)

    for name in ("silm_gauss_fit.dll", "gaussfit_Nbg.dll", "silm_lse_zrange.dll"):
        if not os.path.isfile(os.path.join(args.dll_dir, name)):
            sys.exit(f"[Error] {name} not found in {args.dll_dir}. "
                     "Build the DLLs with GPU_fit\\compile.bat first.")

    # ---------------- 1. demo data ----------------
    print("\n[1/3] Creating the simulated dataset …")
    t = time.time()
    if not (args.keep_data and os.path.isfile(os.path.join(data_dir, "ground_truth.csv"))):
        if os.path.isdir(data_dir):
            shutil.rmtree(data_dir)
        import make_demo_data
        make_demo_data.make(data_dir)
    timings["data generation"] = time.time() - t
    with open(os.path.join(data_dir, "demo_params.json")) as fh:
        P = json.load(fh)
    truth = np.loadtxt(os.path.join(data_dir, "ground_truth.csv"), delimiter=",", skiprows=1)

    # ---------------- 2. spot detection ----------------
    print("\n[2/3] Step 2 — spot detection (silm_spot_detection.py) …")
    import silm_spot_detection as sd

    def load_demo_folder():
        stacks = {}
        for m in range(1, 5):
            path = os.path.join(data_dir, f"FOV{m}_spline_align.tif")
            if os.path.exists(path):
                stacks[f"FOV{m}"] = sd.load_tiff_stack(path)
        return data_dir, stacks

    cam = P["camera"]
    sd.select_folder_and_load = load_demo_folder
    sd.preview_fov_frames = lambda *a, **k: None
    sd.get_parameters = lambda: {"EM Gain": cam["EM Gain"], "Baseline": cam["Baseline"],
                                 "QE": cam["QE"], "Sensitivity": cam["Sensitivity"],
                                 "Pixel (nm)": P["pixel_nm"], "Baseline Mode": "fixed"}
    S = DEMO_SETTINGS
    sd.interactive_preview = lambda *a, **k: (S["box_size"], S["threshold"], S["roi_size"],
                                              None, S["min_distance"])
    t = time.time()
    sd.main()
    timings["spot detection"] = time.time() - t
    det_dir = os.path.join(data_dir, "detection_results")

    # ---------------- 3. SiLM pipeline ----------------
    print("\n[3/3] Step 3 — SiLM pipeline (silm_pipeline.py) …")
    import silm_pipeline as sp
    nfov = len(P["angles_deg"])

    def demo_silm_parameters(num_fovs=3):
        if num_fovs != nfov:
            raise RuntimeError(f"expected {nfov} FOVs, pipeline found {num_fovs}")
        d = dict(angles=P["angles_deg"], thickness=P["oxide_nm"], wavelength=P["wavelength_nm"],
                 pixel_size=P["pixel_nm"], z1=S["z_range_nm"][0], z2=S["z_range_nm"][1],
                 silm_iters=S["silm_iters"], psf_sigma=P["psf_sigma_px"],
                 gauss_iters=S["gauss_iters"], roi_sum_mode=False, n_z_starts=S["n_z_starts"])
        for m, tr in enumerate(P["fov_transmission"]):
            d[f"beta{m + 1}"] = float(1.0 / tr)
        return d

    sp.get_silm_parameters = demo_silm_parameters
    sys.argv = ["silm_pipeline.py",
                "--gauss_dll", os.path.join(args.dll_dir, "silm_gauss_fit.dll"),
                "--nbg_dll", os.path.join(args.dll_dir, "gaussfit_Nbg.dll"),
                "--silm_dll", os.path.join(args.dll_dir, "silm_lse_zrange.dll"),
                "--data_dir", det_dir]
    t = time.time()
    sp.main()
    timings["SiLM pipeline"] = time.time() - t

    # ---------------- compare with ground truth ----------------
    res = np.load(os.path.join(det_dir, "silm_results", "full_results.npy"),
                  allow_pickle=True).item()
    dz, dxy = match_to_truth(res, truth)
    found = len(dz) / len(truth)
    med_z = float(np.median(np.abs(dz))) if len(dz) else float("nan")
    med_xy = float(np.median(dxy)) * P["pixel_nm"] if len(dxy) else float("nan")
    crlb_z = float(np.median(res["crlb_z_nm"]))
    passed = found > 0.9 and med_z < 3.0 and med_xy < 15.0
    total = time.time() - t_all

    report = [
        "=" * 64, " SiLM demo — result", "=" * 64, sysinfo, "",
        f"Emitter-frames simulated        : {len(truth)}",
        f"Localizations returned          : {len(res['z_nm'])}",
        f"Matched to ground truth (<1 px) : {len(dz)}  ({100 * found:.1f} %)",
        f"xy error, median                : {med_xy:.1f} nm",
        f"z error, median |z - z_true|    : {med_z:.2f} nm",
        f"z bias, median (z - z_true)     : {np.median(dz):+.2f} nm",
        f"z CRLB, median                  : {crlb_z:.2f} nm",
        "", "Run time:"]
    report += [f"  {k:<18}: {v:6.1f} s" for k, v in timings.items()]
    report += [f"  {'total':<18}: {total:6.1f} s", "",
               f"Results: {os.path.join(det_dir, 'silm_results')}",
               f"DEMO {'PASSED' if passed else 'FAILED'}  "
               "(criteria: >90 % found, median z error < 3 nm, median xy error < 15 nm)"]
    text = "\n".join(report)
    print("\n" + text)
    with open(os.path.join(data_dir, "demo_report.txt"), "w") as fh:
        fh.write(text + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
