"""
SiLM Spot Detection and ROI Extraction Tool (3/4 FOV)
=====================================================
Workflow:
  1.  Select folder → auto-detect & load FOV1/2/3[/4]_spline_align.tif
  1b. Preview any frame with separate figure windows per FOV
  2.  Parameter input → convert to photon counts → sum
       ★ Baseline can be:
         - "Fixed value": subtract a constant baseline (legacy behavior)
         - "Region mean": user draws a region in the detection window;
           per-frame mean within that region is subtracted from each frame
  3.  Spot detection with live preview → detect all frames → crop ROIs

★ Auto-detects FOV4_spline_align.tif existence, compatible with 3 or 4 FOVs

Output (in <folder>/detection_results/):
  detections.npy          [frame, x, y]  (all detections)
  rois_fovN.npy           full ROI stack per FOV  (PRIMARY output, no size limit)
  rois_fovN.tif           full ROI stack as TIFF, only if n_rois <= TIFF_MAX_ROIS
  rois_fovN_firstK.tif    otherwise: TIFF preview of the first K ROIs (BigTIFF)
  params.json             parameters for traceability
  preview.png             quick summary figure

Coordinate convention (output detections matrix):
  Columns: [frame, x, y]
  - x = column index (horizontal, 0 = left edge, increases rightward)
  - y = row   index (vertical,   0 = top  edge, increases downward)
  - numpy access: image[y, x]
  Same as Picasso / ThunderSTORM convention.

Dependencies:
  pip install numpy tifffile scipy matplotlib
"""
# Author: LI Hangfeng


import os
import sys
import gc
import json
import numpy as np
import tifffile
from scipy import ndimage

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox, RectangleSelector
from matplotlib.patches import Rectangle


# ---------------------------------------------------------------------------
# Output settings
# ---------------------------------------------------------------------------
# Maximum number of ROIs written to TIFF. Above this, only a preview TIFF of
# the first TIFF_MAX_ROIS ROIs is written (the full data is always in .npy).
# A TIFF with millions of pages is extremely slow to write and practically
# unusable in ImageJ/Fiji. Set to None to always write the full TIFF
# (BigTIFF; can be many GB and take a long time).
TIFF_MAX_ROIS = 100_000


def _screen_scale():
    """Get scale factor based on screen size (reference: 1920x1080)."""
    try:
        import tkinter as _tk
        _r = _tk.Tk(); _r.withdraw()
        sw = _r.winfo_screenwidth(); sh = _r.winfo_screenheight()
        _r.destroy()
        return min(sw / 1920, sh / 1080, 1.0)
    except Exception:
        return 1.0

_SSCALE = _screen_scale()



# ---------------------------------------------------------------------------
# tkinter helper
# ---------------------------------------------------------------------------
def _tk_root():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return root


# ==========================================================================
# Robust TIFF loader (ImageJ-style: follow each IFD's own offset)
# ==========================================================================
def load_tiff_stack(path):
    """
    Robustly load a TIFF stack as a 3-D float32 array (n_frames, H, W),
    the way ImageJ does: follow every IFD's own StripOffset instead of
    assuming a uniform stride.

    Correctly handles:
      - normal multi-page TIFF and BigTIFF
      - ImageJ hyperstacks (few IFDs, frame count in metadata)
      - single 2-D images
      - stale/short 'shape' or series metadata that makes tifffile.imread
        truncate (the "200 of 30000 frames" bug)
      - BATCHED / piecewise-contiguous writers whose frame data is not one
        uniform block (IFD gaps between batches) -- the case a naive memmap
        of the whole file gets wrong past the first batch edge.
    """
    try:
        with tifffile.TiffFile(path) as tif:
            pages = tif.pages
            n_pages = len(pages)
            pg0 = pages[0]
            if pg0.ndim != 2 or n_pages < 1:
                raise ValueError("non-2D or empty page table")
            H, W = pg0.shape
            dtype = np.dtype(pg0.dtype)
            frame_bytes = H * W * dtype.itemsize

            # frames the series metadata claims (== what imread would return)
            try:
                sshape = tif.series[0].shape
                n_series = int(np.prod(sshape[:-2])) if len(sshape) >= 3 else 1
            except Exception:
                n_series = 1

            # Trust the page (IFD) table when it is at least as complete as the
            # series. Otherwise (ImageJ single-IFD contiguous file: few pages,
            # many frames in metadata) fall through to tifffile.imread.
            if n_pages >= max(n_series, 1):
                if n_pages != n_series and n_series > 1:
                    print(f"    [load_tiff_stack] stale shape metadata: series "
                          f"reports {n_series} frames but {n_pages} pages exist "
                          f"-> loading all {n_pages}.")

                # single-strip + uncompressed -> read each frame from its own
                # offset (fast, layout-agnostic, exactly like ImageJ).
                single_strip = all(len(p.dataoffsets) == 1 for p in pages)
                uncompressed = int(getattr(pg0, "compression", 1)) == 1
                if single_strip and uncompressed:
                    offsets = [int(p.dataoffsets[0]) for p in pages]
                    counts  = [int(p.databytecounts[0]) for p in pages]
                    if all(c == frame_bytes for c in counts):
                        out = np.empty((n_pages, H, W), dtype=np.float32)
                        with open(path, "rb") as fh:
                            for i, off in enumerate(offsets):
                                fh.seek(off)
                                out[i] = np.frombuffer(
                                    fh.read(frame_bytes), dtype=dtype
                                ).reshape(H, W)
                        return out

                # compressed / multi-strip / unusual -> decode each page safely
                out = np.empty((n_pages, H, W), dtype=np.float32)
                for i in range(n_pages):
                    out[i] = pages[i].asarray()
                return out
    except Exception as e:
        print(f"    [load_tiff_stack] page-table path unavailable ({e}); "
              f"falling back to tifffile.imread")

    arr = np.asarray(tifffile.imread(path), dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    elif arr.ndim > 3:
        arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
    return arr


# ==========================================================================
# Step 1 — Folder selection & TIFF loading (auto-detect 3 or 4 FOV)
# ==========================================================================
def select_folder_and_load():
    """
    Auto-detect FOV count: always require FOV1/2/3, optionally load FOV4.
    Returns: (folder, fov_dict)
      fov_dict: {"FOV1": array, "FOV2": array, "FOV3": array [, "FOV4": array]}
    """
    from tkinter import filedialog, messagebox

    root = _tk_root()
    folder = filedialog.askdirectory(
        title="Select folder containing FOV TIFF files", parent=root
    )
    root.destroy()

    if not folder:
        print("No folder selected. Exiting.")
        sys.exit(0)

    # Required FOVs
    required = ["FOV1_spline_align.tif", "FOV2_spline_align.tif",
                "FOV3_spline_align.tif"]
    optional = ["FOV4_spline_align.tif"]

    # Check required files
    for name in required:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            r2 = _tk_root()
            messagebox.showerror("File Not Found",
                                 f"Cannot find:\n{path}", parent=r2)
            r2.destroy()
            sys.exit(1)

    # Determine which files to load
    names_to_load = list(required)
    fov4_path = os.path.join(folder, optional[0])
    has_fov4 = os.path.exists(fov4_path)
    if has_fov4:
        names_to_load.append(optional[0])
        print("  ★ Detected FOV4_spline_align.tif → 4-FOV mode")
    else:
        print("  FOV4 not found → 3-FOV mode")

    # Load
    stacks = {}
    for name in names_to_load:
        path = os.path.join(folder, name)
        key = name.split("_")[0]  # "FOV1", "FOV2", etc.
        print(f"Loading {name} ...")
        stacks[key] = load_tiff_stack(path)
        print(f"  {key} shape: {stacks[key].shape}")

    for key in stacks:
        if stacks[key].ndim == 2:
            stacks[key] = stacks[key][np.newaxis, ...]

    return folder, stacks


# ==========================================================================
# Step 1b — Interactive FOV frame preview (N separate figure windows)
# ==========================================================================
def preview_fov_frames(fov_dict):
    """
    Open one figure window per FOV + 1 control panel.
    Works for 3 or 4 FOVs.
    """
    fov_keys = sorted(fov_dict.keys())  # ["FOV1", "FOV2", "FOV3"] or +["FOV4"]
    num_fovs = len(fov_keys)
    n_frames = fov_dict[fov_keys[0]].shape[0]
    state = {"proceed": False, "current_frame": 0}

    # ---- Create per-FOV figures ----
    fov_figs = []
    fov_axes = []
    fov_ims = []
    for key in fov_keys:
        fig = plt.figure(f"{key} Preview", figsize=(5 * _SSCALE, 5 * _SSCALE))
        ax = fig.add_subplot(111)
        ax.set_title(f"{key}  (frame 0)")
        ax.axis("off")
        data0 = fov_dict[key][0]
        im = ax.imshow(data0, cmap="gray", interpolation="nearest",
                       vmin=np.percentile(data0, 1),
                       vmax=np.percentile(data0, 99.5))
        fig.tight_layout()
        fov_figs.append(fig)
        fov_axes.append(ax)
        fov_ims.append(im)

    # ---- Control panel ----
    fig_ctrl = plt.figure("Control Panel", figsize=(5 * _SSCALE, 2.5 * _SSCALE))
    fig_ctrl.text(0.5, 0.92,
                  f"FOV Preview ({num_fovs} FOV)  |  Total frames: {n_frames}",
                  ha="center", fontsize=11, fontweight="bold")

    ax_textbox = fig_ctrl.add_axes([0.25, 0.58, 0.25, 0.18])
    text_box = TextBox(ax_textbox, "Frame #  ", initial="0")

    ax_show = fig_ctrl.add_axes([0.55, 0.58, 0.30, 0.18])
    btn_show = Button(ax_show, "Show Frame")

    ax_proceed = fig_ctrl.add_axes([0.20, 0.18, 0.60, 0.22])
    btn_proceed = Button(ax_proceed, "Proceed to Detection")

    status_txt = fig_ctrl.text(0.5, 0.02, "", fontsize=9, color="red",
                               ha="center")

    all_figs = fov_figs + [fig_ctrl]

    def _show_frame(_event=None):
        txt = text_box.text.strip()
        try:
            idx = int(txt)
        except ValueError:
            status_txt.set_text(f"Invalid frame number: '{txt}'")
            fig_ctrl.canvas.draw_idle()
            return
        if idx < 0 or idx >= n_frames:
            status_txt.set_text(f"Frame {idx} out of range [0, {n_frames - 1}]")
            fig_ctrl.canvas.draw_idle()
            return

        status_txt.set_text("")
        state["current_frame"] = idx

        for im_obj, key, ax, fig in zip(fov_ims, fov_keys, fov_axes, fov_figs):
            f = fov_dict[key][idx]
            im_obj.set_data(f)
            im_obj.set_clim(vmin=np.percentile(f, 1), vmax=np.percentile(f, 99.5))
            ax.set_title(f"{key}  (frame {idx})")
            fig.canvas.draw_idle()

        fig_ctrl.canvas.draw_idle()

    def _on_proceed(_event):
        state["proceed"] = True
        for f in all_figs:
            plt.close(f)

    btn_show.on_clicked(_show_frame)
    text_box.on_submit(lambda _txt: _show_frame())
    btn_proceed.on_clicked(_on_proceed)

    plt.show(block=True)

    if not state["proceed"]:
        print("Preview closed without proceeding. Exiting.")
        sys.exit(0)


# ==========================================================================
# Step 2 — Parameter input & photon conversion
# ==========================================================================
def get_parameters():
    """
    Returns dict with:
      "EM Gain", "Baseline", "QE", "Sensitivity", "Pixel (nm)"  (floats)
      "Baseline Mode": "fixed" | "region"
    """
    import tkinter as tk
    from tkinter import messagebox

    defaults = {
        "EM Gain": 200.0,
        "Baseline": 200.0,
        "QE": 1.0,
        "Sensitivity": 15.13,
        "Pixel (nm)": 133.33,
    }
    result = {}
    confirmed = [False]

    win = tk.Tk()
    win.title("Parameter Settings — Photon Conversion")
    win.resizable(False, False)
    win.attributes("-topmost", True)

    entries = {}
    for i, (label, default) in enumerate(defaults.items()):
        tk.Label(win, text=label + ":", anchor="e", width=16).grid(
            row=i, column=0, padx=8, pady=4, sticky="e"
        )
        var = tk.StringVar(value=str(default))
        ent = tk.Entry(win, textvariable=var, width=14)
        ent.grid(row=i, column=1, padx=8, pady=4)
        entries[label] = (var, ent)

    # ---- Baseline-mode radio group ----
    mode_var = tk.StringVar(value="fixed")

    def _on_mode_change():
        if mode_var.get() == "fixed":
            entries["Baseline"][1].config(state="normal")
        else:
            entries["Baseline"][1].config(state="disabled")

    mode_frame = tk.LabelFrame(win, text="Baseline Mode",
                               padx=8, pady=4)
    mode_frame.grid(row=len(defaults), column=0, columnspan=2,
                    padx=8, pady=8, sticky="we")
    tk.Radiobutton(mode_frame,
                   text="Fixed value  (subtract the Baseline above)",
                   variable=mode_var, value="fixed",
                   command=_on_mode_change).pack(anchor="w")
    tk.Radiobutton(mode_frame,
                   text="Region mean (draw a region in detection window;\n"
                        "                       per-frame region average is subtracted)",
                   variable=mode_var, value="region", justify="left",
                   command=_on_mode_change).pack(anchor="w")

    tk.Label(
        win,
        text="Photon = Sensitivity × (FOV − Baseline) / EM_Gain / QE",
        fg="gray",
    ).grid(row=len(defaults) + 1, column=0, columnspan=2,
           padx=8, pady=(10, 2))

    def _ok():
        try:
            for lab, (var, _ent) in entries.items():
                # Read whatever is in the entry, even if disabled
                result[lab] = float(var.get())
            result["Baseline Mode"] = mode_var.get()
            confirmed[0] = True
            win.destroy()
        except ValueError:
            messagebox.showerror("Input Error", "All fields must be numeric.",
                                 parent=win)

    def _cancel():
        win.destroy()

    bf = tk.Frame(win)
    bf.grid(row=len(defaults) + 2, column=0, columnspan=2, pady=10)
    tk.Button(bf, text="OK", width=10, command=_ok).pack(side="left", padx=8)
    tk.Button(bf, text="Cancel", width=10, command=_cancel).pack(side="left",
                                                                  padx=8)

    win.protocol("WM_DELETE_WINDOW", _cancel)
    win.mainloop()

    if not confirmed[0]:
        print("Parameter input cancelled. Exiting.")
        sys.exit(0)
    return result


def convert_to_photons(fov, sensitivity, baseline, em_gain, qe,
                       clip_negative=True):
    """
    Convert raw camera ADU to photon counts.
        Photon = Sensitivity * (FOV - Baseline) / EM_Gain / QE

    If `clip_negative` is True (default), values < 0 after subtraction are
    clipped to 0 (photons are physically non-negative). Set to False when
    the caller plans to subtract additional offsets (e.g. region mean) and
    will clip at the end.
    """
    out = (sensitivity * (fov - baseline) / em_gain / qe).astype(np.float32)
    if clip_negative:
        np.maximum(out, 0.0, out=out)
    return out


# ==========================================================================
# Helpers for region-mean baseline
# ==========================================================================
def _normalize_region(region, h, w):
    """
    Normalize a (x0, y0, x1, y1) region to inclusive integer bounds clipped
    to image size. Returns (x0, y0, x1, y1) or None if invalid/empty.
    """
    if region is None:
        return None
    x0, y0, x1, y1 = region
    x0, x1 = sorted([int(round(x0)), int(round(x1))])
    y0, y1 = sorted([int(round(y0)), int(round(y1))])
    x0 = max(0, x0); x1 = min(w - 1, x1)
    y0 = max(0, y0); y1 = min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return None
    return (x0, y0, x1, y1)


def _per_frame_region_means(stack, region):
    """
    Compute per-frame mean within `region` (x0, y0, x1, y1) over a 3-D stack.
    Returns 1-D array of length n_frames, or None if region is None.
    """
    if region is None:
        return None
    x0, y0, x1, y1 = region
    return stack[:, y0:y1 + 1, x0:x1 + 1].mean(axis=(1, 2)).astype(np.float32)


def _subtract_offset_inplace(stack, offsets):
    """
    Subtract a per-frame offset from a 3-D stack IN PLACE and clip < 0 to 0.
    Avoids allocating a second full-size copy of the stack.
    """
    stack -= offsets[:, None, None]
    np.maximum(stack, 0.0, out=stack)
    return stack


# ==========================================================================
# Step 3 — Spot detection (Picasso-like)
# ==========================================================================
def detect_spots_single_frame(image, box_size, min_net_gradient,
                              min_distance=None):
    """
    Detect bright spots via local net-gradient maxima.

    Parameters
    ----------
    image : 2D array (already photon-converted & baseline-subtracted)
    box_size : int (odd)
        Window used to compute the net gradient (sum-of-box minus local
        background). Should match the typical spot size; controls how much
        signal is integrated for the score map.
    min_net_gradient : float
        Threshold on the net gradient — only peaks above this are kept.
    min_distance : int or None
        Minimum allowed Chebyshev (L∞) distance between two detected spots,
        AND the half-size of the local-maximum search neighborhood.
        - Smaller → more closely-spaced spots will both survive.
        - `min_distance=1` means only EXACT duplicates are suppressed (most
          permissive — useful for very dense fields).
        - Default (when None): max(box_size // 2, 1)  — legacy behaviour.

        The previous version always used `box_size // 2`, which caused
        spots closer than ~box_size/2 px to be merged.
    """
    half = box_size // 2
    h, w = image.shape

    if min_distance is None:
        min_distance = max(half, 1)
    min_distance = max(1, int(min_distance))

    # 1) Net gradient: signal accumulated in box_size window minus local bg.
    kernel = np.ones((box_size, box_size), dtype=np.float32)
    local_sum = ndimage.convolve(image, kernel, mode="constant", cval=0.0)

    bg_size = max(box_size * 3, 15)
    bg_kernel = np.ones((bg_size, bg_size), dtype=np.float32) / (bg_size * bg_size)
    bg_mean = ndimage.convolve(image, bg_kernel, mode="reflect")
    net_gradient = local_sum - bg_mean * (box_size * box_size)

    # 2) Local maxima within a (2*min_distance + 1) neighborhood.
    #    This is INDEPENDENT of box_size — that's the whole point.
    nb = max(2 * min_distance + 1, 3)
    local_max = ndimage.maximum_filter(net_gradient, size=nb)
    mask = (net_gradient == local_max) & (net_gradient > min_net_gradient)

    # 3) Edge clipping (need full box for score, so clip by box_size//2).
    mask[:half, :] = False
    mask[-half:, :] = False
    mask[:, :half] = False
    mask[:, -half:] = False

    ys, xs = np.where(mask)
    if len(xs) > 0:
        return _nms_spots(xs, ys, net_gradient, min_distance)
    return np.empty((0, 2), dtype=np.float32)


def _nms_spots(xs, ys, score_map, min_distance):
    """
    Greedy non-max suppression by Chebyshev distance.
    A spot suppresses all candidates strictly closer than `min_distance`.
    """
    scores = score_map[ys, xs]
    order = np.argsort(-scores)
    keep_x, keep_y = [], []
    suppressed = np.zeros(len(xs), dtype=bool)
    for idx in order:
        if suppressed[idx]:
            continue
        cx, cy = xs[idx], ys[idx]
        keep_x.append(cx)
        keep_y.append(cy)
        suppressed |= np.maximum(np.abs(xs - cx), np.abs(ys - cy)) < min_distance
    return np.column_stack([keep_x, keep_y]).astype(np.float32)


# ---------- Interactive detection preview ----------
def interactive_preview(fov_sum, baseline_mode="fixed"):
    """
    Interactive preview with sliders for Box Size, Threshold, Frame, and ROI.

    If baseline_mode == "region": user can drag the LEFT mouse button on the
    image to define a baseline region. The per-frame mean inside that region
    is subtracted from the displayed frame BEFORE detection. Right-click on
    the image to zoom into a spot. Click "Clear Region" to remove the region.

    If baseline_mode == "fixed": legacy behaviour — left-click to zoom.

    Returns: (box_size, threshold, roi_size, region)
      region: (x0, y0, x1, y1) in pixel indices or None
    """
    n_frames, h, w = fov_sum.shape
    init_box, init_thresh = 7, 500.0
    init_roi = 11
    init_min_dist = 3   # ★ default minimum spot separation (px). Smaller →
                        #   denser spots resolvable. Was implicitly box_size//2.
    max_thresh = max(np.std(fov_sum[0]) * 50, 5000)

    state = {
        "box_size": init_box,
        "threshold": init_thresh,
        "frame_idx": 0,
        "roi_size": init_roi,
        "min_distance": init_min_dist,        # ★ new
        "confirmed": False,
        "region": None,         # (x0, y0, x1, y1) or None
        "region_means": None,   # per-frame means of fov_sum within region
    }

    fig, axes = plt.subplots(1, 2, figsize=(14 * _SSCALE, 7 * _SSCALE))
    bottom_pad = 0.48 if baseline_mode == "region" else 0.42
    plt.subplots_adjust(bottom=bottom_pad, top=0.93)

    ax_img, ax_zoom = axes
    ax_img.set_title("Detected Spots (frame 0)")

    def _display_frame(fi):
        """Frame for both display and detection (region-mean subtracted if applicable).
        Negative values after subtraction are clipped to 0 (photons can't be < 0)."""
        frame = fov_sum[fi]
        if baseline_mode == "region" and state["region_means"] is not None:
            frame = frame - state["region_means"][fi]
            frame = np.maximum(frame, 0.0)
        return frame

    init_frame = _display_frame(0)
    im = ax_img.imshow(init_frame, cmap="gray", interpolation="nearest",
                       vmin=np.percentile(init_frame, 1),
                       vmax=np.percentile(init_frame, 99.5))
    ax_zoom.set_title("Zoom (right-click on a spot)" if baseline_mode == "region"
                      else "Zoom (click a spot)")

    # ---- 5 sliders: Box Size, Min Distance, Threshold, Frame, ROI Size ----
    if baseline_mode == "region":
        ax_box  = plt.axes([0.10, 0.40, 0.55, 0.022])
        ax_md   = plt.axes([0.10, 0.355, 0.55, 0.022])
        ax_thr  = plt.axes([0.10, 0.31, 0.55, 0.022])
        ax_frm  = plt.axes([0.10, 0.265, 0.55, 0.022])
        ax_roi  = plt.axes([0.10, 0.22, 0.55, 0.022])
    else:
        ax_box  = plt.axes([0.15, 0.34, 0.55, 0.025])
        ax_md   = plt.axes([0.15, 0.285, 0.55, 0.025])
        ax_thr  = plt.axes([0.15, 0.23, 0.55, 0.025])
        ax_frm  = plt.axes([0.15, 0.175, 0.55, 0.025])
        ax_roi  = plt.axes([0.15, 0.12, 0.55, 0.025])

    s_box = Slider(ax_box, "Box Size",     3, 21,
                   valinit=init_box, valfmt='%0.0f')
    s_md  = Slider(ax_md,  "Min Distance", 1, 15,
                   valinit=init_min_dist, valfmt='%0.0f')
    s_thr = Slider(ax_thr, "Threshold",    0, max_thresh, valinit=init_thresh)
    s_frm = Slider(ax_frm, "Frame",        0, max(n_frames - 1, 1),
                   valinit=0, valfmt='%0.0f')
    s_roi = Slider(ax_roi, "ROI Size",     5, 31,
                   valinit=init_roi, valfmt='%0.0f')

    # ---- Buttons ----
    if baseline_mode == "region":
        ax_conf  = plt.axes([0.78, 0.355, 0.12, 0.05])
        ax_canc  = plt.axes([0.78, 0.285, 0.12, 0.05])
        ax_clear = plt.axes([0.78, 0.215, 0.12, 0.05])
        btn_clear = Button(ax_clear, "Clear Region")
    else:
        ax_conf = plt.axes([0.78, 0.27, 0.12, 0.05])
        ax_canc = plt.axes([0.78, 0.18, 0.12, 0.05])
    btn_conf = Button(ax_conf, "Confirm")
    btn_canc = Button(ax_canc, "Cancel")

    count_txt = fig.text(0.78, 0.43 if baseline_mode == "region" else 0.36,
                         "Spots: 0", fontsize=11, fontweight="bold")
    roi_txt = fig.text(0.78, 0.10 if baseline_mode == "region" else 0.08,
                       f"ROI: {init_roi}×{init_roi}",
                       fontsize=9, color="blue")
    md_txt = fig.text(0.78, 0.06 if baseline_mode == "region" else 0.04,
                      f"Min dist: {init_min_dist} px",
                      fontsize=9, color="purple")
    # ★ Hint: how to recover closely-spaced spots
    fig.text(0.05, 0.005,
             "★ For dense / closely-spaced spots: lower BOTH 'Box Size' "
             "(try 3) AND 'Min Distance' (try 1).",
             fontsize=8.5, color="darkgreen", style="italic")

    region_info_txt = None
    if baseline_mode == "region":
        fig.text(0.10, 0.13,
                 "Region mode  ·  LEFT-drag on image to select baseline region "
                 "·  RIGHT-click to zoom",
                 fontsize=9, color="darkred")
        region_info_txt = fig.text(0.10, 0.095,
                                   "Region: (none — drag on image to select)",
                                   fontsize=9, color="black")

    rects = []          # detection result rectangles
    region_patch = [None]  # the cyan dashed region rectangle (mirror of selector)

    # ---------- update display + detection ----------
    def _update(_val=None):
        bs = int(round(s_box.val))
        if bs % 2 == 0:
            bs += 1
        thr = s_thr.val
        fi = int(round(s_frm.val))
        rs = int(round(s_roi.val))
        if rs % 2 == 0:
            rs += 1
        md = max(1, int(round(s_md.val)))
        state.update(box_size=bs, threshold=thr, frame_idx=fi,
                     roi_size=rs, min_distance=md)

        frame = _display_frame(fi)
        im.set_data(frame)
        im.set_clim(np.percentile(frame, 1), np.percentile(frame, 99.5))
        title = f"Detected Spots (frame {fi})"
        if baseline_mode == "region" and state["region_means"] is not None:
            title += f"  ·  region mean = {state['region_means'][fi]:.2f}"
        ax_img.set_title(title)

        # Remove old detection rectangles
        for r in rects:
            try:
                r.remove()
            except Exception:
                pass
        rects.clear()

        # Detection on (possibly baseline-corrected) frame
        coords = detect_spots_single_frame(frame, bs, thr, min_distance=md)
        half_roi = rs // 2
        for cx, cy in coords:
            rect = Rectangle((cx - half_roi, cy - half_roi), rs, rs,
                              lw=1, edgecolor="lime", facecolor="none")
            ax_img.add_patch(rect)
            rects.append(rect)
        count_txt.set_text(f"Spots: {len(coords)}")
        roi_txt.set_text(f"ROI: {rs}×{rs}")
        md_txt.set_text(f"Min dist: {md} px")

        fig.canvas.draw_idle()

    s_box.on_changed(_update)
    s_md.on_changed(_update)
    s_thr.on_changed(_update)
    s_frm.on_changed(_update)
    s_roi.on_changed(_update)

    # ---------- Mouse handling ----------
    # We need to distinguish a click (for zoom) from a drag (region select).
    press_pos = {"xy": None, "button": None}

    def _on_press(event):
        if event.inaxes != ax_img:
            press_pos["xy"] = None
            press_pos["button"] = None
            return
        press_pos["xy"] = (event.xdata, event.ydata)
        press_pos["button"] = event.button

    def _do_zoom(cx, cy):
        rs = state["roi_size"]
        half = rs // 2
        frame = _display_frame(state["frame_idx"])
        hh, ww = frame.shape
        cx = int(round(cx)); cy = int(round(cy))
        roi = frame[max(cy - half, 0):min(cy + half + 1, hh),
                     max(cx - half, 0):min(cx + half + 1, ww)]
        ax_zoom.clear()
        ax_zoom.imshow(roi, cmap="hot", interpolation="nearest")
        ax_zoom.set_title(f"Zoom @ ({cx}, {cy})  [{rs}×{rs}]")
        fig.canvas.draw_idle()

    def _on_release(event):
        if event.inaxes != ax_img or press_pos["xy"] is None:
            press_pos["xy"] = None
            return
        x0, y0 = press_pos["xy"]
        btn = press_pos["button"]
        press_pos["xy"] = None
        press_pos["button"] = None

        if event.xdata is None or event.ydata is None:
            return
        dx = event.xdata - x0
        dy = event.ydata - y0
        moved = (abs(dx) > 2 or abs(dy) > 2)

        if baseline_mode == "region":
            # left button + drag is handled by RectangleSelector → don't zoom
            if btn == 1 and moved:
                return
            # left click (no drag) → ignore (avoid accidental zoom while clicking
            # near image)
            if btn == 1 and not moved:
                return
            # right click → zoom
            if btn == 3 and not moved:
                _do_zoom(event.xdata, event.ydata)
        else:
            # legacy: any click = zoom (unless it's a drag, which shouldn't
            # happen but be safe)
            if not moved:
                _do_zoom(event.xdata, event.ydata)

    fig.canvas.mpl_connect("button_press_event", _on_press)
    fig.canvas.mpl_connect("button_release_event", _on_release)

    # ---------- RectangleSelector for region mode ----------
    selector = [None]
    if baseline_mode == "region":
        def _on_select(eclick, erelease):
            if (eclick.xdata is None or erelease.xdata is None or
                    eclick.ydata is None or erelease.ydata is None):
                return
            reg = _normalize_region(
                (eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata),
                h, w)
            if reg is None:
                return
            x0, y0, x1, y1 = reg
            if (x1 - x0) < 1 or (y1 - y0) < 1:
                return
            state["region"] = reg
            state["region_means"] = _per_frame_region_means(fov_sum, reg)
            mn = state["region_means"]
            region_info_txt.set_text(
                f"Region: ({x0}, {y0}) → ({x1}, {y1})  "
                f"size {x1 - x0 + 1}×{y1 - y0 + 1}  "
                f"·  mean range [{mn.min():.2f}, {mn.max():.2f}]")

            # Mirror the selection as a persistent dashed cyan rectangle
            if region_patch[0] is not None:
                try:
                    region_patch[0].remove()
                except Exception:
                    pass
                region_patch[0] = None
            patch = Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1,
                              lw=1.5, edgecolor="cyan", facecolor="none",
                              linestyle="--")
            ax_img.add_patch(patch)
            region_patch[0] = patch

            _update()

        # matplotlib >= 3.5 uses `props`; older uses `rectprops` and `drawtype`
        try:
            selector[0] = RectangleSelector(
                ax_img, _on_select,
                useblit=True, button=[1],
                minspanx=2, minspany=2,
                spancoords='pixels',
                interactive=True,
                props=dict(facecolor='cyan', edgecolor='cyan',
                           alpha=0.15, linestyle='--', linewidth=1.5))
        except TypeError:
            selector[0] = RectangleSelector(
                ax_img, _on_select,
                drawtype='box', useblit=True, button=[1],
                minspanx=2, minspany=2,
                spancoords='pixels',
                interactive=True,
                rectprops=dict(facecolor='cyan', edgecolor='cyan',
                               alpha=0.15, linestyle='--', linewidth=1.5))

        def _clear_region(_e):
            state["region"] = None
            state["region_means"] = None
            if region_patch[0] is not None:
                try:
                    region_patch[0].remove()
                except Exception:
                    pass
                region_patch[0] = None
            try:
                selector[0].set_visible(False)
                selector[0].update()
            except Exception:
                pass
            region_info_txt.set_text("Region: (none — drag on image to select)")
            _update()

        btn_clear.on_clicked(_clear_region)

    # ---------- Confirm / Cancel ----------
    def _confirm(_e):
        if baseline_mode == "region" and state["region"] is None:
            print("[Warning] Region mode selected but no region drawn — "
                  "no baseline will be subtracted.")
        state["confirmed"] = True
        plt.close(fig)

    def _cancel(_e):
        plt.close(fig)

    btn_conf.on_clicked(_confirm)
    btn_canc.on_clicked(_cancel)

    _update()
    plt.show(block=True)

    if not state["confirmed"]:
        print("Detection cancelled. Exiting.")
        sys.exit(0)

    return (state["box_size"], state["threshold"],
            state["roi_size"], state["region"], state["min_distance"])


# ---------- Detect all frames ----------
def detect_all_frames(fov_sum, box_size, threshold, min_distance=None):
    n_frames = fov_sum.shape[0]
    all_det = []
    for f in range(n_frames):
        if f % 100 == 0:
            print(f"  Detecting frame {f}/{n_frames} ...")
        coords = detect_spots_single_frame(
            fov_sum[f], box_size, threshold, min_distance=min_distance)
        if len(coords) > 0:
            fc = np.full((len(coords), 1), f, dtype=np.float32)
            all_det.append(np.hstack([fc, coords]))
    detections = (np.vstack(all_det) if all_det
                  else np.empty((0, 3), dtype=np.float32))
    print(f"  Total detections: {len(detections)}  "
          f"(≈ {len(detections) / max(n_frames, 1):.1f} per frame)")
    return detections


# ---------- Crop ROIs ----------
def crop_rois(stack, detections, box_size):
    half = box_size // 2
    _, h, w = stack.shape
    n = len(detections)
    rois = np.zeros((n, box_size, box_size), dtype=np.float32)
    for i, (frame, cx, cy) in enumerate(detections):
        f, ix, iy = int(frame), int(round(cx)), int(round(cy))
        sy0, sy1 = max(iy-half, 0), min(iy+half+1, h)
        sx0, sx1 = max(ix-half, 0), min(ix+half+1, w)
        dy0 = sy0 - (iy - half)
        dy1 = box_size - ((iy + half + 1) - sy1)
        dx0 = sx0 - (ix - half)
        dx1 = box_size - ((ix + half + 1) - sx1)
        rois[i, dy0:dy1, dx0:dx1] = stack[f, sy0:sy1, sx0:sx1]
    return rois


# ---------- Save ROI TIFF safely ----------
def save_rois_tiff(out_dir, key, rois, max_rois=TIFF_MAX_ROIS):
    """
    Write ROIs to TIFF without ever crashing the pipeline.

    - Always uses BigTIFF (no 4 GB limit).
    - If len(rois) > max_rois, writes only the first `max_rois` ROIs as a
      preview file named rois_<key>_first<max_rois>.tif. The full data is in
      the .npy file.
    - Any error is caught and reported; the .npy output is unaffected.
    """
    tag = key.lower()
    n = len(rois)
    if n == 0:
        print(f"  [Note] {key}: no ROIs — TIFF skipped.")
        return None
    try:
        if max_rois is None or n <= max_rois:
            tif_path = os.path.join(out_dir, f"rois_{tag}.tif")
            tifffile.imwrite(tif_path, rois, bigtiff=True)
            print(f"  {key}: TIFF written ({n} ROIs) → {os.path.basename(tif_path)}")
        else:
            tif_path = os.path.join(out_dir, f"rois_{tag}_first{max_rois}.tif")
            tifffile.imwrite(tif_path, rois[:max_rois], bigtiff=True)
            print(f"  {key}: {n} ROIs — TIFF preview contains only the first "
                  f"{max_rois} → {os.path.basename(tif_path)}  "
                  f"(full data: rois_{tag}.npy)")
        return tif_path
    except Exception as e:
        print(f"  [Warning] Could not write TIFF for {key}: {e}  "
              f"(.npy was saved)")
        return None


# ==========================================================================
# Main
# ==========================================================================
def main():
    print("=" * 60)
    print("SiLM Spot Detection & ROI Extraction Tool (3/4 FOV)")
    print("=" * 60)

    # Step 1 — auto-detect 3 or 4 FOV
    print("\n[Step 1] Select folder and load TIFF stacks ...")
    folder, fov_dict = select_folder_and_load()
    fov_keys = sorted(fov_dict.keys())
    num_fovs = len(fov_keys)
    for key in fov_keys:
        print(f"  {key}: {fov_dict[key].shape}")
    print(f"  → {num_fovs}-FOV mode")

    # Step 1b — preview
    print(f"\n[Step 1b] FOV preview — {num_fovs} separate windows.")
    print("  Enter frame # → Show Frame.  Click 'Proceed to Detection' when done.")
    preview_fov_frames(fov_dict)

    # Step 2 — photon conversion
    print("\n[Step 2] Parameter input & photon conversion ...")
    p = get_parameters()
    emg, bl, qe, sens, px = (
        p["EM Gain"], p["Baseline"], p["QE"], p["Sensitivity"], p["Pixel (nm)"]
    )
    baseline_mode = p.get("Baseline Mode", "fixed")
    print(f"  EMG={emg}  Baseline={bl}  QE={qe}  Sens={sens}  Pixel={px} nm")
    print(f"  Baseline Mode: {baseline_mode}")

    # Convert each FOV to photons.
    # In "region" mode we don't subtract a fixed baseline here — the per-frame
    # region mean (computed in the photon domain after the user draws a region)
    # will be subtracted later instead. We also defer the negative clip until
    # after the region-mean subtraction.
    # Raw ADU stacks are freed one by one to reduce peak memory.
    fov_photons = {}
    for key in fov_keys:
        if baseline_mode == "fixed":
            fov_photons[key] = convert_to_photons(fov_dict[key], sens, bl, emg, qe,
                                                  clip_negative=True)
        else:
            fov_photons[key] = convert_to_photons(fov_dict[key], sens, 0.0, emg, qe,
                                                  clip_negative=False)
        del fov_dict[key]          # ★ free raw stack as soon as it's converted
        gc.collect()
    del fov_dict

    # Sum all FOVs (in photon domain) — accumulate in place to save memory
    fov_sum = fov_photons[fov_keys[0]].copy()
    for key in fov_keys[1:]:
        fov_sum += fov_photons[key]

    nf, hh, ww = fov_sum.shape
    print(f"  FOV_sum ({num_fovs} FOV): frames={nf}, H={hh}, W={ww}")

    # Step 3 — detection
    print("\n[Step 3] Spot detection ...")
    box_size, threshold, roi_size, region, min_distance = interactive_preview(
        fov_sum, baseline_mode=baseline_mode)
    print(f"  Params: box_size={box_size}, threshold={threshold:.1f}, "
          f"roi_size={roi_size}, min_distance={min_distance}")

    # If region mode + region drawn: subtract per-frame region mean from
    # fov_sum (used for detection) AND from each FOV stack (used for ROI crop).
    # Negative values after subtraction are clipped to 0 (done in place).
    if baseline_mode == "region" and region is not None:
        region = _normalize_region(region, hh, ww)
        print(f"  Region: x∈[{region[0]}, {region[2]}], "
              f"y∈[{region[1]}, {region[3]}]  → subtracting per-frame mean")

        sum_means = _per_frame_region_means(fov_sum, region)
        _subtract_offset_inplace(fov_sum, sum_means)

        for key in fov_keys:
            means = _per_frame_region_means(fov_photons[key], region)
            _subtract_offset_inplace(fov_photons[key], means)
            print(f"    {key}: region-mean range "
                  f"[{means.min():.2f}, {means.max():.2f}]  → clipped ≥ 0")
    elif baseline_mode == "region":
        print("  [Note] No region drawn — proceeding without baseline "
              "subtraction.")

    print("  Running detection on all frames ...")
    detections = detect_all_frames(fov_sum, box_size, threshold,
                                   min_distance=min_distance)
    del fov_sum
    gc.collect()

    print(f"\n  detections.shape = {detections.shape}")
    print("  Columns: [frame, x(col), y(row)]  —  origin top-left, image[y,x]")

    # Output folder — create now and save detections immediately
    out = os.path.join(folder, "detection_results")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "detections.npy"), detections)
    print(f"  Saved detections.npy → {out}")

    # Crop ROIs per FOV → save .npy immediately → free the photon stack
    print(f"\n  Cropping ROIs ({roi_size}×{roi_size}) ...")
    roi_dict = {}
    for key in fov_keys:
        rois = crop_rois(fov_photons[key], detections, roi_size)
        np.save(os.path.join(out, f"rois_{key.lower()}.npy"), rois)
        print(f"  ROI {key}: {rois.shape}  → rois_{key.lower()}.npy saved")
        roi_dict[key] = rois
        del fov_photons[key]       # ★ photon stack no longer needed
        gc.collect()

    # TIFF export (safe: BigTIFF + preview subset for huge stacks)
    print("\n  Writing TIFF files ...")
    for key in fov_keys:
        save_rois_tiff(out, key, roi_dict[key], TIFF_MAX_ROIS)

    # Save baseline-mode metadata for traceability
    meta = {
        "baseline_mode": baseline_mode,
        "fixed_baseline": float(bl) if baseline_mode == "fixed" else None,
        "region": (list(region)
                   if (baseline_mode == "region" and region is not None)
                   else None),
        "box_size": int(box_size),
        "min_distance": int(min_distance),
        "threshold": float(threshold),
        "roi_size": int(roi_size),
        "em_gain": float(emg),
        "qe": float(qe),
        "sensitivity": float(sens),
        "pixel_nm": float(px),
        "num_fovs": int(num_fovs),
        "n_frames": int(nf),
        "n_detections": int(len(detections)),
        "tiff_max_rois": TIFF_MAX_ROIS,
    }
    try:
        with open(os.path.join(out, "params.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    except Exception as e:
        print(f"  [Warning] Could not save params.json: {e}")

    print(f"\n  Saved to: {out}")

    # Quick summary figure
    if len(detections) > 0:
        try:
            fig, axes = plt.subplots(1, num_fovs,
                                     figsize=(5 * num_fovs * _SSCALE, 5 * _SSCALE))
            if num_fovs == 1:
                axes = [axes]
            for ax, key in zip(axes, fov_keys):
                rois = roi_dict[key]
                if len(rois):
                    ax.imshow(rois[0], cmap="hot", interpolation="nearest")
                ax.set_title(f"{key} first ROI")
                ax.axis("off")
            title = (f"{len(detections)} spots | ROI {roi_size}×{roi_size} "
                     f"| {num_fovs} FOV | baseline: {baseline_mode}")
            plt.suptitle(title)
            plt.tight_layout()
            plt.savefig(os.path.join(out, "preview.png"), dpi=150)
            plt.show()
        except Exception as e:
            print(f"  [Warning] Could not create summary figure: {e}")

    print("\nDone!")
    return detections, roi_dict


if __name__ == "__main__":
    main()
