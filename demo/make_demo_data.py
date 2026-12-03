"""
make_demo_data.py — create the small simulated SiLM demo dataset.

    python demo/make_demo_data.py            (writes demo/data/)

The dataset is generated from a fixed random seed, so it is identical on
every computer. It imitates the output of Step 1 (multi_fov_align.py):
three aligned FOV stacks, one per illumination angle.

  FOV1_spline_align.tif … FOV3_spline_align.tif   uint16, 200 × 128 × 128 (≈ 6.6 MB each)
  ground_truth.csv                                 frame, x_px, y_px, z_nm, photons
  demo_params.json                                 every parameter used below

Model (the same one the pipeline fits):
  photons in FOV m = T_m · A · [1 + |r_m|² + 2|r_m| cos(zfact_m · z + arg r_m)]
  spread over the pixels by a pixel-integrated Gaussian PSF (σ = 1.3 px),
  plus a uniform background, Poisson noise, EMCCD gain, offset and read noise.
"""
# Author: LI Hangfeng

import json
import os
import sys

import numpy as np
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

PARAMS = {
    "seed": 7,
    "n_frames": 200,
    "height": 128,
    "width": 128,
    "grid_spacing_px": 13,          # emitters on a jittered grid, never overlapping
    "on_probability": 0.25,         # chance an emitter is on in a given frame
    "photons_min": 400.0,           # amplitude A (photons, before the SiLM factor)
    "photons_max": 1200.0,
    "z_min_nm": 20.0,
    "z_max_nm": 280.0,
    "psf_sigma_px": 1.3,
    "background_photons": 8.0,      # per pixel per frame
    "angles_deg": [0.0, 20.0, 35.0],
    "wavelength_nm": 639.0,
    "oxide_nm": 481.0,
    "pixel_nm": 100.0,
    "fov_transmission": [1.0, 0.85, 1.15],   # betas in the pipeline = 1 / transmission
    "camera": {"EM Gain": 100.0, "Baseline": 100.0, "QE": 0.9, "Sensitivity": 4.0,
               "read_noise_adu": 2.0},
}


def make(out_dir=os.path.join(HERE, "data"), params=PARAMS, verbose=True):
    import tifffile
    from silm_pipeline import compute_silm_optics

    p = params
    rng = np.random.default_rng(p["seed"])
    H, W, F = p["height"], p["width"], p["n_frames"]
    nfov = len(p["angles_deg"])
    absr, angr, zf = compute_silm_optics(p["angles_deg"], p["wavelength_nm"], p["oxide_nm"])

    g = p["grid_spacing_px"]
    gx, gy = np.meshgrid(np.arange(12, W - 10, g), np.arange(12, H - 10, g))
    ex = gx.ravel() + rng.uniform(-2, 2, gx.size)
    ey = gy.ravel() + rng.uniform(-2, 2, gy.size)
    ez = rng.uniform(p["z_min_nm"], p["z_max_nm"], ex.size)
    trans = np.asarray(p["fov_transmission"])
    sig = p["psf_sigma_px"]
    s2 = np.sqrt(2) * sig
    pix = np.arange(W)

    stacks = np.zeros((nfov, F, H, W), np.float32)
    truth = []
    for f in range(F):
        on = np.where(rng.random(ex.size) < p["on_probability"])[0]
        amp = rng.uniform(p["photons_min"], p["photons_max"], on.size)
        for i, a in zip(on, amp):
            bx = 0.5 * (erf((pix + 0.5 - ex[i]) / s2) - erf((pix - 0.5 - ex[i]) / s2))
            by = 0.5 * (erf((pix + 0.5 - ey[i]) / s2) - erf((pix - 0.5 - ey[i]) / s2))
            psf = np.outer(by, bx)
            for m in range(nfov):
                e = 1 + absr[m] ** 2 + 2 * absr[m] * np.cos(zf[m] * ez[i] + angr[m])
                stacks[m, f] += trans[m] * a * e * psf
            truth.append((f, ex[i], ey[i], ez[i], a))

    cam = p["camera"]
    photons = rng.poisson(stacks + p["background_photons"]).astype(np.float32)
    adu = photons * cam["QE"] * cam["EM Gain"] / cam["Sensitivity"] + cam["Baseline"]
    adu += rng.normal(0, cam["read_noise_adu"], adu.shape)
    adu = np.clip(np.round(adu), 0, 65535).astype(np.uint16)

    os.makedirs(out_dir, exist_ok=True)
    for m in range(nfov):
        tifffile.imwrite(os.path.join(out_dir, f"FOV{m + 1}_spline_align.tif"), adu[m])
    np.savetxt(os.path.join(out_dir, "ground_truth.csv"), np.array(truth),
               delimiter=",", header="frame,x_px,y_px,z_nm,photons", comments="",
               fmt=["%d", "%.4f", "%.4f", "%.3f", "%.1f"])
    with open(os.path.join(out_dir, "demo_params.json"), "w") as fh:
        json.dump(p, fh, indent=2)
    if verbose:
        print(f"Demo data written to {out_dir}")
        print(f"  {nfov} FOV stacks of {F} frames × {H} × {W} px, "
              f"{len(truth)} emitter-frames, z = {p['z_min_nm']:.0f}–{p['z_max_nm']:.0f} nm")
    return out_dir


if __name__ == "__main__":
    make()
