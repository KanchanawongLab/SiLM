"""
CPU-only self-test for the SiLM toolkit (no GPU needed).

    python tests/test_cpu.py

Checks, on simulated data with a known answer:
  1. The three Fresnel implementations (pipeline, viewer, field simulator) agree.
  2. The CPU z fit (same algorithm as silm_lse_zrange.dll) recovers z.
  3. GMM multi-FOV alignment recovers a known shift / scale / rotation.
  4. The image warp places spots where the point transform says they go.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# silm_viewer selects the Qt5Agg backend on import, so import it first.
from silm_viewer import compute_silm_params  # noqa: E402

results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def test_optics():
    from silm_pipeline import compute_silm_optics
    from silm_field_simulator import silm_reflection_terms
    worst = 0.0
    for wl, (n, nox, nsi) in [(639, (1.331, 1.456, 3.856)), (488, (1.331, 1.463, 4.367))]:
        angles = [0, 15, 30, 45]
        a1 = compute_silm_optics(angles, wl, 481.0)
        a2 = compute_silm_params(angles, wl, n, nox, nsi, 481.0)
        a3 = silm_reflection_terms(wavelength=wl, dox=481.0, thetabarray_deg=angles,
                                   nbuffer=n, nspacer=nox, nsi=nsi)
        r = lambda a: a[0] * np.exp(1j * a[1])
        worst = max(worst, np.abs(r(a1) - r(a2)).max(), np.abs(r(a1) - r(a3)).max())
    check("Fresnel r_TE, 3 implementations", worst < 1e-5, f"max difference {worst:.1e}")


def test_zfit():
    from silm_pipeline import compute_silm_optics
    from silm_zfit_cpu import fit_z_cpu
    rng = np.random.default_rng(1)
    for angles in ([0, 20, 35], [5, 15, 25, 40]):
        absr, angr, zf = compute_silm_optics(angles, 639.0, 481.0)
        n = 1000
        z = rng.uniform(20, 280, n)
        A = rng.uniform(300, 1500, n)
        E = 1 + absr[None] ** 2 + 2 * absr[None] * np.cos(zf[None] * z[:, None] + angr[None])
        data = rng.poisson(A[:, None] * E).astype(np.float32)
        res, err = fit_z_cpu(data, absr, angr, zf, 0.0, 300.0, n_z_starts=100, iterations=100)
        med = np.median(np.abs(res[:, 0] - z))
        crlb = np.median(np.sqrt(np.abs(err[:, 1])))
        check(f"z fit, {len(angles)} angles", med < 3 * crlb,
              f"median |z error| {med:.2f} nm, median CRLB {crlb:.2f} nm")


def test_alignment():
    from multi_fov_align import gmm_align_cpu, warp_fov_doc
    from scipy.special import erf
    rng = np.random.default_rng(11)

    def inverse(X, Y, p):
        dx, dy, xs, ys, a = p
        ca, sa = np.cos(a), np.sin(a)
        return (X * ca - Y * sa - dx) / xs, (X * sa + Y * ca - dy) / ys

    p = np.array([1.7, -2.3, 1.004, 0.997, 0.0012])
    X = rng.uniform(10, 190, 300); Y = rng.uniform(10, 190, 300)
    x1, y1 = inverse(X, Y, p)
    est = gmm_align_cpu([(X, Y, np.full(300, 0.3), np.full(300, 0.3))],
                        [(x1 + rng.normal(0, 0.05, 300), y1 + rng.normal(0, 0.05, 300))])[0]
    e = np.abs(est - p)
    check("GMM alignment", e[0] < 0.05 and e[1] < 0.05 and e[2:4].max() < 1e-3 and e[4] < 5e-4,
          f"|err| dx {e[0]:.3f} dy {e[1]:.3f} px, scale {e[2:4].max():.1e}, angle {e[4]:.1e} rad")

    H = W = 120; pxa = np.arange(W)
    Xs = np.array([30.3, 60.7, 90.2, 45.5]); Ys = np.array([35.1, 80.6, 50.4, 95.8])
    img = np.zeros((H, W))
    for x, y in zip(*inverse(Xs, Ys, p)):
        bx = 0.5 * (erf((pxa + .5 - x) / (np.sqrt(2) * 1.3)) - erf((pxa - .5 - x) / (np.sqrt(2) * 1.3)))
        by = 0.5 * (erf((pxa + .5 - y) / (np.sqrt(2) * 1.3)) - erf((pxa - .5 - y) / (np.sqrt(2) * 1.3)))
        img += 3000 * np.outer(by, bx)
    out = warp_fov_doc(img, dict(dx=p[0], dy=p[1], x_scale=p[2], y_scale=p[3], angle=p[4])).astype(float)
    errs = []
    for x, y in zip(Xs, Ys):
        ix, iy = int(round(x)), int(round(y))
        w = out[iy - 3:iy + 4, ix - 3:ix + 4]
        yy, xx = np.mgrid[iy - 3:iy + 4, ix - 3:ix + 4]
        errs.append(np.hypot((w * xx).sum() / w.sum() - x, (w * yy).sum() / w.sum() - y))
    check("image warp", max(errs) < 0.1, f"max spot position error {max(errs):.3f} px")


if __name__ == "__main__":
    print("SiLM CPU self-test")
    test_optics()
    test_zfit()
    test_alignment()
    n_fail = results.count(False)
    print("All tests passed." if n_fail == 0 else f"{n_fail} test(s) FAILED.")
    sys.exit(1 if n_fail else 0)
