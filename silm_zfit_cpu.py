"""
silm_zfit_cpu.py — CPU (numba) version of the SiLM z fit.

A line-by-line port of kernel_silmfitz_lsezrange in GPU_fit/silm_lse_zrange.cu:
least-squares + Levenberg-Marquardt, multi-start over [zmin, zmax], keep the
start with the smallest residual, then report the Poisson CRLB.

Model (TE, per angle m):
    I_m(z) = A * (1 + |r_m|^2 + 2|r_m| cos(zfact_m * z + arg r_m))

Used by silm_viewer.py when no GPU DLL is loaded, and by the test suite to
check the GPU results. Output layout matches the DLL:
    fitresult[:, 0..1] = [z_nm, A_scale]
    fiterror [:, 0..2] = [LSE residual, CRLB_var_z, CRLB_var_A]
"""
# Author: LI Hangfeng

import numpy as np
from numba import njit, prange

__all__ = ["fit_z_cpu", "RefitZCPU"]


@njit(cache=True, fastmath=False)
def _inv2(a00, a01, a10, a11):
    # Same Gauss-Jordan scheme as kernel_MatInvN for N = 2 (pivot floor 1e-12)
    aug = np.empty((2, 4))
    aug[0, 0] = a00; aug[0, 1] = a01; aug[0, 2] = 1.0; aug[0, 3] = 0.0
    aug[1, 0] = a10; aug[1, 1] = a11; aug[1, 2] = 0.0; aug[1, 3] = 1.0
    for col in range(2):
        piv = aug[col, col]
        if abs(piv) < 1e-12:
            piv = 1e-12
        for j in range(4):
            aug[col, j] /= piv
        for row in range(2):
            if row == col:
                continue
            f = aug[row, col]
            for j in range(4):
                aug[row, j] -= f * aug[col, j]
    return aug[0, 2], aug[0, 3], aug[1, 2], aug[1, 3]


@njit(cache=True)
def _fit_one(sdata, absr, angr, zf, zmin, zmax, iterations, n_z_starts, out_res, out_err):
    M = sdata.shape[0]
    vmax = sdata[0]; vmin = sdata[0]
    for i in range(1, M):
        if sdata[i] > vmax: vmax = sdata[i]
        if sdata[i] < vmin: vmin = sdata[i]
    amptemp = (vmax - vmin) / 2.0

    n_starts = 1 if n_z_starts <= 1 else n_z_starts
    errGlob = 1e15
    g0 = 0.5 * (zmin + zmax); g1 = amptemp

    new_update = np.array([1e13, 1e13])
    old_update = np.zeros(2)
    old_theta = np.zeros(2)
    theta = np.zeros(2)
    maxjump = np.zeros(2)
    jac = np.zeros(2)
    dudt = np.zeros(2)

    for iii in range(n_starts):
        if n_starts == 1:
            z0 = 0.5 * (zmin + zmax)
        else:
            z0 = zmin + (zmax - zmin) * (iii + 0.5) / n_starts
        theta[0] = z0; theta[1] = amptemp
        new_err = 1e12; old_err = 1e15
        new_lambda = 0.1; scale_up = 10.0; acceptance = 1.1
        maxjump[0] = 20.0; maxjump[1] = 100.0
        t1 = 0.0; t2 = 0.0
        mu = 1.0 + new_lambda

        for _k in range(iterations):
            jac[0] = 0.0; jac[1] = 0.0
            h00 = 0.0; h01 = 0.0; h10 = 0.0; h11 = 0.0
            for p in range(2):
                old_update[p] = new_update[p]
                old_theta[p] = theta[p]
            old_lambda = new_lambda
            old_err = new_err

            for m in range(M):
                modela = 1.0 + absr[m] ** 2 + 2.0 * absr[m] * np.cos(zf[m] * theta[0] + angr[m])
                model = theta[1] * modela
                dudt[1] = modela
                dudt[0] = theta[1] * (-2.0 * zf[m] * absr[m] * np.sin(zf[m] * theta[0] + angr[m]))
                if model > 10e-3:
                    t1 = model - sdata[m]
                    t2 = 1.0
                jac[0] += t1 * dudt[0]; jac[1] += t1 * dudt[1]
                h00 += t2 * dudt[0] * dudt[0]; h01 += t2 * dudt[0] * dudt[1]
                h10 += t2 * dudt[1] * dudt[0]; h11 += t2 * dudt[1] * dudt[1]

            h00 += mu - 1.0; h11 += mu - 1.0
            i00, i01, i10, i11 = _inv2(h00, h01, h10, h11)
            new_update[0] = i00 * jac[0] + i01 * jac[1]
            new_update[1] = i10 * jac[0] + i11 * jac[1]

            for p in range(2):
                if new_update[p] / old_update[p] < -0.5:
                    maxjump[p] *= 0.5
                new_update[p] /= (1.0 + abs(new_update[p] / maxjump[p]))
                theta[p] -= new_update[p]

            theta[0] = min(max(theta[0], zmin), zmax)
            theta[1] = max(theta[1], 1.0)

            new_err = 0.0
            for m in range(M):
                modela = 1.0 + absr[m] ** 2 + 2.0 * absr[m] * np.cos(zf[m] * theta[0] + angr[m])
                new_err += (theta[1] * modela - sdata[m]) ** 2

            if new_err != 0.0 and abs((new_err - old_err) / new_err) < 1e-10:
                break

            if new_err > acceptance * old_err:
                for p in range(2):
                    theta[p] = old_theta[p]
                    new_update[p] = old_update[p]
                new_lambda = old_lambda
                new_err = old_err
                mu = max((1.0 + new_lambda * scale_up) / (1.0 + new_lambda), 1.3)
                new_lambda = scale_up * new_lambda

        if new_err < errGlob:
            errGlob = new_err
            g0 = theta[0]; g1 = theta[1]

    theta[0] = g0; theta[1] = g1

    # CRLB (Poisson Fisher information), as in the kernel
    c00 = 0.0; c01 = 0.0; c11 = 0.0; resid = 0.0
    for m in range(M):
        modela = 1.0 + absr[m] ** 2 + 2.0 * absr[m] * np.cos(zf[m] * theta[0] + angr[m])
        model = theta[1] * modela
        d1 = modela
        d0 = theta[1] * (-2.0 * zf[m] * absr[m] * np.sin(zf[m] * theta[0] + angr[m]))
        resid += (model - sdata[m]) ** 2
        c00 += d0 * d0 / model; c01 += d0 * d1 / model; c11 += d1 * d1 / model
    i00, i01, i10, i11 = _inv2(c00, c01, c01, c11)
    out_res[0] = theta[0]; out_res[1] = theta[1]
    out_err[0] = resid; out_err[1] = i00; out_err[2] = i11


@njit(cache=True, parallel=True)
def _fit_all(data, absr, angr, zf, zmin_arr, zmax_arr, iterations, n_z_starts, res, err):
    for i in prange(data.shape[0]):
        _fit_one(data[i], absr, angr, zf, zmin_arr[i], zmax_arr[i],
                 iterations, n_z_starts, res[i], err[i])


def fit_z_cpu(data, absrTE, anglerTE, zfact, zmin, zmax, n_z_starts=100, iterations=100):
    """Fit z for every row of `data` (n_spots, n_angles).

    zmin / zmax may be scalars or per-spot arrays.
    Returns (fitresult (n, 2), fiterror (n, 3)) as float32, like the DLL.
    """
    data = np.ascontiguousarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"data must be (n_spots, n_angles), got {data.shape}")
    n = data.shape[0]
    zmin_arr = np.broadcast_to(np.asarray(zmin, np.float64), (n,)).copy()
    zmax_arr = np.broadcast_to(np.asarray(zmax, np.float64), (n,)).copy()
    res = np.zeros((n, 2))
    err = np.zeros((n, 3))
    if n:
        _fit_all(data,
                 np.asarray(absrTE, np.float64), np.asarray(anglerTE, np.float64),
                 np.asarray(zfact, np.float64), zmin_arr, zmax_arr,
                 int(iterations), int(n_z_starts), res, err)
    return res.astype(np.float32), err.astype(np.float32)


class RefitZCPU:
    """Drop-in replacement for silm_viewer.RefitZDLL that runs on the CPU."""
    label = "CPU (numba)"

    def fit(self, data, absrTE, anglerTE, zfact, zmin_arr, zmax_arr,
            n_starts=50, iterations=200):
        m = np.asarray(data).shape[1]
        if len(absrTE) < m:
            raise ValueError(f"{m} photon channels but only {len(absrTE)} angles")
        absrTE, anglerTE, zfact = absrTE[:m], anglerTE[:m], zfact[:m]
        return fit_z_cpu(data, absrTE, anglerTE, zfact, zmin_arr, zmax_arr,
                         n_z_starts=n_starts, iterations=iterations)
