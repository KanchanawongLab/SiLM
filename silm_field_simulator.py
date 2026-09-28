"""
SiLM Excitation Field Simulator
================================

GUI-driven simulator for Silicon-assisted Interferometric Localization Microscopy (SiLM). Computes and visualizes the standing-wave
interference intensity produced above a SiO2-on-Si reflector as a function of
incidence angle and height (Z) above the surface, and the corresponding
Cramer-Rao lower bound (CRLB) on Z-localization precision.

Kanchanawong Lab, Mechanobiology Institute, National University of Singapore.
Released as supplementary software for [Wang et al. Chip-based 3D Interferometric Nanoscopy].

License: MIT (see LICENSE)

Dependency: numpy, scipy, matplotlib and PyQt5 are required. numba is used to accelerate the 2D
field simulation when it is installed, but is entirely optional -- a pure
Python/numpy fallback is used otherwise.

"""

import sys
import csv
import math
import time

import numpy as np
from scipy.optimize import leastsq

from PyQt5.QtCore import Qt
from PyQt5 import QtGui, QtWidgets

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

try:
    import numba as nb
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


# =============================================================================
# Refractive index lookup tables (tabulated values, Kanchanawong Lab)
# =============================================================================

_RI_TABLE = {
    'BK7': (
        [400, 405, 420, 440, 488, 500, 520, 540, 561, 580, 600, 620, 640, 647, 660, 680, 700, 720, 750, 800,
         850, 900],
        [1.5308, 1.5302, 1.5284, 1.5263, 1.5222, 1.5214, 1.5202, 1.519, 1.518, 1.5172, 1.5163, 1.5155, 1.5148,
         1.5146, 1.5142, 1.5136, 1.5131, 1.5126, 1.5118, 1.5108, 1.5098, 1.5090],
    ),
    'Si': (
        [378, 380.3, 382.7, 385, 387.5, 389.9, 392.4, 394.9, 397.4, 400, 402.5, 405.2, 407.8, 410.8, 413.3,
         416.1, 418.9, 421.7, 424.6, 427.5, 430.5, 433.5, 436.6, 439.7, 442.8, 446, 449.2, 452.5, 455.8, 459.2,
         462.6, 466.1, 469.6, 473.2, 476.9, 480.6, 484.3, 488.1, 492, 495.9, 499.9, 504, 508.1, 512.3, 516.6,
         520.9, 525.4, 529.9, 534.4, 539.1, 543.8, 548.6, 553.5, 558.5, 563.6, 568.7, 574, 579.4, 584.8, 590.4,
         596.1, 601.9, 607.8, 613.8, 619.9, 626.2, 632.6, 639.1, 645.8, 652.6, 659.5, 666.6, 673.8, 681.2,
         688.8, 696.5, 704.5, 712.6],
        [6.585, 6.452, 6.316, 6.185, 6.062, 5.948, 5.842, 5.744, 5.654, 5.57, 5.493, 5.42, 5.349, 5.284, 5.222,
         5.164, 5.109, 5.058, 5.009, 4.961, 4.916, 4.872, 4.831, 4.791, 4.753, 4.718, 4.682, 4.648, 4.615,
         4.583, 4.553, 4.522, 4.495, 4.466, 4.442, 4.416, 4.391, 4.367, 4.343, 4.32, 4.298, 4.277, 4.255, 4.235,
         4.215, 4.196, 4.177, 4.159, 4.14, 4.123, 4.106, 4.089, 4.073, 4.057, 4.042, 4.026, 4.012, 3.9997,
         3.983, 3.969, 3.956, 3.943, 3.931, 3.918, 3.906, 3.893, 3.882, 3.87, 3.858, 3.847, 3.837, 3.826, 3.815,
         3.805, 3.796, 3.787, 3.778, 3.768],
    ),
    'SiO2': (
        [210, 215, 220, 225, 230, 235, 240, 245, 250, 255, 260, 265, 270,
         275, 280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 330, 335,
         340, 345, 350, 355, 360, 365, 370, 375, 380, 385, 390, 395, 400,
         405, 410, 415, 420, 425, 430, 435, 440, 445, 450, 455, 460, 465,
         470, 475, 480, 485, 490, 495, 500, 505, 510, 515, 520, 525, 530,
         535, 540, 545, 550, 555, 560, 565, 570, 575, 580, 585, 590, 595,
         600, 605, 610, 615, 620, 625, 630, 635, 640, 645, 650, 655, 660,
         665, 670, 675, 680, 685, 690, 695, 700, 710, 720, 730, 740, 750,
         760, 770, 780, 790, 800, 810, 820, 830, 840, 850, 860, 870, 880,
         890, 900, 910, 920, 930, 940, 950, 960, 970, 980, 990, 1000, 1010,
         1020, 1030, 1040, 1050, 1060, 1070, 1080, 1090, 1100, 1110, 1120, 1130, 1140,
         1150, 1160, 1170, 1180, 1190, 1200, 1210, 1220, 1230, 1240, 1250, 1260, 1270,
         1280, 1290, 1300, 1310, 1320, 1330, 1340, 1350, 1360, 1370, 1380, 1390, 1400,
         1410, 1420, 1430, 1440, 1450, 1460, 1470, 1480, 1490, 1500, 1510, 1520, 1530,
         1540, 1550, 1560, 1570, 1580, 1590, 1600, 1610, 1620, 1630, 1640, 1650, 1660,
         1670, 1680, 1690, 1700, 1710, 1720, 1730, 1740, 1750, 1760, 1770, 1780, 1790,
         1800, 1810, 1820, 1830, 1840, 1850, 1860, 1870, 1880, 1890, 1900, 1910, 1920,
         1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2030, 2040, 2050,
         2060, 2070, 2080, 2090, 2100, 2110, 2120, 2130, 2140, 2150, 2160, 2170, 2180,
         2190, 2200, 2210, 2220, 2230, 2240, 2250, 2260, 2270, 2280, 2290, 2300, 2310,
         2320, 2330, 2340, 2350, 2360, 2370, 2380, 2390, 2400, 2410, 2420, 2430, 2440,
         2450, 2460, 2470, 2480, 2490, 2500],
        [1.5384, 1.5332, 1.5285, 1.5242, 1.5202, 1.5166, 1.5133, 1.5103, 1.5074, 1.5048, 1.5024, 1.5001, 1.498,
         1.496, 1.4942, 1.4924, 1.4908, 1.4892, 1.4878, 1.4864, 1.4851, 1.4839, 1.4827, 1.4816, 1.4806, 1.4796,
         1.4787, 1.4778, 1.4769, 1.4761, 1.4753, 1.4745, 1.4738, 1.4731, 1.4725, 1.4719, 1.4713, 1.4707, 1.4701,
         1.4696, 1.4691, 1.4686, 1.4681, 1.4676, 1.4672, 1.4668, 1.4663, 1.466, 1.4656, 1.4652, 1.4648, 1.4645,
         1.4641, 1.4638, 1.4635, 1.4632, 1.4629, 1.4626, 1.4623, 1.4621, 1.4618, 1.4615, 1.4613, 1.461, 1.4608,
         1.4606, 1.4603, 1.4601, 1.4599, 1.4597, 1.4595, 1.4593, 1.4591, 1.4589, 1.4587, 1.4586, 1.4584, 1.4582,
         1.458, 1.4579, 1.4577, 1.4576, 1.4574, 1.4572, 1.4571, 1.457, 1.4568, 1.4567, 1.4565, 1.4564, 1.4563,
         1.4561, 1.456, 1.4559, 1.4558, 1.4556, 1.4555, 1.4554, 1.4553, 1.4551, 1.4549, 1.4546, 1.4544, 1.4542,
         1.454, 1.4539, 1.4537, 1.4535, 1.4533, 1.4531, 1.453, 1.4528, 1.4527, 1.4525, 1.4523, 1.4522, 1.452,
         1.4519, 1.4518, 1.4516, 1.4515, 1.4513, 1.4512, 1.4511, 1.4509, 1.4508, 1.4507, 1.4505, 1.4504, 1.4503,
         1.4502, 1.45, 1.4499, 1.4498, 1.4497, 1.4496, 1.4494, 1.4493, 1.4492, 1.4491, 1.449, 1.4489, 1.4487,
         1.4486, 1.4485, 1.4484, 1.4483, 1.4482, 1.4481, 1.4479, 1.4478, 1.4477, 1.4476, 1.4475, 1.4474, 1.4473,
         1.4471, 1.447, 1.4469, 1.4468, 1.4467, 1.4466, 1.4465, 1.4464, 1.4462, 1.4461, 1.446, 1.4459, 1.4458,
         1.4457, 1.4455, 1.4454, 1.4453, 1.4452, 1.4451, 1.445, 1.4449, 1.4447, 1.4446, 1.4445, 1.4444, 1.4443,
         1.4441, 1.444, 1.4439, 1.4438, 1.4437, 1.4435, 1.4434, 1.4433, 1.4432, 1.4431, 1.4429, 1.4428, 1.4427,
         1.4426, 1.4424, 1.4423, 1.4422, 1.442, 1.4419, 1.4418, 1.4417, 1.4415, 1.4414, 1.4413, 1.4411, 1.441,
         1.4409, 1.4407, 1.4406, 1.4405, 1.4403, 1.4402, 1.4401, 1.4399, 1.4398, 1.4397, 1.4395, 1.4394, 1.4392,
         1.4391, 1.4389, 1.4388, 1.4387, 1.4385, 1.4384, 1.4382, 1.4381, 1.4379, 1.4378, 1.4376, 1.4375, 1.4373,
         1.4372, 1.437, 1.4369, 1.4367, 1.4366, 1.4364, 1.4363, 1.4361, 1.436, 1.4358, 1.4357, 1.4355, 1.4353,
         1.4352, 1.435, 1.4349, 1.4347, 1.4345, 1.4344, 1.4342, 1.434, 1.4339, 1.4337, 1.4335, 1.4334, 1.4332,
         1.433, 1.4328, 1.4327, 1.4325, 1.4323, 1.4322, 1.432, 1.4318, 1.4316, 1.4314, 1.4313, 1.4311, 1.4309,
         1.4307, 1.4305, 1.4304, 1.4302, 1.43, 1.4298],
    ),
    'H2O': (
        [400, 424.63, 449.84, 475.29, 500, 524.93, 549.45, 575.37, 599.88, 625, 650.2, 674.31, 699.79, 724.64],
        [1.35, 1.347, 1.344, 1.342, 1.339, 1.338, 1.336, 1.334, 1.333, 1.332, 1.331, 1.33, 1.329, 1.328],
    ),
}


def get_refractive_index(material, wavelength_nm):
    """Linearly interpolate a tabulated refractive index at wavelength_nm (nm).

    Out-of-range wavelengths are clamped to the nearest tabulated edge value
    rather than raising, so the GUI stays usable at the extremes of its
    wavelength sliders.
    """
    x, y = _RI_TABLE[material]
    return float(np.interp(wavelength_nm, x, y))


# =============================================================================
# SiLM physics core
# =============================================================================

def silm_reflection_terms(*, wavelength, dox, thetabarray_deg, nbuffer, nspacer, nsi):
    """TE-mode Fresnel reflection off the buffer/SiO2/Si stack for each incidence angle.

    Returns (|r_TE|, angle(r_TE), z-phase-factor) arrays, one entry per angle.
    """
    npoints = len(thetabarray_deg)
    absrTE = np.zeros(npoints, dtype=np.float64)
    anglerTE = np.zeros(npoints, dtype=np.float64)
    zfact = np.zeros(npoints, dtype=np.float64)
    for i in range(npoints):
        thetab = np.deg2rad(thetabarray_deg[i])
        thetaox = np.arcsin(nbuffer * np.sin(thetab) / nspacer)
        thetasi = np.arcsin(nspacer * np.sin(thetaox) / nsi)
        mTE = np.zeros((2, 2), dtype=np.complex128)
        kox = 2 * nspacer * math.pi / wavelength
        mTE[0, 0] = np.cos(kox * dox * np.cos(thetaox))
        mTE[0, 1] = -1j * np.sin(kox * dox * np.cos(thetaox)) / (nspacer * np.cos(thetaox))
        mTE[1, 0] = -1j * (nspacer * np.cos(thetaox)) * np.sin(kox * dox * np.cos(thetaox))
        mTE[1, 1] = np.cos(kox * dox * np.cos(thetaox))
        num = (mTE[0, 0] + mTE[0, 1] * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) - (
            mTE[1, 0] + mTE[1, 1] * nsi * np.cos(thetasi))
        denom = (mTE[0, 0] + mTE[0, 1] * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) + (
            mTE[1, 0] + mTE[1, 1] * nsi * np.cos(thetasi))
        rTE = num / denom
        absrTE[i] = np.abs(rTE)
        anglerTE[i] = np.angle(rTE)
        zfact[i] = 4 * math.pi * nbuffer * np.cos(thetab) / wavelength
    return absrTE, anglerTE, zfact

def crlb_z(*, wavelength=488, dox=500, thetabarray_deg=(16, 36, 48), nbuffer=1.34, nspacer=1.48,
           nsi=4.4, Nph=1000, Omega=500, z=50):
    """Simplified CRLB on z (nm), Supplementary Eq. S10.

    Nph is the total signal photons summed over all K channels; each channel
    receives the fraction beta_m = E_m / sum(E_m) (Eq. S4). Omega is the total
    background photons per channel, summed over the spot. Nph and
    Omega are treated as known (1/sqrt(Gamma_zz), as in Eq. S9/S10). 
    """
    thetabarray_deg = np.asarray(thetabarray_deg, dtype=float)
    absrTE, anglerTE, zfact = silm_reflection_terms(
        wavelength=wavelength, dox=dox, thetabarray_deg=thetabarray_deg,
        nbuffer=nbuffer, nspacer=nspacer, nsi=nsi)
    phase = zfact * z + anglerTE
    E = 1 + absrTE ** 2 + 2 * absrTE * np.cos(phase)       # excitation per channel
    dE = -2 * absrTE * zfact * np.sin(phase)                # dE/dz
    S, dS = np.sum(E), np.sum(dE)
    beta = E / S                                            # Eq. S4
    dbeta = dE / S - E * dS / S ** 2                        # d(beta)/dz
    I = Nph * beta + Omega                                  # Eq. S3, summed over pixels
    dIdz = Nph * dbeta
    return 1.0 / np.sqrt(np.sum(dIdz ** 2 / I))          # Eq. S10


def crlb_z_curve(*, Nph, Omega, z_values, wavelength, dox, thetabarray_deg, nbuffer, nspacer, nsi):
    """Simplified CRLB on z (nm), Eq. S10, evaluated over an array of z positions."""
    z_values = np.asarray(z_values, dtype=float)
    results = np.array([crlb_z(Nph=Nph, Omega=Omega, z=zz, wavelength=wavelength, dox=dox,
                               thetabarray_deg=thetabarray_deg, nbuffer=nbuffer, nspacer=nspacer,
                               nsi=nsi) for zz in z_values])
    return z_values, results


def fresnel_attenuation(theta_rad, *, nglass=1.523, nbuffer=1.3405):
    """Fraction of excitation intensity transmitted from glass objective into the buffer, vs incidence angle."""
    theta_g = np.arcsin((nbuffer / nglass) * np.sin(theta_rad))
    return np.abs(2 * nglass * np.cos(theta_g) /
                  (nglass * np.cos(theta_g) + np.sqrt((nbuffer ** 2) - (nglass * np.sin(theta_g)) ** 2))) ** 2


def silm_field_vs_angle(*, z, wavelength, dox, thetabdeg, nbuffer, nspacer, nsi):
    """Standing-wave intensity at fixed height z, evaluated across an array of incidence angles."""
    thetab = np.deg2rad(thetabdeg)
    thetaox = np.arcsin(nbuffer * np.sin(thetab) / nspacer)
    thetasi = np.arcsin(nspacer * np.sin(thetaox) / nsi)
    kox = 2 * nspacer * math.pi / wavelength
    m00 = np.cos(kox * dox * np.cos(thetaox))
    m01 = -1j * np.sin(kox * dox * np.cos(thetaox)) / (nspacer * np.cos(thetaox))
    m10 = -1j * (nspacer * np.cos(thetaox)) * np.sin(kox * dox * np.cos(thetaox))
    m11 = np.cos(kox * dox * np.cos(thetaox))
    num = (m00 + m01 * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) - (m10 + m11 * nsi * np.cos(thetasi))
    denom = (m00 + m01 * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) + (m10 + m11 * nsi * np.cos(thetasi))
    rTE = num / denom
    F = 1 + rTE * np.exp(1j * 4 * math.pi * nbuffer * z * np.cos(thetab) / wavelength)
    return np.real(F * np.conj(F))


def silm_field_vs_z(*, z, wavelength, dox, thetabdeg, nbuffer, nspacer, nsi):
    """Standing-wave intensity at fixed incidence angle, evaluated across an array of heights z."""
    return silm_field_vs_angle(z=z, wavelength=wavelength, dox=dox, thetabdeg=thetabdeg,
                                nbuffer=nbuffer, nspacer=nspacer, nsi=nsi)


def _silm_field_2d_loop(*, wavelength, dox, thetabarray, zarray, nbuffer, nspacer, nsi, fixed_theta=None):
    apoints, zpoints = len(thetabarray), len(zarray)
    results = np.zeros((apoints, zpoints))
    for i in range(apoints):
        thetab = thetabarray[i] if fixed_theta is None else fixed_theta
        thetaox = np.arcsin(nbuffer * np.sin(thetab) / nspacer)
        thetasi = np.arcsin(nspacer * np.sin(thetaox) / nsi)
        kox = 2 * nspacer * math.pi / wavelength
        m00 = np.cos(kox * dox * np.cos(thetaox))
        m01 = -1j * np.sin(kox * dox * np.cos(thetaox)) / (nspacer * np.cos(thetaox))
        m10 = -1j * (nspacer * np.cos(thetaox)) * np.sin(kox * dox * np.cos(thetaox))
        m11 = np.cos(kox * dox * np.cos(thetaox))
        num = (m00 + m01 * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) - (m10 + m11 * nsi * np.cos(thetasi))
        denom = (m00 + m01 * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) + (m10 + m11 * nsi * np.cos(thetasi))
        rTE = num / denom
        for j in range(zpoints):
            F = 1 + rTE * np.exp(1j * 4 * math.pi * nbuffer * zarray[j] * np.cos(thetab) / wavelength)
            results[i, j] = np.real(F * np.conj(F))
    return results


if HAVE_NUMBA:
    @nb.jit(nopython=True)
    def _silm_field_2d_numba(wavelength, dox, thetabarray, zarray, nbuffer, nspacer, nsi):
        apoints, zpoints = len(thetabarray), len(zarray)
        results = np.zeros((apoints, zpoints), dtype=np.float64)
        pi = np.float64(math.pi)
        for i in range(apoints):
            thetab = thetabarray[i]
            thetaox = np.arcsin(nbuffer * np.sin(thetab) / nspacer)
            thetasi = np.arcsin(nspacer * np.sin(thetaox) / nsi)
            mTE = np.zeros((2, 2), dtype=np.complex128)
            kox = 2 * nspacer * pi / wavelength
            mTE[0, 0] = np.cos(kox * dox * np.cos(thetaox))
            mTE[0, 1] = -1j * np.sin(kox * dox * np.cos(thetaox)) / (nspacer * np.cos(thetaox))
            mTE[1, 0] = -1j * (nspacer * np.cos(thetaox)) * np.sin(kox * dox * np.cos(thetaox))
            mTE[1, 1] = np.cos(kox * dox * np.cos(thetaox))
            num = (mTE[0, 0] + mTE[0, 1] * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) - (
                mTE[1, 0] + mTE[1, 1] * nsi * np.cos(thetasi))
            denom = (mTE[0, 0] + mTE[0, 1] * nsi * np.cos(thetasi)) * nbuffer * np.cos(thetab) + (
                mTE[1, 0] + mTE[1, 1] * nsi * np.cos(thetasi))
            rTE = num / denom
            for j in range(zpoints):
                F = 1 + rTE * np.exp(1j * 4 * pi * nbuffer * zarray[j] * np.cos(thetab) / wavelength)
                results[i, j] = np.real(F * np.conj(F))
        return results


def silm_field_2d(*, wavelength, dox, thetabdegi, thetabdegf, thetabdegint, zi, zf, zint, nbuffer, nspacer, nsi,
                   use_numba=True, fixed_theta_deg=None, verbose=False):
    """Field intensity map over a (incidence angle x height) grid.

    Returns (thetabarray_rad, zarray_nm, intensity[angle, z]).
    """
    start = time.time()
    apoints = int((thetabdegf - thetabdegi) / thetabdegint) + 1
    thetabarray = np.deg2rad(np.linspace(thetabdegi, thetabdegf, num=apoints))
    zpoints = int((zf - zi) / zint) + 1
    zarray = np.linspace(zi, zf, num=zpoints)

    fixed_theta = np.deg2rad(fixed_theta_deg) if fixed_theta_deg is not None else None

    if use_numba and HAVE_NUMBA and fixed_theta is None:
        results = _silm_field_2d_numba(float(wavelength), float(dox), thetabarray.astype('float64'),
                                        zarray.astype('float64'), float(nbuffer), float(nspacer), float(nsi))
    else:
        results = _silm_field_2d_loop(wavelength=wavelength, dox=dox, thetabarray=thetabarray, zarray=zarray,
                                       nbuffer=nbuffer, nspacer=nspacer, nsi=nsi, fixed_theta=fixed_theta)
    if verbose:
        print('Field simulation elapsed time:', time.time() - start, 's')
    return thetabarray, zarray, results


# =============================================================================
# Sine-wave fitting (per-angle SiLM calibration curve)
# =============================================================================

def _sine_wave(param, z):
    """param = [offset, amplitude, period, phase_rad]"""
    return param[0] + param[1] * np.sin(2 * np.pi * z / param[2] + param[3])


def _sine_residuals(param, expData, z):
    return expData - _sine_wave(param, z)


def fit_sine_wave(expData, z, *, wavelength=640, verbose=False, error_threshold=1.0):
    """Least-squares fit of an offset sine wave to a SiLM Z-intensity curve.

    Returns (fit_params[offset, amplitude, period, phase_rad], best_fit_curve).
    Retries with a pi phase shift if the first fit fails or looks unreasonable
    (matches the original tool's behavior for period-ambiguous fits).
    """
    offset0 = np.min(expData)
    amp0 = 0.5 * (np.max(expData) - np.min(expData))
    period0 = wavelength * 0.5
    guess = [offset0, amp0, period0, 0.0]

    result = leastsq(_sine_residuals, guess, args=(expData, z), full_output=True)
    best_fit = _sine_wave(result[0], z)
    error = np.sqrt(np.sum((best_fit - expData) ** 2))

    if result[4] not in (1, 2, 3, 4) or result[0][2] > wavelength or error > error_threshold:
        guess[3] = np.pi + guess[3]
        result = leastsq(_sine_residuals, guess, args=(expData, z), full_output=True)
        best_fit = _sine_wave(result[0], z)

    fitparam = list(result[0])
    if verbose:
        print('Sine fit: offset=%.3f amplitude=%.3f period=%.3f phase(deg)=%.3f' %
              (fitparam[0], fitparam[1], fitparam[2], np.rad2deg(fitparam[3])))
    return fitparam, best_fit


def _positive_amplitude(offset, amplitude, period, phase):
    """Fold a possibly-negative fitted amplitude/period into an equivalent positive-amplitude form."""
    if amplitude < 0:
        amplitude = -amplitude
        phase = phase + np.pi
    period = abs(period)
    return offset, amplitude, period, phase


# =============================================================================
# Qt plotting widget
# =============================================================================

class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        FigureCanvas.__init__(self, fig)
        self.setParent(parent)
        FigureCanvas.setSizePolicy(self, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        FigureCanvas.updateGeometry(self)


def apply_display_scale(app, *classes, base_font=7):
    """Enable HiDPI rendering and scale window-size class constants by the display DPI factor."""
    app.setAttribute(Qt.AA_EnableHighDpiScaling)
    app.setAttribute(Qt.AA_UseHighDpiPixmaps)
    dpi = app.desktop().logicalDpiX()
    scale = max(1.0, min(dpi / 96.0, 2.0))
    font_size = max(base_font, int(round(base_font * scale ** 0.5)))
    app.setFont(QtGui.QFont("Arial", font_size))
    for cls in classes:
        if 'windowSize' in cls.__dict__:
            val = cls.__dict__['windowSize']
            setattr(cls, 'windowSize', type(val)(int(v * scale) for v in val))
    return scale


def _make_slider_row(label_text, slider_range, spin_range, spin_step, default_value, *,
                      slider_scale=1, spin_decimals=None, style=None, label_width=95):
    """Build a label + slider + spinbox row as a QHBoxLayout, kept in sync by the caller.

    slider_scale converts between the spinbox's real-world units and the slider's
    integer range (e.g. a refractive index of 1.463 with slider_scale=1000 maps
    to a slider position of 1463). Returns (row_layout, slider, spinbox); the
    caller adds the row to its own layout and wires up the value-sync handlers.
    """
    row = QtWidgets.QHBoxLayout()
    label = QtWidgets.QLabel(label_text)
    label.setMinimumWidth(label_width)
    row.addWidget(label)
    slider = QtWidgets.QSlider(Qt.Horizontal)
    slider.setMinimumWidth(120)
    slider.setRange(*slider_range)
    slider.setValue(int(default_value * slider_scale))
    row.addWidget(slider, 1)
    spinbox = QtWidgets.QDoubleSpinBox()
    spinbox.setMinimumWidth(75)
    spinbox.setRange(*spin_range)
    spinbox.setSingleStep(spin_step)
    if spin_decimals is not None:
        spinbox.setDecimals(spin_decimals)
    spinbox.setValue(default_value)
    if style:
        spinbox.setStyleSheet(style)
    row.addWidget(spinbox)
    return row, slider, spinbox


MATPLOTLIB_CTABLE = ['gnuplot', 'gnuplot2', 'nipy_spectral', 'gist_ncar', 'gist_rainbow', 'gist_stern', 'CMRmap',
                     'hot', 'afmhot', 'rainbow', 'jet', 'viridis', 'plasma', 'inferno', 'magma', 'cividis',
                     'Greys', 'gray', 'bone', 'coolwarm', 'bwr', 'seismic', 'twilight', 'hsv']
PLOT_OPTION = ['Main plot only', 'Extra']

DEFAULT_PARAMETERS = {
    "Excitation Wavelength": 640.0, "SiO2 Thickness": 500.0, "SiO2 refractive index": 1.4568,
    "Si refractive index": 3.8696, "Buffer refractive index": 1.331, "Glass Index": 1.515,
    "Maximum Incidence Angle": 52.0, "Incidence Angle Interval": 1.0,
    "Maximum Z": 250, "Z Interval": 1.0,
}

MAINKEY_STYLE = 'QPushButton {background-color: #FFFFAA; color: red;}'
PARAM_STYLE = 'QDoubleSpinBox {background-color : #DDFFDD;}'


def get_positive(fitparam):
    offset, amplitude, k, phase = _positive_amplitude(*fitparam)
    return [offset, amplitude, k, phase]


# =============================================================================
# Main window
# =============================================================================

class SilmFieldSimulator(QtWidgets.QMainWindow):

    windowSize = [1660, 1080 - 40]
    tabWidth = 450

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SiLM Tunable Excitation Field Simulator (2026) - Nanoscale Mechanobiology Laboratory, MBI, NUS")
        self.resize(self.windowSize[0], self.windowSize[1])

        menu_bar = self.menuBar()
        utilities_menu = menu_bar.addMenu("Utilities")
        export_calib_action = utilities_menu.addAction("Export calibration curves (.csv)")
        export_calib_action.triggered.connect(self.exportCalib)
        closeall_action = utilities_menu.addAction("Close all auxiliary plots")
        closeall_action.triggered.connect(lambda checked: plt.close('all'))

        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        top_bar = QtWidgets.QHBoxLayout()
        self.pcolorDroplist = QtWidgets.QComboBox()
        self.pcolorDroplist.addItems(MATPLOTLIB_CTABLE)
        self.pcolorDroplist.setCurrentIndex(MATPLOTLIB_CTABLE.index('gnuplot'))
        self.pcolorDroplist.currentIndexChanged.connect(self.chooseLUT)
        self.plotOptionDroplist = QtWidgets.QComboBox()
        self.plotOptionDroplist.addItems(PLOT_OPTION)
        top_bar.addWidget(self.pcolorDroplist)
        top_bar.addWidget(self.plotOptionDroplist)
        top_bar.addStretch(1)
        main_layout.addLayout(top_bar)

        content = QtWidgets.QHBoxLayout()
        main_layout.addLayout(content, 1)

        # ---- Left tab: Simulation controls ----
        self.leftTab = QtWidgets.QTabWidget()
        self.leftTab.setFixedWidth(self.tabWidth)
        self.leftTab.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding)
        self.leftTab3 = QtWidgets.QWidget()
        self.leftTab.addTab(self.leftTab3, "Simulation ")
        self._build_simulation_tab(self.leftTab3)
        content.addWidget(self.leftTab)

        # ---- Plot canvas: takes all the extra space the window has to offer ----
        self.canvas = PlotCanvas(self, width=5, height=4)
        content.addWidget(self.canvas, 1)

        # ---- Right tabs: Experimental parameters + CRLB-z ----
        self.rightTab = QtWidgets.QTabWidget()
        self.rightTab.setFixedWidth(self.tabWidth)
        self.rightTab.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding)
        self.rightTab1 = QtWidgets.QWidget()
        self.rightTab2 = QtWidgets.QWidget()
        self.rightTab.addTab(self.rightTab1, "Experimental Parameters ")
        self.rightTab.addTab(self.rightTab2, "Simplified CRLB-z ")
        self.add_ExperimentalParameters(self.rightTab1)
        self._build_crlb_tab(self.rightTab2)
        content.addWidget(self.rightTab)

        self.reset_canvas()
        self.init_parameters()

        self.show()

    # ------------------------------------------------------------------
    # Tab construction
    # ------------------------------------------------------------------

    def _build_simulation_tab(self, tab):
        vbox = QtWidgets.QVBoxLayout(tab)
        vbox.addWidget(QtWidgets.QLabel("Excitation Field Simulation Parameters:"))

        row, self.maxAngleSlider, self.maxAngleSpinBox = _make_slider_row(
            "Max Angle(deg):", (0, 70), (0, 70), 1, DEFAULT_PARAMETERS["Maximum Incidence Angle"])
        vbox.addLayout(row)
        self.maxAngleSlider.valueChanged.connect(self.maxangle_slider)
        self.maxAngleSpinBox.valueChanged.connect(self.maxangle_spinbox)

        row, self.intervalSlider, self.intervalSpinBox = _make_slider_row(
            "Interval(deg):", (1, 15), (0.1, 15.0), 1, DEFAULT_PARAMETERS["Incidence Angle Interval"])
        vbox.addLayout(row)
        self.intervalSlider.valueChanged.connect(self.interval_slider)
        self.intervalSpinBox.valueChanged.connect(self.interval_spinbox)

        row, self.maxZSlider, self.maxZSpinBox = _make_slider_row(
            "Z-ceiling (nm):", (100, 3000), (100, 3000), 1, DEFAULT_PARAMETERS["Maximum Z"])
        vbox.addLayout(row)
        self.maxZSlider.valueChanged.connect(self.maxz_slider)
        self.maxZSpinBox.valueChanged.connect(self.maxz_spinbox)

        row, self.zIntervalSlider, self.zIntervalSpinBox = _make_slider_row(
            "Z-interval (nm):", (1, 10), (0.1, 10), 1, DEFAULT_PARAMETERS["Z Interval"])
        vbox.addLayout(row)
        self.zIntervalSlider.valueChanged.connect(self.zinterval_slider)
        self.zIntervalSpinBox.valueChanged.connect(self.zinterval_spinbox)

        self.fieldSimulateButton = QtWidgets.QPushButton("Simulate Field Intensity(Z, Angle)",
                                                          clicked=self.fieldSimulate2D)
        vbox.addWidget(self.fieldSimulateButton)

        vbox.addStretch(1)

        row, self.specificZSlider, self.specificZSpinBox = _make_slider_row(
            "Z (nm):", (1, 5000), (0.1, 5000), 1, 100)
        vbox.addLayout(row)
        self.specificZSlider.valueChanged.connect(self.specificz_slider)
        self.specificZSpinBox.valueChanged.connect(self.specificz_spinbox)

        self.fieldSimulate1DButton = QtWidgets.QPushButton("Plot Field Intensity@Z vs Angle",
                                                            clicked=self.fieldSimulate1D)
        vbox.addWidget(self.fieldSimulate1DButton)

        row, self.specificASlider, self.specificASpinBox = _make_slider_row(
            "Angle (deg):", (0, 60), (0.0, 60), 1, 0)
        vbox.addLayout(row)
        self.specificASlider.valueChanged.connect(self.specificA_slider)
        self.specificASpinBox.valueChanged.connect(self.specificA_spinbox)

        self.fieldSimulate1AButton = QtWidgets.QPushButton("Plot Field Intensity@Angle vs Z",
                                                            clicked=self.fieldSimulate1A)
        vbox.addWidget(self.fieldSimulate1AButton)
        self.fieldSimulateWaveButton = QtWidgets.QPushButton("Plot Field Intensity@Z vs Angle (Wave)",
                                                             clicked=self.waveSimulate2D)
        vbox.addWidget(self.fieldSimulateWaveButton)
        self.fluorophoreSimulateMultiButton = QtWidgets.QPushButton("Simulate Fluorophores@Multi-Z vs Angle",
                                                                    clicked=self.simulateFluorophoreZ)
        vbox.addWidget(self.fluorophoreSimulateMultiButton)

        vbox.addStretch(1)

        multi_row = QtWidgets.QHBoxLayout()
        self.multiALabel = QtWidgets.QLabel("Multi-Angle (comma delimited):")
        multi_row.addWidget(self.multiALabel)
        self.multiAngleLineEdit = QtWidgets.QLineEdit('12,34,48')
        multi_row.addWidget(self.multiAngleLineEdit, 1)
        vbox.addLayout(multi_row)
        self.fieldSimulateMultiButton = QtWidgets.QPushButton("Plot Field Intensity@Multi-Angle vs Z",
                                                              clicked=self.fieldSimulateMulti)
        vbox.addWidget(self.fieldSimulateMultiButton)

        vbox.addStretch(1)

        self.attenuationButton = QtWidgets.QPushButton("Calculate Fresnel attenuation factor (gamma)",
                                                        clicked=self.plotAttenuation)
        vbox.addWidget(self.attenuationButton)

        self.clearScreenButton = QtWidgets.QPushButton("Clear Screen", clicked=self.clearScreen)
        vbox.addWidget(self.clearScreenButton)

    def _build_crlb_tab(self, tab):
        vbox = QtWidgets.QVBoxLayout(tab)

        self.CRLBzbutton = QtWidgets.QPushButton("Plot Simplified CRLB-z", clicked=self.plotCRLBz)
        vbox.addWidget(self.CRLBzbutton)

        vbox.addSpacing(20)

        form = QtWidgets.QFormLayout()
        self.IsigLineEdit = QtWidgets.QLineEdit('1000')
        form.addRow("N_ph (total signal photons):", self.IsigLineEdit)
        
        self.bLineEdit = QtWidgets.QLineEdit('500')
        form.addRow("Omega (bg photons/channel, summed):", self.bLineEdit)
        vbox.addLayout(form)

        vbox.addSpacing(20)
        note = QtWidgets.QLabel("Uses the Multi-Angle list from the\nSimulation tab as the angle set.")
        vbox.addWidget(note)

        vbox.addStretch(1)

    def add_ExperimentalParameters(self, thistab):
        vbox = QtWidgets.QVBoxLayout(thistab)

        row, self.excitationWavelengthSlider, self.excitationWavelengthSpinBox = _make_slider_row(
            "Excite.(nm):", (400, 700), (400, 700), 1, DEFAULT_PARAMETERS["Excitation Wavelength"],
            spin_decimals=2, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.excitationWavelengthSlider.valueChanged.connect(self.excite_slider)
        self.excitationWavelengthSpinBox.valueChanged.connect(self.excite_spinbox)

        row, self.sio2thicknessSlider, self.sio2thicknessSpinBox = _make_slider_row(
            "SiO2 (nm):", (200000, 3000000), (1., 3000.), 1, DEFAULT_PARAMETERS["SiO2 Thickness"],
            slider_scale=1000, spin_decimals=4, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.sio2thicknessSlider.valueChanged.connect(self.sio2thickness_slider)
        self.sio2thicknessSpinBox.valueChanged.connect(self.sio2thickness_spinbox)

        row, self.sio2indexSlider, self.sio2indexSpinBox = _make_slider_row(
            "SiO2-R.I.:", (1000, 2000), (1.00, 2.00), 1, DEFAULT_PARAMETERS["SiO2 refractive index"],
            slider_scale=1000, spin_decimals=6, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.sio2indexSlider.valueChanged.connect(self.sio2index_slider)
        self.sio2indexSpinBox.valueChanged.connect(self.sio2index_spinbox)

        row, self.bufferindexSlider, self.bufferindexSpinBox = _make_slider_row(
            "Buffer-R.I.:", (1000, 2000), (1.00, 2.00), 1, DEFAULT_PARAMETERS["Buffer refractive index"],
            slider_scale=1000, spin_decimals=6, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.bufferindexSlider.valueChanged.connect(self.bufferindex_slider)
        self.bufferindexSpinBox.valueChanged.connect(self.bufferindex_spinbox)

        row, self.siindexSlider, self.siindexSpinBox = _make_slider_row(
            "Si-R.I.:", (3000, 5000), (3.00, 5.00), 1, DEFAULT_PARAMETERS["Si refractive index"],
            slider_scale=1000, spin_decimals=6, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.siindexSlider.valueChanged.connect(self.siindex_slider)
        self.siindexSpinBox.valueChanged.connect(self.siindex_spinbox)

        row, self.glassindexSlider, self.glassindexSpinBox = _make_slider_row(
            "Glass-R.I.:", (1000, 2000), (1.00, 2.00), 1, DEFAULT_PARAMETERS["Glass Index"],
            slider_scale=1000, spin_decimals=6, style=PARAM_STYLE)
        vbox.addLayout(row)
        self.glassindexSlider.valueChanged.connect(self.glassindex_slider)
        self.glassindexSpinBox.valueChanged.connect(self.glassindex_spinbox)

        vbox.addStretch(1)

        self.autoRIButton = QtWidgets.QPushButton("Auto-Lookup Refractive Indices", clicked=self.autoRI)
        self.autoRIButton.setStyleSheet(MAINKEY_STYLE)
        vbox.addWidget(self.autoRIButton)

    # ------------------------------------------------------------------
    # Parameter state
    # ------------------------------------------------------------------

    def init_parameters(self):
        self.nbuffer = DEFAULT_PARAMETERS["Buffer refractive index"]
        self.nsio2 = DEFAULT_PARAMETERS["SiO2 refractive index"]
        self.nspacer = DEFAULT_PARAMETERS["SiO2 refractive index"]
        self.nsi = DEFAULT_PARAMETERS["Si refractive index"]
        self.nglass = DEFAULT_PARAMETERS["Glass Index"]
        self.wavelength = DEFAULT_PARAMETERS["Excitation Wavelength"]
        self.spacerthickness = DEFAULT_PARAMETERS["SiO2 Thickness"]
        self.maximumZ = DEFAULT_PARAMETERS["Maximum Z"]
        self.maximumAngle = DEFAULT_PARAMETERS["Maximum Incidence Angle"]
        self.angleInterval = DEFAULT_PARAMETERS["Incidence Angle Interval"]
        self.zInterval = DEFAULT_PARAMETERS["Z Interval"]
        self.specifiedZ = 100
        self.specifiedA = 0
        self.matplotlibcolormap = MATPLOTLIB_CTABLE[self.pcolorDroplist.currentIndex()]

    def parametersUpdate(self):
        self.nbuffer = self.bufferindexSpinBox.value()
        self.nsi = self.siindexSpinBox.value()
        self.nspacer = self.sio2indexSpinBox.value()
        self.nsio2 = self.sio2indexSpinBox.value()
        self.nglass = self.glassindexSpinBox.value()
        self.wavelength = self.excitationWavelengthSpinBox.value()
        self.spacerthickness = self.sio2thicknessSpinBox.value()
        self.maximumZ = self.maxZSpinBox.value()
        self.maximumAngle = self.maxAngleSpinBox.value()
        self.angleInterval = self.intervalSpinBox.value()
        self.zInterval = self.zIntervalSpinBox.value()
        self.specifiedZ = self.specificZSpinBox.value()

    def autoRI(self):
        self.wavelength = self.excitationWavelengthSpinBox.value()
        self.nbuffer = get_refractive_index('H2O', self.wavelength)
        self.nsio2 = get_refractive_index('SiO2', self.wavelength)
        self.nsi = get_refractive_index('Si', self.wavelength)
        self.nglass = get_refractive_index('BK7', self.wavelength)
        self.nspacer = self.nsio2
        print('Auto-interpolated refractive indices @', self.wavelength)
        print('Si:', self.nsi, ' SiO2:', self.nsio2, ' H2O:', self.nbuffer, ' glass (BK7):', self.nglass)

        self.bufferindexSpinBox.setValue(self.nbuffer)
        self.bufferindexSlider.setValue(int(self.nbuffer * 1000))
        self.sio2indexSpinBox.setValue(self.nsio2)
        self.sio2indexSlider.setValue(int(self.nsio2 * 1000))
        self.siindexSpinBox.setValue(self.nsi)
        self.siindexSlider.setValue(int(self.nsi * 1000))
        self.glassindexSpinBox.setValue(self.nglass)
        self.glassindexSlider.setValue(int(self.nglass * 1000))

    def chooseLUT(self, value):
        self.matplotlibcolormap = MATPLOTLIB_CTABLE[value]

    # ------------------------------------------------------------------
    # Simulation actions
    # ------------------------------------------------------------------

    def simulateFluorophoreZ(self):
        self.parametersUpdate()

        def gaussian2d(size, fwhm, amplitude):
            x = np.arange(0, size, 1, float)
            y = x[:, np.newaxis]
            x0 = y0 = size // 2
            return amplitude * np.exp(-4 * np.log(2) * ((x - x0) ** 2 + (y - y0) ** 2) / fwhm ** 2)

        Z = [0, 50, 100, 150, 200, 250, 300, 350, 400]
        size = 100
        F = silm_field_vs_z(z=np.array(Z), wavelength=self.wavelength, dox=self.spacerthickness,
                             nbuffer=self.nbuffer, nspacer=self.nspacer, nsi=self.nsi,
                             thetabdeg=self.specificASpinBox.value())
        imgarray = np.zeros((size, len(Z) * size))
        for i, amp in enumerate(F):
            imgarray[:, i * size:(i + 1) * size] = gaussian2d(size, 35, amp)

        figure, axes = plt.subplots(1, 1)
        axes.imshow(imgarray, cmap='gist_gray')
        axes.set_xticks(np.arange(0, len(Z) * size, size))
        axes.set_xticklabels([str(_) for _ in Z])
        axes.set_yticks([0, size])
        axes.grid(True)
        plt.show()

    def waveSimulate2D(self):
        self._fieldSimulate2D(fixed_theta_deg=self.specificASpinBox.value())

    def fieldSimulate2D(self):
        self._fieldSimulate2D(fixed_theta_deg=None)

    def _fieldSimulate2D(self, *, fixed_theta_deg):
        self.parametersUpdate()
        X, Y, F = silm_field_2d(
            wavelength=self.wavelength, dox=self.spacerthickness, thetabdegi=0, thetabdegf=self.maximumAngle,
            thetabdegint=self.angleInterval, nbuffer=self.nbuffer, nspacer=self.nspacer, nsi=self.nsi, zi=0,
            zf=self.maximumZ, zint=self.zInterval, fixed_theta_deg=fixed_theta_deg)

        F = np.fliplr(np.flipud(F))
        xlabel, ylabel = "Z (nm)", "Incidence Angle (deg)"
        if fixed_theta_deg is not None:
            ylabel = ""
            F = np.fliplr(F)

        extra = self.plotOptionDroplist.currentIndex()
        if extra:
            figure, axes = plt.subplots(1, 1)
            im = axes.imshow(F, interpolation='bicubic', cmap=self.matplotlibcolormap)
            axes.set_position([0.08, 0.08, 0.9, 0.9])
            axes.set_xlabel(xlabel)
            axes.set_ylabel(ylabel)
            axes.set_aspect('auto')
            axes.invert_yaxis()
            figure.colorbar(im, ax=axes, fraction=0.05, pad=0.05, orientation="vertical", shrink=0.5)
            plt.show()
        else:
            self.reset_canvas()
            im = self.axes.imshow(F, interpolation='bicubic', cmap=self.matplotlibcolormap)
            self.axes.set_xlabel(xlabel)
            self.axes.set_ylabel(ylabel)
            self.axes.set_aspect('auto')
            self.axes.invert_yaxis()
            self.axes.set_position([0.08, 0.08, 0.9, 0.9])
            self.canvas.figure.colorbar(im, ax=self.axes, fraction=0.05, pad=0.05, orientation="vertical",
                                        shrink=0.5)
            self.canvas.draw()
            self.canvas.show()

    def fieldSimulate1D(self):
        self._fieldSimulate1D(mode='z')

    def fieldSimulate1A(self):
        self._fieldSimulate1D(mode='a')

    def _fieldSimulate1D(self, *, mode, noplot=False):
        self.parametersUpdate()
        thetabdeg = np.linspace(0, self.maximumAngle, num=int(self.maximumAngle / self.angleInterval) + 1)

        if mode == 'z':
            F = silm_field_vs_angle(z=self.specifiedZ, wavelength=self.wavelength, dox=self.spacerthickness,
                                    nbuffer=self.nbuffer, nspacer=self.nspacer, nsi=self.nsi, thetabdeg=thetabdeg)
            xlabel, xaxis = "Incidence Angle (deg)", thetabdeg
        else:
            zarray = np.linspace(0, self.maximumZ, num=int(self.maximumZ / self.zInterval) + 1)
            F = silm_field_vs_z(z=zarray, wavelength=self.wavelength, dox=self.spacerthickness,
                               nbuffer=self.nbuffer, nspacer=self.nspacer, nsi=self.nsi,
                               thetabdeg=self.specificASpinBox.value())
            xlabel, xaxis = "Z (nm)", zarray

        fitparam, bestfit = fit_sine_wave(F, xaxis, wavelength=self.wavelength)
        annotation = [
            'Offset: %.3f' % fitparam[0], 'Amplitude: %.3f' % fitparam[1],
            'Period: %.3f' % fitparam[2], 'Phase: %.3f' % np.rad2deg(fitparam[3]),
        ]

        if noplot:
            return xaxis, F, fitparam

        extra = self.plotOptionDroplist.currentIndex()
        if extra:
            figure, axes = plt.subplots(1, 1)
        else:
            self.reset_canvas()
            axes = self.axes

        axes.plot(xaxis, F, 'r-')
        axes.plot(xaxis, F, 'b*')
        # axes.plot(xaxis, bestfit, 'k*', alpha=.5)
        # for i, text in enumerate(annotation):
        #     axes.annotate(text, (.05, .95 - .05 * i), xycoords='axes fraction')
        axes.set_xlim(0, np.max(xaxis))
        axes.set_ylim(0, 4)
        axes.set_position([0.08, 0.08, 0.9, 0.9])
        axes.set_xlabel(xlabel)
        axes.set_ylabel("Intensity (a.u.)")
        axes.grid(True)

        if extra:
            plt.show()
        else:
            self.canvas.draw()
            self.canvas.show()
        return xaxis, F, fitparam

    def _parse_angle_list(self):
        return [int(_) for _ in self.multiAngleLineEdit.text().split(',')]

    def fieldSimulateMulti(self, *, getCalib=False):
        self.parametersUpdate()
        angles = self._parse_angle_list()
        zarray = np.linspace(0, self.maximumZ, num=int(self.maximumZ / self.zInterval) + 1)
        plots, fits = [], []
        for a in angles:
            F = silm_field_vs_z(z=zarray, wavelength=self.wavelength, dox=self.spacerthickness,
                               nbuffer=self.nbuffer, nspacer=self.nspacer, nsi=self.nsi, thetabdeg=a)
            plots.append(F)
            fitparam, _ = fit_sine_wave(F, zarray, wavelength=self.wavelength)
            fits.append(get_positive(fitparam))

        extra = self.plotOptionDroplist.currentIndex()
        if extra:
            figure, axes = plt.subplots(1, 1)
        else:
            self.axes.clear()
            axes = self.axes
        for F in plots:
            axes.plot(zarray, F)
        axes.set_xlim(0, np.max(zarray))
        axes.set_ylim(0, np.max(plots) * 1.1)
        axes.set_position([0.08, 0.08, 0.9, 0.9])
        axes.set_xlabel('Z(nm)')
        axes.set_ylabel('a.u.')
        axes.grid(True)
        if extra:
            plt.show()
        else:
            self.canvas.draw()
            self.canvas.show()

        if getCalib:
            return [dict(angle_deg=a, offset=f[0], amplitude=f[1], period_nm=f[2],
                         k_rad_per_nm=2 * np.pi / f[2], phase_rad=f[3]) for a, f in zip(angles, fits)]
        return zarray, plots

    def exportCalib(self):
        rows = self.fieldSimulateMulti(getCalib=True)
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save SiLM calibration curves to .csv", "silm_calibration.csv", "*.csv")
        if not filename:
            return
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print('Saved calibration curves to', filename)

    def plotCRLBz(self):
        self.parametersUpdate()
        angles = self._parse_angle_list()
        try:
            Ival = [int(_) for _ in self.IsigLineEdit.text().split(',')]
            bval = [int(_) for _ in self.bLineEdit.text().split(',')]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, 'Invalid input',
                                          'N-ph and background must be comma-separated integers.')
            return
        if len(Ival) != len(bval):
            QtWidgets.QMessageBox.warning(
                self, 'Input mismatch',
                'N-ph and background must have the same number of comma-separated values.')
            return

        zarray = np.linspace(0, self.maximumZ, num=int(self.maximumZ / self.zInterval) + 1)
        figure, axes = plt.subplots(1, 1)
        for i, b in zip(Ival, bval):
            _z, results = crlb_z_curve(Nph=i, Omega= b, z_values=zarray, wavelength=self.wavelength,
                                       dox=self.spacerthickness, thetabarray_deg=angles, nbuffer=self.nbuffer,
                                       nspacer=self.nspacer, nsi=self.nsi)
            axes.plot(_z, results, label='N=%d, $\\Omega$=%d' % (i, b))
        axes.set_xlim(0, np.max(zarray))
        axes.set_xlabel('Z(nm)')
        axes.set_ylabel('sqrt(CRLB-z) (nm)')
        axes.legend()
        plt.show()

    def plotAttenuation(self):
        self.parametersUpdate()
        theta = np.arange(0, 90, .5)
        gamma = fresnel_attenuation(np.deg2rad(theta), nglass=self.nglass, nbuffer=self.nbuffer)
        fig, ax = plt.subplots()
        ax.plot(theta, gamma, 'r-', linewidth=2)
        ax.set_xlim(0, 90)
        ax.set_xlabel('degree')
        ax.set_ylabel('Transmitted intensity fraction')
        plt.show()

    def clearScreen(self):
        self.reset_canvas()

    def closeEvent(self, event):
        print("Terminating...")

    def reset_canvas(self):
        self.canvas.figure.clear()
        self.axes = self.canvas.figure.add_subplot(111)
        # self.axes.imshow([[(0.05, 0.05, 0.05)]])
        self.axes.set_position([0.0, 0.0, 1, 1])
        self.axes.set_aspect('auto')
        self.canvas.figure.set_facecolor('white')
        self.canvas.draw()

    # ------------------------------------------------------------------
    # Slider <-> spinbox sync handlers
    # ------------------------------------------------------------------

    def bufferindex_slider(self, value):
        self.bufferindexSpinBox.setValue(value / 1000); self.nbuffer = value / 1000

    def bufferindex_spinbox(self, value):
        self.bufferindexSlider.setValue(int(value * 1000)); self.nbuffer = value

    def siindex_slider(self, value):
        self.siindexSpinBox.setValue(value / 1000); self.nsi = value / 1000

    def siindex_spinbox(self, value):
        self.siindexSlider.setValue(int(value * 1000)); self.nsi = value

    def glassindex_slider(self, value):
        self.glassindexSpinBox.setValue(value / 1000); self.nglass = value / 1000

    def glassindex_spinbox(self, value):
        self.glassindexSlider.setValue(int(value * 1000)); self.nglass = value

    def specificz_slider(self, value):
        self.specificZSpinBox.setValue(value); self.specifiedZ = value

    def specificz_spinbox(self, value):
        self.specificZSlider.setValue(int(value)); self.specifiedZ = value

    def specificA_slider(self, value):
        self.specificASpinBox.setValue(value); self.specifiedA = value

    def specificA_spinbox(self, value):
        self.specificASlider.setValue(int(value)); self.specifiedA = value

    def zinterval_slider(self, value):
        self.zIntervalSpinBox.setValue(value); self.zInterval = value

    def zinterval_spinbox(self, value):
        self.zIntervalSlider.setValue(int(value)); self.zInterval = value

    def maxangle_slider(self, value):
        self.maxAngleSpinBox.setValue(value); self.maximumAngle = value

    def maxangle_spinbox(self, value):
        self.maxAngleSlider.setValue(int(value)); self.maximumAngle = value

    def maxz_slider(self, value):
        self.maxZSpinBox.setValue(value); self.maximumZ = value

    def maxz_spinbox(self, value):
        self.maxZSlider.setValue(int(value)); self.maximumZ = value

    def interval_slider(self, value):
        self.intervalSpinBox.setValue(value); self.angleInterval = value

    def interval_spinbox(self, value):
        self.intervalSlider.setValue(int(value)); self.angleInterval = value

    def excite_slider(self, value):
        self.excitationWavelengthSpinBox.setValue(value); self.wavelength = value

    def excite_spinbox(self, value):
        self.excitationWavelengthSlider.setValue(int(value)); self.wavelength = value

    def sio2thickness_slider(self, value):
        self.sio2thicknessSpinBox.setValue(value / 1000); self.spacerthickness = value / 1000

    def sio2thickness_spinbox(self, value):
        self.sio2thicknessSlider.setValue(int(value * 1000)); self.spacerthickness = value

    def sio2index_slider(self, value):
        self.sio2indexSpinBox.setValue(value / 1000); self.nsio2 = value / 1000; self.nspacer = self.nsio2

    def sio2index_spinbox(self, value):
        self.sio2indexSlider.setValue(int(value * 1000)); self.nsio2 = value; self.nspacer = value


def main():
    app = QtWidgets.QApplication(sys.argv)
    apply_display_scale(app, SilmFieldSimulator, base_font=7)
    window = SilmFieldSimulator()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
