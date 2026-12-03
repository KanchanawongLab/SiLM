#!/usr/bin/env python3
"""
test_cuda_dlls.py — Verify all four CUDA DLLs load and execute correctly.

Windows only. Run from inside GPU_fit/:

    python test_cuda_dlls.py
    python test_cuda_dlls.py --dll-dir C:\\path\\to\\dlls
"""
# Author: LI Hangfeng



import ctypes
import sys
import os
import platform
import argparse
import numpy as np


def find_dll(name, search_dirs):
    """Find a DLL in the given search directories."""
    for d in search_dirs:
        path = os.path.join(d, name + '.dll')
        if os.path.isfile(path):
            return path
    return None


def test_silm_lse_zrange(dll_path):
    """Test silm_lse_zrange: addone GPU kernel, then a real z fit with known answer."""
    print(f"\n[1/4] Testing silm_lse_zrange: {dll_path}")
    lib = ctypes.CDLL(dll_path)

    # addone test: increment arr[idx] by 1 on GPU
    arr = (ctypes.c_uint * 3)(10, 20, 30)
    lib.addone.restype = None
    lib.addone.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_int]

    lib.addone(arr, 0)
    lib.addone(arr, 2)

    passed = arr[0] == 11 and arr[1] == 20 and arr[2] == 31
    status = "PASS" if passed else "FAIL"
    print(f"  addone test: [{arr[0]}, {arr[1]}, {arr[2]}]  "
          f"(expected [11, 20, 31])  [{status}]")
    if not passed:
        return False

    # Real z fit on simulated SiLM data with known z.  1037 spots on purpose:
    # not a multiple of the 128-thread block, which exercises the bounds guard.
    import math
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from silm_pipeline import compute_silm_optics
    absr, angr, zf = compute_silm_optics([0.0, 20.0, 35.0], 639.0, 481.0)
    rng = np.random.default_rng(1)
    n = 1037
    z_true = rng.uniform(20, 280, n)
    A = rng.uniform(300, 1500, n)
    E = 1 + absr[None] ** 2 + 2 * absr[None] * np.cos(zf[None] * z_true[:, None] + angr[None])
    data = np.ascontiguousarray(rng.poisson(A[:, None] * E), np.float32)
    z1, z2 = 0.0, 300.0
    interval = float((z2 - z1) / (math.pi + 3.0))
    zr = np.array([int(np.floor(z1 / interval)), int(np.ceil(z2 / interval))], np.int32)
    iv = np.array([interval], np.float32)
    res = np.zeros(n * 2, np.float32)
    err = np.zeros(n * 3, np.float32)
    FP = ctypes.POINTER(ctypes.c_float)
    sz = ctypes.c_size_t
    lib.pysilmfitz.restype = None
    lib.pysilmfitz.argtypes = [FP, FP, FP, FP, sz, sz, sz, FP, FP, sz,
                               ctypes.POINTER(ctypes.c_int), FP, ctypes.c_int]
    lib.pysilmfitz(data.ctypes.data_as(FP), absr.ctypes.data_as(FP),
                   angr.ctypes.data_as(FP), zf.ctypes.data_as(FP),
                   n, 3, 100, res.ctypes.data_as(FP), err.ctypes.data_as(FP), 1,
                   zr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                   iv.ctypes.data_as(FP), 100)
    z_fit = res.reshape(n, 2)[:, 0]
    med = float(np.median(np.abs(z_fit - z_true)))
    ok_z = np.isfinite(z_fit).all() and med < 3.0
    print(f"  z fit, {n} spots: median |z_fit - z_true| = {med:.2f} nm "
          f"(expected ~1 nm)  [{'PASS' if ok_z else 'FAIL'}]")

    if hasattr(lib, "refit_z_perpoint"):
        print("  refit_z_perpoint (viewer GPU refit): present")
    else:
        print("  refit_z_perpoint: MISSING — this DLL was built from older source.\n"
              "    The pipeline still works; for GPU refit in silm_viewer.py run compile.bat.")
    return bool(ok_z)


def test_silm_gauss_fit(dll_path):
    """Test silm_gauss_fit with a synthetic Gaussian spot."""
    print(f"\n[2/4] Testing silm_gauss_fit: {dll_path}")
    lib = ctypes.CDLL(dll_path)

    # Query CUDA devices
    lib.query_cuda_devices.restype = ctypes.c_int
    n_devices = lib.query_cuda_devices()
    print(f"  CUDA devices: {n_devices}")
    if n_devices == 0:
        print("  [SKIP] No CUDA devices available")
        return False

    # Create synthetic Gaussian spot
    sz = 11
    n = 1
    sigma = 1.5
    N_true = 1000.0
    bg_true = 10.0
    cx, cy = 5.0, 5.0

    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    gauss = N_true / (2 * np.pi * sigma * sigma) * \
            np.exp(-0.5 * ((xx - cx)**2 + (yy - cy)**2) / (sigma * sigma))
    spot = (gauss + bg_true).astype(np.float32)

    # Add Poisson noise
    rng = np.random.default_rng(42)
    spot = rng.poisson(spot).astype(np.float32)

    fit_out = np.zeros(n * 6, dtype=np.float32)
    err_out = np.zeros(n * 7, dtype=np.float32)

    FP = ctypes.POINTER(ctypes.c_float)
    lib.gaussfit_mle_sigmaxy.restype = ctypes.c_int
    lib.gaussfit_mle_sigmaxy.argtypes = [FP, FP, FP,
                                          ctypes.c_int, ctypes.c_int,
                                          ctypes.c_float, ctypes.c_int]

    ret = lib.gaussfit_mle_sigmaxy(
        spot.ctypes.data_as(FP),
        fit_out.ctypes.data_as(FP),
        err_out.ctypes.data_as(FP),
        ctypes.c_int(n), ctypes.c_int(sz),
        ctypes.c_float(1.3), ctypes.c_int(200))

    x_fit, y_fit = fit_out[0], fit_out[1]
    N_fit, bg_fit = fit_out[2], fit_out[3]
    sx_fit, sy_fit = fit_out[4], fit_out[5]

    print(f"  Return code: {ret}")
    print(f"  Fitted: x={x_fit:.2f} y={y_fit:.2f} N={N_fit:.0f} "
          f"bg={bg_fit:.1f} sx={sx_fit:.2f} sy={sy_fit:.2f}")
    print(f"  Truth:  x={cx:.2f} y={cy:.2f} N={N_true:.0f} "
          f"bg={bg_true:.1f} sx={sigma:.2f} sy={sigma:.2f}")

    # Check reasonable fit (within 1 pixel / 50%)
    ok_x = abs(x_fit - cx) < 1.0
    ok_y = abs(y_fit - cy) < 1.0
    ok_N = 0.5 < N_fit / N_true < 2.0
    passed = ret == 0 and ok_x and ok_y and ok_N
    print(f"  [{('PASS' if passed else 'FAIL')}]")
    return passed


def test_gaussfit_Nbg(dll_path):
    """Test gaussfit_Nbg with a synthetic patch."""
    print(f"\n[3/4] Testing gaussfit_Nbg: {dll_path}")
    lib = ctypes.CDLL(dll_path)

    # Check CUDA availability
    lib.get_device_count.restype = ctypes.c_int
    n_devices = lib.get_device_count()
    if n_devices == 0:
        print("  [SKIP] No CUDA devices available")
        return False

    # Create synthetic patch with known N and bg
    H, W = 11, 11
    n = 1
    cx, cy = 5.0, 5.0
    sx, sy = 1.5, 1.5
    N_true = 800.0
    bg_true = 15.0

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gauss = N_true / (2 * np.pi * sx * sy) * \
            np.exp(-0.5 * ((xx - cx)**2 / (sx*sx) + (yy - cy)**2 / (sy*sy)))
    patch = (gauss + bg_true).astype(np.float32)

    rng = np.random.default_rng(123)
    patch = rng.poisson(patch).astype(np.float32)

    FP = ctypes.POINTER(ctypes.c_float)
    x_arr = np.array([cx], dtype=np.float32)
    y_arr = np.array([cy], dtype=np.float32)
    sx_arr = np.array([sx], dtype=np.float32)
    sy_arr = np.array([sy], dtype=np.float32)
    N_out = np.zeros(n, dtype=np.float32)
    bg_out = np.zeros(n, dtype=np.float32)
    crlb_N = np.zeros(n, dtype=np.float32)
    crlb_bg = np.zeros(n, dtype=np.float32)
    llr = np.zeros(n, dtype=np.float32)

    lib.fit_Nbg_cuda.restype = ctypes.c_int
    lib.fit_Nbg_cuda.argtypes = [FP, FP, FP, FP, FP,
                                  ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int,
                                  FP, FP, FP, FP, FP]

    ret = lib.fit_Nbg_cuda(
        patch.ctypes.data_as(FP),
        x_arr.ctypes.data_as(FP),
        y_arr.ctypes.data_as(FP),
        sx_arr.ctypes.data_as(FP),
        sy_arr.ctypes.data_as(FP),
        ctypes.c_int(n), ctypes.c_int(H), ctypes.c_int(W),
        ctypes.c_int(200),
        N_out.ctypes.data_as(FP),
        bg_out.ctypes.data_as(FP),
        crlb_N.ctypes.data_as(FP),
        crlb_bg.ctypes.data_as(FP),
        llr.ctypes.data_as(FP))

    print(f"  Return code: {ret}")
    print(f"  Fitted: N={N_out[0]:.0f} bg={bg_out[0]:.1f}")
    print(f"  Truth:  N={N_true:.0f} bg={bg_true:.1f}")
    print(f"  CRLB:   N={crlb_N[0]:.1f} bg={crlb_bg[0]:.2f}")

    ok_N = 0.5 < N_out[0] / N_true < 2.0
    passed = ret == 0 and ok_N
    print(f"  [{('PASS' if passed else 'FAIL')}]")
    return passed


def test_gmm_align(dll_path):
    """Test gmm_align by registering a point cloud against a known shift."""
    print(f"\n[4/4] Testing gmm_align: {dll_path}")
    lib = ctypes.CDLL(dll_path)

    lib.query_cuda_devices.restype = ctypes.c_int
    if lib.query_cuda_devices() == 0:
        print("  [SKIP] No CUDA devices available")
        return False

    # addone sanity check (in gmm_align.cu: int addone(int x) { return x + 1; })
    lib.addone.restype = ctypes.c_int
    lib.addone.argtypes = [ctypes.c_int]
    print(f"  addone test: 41 + 1 = {lib.addone(41)}")

    # One group: reference cloud, moving cloud = reference shifted by a known amount
    rng = np.random.default_rng(7)
    n_pts = 400
    dx_true, dy_true = 1.5, -0.8
    rx = rng.uniform(0, 180, n_pts).astype(np.float32)
    ry = rng.uniform(0, 180, n_pts).astype(np.float32)
    rsx = np.full(n_pts, 1.3, dtype=np.float32)
    rsy = np.full(n_pts, 1.3, dtype=np.float32)
    mx = (rx - dx_true).astype(np.float32)
    my = (ry - dy_true).astype(np.float32)

    roff = np.array([0, n_pts], dtype=np.int32)
    moff = np.array([0, n_pts], dtype=np.int32)
    G = 1
    params = np.zeros((G, 5), dtype=np.float32)
    obj = np.zeros(G, dtype=np.float32)

    FP = ctypes.POINTER(ctypes.c_float)
    IP = ctypes.POINTER(ctypes.c_int)
    c_int, c_float = ctypes.c_int, ctypes.c_float

    lib.gmm_align_cuda.restype = c_int
    lib.gmm_align_cuda.argtypes = [
        FP, FP, FP, FP, IP,
        FP, FP, IP,
        FP, FP,
        c_int, c_int, c_int,
        c_int, c_int, c_int,
        c_float, c_float, c_float, c_float,
        c_float, c_float,
        c_float, c_float,
        c_float, c_float]

    def fp(a):
        return a.ctypes.data_as(FP)

    def ip(a):
        return a.ctypes.data_as(IP)

    ret = lib.gmm_align_cuda(
        fp(rx), fp(ry), fp(rsx), fp(rsy), ip(roff),
        fp(mx), fp(my), ip(moff),
        fp(params), fp(obj),
        c_int(G), c_int(n_pts), c_int(n_pts),
        c_int(400), c_int(0), c_int(0),
        c_float(8.0), c_float(0.5), c_float(0.01), c_float(0.01),
        c_float(0.99), c_float(1.01),
        c_float(-4.0), c_float(4.0),
        c_float(-0.001745), c_float(0.001745))

    dx_fit, dy_fit = params[0, 0], params[0, 1]
    print(f"  Return code: {ret}")
    print(f"  Fitted: dx={dx_fit:+.2f} dy={dy_fit:+.2f}  objective={obj[0]:.1f}")
    print(f"  Truth:  dx={dx_true:+.2f} dy={dy_true:+.2f}")

    passed = ret == 0 and abs(abs(dx_fit) - abs(dx_true)) < 0.5 \
                      and abs(abs(dy_fit) - abs(dy_true)) < 0.5
    print(f"  [{('PASS' if passed else 'FAIL')}]")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Test CUDA DLLs")
    parser.add_argument("--dll-dir", default=None,
                        help="Directory containing compiled DLLs/SOs")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs = ['.', script_dir,
                   os.path.join('.', 'GPU_fit'),
                   os.path.join(script_dir, '..')]
    if args.dll_dir:
        search_dirs.insert(0, args.dll_dir)

    print("=" * 60)
    print("  SiLM CUDA DLL Test Suite")
    print("=" * 60)
    print(f"  Platform: {platform.system()} {platform.machine()}")
    print(f"  Python:   {sys.version.split()[0]}")
    print(f"  NumPy:    {np.__version__}")

    results = {}
    for name, test_fn in [
        ('silm_lse_zrange', test_silm_lse_zrange),
        ('silm_gauss_fit', test_silm_gauss_fit),
        ('gaussfit_Nbg', test_gaussfit_Nbg),
        ('gmm_align', test_gmm_align),
    ]:
        path = find_dll(name, search_dirs)
        if path is None:
            print(f"\n[?/?] {name}: NOT FOUND in {search_dirs}")
            results[name] = None
        else:
            try:
                results[name] = test_fn(path)
            except Exception as e:
                print(f"  [ERROR] {e}")
                results[name] = False

    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    all_pass = True
    for name, status in results.items():
        if status is None:
            icon = "⚠️  NOT FOUND"
            all_pass = False
        elif status:
            icon = "✅  PASS"
        else:
            icon = "❌  FAIL"
            all_pass = False
        print(f"  {name:25s} {icon}")

    print("=" * 60)
    if all_pass:
        print("  All tests passed! GPU fitting is ready.")
    else:
        print("  Some tests failed. See details above.")
    print("=" * 60)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
