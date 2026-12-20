"""Reproducible speed & physical detail benchmark across all fire/smoke algorithms."""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

ADDON_DIR = Path(__file__).resolve().parent.parent
if str(ADDON_DIR) not in sys.path:
    sys.path.insert(0, str(ADDON_DIR))

from tests.test_inferno_features import SolverParams, _load_lib, _make_base_params  # noqa: E402


def _measure_detail_metrics(lib: ctypes.CDLL, handle: int, nx: int, ny: int, nz: int, dx: float, bbox: tuple[int, ...]) -> tuple[float, float, float, float, int]:
    """Compute vorticity enstrophy, density sharpness gradient, flame sharpness, peak flame, and NaN count."""
    total = nx * ny * nz
    den = lib.sf_get_density(handle)
    flm = lib.sf_get_flame(handle)
    pu = lib.sf_get_velocity_x(handle)
    pv = lib.sf_get_velocity_y(handle)
    pw = lib.sf_get_velocity_z(handle)

    x0 = max(1, int(bbox[0]))
    y0 = max(1, int(bbox[1]))
    z0 = max(1, int(bbox[2]))
    x1 = min(nx - 1, int(bbox[3]))
    y1 = min(ny - 1, int(bbox[4]))
    z1 = min(nz - 1, int(bbox[5]))

    nan_cnt = 0
    for i in range(0, total, 16):
        if not math.isfinite(den[i]) or not math.isfinite(flm[i]):
            nan_cnt += 1

    if x0 >= x1 or y0 >= y1 or z0 >= z1:
        return 0.0, 0.0, 0.0, 0.0, nan_cnt

    sx = ny * nz
    sy = nz
    inv2dx = 0.5 / max(1e-4, dx)
    ens_sum = 0.0
    dgrad_sum = 0.0
    fgrad_sum = 0.0
    peak_flm = 0.0
    cnt = 0

    for x in range(x0, x1):
        for y in range(y0, y1):
            row = x * sx + y * sy
            for z in range(z0, z1):
                i = row + z
                d = den[i]
                f = flm[i]
                if f > peak_flm:
                    peak_flm = f
                if d > 0.03 or f > 0.03:
                    cx = ((pw[i + sy] - pw[i - sy]) - (pv[i + 1] - pv[i - 1])) * inv2dx
                    cy = ((pu[i + 1] - pu[i - 1]) - (pw[i + sx] - pw[i - sx])) * inv2dx
                    cz = ((pv[i + sx] - pv[i - sx]) - (pu[i + sy] - pu[i - sy])) * inv2dx
                    ens_sum += cx * cx + cy * cy + cz * cz

                    dgx = (den[i + sx] - den[i - sx]) * inv2dx
                    dgy = (den[i + sy] - den[i - sy]) * inv2dx
                    dgz = (den[i + 1] - den[i - 1]) * inv2dx
                    dgrad_sum += math.sqrt(dgx * dgx + dgy * dgy + dgz * dgz)

                    fgx = (flm[i + sx] - flm[i - sx]) * inv2dx
                    fgy = (flm[i + sy] - flm[i - sy]) * inv2dx
                    fgz = (flm[i + 1] - flm[i - 1]) * inv2dx
                    fgrad_sum += math.sqrt(fgx * fgx + fgy * fgy + fgz * fgz)
                    cnt += 1

    if cnt == 0:
        return 0.0, 0.0, 0.0, peak_flm, nan_cnt
    return ens_sum / cnt, dgrad_sum / cnt, fgrad_sum / cnt, peak_flm, nan_cnt


def run_benchmark() -> None:
    lib = _load_lib()
    lib.sf_get_active_tile_count.argtypes = [ctypes.c_void_p]
    lib.sf_get_active_tile_count.restype = ctypes.c_int32
    lib.sf_get_total_tile_count.argtypes = [ctypes.c_void_p]
    lib.sf_get_total_tile_count.restype = ctypes.c_int32
    lib.sf_backend_info.argtypes = []
    lib.sf_backend_info.restype = ctypes.c_char_p

    print("Backend:", lib.sf_backend_info().decode("utf-8"))
    configs = [
        ("Dense MacCormack (No Wav)", 0, 1, 0, 0.0, 0.0, 0),
        ("Sparse Semi-Lagrangian", 1, 0, 0, 0.0, 1.0, 0),
        ("Sparse MacCormack", 1, 1, 0, 0.0, 1.0, 0),
        ("Sparse MacCormack+Wavelet", 1, 1, 0, 1.2, 1.2, 1),
        ("Sparse BFECC+Wavelet", 1, 2, 0, 1.2, 1.2, 1),
        ("Sparse AdvRefl+Wavelet", 1, 3, 0, 1.2, 1.2, 1),
        ("Sparse Mac+Wav+Arrhenius", 1, 1, 1, 1.2, 1.2, 1),
        ("Sparse Mac+Wav+Fedkiw", 1, 1, 2, 1.2, 1.2, 1),
    ]

    for nx, ny, nz in ((40, 40, 56), (64, 64, 80)):
        print(f"\n=== Grid {nx}x{ny}x{nz} ({nx*ny*nz:,} voxels), 30 frames ===")
        dense_ms = None
        header = (
            f"{'Algorithm':28s} | {'ms/f':>6s} | {'FPS':>5s} | {'Spd':>5s} | {'Tiles':>9s} | "
            f"{'Enstrophy':>9s} | {'DenGrad':>7s} | {'FlmGrad':>7s} | {'BBox'}"
        )
        print(header)
        print("-" * len(header))

        for label, sparse, adv, comb, wav, baro, dual_r in configs:
            h = lib.sf_create(nx, ny, nz)
            try:
                p = _make_base_params(nx, ny, nz)
                p.dx = 2.4 / nx
                p.disturbance = 3.0
                p.advection_reflection = 0.85
                p.shredding = 1.4
                p.air_drag = 0.35
                p.thermal_diffusion = 0.22
                p.volume_smoothness = 0.72
                p.sparse_tiles = sparse
                p.advection_mode = adv
                p.combustion_mode = comb
                p.wavelet_detail = wav
                p.baroclinic_strength = baro
                p.oxygen_rate = 1.0
                p.enable_dual_rest = dual_r

                bbox = (ctypes.c_int32 * 6)()
                # 2 warmup steps before timing cleanly
                for wf in (1, 2):
                    p.frame_index = wf
                    lib.sf_step(h, ctypes.byref(p), bbox)
                lib.sf_reset(h)

                t0 = time.perf_counter()
                for f in range(1, 31):
                    p.frame_index = f
                    lib.sf_step(h, ctypes.byref(p), bbox)
                avg_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
                if dense_ms is None:
                    dense_ms = avg_ms
                spd = dense_ms / max(0.01, avg_ms)
                act = int(lib.sf_get_active_tile_count(h))
                tot = int(lib.sf_get_total_tile_count(h))
                bb = tuple(int(v) for v in bbox)
                ens, dgr, fgr, pfl, nans = _measure_detail_metrics(lib, h, nx, ny, nz, p.dx, bb)
                assert nans == 0, f"NaN detected in {label}"
                print(
                    f"{label:28s} | {avg_ms:6.2f} | {1000.0/avg_ms:5.1f} | {spd:4.2f}x | "
                    f"{act:3d}/{tot:<5d} | {ens:9.1f} | {dgr:7.2f} | {fgr:7.2f} | {list(bb)}"
                )
            finally:
                lib.sf_destroy(h)


if __name__ == "__main__":
    run_benchmark()
