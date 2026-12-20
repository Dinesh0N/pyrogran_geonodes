"""Unit tests for Sparse-Tile speedup, multi-algorithm transport, combustion models, boundaries & dual-rest."""

from __future__ import annotations

import ctypes
import math
import time
import unittest

from tests.test_inferno_features import _load_lib, _make_base_params


class TestHoudiniModularAlgorithms(unittest.TestCase):
    def test_all_advection_algorithms_and_enstrophy(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 32, 32, 48
        total = nx * ny * nz
        sx, sy = ny * nz, nz
        bbox = (ctypes.c_int32 * 6)()

        enstrophies = {}
        for mode in (0, 1, 2, 3):
            eng = lib.sf_create(nx, ny, nz)
            try:
                p = _make_base_params(nx, ny, nz)
                p.dx = 2.4 / nx
                p.advection_mode = mode
                p.advection_reflection = 0.85
                p.disturbance = 2.5
                p.wavelet_detail = 0.8 if mode > 0 else 0.0
                for f in range(1, 22):
                    p.frame_index = f
                    lib.sf_step(eng, ctypes.byref(p), bbox)
                den = lib.sf_get_density(eng)
                flm = lib.sf_get_flame(eng)
                pu = lib.sf_get_velocity_x(eng)
                pv = lib.sf_get_velocity_y(eng)
                pw = lib.sf_get_velocity_z(eng)
                self.assertTrue(all(math.isfinite(den[i]) and math.isfinite(flm[i]) for i in range(0, total, 8)))
                self.assertGreater(max(den[i] for i in range(total)), 0.1)
                self.assertGreater(max(flm[i] for i in range(total)), 0.1)

                ens_sum = 0.0
                cnt = 0
                for x in range(max(1, bbox[0]), min(nx - 1, bbox[3])):
                    for y in range(max(1, bbox[1]), min(ny - 1, bbox[4])):
                        row = x * sx + y * sy
                        for z in range(max(1, bbox[2]), min(nz - 1, bbox[5])):
                            i = row + z
                            if den[i] > 0.03:
                                cx = (pw[i + sy] - pw[i - sy]) - (pv[i + 1] - pv[i - 1])
                                cy = (pu[i + 1] - pu[i - 1]) - (pw[i + sx] - pw[i - sx])
                                cz = (pv[i + sx] - pv[i - sx]) - (pu[i + sy] - pu[i - sy])
                                ens_sum += cx * cx + cy * cy + cz * cz
                                cnt += 1
                self.assertGreater(cnt, 20)
                enstrophies[mode] = ens_sum / cnt
            finally:
                lib.sf_destroy(eng)

        for high_mode in (1, 2, 3):
            self.assertGreater(enstrophies[high_mode], enstrophies[0])

    def test_sparse_tiles_speedup_and_consistency(self) -> None:
        lib = _load_lib()
        lib.sf_get_active_tile_count.argtypes = [ctypes.c_void_p]
        lib.sf_get_active_tile_count.restype = ctypes.c_int32
        lib.sf_get_total_tile_count.argtypes = [ctypes.c_void_p]
        lib.sf_get_total_tile_count.restype = ctypes.c_int32

        nx, ny, nz = 64, 64, 80
        bbox_d = (ctypes.c_int32 * 6)()
        bbox_s = (ctypes.c_int32 * 6)()

        eng_d = lib.sf_create(nx, ny, nz)
        eng_s = lib.sf_create(nx, ny, nz)
        try:
            pd = _make_base_params(nx, ny, nz)
            pd.dx = 2.4 / nx
            pd.sparse_tiles = 0
            ps = _make_base_params(nx, ny, nz)
            ps.dx = 2.4 / nx
            ps.sparse_tiles = 1

            # Warmup 2 steps
            for eng, par, bb in ((eng_d, pd, bbox_d), (eng_s, ps, bbox_s)):
                par.frame_index = 1
                lib.sf_step(eng, ctypes.byref(par), bb)
                lib.sf_reset(eng)

            t0 = time.perf_counter()
            for f in range(1, 16):
                pd.frame_index = f
                lib.sf_step(eng_d, ctypes.byref(pd), bbox_d)
            dt_dense = time.perf_counter() - t0

            t0 = time.perf_counter()
            for f in range(1, 16):
                ps.frame_index = f
                lib.sf_step(eng_s, ctypes.byref(ps), bbox_s)
            dt_sparse = time.perf_counter() - t0

            act = int(lib.sf_get_active_tile_count(eng_s))
            tot = int(lib.sf_get_total_tile_count(eng_s))
            self.assertGreater(tot, 0)
            self.assertLess(act, int(tot * 0.72))
            self.assertLess(dt_sparse, dt_dense * 0.85)
            self.assertLessEqual(abs(int(bbox_s[5]) - int(bbox_d[5])), 2)
        finally:
            lib.sf_destroy(eng_d)
            lib.sf_destroy(eng_s)

    def test_combustion_modes_boundaries_and_dual_rest(self) -> None:
        lib = _load_lib()
        lib.sf_get_packed_rest.argtypes = [ctypes.c_void_p]
        lib.sf_get_packed_rest.restype = ctypes.POINTER(ctypes.c_float)

        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()

        for c_mode in (1, 2):
            eng = lib.sf_create(nx, ny, nz)
            try:
                p = _make_base_params(nx, ny, nz)
                p.combustion_mode = c_mode
                p.oxygen_rate = 1.25
                p.wavelet_detail = 1.1
                p.baroclinic_strength = 1.4
                p.boundary_flags = 63
                p.enable_dual_rest = 1
                for f in range(1, 16):
                    p.frame_index = f
                    lib.sf_step(eng, ctypes.byref(p), bbox)
                den = lib.sf_get_density(eng)
                flm = lib.sf_get_flame(eng)
                rest = lib.sf_get_packed_rest(eng)
                self.assertGreater(max(flm[i] for i in range(total)), 0.15)
                # Closed box container walls (x=0 and z=nz-1) must keep zero density
                self.assertEqual(den[0], 0.0)
                self.assertEqual(den[(12 * ny + 12) * nz + (nz - 1)], 0.0)
                # Advected rest coordinates must stay finite and deviate from initial static center
                c_idx = ((12 * ny + 12) * nz + 10) * 3
                self.assertTrue(math.isfinite(rest[c_idx + 2]))
                self.assertGreater(abs(rest[c_idx + 2] - (10.5 / nz)), 1e-3)
            finally:
                lib.sf_destroy(eng)

    def test_ensure_internal_tree_preserves_interface_links(self) -> None:
        from pathlib import Path

        solver_src = (Path(__file__).resolve().parents[1] / "core" / "solver_node.py").read_text(encoding="utf-8")
        start = solver_src.index("def _ensure_internal_tree(")
        end = solver_src.index("def _get_engine(", start)
        fn_body = solver_src[start:end]
        self.assertNotIn(".interface.clear(", fn_body)
        self.assertIn(".interface.move_to_parent(", fn_body)

    def test_compact_pack_upres2x_and_real_fire_physics(self) -> None:
        lib = _load_lib()
        lib.sf_get_packed_dft.argtypes = [ctypes.c_void_p]
        lib.sf_get_packed_dft.restype = ctypes.POINTER(ctypes.c_float)
        lib.sf_pack_active_bbox.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        lib.sf_pack_active_bbox_upres2x.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        lib.sf_pack_active_bbox_rgba.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_float,
        ]

        nx, ny, nz = 32, 32, 48
        eng = lib.sf_create(nx, ny, nz)
        bbox = (ctypes.c_int32 * 6)()
        try:
            p = _make_base_params(nx, ny, nz)
            p.wavelet_detail = 1.15
            p.baroclinic_strength = 0.85
            p.enable_dual_rest = 1
            p.radiative_heat = 0.35
            p.premixed_blue = 0.85
            p.puffing_strength = 0.45
            p.flame_temp = 2750.0
            for f in range(1, 16):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)

            x0, y0, z0, x1, y1, z1 = [int(bbox[i]) for i in range(6)]
            bx, by, bz = x1 - x0, y1 - y0, z1 - z0
            self.assertGreater(bx, 0)
            self.assertGreater(by, 0)
            self.assertGreater(bz, 0)

            full_ptr = lib.sf_get_packed_dft(eng)
            n_sub = bx * by * bz
            sub_dft = (ctypes.c_float * (n_sub * 3))()
            sub_rest = (ctypes.c_float * (n_sub * 3))()
            lib.sf_pack_active_bbox(eng, bbox, sub_dft, sub_rest, 1)

            max_t = 0.0
            for lx in range(bx):
                for ly in range(by):
                    for lz in range(bz):
                        src = (((x0 + lx) * ny + (y0 + ly)) * nz + (z0 + lz)) * 3
                        dst = ((lx * by + ly) * bz + lz) * 3
                        self.assertEqual(sub_dft[dst], full_ptr[src])
                        self.assertEqual(sub_dft[dst + 1], full_ptr[src + 1])
                        self.assertEqual(sub_dft[dst + 2], full_ptr[src + 2])
                        self.assertTrue(math.isfinite(sub_rest[dst + 2]))
                        if sub_dft[dst + 2] > max_t:
                            max_t = sub_dft[dst + 2]

            # Premixed blue base must elevate peak display temp at rich injector core into >= 3100 K
            self.assertGreater(max_t, 3100.0)

            # 2x Wavelet Super-Resolution active bbox packing
            bbox2x = (ctypes.c_int32 * 6)()
            n_sub2 = (bx * 2) * (by * 2) * (bz * 2)
            sub2x = (ctypes.c_float * (n_sub2 * 3))()
            rest2x = (ctypes.c_float * (n_sub2 * 3))()
            lib.sf_pack_active_bbox_upres2x(eng, bbox, bbox2x, sub2x, rest2x, 1, ctypes.c_float(1.1))
            self.assertEqual([int(bbox2x[i]) for i in range(6)], [x0 * 2, y0 * 2, z0 * 2, x1 * 2, y1 * 2, z1 * 2])

            max_d2 = 0.0
            max_f2 = 0.0
            for k in range(0, n_sub2 * 3, 3):
                d_v, f_v, t_v = sub2x[k], sub2x[k + 1], sub2x[k + 2]
                self.assertTrue(math.isfinite(d_v) and math.isfinite(f_v) and math.isfinite(t_v))
                self.assertTrue(math.isfinite(rest2x[k + 2]))
                if d_v > max_d2:
                    max_d2 = d_v
                if f_v > max_f2:
                    max_f2 = f_v
            self.assertGreater(max_d2, 0.1)
            self.assertGreater(max_f2, 0.1)

            # GPU Z-Y-X RGBA packer verification (1x exact order & 2x Upres)
            dims_out = (ctypes.c_int32 * 3)()
            rgba1x = (ctypes.c_float * (n_sub * 4))()
            lib.sf_pack_active_bbox_rgba(eng, bbox, dims_out, rgba1x, 0, ctypes.c_float(1.1))
            self.assertEqual([int(dims_out[0]), int(dims_out[1]), int(dims_out[2])], [bx, by, bz])
            for lz in range(bz):
                for ly in range(by):
                    for lx in range(bx):
                        src = (((x0 + lx) * ny + (y0 + ly)) * nz + (z0 + lz)) * 3
                        dst4 = ((lz * by + ly) * bx + lx) * 4
                        self.assertEqual(rgba1x[dst4], full_ptr[src])
                        self.assertEqual(rgba1x[dst4 + 1], full_ptr[src + 1])
                        self.assertEqual(rgba1x[dst4 + 2], full_ptr[src + 2])
                        self.assertTrue(math.isfinite(rgba1x[dst4 + 3]))

            rgba2x = (ctypes.c_float * (n_sub2 * 4))()
            lib.sf_pack_active_bbox_rgba(eng, bbox, dims_out, rgba2x, 1, ctypes.c_float(1.1))
            self.assertEqual([int(dims_out[0]), int(dims_out[1]), int(dims_out[2])], [bx * 2, by * 2, bz * 2])
            self.assertGreater(max(rgba2x[k] for k in range(0, n_sub2 * 4, 4)), 0.1)
            self.assertGreater(max(rgba2x[k + 1] for k in range(0, n_sub2 * 4, 4)), 0.1)
        finally:
            lib.sf_destroy(eng)


if __name__ == "__main__":
    unittest.main()
