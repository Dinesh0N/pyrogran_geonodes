"""Regression tests covering C++ ABI, numerical safety, cache validation, VDB export, and AST invariants."""

from __future__ import annotations

import ast
import ctypes
import importlib
import inspect
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_EXT_ROOT = Path(__file__).resolve().parent.parent
if str(_EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXT_ROOT))

from core import cache as sc  # noqa: E402
from core import native_solver as ns  # noqa: E402
from core import vdb_exporter as vx  # noqa: E402


class TestNativeSolverRegressions(unittest.TestCase):
    def test_abi_layout_matches_cpp(self) -> None:
        lib = ns.get_native_library()
        self.assertEqual(ctypes.sizeof(ns.SolverParams), 328)
        self.assertEqual(ctypes.alignment(ns.SolverParams), 4)
        self.assertEqual(lib.sf_params_size(), ctypes.sizeof(ns.SolverParams))
        self.assertEqual(lib.sf_get_max_particles(), 512)
        self.assertIn("Multigrid", ns.get_backend_info())

    def test_solid_mask_non_binary_255_and_nan_params(self) -> None:
        if np is None:
            self.skipTest("numpy not available")
        eng = ns.VoxelSmokeFireEngine("reg_solid", 24, 24, 32)
        try:
            nx, ny, nz = eng.nx, eng.ny, eng.nz
            solid = np.zeros((nx * ny * nz,), dtype=np.uint8)
            solid[10 * ny * nz + 10 * nz + 8 : 10 * ny * nz + 10 * nz + 14] = 255
            eng.set_solid_mask(solid)

            p = ns.SolverParams()
            p.dt = 1.0 / 24.0
            p.dx = 0.08
            p.buoyancy = 2.0
            p.smoke_gravity = 0.2
            p.fuel_rate = 1.2
            p.burn_rate = 0.8
            p.flame_temp = 1800.0
            p.smoke_density = 1.0
            p.dissipation = 0.96
            p.cooling = 0.92
            p.pressure_iters = 6
            p.emit_min[:] = (0.35, 0.35, 0.1)
            p.emit_max[:] = (0.65, 0.65, 0.3)
            p.sparse_tiles = 1
            for f in range(4):
                p.frame_index = f
                eng.step(p)
            den, flm, tmp_f = eng.get_arrays()
            self.assertTrue(np.all(np.isfinite(den)))
            self.assertTrue(np.all(np.isfinite(flm)))
            self.assertTrue(np.all(np.isfinite(tmp_f)))

            # NaN/Inf parameter sanitization must never crash or poison fields.
            p_bad = ns.SolverParams()
            p_bad.dt = float("nan")
            p_bad.dx = float("inf")
            p_bad.buoyancy = float("nan")
            p_bad.vorticity = float("inf")
            p_bad.turbulence = float("nan")
            p_bad.flame_temp = float("nan")
            p_bad.wavelet_detail = float("inf")
            p_bad.frame_index = 5
            eng.step(p_bad)
            den, flm, tmp_f = eng.get_arrays()
            self.assertTrue(np.all(np.isfinite(den)))
            self.assertTrue(np.all(np.isfinite(flm)))
            self.assertTrue(np.all(np.isfinite(tmp_f)))
        finally:
            eng.cleanup()

    def test_all_advection_and_combustion_modes_and_packers(self) -> None:
        if np is None:
            self.skipTest("numpy not available")
        for adv_mode in (0, 1, 2, 3):
            for comb_mode in (0, 1, 2):
                eng = ns.VoxelSmokeFireEngine(f"reg_{adv_mode}_{comb_mode}", 24, 24, 24)
                try:
                    p = ns.SolverParams()
                    p.dt = 1.0 / 24.0
                    p.dx = 0.08
                    p.buoyancy = 2.0
                    p.fuel_rate = 1.5
                    p.burn_rate = 0.9
                    p.flame_temp = 2000.0
                    p.smoke_density = 1.2
                    p.dissipation = 0.96
                    p.cooling = 0.92
                    p.pressure_iters = 4
                    p.emit_min[:] = (0.35, 0.35, 0.1)
                    p.emit_max[:] = (0.65, 0.65, 0.35)
                    p.advection_mode = adv_mode
                    p.combustion_mode = comb_mode
                    p.enable_dual_rest = 1 if adv_mode == 3 else 0
                    p.sparse_tiles = 1
                    p.advection_reflection = 0.5 if adv_mode == 3 else 0.0
                    p.wavelet_detail = 0.4
                    p.frame_index = 0
                    eng.step(p)
                    p.frame_index = 1
                    eng.step(p)

                    bb = eng.last_bbox
                    bx, by, bz = max(1, bb[3] - bb[0]), max(1, bb[4] - bb[1]), max(1, bb[5] - bb[2])
                    out = np.empty((bx * by * bz * 3,), dtype=np.float32)
                    eng.pack_active_bbox(bb, out)
                    self.assertTrue(np.all(np.isfinite(out)))

                    rgba = np.empty((bx * by * bz * 4,), dtype=np.float32)
                    eng.pack_active_bbox_rgba(bb, rgba)
                    self.assertTrue(np.all(np.isfinite(rgba)))

                    out2x = np.empty((bx * by * bz * 8 * 3,), dtype=np.float32)
                    eng.pack_active_bbox_upres2x(bb, out2x, wavelet_strength=0.4)
                    self.assertTrue(np.all(np.isfinite(out2x)))
                finally:
                    eng.cleanup()

    def test_buffer_validation_and_plan_domainless_edge_cases(self) -> None:
        if np is None:
            self.skipTest("numpy not available")
        eng = ns.VoxelSmokeFireEngine("reg_val", 16, 16, 16)
        try:
            bb = (0, 0, 0, 4, 4, 4)
            with self.assertRaises(ValueError):
                eng.pack_active_bbox(bb, np.empty((4 * 4 * 4 * 3,), dtype=np.float64))
            with self.assertRaises(ValueError):
                eng.pack_active_bbox(bb, np.empty((4 * 4 * 4 * 3 - 1,), dtype=np.float32))
            with self.assertRaises(ValueError):
                arr = np.empty((4 * 4 * 4 * 3 * 2,), dtype=np.float32)[::2]
                eng.pack_active_bbox(bb, arr)
            with self.assertRaises(ValueError):
                eng.set_curve_guide(np.zeros((2, 5), dtype=np.float32), (0.0, 0.0, 0.0), 0.1, 0.3)
        finally:
            eng.cleanup()

        origin, dims = ns.plan_domainless_grid(
            0.1,
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            current_origin=None,
            current_dims=None,
            padding_voxels=4,
            max_extent=64,
            floor_enabled=True,
            floor_world_z=0.5,
        )
        self.assertEqual(len(dims), 3)
        self.assertGreaterEqual(origin[2] * 0.1, 0.5 - 1e-5)

        _orig_nf, dims_nf = ns.plan_domainless_grid(
            float("nan"),
            (float("nan"), 0.0, 0.0),
            (1.0, float("inf"), 1.0),
            padding_voxels=4,
            max_extent=64,
            floor_enabled=True,
            floor_world_z=float("nan"),
        )
        self.assertTrue(all(16 <= d <= 64 for d in dims_nf))

        self.assertEqual(ns.snap8(float("nan")), 16)
        self.assertEqual(ns.snap8(float("inf")), 16)
        self.assertEqual(ns.snap8(float("-inf")), 16)


class TestCacheRegressions(unittest.TestCase):
    def test_path_traversal_corrupt_disk_and_lru_eviction(self) -> None:
        if np is None:
            self.skipTest("numpy not available")
        with tempfile.TemporaryDirectory() as tmp:
            cache = sc.VoxelSimulationCache(max_bytes=2000)
            orig_dir_fn = cache._disk_dir
            cache._disk_dir = lambda: tmp  # type: ignore[method-assign]
            try:
                safe_uid = sc._sanitize_uid("../../evil/uid name!")
                self.assertNotIn("/", safe_uid)
                self.assertNotIn("..", safe_uid)

                uid = "test_uid"
                sig = "sig_abc"
                sub = np.linspace(0.1, 1.0, 2 * 2 * 2 * 3, dtype=np.float32)
                cache.put_compact(uid, 1, sig, 16, 16, 16, (0, 0, 0, 2, 2, 2), sub, write_disk=True)
                self.assertTrue(any(f.endswith(".pgc") for f in os.listdir(tmp)))

                # clear_ram keeps disk files so restore_domainless can reload them.
                cache.clear_ram(uid)
                self.assertIsNotNone(cache.restore_domainless(uid, 1, sig, allow_disk=True))

                # Corrupt .pgc payloads must be rejected safely.
                disk_path = Path(tmp) / next(f for f in os.listdir(tmp) if f.endswith(".pgc"))
                bad_hdr = struct.pack(
                    "<8s13i4f",
                    b"PGFC0005",
                    16,
                    16,
                    16,
                    0,
                    -1,  # negative y0
                    0,
                    2,
                    2,
                    2,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
                cache.clear_ram(uid)
                disk_path.write_bytes(bad_hdr + b"\x00" * 32)
                self.assertIsNone(cache.restore_domainless(uid, 1, sig, allow_disk=True))

                bad_pcnt = struct.pack(
                    "<8s13i4f",
                    b"PGFC0005",
                    16,
                    16,
                    16,
                    0,
                    0,
                    0,
                    2,
                    2,
                    2,
                    9999,  # oversized p_cnt
                    0,
                    0,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
                cache.clear_ram(uid)
                disk_path.write_bytes(bad_pcnt)
                self.assertIsNone(cache.restore_domainless(uid, 1, sig, allow_disk=True))

                # clear() deletes disk files.
                cache.clear(uid, delete_disk=True)
                self.assertEqual([f for f in os.listdir(tmp) if f.endswith(".pgc")], [])

                # Global RAM LRU eviction honors max_bytes.
                big = np.ones((8 * 8 * 4 * 3,), dtype=np.float32)  # 1536 bytes as float16
                cache.put_compact(uid, 2, sig, 16, 16, 16, (0, 0, 0, 8, 8, 4), big, write_disk=False)
                cache.put_compact(uid, 3, sig, 16, 16, 16, (0, 0, 0, 8, 8, 4), big, write_disk=False)
                self.assertIsNone(cache.restore_domainless(uid, 2, sig, allow_disk=False))
                self.assertIsNotNone(cache.restore_domainless(uid, 3, sig, allow_disk=False))
            finally:
                cache._disk_dir = orig_dir_fn  # type: ignore[method-assign]


class TestVdbExporterRegressions(unittest.TestCase):
    def test_origin_half_voxel_divergence_sign_and_atomic_write(self) -> None:
        if np is None:
            self.skipTest("numpy not available")

        written: dict[str, list] = {}

        class _FakeGrid:
            def __init__(self, bg=0.0) -> None:
                self.bg = bg
                self.name = ""
                self.gridClass = None
                self.transform = None
                self.array = None

            def copyFromArray(self, arr, tolerance=0.0):
                self.array = np.array(arr, copy=True)

            def activeVoxelCount(self):
                return int(np.count_nonzero(self.array)) if self.array is not None else 0

        def _mk_tx(voxelSize: float = 1.0):
            tx = types.SimpleNamespace(dx=voxelSize, origin=None)

            def _post_translate(xyz):
                tx.origin = tuple(float(v) for v in xyz)

            tx.postTranslate = _post_translate
            tx.deepCopy = lambda: types.SimpleNamespace(dx=tx.dx, origin=tx.origin)
            return tx

        fake_vdb = types.SimpleNamespace(
            FloatGrid=_FakeGrid,
            Vec3SGrid=_FakeGrid,
            GridClass=types.SimpleNamespace(FOG_VOLUME="FOG_VOLUME"),
            createLinearTransform=_mk_tx,
            write=lambda path, grids: (Path(path).write_bytes(b"VDB"), written.setdefault("grids", grids)),
        )

        class _FakeEngine:
            nx, ny, nz = 4, 4, 4
            last_bbox = (1, 1, 1, 3, 3, 3)

            def get_packed_dft(self):
                arr = np.zeros((4, 4, 4, 3), dtype=np.float32)
                arr[1:3, 1:3, 1:3, 0] = 1.0
                return arr.ravel()

            def get_velocities(self):
                z = np.zeros((4, 4, 4), dtype=np.float32)
                return z, z, z

            def get_divergence(self):
                return np.full((4, 4, 4), 2.5, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "frame_0001.vdb")
            with mock.patch.dict(sys.modules, {"openvdb": fake_vdb}):
                importlib.reload(vx)
                vx.export_vdb_frame(
                    out_path,
                    _FakeEngine(),
                    dx=0.1,
                    dom_min_world=(1.0, 2.0, 3.0),
                    mask_with_density=True,
                    include_divergence=True,
                    use_display_fields=True,
                )
            self.assertTrue(os.path.isfile(out_path))
            by_name = {g.name: g for g in written["grids"]}
            self.assertEqual(by_name["density"].gridClass, "FOG_VOLUME")
            # Half-voxel center offset: dom_min + (x0 + 0.5) * dx
            expected_origin = (1.15, 2.15, 3.15)
            for got, exp in zip(by_name["density"].transform.origin, expected_origin, strict=True):
                self.assertAlmostEqual(got, exp, places=5)
            # C++ stores -div(u); exporter negates back to +div(u).
            self.assertAlmostEqual(float(by_name["divergence"].array[0, 0, 0]), -2.5, places=5)


class TestSourceInvariants(unittest.TestCase):
    def test_solver_node_static_fixes(self) -> None:
        src = (_EXT_ROOT / "core" / "solver_node.py").read_text(encoding="utf-8")
        self.assertNotIn("/home/mad-max", src)
        self.assertNotIn("_LAST_STRIDE", src)
        self.assertNotIn("_BYPASS_CACHE_READ", src)
        self.assertIn("_get_compare_input(", src)
        self.assertIn("close_floor=1 if close_floor else 0", src)
        self.assertIn("remove_lights: bool = True", src)
        self.assertIn("_on_undo_redo_post", src)

        tree = ast.parse(src)
        valid_kwargs = set(inspect.signature(ns.plan_domainless_grid).parameters)
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("plan_domainless_grid")
        ]
        self.assertGreater(len(calls), 0)
        for call in calls:
            for kw in call.keywords:
                if kw.arg is not None:
                    self.assertIn(kw.arg, valid_kwargs)

        # Verify Flame Temp minimum is lowered to 200.0.
        self.assertIn('("Flame Temp", "NodeSocketFloat", 2650.0, 200.0,', src)

    def test_shader_and_viewport_invariants(self) -> None:
        sb_src = (_EXT_ROOT / "core" / "shader_builder.py").read_text(encoding="utf-8")
        tree = ast.parse(sb_src)
        flame_styles = None
        for stmt in tree.body:
            if isinstance(stmt, ast.AnnAssign) and getattr(stmt.target, "id", "") == "FLAME_STYLES":
                flame_styles = ast.literal_eval(stmt.value)
                break
        self.assertIsNotNone(flame_styles)
        assert flame_styles is not None
        for style_name in ("HEAVY_SMOKE", "STEAM_WHITE", "COOL_FOG", "SIGNAL_CRIMSON", "SIGNAL_TEAL"):
            self.assertTrue(flame_styles[style_name].get("pure_smoke"), f"{style_name} missing pure_smoke=True")
        self.assertIn("PG_PremixedBlueBase", sb_src)

        gv_src = (_EXT_ROOT / "core" / "gpu_viewport.py").read_text(encoding="utf-8")
        self.assertNotIn("aces_tonemap", gv_src)
        self.assertNotIn('"BLUE_GAS"', gv_src)
        self.assertIn('"ADDITIVE_PREMULT"', gv_src)
        self.assertIn("inverted_safe()", gv_src)
        self.assertIn("is_perspective", gv_src)

        # Ensure native_solver has no -march=native or -ffast-math.
        ns_src = (_EXT_ROOT / "core" / "native_solver.py").read_text(encoding="utf-8")
        self.assertNotIn("-march=native", ns_src)
        self.assertNotIn("-ffast-math", ns_src)

    def test_cpp26_simd_dispatch_and_tile_solid_fast_path(self) -> None:
        info = ns.get_backend_info()
        self.assertIn("C++26", info)
        self.assertIn("Multigrid", info)
        tier = ns.get_simd_tier()
        simd_name = ns.get_active_simd_name()
        self.assertIn(tier, (0, 1, 2))
        self.assertIn(simd_name, ("Scalar", "AVX2+FMA", "AVX-512+FMA"))

        if np is None:
            self.skipTest("numpy not available")
        eng = ns.VoxelSmokeFireEngine("reg_ths", 32, 32, 40)
        try:
            nx, ny, nz = eng.nx, eng.ny, eng.nz
            solid = np.zeros((nx, ny, nz), dtype=np.uint8)
            solid[14:18, 14:18, 12:18] = 255
            eng.set_solid_mask(solid.ravel())
            p = ns.SolverParams()
            p.dt = 1.0 / 24.0
            p.dx = 0.08
            p.buoyancy = 3.2
            p.fuel_rate = 1.8
            p.burn_rate = 1.1
            p.flame_temp = 2400.0
            p.smoke_density = 1.4
            p.dissipation = 0.96
            p.cooling = 0.90
            p.pressure_iters = 4
            p.emit_min[:] = (0.35, 0.35, 0.08)
            p.emit_max[:] = (0.65, 0.65, 0.24)
            p.close_floor = 1
            p.has_collider = 2
            p.sparse_tiles = 1
            for f in range(8):
                p.frame_index = f
                eng.step(p)
            den, flm, tmp_f = eng.get_arrays()
            vx_a, vy_a, vz_a = eng.get_velocities()
            self.assertTrue(np.all(np.isfinite(den)))
            self.assertTrue(np.all(np.isfinite(flm)))
            self.assertTrue(np.all(np.isfinite(tmp_f)))
            self.assertTrue(np.all(np.isfinite(vx_a)))
            self.assertTrue(np.all(np.isfinite(vy_a)))
            self.assertTrue(np.all(np.isfinite(vz_a)))
            # Zero fluid leakage inside solid obstacle interior
            self.assertEqual(float(np.max(den[15:17, 15:17, 13:17])), 0.0)
            self.assertEqual(float(np.max(flm[15:17, 15:17, 13:17])), 0.0)
        finally:
            eng.cleanup()

    def test_domainless_vel_hint_and_gpu_compute_shaders(self) -> None:
        o_base, d_base = ns.plan_domainless_grid(
            0.1,
            (-0.2, -0.2, 0.0),
            (0.2, 0.2, 0.4),
            padding_voxels=8,
            max_extent=128,
        )
        o_lead, d_lead = ns.plan_domainless_grid(
            0.1,
            (-0.2, -0.2, 0.0),
            (0.2, 0.2, 0.4),
            padding_voxels=8,
            max_extent=128,
            vel_hint=(0.8, 0.0, 0.6),
        )
        self.assertGreater(o_lead[0] + d_lead[0], o_base[0] + d_base[0])
        self.assertGreater(o_lead[2] + d_lead[2], o_base[2] + d_base[2])

        from core import gpu_compute as gc

        self.assertFalse(gc.is_gpu_compute_available())
        if np is not None:
            hybrid = gc.GPUComputeSolver("reg_gpu_fb", 24, 24, 24)
            try:
                self.assertFalse(hybrid.is_gpu_active)
                self.assertIn("Multigrid", hybrid.get_active_backend_name())
            finally:
                hybrid.cleanup()

        import shutil
        import subprocess

        validator = shutil.which("glslangValidator")
        if validator is None:
            self.skipTest("glslangValidator not installed")
        for name in gc.COMPUTE_SHADERS:
            src = gc.build_standalone_glsl(name)
            with tempfile.NamedTemporaryFile("w", suffix=".comp", delete=True) as fh:
                fh.write(src)
                fh.flush()
                res = subprocess.run([validator, "-S", "comp", fh.name], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, f"{name} GLSL invalid:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
