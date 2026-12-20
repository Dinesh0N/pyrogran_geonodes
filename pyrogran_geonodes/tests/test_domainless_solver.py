"""Comprehensive tests for completely domain-less real-time fire & smoke simulation."""

from __future__ import annotations

import ast
import ctypes
import math
import tempfile
import unittest
from pathlib import Path
from typing import Optional, Tuple

from tests.test_inferno_features import SolverParams, _load_lib, _make_base_params

ADDON_DIR = Path(__file__).resolve().parent.parent


def _load_domainless_planner():
    src = (ADDON_DIR / "core" / "native_solver.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="core/native_solver.py")
    ns: dict[str, object] = {"math": math, "Optional": Optional, "Tuple": Tuple}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("snap8", "plan_domainless_grid"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "core/native_solver.py", "exec"), ns)
    return ns["plan_domainless_grid"]


def _load_domainless_lib() -> ctypes.CDLL:
    lib = _load_lib()
    lib.sf_reframe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.sf_reframe.restype = None
    lib.sf_set_origin.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.sf_set_origin.restype = None
    lib.sf_get_origin.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.sf_get_origin.restype = None
    lib.sf_set_world_floor.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.sf_set_world_floor.restype = None
    return lib


def _set_world_emitter(p: SolverParams, origin: Tuple[int, int, int], dims: Tuple[int, int, int], dx: float, e_world) -> None:
    wmin = (origin[0] * dx, origin[1] * dx, origin[2] * dx)
    spans = (dims[0] * dx, dims[1] * dx, dims[2] * dx)
    for k in range(3):
        lo = (e_world[0][k] - wmin[k]) / max(1e-5, spans[k])
        hi = (e_world[1][k] - wmin[k]) / max(1e-5, spans[k])
        p.emit_min[k] = max(0.0, min(1.0, lo))
        p.emit_max[k] = max(0.0, min(1.0, hi))


class TestDomainlessSimulation(unittest.TestCase):
    def test_planner_growth_hysteresis_floor_and_unbounded_tracking(self) -> None:
        plan_domainless_grid = _load_domainless_planner()
        dx = 0.1
        e_world = ((-0.2, -0.2, 0.0), (0.2, 0.2, 0.4))

        # 1. Initial tight tile-aligned grid around small emitter
        origin, dims = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            current_origin=None,
            current_dims=None,
            active_bbox=None,
            padding_voxels=8,
            max_extent=128,
        )
        self.assertEqual(dims[0] % 8, 0)
        self.assertEqual(dims[1] % 8, 0)
        self.assertEqual(dims[2] % 8, 0)
        self.assertGreaterEqual(dims[0], 24)
        self.assertLessEqual(dims[0], 32)

        # 2. Immediate expansion when active bbox touches all 6 edges
        ox, oy, oz = origin
        nx, ny, nz = dims
        origin2, dims2 = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            current_origin=origin,
            current_dims=dims,
            active_bbox=(1, 1, 1, nx - 1, ny - 1, nz - 1),
            padding_voxels=8,
            max_extent=128,
        )
        self.assertLess(origin2[0], ox)
        self.assertLess(origin2[1], oy)
        self.assertLess(origin2[2], oz)
        self.assertGreater(origin2[0] + dims2[0], ox + nx)
        self.assertGreater(origin2[1] + dims2[1], oy + ny)
        self.assertGreater(origin2[2] + dims2[2], oz + nz)

        # 3. Hysteresis prevents thrashing on small slack, but shrinks cleanly when far inside
        origin_keep, dims_keep = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            current_origin=(0, 0, 0),
            current_dims=(48, 48, 48),
            active_bbox=(10, 10, 10, 38, 38, 38),
            padding_voxels=8,
            max_extent=128,
            anchor_emitter=False,
        )
        self.assertEqual((origin_keep, dims_keep), ((0, 0, 0), (48, 48, 48)))

        origin_shrunk, dims_shrunk = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            current_origin=(0, 0, 0),
            current_dims=(80, 80, 80),
            active_bbox=(34, 34, 34, 46, 46, 46),
            padding_voxels=8,
            max_extent=128,
            anchor_emitter=False,
        )
        self.assertLess(dims_shrunk[0], 80)
        self.assertGreater(origin_shrunk[0], 0)

        # 4. World-space close_floor clamps bottom origin near floor_z
        origin_fl, _dims_fl = plan_domainless_grid(
            voxel_size=0.1,
            emit_world_min=(-0.2, -0.2, 0.5),
            emit_world_max=(0.2, 0.2, 0.9),
            current_origin=None,
            current_dims=None,
            active_bbox=None,
            padding_voxels=8,
            max_extent=128,
            floor_enabled=True,
            floor_world_z=0.5,
        )
        self.assertGreaterEqual(origin_fl[2], 4)  # floor_vz = 5 -> origin_z >= 4

        # 5. Unbounded tracking: emitter teleports to +100 meters in X; grid tracks it while respecting max_extent
        far_emitter = ((99.8, -0.2, 0.0), (100.2, 0.2, 0.4))
        origin_far, dims_far = plan_domainless_grid(
            voxel_size=0.1,
            emit_world_min=far_emitter[0],
            emit_world_max=far_emitter[1],
            current_origin=origin,
            current_dims=dims,
            active_bbox=(8, 8, 8, 16, 16, 16),
            padding_voxels=8,
            max_extent=64,
        )
        self.assertLessEqual(dims_far[0], 64)
        self.assertLessEqual(origin_far[0] * 0.1, 99.8)
        self.assertGreaterEqual((origin_far[0] + dims_far[0]) * 0.1, 100.2)

    def test_domainless_plume_grows_upward_and_sideways_without_clipping(self) -> None:
        plan_domainless_grid = _load_domainless_planner()
        lib = _load_domainless_lib()
        dx = 0.08
        e_world = ((-0.18, -0.18, 0.0), (0.18, 0.18, 0.32))
        origin, dims = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            padding_voxels=6,
            max_extent=96,
        )
        init_dims = dims
        eng = lib.sf_create(*dims)
        bbox = (ctypes.c_int32 * 6)()
        try:
            lib.sf_set_origin(eng, *origin)
            p = _make_base_params(*dims, wind_vx=3.8)
            p.dx = dx
            p.buoyancy = 4.5
            p.emit_vz = 2.2
            p.enable_dual_rest = 1
            reframe_count = 0
            last_bb: Optional[Tuple[int, int, int, int, int, int]] = None

            for f in range(1, 28):
                new_origin, new_dims = plan_domainless_grid(
                    voxel_size=dx,
                    emit_world_min=e_world[0],
                    emit_world_max=e_world[1],
                    current_origin=origin,
                    current_dims=dims,
                    active_bbox=last_bb,
                    padding_voxels=6,
                    max_extent=96,
                )
                if new_origin != origin or new_dims != dims:
                    shift = (new_origin[0] - origin[0], new_origin[1] - origin[1], new_origin[2] - origin[2])
                    lib.sf_reframe(eng, new_dims[0], new_dims[1], new_dims[2], shift[0], shift[1], shift[2])
                    origin, dims = new_origin, new_dims
                    reframe_count += 1
                _set_world_emitter(p, origin, dims, dx, e_world)
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
                last_bb = tuple(int(bbox[i]) for i in range(6))

            orig_out = (ctypes.c_int32 * 3)()
            lib.sf_get_origin(eng, orig_out)
            self.assertEqual((int(orig_out[0]), int(orig_out[1]), int(orig_out[2])), origin)

            self.assertGreater(reframe_count, 0, "Dynamic domain-less grid must grow as plume rises and blows sideways")
            self.assertGreater(dims[2], init_dims[2], "Grid Z extent must grow upward for buoyant plume")
            self.assertGreater(dims[0], init_dims[0], "Grid X extent must grow sideways under wind")

            total = dims[0] * dims[1] * dims[2]
            den = lib.sf_get_density(eng)
            flm = lib.sf_get_flame(eng)
            self.assertTrue(all(math.isfinite(den[i]) and math.isfinite(flm[i]) for i in range(0, total, 4)))
            self.assertGreater(max(den[i] for i in range(total)), 0.2)
            self.assertGreater(max(flm[i] for i in range(total)), 0.2)
        finally:
            lib.sf_destroy(eng)

    def test_moving_emitter_unbounded_tracking_and_particle_conservation(self) -> None:
        plan_domainless_grid = _load_domainless_planner()
        lib = _load_domainless_lib()
        dx = 0.10
        e0 = ((-0.20, -0.20, 0.0), (0.20, 0.20, 0.35))
        origin, dims = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e0[0],
            emit_world_max=e0[1],
            padding_voxels=6,
            max_extent=48,
        )
        init_ox = origin[0]
        eng = lib.sf_create(*dims)
        bbox = (ctypes.c_int32 * 6)()
        try:
            lib.sf_set_origin(eng, *origin)
            p = _make_base_params(*dims)
            p.dx = dx
            p.buoyancy = 2.4
            last_bb: Optional[Tuple[int, int, int, int, int, int]] = None

            for f in range(1, 36):
                # Move emitter steadily across +8.5 meters in world X (nearly 2x the 4.8m max_extent window!)
                em_x = (f - 1) * 0.25
                e_world = ((em_x - 0.20, -0.20, 0.0), (em_x + 0.20, 0.20, 0.35))
                new_origin, new_dims = plan_domainless_grid(
                    voxel_size=dx,
                    emit_world_min=e_world[0],
                    emit_world_max=e_world[1],
                    current_origin=origin,
                    current_dims=dims,
                    active_bbox=last_bb,
                    padding_voxels=6,
                    max_extent=48,
                )
                if new_origin != origin or new_dims != dims:
                    cnt_b = int(lib.sf_get_particle_count(eng))
                    pts_b_ptr = lib.sf_get_packed_particles(eng)
                    world_before = [
                        (
                            origin[0] * dx + float(pts_b_ptr[i * 3 + 0]) * dims[0] * dx,
                            origin[1] * dx + float(pts_b_ptr[i * 3 + 1]) * dims[1] * dx,
                            origin[2] * dx + float(pts_b_ptr[i * 3 + 2]) * dims[2] * dx,
                        )
                        for i in range(cnt_b)
                    ]

                    shift = (new_origin[0] - origin[0], new_origin[1] - origin[1], new_origin[2] - origin[2])
                    lib.sf_reframe(eng, new_dims[0], new_dims[1], new_dims[2], shift[0], shift[1], shift[2])
                    origin, dims = new_origin, new_dims

                    cnt_a = int(lib.sf_get_particle_count(eng))
                    if cnt_b > 0 and cnt_a == cnt_b:
                        pts_a_ptr = lib.sf_get_packed_particles(eng)
                        for i in range(cnt_a):
                            wx = origin[0] * dx + float(pts_a_ptr[i * 3 + 0]) * dims[0] * dx
                            wy = origin[1] * dx + float(pts_a_ptr[i * 3 + 1]) * dims[1] * dx
                            wz = origin[2] * dx + float(pts_a_ptr[i * 3 + 2]) * dims[2] * dx
                            self.assertAlmostEqual(wx, world_before[i][0], places=3)
                            self.assertAlmostEqual(wy, world_before[i][1], places=3)
                            self.assertAlmostEqual(wz, world_before[i][2], places=3)

                _set_world_emitter(p, origin, dims, dx, e_world)
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
                last_bb = tuple(int(bbox[i]) for i in range(6))

            self.assertGreater(origin[0], init_ox + 25, "Grid origin must slide far across world space to track emitter")
            wmin_x = origin[0] * dx
            wmax_x = (origin[0] + dims[0]) * dx
            self.assertLess(wmin_x, 8.5)
            self.assertGreater(wmax_x, 8.5)
            total = dims[0] * dims[1] * dims[2]
            flm = lib.sf_get_flame(eng)
            self.assertGreater(max(flm[i] for i in range(total)), 0.15)
        finally:
            lib.sf_destroy(eng)

    def test_burst_expands_then_shrinks_automatically(self) -> None:
        plan_domainless_grid = _load_domainless_planner()
        lib = _load_domainless_lib()
        dx = 0.08
        e_world = ((-0.18, -0.18, 0.0), (0.18, 0.18, 0.32))
        origin, dims = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            padding_voxels=6,
            max_extent=80,
        )
        eng = lib.sf_create(*dims)
        bbox = (ctypes.c_int32 * 6)()
        try:
            lib.sf_set_origin(eng, *origin)
            p = _make_base_params(*dims)
            p.dx = dx
            p.buoyancy = 5.5
            p.emit_vz = 3.8
            p.source_frames = 12
            p.dissipation = 0.90
            p.cooling = 0.85
            p.flame_expansion = 2.8
            peak_vol = dims[0] * dims[1] * dims[2]
            last_bb: Optional[Tuple[int, int, int, int, int, int]] = None

            for f in range(1, 65):
                em_active = f <= 12
                new_origin, new_dims = plan_domainless_grid(
                    voxel_size=dx,
                    emit_world_min=e_world[0],
                    emit_world_max=e_world[1],
                    current_origin=origin,
                    current_dims=dims,
                    active_bbox=last_bb,
                    padding_voxels=6,
                    max_extent=80,
                    anchor_emitter=em_active,
                )
                if new_origin != origin or new_dims != dims:
                    shift = (new_origin[0] - origin[0], new_origin[1] - origin[1], new_origin[2] - origin[2])
                    lib.sf_reframe(eng, new_dims[0], new_dims[1], new_dims[2], shift[0], shift[1], shift[2])
                    origin, dims = new_origin, new_dims
                _set_world_emitter(p, origin, dims, dx, e_world)
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
                last_bb = tuple(int(bbox[i]) for i in range(6))
                peak_vol = max(peak_vol, dims[0] * dims[1] * dims[2])

            final_vol = dims[0] * dims[1] * dims[2]
            self.assertGreater(peak_vol, 24 * 24 * 24)
            self.assertLess(final_vol, peak_vol, "Grid should shrink back down after burst dissipates")
        finally:
            lib.sf_destroy(eng)

    def test_world_space_close_floor_at_nonzero_elevation(self) -> None:
        plan_domainless_grid = _load_domainless_planner()
        lib = _load_domainless_lib()
        dx = 0.10
        floor_z = 0.6
        floor_vz = int(round(floor_z / dx))
        e_world = ((-0.25, -0.25, 0.70), (0.25, 0.25, 1.00))
        origin, dims = plan_domainless_grid(
            voxel_size=dx,
            emit_world_min=e_world[0],
            emit_world_max=e_world[1],
            padding_voxels=6,
            max_extent=64,
            floor_enabled=True,
            floor_world_z=floor_z,
        )
        eng = lib.sf_create(*dims)
        bbox = (ctypes.c_int32 * 6)()
        try:
            lib.sf_set_origin(eng, *origin)
            lib.sf_set_world_floor(eng, 1, floor_vz)
            p = _make_base_params(*dims)
            p.dx = dx
            p.buoyancy = 0.0
            p.smoke_gravity = 2.0
            p.emit_vz = -2.5
            p.fuel_rate = 0.0
            p.smoke_density = 4.5
            last_bb: Optional[Tuple[int, int, int, int, int, int]] = None

            for f in range(1, 16):
                new_origin, new_dims = plan_domainless_grid(
                    voxel_size=dx,
                    emit_world_min=e_world[0],
                    emit_world_max=e_world[1],
                    current_origin=origin,
                    current_dims=dims,
                    active_bbox=last_bb,
                    padding_voxels=6,
                    max_extent=64,
                    floor_enabled=True,
                    floor_world_z=floor_z,
                )
                if new_origin != origin or new_dims != dims:
                    shift = (new_origin[0] - origin[0], new_origin[1] - origin[1], new_origin[2] - origin[2])
                    lib.sf_reframe(eng, new_dims[0], new_dims[1], new_dims[2], shift[0], shift[1], shift[2])
                    origin, dims = new_origin, new_dims
                lib.sf_set_world_floor(eng, 1, floor_vz)
                _set_world_emitter(p, origin, dims, dx, e_world)
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
                last_bb = tuple(int(bbox[i]) for i in range(6))

            nx, ny, nz = dims
            oz = origin[2]
            den = lib.sf_get_density(eng)
            for z in range(nz):
                if oz + z <= floor_vz:
                    slice_max = max(den[(x * ny + y) * nz + z] for x in range(nx) for y in range(ny))
                    self.assertEqual(slice_max, 0.0)
            above_z = floor_vz - oz + 1
            self.assertTrue(0 <= above_z < nz)
            above_max = max(
                den[(x * ny + y) * nz + z]
                for x in range(nx)
                for y in range(ny)
                for z in range(above_z, min(nz, above_z + 4))
            )
            self.assertGreater(above_max, 0.15)
        finally:
            lib.sf_destroy(eng)

    def test_domainless_cache_structure_and_roundtrip(self) -> None:
        cache_src = (ADDON_DIR / "core" / "cache.py").read_text(encoding="utf-8")
        self.assertIn('b"PGFC0005"', cache_src)
        self.assertIn("def restore_domainless(", cache_src)
        self.assertIn("match_dims: bool = False", cache_src)

        try:
            import numpy as np  # type: ignore[import-not-found]
            from core import cache as sc
        except ImportError:
            return

        cache = sc.VoxelSimulationCache(max_bytes=8 * 1024 * 1024)
        uid = "test_dl_uid"
        sig = ("DOMAINLESS_V1", 0.08, 8, 128)
        frames_data = [
            (1, (24, 24, 24), (4, 4, 2, 20, 20, 18), (-12, -12, -4), (0.5, 0.5, 0.3, 0.8)),
            (2, (32, 24, 40), (6, 4, 2, 28, 20, 34), (-16, -12, -4), (0.52, 0.5, 0.45, 0.9)),
            (3, (40, 32, 48), (4, 6, 4, 36, 26, 42), (-12, -16, -4), (0.60, 0.5, 0.55, 0.75)),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_dir_fn = cache._disk_dir
            cache._disk_dir = lambda: tmpdir  # type: ignore[method-assign]
            try:
                expected_subs = {}
                for f, (nx, ny, nz), bb, orig, linfo in frames_data:
                    bx, by, bz = bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]
                    sub = np.linspace(0.0, 1.5, bx * by * bz * 3, dtype=np.float32) + f * 0.1
                    pts = np.array([[0.4, 0.5, 0.2], [0.6, 0.5, 0.7]], dtype=np.float32)
                    pvels = np.array([[0.1, 0.0, 2.0], [0.2, 0.1, 1.5]], dtype=np.float32)
                    ptemps = np.array([0.9, 0.4], dtype=np.float32)
                    expected_subs[f] = sub
                    cache.put_compact(
                        uid,
                        f,
                        sig,
                        nx,
                        ny,
                        nz,
                        bb,
                        sub,
                        particles=pts,
                        particle_vels=pvels,
                        particle_temps=ptemps,
                        dom_shift=orig,
                        light_info=linfo,
                        write_disk=True,
                    )

                for f, dims, bb, orig, linfo in frames_data:
                    hit = cache.restore_domainless(uid, f, sig, allow_disk=False)
                    self.assertIsNotNone(hit)
                    assert hit is not None
                    r_dims, r_bb, r_sub, r_pts, _r_pvels, _r_ptemps, r_orig, r_light = hit
                    self.assertEqual(r_dims, dims)
                    self.assertEqual(r_bb, bb)
                    self.assertEqual(r_orig, orig)
                    self.assertEqual(r_pts.shape, (2, 3))
                    self.assertAlmostEqual(r_light[3], linfo[3], places=3)
                    self.assertLess(float(np.max(np.abs(r_sub - expected_subs[f]))), 0.02)

                cache._entries.clear()
                cache._bytes = 0
                for f, dims, bb, orig, _linfo in frames_data:
                    hit = cache.restore_domainless(uid, f, sig, allow_disk=True)
                    self.assertIsNotNone(hit)
                    assert hit is not None
                    r_dims, r_bb, r_sub, _r_pts, _r_pvels, _r_ptemps, r_orig, _r_light = hit
                    self.assertEqual(r_dims, dims)
                    self.assertEqual(r_bb, bb)
                    self.assertEqual(r_orig, orig)
                    self.assertLess(float(np.max(np.abs(r_sub - expected_subs[f]))), 0.02)
            finally:
                cache._disk_dir = orig_dir_fn  # type: ignore[method-assign]

    def test_ast_zero_domain_box_ui_or_wireframe_cube(self) -> None:
        forbidden_sockets = {
            "Domain Size",
            "Domain Offset",
            "Adaptive Domain",
            "Show Domain Bounds",
            "Boundary Flags",
            "Resolution",
        }
        required_sockets = {"Voxel Size", "Grid Padding", "Max Grid Extent", "Floor Z"}

        solver_src = (ADDON_DIR / "core" / "solver_node.py").read_text(encoding="utf-8")
        solver_ast = ast.parse(solver_src, filename="core/solver_node.py")
        solver_in: set[str] = set()
        for stmt in solver_ast.body:
            if isinstance(stmt, ast.AnnAssign) and getattr(stmt.target, "id", "") == "_SOLVER_INPUT_SPECS":
                solver_in = {elt.elts[0].value for elt in stmt.value.elts}  # type: ignore[union-attr]
        self.assertTrue(required_sockets.issubset(solver_in), f"Missing domain-less sockets: {required_sockets - solver_in}")
        self.assertFalse(forbidden_sockets & solver_in, f"Forbidden domain-box sockets still present: {forbidden_sockets & solver_in}")

        # Ensure GeometryNodeMeshCube wireframe is completely gone from _ensure_internal_tree
        start = solver_src.index("def _ensure_internal_tree(")
        end = solver_src.index("def _get_engine(", start)
        self.assertNotIn("GeometryNodeMeshCube", solver_src[start:end])

        # Ensure PyroDomainNode module has no domain-box sockets
        mod_src = (ADDON_DIR / "core" / "pyro_modules.py").read_text(encoding="utf-8")
        mod_ast = ast.parse(mod_src, filename="core/pyro_modules.py")
        mod_in: set[str] = set()
        for fn in ast.walk(mod_ast):
            if isinstance(fn, ast.FunctionDef) and fn.name == "_build_specs":
                for st in fn.body:
                    if isinstance(st, ast.Return) and isinstance(st.value, ast.List):
                        for tup in st.value.elts:
                            for spec_elt in tup.elts[2].elts:  # type: ignore[union-attr]
                                mod_in.add(spec_elt.elts[0].value)  # type: ignore[union-attr]
        self.assertTrue(required_sockets.issubset(mod_in))
        self.assertFalse(forbidden_sockets & mod_in)


if __name__ == "__main__":
    unittest.main()
