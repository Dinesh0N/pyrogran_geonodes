"""Compliance, AST hygiene, and native C++ physics verification for Smoke & Fire Solver."""

from __future__ import annotations

import ast
import ctypes
import sys
import tomllib
import unittest
from pathlib import Path

ADDON_DIR = Path(__file__).resolve().parent.parent
if str(ADDON_DIR.parent) not in sys.path:
    sys.path.insert(0, str(ADDON_DIR.parent))


class TestSmokeFireSolver(unittest.TestCase):
    def test_manifest_valid_for_blender_53(self) -> None:
        manifest = ADDON_DIR / "blender_manifest.toml"
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(data["type"], "add-on")
        self.assertEqual(data["blender_version_min"], "5.3.0")
        self.assertNotIn("blender_version_max", data)
        self.assertIn("SPDX:GPL-3.0-or-later", data["license"])

    def test_clean_addon_no_panels_no_granular_no_bgl(self) -> None:
        py_files = [p for p in ADDON_DIR.rglob("*.py") if "tests" not in p.parts]
        self.assertGreaterEqual(len(py_files), 7)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "bgl", f"Removed bgl imported in {path}")
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "bgl", f"Removed bgl imported in {path}")
                if isinstance(node, ast.ClassDef):
                    bases = [ast.unparse(b) for b in node.bases]
                    if any("Panel" in b for b in bases):
                        # Only Node Editor sidebar panels matching Blender's design system are permitted (never VIEW_3D panels)
                        has_node_editor = any(
                            isinstance(st, ast.Assign)
                            and any(getattr(t, "id", "") == "bl_space_type" for t in st.targets)
                            and isinstance(st.value, ast.Constant)
                            and st.value.value == "NODE_EDITOR"
                            for st in node.body
                        )
                        self.assertTrue(has_node_editor, f"Non-Node-Editor Side Panel found in {path}: {node.name}")
            lower = src.lower()
            self.assertNotIn("granular", lower, f"Stale granular reference left in {path}")
            self.assertNotIn("cloth", lower, f"Stale cloth reference left in {path}")

    def test_native_cpp_solver_physics_and_plume_rise(self) -> None:
        import ast
        import math

        lib_path = ADDON_DIR / "bin" / "libsmoke_fire_solver.so"
        self.assertTrue(lib_path.exists(), f"Expected compiled shared library at {lib_path}")

        class _SolverParams(ctypes.Structure):
            _fields_ = [
                ("dt", ctypes.c_float), ("dx", ctypes.c_float),
                ("buoyancy", ctypes.c_float), ("smoke_gravity", ctypes.c_float),
                ("vorticity", ctypes.c_float), ("turbulence", ctypes.c_float),
                ("fuel_rate", ctypes.c_float), ("burn_rate", ctypes.c_float),
                ("flame_temp", ctypes.c_float), ("smoke_density", ctypes.c_float),
                ("dissipation", ctypes.c_float), ("cooling", ctypes.c_float),
                ("emit_vx", ctypes.c_float), ("emit_vy", ctypes.c_float), ("emit_vz", ctypes.c_float),
                ("pressure_iters", ctypes.c_int32), ("frame_index", ctypes.c_int32),
                ("emit_min", ctypes.c_float * 3), ("emit_max", ctypes.c_float * 3), ("emit_shape", ctypes.c_int32),
                ("col_min", ctypes.c_float * 3), ("col_max", ctypes.c_float * 3),
                ("has_collider", ctypes.c_int32), ("col_shape", ctypes.c_int32),
                ("col_vx", ctypes.c_float), ("col_vy", ctypes.c_float), ("col_vz", ctypes.c_float),
                ("cooling_shrinkage", ctypes.c_float),
                ("wind_vx", ctypes.c_float), ("wind_vy", ctypes.c_float), ("wind_vz", ctypes.c_float),
                ("wind_noise_scale", ctypes.c_float), ("disturbance", ctypes.c_float),
                ("advection_reflection", ctypes.c_float), ("shredding", ctypes.c_float),
                ("flame_expansion", ctypes.c_float), ("viscosity", ctypes.c_float),
                ("source_frames", ctypes.c_int32), ("close_floor", ctypes.c_int32),
                ("has_custom_emitter", ctypes.c_int32),
                ("has_curve_guide", ctypes.c_int32),
                ("curve_flow_speed", ctypes.c_float), ("curve_suction", ctypes.c_float),
                ("curve_radius", ctypes.c_float), ("curve_swirl", ctypes.c_float),
                ("curve_travel_speed", ctypes.c_float),
                ("emit_along_curve", ctypes.c_int32), ("auto_curve_start", ctypes.c_int32),
                ("flame_height", ctypes.c_float), ("flame_taper", ctypes.c_float),
                ("flame_spread", ctypes.c_float), ("axis_swirl", ctypes.c_float),
                ("flame_curl_detail", ctypes.c_float), ("flame_sharpness", ctypes.c_float),
                ("volume_smoothness", ctypes.c_float),
                ("air_drag", ctypes.c_float), ("thermal_diffusion", ctypes.c_float),
                ("fire_spread", ctypes.c_float), ("ignition_temp", ctypes.c_float),
                ("pulse_interval", ctypes.c_int32), ("has_solid_velocity", ctypes.c_int32),
                ("mesh_vel_mult", ctypes.c_float),
                ("advection_mode", ctypes.c_int32), ("combustion_mode", ctypes.c_int32),
                ("wavelet_detail", ctypes.c_float), ("baroclinic_strength", ctypes.c_float),
                ("oxygen_rate", ctypes.c_float), ("boundary_flags", ctypes.c_int32),
                ("sparse_tiles", ctypes.c_int32), ("enable_dual_rest", ctypes.c_int32),
                ("upres_factor", ctypes.c_int32), ("radiative_heat", ctypes.c_float),
                ("premixed_blue", ctypes.c_float), ("puffing_strength", ctypes.c_float),
            ]

        # Verify ABI field names match core/native_solver.py SolverParams 1:1
        ns_ast = ast.parse((ADDON_DIR / "core" / "native_solver.py").read_text(encoding="utf-8"))
        ns_fields = None
        for node in ast.walk(ns_ast):
            if isinstance(node, ast.ClassDef) and node.name == "SolverParams":
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign) and any(getattr(t, "id", "") == "_fields_" for t in stmt.targets):
                        ns_fields = [elt.elts[0].value for elt in stmt.value.elts]
        self.assertEqual([f[0] for f in _SolverParams._fields_], ns_fields)

        lib = ctypes.CDLL(str(lib_path))
        lib.sf_backend_info.restype = ctypes.c_char_p
        lib.sf_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sf_create.restype = ctypes.c_void_p
        lib.sf_destroy.argtypes = [ctypes.c_void_p]
        lib.sf_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SolverParams), ctypes.POINTER(ctypes.c_int)]
        lib.sf_get_density.argtypes = [ctypes.c_void_p]
        lib.sf_get_density.restype = ctypes.POINTER(ctypes.c_float)
        lib.sf_get_temperature.argtypes = [ctypes.c_void_p]
        lib.sf_get_temperature.restype = ctypes.POINTER(ctypes.c_float)
        lib.sf_get_flame.argtypes = [ctypes.c_void_p]
        lib.sf_get_flame.restype = ctypes.POINTER(ctypes.c_float)
        lib.sf_get_packed_dft.argtypes = [ctypes.c_void_p]
        lib.sf_get_packed_dft.restype = ctypes.POINTER(ctypes.c_float)
        lib.sf_get_velocity_x.argtypes = [ctypes.c_void_p]
        lib.sf_get_velocity_x.restype = ctypes.POINTER(ctypes.c_float)

        backend = lib.sf_backend_info().decode("utf-8")
        self.assertIn("Multigrid", backend)

        nx, ny, nz = 32, 32, 48
        dx = 2.4 / nx
        handle = lib.sf_create(nx, ny, nz)
        self.assertTrue(handle)
        try:
            params = _SolverParams(
                dt=1.0 / 24.0, dx=dx, buoyancy=2.8, smoke_gravity=0.12,
                vorticity=3.2, turbulence=1.6, fuel_rate=1.5, burn_rate=1.8,
                flame_temp=2200.0, smoke_density=1.3, dissipation=0.975, cooling=0.90,
                emit_vx=0.0, emit_vy=0.0, emit_vz=2.2, pressure_iters=2, frame_index=1,
                emit_min=(0.38, 0.38, 0.06), emit_max=(0.62, 0.62, 0.18), emit_shape=0,
                col_min=(0.40, 0.40, 0.50), col_max=(0.60, 0.60, 0.70),
                has_collider=1, col_shape=0, flame_expansion=0.35,
                flame_height=1.0, flame_curl_detail=1.0, flame_sharpness=1.0, volume_smoothness=0.0,
                air_drag=0.0, thermal_diffusion=0.0, fire_spread=0.0, ignition_temp=580.0,
                pulse_interval=0, has_solid_velocity=0, mesh_vel_mult=1.0,
            )
            bbox = (ctypes.c_int * 6)()
            lib.sf_step(handle, ctypes.byref(params), bbox)
            z1_max = int(bbox[5])

            for f in range(2, 31):
                params.frame_index = f
                lib.sf_step(handle, ctypes.byref(params), bbox)
            z30_max = int(bbox[5])

            total = nx * ny * nz
            den = (ctypes.c_float * total).from_address(ctypes.addressof(lib.sf_get_density(handle).contents))
            flm = (ctypes.c_float * total).from_address(ctypes.addressof(lib.sf_get_flame(handle).contents))
            tmp = (ctypes.c_float * total).from_address(ctypes.addressof(lib.sf_get_temperature(handle).contents))
            pk = (ctypes.c_float * (total * 3)).from_address(
                ctypes.addressof(lib.sf_get_packed_dft(handle).contents)
            )

            max_d = max(den)
            max_f = max(flm)
            max_t = max(tmp)
            self.assertFalse(any(math.isnan(x) or math.isinf(x) for x in den))
            self.assertFalse(any(math.isnan(x) or math.isinf(x) for x in flm))
            self.assertFalse(any(math.isnan(x) or math.isinf(x) for x in pk))
            self.assertGreater(max_d, 0.1)
            self.assertGreater(max_f, 0.1)
            self.assertGreater(max_t, 800.0)
            self.assertGreater(z30_max, z1_max + 8)

            # Verify zero-copy packed [density, flame, temperature] buffer matches SoA buffers
            cx, cy = nx // 2, ny // 2
            for z_probe in (4, 8, 12, 20):
                pidx = (cx * ny + cy) * nz + z_probe
                self.assertAlmostEqual(pk[3 * pidx + 0], den[pidx], places=5)
                self.assertAlmostEqual(pk[3 * pidx + 1], flm[pidx], places=5)
                expected_t = tmp[pidx] if tmp[pidx] > 330.0 else 0.0
                self.assertAlmostEqual(pk[3 * pidx + 2], expected_t, places=4)

            # Solid obstacle center must contain zero smoke density and zero packed density
            cz = int(0.60 * nz)
            center_idx = (cx * ny + cy) * nz + cz
            self.assertEqual(den[center_idx], 0.0)
            self.assertEqual(pk[3 * center_idx + 0], 0.0)

            # Moving collider velocity (col_vx = 5.0) must couple +X velocity into adjacent fluid
            params.col_vx = 5.0
            for sf in (31, 32):
                params.frame_index = sf
                lib.sf_step(handle, ctypes.byref(params), bbox)
            vel_u = (ctypes.c_float * total).from_address(ctypes.addressof(lib.sf_get_velocity_x(handle).contents))
            self.assertFalse(any(math.isnan(x) or math.isinf(x) for x in vel_u))
            adj_u = [vel_u[(x * ny + cy) * nz + cz] for x in range(cx, min(nx - 1, cx + 6))]
            self.assertGreater(max(adj_u), 0.1)
        finally:
            lib.sf_destroy(handle)


if __name__ == "__main__":
    unittest.main()
