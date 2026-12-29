"""Unit tests for Inferno silk-ribbon physics, wind force, fluid-advected sparks & velocities."""

from __future__ import annotations

import ctypes
import math
import unittest
from pathlib import Path

_EXT_ROOT = Path(__file__).resolve().parent.parent
_LIB_PATH = _EXT_ROOT / "bin" / "libsmoke_fire_solver.so"


class SolverParams(ctypes.Structure):
    _fields_ = [
        ("dt", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("buoyancy", ctypes.c_float),
        ("smoke_gravity", ctypes.c_float),
        ("vorticity", ctypes.c_float),
        ("turbulence", ctypes.c_float),
        ("fuel_rate", ctypes.c_float),
        ("burn_rate", ctypes.c_float),
        ("flame_temp", ctypes.c_float),
        ("smoke_density", ctypes.c_float),
        ("dissipation", ctypes.c_float),
        ("cooling", ctypes.c_float),
        ("emit_vx", ctypes.c_float),
        ("emit_vy", ctypes.c_float),
        ("emit_vz", ctypes.c_float),
        ("pressure_iters", ctypes.c_int32),
        ("frame_index", ctypes.c_int32),
        ("emit_min", ctypes.c_float * 3),
        ("emit_max", ctypes.c_float * 3),
        ("emit_shape", ctypes.c_int32),
        ("col_min", ctypes.c_float * 3),
        ("col_max", ctypes.c_float * 3),
        ("has_collider", ctypes.c_int32),
        ("col_shape", ctypes.c_int32),
        ("col_vx", ctypes.c_float),
        ("col_vy", ctypes.c_float),
        ("col_vz", ctypes.c_float),
        ("cooling_shrinkage", ctypes.c_float),
        ("wind_vx", ctypes.c_float),
        ("wind_vy", ctypes.c_float),
        ("wind_vz", ctypes.c_float),
        ("wind_noise_scale", ctypes.c_float),
        ("disturbance", ctypes.c_float),
        ("advection_reflection", ctypes.c_float),
        ("shredding", ctypes.c_float),
        ("flame_expansion", ctypes.c_float),
        ("viscosity", ctypes.c_float),
        ("source_frames", ctypes.c_int32),
        ("close_floor", ctypes.c_int32),
        ("has_custom_emitter", ctypes.c_int32),
        ("has_curve_guide", ctypes.c_int32),
        ("curve_flow_speed", ctypes.c_float),
        ("curve_suction", ctypes.c_float),
        ("curve_radius", ctypes.c_float),
        ("curve_swirl", ctypes.c_float),
        ("curve_travel_speed", ctypes.c_float),
        ("emit_along_curve", ctypes.c_int32),
        ("auto_curve_start", ctypes.c_int32),
        ("flame_height", ctypes.c_float),
        ("flame_taper", ctypes.c_float),
        ("flame_spread", ctypes.c_float),
        ("axis_swirl", ctypes.c_float),
        ("flame_curl_detail", ctypes.c_float),
        ("flame_sharpness", ctypes.c_float),
        ("volume_smoothness", ctypes.c_float),
        ("air_drag", ctypes.c_float),
        ("thermal_diffusion", ctypes.c_float),
        ("fire_spread", ctypes.c_float),
        ("ignition_temp", ctypes.c_float),
        ("pulse_interval", ctypes.c_int32),
        ("has_solid_velocity", ctypes.c_int32),
        ("mesh_vel_mult", ctypes.c_float),
        ("advection_mode", ctypes.c_int32),
        ("combustion_mode", ctypes.c_int32),
        ("wavelet_detail", ctypes.c_float),
        ("baroclinic_strength", ctypes.c_float),
        ("oxygen_rate", ctypes.c_float),
        ("boundary_flags", ctypes.c_int32),
        ("sparse_tiles", ctypes.c_int32),
        ("enable_dual_rest", ctypes.c_int32),
        ("upres_factor", ctypes.c_int32),
        ("radiative_heat", ctypes.c_float),
        ("premixed_blue", ctypes.c_float),
        ("puffing_strength", ctypes.c_float),
    ]


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.sf_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.sf_create.restype = ctypes.c_void_p
    lib.sf_destroy.argtypes = [ctypes.c_void_p]
    lib.sf_destroy.restype = None
    lib.sf_reset.argtypes = [ctypes.c_void_p]
    lib.sf_reset.restype = None
    lib.sf_set_solid_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sf_set_solid_mask.restype = None
    lib.sf_set_emitter_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sf_set_emitter_mask.restype = None
    lib.sf_set_solid_velocity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sf_set_solid_velocity.restype = None
    lib.sf_set_burnable_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_float]
    lib.sf_set_burnable_mask.restype = None
    lib.sf_shift_voxels.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.sf_shift_voxels.restype = None
    lib.sf_get_packed_particle_temps.argtypes = [ctypes.c_void_p]
    lib.sf_get_packed_particle_temps.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_flame_light_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.sf_get_flame_light_info.restype = None
    lib.sf_set_curve_guide.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
    ]
    lib.sf_set_curve_guide.restype = None
    lib.sf_get_packed_dft.argtypes = [ctypes.c_void_p]
    lib.sf_get_packed_dft.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(SolverParams), ctypes.POINTER(ctypes.c_int32)]
    lib.sf_step.restype = None
    lib.sf_get_density.argtypes = [ctypes.c_void_p]
    lib.sf_get_density.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_flame.argtypes = [ctypes.c_void_p]
    lib.sf_get_flame.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_temperature.argtypes = [ctypes.c_void_p]
    lib.sf_get_temperature.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_velocity_x.argtypes = [ctypes.c_void_p]
    lib.sf_get_velocity_x.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_velocity_y.argtypes = [ctypes.c_void_p]
    lib.sf_get_velocity_y.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_velocity_z.argtypes = [ctypes.c_void_p]
    lib.sf_get_velocity_z.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_particle_count.argtypes = [ctypes.c_void_p]
    lib.sf_get_particle_count.restype = ctypes.c_int32
    lib.sf_get_packed_particles.argtypes = [ctypes.c_void_p]
    lib.sf_get_packed_particles.restype = ctypes.POINTER(ctypes.c_float)
    lib.sf_get_packed_particle_velocities.argtypes = [ctypes.c_void_p]
    lib.sf_get_packed_particle_velocities.restype = ctypes.POINTER(ctypes.c_float)
    return lib


def _make_base_params(
    nx: int = 24,
    ny: int = 24,
    nz: int = 32,
    cooling_shrinkage: float = 0.0,
    wind_vx: float = 0.0,
    wind_noise_scale: float = 1.0,
) -> SolverParams:
    p = SolverParams()
    p.dt = 1.0 / 30.0
    p.dx = 0.1
    p.buoyancy = 2.6
    p.smoke_gravity = 0.05
    p.vorticity = 4.0
    p.turbulence = 2.2
    p.fuel_rate = 3.2
    p.burn_rate = 1.4
    p.flame_temp = 2800.0
    p.smoke_density = 2.2
    p.dissipation = 0.988
    p.cooling = 0.90
    p.emit_vx = 0.0
    p.emit_vy = 0.0
    p.emit_vz = 1.2
    p.pressure_iters = 2
    p.frame_index = 1
    p.emit_min = (0.38, 0.38, 0.10)
    p.emit_max = (0.62, 0.62, 0.25)
    p.emit_shape = 0
    p.col_min = (0.0, 0.0, 0.0)
    p.col_max = (0.0, 0.0, 0.0)
    p.has_collider = 0
    p.col_shape = 0
    p.col_vx = 0.0
    p.col_vy = 0.0
    p.col_vz = 0.0
    p.cooling_shrinkage = cooling_shrinkage
    p.wind_vx = wind_vx
    p.wind_vy = 0.0
    p.wind_vz = 0.0
    p.wind_noise_scale = wind_noise_scale
    p.disturbance = 0.0
    p.advection_reflection = 0.0
    p.shredding = 0.0
    p.flame_expansion = 0.35
    p.viscosity = 0.0
    p.source_frames = 0
    p.close_floor = 0
    p.has_custom_emitter = 0
    p.has_curve_guide = 0
    p.curve_flow_speed = 0.0
    p.curve_suction = 0.0
    p.curve_radius = 0.42
    p.curve_swirl = 0.0
    p.curve_travel_speed = 0.0
    p.emit_along_curve = 0
    p.auto_curve_start = 0
    p.flame_height = 1.0
    p.flame_taper = 0.0
    p.flame_spread = 0.0
    p.axis_swirl = 0.0
    p.flame_curl_detail = 1.0
    p.flame_sharpness = 1.0
    p.volume_smoothness = 0.35
    p.air_drag = 0.0
    p.thermal_diffusion = 0.0
    p.fire_spread = 0.0
    p.ignition_temp = 580.0
    p.pulse_interval = 0
    p.has_solid_velocity = 0
    p.mesh_vel_mult = 1.0
    p.advection_mode = 1
    p.combustion_mode = 0
    p.wavelet_detail = 0.0
    p.baroclinic_strength = 1.0
    p.oxygen_rate = 1.0
    p.boundary_flags = 0
    p.sparse_tiles = 1
    p.enable_dual_rest = 0
    p.upres_factor = 1
    p.radiative_heat = 0.25
    p.premixed_blue = 0.35
    p.puffing_strength = 0.30
    return p


class TestInfernoPhysics(unittest.TestCase):
    def test_cooling_shrinkage_tightens_outer_halo(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng_off = lib.sf_create(nx, ny, nz)
        eng_on = lib.sf_create(nx, ny, nz)
        try:
            p_off = _make_base_params(cooling_shrinkage=0.0)
            p_on = _make_base_params(cooling_shrinkage=0.80)
            for f in range(1, 18):
                p_off.frame_index = f
                p_on.frame_index = f
                lib.sf_step(eng_off, ctypes.byref(p_off), bbox)
                lib.sf_step(eng_on, ctypes.byref(p_on), bbox)
            f_off_ptr = lib.sf_get_flame(eng_off)
            f_on_ptr = lib.sf_get_flame(eng_on)
            halo_off = sum(1 for i in range(total) if f_off_ptr[i] > 0.05)
            halo_on = sum(1 for i in range(total) if f_on_ptr[i] > 0.05)
            self.assertGreater(halo_off, 10)
            self.assertGreater(halo_on, 0)
            self.assertLess(halo_on, halo_off)
        finally:
            lib.sf_destroy(eng_off)
            lib.sf_destroy(eng_on)

    def test_wind_force_advects_smoke_and_velocity(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng_calm = lib.sf_create(nx, ny, nz)
        eng_wind = lib.sf_create(nx, ny, nz)
        try:
            p_calm = _make_base_params(wind_vx=0.0, wind_noise_scale=1.2)
            p_wind = _make_base_params(wind_vx=3.0, wind_noise_scale=1.6)
            for f in range(1, 20):
                p_calm.frame_index = f
                p_wind.frame_index = f
                lib.sf_step(eng_calm, ctypes.byref(p_calm), bbox)
                lib.sf_step(eng_wind, ctypes.byref(p_wind), bbox)

            dc = lib.sf_get_density(eng_calm)
            dw = lib.sf_get_density(eng_wind)
            stride = ny * nz
            sum_c = 0.0
            wx_c = 0.0
            sum_w = 0.0
            wx_w = 0.0
            for idx in range(total):
                ix = idx // stride
                vc = dc[idx]
                vw = dw[idx]
                sum_c += vc
                wx_c += ix * vc
                sum_w += vw
                wx_w += ix * vw
            cx_calm = wx_c / max(1e-5, sum_c)
            cx_wind = wx_w / max(1e-5, sum_w)
            self.assertGreater(cx_wind, cx_calm + 0.8)

            vx_ptr = lib.sf_get_velocity_x(eng_wind)
            vy_ptr = lib.sf_get_velocity_y(eng_wind)
            vz_ptr = lib.sf_get_velocity_z(eng_wind)
            self.assertGreater(sum(vx_ptr[i] for i in range(total)) / total, 0.1)
            self.assertTrue(all(math.isfinite(vy_ptr[i]) and math.isfinite(vz_ptr[i]) for i in range(0, total, 32)))
        finally:
            lib.sf_destroy(eng_calm)
            lib.sf_destroy(eng_wind)

    def test_fluid_advected_particles_spawn_and_stay_bounded(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            p = _make_base_params(cooling_shrinkage=0.5, wind_vx=1.2, wind_noise_scale=1.35)
            for f in range(1, 24):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            cnt = int(lib.sf_get_particle_count(eng))
            self.assertGreater(cnt, 5)
            pts_ptr = lib.sf_get_packed_particles(eng)
            pvel_ptr = lib.sf_get_packed_particle_velocities(eng)
            speed_sum = 0.0
            for k in range(cnt * 3):
                val = float(pts_ptr[k])
                v_val = float(pvel_ptr[k])
                self.assertTrue(math.isfinite(val))
                self.assertTrue(math.isfinite(v_val))
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)
                speed_sum += abs(v_val)
            self.assertGreater(speed_sum / max(1, cnt), 0.1)
        finally:
            lib.sf_destroy(eng)

    def test_big_fire_disturbance_and_patchy_ground_blaze(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            p = _make_base_params(cooling_shrinkage=0.55, wind_vx=1.1, wind_noise_scale=2.2)
            p.emit_shape = 3
            p.disturbance = 5.8
            p.emit_min = (0.15, 0.15, 0.04)
            p.emit_max = (0.85, 0.85, 0.25)
            for f in range(1, 20):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            fl = lib.sf_get_flame(eng)
            dn = lib.sf_get_density(eng)
            self.assertGreater(sum(1 for i in range(total) if fl[i] > 0.2), 20)
            self.assertGreater(sum(1 for i in range(total) if dn[i] > 0.1), 50)
            self.assertGreater(int(lib.sf_get_particle_count(eng)), 3)
        finally:
            lib.sf_destroy(eng)

    def test_houdini_pyro_shredding_and_advection_reflection(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            p = _make_base_params(cooling_shrinkage=0.45)
            p.shredding = 2.4
            p.advection_reflection = 0.92
            p.viscosity = 0.05
            p.disturbance = 3.5
            for f in range(1, 22):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            den = lib.sf_get_density(eng)
            flm = lib.sf_get_flame(eng)
            vz = lib.sf_get_velocity_z(eng)
            self.assertTrue(all(math.isfinite(den[i]) and math.isfinite(flm[i]) and math.isfinite(vz[i]) for i in range(total)))
            self.assertGreater(max(flm[i] for i in range(total)), 0.25)
            self.assertGreater(max(vz[i] for i in range(total)), 1.0)
        finally:
            lib.sf_destroy(eng)

    def test_implosion_negative_divergence_and_close_floor_shockwave(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 24
        bbox = (ctypes.c_int32 * 6)()
        eng_imp = lib.sf_create(nx, ny, nz)
        eng_sw = lib.sf_create(nx, ny, nz)
        try:
            p_imp = _make_base_params(24, 24, 24, cooling_shrinkage=0.2)
            p_imp.buoyancy = 0.0
            p_imp.emit_vz = 0.0
            p_imp.flame_expansion = -2.8
            p_imp.emit_min = (0.30, 0.30, 0.30)
            p_imp.emit_max = (0.70, 0.70, 0.70)
            for f in range(1, 14):
                p_imp.frame_index = f
                lib.sf_step(eng_imp, ctypes.byref(p_imp), bbox)
            vx = lib.sf_get_velocity_x(eng_imp)
            left_vx = [vx[(x * ny + y) * nz + z] for x in range(5, 9) for y in range(11, 13) for z in range(11, 13)]
            right_vx = [vx[(x * ny + y) * nz + z] for x in range(15, 19) for y in range(11, 13) for z in range(11, 13)]
            self.assertGreater(sum(left_vx) / len(left_vx), 0.05)
            self.assertLess(sum(right_vx) / len(right_vx), -0.05)

            p_sw = _make_base_params(24, 24, 24)
            p_sw.emit_shape = 4
            p_sw.close_floor = 1
            p_sw.source_frames = 4
            p_sw.flame_expansion = 3.5
            p_sw.emit_min = (0.20, 0.20, 0.04)
            p_sw.emit_max = (0.80, 0.80, 0.25)
            for f in range(1, 12):
                p_sw.frame_index = f
                lib.sf_step(eng_sw, ctypes.byref(p_sw), bbox)
            den_sw = lib.sf_get_density(eng_sw)
            self.assertEqual(max(den_sw[(x * ny + y) * nz] for x in range(nx) for y in range(ny)), 0.0)
            self.assertGreater(sum(1 for i in range(nx * ny * nz) if den_sw[i] > 0.05), 30)
        finally:
            lib.sf_destroy(eng_imp)
            lib.sf_destroy(eng_sw)

    def test_custom_emitter_and_solid_mask(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 24
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            emit_m = (ctypes.c_uint8 * total)()
            solid_m = (ctypes.c_uint8 * total)()
            for x in range(9, 15):
                for y in range(9, 15):
                    for z in range(2, 6):
                        emit_m[(x * ny + y) * nz + z] = 255
            for x in range(10, 14):
                for y in range(10, 14):
                    for z in range(10, 14):
                        solid_m[(x * ny + y) * nz + z] = 1
            lib.sf_set_emitter_mask(eng, emit_m)
            lib.sf_set_solid_mask(eng, solid_m)

            p = _make_base_params(24, 24, 24)
            p.has_custom_emitter = 1
            p.has_collider = 2
            p.emit_min = (0.35, 0.35, 0.05)
            p.emit_max = (0.65, 0.65, 0.28)
            for f in range(1, 18):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            den = lib.sf_get_density(eng)
            flm = lib.sf_get_flame(eng)
            solid_core = [den[(x * ny + y) * nz + z] for x in range(11, 13) for y in range(11, 13) for z in range(11, 13)]
            self.assertEqual(max(solid_core), 0.0)
            self.assertGreater(max(flm[i] for i in range(total)), 0.2)
            risen = [den[(x * ny + y) * nz + z] for x in range(nx) for y in range(ny) for z in range(7, 10)]
            self.assertGreater(max(risen), 0.05)
        finally:
            lib.sf_destroy(eng)

    def test_curve_guide_propels_and_steers_flame(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 28
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            # Diagonal-to-bend curve from (0.6, 1.2, 0.5) toward (1.8, 1.7, 2.2) inside [0, 2.4]^2 x [0, 2.8]
            n_pts = 32
            pts = (ctypes.c_float * (n_pts * 6))()
            for i in range(n_pts):
                t = i / (n_pts - 1)
                px = 0.6 + 1.2 * t
                py = 1.2 + 0.5 * math.sin(math.pi * t)
                pz = 0.5 + 1.7 * t
                tx = 1.2
                ty = 0.5 * math.pi * math.cos(math.pi * t)
                tz = 1.7
                ln = math.sqrt(tx * tx + ty * ty + tz * tz)
                base = i * 6
                pts[base + 0] = px
                pts[base + 1] = py
                pts[base + 2] = pz
                pts[base + 3] = tx / ln
                pts[base + 4] = ty / ln
                pts[base + 5] = tz / ln
            lib.sf_set_curve_guide(eng, n_pts, pts, 0.0, 0.0, 0.0, 0.1, 0.36, 0)

            p = _make_base_params(nx, ny, nz, cooling_shrinkage=0.25)
            p.buoyancy = 0.6
            p.emit_vz = 0.3
            p.has_curve_guide = 1
            p.curve_flow_speed = 5.5
            p.curve_suction = 6.0
            p.curve_radius = 0.36
            p.curve_swirl = 1.6
            p.emit_along_curve = 1
            p.flame_height = 1.35
            for f in range(1, 18):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)

            den = lib.sf_get_density(eng)
            flm = lib.sf_get_flame(eng)
            self.assertTrue(all(math.isfinite(den[i]) and math.isfinite(flm[i]) for i in range(total)))
            upper_end_flame = [
                flm[(x * ny + y) * nz + z]
                for x in range(14, 21)
                for y in range(11, 16)
                for z in range(16, 24)
            ]
            self.assertGreater(max(upper_end_flame), 0.12)
        finally:
            lib.sf_destroy(eng)

    def test_shape_controls_taper_swirl_height_and_smoothness(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 32
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng_lo = lib.sf_create(nx, ny, nz)
        eng_hi = lib.sf_create(nx, ny, nz)
        try:
            p_lo = _make_base_params(nx, ny, nz, cooling_shrinkage=0.35)
            p_lo.flame_height = 0.45
            p_lo.flame_taper = 0.85
            p_lo.axis_swirl = 0.0
            p_lo.volume_smoothness = 0.0

            p_hi = _make_base_params(nx, ny, nz, cooling_shrinkage=0.35)
            p_hi.flame_height = 2.10
            p_hi.flame_taper = -0.35
            p_hi.axis_swirl = 6.5
            p_hi.flame_curl_detail = 1.6
            p_hi.flame_sharpness = 1.25
            p_hi.volume_smoothness = 0.75

            for f in range(1, 20):
                p_lo.frame_index = f
                p_hi.frame_index = f
                lib.sf_step(eng_lo, ctypes.byref(p_lo), bbox)
                lib.sf_step(eng_hi, ctypes.byref(p_hi), bbox)

            f_lo = lib.sf_get_flame(eng_lo)
            f_hi = lib.sf_get_flame(eng_hi)
            # Taller flame_height pushes flame centroid & active voxel count higher
            wz_lo = sum((i % nz) * f_lo[i] for i in range(total)) / max(1e-5, sum(f_lo[i] for i in range(total)))
            wz_hi = sum((i % nz) * f_hi[i] for i in range(total)) / max(1e-5, sum(f_hi[i] for i in range(total)))
            self.assertGreater(wz_hi, wz_lo + 1.0)

            # Axis swirl creates strong azimuthal vx circulation in active plume voxels
            vx_lo = lib.sf_get_velocity_x(eng_lo)
            vx_hi = lib.sf_get_velocity_x(eng_hi)
            vy_hi = lib.sf_get_velocity_y(eng_hi)
            d_lo = lib.sf_get_density(eng_lo)
            d_hi = lib.sf_get_density(eng_hi)
            act_lo = [abs(vx_lo[i]) for i in range(total) if d_lo[i] > 0.05]
            act_hi = [abs(vx_hi[i]) for i in range(total) if d_hi[i] > 0.05]
            self.assertGreater(len(act_hi), 20)
            self.assertGreater(sum(act_hi) / len(act_hi), (sum(act_lo) / max(1, len(act_lo))) + 0.12)
            # Net angular tangential torque around plume center
            cy_mid = (ny - 1) * 0.5
            cx_mid = (nx - 1) * 0.5
            ang_hi = 0.0
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        i = (x * ny + y) * nz + z
                        if d_hi[i] > 0.05:
                            ang_hi += (x - cx_mid) * vy_hi[i] - (y - cy_mid) * vx_hi[i]
            self.assertGreater(abs(ang_hi), 10.0)

            # Volume smoothness polishes packed_dft while preserving high-energy plume and finite output
            pk_hi = lib.sf_get_packed_dft(eng_hi)
            self.assertTrue(all(math.isfinite(pk_hi[k]) for k in range(total * 3)))
            self.assertGreater(max(pk_hi[3 * i + 1] for i in range(total)), 0.15)
        finally:
            lib.sf_destroy(eng_lo)
            lib.sf_destroy(eng_hi)

    def test_surface_fire_spread_ignites_adjacent_cold_fuel(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 24
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            burn = (ctypes.c_uint8 * total)()
            for x in range(4, 19):
                for y in range(10, 14):
                    for z in range(5, 8):
                        burn[(x * ny + y) * nz + z] = 255
            lib.sf_set_burnable_mask(eng, burn, ctypes.c_float(5.5))

            p = _make_base_params(nx, ny, nz, cooling_shrinkage=0.2)
            p.emit_min = (0.14, 0.42, 0.18)
            p.emit_max = (0.28, 0.58, 0.34)
            p.wind_vx = 1.6
            p.fire_spread = 4.2
            p.ignition_temp = 500.0
            p.thermal_diffusion = 0.45
            p.buoyancy = 1.4
            for f in range(1, 32):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)

            flm = lib.sf_get_flame(eng)
            far_flames = [
                flm[(x * ny + y) * nz + z]
                for x in range(12, 18)
                for y in range(9, 15)
                for z in range(5, 11)
            ]
            self.assertGreater(max(far_flames), 0.12)
        finally:
            lib.sf_destroy(eng)

    def test_adaptive_shift_solid_velocity_pulse_and_light(self) -> None:
        lib = _load_lib()
        nx, ny, nz = 24, 24, 24
        total = nx * ny * nz
        bbox = (ctypes.c_int32 * 6)()
        eng = lib.sf_create(nx, ny, nz)
        try:
            p = _make_base_params(nx, ny, nz)
            p.source_frames = 3
            p.pulse_interval = 8
            p.thermal_diffusion = 0.25
            p.air_drag = 0.6
            for f in range(1, 7):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            fl = lib.sf_get_flame(eng)
            cx_before = sum((i // (ny * nz)) * fl[i] for i in range(total)) / max(1e-5, sum(fl[i] for i in range(total)))
            lib.sf_shift_voxels(eng, 4, 0, 0)
            cx_after = sum((i // (ny * nz)) * fl[i] for i in range(total)) / max(1e-5, sum(fl[i] for i in range(total)))
            self.assertLess(cx_after, cx_before - 2.5)

            # Frame 9 & 10 trigger the second periodic pulse
            for f in range(7, 12):
                p.frame_index = f
                lib.sf_step(eng, ctypes.byref(p), bbox)
            self.assertGreater(max(fl[i] for i in range(total)), 0.20)

            light = (ctypes.c_float * 4)()
            lib.sf_get_flame_light_info(eng, light)
            self.assertGreater(light[3], 0.05)
            self.assertTrue(0.0 <= light[0] <= 1.0 and 0.0 <= light[1] <= 1.0 and 0.0 <= light[2] <= 1.0)

            cnt = int(lib.sf_get_particle_count(eng))
            self.assertGreater(cnt, 3)
            ptemps = lib.sf_get_packed_particle_temps(eng)
            self.assertTrue(all(0.0 <= ptemps[k] <= 1.0 for k in range(cnt)))
            self.assertGreater(max(ptemps[k] for k in range(cnt)), 0.1)

            # Per-voxel solid velocity injection
            solid = (ctypes.c_uint8 * total)()
            svx = (ctypes.c_float * total)()
            svy = (ctypes.c_float * total)()
            svz = (ctypes.c_float * total)()
            for x in range(10, 14):
                for y in range(10, 14):
                    for z in range(10, 14):
                        si = (x * ny + y) * nz + z
                        solid[si] = 1
                        svx[si] = 4.5
            lib.sf_set_solid_mask(eng, solid)
            lib.sf_set_solid_velocity(eng, svx, svy, svz)
            p.has_collider = 2
            p.has_solid_velocity = 1
            p.mesh_vel_mult = 1.5
            for sf in range(12, 16):
                p.frame_index = sf
                lib.sf_step(eng, ctypes.byref(p), bbox)
            vx = lib.sf_get_velocity_x(eng)
            adj = [vx[(x * ny + 12) * nz + 12] for x in range(14, 17)]
            self.assertGreater(max(adj), 0.35)
        finally:
            lib.sf_destroy(eng)


if __name__ == "__main__":
    unittest.main()
