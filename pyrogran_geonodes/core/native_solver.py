"""Native C++26 runtime-dispatched AVX-512/AVX2+FMA+OpenMP Voxel Smoke & Fire solver bridge."""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_EXT_ROOT = Path(__file__).resolve().parent.parent
_CPP_SRC = _EXT_ROOT / "cpp" / "smoke_fire_solver.cpp"
_LIB_PATH = _EXT_ROOT / "bin" / "libsmoke_fire_solver.so"

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


class SolverParams(ctypes.Structure):
    """Exact ABI mirror of C++ SolverParams in cpp/smoke_fire_solver.cpp."""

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


def _ensure_compiled_library() -> Path:
    """Compile bin/libsmoke_fire_solver.so if missing or older than cpp/smoke_fire_solver.cpp."""
    lib_exists = _LIB_PATH.exists()
    needs_build = not lib_exists
    if not needs_build and _CPP_SRC.exists():
        needs_build = _CPP_SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime
    if needs_build and _CPP_SRC.exists():
        # Skip auto-rebuild when installed into a read-only extension dir and a binary already exists
        if lib_exists and not os.access(_LIB_PATH.parent, os.W_OK):
            return _LIB_PATH
        compilers = [c for c in (shutil.which("g++-14"), shutil.which("g++"), shutil.which("clang++")) if c]
        if compilers:
            _LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
            is_x86_64 = platform.machine().lower() in ("x86_64", "amd64")
            candidates = []
            for cc in compilers:
                for std_flag in ("-std=c++26", "-std=c++20"):
                    base_flags = [cc, "-O3", std_flag, "-fopenmp", "-shared", "-fPIC"]
                    if is_x86_64:
                        candidates.append(base_flags + ["-march=x86-64-v3"])
                    candidates.append(base_flags)
            fd, tmp_name = tempfile.mkstemp(dir=str(_LIB_PATH.parent), suffix=".so.tmp")
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                last_err = ""
                built = False
                for flags in candidates:
                    cmd = flags + [str(_CPP_SRC), "-o", str(tmp_path)]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if res.returncode == 0:
                        built = True
                        break
                    last_err = (res.stderr or res.stdout or "").strip()
                if not built:
                    if lib_exists:
                        return _LIB_PATH
                    raise RuntimeError(f"Failed to compile native solver library: {last_err}")
                os.replace(str(tmp_path), str(_LIB_PATH))
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
    return _LIB_PATH


def get_native_library() -> ctypes.CDLL:
    """Load and configure ctypes signatures for libsmoke_fire_solver.so."""
    global _LIB
    if _LIB is not None:
        return _LIB

    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB

        lib_path = _ensure_compiled_library()
        if not lib_path.exists():
            raise RuntimeError(f"Missing native solver binary: {lib_path}")

        # Prevent GCC OpenMP busy-wait spinning from contending with Blender's TBB thread pool
        os.environ.setdefault("GOMP_SPINCOUNT", "0")
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

        lib = ctypes.CDLL(str(lib_path))
        if hasattr(lib, "sf_params_size"):
            lib.sf_params_size.argtypes = []
            lib.sf_params_size.restype = ctypes.c_int32
            cpp_sz = int(lib.sf_params_size())
            py_sz = ctypes.sizeof(SolverParams)
            if cpp_sz != py_sz:
                raise RuntimeError(
                    f"SolverParams ABI mismatch: C++ sizeof={cpp_sz} != Python ctypes sizeof={py_sz}"
                )
        if hasattr(lib, "sf_get_max_particles"):
            lib.sf_get_max_particles.argtypes = []
            lib.sf_get_max_particles.restype = ctypes.c_int32

        lib.sf_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sf_create.restype = ctypes.c_void_p
        lib.sf_destroy.argtypes = [ctypes.c_void_p]
        lib.sf_destroy.restype = None
        lib.sf_reset.argtypes = [ctypes.c_void_p]
        lib.sf_reset.restype = None
        lib.sf_get_dims.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.sf_get_dims.restype = None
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
        lib.sf_shift_voxels.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sf_shift_voxels.restype = None
        lib.sf_reframe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.sf_reframe.restype = None
        lib.sf_set_origin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sf_set_origin.restype = None
        lib.sf_get_origin.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.sf_get_origin.restype = None
        lib.sf_set_world_floor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.sf_set_world_floor.restype = None
        lib.sf_get_flame_light_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.sf_get_flame_light_info.restype = None
        lib.sf_set_curve_guide.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.sf_set_curve_guide.restype = None
        lib.sf_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(SolverParams), ctypes.POINTER(ctypes.c_int)]
        lib.sf_step.restype = None
        lib.sf_pack_active_bbox.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.sf_pack_active_bbox.restype = None
        lib.sf_pack_active_bbox_upres2x.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_float,
        ]
        lib.sf_pack_active_bbox_upres2x.restype = None
        lib.sf_pack_active_bbox_rgba.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_float,
        ]
        lib.sf_pack_active_bbox_rgba.restype = None

        if hasattr(lib, "sf_pack_active_bbox_checked"):
            lib.sf_pack_active_bbox_checked.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.sf_pack_active_bbox_checked.restype = ctypes.c_int32
        if hasattr(lib, "sf_pack_active_bbox_upres2x_checked"):
            lib.sf_pack_active_bbox_upres2x_checked.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_float,
            ]
            lib.sf_pack_active_bbox_upres2x_checked.restype = ctypes.c_int32
        if hasattr(lib, "sf_pack_active_bbox_rgba_checked"):
            lib.sf_pack_active_bbox_rgba_checked.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_float,
            ]
            lib.sf_pack_active_bbox_rgba_checked.restype = ctypes.c_int32

        for getter in (
            "sf_get_density",
            "sf_get_temperature",
            "sf_get_flame",
            "sf_get_fuel",
            "sf_get_packed_dft",
            "sf_get_velocity_x",
            "sf_get_velocity_y",
            "sf_get_velocity_z",
            "sf_get_packed_particles",
            "sf_get_packed_particle_velocities",
            "sf_get_packed_particle_temps",
            "sf_get_packed_rest",
            "sf_get_divergence",
        ):
            fn = getattr(lib, getter)
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.POINTER(ctypes.c_float)

        for int_getter in (
            "sf_get_particle_count",
            "sf_get_active_tile_count",
            "sf_get_total_tile_count",
        ):
            fn_i = getattr(lib, int_getter)
            fn_i.argtypes = [ctypes.c_void_p]
            fn_i.restype = ctypes.c_int32

        lib.sf_backend_info.argtypes = []
        lib.sf_backend_info.restype = ctypes.c_char_p
        if hasattr(lib, "sf_simd_tier"):
            lib.sf_simd_tier.argtypes = []
            lib.sf_simd_tier.restype = ctypes.c_int32
        if hasattr(lib, "sf_active_simd_name"):
            lib.sf_active_simd_name.argtypes = []
            lib.sf_active_simd_name.restype = ctypes.c_char_p

        _LIB = lib
        return lib


def get_simd_tier() -> int:
    """Return active runtime SIMD tier: 0=Scalar, 1=AVX2+FMA, 2=AVX-512+FMA."""
    try:
        lib = get_native_library()
        if hasattr(lib, "sf_simd_tier"):
            return int(lib.sf_simd_tier())
        return 0
    except Exception:
        return 0


def get_active_simd_name() -> str:
    """Return active runtime-dispatched SIMD instruction set label."""
    try:
        lib = get_native_library()
        if hasattr(lib, "sf_active_simd_name"):
            raw = lib.sf_active_simd_name()
            return raw.decode("utf-8") if raw else "Scalar"
        return "Scalar"
    except Exception:
        return "Scalar"


def get_backend_info() -> str:
    """Return compiled native backend SIMD/OpenMP description."""
    try:
        raw = get_native_library().sf_backend_info()
        return raw.decode("utf-8") if raw else "C++26 Native"
    except Exception as exc:
        return f"Unavailable ({exc})"


def snap8(value: float, low: int = 16, high: int = 256) -> int:
    """Snap voxel axis count nearest to a multiple of 8 within [low, high]."""
    if not math.isfinite(float(value)):
        return low
    rounded = int((round(float(value)) + 4) // 8) * 8
    return max(low, min(high, rounded))


def compute_cubic_dims(resolution: int, domain_size: Tuple[float, float, float]) -> Tuple[int, int, int, float]:
    """Compute cubic-voxel (nx, ny, nz, dx) dimensions from base X resolution & domain size."""
    sx = max(0.25, float(domain_size[0]))
    sy = max(0.25, float(domain_size[1]))
    sz = max(0.25, float(domain_size[2]))
    nx = snap8(resolution, 16, 128)
    dx = sx / float(nx)
    ny = snap8(sy / dx, 16, 128)
    nz = snap8(sz / dx, 16, 128)
    return nx, ny, nz, dx


def plan_domainless_grid(
    voxel_size: float,
    emit_world_min: Tuple[float, float, float],
    emit_world_max: Tuple[float, float, float],
    current_origin: Optional[Tuple[int, int, int]] = None,
    current_dims: Optional[Tuple[int, int, int]] = None,
    active_bbox: Optional[Tuple[int, int, int, int, int, int]] = None,
    extra_world_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
    padding_voxels: int = 8,
    max_extent: int = 128,
    min_extent: int = 24,
    floor_enabled: bool = False,
    floor_world_z: float = 0.0,
    allow_shrink: bool = True,
    shrink_hysteresis: int = 16,
    anchor_emitter: bool = True,
    vel_hint: Optional[Tuple[float, float, float]] = None,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Compute dynamic world-space (origin_voxels, dims) for completely domain-less simulation.

    Grows immediately in 8-voxel tile increments whenever active fire/smoke or emitters approach
    within ``padding_voxels`` of any side, shrinks smoothly with hysteresis once smoke dissipates,
    and enforces ``max_extent`` as a real-time memory/FPS guardrail while tracking unbounded 3D
    world coordinates. Optional ``vel_hint`` (world displacement per step) adds proactive lead
    padding ahead of fast-moving plumes or emitters.
    """
    dx_raw = float(voxel_size)
    dx = max(0.002, dx_raw if math.isfinite(dx_raw) else 0.08)
    pad = max(4, min(32, int(padding_voxels)))
    max_ext = snap8(max_extent, 24, 256)
    min_ext = snap8(min(min_extent, max_ext), 16, max_ext)
    hyst = max(8, int(shrink_hysteresis))
    fz_raw = float(floor_world_z)
    floor_vz = int(round((fz_raw if math.isfinite(fz_raw) else 0.0) / dx)) if floor_enabled else None

    safe_emin = [float(v) if math.isfinite(float(v)) else 0.0 for v in emit_world_min]
    safe_emax = [float(v) if math.isfinite(float(v)) else 0.0 for v in emit_world_max]
    e_lo = [int(math.floor(safe_emin[c] / dx)) - pad for c in range(3)]
    e_hi = [int(math.ceil(safe_emax[c] / dx)) + pad for c in range(3)]
    e_ctr = [int(round(0.5 * (safe_emin[c] + safe_emax[c]) / dx)) for c in range(3)]

    if extra_world_bounds is not None:
        ex_mn, ex_mx = extra_world_bounds
        for c in range(3):
            mn_v = float(ex_mn[c])
            mx_v = float(ex_mx[c])
            if math.isfinite(mn_v):
                e_lo[c] = min(e_lo[c], int(math.floor(mn_v / dx)) - pad)
            if math.isfinite(mx_v):
                e_hi[c] = max(e_hi[c], int(math.ceil(mx_v / dx)) + pad)

    has_active = (
        current_origin is not None
        and current_dims is not None
        and active_bbox is not None
        and active_bbox[3] > active_bbox[0]
        and active_bbox[4] > active_bbox[1]
        and active_bbox[5] > active_bbox[2]
    )

    if has_active:
        assert current_origin is not None and active_bbox is not None
        a_lo = [int(current_origin[c]) + int(active_bbox[c]) - pad for c in range(3)]
        a_hi = [int(current_origin[c]) + int(active_bbox[c + 3]) + pad for c in range(3)]
        a_ctr = [
            int(current_origin[c]) + int(round(0.5 * (active_bbox[c] + active_bbox[c + 3])))
            for c in range(3)
        ]
        if anchor_emitter:
            req_lo = [min(e_lo[c], a_lo[c]) for c in range(3)]
            req_hi = [max(e_hi[c], a_hi[c]) for c in range(3)]
            focus_ctr = e_ctr
        else:
            req_lo = a_lo
            req_hi = a_hi
            focus_ctr = a_ctr
    else:
        req_lo = list(e_lo)
        req_hi = list(e_hi)
        # Give comfortable initial upward headroom for buoyant rise on frame 1
        req_hi[2] += pad
        focus_ctr = e_ctr

    if vel_hint is not None:
        max_lead = max(pad, min(max_ext // 3, pad * 2))
        for c in range(3):
            vh = float(vel_hint[c])
            if math.isfinite(vh) and abs(vh) > 1e-6:
                lead = min(max_lead, int(math.ceil(abs(vh) / dx)))
                if vh > 0.0:
                    req_hi[c] += lead
                else:
                    req_lo[c] -= lead

    if floor_vz is not None and req_hi[2] > floor_vz + 2:
        req_lo[2] = max(req_lo[2], floor_vz)

    out_origin = [0, 0, 0]
    out_dims = [min_ext, min_ext, min_ext]

    for c in range(3):
        is_floor_axis = (c == 2 and floor_vz is not None and req_hi[2] > floor_vz + 2)
        if current_origin is not None and current_dims is not None:
            cur_lo = int(current_origin[c])
            cur_hi = cur_lo + int(current_dims[c])

            # Check for large teleport / non-overlapping jump -> recenter cleanly
            if req_hi[c] <= cur_lo or req_lo[c] >= cur_hi:
                new_lo = req_lo[c]
                new_hi = req_hi[c]
            else:
                if req_lo[c] < cur_lo:
                    grow = ((cur_lo - req_lo[c] + 7) // 8) * 8
                    new_lo = cur_lo - grow
                    if is_floor_axis and floor_vz is not None:
                        new_lo = max(new_lo, floor_vz)
                elif allow_shrink and (req_lo[c] - cur_lo) >= hyst:
                    trim = ((req_lo[c] - cur_lo) // 8) * 8
                    new_lo = cur_lo + trim
                    if is_floor_axis and floor_vz is not None:
                        new_lo = max(new_lo, floor_vz)
                else:
                    new_lo = cur_lo

                if req_hi[c] > cur_hi:
                    grow = ((req_hi[c] - cur_hi + 7) // 8) * 8
                    new_hi = cur_hi + grow
                elif allow_shrink and (cur_hi - req_hi[c]) >= hyst:
                    trim = ((cur_hi - req_hi[c]) // 8) * 8
                    new_hi = cur_hi - trim
                else:
                    new_hi = cur_hi
        else:
            new_lo = req_lo[c]
            new_hi = req_hi[c]

        if is_floor_axis and floor_vz is not None and new_lo < floor_vz:
            new_lo = floor_vz

        span = max(1, new_hi - new_lo)
        if span <= max_ext:
            dim = max(min_ext, ((span + 7) // 8) * 8)
            dim = min(max_ext, dim)
            extra = dim - (new_hi - new_lo)
            if extra > 0:
                if is_floor_axis and floor_vz is not None and new_lo == floor_vz:
                    new_hi += extra
                else:
                    left = extra // 2
                    new_lo -= left
                    new_hi += extra - left
                    if is_floor_axis and floor_vz is not None and new_lo < floor_vz:
                        shift_up = floor_vz - new_lo
                        new_lo = floor_vz
                        new_hi += shift_up
            elif extra < 0:
                new_hi = new_lo + dim
        else:
            dim = max_ext
            # Keep active focus (emitter when emitting, else plume center) well inside [new_lo, new_lo + dim)
            if anchor_emitter:
                # Favor keeping the emitter + downstream plume direction inside the window
                if c == 2:
                    # Buoyancy rises upward: anchor emitter near bottom quarter of max_ext window
                    target_lo = min(e_lo[c], focus_ctr[c] - dim // 5)
                else:
                    target_lo = focus_ctr[c] - dim // 2
                # Clamp so emitter itself is guaranteed covered when it fits; otherwise stay centered
                if (e_hi[c] - e_lo[c]) <= dim:
                    target_lo = min(target_lo, e_lo[c])
                    target_lo = max(target_lo, e_hi[c] - dim)
            else:
                target_lo = focus_ctr[c] - dim // 2
            # Hold current origin when drift is small (<4 voxels) to minimize reframes
            if current_origin is not None and current_dims is not None:
                delta = target_lo - int(current_origin[c])
                if abs(delta) < 4 and int(current_dims[c]) == dim:
                    target_lo = int(current_origin[c])
            if is_floor_axis and floor_vz is not None:
                target_lo = max(target_lo, floor_vz)
            new_lo = target_lo
            new_hi = new_lo + dim

        out_origin[c] = int(new_lo)
        out_dims[c] = int(dim)

    return (out_origin[0], out_origin[1], out_origin[2]), (out_dims[0], out_dims[1], out_dims[2])


class VoxelSmokeFireEngine:
    """Per-node stateful C++ voxel solver with zero-copy interleaved float32 output."""

    def __init__(self, uid: str, nx: int = 40, ny: int = 40, nz: int = 56) -> None:
        self.uid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in uid)
        self._lock = threading.RLock()
        self._lib = get_native_library()
        self._handle: Optional[int] = None
        self._max_particles = (
            int(self._lib.sf_get_max_particles()) if hasattr(self._lib, "sf_get_max_particles") else 512
        )
        self._bbox = (ctypes.c_int * 6)()
        self.last_bbox: Tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
        self.last_frame: int = -1
        self.dom_offset_voxels = [0, 0, 0]
        self._light_buf = (ctypes.c_float * 4)()
        self._alloc_and_bind(int(nx), int(ny), int(nz))

    def _rebind_views(self) -> None:
        dims_arr = (ctypes.c_int * 3)()
        self._lib.sf_get_dims(self._handle, dims_arr)
        self.nx = int(dims_arr[0])
        self.ny = int(dims_arr[1])
        self.nz = int(dims_arr[2])
        self._total = self.nx * self.ny * self.nz
        mp = self._max_particles
        self._density = self._wrap_view(self._lib.sf_get_density(self._handle))
        self._temperature = self._wrap_view(self._lib.sf_get_temperature(self._handle))
        self._flame = self._wrap_view(self._lib.sf_get_flame(self._handle))
        self._vel_x = self._wrap_view(self._lib.sf_get_velocity_x(self._handle))
        self._vel_y = self._wrap_view(self._lib.sf_get_velocity_y(self._handle))
        self._vel_z = self._wrap_view(self._lib.sf_get_velocity_z(self._handle))
        self._packed_dft = self._wrap_view_1d(self._lib.sf_get_packed_dft(self._handle), self._total * 3)
        self._packed_particles = self._wrap_view_1d(
            self._lib.sf_get_packed_particles(self._handle), mp * 3
        ).reshape((mp, 3))
        self._packed_particle_vel = self._wrap_view_1d(
            self._lib.sf_get_packed_particle_velocities(self._handle), mp * 3
        ).reshape((mp, 3))
        self._packed_particle_temps = self._wrap_view_1d(
            self._lib.sf_get_packed_particle_temps(self._handle), mp
        )
        self._divergence = self._wrap_view(self._lib.sf_get_divergence(self._handle))
        self._packed_rest = None

    def _alloc_and_bind(self, nx: int, ny: int, nz: int) -> None:
        if self._handle:
            self._lib.sf_destroy(self._handle)
            self._handle = None
        handle = self._lib.sf_create(int(nx), int(ny), int(nz))
        if not handle:
            raise MemoryError(f"Native solver failed to allocate grid ({nx}, {ny}, {nz})")
        self._handle = handle
        self._rebind_views()
        self.dom_offset_voxels = [0, 0, 0]
        self.last_bbox = (0, 0, 0, 0, 0, 0)
        self.last_frame = -1

    def _wrap_view_1d(self, ptr: ctypes.POINTER(ctypes.c_float), count: int) -> np.ndarray:
        if not ptr or count <= 0:
            return np.empty((0,), dtype=np.float32)
        buf = (ctypes.c_float * count).from_address(ctypes.addressof(ptr.contents))
        return np.frombuffer(buf, dtype=np.float32)

    def _wrap_view(self, ptr: ctypes.POINTER(ctypes.c_float)) -> np.ndarray:
        arr = self._wrap_view_1d(ptr, self._total)
        if arr.size != self._total:
            return np.empty((0, 0, 0), dtype=np.float32)
        return arr.reshape((self.nx, self.ny, self.nz))

    def reset(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.sf_reset(self._handle)
                self._lib.sf_set_origin(self._handle, 0, 0, 0)
            self.dom_offset_voxels = [0, 0, 0]
            self.last_bbox = (0, 0, 0, 0, 0, 0)
            self.last_frame = -1

    def set_origin(self, ox: int, oy: int, oz: int) -> None:
        with self._lock:
            self.dom_offset_voxels = [int(ox), int(oy), int(oz)]
            if self._handle:
                self._lib.sf_set_origin(self._handle, int(ox), int(oy), int(oz))

    def set_world_floor(self, enabled: bool, floor_voxel_z: int) -> None:
        with self._lock:
            if self._handle:
                self._lib.sf_set_world_floor(self._handle, 1 if enabled else 0, int(floor_voxel_z))

    def reframe(self, new_nx: int, new_ny: int, new_nz: int, shift_x: int, shift_y: int, shift_z: int) -> bool:
        """Dynamically resize and shift the world-space voxel grid without losing fluid data."""
        with self._lock:
            if not self._handle:
                return False
            snx = snap8(new_nx, 16, 256)
            sny = snap8(new_ny, 16, 256)
            snz = snap8(new_nz, 16, 256)
            sx, sy, sz = int(shift_x), int(shift_y), int(shift_z)
            if (snx, sny, snz) == (self.nx, self.ny, self.nz) and sx == 0 and sy == 0 and sz == 0:
                return False
            self._lib.sf_reframe(self._handle, snx, sny, snz, sx, sy, sz)
            self._rebind_views()
            self.dom_offset_voxels[0] += sx
            self.dom_offset_voxels[1] += sy
            self.dom_offset_voxels[2] += sz
            x0, y0, z0, x1, y1, z1 = self.last_bbox
            if x1 > x0 and y1 > y0 and z1 > z0:
                nx0 = max(0, min(self.nx, x0 - sx))
                ny0 = max(0, min(self.ny, y0 - sy))
                nz0 = max(0, min(self.nz, z0 - sz))
                nx1 = max(0, min(self.nx, x1 - sx))
                ny1 = max(0, min(self.ny, y1 - sy))
                nz1 = max(0, min(self.nz, z1 - sz))
                if nx1 > nx0 and ny1 > ny0 and nz1 > nz0:
                    self.last_bbox = (nx0, ny0, nz0, nx1, ny1, nz1)
                else:
                    self.last_bbox = (0, 0, 0, 0, 0, 0)
            return True

    def world_min(self, dx: float) -> Tuple[float, float, float]:
        return (
            float(self.dom_offset_voxels[0]) * float(dx),
            float(self.dom_offset_voxels[1]) * float(dx),
            float(self.dom_offset_voxels[2]) * float(dx),
        )

    def world_max(self, dx: float) -> Tuple[float, float, float]:
        return (
            float(self.dom_offset_voxels[0] + self.nx) * float(dx),
            float(self.dom_offset_voxels[1] + self.ny) * float(dx),
            float(self.dom_offset_voxels[2] + self.nz) * float(dx),
        )

    def set_solid_velocity(self, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> bool:
        with self._lock:
            if not self._handle or vx is None or vy is None or vz is None:
                return False
            ax = np.ascontiguousarray(vx, dtype=np.float32).ravel()
            ay = np.ascontiguousarray(vy, dtype=np.float32).ravel()
            az = np.ascontiguousarray(vz, dtype=np.float32).ravel()
            if ax.size != self._total or ay.size != self._total or az.size != self._total:
                return False
            self._lib.sf_set_solid_velocity(
                self._handle,
                ax.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ay.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                az.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return True

    def set_burnable_mask(self, mask: Optional[np.ndarray], initial_fuel: float = 3.2) -> bool:
        with self._lock:
            if not self._handle:
                return False
            if mask is None:
                self._lib.sf_set_burnable_mask(
                    self._handle, ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_float(float(initial_fuel))
                )
                return True
            arr = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
            if arr.size != self._total:
                return False
            self._lib.sf_set_burnable_mask(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_float(float(initial_fuel))
            )
            return True

    def shift_voxels(self, sx: int, sy: int, sz: int) -> None:
        with self._lock:
            if not self._handle or (sx == 0 and sy == 0 and sz == 0):
                return
            isx, isy, isz = int(sx), int(sy), int(sz)
            self._lib.sf_shift_voxels(self._handle, isx, isy, isz)
            self.dom_offset_voxels[0] += isx
            self.dom_offset_voxels[1] += isy
            self.dom_offset_voxels[2] += isz
            x0, y0, z0, x1, y1, z1 = self.last_bbox
            if x1 > x0 and y1 > y0 and z1 > z0:
                nx0 = max(0, min(self.nx, x0 - isx))
                ny0 = max(0, min(self.ny, y0 - isy))
                nz0 = max(0, min(self.nz, z0 - isz))
                nx1 = max(0, min(self.nx, x1 - isx))
                ny1 = max(0, min(self.ny, y1 - isy))
                nz1 = max(0, min(self.nz, z1 - isz))
                if nx1 > nx0 and ny1 > ny0 and nz1 > nz0:
                    self.last_bbox = (nx0, ny0, nz0, nx1, ny1, nz1)
                else:
                    self.last_bbox = (0, 0, 0, 0, 0, 0)

    def set_solid_mask(self, mask: np.ndarray) -> bool:
        with self._lock:
            if not self._handle or mask is None:
                return False
            arr = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
            if arr.size != self._total:
                return False
            self._lib.sf_set_solid_mask(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return True

    def set_emitter_mask(self, mask: np.ndarray) -> bool:
        with self._lock:
            if not self._handle or mask is None:
                return False
            arr = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
            if arr.size != self._total:
                return False
            self._lib.sf_set_emitter_mask(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return True

    def set_curve_guide(
        self,
        pts_and_tans: Optional[np.ndarray],
        dom_min: Tuple[float, float, float],
        dx: float,
        tube_radius: float,
        cyclic: bool = False,
    ) -> None:
        with self._lock:
            if not self._handle:
                return
            dmin_arr = (ctypes.c_float * 3)(float(dom_min[0]), float(dom_min[1]), float(dom_min[2]))
            if pts_and_tans is None or pts_and_tans.size == 0:
                self._lib.sf_set_curve_guide(
                    self._handle,
                    ctypes.POINTER(ctypes.c_float)(),
                    0,
                    dmin_arr,
                    ctypes.c_float(float(dx)),
                    ctypes.c_float(float(tube_radius)),
                    0,
                )
                return
            arr = np.ascontiguousarray(pts_and_tans, dtype=np.float32)
            if arr.ndim == 2:
                if arr.shape[1] != 6:
                    raise ValueError(f"Expected curve guide shape (N, 6), got {arr.shape}")
                cnt = int(arr.shape[0])
            elif arr.ndim == 1 and arr.size % 6 == 0:
                cnt = int(arr.size // 6)
            else:
                raise ValueError(f"Malformed curve guide array shape {arr.shape}")
            self._lib.sf_set_curve_guide(
                self._handle,
                arr.ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cnt,
                dmin_arr,
                ctypes.c_float(float(dx)),
                ctypes.c_float(float(tube_radius)),
                1 if cyclic else 0,
            )

    def resize_if_needed(self, nx: int, ny: int, nz: int) -> None:
        with self._lock:
            snapped = (snap8(nx, 16, 256), snap8(ny, 16, 256), snap8(nz, 16, 256))
            if snapped == (self.nx, self.ny, self.nz):
                return
            self._alloc_and_bind(*snapped)

    def step(self, params: SolverParams) -> Tuple[int, int, int, int, int, int]:
        with self._lock:
            if not self._handle:
                return (0, 0, 0, 0, 0, 0)
            self._lib.sf_step(self._handle, ctypes.byref(params), self._bbox)
            self.last_bbox = (
                int(self._bbox[0]),
                int(self._bbox[1]),
                int(self._bbox[2]),
                int(self._bbox[3]),
                int(self._bbox[4]),
                int(self._bbox[5]),
            )
            self.last_frame = int(params.frame_index)
            return self.last_bbox

    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return zero-copy (density, flame, temperature) NumPy array views."""
        return self._density, self._flame, self._temperature

    def get_packed_dft(self) -> np.ndarray:
        """Return zero-copy interleaved [density, flame, temperature] float32 flat view."""
        return self._packed_dft

    def get_velocities(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return zero-copy (vx, vy, vz) NumPy array views."""
        return self._vel_x, self._vel_y, self._vel_z

    def get_particles(self) -> np.ndarray:
        """Return (active_count, 3) normalized [0..1] domain coordinates of fluid-advected particles."""
        with self._lock:
            if not self._handle:
                return np.empty((0, 3), dtype=np.float32)
            cnt = int(self._lib.sf_get_particle_count(self._handle))
            if cnt <= 0:
                return np.empty((0, 3), dtype=np.float32)
            return self._packed_particles[: min(self._max_particles, cnt)].copy()

    def get_particle_velocities(self) -> np.ndarray:
        """Return (active_count, 3) world-space velocity vectors (vx, vy, vz) of fluid-advected particles."""
        with self._lock:
            if not self._handle:
                return np.empty((0, 3), dtype=np.float32)
            cnt = int(self._lib.sf_get_particle_count(self._handle))
            if cnt <= 0:
                return np.empty((0, 3), dtype=np.float32)
            return self._packed_particle_vel[: min(self._max_particles, cnt)].copy()

    def get_particle_temps(self) -> np.ndarray:
        """Return (active_count,) normalized [0..1] particle heat for cooling blackbody ember shaders."""
        with self._lock:
            if not self._handle:
                return np.empty((0,), dtype=np.float32)
            cnt = int(self._lib.sf_get_particle_count(self._handle))
            if cnt <= 0:
                return np.empty((0,), dtype=np.float32)
            return self._packed_particle_temps[: min(self._max_particles, cnt)].copy()

    def get_flame_light_info(self) -> Tuple[float, float, float, float]:
        """Return normalized centroid (cx, cy, cz) and integrated luminosity power for Auto Fire Light."""
        with self._lock:
            if not self._handle:
                return (0.5, 0.5, 0.25, 0.0)
            self._lib.sf_get_flame_light_info(self._handle, self._light_buf)
            return (
                float(self._light_buf[0]),
                float(self._light_buf[1]),
                float(self._light_buf[2]),
                float(self._light_buf[3]),
            )

    def get_packed_rest(self) -> np.ndarray:
        """Return zero-copy interleaved [rx, ry, rz] float32 flow-advected rest coordinates."""
        with self._lock:
            if not self._handle:
                return np.empty((0,), dtype=np.float32)
            if self._packed_rest is None:
                ptr = self._lib.sf_get_packed_rest(self._handle)
                self._packed_rest = self._wrap_view_1d(ptr, self._total * 3)
            return self._packed_rest

    def get_divergence(self) -> np.ndarray:
        """Return zero-copy divergence field view."""
        return self._divergence

    def get_sparse_tile_stats(self) -> Tuple[int, int]:
        """Return (active_tiles, total_tiles) for sparse 8x8x8 monitoring."""
        with self._lock:
            if not self._handle:
                return (0, 0)
            return (
                int(self._lib.sf_get_active_tile_count(self._handle)),
                int(self._lib.sf_get_total_tile_count(self._handle)),
            )

    @staticmethod
    def _validate_out_f32(arr: np.ndarray, name: str) -> None:
        if arr.dtype != np.float32 or not arr.flags.c_contiguous:
            raise ValueError(f"{name} must be a C-contiguous float32 array (got {arr.dtype}, contiguous={arr.flags.c_contiguous})")

    def pack_active_bbox(
        self,
        bbox: Tuple[int, int, int, int, int, int],
        out_dft: np.ndarray,
        out_rest: Optional[np.ndarray] = None,
        pack_rest: bool = False,
    ) -> None:
        """Pack ONLY active-bbox voxels (bx*by*bz*3 floats) into contiguous output pool buffers."""
        with self._lock:
            if not self._handle:
                return
            self._validate_out_f32(out_dft, "out_dft")
            use_rest = bool(pack_rest and out_rest is not None)
            if use_rest:
                assert out_rest is not None
                self._validate_out_f32(out_rest, "out_rest")
            bx_arr = (ctypes.c_int * 6)(*(int(v) for v in bbox))
            rest_ptr = (
                out_rest.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if use_rest and out_rest is not None
                else ctypes.POINTER(ctypes.c_float)()
            )
            if hasattr(self._lib, "sf_pack_active_bbox_checked"):
                ok = int(
                    self._lib.sf_pack_active_bbox_checked(
                        self._handle,
                        bx_arr,
                        out_dft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_size_t(out_dft.size),
                        rest_ptr,
                        ctypes.c_size_t(out_rest.size if use_rest and out_rest is not None else 0),
                        1 if use_rest else 0,
                    )
                )
                if not ok:
                    raise ValueError(f"pack_active_bbox output buffer too small for bbox={bbox}")
            else:
                self._lib.sf_pack_active_bbox(
                    self._handle,
                    bx_arr,
                    out_dft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rest_ptr,
                    1 if use_rest else 0,
                )

    def pack_active_bbox_upres2x(
        self,
        bbox: Tuple[int, int, int, int, int, int],
        out_dft2x: np.ndarray,
        out_rest2x: Optional[np.ndarray] = None,
        pack_rest: bool = False,
        wavelet_strength: float = 0.85,
    ) -> Tuple[int, int, int, int, int, int]:
        """Synthesize 2x Wavelet Turbulence super-resolved voxels into contiguous pool buffers."""
        with self._lock:
            if not self._handle:
                return (0, 0, 0, 0, 0, 0)
            self._validate_out_f32(out_dft2x, "out_dft2x")
            use_rest = bool(pack_rest and out_rest2x is not None)
            if use_rest:
                assert out_rest2x is not None
                self._validate_out_f32(out_rest2x, "out_rest2x")
            bx_in = (ctypes.c_int * 6)(*(int(v) for v in bbox))
            bx_out = (ctypes.c_int * 6)()
            rest_ptr = (
                out_rest2x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if use_rest and out_rest2x is not None
                else ctypes.POINTER(ctypes.c_float)()
            )
            if hasattr(self._lib, "sf_pack_active_bbox_upres2x_checked"):
                ok = int(
                    self._lib.sf_pack_active_bbox_upres2x_checked(
                        self._handle,
                        bx_in,
                        bx_out,
                        out_dft2x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_size_t(out_dft2x.size),
                        rest_ptr,
                        ctypes.c_size_t(out_rest2x.size if use_rest and out_rest2x is not None else 0),
                        1 if use_rest else 0,
                        ctypes.c_float(float(wavelet_strength)),
                    )
                )
                if not ok:
                    raise ValueError(f"pack_active_bbox_upres2x output buffer too small for bbox={bbox}")
            else:
                self._lib.sf_pack_active_bbox_upres2x(
                    self._handle,
                    bx_in,
                    bx_out,
                    out_dft2x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rest_ptr,
                    1 if use_rest else 0,
                    ctypes.c_float(float(wavelet_strength)),
                )
            return (int(bx_out[0]), int(bx_out[1]), int(bx_out[2]), int(bx_out[3]), int(bx_out[4]), int(bx_out[5]))

    def pack_active_bbox_rgba(
        self,
        bbox: Tuple[int, int, int, int, int, int],
        out_rgba: np.ndarray,
        upres_2x: bool = False,
        wavelet_strength: float = 1.0,
    ) -> Tuple[int, int, int]:
        """Pack active-bbox voxels in Z-Y-X RGBA float32 order for direct 3D GPUTexture upload."""
        with self._lock:
            if not self._handle:
                return (0, 0, 0)
            self._validate_out_f32(out_rgba, "out_rgba")
            bx_in = (ctypes.c_int * 6)(*(int(v) for v in bbox))
            dims_out = (ctypes.c_int * 3)()
            if hasattr(self._lib, "sf_pack_active_bbox_rgba_checked"):
                ok = int(
                    self._lib.sf_pack_active_bbox_rgba_checked(
                        self._handle,
                        bx_in,
                        dims_out,
                        out_rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_size_t(out_rgba.size),
                        1 if upres_2x else 0,
                        ctypes.c_float(float(wavelet_strength)),
                    )
                )
                if not ok:
                    raise ValueError(f"pack_active_bbox_rgba output buffer too small for bbox={bbox} upres={upres_2x}")
            else:
                self._lib.sf_pack_active_bbox_rgba(
                    self._handle,
                    bx_in,
                    dims_out,
                    out_rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1 if upres_2x else 0,
                    ctypes.c_float(float(wavelet_strength)),
                )
            return (int(dims_out[0]), int(dims_out[1]), int(dims_out[2]))

    def cleanup(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self._density = None  # type: ignore[assignment]
            self._temperature = None  # type: ignore[assignment]
            self._flame = None  # type: ignore[assignment]
            self._vel_x = None  # type: ignore[assignment]
            self._vel_y = None  # type: ignore[assignment]
            self._vel_z = None  # type: ignore[assignment]
            self._packed_dft = None  # type: ignore[assignment]
            self._packed_rest = None
            self._divergence = None  # type: ignore[assignment]
            self._packed_particles = None  # type: ignore[assignment]
            self._packed_particle_vel = None  # type: ignore[assignment]
            self._packed_particle_temps = None  # type: ignore[assignment]
            if getattr(self, "_handle", None):
                try:
                    self._lib.sf_destroy(self._handle)
                except Exception:
                    pass
                self._handle = None
        finally:
            if lock is not None:
                lock.release()

    def __del__(self) -> None:
        self.cleanup()
