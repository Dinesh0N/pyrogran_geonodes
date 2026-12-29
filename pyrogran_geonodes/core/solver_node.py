"""Standalone Blender 5.3 Geometry Node (`Smoke & Fire Solver`) backed by C++ AVX2+OpenMP."""

from __future__ import annotations

import hashlib
import logging
import tempfile
import uuid
from dataclasses import dataclass
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import interpolate_bezier

from . import cache as sc
from . import gpu_viewport as gv
from . import native_solver as ns
from . import shader_builder as sb
from . import tooltips as tt
from . import vdb_exporter as vx

_LOG = logging.getLogger(__name__)

_ENGINES: Dict[str, ns.VoxelSmokeFireEngine] = {}
_LAST_CGT: Dict[str, Tuple[Any, ...]] = {}
_LAST_PRT_CNT: Dict[str, int] = {}
_LAST_GN_ACTIVE: Dict[str, bool] = {}
_VALIDATED_INTERNAL_TREES: Dict[str, Tuple[int, int, int]] = {}
_DFT_POOL_SCRATCH: Dict[str, np.ndarray] = {}
_REST_POOL_SCRATCH: Dict[str, np.ndarray] = {}
_META_POOL_SCRATCH: Dict[str, np.ndarray] = {}
_RGBA_POOL_SCRATCH: Dict[str, np.ndarray] = {}
_CACHE_SUB_SCRATCH: Dict[str, np.ndarray] = {}
_REST_ZEROED: Dict[str, bool] = {}
_MOTION_STATE: Dict[str, Dict[str, Any]] = {}
_VOXEL_MASK_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, int]]" = OrderedDict()
_CURVE_SAMPLE_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, bool, int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]]" = OrderedDict()
_MASK_LAST_HASH: Dict[str, Tuple[int, int, int, int, int]] = {}
_PREV_VERTS: Dict[Tuple[str, str], Tuple[int, np.ndarray, Tuple[float, ...]]] = {}
_PRT_POS_SCRATCH = np.zeros((512, 3), dtype=np.float32)
_PRT_VEL_SCRATCH = np.zeros((512, 3), dtype=np.float32)
_PRT_TEMP_SCRATCH = np.zeros((512,), dtype=np.float32)
_IN_PRESET_UPDATE: bool = False
_BYPASS_CACHE_UIDS: set[str] = set()


def _stable_bytes_hash(data: Any) -> int:
    """Process-stable 63-bit hash using blake2b (immune to PYTHONHASHSEED randomization)."""
    h = hashlib.blake2b(digest_size=8)
    if isinstance(data, (bytes, bytearray, memoryview)):
        h.update(data)
    else:
        h.update(repr(data).encode("utf-8"))
    return int.from_bytes(h.digest(), "little") & 0x7FFFFFFFFFFFFFFF


def _get_compare_input(node: bpy.types.Node, slot_name: str, sock_type: str = "INT") -> Any:
    """Resolve active socket on FunctionNodeCompare across Blender versions (A_INT/B_INT vs enabled)."""
    for cand in node.inputs:
        if getattr(cand, "enabled", True) and cand.name == slot_name and getattr(cand, "type", "") == sock_type:
            return cand
    ident = f"{slot_name}_{sock_type}"
    for cand in node.inputs:
        if getattr(cand, "identifier", "") == ident:
            return cand
    idx_fallback = (2 if slot_name == "A" else 3) if sock_type == "INT" else (0 if slot_name == "A" else 1)
    if idx_fallback < len(node.inputs):
        return node.inputs[idx_fallback]
    return node.inputs[0 if slot_name == "A" else 1]

_PRESET_BASE_SPECS_IGNORE = (
    "Emitter",
    "Emitter Collection",
    "Collider",
    "Collider Collection",
    "Guide Curve",
    "Material",
    "Pyro Modules",
    "Enable Cache",
    "Disk Cache",
)

_SOLVER_INPUT_SPECS: Tuple[Tuple[str, str, Any, Optional[float], Optional[float]], ...] = (
    ("Pyro Modules", "NodeSocketGeometry", None, None, None),
    ("Emitter", "NodeSocketObject", None, None, None),
    ("Emitter Collection", "NodeSocketCollection", None, None, None),
    ("Collider", "NodeSocketObject", None, None, None),
    ("Collider Collection", "NodeSocketCollection", None, None, None),
    ("Voxel Size", "NodeSocketFloat", 0.06, 0.002, 0.5),
    ("Grid Padding", "NodeSocketInt", 8, 4, 32),
    ("Max Grid Extent", "NodeSocketInt", 128, 32, 256),
    ("Time Scale", "NodeSocketFloat", 1.0, 0.05, 4.0),
    ("Buoyancy", "NodeSocketFloat", 3.2, -5.0, 20.0),
    ("Smoke Gravity", "NodeSocketFloat", 0.10, -5.0, 10.0),
    ("Vorticity", "NodeSocketFloat", 4.8, 0.0, 15.0),
    ("Turbulence", "NodeSocketFloat", 2.4, 0.0, 10.0),
    ("Fuel Rate", "NodeSocketFloat", 2.4, 0.0, 10.0),
    ("Burn Rate", "NodeSocketFloat", 1.6, 0.05, 10.0),
    ("Flame Temp", "NodeSocketFloat", 2650.0, 200.0, 4000.0),
    ("Smoke Density", "NodeSocketFloat", 1.6, 0.0, 10.0),
    ("Dissipation", "NodeSocketFloat", 0.985, 0.80, 1.0),
    ("Cooling", "NodeSocketFloat", 0.89, 0.50, 1.0),
    ("Emitter Velocity", "NodeSocketVector", (0.0, 0.0, 2.4), None, None),
    ("Wind Force", "NodeSocketVector", (0.0, 0.0, 0.0), None, None),
    ("Wind Noise Scale", "NodeSocketFloat", 2.0, 0.15, 8.0),
    ("Cooling Shrinkage", "NodeSocketFloat", 0.45, 0.0, 1.0),
    ("Disturbance", "NodeSocketFloat", 0.0, 0.0, 10.0),
    ("Advection Reflection", "NodeSocketFloat", 0.0, 0.0, 1.0),
    ("Shredding", "NodeSocketFloat", 0.0, 0.0, 5.0),
    ("Flame Expansion", "NodeSocketFloat", 0.35, -3.5, 10.0),
    ("Viscosity", "NodeSocketFloat", 0.0, 0.0, 1.0),
    ("Burst Frames", "NodeSocketInt", 0, 0, 300),
    ("Close Floor", "NodeSocketBool", False, None, None),
    ("Floor Z", "NodeSocketFloat", 0.0, -1000.0, 1000.0),
    ("Custom Mesh Shape", "NodeSocketBool", False, None, None),
    ("Guide Curve", "NodeSocketObject", None, None, None),
    ("Curve Flow Speed", "NodeSocketFloat", 4.5, 0.0, 20.0),
    ("Curve Suction", "NodeSocketFloat", 5.5, 0.0, 20.0),
    ("Curve Radius", "NodeSocketFloat", 0.42, 0.05, 3.0),
    ("Curve Swirl", "NodeSocketFloat", 1.8, -10.0, 10.0),
    ("Curve Travel Speed", "NodeSocketFloat", 0.0, 0.0, 5.0),
    ("Emit Along Curve", "NodeSocketBool", False, None, None),
    ("Flame Height", "NodeSocketFloat", 1.0, 0.15, 4.0),
    ("Flame Taper", "NodeSocketFloat", 0.35, -1.0, 1.5),
    ("Flame Spread", "NodeSocketFloat", 0.0, -1.0, 2.0),
    ("Axis Swirl", "NodeSocketFloat", 0.0, -10.0, 10.0),
    ("Flame Curl Detail", "NodeSocketFloat", 1.0, 0.1, 4.0),
    ("Flame Sharpness", "NodeSocketFloat", 1.0, 0.25, 3.0),
    ("Volume Smoothness", "NodeSocketFloat", 0.14, 0.0, 1.0),
    ("Air Drag", "NodeSocketFloat", 0.35, 0.0, 5.0),
    ("Thermal Diffusion", "NodeSocketFloat", 0.22, 0.0, 1.0),
    ("Fire Spread", "NodeSocketFloat", 0.0, 0.0, 5.0),
    ("Ignition Temp", "NodeSocketFloat", 580.0, 350.0, 1800.0),
    ("Surface Fuel", "NodeSocketFloat", 3.2, 0.2, 12.0),
    ("Pulse Interval", "NodeSocketInt", 0, 0, 300),
    ("Mesh Velocity Mult", "NodeSocketFloat", 1.0, 0.0, 3.0),
    ("Advection Mode", "NodeSocketInt", 1, 0, 3),
    ("Combustion Mode", "NodeSocketInt", 0, 0, 2),
    ("Wavelet Detail", "NodeSocketFloat", 0.8, 0.0, 4.0),
    ("Baroclinic Torque", "NodeSocketFloat", 1.0, 0.0, 4.0),
    ("Oxygen Rate", "NodeSocketFloat", 1.0, 0.1, 3.0),
    ("Sparse Active Tiles", "NodeSocketBool", True, None, None),
    ("Dual-Rest Flow", "NodeSocketBool", True, None, None),
    ("Upres 2x", "NodeSocketBool", False, None, None),
    ("Radiative Heat", "NodeSocketFloat", 0.25, 0.0, 2.0),
    ("Premixed Blue Base", "NodeSocketFloat", 0.35, 0.0, 2.0),
    ("Fire Puffing", "NodeSocketFloat", 0.35, 0.0, 2.0),
    ("Auto Fire Light", "NodeSocketBool", False, None, None),
    ("Fire Light Strength", "NodeSocketFloat", 120.0, 0.0, 2000.0),
    ("Pressure Iterations", "NodeSocketInt", 2, 1, 8),
    ("Enable Cache", "NodeSocketBool", True, None, None),
    ("Disk Cache", "NodeSocketBool", False, None, None),
    ("Material", "NodeSocketMaterial", None, None, None),
)

_SOLVER_PANEL_LAYOUT: Tuple[Tuple[str, bool, Tuple[str, ...]], ...] = (
    (
        "Modules & Sources",
        False,
        (
            "Pyro Modules",
            "Emitter",
            "Emitter Collection",
            "Custom Mesh Shape",
            "Emitter Velocity",
            "Mesh Velocity Mult",
            "Fuel Rate",
            "Smoke Density",
            "Burst Frames",
            "Pulse Interval",
        ),
    ),
    (
        "Grid & Colliders",
        True,
        (
            "Voxel Size",
            "Grid Padding",
            "Max Grid Extent",
            "Upres 2x",
            "Collider",
            "Collider Collection",
            "Close Floor",
            "Floor Z",
            "Sparse Active Tiles",
            "Dual-Rest Flow",
            "Pressure Iterations",
            "Time Scale",
        ),
    ),
    (
        "Combustion",
        True,
        (
            "Combustion Mode",
            "Burn Rate",
            "Flame Temp",
            "Flame Expansion",
            "Oxygen Rate",
            "Premixed Blue Base",
            "Fire Puffing",
            "Cooling",
            "Cooling Shrinkage",
            "Dissipation",
            "Thermal Diffusion",
            "Radiative Heat",
            "Fire Spread",
            "Ignition Temp",
            "Surface Fuel",
        ),
    ),
    (
        "Shaping & Algorithms",
        True,
        (
            "Advection Mode",
            "Vorticity",
            "Baroclinic Torque",
            "Turbulence",
            "Wavelet Detail",
            "Disturbance",
            "Advection Reflection",
            "Shredding",
            "Viscosity",
            "Air Drag",
            "Flame Curl Detail",
            "Flame Sharpness",
            "Volume Smoothness",
        ),
    ),
    (
        "Forces & Curve",
        True,
        (
            "Buoyancy",
            "Smoke Gravity",
            "Wind Force",
            "Wind Noise Scale",
            "Flame Height",
            "Flame Taper",
            "Flame Spread",
            "Axis Swirl",
            "Guide Curve",
            "Curve Flow Speed",
            "Curve Suction",
            "Curve Radius",
            "Curve Swirl",
            "Curve Travel Speed",
            "Emit Along Curve",
        ),
    ),
    (
        "Look-Dev & Cache",
        True,
        (
            "Auto Fire Light",
            "Fire Light Strength",
            "Enable Cache",
            "Disk Cache",
            "Material",
        ),
    ),
)

EFFECT_PRESETS: Dict[str, Dict[str, Any]] = {
    "CAMPFIRE": {
        "Voxel Size": 0.06,
        "Time Scale": 1.0,
        "Buoyancy": 3.2,
        "Smoke Gravity": 0.10,
        "Vorticity": 4.8,
        "Turbulence": 2.4,
        "Fuel Rate": 2.4,
        "Burn Rate": 1.6,
        "Flame Temp": 2650.0,
        "Smoke Density": 1.6,
        "Dissipation": 0.985,
        "Cooling": 0.89,
        "Emitter Velocity": (0.0, 0.0, 2.4),
        "Wind Force": (0.15, 0.0, 0.0),
        "Wind Noise Scale": 1.2,
        "Cooling Shrinkage": 0.42,
        "Pressure Iterations": 2,
        "color": "BLACKBODY",
    },
    "CANDLE": {
        "Voxel Size": 0.0045,
        "Time Scale": 1.0,
        "Buoyancy": 0.56,
        "Smoke Gravity": 0.0,
        "Vorticity": 0.15,
        "Turbulence": 0.03,
        "Fuel Rate": 7.5,
        "Burn Rate": 1.3,
        "Flame Temp": 3200.0,
        "Smoke Density": 0.12,
        "Dissipation": 0.95,
        "Cooling": 0.87,
        "Emitter Velocity": (0.0, 0.0, 0.36),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.0,
        "Cooling Shrinkage": 0.25,
        "Flame Taper": 0.85,
        "Flame Height": 0.90,
        "Wavelet Detail": 0.0,
        "Baroclinic Torque": 0.2,
        "Dual-Rest Flow": False,
        "Volume Smoothness": 0.45,
        "Pressure Iterations": 3,
        "color": "CANDLE",
    },
    "TORCH": {
        "Voxel Size": 0.075,
        "Time Scale": 1.0,
        "Buoyancy": 3.4,
        "Smoke Gravity": 0.08,
        "Vorticity": 5.5,
        "Turbulence": 3.0,
        "Fuel Rate": 2.2,
        "Burn Rate": 1.4,
        "Flame Temp": 2400.0,
        "Smoke Density": 3.2,
        "Dissipation": 0.99,
        "Cooling": 0.88,
        "Emitter Velocity": (0.9, 0.0, 2.8),
        "Wind Force": (0.35, 0.05, 0.0),
        "Wind Noise Scale": 1.3,
        "Cooling Shrinkage": 0.45,
        "Pressure Iterations": 2,
        "color": "BLACKBODY",
    },
    "BLUE_GAS": {
        "Voxel Size": 0.05,
        "Time Scale": 1.0,
        "Buoyancy": 2.8,
        "Smoke Gravity": 0.0,
        "Vorticity": 2.0,
        "Turbulence": 0.85,
        "Fuel Rate": 3.4,
        "Burn Rate": 2.0,
        "Flame Temp": 3000.0,
        "Smoke Density": 0.22,
        "Dissipation": 0.95,
        "Cooling": 0.84,
        "Emitter Velocity": (0.0, 0.0, 3.6),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.0,
        "Cooling Shrinkage": 0.30,
        "Wavelet Detail": 0.15,
        "Baroclinic Torque": 0.35,
        "Dual-Rest Flow": False,
        "Pressure Iterations": 2,
        "color": "BLUE",
    },
    "JET": {
        "Voxel Size": 0.06,
        "Time Scale": 1.0,
        "Buoyancy": 0.12,
        "Smoke Gravity": 0.0,
        "Vorticity": 3.2,
        "Turbulence": 1.6,
        "Fuel Rate": 4.5,
        "Burn Rate": 1.4,
        "Flame Temp": 3500.0,
        "Smoke Density": 0.45,
        "Dissipation": 0.98,
        "Cooling": 0.91,
        "Emitter Velocity": (10.5, 0.0, 0.0),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.0,
        "Cooling Shrinkage": 0.35,
        "Pressure Iterations": 2,
        "color": "JET",
    },
    "EXPLOSION": {
        "Voxel Size": 0.10,
        "Time Scale": 1.15,
        "Buoyancy": 3.6,
        "Smoke Gravity": 0.05,
        "Vorticity": 7.8,
        "Turbulence": 4.8,
        "Fuel Rate": 3.6,
        "Burn Rate": 1.85,
        "Flame Temp": 3100.0,
        "Smoke Density": 2.9,
        "Dissipation": 0.989,
        "Cooling": 0.87,
        "Emitter Velocity": (0.0, 0.0, 3.6),
        "Wind Force": (0.35, 0.0, 0.0),
        "Wind Noise Scale": 1.5,
        "Cooling Shrinkage": 0.45,
        "Disturbance": 5.5,
        "Advection Reflection": 0.75,
        "Shredding": 1.5,
        "Flame Expansion": 3.4,
        "Viscosity": 0.04,
        "Burst Frames": 0,
        "Close Floor": False,
        "Pressure Iterations": 2,
        "color": "BLACKBODY",
    },
    "NUCLEAR": {
        "Voxel Size": 0.13,
        "Time Scale": 1.0,
        "Buoyancy": 4.8,
        "Smoke Gravity": 0.06,
        "Vorticity": 8.5,
        "Turbulence": 4.5,
        "Fuel Rate": 4.2,
        "Burn Rate": 1.6,
        "Flame Temp": 3600.0,
        "Smoke Density": 4.6,
        "Dissipation": 0.992,
        "Cooling": 0.935,
        "Emitter Velocity": (0.0, 0.0, 4.4),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.1,
        "Cooling Shrinkage": 0.45,
        "Pressure Iterations": 2,
        "color": "NUCLEAR",
    },
    "SMOKE_PLUME": {
        "Voxel Size": 0.085,
        "Time Scale": 1.0,
        "Buoyancy": 3.6,
        "Smoke Gravity": 0.06,
        "Vorticity": 7.6,
        "Turbulence": 4.6,
        "Fuel Rate": 0.0,
        "Burn Rate": 0.05,
        "Flame Temp": 450.0,
        "Smoke Density": 5.6,
        "Dissipation": 0.993,
        "Cooling": 0.95,
        "Emitter Velocity": (0.45, 0.0, 2.8),
        "Wind Force": (0.25, 0.0, 0.0),
        "Wind Noise Scale": 1.3,
        "Cooling Shrinkage": 0.0,
        "Pressure Iterations": 2,
        "color": "HEAVY_SMOKE",
    },
    "STEAM_JET": {
        "Voxel Size": 0.075,
        "Time Scale": 1.0,
        "Buoyancy": 2.6,
        "Smoke Gravity": 0.02,
        "Vorticity": 6.2,
        "Turbulence": 4.2,
        "Fuel Rate": 0.0,
        "Burn Rate": 0.05,
        "Flame Temp": 420.0,
        "Smoke Density": 4.8,
        "Dissipation": 0.988,
        "Cooling": 0.93,
        "Emitter Velocity": (0.0, 0.0, 3.8),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.2,
        "Cooling Shrinkage": 0.0,
        "Pressure Iterations": 2,
        "color": "STEAM_WHITE",
    },
    "DRY_ICE_FOG": {
        "Voxel Size": 0.10,
        "Time Scale": 1.0,
        "Buoyancy": 0.0,
        "Smoke Gravity": 0.92,
        "Vorticity": 3.6,
        "Turbulence": 2.5,
        "Fuel Rate": 0.0,
        "Burn Rate": 0.05,
        "Flame Temp": 295.0,
        "Smoke Density": 5.2,
        "Dissipation": 0.993,
        "Cooling": 0.95,
        "Emitter Velocity": (0.0, 0.0, -1.6),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.0,
        "Cooling Shrinkage": 0.0,
        "Close Floor": True,
        "Pressure Iterations": 2,
        "color": "COOL_FOG",
    },
    "COLORED_SMOKE": {
        "Voxel Size": 0.10,
        "Time Scale": 1.0,
        "Buoyancy": 3.2,
        "Smoke Gravity": 0.06,
        "Vorticity": 7.5,
        "Turbulence": 4.4,
        "Fuel Rate": 0.0,
        "Burn Rate": 0.05,
        "Flame Temp": 430.0,
        "Smoke Density": 5.4,
        "Dissipation": 0.993,
        "Cooling": 0.94,
        "Emitter Velocity": (1.4, 0.0, 2.6),
        "Wind Force": (0.8, 0.0, 0.0),
        "Wind Noise Scale": 1.6,
        "Cooling Shrinkage": 0.0,
        "Pressure Iterations": 2,
        "color": "SIGNAL_CRIMSON",
    },
    "INFERNO": {
        "Voxel Size": 0.065,
        "Time Scale": 1.0,
        "Buoyancy": 2.4,
        "Smoke Gravity": 0.05,
        "Vorticity": 11.0,
        "Turbulence": 8.5,
        "Fuel Rate": 2.4,
        "Burn Rate": 1.70,
        "Flame Temp": 2850.0,
        "Smoke Density": 2.1,
        "Dissipation": 0.986,
        "Cooling": 0.875,
        "Emitter Velocity": (0.0, 0.0, 1.30),
        "Wind Force": (0.95, 0.25, 0.0),
        "Wind Noise Scale": 1.90,
        "Cooling Shrinkage": 0.64,
        "Disturbance": 1.2,
        "Pressure Iterations": 3,
        "color": "INFERNO",
    },
    "BIG_FIRE": {
        "Voxel Size": 0.12,
        "Time Scale": 1.25,
        "Buoyancy": 3.8,
        "Smoke Gravity": 0.05,
        "Vorticity": 10.5,
        "Turbulence": 7.2,
        "Fuel Rate": 4.6,
        "Burn Rate": 1.95,
        "Flame Temp": 3600.0,
        "Smoke Density": 1.45,
        "Dissipation": 0.989,
        "Cooling": 0.922,
        "Emitter Velocity": (0.0, 0.0, 2.2),
        "Wind Force": (1.15, 0.22, 0.0),
        "Wind Noise Scale": 2.4,
        "Cooling Shrinkage": 0.45,
        "Disturbance": 7.5,
        "Advection Reflection": 0.65,
        "Shredding": 1.4,
        "Flame Expansion": 0.85,
        "Close Floor": True,
        "Pressure Iterations": 2,
        "color": "BIG_FIRE",
    },
    "HOUDINI_FIREBALL": {
        "Voxel Size": 0.12,
        "Time Scale": 1.35,
        "Buoyancy": 2.45,
        "Smoke Gravity": 0.05,
        "Vorticity": 9.6,
        "Turbulence": 6.8,
        "Fuel Rate": 4.4,
        "Burn Rate": 1.75,
        "Flame Temp": 3450.0,
        "Smoke Density": 3.6,
        "Dissipation": 0.992,
        "Cooling": 0.942,
        "Emitter Velocity": (0.0, 0.0, 1.8),
        "Wind Force": (0.25, 0.0, 0.0),
        "Wind Noise Scale": 2.1,
        "Cooling Shrinkage": 0.44,
        "Disturbance": 9.2,
        "Advection Reflection": 0.85,
        "Shredding": 1.6,
        "Flame Expansion": 6.8,
        "Viscosity": 0.04,
        "Burst Frames": 10,
        "Close Floor": True,
        "Pressure Iterations": 2,
        "color": "FIREBALL",
    },
    "PYRO_COLUMN": {
        "Voxel Size": 0.065,
        "Time Scale": 1.05,
        "Buoyancy": 2.25,
        "Smoke Gravity": 0.02,
        "Vorticity": 8.6,
        "Turbulence": 6.2,
        "Fuel Rate": 1.85,
        "Burn Rate": 1.35,
        "Flame Temp": 2380.0,
        "Smoke Density": 0.35,
        "Dissipation": 0.972,
        "Cooling": 0.895,
        "Emitter Velocity": (0.0, 0.0, 2.0),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 2.5,
        "Cooling Shrinkage": 0.72,
        "Disturbance": 7.8,
        "Advection Reflection": 0.95,
        "Shredding": 3.0,
        "Flame Expansion": 0.55,
        "Viscosity": 0.04,
        "Burst Frames": 0,
        "Close Floor": False,
        "Pressure Iterations": 2,
        "color": "PYRO_COLUMN",
    },
    "GROUND_SHOCKWAVE": {
        "Voxel Size": 0.13,
        "Time Scale": 1.35,
        "Buoyancy": 1.35,
        "Smoke Gravity": 0.14,
        "Vorticity": 8.2,
        "Turbulence": 6.2,
        "Fuel Rate": 2.6,
        "Burn Rate": 1.9,
        "Flame Temp": 2550.0,
        "Smoke Density": 5.2,
        "Dissipation": 0.992,
        "Cooling": 0.87,
        "Emitter Velocity": (0.0, 0.0, 0.85),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 2.2,
        "Cooling Shrinkage": 0.42,
        "Disturbance": 6.8,
        "Advection Reflection": 0.78,
        "Shredding": 0.8,
        "Flame Expansion": 5.2,
        "Viscosity": 0.04,
        "Burst Frames": 8,
        "Close Floor": True,
        "Pressure Iterations": 2,
        "color": "SHOCKWAVE",
    },
    "NEON_SMOKE_BLAST": {
        "Voxel Size": 0.125,
        "Time Scale": 1.25,
        "Buoyancy": 0.75,
        "Smoke Gravity": 0.34,
        "Vorticity": 8.4,
        "Turbulence": 6.2,
        "Fuel Rate": 1.2,
        "Burn Rate": 2.1,
        "Flame Temp": 1200.0,
        "Smoke Density": 6.6,
        "Dissipation": 0.994,
        "Cooling": 0.86,
        "Emitter Velocity": (0.0, 0.0, 0.65),
        "Wind Force": (0.45, 0.0, 0.0),
        "Wind Noise Scale": 1.9,
        "Cooling Shrinkage": 0.0,
        "Disturbance": 5.8,
        "Advection Reflection": 0.82,
        "Shredding": 0.3,
        "Flame Expansion": 5.2,
        "Viscosity": 0.03,
        "Burst Frames": 12,
        "Close Floor": True,
        "Pressure Iterations": 2,
        "color": "NEON_PINK",
    },
    "IMPLOSION": {
        "Voxel Size": 0.12,
        "Time Scale": 1.25,
        "Buoyancy": 0.25,
        "Smoke Gravity": 0.0,
        "Vorticity": 9.4,
        "Turbulence": 6.2,
        "Fuel Rate": 3.2,
        "Burn Rate": 1.5,
        "Flame Temp": 3250.0,
        "Smoke Density": 3.0,
        "Dissipation": 0.989,
        "Cooling": 0.935,
        "Emitter Velocity": (0.0, 0.0, 0.15),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 2.2,
        "Cooling Shrinkage": 0.50,
        "Disturbance": 6.4,
        "Advection Reflection": 0.88,
        "Shredding": 1.4,
        "Flame Expansion": -3.1,
        "Viscosity": 0.03,
        "Burst Frames": 16,
        "Close Floor": False,
        "Pressure Iterations": 3,
        "color": "IMPLOSION",
    },
    "CURVE_PATH": {
        "Voxel Size": 0.10,
        "Time Scale": 1.15,
        "Buoyancy": 1.45,
        "Smoke Gravity": 0.04,
        "Vorticity": 6.8,
        "Turbulence": 3.6,
        "Fuel Rate": 3.6,
        "Burn Rate": 1.70,
        "Flame Temp": 2850.0,
        "Smoke Density": 1.40,
        "Dissipation": 0.984,
        "Cooling": 0.915,
        "Emitter Velocity": (0.0, 0.0, 0.8),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.6,
        "Cooling Shrinkage": 0.42,
        "Disturbance": 3.2,
        "Advection Reflection": 0.80,
        "Shredding": 1.4,
        "Flame Expansion": 0.30,
        "Curve Flow Speed": 5.2,
        "Curve Suction": 6.5,
        "Curve Radius": 0.40,
        "Curve Swirl": 2.2,
        "Volume Smoothness": 0.78,
        "Pressure Iterations": 2,
        "color": "CURVE_FIRE",
    },
    "FIRE_TORNADO": {
        "Voxel Size": 0.08,
        "Time Scale": 1.2,
        "Buoyancy": 2.8,
        "Smoke Gravity": 0.03,
        "Vorticity": 8.4,
        "Turbulence": 4.2,
        "Fuel Rate": 3.2,
        "Burn Rate": 1.55,
        "Flame Temp": 3050.0,
        "Smoke Density": 1.8,
        "Dissipation": 0.988,
        "Cooling": 0.925,
        "Emitter Velocity": (0.0, 0.0, 1.8),
        "Wind Force": (0.0, 0.0, 0.0),
        "Wind Noise Scale": 1.8,
        "Cooling Shrinkage": 0.45,
        "Disturbance": 4.5,
        "Advection Reflection": 0.86,
        "Shredding": 1.8,
        "Flame Height": 1.65,
        "Flame Taper": 0.55,
        "Axis Swirl": 6.8,
        "Volume Smoothness": 0.76,
        "Pressure Iterations": 2,
        "color": "BLACKBODY",
    },
    "SURFACE_BURN": {
        "Voxel Size": 0.09,
        "Time Scale": 1.15,
        "Buoyancy": 3.4,
        "Smoke Gravity": 0.08,
        "Vorticity": 7.6,
        "Turbulence": 4.4,
        "Fuel Rate": 2.6,
        "Burn Rate": 1.7,
        "Flame Temp": 2850.0,
        "Smoke Density": 2.4,
        "Dissipation": 0.986,
        "Cooling": 0.905,
        "Cooling Shrinkage": 0.48,
        "Disturbance": 4.2,
        "Advection Reflection": 0.84,
        "Shredding": 1.6,
        "Custom Mesh Shape": True,
        "Fire Spread": 2.8,
        "Ignition Temp": 540.0,
        "Surface Fuel": 4.5,
        "Air Drag": 0.55,
        "Thermal Diffusion": 0.34,
        "Volume Smoothness": 0.78,
        "Auto Fire Light": True,
        "Fire Light Strength": 150.0,
        "Pressure Iterations": 2,
        "color": "SURFACE_BURN",
    },
    "FLAME_PULSE_JET": {
        "Voxel Size": 0.12,
        "Time Scale": 1.25,
        "Buoyancy": 0.8,
        "Smoke Gravity": 0.02,
        "Vorticity": 6.4,
        "Turbulence": 2.6,
        "Fuel Rate": 7.5,
        "Burn Rate": 2.2,
        "Flame Temp": 3600.0,
        "Smoke Density": 1.4,
        "Dissipation": 0.988,
        "Cooling": 0.94,
        "Flame Height": 1.95,
        "Flame Sharpness": 0.85,
        "Emitter Velocity": (11.5, 0.0, 0.4),
        "Flame Expansion": 1.4,
        "Burst Frames": 10,
        "Pulse Interval": 14,
        "Air Drag": 0.22,
        "Thermal Diffusion": 0.28,
        "Disturbance": 3.0,
        "Advection Reflection": 0.88,
        "Volume Smoothness": 0.78,
        "Auto Fire Light": True,
        "Fire Light Strength": 160.0,
        "Pressure Iterations": 2,
        "color": "DUAL_PLASMA",
    },
    "MOVING_BLAZE": {
        "Voxel Size": 0.08,
        "Time Scale": 1.15,
        "Buoyancy": 3.0,
        "Smoke Gravity": 0.06,
        "Vorticity": 7.4,
        "Turbulence": 4.0,
        "Fuel Rate": 3.0,
        "Burn Rate": 1.7,
        "Flame Temp": 2950.0,
        "Smoke Density": 1.8,
        "Dissipation": 0.986,
        "Cooling": 0.91,
        "Disturbance": 3.8,
        "Advection Reflection": 0.85,
        "Shredding": 1.4,
        "Air Drag": 0.50,
        "Thermal Diffusion": 0.28,
        "Volume Smoothness": 0.78,
        "Auto Fire Light": True,
        "Fire Light Strength": 140.0,
        "Pressure Iterations": 2,
        "color": "BLACKBODY",
    },
}


def _find_interface_socket(nt: bpy.types.NodeTree, name: str, in_out: str) -> Optional[Any]:
    for item in nt.interface.items_tree:
        if getattr(item, "item_type", "SOCKET") == "SOCKET" and getattr(item, "in_out", None) == in_out:
            if item.name == name:
                return item
    return None


def _ensure_socket(
    nt: bpy.types.NodeTree,
    name: str,
    in_out: str,
    socket_type: str,
    default: Any = None,
    min_value: Any = None,
    max_value: Any = None,
    parent: Optional[Any] = None,
    description: Optional[str] = None,
    node_kind: Optional[str] = None,
) -> Any:
    sock = _find_interface_socket(nt, name, in_out)
    created = False
    if sock is None:
        kwargs: Dict[str, Any] = {"name": name, "in_out": in_out, "socket_type": socket_type}
        if parent is not None:
            kwargs["parent"] = parent
        sock = nt.interface.new_socket(**kwargs)
        created = True
    if min_value is not None and hasattr(sock, "min_value"):
        sock.min_value = min_value
    if max_value is not None and hasattr(sock, "max_value"):
        sock.max_value = max_value
    if created and default is not None and hasattr(sock, "default_value"):
        sock.default_value = default
    desc = description if description is not None else tt.get_socket_description(name, in_out, node_kind)
    if desc and hasattr(sock, "description"):
        sock.description = desc
    return sock


_REQUIRED_INTERNAL_NODES = (
    "PG_ObjInfo",
    "PG_RestObjInfo",
    "PG_MetaObjInfo",
    "PG_CubeTopo",
    "PG_StrideY",
    "PG_StrideZ",
    "PG_FieldToGrid",
    "PG_TempSNG",
    "PG_RestFieldToGrid",
    "PG_RestSNG",
    "PG_RestSwitch",
    "PG_ViewportVolSwitch",
    "PG_ViewportPrtSwitch",
    "PG_ViewportDenGridSwitch",
    "PG_ViewportFlameGridSwitch",
    "PG_PrtObjInfo",
    "PG_PrtCount",
    "PG_UsageChain",
)

_USAGE_ALREADY_LINKED = {"Pyro Modules", "Dual-Rest Flow", "Material"}
_TYPE_TO_STORE = {
    "NodeSocketFloat": "FLOAT",
    "NodeSocketInt": "INT",
    "NodeSocketVector": "FLOAT_VECTOR",
    "NodeSocketBool": "BOOLEAN",
}


def _assign_unique_mesh_name(new_mesh: bpy.types.Mesh, target_name: str) -> None:
    """Rename any colliding stale mesh before claiming target_name to avoid .001 leak loops."""
    coll = bpy.data.meshes.get(target_name)
    if coll is not None and coll != new_mesh:
        if coll.users == 0:
            bpy.data.meshes.remove(coll)
        else:
            coll.name = f"{target_name}_stale_{uuid.uuid4().hex[:6]}"
    new_mesh.name = target_name


def _get_or_create_pooled_buffer(
    uid: str,
    mesh_prefix: str,
    obj_prefix: str,
    req_verts: int,
    scratch_dict: Dict[str, np.ndarray],
) -> Tuple[bpy.types.Object, bpy.types.Mesh, np.ndarray]:
    """Return a reusable bucket-sized Mesh + Object + aligned float32 numpy scratch array."""
    mesh_name = f"{mesh_prefix}{uid}"
    obj_name = f"{obj_prefix}{uid}"
    req = max(1, int(req_verts))

    buf_obj = bpy.data.objects.get(obj_name)
    mesh = (
        buf_obj.data
        if (buf_obj is not None and buf_obj.type == "MESH" and isinstance(buf_obj.data, bpy.types.Mesh))
        else bpy.data.meshes.get(mesh_name)
    )
    cur_verts = len(mesh.vertices) if mesh is not None else 0
    need_alloc = mesh is None or cur_verts < req or (cur_verts > max(262144, req * 12))
    if need_alloc:
        # Use tighter 1.15x headroom above 1M verts to curb memory spikes
        if req >= 1_000_000:
            cap = ((int(req * 1.15) + 4095) & ~4095)
        else:
            cap = max(8192, (((req * 3) // 2 + 4095) & ~4095))
        old_mesh = mesh
        new_mesh = bpy.data.meshes.new(name=f"{mesh_prefix}tmp_{uid}")
        new_mesh.vertices.add(cap)
        if buf_obj is not None and buf_obj.type == "MESH":
            buf_obj.data = new_mesh
        if old_mesh is not None and old_mesh != new_mesh and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        _assign_unique_mesh_name(new_mesh, mesh_name)
        mesh = new_mesh
        cur_verts = cap
        if mesh_prefix == ".PG_SF_RestM_":
            _REST_ZEROED[uid] = False

    if buf_obj is None or buf_obj.type != "MESH":
        if buf_obj is not None and buf_obj.type != "MESH":
            buf_obj.name = f"{obj_name}_stale_{uuid.uuid4().hex[:6]}"
        buf_obj = bpy.data.objects.new(name=obj_name, object_data=mesh)
    elif buf_obj.data != mesh:
        old_data = buf_obj.data
        buf_obj.data = mesh
        if isinstance(old_data, bpy.types.Mesh) and old_data != mesh and old_data.users == 0:
            bpy.data.meshes.remove(old_data)

    scratch = scratch_dict.get(uid)
    need_f = cur_verts * 3
    if scratch is None or scratch.size != need_f:
        scratch = np.zeros((need_f,), dtype=np.float32)
        scratch_dict[uid] = scratch
        if mesh_prefix == ".PG_SF_RestM_":
            _REST_ZEROED[uid] = False
    return buf_obj, mesh, scratch


def _get_or_create_voxel_buffer(uid: str, total_verts: int = 8192) -> Tuple[bpy.types.Object, bpy.types.Mesh]:
    """Return an unlinked Mesh + Object holding flat packed (density, flame, temp) vertices."""
    obj, mesh, _scratch = _get_or_create_pooled_buffer(uid, ".PG_SF_BufM_", ".PG_SF_BufO_", total_verts, _DFT_POOL_SCRATCH)
    return obj, mesh


def _get_or_create_rest_buffer(uid: str, total_verts: int = 8192) -> Tuple[bpy.types.Object, bpy.types.Mesh]:
    """Return an unlinked Mesh + Object holding flat packed flow-advected rest coords."""
    obj, mesh, _scratch = _get_or_create_pooled_buffer(
        uid, ".PG_SF_RestM_", ".PG_SF_RestO_", total_verts, _REST_POOL_SCRATCH
    )
    return obj, mesh


def _get_or_create_meta_buffer(uid: str) -> Tuple[bpy.types.Object, bpy.types.Mesh, np.ndarray]:
    """Return a fixed 5-vertex control Mesh + Object passing bounds/res/shift/viewport-switch without mutating sockets."""
    mesh_name = f".PG_SF_MetaM_{uid}"
    obj_name = f".PG_SF_MetaO_{uid}"
    meta_obj = bpy.data.objects.get(obj_name)
    mesh = (
        meta_obj.data
        if (meta_obj is not None and meta_obj.type == "MESH" and isinstance(meta_obj.data, bpy.types.Mesh))
        else bpy.data.meshes.get(mesh_name)
    )
    if mesh is None or len(mesh.vertices) != 5:
        old_mesh = mesh
        new_mesh = bpy.data.meshes.new(name=f".PG_SF_MetaM_tmp_{uid}")
        new_mesh.vertices.add(5)
        init_arr = np.array(
            [-1.2, -1.2, -0.18, 1.2, 1.2, 3.18, 40.0, 40.0, 56.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=np.float32,
        )
        new_mesh.attributes["position"].data.foreach_set("vector", init_arr)
        if meta_obj is not None and meta_obj.type == "MESH":
            meta_obj.data = new_mesh
        if old_mesh is not None and old_mesh != new_mesh and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        _assign_unique_mesh_name(new_mesh, mesh_name)
        mesh = new_mesh

    if meta_obj is None or meta_obj.type != "MESH":
        if meta_obj is not None and meta_obj.type != "MESH":
            meta_obj.name = f"{obj_name}_stale_{uuid.uuid4().hex[:6]}"
        meta_obj = bpy.data.objects.new(name=obj_name, object_data=mesh)
    elif meta_obj.data != mesh:
        old_data = meta_obj.data
        meta_obj.data = mesh
        if isinstance(old_data, bpy.types.Mesh) and old_data != mesh and old_data.users == 0:
            bpy.data.meshes.remove(old_data)

    scratch = _META_POOL_SCRATCH.get(uid)
    if scratch is None or scratch.size != 15:
        scratch = np.array(
            [-1.2, -1.2, -0.18, 1.2, 1.2, 3.18, 40.0, 40.0, 56.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=np.float32,
        )
        _META_POOL_SCRATCH[uid] = scratch
    return meta_obj, mesh, scratch


def _get_or_create_particle_buffer(uid: str, max_pts: int = 512) -> Tuple[bpy.types.Object, bpy.types.Mesh]:
    """Return an unlinked 512-vertex Mesh + Object holding live fluid-advected spark points."""
    mesh_name = f".PG_SF_PrtM_{uid}"
    obj_name = f".PG_SF_PrtO_{uid}"

    prt_obj = bpy.data.objects.get(obj_name)
    mesh = (
        prt_obj.data
        if (prt_obj is not None and prt_obj.type == "MESH" and isinstance(prt_obj.data, bpy.types.Mesh))
        else bpy.data.meshes.get(mesh_name)
    )
    if mesh is None or len(mesh.vertices) != max_pts:
        old_mesh = mesh
        new_mesh = bpy.data.meshes.new(name=f".PG_SF_PrtM_tmp_{uid}")
        new_mesh.vertices.add(max_pts)
        if prt_obj is not None and prt_obj.type == "MESH":
            prt_obj.data = new_mesh
        if old_mesh is not None and old_mesh != new_mesh and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        _assign_unique_mesh_name(new_mesh, mesh_name)
        mesh = new_mesh

    if prt_obj is None or prt_obj.type != "MESH":
        if prt_obj is not None and prt_obj.type != "MESH":
            prt_obj.name = f"{obj_name}_stale_{uuid.uuid4().hex[:6]}"
        prt_obj = bpy.data.objects.new(name=obj_name, object_data=mesh)
    elif prt_obj.data != mesh:
        old_data = prt_obj.data
        prt_obj.data = mesh
        if isinstance(old_data, bpy.types.Mesh) and old_data != mesh and old_data.users == 0:
            bpy.data.meshes.remove(old_data)
    if mesh.attributes.get("pg_vel") is None:
        mesh.attributes.new(name="pg_vel", type="FLOAT_VECTOR", domain="POINT")
    if mesh.attributes.get("pg_temp") is None:
        mesh.attributes.new(name="pg_temp", type="FLOAT", domain="POINT")
    return prt_obj, mesh


def _ensure_internal_tree(node: "PyroSmokeFireSolverNode") -> bpy.types.NodeTree:
    """Create or repair the hidden internal GeometryNodeTree backing this solver node."""
    if not node.solver_uid:
        node.solver_uid = uuid.uuid4().hex[:10]
    uid = node.solver_uid
    tree_name = f".PG_SF_Internal_{uid}"
    sub = bpy.data.node_groups.get(tree_name)
    if sub is not None:
        tree_sig = (sub.as_pointer(), len(sub.nodes), len(sub.interface.items_tree))
        if _VALIDATED_INTERNAL_TREES.get(uid) == tree_sig:
            if not getattr(sub, "description", ""):
                tt.apply_tree_tooltips(sub, "PyroSmokeFireSolverNode")
                if getattr(node, "node_tree", None) == sub:
                    tt.sync_node_instance_socket_tooltips(node, "PyroSmokeFireSolverNode")
            return sub
    has_panels = (
        sub is not None
        and len([it for it in sub.interface.items_tree if getattr(it, "item_type", "") == "PANEL"])
        >= len(_SOLVER_PANEL_LAYOUT)
    )
    needs_build = (
        sub is None
        or not has_panels
        or any(sub.nodes.get(nm) is None for nm in _REQUIRED_INTERNAL_NODES)
        or any(_find_interface_socket(sub, nm, "INPUT") is None for nm, *_ in _SOLVER_INPUT_SPECS)
        or _find_interface_socket(sub, "Rest Grid", "OUTPUT") is None
    )

    if needs_build:
        _LAST_GN_ACTIVE.pop(uid, None)
        _LAST_CGT.pop(uid, None)
        if sub is None:
            sub = bpy.data.node_groups.new(name=tree_name, type="GeometryNodeTree")
        else:
            # Preserve sub.interface so existing Socket_* identifiers & parent links remain intact
            sub.nodes.clear()

        default_mat = sb.get_or_create_pyro_material()
        if hasattr(sub, "description"):
            sub.description = tt.NODE_DESCRIPTIONS["PyroSmokeFireSolverNode"]
        spec_map = {nm: (stype, dval, mn, mx) for nm, stype, dval, mn, mx in _SOLVER_INPUT_SPECS}
        existing_panels = {
            it.name: it for it in sub.interface.items_tree if getattr(it, "item_type", "") == "PANEL"
        }
        newly_created_inputs: List[Tuple[str, Any]] = []
        placed: set[str] = set()
        for panel_title, default_closed, names in _SOLVER_PANEL_LAYOUT:
            pnl = existing_panels.get(panel_title)
            if pnl is None:
                pnl = sub.interface.new_panel(panel_title, default_closed=default_closed)
                existing_panels[panel_title] = pnl
            pdesc = tt.get_panel_description(panel_title)
            if pdesc and hasattr(pnl, "description"):
                pnl.description = pdesc
            for pos_idx, nm in enumerate(names):
                stype, dval, mn, mx = spec_map[nm]
                eff_def = default_mat if (nm == "Material" and dval is None) else dval
                existing_sock = _find_interface_socket(sub, nm, "INPUT")
                if existing_sock is not None:
                    sub.interface.move_to_parent(existing_sock, pnl, pos_idx)
                    _ensure_socket(
                        sub, nm, "INPUT", stype, eff_def, mn, mx, node_kind="PyroSmokeFireSolverNode"
                    )
                else:
                    sock = _ensure_socket(
                        sub, nm, "INPUT", stype, eff_def, mn, mx, parent=pnl, node_kind="PyroSmokeFireSolverNode"
                    )
                    sub.interface.move_to_parent(sock, pnl, pos_idx)
                    newly_created_inputs.append((nm, eff_def))
                placed.add(nm)
        for nm, stype, dval, mn, mx in _SOLVER_INPUT_SPECS:
            if nm not in placed:
                eff_def = default_mat if (nm == "Material" and dval is None) else dval
                if _find_interface_socket(sub, nm, "INPUT") is None:
                    newly_created_inputs.append((nm, eff_def))
                _ensure_socket(sub, nm, "INPUT", stype, eff_def, mn, mx, node_kind="PyroSmokeFireSolverNode")

        _ensure_socket(sub, "Volume", "OUTPUT", "NodeSocketGeometry", node_kind="PyroSmokeFireSolverNode")
        _ensure_socket(sub, "Sparks", "OUTPUT", "NodeSocketGeometry", node_kind="PyroSmokeFireSolverNode")
        _ensure_socket(sub, "Density Grid", "OUTPUT", "NodeSocketFloat", node_kind="PyroSmokeFireSolverNode")
        _ensure_socket(sub, "Flame Grid", "OUTPUT", "NodeSocketFloat", node_kind="PyroSmokeFireSolverNode")
        _ensure_socket(sub, "Temperature Grid", "OUTPUT", "NodeSocketFloat", node_kind="PyroSmokeFireSolverNode")
        _ensure_socket(sub, "Rest Grid", "OUTPUT", "NodeSocketVector", node_kind="PyroSmokeFireSolverNode")

        buf_obj, _buf_mesh = _get_or_create_voxel_buffer(uid)
        rest_obj, _rest_mesh = _get_or_create_rest_buffer(uid, total_verts=8192)
        meta_obj, _meta_mesh, _meta_arr = _get_or_create_meta_buffer(uid)
        prt_obj, _prt_mesh = _get_or_create_particle_buffer(uid)

        s_in = sub.nodes.new("NodeGroupInput")
        s_in.location = (-680, 0)
        s_out = sub.nodes.new("NodeGroupOutput")
        s_out.location = (960, 80)

        obj_info = sub.nodes.new("GeometryNodeObjectInfo")
        obj_info.name = "PG_ObjInfo"
        obj_info.location = (-440, 220)
        obj_info.transform_space = "ORIGINAL"
        obj_info.inputs["Object"].default_value = buf_obj

        pos_node = sub.nodes.new("GeometryNodeInputPosition")
        pos_node.location = (-860, 60)

        meta_info = sub.nodes.new("GeometryNodeObjectInfo")
        meta_info.name = "PG_MetaObjInfo"
        meta_info.location = (-980, 440)
        meta_info.transform_space = "ORIGINAL"
        meta_info.inputs["Object"].default_value = meta_obj

        def _meta_sample(v_idx: int, y_loc: int) -> bpy.types.Node:
            si = sub.nodes.new("GeometryNodeSampleIndex")
            si.data_type = "FLOAT_VECTOR"
            si.domain = "POINT"
            si.location = (-800, y_loc)
            si.inputs["Index"].default_value = v_idx
            sub.links.new(meta_info.outputs["Geometry"], si.inputs["Geometry"])
            sub.links.new(pos_node.outputs["Position"], si.inputs["Value"])
            return si

        meta_min = _meta_sample(0, 620)
        meta_max = _meta_sample(1, 480)
        meta_dims = _meta_sample(2, 340)
        meta_vp = _meta_sample(4, 160)

        sep_vp = sub.nodes.new("ShaderNodeSeparateXYZ")
        sep_vp.location = (-660, 160)
        sub.links.new(meta_vp.outputs["Value"], sep_vp.inputs["Vector"])

        cmp_vp = sub.nodes.new("FunctionNodeCompare")
        cmp_vp.data_type = "FLOAT"
        cmp_vp.operation = "GREATER_THAN"
        cmp_vp.location = (-500, 160)
        cmp_vp.inputs["B"].default_value = 0.5
        sub.links.new(sep_vp.outputs["X"], cmp_vp.inputs["A"])

        sep_dims = sub.nodes.new("ShaderNodeSeparateXYZ")
        sep_dims.location = (-660, 340)
        sub.links.new(meta_dims.outputs["Value"], sep_dims.inputs["Vector"])

        def _round_dim(axis: str, y_loc: int) -> bpy.types.Node:
            f2i = sub.nodes.new("FunctionNodeFloatToInt")
            f2i.rounding_mode = "ROUND"
            f2i.location = (-540, y_loc)
            sub.links.new(sep_dims.outputs[axis], f2i.inputs["Float"])
            return f2i

        dim_x_i = _round_dim("X", 400)
        dim_y_i = _round_dim("Y", 320)
        dim_z_i = _round_dim("Z", 240)

        cgt = sub.nodes.new("GeometryNodeCubeGridTopology")
        cgt.name = "PG_CubeTopo"
        cgt.location = (-220, 320)
        cgt.inputs["Min X"].default_value = 0
        cgt.inputs["Min Y"].default_value = 0
        cgt.inputs["Min Z"].default_value = 0
        sub.links.new(meta_min.outputs["Value"], cgt.inputs["Bounds Min"])
        sub.links.new(meta_max.outputs["Value"], cgt.inputs["Bounds Max"])
        sub.links.new(dim_x_i.outputs["Integer"], cgt.inputs["Resolution X"])
        sub.links.new(dim_y_i.outputs["Integer"], cgt.inputs["Resolution Y"])
        sub.links.new(dim_z_i.outputs["Integer"], cgt.inputs["Resolution Z"])

        # Flat Z-contiguous voxel lookup: idx = (vx * eff_by + vy) * eff_bz + vz
        vi = sub.nodes.new("GeometryNodeInputVoxelIndex")
        vi.location = (-680, 520)

        stride_y = sub.nodes.new("FunctionNodeIntegerMath")
        stride_y.name = "PG_StrideY"
        stride_y.operation = "MULTIPLY"
        stride_y.location = (-500, 520)

        add_y = sub.nodes.new("FunctionNodeIntegerMath")
        add_y.operation = "ADD"
        add_y.location = (-340, 520)

        stride_z = sub.nodes.new("FunctionNodeIntegerMath")
        stride_z.name = "PG_StrideZ"
        stride_z.operation = "MULTIPLY"
        stride_z.location = (-500, 660)

        add_z = sub.nodes.new("FunctionNodeIntegerMath")
        add_z.operation = "ADD"
        add_z.location = (-340, 660)

        sub.links.new(vi.outputs["X"], stride_y.inputs[0])
        sub.links.new(dim_y_i.outputs["Integer"], stride_y.inputs[1])
        sub.links.new(stride_y.outputs[0], add_y.inputs[0])
        sub.links.new(vi.outputs["Y"], add_y.inputs[1])
        sub.links.new(add_y.outputs[0], stride_z.inputs[0])
        sub.links.new(dim_z_i.outputs["Integer"], stride_z.inputs[1])
        sub.links.new(stride_z.outputs[0], add_z.inputs[0])
        sub.links.new(vi.outputs["Z"], add_z.inputs[1])

        sample_idx = sub.nodes.new("GeometryNodeSampleIndex")
        sample_idx.data_type = "FLOAT_VECTOR"
        sample_idx.domain = "POINT"
        sample_idx.location = (-220, 140)
        sub.links.new(obj_info.outputs["Geometry"], sample_idx.inputs["Geometry"])
        sub.links.new(pos_node.outputs["Position"], sample_idx.inputs["Value"])
        sub.links.new(add_z.outputs[0], sample_idx.inputs["Index"])

        sep_xyz = sub.nodes.new("ShaderNodeSeparateXYZ")
        sep_xyz.location = (-40, 140)
        sub.links.new(sample_idx.outputs["Value"], sep_xyz.inputs["Vector"])

        f2g = sub.nodes.new("GeometryNodeFieldToGrid")
        f2g.name = "PG_FieldToGrid"
        f2g.location = (140, 220)
        sub.links.new(cgt.outputs["Topology"], f2g.inputs["Topology"])
        for gname, axis in (("density", "X"), ("flame", "Y"), ("temperature", "Z")):
            f2g.grid_items.new("FLOAT", gname)
            sub.links.new(sep_xyz.outputs[axis], f2g.inputs[gname])

        sw_vp_den = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_den.name = "PG_ViewportDenGridSwitch"
        sw_vp_den.input_type = "FLOAT"
        sw_vp_den.location = (360, 420)
        sub.links.new(cmp_vp.outputs["Result"], sw_vp_den.inputs["Switch"])
        sub.links.new(f2g.outputs["density"], sw_vp_den.inputs["True"])
        sub.links.new(sw_vp_den.outputs["Output"], s_out.inputs["Density Grid"])

        sw_vp_flame = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_flame.name = "PG_ViewportFlameGridSwitch"
        sw_vp_flame.input_type = "FLOAT"
        sw_vp_flame.location = (360, 320)
        sub.links.new(cmp_vp.outputs["Result"], sw_vp_flame.inputs["Switch"])
        sub.links.new(f2g.outputs["flame"], sw_vp_flame.inputs["True"])
        sub.links.new(sw_vp_flame.outputs["Output"], s_out.inputs["Flame Grid"])

        sw_vp_tmp = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_tmp.name = "PG_ViewportTempGridSwitch"
        sw_vp_tmp.input_type = "FLOAT"
        sw_vp_tmp.location = (360, 220)
        sub.links.new(cmp_vp.outputs["Result"], sw_vp_tmp.inputs["Switch"])
        sub.links.new(f2g.outputs["temperature"], sw_vp_tmp.inputs["True"])
        sub.links.new(sw_vp_tmp.outputs["Output"], s_out.inputs["Temperature Grid"])

        prev_vol_sock = None
        for row_idx, gname in enumerate(("density", "flame", "temperature")):
            sng = sub.nodes.new("GeometryNodeStoreNamedGrid")
            if gname == "temperature":
                sng.name = "PG_TempSNG"
            sng.data_type = "FLOAT"
            sng.location = (420, 220 - row_idx * 130)
            sng.inputs["Name"].default_value = gname
            if prev_vol_sock is not None:
                sub.links.new(prev_vol_sock, sng.inputs["Volume"])
            sub.links.new(f2g.outputs[gname], sng.inputs["Grid"])
            prev_vol_sock = sng.outputs["Volume"]

        set_mat = sub.nodes.new("GeometryNodeSetMaterial")
        set_mat.location = (660, 220)
        if prev_vol_sock is not None:
            sub.links.new(prev_vol_sock, set_mat.inputs["Geometry"])
        sub.links.new(s_in.outputs["Material"], set_mat.inputs["Material"])

        # Flow-advected Dual-Rest Vector Grid output + conditional store onto Volume
        rest_info = sub.nodes.new("GeometryNodeObjectInfo")
        rest_info.name = "PG_RestObjInfo"
        rest_info.location = (-440, 560)
        rest_info.transform_space = "ORIGINAL"
        rest_info.inputs["Object"].default_value = rest_obj

        rest_sample = sub.nodes.new("GeometryNodeSampleIndex")
        rest_sample.data_type = "FLOAT_VECTOR"
        rest_sample.domain = "POINT"
        rest_sample.location = (-160, 560)
        sub.links.new(rest_info.outputs["Geometry"], rest_sample.inputs["Geometry"])
        sub.links.new(pos_node.outputs["Position"], rest_sample.inputs["Value"])
        sub.links.new(add_z.outputs[0], rest_sample.inputs["Index"])

        f2g_rest = sub.nodes.new("GeometryNodeFieldToGrid")
        f2g_rest.name = "PG_RestFieldToGrid"
        f2g_rest.location = (140, 560)
        f2g_rest.grid_items.new("VECTOR", "rest")
        sub.links.new(cgt.outputs["Topology"], f2g_rest.inputs["Topology"])
        sub.links.new(rest_sample.outputs["Value"], f2g_rest.inputs["rest"])

        rest_en = sub.nodes.new("FunctionNodeBooleanMath")
        rest_en.operation = "AND"
        rest_en.location = (280, 560)
        sub.links.new(cmp_vp.outputs["Result"], rest_en.inputs[0])
        sub.links.new(s_in.outputs["Dual-Rest Flow"], rest_en.inputs[1])

        sw_vp_rest = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_rest.name = "PG_ViewportRestGridSwitch"
        sw_vp_rest.input_type = "VECTOR"
        sw_vp_rest.location = (420, 560)
        sub.links.new(rest_en.outputs["Boolean"], sw_vp_rest.inputs["Switch"])
        sub.links.new(f2g_rest.outputs["rest"], sw_vp_rest.inputs["True"])
        sub.links.new(sw_vp_rest.outputs["Output"], s_out.inputs["Rest Grid"])

        rest_sng = sub.nodes.new("GeometryNodeStoreNamedGrid")
        rest_sng.name = "PG_RestSNG"
        rest_sng.data_type = "VECTOR_FLOAT"
        rest_sng.location = (660, 420)
        rest_sng.inputs["Name"].default_value = "rest"
        sub.links.new(set_mat.outputs["Geometry"], rest_sng.inputs["Volume"])
        sub.links.new(f2g_rest.outputs["rest"], rest_sng.inputs["Grid"])

        rest_sw = sub.nodes.new("GeometryNodeSwitch")
        rest_sw.name = "PG_RestSwitch"
        rest_sw.input_type = "GEOMETRY"
        rest_sw.location = (760, 320)
        sub.links.new(s_in.outputs["Dual-Rest Flow"], rest_sw.inputs["Switch"])
        sub.links.new(set_mat.outputs["Geometry"], rest_sw.inputs["False"])
        sub.links.new(rest_sng.outputs["Volume"], rest_sw.inputs["True"])

        sw_vp_vol = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_vol.name = "PG_ViewportVolSwitch"
        sw_vp_vol.input_type = "GEOMETRY"
        sw_vp_vol.location = (800, 240)
        sub.links.new(cmp_vp.outputs["Result"], sw_vp_vol.inputs["Switch"])
        sub.links.new(rest_sw.outputs["Output"], sw_vp_vol.inputs["True"])

        # Mark Pyro Modules geometry stream active cleanly without adding extra mesh points
        mod_del = sub.nodes.new("GeometryNodeDeleteGeometry")
        mod_del.location = (560, -280)
        mod_del.inputs["Selection"].default_value = True
        sub.links.new(s_in.outputs["Pyro Modules"], mod_del.inputs["Geometry"])

        join_out = sub.nodes.new("GeometryNodeJoinGeometry")
        join_out.location = (800, 120)
        sub.links.new(sw_vp_vol.outputs["Output"], join_out.inputs["Geometry"])
        sub.links.new(mod_del.outputs["Geometry"], join_out.inputs["Geometry"])

        # Wire all Python-consumed sockets via zero-cost StoreNamedAttribute (Selection=False)
        # so Blender 5.3 socket-usage inference never greys out node inputs.
        cur_geom = join_out.outputs["Geometry"]
        first_usage_node = True
        for idx_u, (nm, stype, _dval, _mn, _mx) in enumerate(_SOLVER_INPUT_SPECS):
            if nm in _USAGE_ALREADY_LINKED or nm not in s_in.outputs:
                continue
            val_sock = s_in.outputs[nm]
            if stype == "NodeSocketObject":
                oi_u = sub.nodes.new("GeometryNodeObjectInfo")
                oi_u.location = (820, -180 - idx_u * 38)
                sub.links.new(val_sock, oi_u.inputs["Object"])
                val_sock = oi_u.outputs["Location"]
                dt_u = "FLOAT_VECTOR"
            elif stype == "NodeSocketCollection":
                ci_u = sub.nodes.new("GeometryNodeCollectionInfo")
                ci_u.location = (740, -180 - idx_u * 38)
                sub.links.new(val_sock, ci_u.inputs["Collection"])
                ds_u = sub.nodes.new("GeometryNodeAttributeDomainSize")
                ds_u.component = "INSTANCES"
                ds_u.location = (860, -180 - idx_u * 38)
                sub.links.new(ci_u.outputs["Instances"], ds_u.inputs["Geometry"])
                val_sock = ds_u.outputs["Instance Count"]
                dt_u = "INT"
            else:
                dt_u = _TYPE_TO_STORE.get(stype)
                if dt_u is None:
                    continue

            st_u = sub.nodes.new("GeometryNodeStoreNamedAttribute")
            if first_usage_node:
                st_u.name = "PG_UsageChain"
                first_usage_node = False
            st_u.data_type = dt_u
            st_u.domain = "POINT"
            st_u.location = (960 + idx_u * 35, 120)
            st_u.inputs["Name"].default_value = ".pg_" + nm.lower().replace(" ", "_")
            st_u.inputs["Selection"].default_value = False
            sub.links.new(cur_geom, st_u.inputs["Geometry"])
            sub.links.new(val_sock, st_u.inputs["Value"])
            cur_geom = st_u.outputs["Geometry"]

        s_out.location = (1620, 120)
        sub.links.new(cur_geom, s_out.inputs["Volume"])

        # Fluid-advected particle spark stream (Inferno Spawn + Properties)
        prt_info = sub.nodes.new("GeometryNodeObjectInfo")
        prt_info.name = "PG_PrtObjInfo"
        prt_info.location = (660, -480)
        prt_info.transform_space = "ORIGINAL"
        prt_info.inputs["Object"].default_value = prt_obj

        m2p = sub.nodes.new("GeometryNodeMeshToPoints")
        m2p.location = (860, -480)
        sub.links.new(prt_info.outputs["Geometry"], m2p.inputs["Mesh"])

        p_idx = sub.nodes.new("GeometryNodeInputIndex")
        p_idx.location = (860, -640)

        p_cmp = sub.nodes.new("FunctionNodeCompare")
        p_cmp.name = "PG_PrtCount"
        p_cmp.data_type = "INT"
        p_cmp.operation = "LESS_THAN"
        p_cmp.location = (1060, -640)
        cmp_a = _get_compare_input(p_cmp, "A", "INT")
        cmp_b = _get_compare_input(p_cmp, "B", "INT")
        cmp_b.default_value = 0
        sub.links.new(p_idx.outputs["Index"], cmp_a)

        p_sep = sub.nodes.new("GeometryNodeSeparateGeometry")
        p_sep.domain = "POINT"
        p_sep.location = (1280, -480)
        sub.links.new(m2p.outputs["Points"], p_sep.inputs["Geometry"])
        sub.links.new(p_cmp.outputs["Result"], p_sep.inputs["Selection"])

        sw_vp_prt = sub.nodes.new("GeometryNodeSwitch")
        sw_vp_prt.name = "PG_ViewportPrtSwitch"
        sw_vp_prt.input_type = "GEOMETRY"
        sw_vp_prt.location = (1460, -480)
        sub.links.new(cmp_vp.outputs["Result"], sw_vp_prt.inputs["Switch"])
        sub.links.new(p_sep.outputs["Selection"], sw_vp_prt.inputs["True"])
        sub.links.new(sw_vp_prt.outputs["Output"], s_out.inputs["Sparks"])

        if newly_created_inputs:
            ref_nodes: Dict[int, bpy.types.Node] = {node.as_pointer(): node}
            for parent_nt in bpy.data.node_groups:
                for cand in parent_nt.nodes:
                    if getattr(cand, "node_tree", None) == sub:
                        ref_nodes[cand.as_pointer()] = cand
            for ref_n in ref_nodes.values():
                for nm, eff_def in newly_created_inputs:
                    if eff_def is None or nm not in ref_n.inputs:
                        continue
                    in_sock = ref_n.inputs[nm]
                    if not in_sock.is_linked and hasattr(in_sock, "default_value"):
                        try:
                            in_sock.default_value = eff_def
                        except Exception:
                            pass

    if not needs_build and not getattr(sub, "description", ""):
        tt.apply_tree_tooltips(sub, "PyroSmokeFireSolverNode")
    if getattr(node, "node_tree", None) is not None:
        tt.sync_node_instance_socket_tooltips(node, "PyroSmokeFireSolverNode")

    _VALIDATED_INTERNAL_TREES[uid] = (sub.as_pointer(), len(sub.nodes), len(sub.interface.items_tree))
    return sub


def _get_engine(uid: str, nx: int, ny: int, nz: int) -> ns.VoxelSmokeFireEngine:
    eng = _ENGINES.get(uid)
    if eng is None:
        eng = ns.VoxelSmokeFireEngine(uid, nx=nx, ny=ny, nz=nz)
        _ENGINES[uid] = eng
    else:
        eng.resize_if_needed(nx, ny, nz)
    return eng


def _build_iface_input_map(nt: Optional[bpy.types.NodeTree]) -> Dict[str, str]:
    if nt is None:
        return {}
    return {
        item.name: item.identifier
        for item in nt.interface.items_tree
        if getattr(item, "item_type", "SOCKET") == "SOCKET" and getattr(item, "in_out", None) == "INPUT"
    }


def _read_mod_input(
    mod: Optional[bpy.types.Modifier],
    nt: Optional[bpy.types.NodeTree],
    sock_name: str,
    fallback: Any,
    iface_map: Optional[Dict[str, str]] = None,
) -> Any:
    if mod is None or nt is None:
        return fallback
    if iface_map is not None:
        ident = iface_map.get(sock_name)
    else:
        iface_item = _find_interface_socket(nt, sock_name, "INPUT")
        ident = iface_item.identifier if iface_item is not None else None
    if not ident:
        return fallback
    props = getattr(mod, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    if inputs is not None:
        rsock = getattr(inputs, ident, None)
        if rsock is not None and hasattr(rsock, "value"):
            return rsock.value
    try:
        if ident in mod:
            return mod[ident]
    except Exception:
        pass
    return fallback


def _get_tree_link_map(
    nt: Optional[bpy.types.NodeTree],
    link_maps: Optional[Dict[int, Dict[int, List[Any]]]],
) -> Optional[Dict[int, List[Any]]]:
    """Index all links in a NodeTree by target socket pointer in one pass (avoids O(E log E) sock.links calls)."""
    if nt is None or link_maps is None:
        return None
    tptr = nt.as_pointer()
    lmap = link_maps.get(tptr)
    if lmap is None:
        lmap = {}
        for lk in nt.links:
            ts = lk.to_socket
            if ts is not None:
                lmap.setdefault(ts.as_pointer(), []).append(lk)
        link_maps[tptr] = lmap
    return lmap


def _resolve_socket_value(
    node: bpy.types.Node,
    sock_name: str,
    wrapper_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...],
    mod: Optional[bpy.types.Modifier],
    top_tree: Optional[bpy.types.NodeTree],
    iface_map: Optional[Dict[str, str]] = None,
    link_maps: Optional[Dict[int, Dict[int, List[Any]]]] = None,
    _depth: int = 0,
    _visited: Optional[set[int]] = None,
) -> Any:
    if _depth > 24:
        return None
    sock = node.inputs.get(sock_name)
    if sock is None:
        return None
    if not sock.is_linked:
        return getattr(sock, "default_value", None)

    sptr = sock.as_pointer()
    if _visited is None:
        _visited = {sptr}
    elif sptr in _visited:
        return getattr(sock, "default_value", None)
    else:
        _visited.add(sptr)

    lmap = _get_tree_link_map(getattr(node, "id_data", None), link_maps)
    links = lmap.get(sptr) if lmap is not None else sock.links
    if not links:
        return getattr(sock, "default_value", None)
    link = None
    for cand in links:
        if not getattr(cand, "is_muted", False) and getattr(cand, "is_valid", True):
            link = cand
            break
    if link is None:
        return getattr(sock, "default_value", None)
    from_node = link.from_node
    from_sock = link.from_socket

    if from_node.bl_idname == "NodeReroute":
        in_name = from_node.inputs[0].name if len(from_node.inputs) > 0 else "Input"
        return _resolve_socket_value(
            from_node,
            in_name,
            wrapper_stack,
            mod,
            top_tree,
            iface_map=iface_map,
            link_maps=link_maps,
            _depth=_depth + 1,
            _visited=_visited,
        )

    if from_node.bl_idname == "NodeGroupInput":
        outer_name = from_sock.name
        if wrapper_stack:
            parent_group_node, _outer_nt = wrapper_stack[-1]
            return _resolve_socket_value(
                parent_group_node,
                outer_name,
                wrapper_stack[:-1],
                mod,
                top_tree,
                iface_map=iface_map,
                link_maps=link_maps,
                _depth=_depth + 1,
                _visited=_visited,
            )
        fallback = getattr(sock, "default_value", None)
        return _read_mod_input(mod, top_tree, outer_name, fallback, iface_map=iface_map)

    # Support simple constant value input nodes cleanly
    if from_node.bl_idname == "ShaderNodeValue" and from_node.outputs:
        return from_node.outputs[0].default_value
    if from_node.bl_idname == "FunctionNodeInputVector" and hasattr(from_node, "vector"):
        return from_node.vector
    if from_node.bl_idname == "FunctionNodeInputInt" and hasattr(from_node, "integer"):
        return from_node.integer
    if from_node.bl_idname == "FunctionNodeInputBool" and hasattr(from_node, "boolean"):
        return from_node.boolean
    if from_node.bl_idname == "GeometryNodeSelfObject" and getattr(sock, "type", "") == "OBJECT":
        return getattr(mod, "id_data", None) if mod is not None else None
    if from_node.bl_idname == "GeometryNodeObjectInfo" and getattr(sock, "type", "") == "OBJECT":
        return from_node.inputs["Object"].default_value
    if from_node.bl_idname == "GeometryNodeCollectionInfo" and getattr(sock, "type", "") == "COLLECTION":
        return from_node.inputs["Collection"].default_value

    return getattr(sock, "default_value", None)


def _resolve_world_matrix(obj: bpy.types.Object) -> Matrix:
    mw = obj.matrix_world
    if obj.parent is None and mw == Matrix.Identity(4):
        rmode = getattr(obj, "rotation_mode", "XYZ")
        has_rot = False
        if rmode == "QUATERNION":
            q = getattr(obj, "rotation_quaternion", (1.0, 0.0, 0.0, 0.0))
            has_rot = abs(float(q[0]) - 1.0) > 1e-6 or max(abs(float(q[i])) for i in (1, 2, 3)) > 1e-6
        elif rmode == "AXIS_ANGLE":
            aa = getattr(obj, "rotation_axis_angle", (0.0, 0.0, 1.0, 0.0))
            has_rot = abs(float(aa[0])) > 1e-6
        else:
            has_rot = max(abs(a) for a in obj.rotation_euler) > 1e-6
        if (
            obj.location.length > 1e-6
            or (obj.scale - Vector((1.0, 1.0, 1.0))).length > 1e-6
            or has_rot
        ):
            mw = obj.matrix_basis
    return mw


def _object_world_bbox(
    obj: Optional[bpy.types.Object],
    min_voxel: float,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if obj is None:
        return None
    mw = _resolve_world_matrix(obj)
    # Read un-evaluated base mesh vertices when MESH so Volume modifier output doesn't overwrite emitter bounds
    data = getattr(obj, "data", None)
    verts = getattr(data, "vertices", None) if getattr(obj, "type", "") == "MESH" else None
    if verts is not None and len(verts) > 0:
        coords = np.empty(len(verts) * 3, dtype=np.float32)
        verts.foreach_get("co", coords)
        pts_local = coords.reshape(-1, 3)
        lmin = pts_local.min(axis=0)
        lmax = pts_local.max(axis=0)
        corners = [
            Vector((float(x), float(y), float(z)))
            for x in (lmin[0], lmax[0])
            for y in (lmin[1], lmax[1])
            for z in (lmin[2], lmax[2])
        ]
        pts = [mw @ c for c in corners]
        mn = [min(p[i] for p in pts) for i in range(3)]
        mx = [max(p[i] for p in pts) for i in range(3)]
    else:
        bb = getattr(obj, "bound_box", None)
        if bb and len(bb) == 8:
            pts = [mw @ Vector(corner) for corner in bb]
            mn = [min(p[i] for p in pts) for i in range(3)]
            mx = [max(p[i] for p in pts) for i in range(3)]
        else:
            c = mw.translation
            r = 0.25
            mn = [c[0] - r, c[1] - r, c[2] - r]
            mx = [c[0] + r, c[1] + r, c[2] + r]

    # Ensure planar/thin emitters (e.g. ground plane) have at least 1.5 voxels of thickness
    half_pad = 0.75 * min_voxel
    for i in range(3):
        if mx[i] - mn[i] < 1.5 * min_voxel:
            mid = 0.5 * (mn[i] + mx[i])
            mn[i] = mid - half_pad
            mx[i] = mid + half_pad

    return (mn[0], mn[1], mn[2]), (mx[0], mx[1], mx[2])


def _normalize_bbox(
    bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    dom_min: Tuple[float, float, float],
    dom_len: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    mn, mx = bbox
    n_min = tuple((mn[i] - dom_min[i]) / max(1e-4, dom_len[i]) for i in range(3))
    n_max = tuple((mx[i] - dom_min[i]) / max(1e-4, dom_len[i]) for i in range(3))
    return n_min, n_max  # type: ignore[return-value]


def _detect_collider_shape(obj: Optional[bpy.types.Object]) -> int:
    if obj is not None and getattr(obj, "type", "") == "MESH":
        data = getattr(obj, "data", None)
        verts = getattr(data, "vertices", None)
        if verts is not None and len(verts) == 8:
            return 1  # box collider
    return 0  # sphere/ellipsoid collider


def _obj_key(obj: bpy.types.Object) -> str:
    return getattr(obj, "name_full", "") or getattr(obj, "name", "")


def _collect_mesh_objects(
    single_obj: Optional[bpy.types.Object],
    collection_val: Optional[bpy.types.Collection] = None,
) -> Tuple[bpy.types.Object, ...]:
    seen: set[str] = set()
    out: List[bpy.types.Object] = []
    if single_obj is not None and getattr(single_obj, "type", "") == "MESH":
        k = _obj_key(single_obj)
        seen.add(k)
        out.append(single_obj)
    if isinstance(collection_val, bpy.types.Collection):
        for o in collection_val.all_objects:
            if getattr(o, "type", "") == "MESH":
                k = _obj_key(o)
                if k not in seen:
                    seen.add(k)
                    out.append(o)
    return tuple(out)


def _merged_objects_world_bbox(
    objs: Tuple[bpy.types.Object, ...],
    min_voxel: float,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if not objs:
        return None
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    valid = False
    for obj in objs:
        bb = _object_world_bbox(obj, min_voxel)
        if bb is None:
            continue
        valid = True
        for k in range(3):
            mn[k] = min(mn[k], bb[0][k])
            mx[k] = max(mx[k], bb[1][k])
    return ((mn[0], mn[1], mn[2]), (mx[0], mx[1], mx[2])) if valid else None


def _voxelize_objects_and_vel(
    objs: Tuple[bpy.types.Object, ...],
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dom_min: Tuple[float, float, float],
    is_collider: bool,
    uid: str = "",
    frame_cur: int = 0,
    dt: float = 1.0 / 30.0,
    need_vel: bool = False,
) -> Optional[Tuple[np.ndarray, int, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]]]:
    """Voxelize one or more Blender MESH objects into uint8 mask + optional per-face vertex velocity grids."""
    import bisect

    if not objs:
        return None
    dom_key = tuple(round(float(v), 4) for v in dom_min)
    sig_parts = []
    valid_objs = []
    for obj in objs:
        data = getattr(obj, "data", None)
        if data is None or len(data.vertices) == 0 or len(data.polygons) == 0:
            continue
        mw = _resolve_world_matrix(obj)
        mw_key = tuple(round(float(v), 4) for row in mw for v in row)
        n_verts = len(data.vertices)
        co = np.empty(n_verts * 3, dtype=np.float32)
        data.vertices.foreach_get("co", co)
        v_sig = _stable_bytes_hash(memoryview(co))
        sig_parts.append((_obj_key(obj), n_verts, len(data.edges), len(data.polygons), v_sig, mw_key))
        valid_objs.append((obj, data, mw, mw_key, co))
    if not valid_objs:
        return None

    cache_key = (tuple(sig_parts), dom_key, nx, ny, nz, round(dx, 5), is_collider)
    hit = _VOXEL_MASK_CACHE.get(cache_key)
    if hit is not None:
        if not need_vel or not uid:
            _VOXEL_MASK_CACHE.move_to_end(cache_key)
            return hit[0], hit[1], None
        all_static = True
        for obj, _d, _mw, mw_k, _co in valid_objs:
            pe = _PREV_VERTS.get((uid, _obj_key(obj)))
            if pe is None or pe[2] != mw_k:
                all_static = False
                break
        if all_static:
            for obj, _d, _mw, mw_k, _co in valid_objs:
                pkey = (uid, _obj_key(obj))
                pe = _PREV_VERTS[pkey]
                _PREV_VERTS[pkey] = (frame_cur, pe[1], mw_k)
            _VOXEL_MASK_CACHE.move_to_end(cache_key)
            return hit[0], hit[1], None

    mask = np.zeros((nx, ny, nz), dtype=np.uint8)
    svx = np.zeros((nx, ny, nz), dtype=np.float32) if need_vel else None
    svy = np.zeros((nx, ny, nz), dtype=np.float32) if need_vel else None
    svz = np.zeros((nx, ny, nz), dtype=np.float32) if need_vel else None
    best_dist = np.full((nx, ny, nz), 1e30, dtype=np.float32) if need_vel else None
    has_any_vel = False
    inv_dt = 1.0 / max(1e-3, dt)
    ox, oy, oz = dom_min
    up_dir = Vector((0.0, 0.0, 1.0))
    ray_eps = max(1e-5, dx * 1e-3)
    xy_jit_x = 1.37e-4 * dx
    xy_jit_y = 2.71e-4 * dx
    shell_tol = dx * (0.85 if is_collider else 1.25)

    for obj, data, mw, mw_k, co in valid_objs:
        n_verts = len(data.vertices)
        pts_local = co.reshape(-1, 3)
        pts_h = np.ones((n_verts, 4), dtype=np.float32)
        pts_h[:, :3] = pts_local
        pts_w = (pts_h @ np.asarray(mw, dtype=np.float32).T)[:, :3]

        vert_vel: Optional[np.ndarray] = None
        if need_vel and uid:
            pkey = (uid, _obj_key(obj))
            prev_entry = _PREV_VERTS.get(pkey)
            if prev_entry is not None and prev_entry[0] == frame_cur - 1 and prev_entry[1].shape == pts_w.shape:
                dv = (pts_w - prev_entry[1]) * inv_dt
                if float(np.max(np.abs(dv))) > 0.02:
                    vert_vel = np.clip(dv, -20.0, 20.0)
                    has_any_vel = True
            _PREV_VERTS[pkey] = (frame_cur, pts_w.copy(), mw_k)

        w_min = pts_w.min(axis=0)
        w_max = pts_w.max(axis=0)
        pad = 1.5 * dx
        ix0 = max(1 if not is_collider else 0, int((w_min[0] - pad - dom_min[0]) / dx))
        iy0 = max(1 if not is_collider else 0, int((w_min[1] - pad - dom_min[1]) / dx))
        iz0 = max(1 if not is_collider else 0, int((w_min[2] - pad - dom_min[2]) / dx))
        ix1 = min(nx - (1 if not is_collider else 0), int(np.ceil((w_max[0] + pad - dom_min[0]) / dx)) + 1)
        iy1 = min(ny - (1 if not is_collider else 0), int(np.ceil((w_max[1] + pad - dom_min[1]) / dx)) + 1)
        iz1 = min(nz - (1 if not is_collider else 0), int(np.ceil((w_max[2] + pad - dom_min[2]) / dx)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue

        verts_list = pts_w.tolist()
        polys_list = [tuple(p.vertices) for p in data.polygons]
        face_vels: Optional[List[Tuple[float, float, float]]] = None
        if vert_vel is not None:
            face_vels = []
            for v_ids in polys_list:
                if v_ids:
                    fv = vert_vel[list(v_ids)].mean(axis=0)
                    face_vels.append((float(fv[0]), float(fv[1]), float(fv[2])))
                else:
                    face_vels.append((0.0, 0.0, 0.0))

        bvh = BVHTree.FromPolygons(verts_list, polys_list)
        z_start = float(w_min[2]) - max(dx, 0.1)
        z_max_ray = float(w_max[2]) + max(dx, 0.1)

        for x in range(ix0, ix1):
            wx = ox + (x + 0.5) * dx
            for y in range(iy0, iy1):
                wy = oy + (y + 0.5) * dx
                # Column ray-marching along +Z collects all intersections once per (x, y) column
                z_hits: List[float] = []
                cur = Vector((wx + xy_jit_x, wy + xy_jit_y, z_start))
                for _ in range(256):
                    rem = z_max_ray - cur.z
                    if rem <= 0.0:
                        break
                    rloc, _rn, _ri, _rd = bvh.ray_cast(cur, up_dir, rem)
                    if rloc is None:
                        break
                    z_hits.append(float(rloc.z))
                    cur = Vector((cur.x, cur.y, float(rloc.z) + ray_eps))

                for z in range(iz0, iz1):
                    wz = oz + (z + 0.5) * dx
                    pt = Vector((wx, wy, wz))
                    loc, _norm, fidx, dist = bvh.find_nearest(pt, shell_tol)
                    if loc is not None and dist <= shell_tol:
                        if is_collider:
                            mask[x, y, z] = 1
                        else:
                            w = int(255.0 * max(0.30, min(1.0, 1.15 - dist / shell_tol)))
                            if w > int(mask[x, y, z]):
                                mask[x, y, z] = w
                        if face_vels is not None and best_dist is not None and fidx is not None and 0 <= fidx < len(face_vels):
                            if dist < float(best_dist[x, y, z]):
                                best_dist[x, y, z] = float(dist)
                                fx, fy, fz = face_vels[fidx]
                                svx[x, y, z] = fx  # type: ignore[index]
                                svy[x, y, z] = fy  # type: ignore[index]
                                svz[x, y, z] = fz  # type: ignore[index]
                        continue
                    if z_hits and (bisect.bisect_right(z_hits, wz) & 1) == 1:
                        mask[x, y, z] = 1 if is_collider else 255

    mhash = _stable_bytes_hash(memoryview(mask))
    _VOXEL_MASK_CACHE[cache_key] = (mask, mhash)
    while len(_VOXEL_MASK_CACHE) > 24:
        _VOXEL_MASK_CACHE.popitem(last=False)
    if not need_vel:
        return mask, mhash, None

    vel_pack: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = None
    if has_any_vel and svx is not None and svy is not None and svz is not None:
        vhash = _stable_bytes_hash((mhash, frame_cur, round(float(svx.sum() + svy.sum() + svz.sum()), 3)))
        vel_pack = (svx, svy, svz, vhash)
    return mask, mhash, vel_pack


def _build_burnable_shell_mask(
    col_mask: Optional[np.ndarray],
    emit_mask: Optional[np.ndarray],
    nx: int,
    ny: int,
    nz: int,
) -> Optional[Tuple[np.ndarray, int]]:
    """Build a 1-voxel flammable surface coat wrapping solid colliders or open meshes."""
    if col_mask is not None:
        occ = col_mask > 0
        dil = occ.copy()
        dil[1:, :, :] |= occ[:-1, :, :]
        dil[:-1, :, :] |= occ[1:, :, :]
        dil[:, 1:, :] |= occ[:, :-1, :]
        dil[:, :-1, :] |= occ[:, 1:, :]
        dil[:, :, 1:] |= occ[:, :, :-1]
        dil[:, :, :-1] |= occ[:, :, 1:]
        shell = dil & (~occ)
        if not np.any(shell):
            return None
        out = np.zeros((nx, ny, nz), dtype=np.uint8)
        out[shell] = 255
        if emit_mask is not None:
            out = np.maximum(out, emit_mask)
        return out, _stable_bytes_hash(memoryview(out))
    if emit_mask is not None:
        return emit_mask, _stable_bytes_hash(memoryview(emit_mask))
    return None


def _sample_curve_guide(
    curve_obj: Optional[bpy.types.Object],
    tube_radius: float = 0.42,
) -> Optional[Tuple[np.ndarray, bool, int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]]:
    """Extract uniformly arc-length-resampled world (N, 6) [pos, unit_tangent] polyline from any Blender Curve."""
    if curve_obj is None or getattr(curve_obj, "type", "") != "CURVE":
        return None
    data = getattr(curve_obj, "data", None)
    splines = getattr(data, "splines", None)
    if not splines or len(splines) == 0:
        return None

    mw = _resolve_world_matrix(curve_obj)
    sp = splines[0]
    cyclic = bool(getattr(sp, "use_cyclic_u", False))
    mw_key = tuple(round(float(v), 4) for row in mw for v in row)
    if sp.type == "BEZIER":
        geom_sig = tuple(
            (
                tuple(round(float(v), 4) for v in bp.co),
                tuple(round(float(v), 4) for v in bp.handle_left),
                tuple(round(float(v), 4) for v in bp.handle_right),
            )
            for bp in sp.bezier_points
        )
    else:
        geom_sig = (
            int(getattr(sp, "order_u", 0)),
            int(getattr(sp, "resolution_u", 0)),
            tuple(tuple(round(float(v), 4) for v in pt.co) for pt in sp.points),
        )

    cache_key = (_obj_key(curve_obj), sp.type, cyclic, geom_sig, mw_key)
    hit = _CURVE_SAMPLE_CACHE.get(cache_key)
    if hit is not None:
        _CURVE_SAMPLE_CACHE.move_to_end(cache_key)
        return hit

    raw_pts: List[Vector] = []
    if sp.type == "BEZIER":
        bps = sp.bezier_points
        n_bp = len(bps)
        if n_bp >= 2:
            segs = n_bp if cyclic else (n_bp - 1)
            for idx_b in range(segs):
                b0 = bps[idx_b]
                b1 = bps[(idx_b + 1) % n_bp]
                seg_pts = interpolate_bezier(b0.co, b0.handle_right, b1.handle_left, b1.co, 20)
                if idx_b > 0 and len(seg_pts) > 1:
                    seg_pts = seg_pts[1:]
                raw_pts.extend(seg_pts)
    elif sp.type == "POLY":
        raw_pts = [Vector(pt.co[:3]) for pt in sp.points]
        if cyclic and len(raw_pts) >= 2:
            raw_pts.append(raw_pts[0].copy())
    else:
        if getattr(data, "bevel_depth", 0.0) == 0.0 and getattr(data, "extrude", 0.0) == 0.0:
            tmp_m = curve_obj.to_mesh()
            if tmp_m is not None:
                try:
                    if len(tmp_m.vertices) >= 2:
                        raw_pts = [Vector(v.co) for v in tmp_m.vertices]
                finally:
                    curve_obj.to_mesh_clear()
        if len(raw_pts) < 2:
            raw_pts = [Vector(pt.co[:3]) for pt in sp.points]
            if cyclic and len(raw_pts) >= 2:
                raw_pts.append(raw_pts[0].copy())

    if len(raw_pts) < 2:
        return None

    pts_w = np.asarray([tuple(mw @ p) for p in raw_pts], dtype=np.float32)
    segs_v = np.diff(pts_w, axis=0)
    seg_lens = np.linalg.norm(segs_v, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 1e-4:
        return None
    n_resamp = 64
    targets = np.linspace(0.0, total_len, n_resamp, endpoint=not cyclic)
    ux = np.interp(targets, cum, pts_w[:, 0])
    uy = np.interp(targets, cum, pts_w[:, 1])
    uz = np.interp(targets, cum, pts_w[:, 2])
    rpts = np.stack((ux, uy, uz), axis=1).astype(np.float32)

    tans = np.zeros_like(rpts)
    if cyclic:
        tans = np.roll(rpts, -1, axis=0) - np.roll(rpts, 1, axis=0)
    else:
        if n_resamp >= 2:
            tans[1:-1] = rpts[2:] - rpts[:-2]
            tans[0] = rpts[1] - rpts[0]
            tans[-1] = rpts[-1] - rpts[-2]
    tnorm = np.maximum(np.linalg.norm(tans, axis=1, keepdims=True), 1e-6)
    tans = (tans / tnorm).astype(np.float32)

    packed = np.ascontiguousarray(np.hstack((rpts, tans)), dtype=np.float32)
    mn = tuple(float(v) for v in pts_w.min(axis=0))
    mx = tuple(float(v) for v in pts_w.max(axis=0))
    chash = _stable_bytes_hash(memoryview(packed))
    chash = _stable_bytes_hash((chash, cyclic))
    res_tuple = (packed, cyclic, chash, (mn, mx))
    _CURVE_SAMPLE_CACHE[cache_key] = res_tuple
    while len(_CURVE_SAMPLE_CACHE) > 24:
        _CURVE_SAMPLE_CACHE.popitem(last=False)
    return res_tuple


def _vec3(val: Any, fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if val is None or len(val) < 3:
        return fallback
    return (float(val[0]), float(val[1]), float(val[2]))


def _float_val(val: Any, fallback: float) -> float:
    return float(val) if val is not None else fallback


def _int_val(val: Any, fallback: int) -> int:
    return int(val) if val is not None else fallback


def _recompute_masks_and_bounds(
    emit_objs: Tuple[bpy.types.Object, ...],
    col_objs: Tuple[bpy.types.Object, ...],
    emit_fallback_obj: bpy.types.Object,
    col_fallback_obj: Optional[bpy.types.Object],
    e_world: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    c_world: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    curve_obj: Optional[bpy.types.Object],
    c_radius: float,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dom_min: Tuple[float, float, float],
    custom_shape: bool,
    fire_spread: float,
    mesh_vel_mult: float,
    uid: str,
    frame_cur: int,
    dt: float,
    precomputed_curve_data: Optional[Tuple[np.ndarray, bool, int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]] = None,
) -> Dict[str, Any]:
    gx, gy, gz = nx * dx, ny * dx, nz * dx
    if e_world is None:
        e_min, e_max = (0.35, 0.35, 0.05), (0.65, 0.65, 0.25)
    else:
        e_min, e_max = _normalize_bbox(e_world, dom_min, (gx, gy, gz))

    has_col = 1 if c_world is not None else 0
    if c_world is not None:
        c_min, c_max = _normalize_bbox(c_world, dom_min, (gx, gy, gz))
    else:
        c_min, c_max = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    col_mask: Optional[np.ndarray] = None
    emit_mask: Optional[np.ndarray] = None
    burn_mask: Optional[np.ndarray] = None
    solid_vel_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = None
    solid_hash = 0
    emit_hash = 0
    burn_hash = 0
    svel_hash = 0

    need_vel = mesh_vel_mult > 1e-4
    want_col_vox = (custom_shape or len(col_objs) > 1 or fire_spread > 1e-4) and len(col_objs) > 0
    want_emit_vox = (custom_shape or len(emit_objs) > 1 or (fire_spread > 1e-4 and len(col_objs) == 0)) and len(emit_objs) > 0

    if want_col_vox:
        col_vox = _voxelize_objects_and_vel(
            col_objs, nx, ny, nz, dx, dom_min, is_collider=True, uid=uid, frame_cur=frame_cur, dt=dt, need_vel=need_vel
        )
        if col_vox is not None:
            col_mask, solid_hash, vel_c = col_vox
            if np.any(col_mask):
                has_col = 2
            if vel_c is not None:
                solid_vel_data = vel_c
                svel_hash = vel_c[3]

    if want_emit_vox:
        emit_vox = _voxelize_objects_and_vel(
            emit_objs, nx, ny, nz, dx, dom_min, is_collider=False, uid=uid, frame_cur=frame_cur, dt=dt, need_vel=need_vel
        )
        if emit_vox is not None:
            emit_mask, emit_hash, vel_e = emit_vox
            if vel_e is not None and solid_vel_data is None:
                solid_vel_data = vel_e
                svel_hash = vel_e[3]
            elif vel_e is not None and solid_vel_data is not None:
                # Prefer solid collider velocity where colliders occupy cells instead of summing overlapping velocities
                if col_mask is not None:
                    solid_occ = col_mask > 0
                    svx = np.where(solid_occ, solid_vel_data[0], vel_e[0])
                    svy = np.where(solid_occ, solid_vel_data[1], vel_e[1])
                    svz = np.where(solid_occ, solid_vel_data[2], vel_e[2])
                else:
                    svx, svy, svz = vel_e[0], vel_e[1], vel_e[2]
                svel_hash = _stable_bytes_hash((solid_vel_data[3], vel_e[3]))
                solid_vel_data = (svx, svy, svz, svel_hash)

    if fire_spread > 1e-4:
        bm = _build_burnable_shell_mask(col_mask, emit_mask, nx, ny, nz)
        if bm is not None:
            burn_mask, burn_hash = bm

    curve_data = precomputed_curve_data if precomputed_curve_data is not None else (
        _sample_curve_guide(curve_obj, c_radius) if curve_obj is not None else None
    )
    curve_hash = curve_data[2] if curve_data is not None else 0
    return {
        "e_min": e_min,
        "e_max": e_max,
        "c_min": c_min,
        "c_max": c_max,
        "has_col": has_col,
        "col_mask": col_mask,
        "emit_mask": emit_mask,
        "burn_mask": burn_mask,
        "solid_vel_data": solid_vel_data,
        "curve_data": curve_data,
        "solid_hash": solid_hash,
        "emit_hash": emit_hash,
        "burn_hash": burn_hash,
        "svel_hash": svel_hash,
        "curve_hash": curve_hash,
    }


@dataclass
class _StepBundle:
    dx: float
    grid_padding: int
    max_grid_extent: int
    close_floor: bool
    floor_z: float
    params: ns.SolverParams
    curve_data: Optional[Tuple[np.ndarray, bool, int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]]
    curve_hash: int
    extra_world_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]
    c_radius: float
    surface_fuel: float
    auto_fire_light: bool
    fire_light_strength: float
    e_world: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]
    c_world: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]
    emit_objs: Tuple[bpy.types.Object, ...]
    col_objs: Tuple[bpy.types.Object, ...]
    emit_fallback_obj: bpy.types.Object
    col_fallback_obj: Optional[bpy.types.Object]
    curve_obj: Optional[bpy.types.Object]
    custom_shape: bool
    fire_spread: float
    mesh_vel_mult: float
    dt: float
    frame_cur: int
    frame_start: int
    base_e_vel: Tuple[float, float, float]
    lookdev_overrides: Dict[str, Any]
    mesh_sig: Tuple[Any, ...]
    material_override: Optional[bpy.types.Material] = None


def _is_emitter_active(frame_index: int, source_frames: int, pulse_interval: int) -> bool:
    if source_frames <= 0:
        return True
    if pulse_interval > 0:
        return ((max(1, int(frame_index)) - 1) % int(pulse_interval)) < int(source_frames)
    return int(frame_index) <= int(source_frames)


def _obj_topo_sig(objs: Tuple[bpy.types.Object, ...]) -> Tuple[Any, ...]:
    out = []
    for o in objs:
        d = getattr(o, "data", None)
        nv = len(d.vertices) if (d is not None and hasattr(d, "vertices")) else 0
        ne = len(d.edges) if (d is not None and hasattr(d, "edges")) else 0
        np_c = len(d.polygons) if (d is not None and hasattr(d, "polygons")) else 0
        out.append((_obj_key(o), nv, ne, np_c))
    return tuple(out)


def _build_solver_params(
    solver_node: "PyroSmokeFireSolverNode",
    host_obj: bpy.types.Object,
    scene: bpy.types.Scene,
    mod: Optional[bpy.types.Modifier],
    top_tree: Optional[bpy.types.NodeTree],
    wrapper_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...],
    iface_map: Optional[Dict[str, str]] = None,
    link_maps: Optional[Dict[int, Dict[int, List[Any]]]] = None,
) -> _StepBundle:
    from . import pyro_modules as pm

    if iface_map is None:
        iface_map = _build_iface_input_map(top_tree)
    if link_maps is None:
        link_maps = {}
    phys_overrides, lookdev_overrides = pm.collect_modular_overrides(
        solver_node, wrapper_stack, mod, top_tree, iface_map, link_maps=link_maps
    )

    def get(name: str, default: Any = None) -> Any:
        if name in phys_overrides and phys_overrides[name] is not None:
            return phys_overrides[name]
        v = _resolve_socket_value(
            solver_node,
            name,
            wrapper_stack,
            mod,
            top_tree,
            iface_map=iface_map,
            link_maps=link_maps,
        )
        return default if v is None else v

    dx = max(0.002, min(0.5, _float_val(get("Voxel Size", 0.06), 0.06)))
    grid_padding = max(4, min(32, _int_val(get("Grid Padding", 8), 8)))
    max_grid_extent = max(32, min(256, _int_val(get("Max Grid Extent", 128), 128)))
    close_floor = bool(get("Close Floor", False))
    floor_z = max(-1000.0, min(1000.0, _float_val(get("Floor Z", 0.0), 0.0)))
    host_mw = _resolve_world_matrix(host_obj)
    host_loc = tuple(float(v) for v in host_mw.translation)

    emit_obj = get("Emitter", None)
    emit_col = get("Emitter Collection", None)
    if not isinstance(emit_obj, bpy.types.Object):
        emit_obj = None if isinstance(emit_col, bpy.types.Collection) else host_obj
    emit_fallback = emit_obj or host_obj
    emit_objs = _collect_mesh_objects(emit_obj, emit_col)

    col_obj = get("Collider", None)
    col_col = get("Collider Collection", None)
    if not isinstance(col_obj, bpy.types.Object):
        col_obj = None
    col_objs = _collect_mesh_objects(col_obj, col_col)

    e_world = _merged_objects_world_bbox(emit_objs, dx) if emit_objs else _object_world_bbox(emit_fallback, dx)
    if e_world is None:
        r0 = max(0.25, dx * 4.0)
        e_world = (
            (host_loc[0] - r0, host_loc[1] - r0, host_loc[2] - r0),
            (host_loc[0] + r0, host_loc[1] + r0, host_loc[2] + r0),
        )
    c_world = _merged_objects_world_bbox(col_objs, dx) if col_objs else _object_world_bbox(col_obj, dx)

    preset_name = getattr(solver_node, "preset", "")
    shape_override = str(lookdev_overrides.get("shape_mode", getattr(solver_node, "shape_mode", "AUTO")))
    shape_override_map = {
        "SPHERE": 0,
        "BOX": 1,
        "NUCLEAR": 2,
        "BIG_FIRE": 3,
        "SHOCKWAVE": 4,
        "BURST_SPIKY": 5,
        "RING": 6,
    }
    emit_shape_map = {
        "NUCLEAR": 2,
        "BIG_FIRE": 3,
        "GROUND_SHOCKWAVE": 4,
        "NEON_SMOKE_BLAST": 5,
        "HOUDINI_FIREBALL": 5,
    }
    if shape_override in shape_override_map:
        emit_shape_val = shape_override_map[shape_override]
    else:
        emit_shape_val = emit_shape_map.get(preset_name, 0)

    custom_shape = bool(get("Custom Mesh Shape", False))
    fire_spread = max(0.0, min(5.0, _float_val(get("Fire Spread", 0.0), 0.0)))
    surf_fuel = max(0.2, min(12.0, _float_val(get("Surface Fuel", 3.2), 3.2)))
    mesh_vel_mult = max(0.0, min(3.0, _float_val(get("Mesh Velocity Mult", 1.0), 1.0)))
    auto_fire_light = bool(get("Auto Fire Light", False))
    fire_light_strength = max(0.0, min(2000.0, _float_val(get("Fire Light Strength", 120.0), 120.0)))

    curve_obj = get("Guide Curve", None)
    host_is_curve = getattr(host_obj, "type", "") == "CURVE"
    if not isinstance(curve_obj, bpy.types.Object) or getattr(curve_obj, "type", "") != "CURVE":
        curve_obj = host_obj if host_is_curve else None

    c_radius = max(0.05, min(3.0, _float_val(get("Curve Radius", 0.42), 0.42)))
    c_flow = max(0.0, min(20.0, _float_val(get("Curve Flow Speed", 4.5), 4.5)))
    c_suct = max(0.0, min(20.0, _float_val(get("Curve Suction", 5.5), 5.5)))
    c_swirl = max(-10.0, min(10.0, _float_val(get("Curve Swirl", 1.8), 1.8)))
    c_travel = max(0.0, min(5.0, _float_val(get("Curve Travel Speed", 0.0), 0.0)))
    emit_along = bool(get("Emit Along Curve", False))

    curve_data = _sample_curve_guide(curve_obj, c_radius) if curve_obj is not None else None
    curve_hash = curve_data[2] if curve_data is not None else 0
    extra_world_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    if curve_data is not None:
        cmn, cmx = curve_data[3]
        pad_c = max(c_radius, dx * 3.0)
        extra_world_bounds = (
            (cmn[0] - pad_c, cmn[1] - pad_c, cmn[2] - pad_c),
            (cmx[0] + pad_c, cmx[1] + pad_c, cmx[2] + pad_c),
        )
    has_curve = 1 if curve_data is not None else 0
    auto_c_start = 1 if (has_curve and host_is_curve and not emit_along and c_travel <= 1e-4 and emit_fallback == host_obj) else 0

    fps = float(scene.render.fps) / max(1e-3, float(scene.render.fps_base))
    time_scale = max(0.05, _float_val(get("Time Scale", 1.0), 1.0))
    dt = min(0.08, time_scale / max(12.0, fps))
    base_e_vel = tuple(_vec3(get("Emitter Velocity"), (0.0, 0.0, 2.2)))
    e_vel = list(base_e_vel)

    uid = solver_node.solver_uid
    frame_cur = int(scene.frame_current)
    frame_start = int(scene.frame_start)
    col_vel = [0.0, 0.0, 0.0]
    col_key = _obj_key(col_obj) if col_obj is not None else (_obj_key(col_objs[0]) if col_objs else "")
    emit_key = _obj_key(emit_fallback)
    col_center = (
        (0.5 * (c_world[0][0] + c_world[1][0]), 0.5 * (c_world[0][1] + c_world[1][1]), 0.5 * (c_world[0][2] + c_world[1][2]))
        if c_world is not None
        else None
    )
    emit_center = (
        (0.5 * (e_world[0][0] + e_world[1][0]), 0.5 * (e_world[0][1] + e_world[1][1]), 0.5 * (e_world[0][2] + e_world[1][2]))
        if e_world is not None
        else None
    )

    prev = _MOTION_STATE.get(uid)
    if prev is not None and frame_cur == prev["frame"] + 1:
        inv_dt = 1.0 / max(1e-3, dt)
        if col_center is not None and prev.get("col_key") == col_key and prev["col_center"] is not None:
            for k in range(3):
                col_vel[k] = max(-10.0, min(10.0, (col_center[k] - prev["col_center"][k]) * inv_dt))
        if emit_center is not None and prev.get("emit_key") == emit_key and prev["emit_center"] is not None:
            for k in range(3):
                e_vel[k] += max(-8.0, min(8.0, (emit_center[k] - prev["emit_center"][k]) * inv_dt)) * 0.45

    _MOTION_STATE[uid] = {
        "frame": frame_cur,
        "col_key": col_key,
        "col_center": col_center,
        "emit_key": emit_key,
        "emit_center": emit_center,
    }

    mat_ov = phys_overrides.get("Material")
    if not isinstance(mat_ov, bpy.types.Material):
        mat_ov = None

    wind_v = _vec3(get("Wind Force"), (0.0, 0.0, 0.0))
    params = ns.SolverParams(
        dt=dt,
        dx=dx,
        buoyancy=_float_val(get("Buoyancy", 3.0), 3.0),
        smoke_gravity=_float_val(get("Smoke Gravity", 0.12), 0.12),
        vorticity=_float_val(get("Vorticity", 4.5), 4.5),
        turbulence=_float_val(get("Turbulence", 2.2), 2.2),
        fuel_rate=_float_val(get("Fuel Rate", 1.6), 1.6),
        burn_rate=_float_val(get("Burn Rate", 1.8), 1.8),
        flame_temp=_float_val(get("Flame Temp", 2300.0), 2300.0),
        smoke_density=_float_val(get("Smoke Density", 2.4), 2.4),
        dissipation=_float_val(get("Dissipation", 0.985), 0.985),
        cooling=_float_val(get("Cooling", 0.90), 0.90),
        emit_vx=e_vel[0],
        emit_vy=e_vel[1],
        emit_vz=e_vel[2],
        pressure_iters=max(1, min(8, _int_val(get("Pressure Iterations", 2), 2))),
        frame_index=frame_cur,
        emit_min=(0.35, 0.35, 0.35),
        emit_max=(0.65, 0.65, 0.65),
        emit_shape=emit_shape_val,
        col_min=(0.0, 0.0, 0.0),
        col_max=(0.0, 0.0, 0.0),
        has_collider=0,
        col_shape=_detect_collider_shape(col_obj or (col_objs[0] if col_objs else None)),
        col_vx=col_vel[0],
        col_vy=col_vel[1],
        col_vz=col_vel[2],
        cooling_shrinkage=max(0.0, min(1.0, _float_val(get("Cooling Shrinkage", 0.45), 0.45))),
        wind_vx=float(wind_v[0]),
        wind_vy=float(wind_v[1]),
        wind_vz=float(wind_v[2]),
        wind_noise_scale=max(0.15, min(8.0, _float_val(get("Wind Noise Scale", 2.0), 2.0))),
        disturbance=max(0.0, min(10.0, _float_val(get("Disturbance", 0.0), 0.0))),
        advection_reflection=max(0.0, min(1.0, _float_val(get("Advection Reflection", 0.0), 0.0))),
        shredding=max(0.0, min(5.0, _float_val(get("Shredding", 0.0), 0.0))),
        flame_expansion=max(-3.5, min(10.0, _float_val(get("Flame Expansion", 0.35), 0.35))),
        viscosity=max(0.0, min(1.0, _float_val(get("Viscosity", 0.0), 0.0))),
        source_frames=max(0, min(300, _int_val(get("Burst Frames", 0), 0))),
        close_floor=1 if close_floor else 0,
        has_custom_emitter=0,
        has_curve_guide=has_curve,
        curve_flow_speed=c_flow,
        curve_suction=c_suct,
        curve_radius=c_radius,
        curve_swirl=c_swirl,
        curve_travel_speed=c_travel,
        emit_along_curve=1 if emit_along else 0,
        auto_curve_start=auto_c_start,
        flame_height=max(0.15, min(4.0, _float_val(get("Flame Height", 1.0), 1.0))),
        flame_taper=max(-1.0, min(1.5, _float_val(get("Flame Taper", 0.35), 0.35))),
        flame_spread=max(-1.0, min(2.0, _float_val(get("Flame Spread", 0.0), 0.0))),
        axis_swirl=max(-10.0, min(10.0, _float_val(get("Axis Swirl", 0.0), 0.0))),
        flame_curl_detail=max(0.1, min(4.0, _float_val(get("Flame Curl Detail", 1.0), 1.0))),
        flame_sharpness=max(0.25, min(3.0, _float_val(get("Flame Sharpness", 1.0), 1.0))),
        volume_smoothness=max(0.0, min(1.0, _float_val(get("Volume Smoothness", 0.14), 0.14))),
        air_drag=max(0.0, min(5.0, _float_val(get("Air Drag", 0.35), 0.35))),
        thermal_diffusion=max(0.0, min(1.0, _float_val(get("Thermal Diffusion", 0.22), 0.22))),
        fire_spread=fire_spread,
        ignition_temp=max(350.0, min(1800.0, _float_val(get("Ignition Temp", 580.0), 580.0))),
        pulse_interval=max(0, min(300, _int_val(get("Pulse Interval", 0), 0))),
        has_solid_velocity=0,
        mesh_vel_mult=mesh_vel_mult,
        advection_mode=max(0, min(3, _int_val(get("Advection Mode", 1), 1))),
        combustion_mode=max(0, min(2, _int_val(get("Combustion Mode", 0), 0))),
        wavelet_detail=max(0.0, min(4.0, _float_val(get("Wavelet Detail", 0.8), 0.8))),
        baroclinic_strength=max(0.0, min(4.0, _float_val(get("Baroclinic Torque", 1.0), 1.0))),
        oxygen_rate=max(0.1, min(3.0, _float_val(get("Oxygen Rate", 1.0), 1.0))),
        boundary_flags=0,
        sparse_tiles=1 if bool(get("Sparse Active Tiles", True)) else 0,
        enable_dual_rest=1 if bool(get("Dual-Rest Flow", True)) else 0,
        upres_factor=2 if bool(get("Upres 2x", False)) else 1,
        radiative_heat=max(0.0, min(2.0, _float_val(get("Radiative Heat", 0.25), 0.25))),
        premixed_blue=max(0.0, min(2.0, _float_val(get("Premixed Blue Base", 0.35), 0.35))),
        puffing_strength=max(0.0, min(2.0, _float_val(get("Fire Puffing", 0.35), 0.35))),
    )
    mesh_sig = (
        int(custom_shape),
        _obj_topo_sig(emit_objs),
        _obj_topo_sig(col_objs),
    )
    return _StepBundle(
        dx=dx,
        grid_padding=grid_padding,
        max_grid_extent=max_grid_extent,
        close_floor=close_floor,
        floor_z=floor_z,
        params=params,
        curve_data=curve_data,
        curve_hash=curve_hash,
        extra_world_bounds=extra_world_bounds,
        c_radius=c_radius,
        surface_fuel=surf_fuel,
        auto_fire_light=auto_fire_light,
        fire_light_strength=fire_light_strength,
        e_world=e_world,
        c_world=c_world,
        emit_objs=emit_objs,
        col_objs=col_objs,
        emit_fallback_obj=emit_fallback,
        col_fallback_obj=col_obj,
        curve_obj=curve_obj,
        custom_shape=custom_shape,
        fire_spread=fire_spread,
        mesh_vel_mult=mesh_vel_mult,
        dt=dt,
        frame_cur=frame_cur,
        frame_start=frame_start,
        base_e_vel=base_e_vel,  # type: ignore[arg-type]
        lookdev_overrides=lookdev_overrides,
        mesh_sig=mesh_sig,
        material_override=mat_ov,
    )


def _round_world_bbox(
    bb: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if bb is None:
        return None
    return (
        (round(bb[0][0], 4), round(bb[0][1], 4), round(bb[0][2], 4)),
        (round(bb[1][0], 4), round(bb[1][1], 4), round(bb[1][2], 4)),
    )


def _cache_signature(
    solver_node: "PyroSmokeFireSolverNode",
    sd: _StepBundle,
) -> Tuple[Any, ...]:
    params = sd.params
    ev_sig = sd.base_e_vel
    return (
        "DOMAINLESS_V1",
        getattr(solver_node, "preset", "CUSTOM"),
        getattr(solver_node, "shape_mode", "AUTO"),
        int(sd.frame_start),
        round(sd.dx, 5),
        int(sd.grid_padding),
        int(sd.max_grid_extent),
        int(sd.close_floor),
        round(sd.floor_z, 4),
        _round_world_bbox(sd.e_world),
        _round_world_bbox(sd.c_world),
        sd.mesh_sig,
        round(sd.surface_fuel, 3),
        round(params.dt, 5),
        round(params.buoyancy, 4),
        round(params.smoke_gravity, 4),
        round(params.vorticity, 4),
        round(params.turbulence, 4),
        round(params.fuel_rate, 4),
        round(params.burn_rate, 4),
        round(params.flame_temp, 2),
        round(params.smoke_density, 4),
        round(params.dissipation, 5),
        round(params.cooling, 5),
        round(ev_sig[0], 4),
        round(ev_sig[1], 4),
        round(ev_sig[2], 4),
        int(params.pressure_iters),
        int(params.emit_shape),
        int(params.col_shape),
        round(params.cooling_shrinkage, 4),
        round(params.wind_vx, 4),
        round(params.wind_vy, 4),
        round(params.wind_vz, 4),
        round(params.wind_noise_scale, 4),
        round(params.disturbance, 4),
        round(params.advection_reflection, 4),
        round(params.shredding, 4),
        round(params.flame_expansion, 4),
        round(params.viscosity, 4),
        int(params.source_frames),
        int(params.has_curve_guide),
        round(params.curve_flow_speed, 4),
        round(params.curve_suction, 4),
        round(params.curve_radius, 4),
        round(params.curve_swirl, 4),
        round(params.curve_travel_speed, 4),
        int(params.emit_along_curve),
        int(params.auto_curve_start),
        round(params.flame_height, 4),
        round(params.flame_taper, 4),
        round(params.flame_spread, 4),
        round(params.axis_swirl, 4),
        round(params.flame_curl_detail, 4),
        round(params.flame_sharpness, 4),
        round(params.volume_smoothness, 4),
        round(params.air_drag, 4),
        round(params.thermal_diffusion, 4),
        round(params.fire_spread, 4),
        round(params.ignition_temp, 2),
        int(params.pulse_interval),
        round(params.mesh_vel_mult, 4),
        int(params.advection_mode),
        int(params.combustion_mode),
        round(params.wavelet_detail, 4),
        round(params.baroclinic_strength, 4),
        round(params.oxygen_rate, 4),
        int(params.sparse_tiles),
        int(params.enable_dual_rest),
        round(params.radiative_heat, 4),
        round(params.premixed_blue, 4),
        round(params.puffing_strength, 4),
        int(sd.curve_hash),
    )


def _apply_grid_bounds_and_upload_masks(
    eng: ns.VoxelSmokeFireEngine,
    sd: _StepBundle,
    uid: str,
    frame_cur: int,
    start_f: int,
    did_reset: bool = False,
    grid_changed: bool = False,
) -> Tuple[float, float, float]:
    """Re-express world emitter/collider/curve bounds in the current dynamic grid and upload masks."""
    nx, ny, nz = eng.nx, eng.ny, eng.nz
    dx = sd.dx
    eff_dom_min_world = eng.world_min(dx)
    floor_vz = int(round(sd.floor_z / max(1e-5, dx)))
    eng.set_world_floor(sd.close_floor, floor_vz)

    bound_res = _recompute_masks_and_bounds(
        emit_objs=sd.emit_objs,
        col_objs=sd.col_objs,
        emit_fallback_obj=sd.emit_fallback_obj,
        col_fallback_obj=sd.col_fallback_obj,
        e_world=sd.e_world,
        c_world=sd.c_world,
        curve_obj=sd.curve_obj,
        c_radius=sd.c_radius,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx,
        dom_min=eff_dom_min_world,
        custom_shape=sd.custom_shape,
        fire_spread=sd.fire_spread,
        mesh_vel_mult=sd.mesh_vel_mult,
        uid=uid,
        frame_cur=frame_cur,
        dt=sd.dt,
        precomputed_curve_data=sd.curve_data,
    )
    for k in range(3):
        sd.params.emit_min[k] = float(bound_res["e_min"][k])
        sd.params.emit_max[k] = float(bound_res["e_max"][k])
        sd.params.col_min[k] = float(bound_res["c_min"][k])
        sd.params.col_max[k] = float(bound_res["c_max"][k])
    sd.params.has_collider = int(bound_res["has_col"])
    sd.params.has_custom_emitter = 1 if bound_res["emit_mask"] is not None else 0
    sd.params.has_solid_velocity = 1 if bound_res["solid_vel_data"] is not None else 0

    dom_sig_c = (
        sd.curve_hash,
        round(eff_dom_min_world[0], 4),
        round(eff_dom_min_world[1], 4),
        round(eff_dom_min_world[2], 4),
        nx,
        ny,
        nz,
        round(dx, 5),
    )
    c_combined_hash = _stable_bytes_hash(dom_sig_c) if sd.curve_data is not None else 0
    prev_hashes = _MASK_LAST_HASH.get(uid, (0, 0, 0, 0, 0))
    if len(prev_hashes) < 5:
        prev_hashes = (0, 0, 0, 0, 0)

    col_mask = bound_res["col_mask"]
    emit_mask = bound_res["emit_mask"]
    burn_mask = bound_res["burn_mask"]
    solid_vel_data = bound_res["solid_vel_data"]
    solid_hash = int(bound_res["solid_hash"])
    emit_hash = int(bound_res["emit_hash"])
    burn_hash = int(bound_res["burn_hash"])
    svel_hash = int(bound_res["svel_hash"])

    if col_mask is not None and (grid_changed or did_reset or solid_hash != prev_hashes[0]):
        eng.set_solid_mask(col_mask)
    if emit_mask is not None and (grid_changed or did_reset or emit_hash != prev_hashes[1]):
        eng.set_emitter_mask(emit_mask)
    if sd.curve_data is not None and (grid_changed or did_reset or c_combined_hash != prev_hashes[2]):
        eng.set_curve_guide(sd.curve_data[0], eff_dom_min_world, dx, sd.params.curve_radius, cyclic=sd.curve_data[1])
    elif sd.curve_data is None and (did_reset or prev_hashes[2] != 0):
        eng.set_curve_guide(None, eff_dom_min_world, dx, sd.params.curve_radius, cyclic=False)
    burn_combo_hash = _stable_bytes_hash((burn_hash, round(sd.surface_fuel, 3))) if burn_mask is not None else 0
    if burn_mask is None:
        if did_reset or prev_hashes[3] != 0:
            eng.set_burnable_mask(None, sd.surface_fuel)
    elif did_reset or frame_cur <= start_f or grid_changed or burn_combo_hash != prev_hashes[3]:
        eng.set_burnable_mask(burn_mask, sd.surface_fuel)
    if solid_vel_data is not None and (grid_changed or did_reset or svel_hash != prev_hashes[4]):
        eng.set_solid_velocity(solid_vel_data[0], solid_vel_data[1], solid_vel_data[2])

    cur_hashes = (solid_hash, emit_hash, c_combined_hash, burn_combo_hash, svel_hash)
    if cur_hashes != prev_hashes or grid_changed or did_reset:
        _MASK_LAST_HASH[uid] = cur_hashes
    return eff_dom_min_world


def _remove_auto_fire_light(uid: str) -> None:
    if not uid:
        return
    lname = f"PG_FireLight_{uid}"
    obj = bpy.data.objects.get(lname)
    if obj is not None and obj.type == "LIGHT":
        ld = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if ld is not None and ld.users == 0:
            bpy.data.lights.remove(ld)


def _sync_auto_fire_light(
    uid: str,
    scene: bpy.types.Scene,
    enabled: bool,
    strength: float,
    dom_min_world: Tuple[float, float, float],
    gx: float,
    gy: float,
    gz: float,
    dx: float,
    light_info: Tuple[float, float, float, float],
) -> None:
    if not enabled or light_info[3] <= 1e-4 or strength <= 1e-4:
        _remove_auto_fire_light(uid)
        return
    lname = f"PG_FireLight_{uid}"
    obj = bpy.data.objects.get(lname)
    if obj is not None and obj.type != "LIGHT":
        obj.name = f"{lname}_stale_{uuid.uuid4().hex[:6]}"
        obj = None
    if obj is None:
        ld = bpy.data.lights.new(name=lname, type="POINT")
        obj = bpy.data.objects.new(name=lname, object_data=ld)
        scene.collection.objects.link(obj)
    obj.location = (
        dom_min_world[0] + light_info[0] * gx,
        dom_min_world[1] + light_info[1] * gy,
        dom_min_world[2] + light_info[2] * gz,
    )
    ld = obj.data
    ld.color = (1.0, 0.44, 0.12)
    ld.energy = max(0.0, light_info[3] * strength)
    ld.shadow_soft_size = max(0.16, min(1.0, dx * 4.5))
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = not gv.is_gpu_viewport_active()


def _get_rgba_scratch(uid: str, eff_verts: int) -> np.ndarray:
    """Return reusable aligned float32 RGBA scratch buffer sized at least (eff_verts * 4)."""
    need_f = max(16384, int(eff_verts) * 4)
    arr = _RGBA_POOL_SCRATCH.get(uid)
    if arr is None or arr.size < need_f:
        arr = np.zeros((need_f,), dtype=np.float32)
        _RGBA_POOL_SCRATCH[uid] = arr
    return arr


def _read_lookdev_dict(
    solver_node: "PyroSmokeFireSolverNode",
    lk_ov: Dict[str, Any],
) -> Dict[str, Any]:
    """Gather effective look-dev parameters merging wrapper overrides and node properties."""
    def _num(key: str, default: float) -> float:
        v = lk_ov.get(key)
        return float(default if v is None else v)

    def _tint(key: str, default: Tuple[float, float, float]) -> Tuple[float, float, float]:
        v = lk_ov.get(key)
        if v is None or not hasattr(v, "__len__") or len(v) < 3:
            return default
        return (float(v[0]), float(v[1]), float(v[2]))

    return {
        "style": str(lk_ov.get("flame_color") or getattr(solver_node, "flame_color", "BLACKBODY")),
        "fire_mult": _num("fire_multiplier", float(solver_node.fire_multiplier)),
        "smoke_mult": _num("smoke_opacity", float(solver_node.smoke_opacity)),
        "temp_shift": _num("fire_temp_shift", float(solver_node.fire_temp_shift)),
        "blackbody_blend": _num("blackbody_blend", float(getattr(solver_node, "blackbody_blend", 0.16))),
        "smoke_tint": _tint("smoke_tint", tuple(solver_node.smoke_tint)),
        "shadow_tint": _tint("shadow_tint", tuple(getattr(solver_node, "shadow_tint", (0.34, 0.34, 0.38)))),
        "anisotropy": _num("anisotropy", float(getattr(solver_node, "anisotropy", 0.28))),
        "detail_scale": _num("pyro_detail_scale", float(getattr(solver_node, "pyro_detail_scale", 1.0))),
    }


def _step_gpu_direct_path(
    uid: str,
    sub: bpy.types.NodeTree,
    host_obj: bpy.types.Object,
    eng: ns.VoxelSmokeFireEngine,
    sd_base: _StepBundle,
    lk: Dict[str, Any],
    eff_dom_min_world: Tuple[float, float, float],
    dx: float,
    nx: int,
    ny: int,
    nz: int,
    upres_2x: bool,
    cached_sub_f32: Optional[np.ndarray],
    parts_norm: np.ndarray,
    pvels_norm: np.ndarray,
    ptemps_norm: np.ndarray,
    light_info: Tuple[float, float, float, float],
    enable_cache: bool,
    disk_cache: bool,
    steps: int,
    frame: int,
    sig: Tuple[Any, ...],
    spark_size: float,
    spark_streak: float,
    active_bbox: Optional[Tuple[int, int, int, int, int, int]] = None,
) -> bool:
    """Fast real-time viewport path: stream active bbox RGBA directly to Vulkan/OpenGL and skip GN VDB rebuild."""
    cur_bbox = active_bbox if active_bbox is not None else eng.last_bbox
    x0, y0, z0, x1, y1, z1 = cur_bbox
    bx, by, bz = max(0, x1 - x0), max(0, y1 - y0), max(0, z1 - z0)
    non_empty = bx > 0 and by > 0 and bz > 0

    if non_empty:
        eff_upres = bool(upres_2x) and (gv.get_viewport_mode() == gv.VIEWPORT_MODE_QUALITY)
        eff_bx, eff_by, eff_bz = (bx * 2, by * 2, bz * 2) if eff_upres else (bx, by, bz)
        eff_verts = eff_bx * eff_by * eff_bz
        rgba_pool = _get_rgba_scratch(uid, eff_verts)

        if cached_sub_f32 is not None:
            nat_n3 = bx * by * bz * 3
            if cached_sub_f32.size < nat_n3:
                non_empty = False
            elif eff_upres:
                if (eng.nx, eng.ny, eng.nz) != (nx, ny, nz):
                    eng.resize_if_needed(nx, ny, nz)
                    eng.last_frame = -1
                dft_pool = _DFT_POOL_SCRATCH.get(uid)
                if dft_pool is None or dft_pool.size < eff_verts * 3:
                    dft_pool = np.zeros((max(8192, eff_verts * 3),), dtype=np.float32)
                    _DFT_POOL_SCRATCH[uid] = dft_pool
                packed_full = eng.get_packed_dft()
                packed_full.fill(0.0)
                view = packed_full.reshape(nx, ny, nz, 3)
                view[x0:x1, y0:y1, z0:z1, :] = cached_sub_f32[:nat_n3].reshape(bx, by, bz, 3)
                eng.last_frame = -1
                eng.pack_active_bbox_upres2x(
                    cur_bbox,
                    dft_pool[: eff_verts * 3],
                    out_rest2x=None,
                    pack_rest=False,
                    wavelet_strength=sd_base.params.wavelet_detail,
                )
                src_zyx = np.transpose(
                    dft_pool[: eff_verts * 3].reshape(eff_bx, eff_by, eff_bz, 3),
                    (2, 1, 0, 3),
                )
            else:
                src_zyx = np.transpose(
                    cached_sub_f32[:nat_n3].reshape(bx, by, bz, 3),
                    (2, 1, 0, 3),
                )
            if non_empty:
                rgba_view = rgba_pool[: eff_verts * 4].reshape(eff_bz, eff_by, eff_bx, 4)
                rgba_view[..., 0:3] = src_zyx
                rgba_view[..., 3] = 0.0
        else:
            eff_bx, eff_by, eff_bz = eng.pack_active_bbox_rgba(
                cur_bbox,
                rgba_pool,
                upres_2x=eff_upres,
                wavelet_strength=sd_base.params.wavelet_detail,
            )
            eff_verts = eff_bx * eff_by * eff_bz
            rgba_view = rgba_pool[: eff_verts * 4].reshape(eff_bz, eff_by, eff_bx, 4)
            if enable_cache and steps > 0:
                nat_n3 = bx * by * bz * 3
                c_sub = _CACHE_SUB_SCRATCH.get(uid)
                if c_sub is None or c_sub.size < nat_n3:
                    c_sub = np.empty((nat_n3,), dtype=np.float32)
                    _CACHE_SUB_SCRATCH[uid] = c_sub
                eng.pack_active_bbox(cur_bbox, c_sub[:nat_n3], out_rest=None, pack_rest=False)
                sc.GLOBAL_SIM_CACHE.put_compact(
                    uid,
                    frame,
                    sig,
                    nx,
                    ny,
                    nz,
                    cur_bbox,
                    c_sub[:nat_n3],
                    particles=parts_norm,
                    particle_vels=pvels_norm,
                    particle_temps=ptemps_norm,
                    dom_shift=tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                    light_info=light_info,
                    write_disk=disk_cache,
                )

    if non_empty:
        bmin_w = (eff_dom_min_world[0] + x0 * dx, eff_dom_min_world[1] + y0 * dx, eff_dom_min_world[2] + z0 * dx)
        bmax_w = (eff_dom_min_world[0] + x1 * dx, eff_dom_min_world[1] + y1 * dx, eff_dom_min_world[2] + z1 * dx)
        gx_tot, gy_tot, gz_tot = nx * dx, ny * dx, nz * dx
        fl_pos_w = (
            eff_dom_min_world[0] + light_info[0] * gx_tot,
            eff_dom_min_world[1] + light_info[1] * gy_tot,
            eff_dom_min_world[2] + light_info[2] * gz_tot,
        )
        fl_str = max(0.35 if sd_base.params.fuel_rate > 0.01 else 0.0, light_info[3] * max(0.5, sd_base.fire_light_strength / 120.0))

        p_cnt = min(512, int(parts_norm.shape[0])) if parts_norm.ndim == 2 else 0
        parts_world = None
        if p_cnt > 0:
            g_span = np.array((gx_tot, gy_tot, gz_tot), dtype=np.float32)
            parts_world = np.array(eff_dom_min_world, dtype=np.float32) + parts_norm[:p_cnt] * g_span

        gv.update_solver_volume(
            uid,
            bmin_w,
            bmax_w,
            (eff_bx, eff_by, eff_bz),
            rgba_view,
            flame_style=lk["style"],
            fire_mult=lk["fire_mult"],
            smoke_mult=lk["smoke_mult"],
            temp_shift=lk["temp_shift"],
            blackbody_blend=lk["blackbody_blend"],
            anisotropy=lk["anisotropy"],
            detail_scale=lk["detail_scale"],
            blue_base=sd_base.params.premixed_blue,
            smoke_tint=lk["smoke_tint"],
            shadow_tint=lk["shadow_tint"],
            fire_light_pos=fl_pos_w,
            fire_light_strength=fl_str,
            time_offset=float(frame) * 0.045,
            parts_world=parts_world,
            pvels=pvels_norm[:p_cnt] if p_cnt > 0 else None,
            ptemps=ptemps_norm[:p_cnt] if p_cnt > 0 else None,
            spark_size=spark_size,
            spark_streak=spark_streak,
        )
    else:
        if enable_cache and cached_sub_f32 is None and steps > 0:
            sc.GLOBAL_SIM_CACHE.put_compact(
                uid,
                frame,
                sig,
                nx,
                ny,
                nz,
                cur_bbox,
                np.empty((0,), dtype=np.float32),
                particles=parts_norm,
                particle_vels=pvels_norm,
                particle_temps=ptemps_norm,
                dom_shift=tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                light_info=light_info,
                write_disk=disk_cache,
            )
        gv.set_solver_visible(uid, False)

    # Disable GN OpenVDB geometry ONCE via vertex 4 of Meta mesh; skip per-frame mesh tags during GPU playback!
    was_gn_active = _LAST_GN_ACTIVE.get(uid)
    if was_gn_active is not False:
        ox_s, oy_s, oz_s = eng.dom_offset_voxels
        host_loc = tuple(float(v) for v in _resolve_world_matrix(host_obj).translation)
        dom_min = (eff_dom_min_world[0] - host_loc[0], eff_dom_min_world[1] - host_loc[1], eff_dom_min_world[2] - host_loc[2])
        bmin_l = (dom_min[0] + x0 * dx, dom_min[1] + y0 * dx, dom_min[2] + z0 * dx) if non_empty else dom_min
        bmax_l = (dom_min[0] + x1 * dx, dom_min[1] + y1 * dx, dom_min[2] + z1 * dx) if non_empty else (
            dom_min[0] + dx,
            dom_min[1] + dx,
            dom_min[2] + dx,
        )
        meta_state = (bmin_l, bmax_l, bx if non_empty else 1, by if non_empty else 1, bz if non_empty else 1, ox_s * dx, oy_s * dx, oz_s * dx)
        meta_obj, meta_mesh, meta_arr = _get_or_create_meta_buffer(uid)
        meta_info = sub.nodes.get("PG_MetaObjInfo")
        if meta_info is not None and meta_info.inputs["Object"].default_value != meta_obj:
            meta_info.inputs["Object"].default_value = meta_obj
        _LAST_CGT[uid] = meta_state
        meta_arr[0], meta_arr[1], meta_arr[2] = meta_state[0]
        meta_arr[3], meta_arr[4], meta_arr[5] = meta_state[1]
        meta_arr[6], meta_arr[7], meta_arr[8] = float(meta_state[2]), float(meta_state[3]), float(meta_state[4])
        meta_arr[9], meta_arr[10], meta_arr[11] = float(meta_state[5]), float(meta_state[6]), float(meta_state[7])
        meta_arr[12], meta_arr[13], meta_arr[14] = 0.0, 0.0, 0.0
        meta_mesh.attributes["position"].data.foreach_set("vector", meta_arr)
        meta_mesh.update_tag()
        meta_obj.update_tag()
        host_obj.update_tag()
        _LAST_GN_ACTIVE[uid] = False
    return False


def step_solver_node(
    solver_node: "PyroSmokeFireSolverNode",
    host_obj: bpy.types.Object,
    scene: bpy.types.Scene,
    mod: Optional[bpy.types.Modifier] = None,
    top_tree: Optional[bpy.types.NodeTree] = None,
    wrapper_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...] = (),
) -> bool:
    """Advance or restore cached domain-less solver engine to scene.frame_current and update GPU viewport or GN buffers."""
    sub = _ensure_internal_tree(solver_node)
    if solver_node.node_tree != sub:
        solver_node.node_tree = sub
    uid = solver_node.solver_uid

    link_maps: Dict[int, Dict[int, List[Any]]] = {}
    iface_map = _build_iface_input_map(top_tree)
    enable_cache = bool(
        _resolve_socket_value(
            solver_node, "Enable Cache", wrapper_stack, mod, top_tree, iface_map=iface_map, link_maps=link_maps
        )
    )
    disk_cache = bool(
        _resolve_socket_value(
            solver_node, "Disk Cache", wrapper_stack, mod, top_tree, iface_map=iface_map, link_maps=link_maps
        )
    )

    sd_base = _build_solver_params(
        solver_node,
        host_obj,
        scene,
        mod,
        top_tree,
        wrapper_stack,
        iface_map=iface_map,
        link_maps=link_maps,
    )
    dx = sd_base.dx
    upres_2x = sd_base.params.upres_factor == 2

    frame = int(scene.frame_current)
    start_f = int(scene.frame_start)
    sig = _cache_signature(solver_node, sd_base)

    cached_hit = None
    if enable_cache and uid not in _BYPASS_CACHE_UIDS:
        cached_hit = sc.GLOBAL_SIM_CACHE.restore_domainless(uid, frame, sig, allow_disk=disk_cache)

    parts_norm: np.ndarray
    pvels_norm: np.ndarray
    ptemps_norm: np.ndarray
    light_info: Tuple[float, float, float, float]
    eff_dom_min_world: Tuple[float, float, float]
    cached_sub_f32: Optional[np.ndarray] = None
    catchup_truncated = False
    active_bbox: Tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)

    if cached_hit is not None:
        steps = 0
        (nx, ny, nz), active_bbox, cached_sub_f32, parts_norm, pvels_norm, ptemps_norm, restored_origin, light_info = cached_hit
        eng = _get_engine(uid, nx, ny, nz)
        eng.last_bbox = active_bbox
        # Invalidate live continuity so the next uncached step won't evolve from stale/overwritten fields
        eng.last_frame = -1
        eng.set_origin(*restored_origin)
        eff_dom_min_world = eng.world_min(dx)
    else:
        eng = _ENGINES.get(uid)
        steps = 0
        did_reset = False
        if eng is None or frame <= start_f:
            did_reset = True
            steps = 1
        elif eng.last_frame < start_f or frame < eng.last_frame or eng.last_frame < frame - 1:
            did_reset = True
            raw_needed = max(1, frame - start_f + 1)
            steps = min(24, raw_needed)
            catchup_truncated = raw_needed > 24
        elif frame > eng.last_frame:
            steps = min(16, frame - eng.last_frame)

        e_wmin, e_wmax = sd_base.e_world if sd_base.e_world is not None else ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        if steps > 0:
            base_f = frame - steps + 1
            for sf in range(base_f, frame + 1):
                is_init_step = did_reset and (sf == base_f)
                em_active = _is_emitter_active(sf, sd_base.params.source_frames, sd_base.params.pulse_interval)
                new_origin, new_dims = ns.plan_domainless_grid(
                    voxel_size=dx,
                    emit_world_min=e_wmin,
                    emit_world_max=e_wmax,
                    current_origin=None if (is_init_step or eng is None) else tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                    current_dims=None if (is_init_step or eng is None) else (eng.nx, eng.ny, eng.nz),
                    active_bbox=None if (is_init_step or eng is None) else eng.last_bbox,
                    extra_world_bounds=sd_base.extra_world_bounds,
                    padding_voxels=sd_base.grid_padding,
                    max_extent=sd_base.max_grid_extent,
                    floor_enabled=sd_base.close_floor,
                    floor_world_z=sd_base.floor_z,
                    anchor_emitter=em_active,
                )
                grid_changed = False
                if is_init_step or eng is None:
                    eng = _get_engine(uid, new_dims[0], new_dims[1], new_dims[2])
                    eng.reset()
                    eng.set_origin(*new_origin)
                    grid_changed = True
                elif new_origin != tuple(eng.dom_offset_voxels) or new_dims != (eng.nx, eng.ny, eng.nz):
                    shift = (
                        new_origin[0] - eng.dom_offset_voxels[0],
                        new_origin[1] - eng.dom_offset_voxels[1],
                        new_origin[2] - eng.dom_offset_voxels[2],
                    )
                    eng.reframe(new_dims[0], new_dims[1], new_dims[2], shift[0], shift[1], shift[2])
                    grid_changed = True

                eff_dom_min_world = _apply_grid_bounds_and_upload_masks(
                    eng,
                    sd_base,
                    uid,
                    sf,
                    start_f,
                    did_reset=is_init_step,
                    grid_changed=grid_changed,
                )
                sd_base.params.frame_index = sf
                eng.step(sd_base.params)
        else:
            assert eng is not None
            eff_dom_min_world = eng.world_min(dx)

        assert eng is not None
        nx, ny, nz = eng.nx, eng.ny, eng.nz
        active_bbox = eng.last_bbox
        parts_norm = eng.get_particles()
        pvels_norm = eng.get_particle_velocities()
        ptemps_norm = eng.get_particle_temps()
        light_info = eng.get_flame_light_info()

    host_loc = tuple(float(v) for v in _resolve_world_matrix(host_obj).translation)
    dom_min = (eff_dom_min_world[0] - host_loc[0], eff_dom_min_world[1] - host_loc[1], eff_dom_min_world[2] - host_loc[2])
    gx_tot, gy_tot, gz_tot = nx * dx, ny * dx, nz * dx
    _sync_auto_fire_light(
        uid,
        scene,
        sd_base.auto_fire_light,
        sd_base.fire_light_strength,
        eff_dom_min_world,
        gx_tot,
        gy_tot,
        gz_tot,
        dx,
        light_info,
    )

    lk_ov = sd_base.lookdev_overrides
    lk = _read_lookdev_dict(solver_node, lk_ov)
    use_gpu_direct = gv.is_gpu_viewport_active()
    allow_cache_write = enable_cache and (not catchup_truncated)

    if use_gpu_direct:
        spark_sz = 0.005
        spark_st = 2.2
        if mod is not None and top_tree is not None:
            if "Spark Size" in iface_map:
                spark_sz = _float_val(_read_mod_input(mod, top_tree, "Spark Size", 0.005, iface_map=iface_map), 0.005)
            if "Spark Streak" in iface_map:
                spark_st = _float_val(_read_mod_input(mod, top_tree, "Spark Streak", 2.2, iface_map=iface_map), 2.2)
        return _step_gpu_direct_path(
            uid,
            sub,
            host_obj,
            eng,
            sd_base,
            lk,
            eff_dom_min_world,
            dx,
            nx,
            ny,
            nz,
            upres_2x,
            cached_sub_f32,
            parts_norm,
            pvels_norm,
            ptemps_norm,
            light_info,
            allow_cache_write,
            disk_cache,
            steps,
            frame,
            sig,
            spark_sz,
            spark_st,
            active_bbox=active_bbox,
        )

    gv.set_solver_visible(uid, False)
    mat_cur = sd_base.material_override
    if mat_cur is None:
        mat_cur = _resolve_socket_value(
            solver_node, "Material", wrapper_stack, mod, top_tree, iface_map=iface_map, link_maps=link_maps
        )
    if lk_ov.get("flame_color"):
        style_m = sb.get_or_create_pyro_material(style=str(lk_ov["flame_color"]))
        if not isinstance(mat_cur, bpy.types.Material) or mat_cur.name.startswith("PG_Pyro_"):
            mat_cur = style_m
    if isinstance(mat_cur, bpy.types.Material):
        sb.update_pyro_lookdev(
            lk["fire_mult"],
            lk["smoke_mult"],
            mat_cur,
            temp_shift=lk["temp_shift"],
            smoke_tint=lk["smoke_tint"],
            blackbody_blend=lk["blackbody_blend"],
            shadow_tint=lk["shadow_tint"],
            anisotropy=lk["anisotropy"],
            pyro_detail_scale=lk["detail_scale"],
        )

    x0, y0, z0, x1, y1, z1 = active_bbox
    bx, by, bz = max(0, x1 - x0), max(0, y1 - y0), max(0, z1 - z0)
    non_empty = bx > 0 and by > 0 and bz > 0
    if non_empty:
        eff_bx, eff_by, eff_bz = (bx * 2, by * 2, bz * 2) if upres_2x else (bx, by, bz)
        eff_verts = eff_bx * eff_by * eff_bz
    else:
        eff_bx, eff_by, eff_bz = 1, 1, 1
        eff_verts = 1
    eff_n3 = eff_verts * 3

    buf_obj, buf_mesh, dft_pool = _get_or_create_pooled_buffer(
        uid, ".PG_SF_BufM_", ".PG_SF_BufO_", eff_verts, _DFT_POOL_SCRATCH
    )
    obj_info = sub.nodes.get("PG_ObjInfo")
    if obj_info is not None and obj_info.inputs["Object"].default_value != buf_obj:
        obj_info.inputs["Object"].default_value = buf_obj

    use_rest = bool(sd_base.params.enable_dual_rest)
    if non_empty:
        if cached_sub_f32 is not None:
            nat_n3 = bx * by * bz * 3
            if cached_sub_f32.size < nat_n3:
                non_empty = False
            elif upres_2x:
                packed_full = eng.get_packed_dft()
                packed_full.fill(0.0)
                view = packed_full.reshape(nx, ny, nz, 3)
                view[x0:x1, y0:y1, z0:z1, :] = cached_sub_f32[:nat_n3].reshape(bx, by, bz, 3)
                eng.last_frame = -1
                eng.pack_active_bbox_upres2x(
                    active_bbox,
                    dft_pool[:eff_n3],
                    out_rest2x=None,
                    pack_rest=False,
                    wavelet_strength=sd_base.params.wavelet_detail,
                )
            else:
                dft_pool[:eff_n3] = cached_sub_f32[:eff_n3]
            if use_rest and non_empty:
                rest_obj, rest_mesh, rest_pool = _get_or_create_pooled_buffer(
                    uid, ".PG_SF_RestM_", ".PG_SF_RestO_", eff_verts, _REST_POOL_SCRATCH
                )
                rest_info = sub.nodes.get("PG_RestObjInfo")
                if rest_info is not None and rest_info.inputs["Object"].default_value != rest_obj:
                    rest_info.inputs["Object"].default_value = rest_obj
                if not _REST_ZEROED.get(uid, False):
                    rest_pool.fill(0.0)
                    rest_mesh.attributes["position"].data.foreach_set("vector", rest_pool)
                    rest_mesh.update_tag()
                    rest_obj.update_tag()
                    _REST_ZEROED[uid] = True
        else:
            rest_arg: Optional[np.ndarray] = None
            if use_rest:
                rest_obj, rest_mesh, rest_pool = _get_or_create_pooled_buffer(
                    uid, ".PG_SF_RestM_", ".PG_SF_RestO_", eff_verts, _REST_POOL_SCRATCH
                )
                rest_info = sub.nodes.get("PG_RestObjInfo")
                if rest_info is not None and rest_info.inputs["Object"].default_value != rest_obj:
                    rest_info.inputs["Object"].default_value = rest_obj
                rest_arg = rest_pool[:eff_n3]
            if upres_2x:
                eng.pack_active_bbox_upres2x(
                    active_bbox,
                    dft_pool[:eff_n3],
                    out_rest2x=rest_arg,
                    pack_rest=use_rest,
                    wavelet_strength=sd_base.params.wavelet_detail,
                )
                if allow_cache_write and steps > 0:
                    nat_n3 = bx * by * bz * 3
                    c_sub = _CACHE_SUB_SCRATCH.get(uid)
                    if c_sub is None or c_sub.size < nat_n3:
                        c_sub = np.empty((nat_n3,), dtype=np.float32)
                        _CACHE_SUB_SCRATCH[uid] = c_sub
                    eng.pack_active_bbox(active_bbox, c_sub[:nat_n3], out_rest=None, pack_rest=False)
                    sc.GLOBAL_SIM_CACHE.put_compact(
                        uid,
                        frame,
                        sig,
                        nx,
                        ny,
                        nz,
                        active_bbox,
                        c_sub[:nat_n3],
                        particles=parts_norm,
                        particle_vels=pvels_norm,
                        particle_temps=ptemps_norm,
                        dom_shift=tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                        light_info=light_info,
                        write_disk=disk_cache,
                    )
            else:
                eng.pack_active_bbox(
                    active_bbox,
                    dft_pool[:eff_n3],
                    out_rest=rest_arg,
                    pack_rest=use_rest,
                )
                if allow_cache_write and steps > 0:
                    sc.GLOBAL_SIM_CACHE.put_compact(
                        uid,
                        frame,
                        sig,
                        nx,
                        ny,
                        nz,
                        active_bbox,
                        dft_pool[:eff_n3],
                        particles=parts_norm,
                        particle_vels=pvels_norm,
                        particle_temps=ptemps_norm,
                        dom_shift=tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                        light_info=light_info,
                        write_disk=disk_cache,
                    )
            if use_rest:
                rest_mesh.attributes["position"].data.foreach_set("vector", rest_pool)
                rest_mesh.update_tag()
                rest_obj.update_tag()
                _REST_ZEROED[uid] = False
    else:
        dft_pool[:3] = 0.0
        if allow_cache_write and cached_sub_f32 is None and steps > 0:
            sc.GLOBAL_SIM_CACHE.put_compact(
                uid,
                frame,
                sig,
                nx,
                ny,
                nz,
                active_bbox,
                dft_pool[:0],
                particles=parts_norm,
                particle_vels=pvels_norm,
                particle_temps=ptemps_norm,
                dom_shift=tuple(eng.dom_offset_voxels),  # type: ignore[arg-type]
                light_info=light_info,
                write_disk=disk_cache,
            )

    buf_mesh.attributes["position"].data.foreach_set("vector", dft_pool)

    p_cnt = min(512, int(parts_norm.shape[0])) if parts_norm.ndim == 2 else 0
    if p_cnt > 0 or _LAST_PRT_CNT.get(uid, -1) != 0:
        prt_obj, prt_mesh = _get_or_create_particle_buffer(uid, 512)
        prt_info = sub.nodes.get("PG_PrtObjInfo")
        if prt_info is not None and prt_info.inputs["Object"].default_value != prt_obj:
            prt_info.inputs["Object"].default_value = prt_obj
        prt_cmp = sub.nodes.get("PG_PrtCount")
        if prt_cmp is not None:
            cmp_a = _get_compare_input(prt_cmp, "A", "INT")
            cmp_b = _get_compare_input(prt_cmp, "B", "INT")
            if cmp_a is not None and not cmp_a.is_linked:
                idx_node = next((n for n in sub.nodes if n.bl_idname == "GeometryNodeInputIndex"), None)
                if idx_node is None:
                    idx_node = sub.nodes.new("GeometryNodeInputIndex")
                    idx_node.location = (860, -640)
                sub.links.new(idx_node.outputs["Index"], cmp_a)
            if cmp_b is not None and int(cmp_b.default_value) != p_cnt:
                cmp_b.default_value = p_cnt
        _LAST_PRT_CNT[uid] = p_cnt
        if p_cnt > 0:
            _PRT_POS_SCRATCH.fill(0.0)
            g_span = np.array((nx * dx, ny * dx, nz * dx), dtype=np.float32)
            d0 = np.array(dom_min, dtype=np.float32)
            _PRT_POS_SCRATCH[:p_cnt] = d0 + parts_norm[:p_cnt] * g_span
            prt_mesh.attributes["position"].data.foreach_set("vector", _PRT_POS_SCRATCH.ravel())
            _PRT_VEL_SCRATCH.fill(0.0)
            if pvels_norm.ndim == 2 and pvels_norm.shape[0] >= p_cnt:
                _PRT_VEL_SCRATCH[:p_cnt] = pvels_norm[:p_cnt]
            vel_attr = prt_mesh.attributes.get("pg_vel") or prt_mesh.attributes.new("pg_vel", "FLOAT_VECTOR", "POINT")
            vel_attr.data.foreach_set("vector", _PRT_VEL_SCRATCH.ravel())
            _PRT_TEMP_SCRATCH.fill(0.5)
            if ptemps_norm.size >= p_cnt:
                _PRT_TEMP_SCRATCH[:p_cnt] = ptemps_norm[:p_cnt]
            tmp_attr = prt_mesh.attributes.get("pg_temp") or prt_mesh.attributes.new("pg_temp", "FLOAT", "POINT")
            tmp_attr.data.foreach_set("value", _PRT_TEMP_SCRATCH)
            prt_mesh.update_tag()
            prt_obj.update_tag()

    meta_obj, meta_mesh, meta_arr = _get_or_create_meta_buffer(uid)
    meta_info = sub.nodes.get("PG_MetaObjInfo")
    if meta_info is not None and meta_info.inputs["Object"].default_value != meta_obj:
        meta_info.inputs["Object"].default_value = meta_obj

    ox_s, oy_s, oz_s = eng.dom_offset_voxels
    if non_empty:
        bmin = (dom_min[0] + x0 * dx, dom_min[1] + y0 * dx, dom_min[2] + z0 * dx)
        bmax = (dom_min[0] + x1 * dx, dom_min[1] + y1 * dx, dom_min[2] + z1 * dx)
        meta_state = (bmin, bmax, eff_bx, eff_by, eff_bz, ox_s * dx, oy_s * dx, oz_s * dx)
    else:
        bmin = dom_min
        bmax = (dom_min[0] + dx, dom_min[1] + dx, dom_min[2] + dx)
        meta_state = (bmin, bmax, 1, 1, 1, ox_s * dx, oy_s * dx, oz_s * dx)

    force_gn_meta = _LAST_GN_ACTIVE.get(uid) is not True
    _LAST_GN_ACTIVE[uid] = True
    if _LAST_CGT.get(uid) != meta_state or force_gn_meta:
        _LAST_CGT[uid] = meta_state
        meta_arr[0], meta_arr[1], meta_arr[2] = meta_state[0]
        meta_arr[3], meta_arr[4], meta_arr[5] = meta_state[1]
        meta_arr[6] = float(meta_state[2])
        meta_arr[7] = float(meta_state[3])
        meta_arr[8] = float(meta_state[4])
        meta_arr[9] = float(meta_state[5])
        meta_arr[10] = float(meta_state[6])
        meta_arr[11] = float(meta_state[7])
        meta_arr[12] = 1.0
        meta_arr[13] = 0.0
        meta_arr[14] = 0.0
        meta_mesh.attributes["position"].data.foreach_set("vector", meta_arr)
        meta_mesh.update_tag()
        meta_obj.update_tag()

    buf_mesh.update_tag()
    buf_obj.update_tag()
    host_obj.update_tag()
    return not use_rest


def _iter_solver_nodes_in_tree(
    nt: bpy.types.NodeTree,
    visited: Optional[set] = None,
    wrapper_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...] = (),
) -> Iterable[Tuple["PyroSmokeFireSolverNode", Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...]]]:
    if nt is None:
        return
    if visited is None:
        visited = set()
    ptr = nt.as_pointer()
    if ptr in visited:
        return
    visited.add(ptr)

    for node in nt.nodes:
        if node.bl_idname == "PyroSmokeFireSolverNode":
            yield node, wrapper_stack
        elif node.bl_idname == "GeometryNodeGroup" and getattr(node, "node_tree", None) is not None:
            yield from _iter_solver_nodes_in_tree(node.node_tree, visited, wrapper_stack + ((node, nt),))


def _tag_all_viewports_redraw() -> None:
    try:
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return
        for win in wm.windows:
            scr = getattr(win, "screen", None)
            if scr is None:
                continue
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def _sync_scene_view_layers(scene: Optional[bpy.types.Scene]) -> None:
    if scene is None:
        return
    for vl in scene.view_layers:
        vl.update()


def _upgrade_saved_lookdev_and_fx() -> None:
    try:
        sb.upgrade_all_pyro_shaders_in_blend()
        from . import sim_group as sg

        sg.upgrade_native_fx_groups_in_blend()
        sb.reset_shader_caches()
    except Exception:
        pass


def _deferred_scene_warmup() -> None:
    try:
        _upgrade_saved_lookdev_and_fx()
        tt.sync_all_blend_tooltips()
        scene = getattr(bpy.context, "scene", None)
        if scene is not None:
            if not _ENGINES:
                _sync_scene_view_layers(scene)
                _on_frame_change_post(scene)
            else:
                _tag_all_viewports_redraw()
    except Exception:
        pass
    return None


@persistent
def _on_frame_change_post(scene: bpy.types.Scene, *_args: Any) -> None:
    if scene is None:
        return
    stepped = False
    needs_mat_time = False
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type != "NODES" or mod.node_group is None:
                continue
            for solver_node, wstack in _iter_solver_nodes_in_tree(mod.node_group):
                try:
                    if step_solver_node(solver_node, obj, scene, mod=mod, top_tree=mod.node_group, wrapper_stack=wstack):
                        needs_mat_time = True
                    stepped = True
                except Exception:
                    _LOG.exception(
                        "Failed stepping Smoke & Fire Solver '%s' on object '%s'",
                        getattr(solver_node, "solver_uid", ""),
                        getattr(obj, "name", ""),
                    )
    if stepped:
        if needs_mat_time:
            sb.update_pyro_material_time(float(scene.frame_current))
        _tag_all_viewports_redraw()


def sync_all_solvers_for_render(scene: Optional[bpy.types.Scene]) -> None:
    """Populate full Geometry Nodes OpenVDB buffers for all solvers immediately before F12 render."""
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is None:
        return
    _upgrade_saved_lookdev_and_fx()
    _on_frame_change_post(scene)
    _sync_scene_view_layers(scene)


def ensure_solvers_ready_for_render(scene: Optional[bpy.types.Scene]) -> None:
    """Ensure every solver has active GN OpenVDB grids ready right before a rendered frame."""
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is None:
        return
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type != "NODES" or mod.node_group is None:
                continue
            for solver_node, _wstack in _iter_solver_nodes_in_tree(mod.node_group):
                uid = getattr(solver_node, "solver_uid", "")
                if _LAST_GN_ACTIVE.get(uid) is not True:
                    sync_all_solvers_for_render(scene)
                    return


def restore_gpu_viewport_if_needed(scene: Optional[bpy.types.Scene]) -> None:
    """Switch back from render GN OpenVDB buffers to real-time GPU Direct viewport after render ends."""
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is None or not gv.is_gpu_viewport_active():
        return
    needs_restore = False
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type != "NODES" or mod.node_group is None:
                continue
            for solver_node, _wstack in _iter_solver_nodes_in_tree(mod.node_group):
                uid = getattr(solver_node, "solver_uid", "")
                if _LAST_GN_ACTIVE.get(uid) is not False:
                    needs_restore = True
                    break
            if needs_restore:
                break
        if needs_restore:
            break
    if needs_restore:
        _on_frame_change_post(scene)
    _tag_all_viewports_redraw()


@persistent
def _on_undo_redo_post(*_args: Any) -> None:
    """Invalidate pointer-keyed and cached metadata after Blender undo/redo."""
    _LAST_CGT.clear()
    _VALIDATED_INTERNAL_TREES.clear()
    _PREV_VERTS.clear()
    _LAST_PRT_CNT.clear()
    _LAST_GN_ACTIVE.clear()
    _MOTION_STATE.clear()
    _MASK_LAST_HASH.clear()
    _REST_ZEROED.clear()
    gv.clear_all_gpu_volumes()
    sb.reset_shader_caches()


@persistent
def _on_load_post(*_args: Any) -> None:
    cleanup_all_engines(remove_lights=False)
    gv.reset_render_state()
    gv.ensure_render_handlers()
    if getattr(bpy.app, "background", False):
        _upgrade_saved_lookdev_and_fx()
        tt.sync_all_blend_tooltips()
        scene = getattr(bpy.context, "scene", None)
        if scene is not None:
            _sync_scene_view_layers(scene)
            _on_frame_change_post(scene)
    elif not bpy.app.timers.is_registered(_deferred_scene_warmup):
        bpy.app.timers.register(_deferred_scene_warmup, first_interval=0.05)


def cleanup_all_engines(remove_lights: bool = True) -> None:
    for uid, eng in list(_ENGINES.items()):
        eng.cleanup()
        if remove_lights:
            _remove_auto_fire_light(uid)
    _ENGINES.clear()
    _LAST_CGT.clear()
    _LAST_PRT_CNT.clear()
    _LAST_GN_ACTIVE.clear()
    _VALIDATED_INTERNAL_TREES.clear()
    _DFT_POOL_SCRATCH.clear()
    _REST_POOL_SCRATCH.clear()
    _META_POOL_SCRATCH.clear()
    _RGBA_POOL_SCRATCH.clear()
    gv.clear_all_gpu_volumes()
    _CACHE_SUB_SCRATCH.clear()
    _REST_ZEROED.clear()
    _MOTION_STATE.clear()
    _MASK_LAST_HASH.clear()
    _PREV_VERTS.clear()
    _VOXEL_MASK_CACHE.clear()
    _CURVE_SAMPLE_CACHE.clear()
    sc.GLOBAL_SIM_CACHE.clear()
    sb.reset_shader_caches()


def _apply_param_to_node_and_modifiers(node: bpy.types.Node, param_name: str, value: Any) -> None:
    sock = node.inputs.get(param_name)
    if sock is None:
        return
    if not sock.is_linked:
        if hasattr(sock, "default_value"):
            sock.default_value = value
        return
    link = sock.links[0]
    if link.from_node.bl_idname != "NodeGroupInput":
        return
    tree = getattr(node, "id_data", None)
    iface_sock = _find_interface_socket(tree, link.from_socket.name, "INPUT") if tree is not None else None
    if iface_sock is None:
        return
    if hasattr(iface_sock, "default_value") and value is not None:
        try:
            iface_sock.default_value = value
        except Exception:
            pass
    from . import sim_group as sg

    for obj in bpy.data.objects:
        for mod in obj.modifiers:
            if mod.type == "NODES" and mod.node_group == tree:
                sg.set_gn_modifier_input(mod, iface_sock.identifier, value, obj)


_SUPPRESS_PRESET_STEP: bool = False


def _on_preset_update(self: "PyroSmokeFireSolverNode", context: Any) -> None:
    global _IN_PRESET_UPDATE
    if _IN_PRESET_UPDATE or getattr(self, "preset", "CUSTOM") == "CUSTOM":
        return
    cfg = EFFECT_PRESETS.get(self.preset)
    if cfg is None:
        return
    _IN_PRESET_UPDATE = True
    try:
        self.shape_mode = "AUTO"
        self.fire_temp_shift = 0.0
        self.smoke_tint = (1.0, 1.0, 1.0)
        for nm, _stype, dval, _mn, _mx in _SOLVER_INPUT_SPECS:
            if nm in _PRESET_BASE_SPECS_IGNORE:
                continue
            val = cfg.get(nm, dval)
            if val is not None:
                _apply_param_to_node_and_modifiers(self, nm, val)
        color_style = cfg.get("color", "BLACKBODY")
        self.flame_color = color_style
        self.blackbody_blend = 0.16 if color_style in ("BLACKBODY", "BIG_FIRE", "FIREBALL", "PYRO_COLUMN", "SURFACE_BURN", "NUCLEAR") else 0.0
        mat = sb.get_or_create_pyro_material(style=color_style)
        _apply_param_to_node_and_modifiers(self, "Material", mat)
        sb.update_pyro_lookdev(
            self.fire_multiplier,
            self.smoke_opacity,
            mat,
            temp_shift=self.fire_temp_shift,
            smoke_tint=tuple(self.smoke_tint),
            blackbody_blend=self.blackbody_blend,
            shadow_tint=tuple(self.shadow_tint),
            anisotropy=self.anisotropy,
            pyro_detail_scale=self.pyro_detail_scale,
        )
        tree = getattr(self, "id_data", None)
        if tree is not None:
            core_item = _find_interface_socket(tree, "Flame Core Mesh", "INPUT")
            if core_item is not None:
                from . import sim_group as sg
                is_inf = False
                for obj in bpy.data.objects:
                    for mod in obj.modifiers:
                        if mod.type == "NODES" and mod.node_group == tree:
                            sg.set_gn_modifier_input(mod, core_item.identifier, is_inf, obj)
        uid = getattr(self, "solver_uid", "")
        if uid:
            _reset_solver_state_for_uid(uid)
    finally:
        _IN_PRESET_UPDATE = False

    if _SUPPRESS_PRESET_STEP:
        return
    scene = getattr(context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    if scene is not None:
        _on_frame_change_post(scene)


def _on_flame_color_update(self: "PyroSmokeFireSolverNode", context: Any) -> None:
    if _IN_PRESET_UPDATE:
        return
    mat = sb.get_or_create_pyro_material(style=self.flame_color)
    _apply_param_to_node_and_modifiers(self, "Material", mat)
    sb.update_pyro_lookdev(
        self.fire_multiplier,
        self.smoke_opacity,
        mat,
        temp_shift=self.fire_temp_shift,
        smoke_tint=tuple(self.smoke_tint),
        blackbody_blend=self.blackbody_blend,
        shadow_tint=tuple(self.shadow_tint),
        anisotropy=self.anisotropy,
        pyro_detail_scale=self.pyro_detail_scale,
    )
    gv.update_solver_lookdev(
        getattr(self, "solver_uid", ""),
        flame_style=self.flame_color,
        fire_mult=self.fire_multiplier,
        smoke_mult=self.smoke_opacity,
        temp_shift=self.fire_temp_shift,
        blackbody_blend=self.blackbody_blend,
        anisotropy=self.anisotropy,
        detail_scale=self.pyro_detail_scale,
        smoke_tint=tuple(self.smoke_tint),
        shadow_tint=tuple(self.shadow_tint),
    )
    scene = getattr(context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    if scene is not None and not gv.is_gpu_viewport_active():
        sb.update_pyro_material_time(float(scene.frame_current))
    _tag_all_viewports_redraw()


def _on_lookdev_update(self: "PyroSmokeFireSolverNode", context: Any) -> None:
    if _IN_PRESET_UPDATE:
        return
    if not gv.is_gpu_viewport_active():
        mat = sb.get_or_create_pyro_material(style=self.flame_color)
        sb.update_pyro_lookdev(
            self.fire_multiplier,
            self.smoke_opacity,
            mat,
            temp_shift=self.fire_temp_shift,
            smoke_tint=tuple(self.smoke_tint),
            blackbody_blend=self.blackbody_blend,
            shadow_tint=tuple(self.shadow_tint),
            anisotropy=self.anisotropy,
            pyro_detail_scale=self.pyro_detail_scale,
        )
    gv.update_solver_lookdev(
        getattr(self, "solver_uid", ""),
        flame_style=self.flame_color,
        fire_mult=self.fire_multiplier,
        smoke_mult=self.smoke_opacity,
        temp_shift=self.fire_temp_shift,
        blackbody_blend=self.blackbody_blend,
        anisotropy=self.anisotropy,
        detail_scale=self.pyro_detail_scale,
        smoke_tint=tuple(self.smoke_tint),
        shadow_tint=tuple(self.shadow_tint),
    )
    _tag_all_viewports_redraw()


def _reset_solver_state_for_uid(uid: str) -> None:
    if not uid:
        return
    if uid in _ENGINES:
        _ENGINES.pop(uid).cleanup()
    _remove_auto_fire_light(uid)
    _LAST_CGT.pop(uid, None)
    _LAST_PRT_CNT.pop(uid, None)
    _LAST_GN_ACTIVE.pop(uid, None)
    _VALIDATED_INTERNAL_TREES.pop(uid, None)
    _DFT_POOL_SCRATCH.pop(uid, None)
    _REST_POOL_SCRATCH.pop(uid, None)
    _META_POOL_SCRATCH.pop(uid, None)
    _RGBA_POOL_SCRATCH.pop(uid, None)
    _CACHE_SUB_SCRATCH.pop(uid, None)
    gv.remove_solver_volume(uid)
    _REST_ZEROED.pop(uid, None)
    _MOTION_STATE.pop(uid, None)
    _MASK_LAST_HASH.pop(uid, None)
    for k in [key for key in _PREV_VERTS if key[0] == uid]:
        _PREV_VERTS.pop(k, None)
    sc.GLOBAL_SIM_CACHE.clear(uid)


def _on_shape_mode_update(self: "PyroSmokeFireSolverNode", context: Any) -> None:
    if _IN_PRESET_UPDATE:
        return
    _reset_solver_state_for_uid(getattr(self, "solver_uid", ""))
    scene = getattr(context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    if scene is not None:
        _on_frame_change_post(scene)
    _tag_all_viewports_redraw()


def bind_curve_to_solver(
    solver_node: "PyroSmokeFireSolverNode",
    host_obj: bpy.types.Object,
    curve_obj: bpy.types.Object,
    set_preset: bool = True,
) -> None:
    """Bind a Blender CURVE object as the solver's flow path (domain-less grid tracks curve automatically)."""
    global _SUPPRESS_PRESET_STEP
    if set_preset and getattr(solver_node, "preset", "") != "CURVE_PATH":
        _SUPPRESS_PRESET_STEP = True
        try:
            solver_node.preset = "CURVE_PATH"
        finally:
            _SUPPRESS_PRESET_STEP = False
    _apply_param_to_node_and_modifiers(solver_node, "Guide Curve", curve_obj)
    _reset_solver_state_for_uid(getattr(solver_node, "solver_uid", ""))


def _find_solver_target(
    scene: bpy.types.Scene,
    solver_uid: str = "",
) -> Optional[
    Tuple[
        "PyroSmokeFireSolverNode",
        bpy.types.Object,
        bpy.types.Modifier,
        bpy.types.NodeTree,
        Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...],
    ]
]:
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type == "NODES" and mod.node_group is not None:
                for sn_node, wstack in _iter_solver_nodes_in_tree(mod.node_group):
                    if not solver_uid or sn_node.solver_uid == solver_uid:
                        return (sn_node, obj, mod, mod.node_group, wstack)
    return None


class PyroSmokeFireSolverNode(bpy.types.GeometryNodeCustomGroup):
    """Standalone Native-Style Voxel Smoke & Fire Solver Node (AVX2+FMA+OpenMP)."""

    bl_idname = "PyroSmokeFireSolverNode"
    bl_label = "Smoke & Fire Solver"
    bl_description = tt.NODE_DESCRIPTIONS["PyroSmokeFireSolverNode"]
    bl_icon = "MOD_FLUIDSIM"
    bl_width_default = 240.0

    solver_uid: bpy.props.StringProperty(
        name="Solver UID",
        description="Internal ID linking this solver node to its cache and voxel buffers",
        default="",
    )
    preset: bpy.props.EnumProperty(
        name="Effect",
        description="Switch physics & shading preset cleanly across fire & smoke effects",
        items=[
            ("CUSTOM", "Custom", "Custom user parameters"),
            ("CAMPFIRE", "Campfire", "Wood campfire with buoyant golden flame & billowing gray smoke"),
            ("INFERNO", "Inferno (Silk-Ribbon Fire)", "Cinematic layered silk-ribbon fire & curling smoke with cooling shrinkage"),
            ("BIG_FIRE", "Big Fire (Shredded Blaze)", "Houdini-style roaring shredded ground blaze with dark charred pockets & flying ember streaks"),
            ("HOUDINI_FIREBALL", "Houdini Fireball (Pyro Burst)", "Short-burst cauliflower fireball rolling over floor with volcanic dark folds & embers"),
            ("PYRO_COLUMN", "Pyro Flame Column (Clean Fire)", "Houdini Pyro Basics rising clean high-detail flame with Advection Reflection & Shredding"),
            ("GROUND_SHOCKWAVE", "Ground Shockwave Ring", "Flat radial floor-skimming blast wave & desert dust ring"),
            ("NEON_SMOKE_BLAST", "Colored Smoke Blast (Floor)", "Spiky initial detonation bursting into thick vibrant pink floor-rolling warehouse smoke"),
            ("IMPLOSION", "Implosion Vortex (Negative Div)", "Inward negative-divergence pressure collapse pulling smoke & plasma inward"),
            ("CANDLE", "Candle Flame", "Delicate steady candle teardrop flame"),
            ("TORCH", "Smoky Torch", "Rich sooty torch flame"),
            ("BLUE_GAS", "Blue Gas Burner", "Clean high-temp propane / Bunsen blue flame"),
            ("JET", "Jet Engine", "High-velocity horizontal afterburner exhaust plume"),
            ("EXPLOSION", "Fireball / Explosion", "Turbulent expanding fireball & dense smoke"),
            ("NUCLEAR", "Nuclear Mushroom Cloud", "Atomic detonation fireball, glowing rising stem & toroidal mushroom cap"),
            ("SMOKE_PLUME", "Black Smoke Plume (No Fire)", "Pure zero-fire billowing chimney or volcanic smoke"),
            ("STEAM_JET", "White Steam Jet (No Fire)", "Pure zero-fire pressurized white steam / vapor"),
            ("DRY_ICE_FOG", "Dry-Ice Fog (No Fire)", "Heavy cold fog pouring downward over floor & obstacles"),
            ("COLORED_SMOKE", "Colored Smoke Flare (No Fire)", "Vibrant zero-fire dense smoke grenade plume"),
            ("CURVE_PATH", "Curve Guided Fire", "Guide fire & smoke smoothly along a selected Blender Curve path"),
            ("FIRE_TORNADO", "Swirling Fire Tornado", "Tall twisting fire tornado vortex with tight swirl & smooth plume"),
            ("SURFACE_BURN", "Surface Fire Spread", "Creeping ignition propagation across flammable geometry & collections"),
            ("FLAME_PULSE_JET", "Pulse Cannon / Flamethrower", "Repeating periodic pyrotechnic blast bursts with Air Drag & Dual Plasma"),
            ("MOVING_BLAZE", "Moving Blaze", "Domain-less unbounded sparse tracking for moving emitters with Auto Fire Light"),
        ],
        default="CAMPFIRE",
        update=_on_preset_update,
    )
    shape_mode: bpy.props.EnumProperty(
        name="Shape",
        description="Override emission & plume silhouette shape in real time without resetting your other sliders",
        items=[
            ("AUTO", "Shape: Auto (From Effect)", "Use the emitter shape matching the selected effect"),
            ("SPHERE", "Shape: Smooth Sphere", "Classic spherical plume / fireball"),
            ("BOX", "Shape: Wide Box / Line", "Wide horizontal ignition bed"),
            ("RING", "Shape: Hollow Ring", "Hollow circular fire ring"),
            ("BIG_FIRE", "Shape: Triple-Lobe Blaze", "Wide multi-lobe flame base"),
            ("SHOCKWAVE", "Shape: Flat Radial Ring", "Floor-hugging shockwave ring"),
            ("BURST_SPIKY", "Shape: Starburst Tendrils", "Radial spiky blast fingers"),
            ("NUCLEAR", "Shape: Mushroom Cap+Stem", "Vertical stem + wide toroidal cap"),
        ],
        default="AUTO",
        update=_on_shape_mode_update,
    )
    flame_color: bpy.props.EnumProperty(
        name="Flame / Smoke Style",
        description="Realistic fire blackbody/chemical palettes & pure zero-fire smoke styles",
        items=[
            ("BLACKBODY", "Fire: Natural Gold / Orange", "Natural wood / campfire blackbody gradient"),
            ("INFERNO", "Fire: Inferno Silk-Ribbon", "Translucent layered yellow-gold fire ribbons & crimson rim"),
            ("BIG_FIRE", "Fire: Big Fire (Crispy Blaze)", "Shredded high-contrast incandescent flame with opaque dark soot pockets"),
            ("FIREBALL", "Fire: Pyro Bake Fireball", "Cauliflower fireball with volcanic ember-lit soot valleys & bright cream core"),
            ("PYRO_COLUMN", "Fire: Pyro Column (Clean Ember)", "Deep crimson wisps to rich fiery orange with minimal obscuring smoke"),
            ("SHOCKWAVE", "Fire: Dusty Blast Shockwave", "Ochre-grey dusty shockwave with glowing orange ignition crevices"),
            ("NEON_PINK", "Smoke: Warehouse Neon Pink", "Thick velvety magenta-pink billows with deep crimson fold shadows"),
            ("IMPLOSION", "Fire: Implosion Violet-Cyan", "Electric violet-blue suction core with dark charcoal ash"),
            ("CURVE_FIRE", "Fire: Curve Path Trail", "Smooth luminous gold-amber-crimson curve stream"),
            ("SURFACE_BURN", "Fire: Surface Spread Blaze", "Wood/structural ignition glow with thick rolling ash smoke"),
            ("DUAL_PLASMA", "Fire: Dual-Fuel Plasma", "Super-hot cyan-white core shifting into violet & crimson tips"),
            ("CANDLE", "Fire: Candle Warm Amber", "Steady warm yellow flame with subtle blue base"),
            ("BLUE", "Fire: Electric Blue (Gas)", "Propane / Bunsen burner cyan-blue flame"),
            ("JET", "Fire: Afterburner Blue -> Orange", "Jet exhaust white-cyan core to orange tail"),
            ("GREEN", "Fire: Emerald Chemical", "Copper / boric acid green flame"),
            ("PURPLE", "Fire: Violet Plasma", "Potassium / plasma purple flame"),
            ("WHITE_HOT", "Fire: Magnesium White-Hot", "Blinding high-temperature white fire"),
            ("NUCLEAR", "Fire: Atomic Fireball", "Blinding thermonuclear white-gold core & charcoal ash"),
            ("HEAVY_SMOKE", "Smoke: Heavy Charcoal Black", "Zero-fire thick billowing black/grey industrial smoke"),
            ("STEAM_WHITE", "Smoke: Clean White Steam", "Zero-fire crisp luminous white vapor & mist"),
            ("COOL_FOG", "Smoke: Icy Dry-Ice Fog", "Zero-fire cool dense pale cyan floor fog"),
            ("SIGNAL_CRIMSON", "Smoke: Crimson Flare", "Zero-fire bright crimson-orange signal smoke"),
            ("SIGNAL_TEAL", "Smoke: Emerald Teal Flare", "Zero-fire bright teal-emerald signal smoke"),
        ],
        default="BLACKBODY",
        update=_on_flame_color_update,
    )
    fire_multiplier: bpy.props.FloatProperty(
        name="Fire Mult",
        description="Live fire emission brightness multiplier",
        default=1.0,
        min=0.05,
        max=10.0,
        update=_on_lookdev_update,
    )
    smoke_opacity: bpy.props.FloatProperty(
        name="Smoke Mult",
        description="Live smoke density multiplier",
        default=1.0,
        min=0.05,
        max=5.0,
        update=_on_lookdev_update,
    )
    fire_temp_shift: bpy.props.FloatProperty(
        name="Heat Tint",
        description="Shift blackbody flame heat warmer crimson (-) or hotter gold-white (+) in real time",
        default=0.0,
        min=-0.5,
        max=0.5,
        update=_on_lookdev_update,
    )
    smoke_tint: bpy.props.FloatVectorProperty(
        name="Smoke Tint",
        description="Live custom color multiply tint for smoke clouds without shader rebuild",
        subtype="COLOR",
        size=3,
        default=(1.0, 1.0, 1.0),
        min=0.0,
        max=1.0,
        update=_on_lookdev_update,
    )
    blackbody_blend: bpy.props.FloatProperty(
        name="Blackbody Mix",
        description="Blend physical Kelvin blackbody glow with artistic spectral palette",
        default=0.16,
        min=0.0,
        max=1.0,
        update=_on_lookdev_update,
    )
    shadow_tint: bpy.props.FloatVectorProperty(
        name="Absorption Tint",
        description="Self-shadowing absorption color for volumetric smoke",
        subtype="COLOR",
        size=3,
        default=(0.34, 0.34, 0.38),
        min=0.0,
        max=1.0,
        update=_on_lookdev_update,
    )
    anisotropy: bpy.props.FloatProperty(
        name="Anisotropy",
        description="Forward/backward light scattering phase inside smoke plume",
        default=0.28,
        min=-0.85,
        max=0.85,
        update=_on_lookdev_update,
    )
    pyro_detail_scale: bpy.props.FloatProperty(
        name="Detail Scale",
        description="Procedural micro-detail noise frequency multiplier",
        default=1.0,
        min=0.2,
        max=4.0,
        update=_on_lookdev_update,
    )

    def init(self, context) -> None:
        self.solver_uid = uuid.uuid4().hex[:10]
        self.node_tree = _ensure_internal_tree(self)
        tt.sync_node_instance_socket_tooltips(self, "PyroSmokeFireSolverNode")
        _get_or_create_voxel_buffer(self.solver_uid)

    def copy(self, node) -> None:
        self.solver_uid = uuid.uuid4().hex[:10]
        self.node_tree = _ensure_internal_tree(self)
        tt.sync_node_instance_socket_tooltips(self, "PyroSmokeFireSolverNode")

    def free(self) -> None:
        _reset_solver_state_for_uid(getattr(self, "solver_uid", ""))

    def draw_buttons(self, context, layout) -> None:
        # Blender Design System: keep node canvas clean with collapsible Principled-style socket panels;
        # presets, bake, cache & look-dev controls reside in the Node Editor Side Panel.
        pass

    def draw_buttons_ext(self, context, layout) -> None:
        draw_solver_sidebar_ui(self, layout)


def draw_solver_sidebar_ui(solver_node: "PyroSmokeFireSolverNode", layout: bpy.types.UILayout) -> None:
    """Shared aligned Blender Design System layout for Node Editor sidebar panels."""
    layout.use_property_split = True
    layout.use_property_decorate = False

    col = layout.column(align=False)
    col.prop(solver_node, "preset", text="Effect Preset")
    col.prop(solver_node, "shape_mode", text="Emitter Shape")
    col.prop(solver_node, "flame_color", text="Flame Style")

    row_c = col.row()
    op_curve = row_c.operator("pyrogran.bind_selected_curve", text="Bind Selected Curve", icon="CURVE_DATA")
    op_curve.solver_uid = solver_node.solver_uid

    box_ld = layout.box()
    box_ld.label(text="Look-Dev & Shading", icon="SHADING_RENDERED")
    col_ld = box_ld.column(align=True)
    col_ld.prop(solver_node, "fire_multiplier", text="Fire Intensity")
    col_ld.prop(solver_node, "smoke_opacity", text="Smoke Opacity")
    col_ld.prop(solver_node, "blackbody_blend", text="Blackbody Mix")
    col_ld.prop(solver_node, "fire_temp_shift", text="Heat Tint")
    col_ld.prop(solver_node, "pyro_detail_scale", text="Detail Scale")
    col_ld.prop(solver_node, "anisotropy", text="Scatter Anisotropy")
    col_ld.prop(solver_node, "smoke_tint", text="Smoke Tint")
    col_ld.prop(solver_node, "shadow_tint", text="Absorption Tint")

    box_bk = layout.box()
    box_bk.label(text="Bake & Cache", icon="MEMORY")
    col_bk = box_bk.column(align=True)
    row_b = col_bk.row(align=True)
    op_b = row_b.operator("pyrogran.bake_solver_cache", text="Bake", icon="FILE_TICK")
    op_b.solver_uid = solver_node.solver_uid
    op_c = row_b.operator("pyrogran.clear_solver_cache", text="Clear", icon="TRASH")
    op_c.solver_uid = solver_node.solver_uid
    row_v = col_bk.row(align=True)
    op_v = row_v.operator("pyrogran.export_vdb_sequence", text="Export OpenVDB (.vdb)", icon="EXPORT")
    op_v.solver_uid = solver_node.solver_uid

    eng = _ENGINES.get(solver_node.solver_uid)
    tile_str = ""
    if eng is not None:
        act_t, tot_t = eng.get_sparse_tile_stats()
        if tot_t > 0:
            tile_str = f" | {eng.nx}x{eng.ny}x{eng.nz} ({act_t}/{tot_t} tiles)"
    col_bk.label(text=sc.GLOBAL_SIM_CACHE.get_status_label(solver_node.solver_uid) + tile_str, icon="INFO")

    vp_mode = gv.get_viewport_mode()
    box_vp = layout.box()
    box_vp.label(text="Viewport Engine (Vulkan/OpenGL)", icon="TIME")
    row_vp = box_vp.row(align=True)
    op_q = row_vp.operator(
        "pyrogran.set_viewport_perf_mode",
        text="GPU HQ",
        icon="SHADING_RENDERED",
        depress=(vp_mode == gv.VIEWPORT_MODE_QUALITY),
    )
    op_q.mode = gv.VIEWPORT_MODE_QUALITY
    op_u = row_vp.operator(
        "pyrogran.set_viewport_perf_mode",
        text="GPU 60FPS",
        icon="PLAY",
        depress=(vp_mode == gv.VIEWPORT_MODE_60FPS),
    )
    op_u.mode = gv.VIEWPORT_MODE_60FPS
    op_c = row_vp.operator(
        "pyrogran.set_viewport_perf_mode",
        text="EEVEE Vol",
        icon="VOLUME_DATA",
        depress=(vp_mode == gv.VIEWPORT_MODE_CINEMA),
    )
    op_c.mode = gv.VIEWPORT_MODE_CINEMA


class PYROGRAN_OT_bake_solver_cache(bpy.types.Operator):
    """Bake Smoke & Fire Solver frames across scene playback range into RAM & optional Disk Cache"""

    bl_idname = "pyrogran.bake_solver_cache"
    bl_label = "Bake Simulation Cache"
    bl_description = "Pre-compute all playback frames into RAM and optional disk cache for smooth scrubbing"
    solver_uid: bpy.props.StringProperty(
        description="Target solver UID to bake (empty bakes all solvers)",
        default="",
    )

    def execute(self, context):
        scene = context.scene
        orig = int(scene.frame_current)
        has_anim = any(
            getattr(obj, "animation_data", None) is not None and obj.animation_data.action is not None
            for obj in scene.objects
        )
        f_start = int(scene.frame_start)
        f_end = int(scene.frame_end)
        if f_end < f_start:
            self.report({"WARNING"}, "Frame End is before Frame Start")
            return {"CANCELLED"}
        try:
            if has_anim:
                for f in range(f_start, f_end + 1):
                    scene.frame_set(f)
            else:
                for obj in scene.objects:
                    for mod in obj.modifiers:
                        if mod.type != "NODES" or mod.node_group is None:
                            continue
                        for sn_node, wstack in _iter_solver_nodes_in_tree(mod.node_group):
                            if self.solver_uid and sn_node.solver_uid != self.solver_uid:
                                continue
                            for f in range(f_start, f_end + 1):
                                scene.frame_current = f
                                step_solver_node(
                                    sn_node, obj, scene, mod=mod, top_tree=mod.node_group, wrapper_stack=wstack
                                )
        finally:
            scene.frame_set(orig)
        _tag_all_viewports_redraw()
        return {"FINISHED"}


class PYROGRAN_OT_clear_solver_cache(bpy.types.Operator):
    """Clear RAM cache for this Smoke & Fire Solver node"""

    bl_idname = "pyrogran.clear_solver_cache"
    bl_label = "Clear Simulation Cache"
    bl_description = "Free cached simulation frames in RAM and reset solver state to frame 1"
    solver_uid: bpy.props.StringProperty(
        description="Target solver UID to clear (empty clears all solvers)",
        default="",
    )

    def execute(self, context):
        if self.solver_uid:
            _reset_solver_state_for_uid(self.solver_uid)
        else:
            cleanup_all_engines(remove_lights=True)
        scene = getattr(context, "scene", None)
        if scene is not None:
            scene.frame_set(scene.frame_current)
        _tag_all_viewports_redraw()
        return {"FINISHED"}


class PYROGRAN_OT_bind_selected_curve(bpy.types.Operator):
    """Bind the selected Blender Curve object to Guide Curve for domain-less curve flow"""

    bl_idname = "pyrogran.bind_selected_curve"
    bl_label = "Use Selected Curve Path"
    bl_description = "Assign selected Curve object to Guide Curve; domain-less grid follows its path automatically"
    bl_options = {"REGISTER", "UNDO"}
    solver_uid: bpy.props.StringProperty(
        description="Target solver UID that will follow the selected Curve",
        default="",
    )

    def execute(self, context):
        scene = context.scene
        target_pair = _find_solver_target(scene, self.solver_uid)
        if target_pair is None:
            self.report({"WARNING"}, "No active Smoke & Fire Solver found")
            return {"CANCELLED"}
        sn_node, host_obj, _mod, _top_tree, _wstack = target_pair

        curve_obj = next(
            (o for o in getattr(context, "selected_objects", ()) if getattr(o, "type", "") == "CURVE"),
            None,
        )
        if curve_obj is None:
            act = getattr(context, "active_object", None)
            if act is not None and getattr(act, "type", "") == "CURVE":
                curve_obj = act
        if curve_obj is None:
            self.report({"WARNING"}, "Select a Curve object in the 3D Viewport first")
            return {"CANCELLED"}
        if curve_obj == host_obj:
            self.report({"WARNING"}, "Cannot bind a Curve to a solver hosted on that same Curve")
            return {"CANCELLED"}

        bind_curve_to_solver(sn_node, host_obj, curve_obj, set_preset=True)
        _on_frame_change_post(scene)
        _tag_all_viewports_redraw()
        self.report({"INFO"}, f"Bound curve '{curve_obj.name}' to Smoke & Fire Solver")
        return {"FINISHED"}


class PYROGRAN_OT_export_vdb_sequence(bpy.types.Operator):
    """Export standard OpenVDB (.vdb) sequence (density, flame, Kelvin temperature, velocity)"""

    bl_idname = "pyrogran.export_vdb_sequence"
    bl_label = "Export OpenVDB Sequence"
    bl_description = "Write standard .vdb sequence (density, flame, temperature, velocity) for external renders"
    solver_uid: bpy.props.StringProperty(
        description="Target solver UID to export",
        default="",
    )
    output_dir: bpy.props.StringProperty(
        description="Destination folder for .vdb files (defaults next to .blend)",
        default="",
        subtype="DIR_PATH",
    )
    mask_with_density: bpy.props.BoolProperty(
        description="Trim near-empty voxels outside density/flame to shrink exported .vdb size",
        default=True,
    )

    def execute(self, context):
        import os

        scene = context.scene
        target_pair = _find_solver_target(scene, self.solver_uid)
        if target_pair is None:
            return {"CANCELLED"}

        sn_node, host_obj, mod, top_tree, wstack = target_pair
        if self.output_dir:
            out_dir = bpy.path.abspath(self.output_dir)
        elif getattr(bpy.data, "filepath", ""):
            out_dir = os.path.splitext(bpy.data.filepath)[0] + "_vdb"
        else:
            out_dir = os.path.join(tempfile.gettempdir(), f"{sn_node.preset.lower()}_vdb")

        uid = getattr(sn_node, "solver_uid", "")
        if uid:
            eng_old = _ENGINES.get(uid)
            if eng_old is not None:
                eng_old.reset()

        orig = int(scene.frame_current)
        exported = 0
        if uid:
            _BYPASS_CACHE_UIDS.add(uid)
        try:
            for f in range(int(scene.frame_start), int(scene.frame_end) + 1):
                if int(scene.frame_current) == f:
                    step_solver_node(sn_node, host_obj, scene, mod=mod, top_tree=top_tree, wrapper_stack=wstack)
                else:
                    scene.frame_set(f)
                sd_v = _build_solver_params(sn_node, host_obj, scene, mod, top_tree, wstack)
                eng = _ENGINES.get(sn_node.solver_uid)
                if eng is not None:
                    dom_min_w = eng.world_min(sd_v.dx)
                    vdb_path = os.path.join(out_dir, f"{sn_node.preset.lower()}_{f:04d}.vdb")
                    vx.export_vdb_frame(
                        vdb_path,
                        eng,
                        sd_v.dx,
                        dom_min_w,
                        mask_with_density=self.mask_with_density,
                        include_divergence=True,
                        include_rest=(sd_v.params.enable_dual_rest != 0),
                    )
                    exported += 1
        except Exception as exc:
            _LOG.exception("OpenVDB sequence export failed")
            self.report({"ERROR"}, f"OpenVDB export failed: {exc}")
            return {"CANCELLED"}
        finally:
            if uid:
                _BYPASS_CACHE_UIDS.discard(uid)
            scene.frame_set(orig)
        self.report({"INFO"}, f"Exported {exported} OpenVDB (.vdb) frames to {out_dir}")
        return {"FINISHED"}


CLASSES = (
    PyroSmokeFireSolverNode,
    PYROGRAN_OT_bake_solver_cache,
    PYROGRAN_OT_clear_solver_cache,
    PYROGRAN_OT_bind_selected_curve,
    PYROGRAN_OT_export_vdb_sequence,
)


def register_solver_node() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    for lst, fn in (
        (bpy.app.handlers.frame_change_post, _on_frame_change_post),
        (bpy.app.handlers.load_post, _on_load_post),
        (bpy.app.handlers.undo_post, _on_undo_redo_post),
        (bpy.app.handlers.redo_post, _on_undo_redo_post),
    ):
        if fn not in lst:
            lst.append(fn)
    if not bpy.app.timers.is_registered(_deferred_scene_warmup):
        bpy.app.timers.register(_deferred_scene_warmup, first_interval=0.05)


def unregister_solver_node() -> None:
    try:
        if bpy.app.timers.is_registered(_deferred_scene_warmup):
            bpy.app.timers.unregister(_deferred_scene_warmup)
    except Exception:
        pass
    for lst, fn in (
        (bpy.app.handlers.frame_change_post, _on_frame_change_post),
        (bpy.app.handlers.load_post, _on_load_post),
        (bpy.app.handlers.undo_post, _on_undo_redo_post),
        (bpy.app.handlers.redo_post, _on_undo_redo_post),
    ):
        try:
            while fn in lst:
                lst.remove(fn)
        except Exception:
            pass
    cleanup_all_engines(remove_lights=True)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
