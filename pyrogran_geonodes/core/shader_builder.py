"""Physically-inspired multi-color Smoke & Fire volume shader for Cycles & Blender 5.3 EEVEE."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
import bpy


_NUMERIC_SUFFIX_RE = re.compile(r"\.\d{3,}$")
_LAST_LOOKDEV_STATE: Dict[str, Tuple[Any, ...]] = {}
_LAST_TIME_KEY: Optional[Tuple[float, Tuple[str, ...]]] = None


def upgrade_all_pyro_shaders_in_blend() -> None:
    """Upgrade any stale saved PG pyro or ember materials in-place to match 3D Viewport look-dev."""
    mat_to_style: Dict[str, str] = {}
    for st_key, st_cfg in FLAME_STYLES.items():
        mat_nm = str(st_cfg.get("mat_name", ""))
        if mat_nm:
            mat_to_style[mat_nm] = st_key
    for mat in list(bpy.data.materials):
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        if nt.nodes.get("PG_RenderParityV4") is not None:
            continue
        base_name = _NUMERIC_SUFFIX_RE.sub("", mat.name)
        if base_name in mat_to_style:
            get_or_create_pyro_material(name=mat.name, style=mat_to_style[base_name], force_rebuild=True)
        elif base_name == "PG_EmberGlow_Mat" or nt.nodes.get("PG_EmberRamp") is not None:
            get_or_create_ember_material(name=mat.name, force_rebuild=True)


def reset_shader_caches() -> None:
    """Clear cached shader lookdev and frame-time states across file loads."""
    global _LAST_TIME_KEY
    _LAST_LOOKDEV_STATE.clear()
    _LAST_TIME_KEY = None


FLAME_STYLES: Dict[str, Dict[str, Any]] = {
    "BLACKBODY": {
        "mat_name": "PG_Pyro_Blackbody_Mat",
        "noise_scale": 3.8,
        "noise_mix": 0.62,
        "flame_max": 1.25,
        "emission_mul": 7.8,
        "emission_pow": 2.35,
        "smoke_mul": 12.0,
        "smoke_color": (0.16, 0.16, 0.18, 1.0),
        "smoke_core_color": (0.018, 0.018, 0.022, 1.0),
        "absorption_color": (0.10, 0.10, 0.12, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.68, 0.015, 0.00, 1.0)),
            (0.42, (1.00, 0.14, 0.003, 1.0)),
            (0.74, (1.00, 0.50, 0.02, 1.0)),
            (0.96, (1.00, 0.90, 0.45, 1.0)),
        ],
    },
    "CANDLE": {
        "mat_name": "PG_Pyro_Candle_Mat",
        "noise_scale": 16.0,
        "noise_mix": 0.08,
        "flame_max": 0.42,
        "emission_mul": 520.0,
        "emission_pow": 1.20,
        "smoke_mul": 3.5,
        "smoke_color": (0.36, 0.36, 0.39, 1.0),
        "absorption_color": (0.52, 0.52, 0.55, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.05, (0.06, 0.25, 1.00, 1.0)),
            (0.18, (1.00, 0.42, 0.02, 1.0)),
            (0.45, (1.00, 0.82, 0.14, 1.0)),
            (0.82, (1.00, 0.97, 0.72, 1.0)),
        ],
    },
    "BLUE": {
        "mat_name": "PG_Pyro_BlueGas_Mat",
        "noise_scale": 4.5,
        "noise_mix": 0.38,
        "flame_max": 1.25,
        "emission_mul": 62.0,
        "emission_pow": 1.45,
        "smoke_mul": 1.8,
        "smoke_color": (0.36, 0.40, 0.46, 1.0),
        "absorption_color": (0.55, 0.60, 0.68, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.01, 0.06, 0.75, 1.0)),
            (0.42, (0.03, 0.38, 1.00, 1.0)),
            (0.74, (0.28, 0.78, 1.00, 1.0)),
            (0.96, (0.85, 0.96, 1.00, 1.0)),
        ],
    },
    "JET": {
        "mat_name": "PG_Pyro_Jet_Mat",
        "noise_scale": 5.0,
        "noise_mix": 0.40,
        "flame_max": 1.55,
        "emission_mul": 48.0,
        "emission_pow": 1.45,
        "smoke_mul": 1.8,
        "smoke_color": (0.38, 0.40, 0.44, 1.0),
        "absorption_color": (0.54, 0.56, 0.62, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.15, (0.98, 0.16, 0.002, 1.0)),
            (0.42, (1.00, 0.50, 0.04, 1.0)),
            (0.70, (0.30, 0.72, 1.00, 1.0)),
            (0.92, (0.92, 0.98, 1.00, 1.0)),
        ],
    },
    "GREEN": {
        "mat_name": "PG_Pyro_Green_Mat",
        "noise_scale": 4.0,
        "noise_mix": 0.45,
        "flame_max": 1.25,
        "emission_mul": 48.0,
        "emission_pow": 1.48,
        "smoke_mul": 3.0,
        "smoke_color": (0.35, 0.42, 0.35, 1.0),
        "absorption_color": (0.48, 0.55, 0.48, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.01, 0.45, 0.04, 1.0)),
            (0.46, (0.06, 0.95, 0.18, 1.0)),
            (0.78, (0.52, 1.00, 0.38, 1.0)),
            (0.96, (0.94, 1.00, 0.85, 1.0)),
        ],
    },
    "PURPLE": {
        "mat_name": "PG_Pyro_Purple_Mat",
        "noise_scale": 4.2,
        "noise_mix": 0.45,
        "flame_max": 1.25,
        "emission_mul": 50.0,
        "emission_pow": 1.46,
        "smoke_mul": 3.0,
        "smoke_color": (0.38, 0.35, 0.44, 1.0),
        "absorption_color": (0.50, 0.48, 0.56, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.28, 0.01, 0.62, 1.0)),
            (0.46, (0.68, 0.12, 1.00, 1.0)),
            (0.78, (0.90, 0.52, 1.00, 1.0)),
            (0.96, (0.98, 0.90, 1.00, 1.0)),
        ],
    },
    "WHITE_HOT": {
        "mat_name": "PG_Pyro_WhiteHot_Mat",
        "noise_scale": 3.8,
        "noise_mix": 0.42,
        "flame_max": 1.25,
        "emission_mul": 64.0,
        "emission_pow": 1.38,
        "smoke_mul": 3.4,
        "smoke_color": (0.52, 0.54, 0.58, 1.0),
        "absorption_color": (0.65, 0.67, 0.72, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.35, 0.55, 0.88, 1.0)),
            (0.44, (0.78, 0.88, 1.00, 1.0)),
            (0.78, (0.98, 0.99, 1.00, 1.0)),
            (0.98, (1.00, 1.00, 1.00, 1.0)),
        ],
    },
    "NUCLEAR": {
        "mat_name": "PG_Pyro_Nuclear_Mat",
        "noise_scale": 3.2,
        "noise_mix": 0.58,
        "flame_max": 1.15,
        "emission_mul": 16.0,
        "emission_pow": 2.05,
        "smoke_mul": 14.0,
        "smoke_color": (0.26, 0.22, 0.20, 1.0),
        "smoke_core_color": (0.025, 0.022, 0.022, 1.0),
        "absorption_color": (0.14, 0.12, 0.12, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.10, (0.72, 0.03, 0.00, 1.0)),
            (0.32, (1.00, 0.22, 0.008, 1.0)),
            (0.64, (1.00, 0.65, 0.06, 1.0)),
            (0.95, (1.00, 0.96, 0.70, 1.0)),
        ],
    },
    "HEAVY_SMOKE": {
        "mat_name": "PG_Pyro_HeavySmoke_Mat",
        "pure_smoke": True,
        "noise_scale": 3.2,
        "noise_mix": 0.38,
        "flame_max": 1.0,
        "emission_mul": 0.0,
        "emission_pow": 1.0,
        "smoke_mul": 44.0,
        "smoke_color": (0.24, 0.25, 0.28, 1.0),
        "smoke_core_color": (0.015, 0.015, 0.020, 1.0),
        "absorption_color": (0.09, 0.09, 0.11, 1.0),
        "ramp_stops": [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))],
    },
    "STEAM_WHITE": {
        "mat_name": "PG_Pyro_SteamWhite_Mat",
        "pure_smoke": True,
        "noise_scale": 3.8,
        "noise_mix": 0.34,
        "flame_max": 1.0,
        "emission_mul": 0.0,
        "emission_pow": 1.0,
        "smoke_mul": 36.0,
        "smoke_color": (1.00, 1.00, 1.00, 1.0),
        "smoke_core_color": (0.64, 0.70, 0.80, 1.0),
        "absorption_color": (0.88, 0.92, 0.96, 1.0),
        "ramp_stops": [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))],
    },
    "COOL_FOG": {
        "mat_name": "PG_Pyro_CoolFog_Mat",
        "pure_smoke": True,
        "noise_scale": 2.8,
        "noise_mix": 0.30,
        "flame_max": 1.0,
        "emission_mul": 0.0,
        "emission_pow": 1.0,
        "smoke_mul": 42.0,
        "smoke_color": (0.90, 0.96, 1.00, 1.0),
        "smoke_core_color": (0.46, 0.66, 0.88, 1.0),
        "absorption_color": (0.76, 0.88, 0.98, 1.0),
        "ramp_stops": [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))],
    },
    "SIGNAL_CRIMSON": {
        "mat_name": "PG_Pyro_SignalCrimson_Mat",
        "pure_smoke": True,
        "noise_scale": 3.5,
        "noise_mix": 0.34,
        "flame_max": 1.0,
        "emission_mul": 0.0,
        "emission_pow": 1.0,
        "smoke_mul": 40.0,
        "smoke_color": (1.00, 0.32, 0.24, 1.0),
        "smoke_core_color": (0.48, 0.03, 0.08, 1.0),
        "absorption_color": (0.86, 0.20, 0.16, 1.0),
        "ramp_stops": [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))],
    },
    "SIGNAL_TEAL": {
        "mat_name": "PG_Pyro_SignalTeal_Mat",
        "pure_smoke": True,
        "noise_scale": 3.5,
        "noise_mix": 0.34,
        "flame_max": 1.0,
        "emission_mul": 0.0,
        "emission_pow": 1.0,
        "smoke_mul": 40.0,
        "smoke_color": (0.28, 0.98, 0.80, 1.0),
        "smoke_core_color": (0.03, 0.36, 0.38, 1.0),
        "absorption_color": (0.18, 0.78, 0.68, 1.0),
        "ramp_stops": [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))],
    },
    "INFERNO": {
        "mat_name": "PG_Pyro_Inferno_Mat",
        "noise_scale": 1.85,
        "noise_mix": 1.00,
        "distortion": 0.65,
        "ribbon_fold": True,
        "flame_max": 1.65,
        "emission_mul": 9.0,
        "emission_pow": 2.30,
        "smoke_mul": 10.5,
        "smoke_color": (0.16, 0.14, 0.14, 1.0),
        "smoke_core_color": (0.018, 0.016, 0.018, 1.0),
        "absorption_color": (0.10, 0.09, 0.09, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.56, 0.015, 0.00, 1.0)),
            (0.42, (0.98, 0.15, 0.003, 1.0)),
            (0.74, (1.00, 0.50, 0.02, 1.0)),
            (0.96, (1.00, 0.88, 0.36, 1.0)),
        ],
    },
    "BIG_FIRE": {
        "mat_name": "PG_Pyro_BigFire_Mat",
        "noise_scale": 3.6,
        "noise_mix": 0.90,
        "distortion": 0.95,
        "charred_pockets": True,
        "flame_max": 1.25,
        "emission_mul": 11.5,
        "emission_pow": 2.25,
        "smoke_mul": 14.0,
        "smoke_color": (0.15, 0.15, 0.17, 1.0),
        "smoke_core_color": (0.015, 0.015, 0.018, 1.0),
        "absorption_color": (0.09, 0.09, 0.11, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.60, 0.015, 0.00, 1.0)),
            (0.38, (1.00, 0.15, 0.003, 1.0)),
            (0.70, (1.00, 0.50, 0.02, 1.0)),
            (0.95, (1.00, 0.92, 0.44, 1.0)),
        ],
    },
    "FIREBALL": {
        "mat_name": "PG_Pyro_Fireball_Mat",
        "noise_scale": 3.0,
        "noise_mix": 0.82,
        "distortion": 0.24,
        "charred_pockets": True,
        "flame_max": 1.35,
        "emission_mul": 15.0,
        "emission_pow": 2.15,
        "smoke_mul": 16.0,
        "smoke_suppress_min": 0.005,
        "smoke_color": (0.14, 0.13, 0.14, 1.0),
        "smoke_core_color": (0.015, 0.014, 0.016, 1.0),
        "absorption_color": (0.08, 0.08, 0.09, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.10, (0.52, 0.015, 0.00, 1.0)),
            (0.34, (0.98, 0.18, 0.004, 1.0)),
            (0.68, (1.00, 0.56, 0.04, 1.0)),
            (0.95, (1.00, 0.94, 0.54, 1.0)),
        ],
    },
    "PYRO_COLUMN": {
        "mat_name": "PG_Pyro_Column_Mat",
        "noise_scale": 2.7,
        "noise_mix": 0.95,
        "distortion": 0.88,
        "charred_pockets": True,
        "flame_max": 1.35,
        "emission_mul": 8.5,
        "emission_pow": 2.20,
        "smoke_mul": 4.2,
        "smoke_suppress_min": 0.02,
        "smoke_color": (0.18, 0.16, 0.17, 1.0),
        "smoke_core_color": (0.025, 0.022, 0.024, 1.0),
        "absorption_color": (0.12, 0.11, 0.12, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.48, 0.012, 0.00, 1.0)),
            (0.42, (0.98, 0.14, 0.002, 1.0)),
            (0.76, (1.00, 0.46, 0.02, 1.0)),
            (0.96, (1.00, 0.86, 0.24, 1.0)),
        ],
    },
    "SHOCKWAVE": {
        "mat_name": "PG_Pyro_Shockwave_Mat",
        "noise_scale": 2.8,
        "noise_mix": 0.62,
        "distortion": 0.55,
        "flame_max": 1.25,
        "emission_mul": 32.0,
        "emission_pow": 1.60,
        "smoke_mul": 48.0,
        "smoke_color": (0.72, 0.64, 0.56, 1.0),
        "smoke_core_color": (0.30, 0.25, 0.20, 1.0),
        "absorption_color": (0.42, 0.36, 0.30, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.68, 0.04, 0.00, 1.0)),
            (0.45, (1.00, 0.28, 0.02, 1.0)),
            (0.85, (1.00, 0.72, 0.18, 1.0)),
        ],
    },
    "NEON_PINK": {
        "mat_name": "PG_Pyro_NeonPink_Mat",
        "noise_scale": 3.2,
        "noise_mix": 0.45,
        "distortion": 0.42,
        "flame_max": 1.20,
        "emission_mul": 22.0,
        "emission_pow": 1.50,
        "smoke_mul": 58.0,
        "smoke_color": (1.00, 0.20, 0.65, 1.0),
        "smoke_core_color": (0.24, 0.008, 0.12, 1.0),
        "absorption_color": (0.86, 0.12, 0.48, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.16, (0.95, 0.06, 0.38, 1.0)),
            (0.55, (1.00, 0.42, 0.75, 1.0)),
            (0.92, (1.00, 0.84, 0.94, 1.0)),
        ],
    },
    "IMPLOSION": {
        "mat_name": "PG_Pyro_Implosion_Mat",
        "noise_scale": 3.2,
        "noise_mix": 0.84,
        "distortion": 0.28,
        "charred_pockets": True,
        "flame_max": 1.15,
        "emission_mul": 48.0,
        "emission_pow": 1.65,
        "smoke_mul": 24.0,
        "smoke_suppress_min": 0.14,
        "smoke_color": (0.24, 0.28, 0.44, 1.0),
        "smoke_core_color": (0.015, 0.02, 0.045, 1.0),
        "absorption_color": (0.12, 0.14, 0.24, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.10, (0.28, 0.04, 0.78, 1.0)),
            (0.38, (0.16, 0.52, 1.00, 1.0)),
            (0.72, (0.64, 0.90, 1.00, 1.0)),
            (0.95, (1.00, 0.98, 1.00, 1.0)),
        ],
    },
    "CURVE_FIRE": {
        "mat_name": "PG_Pyro_CurveFire_Mat",
        "noise_scale": 3.2,
        "noise_mix": 0.65,
        "distortion": 0.34,
        "charred_pockets": False,
        "flame_max": 1.25,
        "emission_mul": 6.8,
        "emission_pow": 2.35,
        "smoke_mul": 9.5,
        "smoke_color": (0.18, 0.17, 0.19, 1.0),
        "smoke_core_color": (0.02, 0.018, 0.022, 1.0),
        "absorption_color": (0.11, 0.10, 0.12, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.65, 0.018, 0.00, 1.0)),
            (0.40, (1.00, 0.16, 0.002, 1.0)),
            (0.72, (1.00, 0.50, 0.02, 1.0)),
            (0.96, (1.00, 0.90, 0.42, 1.0)),
        ],
    },
    "SURFACE_BURN": {
        "mat_name": "PG_Pyro_SurfaceBurn_Mat",
        "noise_scale": 2.4,
        "noise_mix": 0.68,
        "distortion": 0.24,
        "charred_pockets": True,
        "flame_max": 1.25,
        "emission_mul": 10.5,
        "emission_pow": 2.25,
        "smoke_mul": 15.0,
        "smoke_color": (0.20, 0.18, 0.17, 1.0),
        "smoke_core_color": (0.02, 0.018, 0.018, 1.0),
        "absorption_color": (0.12, 0.10, 0.10, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.12, (0.62, 0.02, 0.00, 1.0)),
            (0.38, (1.00, 0.18, 0.002, 1.0)),
            (0.72, (1.00, 0.54, 0.03, 1.0)),
            (0.96, (1.00, 0.92, 0.48, 1.0)),
        ],
    },
    "DUAL_PLASMA": {
        "mat_name": "PG_Pyro_DualPlasma_Mat",
        "noise_scale": 1.8,
        "noise_mix": 0.42,
        "distortion": 0.20,
        "flame_max": 0.85,
        "emission_mul": 115.0,
        "emission_pow": 1.15,
        "smoke_mul": 4.2,
        "smoke_color": (0.36, 0.32, 0.56, 1.0),
        "smoke_core_color": (0.08, 0.06, 0.16, 1.0),
        "absorption_color": (0.32, 0.28, 0.48, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.14, (0.95, 0.08, 0.22, 1.0)),
            (0.40, (0.58, 0.08, 1.00, 1.0)),
            (0.68, (0.06, 0.56, 1.00, 1.0)),
            (0.94, (0.88, 0.98, 1.00, 1.0)),
        ],
    },
}

# Render-only overrides used by EEVEE/Cycles volume shader builders so FLAME_STYLES stays canonical for GPU viewport.
_RENDER_AGX_ORANGE_STOPS: List[Tuple[float, Tuple[float, float, float, float]]] = [
    (0.00, (0.00, 0.00, 0.00, 1.0)),
    (0.08, (0.58, 0.045, 0.00, 1.0)),
    (0.28, (1.00, 0.165, 0.00, 1.0)),
    (0.62, (1.00, 0.295, 0.002, 1.0)),
    (0.96, (1.00, 0.430, 0.006, 1.0)),
]

_RENDER_STYLE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "BLACKBODY": {
        "noise_scale": 5.8,
        "noise_mix": 0.78,
        "flame_max": 1.18,
        "emission_mul": 3.15,
        "emission_pow": 1.05,
        "smoke_mul": 3.6,
        "smoke_suppress_min": 0.36,
        "smoke_color": (0.015, 0.013, 0.014, 1.0),
        "smoke_core_color": (0.004, 0.003, 0.004, 1.0),
        "absorption_color": (0.012, 0.010, 0.012, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "NUCLEAR": {
        "noise_scale": 5.0,
        "noise_mix": 0.78,
        "flame_max": 1.15,
        "emission_mul": 4.2,
        "emission_pow": 1.15,
        "smoke_mul": 5.8,
        "smoke_suppress_min": 0.30,
        "smoke_color": (0.028, 0.024, 0.022, 1.0),
        "smoke_core_color": (0.006, 0.005, 0.005, 1.0),
        "absorption_color": (0.022, 0.018, 0.018, 1.0),
        "ramp_stops": [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.08, (0.58, 0.045, 0.00, 1.0)),
            (0.28, (1.00, 0.180, 0.00, 1.0)),
            (0.62, (1.00, 0.340, 0.005, 1.0)),
            (0.96, (1.00, 0.540, 0.045, 1.0)),
        ],
    },
    "INFERNO": {
        "noise_scale": 3.8,
        "noise_mix": 1.00,
        "flame_max": 1.20,
        "emission_mul": 3.6,
        "emission_pow": 1.18,
        "smoke_mul": 4.0,
        "smoke_suppress_min": 0.24,
        "smoke_color": (0.018, 0.015, 0.016, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.014, 0.012, 0.013, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "BIG_FIRE": {
        "noise_scale": 5.4,
        "noise_mix": 0.84,
        "flame_max": 1.20,
        "emission_mul": 3.8,
        "emission_pow": 1.15,
        "smoke_mul": 4.8,
        "smoke_suppress_min": 0.28,
        "smoke_color": (0.018, 0.016, 0.018, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.014, 0.012, 0.014, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "FIREBALL": {
        "noise_scale": 4.8,
        "noise_mix": 0.80,
        "flame_max": 1.20,
        "emission_mul": 4.2,
        "emission_pow": 1.15,
        "smoke_mul": 5.5,
        "smoke_suppress_min": 0.20,
        "smoke_color": (0.018, 0.015, 0.016, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.014, 0.012, 0.013, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "PYRO_COLUMN": {
        "noise_scale": 4.6,
        "noise_mix": 0.84,
        "flame_max": 1.20,
        "emission_mul": 3.3,
        "emission_pow": 1.15,
        "smoke_mul": 3.0,
        "smoke_suppress_min": 0.22,
        "smoke_color": (0.020, 0.017, 0.018, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.015, 0.013, 0.014, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "CURVE_FIRE": {
        "noise_scale": 5.2,
        "noise_mix": 0.78,
        "flame_max": 1.18,
        "emission_mul": 3.1,
        "emission_pow": 1.12,
        "smoke_mul": 3.6,
        "smoke_suppress_min": 0.30,
        "smoke_color": (0.018, 0.016, 0.018, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.014, 0.012, 0.014, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
    "SURFACE_BURN": {
        "noise_scale": 4.8,
        "noise_mix": 0.80,
        "flame_max": 1.18,
        "emission_mul": 3.4,
        "emission_pow": 1.14,
        "smoke_mul": 5.0,
        "smoke_suppress_min": 0.28,
        "smoke_color": (0.020, 0.017, 0.018, 1.0),
        "smoke_core_color": (0.005, 0.004, 0.005, 1.0),
        "absorption_color": (0.015, 0.013, 0.014, 1.0),
        "ramp_stops": _RENDER_AGX_ORANGE_STOPS,
    },
}


def get_or_create_fx_material(name: str, color: Tuple[float, float, float, float], strength: float = 18.0, alpha: float = 1.0) -> bpy.types.Material:
    """Create or return an emission / glowing FX surface material for Blender GN sparks, shockwaves, & flame cores."""
    mat = bpy.data.materials.get(name)
    if (
        mat is not None
        and getattr(mat, "node_tree", None) is not None
        and mat.node_tree.nodes.get("PG_FX_Emit") is not None
    ):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "PG_FX_Emit"
    emit.location = (0, 80)
    emit.inputs["Color"].default_value = color
    emit.inputs["Strength"].default_value = strength
    if alpha < 0.99:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (0, -100)
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (220, 0)
        mix.inputs["Fac"].default_value = alpha
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def get_or_create_ember_material(name: str = "PG_EmberGlow_Mat", force_rebuild: bool = False) -> bpy.types.Material:
    """Create or return cooling blackbody ember material driven by C++ particle pg_temp + soft edge fade."""
    mat = bpy.data.materials.get(name)
    if (
        not force_rebuild
        and mat is not None
        and getattr(mat, "node_tree", None) is not None
        and mat.node_tree.nodes.get("PG_RenderParityV4") is not None
        and mat.node_tree.nodes.get("PG_EmberRamp") is not None
        and mat.node_tree.nodes.get("PG_EmberTempAttr") is not None
    ):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    nt = mat.node_tree
    nt.nodes.clear()
    sentinel = nt.nodes.new("ShaderNodeValue")
    sentinel.name = "PG_RenderParityV4"
    sentinel.location = (-360, -260)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (640, 0)
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    oi.location = (-360, -120)
    attr_t = nt.nodes.new("ShaderNodeAttribute")
    attr_t.name = "PG_EmberTempAttr"
    attr_t.attribute_type = "INSTANCER"
    attr_t.attribute_name = "pg_temp"
    attr_t.location = (-360, 100)

    mix_t = nt.nodes.new("ShaderNodeMix")
    mix_t.data_type = "FLOAT"
    mix_t.location = (-160, 40)
    mix_t.inputs["Factor"].default_value = 0.22
    nt.links.new(attr_t.outputs["Fac"], mix_t.inputs["A"])
    nt.links.new(oi.outputs["Random"], mix_t.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.name = "PG_EmberRamp"
    ramp.location = (40, 60)
    _apply_ramp_stops(
        ramp,
        [
            (0.00, (0.45, 0.03, 0.002, 1.0)),
            (0.32, (1.00, 0.14, 0.006, 1.0)),
            (0.68, (1.00, 0.42, 0.02, 1.0)),
            (0.95, (1.00, 0.78, 0.16, 1.0)),
        ],
    )
    nt.links.new(mix_t.outputs["Result"], ramp.inputs["Fac"])

    str_ma = nt.nodes.new("ShaderNodeMath")
    str_ma.operation = "MULTIPLY_ADD"
    str_ma.location = (120, -140)
    str_ma.inputs[1].default_value = 16.0
    str_ma.inputs[2].default_value = 2.5
    nt.links.new(mix_t.outputs["Result"], str_ma.inputs[0])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "PG_FX_Emit"
    emit.location = (280, -40)
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(str_ma.outputs["Value"], emit.inputs["Strength"])

    # Soft radial edge feathering (1 - Facing)^2.2 * heat visibility so embers glow as pinpricks
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-160, -240)
    lw.inputs["Blend"].default_value = 0.35

    inv_face = nt.nodes.new("ShaderNodeMath")
    inv_face.operation = "MULTIPLY_ADD"
    inv_face.use_clamp = True
    inv_face.location = (0, -240)
    inv_face.inputs[1].default_value = -1.0
    inv_face.inputs[2].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], inv_face.inputs[0])

    core_pow = nt.nodes.new("ShaderNodeMath")
    core_pow.operation = "POWER"
    core_pow.location = (140, -240)
    core_pow.inputs[1].default_value = 2.2
    nt.links.new(inv_face.outputs["Value"], core_pow.inputs[0])

    heat_vis = nt.nodes.new("ShaderNodeMath")
    heat_vis.operation = "MULTIPLY"
    heat_vis.use_clamp = True
    heat_vis.location = (140, -340)
    heat_vis.inputs[1].default_value = 2.2
    nt.links.new(attr_t.outputs["Fac"], heat_vis.inputs[0])

    alpha_mul = nt.nodes.new("ShaderNodeMath")
    alpha_mul.operation = "MULTIPLY"
    alpha_mul.use_clamp = True
    alpha_mul.location = (280, -240)
    nt.links.new(core_pow.outputs["Value"], alpha_mul.inputs[0])
    nt.links.new(heat_vis.outputs["Value"], alpha_mul.inputs[1])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.location = (280, 120)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (470, 0)
    nt.links.new(alpha_mul.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def get_or_create_ash_cinder_material(name: str = "PG_AshCinder_Mat") -> bpy.types.Material:
    """Create charred ash flake material with faint glowing ember rim driven by pg_temp."""
    mat = bpy.data.materials.get(name)
    if (
        mat is not None
        and getattr(mat, "node_tree", None) is not None
        and mat.node_tree.nodes.get("PG_AshBSDF") is not None
    ):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (480, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "PG_AshBSDF"
    bsdf.location = (180, 0)
    bsdf.inputs["Base Color"].default_value = (0.04, 0.036, 0.035, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92

    attr_t = nt.nodes.new("ShaderNodeAttribute")
    attr_t.attribute_type = "INSTANCER"
    attr_t.attribute_name = "pg_temp"
    attr_t.location = (-280, -100)

    mr_glow = nt.nodes.new("ShaderNodeMapRange")
    mr_glow.clamp = True
    mr_glow.location = (-40, -100)
    mr_glow.inputs["From Min"].default_value = 0.25
    mr_glow.inputs["From Max"].default_value = 0.85
    mr_glow.inputs["To Min"].default_value = 0.0
    mr_glow.inputs["To Max"].default_value = 0.18
    nt.links.new(attr_t.outputs["Fac"], mr_glow.inputs["Value"])

    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.22, 0.02, 1.0)
        nt.links.new(mr_glow.outputs["Result"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def get_or_create_silk_ribbon_material(name: str = "PG_SilkRibbon_Mat") -> bpy.types.Material:
    """Create or return an additive translucent silk-ribbon shell shader for crisp layered Inferno flames."""
    mat = bpy.data.materials.get(name)
    if (
        mat is not None
        and getattr(mat, "node_tree", None) is not None
        and mat.node_tree.nodes.get("PG_SilkRibbonRamp") is not None
    ):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = False

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (820, 0)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-460, 180)
    lw.inputs["Blend"].default_value = 0.38

    fres_pow = nt.nodes.new("ShaderNodeMath")
    fres_pow.operation = "POWER"
    fres_pow.location = (-260, 180)
    fres_pow.inputs[1].default_value = 2.60
    nt.links.new(lw.outputs["Facing"], fres_pow.inputs[0])

    fres_scale = nt.nodes.new("ShaderNodeMath")
    fres_scale.operation = "MULTIPLY"
    fres_scale.location = (-80, 180)
    fres_scale.inputs[1].default_value = 0.48
    nt.links.new(fres_pow.outputs["Value"], fres_scale.inputs[0])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1040, -140)
    time_shift = nt.nodes.new("ShaderNodeVectorMath")
    time_shift.name = "PG_TimeShift"
    time_shift.operation = "ADD"
    time_shift.location = (-880, -140)
    time_shift.inputs[1].default_value = (0.0, 0.0, 0.0)
    nt.links.new(tc.outputs["Object"], time_shift.inputs[0])

    stretch = nt.nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.location = (-720, -140)
    stretch.inputs[1].default_value = (1.10, 1.10, 0.45)
    nt.links.new(time_shift.outputs["Vector"], stretch.inputs[0])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "PG_DetailNoise"
    noise.noise_dimensions = "3D"
    noise.location = (-560, -140)
    noise.inputs["Scale"].default_value = 2.1
    noise.inputs["Detail"].default_value = 1.25
    noise.inputs["Roughness"].default_value = 0.52
    noise.inputs["Distortion"].default_value = 0.85
    nt.links.new(stretch.outputs["Vector"], noise.inputs["Vector"])

    sub_h = nt.nodes.new("ShaderNodeMath")
    sub_h.operation = "SUBTRACT"
    sub_h.location = (-380, -140)
    sub_h.inputs[1].default_value = 0.5
    nt.links.new(noise.outputs["Fac"], sub_h.inputs[0])

    abs_n = nt.nodes.new("ShaderNodeMath")
    abs_n.operation = "ABSOLUTE"
    abs_n.location = (-240, -140)
    nt.links.new(sub_h.outputs["Value"], abs_n.inputs[0])

    ridge = nt.nodes.new("ShaderNodeMath")
    ridge.operation = "MULTIPLY_ADD"
    ridge.use_clamp = True
    ridge.location = (-90, -140)
    ridge.inputs[1].default_value = -2.0
    ridge.inputs[2].default_value = 1.0
    nt.links.new(abs_n.outputs["Value"], ridge.inputs[0])

    ridge_pow = nt.nodes.new("ShaderNodeMath")
    ridge_pow.operation = "POWER"
    ridge_pow.location = (60, -140)
    ridge_pow.inputs[1].default_value = 3.40
    nt.links.new(ridge.outputs["Value"], ridge_pow.inputs[0])

    comb = nt.nodes.new("ShaderNodeMath")
    comb.operation = "ADD"
    comb.use_clamp = True
    comb.location = (220, 40)
    nt.links.new(fres_scale.outputs["Value"], comb.inputs[0])
    nt.links.new(ridge_pow.outputs["Value"], comb.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.name = "PG_SilkRibbonRamp"
    ramp.location = (380, 140)
    _apply_ramp_stops(
        ramp,
        [
            (0.00, (0.00, 0.00, 0.00, 1.0)),
            (0.15, (0.48, 0.015, 0.00, 1.0)),
            (0.45, (0.98, 0.16, 0.00, 1.0)),
            (0.74, (1.00, 0.50, 0.01, 1.0)),
            (0.96, (1.00, 0.80, 0.14, 1.0)),
        ],
    )
    nt.links.new(comb.outputs["Value"], ramp.inputs["Fac"])

    str_pow = nt.nodes.new("ShaderNodeMath")
    str_pow.operation = "POWER"
    str_pow.location = (380, -100)
    str_pow.inputs[1].default_value = 1.85
    nt.links.new(comb.outputs["Value"], str_pow.inputs[0])

    str_mul = nt.nodes.new("ShaderNodeMath")
    str_mul.operation = "MULTIPLY"
    str_mul.location = (520, -100)
    str_mul.inputs[1].default_value = 2.35
    nt.links.new(str_pow.outputs["Value"], str_mul.inputs[0])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.location = (620, -20)
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(str_mul.outputs["Value"], emit.inputs["Strength"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.location = (620, 140)
    trans.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    add_sh = nt.nodes.new("ShaderNodeAddShader")
    add_sh.location = (740, 40)
    nt.links.new(trans.outputs["BSDF"], add_sh.inputs[0])
    nt.links.new(emit.outputs["Emission"], add_sh.inputs[1])
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _apply_ramp_stops(ramp_node: bpy.types.Node, stops: List[Tuple[float, Tuple[float, float, float, float]]]) -> None:
    cr = ramp_node.color_ramp
    cr.interpolation = "B_SPLINE"
    while len(cr.elements) > 2:
        cr.elements.remove(cr.elements[-1])
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[-1].position = stops[-1][0]
    cr.elements[-1].color = stops[-1][1]
    for pos, col in stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col


def get_or_create_pyro_material(
    name: Optional[str] = None,
    style: str = "BLACKBODY",
    force_rebuild: bool = False,
) -> bpy.types.Material:
    """Create or return a realistic Smoke & Fire shader in the chosen spectral style."""
    if style not in FLAME_STYLES:
        style = "BLACKBODY"
    base_cfg = FLAME_STYLES[style]
    cfg = {**base_cfg, **_RENDER_STYLE_OVERRIDES.get(style, {})}
    mat_name = name or cfg["mat_name"]
    mat = bpy.data.materials.get(mat_name)
    is_premixed = style in ("BLACKBODY", "INFERNO", "BIG_FIRE", "PYRO_COLUMN", "SURFACE_BURN", "CANDLE", "FIREBALL")
    if (
        not force_rebuild
        and mat is not None
        and getattr(mat, "node_tree", None) is not None
        and mat.node_tree.nodes.get("PG_FlameColorRamp") is not None
        and mat.node_tree.nodes.get("PG_DetailNoise") is not None
        and mat.node_tree.nodes.get("PG_FineCurlNoise") is not None
        and mat.node_tree.nodes.get("PG_TimeShift") is not None
        and mat.node_tree.nodes.get("PG_FireMult") is not None
        and mat.node_tree.nodes.get("PG_TempShift") is not None
        and mat.node_tree.nodes.get("PG_SmokeTint") is not None
        and mat.node_tree.nodes.get("PG_BlackbodyBlend") is not None
        and mat.node_tree.nodes.get("PG_ShadowTint") is not None
        and mat.node_tree.nodes.get("PG_Anisotropy") is not None
        and mat.node_tree.nodes.get("PG_RestMix") is not None
        and mat.node_tree.nodes.get("PG_RenderParityV4") is not None
        and (
            not is_premixed
            or (
                mat.node_tree.nodes.get("PG_PremixedBlueMix") is not None
                and mat.node_tree.nodes.get("PG_PremixedBlueBase") is not None
            )
        )
    ):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    _LAST_LOOKDEV_STATE.pop(mat.name, None)
    global _LAST_TIME_KEY
    _LAST_TIME_KEY = None
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()
    sentinel = nt.nodes.new("ShaderNodeValue")
    sentinel.name = "PG_RenderParityV4"
    sentinel.location = (-1180, 120)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (920, 0)

    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.location = (640, 0)
    smoke_lit = cfg["smoke_color"]
    smoke_core = cfg.get(
        "smoke_core_color",
        (smoke_lit[0] * 0.45, smoke_lit[1] * 0.45, smoke_lit[2] * 0.47, 1.0),
    )
    vol.inputs["Color"].default_value = smoke_lit
    if "Absorption Color" in vol.inputs:
        vol.inputs["Absorption Color"].default_value = cfg.get("absorption_color", (0.45, 0.45, 0.48, 1.0))
    for attr_sock in ("Color Attribute", "Density Attribute", "Temperature Attribute"):
        if attr_sock in vol.inputs:
            vol.inputs[attr_sock].default_value = ""
    vol.inputs["Anisotropy"].default_value = 0.28
    vol.inputs["Blackbody Intensity"].default_value = 0.0

    vinfo = nt.nodes.new("ShaderNodeVolumeInfo")
    vinfo.location = (-560, 40)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1180, -240)

    time_shift = nt.nodes.new("ShaderNodeVectorMath")
    time_shift.name = "PG_TimeShift"
    time_shift.operation = "ADD"
    time_shift.location = (-980, -240)
    time_shift.inputs[1].default_value = (0.0, 0.0, 0.0)
    nt.links.new(tc.outputs["Object"], time_shift.inputs[0])

    # Flow-advected Dual-Rest coordinates (auto-falls back to Object coords when rest attribute is empty)
    rest_attr = nt.nodes.new("ShaderNodeAttribute")
    rest_attr.name = "PG_RestAttr"
    rest_attr.attribute_type = "GEOMETRY"
    rest_attr.attribute_name = "rest"
    rest_attr.location = (-1180, -400)

    rest_len = nt.nodes.new("ShaderNodeVectorMath")
    rest_len.operation = "LENGTH"
    rest_len.location = (-1020, -400)
    nt.links.new(rest_attr.outputs["Vector"], rest_len.inputs[0])

    rest_valid = nt.nodes.new("ShaderNodeMath")
    rest_valid.operation = "GREATER_THAN"
    rest_valid.location = (-860, -400)
    rest_valid.inputs[1].default_value = 0.001
    nt.links.new(rest_len.outputs["Value"], rest_valid.inputs[0])

    rest_scale = nt.nodes.new("ShaderNodeVectorMath")
    rest_scale.operation = "SCALE"
    rest_scale.location = (-1020, -540)
    rest_scale.inputs["Scale"].default_value = 3.2
    nt.links.new(rest_attr.outputs["Vector"], rest_scale.inputs[0])

    rest_mix = nt.nodes.new("ShaderNodeMix")
    rest_mix.name = "PG_RestMix"
    rest_mix.data_type = "VECTOR"
    rest_mix.location = (-820, -240)
    nt.links.new(rest_valid.outputs["Value"], rest_mix.inputs["Factor"])
    nt.links.new(time_shift.outputs["Vector"], rest_mix.inputs["A"])
    nt.links.new(rest_scale.outputs["Vector"], rest_mix.inputs["B"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "PG_DetailNoise"
    noise.noise_dimensions = "3D"
    noise.location = (-560, -240)
    raw_scale = float(cfg["noise_scale"])
    noise_base_val = raw_scale * 1.05
    val_det_scale = nt.nodes.new("ShaderNodeValue")
    val_det_scale.name = "PG_PyroDetailScale"
    val_det_scale.location = (-740, -100)
    val_det_scale.outputs[0].default_value = 1.0
    mul_det_scale = nt.nodes.new("ShaderNodeMath")
    mul_det_scale.operation = "MULTIPLY"
    mul_det_scale.location = (-650, -100)
    mul_det_scale.inputs[1].default_value = noise_base_val
    nt.links.new(val_det_scale.outputs["Value"], mul_det_scale.inputs[0])
    nt.links.new(mul_det_scale.outputs["Value"], noise.inputs["Scale"])
    noise.inputs["Detail"].default_value = 3.8
    noise.inputs["Roughness"].default_value = 0.62
    raw_dist = float(cfg.get("distortion", 0.20))
    noise.inputs["Distortion"].default_value = raw_dist if cfg.get("ribbon_fold", False) else min(0.55, max(0.35, raw_dist))

    # Stretch flow-advected coordinates vertically for sharp licking fire tongues across ALL fire styles
    stretch = nt.nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.location = (-680, -240)
    stretch.inputs[1].default_value = (1.15, 1.15, 0.48) if cfg.get("ribbon_fold", False) else (1.35, 1.35, 0.52)
    nt.links.new(rest_mix.outputs["Result"], stretch.inputs[0])
    nt.links.new(stretch.outputs["Vector"], noise.inputs["Vector"])

    # Stretch Perlin [0.30..0.70] to full [0..1] dynamic range matching viewport LUT normalization
    n1_norm = nt.nodes.new("ShaderNodeMapRange")
    n1_norm.clamp = True
    n1_norm.interpolation_type = "SMOOTHSTEP"
    n1_norm.location = (-490, -240)
    n1_norm.inputs["From Min"].default_value = 0.30
    n1_norm.inputs["From Max"].default_value = 0.70
    nt.links.new(noise.outputs["Fac"], n1_norm.inputs["Value"])

    # Second fine turbulent curl noise (2.35x scale) for subtractive tongue & billow erosion
    fine_mul_scale = nt.nodes.new("ShaderNodeMath")
    fine_mul_scale.operation = "MULTIPLY"
    fine_mul_scale.location = (-650, -340)
    fine_mul_scale.inputs[1].default_value = 2.35
    nt.links.new(mul_det_scale.outputs["Value"], fine_mul_scale.inputs[0])

    fine_curl = nt.nodes.new("ShaderNodeTexNoise")
    fine_curl.name = "PG_FineCurlNoise"
    fine_curl.noise_dimensions = "3D"
    fine_curl.location = (-560, -380)
    fine_curl.inputs["Detail"].default_value = 3.0
    fine_curl.inputs["Roughness"].default_value = 0.58
    fine_curl.inputs["Distortion"].default_value = 0.45
    nt.links.new(stretch.outputs["Vector"], fine_curl.inputs["Vector"])
    nt.links.new(fine_mul_scale.outputs["Value"], fine_curl.inputs["Scale"])

    n2_norm = nt.nodes.new("ShaderNodeMapRange")
    n2_norm.clamp = True
    n2_norm.interpolation_type = "SMOOTHSTEP"
    n2_norm.location = (-490, -380)
    n2_norm.inputs["From Min"].default_value = 0.30
    n2_norm.inputs["From Max"].default_value = 0.70
    nt.links.new(fine_curl.outputs["Fac"], n2_norm.inputs["Value"])

    mix_n2 = nt.nodes.new("ShaderNodeMix")
    mix_n2.data_type = "FLOAT"
    mix_n2.location = (-430, -340)
    mix_n2.inputs["Factor"].default_value = 0.45
    nt.links.new(n1_norm.outputs["Result"], mix_n2.inputs["A"])
    nt.links.new(n2_norm.outputs["Result"], mix_n2.inputs["B"])

    # Ridged internal luminous veins (1 - |2 * n - 1|)^2.0 -> crisp turbulent inner filaments across lower & upper fire
    vein_sub = nt.nodes.new("ShaderNodeMath")
    vein_sub.operation = "SUBTRACT"
    vein_sub.location = (-320, -490)
    vein_sub.inputs[1].default_value = 0.5
    nt.links.new(mix_n2.outputs["Result"], vein_sub.inputs[0])

    vein_abs = nt.nodes.new("ShaderNodeMath")
    vein_abs.operation = "ABSOLUTE"
    vein_abs.location = (-210, -490)
    nt.links.new(vein_sub.outputs["Value"], vein_abs.inputs[0])

    vein_ridge = nt.nodes.new("ShaderNodeMath")
    vein_ridge.operation = "MULTIPLY_ADD"
    vein_ridge.use_clamp = True
    vein_ridge.location = (-100, -490)
    vein_ridge.inputs[1].default_value = -2.0
    vein_ridge.inputs[2].default_value = 1.0
    nt.links.new(vein_abs.outputs["Value"], vein_ridge.inputs[0])

    vein_pow = nt.nodes.new("ShaderNodeMath")
    vein_pow.operation = "POWER"
    vein_pow.location = (10, -490)
    vein_pow.inputs[1].default_value = 2.0
    nt.links.new(vein_ridge.outputs["Value"], vein_pow.inputs[0])

    vein_gain = nt.nodes.new("ShaderNodeMath")
    vein_gain.operation = "MULTIPLY_ADD"
    vein_gain.location = (120, -490)
    vein_gain.inputs[1].default_value = 0.95
    vein_gain.inputs[2].default_value = 0.38
    nt.links.new(vein_pow.outputs["Value"], vein_gain.inputs[0])

    noise_fac_sock = n1_norm.outputs["Result"]
    if cfg.get("ribbon_fold", False):
        # Folded silk-wave ridge: (1 - abs(noise * 2 - 1))^3.0 creates wide curling golden ribbons over transparent dark hollows
        sub_h = nt.nodes.new("ShaderNodeMath")
        sub_h.operation = "SUBTRACT"
        sub_h.location = (-560, -560)
        sub_h.inputs[1].default_value = 0.5
        nt.links.new(n1_norm.outputs["Result"], sub_h.inputs[0])

        abs_n = nt.nodes.new("ShaderNodeMath")
        abs_n.operation = "ABSOLUTE"
        abs_n.location = (-400, -560)
        nt.links.new(sub_h.outputs["Value"], abs_n.inputs[0])

        ridge = nt.nodes.new("ShaderNodeMath")
        ridge.name = "PG_RibbonFold"
        ridge.operation = "MULTIPLY_ADD"
        ridge.use_clamp = True
        ridge.location = (-250, -560)
        ridge.inputs[1].default_value = -2.0
        ridge.inputs[2].default_value = 1.0
        nt.links.new(abs_n.outputs["Value"], ridge.inputs[0])

        ridge_pow = nt.nodes.new("ShaderNodeMath")
        ridge_pow.operation = "POWER"
        ridge_pow.location = (-110, -560)
        ridge_pow.inputs[1].default_value = 3.20
        nt.links.new(ridge.outputs["Value"], ridge_pow.inputs[0])
        noise_fac_sock = ridge_pow.outputs["Value"]

    mr_noise = nt.nodes.new("ShaderNodeMapRange")
    mr_noise.clamp = True
    mr_noise.interpolation_type = "SMOOTHSTEP"
    mr_noise.location = (-360, -240)
    is_char = bool(cfg.get("charred_pockets", False))
    is_rib = bool(cfg.get("ribbon_fold", False))
    is_laminar = style in ("CANDLE", "BLUE", "JET")
    mr_noise.inputs["From Min"].default_value = 0.04 if is_rib else 0.16
    mr_noise.inputs["From Max"].default_value = 0.86
    mr_noise.inputs["To Min"].default_value = 0.00 if is_rib else (0.14 if is_char else (0.68 if is_laminar else 0.16))
    mr_noise.inputs["To Max"].default_value = 1.50 if is_rib else (1.50 if is_char else 1.48)
    nt.links.new(noise_fac_sock, mr_noise.inputs["Value"])

    # Soft density edge feathering prevents coarse cubic silhouettes
    edge_soft = nt.nodes.new("ShaderNodeMapRange")
    edge_soft.clamp = True
    edge_soft.interpolation_type = "SMOOTHSTEP"
    edge_soft.location = (-360, 40)
    edge_soft.inputs["From Min"].default_value = 0.0
    edge_soft.inputs["From Max"].default_value = 0.18
    edge_soft.inputs["To Min"].default_value = 0.25
    edge_soft.inputs["To Max"].default_value = 1.0
    nt.links.new(vinfo.outputs["Density"], edge_soft.inputs["Value"])

    mul_den_soft = nt.nodes.new("ShaderNodeMath")
    mul_den_soft.operation = "MULTIPLY"
    mul_den_soft.location = (-210, 80)
    nt.links.new(vinfo.outputs["Density"], mul_den_soft.inputs[0])
    nt.links.new(edge_soft.outputs["Result"], mul_den_soft.inputs[1])

    # Subtractive billow erosion on Density
    sm_erode = 0.06 if is_laminar else 0.18
    inv_sm = nt.nodes.new("ShaderNodeMath")
    inv_sm.operation = "MULTIPLY_ADD"
    inv_sm.location = (-220, 200)
    inv_sm.inputs[1].default_value = -sm_erode
    inv_sm.inputs[2].default_value = sm_erode
    nt.links.new(mix_n2.outputs["Result"], inv_sm.inputs[0])

    sub_den = nt.nodes.new("ShaderNodeMath")
    sub_den.operation = "SUBTRACT"
    sub_den.location = (-130, 200)
    nt.links.new(mul_den_soft.outputs["Value"], sub_den.inputs[0])
    nt.links.new(inv_sm.outputs["Value"], sub_den.inputs[1])

    max_den = nt.nodes.new("ShaderNodeMath")
    max_den.operation = "MAXIMUM"
    max_den.location = (-85, 200)
    max_den.inputs[1].default_value = 0.0
    nt.links.new(sub_den.outputs["Value"], max_den.inputs[0])

    mul_den_detail = nt.nodes.new("ShaderNodeMath")
    mul_den_detail.operation = "MULTIPLY"
    mul_den_detail.location = (-40, 200)
    nt.links.new(max_den.outputs["Value"], mul_den_detail.inputs[0])
    nt.links.new(mr_noise.outputs["Result"], mul_den_detail.inputs[1])

    # Subtractive licking flame erosion + thermal hot-plume envelope matching viewport height & full outer tongues
    fl_erode = 0.04 if is_laminar else (0.16 if is_rib else 0.18)
    inv_fl = nt.nodes.new("ShaderNodeMath")
    inv_fl.operation = "MULTIPLY_ADD"
    inv_fl.location = (-220, -140)
    inv_fl.inputs[1].default_value = -fl_erode
    inv_fl.inputs[2].default_value = fl_erode
    nt.links.new(mix_n2.outputs["Result"], inv_fl.inputs[0])

    sub_flame = nt.nodes.new("ShaderNodeMath")
    sub_flame.operation = "SUBTRACT"
    sub_flame.location = (-110, -40)
    nt.links.new(vinfo.outputs["Flame"], sub_flame.inputs[0])
    nt.links.new(inv_fl.outputs["Value"], sub_flame.inputs[1])

    max_fl = nt.nodes.new("ShaderNodeMath")
    max_fl.operation = "MAXIMUM"
    max_fl.location = (-68, -40)
    max_fl.inputs[1].default_value = 0.0
    nt.links.new(sub_flame.outputs["Value"], max_fl.inputs[0])

    noise_mix = float(cfg["noise_mix"])
    flame_mod = nt.nodes.new("ShaderNodeMath")
    flame_mod.operation = "MULTIPLY_ADD"
    flame_mod.location = (-160, -140)
    flame_mod.inputs[1].default_value = noise_mix
    flame_mod.inputs[2].default_value = 1.0 - noise_mix
    nt.links.new(mr_noise.outputs["Result"], flame_mod.inputs[0])

    mul_flame_core = nt.nodes.new("ShaderNodeMath")
    mul_flame_core.operation = "MULTIPLY"
    mul_flame_core.location = (-25, -40)
    nt.links.new(max_fl.outputs["Value"], mul_flame_core.inputs[0])
    nt.links.new(flame_mod.outputs["Value"], mul_flame_core.inputs[1])

    final_flame_sock = mul_flame_core.outputs["Value"]
    if (not bool(cfg.get("pure_smoke", False))) and (not is_laminar):
        mr_hot_env = nt.nodes.new("ShaderNodeMapRange")
        mr_hot_env.clamp = True
        mr_hot_env.interpolation_type = "SMOOTHSTEP"
        mr_hot_env.location = (-360, -80)
        mr_hot_env.inputs["From Min"].default_value = 390.0
        mr_hot_env.inputs["From Max"].default_value = 920.0
        mr_hot_env.inputs["To Min"].default_value = 0.0
        mr_hot_env.inputs["To Max"].default_value = 0.86
        nt.links.new(vinfo.outputs["Temperature"], mr_hot_env.inputs["Value"])

        den_gate = nt.nodes.new("ShaderNodeMath")
        den_gate.operation = "MULTIPLY"
        den_gate.use_clamp = True
        den_gate.location = (-260, -80)
        den_gate.inputs[1].default_value = 1.35
        nt.links.new(max_den.outputs["Value"], den_gate.inputs[0])

        hot_plume_base = nt.nodes.new("ShaderNodeMath")
        hot_plume_base.operation = "MULTIPLY"
        hot_plume_base.location = (-200, -40)
        nt.links.new(mr_hot_env.outputs["Result"], hot_plume_base.inputs[0])
        nt.links.new(den_gate.outputs["Value"], hot_plume_base.inputs[1])

        hot_plume_turb = nt.nodes.new("ShaderNodeMath")
        hot_plume_turb.operation = "MULTIPLY"
        hot_plume_turb.location = (-120, 40)
        nt.links.new(hot_plume_base.outputs["Value"], hot_plume_turb.inputs[0])
        nt.links.new(flame_mod.outputs["Value"], hot_plume_turb.inputs[1])

        max_fl_env = nt.nodes.new("ShaderNodeMath")
        max_fl_env.operation = "MAXIMUM"
        max_fl_env.location = (20, -40)
        nt.links.new(mul_flame_core.outputs["Value"], max_fl_env.inputs[0])
        nt.links.new(hot_plume_turb.outputs["Value"], max_fl_env.inputs[1])
        final_flame_sock = max_fl_env.outputs["Value"]

    mr_flame_norm = nt.nodes.new("ShaderNodeMapRange")
    mr_flame_norm.clamp = True
    mr_flame_norm.location = (140, -240)
    mr_flame_norm.inputs["From Min"].default_value = 0.0
    mr_flame_norm.inputs["From Max"].default_value = float(cfg.get("flame_max", 1.25))
    mr_flame_norm.inputs["To Min"].default_value = 0.0
    mr_flame_norm.inputs["To Max"].default_value = 1.0
    nt.links.new(final_flame_sock, mr_flame_norm.inputs["Value"])

    # Houdini Pyro Bake Volume physical Kelvin Temperature channel blend + live heat shift
    mr_temp_phys = nt.nodes.new("ShaderNodeMapRange")
    mr_temp_phys.clamp = True
    mr_temp_phys.interpolation_type = "SMOOTHSTEP"
    mr_temp_phys.location = (-80, -340)
    mr_temp_phys.inputs["From Min"].default_value = 480.0
    mr_temp_phys.inputs["From Max"].default_value = 3050.0
    mr_temp_phys.inputs["To Min"].default_value = 0.0
    mr_temp_phys.inputs["To Max"].default_value = 1.0
    nt.links.new(vinfo.outputs["Temperature"], mr_temp_phys.inputs["Value"])

    mix_ft = nt.nodes.new("ShaderNodeMix")
    mix_ft.data_type = "FLOAT"
    mix_ft.location = (180, -360)
    mix_ft.inputs["Factor"].default_value = 0.08 if cfg.get("ribbon_fold", False) else 0.34
    nt.links.new(mr_flame_norm.outputs["Result"], mix_ft.inputs["A"])
    nt.links.new(mr_temp_phys.outputs["Result"], mix_ft.inputs["B"])

    val_temp_shift = nt.nodes.new("ShaderNodeValue")
    val_temp_shift.name = "PG_TempShift"
    val_temp_shift.location = (140, -490)
    val_temp_shift.outputs[0].default_value = 0.0

    has_flame_mask = nt.nodes.new("ShaderNodeMath")
    has_flame_mask.operation = "GREATER_THAN"
    has_flame_mask.location = (220, -490)
    has_flame_mask.inputs[1].default_value = 0.015
    nt.links.new(mr_flame_norm.outputs["Result"], has_flame_mask.inputs[0])

    mul_shift = nt.nodes.new("ShaderNodeMath")
    mul_shift.operation = "MULTIPLY"
    mul_shift.location = (280, -490)
    nt.links.new(val_temp_shift.outputs["Value"], mul_shift.inputs[0])
    nt.links.new(has_flame_mask.outputs["Value"], mul_shift.inputs[1])

    add_heat_shift = nt.nodes.new("ShaderNodeMath")
    add_heat_shift.operation = "ADD"
    add_heat_shift.use_clamp = True
    add_heat_shift.location = (300, -320)
    nt.links.new(mix_ft.outputs["Result"], add_heat_shift.inputs[0])
    nt.links.new(mul_shift.outputs["Value"], add_heat_shift.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.name = "PG_FlameColorRamp"
    ramp.location = (380, -240)
    _apply_ramp_stops(ramp, cfg["ramp_stops"])
    nt.links.new(add_heat_shift.outputs["Value"], ramp.inputs["Fac"])

    # Physical Planckian Blackbody Radiation blend capped at warm wood-fire Kelvin so cores stay rich gold-orange
    bb_temp_scale = nt.nodes.new("ShaderNodeMapRange")
    bb_temp_scale.clamp = True
    bb_temp_scale.location = (220, -610)
    bb_temp_scale.inputs["From Min"].default_value = 500.0
    bb_temp_scale.inputs["From Max"].default_value = 3400.0
    bb_temp_scale.inputs["To Min"].default_value = 750.0
    bb_temp_scale.inputs["To Max"].default_value = 1550.0
    nt.links.new(vinfo.outputs["Temperature"], bb_temp_scale.inputs["Value"])

    bb_node = nt.nodes.new("ShaderNodeBlackbody")
    bb_node.name = "PG_Blackbody"
    bb_node.location = (370, -610)
    nt.links.new(bb_temp_scale.outputs["Result"], bb_node.inputs["Temperature"])

    val_bb_blend = nt.nodes.new("ShaderNodeValue")
    val_bb_blend.name = "PG_BlackbodyBlend"
    val_bb_blend.location = (370, -490)
    is_blackbody_preset = style in ("BLACKBODY", "BIG_FIRE", "FIREBALL", "PYRO_COLUMN", "SURFACE_BURN", "NUCLEAR")
    val_bb_blend.outputs[0].default_value = 0.16 if is_blackbody_preset else 0.0

    # Attenuate Blackbody blend in AgX renders so CIE blue tail never desaturates lower flame to pastel peach
    bb_atten = nt.nodes.new("ShaderNodeMath")
    bb_atten.operation = "MULTIPLY"
    bb_atten.use_clamp = True
    bb_atten.location = (450, -490)
    bb_atten.inputs[1].default_value = 0.08 if is_blackbody_preset else 1.0
    nt.links.new(val_bb_blend.outputs["Value"], bb_atten.inputs[0])

    mix_bb = nt.nodes.new("ShaderNodeMix")
    mix_bb.name = "PG_BlackbodyMix"
    mix_bb.data_type = "RGBA"
    mix_bb.location = (530, -260)
    nt.links.new(bb_atten.outputs["Value"], mix_bb.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_bb.inputs["A"])
    nt.links.new(bb_node.outputs["Color"], mix_bb.inputs["B"])

    blue_fac_sock = None
    if is_premixed:
        # Only ultra-hot (>3000 K) stoichiometric gas jets show a subtle blue base; 2400-2750 K wood fires stay rich orange
        mr_blue_base = nt.nodes.new("ShaderNodeMapRange")
        mr_blue_base.name = "PG_PremixedBlueRange"
        mr_blue_base.clamp = True
        mr_blue_base.interpolation_type = "SMOOTHSTEP"
        mr_blue_base.location = (380, -760)
        mr_blue_base.inputs["From Min"].default_value = 2980.0
        mr_blue_base.inputs["From Max"].default_value = 3550.0
        mr_blue_base.inputs["To Min"].default_value = 0.0
        mr_blue_base.inputs["To Max"].default_value = 0.28
        nt.links.new(vinfo.outputs["Temperature"], mr_blue_base.inputs["Value"])

        val_blue_base = nt.nodes.new("ShaderNodeValue")
        val_blue_base.name = "PG_PremixedBlueBase"
        val_blue_base.location = (380, -840)
        val_blue_base.outputs[0].default_value = 1.0

        mul_blue_fac = nt.nodes.new("ShaderNodeMath")
        mul_blue_fac.operation = "MULTIPLY"
        mul_blue_fac.use_clamp = True
        mul_blue_fac.location = (490, -760)
        nt.links.new(mr_blue_base.outputs["Result"], mul_blue_fac.inputs[0])
        nt.links.new(val_blue_base.outputs["Value"], mul_blue_fac.inputs[1])
        blue_fac_sock = mul_blue_fac.outputs["Value"]

        mix_blue = nt.nodes.new("ShaderNodeMix")
        mix_blue.name = "PG_PremixedBlueMix"
        mix_blue.data_type = "RGBA"
        mix_blue.location = (590, -400)
        mix_blue.inputs["B"].default_value = (0.02, 0.24, 1.0, 1.0)
        nt.links.new(blue_fac_sock, mix_blue.inputs["Factor"])
        nt.links.new(mix_bb.outputs["Result"], mix_blue.inputs["A"])

    pow_flame = nt.nodes.new("ShaderNodeMath")
    pow_flame.operation = "POWER"
    pow_flame.location = (340, -20)
    pow_flame.inputs[1].default_value = cfg["emission_pow"]
    nt.links.new(mr_flame_norm.outputs["Result"], pow_flame.inputs[0])

    val_fire_mult = nt.nodes.new("ShaderNodeValue")
    val_fire_mult.name = "PG_FireMult"
    val_fire_mult.location = (340, -140)
    val_fire_mult.outputs[0].default_value = 1.0

    mul_fire_base = nt.nodes.new("ShaderNodeMath")
    mul_fire_base.operation = "MULTIPLY"
    mul_fire_base.location = (490, -140)
    mul_fire_base.inputs[1].default_value = cfg["emission_mul"]
    nt.links.new(val_fire_mult.outputs["Value"], mul_fire_base.inputs[0])

    mul_emit_core = nt.nodes.new("ShaderNodeMath")
    mul_emit_core.operation = "MULTIPLY"
    mul_emit_core.location = (520, -60)
    nt.links.new(pow_flame.outputs["Value"], mul_emit_core.inputs[0])
    nt.links.new(mul_fire_base.outputs["Value"], mul_emit_core.inputs[1])

    mul_emit_vein = nt.nodes.new("ShaderNodeMath")
    mul_emit_vein.operation = "MULTIPLY"
    mul_emit_vein.location = (560, -180)
    nt.links.new(mul_emit_core.outputs["Value"], mul_emit_vein.inputs[0])
    nt.links.new(vein_gain.outputs["Value"], mul_emit_vein.inputs[1])
    flame_emit_sock = mul_emit_vein.outputs["Value"]

    if is_premixed and blue_fac_sock is not None:
        # Mildly attenuate only ultra-hot blue root emission without dimming normal orange flames
        blue_dim = nt.nodes.new("ShaderNodeMath")
        blue_dim.operation = "MULTIPLY_ADD"
        blue_dim.location = (540, -760)
        blue_dim.inputs[1].default_value = -0.35
        blue_dim.inputs[2].default_value = 1.0
        nt.links.new(blue_fac_sock, blue_dim.inputs[0])

        mul_blue_emit = nt.nodes.new("ShaderNodeMath")
        mul_blue_emit.operation = "MULTIPLY"
        mul_blue_emit.location = (600, -180)
        nt.links.new(flame_emit_sock, mul_blue_emit.inputs[0])
        nt.links.new(blue_dim.outputs["Value"], mul_blue_emit.inputs[1])
        flame_emit_sock = mul_blue_emit.outputs["Value"]

    # Fire-to-Smoke underglow bounce on cool dense soot near flames (420..920 K), tinted by active style
    ug_emit_sock = flame_emit_sock
    ug_col_target = mix_blue.outputs["Result"] if is_premixed else mix_bb.outputs["Result"]
    if not bool(cfg.get("pure_smoke", False)):
        mr_ug_t = nt.nodes.new("ShaderNodeMapRange")
        mr_ug_t.clamp = True
        mr_ug_t.interpolation_type = "SMOOTHSTEP"
        mr_ug_t.location = (380, -880)
        mr_ug_t.inputs["From Min"].default_value = 420.0
        mr_ug_t.inputs["From Max"].default_value = 920.0
        nt.links.new(vinfo.outputs["Temperature"], mr_ug_t.inputs["Value"])

        ug_no_fl = nt.nodes.new("ShaderNodeMath")
        ug_no_fl.operation = "MULTIPLY_ADD"
        ug_no_fl.use_clamp = True
        ug_no_fl.location = (440, -880)
        ug_no_fl.inputs[1].default_value = -4.0
        ug_no_fl.inputs[2].default_value = 1.0
        nt.links.new(mr_flame_norm.outputs["Result"], ug_no_fl.inputs[0])

        ug_den = nt.nodes.new("ShaderNodeMath")
        ug_den.operation = "MULTIPLY"
        ug_den.use_clamp = True
        ug_den.location = (440, -980)
        ug_den.inputs[1].default_value = 0.55
        nt.links.new(mul_den_detail.outputs["Value"], ug_den.inputs[0])

        ug_t_fl = nt.nodes.new("ShaderNodeMath")
        ug_t_fl.operation = "MULTIPLY"
        ug_t_fl.location = (520, -880)
        nt.links.new(mr_ug_t.outputs["Result"], ug_t_fl.inputs[0])
        nt.links.new(ug_no_fl.outputs["Value"], ug_t_fl.inputs[1])

        ug_t_d = nt.nodes.new("ShaderNodeMath")
        ug_t_d.operation = "MULTIPLY"
        ug_t_d.location = (560, -930)
        nt.links.new(ug_t_fl.outputs["Value"], ug_t_d.inputs[0])
        nt.links.new(ug_den.outputs["Value"], ug_t_d.inputs[1])

        ug_gain = nt.nodes.new("ShaderNodeMath")
        ug_gain.operation = "MULTIPLY"
        ug_gain.location = (610, -930)
        ug_gain.inputs[1].default_value = 0.22
        nt.links.new(ug_t_d.outputs["Value"], ug_gain.inputs[0])

        add_ug = nt.nodes.new("ShaderNodeMath")
        add_ug.operation = "ADD"
        add_ug.location = (620, -60)
        nt.links.new(flame_emit_sock, add_ug.inputs[0])
        nt.links.new(ug_gain.outputs["Value"], add_ug.inputs[1])
        ug_emit_sock = add_ug.outputs["Value"]

        ug_denom = nt.nodes.new("ShaderNodeMath")
        ug_denom.operation = "MAXIMUM"
        ug_denom.location = (610, -560)
        ug_denom.inputs[1].default_value = 1e-4
        nt.links.new(add_ug.outputs["Value"], ug_denom.inputs[0])

        ug_ratio = nt.nodes.new("ShaderNodeMath")
        ug_ratio.operation = "DIVIDE"
        ug_ratio.use_clamp = True
        ug_ratio.location = (620, -500)
        nt.links.new(ug_gain.outputs["Value"], ug_ratio.inputs[0])
        nt.links.new(ug_denom.outputs["Value"], ug_ratio.inputs[1])

        stops_ug = cfg.get("ramp_stops", ())
        ug_tint = (
            stops_ug[min(2, len(stops_ug) - 1)][1]
            if stops_ug
            else (1.0, 0.24, 0.02, 1.0)
        )
        mix_ug_col = nt.nodes.new("ShaderNodeMix")
        mix_ug_col.data_type = "RGBA"
        mix_ug_col.location = (620, -420)
        mix_ug_col.inputs["B"].default_value = ug_tint
        nt.links.new(ug_ratio.outputs["Value"], mix_ug_col.inputs["Factor"])
        nt.links.new(ug_col_target, mix_ug_col.inputs["A"])
        nt.links.new(mix_ug_col.outputs["Result"], vol.inputs["Emission Color"])
    else:
        nt.links.new(ug_col_target, vol.inputs["Emission Color"])

    nt.links.new(ug_emit_sock, vol.inputs["Emission Strength"])

    # Two-tone self-shadowing smoke depth ramp (smooth lit outer wisps -> darker folds, zero dotted artifacts)
    mr_smoke_tone = nt.nodes.new("ShaderNodeMapRange")
    mr_smoke_tone.clamp = True
    mr_smoke_tone.interpolation_type = "SMOOTHSTEP"
    mr_smoke_tone.location = (180, 390)
    mr_smoke_tone.inputs["From Min"].default_value = 0.10
    mr_smoke_tone.inputs["From Max"].default_value = 1.85
    nt.links.new(mul_den_detail.outputs["Value"], mr_smoke_tone.inputs["Value"])

    smoke_tone_ramp = nt.nodes.new("ShaderNodeValToRGB")
    smoke_tone_ramp.name = "PG_SmokeToneRamp"
    smoke_tone_ramp.location = (380, 390)
    smoke_tone_ramp.color_ramp.elements[0].position = 0.0
    smoke_tone_ramp.color_ramp.elements[0].color = smoke_lit
    smoke_tone_ramp.color_ramp.elements[1].position = 1.0
    smoke_tone_ramp.color_ramp.elements[1].color = smoke_core
    nt.links.new(mr_smoke_tone.outputs["Result"], smoke_tone_ramp.inputs["Fac"])

    rgb_tint = nt.nodes.new("ShaderNodeRGB")
    rgb_tint.name = "PG_SmokeTint"
    rgb_tint.location = (380, 560)
    rgb_tint.outputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    mix_tint = nt.nodes.new("ShaderNodeMix")
    mix_tint.data_type = "RGBA"
    mix_tint.blend_type = "MULTIPLY"
    mix_tint.location = (520, 440)
    mix_tint.inputs["Factor"].default_value = 1.0
    nt.links.new(smoke_tone_ramp.outputs["Color"], mix_tint.inputs["A"])
    nt.links.new(rgb_tint.outputs["Color"], mix_tint.inputs["B"])
    nt.links.new(mix_tint.outputs["Result"], vol.inputs["Color"])

    rgb_shadow = nt.nodes.new("ShaderNodeRGB")
    rgb_shadow.name = "PG_ShadowTint"
    rgb_shadow.location = (480, 660)
    rgb_shadow.outputs["Color"].default_value = cfg.get("absorption_color", (0.45, 0.45, 0.48, 1.0))
    if "Absorption Color" in vol.inputs:
        nt.links.new(rgb_shadow.outputs["Color"], vol.inputs["Absorption Color"])

    val_aniso = nt.nodes.new("ShaderNodeValue")
    val_aniso.name = "PG_Anisotropy"
    val_aniso.location = (480, 780)
    val_aniso.outputs[0].default_value = 0.28
    if "Anisotropy" in vol.inputs:
        nt.links.new(val_aniso.outputs["Value"], vol.inputs["Anisotropy"])

    # Clear smoke inside luminous flame zone; keep thin dark charred soot veins ONLY in cool valleys of BIG_FIRE / FIREBALL
    is_charred = bool(cfg.get("charred_pockets", False))
    smoke_suppress = nt.nodes.new("ShaderNodeMapRange")
    smoke_suppress.clamp = True
    smoke_suppress.location = (180, 140)
    smoke_suppress.inputs["From Min"].default_value = 0.04 if is_charred else (0.04 if cfg.get("ribbon_fold", False) else 0.015)
    smoke_suppress.inputs["From Max"].default_value = 0.36 if is_charred else (0.34 if cfg.get("ribbon_fold", False) else 0.22)
    smoke_suppress.inputs["To Min"].default_value = 1.0
    default_suppress_min = 0.04 if is_charred else (0.005 if cfg.get("ribbon_fold", False) else 0.03)
    smoke_suppress.inputs["To Max"].default_value = float(cfg.get("smoke_suppress_min", default_suppress_min))
    nt.links.new(
        vinfo.outputs["Flame"] if cfg.get("ribbon_fold", False) else mr_flame_norm.outputs["Result"],
        smoke_suppress.inputs["Value"],
    )

    val_smoke_mult = nt.nodes.new("ShaderNodeValue")
    val_smoke_mult.name = "PG_SmokeMult"
    val_smoke_mult.location = (60, 290)
    val_smoke_mult.outputs[0].default_value = 1.0

    mul_smoke_base = nt.nodes.new("ShaderNodeMath")
    mul_smoke_base.operation = "MULTIPLY"
    mul_smoke_base.location = (190, 320)
    mul_smoke_base.inputs[1].default_value = cfg["smoke_mul"]
    nt.links.new(val_smoke_mult.outputs["Value"], mul_smoke_base.inputs[0])

    mul_smoke_density = nt.nodes.new("ShaderNodeMath")
    mul_smoke_density.operation = "MULTIPLY"
    mul_smoke_density.location = (330, 280)
    nt.links.new(mul_den_detail.outputs["Value"], mul_smoke_density.inputs[0])
    nt.links.new(mul_smoke_base.outputs["Value"], mul_smoke_density.inputs[1])

    mul_smoke_final = nt.nodes.new("ShaderNodeMath")
    mul_smoke_final.operation = "MULTIPLY"
    mul_smoke_final.location = (480, 200)
    nt.links.new(mul_smoke_density.outputs["Value"], mul_smoke_final.inputs[0])
    nt.links.new(smoke_suppress.outputs["Result"], mul_smoke_final.inputs[1])
    nt.links.new(mul_smoke_final.outputs["Value"], vol.inputs["Density"])

    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def update_pyro_lookdev(
    fire_mult: float,
    smoke_mult: float,
    mat: Optional[bpy.types.Material] = None,
    temp_shift: Optional[float] = None,
    smoke_tint: Optional[Tuple[float, float, float]] = None,
    blackbody_blend: Optional[float] = None,
    shadow_tint: Optional[Tuple[float, float, float]] = None,
    anisotropy: Optional[float] = None,
    pyro_detail_scale: Optional[float] = None,
    blue_base: Optional[float] = None,
) -> None:
    """Update live Look-Dev parameters across pyro volume materials with dirty-state caching."""
    sm_tint = tuple(round(float(v), 5) for v in smoke_tint[:3]) if smoke_tint is not None and len(smoke_tint) >= 3 else None
    sh_tint = tuple(round(float(v), 5) for v in shadow_tint[:3]) if shadow_tint is not None and len(shadow_tint) >= 3 else None
    state_key = (
        round(float(fire_mult), 5),
        round(float(smoke_mult), 5),
        round(float(temp_shift), 5) if temp_shift is not None else None,
        sm_tint,
        round(float(blackbody_blend), 5) if blackbody_blend is not None else None,
        sh_tint,
        round(float(anisotropy), 5) if anisotropy is not None else None,
        round(float(pyro_detail_scale), 5) if pyro_detail_scale is not None else None,
        round(float(blue_base), 5) if blue_base is not None else None,
    )
    if mat is not None:
        mats = [mat]
    else:
        mats = [
            m
            for m in bpy.data.materials
            if getattr(m, "node_tree", None) is not None and m.node_tree.nodes.get("PG_FireMult") is not None
        ]
    for m in mats:
        nt = getattr(m, "node_tree", None)
        if nt is None:
            continue
        mname = getattr(m, "name", "")
        if _LAST_LOOKDEV_STATE.get(mname) == state_key:
            continue
        _LAST_LOOKDEV_STATE[mname] = state_key
        nf = nt.nodes.get("PG_FireMult")
        if nf is not None:
            nf.outputs[0].default_value = float(fire_mult)
        ns = nt.nodes.get("PG_SmokeMult")
        if ns is not None:
            ns.outputs[0].default_value = float(smoke_mult)
        if temp_shift is not None:
            nts = nt.nodes.get("PG_TempShift")
            if nts is not None:
                nts.outputs[0].default_value = float(temp_shift)
        if sm_tint is not None:
            ntc = nt.nodes.get("PG_SmokeTint")
            if ntc is not None:
                ntc.outputs["Color"].default_value = (
                    float(smoke_tint[0]),
                    float(smoke_tint[1]),
                    float(smoke_tint[2]),
                    1.0,
                )
        if blackbody_blend is not None:
            nbb = nt.nodes.get("PG_BlackbodyBlend")
            if nbb is not None:
                nbb.outputs[0].default_value = max(0.0, min(1.0, float(blackbody_blend)))
        if sh_tint is not None:
            nsh = nt.nodes.get("PG_ShadowTint")
            if nsh is not None:
                nsh.outputs["Color"].default_value = (
                    float(shadow_tint[0]),
                    float(shadow_tint[1]),
                    float(shadow_tint[2]),
                    1.0,
                )
        if anisotropy is not None:
            nan = nt.nodes.get("PG_Anisotropy")
            if nan is not None:
                nan.outputs[0].default_value = max(-0.85, min(0.85, float(anisotropy)))
        if pyro_detail_scale is not None:
            nds = nt.nodes.get("PG_PyroDetailScale")
            if nds is not None:
                nds.outputs[0].default_value = max(0.2, min(4.0, float(pyro_detail_scale)))
        if blue_base is not None:
            nbl = nt.nodes.get("PG_PremixedBlueBase")
            if nbl is not None:
                nbl.outputs[0].default_value = max(0.0, float(blue_base))


def update_pyro_material_time(frame: float) -> None:
    """Advance upward-drifting micro-detail noise coordinates across pyro materials once per frame."""
    global _LAST_TIME_KEY
    f_round = round(float(frame), 4)
    pg_mats = [m for m in bpy.data.materials if getattr(m, "name", "").startswith("PG_")]
    key = (f_round, tuple(m.name for m in pg_mats))
    if _LAST_TIME_KEY == key:
        return
    _LAST_TIME_KEY = key
    w_val = f_round * 0.028
    shift_z = -f_round * 0.032
    for mat in pg_mats:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        ts = nt.nodes.get("PG_TimeShift")
        if ts is not None and len(ts.inputs) > 1:
            ts.inputs[1].default_value = (0.0, 0.0, shift_z)
        noise = nt.nodes.get("PG_DetailNoise")
        if noise is not None and getattr(noise, "noise_dimensions", "3D") == "4D" and "W" in noise.inputs:
            noise.inputs["W"].default_value = w_val
