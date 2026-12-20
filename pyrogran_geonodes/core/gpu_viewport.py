"""Native Blender 5.3 Vulkan/OpenGL 3D GPU volumetric fire & smoke viewport renderer."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import bpy
    from bpy.app.handlers import persistent as _persistent
except ImportError:  # pragma: no cover - unit tests outside Blender
    bpy = None

    def _persistent(fn):  # type: ignore[misc]
        return fn

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except ImportError:  # pragma: no cover - headless / non-Blender Python
    gpu = None
    batch_for_shader = None

from . import shader_builder as sb


VIEWPORT_MODE_QUALITY = "GPU_QUALITY"
VIEWPORT_MODE_60FPS = "GPU_60FPS"
VIEWPORT_MODE_CINEMA = "CINEMA"

_VALID_MODES = {
    VIEWPORT_MODE_QUALITY,
    VIEWPORT_MODE_60FPS,
    VIEWPORT_MODE_CINEMA,
}

_MODE_ALIASES = {
    "GPU_QUALITY": VIEWPORT_MODE_QUALITY,
    "GPU_60FPS": VIEWPORT_MODE_60FPS,
    "CINEMA": VIEWPORT_MODE_CINEMA,
    "BALANCED": VIEWPORT_MODE_QUALITY,
    "ULTRA_60FPS": VIEWPORT_MODE_60FPS,
}

_VIEWPORT_MODE: str = VIEWPORT_MODE_QUALITY
_IS_RENDERING: bool = False
_SHADED_VIEWPORT_TYPES = ("MATERIAL", "RENDERED")

_DRAW_HANDLE: Any = None
_HANDLERS_REGISTERED: bool = False

_VOL_SHADER: Any = None
_VOL_BATCH: Any = None
_BLIT_SHADER: Any = None
_BLIT_BATCH: Any = None
_SPARK_SHADER: Any = None
_TEX_NOISE_3D: Any = None
_OFFSCREENS: Dict[int, Tuple[int, int, Any]] = {}
_SOLVER_VOLUMES: Dict[str, Dict[str, Any]] = {}
_SAVED_EEVEE_SETTINGS: Dict[int, Dict[str, Any]] = {}


def normalize_viewport_mode(mode: str) -> str:
    """Map canonical or legacy viewport mode tokens to supported mode names."""
    return _MODE_ALIASES.get(str(mode or "").upper(), VIEWPORT_MODE_QUALITY)


def should_draw_for_shading_type(shading_type: Optional[str]) -> bool:
    """Only draw GPU volumetric fire/smoke shaders in Material Preview and Rendered shading."""
    return str(shading_type or "") in _SHADED_VIEWPORT_TYPES


def get_viewport_mode() -> str:
    """Return active viewport rendering mode."""
    return _VIEWPORT_MODE


def set_viewport_mode(mode: str) -> str:
    """Set active viewport rendering mode and sync SpaceView3D draw handler."""
    global _VIEWPORT_MODE
    _VIEWPORT_MODE = normalize_viewport_mode(mode)
    if bpy is not None and not getattr(bpy.app, "background", False):
        if _VIEWPORT_MODE in (VIEWPORT_MODE_QUALITY, VIEWPORT_MODE_60FPS):
            _ensure_draw_handler()
        else:
            _free_all_offscreens()
    return _VIEWPORT_MODE


def is_gpu_viewport_active() -> bool:
    """Return True when real-time GPU Direct viewport rendering should bypass GN OpenVDB."""
    if bpy is None or gpu is None or batch_for_shader is None:
        return False
    if getattr(bpy.app, "background", False):
        return False
    if _IS_RENDERING:
        return False
    return _VIEWPORT_MODE in (VIEWPORT_MODE_QUALITY, VIEWPORT_MODE_60FPS)


def _periodic_value_noise_3d(n: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a seamless periodic [0, 1] 3D value noise volume of size (n, n, n)."""
    grid = rng.random((freq, freq, freq), dtype=np.float32)
    coords = (np.arange(n, dtype=np.float32) * float(freq)) / float(n)
    i0 = np.floor(coords).astype(np.int32) % freq
    i1 = (i0 + 1) % freq
    f = coords - np.floor(coords)
    u = (f * f * (3.0 - 2.0 * f)).astype(np.float32)

    ux = u[None, None, :]
    uy = u[None, :, None]
    uz = u[:, None, None]

    z0, z1 = i0[:, None, None], i1[:, None, None]
    y0, y1 = i0[None, :, None], i1[None, :, None]
    x0, x1 = i0[None, None, :], i1[None, None, :]

    c000 = grid[z0, y0, x0]
    c100 = grid[z0, y0, x1]
    c010 = grid[z0, y1, x0]
    c110 = grid[z0, y1, x1]
    c001 = grid[z1, y0, x0]
    c101 = grid[z1, y0, x1]
    c011 = grid[z1, y1, x0]
    c111 = grid[z1, y1, x1]

    c00 = c000 + (c100 - c000) * ux
    c10 = c010 + (c110 - c010) * ux
    c01 = c001 + (c101 - c001) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    return c0 + (c1 - c0) * uz


def _periodic_worley_inv_3d(n: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """Generate seamless inverted Worley cellular F1 noise (cauliflower billows) in [0, 1]."""
    pts = (
        np.stack(
            np.meshgrid(
                np.arange(cells, dtype=np.float32),
                np.arange(cells, dtype=np.float32),
                np.arange(cells, dtype=np.float32),
                indexing="ij",
            ),
            axis=-1,
        )
        + 0.15
        + 0.70 * rng.random((cells, cells, cells, 3), dtype=np.float32)
    ) / float(cells)
    flat_pts = pts.reshape(-1, 3)

    g = np.arange(n, dtype=np.float32) / float(n)
    gz, gy, gx = np.meshgrid(g, g, g, indexing="ij")
    vpos = np.stack((gz.ravel(), gy.ravel(), gx.ravel()), axis=-1)

    d = np.abs(vpos[:, None, :] - flat_pts[None, :, :])
    d = np.minimum(d, 1.0 - d)
    min_d2 = np.min(np.sum(d * d, axis=-1), axis=1)
    max_r = math.sqrt(3.0) * 0.5 / float(cells)
    worley = 1.0 - np.clip(np.sqrt(min_d2) / max_r, 0.0, 1.0)
    return worley.reshape(n, n, n).astype(np.float32)


def _build_noise_lut_3d(n: int = 32) -> np.ndarray:
    """Build tileable (n, n, n, 4) float32 3D LUT: [FBM, InvWorley, RidgedCurl, FineWisp]."""
    rng = np.random.default_rng(4217)
    fbm = (
        0.54 * _periodic_value_noise_3d(n, 4, rng)
        + 0.30 * _periodic_value_noise_3d(n, 8, rng)
        + 0.16 * _periodic_value_noise_3d(n, 16, rng)
    )
    worley = 0.68 * _periodic_worley_inv_3d(n, 4, rng) + 0.32 * _periodic_worley_inv_3d(n, 6, rng)
    curl_base = 0.52 * _periodic_value_noise_3d(n, 4, rng) + 0.48 * _periodic_value_noise_3d(n, 8, rng)
    ridged = 1.0 - np.abs(2.0 * curl_base - 1.0)
    wisp = 0.42 * _periodic_value_noise_3d(n, 8, rng) + 0.58 * _periodic_value_noise_3d(n, 16, rng)

    lut = np.stack((fbm, worley, ridged, wisp), axis=-1).astype(np.float32)
    for c in range(4):
        ch = lut[..., c]
        lo = float(np.percentile(ch, 2.0))
        hi = float(np.percentile(ch, 98.0))
        if hi > lo + 1e-4:
            lut[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        else:
            lut[..., c] = np.clip(ch, 0.0, 1.0)
    return np.ascontiguousarray(lut, dtype=np.float32)


def _ensure_noise_lut() -> Any:
    """Lazily allocate and upload the shared 32^3 RGBA16F periodic 3D noise texture."""
    global _TEX_NOISE_3D
    if _TEX_NOISE_3D is not None or gpu is None:
        return _TEX_NOISE_3D
    n = 32
    lut = _build_noise_lut_3d(n)
    buf = gpu.types.Buffer("FLOAT", lut.size, lut.ravel())
    _TEX_NOISE_3D = gpu.types.GPUTexture((n, n, n), format="RGBA16F", data=buf)
    return _TEX_NOISE_3D


def _ensure_shaders_and_batches() -> None:
    """Compile and cache Vulkan/OpenGL UBO raymarcher, blit shader, and spark streak shader."""
    global _VOL_SHADER, _VOL_BATCH, _BLIT_SHADER, _BLIT_BATCH, _SPARK_SHADER
    if gpu is None or batch_for_shader is None:
        return

    if _VOL_SHADER is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(
            "struct PyroUBO {\n"
            "    mat4 mvp;\n"
            "    vec4 cam_time;\n"
            "    vec4 bmin_style;\n"
            "    vec4 bmax_steps;\n"
            "    vec4 fire_light;\n"
            "    vec4 lookdev_a;\n"
            "    vec4 lookdev_b;\n"
            "    vec4 lookdev_c;\n"
            "    vec4 smoke_col;\n"
            "    vec4 shadow_col;\n"
            "    vec4 key_light;\n"
            "    vec4 palette0;\n"
            "    vec4 palette1;\n"
            "    vec4 palette2;\n"
            "    vec4 palette3;\n"
            "    vec4 palette4;\n"
            "};\n"
        )
        info.uniform_buf(0, "PyroUBO", "ubo")
        info.sampler(0, "FLOAT_3D", "u_vol")
        info.sampler(1, "FLOAT_3D", "u_noise")
        info.vertex_in(0, "VEC3", "pos")
        vs_out = gpu.types.GPUStageInterfaceInfo("pyro_vol_if")
        vs_out.smooth("VEC3", "v_wpos")
        info.vertex_out(vs_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(
            "void main() {\n"
            "    vec3 wp = mix(ubo.bmin_style.xyz, ubo.bmax_steps.xyz, pos);\n"
            "    v_wpos = wp;\n"
            "    gl_Position = ubo.mvp * vec4(wp, 1.0);\n"
            "}\n"
        )
        info.fragment_source(
            "vec3 eval_palette(float t) {\n"
            "    float c = clamp(t, 0.0, 1.0);\n"
            "    if (c <= ubo.palette1.w) {\n"
            "        float f = clamp((c - ubo.palette0.w) / max(1e-4, ubo.palette1.w - ubo.palette0.w), 0.0, 1.0);\n"
            "        return mix(ubo.palette0.rgb, ubo.palette1.rgb, f);\n"
            "    }\n"
            "    if (c <= ubo.palette2.w) {\n"
            "        float f = clamp((c - ubo.palette1.w) / max(1e-4, ubo.palette2.w - ubo.palette1.w), 0.0, 1.0);\n"
            "        return mix(ubo.palette1.rgb, ubo.palette2.rgb, f);\n"
            "    }\n"
            "    if (c <= ubo.palette3.w) {\n"
            "        float f = clamp((c - ubo.palette2.w) / max(1e-4, ubo.palette3.w - ubo.palette2.w), 0.0, 1.0);\n"
            "        return mix(ubo.palette2.rgb, ubo.palette3.rgb, f);\n"
            "    }\n"
            "    float f = clamp((c - ubo.palette3.w) / max(1e-4, ubo.palette4.w - ubo.palette3.w), 0.0, 1.0);\n"
            "    return mix(ubo.palette3.rgb, ubo.palette4.rgb, f);\n"
            "}\n"
            "\n"
            "vec3 kelvin_approx(float K) {\n"
            "    float t = clamp(K, 550.0, 6500.0) * 0.01;\n"
            "    float r = (t <= 66.0) ? 1.0 : clamp(1.292936 * pow(max(0.01, t - 60.0), -0.1332047), 0.0, 1.0);\n"
            "    float g = (t <= 66.0)\n"
            "        ? clamp(0.3900815 * log(max(1.0, t)) - 0.6318414, 0.0, 1.0)\n"
            "        : clamp(1.129891 * pow(max(0.01, t - 60.0), -0.0755148), 0.0, 1.0);\n"
            "    float b = (t >= 66.0) ? 1.0 : ((t <= 19.0) ? 0.0 : clamp(0.5432067 * log(max(1.0, t - 10.0)) - 1.196254, 0.0, 1.0));\n"
            "    float glow = smoothstep(520.0, 1650.0, K);\n"
            "    return vec3(r * glow, g * smoothstep(750.0, 2200.0, K), b * smoothstep(1600.0, 3800.0, K));\n"
            "}\n"
            "\n"
            "vec3 aces_tonemap(vec3 x) {\n"
            "    const float a = 2.51;\n"
            "    const float b = 0.03;\n"
            "    const float c = 2.43;\n"
            "    const float d = 0.59;\n"
            "    const float e = 0.14;\n"
            "    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);\n"
            "}\n"
            "\n"
            "void main() {\n"
            "    vec3 bmin = ubo.bmin_style.xyz;\n"
            "    vec3 bmax = ubo.bmax_steps.xyz;\n"
            "    vec3 ro = ubo.cam_time.xyz;\n"
            "    vec3 rd = normalize(v_wpos - ro);\n"
            "    vec3 invR = 1.0 / (rd + vec3(1e-7));\n"
            "    vec3 t0 = (bmin - ro) * invR;\n"
            "    vec3 t1 = (bmax - ro) * invR;\n"
            "    float tE = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));\n"
            "    float tX = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));\n"
            "    if (tX <= tE) discard;\n"
            "\n"
            "    float n_steps_f = clamp(ubo.bmax_steps.w, 18.0, 56.0);\n"
            "    int n_steps = int(n_steps_f);\n"
            "    float dt = (tX - tE) / n_steps_f;\n"
            "    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));\n"
            "    float t = tE + jit * dt;\n"
            "\n"
            "    vec3 invS = 1.0 / max(bmax - bmin, vec3(1e-4));\n"
            "    vec3 ldir = normalize(ubo.key_light.xyz);\n"
            "    float g = clamp(ubo.lookdev_b.x, -0.75, 0.85);\n"
            "    float cos_th = dot(rd, ldir);\n"
            "    float hg = (1.0 - g * g) / max(0.08, pow(1.0 + g * g - 2.0 * g * cos_th, 1.5)) * 0.55;\n"
            "    float phase = clamp(hg, 0.40, 2.35);\n"
            "\n"
            "    float dscale = max(0.35, ubo.lookdev_b.y);\n"
            "    float tm = ubo.cam_time.w;\n"
            "    float is_char_fb = step(0.5, ubo.lookdev_c.x);\n"
            "    float fl_erode = ubo.lookdev_c.y;\n"
            "    float sm_erode = ubo.lookdev_c.z;\n"
            "    float blue_fac = ubo.lookdev_b.z;\n"
            "    float is_pure_smoke = step(0.5, ubo.lookdev_c.w);\n"
            "    float smoke_sigma = ubo.smoke_col.w * ubo.lookdev_a.y;\n"
            "    float emit_gain = ubo.shadow_col.w * ubo.lookdev_a.x * 0.056;\n"
            "\n"
            "    vec3 acc_col = vec3(0.0);\n"
            "    float tr = 1.0;\n"
            "    for (int i = 0; i < 56; ++i) {\n"
            "        if (i >= n_steps || tr < 0.015) break;\n"
            "        vec3 p = ro + rd * t;\n"
            "        vec3 uvw = (p - bmin) * invS;\n"
            "        vec3 ef = min(uvw, 1.0 - uvw) * 28.0;\n"
            "        float box_edge = clamp(min(min(ef.x, ef.y), ef.z), 0.0, 1.0);\n"
            "        vec4 s = texture(u_vol, clamp(uvw, vec3(0.012), vec3(0.988)));\n"
            "\n"
            "        if ((s.x > 0.005 || s.y > 0.005) && box_edge > 0.005) {\n"
            "            vec3 q1 = p * vec3(1.15, 1.15, 0.48) * dscale + vec3(0.0, 0.0, -tm * 1.35);\n"
            "            vec4 n1 = texture(u_noise, fract(q1));\n"
            "            vec3 q2 = p * vec3(2.85, 2.85, 1.55) * dscale + vec3((n1.x - 0.5) * 0.32, (n1.y - 0.5) * 0.32, -tm * 2.55);\n"
            "            vec4 n2 = texture(u_noise, fract(q2));\n"
            "\n"
            "            float h_prog = clamp(uvw.z, 0.0, 1.0);\n"
            "            float fl_n = n1.x * 0.52 + n2.a * 0.48;\n"
            "            float h_erode = fl_erode * (0.42 + 1.55 * h_prog);\n"
            "            float fl = max(0.0, s.y * box_edge - (1.0 - fl_n) * h_erode);\n"
            "            float rib = pow(clamp(n1.z * 0.56 + n2.z * 0.44, 0.0, 1.0), 2.15);\n"
            "            float fl_rich = fl * mix(0.42, 1.72, rib);\n"
            "            if (is_pure_smoke > 0.5) {\n"
            "                fl = 0.0;\n"
            "                fl_rich = 0.0;\n"
            "            }\n"
            "\n"
            "            float sm_n = n1.y * 0.58 + n2.y * 0.42;\n"
            "            float den = max(0.0, s.x * box_edge - (1.0 - sm_n) * sm_erode);\n"
            "            den *= (0.62 + 1.30 * sm_n);\n"
            "            if (is_char_fb > 0.5) {\n"
            "                den *= (0.70 + 0.90 * sm_n);\n"
            "                den *= mix(1.0, 0.08, clamp(fl * 2.8, 0.0, 1.0));\n"
            "            } else if (fl > 0.04) {\n"
            "                den *= mix(1.0, 0.22, clamp(fl * 2.2, 0.0, 1.0));\n"
            "            }\n"
            "\n"
            "            float step_tau = den * smoke_sigma * dt * 0.46;\n"
            "            float step_alpha = 1.0 - exp(-step_tau);\n"
            "            vec3 smoke_scatter = vec3(0.0);\n"
            "            if (den > 0.008) {\n"
            "                float sd1 = texture(u_vol, clamp(uvw + ldir * 0.09, vec3(0.012), vec3(0.988))).x;\n"
            "                float sd2 = texture(u_vol, clamp(uvw + ldir * 0.22, vec3(0.012), vec3(0.988))).x;\n"
            "                float sh_tr = exp(-(sd1 * 0.45 + sd2 * 0.55) * smoke_sigma * 0.45);\n"
            "                float soot_shade = mix(0.38, 1.0, is_pure_smoke);\n"
            "                vec3 lit = ubo.smoke_col.rgb * soot_shade * (0.14 + 0.95 * sh_tr * phase);\n"
            "                vec3 soot_albedo = mix(ubo.shadow_col.rgb, lit, clamp(sh_tr * 0.85 + 0.10, 0.0, 1.0));\n"
            "\n"
            "                vec3 fv = p - ubo.fire_light.xyz;\n"
            "                float fdist2 = dot(fv, fv) + 0.12;\n"
            "                float ug = ubo.fire_light.w * clamp(1.0 - fl * 3.0, 0.0, 1.0) * smoothstep(380.0, 920.0, s.z) / (fdist2 * fdist2);\n"
            "                vec3 underglow = vec3(1.0, 0.24, 0.02) * clamp(ug * 0.25, 0.0, 0.70);\n"
            "                smoke_scatter = (soot_albedo + underglow) * step_alpha;\n"
            "            }\n"
            "\n"
            "            vec3 flame_emit = vec3(0.0);\n"
            "            if (fl_rich > 0.004) {\n"
            "                float tempK = s.z + ubo.lookdev_a.z;\n"
            "                float fl_norm = fl_rich / (1.0 + 0.55 * fl_rich);\n"
            "                float t_norm = clamp((tempK - 520.0) / 2550.0, 0.0, 1.0);\n"
            "                float t_ramp = clamp(pow(clamp(fl_norm * 0.58 + t_norm * 0.42, 0.0, 1.0), 1.32), 0.0, 1.0);\n"
            "                vec3 p_col = eval_palette(t_ramp);\n"
            "                vec3 bb_col = kelvin_approx(tempK);\n"
            "                vec3 f_col = mix(p_col, bb_col, clamp(ubo.lookdev_a.w, 0.0, 1.0));\n"
            "                float em = pow(clamp(fl_rich, 0.0, 3.0), 2.05) * emit_gain;\n"
            "                if (blue_fac > 0.01) {\n"
            "                    float bw = blue_fac * smoothstep(2350.0, 3050.0, tempK) * (1.0 - smoothstep(3350.0, 3950.0, tempK));\n"
            "                    f_col = mix(f_col, vec3(0.02, 0.22, 1.0), bw * 0.92);\n"
            "                    em *= mix(1.0, 0.30, bw);\n"
            "                }\n"
            "                flame_emit = f_col * em * dt * 1.45;\n"
            "            }\n"
            "\n"
            "            float fl_opt = 1.0 - exp(-fl_rich * 0.52 * dt);\n"
            "            float comb_alpha = clamp(step_alpha + (1.0 - step_alpha) * fl_opt, 0.0, 1.0);\n"
            "            acc_col += tr * (smoke_scatter + flame_emit);\n"
            "            tr *= (1.0 - comb_alpha);\n"
            "        }\n"
            "        t += dt;\n"
            "    }\n"
            "    float alpha = clamp(1.0 - tr, 0.0, 1.0);\n"
            "    vec3 mapped = aces_tonemap(acc_col * 1.08);\n"
            "    fragColor = vec4(mapped, alpha);\n"
            "}\n"
        )
        _VOL_SHADER = gpu.shader.create_from_info(info)
        verts = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
        ]
        tris = [
            (0, 2, 1), (0, 3, 2),
            (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4),
            (2, 3, 7), (2, 7, 6),
            (0, 4, 7), (0, 7, 3),
            (1, 2, 6), (1, 6, 5),
        ]
        _VOL_BATCH = batch_for_shader(_VOL_SHADER, "TRIS", {"pos": verts}, indices=tris)

    if _BLIT_SHADER is None:
        b_info = gpu.types.GPUShaderCreateInfo()
        b_info.sampler(0, "FLOAT_2D", "u_tex")
        b_info.vertex_in(0, "VEC2", "pos")
        bv_out = gpu.types.GPUStageInterfaceInfo("pyro_blit_if")
        bv_out.smooth("VEC2", "v_uv")
        b_info.vertex_out(bv_out)
        b_info.fragment_out(0, "VEC4", "fragColor")
        b_info.vertex_source("void main() { v_uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }\n")
        b_info.fragment_source("void main() { fragColor = texture(u_tex, v_uv); }\n")
        _BLIT_SHADER = gpu.shader.create_from_info(b_info)
        _BLIT_BATCH = batch_for_shader(
            _BLIT_SHADER,
            "TRIS",
            {"pos": [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]},
        )

    if _SPARK_SHADER is None:
        s_info = gpu.types.GPUShaderCreateInfo()
        s_info.typedef_source("struct SparkUBO { mat4 mvp; vec4 cam_size; };\n")
        s_info.uniform_buf(0, "SparkUBO", "subo")
        s_info.vertex_in(0, "VEC3", "pos")
        s_info.vertex_in(1, "VEC3", "vel")
        s_info.vertex_in(2, "VEC2", "uv_temp")
        sv_out = gpu.types.GPUStageInterfaceInfo("pyro_spark_if")
        sv_out.smooth("VEC2", "v_uv")
        sv_out.smooth("FLOAT", "v_temp")
        s_info.vertex_out(sv_out)
        s_info.fragment_out(0, "VEC4", "fragColor")
        s_info.vertex_source(
            "void main() {\n"
            "    vec3 to_cam = normalize(subo.cam_size.xyz - pos);\n"
            "    float spd = length(vel);\n"
            "    vec3 vdir = (spd > 1e-4) ? (vel / spd) : vec3(0.0, 0.0, 1.0);\n"
            "    vec3 side = cross(vdir, to_cam);\n"
            "    float sl = length(side);\n"
            "    side = (sl > 1e-4) ? (side / sl) : vec3(1.0, 0.0, 0.0);\n"
            "    float r = subo.cam_size.w * 0.58;\n"
            "    float streak = min(0.11, max(r * 1.4, spd * 0.012 * abs(uv_temp.x)));\n"
            "    float u = uv_temp.x;\n"
            "    float along = (u > 0.0) ? r : -streak;\n"
            "    vec3 wp = pos + vdir * along + side * (uv_temp.y > 0.5 ? r : -r);\n"
            "    v_uv = vec2(step(0.0, u), uv_temp.y);\n"
            "    v_temp = fract(abs(uv_temp.x));\n"
            "    gl_Position = subo.mvp * vec4(wp, 1.0);\n"
            "}\n"
        )
        s_info.fragment_source(
            "void main() {\n"
            "    vec2 d = vec2((v_uv.x - 0.68) * 1.55, v_uv.y * 2.0 - 1.0);\n"
            "    float core = exp(-dot(d, d) * 3.8);\n"
            "    if (core < 0.05) discard;\n"
            "    float heat = clamp(v_temp * 1.15, 0.0, 1.0);\n"
            "    vec3 c_cool = vec3(0.85, 0.06, 0.005);\n"
            "    vec3 c_mid = vec3(1.0, 0.30, 0.02);\n"
            "    vec3 c_hot = vec3(1.0, 0.80, 0.24);\n"
            "    vec3 col = (heat < 0.5 ? mix(c_cool, c_mid, heat * 2.0) : mix(c_mid, c_hot, (heat - 0.5) * 2.0)) * (core * (0.65 + 1.45 * heat));\n"
            "    fragColor = vec4(col, core * smoothstep(0.05, 0.28, heat));\n"
            "}\n"
        )
        _SPARK_SHADER = gpu.shader.create_from_info(s_info)


def _free_all_offscreens() -> None:
    """Release cached GPUOffScreen instances."""
    for _, _, off in list(_OFFSCREENS.values()):
        try:
            off.free()
        except Exception:
            pass
    _OFFSCREENS.clear()


def _get_or_create_offscreen(area_key: int, w: int, h: int) -> Any:
    """Return cached RGBA16F GPUOffScreen resized to exact target pixels."""
    w = max(16, int(w))
    h = max(16, int(h))
    cached = _OFFSCREENS.get(area_key)
    if cached is not None:
        cw, ch, off = cached
        if cw == w and ch == h:
            return off
        try:
            off.free()
        except Exception:
            pass
    off = gpu.types.GPUOffScreen(w, h, format="RGBA16F")
    _OFFSCREENS[area_key] = (w, h, off)
    return off


def _extract_palette_uniforms(style_name: str, smoke_tint: Tuple[float, ...], shadow_tint: Tuple[float, ...]) -> Dict[str, Any]:
    """Read flame style ramp stops and color parameters directly from shader_builder.FLAME_STYLES."""
    style_key = str(style_name or "BLACKBODY")
    cfg = sb.FLAME_STYLES.get(style_key, sb.FLAME_STYLES.get("BLACKBODY", {}))
    stops = list(cfg.get("ramp_stops", [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.16, (0.72, 0.02, 0.00, 1.0)),
        (0.42, (1.00, 0.16, 0.005, 1.0)),
        (0.72, (1.00, 0.52, 0.025, 1.0)),
        (0.95, (1.00, 0.92, 0.52, 1.0)),
    ]))
    if len(stops) < 5:
        while len(stops) < 5:
            stops.append(stops[-1])
    elif len(stops) > 5:
        idxs = [0, 1, len(stops) // 2, len(stops) - 2, len(stops) - 1]
        stops = [stops[i] for i in idxs]

    pal = []
    for pos, col in stops[:5]:
        pal.append((float(col[0]), float(col[1]), float(col[2]), float(pos)))

    sc = cfg.get("smoke_color", (0.34, 0.35, 0.38, 1.0))
    shc = cfg.get("smoke_core_color", (0.04, 0.04, 0.05, 1.0))
    st = smoke_tint if len(smoke_tint) >= 3 else (1.0, 1.0, 1.0)
    sht = shadow_tint if len(shadow_tint) >= 3 else (1.0, 1.0, 1.0)

    is_laminar = style_key in ("CANDLE", "BLUE", "BLUE_GAS")
    is_char_fb = style_key in ("FIREBALL", "BIG_FIRE") or bool(cfg.get("charred_pockets", False))
    is_pure_smoke = bool(cfg.get("pure_smoke", False))

    return {
        "pal": pal,
        "smoke_rgb": (float(sc[0]) * float(st[0]), float(sc[1]) * float(st[1]), float(sc[2]) * float(st[2])),
        "shadow_rgb": (float(shc[0]) * float(sht[0]), float(shc[1]) * float(sht[1]), float(shc[2]) * float(sht[2])),
        "smoke_mul": float(cfg.get("smoke_mul", 11.5)),
        "emission_mul": min(36.0, float(cfg.get("emission_mul", 18.0))),
        "is_char_fb": 1.0 if is_char_fb else 0.0,
        "fl_erode": 0.05 if is_laminar else (0.36 if is_char_fb else 0.48),
        "sm_erode": 0.06 if is_laminar else (0.18 if is_char_fb else 0.14),
        "is_pure_smoke": 1.0 if is_pure_smoke else 0.0,
    }


def _find_scene_key_light_dir(scene: Any) -> Tuple[float, float, float]:
    """Return normalized world vector toward brightest Sun/Area/Point light for volumetric shadows."""
    best_l = (0.42, -0.35, 0.84)
    if scene is None:
        return best_l
    best_energy = -1.0
    for obj in getattr(scene, "objects", ()):
        if getattr(obj, "type", "") != "LIGHT" or getattr(obj, "hide_viewport", False):
            continue
        ld = getattr(obj, "data", None)
        if ld is None:
            continue
        energy = float(getattr(ld, "energy", 0.0))
        if getattr(ld, "type", "") == "SUN":
            vec = obj.matrix_world.to_3x3().col[2]
            # Light travels along -Z in object space; vector TOWARD sun is +Z local.
            lx, ly, lz = float(vec[0]), float(vec[1]), float(vec[2])
            ln = math.sqrt(lx * lx + ly * ly + lz * lz)
            if ln > 1e-5:
                return (lx / ln, ly / ln, lz / ln)
        elif energy > best_energy:
            best_energy = energy
            pos = obj.matrix_world.translation
            ln = math.sqrt(float(pos[0]) ** 2 + float(pos[1]) ** 2 + float(pos[2]) ** 2)
            if ln > 1e-4:
                best_l = (float(pos[0]) / ln, float(pos[1]) / ln, max(0.25, float(pos[2]) / ln))
    ln = math.sqrt(best_l[0] ** 2 + best_l[1] ** 2 + best_l[2] ** 2)
    return (best_l[0] / ln, best_l[1] / ln, best_l[2] / ln)


def _build_spark_batch(
    parts_world: Optional[np.ndarray],
    pvels: Optional[np.ndarray],
    ptemps: Optional[np.ndarray],
    spark_streak: float,
) -> Tuple[Any, int]:
    """Pack world-space particles into camera-billboarded quad batches for _SPARK_SHADER."""
    if (
        _SPARK_SHADER is None
        or batch_for_shader is None
        or parts_world is None
        or parts_world.size == 0
    ):
        return None, 0

    n = min(int(parts_world.shape[0]), 900)
    if n <= 0:
        return None, 0

    pw = np.asarray(parts_world[:n], dtype=np.float32)
    if pvels is not None and pvels.shape[0] >= n:
        pv = np.asarray(pvels[:n], dtype=np.float32)
    else:
        pv = np.tile(np.array([[0.0, 0.0, 1.2]], dtype=np.float32), (n, 1))
    if ptemps is not None and ptemps.size >= n:
        pt = np.clip(np.asarray(ptemps[:n], dtype=np.float32).reshape(-1), 0.05, 0.98)
    else:
        pt = np.full((n,), 0.72, dtype=np.float32)

    # Encode streak sign in uv_temp.x magnitude (0.01..0.99 temp inside (-1, +1) side tags)
    s_scale = max(0.2, min(6.0, float(spark_streak)))
    pos_4 = np.repeat(pw, 4, axis=0)
    vel_4 = np.repeat(pv, 4, axis=0)

    # Corners: (-1, 0), (+1, 0), (+1, 1), (-1, 1) -> encode temp fraction inside |u|
    # Wait: shader uses |uv_temp.x| for BOTH streak_mult AND fract() temp!
    # Keep corner u sign (+ for head, - for tail) and encode temp cleanly inside (0.02..0.96).
    u_mag = np.where(s_scale > 0.01, s_scale, 0.25)
    # Better: pack side_sign * (floor_temp_plus_streak? No, keep separate! pack streak cleanly):
    # Shader reads `streak = abs(uv_temp.x)`, `heat = v_temp`, so set uv_temp.x = +/- s_scale
    # and uv_temp.y = corner_y + 10.0? Shader checks `uv_temp.y > 0.5`, and computes temp from uv_temp!
    # Wait: shader uses `v_temp = fract(abs(uv_temp.x))`.
    # So pass floor(s_scale) + temp*0.95 -> wait if s_scale = 2.2, fract is 0.2! Pass `floor(s_scale) + pt * 0.94`?
    # Better: round streak scale to integer bucket `round(clamp(s_scale, 1.0, 5.0))` + `pt * 0.92` so fract IS pt!
    st_bucket = float(max(1, min(6, int(round(s_scale)))))
    u_code = st_bucket + pt * 0.92  # fract(u_code) == pt * 0.92, abs(u_code) ~ spark_streak!

    uv_t = np.empty((n, 4, 2), dtype=np.float32)
    uv_t[:, 0, 0] = -u_code
    uv_t[:, 0, 1] = 0.0
    uv_t[:, 1, 0] = u_code
    uv_t[:, 1, 1] = 0.0
    uv_t[:, 2, 0] = u_code
    uv_t[:, 2, 1] = 1.0
    uv_t[:, 3, 0] = -u_code
    uv_t[:, 3, 1] = 1.0
    uv_flat = uv_t.reshape(-1, 2)

    base_idx = (np.arange(n, dtype=np.int32) * 4)[:, None]
    tris = np.array([[0, 1, 2, 0, 2, 3]], dtype=np.int32)
    idx = (base_idx + tris).reshape(-1, 3)

    batch = batch_for_shader(
        _SPARK_SHADER,
        "TRIS",
        {"pos": pos_4, "vel": vel_4, "uv_temp": uv_flat},
        indices=idx.tolist(),
    )
    return batch, n


def update_solver_volume(
    uid: str,
    bmin: Tuple[float, float, float],
    bmax: Tuple[float, float, float],
    dims: Tuple[int, int, int],
    rgba_zyx: np.ndarray,
    flame_style: str = "BLACKBODY",
    fire_mult: float = 1.0,
    smoke_mult: float = 1.0,
    temp_shift: float = 0.0,
    blackbody_blend: float = 0.65,
    anisotropy: float = 0.35,
    detail_scale: float = 1.0,
    blue_base: float = 0.70,
    smoke_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    shadow_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    fire_light_pos: Optional[Tuple[float, float, float]] = None,
    fire_light_strength: float = 1.0,
    time_offset: float = 0.0,
    parts_world: Optional[np.ndarray] = None,
    pvels: Optional[np.ndarray] = None,
    ptemps: Optional[np.ndarray] = None,
    spark_size: float = 0.005,
    spark_streak: float = 2.2,
) -> None:
    """Upload active voxel RGBA3D volume & ember sparks for one solver into GPU memory."""
    if gpu is None or batch_for_shader is None or not is_gpu_viewport_active():
        return
    _ensure_draw_handler()
    _ensure_shaders_and_batches()
    _ensure_noise_lut()

    bx, by, bz = int(dims[0]), int(dims[1]), int(dims[2])
    if bx <= 1 or by <= 1 or bz <= 1 or rgba_zyx is None or rgba_zyx.size == 0:
        remove_solver_volume(uid)
        return

    entry = _SOLVER_VOLUMES.get(uid)
    if entry is None:
        ubo_arr = np.zeros(76, dtype=np.float32)
        subo_arr = np.zeros(20, dtype=np.float32)
        entry = {
            "ubo_arr": ubo_arr,
            "ubo": gpu.types.GPUUniformBuf(ubo_arr),
            "subo_arr": subo_arr,
            "subo": gpu.types.GPUUniformBuf(subo_arr),
        }
        _SOLVER_VOLUMES[uid] = entry

    flat = np.ascontiguousarray(rgba_zyx, dtype=np.float32).ravel()
    buf = gpu.types.Buffer("FLOAT", flat.size, flat)
    entry["tex_vol"] = gpu.types.GPUTexture((bx, by, bz), format="RGBA16F", data=buf)
    entry["bmin"] = (float(bmin[0]), float(bmin[1]), float(bmin[2]))
    entry["bmax"] = (float(bmax[0]), float(bmax[1]), float(bmax[2]))
    entry["visible"] = True
    entry["style"] = str(flame_style or "BLACKBODY")
    entry["fire_mult"] = float(fire_mult)
    entry["smoke_mult"] = float(smoke_mult)
    entry["temp_shift"] = float(temp_shift)
    entry["blackbody_blend"] = float(blackbody_blend)
    entry["anisotropy"] = float(anisotropy)
    entry["detail_scale"] = float(detail_scale)
    entry["blue_base"] = float(blue_base)
    entry["smoke_tint"] = tuple(float(c) for c in smoke_tint[:3])
    entry["shadow_tint"] = tuple(float(c) for c in shadow_tint[:3])
    entry["time_offset"] = float(time_offset)
    if fire_light_pos is not None:
        entry["fire_light_pos"] = (float(fire_light_pos[0]), float(fire_light_pos[1]), float(fire_light_pos[2]))
    else:
        entry["fire_light_pos"] = (
            0.5 * (float(bmin[0]) + float(bmax[0])),
            0.5 * (float(bmin[1]) + float(bmax[1])),
            float(bmin[2]) + 0.28 * max(0.1, float(bmax[2]) - float(bmin[2])),
        )
    entry["fire_light_strength"] = float(fire_light_strength)

    spark_batch, spark_n = _build_spark_batch(parts_world, pvels, ptemps, spark_streak)
    entry["spark_batch"] = spark_batch
    entry["spark_count"] = spark_n
    entry["spark_size"] = max(0.002, float(spark_size))


def update_solver_lookdev(
    uid: str,
    flame_style: Optional[str] = None,
    fire_mult: Optional[float] = None,
    smoke_mult: Optional[float] = None,
    temp_shift: Optional[float] = None,
    blackbody_blend: Optional[float] = None,
    anisotropy: Optional[float] = None,
    detail_scale: Optional[float] = None,
    smoke_tint: Optional[Tuple[float, float, float]] = None,
    shadow_tint: Optional[Tuple[float, float, float]] = None,
) -> None:
    """Update live look-dev parameters for an active GPU volume without re-uploading voxels."""
    entry = _SOLVER_VOLUMES.get(uid)
    if entry is None:
        return
    if flame_style is not None:
        entry["style"] = str(flame_style or "BLACKBODY")
    if fire_mult is not None:
        entry["fire_mult"] = float(fire_mult)
    if smoke_mult is not None:
        entry["smoke_mult"] = float(smoke_mult)
    if temp_shift is not None:
        entry["temp_shift"] = float(temp_shift)
    if blackbody_blend is not None:
        entry["blackbody_blend"] = float(blackbody_blend)
    if anisotropy is not None:
        entry["anisotropy"] = float(anisotropy)
    if detail_scale is not None:
        entry["detail_scale"] = float(detail_scale)
    if smoke_tint is not None:
        entry["smoke_tint"] = tuple(float(c) for c in smoke_tint[:3])
    if shadow_tint is not None:
        entry["shadow_tint"] = tuple(float(c) for c in shadow_tint[:3])


def set_solver_visible(uid: str, visible: bool) -> None:
    """Toggle GPU viewport visibility for one solver entry."""
    entry = _SOLVER_VOLUMES.get(uid)
    if entry is not None:
        entry["visible"] = bool(visible)


def remove_solver_volume(uid: str) -> None:
    """Delete one solver's GPU viewport entry."""
    _SOLVER_VOLUMES.pop(uid, None)


def clear_all_gpu_volumes() -> None:
    """Clear all GPU viewport volume caches and offscreen targets."""
    _SOLVER_VOLUMES.clear()
    _free_all_offscreens()


def _draw_entry_volume_safe(entry: Dict[str, Any], mvp_t: np.ndarray, cam_xyz: Tuple[float, float, float], key_l: Tuple[float, float, float], steps: float) -> None:
    """Pack std140 UBO parameters and draw volume raymarch box."""
    tex_vol = entry.get("tex_vol")
    if tex_vol is None or _TEX_NOISE_3D is None or _VOL_SHADER is None or _VOL_BATCH is None:
        return
    if entry["ubo_arr"].size != 76:
        entry["ubo_arr"] = np.zeros(76, dtype=np.float32)
        entry["ubo"] = gpu.types.GPUUniformBuf(entry["ubo_arr"])

    bmin = entry["bmin"]
    bmax = entry["bmax"]
    pu = _extract_palette_uniforms(entry["style"], entry["smoke_tint"], entry["shadow_tint"])

    u = entry["ubo_arr"]
    u[0:16] = mvp_t
    u[16:20] = [cam_xyz[0], cam_xyz[1], cam_xyz[2], entry["time_offset"]]
    u[20:24] = [bmin[0], bmin[1], bmin[2], 0.0]
    u[24:28] = [bmax[0], bmax[1], bmax[2], float(steps)]
    flp = entry["fire_light_pos"]
    u[28:32] = [flp[0], flp[1], flp[2], entry["fire_light_strength"]]
    u[32:36] = [entry["fire_mult"], entry["smoke_mult"], entry["temp_shift"], entry["blackbody_blend"]]
    u[36:40] = [entry["anisotropy"], entry["detail_scale"], entry["blue_base"], 1.0]
    u[40:44] = [pu["is_char_fb"], pu["fl_erode"], pu["sm_erode"], pu["is_pure_smoke"]]
    sr = pu["smoke_rgb"]
    u[44:48] = [sr[0], sr[1], sr[2], pu["smoke_mul"]]
    shr = pu["shadow_rgb"]
    u[48:52] = [shr[0], shr[1], shr[2], pu["emission_mul"]]
    u[52:56] = [key_l[0], key_l[1], key_l[2], 0.22]
    pal = pu["pal"]
    u[56:60] = pal[0]
    u[60:64] = pal[1]
    u[64:68] = pal[2]
    u[68:72] = pal[3]
    u[72:76] = pal[4]

    ubo = entry["ubo"]
    ubo.update(u)
    _VOL_SHADER.bind()
    _VOL_SHADER.uniform_block("ubo", ubo)
    _VOL_SHADER.uniform_sampler("u_vol", tex_vol)
    _VOL_SHADER.uniform_sampler("u_noise", _TEX_NOISE_3D)
    _VOL_BATCH.draw(_VOL_SHADER)


def _draw_entry_sparks(entry: Dict[str, Any], mvp_t: np.ndarray, cam_xyz: Tuple[float, float, float]) -> None:
    """Draw additive velocity-streaked HDR ember sparks for one solver."""
    batch = entry.get("spark_batch")
    if batch is None or _SPARK_SHADER is None or entry.get("spark_count", 0) <= 0:
        return
    su = entry["subo_arr"]
    su[0:16] = mvp_t
    su[16:20] = [cam_xyz[0], cam_xyz[1], cam_xyz[2], entry.get("spark_size", 0.005)]
    subo = entry["subo"]
    subo.update(su)
    _SPARK_SHADER.bind()
    _SPARK_SHADER.uniform_block("subo", subo)
    batch.draw(_SPARK_SHADER)


def _is_cam_inside_box(cam: Tuple[float, float, float], bmin: Tuple[float, float, float], bmax: Tuple[float, float, float], margin: float = 0.08) -> bool:
    """Check whether camera position is inside or nearly touching an axis-aligned volume box."""
    return (
        (bmin[0] - margin) <= cam[0] <= (bmax[0] + margin)
        and (bmin[1] - margin) <= cam[1] <= (bmax[1] + margin)
        and (bmin[2] - margin) <= cam[2] <= (bmax[2] + margin)
    )


def _draw_view3d_callback() -> None:
    """SpaceView3D POST_VIEW draw callback executing real-time Vulkan/OpenGL raymarching."""
    if not is_gpu_viewport_active() or not _SOLVER_VOLUMES:
        return
    ctx = getattr(bpy, "context", None)
    if ctx is None:
        return
    area = getattr(ctx, "area", None)
    space = getattr(ctx, "space_data", None)
    if space is None and area is not None:
        spaces = getattr(area, "spaces", None)
        space = getattr(spaces, "active", None) if spaces is not None else None
    shading = getattr(space, "shading", None) if space is not None else None
    if not should_draw_for_shading_type(getattr(shading, "type", None)):
        return
    r3d = getattr(ctx, "region_data", None)
    region = getattr(ctx, "region", None)
    if r3d is None or region is None:
        return

    visible_entries: List[Dict[str, Any]] = [
        e for e in _SOLVER_VOLUMES.values() if e.get("visible", False) and e.get("tex_vol") is not None
    ]
    if not visible_entries:
        return

    _ensure_shaders_and_batches()
    _ensure_noise_lut()
    if _VOL_SHADER is None or _TEX_NOISE_3D is None:
        return

    mvp_t = np.array(r3d.perspective_matrix, dtype=np.float32).T.ravel()
    cam_v = r3d.view_matrix.inverted().translation
    cam_xyz = (float(cam_v[0]), float(cam_v[1]), float(cam_v[2]))
    key_l = _find_scene_key_light_dir(getattr(ctx, "scene", None))

    try:
        if _VIEWPORT_MODE == VIEWPORT_MODE_60FPS and _BLIT_SHADER is not None and _BLIT_BATCH is not None:
            area_key = area.as_pointer() if area is not None else 0
            ow = int(max(16, round(region.width * 0.6)))
            oh = int(max(16, round(region.height * 0.6)))
            off = _get_or_create_offscreen(area_key, ow, oh)
            with off.bind():
                fb = gpu.state.active_framebuffer_get()
                fb.clear(color=(0.0, 0.0, 0.0, 0.0))
                gpu.state.blend_set("ALPHA_PREMULT")
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(False)
                gpu.state.face_culling_set("FRONT")
                for e in visible_entries:
                    _draw_entry_volume_safe(e, mvp_t, cam_xyz, key_l, steps=24.0)

            gpu.state.face_culling_set("NONE")
            gpu.state.blend_set("ALPHA_PREMULT")
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            _BLIT_SHADER.bind()
            _BLIT_SHADER.uniform_sampler("u_tex", off.texture_color)
            _BLIT_BATCH.draw(_BLIT_SHADER)
        else:
            gpu.state.blend_set("ALPHA_PREMULT")
            gpu.state.depth_mask_set(False)
            for e in visible_entries:
                if _is_cam_inside_box(cam_xyz, e["bmin"], e["bmax"]):
                    gpu.state.face_culling_set("FRONT")
                    gpu.state.depth_test_set("NONE")
                else:
                    gpu.state.face_culling_set("BACK")
                    gpu.state.depth_test_set("LESS_EQUAL")
                _draw_entry_volume_safe(e, mvp_t, cam_xyz, key_l, steps=30.0)

        # Render additive velocity-streaked HDR embers after volumes
        has_sparks = any(e.get("spark_batch") is not None for e in visible_entries)
        if has_sparks and _SPARK_SHADER is not None:
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set("ADDITIVE")
            for e in visible_entries:
                _draw_entry_sparks(e, mvp_t, cam_xyz)
    finally:
        gpu.state.face_culling_set("NONE")
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def _ensure_draw_handler() -> None:
    """Install SpaceView3D POST_VIEW handler when running interactively."""
    global _DRAW_HANDLE
    if _DRAW_HANDLE is not None or bpy is None or gpu is None or getattr(bpy.app, "background", False):
        return
    try:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_view3d_callback, (), "WINDOW", "POST_VIEW")
    except Exception:
        _DRAW_HANDLE = None


def _remove_draw_handler() -> None:
    """Remove SpaceView3D draw handler cleanly."""
    global _DRAW_HANDLE
    if _DRAW_HANDLE is not None and bpy is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        except Exception:
            pass
    _DRAW_HANDLE = None


def _restore_viewport_after_render() -> None:
    """Restore real-time GPU Direct viewport drawing on the main thread after F12 finishes or cancels."""
    try:
        if bpy is None or _IS_RENDERING or not is_gpu_viewport_active():
            return None
        from . import solver_node as sn

        scene = getattr(bpy.context, "scene", None)
        if hasattr(sn, "restore_gpu_viewport_if_needed"):
            sn.restore_gpu_viewport_if_needed(scene)
    except Exception:
        pass
    return None


@_persistent
def _on_render_init(scene: Any = None, *_args: Any) -> None:
    """Restore Geometry Nodes OpenVDB outputs and sharp EEVEE volumetrics when render begins."""
    global _IS_RENDERING
    _IS_RENDERING = True
    try:
        from . import solver_node as sn

        target_scene = scene or (getattr(bpy.context, "scene", None) if bpy is not None else None)
        if target_scene is not None:
            ee = getattr(target_scene, "eevee", None)
            if ee is not None:
                skey = target_scene.as_pointer()
                if skey not in _SAVED_EEVEE_SETTINGS:
                    saved: Dict[str, Any] = {}
                    for attr in (
                        "volumetric_tile_size",
                        "volumetric_samples",
                        "use_volumetric_shadows",
                        "volumetric_shadow_samples",
                    ):
                        if hasattr(ee, attr):
                            saved[attr] = getattr(ee, attr)
                    _SAVED_EEVEE_SETTINGS[skey] = saved
                if hasattr(ee, "volumetric_tile_size"):
                    ee.volumetric_tile_size = "2"
                if hasattr(ee, "volumetric_samples"):
                    ee.volumetric_samples = max(64, int(ee.volumetric_samples))
                if hasattr(ee, "use_volumetric_shadows"):
                    ee.use_volumetric_shadows = True
                if hasattr(ee, "volumetric_shadow_samples"):
                    ee.volumetric_shadow_samples = max(24, int(ee.volumetric_shadow_samples))
        if hasattr(sn, "sync_all_solvers_for_render"):
            sn.sync_all_solvers_for_render(target_scene)
    except Exception:
        pass


@_persistent
def _on_render_pre(scene: Any = None, *_args: Any) -> None:
    """Guarantee GN OpenVDB grids are active right before every rendered frame."""
    global _IS_RENDERING
    _IS_RENDERING = True
    try:
        from . import solver_node as sn

        target_scene = scene or (getattr(bpy.context, "scene", None) if bpy is not None else None)
        if hasattr(sn, "ensure_solvers_ready_for_render"):
            sn.ensure_solvers_ready_for_render(target_scene)
    except Exception:
        pass


@_persistent
def _on_render_done(scene: Any = None, *_args: Any) -> None:
    """Restore EEVEE volumetric settings and re-enable real-time GPU viewport mode after render."""
    global _IS_RENDERING
    _IS_RENDERING = False
    try:
        target_scene = scene or (getattr(bpy.context, "scene", None) if bpy is not None else None)
        if target_scene is not None:
            saved = _SAVED_EEVEE_SETTINGS.pop(target_scene.as_pointer(), None)
            ee = getattr(target_scene, "eevee", None)
            if saved and ee is not None:
                for attr, val in saved.items():
                    if hasattr(ee, attr):
                        setattr(ee, attr, val)
        if (
            bpy is not None
            and not getattr(bpy.app, "background", False)
            and not bpy.app.timers.is_registered(_restore_viewport_after_render)
        ):
            bpy.app.timers.register(_restore_viewport_after_render, first_interval=0.05)
    except Exception:
        pass


def ensure_render_handlers() -> None:
    """Attach persistent render_init / render_pre / render_done handlers if absent."""
    if bpy is None:
        return
    if _on_render_init not in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.append(_on_render_init)
    if _on_render_pre not in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.append(_on_render_pre)
    if _on_render_done not in bpy.app.handlers.render_complete:
        bpy.app.handlers.render_complete.append(_on_render_done)
    if _on_render_done not in bpy.app.handlers.render_cancel:
        bpy.app.handlers.render_cancel.append(_on_render_done)


def register_gpu_viewport() -> None:
    """Register draw handler and F12 render synchronization hooks."""
    global _HANDLERS_REGISTERED
    if bpy is None or _HANDLERS_REGISTERED:
        return
    ensure_render_handlers()
    _HANDLERS_REGISTERED = True
    if not getattr(bpy.app, "background", False):
        _ensure_draw_handler()


def unregister_gpu_viewport() -> None:
    """Cleanly tear down draw handlers, textures, offscreens, and render hooks."""
    global _HANDLERS_REGISTERED, _TEX_NOISE_3D, _VOL_SHADER, _VOL_BATCH, _BLIT_SHADER, _BLIT_BATCH, _SPARK_SHADER
    clear_all_gpu_volumes()
    _remove_draw_handler()
    _TEX_NOISE_3D = None
    _VOL_SHADER = None
    _VOL_BATCH = None
    _BLIT_SHADER = None
    _BLIT_BATCH = None
    _SPARK_SHADER = None
    if bpy is not None:
        try:
            if bpy.app.timers.is_registered(_restore_viewport_after_render):
                bpy.app.timers.unregister(_restore_viewport_after_render)
        except Exception:
            pass
        for lst, fn in (
            (bpy.app.handlers.render_init, _on_render_init),
            (bpy.app.handlers.render_pre, _on_render_pre),
            (bpy.app.handlers.render_complete, _on_render_done),
            (bpy.app.handlers.render_cancel, _on_render_done),
        ):
            while fn in lst:
                lst.remove(fn)
    _HANDLERS_REGISTERED = False
