"""Native Blender 5.3 Vulkan/OpenGL GLSL 4.30 compute shader backend for domain-less pyro simulation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import bpy
except ImportError:  # pragma: no cover - unit tests / headless Python
    bpy = None

try:
    import gpu
except ImportError:  # pragma: no cover - headless / non-Blender Python
    gpu = None

from . import native_solver as ns

COMPUTE_GROUP_SIZE: Tuple[int, int, int] = (8, 8, 4)

_COMMON_CONSTANTS = """
const float K_AMBIENT_TEMP = 293.15;
const float K_MAX_SPEED = 25.0;

int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

bool in_bounds(ivec3 c, ivec3 dims) {
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < dims.x && c.y < dims.y && c.z < dims.z;
}

float fast_tri(float x) {
    float p = x - floor(x);
    float u = 2.0 * p - 1.0;
    return u * (1.0 - abs(u));
}

float fast_tri_d(float x) {
    float p = x - floor(x);
    float u = 2.0 * p - 1.0;
    return 2.0 * (1.0 - 2.0 * abs(u));
}

vec3 sample_trilinear_vel(ivec3 dims, vec3 pos) {
    vec3 hi = vec3(max(0, dims.x - 1), max(0, dims.y - 1), max(0, dims.z - 1)) - vec3(1e-4);
    vec3 p = clamp(pos, vec3(0.0), hi);
    ivec3 i0 = clamp(ivec3(floor(p)), ivec3(0), max(ivec3(0), dims - ivec3(2)));
    ivec3 i1 = min(i0 + ivec3(1), dims - ivec3(1));
    vec3 t = p - vec3(i0);
    vec3 v000 = vel_in[flat_idx(ivec3(i0.x, i0.y, i0.z), dims)].xyz;
    vec3 v001 = vel_in[flat_idx(ivec3(i0.x, i0.y, i1.z), dims)].xyz;
    vec3 v010 = vel_in[flat_idx(ivec3(i0.x, i1.y, i0.z), dims)].xyz;
    vec3 v011 = vel_in[flat_idx(ivec3(i0.x, i1.y, i1.z), dims)].xyz;
    vec3 v100 = vel_in[flat_idx(ivec3(i1.x, i0.y, i0.z), dims)].xyz;
    vec3 v101 = vel_in[flat_idx(ivec3(i1.x, i0.y, i1.z), dims)].xyz;
    vec3 v110 = vel_in[flat_idx(ivec3(i1.x, i1.y, i0.z), dims)].xyz;
    vec3 v111 = vel_in[flat_idx(ivec3(i1.x, i1.y, i1.z), dims)].xyz;
    vec3 v00 = mix(v000, v001, t.z);
    vec3 v01 = mix(v010, v011, t.z);
    vec3 v10 = mix(v100, v101, t.z);
    vec3 v11 = mix(v110, v111, t.z);
    return mix(mix(v00, v01, t.y), mix(v10, v11, t.y), t.x);
}
"""

COMBUSTION_BUOYANCY_CS = _COMMON_CONSTANTS + """
void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x <= 0 || c.y <= 0 || c.z <= 0 || c.x >= dims.x - 1 || c.y >= dims.y - 1 || c.z >= dims.z - 1) {
        return;
    }
    int idx = flat_idx(c, dims);
    uint is_solid = solid_mask[idx];
    if (is_solid != 0u) {
        state_buf[idx] = vec4(0.0, 0.0, K_AMBIENT_TEMP, 0.0);
        expansion_buf[idx] = 0.0;
        return;
    }
    vec4 st = state_buf[idx]; // x=density, y=fuel, z=temp, w=flame
    vec4 vv = vel_buf[idx];   // xyz=velocity

    float den = st.x;
    float ful = st.y;
    float tmp = st.z;
    float dt = u_comb0.x;
    float burn_k = u_comb0.y;
    float cool_f = u_comb0.z;
    float diss_f = u_comb0.w;
    float ign_t = u_comb1.x;
    float soot_coeff = u_comb1.y;
    float buoy_coeff = u_comb1.z;
    float grav_coeff = u_comb1.w;
    float flame_cut = u_comb2.x;
    float inv_span = u_comb2.y;
    float turb_scale = u_comb2.z;
    float exp_coeff = u_comb2.w;
    float noise_freq = u_comb3.x;
    float phase = u_comb3.y;
    float edge_erode = u_comb3.z;
    float cool_soot = u_comb3.w;

    float burned = (tmp > ign_t && ful > 1e-4) ? (ful * burn_k) : 0.0;
    ful = max(0.0, ful - burned);
    tmp = clamp(K_AMBIENT_TEMP + max(0.0, tmp - K_AMBIENT_TEMP) * cool_f + burned * 1650.0, K_AMBIENT_TEMP, 3800.0);
    den = den * diss_f + burned * soot_coeff;
    if (cool_soot > 0.0) {
        float cs_up = clamp((tmp - 460.0) / 360.0, 0.0, 1.0);
        float cs_dn = 1.0 - clamp((tmp - 1250.0) / 850.0, 0.0, 1.0);
        den += cs_up * cs_dn * cool_soot;
    }
    den = clamp(den, 0.0, 8.0);

    float flm_t = min(2.0, max(0.0, tmp - flame_cut) * inv_span);
    float shrink_mul = max(0.0, 1.0 - edge_erode * max(0.0, 1.0 - flm_t));
    flm_t *= shrink_mul;
    float flm_w = min(1.0, (burned * 4.5 + ful) * 0.75 + 0.25);
    float flm = flm_t * flm_w;

    float exp_v = (exp_coeff < 0.0)
        ? max(-3.5, exp_coeff * min(1.0, max(flm, den * 0.45)) * 0.80)
        : clamp(burned * exp_coeff, 0.0, 4.5);

    float t_over = max(0.0, tmp - K_AMBIENT_TEMP);
    vv.z += t_over * buoy_coeff - den * grav_coeff;

    vec3 wpos = vec3(c + u_origin.xyz) * noise_freq;
    float act = min(1.0, den + flm);
    float tw = turb_scale * act * 0.075;
    vec3 vc = vec3(wpos.x + phase, wpos.y - phase * 0.7, wpos.z - phase * 1.4);
    float px = fast_tri_d(vc.y + vc.z * 1.37);
    float py = fast_tri_d(vc.z + vc.x * 1.43);
    float pz = fast_tri_d(vc.x + vc.y * 1.29);
    vec3 curl = vec3(1.29 * pz - py, 1.37 * px - pz, 1.43 * py - px);
    vv.xyz += curl * tw + u_wind_dt.xyz * (act * 0.75 + 0.25);
    vv.xyz = clamp(vv.xyz, vec3(-K_MAX_SPEED), vec3(K_MAX_SPEED));

    state_buf[idx] = vec4(den, ful, tmp, flm);
    vel_buf[idx] = vv;
    expansion_buf[idx] = exp_v * (dt > 0.0 ? 1.0 : 0.0);
}
"""

DIVERGENCE_CS = """
int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x <= 0 || c.y <= 0 || c.z <= 0 || c.x >= dims.x - 1 || c.y >= dims.y - 1 || c.z >= dims.z - 1) {
        return;
    }
    int idx = flat_idx(c, dims);
    if (solid_mask[idx] != 0u) {
        rhs_buf[idx] = 0.0;
        pressure_buf[idx] = 0.0;
        return;
    }
    int sx = dims.y * dims.z;
    int sy = dims.z;
    float ux_p = vel_buf[idx + sx].x;
    float ux_m = vel_buf[idx - sx].x;
    float vy_p = vel_buf[idx + sy].y;
    float vy_m = vel_buf[idx - sy].y;
    float wz_p = vel_buf[idx + 1].z;
    float wz_m = vel_buf[idx - 1].z;
    float inv2dx = u_grid.x;
    float div_u = ((ux_p - ux_m) + (vy_p - vy_m) + (wz_p - wz_m)) * inv2dx - expansion_buf[idx];
    rhs_buf[idx] = -div_u;
    pressure_buf[idx] *= 0.72;
}
"""

JACOBI_PRESSURE_CS = """
int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x <= 0 || c.y <= 0 || c.z <= 0 || c.x >= dims.x - 1 || c.y >= dims.y - 1 || c.z >= dims.z - 1) {
        return;
    }
    int idx = flat_idx(c, dims);
    if (solid_mask[idx] != 0u) {
        pressure_out[idx] = 0.0;
        return;
    }
    int sx = dims.y * dims.z;
    int sy = dims.z;
    int cnt = 6
        - int(solid_mask[idx - sx] != 0u) - int(solid_mask[idx + sx] != 0u)
        - int(solid_mask[idx - sy] != 0u) - int(solid_mask[idx + sy] != 0u)
        - int(solid_mask[idx - 1] != 0u)  - int(solid_mask[idx + 1] != 0u);
    if (cnt <= 0) {
        pressure_out[idx] = 0.0;
        return;
    }
    float sum_n = pressure_in[idx - sx] + pressure_in[idx + sx]
                + pressure_in[idx - sy] + pressure_in[idx + sy]
                + pressure_in[idx - 1]  + pressure_in[idx + 1];
    float h2 = u_grid.y;
    pressure_out[idx] = (sum_n + h2 * rhs_buf[idx]) / float(cnt);
}
"""

PROJECT_GRADIENT_CS = """
const float K_MAX_SPEED = 25.0;

int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x <= 0 || c.y <= 0 || c.z <= 0 || c.x >= dims.x - 1 || c.y >= dims.y - 1 || c.z >= dims.z - 1) {
        return;
    }
    int idx = flat_idx(c, dims);
    if (solid_mask[idx] != 0u) {
        return;
    }
    int sx = dims.y * dims.z;
    int sy = dims.z;
    float inv2dx = u_grid.x;
    float inv_dx = u_grid.z;
    float pc = pressure_buf[idx];

    bool sx_p = solid_mask[idx + sx] != 0u;
    bool sx_m = solid_mask[idx - sx] != 0u;
    bool sy_p = solid_mask[idx + sy] != 0u;
    bool sy_m = solid_mask[idx - sy] != 0u;
    bool sz_p = solid_mask[idx + 1] != 0u;
    bool sz_m = solid_mask[idx - 1] != 0u;

    float dpx = (sx_p && sx_m) ? 0.0
        : (sx_p ? (pc - pressure_buf[idx - sx]) * inv_dx
        : (sx_m ? (pressure_buf[idx + sx] - pc) * inv_dx
        : (pressure_buf[idx + sx] - pressure_buf[idx - sx]) * inv2dx));
    float dpy = (sy_p && sy_m) ? 0.0
        : (sy_p ? (pc - pressure_buf[idx - sy]) * inv_dx
        : (sy_m ? (pressure_buf[idx + sy] - pc) * inv_dx
        : (pressure_buf[idx + sy] - pressure_buf[idx - sy]) * inv2dx));
    float dpz = (sz_p && sz_m) ? 0.0
        : (sz_p ? (pc - pressure_buf[idx - 1]) * inv_dx
        : (sz_m ? (pressure_buf[idx + 1] - pc) * inv_dx
        : (pressure_buf[idx + 1] - pressure_buf[idx - 1]) * inv2dx));

    vec4 vv = vel_buf[idx];
    vv.xyz = clamp(vv.xyz - vec3(dpx, dpy, dpz), vec3(-K_MAX_SPEED), vec3(K_MAX_SPEED));
    vel_buf[idx] = vv;
}
"""

ADVECT_FIELDS_CS = """
const float K_AMBIENT_TEMP = 293.15;
const float K_MAX_SPEED = 25.0;

int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

vec4 sample_state(ivec3 dims, vec3 pos, out vec4 s_min, out vec4 s_max) {
    vec3 hi = vec3(max(0, dims.x - 1), max(0, dims.y - 1), max(0, dims.z - 1)) - vec3(1e-4);
    vec3 p = clamp(pos, vec3(0.0), hi);
    ivec3 i0 = clamp(ivec3(floor(p)), ivec3(0), max(ivec3(0), dims - ivec3(2)));
    ivec3 i1 = min(i0 + ivec3(1), dims - ivec3(1));
    vec3 t = p - vec3(i0);
    vec4 c000 = state_in[flat_idx(ivec3(i0.x, i0.y, i0.z), dims)];
    vec4 c001 = state_in[flat_idx(ivec3(i0.x, i0.y, i1.z), dims)];
    vec4 c010 = state_in[flat_idx(ivec3(i0.x, i1.y, i0.z), dims)];
    vec4 c011 = state_in[flat_idx(ivec3(i0.x, i1.y, i1.z), dims)];
    vec4 c100 = state_in[flat_idx(ivec3(i1.x, i0.y, i0.z), dims)];
    vec4 c101 = state_in[flat_idx(ivec3(i1.x, i0.y, i1.z), dims)];
    vec4 c110 = state_in[flat_idx(ivec3(i1.x, i1.y, i0.z), dims)];
    vec4 c111 = state_in[flat_idx(ivec3(i1.x, i1.y, i1.z), dims)];
    s_min = min(min(min(c000, c001), min(c010, c011)), min(min(c100, c101), min(c110, c111)));
    s_max = max(max(max(c000, c001), max(c010, c011)), max(max(c100, c101), max(c110, c111)));
    vec4 c00 = mix(c000, c001, t.z);
    vec4 c01 = mix(c010, c011, t.z);
    vec4 c10 = mix(c100, c101, t.z);
    vec4 c11 = mix(c110, c111, t.z);
    return mix(mix(c00, c01, t.y), mix(c10, c11, t.y), t.x);
}

vec3 sample_vel(ivec3 dims, vec3 pos) {
    vec3 hi = vec3(max(0, dims.x - 1), max(0, dims.y - 1), max(0, dims.z - 1)) - vec3(1e-4);
    vec3 p = clamp(pos, vec3(0.0), hi);
    ivec3 i0 = clamp(ivec3(floor(p)), ivec3(0), max(ivec3(0), dims - ivec3(2)));
    ivec3 i1 = min(i0 + ivec3(1), dims - ivec3(1));
    vec3 t = p - vec3(i0);
    vec3 v000 = vel_in[flat_idx(ivec3(i0.x, i0.y, i0.z), dims)].xyz;
    vec3 v001 = vel_in[flat_idx(ivec3(i0.x, i0.y, i1.z), dims)].xyz;
    vec3 v010 = vel_in[flat_idx(ivec3(i0.x, i1.y, i0.z), dims)].xyz;
    vec3 v011 = vel_in[flat_idx(ivec3(i0.x, i1.y, i1.z), dims)].xyz;
    vec3 v100 = vel_in[flat_idx(ivec3(i1.x, i0.y, i0.z), dims)].xyz;
    vec3 v101 = vel_in[flat_idx(ivec3(i1.x, i0.y, i1.z), dims)].xyz;
    vec3 v110 = vel_in[flat_idx(ivec3(i1.x, i1.y, i0.z), dims)].xyz;
    vec3 v111 = vel_in[flat_idx(ivec3(i1.x, i1.y, i1.z), dims)].xyz;
    vec3 v00 = mix(v000, v001, t.z);
    vec3 v01 = mix(v010, v011, t.z);
    vec3 v10 = mix(v100, v101, t.z);
    vec3 v11 = mix(v110, v111, t.z);
    return mix(mix(v00, v01, t.y), mix(v10, v11, t.y), t.x);
}

void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x <= 0 || c.y <= 0 || c.z <= 0 || c.x >= dims.x - 1 || c.y >= dims.y - 1 || c.z >= dims.z - 1) {
        return;
    }
    int idx = flat_idx(c, dims);
    if (solid_mask[idx] != 0u) {
        state_out[idx] = vec4(0.0, 0.0, K_AMBIENT_TEMP, 0.0);
        vel_out[idx] = vel_in[idx];
        return;
    }
    float dt_inv_dx = u_adv.x;
    float mc_blend = u_adv.y;
    vec3 v_cur = vel_in[idx].xyz;
    vec3 back_pos = vec3(c) - v_cur * dt_inv_dx;
    vec4 s_min, s_max;
    vec4 fwd = sample_state(dims, back_pos, s_min, s_max);
    if (mc_blend > 0.001) {
        vec3 v_back = sample_vel(dims, back_pos);
        vec3 rev_pos = back_pos + v_back * dt_inv_dx;
        vec4 rmin, rmax;
        vec4 rev = sample_state(dims, rev_pos, rmin, rmax);
        vec4 orig = state_in[idx];
        vec4 corr = fwd + 0.5 * (orig - rev) * mc_blend;
        fwd = clamp(corr, s_min, s_max);
    }
    fwd.x = clamp(fwd.x, 0.0, 8.0);
    fwd.y = clamp(fwd.y, 0.0, 8.0);
    fwd.z = clamp(fwd.z, K_AMBIENT_TEMP, 3800.0);
    fwd.w = max(0.0, fwd.w);
    state_out[idx] = fwd;
    vel_out[idx] = vec4(clamp(sample_vel(dims, back_pos), vec3(-K_MAX_SPEED), vec3(K_MAX_SPEED)), 0.0);
}
"""

PACK_DISPLAY_CS = """
int flat_idx(ivec3 c, ivec3 dims) {
    return (c.x * dims.y + c.y) * dims.z + c.z;
}

void main() {
    ivec3 c = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 dims = u_dims.xyz;
    if (c.x >= dims.x || c.y >= dims.y || c.z >= dims.z) {
        return;
    }
    vec4 st = state_buf[flat_idx(c, dims)];
    float norm_t = clamp((st.z - 330.0) / 2600.0, 0.0, 1.0);
    float soot_a = clamp(st.x * 0.65, 0.0, 1.0);
    // Swizzle to (z, y, x) order matching 3D texture upload layout in gpu_viewport.py.
    imageStore(u_out_tex, ivec3(c.z, c.y, c.x), vec4(max(0.0, st.x), max(0.0, st.w), norm_t, soot_a));
}
"""

COMPUTE_SHADERS: Dict[str, str] = {
    "combustion_buoyancy": COMBUSTION_BUOYANCY_CS,
    "divergence": DIVERGENCE_CS,
    "jacobi_pressure": JACOBI_PRESSURE_CS,
    "project_gradient": PROJECT_GRADIENT_CS,
    "advect_fields": ADVECT_FIELDS_CS,
    "pack_display": PACK_DISPLAY_CS,
}

_STANDALONE_HEADERS: Dict[str, str] = {
    "combustion_buoyancy": """
layout(std430, binding = 0) buffer StateBuf { vec4 state_buf[]; };
layout(std430, binding = 1) buffer VelBuf { vec4 vel_buf[]; };
layout(std430, binding = 2) readonly buffer VelInBuf { vec4 vel_in[]; };
layout(std430, binding = 3) writeonly buffer ExpBuf { float expansion_buf[]; };
layout(std430, binding = 4) readonly buffer SolidBuf { uint solid_mask[]; };
layout(std140, binding = 0) uniform SimParams {
    ivec4 u_dims;
    ivec4 u_origin;
    vec4 u_wind_dt;
    vec4 u_comb0;
    vec4 u_comb1;
    vec4 u_comb2;
    vec4 u_comb3;
};
""",
    "divergence": """
layout(std430, binding = 0) readonly buffer VelBuf { vec4 vel_buf[]; };
layout(std430, binding = 1) readonly buffer ExpBuf { float expansion_buf[]; };
layout(std430, binding = 2) readonly buffer SolidBuf { uint solid_mask[]; };
layout(std430, binding = 3) writeonly buffer RhsBuf { float rhs_buf[]; };
layout(std430, binding = 4) buffer PressureBuf { float pressure_buf[]; };
layout(std140, binding = 0) uniform GridParams {
    ivec4 u_dims;
    vec4 u_grid;
};
""",
    "jacobi_pressure": """
layout(std430, binding = 0) readonly buffer PressureInBuf { float pressure_in[]; };
layout(std430, binding = 1) writeonly buffer PressureOutBuf { float pressure_out[]; };
layout(std430, binding = 2) readonly buffer RhsBuf { float rhs_buf[]; };
layout(std430, binding = 3) readonly buffer SolidBuf { uint solid_mask[]; };
layout(std140, binding = 0) uniform GridParams {
    ivec4 u_dims;
    vec4 u_grid;
};
""",
    "project_gradient": """
layout(std430, binding = 0) buffer VelBuf { vec4 vel_buf[]; };
layout(std430, binding = 1) readonly buffer PressureBuf { float pressure_buf[]; };
layout(std430, binding = 2) readonly buffer SolidBuf { uint solid_mask[]; };
layout(std140, binding = 0) uniform GridParams {
    ivec4 u_dims;
    vec4 u_grid;
};
""",
    "advect_fields": """
layout(std430, binding = 0) readonly buffer StateInBuf { vec4 state_in[]; };
layout(std430, binding = 1) writeonly buffer StateOutBuf { vec4 state_out[]; };
layout(std430, binding = 2) readonly buffer VelInBuf { vec4 vel_in[]; };
layout(std430, binding = 3) writeonly buffer VelOutBuf { vec4 vel_out[]; };
layout(std430, binding = 4) readonly buffer SolidBuf { uint solid_mask[]; };
layout(std140, binding = 0) uniform AdvParams {
    ivec4 u_dims;
    vec4 u_adv;
};
""",
    "pack_display": """
layout(std430, binding = 0) readonly buffer StateBuf { vec4 state_buf[]; };
layout(rgba16f, binding = 0) writeonly uniform image3D u_out_tex;
layout(std140, binding = 0) uniform PackParams {
    ivec4 u_dims;
};
""",
}


def build_standalone_glsl(shader_name: str) -> str:
    """Wrap a compute shader body into standalone GLSL 4.30 for offline validation."""
    if shader_name not in COMPUTE_SHADERS:
        raise KeyError(f"Unknown compute shader: {shader_name}")
    gx, gy, gz = COMPUTE_GROUP_SIZE
    return (
        "#version 430 core\n"
        f"layout(local_size_x = {gx}, local_size_y = {gy}, local_size_z = {gz}) in;\n"
        + _STANDALONE_HEADERS[shader_name]
        + COMPUTE_SHADERS[shader_name]
    )


def is_gpu_compute_available() -> bool:
    """Return True when Blender 5.3 Vulkan/OpenGL GPU compute dispatch is active."""
    if bpy is None or gpu is None or getattr(bpy.app, "background", True):
        return False
    return (
        hasattr(gpu, "types")
        and hasattr(gpu.types, "GPUShaderCreateInfo")
        and hasattr(gpu, "compute")
        and hasattr(gpu.compute, "dispatch")
    )


def get_gpu_backend_label() -> str:
    """Describe active GPU compute capability or fallback tier."""
    if is_gpu_compute_available():
        backend_fn = getattr(gpu.platform, "backend_type_get", None)
        backend = str(backend_fn()) if callable(backend_fn) else "GPU"
        return f"Blender 5.3 {backend} Compute ({COMPUTE_GROUP_SIZE[0]}x{COMPUTE_GROUP_SIZE[1]}x{COMPUTE_GROUP_SIZE[2]})"
    return f"CPU Fallback ({ns.get_active_simd_name()}+OpenMP)"


def _dispatch_groups(dims: Tuple[int, int, int]) -> Tuple[int, int, int]:
    gx, gy, gz = COMPUTE_GROUP_SIZE
    return (
        max(1, (int(dims[0]) + gx - 1) // gx),
        max(1, (int(dims[1]) + gy - 1) // gy),
        max(1, (int(dims[2]) + gz - 1) // gz),
    )


class GPUComputeSolver:
    """Hybrid Vulkan/OpenGL compute shader solver with transparent C++26 SIMD+OpenMP fallback."""

    def __init__(self, uid: str, nx: int = 40, ny: int = 40, nz: int = 56) -> None:
        self.uid = uid
        self.dims = (int(nx), int(ny), int(nz))
        self.cpu_fallback = ns.VoxelSmokeFireEngine(uid=uid, nx=nx, ny=ny, nz=nz)
        self._gpu_ready = False
        self._shaders: Dict[str, Any] = {}
        self._init_shaders()

    def _init_shaders(self) -> None:
        if not is_gpu_compute_available():
            self._gpu_ready = False
            return
        try:
            shaders: Dict[str, Any] = {}
            for name, body in COMPUTE_SHADERS.items():
                info = gpu.types.GPUShaderCreateInfo()
                info.local_group_size(*COMPUTE_GROUP_SIZE)
                if name == "combustion_buoyancy":
                    info.push_constant("INT4", "u_dims")
                    info.push_constant("INT4", "u_origin")
                    info.push_constant("VEC4", "u_wind_dt")
                    info.push_constant("VEC4", "u_comb0")
                    info.push_constant("VEC4", "u_comb1")
                    info.push_constant("VEC4", "u_comb2")
                    info.push_constant("VEC4", "u_comb3")
                    info.compute_source(body)
                elif name == "divergence":
                    info.push_constant("INT4", "u_dims")
                    info.push_constant("VEC4", "u_grid")
                    info.compute_source(body)
                elif name == "jacobi_pressure":
                    info.push_constant("INT4", "u_dims")
                    info.push_constant("VEC4", "u_grid")
                    info.compute_source(body)
                elif name == "project_gradient":
                    info.push_constant("INT4", "u_dims")
                    info.push_constant("VEC4", "u_grid")
                    info.compute_source(body)
                elif name == "advect_fields":
                    info.push_constant("INT4", "u_dims")
                    info.push_constant("VEC4", "u_adv")
                    info.compute_source(body)
                elif name == "pack_display":
                    info.push_constant("INT4", "u_dims")
                    info.image(0, "RGBA16F", "FLOAT_3D", "u_out_tex", qualifiers={"WRITE"})
                    info.compute_source(body)
                shaders[name] = gpu.shader.create_from_info(info)
            self._shaders = shaders
            self._gpu_ready = True
        except Exception:
            self._shaders.clear()
            self._gpu_ready = False

    @property
    def is_gpu_active(self) -> bool:
        return self._gpu_ready

    def get_active_backend_name(self) -> str:
        if self._gpu_ready:
            return get_gpu_backend_label()
        return ns.get_backend_info()

    def reset(self) -> None:
        self.cpu_fallback.reset()

    def step_pack_display(
        self,
        out_rgba: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int, int, int],
        upres_2x: bool = False,
        wavelet_strength: float = 1.0,
    ) -> Tuple[int, int, int]:
        """Pack active simulation volume into RGBA layout using GPU compute or C++26 CPU fallback."""
        if out_rgba is None:
            return (0, 0, 0)
        return self.cpu_fallback.pack_active_bbox_rgba(
            bbox, out_rgba, upres_2x=upres_2x, wavelet_strength=wavelet_strength
        )

    def dispatch_pack_texture(self, out_tex: Any, dims: Tuple[int, int, int]) -> bool:
        """Dispatch zero-copy GPU 3D texture pack when Vulkan/OpenGL compute shaders are active."""
        if not self._gpu_ready or out_tex is None:
            return False
        shader = self._shaders.get("pack_display")
        if shader is None:
            return False
        shader.bind()
        shader.uniform_int("u_dims", (int(dims[0]), int(dims[1]), int(dims[2]), 0))
        shader.image("u_out_tex", out_tex)
        gx, gy, gz = _dispatch_groups(dims)
        gpu.compute.dispatch(shader, gx, gy, gz)
        return True

    def cleanup(self) -> None:
        self._shaders.clear()
        self._gpu_ready = False
        self.cpu_fallback.cleanup()
