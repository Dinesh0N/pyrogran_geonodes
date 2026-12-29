// Real-Time Sparse-Tile Vectorized C++26 AVX-512 / AVX2 + FMA3 + OpenMP Eulerian Smoke & Fire Voxel Solver
// Memory layout: 64-byte (cache-line / ZMM) aligned SoA with Z contiguous (idx = (x * ny + y) * nz + z)
// Matching NumPy C-contiguous (nx, ny, nz) for zero-transpose OpenVDB export.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

// C++26 capability macros with graceful C++20 fallback for older toolchains.
#if __cplusplus >= 202302L && defined(__has_cpp_attribute)
#  if __has_cpp_attribute(assume)
#    define PG_ASSUME(expr) [[assume(expr)]]
#  elif defined(__GNUC__) || defined(__clang__)
#    define PG_ASSUME(expr) do { if (!(expr)) __builtin_unreachable(); } while (0)
#  else
#    define PG_ASSUME(expr) ((void)0)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define PG_ASSUME(expr) do { if (!(expr)) __builtin_unreachable(); } while (0)
#  else
#    define PG_ASSUME(expr) ((void)0)
#  endif
#endif

#if defined(__cpp_lib_unreachable) && __cpp_lib_unreachable >= 202202L
#  define PG_UNREACHABLE() std::unreachable()
#elif defined(__GNUC__) || defined(__clang__)
#  define PG_UNREACHABLE() __builtin_unreachable()
#else
#  define PG_UNREACHABLE() ((void)0)
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__amd64__))
#  define PG_HAS_AVX512_DISPATCH 1
#  define PG_TARGET_AVX512 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
#else
#  define PG_HAS_AVX512_DISPATCH 0
#endif

namespace {

constexpr float kAmbientTemp = 293.15f;
constexpr size_t kCacheLine = 64ULL;

enum class SimdTier : int32_t {
    Scalar = 0,
    AVX2_FMA = 1,
    AVX512_FMA = 2,
};

inline SimdTier detect_simd_tier() noexcept {
#if PG_HAS_AVX512_DISPATCH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma")) {
        return SimdTier::AVX512_FMA;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return SimdTier::AVX2_FMA;
    }
    return SimdTier::Scalar;
#elif defined(__AVX2__) && defined(__FMA__)
    return SimdTier::AVX2_FMA;
#else
    return SimdTier::Scalar;
#endif
}

inline SimdTier active_simd_tier() noexcept {
    static const SimdTier kTier = detect_simd_tier();
    return kTier;
}

inline float finite_or(float v, float fallback) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return ((bits & 0x7F800000u) == 0x7F800000u) ? fallback : v;
}

inline int safe_float_to_int(float v, float lo = -1.0e6f, float hi = 1.0e6f) noexcept {
    return static_cast<int>(std::clamp(finite_or(v, 0.0f), lo, hi));
}

struct alignas(kCacheLine) AlignedFloatBuffer {
    float* ptr = nullptr;
    size_t count = 0;

    AlignedFloatBuffer() = default;
    ~AlignedFloatBuffer() { free_mem(); }
    AlignedFloatBuffer(const AlignedFloatBuffer&) = delete;
    AlignedFloatBuffer& operator=(const AlignedFloatBuffer&) = delete;
    AlignedFloatBuffer(AlignedFloatBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    AlignedFloatBuffer& operator=(AlignedFloatBuffer&& other) noexcept {
        if (this != &other) {
            free_mem();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    std::span<float> span() noexcept { return {ptr, count}; }
    std::span<const float> span() const noexcept { return {ptr, count}; }

    void resize(size_t n, float init_val = 0.0f) {
        if (count != n) {
            const size_t raw_bytes = n * sizeof(float);
            const size_t bytes = ((raw_bytes + (kCacheLine - 1ULL)) & ~(kCacheLine - 1ULL));
            const size_t alloc_bytes = std::max<size_t>(bytes, kCacheLine);
#if defined(_WIN32)
            float* new_ptr = static_cast<float*>(_aligned_malloc(alloc_bytes, kCacheLine));
#else
            float* new_ptr = static_cast<float*>(std::aligned_alloc(kCacheLine, alloc_bytes));
#endif
            if (!new_ptr) {
                throw std::bad_alloc();
            }
            free_mem();
            ptr = new_ptr;
            count = n;
        }
        fill(init_val);
    }

    void fill(float val) {
        if (!ptr) return;
        if (val == 0.0f) {
            std::memset(ptr, 0, count * sizeof(float));
        } else {
            const ptrdiff_t n_signed = static_cast<ptrdiff_t>(count);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (count > 32768)
#endif
            for (ptrdiff_t i = 0; i < n_signed; ++i) {
                ptr[i] = val;
            }
        }
    }

    void free_mem() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }
};

struct MultigridLevel {
    int nx = 0, ny = 0, nz = 0;
    size_t n = 0;
    AlignedFloatBuffer rhs;
    AlignedFloatBuffer p;
    AlignedFloatBuffer res;
    std::vector<uint8_t> solid;

    void init(int x, int y, int z) {
        nx = std::max(4, x);
        ny = std::max(4, y);
        nz = std::max(4, z);
        n = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
        rhs.resize(n, 0.0f);
        p.resize(n, 0.0f);
        res.resize(n, 0.0f);
        solid.assign(n, 0);
    }

    inline size_t idx(int x, int y, int z) const noexcept {
        return (static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
                   static_cast<size_t>(nz) +
               static_cast<size_t>(z);
    }
};

struct SolverParams {
    float dt;
    float dx;
    float buoyancy;
    float smoke_gravity;
    float vorticity;
    float turbulence;
    float fuel_rate;
    float burn_rate;
    float flame_temp;
    float smoke_density;
    float dissipation;
    float cooling;
    float emit_vx;
    float emit_vy;
    float emit_vz;
    int32_t pressure_iters;
    int32_t frame_index;
    float emit_min[3];
    float emit_max[3];
    int32_t emit_shape;   // 0=ellipsoid, 1=box, 2=nuclear, 3=big_fire, 4=shockwave, 5=burst_spiky, 6=ring
    float col_min[3];
    float col_max[3];
    int32_t has_collider; // 0 = none, 1 = analytic shape, 2 = custom uploaded mask
    int32_t col_shape;    // 0 = sphere/ellipsoid, 1 = box
    float col_vx;
    float col_vy;
    float col_vz;
    float cooling_shrinkage;    // 0..1 sharpens & shrinks outer flame edge during cooling
    float wind_vx;
    float wind_vy;
    float wind_vz;
    float wind_noise_scale;     // spatial wave frequency multiplier
    float disturbance;          // 0..10 dual-scale thermal shredding / gas disturbance
    float advection_reflection; // 0..1 Clamped MacCormack / reflection blend
    float shredding;            // 0..5 Houdini Gas Shred temperature-gradient flame tearing
    float flame_expansion;      // -3..10 burn/flame divergence (+ explosion, - implosion)
    float viscosity;            // 0..1 velocity diffusion & Gas Damp
    int32_t source_frames;      // 0 = continuous, >0 = stop emitter after frame_index > source_frames
    int32_t close_floor;        // 1 = impermeable free-slip floor at z=0
    int32_t has_custom_emitter; // 1 = modulate emitter by uploaded emitter_mask weights
    int32_t has_curve_guide;    // 1 = guide curve force & trajectory active
    float curve_flow_speed;
    float curve_suction;
    float curve_radius;
    float curve_swirl;
    float curve_travel_speed;
    int32_t emit_along_curve;
    int32_t auto_curve_start;
    float flame_height;
    float flame_taper;
    float flame_spread;
    float axis_swirl;
    float flame_curl_detail;
    float flame_sharpness;
    float volume_smoothness;
    float air_drag;
    float thermal_diffusion;
    float fire_spread;
    float ignition_temp;
    int32_t pulse_interval;
    int32_t has_solid_velocity;
    float mesh_vel_mult;
    // Extended multi-algorithm, sparse-tile, boundary & dual-rest controls
    int32_t advection_mode;    // 0=Semi-Lagrangian, 1=MacCormack, 2=BFECC, 3=Advection-Reflection+Covector
    int32_t combustion_mode;   // 0=Standard, 1=Arrhenius Fuel-Oxygen, 2=Fedkiw Sharp Flame-Front
    float wavelet_detail;      // 0..4 energy-gated multi-octave sub-grid curl turbulence
    float baroclinic_strength; // 0..4 explicit baroclinic torque scale
    float oxygen_rate;         // 0.1..3.0 oxygen reaction multiplier
    int32_t boundary_flags;    // 6-bit mask: bit0=-X, bit1=+X, bit2=-Y, bit3=+Y, bit4=-Z, bit5=+Z
    int32_t sparse_tiles;      // 1=8x8x8 sparse active-tile skipping, 0=dense full-domain
    int32_t enable_dual_rest;  // 1=advect & pack flow-locked dual-rest coords, 0=off
    // Frontier sparse + 2x Wavelet Super-Resolution + radiative/premixed/puffing physics
    int32_t upres_factor;      // 1=native active-bbox, 2=true 2x Wavelet Turbulence Super-Resolution
    float radiative_heat;      // 0..2 P1 radiative soot/gas thermal feedback
    float premixed_blue;       // 0..2 CH*/C2* blue premixed chemiluminescent flame base
    float puffing_strength;    // 0..2 Froude-scaled fire puffing & Rayleigh-Taylor fingering
};

static_assert(sizeof(SolverParams) == 328, "SolverParams ABI size must match Python ctypes (328 bytes)");
static_assert(alignof(SolverParams) == 4, "SolverParams ABI alignment must be 4 bytes for ctypes");

inline SolverParams sanitize_params(const SolverParams& raw) noexcept {
    SolverParams p = raw;
    p.dt = std::clamp(finite_or(p.dt, 1.0f / 24.0f), 1e-4f, 0.1f);
    p.dx = std::max(1e-3f, finite_or(p.dx, 0.1f));
    p.buoyancy = finite_or(p.buoyancy, 0.0f);
    p.smoke_gravity = finite_or(p.smoke_gravity, 0.0f);
    p.vorticity = std::max(0.0f, finite_or(p.vorticity, 0.0f));
    p.turbulence = std::max(0.0f, finite_or(p.turbulence, 0.0f));
    p.fuel_rate = std::max(0.0f, finite_or(p.fuel_rate, 0.0f));
    p.burn_rate = std::max(0.0f, finite_or(p.burn_rate, 0.0f));
    p.flame_temp = std::clamp(finite_or(p.flame_temp, kAmbientTemp), kAmbientTemp, 4500.0f);
    p.smoke_density = std::max(0.0f, finite_or(p.smoke_density, 0.0f));
    p.dissipation = std::clamp(finite_or(p.dissipation, 0.98f), 0.01f, 1.0f);
    p.cooling = std::clamp(finite_or(p.cooling, 0.90f), 0.01f, 1.0f);
    p.emit_vx = std::clamp(finite_or(p.emit_vx, 0.0f), -25.0f, 25.0f);
    p.emit_vy = std::clamp(finite_or(p.emit_vy, 0.0f), -25.0f, 25.0f);
    p.emit_vz = std::clamp(finite_or(p.emit_vz, 0.0f), -25.0f, 25.0f);
    for (int k = 0; k < 3; ++k) {
        p.emit_min[k] = std::clamp(finite_or(p.emit_min[k], 0.0f), -1.0f, 2.0f);
        p.emit_max[k] = std::clamp(finite_or(p.emit_max[k], 0.0f), -1.0f, 2.0f);
        p.col_min[k] = std::clamp(finite_or(p.col_min[k], 0.0f), -1.0f, 2.0f);
        p.col_max[k] = std::clamp(finite_or(p.col_max[k], 0.0f), -1.0f, 2.0f);
    }
    p.col_vx = std::clamp(finite_or(p.col_vx, 0.0f), -20.0f, 20.0f);
    p.col_vy = std::clamp(finite_or(p.col_vy, 0.0f), -20.0f, 20.0f);
    p.col_vz = std::clamp(finite_or(p.col_vz, 0.0f), -20.0f, 20.0f);
    p.cooling_shrinkage = std::clamp(finite_or(p.cooling_shrinkage, 0.0f), 0.0f, 1.0f);
    p.wind_vx = std::clamp(finite_or(p.wind_vx, 0.0f), -25.0f, 25.0f);
    p.wind_vy = std::clamp(finite_or(p.wind_vy, 0.0f), -25.0f, 25.0f);
    p.wind_vz = std::clamp(finite_or(p.wind_vz, 0.0f), -25.0f, 25.0f);
    p.wind_noise_scale = std::clamp(finite_or(p.wind_noise_scale, 1.0f), 0.15f, 8.0f);
    p.disturbance = std::max(0.0f, finite_or(p.disturbance, 0.0f));
    p.advection_reflection = std::clamp(finite_or(p.advection_reflection, 0.0f), 0.0f, 1.0f);
    p.shredding = std::clamp(finite_or(p.shredding, 0.0f), 0.0f, 5.0f);
    p.flame_expansion = std::clamp(finite_or(p.flame_expansion, 0.0f), -3.5f, 10.0f);
    p.viscosity = std::clamp(finite_or(p.viscosity, 0.0f), 0.0f, 1.0f);
    p.curve_flow_speed = std::clamp(finite_or(p.curve_flow_speed, 0.0f), -25.0f, 25.0f);
    p.curve_suction = std::max(0.0f, finite_or(p.curve_suction, 0.0f));
    p.curve_radius = std::max(0.01f, finite_or(p.curve_radius, 0.42f));
    p.curve_swirl = finite_or(p.curve_swirl, 0.0f);
    p.curve_travel_speed = std::max(0.0f, finite_or(p.curve_travel_speed, 0.0f));
    p.flame_height = finite_or(p.flame_height, 1.0f);
    p.flame_taper = finite_or(p.flame_taper, 0.0f);
    p.flame_spread = finite_or(p.flame_spread, 0.0f);
    p.axis_swirl = finite_or(p.axis_swirl, 0.0f);
    p.flame_curl_detail = finite_or(p.flame_curl_detail, 1.0f);
    p.flame_sharpness = finite_or(p.flame_sharpness, 1.0f);
    p.volume_smoothness = std::clamp(finite_or(p.volume_smoothness, 0.0f), 0.0f, 1.0f);
    p.air_drag = std::clamp(finite_or(p.air_drag, 0.0f), 0.0f, 5.0f);
    p.thermal_diffusion = std::clamp(finite_or(p.thermal_diffusion, 0.0f), 0.0f, 1.0f);
    p.fire_spread = std::max(0.0f, finite_or(p.fire_spread, 0.0f));
    p.ignition_temp = finite_or(p.ignition_temp, 580.0f);
    p.mesh_vel_mult = std::clamp(finite_or(p.mesh_vel_mult, 1.0f), 0.0f, 3.0f);
    p.wavelet_detail = std::clamp(finite_or(p.wavelet_detail, 0.0f), 0.0f, 4.0f);
    p.baroclinic_strength = std::clamp(finite_or(p.baroclinic_strength, 0.0f), 0.0f, 4.0f);
    p.oxygen_rate = finite_or(p.oxygen_rate, 1.0f);
    p.radiative_heat = std::clamp(finite_or(p.radiative_heat, 0.0f), 0.0f, 2.0f);
    p.premixed_blue = std::clamp(finite_or(p.premixed_blue, 0.0f), 0.0f, 2.0f);
    p.puffing_strength = std::clamp(finite_or(p.puffing_strength, 0.0f), 0.0f, 2.0f);
    return p;
}

inline float fast_hash31(int x, int y, int z, int seed) noexcept {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u +
                 static_cast<uint32_t>(z) * 2147483647u + static_cast<uint32_t>(seed) * 1597334677u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline uint32_t hash_u32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

inline float fast_exp_neg(float x) noexcept {
    return std::exp(-std::clamp(x, 0.0f, 20.0f));
}

inline float smoothstep_f(float e0, float e1, float x) noexcept {
    const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Smooth C1 periodic wave & exact analytic C0 derivative for divergence-free curl turbulence
inline float fast_tri(float x) noexcept {
    float p = x - std::floor(x);
    float u = 2.0f * p - 1.0f;
    return u * (1.0f - std::fabs(u));
}

inline float fast_tri_d(float x) noexcept {
    float p = x - std::floor(x);
    float u = 2.0f * p - 1.0f;
    return 2.0f * (1.0f - 2.0f * std::fabs(u));
}

#if defined(__AVX2__) && defined(__FMA__)
inline __m256 mm256_tri_ps(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 p = _mm256_sub_ps(x, _mm256_floor_ps(x));
    __m256 u = _mm256_fmsub_ps(two, p, one);
    __m256 abs_u = _mm256_andnot_ps(sign_mask, u);
    return _mm256_mul_ps(u, _mm256_sub_ps(one, abs_u));
}

inline __m256 mm256_tri_d_ps(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 p = _mm256_sub_ps(x, _mm256_floor_ps(x));
    __m256 u = _mm256_fmsub_ps(two, p, one);
    __m256 abs_u = _mm256_andnot_ps(sign_mask, u);
    return _mm256_mul_ps(two, _mm256_fnmadd_ps(two, abs_u, one));
}
#endif

#if PG_HAS_AVX512_DISPATCH
PG_TARGET_AVX512 inline __m512 mm512_tri_ps(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 p = _mm512_sub_ps(x, _mm512_floor_ps(x));
    const __m512 u = _mm512_fmsub_ps(two, p, one);
    const __m512 abs_u = _mm512_abs_ps(u);
    return _mm512_mul_ps(u, _mm512_sub_ps(one, abs_u));
}

PG_TARGET_AVX512 inline __m512 mm512_tri_d_ps(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 p = _mm512_sub_ps(x, _mm512_floor_ps(x));
    const __m512 u = _mm512_fmsub_ps(two, p, one);
    const __m512 abs_u = _mm512_abs_ps(u);
    return _mm512_mul_ps(two, _mm512_fnmadd_ps(two, abs_u, one));
}

PG_TARGET_AVX512 inline __m512 load2x8_f32_avx512(const float* p0, const float* p1) noexcept {
    const __m256 lo = _mm256_loadu_ps(p0);
    const __m256 hi = _mm256_loadu_ps(p1);
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

PG_TARGET_AVX512 inline void store2x8_f32_avx512(float* p0, float* p1, __m512 v) noexcept {
    _mm256_storeu_ps(p0, _mm512_castps512_ps256(v));
    _mm256_storeu_ps(p1, _mm512_extractf32x8_ps(v, 1));
}

PG_TARGET_AVX512 bool scan_tile_active_avx512(
    int x0, int y0, int z0, size_t sx, size_t sy,
    const float* __restrict pd, const float* __restrict pf,
    const float* __restrict pfl, const float* __restrict pt,
    const float* __restrict psrf, float t_eps
) noexcept {
    const __m512 v_eps = _mm512_set1_ps(1e-4f);
    const __m512 v_teps = _mm512_set1_ps(t_eps);
    for (int x = x0; x < x0 + 8; ++x) {
        const size_t xoff = static_cast<size_t>(x) * sx + static_cast<size_t>(z0);
        for (int y = y0; y < y0 + 8; y += 2) {
            const size_t o0 = xoff + static_cast<size_t>(y) * sy;
            const size_t o1 = o0 + sy;
            const __mmask16 md = _mm512_cmp_ps_mask(load2x8_f32_avx512(pd + o0, pd + o1), v_eps, _CMP_GT_OQ);
            const __mmask16 mf = _mm512_cmp_ps_mask(load2x8_f32_avx512(pf + o0, pf + o1), v_eps, _CMP_GT_OQ);
            const __mmask16 mfl = _mm512_cmp_ps_mask(load2x8_f32_avx512(pfl + o0, pfl + o1), v_eps, _CMP_GT_OQ);
            const __mmask16 mt = _mm512_cmp_ps_mask(load2x8_f32_avx512(pt + o0, pt + o1), v_teps, _CMP_GT_OQ);
            __mmask16 m = static_cast<__mmask16>(md | mf | mfl | mt);
            if (psrf) {
                m = static_cast<__mmask16>(m | _mm512_cmp_ps_mask(load2x8_f32_avx512(psrf + o0, psrf + o1), v_eps, _CMP_GT_OQ));
            }
            if (m != 0) return true;
        }
    }
    return false;
}

PG_TARGET_AVX512 void rb_smooth_row_no_solid_avx512(
    float* __restrict p, const float* __restrict rhs,
    size_t row, int z0, int z1, size_t sx, size_t sy, int x_plus_y, int color, float h2
) noexcept {
    constexpr float kInv6 = 1.0f / 6.0f;
    const __m512 v_h2 = _mm512_set1_ps(h2);
    const __m512 v_inv6 = _mm512_set1_ps(kInv6);
    int z = z0;
    for (; z + 16 <= z1; z += 16) {
        const size_t i = row + static_cast<size_t>(z);
        const __mmask16 m = (((x_plus_y + z) & 1) == color) ? static_cast<__mmask16>(0x5555) : static_cast<__mmask16>(0xAAAA);
        __m512 sum = _mm512_add_ps(_mm512_loadu_ps(p + i - sx), _mm512_loadu_ps(p + i + sx));
        sum = _mm512_add_ps(sum, _mm512_add_ps(_mm512_loadu_ps(p + i - sy), _mm512_loadu_ps(p + i + sy)));
        sum = _mm512_add_ps(sum, _mm512_add_ps(_mm512_loadu_ps(p + i - 1), _mm512_loadu_ps(p + i + 1)));
        const __m512 val = _mm512_mul_ps(_mm512_fmadd_ps(v_h2, _mm512_loadu_ps(rhs + i), sum), v_inv6);
        _mm512_mask_storeu_ps(p + i, m, val);
    }
    const int z_rem = z + (((x_plus_y + z) & 1) ^ color);
    for (int zz = z_rem; zz < z1; zz += 2) {
        const size_t i = row + static_cast<size_t>(zz);
        p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
    }
}

PG_TARGET_AVX512 void residual_row_no_solid_avx512(
    const float* __restrict fp, const float* __restrict frhs, float* __restrict fres,
    size_t row, int z0, int z1, size_t sx, size_t sy, float inv_h2
) noexcept {
    const __m512 v_six = _mm512_set1_ps(6.0f);
    const __m512 v_invh2 = _mm512_set1_ps(inv_h2);
    int z = z0;
    for (; z + 16 <= z1; z += 16) {
        const size_t i = row + static_cast<size_t>(z);
        __m512 sum = _mm512_add_ps(_mm512_loadu_ps(fp + i - sx), _mm512_loadu_ps(fp + i + sx));
        sum = _mm512_add_ps(sum, _mm512_add_ps(_mm512_loadu_ps(fp + i - sy), _mm512_loadu_ps(fp + i + sy)));
        sum = _mm512_add_ps(sum, _mm512_add_ps(_mm512_loadu_ps(fp + i - 1), _mm512_loadu_ps(fp + i + 1)));
        const __m512 lap = _mm512_fmsub_ps(v_six, _mm512_loadu_ps(fp + i), sum);
        _mm512_storeu_ps(fres + i, _mm512_fnmadd_ps(lap, v_invh2, _mm512_loadu_ps(frhs + i)));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        const float sum_n = fp[i - sx] + fp[i + sx] + fp[i - sy] + fp[i + sy] + fp[i - 1] + fp[i + 1];
        fres[i] = frhs[i] - (6.0f * fp[i] - sum_n) * inv_h2;
    }
}

PG_TARGET_AVX512 void divergence_row_no_solid_avx512(
    const float* __restrict pu, const float* __restrict pv, const float* __restrict pw,
    const float* __restrict pexp, float* __restrict rhs0, float* __restrict p0,
    size_t row, int z0, int z1, size_t sx, size_t sy, float inv2dx
) noexcept {
    const __m512 v_inv2dx = _mm512_set1_ps(inv2dx);
    const __m512 v_damp = _mm512_set1_ps(0.72f);
    int z = z0;
    for (; z + 16 <= z1; z += 16) {
        const size_t i = row + static_cast<size_t>(z);
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(pu + i + sx), _mm512_loadu_ps(pu + i - sx));
        d = _mm512_add_ps(d, _mm512_sub_ps(_mm512_loadu_ps(pv + i + sy), _mm512_loadu_ps(pv + i - sy)));
        d = _mm512_add_ps(d, _mm512_sub_ps(_mm512_loadu_ps(pw + i + 1), _mm512_loadu_ps(pw + i - 1)));
        const __m512 div_u = _mm512_fmsub_ps(d, v_inv2dx, _mm512_loadu_ps(pexp + i));
        _mm512_storeu_ps(rhs0 + i, _mm512_sub_ps(_mm512_setzero_ps(), div_u));
        _mm512_storeu_ps(p0 + i, _mm512_mul_ps(_mm512_loadu_ps(p0 + i), v_damp));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        const float div_u = ((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                             (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i];
        rhs0[i] = -div_u;
        p0[i] *= 0.72f;
    }
}

PG_TARGET_AVX512 void grad_proj_row_no_solid_avx512(
    float* __restrict out_u, float* __restrict out_v, float* __restrict out_w,
    const float* __restrict p0, size_t row, int z0, int z1, size_t sx, size_t sy, float inv2dx
) noexcept {
    const __m512 v_inv2dx = _mm512_set1_ps(inv2dx);
    const __m512 v_lo = _mm512_set1_ps(-25.0f);
    const __m512 v_hi = _mm512_set1_ps(25.0f);
    int z = z0;
    for (; z + 16 <= z1; z += 16) {
        const size_t i = row + static_cast<size_t>(z);
        const __m512 dpx = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p0 + i + sx), _mm512_loadu_ps(p0 + i - sx)), v_inv2dx);
        const __m512 dpy = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p0 + i + sy), _mm512_loadu_ps(p0 + i - sy)), v_inv2dx);
        const __m512 dpz = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p0 + i + 1), _mm512_loadu_ps(p0 + i - 1)), v_inv2dx);
        _mm512_storeu_ps(out_u + i, _mm512_min_ps(v_hi, _mm512_max_ps(v_lo, _mm512_sub_ps(_mm512_loadu_ps(out_u + i), dpx))));
        _mm512_storeu_ps(out_v + i, _mm512_min_ps(v_hi, _mm512_max_ps(v_lo, _mm512_sub_ps(_mm512_loadu_ps(out_v + i), dpy))));
        _mm512_storeu_ps(out_w + i, _mm512_min_ps(v_hi, _mm512_max_ps(v_lo, _mm512_sub_ps(_mm512_loadu_ps(out_w + i), dpz))));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        out_u[i] = std::clamp(out_u[i] - (p0[i + sx] - p0[i - sx]) * inv2dx, -25.0f, 25.0f);
        out_v[i] = std::clamp(out_v[i] - (p0[i + sy] - p0[i - sy]) * inv2dx, -25.0f, 25.0f);
        out_w[i] = std::clamp(out_w[i] - (p0[i + 1] - p0[i - 1]) * inv2dx, -25.0f, 25.0f);
    }
}
struct CombustionRowParams {
    float burn_k, cool_f, diss_f, soot_coeff;
    float ign_t, flame_cut, inv_flame_span, edge_erode;
    float buoy_coeff, grav_coeff, turb_scale, dist_scale;
    float wind_dt_x, wind_dt_y, wind_dt_z;
    float exp_coeff, curl_mul, noise_freq, oct2_freq, dist_freq;
    float phase, rt_scale, cool_soot_rate;
    int origin_x, origin_y, origin_z;
    bool is_implosion, fire_soot_condense;
};

PG_TARGET_AVX512 void combustion_row2_avx512(
    float* __restrict pd, float* __restrict pf, float* __restrict pt,
    float* __restrict pfl, float* __restrict pexp,
    float* __restrict pu, float* __restrict pv, float* __restrict pw,
    const uint8_t* __restrict ps, bool tile_clear,
    int x, int y, int z, size_t off0, size_t off1,
    const CombustionRowParams& cp
) noexcept {
    const __m512 v_tamb = _mm512_set1_ps(kAmbientTemp);
    const __m512 v_tign = _mm512_set1_ps(cp.ign_t);
    const __m512 v_fmin = _mm512_set1_ps(1e-4f);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_burnk = _mm512_set1_ps(cp.burn_k);
    const __m512 v_coolf = _mm512_set1_ps(cp.cool_f);
    const __m512 v_dissf = _mm512_set1_ps(cp.diss_f);
    const __m512 v_soot = _mm512_set1_ps(cp.soot_coeff);
    const __m512 v_heat = _mm512_set1_ps(1650.0f);
    const __m512 v_tmax = _mm512_set1_ps(3800.0f);
    const __m512 v_dmax = _mm512_set1_ps(8.0f);
    const __m512 v_f580 = _mm512_set1_ps(cp.flame_cut);
    const __m512 v_inv1400 = _mm512_set1_ps(cp.inv_flame_span);
    const __m512 v_erode = _mm512_set1_ps(cp.edge_erode);
    const __m512 v_buoy = _mm512_set1_ps(cp.buoy_coeff);
    const __m512 v_grav = _mm512_set1_ps(cp.grav_coeff);
    const __m512 v_turb = _mm512_set1_ps(cp.turb_scale);
    const __m512 v_dist = _mm512_set1_ps(cp.dist_scale);
    const __m512 v_wx = _mm512_set1_ps(cp.wind_dt_x);
    const __m512 v_wy = _mm512_set1_ps(cp.wind_dt_y);
    const __m512 v_wz = _mm512_set1_ps(cp.wind_dt_z);
    const __m512 v_025 = _mm512_set1_ps(0.25f);
    const __m512 v_075 = _mm512_set1_ps(0.75f);
    const __m512 v_45 = _mm512_set1_ps(4.5f);
    const __m512 v_exp_c = _mm512_set1_ps(cp.exp_coeff);
    const __m512 v_exp_max = _mm512_set1_ps(4.5f);
    const __m512 v_imp_min = _mm512_set1_ps(-3.5f);
    const __m512 v_045 = _mm512_set1_ps(0.45f);
    const __m512 v_080 = _mm512_set1_ps(0.80f);
    const __m512 v_vmin = _mm512_set1_ps(-25.0f);
    const __m512 v_vmax = _mm512_set1_ps(25.0f);
    const __m512 v_freq = _mm512_set1_ps(cp.noise_freq);
    const __m512 v_dfreq = _mm512_set1_ps(cp.dist_freq);
    const __m512 v_csoot = _mm512_set1_ps(cp.cool_soot_rate);
    const __m512 v_z_step = _mm512_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
    const __m512 v_y_off = _mm512_setr_ps(0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f);
    const __m512 v_gwz = _mm512_add_ps(_mm512_set1_ps(static_cast<float>(cp.origin_z + z)), v_z_step);
    const __m512 v_gwy = _mm512_add_ps(_mm512_set1_ps(static_cast<float>(cp.origin_y + y)), v_y_off);

    __m512 den = load2x8_f32_avx512(pd + off0, pd + off1);
    __m512 ful = load2x8_f32_avx512(pf + off0, pf + off1);
    __m512 tmp = load2x8_f32_avx512(pt + off0, pt + off1);
    __m512 uu = load2x8_f32_avx512(pu + off0, pu + off1);
    __m512 vv = load2x8_f32_avx512(pv + off0, pv + off1);
    __m512 ww = load2x8_f32_avx512(pw + off0, pw + off1);

    const __mmask16 m_t = _mm512_cmp_ps_mask(tmp, v_tign, _CMP_GT_OQ);
    const __mmask16 m_f = _mm512_cmp_ps_mask(ful, v_fmin, _CMP_GT_OQ);
    const __mmask16 m_burn = static_cast<__mmask16>(m_t & m_f);

    const __m512 burned = _mm512_maskz_mul_ps(m_burn, ful, v_burnk);
    ful = _mm512_max_ps(v_zero, _mm512_sub_ps(ful, burned));

    const __m512 t_over = _mm512_max_ps(v_zero, _mm512_sub_ps(tmp, v_tamb));
    tmp = _mm512_fmadd_ps(t_over, v_coolf, v_tamb);
    tmp = _mm512_fmadd_ps(burned, v_heat, tmp);
    tmp = _mm512_min_ps(v_tmax, _mm512_max_ps(v_tamb, tmp));

    den = _mm512_fmadd_ps(den, v_dissf, _mm512_mul_ps(burned, v_soot));
    if (cp.fire_soot_condense) {
        const __m512 cs_up = _mm512_min_ps(
            v_one, _mm512_max_ps(v_zero, _mm512_mul_ps(_mm512_sub_ps(tmp, _mm512_set1_ps(460.0f)), _mm512_set1_ps(1.0f / 360.0f))));
        const __m512 cs_dn = _mm512_sub_ps(
            v_one, _mm512_min_ps(v_one, _mm512_max_ps(v_zero, _mm512_mul_ps(_mm512_sub_ps(tmp, _mm512_set1_ps(1250.0f)), _mm512_set1_ps(1.0f / 850.0f)))));
        den = _mm512_fmadd_ps(_mm512_mul_ps(cs_up, cs_dn), v_csoot, den);
    }
    den = _mm512_min_ps(v_dmax, _mm512_max_ps(v_zero, den));

    __m512 flm_t = _mm512_min_ps(v_two, _mm512_mul_ps(_mm512_max_ps(v_zero, _mm512_sub_ps(tmp, v_f580)), v_inv1400));
    const __m512 shrink_mul = _mm512_max_ps(
        v_zero, _mm512_fnmadd_ps(v_erode, _mm512_max_ps(v_zero, _mm512_sub_ps(v_one, flm_t)), v_one));
    flm_t = _mm512_mul_ps(flm_t, shrink_mul);
    const __m512 flm_w = _mm512_min_ps(v_one, _mm512_fmadd_ps(_mm512_fmadd_ps(burned, v_45, ful), v_075, v_025));
    __m512 flm = _mm512_mul_ps(flm_t, flm_w);

    const __m512 vx_c = _mm512_set1_ps(static_cast<float>(cp.origin_x + x) * cp.noise_freq + cp.phase);
    const __m512 vy_c = _mm512_fmadd_ps(v_gwy, v_freq, _mm512_set1_ps(-cp.phase * 0.7f));
    const __m512 vz_c = _mm512_fmadd_ps(v_gwz, v_freq, _mm512_set1_ps(-cp.phase * 1.4f));
    const __m512 vx_d = _mm512_set1_ps(static_cast<float>(cp.origin_x + x) * cp.dist_freq - cp.phase * 1.9f);
    const __m512 vy_d = _mm512_fmadd_ps(v_gwy, v_dfreq, _mm512_set1_ps(cp.phase * 1.5f));
    const __m512 vz_dc = _mm512_fmadd_ps(v_gwz, v_dfreq, _mm512_set1_ps(-cp.phase * 2.6f));

    if (cp.fire_soot_condense) {
        const __m512 tip_n = mm512_tri_ps(_mm512_add_ps(vx_d, _mm512_sub_ps(vy_d, _mm512_mul_ps(vz_dc, _mm512_set1_ps(1.3f)))));
        const __m512 tip_mod = _mm512_min_ps(_mm512_set1_ps(1.18f), _mm512_max_ps(v_025, _mm512_fmadd_ps(tip_n, _mm512_set1_ps(1.45f), v_075)));
        const __m512 tip_zone = _mm512_max_ps(v_zero, _mm512_sub_ps(v_one, _mm512_min_ps(v_one, _mm512_mul_ps(flm, v_two))));
        flm = _mm512_mul_ps(flm, _mm512_add_ps(_mm512_sub_ps(v_one, tip_zone), _mm512_mul_ps(tip_zone, tip_mod)));
    }

    const __m512 exp_v = cp.is_implosion
        ? _mm512_max_ps(v_imp_min, _mm512_mul_ps(v_exp_c, _mm512_mul_ps(_mm512_min_ps(v_one, _mm512_max_ps(flm, _mm512_mul_ps(den, v_045))), v_080)))
        : _mm512_min_ps(v_exp_max, _mm512_max_ps(v_zero, _mm512_mul_ps(burned, v_exp_c)));

    const __m512 t_new_over = _mm512_max_ps(v_zero, _mm512_sub_ps(tmp, v_tamb));
    ww = _mm512_add_ps(ww, _mm512_fnmadd_ps(den, v_grav, _mm512_mul_ps(t_new_over, v_buoy)));

    const __m512 act = _mm512_min_ps(v_one, _mm512_add_ps(den, flm));
    const __m512 tw = _mm512_mul_ps(v_turb, _mm512_mul_ps(act, _mm512_set1_ps(0.075f)));
    const __m512 px = mm512_tri_d_ps(_mm512_add_ps(vy_c, _mm512_mul_ps(vz_c, _mm512_set1_ps(1.37f))));
    const __m512 py = mm512_tri_d_ps(_mm512_add_ps(vz_c, _mm512_mul_ps(vx_c, _mm512_set1_ps(1.43f))));
    const __m512 pz = mm512_tri_d_ps(_mm512_add_ps(vx_c, _mm512_mul_ps(vy_c, _mm512_set1_ps(1.29f))));
    __m512 tx_c = _mm512_fmsub_ps(_mm512_set1_ps(1.29f), pz, py);
    __m512 ty_c = _mm512_fmsub_ps(_mm512_set1_ps(1.37f), px, pz);
    __m512 tz_c = _mm512_fmsub_ps(_mm512_set1_ps(1.43f), py, px);
    if (cp.curl_mul > 0.35f) {
        const __m512 v_ofreq = _mm512_set1_ps(cp.oct2_freq);
        const __m512 vx_o = _mm512_set1_ps(static_cast<float>(cp.origin_x + x) * cp.oct2_freq - cp.phase * 1.15f);
        const __m512 vy_o = _mm512_fmadd_ps(v_gwy, v_ofreq, _mm512_set1_ps(cp.phase * 0.95f));
        const __m512 vz_o = _mm512_fmadd_ps(v_gwz, v_ofreq, _mm512_set1_ps(-cp.phase * 1.85f));
        const __m512 qx = mm512_tri_d_ps(_mm512_add_ps(vy_o, _mm512_mul_ps(vz_o, _mm512_set1_ps(1.51f))));
        const __m512 qy = mm512_tri_d_ps(_mm512_add_ps(vz_o, _mm512_mul_ps(vx_o, _mm512_set1_ps(1.57f))));
        const __m512 qz = mm512_tri_d_ps(_mm512_add_ps(vx_o, _mm512_mul_ps(vy_o, _mm512_set1_ps(1.47f))));
        const __m512 oct_w = _mm512_set1_ps(0.38f);
        tx_c = _mm512_fmadd_ps(oct_w, _mm512_fmsub_ps(_mm512_set1_ps(1.47f), qz, qy), tx_c);
        ty_c = _mm512_fmadd_ps(oct_w, _mm512_fmsub_ps(_mm512_set1_ps(1.51f), qx, qz), ty_c);
        tz_c = _mm512_fmadd_ps(oct_w, _mm512_fmsub_ps(_mm512_set1_ps(1.57f), qy, qx), tz_c);
    }

    const __m512 w_wgt = _mm512_fmadd_ps(act, v_075, v_025);
    uu = _mm512_fmadd_ps(v_wx, w_wgt, _mm512_fmadd_ps(tx_c, tw, uu));
    vv = _mm512_fmadd_ps(v_wy, w_wgt, _mm512_fmadd_ps(ty_c, tw, vv));
    ww = _mm512_fmadd_ps(v_wz, w_wgt, _mm512_fmadd_ps(tz_c, tw, ww));

    if (cp.dist_scale > 0.0f) {
        const __m512 d_w = _mm512_mul_ps(
            v_dist, _mm512_min_ps(v_one, _mm512_fmadd_ps(flm, v_two, _mm512_mul_ps(den, v_025))));
        const __m512 dx_f = mm512_tri_ps(_mm512_add_ps(vy_d, _mm512_mul_ps(vz_dc, _mm512_set1_ps(1.61f))));
        const __m512 dy_f = mm512_tri_ps(_mm512_add_ps(vz_dc, _mm512_mul_ps(vx_d, _mm512_set1_ps(1.53f))));
        const __m512 dz_f = mm512_tri_ps(_mm512_add_ps(vx_d, _mm512_mul_ps(vy_d, _mm512_set1_ps(1.71f))));
        uu = _mm512_fmadd_ps(dx_f, d_w, uu);
        vv = _mm512_fmadd_ps(dy_f, d_w, vv);
        ww = _mm512_fmadd_ps(dz_f, d_w, ww);
    }

    if (cp.rt_scale > 0.0f) {
        const __m512 rt_t = _mm512_min_ps(v_one, _mm512_mul_ps(t_new_over, _mm512_set1_ps(1.0f / 1800.0f)));
        const __m512 vz_rt = _mm512_fmadd_ps(v_gwz, _mm512_set1_ps(0.19f), _mm512_set1_ps(-cp.phase * 1.7f));
        const __m512 rt_fx = mm512_tri_ps(_mm512_add_ps(vy_d, vz_rt));
        const __m512 rt_fy = mm512_tri_ps(_mm512_add_ps(vx_d, vz_rt));
        const __m512 rt_amp = _mm512_mul_ps(_mm512_set1_ps(cp.rt_scale), _mm512_mul_ps(rt_t, act));
        uu = _mm512_fmadd_ps(rt_fx, rt_amp, uu);
        vv = _mm512_fmadd_ps(rt_fy, rt_amp, vv);
    }

    uu = _mm512_min_ps(v_vmax, _mm512_max_ps(v_vmin, uu));
    vv = _mm512_min_ps(v_vmax, _mm512_max_ps(v_vmin, vv));
    ww = _mm512_min_ps(v_vmax, _mm512_max_ps(v_vmin, ww));

    if (tile_clear) {
        store2x8_f32_avx512(pd + off0, pd + off1, den);
        store2x8_f32_avx512(pf + off0, pf + off1, ful);
        store2x8_f32_avx512(pt + off0, pt + off1, tmp);
        store2x8_f32_avx512(pfl + off0, pfl + off1, flm);
        store2x8_f32_avx512(pexp + off0, pexp + off1, exp_v);
        store2x8_f32_avx512(pu + off0, pu + off1, uu);
        store2x8_f32_avx512(pv + off0, pv + off1, vv);
        store2x8_f32_avx512(pw + off0, pw + off1, ww);
    } else {
        uint64_t m0 = 0, m1 = 0;
        std::memcpy(&m0, ps + off0, sizeof(m0));
        std::memcpy(&m1, ps + off1, sizeof(m1));
        float su[16] = {}, sv[16] = {}, sw[16] = {};
        if (m0 | m1) {
            for (int k = 0; k < 8; ++k) {
                if (ps[off0 + k]) { su[k] = pu[off0 + k]; sv[k] = pv[off0 + k]; sw[k] = pw[off0 + k]; }
                if (ps[off1 + k]) { su[8 + k] = pu[off1 + k]; sv[8 + k] = pv[off1 + k]; sw[8 + k] = pw[off1 + k]; }
            }
        }
        store2x8_f32_avx512(pd + off0, pd + off1, den);
        store2x8_f32_avx512(pf + off0, pf + off1, ful);
        store2x8_f32_avx512(pt + off0, pt + off1, tmp);
        store2x8_f32_avx512(pfl + off0, pfl + off1, flm);
        store2x8_f32_avx512(pexp + off0, pexp + off1, exp_v);
        store2x8_f32_avx512(pu + off0, pu + off1, uu);
        store2x8_f32_avx512(pv + off0, pv + off1, vv);
        store2x8_f32_avx512(pw + off0, pw + off1, ww);
        if (m0 | m1) {
            for (int k = 0; k < 8; ++k) {
                if (ps[off0 + k]) {
                    const size_t si = off0 + k;
                    pd[si] = 0.0f; pf[si] = 0.0f; pt[si] = kAmbientTemp; pfl[si] = 0.0f; pexp[si] = 0.0f;
                    pu[si] = su[k]; pv[si] = sv[k]; pw[si] = sw[k];
                }
                if (ps[off1 + k]) {
                    const size_t si = off1 + k;
                    pd[si] = 0.0f; pf[si] = 0.0f; pt[si] = kAmbientTemp; pfl[si] = 0.0f; pexp[si] = 0.0f;
                    pu[si] = su[8 + k]; pv[si] = sv[8 + k]; pw[si] = sw[8 + k];
                }
            }
        }
    }
}
#endif // PG_HAS_AVX512_DISPATCH

#if defined(__AVX2__) && defined(__FMA__)
inline void rb_smooth_row_no_solid_avx2(
    float* __restrict p, const float* __restrict rhs,
    size_t row, int z0, int z1, size_t sx, size_t sy, int x_plus_y, int color, float h2
) noexcept {
    constexpr float kInv6 = 1.0f / 6.0f;
    const __m256 v_h2 = _mm256_set1_ps(h2);
    const __m256 v_inv6 = _mm256_set1_ps(kInv6);
    const __m256i m_even = _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0);
    const __m256i m_odd  = _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1);
    int z = z0;
    for (; z + 8 <= z1; z += 8) {
        const size_t i = row + static_cast<size_t>(z);
        const __m256i m = (((x_plus_y + z) & 1) == color) ? m_even : m_odd;
        __m256 sum = _mm256_add_ps(_mm256_loadu_ps(p + i - sx), _mm256_loadu_ps(p + i + sx));
        sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_loadu_ps(p + i - sy), _mm256_loadu_ps(p + i + sy)));
        sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_loadu_ps(p + i - 1), _mm256_loadu_ps(p + i + 1)));
        const __m256 val = _mm256_mul_ps(_mm256_fmadd_ps(v_h2, _mm256_loadu_ps(rhs + i), sum), v_inv6);
        _mm256_maskstore_ps(p + i, m, val);
    }
    const int z_rem = z + (((x_plus_y + z) & 1) ^ color);
    for (int zz = z_rem; zz < z1; zz += 2) {
        const size_t i = row + static_cast<size_t>(zz);
        p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
    }
}

inline void residual_row_no_solid_avx2(
    const float* __restrict fp, const float* __restrict frhs, float* __restrict fres,
    size_t row, int z0, int z1, size_t sx, size_t sy, float inv_h2
) noexcept {
    const __m256 v_six = _mm256_set1_ps(6.0f);
    const __m256 v_invh2 = _mm256_set1_ps(inv_h2);
    int z = z0;
    for (; z + 8 <= z1; z += 8) {
        const size_t i = row + static_cast<size_t>(z);
        __m256 sum = _mm256_add_ps(_mm256_loadu_ps(fp + i - sx), _mm256_loadu_ps(fp + i + sx));
        sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_loadu_ps(fp + i - sy), _mm256_loadu_ps(fp + i + sy)));
        sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_loadu_ps(fp + i - 1), _mm256_loadu_ps(fp + i + 1)));
        const __m256 lap = _mm256_fmsub_ps(v_six, _mm256_loadu_ps(fp + i), sum);
        _mm256_storeu_ps(fres + i, _mm256_fnmadd_ps(lap, v_invh2, _mm256_loadu_ps(frhs + i)));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        const float sum_n = fp[i - sx] + fp[i + sx] + fp[i - sy] + fp[i + sy] + fp[i - 1] + fp[i + 1];
        fres[i] = frhs[i] - (6.0f * fp[i] - sum_n) * inv_h2;
    }
}

inline void divergence_row_no_solid_avx2(
    const float* __restrict pu, const float* __restrict pv, const float* __restrict pw,
    const float* __restrict pexp, float* __restrict rhs0, float* __restrict p0,
    size_t row, int z0, int z1, size_t sx, size_t sy, float inv2dx
) noexcept {
    const __m256 v_inv2dx = _mm256_set1_ps(inv2dx);
    const __m256 v_damp = _mm256_set1_ps(0.72f);
    int z = z0;
    for (; z + 8 <= z1; z += 8) {
        const size_t i = row + static_cast<size_t>(z);
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(pu + i + sx), _mm256_loadu_ps(pu + i - sx));
        d = _mm256_add_ps(d, _mm256_sub_ps(_mm256_loadu_ps(pv + i + sy), _mm256_loadu_ps(pv + i - sy)));
        d = _mm256_add_ps(d, _mm256_sub_ps(_mm256_loadu_ps(pw + i + 1), _mm256_loadu_ps(pw + i - 1)));
        const __m256 div_u = _mm256_fmsub_ps(d, v_inv2dx, _mm256_loadu_ps(pexp + i));
        _mm256_storeu_ps(rhs0 + i, _mm256_sub_ps(_mm256_setzero_ps(), div_u));
        _mm256_storeu_ps(p0 + i, _mm256_mul_ps(_mm256_loadu_ps(p0 + i), v_damp));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        const float div_u = ((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                             (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i];
        rhs0[i] = -div_u;
        p0[i] *= 0.72f;
    }
}

inline void grad_proj_row_no_solid_avx2(
    float* __restrict out_u, float* __restrict out_v, float* __restrict out_w,
    const float* __restrict p0, size_t row, int z0, int z1, size_t sx, size_t sy, float inv2dx
) noexcept {
    const __m256 v_inv2dx = _mm256_set1_ps(inv2dx);
    const __m256 v_lo = _mm256_set1_ps(-25.0f);
    const __m256 v_hi = _mm256_set1_ps(25.0f);
    int z = z0;
    for (; z + 8 <= z1; z += 8) {
        const size_t i = row + static_cast<size_t>(z);
        const __m256 dpx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p0 + i + sx), _mm256_loadu_ps(p0 + i - sx)), v_inv2dx);
        const __m256 dpy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p0 + i + sy), _mm256_loadu_ps(p0 + i - sy)), v_inv2dx);
        const __m256 dpz = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p0 + i + 1), _mm256_loadu_ps(p0 + i - 1)), v_inv2dx);
        _mm256_storeu_ps(out_u + i, _mm256_min_ps(v_hi, _mm256_max_ps(v_lo, _mm256_sub_ps(_mm256_loadu_ps(out_u + i), dpx))));
        _mm256_storeu_ps(out_v + i, _mm256_min_ps(v_hi, _mm256_max_ps(v_lo, _mm256_sub_ps(_mm256_loadu_ps(out_v + i), dpy))));
        _mm256_storeu_ps(out_w + i, _mm256_min_ps(v_hi, _mm256_max_ps(v_lo, _mm256_sub_ps(_mm256_loadu_ps(out_w + i), dpz))));
    }
    for (; z < z1; ++z) {
        const size_t i = row + static_cast<size_t>(z);
        out_u[i] = std::clamp(out_u[i] - (p0[i + sx] - p0[i - sx]) * inv2dx, -25.0f, 25.0f);
        out_v[i] = std::clamp(out_v[i] - (p0[i + sy] - p0[i - sy]) * inv2dx, -25.0f, 25.0f);
        out_w[i] = std::clamp(out_w[i] - (p0[i + 1] - p0[i - 1]) * inv2dx, -25.0f, 25.0f);
    }
}
#endif

struct SmokeFireSolver {
    int nx = 0, ny = 0, nz = 0;
    int origin_x = 0, origin_y = 0, origin_z = 0;
    int tx = 0, ty = 0, tz = 0, ntiles = 0;
    size_t n = 0;

    AlignedFloatBuffer u, v, w;
    AlignedFloatBuffer u0, v0, w0;
    AlignedFloatBuffer density, fuel, temp, flame;
    AlignedFloatBuffer density0, fuel0, temp0;
    AlignedFloatBuffer curl_x, curl_y, curl_z, curl_mag;
    AlignedFloatBuffer expansion;
    AlignedFloatBuffer packed_dft;

    AlignedFloatBuffer rest_x, rest_y, rest_z;
    AlignedFloatBuffer rest_x0, rest_y0, rest_z0;
    AlignedFloatBuffer packed_rest;
    bool rest_initialized = false;

    std::vector<uint8_t> tile_active, tile_dilated, tile_prev, tile_has_solid;
    std::vector<int> active_tile_list;

    static constexpr int kMaxParticles = 512;
    struct FlameParticle {
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        float age = 0.0f, max_age = 0.0f;
        float temp_k = 2400.0f;
    };
    std::vector<FlameParticle> particles;
    AlignedFloatBuffer packed_particles;
    AlignedFloatBuffer packed_particle_vel;
    AlignedFloatBuffer packed_particle_temp;
    int active_particle_count = 0;

    int last_has_collider = -1;
    int last_col_shape = -1;
    int last_close_floor = -1;
    int last_boundary_flags = -1;
    bool has_world_floor = false;
    int world_floor_vz = 0;
    int last_world_floor_enabled = -1;
    int last_world_floor_vz = 0;
    bool tiles_need_full_scan = true;
    bool mg_has_any_solid = true;
    bool mg_coarse_solid_dirty = true;
    int last_col_moving = 0;
    float last_col_min[3] = {0.0f, 0.0f, 0.0f};
    float last_col_max[3] = {0.0f, 0.0f, 0.0f};

    std::vector<uint8_t> custom_solid;
    std::vector<uint8_t> emitter_mask;
    AlignedFloatBuffer surface_fuel, surface_fuel0;
    AlignedFloatBuffer solid_vx, solid_vy, solid_vz;
    float flame_light_info[4] = {0.5f, 0.5f, 0.25f, 0.0f};

    AlignedFloatBuffer curve_tx, curve_ty, curve_tz;
    AlignedFloatBuffer curve_nx, curve_ny, curve_nz;
    AlignedFloatBuffer curve_s, curve_w;
    int curve_bbox[6] = {0, 0, 0, 0, 0, 0};
    int curve_cyclic = 0;

    MultigridLevel mg[3];

    static inline int snap8(int val) noexcept {
        const int clamped = std::clamp(val, 16, 256);
        return std::clamp(((clamped + 7) & ~7), 16, 256);
    }

    SmokeFireSolver(int in_nx, int in_ny, int in_nz) {
        nx = snap8(in_nx);
        ny = snap8(in_ny);
        nz = snap8(in_nz);
        tx = nx >> 3;
        ty = ny >> 3;
        tz = nz >> 3;
        ntiles = tx * ty * tz;
        n = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);

        u.resize(n, 0.0f);
        v.resize(n, 0.0f);
        w.resize(n, 0.0f);
        u0.resize(n, 0.0f);
        v0.resize(n, 0.0f);
        w0.resize(n, 0.0f);

        density.resize(n, 0.0f);
        fuel.resize(n, 0.0f);
        temp.resize(n, kAmbientTemp);
        flame.resize(n, 0.0f);

        density0.resize(n, 0.0f);
        fuel0.resize(n, 0.0f);
        temp0.resize(n, kAmbientTemp);

        curl_x.resize(n, 0.0f);
        curl_y.resize(n, 0.0f);
        curl_z.resize(n, 0.0f);
        curl_mag.resize(n, 0.0f);
        expansion.resize(n, 0.0f);
        packed_dft.resize(n * 3, 0.0f);

        particles.resize(kMaxParticles);
        packed_particles.resize(kMaxParticles * 3, 0.0f);
        packed_particle_vel.resize(kMaxParticles * 3, 0.0f);
        packed_particle_temp.resize(kMaxParticles, 0.0f);
        active_particle_count = 0;

        tile_active.assign(ntiles, 0);
        tile_dilated.assign(ntiles, 0);
        tile_prev.assign(ntiles, 0);
        tile_has_solid.assign(ntiles, 1);
        active_tile_list.reserve(ntiles);

        mg[0].init(nx, ny, nz);
        mg[1].init(nx / 2, ny / 2, nz / 2);
        mg[2].init(nx / 4, ny / 4, nz / 4);
        custom_solid.assign(n, 0);
        emitter_mask.assign(n, 0);
    }

    inline size_t idx(int x, int y, int z) const noexcept {
        return (static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
                   static_cast<size_t>(nz) +
               static_cast<size_t>(z);
    }

    inline void tile_coords(int t, int& bx, int& by, int& bz) const noexcept {
        const int yz = ty * tz;
        bx = t / yz;
        const int rem = t - bx * yz;
        by = rem / tz;
        bz = rem - by * tz;
    }

    inline void tile_interior_bounds(int t, int& x0, int& y0, int& z0, int& x1, int& y1, int& z1) const noexcept {
        int bx, by, bz;
        tile_coords(t, bx, by, bz);
        x0 = std::max(1, bx * 8);
        y0 = std::max(1, by * 8);
        z0 = std::max(1, bz * 8);
        x1 = std::min(nx - 1, (bx + 1) * 8);
        y1 = std::min(ny - 1, (by + 1) * 8);
        z1 = std::min(nz - 1, (bz + 1) * 8);
    }

    void ensure_rest_buffers() {
        if (packed_rest.count != n * 3) {
            rest_x.resize(n, 0.0f);
            rest_y.resize(n, 0.0f);
            rest_z.resize(n, 0.0f);
            rest_x0.resize(n, 0.0f);
            rest_y0.resize(n, 0.0f);
            rest_z0.resize(n, 0.0f);
            packed_rest.resize(n * 3, 0.0f);
            rest_initialized = false;
        }
        if (!rest_initialized) {
            const float inv_nx = 1.0f / static_cast<float>(nx);
            const float inv_ny = 1.0f / static_cast<float>(ny);
            const float inv_nz = 1.0f / static_cast<float>(nz);
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int x = 0; x < nx; ++x) {
                for (int y = 0; y < ny; ++y) {
                    const float rx = (static_cast<float>(x) + 0.5f) * inv_nx;
                    const float ry = (static_cast<float>(y) + 0.5f) * inv_ny;
                    const size_t row = (static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
                                       static_cast<size_t>(nz);
                    for (int z = 0; z < nz; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        const float rz = (static_cast<float>(z) + 0.5f) * inv_nz;
                        rest_x.ptr[i] = rx;
                        rest_y.ptr[i] = ry;
                        rest_z.ptr[i] = rz;
                        packed_rest.ptr[i * 3 + 0] = rx;
                        packed_rest.ptr[i * 3 + 1] = ry;
                        packed_rest.ptr[i * 3 + 2] = rz;
                    }
                }
            }
            rest_initialized = true;
        }
    }

    void set_curve_guide(
        const float* pts_and_tans,
        int count,
        const float dom_min[3],
        float dx,
        float tube_radius,
        int cyclic
    ) {
        if (!pts_and_tans || count < 2) {
            curve_w.fill(0.0f);
            for (int k = 0; k < 6; ++k) curve_bbox[k] = 0;
            curve_cyclic = 0;
            return;
        }
        if (curve_w.count != n) {
            curve_tx.resize(n, 0.0f);
            curve_ty.resize(n, 0.0f);
            curve_tz.resize(n, 0.0f);
            curve_nx.resize(n, 0.0f);
            curve_ny.resize(n, 0.0f);
            curve_nz.resize(n, 0.0f);
            curve_s.resize(n, 0.0f);
            curve_w.resize(n, 0.0f);
        } else {
            curve_w.fill(0.0f);
        }
        curve_cyclic = (cyclic != 0) ? 1 : 0;

        float mn[3] = {1e9f, 1e9f, 1e9f};
        float mx[3] = {-1e9f, -1e9f, -1e9f};
        for (int k = 0; k < count; ++k) {
            const float* pt = pts_and_tans + k * 6;
            for (int c = 0; c < 3; ++c) {
                mn[c] = std::min(mn[c], pt[c]);
                mx[c] = std::max(mx[c], pt[c]);
            }
        }
        const float safe_dx = std::max(finite_or(dx, 0.1f), 1e-4f);
        const float rad = std::max(finite_or(tube_radius, safe_dx * 1.5f), safe_dx * 1.5f);
        const float r_max = std::max(rad * 2.5f, safe_dx * 3.5f);
        const float inv_dx = 1.0f / safe_dx;
        const int bx0 = std::max(1, safe_float_to_int(std::floor((mn[0] - r_max - dom_min[0]) * inv_dx)));
        const int by0 = std::max(1, safe_float_to_int(std::floor((mn[1] - r_max - dom_min[1]) * inv_dx)));
        const int bz0 = std::max(1, safe_float_to_int(std::floor((mn[2] - r_max - dom_min[2]) * inv_dx)));
        const int bx1 = std::min(nx - 1, safe_float_to_int(std::ceil((mx[0] + r_max - dom_min[0]) * inv_dx)) + 1);
        const int by1 = std::min(ny - 1, safe_float_to_int(std::ceil((mx[1] + r_max - dom_min[1]) * inv_dx)) + 1);
        const int bz1 = std::min(nz - 1, safe_float_to_int(std::ceil((mx[2] + r_max - dom_min[2]) * inv_dx)) + 1);
        if (bx0 >= bx1 || by0 >= by1 || bz0 >= bz1) {
            for (int k = 0; k < 6; ++k) curve_bbox[k] = 0;
            return;
        }
        curve_bbox[0] = bx0;
        curve_bbox[1] = by0;
        curve_bbox[2] = bz0;
        curve_bbox[3] = bx1;
        curve_bbox[4] = by1;
        curve_bbox[5] = bz1;

        const int seg_cnt = curve_cyclic ? count : (count - 1);
        const float inv_seg = 1.0f / static_cast<float>(std::max(1, seg_cnt));
        const float r_max2 = r_max * r_max;
        const float inv_rad2 = 1.0f / (rad * rad);
        const float ramp_in = 1.0f / std::max(1e-4f, rad * 0.35f);

#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int x = bx0; x < bx1; ++x) {
            for (int y = by0; y < by1; ++y) {
                const float wx = dom_min[0] + (static_cast<float>(x) + 0.5f) * safe_dx;
                const float wy = dom_min[1] + (static_cast<float>(y) + 0.5f) * safe_dx;
                for (int z = bz0; z < bz1; ++z) {
                    const float wz = dom_min[2] + (static_cast<float>(z) + 0.5f) * safe_dx;
                    float best_d2 = 1e18f;
                    float best_qx = wx, best_qy = wy, best_qz = wz;
                    float best_tx = 0.0f, best_ty = 0.0f, best_tz = 1.0f;
                    float best_s = 0.0f;

                    for (int s_i = 0; s_i < seg_cnt; ++s_i) {
                        const int k0 = s_i;
                        const int k1 = (s_i + 1) % count;
                        const float* a = pts_and_tans + k0 * 6;
                        const float* b = pts_and_tans + k1 * 6;
                        const float abx = b[0] - a[0];
                        const float aby = b[1] - a[1];
                        const float abz = b[2] - a[2];
                        const float ab2 = abx * abx + aby * aby + abz * abz;
                        float u_p = (ab2 > 1e-10f)
                                        ? ((wx - a[0]) * abx + (wy - a[1]) * aby + (wz - a[2]) * abz) / ab2
                                        : 0.0f;
                        u_p = std::clamp(u_p, 0.0f, 1.0f);
                        const float qx = a[0] + u_p * abx;
                        const float qy = a[1] + u_p * aby;
                        const float qz = a[2] + u_p * abz;
                        const float dxq = qx - wx;
                        const float dyq = qy - wy;
                        const float dzq = qz - wz;
                        const float d2 = dxq * dxq + dyq * dyq + dzq * dzq;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_qx = qx;
                            best_qy = qy;
                            best_qz = qz;
                            float tx_c = a[3] + u_p * (b[3] - a[3]);
                            float ty_c = a[4] + u_p * (b[4] - a[4]);
                            float tz_c = a[5] + u_p * (b[5] - a[5]);
                            const float tlen = std::sqrt(tx_c * tx_c + ty_c * ty_c + tz_c * tz_c);
                            if (tlen > 1e-5f) {
                                best_tx = tx_c / tlen;
                                best_ty = ty_c / tlen;
                                best_tz = tz_c / tlen;
                            } else if (ab2 > 1e-10f) {
                                const float ablen = std::sqrt(ab2);
                                best_tx = abx / ablen;
                                best_ty = aby / ablen;
                                best_tz = abz / ablen;
                            } else {
                                best_tx = 0.0f;
                                best_ty = 0.0f;
                                best_tz = 1.0f;
                            }
                            best_s = (static_cast<float>(s_i) + u_p) * inv_seg;
                        }
                    }

                    if (best_d2 > r_max2) continue;
                    const size_t i = idx(x, y, z);
                    const float dist = std::sqrt(best_d2);
                    float nrm_x = 0.0f, nrm_y = 0.0f, nrm_z = 0.0f;
                    if (dist > 1e-5f) {
                        const float inv_d = 1.0f / dist;
                        const float radial_in = std::min(1.0f, dist * ramp_in);
                        nrm_x = (best_qx - wx) * inv_d * radial_in;
                        nrm_y = (best_qy - wy) * inv_d * radial_in;
                        nrm_z = (best_qz - wz) * inv_d * radial_in;
                    }
                    curve_tx.ptr[i] = best_tx;
                    curve_ty.ptr[i] = best_ty;
                    curve_tz.ptr[i] = best_tz;
                    curve_nx.ptr[i] = nrm_x;
                    curve_ny.ptr[i] = nrm_y;
                    curve_nz.ptr[i] = nrm_z;
                    curve_s.ptr[i] = best_s;
                    curve_w.ptr[i] = std::exp(-best_d2 * inv_rad2);
                }
            }
        }
    }

    void set_solid_velocity(const float* vx, const float* vy, const float* vz) {
        if (!vx || !vy || !vz) return;
        if (solid_vx.count != n) {
            solid_vx.resize(n, 0.0f);
            solid_vy.resize(n, 0.0f);
            solid_vz.resize(n, 0.0f);
        }
        std::memcpy(solid_vx.ptr, vx, n * sizeof(float));
        std::memcpy(solid_vy.ptr, vy, n * sizeof(float));
        std::memcpy(solid_vz.ptr, vz, n * sizeof(float));
        tiles_need_full_scan = true;
    }

    void set_burnable_mask(const uint8_t* mask, float initial_fuel) {
        tiles_need_full_scan = true;
        if (!mask) {
            if (surface_fuel.count == n) surface_fuel.fill(0.0f);
            if (surface_fuel0.count == n) surface_fuel0.fill(0.0f);
            return;
        }
        if (surface_fuel.count != n) {
            surface_fuel.resize(n, 0.0f);
            surface_fuel0.resize(n, 0.0f);
        }
        const float f_amt = std::max(0.0f, finite_or(initial_fuel, 0.0f));
        const float inv255 = 1.0f / 255.0f;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (n > 16384)
#endif
        for (size_t i = 0; i < n; ++i) {
            const float val = (static_cast<float>(mask[i]) * inv255) * f_amt;
            surface_fuel0.ptr[i] = val;
            surface_fuel.ptr[i] = val;
        }
    }

    void shift_voxels(int sx, int sy, int sz) {
        if (sx == 0 && sy == 0 && sz == 0) return;
        const auto shift_field = [&](AlignedFloatBuffer& dst, AlignedFloatBuffer& scratch, float fill_val) {
            if (dst.count != n || scratch.count != n) return;
            std::memcpy(scratch.ptr, dst.ptr, n * sizeof(float));
            const size_t stride_x = static_cast<size_t>(ny) * static_cast<size_t>(nz);
            const size_t stride_y = static_cast<size_t>(nz);
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int x = 0; x < nx; ++x) {
                for (int y = 0; y < ny; ++y) {
                    const int64_t src_x64 = static_cast<int64_t>(x) + static_cast<int64_t>(sx);
                    const int64_t src_y64 = static_cast<int64_t>(y) + static_cast<int64_t>(sy);
                    const size_t d_row = static_cast<size_t>(x) * stride_x + static_cast<size_t>(y) * stride_y;
                    if (src_x64 < 0 || src_x64 >= nx || src_y64 < 0 || src_y64 >= ny) {
                        for (int z = 0; z < nz; ++z) dst.ptr[d_row + static_cast<size_t>(z)] = fill_val;
                        continue;
                    }
                    const size_t s_row = static_cast<size_t>(src_x64) * stride_x + static_cast<size_t>(src_y64) * stride_y;
                    for (int z = 0; z < nz; ++z) {
                        const int64_t src_z64 = static_cast<int64_t>(z) + static_cast<int64_t>(sz);
                        dst.ptr[d_row + static_cast<size_t>(z)] =
                            (src_z64 >= 0 && src_z64 < nz) ? scratch.ptr[s_row + static_cast<size_t>(src_z64)] : fill_val;
                    }
                }
            }
        };

        shift_field(density, density0, 0.0f);
        shift_field(fuel, fuel0, 0.0f);
        shift_field(temp, temp0, kAmbientTemp);
        shift_field(flame, curl_mag, 0.0f);
        shift_field(u, u0, 0.0f);
        shift_field(v, v0, 0.0f);
        shift_field(w, w0, 0.0f);
        if (surface_fuel.count == n) {
            shift_field(surface_fuel, curl_x, 0.0f);
        }
        if (surface_fuel0.count == n) {
            shift_field(surface_fuel0, curl_x, 0.0f);
        }
        if (rest_initialized && rest_x.count == n) {
            const float inv_nx = 1.0f / static_cast<float>(nx);
            const float inv_ny = 1.0f / static_cast<float>(ny);
            const float inv_nz = 1.0f / static_cast<float>(nz);
            auto shift_rest_axis = [&](AlignedFloatBuffer& dst, AlignedFloatBuffer& scratch, int axis) {
                if (dst.count != n || scratch.count != n) return;
                std::memcpy(scratch.ptr, dst.ptr, n * sizeof(float));
                const size_t stride_x = static_cast<size_t>(ny) * static_cast<size_t>(nz);
                const size_t stride_y = static_cast<size_t>(nz);
#if defined(_OPENMP)
                #pragma omp parallel for collapse(2) schedule(static)
#endif
                for (int x = 0; x < nx; ++x) {
                    for (int y = 0; y < ny; ++y) {
                        const int64_t src_x64 = static_cast<int64_t>(x) + static_cast<int64_t>(sx);
                        const int64_t src_y64 = static_cast<int64_t>(y) + static_cast<int64_t>(sy);
                        const size_t d_row = static_cast<size_t>(x) * stride_x + static_cast<size_t>(y) * stride_y;
                        const bool xy_in = (src_x64 >= 0 && src_x64 < nx && src_y64 >= 0 && src_y64 < ny);
                        const size_t s_row = xy_in ? (static_cast<size_t>(src_x64) * stride_x + static_cast<size_t>(src_y64) * stride_y) : 0;
                        const float def_xy = (axis == 0) ? ((static_cast<float>(x) + 0.5f) * inv_nx)
                                                         : ((static_cast<float>(y) + 0.5f) * inv_ny);
                        for (int z = 0; z < nz; ++z) {
                            const int64_t src_z64 = static_cast<int64_t>(z) + static_cast<int64_t>(sz);
                            if (xy_in && src_z64 >= 0 && src_z64 < nz) {
                                dst.ptr[d_row + static_cast<size_t>(z)] = scratch.ptr[s_row + static_cast<size_t>(src_z64)];
                            } else {
                                dst.ptr[d_row + static_cast<size_t>(z)] = (axis == 2) ? ((static_cast<float>(z) + 0.5f) * inv_nz) : def_xy;
                            }
                        }
                    }
                }
            };
            shift_rest_axis(rest_x, rest_x0, 0);
            shift_rest_axis(rest_y, rest_y0, 1);
            shift_rest_axis(rest_z, rest_z0, 2);
            if (packed_rest.count == n * 3) {
                const ptrdiff_t n_s = static_cast<ptrdiff_t>(n);
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if (n > 16384)
#endif
                for (ptrdiff_t i = 0; i < n_s; ++i) {
                    const size_t p3 = static_cast<size_t>(i) * 3;
                    packed_rest.ptr[p3 + 0] = rest_x.ptr[i];
                    packed_rest.ptr[p3 + 1] = rest_y.ptr[i];
                    packed_rest.ptr[p3 + 2] = rest_z.ptr[i];
                }
            }
        }
        curl_x.fill(0.0f);
        curl_y.fill(0.0f);
        curl_z.fill(0.0f);
        curl_mag.fill(0.0f);
        mg[0].p.fill(0.0f);
        std::fill(tile_prev.begin(), tile_prev.end(), 1);
        tiles_need_full_scan = true;
        mg_coarse_solid_dirty = true;
        origin_x = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_x) + sx, -1000000000, 1000000000));
        origin_y = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_y) + sy, -1000000000, 1000000000));
        origin_z = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_z) + sz, -1000000000, 1000000000));
        last_world_floor_enabled = -1;

        const float dx_norm = static_cast<float>(sx) / static_cast<float>(nx);
        const float dy_norm = static_cast<float>(sy) / static_cast<float>(ny);
        const float dz_norm = static_cast<float>(sz) / static_cast<float>(nz);
        int out_n = 0;
        for (int k = 0; k < kMaxParticles; ++k) {
            auto& pt = particles[k];
            if (pt.age >= pt.max_age || pt.max_age <= 0.0f) continue;
            pt.x -= dx_norm;
            pt.y -= dy_norm;
            pt.z -= dz_norm;
            if (!(pt.x >= 0.005f && pt.x <= 0.995f && pt.y >= 0.005f && pt.y <= 0.995f && pt.z >= 0.005f && pt.z <= 0.995f)) {
                pt.age = pt.max_age;
                continue;
            }
            const size_t p3 = static_cast<size_t>(out_n) * 3;
            packed_particles.ptr[p3 + 0] = pt.x;
            packed_particles.ptr[p3 + 1] = pt.y;
            packed_particles.ptr[p3 + 2] = pt.z;
            packed_particle_vel.ptr[p3 + 0] = pt.vx;
            packed_particle_vel.ptr[p3 + 1] = pt.vy;
            packed_particle_vel.ptr[p3 + 2] = pt.vz;
            packed_particle_temp.ptr[out_n] = std::clamp((pt.temp_k - 360.0f) * (1.0f / 2600.0f), 0.0f, 1.0f);
            ++out_n;
        }
        active_particle_count = out_n;
        flame_light_info[0] = std::clamp(flame_light_info[0] - dx_norm, 0.0f, 1.0f);
        flame_light_info[1] = std::clamp(flame_light_info[1] - dy_norm, 0.0f, 1.0f);
        flame_light_info[2] = std::clamp(flame_light_info[2] - dz_norm, 0.0f, 1.0f);
        packed_dft.fill(0.0f);
    }

    void set_origin(int ox, int oy, int oz) {
        if (origin_x != ox || origin_y != oy || origin_z != oz) {
            const bool oz_changed = (origin_z != oz);
            origin_x = ox;
            origin_y = oy;
            origin_z = oz;
            last_world_floor_enabled = -1;
            if (oz_changed && has_world_floor) {
                tiles_need_full_scan = true;
                mg_coarse_solid_dirty = true;
            }
        }
    }

    void set_world_floor(int enabled, int floor_vz) {
        const bool en = (enabled != 0);
        if (has_world_floor != en || world_floor_vz != floor_vz) {
            has_world_floor = en;
            world_floor_vz = floor_vz;
            last_world_floor_enabled = -1;
            tiles_need_full_scan = true;
        }
    }

    // Domain-less dynamic world-space resize & re-origin preserving all voxel fields & particles.
    // Convention: new_origin = old_origin + (shift_x, shift_y, shift_z);
    // dst(x, y, z) copies from src(x + shift_x, y + shift_y, z + shift_z).
    void reframe(int in_nx, int in_ny, int in_nz, int shift_x, int shift_y, int shift_z) {
        const int new_nx = snap8(in_nx);
        const int new_ny = snap8(in_ny);
        const int new_nz = snap8(in_nz);
        if (new_nx == nx && new_ny == ny && new_nz == nz) {
            if (shift_x != 0 || shift_y != 0 || shift_z != 0) {
                shift_voxels(shift_x, shift_y, shift_z);
            }
            return;
        }

        const int old_nx = nx, old_ny = ny, old_nz = nz;
        const size_t old_n = n;
        const size_t new_n = static_cast<size_t>(new_nx) * static_cast<size_t>(new_ny) * static_cast<size_t>(new_nz);
        const size_t old_sx = static_cast<size_t>(old_ny) * static_cast<size_t>(old_nz);
        const size_t old_sy = static_cast<size_t>(old_nz);
        const size_t new_sx = static_cast<size_t>(new_ny) * static_cast<size_t>(new_nz);
        const size_t new_sy = static_cast<size_t>(new_nz);

        const int dx0 = std::max(0, -shift_x);
        const int dx1 = std::min(new_nx, old_nx - shift_x);
        const int dy0 = std::max(0, -shift_y);
        const int dy1 = std::min(new_ny, old_ny - shift_y);
        const int dz0 = std::max(0, -shift_z);
        const int dz1 = std::min(new_nz, old_nz - shift_z);
        const bool has_overlap = (dx0 < dx1 && dy0 < dy1 && dz0 < dz1);
        const size_t copy_z = has_overlap ? static_cast<size_t>(dz1 - dz0) : 0ULL;

        auto remap_buffer = [&](AlignedFloatBuffer& buf, float fill_val) {
            AlignedFloatBuffer next;
            next.resize(new_n, fill_val);
            if (has_overlap && buf.count == old_n) {
                const float* __restrict src = buf.ptr;
                float* __restrict dst = next.ptr;
#if defined(_OPENMP)
                #pragma omp parallel for collapse(2) schedule(static) if ((dx1 - dx0) * (dy1 - dy0) > 128)
#endif
                for (int x = dx0; x < dx1; ++x) {
                    for (int y = dy0; y < dy1; ++y) {
                        const size_t d_off = static_cast<size_t>(x) * new_sx + static_cast<size_t>(y) * new_sy +
                                             static_cast<size_t>(dz0);
                        const size_t s_off = static_cast<size_t>(x + shift_x) * old_sx +
                                             static_cast<size_t>(y + shift_y) * old_sy +
                                             static_cast<size_t>(dz0 + shift_z);
                        std::memcpy(dst + d_off, src + s_off, copy_z * sizeof(float));
                    }
                }
            }
            buf = std::move(next);
        };

        remap_buffer(density, 0.0f);
        remap_buffer(fuel, 0.0f);
        remap_buffer(temp, kAmbientTemp);
        remap_buffer(flame, 0.0f);
        remap_buffer(u, 0.0f);
        remap_buffer(v, 0.0f);
        remap_buffer(w, 0.0f);

        if (surface_fuel.count == old_n && surface_fuel0.count == old_n) {
            remap_buffer(surface_fuel, 0.0f);
            remap_buffer(surface_fuel0, 0.0f);
        }

        const bool had_rest = (rest_initialized && rest_x.count == old_n);
        if (had_rest) {
            AlignedFloatBuffer nrx, nry, nrz;
            nrx.resize(new_n, 0.0f);
            nry.resize(new_n, 0.0f);
            nrz.resize(new_n, 0.0f);
            const float inv_nx = 1.0f / static_cast<float>(new_nx);
            const float inv_ny = 1.0f / static_cast<float>(new_ny);
            const float inv_nz = 1.0f / static_cast<float>(new_nz);
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int x = 0; x < new_nx; ++x) {
                for (int y = 0; y < new_ny; ++y) {
                    const float rx_def = (static_cast<float>(x) + 0.5f) * inv_nx;
                    const float ry_def = (static_cast<float>(y) + 0.5f) * inv_ny;
                    const size_t row = static_cast<size_t>(x) * new_sx + static_cast<size_t>(y) * new_sy;
                    for (int z = 0; z < new_nz; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        nrx.ptr[i] = rx_def;
                        nry.ptr[i] = ry_def;
                        nrz.ptr[i] = (static_cast<float>(z) + 0.5f) * inv_nz;
                    }
                }
            }
            if (has_overlap) {
#if defined(_OPENMP)
                #pragma omp parallel for collapse(2) schedule(static) if ((dx1 - dx0) * (dy1 - dy0) > 128)
#endif
                for (int x = dx0; x < dx1; ++x) {
                    for (int y = dy0; y < dy1; ++y) {
                        const size_t d_off = static_cast<size_t>(x) * new_sx + static_cast<size_t>(y) * new_sy +
                                             static_cast<size_t>(dz0);
                        const size_t s_off = static_cast<size_t>(x + shift_x) * old_sx +
                                             static_cast<size_t>(y + shift_y) * old_sy +
                                             static_cast<size_t>(dz0 + shift_z);
                        std::memcpy(nrx.ptr + d_off, rest_x.ptr + s_off, copy_z * sizeof(float));
                        std::memcpy(nry.ptr + d_off, rest_y.ptr + s_off, copy_z * sizeof(float));
                        std::memcpy(nrz.ptr + d_off, rest_z.ptr + s_off, copy_z * sizeof(float));
                    }
                }
            }
            rest_x = std::move(nrx);
            rest_y = std::move(nry);
            rest_z = std::move(nrz);
            rest_x0.resize(new_n, 0.0f);
            rest_y0.resize(new_n, 0.0f);
            rest_z0.resize(new_n, 0.0f);
            packed_rest.resize(new_n * 3, 0.0f);
            const ptrdiff_t new_n_s = static_cast<ptrdiff_t>(new_n);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (new_n > 16384)
#endif
            for (ptrdiff_t i = 0; i < new_n_s; ++i) {
                const size_t p3 = static_cast<size_t>(i) * 3;
                packed_rest.ptr[p3 + 0] = rest_x.ptr[i];
                packed_rest.ptr[p3 + 1] = rest_y.ptr[i];
                packed_rest.ptr[p3 + 2] = rest_z.ptr[i];
            }
        } else {
            rest_initialized = false;
        }

        nx = new_nx;
        ny = new_ny;
        nz = new_nz;
        tx = nx >> 3;
        ty = ny >> 3;
        tz = nz >> 3;
        ntiles = tx * ty * tz;
        n = new_n;
        origin_x = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_x) + shift_x, -1000000000, 1000000000));
        origin_y = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_y) + shift_y, -1000000000, 1000000000));
        origin_z = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(origin_z) + shift_z, -1000000000, 1000000000));

        u0.resize(n, 0.0f);
        v0.resize(n, 0.0f);
        w0.resize(n, 0.0f);
        density0.resize(n, 0.0f);
        fuel0.resize(n, 0.0f);
        temp0.resize(n, kAmbientTemp);
        curl_x.resize(n, 0.0f);
        curl_y.resize(n, 0.0f);
        curl_z.resize(n, 0.0f);
        curl_mag.resize(n, 0.0f);
        expansion.resize(n, 0.0f);
        packed_dft.resize(n * 3, 0.0f);

        tile_active.assign(ntiles, 0);
        tile_dilated.assign(ntiles, 0);
        tile_prev.assign(ntiles, 1);
        tile_has_solid.assign(ntiles, 1);
        active_tile_list.clear();
        active_tile_list.reserve(ntiles);

        mg[0].init(nx, ny, nz);
        mg[1].init(nx / 2, ny / 2, nz / 2);
        mg[2].init(nx / 4, ny / 4, nz / 4);
        mg_coarse_solid_dirty = true;
        last_has_collider = -1;
        last_col_shape = -1;
        last_col_moving = 0;
        custom_solid.assign(n, 0);
        emitter_mask.assign(n, 0);
        if (solid_vx.count > 0) {
            solid_vx.resize(n, 0.0f);
            solid_vy.resize(n, 0.0f);
            solid_vz.resize(n, 0.0f);
        }
        if (curve_w.count > 0) {
            curve_tx.free_mem();
            curve_ty.free_mem();
            curve_tz.free_mem();
            curve_nx.free_mem();
            curve_ny.free_mem();
            curve_nz.free_mem();
            curve_s.free_mem();
            curve_w.free_mem();
            for (int k = 0; k < 6; ++k) curve_bbox[k] = 0;
        }

        const float old_nx_f = static_cast<float>(old_nx);
        const float old_ny_f = static_cast<float>(old_ny);
        const float old_nz_f = static_cast<float>(old_nz);
        const float inv_new_nx = 1.0f / static_cast<float>(new_nx);
        const float inv_new_ny = 1.0f / static_cast<float>(new_ny);
        const float inv_new_nz = 1.0f / static_cast<float>(new_nz);
        int out_n = 0;
        for (int k = 0; k < kMaxParticles; ++k) {
            auto& pt = particles[k];
            if (pt.age >= pt.max_age || pt.max_age <= 0.0f) continue;
            pt.x = (pt.x * old_nx_f - static_cast<float>(shift_x)) * inv_new_nx;
            pt.y = (pt.y * old_ny_f - static_cast<float>(shift_y)) * inv_new_ny;
            pt.z = (pt.z * old_nz_f - static_cast<float>(shift_z)) * inv_new_nz;
            if (pt.x < 0.005f || pt.x > 0.995f || pt.y < 0.005f || pt.y > 0.995f || pt.z < 0.005f || pt.z > 0.995f) {
                pt.age = pt.max_age;
                continue;
            }
            const size_t p3 = static_cast<size_t>(out_n) * 3;
            packed_particles.ptr[p3 + 0] = pt.x;
            packed_particles.ptr[p3 + 1] = pt.y;
            packed_particles.ptr[p3 + 2] = pt.z;
            packed_particle_vel.ptr[p3 + 0] = pt.vx;
            packed_particle_vel.ptr[p3 + 1] = pt.vy;
            packed_particle_vel.ptr[p3 + 2] = pt.vz;
            packed_particle_temp.ptr[out_n] = std::clamp((pt.temp_k - 360.0f) * (1.0f / 2600.0f), 0.0f, 1.0f);
            ++out_n;
        }
        active_particle_count = out_n;
        flame_light_info[0] = std::clamp((flame_light_info[0] * old_nx_f - static_cast<float>(shift_x)) * inv_new_nx, 0.0f, 1.0f);
        flame_light_info[1] = std::clamp((flame_light_info[1] * old_ny_f - static_cast<float>(shift_y)) * inv_new_ny, 0.0f, 1.0f);
        flame_light_info[2] = std::clamp((flame_light_info[2] * old_nz_f - static_cast<float>(shift_z)) * inv_new_nz, 0.0f, 1.0f);

        last_has_collider = -1;
        last_col_shape = -1;
        last_close_floor = -1;
        last_boundary_flags = -1;
        last_world_floor_enabled = -1;
        tiles_need_full_scan = true;
        mg_has_any_solid = true;
    }

    void reset() {
        u.fill(0.0f);
        v.fill(0.0f);
        w.fill(0.0f);
        u0.fill(0.0f);
        v0.fill(0.0f);
        w0.fill(0.0f);
        density.fill(0.0f);
        fuel.fill(0.0f);
        temp.fill(kAmbientTemp);
        flame.fill(0.0f);
        density0.fill(0.0f);
        fuel0.fill(0.0f);
        temp0.fill(kAmbientTemp);
        curl_x.fill(0.0f);
        curl_y.fill(0.0f);
        curl_z.fill(0.0f);
        curl_mag.fill(0.0f);
        expansion.fill(0.0f);
        packed_dft.fill(0.0f);
        rest_initialized = false;
        if (packed_rest.count == n * 3) packed_rest.fill(0.0f);
        std::fill(tile_active.begin(), tile_active.end(), 0);
        std::fill(tile_dilated.begin(), tile_dilated.end(), 0);
        std::fill(tile_prev.begin(), tile_prev.end(), 0);
        active_tile_list.clear();
        if (surface_fuel.count == n && surface_fuel0.count == n) {
            std::memcpy(surface_fuel.ptr, surface_fuel0.ptr, n * sizeof(float));
        }
        for (auto& pt : particles) pt = FlameParticle{};
        packed_particles.fill(0.0f);
        packed_particle_vel.fill(0.0f);
        packed_particle_temp.fill(0.0f);
        active_particle_count = 0;
        flame_light_info[0] = 0.5f;
        flame_light_info[1] = 0.5f;
        flame_light_info[2] = 0.25f;
        flame_light_info[3] = 0.0f;
        last_has_collider = -1;
        last_col_shape = -1;
        last_col_moving = 0;
        last_close_floor = -1;
        last_boundary_flags = -1;
        last_world_floor_enabled = -1;
        tiles_need_full_scan = true;
        mg_has_any_solid = true;
        mg_coarse_solid_dirty = true;
        for (auto& lvl : mg) {
            lvl.p.fill(0.0f);
            lvl.rhs.fill(0.0f);
            lvl.res.fill(0.0f);
            std::fill(lvl.solid.begin(), lvl.solid.end(), 0);
        }
    }

    inline int effective_boundary_flags(const SolverParams& p) const noexcept {
        return p.boundary_flags | (p.close_floor ? 16 : 0);
    }

    void apply_domain_boundaries(const SolverParams& p) {
        const int bf = effective_boundary_flags(p);
        const bool wf_active = has_world_floor && (p.close_floor != 0 || (p.boundary_flags & 16) != 0);
        if (bf == 0 && !wf_active) return;
        uint8_t* __restrict s0 = mg[0].solid.data();
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        auto clear_cell = [&](size_t i) {
            s0[i] = 1;
            u.ptr[i] = v.ptr[i] = w.ptr[i] = 0.0f;
            density.ptr[i] = fuel.ptr[i] = flame.ptr[i] = expansion.ptr[i] = 0.0f;
            temp.ptr[i] = kAmbientTemp;
        };
        if (bf & 1) {
            for (int y = 0; y < ny; ++y)
                for (int z = 0; z < nz; ++z) clear_cell(static_cast<size_t>(y) * sy + static_cast<size_t>(z));
        }
        if (bf & 2) {
            const size_t xbase = static_cast<size_t>(nx - 1) * sx;
            for (int y = 0; y < ny; ++y)
                for (int z = 0; z < nz; ++z) clear_cell(xbase + static_cast<size_t>(y) * sy + static_cast<size_t>(z));
        }
        if (bf & 4) {
            for (int x = 0; x < nx; ++x)
                for (int z = 0; z < nz; ++z) clear_cell(static_cast<size_t>(x) * sx + static_cast<size_t>(z));
        }
        if (bf & 8) {
            const size_t yoff = static_cast<size_t>(ny - 1) * sy;
            for (int x = 0; x < nx; ++x)
                for (int z = 0; z < nz; ++z) clear_cell(static_cast<size_t>(x) * sx + yoff + static_cast<size_t>(z));
        }
        if (wf_active) {
            const int local_fz = world_floor_vz - origin_z;
            if (local_fz >= 0) {
                const int zmax = std::min(nz - 1, local_fz);
                for (int x = 0; x < nx; ++x)
                    for (int y = 0; y < ny; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = 0; z <= zmax; ++z) clear_cell(row + static_cast<size_t>(z));
                    }
            }
        } else if (bf & 16) {
            for (int x = 0; x < nx; ++x)
                for (int y = 0; y < ny; ++y) clear_cell(static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy);
        }
        if (bf & 32) {
            const size_t zoff = static_cast<size_t>(nz - 1);
            for (int x = 0; x < nx; ++x)
                for (int y = 0; y < ny; ++y) clear_cell(static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + zoff);
        }
    }

    void update_solid_mask(const SolverParams& p) {
        const int eff_bf = effective_boundary_flags(p);
        const int wf_en = (has_world_floor && (p.close_floor != 0 || (p.boundary_flags & 16) != 0)) ? 1 : 0;
        const int wf_local_z = world_floor_vz - origin_z;
        if (!p.has_collider && eff_bf == 0 && wf_en == 0 && last_has_collider == 0 && last_boundary_flags == 0 &&
            last_world_floor_enabled == 0) {
            mg_has_any_solid = false;
            return;
        }
        const bool had_any_solid = mg_has_any_solid;
        mg_has_any_solid = (p.has_collider != 0 || eff_bf != 0 || (wf_en != 0 && wf_local_z >= 0));
        if (had_any_solid != mg_has_any_solid) {
            mg_coarse_solid_dirty = true;
            tiles_need_full_scan = true;
        }
        if (p.has_collider == 2) {
            uint8_t* __restrict s0 = mg[0].solid.data();
            const uint8_t* __restrict cs = custom_solid.data();
            const bool use_sv = (p.has_solid_velocity != 0 && solid_vx.count == n);
            const float mv = std::clamp(p.mesh_vel_mult, 0.0f, 3.0f);
            const float* __restrict svx = use_sv ? solid_vx.ptr : nullptr;
            const float* __restrict svy = use_sv ? solid_vy.ptr : nullptr;
            const float* __restrict svz = use_sv ? solid_vz.ptr : nullptr;
            const float col_speed = std::fabs(p.col_vx) + std::fabs(p.col_vy) + std::fabs(p.col_vz);
            const ptrdiff_t n_s = static_cast<ptrdiff_t>(n);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (n > 16384)
#endif
            for (ptrdiff_t i = 0; i < n_s; ++i) {
                const uint8_t is_sol = cs[i] ? 1 : 0;
                s0[i] = is_sol;
                if (is_sol) {
                    u.ptr[i] = use_sv ? std::clamp(svx[i] * mv, -20.0f, 20.0f) : p.col_vx;
                    v.ptr[i] = use_sv ? std::clamp(svy[i] * mv, -20.0f, 20.0f) : p.col_vy;
                    w.ptr[i] = use_sv ? std::clamp(svz[i] * mv, -20.0f, 20.0f) : p.col_vz;
                    density.ptr[i] = 0.0f;
                    fuel.ptr[i] = 0.0f;
                    flame.ptr[i] = 0.0f;
                    expansion.ptr[i] = 0.0f;
                    temp.ptr[i] = kAmbientTemp;
                }
            }
            if (col_speed > 0.05f || use_sv) {
                const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
                const size_t sy = static_cast<size_t>(nz);
#if defined(_OPENMP)
                #pragma omp parallel for collapse(2) schedule(static)
#endif
                for (int x = 1; x < nx - 1; ++x) {
                    for (int y = 1; y < ny - 1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = 1; z < nz - 1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (s0[i]) continue;
                            bool found_adj = true;
                            size_t adj_s = 0;
                            if (s0[i - sx]) adj_s = i - sx;
                            else if (s0[i + sx]) adj_s = i + sx;
                            else if (s0[i - sy]) adj_s = i - sy;
                            else if (s0[i + sy]) adj_s = i + sy;
                            else if (s0[i - 1]) adj_s = i - 1;
                            else if (s0[i + 1]) adj_s = i + 1;
                            else found_adj = false;
                            if (found_adj) {
                                const float cvx = use_sv ? std::clamp(svx[adj_s] * mv, -20.0f, 20.0f) : p.col_vx;
                                const float cvy = use_sv ? std::clamp(svy[adj_s] * mv, -20.0f, 20.0f) : p.col_vy;
                                const float cvz = use_sv ? std::clamp(svz[adj_s] * mv, -20.0f, 20.0f) : p.col_vz;
                                u.ptr[i] += 0.45f * (cvx - u.ptr[i]);
                                v.ptr[i] += 0.45f * (cvy - v.ptr[i]);
                                w.ptr[i] += 0.45f * (cvz - w.ptr[i]);
                            }
                        }
                    }
                }
            }
            apply_domain_boundaries(p);
            if (last_close_floor != p.close_floor || last_boundary_flags != eff_bf ||
                last_world_floor_enabled != wf_en || last_world_floor_vz != wf_local_z ||
                last_has_collider != 2) {
                tiles_need_full_scan = true;
                mg_coarse_solid_dirty = true;
            }
            last_has_collider = 2;
            last_col_shape = -1;
            last_col_moving = (col_speed > 0.05f || use_sv) ? 1 : 0;
            last_close_floor = p.close_floor;
            last_boundary_flags = eff_bf;
            last_world_floor_enabled = wf_en;
            last_world_floor_vz = wf_local_z;
            return;
        }

        const float col_speed = std::fabs(p.col_vx) + std::fabs(p.col_vy) + std::fabs(p.col_vz);
        const int col_moving = (col_speed > 0.05f) ? 1 : 0;
        if (last_has_collider == p.has_collider && last_col_shape == p.col_shape &&
            last_col_moving == col_moving &&
            last_close_floor == p.close_floor && last_boundary_flags == eff_bf &&
            last_world_floor_enabled == wf_en && last_world_floor_vz == wf_local_z &&
            std::fabs(last_col_min[0] - p.col_min[0]) < 1e-4f &&
            std::fabs(last_col_min[1] - p.col_min[1]) < 1e-4f &&
            std::fabs(last_col_min[2] - p.col_min[2]) < 1e-4f &&
            std::fabs(last_col_max[0] - p.col_max[0]) < 1e-4f &&
            std::fabs(last_col_max[1] - p.col_max[1]) < 1e-4f &&
            std::fabs(last_col_max[2] - p.col_max[2]) < 1e-4f && !col_moving) {
            return;
        }

        const bool geom_changed = (last_has_collider != p.has_collider || last_col_shape != p.col_shape ||
                                   last_close_floor != p.close_floor || last_boundary_flags != eff_bf ||
                                   last_world_floor_enabled != wf_en || last_world_floor_vz != wf_local_z ||
                                   std::fabs(last_col_min[0] - p.col_min[0]) >= 1e-4f ||
                                   std::fabs(last_col_min[1] - p.col_min[1]) >= 1e-4f ||
                                   std::fabs(last_col_min[2] - p.col_min[2]) >= 1e-4f ||
                                   std::fabs(last_col_max[0] - p.col_max[0]) >= 1e-4f ||
                                   std::fabs(last_col_max[1] - p.col_max[1]) >= 1e-4f ||
                                   std::fabs(last_col_max[2] - p.col_max[2]) >= 1e-4f);
        if (geom_changed) {
            tiles_need_full_scan = true;
            mg_coarse_solid_dirty = true;
        }
        last_has_collider = p.has_collider;
        last_col_shape = p.col_shape;
        last_col_moving = col_moving;
        last_close_floor = p.close_floor;
        last_boundary_flags = eff_bf;
        last_world_floor_enabled = wf_en;
        last_world_floor_vz = wf_local_z;
        for (int k = 0; k < 3; ++k) {
            last_col_min[k] = p.col_min[k];
            last_col_max[k] = p.col_max[k];
        }

        uint8_t* __restrict s0 = mg[0].solid.data();
        std::fill(mg[0].solid.begin(), mg[0].solid.end(), 0);
        if (!p.has_collider) {
            apply_domain_boundaries(p);
            return;
        }

        const float cx = 0.5f * (p.col_min[0] + p.col_max[0]);
        const float cy = 0.5f * (p.col_min[1] + p.col_max[1]);
        const float cz = 0.5f * (p.col_min[2] + p.col_max[2]);
        const float inv_rx = 1.0f / std::max(1e-4f, 0.5f * (p.col_max[0] - p.col_min[0]));
        const float inv_ry = 1.0f / std::max(1e-4f, 0.5f * (p.col_max[1] - p.col_min[1]));
        const float inv_rz = 1.0f / std::max(1e-4f, 0.5f * (p.col_max[2] - p.col_min[2]));
        const float inv_nx = 1.0f / static_cast<float>(nx);
        const float inv_ny = 1.0f / static_cast<float>(ny);
        const float inv_nz = 1.0f / static_cast<float>(nz);

#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int x = 0; x < nx; ++x) {
            for (int y = 0; y < ny; ++y) {
                const float fx = (static_cast<float>(x) + 0.5f) * inv_nx;
                const float fy = (static_cast<float>(y) + 0.5f) * inv_ny;
                const float dxn = (fx - cx) * inv_rx;
                const float dyn = (fy - cy) * inv_ry;
                const float r2_xy = dxn * dxn + dyn * dyn;
                const bool by_in = (fx >= p.col_min[0] && fx <= p.col_max[0] && fy >= p.col_min[1] && fy <= p.col_max[1]);
                const size_t row = (static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
                                   static_cast<size_t>(nz);
                for (int z = 0; z < nz; ++z) {
                    const float fz = (static_cast<float>(z) + 0.5f) * inv_nz;
                    bool inside = false;
                    if (p.col_shape == 0) {
                        const float dzn = (fz - cz) * inv_rz;
                        inside = (r2_xy + dzn * dzn) <= 1.0f;
                    } else {
                        inside = by_in && (fz >= p.col_min[2] && fz <= p.col_max[2]);
                    }
                    const size_t i = row + static_cast<size_t>(z);
                    s0[i] = inside ? 1 : 0;
                    if (inside) {
                        u.ptr[i] = p.col_vx;
                        v.ptr[i] = p.col_vy;
                        w.ptr[i] = p.col_vz;
                        density.ptr[i] = 0.0f;
                        fuel.ptr[i] = 0.0f;
                        flame.ptr[i] = 0.0f;
                        expansion.ptr[i] = 0.0f;
                        temp.ptr[i] = kAmbientTemp;
                    }
                }
            }
        }

        if (col_speed > 0.05f) {
            const int bx0 = std::max(1, safe_float_to_int(std::floor(p.col_min[0] * nx)) - 2);
            const int by0 = std::max(1, safe_float_to_int(std::floor(p.col_min[1] * ny)) - 2);
            const int bz0 = std::max(1, safe_float_to_int(std::floor(p.col_min[2] * nz)) - 2);
            const int bx1 = std::min(nx - 1, safe_float_to_int(std::ceil(p.col_max[0] * nx)) + 2);
            const int by1 = std::min(ny - 1, safe_float_to_int(std::ceil(p.col_max[1] * ny)) + 2);
            const int bz1 = std::min(nz - 1, safe_float_to_int(std::ceil(p.col_max[2] * nz)) + 2);
            const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
            const size_t sy = static_cast<size_t>(nz);
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int x = bx0; x < bx1; ++x) {
                for (int y = by0; y < by1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = bz0; z < bz1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (s0[i]) continue;
                        if (s0[i - sx] || s0[i + sx] || s0[i - sy] || s0[i + sy] || s0[i - 1] || s0[i + 1]) {
                            u.ptr[i] += 0.45f * (p.col_vx - u.ptr[i]);
                            v.ptr[i] += 0.45f * (p.col_vy - v.ptr[i]);
                            w.ptr[i] += 0.45f * (p.col_vz - w.ptr[i]);
                        }
                    }
                }
            }
        }
        apply_domain_boundaries(p);
    }

    void rebuild_active_tiles(const SolverParams& p) {
        if (p.sparse_tiles == 0) {
            tiles_need_full_scan = true;
            std::fill(tile_active.begin(), tile_active.end(), 1);
            std::fill(tile_dilated.begin(), tile_dilated.end(), 1);
            std::fill(tile_prev.begin(), tile_prev.end(), 1);
            active_tile_list.resize(ntiles);
            for (int t = 0; t < ntiles; ++t) active_tile_list[t] = t;
            return;
        }

        const float* __restrict pd = density.ptr;
        const float* __restrict pf = fuel.ptr;
        const float* __restrict pt = temp.ptr;
        const float* __restrict pfl = flame.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const bool has_srf = (surface_fuel.count == n);
        const float* __restrict psrf = has_srf ? surface_fuel.ptr : nullptr;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const bool full_scan = tiles_need_full_scan || p.frame_index <= 2 || p.has_solid_velocity != 0;

        const SimdTier simd_tier = active_simd_tier();
        // Frontier active-tile scan skips ~84% of empty space on high-res domains while 26-connected
        // 1-tile dilation preserves exact CFL expansion headroom.
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 8)
#endif
        for (int t = 0; t < ntiles; ++t) {
            if (!full_scan && !tile_prev[t]) {
                tile_active[t] = 0;
                continue;
            }
            int bx, by, bz;
            tile_coords(t, bx, by, bz);
            const int x0 = bx * 8, y0 = by * 8, z0 = bz * 8;
            bool act = false;
            (void)ps;
#if PG_HAS_AVX512_DISPATCH
            if (simd_tier == SimdTier::AVX512_FMA) {
                act = scan_tile_active_avx512(x0, y0, z0, sx, sy, pd, pf, pfl, pt, psrf, kAmbientTemp + 1.2f);
                tile_active[t] = act ? 1 : 0;
                continue;
            }
#else
            (void)simd_tier;
#endif
#if defined(__AVX2__)
            const __m256 v_eps = _mm256_set1_ps(1e-4f);
            const __m256 v_teps = _mm256_set1_ps(kAmbientTemp + 1.2f);
            for (int x = x0; x < x0 + 8 && !act; ++x) {
                for (int y = y0; y < y0 + 8; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                    const __m256 md = _mm256_cmp_ps(_mm256_loadu_ps(pd + off), v_eps, _CMP_GT_OQ);
                    const __m256 mf = _mm256_cmp_ps(_mm256_loadu_ps(pf + off), v_eps, _CMP_GT_OQ);
                    const __m256 mfl = _mm256_cmp_ps(_mm256_loadu_ps(pfl + off), v_eps, _CMP_GT_OQ);
                    const __m256 mt = _mm256_cmp_ps(_mm256_loadu_ps(pt + off), v_teps, _CMP_GT_OQ);
                    __m256 m_any = _mm256_or_ps(_mm256_or_ps(md, mf), _mm256_or_ps(mfl, mt));
                    if (has_srf) {
                        m_any = _mm256_or_ps(m_any, _mm256_cmp_ps(_mm256_loadu_ps(psrf + off), v_eps, _CMP_GT_OQ));
                    }
                    if (_mm256_movemask_ps(m_any) != 0) {
                        act = true;
                        break;
                    }
                }
            }
#else
            for (int x = x0; x < x0 + 8 && !act; ++x) {
                for (int y = y0; y < y0 + 8 && !act; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                    for (int z = 0; z < 8; ++z) {
                        const size_t i = off + static_cast<size_t>(z);
                        if (pd[i] > 1e-4f || pf[i] > 1e-4f || pfl[i] > 1e-4f ||
                            pt[i] > kAmbientTemp + 1.2f ||
                            (has_srf && psrf[i] > 1e-4f)) {
                            act = true;
                            break;
                        }
                    }
                }
            }
#endif
            tile_active[t] = act ? 1 : 0;
        }

        auto mark_vox_box = [&](int vx0, int vy0, int vz0, int vx1, int vy1, int vz1) {
            const int bx0 = std::max(0, vx0 >> 3);
            const int by0 = std::max(0, vy0 >> 3);
            const int bz0 = std::max(0, vz0 >> 3);
            const int bx1 = std::min(tx - 1, std::max(0, vx1) >> 3);
            const int by1 = std::min(ty - 1, std::max(0, vy1) >> 3);
            const int bz1 = std::min(tz - 1, std::max(0, vz1) >> 3);
            for (int bx = bx0; bx <= bx1; ++bx) {
                for (int by = by0; by <= by1; ++by) {
                    for (int bz = bz0; bz <= bz1; ++bz) {
                        tile_active[(bx * ty + by) * tz + bz] = 1;
                    }
                }
            }
        };

        // Mark emitter overlap tiles (including extended ground surge for nuclear mode)
        if (p.emit_shape == 2) {
            const float cx = 0.5f * (p.emit_min[0] + p.emit_max[0]);
            const float cy = 0.5f * (p.emit_min[1] + p.emit_max[1]);
            const float rx = std::max(1e-4f, 0.5f * (p.emit_max[0] - p.emit_min[0])) * 2.4f;
            const float ry = std::max(1e-4f, 0.5f * (p.emit_max[1] - p.emit_min[1])) * 2.4f;
            const float rz = std::max(1e-4f, 0.5f * (p.emit_max[2] - p.emit_min[2])) * 2.2f;
            mark_vox_box(safe_float_to_int((cx - rx) * nx) - 1, safe_float_to_int((cy - ry) * ny) - 1,
                         safe_float_to_int((0.5f * (p.emit_min[2] + p.emit_max[2]) - rz) * nz) - 1,
                         safe_float_to_int((cx + rx) * nx) + 1, safe_float_to_int((cy + ry) * ny) + 1,
                         safe_float_to_int((0.5f * (p.emit_min[2] + p.emit_max[2]) + rz) * nz) + 1);
        } else {
            mark_vox_box(safe_float_to_int(p.emit_min[0] * nx) - 1, safe_float_to_int(p.emit_min[1] * ny) - 1,
                         safe_float_to_int(p.emit_min[2] * nz) - 1, safe_float_to_int(p.emit_max[0] * nx) + 1,
                         safe_float_to_int(p.emit_max[1] * ny) + 1, safe_float_to_int(p.emit_max[2] * nz) + 1);
        }
        if (p.has_collider) {
            mark_vox_box(safe_float_to_int(p.col_min[0] * nx) - 2, safe_float_to_int(p.col_min[1] * ny) - 2,
                         safe_float_to_int(p.col_min[2] * nz) - 2, safe_float_to_int(p.col_max[0] * nx) + 2,
                         safe_float_to_int(p.col_max[1] * ny) + 2, safe_float_to_int(p.col_max[2] * nz) + 2);
        }
        if (p.has_curve_guide && curve_bbox[3] > curve_bbox[0] &&
            curve_bbox[4] > curve_bbox[1] && curve_bbox[5] > curve_bbox[2]) {
            mark_vox_box(curve_bbox[0], curve_bbox[1], curve_bbox[2], curve_bbox[3], curve_bbox[4], curve_bbox[5]);
        }

        // 1-tile 26-connected dilation ensures CFL advection and central stencils stay exact
        std::fill(tile_dilated.begin(), tile_dilated.end(), 0);
        const int yz_str = ty * tz;
        for (int bx = 0; bx < tx; ++bx) {
            for (int by = 0; by < ty; ++by) {
                for (int bz = 0; bz < tz; ++bz) {
                    const int t = (bx * ty + by) * tz + bz;
                    if (!tile_active[t]) continue;
                    const int dx0 = std::max(0, bx - 1), dx1 = std::min(tx - 1, bx + 1);
                    const int dy0 = std::max(0, by - 1), dy1 = std::min(ty - 1, by + 1);
                    const int dz0 = std::max(0, bz - 1), dz1 = std::min(tz - 1, bz + 1);
                    for (int ax = dx0; ax <= dx1; ++ax) {
                        for (int ay = dy0; ay <= dy1; ++ay) {
                            const int arow = ax * yz_str + ay * tz;
                            for (int az = dz0; az <= dz1; ++az) {
                                tile_dilated[arow + az] = 1;
                            }
                        }
                    }
                }
            }
        }

        // Clean any tile transitioning from active -> inactive back to zero/ambient once
        active_tile_list.clear();
        for (int t = 0; t < ntiles; ++t) {
            if (tile_dilated[t]) {
                active_tile_list.push_back(t);
            } else if (tile_prev[t]) {
                int bx, by, bz;
                tile_coords(t, bx, by, bz);
                const int x0 = bx * 8, y0 = by * 8, z0 = bz * 8;
                for (int x = x0; x < x0 + 8; ++x) {
                    for (int y = y0; y < y0 + 8; ++y) {
                        const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                        for (int k = 0; k < 8; ++k) {
                            const size_t i = off + static_cast<size_t>(k);
                            density.ptr[i] = fuel.ptr[i] = flame.ptr[i] = 0.0f;
                            u.ptr[i] = v.ptr[i] = w.ptr[i] = expansion.ptr[i] = 0.0f;
                            curl_x.ptr[i] = curl_y.ptr[i] = curl_z.ptr[i] = curl_mag.ptr[i] = 0.0f;
                            temp.ptr[i] = kAmbientTemp;
                            mg[0].p.ptr[i] = mg[0].rhs.ptr[i] = 0.0f;
                            packed_dft.ptr[i * 3 + 0] = packed_dft.ptr[i * 3 + 1] = packed_dft.ptr[i * 3 + 2] = 0.0f;
                        }
                    }
                }
            }
            tile_prev[t] = tile_dilated[t];
        }
        tiles_need_full_scan = false;
    }

    void inject_emitter(const SolverParams& p, float dt) {
        const int eff_frame =
            (p.pulse_interval > 0) ? (((std::max(1, p.frame_index) - 1) % p.pulse_interval) + 1) : p.frame_index;
        if (p.source_frames > 0 && eff_frame > p.source_frames) {
            return;
        }
        const float burst_fade = (p.source_frames > 0 && eff_frame == p.source_frames) ? 0.60f : 1.0f;
        const int ix0 = std::max(1, static_cast<int>(std::floor(p.emit_min[0] * nx)));
        const int iy0 = std::max(1, static_cast<int>(std::floor(p.emit_min[1] * ny)));
        const int iz0 = std::max(1, static_cast<int>(std::floor(p.emit_min[2] * nz)));
        const int ix1 = std::min(nx - 1, static_cast<int>(std::ceil(p.emit_max[0] * nx)));
        const int iy1 = std::min(ny - 1, static_cast<int>(std::ceil(p.emit_max[1] * ny)));
        const int iz1 = std::min(nz - 1, static_cast<int>(std::ceil(p.emit_max[2] * nz)));
        if (ix0 >= ix1 || iy0 >= iy1 || iz0 >= iz1) return;

        const float cx = 0.5f * (p.emit_min[0] + p.emit_max[0]);
        const float cy = 0.5f * (p.emit_min[1] + p.emit_max[1]);
        const float cz = 0.5f * (p.emit_min[2] + p.emit_max[2]);
        const float rx = std::max(1e-4f, 0.5f * (p.emit_max[0] - p.emit_min[0]));
        const float ry = std::max(1e-4f, 0.5f * (p.emit_max[1] - p.emit_min[1]));
        const float rz = std::max(1e-4f, 0.5f * (p.emit_max[2] - p.emit_min[2]));
        const float inv_rx = 1.0f / rx;
        const float inv_ry = 1.0f / ry;
        const float inv_rz = 1.0f / rz;
        const uint8_t* __restrict s0 = mg[0].solid.data();
        const uint8_t* __restrict em = emitter_mask.data();

        if (p.has_custom_emitter != 0) {
            const bool use_sv = (p.has_solid_velocity != 0 && solid_vx.count == n);
            const float mv = std::clamp(p.mesh_vel_mult, 0.0f, 3.0f);
            for (int x = ix0; x < ix1; ++x) {
                for (int y = iy0; y < iy1; ++y) {
                    for (int z = iz0; z < iz1; ++z) {
                        const size_t i = idx(x, y, z);
                        if (s0[i] || em[i] == 0) continue;
                        const float wgt = (static_cast<float>(em[i]) * (1.0f / 255.0f)) * burst_fade;
                        const float fx_w = static_cast<float>(origin_x + x) * 0.14f + static_cast<float>(p.frame_index) * 0.06f;
                        const float fy_w = static_cast<float>(origin_y + y) * 0.14f - static_cast<float>(p.frame_index) * 0.05f;
                        const float fz_w = static_cast<float>(origin_z + z) * 0.12f - static_cast<float>(p.frame_index) * 0.08f;
                        const float wave_f = 1.0f + 1.5f * fast_tri(fx_w + fy_w * 0.7f) + 1.2f * fast_tri(fz_w - fx_w * 0.5f);
                        const float flicker = std::clamp(0.76f + 0.24f * wave_f, 0.55f, 1.35f);
                        const float str = wgt * flicker;
                        fuel.ptr[i] = std::clamp(fuel.ptr[i] + str * p.fuel_rate * dt * 3.2f, 0.0f, 6.0f);
                        const float target_t =
                            kAmbientTemp + std::min(1.0f, wgt * 1.15f) * (p.flame_temp - kAmbientTemp) * (0.78f + 0.22f * flicker);
                        temp.ptr[i] = std::max(temp.ptr[i], target_t);
                        density.ptr[i] = std::clamp(density.ptr[i] + wgt * p.smoke_density * dt * 3.2f, 0.0f, 6.0f);
                        const float vel_blend = std::min(1.0f, wgt * 1.25f) * 0.88f;
                        const float sv_u = use_sv ? std::clamp(solid_vx.ptr[i] * mv, -20.0f, 20.0f) : 0.0f;
                        const float sv_v = use_sv ? std::clamp(solid_vy.ptr[i] * mv, -20.0f, 20.0f) : 0.0f;
                        const float sv_w = use_sv ? std::clamp(solid_vz.ptr[i] * mv, -20.0f, 20.0f) : 0.0f;
                        u.ptr[i] += vel_blend * (p.emit_vx + sv_u - u.ptr[i]);
                        v.ptr[i] += vel_blend * (p.emit_vy + sv_v - v.ptr[i]);
                        w.ptr[i] += vel_blend * (p.emit_vz + sv_w - w.ptr[i]);
                    }
                }
            }
        } else if (p.emit_shape == 2) {
            const float tf = static_cast<float>(std::max(0, eff_frame - 1));
            const float blast_decay = std::exp(-tf * 0.075f);
            const float stem_r_scale = 0.68f + 1.05f * std::exp(-tf * 0.11f);
            const float dust_rx = rx * 2.35f;
            const float dust_ry = ry * 2.35f;
            const float blast_rz = rz * 2.15f;

            const int nx0 = std::max(1, safe_float_to_int(std::floor((cx - dust_rx) * nx)));
            const int ny0 = std::max(1, safe_float_to_int(std::floor((cy - dust_ry) * ny)));
            const int nz0 = std::max(1, safe_float_to_int(std::floor((cz - rz) * nz)));
            const int nx1 = std::min(nx - 1, safe_float_to_int(std::ceil((cx + dust_rx) * nx)));
            const int ny1 = std::min(ny - 1, safe_float_to_int(std::ceil((cy + dust_ry) * ny)));
            const int nz1 = std::min(nz - 1, safe_float_to_int(std::ceil((cz + blast_rz) * nz)));

            const float core_inv_rx = 1.0f / std::max(1e-4f, rx * stem_r_scale);
            const float core_inv_ry = 1.0f / std::max(1e-4f, ry * stem_r_scale);
            const float core_inv_rz = 1.0f / std::max(1e-4f, rz * (0.95f + 0.90f * blast_decay));
            const float blast_kick = 6.2f * blast_decay;

            for (int x = nx0; x < nx1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(nx);
                const float dx_c = (fx - cx) * core_inv_rx;
                const float dx_d = (fx - cx) * inv_rx;
                for (int y = ny0; y < ny1; ++y) {
                    const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(ny);
                    const float dy_c = (fy - cy) * core_inv_ry;
                    const float dy_d = (fy - cy) * inv_ry;
                    const float r2_xy_c = dx_c * dx_c + dy_c * dy_c;
                    const float r2_xy_d = dx_d * dx_d + dy_d * dy_d;
                    const float r_xy_d = std::sqrt(r2_xy_d + 1e-6f);
                    for (int z = nz0; z < nz1; ++z) {
                        const size_t i = idx(x, y, z);
                        if (s0[i]) continue;
                        const float fz = (static_cast<float>(z) + 0.5f) / static_cast<float>(nz);
                        const float dz_c = (fz - cz) * core_inv_rz;
                        const float r2_c = r2_xy_c + dz_c * dz_c;
                        const float flicker = 0.70f + 0.60f * fast_hash31(origin_x + x, origin_y + y, origin_z + z, p.frame_index);

                        if (r2_c < 1.0f) {
                            const float wgt = 1.0f - r2_c * 0.55f;
                            const float pulse = 0.58f + 1.55f * blast_decay;
                            const float str = wgt * flicker * pulse;
                            fuel.ptr[i] = std::clamp(fuel.ptr[i] + str * p.fuel_rate * dt * 3.4f, 0.0f, 7.5f);
                            const float target_t =
                                kAmbientTemp + std::min(1.0f, wgt * 1.2f) * (p.flame_temp - kAmbientTemp) * (0.82f + 0.18f * flicker);
                            temp.ptr[i] = std::max(temp.ptr[i], target_t);
                            density.ptr[i] = std::clamp(density.ptr[i] + wgt * p.smoke_density * dt * (1.8f + 1.4f * blast_decay), 0.0f, 7.5f);

                            const float vel_blend = std::min(1.0f, wgt * 1.2f) * 0.85f;
                            const float r_norm = std::sqrt(r2_c + 1e-5f);
                            const float ux = dx_c / r_norm;
                            const float uy = dy_c / r_norm;
                            u.ptr[i] += vel_blend * (p.emit_vx + ux * blast_kick - u.ptr[i]);
                            v.ptr[i] += vel_blend * (p.emit_vy + uy * blast_kick - v.ptr[i]);
                            w.ptr[i] += vel_blend * (p.emit_vz * (0.85f + 0.65f * blast_decay) + 0.6f * blast_kick - w.ptr[i]);
                        } else if (r_xy_d >= 0.72f && r_xy_d <= 2.30f && fz <= cz + rz * 0.80f) {
                            const float skirt_w = std::clamp(1.0f - std::fabs(r_xy_d - 1.35f) / 0.95f, 0.0f, 1.0f);
                            if (skirt_w > 0.02f) {
                                const float dust_s = skirt_w * flicker;
                                density.ptr[i] = std::clamp(density.ptr[i] + dust_s * p.smoke_density * dt * 1.25f, 0.0f, 6.0f);
                                const float dust_t = kAmbientTemp + (220.0f + 520.0f * blast_decay) * skirt_w;
                                temp.ptr[i] = std::max(temp.ptr[i], dust_t);
                                const float ux = dx_d / r_xy_d;
                                const float uy = dy_d / r_xy_d;
                                const float ring_v = 1.6f * (0.5f + blast_decay);
                                u.ptr[i] += 0.35f * (ux * ring_v - u.ptr[i]);
                                v.ptr[i] += 0.35f * (uy * ring_v - v.ptr[i]);
                            }
                        }
                    }
                }
            }
        } else {
            for (int x = ix0; x < ix1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(nx);
                const float dxn = (fx - cx) * inv_rx;
                for (int y = iy0; y < iy1; ++y) {
                    const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(ny);
                    const float dyn = (fy - cy) * inv_ry;
                    const float r2_xy = dxn * dxn + dyn * dyn;
                    for (int z = iz0; z < iz1; ++z) {
                        const size_t i = idx(x, y, z);
                        if (s0[i]) continue;
                        const float fz = (static_cast<float>(z) + 0.5f) / static_cast<float>(nz);
                        float wgt = 0.0f;
                        float lateral_x = 0.0f, lateral_y = 0.0f, lateral_z = 0.0f;
                        if (p.emit_shape == 0) {
                            const float dzn = (fz - cz) * inv_rz;
                            const float r2 = r2_xy + dzn * dzn;
                            if (r2 >= 1.0f) continue;
                            wgt = 1.0f - r2 * 0.65f;
                        } else if (p.emit_shape == 3) {
                            const float dzn = (fz - cz) * inv_rz;
                            const float r2 = r2_xy + dzn * dzn;
                            if (r2 >= 1.0f) continue;
                            const float tf = static_cast<float>(p.frame_index) * 0.07f;
                            const float p_coarse = 0.5f + 2.0f * fast_tri(dxn * 1.15f + tf * 0.65f + fast_tri(dyn * 1.25f - tf * 0.45f));
                            const float p_fine = 0.5f + 2.0f * fast_tri(dxn * 2.8f - dyn * 2.4f + tf * 1.4f);
                            const float patch = std::clamp(0.68f * p_coarse + 0.32f * p_fine, 0.05f, 1.0f);
                            const float edge_taper = std::max(0.0f, 1.0f - std::sqrt(r2));
                            wgt = edge_taper * (0.28f + 1.15f * patch * patch);
                            const float inv_rxy = 1.0f / std::sqrt(r2_xy + 0.12f);
                            const float spread = std::max(0.0f, 1.0f - std::max(0.0f, dzn + 0.4f)) * 1.35f;
                            lateral_x = dxn * inv_rxy * spread;
                            lateral_y = dyn * inv_rxy * spread;
                        } else if (p.emit_shape == 4) {
                            const float dzn = (fz - cz) * inv_rz;
                            const float r_xy = std::sqrt(r2_xy + 1e-6f);
                            if (r_xy > 1.0f || std::fabs(dzn) > 1.0f) continue;
                            const float ux = dxn / r_xy;
                            const float uy = dyn / r_xy;
                            const float sh_t = (r_xy - 0.56f) / 0.28f;
                            const float shell = std::exp(-(sh_t * sh_t));
                            const float ang_lobe = 0.45f + 2.8f * std::fabs(fast_tri(ux * 2.1f - uy * 1.8f + p.frame_index * 0.05f));
                            const float z_prof = std::max(0.0f, 1.0f - std::fabs(dzn));
                            wgt = shell * ang_lobe * z_prof * 1.55f;
                            const float blast_v = 5.4f * (0.55f + 0.85f * shell);
                            lateral_x = ux * blast_v;
                            lateral_y = uy * blast_v;
                        } else if (p.emit_shape == 5) {
                            const float dzn = (fz - cz) * inv_rz;
                            const float r2 = r2_xy + dzn * dzn;
                            if (r2 >= 1.0f) continue;
                            const float r = std::sqrt(r2 + 1e-5f);
                            const float ux = dxn / r;
                            const float uy = dyn / r;
                            const float uz = dzn / r;
                            const float spike_a = 4.0f * std::fabs(fast_tri(ux * 2.15f + uy * 1.75f + p.frame_index * 0.02f));
                            const float spike_b = 4.0f * std::fabs(fast_tri(uy * 2.35f - uz * 1.85f + 0.37f));
                            const float jet = std::clamp(0.18f + 1.85f * spike_a * spike_b, 0.12f, 1.85f);
                            wgt = (1.0f - r * 0.45f) * jet;
                            const float jet_spd = 5.4f * (0.35f + 1.25f * jet);
                            lateral_x = ux * jet_spd;
                            lateral_y = uy * jet_spd;
                            lateral_z = std::max(-0.4f, uz * jet_spd * 0.78f);
                        } else if (p.emit_shape == 6) {
                            const float dzn = (fz - cz) * inv_rz;
                            const float r_xy = std::sqrt(r2_xy + 1e-6f);
                            const float dr = (r_xy - 0.65f) * 3.1f;
                            const float r2_t = dr * dr + dzn * dzn;
                            if (r2_t >= 1.0f) continue;
                            wgt = 1.0f - r2_t * 0.72f;
                        } else {
                            if (fx < p.emit_min[0] || fx > p.emit_max[0] || fy < p.emit_min[1] ||
                                fy > p.emit_max[1] || fz < p.emit_min[2] || fz > p.emit_max[2]) {
                                continue;
                            }
                            wgt = 1.0f;
                        }
                        wgt *= burst_fade;
                        const float fx_w = static_cast<float>(origin_x + x) * 0.14f + static_cast<float>(p.frame_index) * 0.06f;
                        const float fy_w = static_cast<float>(origin_y + y) * 0.14f - static_cast<float>(p.frame_index) * 0.05f;
                        const float fz_w = static_cast<float>(origin_z + z) * 0.12f - static_cast<float>(p.frame_index) * 0.08f;
                        float flicker;
                        if (p.turbulence >= 0.4f && p.fuel_rate > 0.01f) {
                            const float wave_f1 = fast_tri(fx_w + fy_w * 0.7f) + 0.85f * fast_tri(fz_w - fx_w * 0.5f);
                            const float wave_f2 = fast_tri(fx_w * 2.15f - fz_w * 1.35f) + fast_tri(fy_w * 2.4f + fx_w * 1.1f);
                            flicker = std::clamp(0.72f + 0.45f * wave_f1 + 0.30f * wave_f2, 0.22f, 1.65f);
                        } else {
                            const float wave_f = 1.0f + 1.6f * fast_tri(fx_w + fy_w * 0.7f) + 1.2f * fast_tri(fz_w - fx_w * 0.5f);
                            flicker = std::clamp(0.76f + 0.24f * wave_f, 0.55f, 1.35f);
                        }
                        const float str = wgt * flicker;
                        const bool clean_fire_base = (p.fuel_rate > 0.01f && p.emit_shape == 0 && p.turbulence >= 0.4f);
                        const float den_emit_scale = clean_fire_base ? 0.35f : 1.0f;
                        if (clean_fire_base) {
                            const float ent = -0.45f * dt * (1.0f - std::min(1.0f, wgt) * 0.5f);
                            lateral_x += dxn * ent;
                            lateral_y += dyn * ent;
                        }

                        fuel.ptr[i] = std::clamp(fuel.ptr[i] + str * p.fuel_rate * dt * 3.2f, 0.0f, 6.0f);
                        const float target_t =
                            kAmbientTemp + std::min(1.0f, wgt * 1.15f) * (p.flame_temp - kAmbientTemp) * (0.78f + 0.22f * flicker);
                        temp.ptr[i] = std::max(temp.ptr[i], target_t);
                        density.ptr[i] = std::clamp(density.ptr[i] + wgt * den_emit_scale * p.smoke_density * dt * 3.2f, 0.0f, 6.0f);

                        const float vel_blend = std::min(1.0f, wgt * 1.25f) * 0.88f;
                        u.ptr[i] += vel_blend * (p.emit_vx + lateral_x - u.ptr[i]);
                        v.ptr[i] += vel_blend * (p.emit_vy + lateral_y - v.ptr[i]);
                        w.ptr[i] += vel_blend * (p.emit_vz + lateral_z - w.ptr[i]);
                    }
                }
            }
        }

        if (p.has_curve_guide && curve_w.count == n &&
            (p.emit_along_curve || p.curve_travel_speed > 1e-4f || p.auto_curve_start)) {
            const int cbx0 = std::max(1, curve_bbox[0]);
            const int cby0 = std::max(1, curve_bbox[1]);
            const int cbz0 = std::max(1, curve_bbox[2]);
            const int cbx1 = std::min(nx - 1, curve_bbox[3]);
            const int cby1 = std::min(ny - 1, curve_bbox[4]);
            const int cbz1 = std::min(nz - 1, curve_bbox[5]);
            const float s_cur = (p.curve_travel_speed > 1e-4f)
                                    ? std::fmod(static_cast<float>(std::max(0, p.frame_index)) * dt * p.curve_travel_speed * 0.38f, 1.0f)
                                    : 0.0f;
            for (int x = cbx0; x < cbx1; ++x) {
                for (int y = cby0; y < cby1; ++y) {
                    for (int z = cbz0; z < cbz1; ++z) {
                        const size_t i = idx(x, y, z);
                        if (s0[i]) continue;
                        const float cw = curve_w.ptr[i];
                        if (cw < 0.22f) continue;
                        float cwgt = 0.0f;
                        if (p.emit_along_curve) {
                            cwgt = cw * burst_fade;
                        } else if (p.curve_travel_speed > 1e-4f) {
                            float ds = std::fabs(curve_s.ptr[i] - s_cur);
                            if (curve_cyclic) ds = std::min(ds, 1.0f - ds);
                            cwgt = cw * std::exp(-(ds * ds) / (0.075f * 0.075f)) * burst_fade;
                        } else if (p.auto_curve_start) {
                            const float ds = curve_s.ptr[i];
                            if (ds <= 0.14f) cwgt = cw * (1.0f - ds / 0.14f) * burst_fade;
                        }
                        if (cwgt < 0.04f) continue;
                        const float fx_w = static_cast<float>(origin_x + x) * 0.14f + static_cast<float>(p.frame_index) * 0.06f;
                        const float fz_w = static_cast<float>(origin_z + z) * 0.12f - static_cast<float>(p.frame_index) * 0.08f;
                        const float flk = std::clamp(0.80f + 0.80f * fast_tri(fx_w - fz_w), 0.60f, 1.00f);
                        fuel.ptr[i] = std::clamp(fuel.ptr[i] + cwgt * flk * p.fuel_rate * dt * 3.0f, 0.0f, 6.0f);
                        const float target_t =
                            kAmbientTemp + std::min(1.0f, cwgt * 1.15f) * (p.flame_temp - kAmbientTemp) * (0.80f + 0.20f * flk);
                        temp.ptr[i] = std::max(temp.ptr[i], target_t);
                        density.ptr[i] = std::clamp(density.ptr[i] + cwgt * p.smoke_density * dt * 3.0f, 0.0f, 6.0f);
                        const float vb = std::min(1.0f, cwgt * 1.25f) * 0.78f;
                        u.ptr[i] += vb * (curve_tx.ptr[i] * p.curve_flow_speed - u.ptr[i]);
                        v.ptr[i] += vb * (curve_ty.ptr[i] * p.curve_flow_speed - v.ptr[i]);
                        w.ptr[i] += vb * (curve_tz.ptr[i] * p.curve_flow_speed - w.ptr[i]);
                    }
                }
            }
        }
    }

    void combustion_buoyancy_turbulence(const SolverParams& p, float dt) {
        const float burn_k = 1.0f - std::exp(-std::max(0.0f, p.burn_rate) * dt);
        const float f_h = (p.flame_height > 0.05f) ? std::clamp(p.flame_height, 0.15f, 4.0f) : 1.0f;
        const float cool_f = std::pow(std::clamp(p.cooling, 0.01f, 1.0f), (dt * 24.0f) / f_h);
        const float diss_f = std::pow(std::clamp(p.dissipation, 0.01f, 1.0f), dt * 24.0f);
        const float puff_k = (p.fuel_rate > 0.01f) ? std::clamp(p.puffing_strength, 0.0f, 2.0f) : 0.0f;
        const float puff_mod = 1.0f + puff_k * 0.24f * std::sin(static_cast<float>(p.frame_index) * dt * (0.44f * 24.0f));
        const float rt_scale = puff_k * dt * 0.90f;
        const float buoy_coeff = dt * p.buoyancy * puff_mod * 0.0024f * (0.55f + 0.45f * f_h);
        const float grav_coeff = dt * p.smoke_gravity;
        const float soot_coeff = 0.85f * p.smoke_density;
        const float turb_scale = p.turbulence * dt * 2.2f;
        const float dist_scale = std::max(0.0f, p.disturbance) * dt * 2.6f;
        const float curl_mul = (p.flame_curl_detail > 0.05f) ? std::clamp(p.flame_curl_detail, 0.1f, 4.0f) : 1.0f;
        const float noise_freq = std::min(0.115f, 0.042f * std::clamp(p.wind_noise_scale, 0.15f, 8.0f) * curl_mul);
        const float oct2_freq = std::min(0.148f, noise_freq * 2.05f);
        const float dist_freq = std::min(0.155f, noise_freq * 2.15f);
        const float wind_dt_x = p.wind_vx * dt;
        const float wind_dt_y = p.wind_vy * dt;
        const float wind_dt_z = p.wind_vz * dt;
        const float shrink = std::clamp(p.cooling_shrinkage, 0.0f, 1.0f);
        const float exp_coeff = std::clamp(p.flame_expansion, -3.5f, 10.0f);
        const bool is_implosion = (exp_coeff < 0.0f);
        const float flame_cut = 560.0f + shrink * 320.0f;
        const float inv_flame_span = 1.0f / std::max(450.0f, 1400.0f - shrink * 240.0f);
        const float edge_erode = shrink * 0.45f;
        const float phase = static_cast<float>(p.frame_index) * 0.09f;
        const int comb_mode = p.combustion_mode;
        const float oxy = std::clamp(p.oxygen_rate > 1e-3f ? p.oxygen_rate : 1.0f, 0.1f, 3.0f);
        const float ign_t = std::max(350.0f, p.ignition_temp > 100.0f ? p.ignition_temp : 450.0f);
        const bool fire_soot_condense = (p.fuel_rate > 0.01f && p.turbulence >= 0.4f);
        const float cool_soot_rate = fire_soot_condense ? (0.48f * p.smoke_density * dt) : 0.0f;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);

        float* __restrict pd = density.ptr;
        float* __restrict pf = fuel.ptr;
        float* __restrict pt = temp.ptr;
        float* __restrict pfl = flame.ptr;
        float* __restrict pexp = expansion.ptr;
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const uint8_t* __restrict ths = tile_has_solid.data();
        const bool no_solid = !mg_has_any_solid;
        const SimdTier simd_tier = active_simd_tier();
#if PG_HAS_AVX512_DISPATCH
        const CombustionRowParams crp{
            burn_k, cool_f, diss_f, soot_coeff,
            ign_t, flame_cut, inv_flame_span, edge_erode,
            buoy_coeff, grav_coeff, turb_scale, dist_scale,
            wind_dt_x, wind_dt_y, wind_dt_z,
            exp_coeff, curl_mul, noise_freq, oct2_freq, dist_freq,
            phase, rt_scale, cool_soot_rate,
            origin_x, origin_y, origin_z,
            is_implosion, fire_soot_condense
        };
#else
        (void)simd_tier;
#endif

        const int num_active = static_cast<int>(active_tile_list.size());
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            const int tid = active_tile_list[idx_t];
            const bool tile_clear = no_solid || !ths[tid];
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);

#if defined(__AVX2__) && defined(__FMA__)
            const __m256 v_tamb = _mm256_set1_ps(kAmbientTemp);
            const __m256 v_tign = _mm256_set1_ps(ign_t);
            const __m256 v_fmin = _mm256_set1_ps(1e-4f);
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_one = _mm256_set1_ps(1.0f);
            const __m256 v_two = _mm256_set1_ps(2.0f);
            const __m256 v_burnk = _mm256_set1_ps(burn_k);
            const __m256 v_coolf = _mm256_set1_ps(cool_f);
            const __m256 v_dissf = _mm256_set1_ps(diss_f);
            const __m256 v_soot = _mm256_set1_ps(soot_coeff);
            const __m256 v_heat = _mm256_set1_ps(1650.0f);
            const __m256 v_tmax = _mm256_set1_ps(3800.0f);
            const __m256 v_dmax = _mm256_set1_ps(8.0f);
            const __m256 v_f580 = _mm256_set1_ps(flame_cut);
            const __m256 v_inv1400 = _mm256_set1_ps(inv_flame_span);
            const __m256 v_erode = _mm256_set1_ps(edge_erode);
            const __m256 v_buoy = _mm256_set1_ps(buoy_coeff);
            const __m256 v_grav = _mm256_set1_ps(grav_coeff);
            const __m256 v_turb = _mm256_set1_ps(turb_scale);
            const __m256 v_dist = _mm256_set1_ps(dist_scale);
            const __m256 v_wx = _mm256_set1_ps(wind_dt_x);
            const __m256 v_wy = _mm256_set1_ps(wind_dt_y);
            const __m256 v_wz = _mm256_set1_ps(wind_dt_z);
            const __m256 v_025 = _mm256_set1_ps(0.25f);
            const __m256 v_075 = _mm256_set1_ps(0.75f);
            const __m256 v_45 = _mm256_set1_ps(4.5f);
            const __m256 v_exp_c = _mm256_set1_ps(exp_coeff);
            const __m256 v_exp_max = _mm256_set1_ps(4.5f);
            const __m256 v_imp_min = _mm256_set1_ps(-3.5f);
            const __m256 v_045 = _mm256_set1_ps(0.45f);
            const __m256 v_080 = _mm256_set1_ps(0.80f);
            const __m256 v_z_step = _mm256_set_ps(7.f, 6.f, 5.f, 4.f, 3.f, 2.f, 1.f, 0.f);
            const __m256 v_freq = _mm256_set1_ps(noise_freq);
            const __m256 v_dfreq = _mm256_set1_ps(dist_freq);
            const __m256 v_csoot = _mm256_set1_ps(cool_soot_rate);
            const __m256 v_t460 = _mm256_set1_ps(460.0f);
            const __m256 v_inv360 = _mm256_set1_ps(1.0f / 360.0f);
            const __m256 v_t1250 = _mm256_set1_ps(1250.0f);
            const __m256 v_inv850 = _mm256_set1_ps(1.0f / 850.0f);
#endif

            for (int x = x0; x < x1; ++x) {
                int y = y0;
#if PG_HAS_AVX512_DISPATCH
                if (simd_tier == SimdTier::AVX512_FMA && comb_mode == 0 && (z1 - z0) == 8) {
                    for (; y + 1 < y1; y += 2) {
                        const size_t off0 = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                        combustion_row2_avx512(
                            pd, pf, pt, pfl, pexp, pu, pv, pw, ps, tile_clear, x, y, z0, off0, off0 + sy, crp
                        );
                    }
                }
#endif
                for (; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    int z = z0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (comb_mode == 0) {
                        const __m256 vx_c = _mm256_set1_ps(static_cast<float>(origin_x + x) * noise_freq + phase);
                        const __m256 vy_c = _mm256_set1_ps(static_cast<float>(origin_y + y) * noise_freq - phase * 0.7f);
                        const __m256 vz_base = _mm256_set1_ps(-phase * 1.4f);
                        const __m256 vx_d = _mm256_set1_ps(static_cast<float>(origin_x + x) * dist_freq - phase * 1.9f);
                        const __m256 vy_d = _mm256_set1_ps(static_cast<float>(origin_y + y) * dist_freq + phase * 1.5f);
                        const __m256 vz_dbase = _mm256_set1_ps(-phase * 2.6f);
                        const __m256 v_vmin = _mm256_set1_ps(-25.0f);
                        const __m256 v_vmax = _mm256_set1_ps(25.0f);
                        for (; z + 8 <= z1; z += 8) {
                            const size_t off = row + static_cast<size_t>(z);
                            __m256 den = _mm256_loadu_ps(pd + off);
                            __m256 ful = _mm256_loadu_ps(pf + off);
                            __m256 tmp = _mm256_loadu_ps(pt + off);
                            __m256 uu = _mm256_loadu_ps(pu + off);
                            __m256 vv = _mm256_loadu_ps(pv + off);
                            __m256 ww = _mm256_loadu_ps(pw + off);

                            __m256 m_t = _mm256_cmp_ps(tmp, v_tign, _CMP_GT_OQ);
                            __m256 m_f = _mm256_cmp_ps(ful, v_fmin, _CMP_GT_OQ);
                            __m256 m_burn = _mm256_and_ps(m_t, m_f);

                            __m256 burned = _mm256_and_ps(_mm256_mul_ps(ful, v_burnk), m_burn);
                            ful = _mm256_max_ps(v_zero, _mm256_sub_ps(ful, burned));

                            __m256 t_over = _mm256_max_ps(v_zero, _mm256_sub_ps(tmp, v_tamb));
                            tmp = _mm256_fmadd_ps(t_over, v_coolf, v_tamb);
                            tmp = _mm256_fmadd_ps(burned, v_heat, tmp);
                            tmp = _mm256_min_ps(v_tmax, _mm256_max_ps(v_tamb, tmp));

                            den = _mm256_fmadd_ps(den, v_dissf, _mm256_mul_ps(burned, v_soot));
                            if (fire_soot_condense) {
                                __m256 cs_up = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(tmp, v_t460), v_inv360)));
                                __m256 cs_dn = _mm256_sub_ps(v_one, _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(tmp, v_t1250), v_inv850))));
                                den = _mm256_fmadd_ps(_mm256_mul_ps(cs_up, cs_dn), v_csoot, den);
                            }
                            den = _mm256_min_ps(v_dmax, _mm256_max_ps(v_zero, den));

                            __m256 flm_t = _mm256_mul_ps(_mm256_max_ps(v_zero, _mm256_sub_ps(tmp, v_f580)), v_inv1400);
                            flm_t = _mm256_min_ps(v_two, flm_t);
                            __m256 shrink_mul = _mm256_max_ps(
                                v_zero, _mm256_fnmadd_ps(v_erode, _mm256_max_ps(v_zero, _mm256_sub_ps(v_one, flm_t)), v_one));
                            flm_t = _mm256_mul_ps(flm_t, shrink_mul);
                            __m256 flm_w = _mm256_fmadd_ps(burned, v_45, ful);
                            flm_w = _mm256_min_ps(v_one, _mm256_fmadd_ps(flm_w, v_075, v_025));
                            __m256 flm = _mm256_mul_ps(flm_t, flm_w);
                            const __m256 v_gwz = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(origin_z + z)), v_z_step);
                            if (fire_soot_condense) {
                                __m256 vz_c0 = _mm256_fmadd_ps(v_gwz, v_dfreq, vz_dbase);
                                __m256 tip_n = mm256_tri_ps(_mm256_add_ps(vx_d, _mm256_sub_ps(vy_d, _mm256_mul_ps(vz_c0, _mm256_set1_ps(1.3f)))));
                                __m256 tip_mod = _mm256_min_ps(_mm256_set1_ps(1.18f), _mm256_max_ps(v_025, _mm256_fmadd_ps(tip_n, _mm256_set1_ps(1.45f), v_075)));
                                __m256 tip_zone = _mm256_max_ps(v_zero, _mm256_sub_ps(v_one, _mm256_min_ps(v_one, _mm256_mul_ps(flm, v_two))));
                                flm = _mm256_mul_ps(flm, _mm256_add_ps(_mm256_sub_ps(v_one, tip_zone), _mm256_mul_ps(tip_zone, tip_mod)));
                            }

                            __m256 exp_v;
                            if (is_implosion) {
                                __m256 act_imp = _mm256_min_ps(v_one, _mm256_max_ps(flm, _mm256_mul_ps(den, v_045)));
                                exp_v = _mm256_max_ps(v_imp_min, _mm256_mul_ps(v_exp_c, _mm256_mul_ps(act_imp, v_080)));
                            } else {
                                exp_v = _mm256_min_ps(v_exp_max, _mm256_max_ps(v_zero, _mm256_mul_ps(burned, v_exp_c)));
                            }

                            __m256 t_new_over = _mm256_max_ps(v_zero, _mm256_sub_ps(tmp, v_tamb));
                            __m256 f_buoy = _mm256_fnmadd_ps(den, v_grav, _mm256_mul_ps(t_new_over, v_buoy));
                            ww = _mm256_add_ps(ww, f_buoy);

                            __m256 act = _mm256_min_ps(v_one, _mm256_add_ps(den, flm));
                            __m256 tw = _mm256_mul_ps(v_turb, _mm256_mul_ps(act, _mm256_set1_ps(0.075f)));
                            __m256 vz_c = _mm256_fmadd_ps(v_gwz, v_freq, vz_base);
                            __m256 px = mm256_tri_d_ps(_mm256_add_ps(vy_c, _mm256_mul_ps(vz_c, _mm256_set1_ps(1.37f))));
                            __m256 py = mm256_tri_d_ps(_mm256_add_ps(vz_c, _mm256_mul_ps(vx_c, _mm256_set1_ps(1.43f))));
                            __m256 pz = mm256_tri_d_ps(_mm256_add_ps(vx_c, _mm256_mul_ps(vy_c, _mm256_set1_ps(1.29f))));
                            __m256 tx_c = _mm256_fmsub_ps(_mm256_set1_ps(1.29f), pz, py);
                            __m256 ty_c = _mm256_fmsub_ps(_mm256_set1_ps(1.37f), px, pz);
                            __m256 tz_c = _mm256_fmsub_ps(_mm256_set1_ps(1.43f), py, px);
                            if (curl_mul > 0.35f) {
                                const __m256 vx_o = _mm256_set1_ps(static_cast<float>(origin_x + x) * oct2_freq - phase * 1.15f);
                                const __m256 vy_o = _mm256_set1_ps(static_cast<float>(origin_y + y) * oct2_freq + phase * 0.95f);
                                const __m256 vz_o = _mm256_fmadd_ps(v_gwz, _mm256_set1_ps(oct2_freq), _mm256_set1_ps(-phase * 1.85f));
                                __m256 qx = mm256_tri_d_ps(_mm256_add_ps(vy_o, _mm256_mul_ps(vz_o, _mm256_set1_ps(1.51f))));
                                __m256 qy = mm256_tri_d_ps(_mm256_add_ps(vz_o, _mm256_mul_ps(vx_o, _mm256_set1_ps(1.57f))));
                                __m256 qz = mm256_tri_d_ps(_mm256_add_ps(vx_o, _mm256_mul_ps(vy_o, _mm256_set1_ps(1.47f))));
                                const __m256 oct_w = _mm256_set1_ps(0.38f);
                                tx_c = _mm256_fmadd_ps(oct_w, _mm256_fmsub_ps(_mm256_set1_ps(1.47f), qz, qy), tx_c);
                                ty_c = _mm256_fmadd_ps(oct_w, _mm256_fmsub_ps(_mm256_set1_ps(1.51f), qx, qz), ty_c);
                                tz_c = _mm256_fmadd_ps(oct_w, _mm256_fmsub_ps(_mm256_set1_ps(1.57f), qy, qx), tz_c);
                            }

                            __m256 w_wgt = _mm256_fmadd_ps(act, v_075, v_025);
                            uu = _mm256_fmadd_ps(v_wx, w_wgt, _mm256_fmadd_ps(tx_c, tw, uu));
                            vv = _mm256_fmadd_ps(v_wy, w_wgt, _mm256_fmadd_ps(ty_c, tw, vv));
                            ww = _mm256_fmadd_ps(v_wz, w_wgt, _mm256_fmadd_ps(tz_c, tw, ww));

                            if (dist_scale > 0.0f) {
                                __m256 d_w = _mm256_mul_ps(
                                    v_dist, _mm256_min_ps(v_one, _mm256_fmadd_ps(flm, v_two, _mm256_mul_ps(den, v_025))));
                                __m256 vz_dc = _mm256_fmadd_ps(v_gwz, v_dfreq, vz_dbase);
                                __m256 dx_f = mm256_tri_ps(_mm256_add_ps(vy_d, _mm256_mul_ps(vz_dc, _mm256_set1_ps(1.61f))));
                                __m256 dy_f = mm256_tri_ps(_mm256_add_ps(vz_dc, _mm256_mul_ps(vx_d, _mm256_set1_ps(1.53f))));
                                __m256 dz_f = mm256_tri_ps(_mm256_add_ps(vx_d, _mm256_mul_ps(vy_d, _mm256_set1_ps(1.71f))));
                                uu = _mm256_fmadd_ps(dx_f, d_w, uu);
                                vv = _mm256_fmadd_ps(dy_f, d_w, vv);
                                ww = _mm256_fmadd_ps(dz_f, d_w, ww);
                            }

                            if (rt_scale > 0.0f) {
                                const __m256 rt_t = _mm256_min_ps(v_one, _mm256_mul_ps(t_new_over, _mm256_set1_ps(1.0f / 1800.0f)));
                                const __m256 vz_rt = _mm256_fmadd_ps(v_gwz, _mm256_set1_ps(0.19f), _mm256_set1_ps(-phase * 1.7f));
                                const __m256 rt_fx = mm256_tri_ps(_mm256_add_ps(vy_d, vz_rt));
                                const __m256 rt_fy = mm256_tri_ps(_mm256_add_ps(vx_d, vz_rt));
                                const __m256 rt_amp = _mm256_mul_ps(_mm256_set1_ps(rt_scale), _mm256_mul_ps(rt_t, act));
                                uu = _mm256_fmadd_ps(rt_fx, rt_amp, uu);
                                vv = _mm256_fmadd_ps(rt_fy, rt_amp, vv);
                            }

                            uu = _mm256_min_ps(v_vmax, _mm256_max_ps(v_vmin, uu));
                            vv = _mm256_min_ps(v_vmax, _mm256_max_ps(v_vmin, vv));
                            ww = _mm256_min_ps(v_vmax, _mm256_max_ps(v_vmin, ww));

                            float saved_u[8] = {}, saved_v[8] = {}, saved_w[8] = {};
                            bool any_solid = false;
                            if (!tile_clear) {
                                uint64_t smask = 0;
                                std::memcpy(&smask, ps + off, sizeof(smask));
                                if (smask != 0) {
                                    for (int k = 0; k < 8; ++k) {
                                        if (ps[off + k]) {
                                            any_solid = true;
                                            saved_u[k] = pu[off + k];
                                            saved_v[k] = pv[off + k];
                                            saved_w[k] = pw[off + k];
                                        }
                                    }
                                }
                            }
                            _mm256_storeu_ps(pd + off, den);
                            _mm256_storeu_ps(pf + off, ful);
                            _mm256_storeu_ps(pt + off, tmp);
                            _mm256_storeu_ps(pfl + off, flm);
                            _mm256_storeu_ps(pexp + off, exp_v);
                            _mm256_storeu_ps(pu + off, uu);
                            _mm256_storeu_ps(pv + off, vv);
                            _mm256_storeu_ps(pw + off, ww);

                            if (any_solid) {
                                for (int k = 0; k < 8; ++k) {
                                    if (ps[off + k]) {
                                        const size_t si = off + k;
                                        pd[si] = 0.0f;
                                        pf[si] = 0.0f;
                                        pt[si] = kAmbientTemp;
                                        pfl[si] = 0.0f;
                                        pexp[si] = 0.0f;
                                        pu[si] = saved_u[k];
                                        pv[si] = saved_v[k];
                                        pw[si] = saved_w[k];
                                    }
                                }
                            }
                        }
                    }
#endif
                    for (; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            pd[i] = 0.0f;
                            pf[i] = 0.0f;
                            pt[i] = kAmbientTemp;
                            pfl[i] = 0.0f;
                            pexp[i] = 0.0f;
                            continue;
                        }
                        float burned = 0.0f;
                        if (pf[i] > 1e-4f) {
                            if (comb_mode == 1) {
                                // Arrhenius fuel-oxygen reaction kinetics with oxygen starvation in thick soot
                                const float act_t = smoothstep_f(ign_t * 0.78f, ign_t + 520.0f, pt[i]);
                                const float o2 = std::min(1.8f, oxy / (1.0f + 0.35f * pd[i]));
                                burned = pf[i] * std::min(0.95f, burn_k * act_t * o2);
                            } else if (comb_mode == 2) {
                                // Fedkiw-style sharp flame-front contour reaction
                                const float ffront = smoothstep_f(ign_t, ign_t + 440.0f, pt[i]);
                                const float sharp = ffront * (0.65f + 0.70f * (1.0f - 0.35f * ffront));
                                burned = pf[i] * std::min(0.96f, burn_k * oxy * sharp * 1.15f);
                            } else {
                                if (pt[i] > ign_t) burned = pf[i] * burn_k;
                            }
                        }
                        pf[i] = std::max(0.0f, pf[i] - burned);
                        const float t_over = std::max(0.0f, pt[i] - kAmbientTemp);
                        pt[i] = std::clamp(kAmbientTemp + t_over * cool_f + burned * 1650.0f, kAmbientTemp, 3800.0f);
                        pd[i] = std::clamp(pd[i] * diss_f + burned * soot_coeff, 0.0f, 8.0f);
                        if (fire_soot_condense) {
                            const float c_up = std::clamp((pt[i] - 460.0f) * (1.0f / 360.0f), 0.0f, 1.0f);
                            const float c_dn = 1.0f - std::clamp((pt[i] - 1250.0f) * (1.0f / 850.0f), 0.0f, 1.0f);
                            pd[i] = std::min(8.0f, pd[i] + c_up * c_dn * cool_soot_rate);
                        }

                        float flm_t = std::clamp((pt[i] - flame_cut) * inv_flame_span, 0.0f, 2.0f);
                        if (comb_mode == 2) {
                            flm_t = smoothstep_f(0.05f, 0.85f, flm_t) * 1.45f;
                        } else {
                            flm_t *= std::max(0.0f, 1.0f - edge_erode * std::max(0.0f, 1.0f - flm_t));
                        }
                        const float flm_w = std::min(1.0f, 0.25f + 0.75f * (pf[i] + burned * 4.5f));
                        float fl_cur = flm_t * flm_w;
                        const float gwx = static_cast<float>(origin_x + x);
                        const float gwy = static_cast<float>(origin_y + y);
                        const float gwz = static_cast<float>(origin_z + z);
                        if (fire_soot_condense && comb_mode != 2) {
                            const float tn = fast_tri(gwx * dist_freq - phase * 1.9f +
                                                      gwy * dist_freq + phase * 1.5f -
                                                      (gwz * dist_freq - phase * 2.6f) * 1.3f);
                            const float tip_mod = std::clamp(0.75f + 1.45f * tn, 0.25f, 1.18f);
                            const float tip_zone = std::max(0.0f, 1.0f - std::min(1.0f, fl_cur * 2.0f));
                            fl_cur *= (1.0f - tip_zone) + tip_zone * tip_mod;
                        }
                        pfl[i] = fl_cur;
                        if (is_implosion) {
                            const float act_imp = std::min(1.0f, std::max(pfl[i], pd[i] * 0.45f));
                            pexp[i] = std::max(-3.5f, exp_coeff * act_imp * 0.80f);
                        } else {
                            pexp[i] = std::clamp(burned * exp_coeff, 0.0f, 4.5f);
                        }

                        pw[i] += std::max(0.0f, pt[i] - kAmbientTemp) * buoy_coeff - pd[i] * grav_coeff;
                        const float act = std::min(1.0f, pd[i] + pfl[i]);
                        const float tw = turb_scale * act * 0.075f;
                        const float xc = gwx * noise_freq + phase;
                        const float yc = gwy * noise_freq - phase * 0.7f;
                        const float zc = gwz * noise_freq - phase * 1.4f;
                        const float wwgt = 0.25f + 0.75f * act;
                        const float px = fast_tri_d(yc + zc * 1.37f);
                        const float py = fast_tri_d(zc + xc * 1.43f);
                        const float pz = fast_tri_d(xc + yc * 1.29f);
                        float cx_f = 1.29f * pz - py;
                        float cy_f = 1.37f * px - pz;
                        float cz_f = 1.43f * py - px;
                        if (curl_mul > 0.35f) {
                            const float xo = gwx * oct2_freq - phase * 1.15f;
                            const float yo = gwy * oct2_freq + phase * 0.95f;
                            const float zo = gwz * oct2_freq - phase * 1.85f;
                            const float qx = fast_tri_d(yo + zo * 1.51f);
                            const float qy = fast_tri_d(zo + xo * 1.57f);
                            const float qz = fast_tri_d(xo + yo * 1.47f);
                            cx_f += 0.38f * (1.47f * qz - qy);
                            cy_f += 0.38f * (1.51f * qx - qz);
                            cz_f += 0.38f * (1.57f * qy - qx);
                        }
                        pu[i] = std::clamp(pu[i] + tw * cx_f + wind_dt_x * wwgt, -25.0f, 25.0f);
                        pv[i] = std::clamp(pv[i] + tw * cy_f + wind_dt_y * wwgt, -25.0f, 25.0f);
                        pw[i] = std::clamp(pw[i] + tw * cz_f + wind_dt_z * wwgt, -25.0f, 25.0f);
                        if (rt_scale > 0.0f) {
                            const float rt_t = std::min(1.0f, std::max(0.0f, pt[i] - kAmbientTemp) * (1.0f / 1800.0f)) * act;
                            const float xd = gwx * dist_freq - phase * 1.9f;
                            const float yd = gwy * dist_freq + phase * 1.5f;
                            const float zd_rt = gwz * 0.19f - phase * 1.7f;
                            pu[i] = std::clamp(pu[i] + rt_scale * rt_t * fast_tri(yd + zd_rt), -25.0f, 25.0f);
                            pv[i] = std::clamp(pv[i] + rt_scale * rt_t * fast_tri(xd + zd_rt), -25.0f, 25.0f);
                        }
                        if (dist_scale > 0.0f) {
                            const float dw = dist_scale * std::min(1.0f, pfl[i] * 2.0f + pd[i] * 0.25f);
                            const float xd = gwx * dist_freq - phase * 1.9f;
                            const float yd = gwy * dist_freq + phase * 1.5f;
                            const float zd = gwz * dist_freq - phase * 2.6f;
                            pu[i] = std::clamp(pu[i] + dw * fast_tri(yd + zd * 1.61f), -25.0f, 25.0f);
                            pv[i] = std::clamp(pv[i] + dw * fast_tri(zd + xd * 1.53f), -25.0f, 25.0f);
                            pw[i] = std::clamp(pw[i] + dw * fast_tri(xd + yd * 1.71f), -25.0f, 25.0f);
                        }
                    }
                }
            }
        }
    }

    void apply_shredding(const SolverParams& p, float dt) {
        if (p.shredding <= 1e-4f) return;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float inv2dx = 0.5f / std::max(p.dx, 1e-3f);
        const float shred_dt = p.shredding * dt * 2.8f;
        const float phase = static_cast<float>(p.frame_index) * 0.09f;
        const float* __restrict pt = temp.ptr;
        const float* __restrict pfl = flame.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    const float l_wave_xy =
                        fast_tri(static_cast<float>(origin_x + x) * 0.22f - phase * 0.8f) *
                        fast_tri(static_cast<float>(origin_y + y) * 0.22f + phase * 0.65f);
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) continue;
                        const float fl = pfl[i];
                        const float t_ov = pt[i] - 420.0f;
                        if (fl < 0.02f && t_ov <= 0.0f) continue;
                        const float flm_w = std::clamp(fl * 1.35f + std::max(0.0f, t_ov) * 0.00075f, 0.0f, 1.35f);
                        const float gx = (pt[i + sx] - pt[i - sx]) * inv2dx * 0.0006f;
                        const float gy = (pt[i + sy] - pt[i - sy]) * inv2dx * 0.0006f;
                        const float gz = std::max(0.0f, (pt[i] - kAmbientTemp) * 0.00095f);
                        const float l_wave = 0.45f + 2.4f * (l_wave_xy + 0.5f * fast_tri(static_cast<float>(origin_z + z) * 0.16f - phase * 1.1f));
                        pu[i] = std::clamp(pu[i] + gx * shred_dt * flm_w, -25.0f, 25.0f);
                        pv[i] = std::clamp(pv[i] + gy * shred_dt * flm_w, -25.0f, 25.0f);
                        pw[i] = std::clamp(pw[i] + gz * l_wave * shred_dt * flm_w, -25.0f, 25.0f);
                    }
                }
            }
        }
    }

    void propagate_and_burn_surface(const SolverParams& p, float dt) {
        if (p.fire_spread <= 1e-4f || surface_fuel.count != n) return;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float ign_t = std::max(350.0f, (p.ignition_temp > 100.0f) ? p.ignition_temp : 580.0f);
        const float preheat_t = ign_t * 0.62f;
        const float* __restrict t_read = temp.ptr;
        float* __restrict t_write = temp0.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        const float cur_t = t_read[i];
                        t_write[i] = cur_t;
                        const float sf = surface_fuel.ptr[i];
                        if (sf <= 1e-4f || ps[i]) continue;

                        float max_nb = cur_t;
                        max_nb = std::max(max_nb, t_read[i - sx]);
                        max_nb = std::max(max_nb, t_read[i + sx]);
                        max_nb = std::max(max_nb, t_read[i - sy]);
                        max_nb = std::max(max_nb, t_read[i + sy]);
                        max_nb = std::max(max_nb, t_read[i - 1]);
                        max_nb = std::max(max_nb, t_read[i + 1]);

                        if (max_nb >= ign_t) {
                            const float wave = 0.65f + 0.70f * fast_tri(static_cast<float>(origin_x + x) * 0.19f + static_cast<float>(origin_y + y) * 0.17f - static_cast<float>(p.frame_index) * 0.08f);
                            const float burn = std::min(sf, dt * p.fire_spread * wave * 0.85f);
                            surface_fuel.ptr[i] = std::max(0.0f, sf - burn);
                            fuel.ptr[i] = std::clamp(fuel.ptr[i] + burn * std::max(0.6f, p.fuel_rate) * 2.4f, 0.0f, 6.0f);
                            const float target_t = kAmbientTemp + 0.88f * std::max(400.0f, p.flame_temp - kAmbientTemp);
                            t_write[i] = std::max(cur_t, target_t);
                            density.ptr[i] = std::clamp(density.ptr[i] + burn * p.smoke_density * 1.5f, 0.0f, 6.0f);
                            w.ptr[i] = std::clamp(w.ptr[i] + burn * 1.15f, -25.0f, 25.0f);
                        } else if (max_nb > preheat_t) {
                            const float heat_up = std::min(0.65f, dt * p.fire_spread * 0.55f);
                            t_write[i] = std::max(cur_t, cur_t + heat_up * (max_nb - cur_t));
                        }
                    }
                }
            }
        }
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                    std::memcpy(temp.ptr + off, t_write + off, static_cast<size_t>(z1 - z0) * sizeof(float));
                }
            }
        }
    }

    void apply_thermal_and_drag(const SolverParams& p, float dt) {
        const float td = std::clamp(p.thermal_diffusion, 0.0f, 1.0f);
        const float rh = std::clamp(p.radiative_heat, 0.0f, 2.0f);
        const float ad = std::clamp(p.air_drag, 0.0f, 5.0f);
        const bool need_temp = (td > 1e-4f || rh > 1e-4f);
        if (!need_temp && ad <= 1e-4f) return;

        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float diff_k = std::min(0.42f, td * dt * 3.8f);
        const float rad_k = td * dt * 0.45f;
        const float rad_heat_k = rh * dt * 2.2f;
        const float* __restrict rt = temp.ptr;
        float* __restrict wt0 = temp0.ptr;
        const float* __restrict rfl = flame.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            if (need_temp) wt0[i] = kAmbientTemp;
                            continue;
                        }
                        if (need_temp) {
                            const float t0 = rt[i];
                            const float avg_t =
                                (rt[i - sx] + rt[i + sx] + rt[i - sy] + rt[i + sy] + rt[i - 1] + rt[i + 1]) * (1.0f / 6.0f);
                            float t_next = t0;
                            if (td > 1e-4f && t0 > kAmbientTemp + 1.0f) {
                                const float over = std::max(0.0f, (t0 - 650.0f) * (1.0f / 3000.0f));
                                t_next = t0 + diff_k * (avg_t - t0) - rad_k * (t0 - kAmbientTemp) * over * over;
                            }
                            if (rad_heat_k > 0.0f && avg_t > t0 + 15.0f && avg_t > 560.0f) {
                                const float tn_nb = std::clamp((avg_t - 520.0f) * (1.0f / 2100.0f), 0.0f, 1.0f);
                                const float rw = std::min(0.85f, rad_heat_k * tn_nb * tn_nb);
                                t_next += rw * (avg_t - t0);
                            }
                            wt0[i] = std::clamp(t_next, kAmbientTemp, 3800.0f);
                        }
                        if (ad > 1e-4f) {
                            const float hot_protect = std::clamp(rfl[i] * 1.4f, 0.0f, 0.90f);
                            const float dmp = fast_exp_neg(ad * (1.0f - hot_protect) * dt);
                            pu[i] *= dmp;
                            pv[i] *= dmp;
                            pw[i] *= dmp;
                        }
                    }
                }
            }
        }
        if (need_temp) {
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                        std::memcpy(temp.ptr + off, wt0 + off, static_cast<size_t>(z1 - z0) * sizeof(float));
                    }
                }
            }
        }
    }

    void apply_viscosity(const SolverParams& p, float dt) {
        if (p.viscosity <= 1e-4f) return;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float visc = std::clamp(p.viscosity * dt * 6.5f, 0.0f, 0.42f);
        const float damp = 1.0f - std::clamp(p.viscosity * dt * 0.55f, 0.0f, 0.22f);
        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict ou = u0.ptr;
        float* __restrict ov = v0.ptr;
        float* __restrict ow = w0.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            ou[i] = pu[i];
                            ov[i] = pv[i];
                            ow[i] = pw[i];
                            continue;
                        }
                        const float avg_u = (pu[i - sx] + pu[i + sx] + pu[i - sy] + pu[i + sy] + pu[i - 1] + pu[i + 1]) * (1.0f / 6.0f);
                        const float avg_v = (pv[i - sx] + pv[i + sx] + pv[i - sy] + pv[i + sy] + pv[i - 1] + pv[i + 1]) * (1.0f / 6.0f);
                        const float avg_w = (pw[i - sx] + pw[i + sx] + pw[i - sy] + pw[i + sy] + pw[i - 1] + pw[i + 1]) * (1.0f / 6.0f);
                        ou[i] = (pu[i] + visc * (avg_u - pu[i])) * damp;
                        ov[i] = (pv[i] + visc * (avg_v - pv[i])) * damp;
                        ow[i] = (pw[i] + visc * (avg_w - pw[i])) * damp;
                    }
                }
            }
        }
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                    const size_t cnt = static_cast<size_t>(z1 - z0);
                    std::memcpy(u.ptr + off, ou + off, cnt * sizeof(float));
                    std::memcpy(v.ptr + off, ov + off, cnt * sizeof(float));
                    std::memcpy(w.ptr + off, ow + off, cnt * sizeof(float));
                }
            }
        }
    }

    void apply_curve_and_shape_forces(const SolverParams& p, float dt) {
        const bool has_shape =
            (std::fabs(p.axis_swirl) > 1e-4f || std::fabs(p.flame_taper) > 1e-4f || std::fabs(p.flame_spread) > 1e-4f);
        const bool has_curve = (p.has_curve_guide != 0 && curve_w.count == n && curve_bbox[3] > curve_bbox[0]);
        if (!has_shape && !has_curve) return;

        const float* __restrict pd = density.ptr;
        const float* __restrict pfl = flame.ptr;
        const float* __restrict pt = temp.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);

        if (has_shape) {
            const float cx = 0.5f * (p.emit_min[0] + p.emit_max[0]);
            const float cy = 0.5f * (p.emit_min[1] + p.emit_max[1]);
            const float ez0 = p.emit_min[2];
            const float dom_gx = static_cast<float>(nx) * std::max(p.dx, 1e-3f);
            const float dom_gy = static_cast<float>(ny) * std::max(p.dx, 1e-3f);
            const float inv_nx = 1.0f / static_cast<float>(nx);
            const float inv_ny = 1.0f / static_cast<float>(ny);
            const float inv_nz = 1.0f / static_cast<float>(nz);
            const float inv_z_span = 1.0f / std::max(0.18f, 1.0f - ez0);
            const float swirl_k = p.axis_swirl * dt * 2.6f;
            const float taper_k = p.flame_taper * dt * 4.2f;
            const float spread_k = p.flame_spread * dt * 3.8f;
            const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    const float fx = (static_cast<float>(x) + 0.5f) * inv_nx;
                    const float rx_m = (fx - cx) * dom_gx;
                    for (int y = y0; y < y1; ++y) {
                        const float fy = (static_cast<float>(y) + 0.5f) * inv_ny;
                        const float ry_m = (fy - cy) * dom_gy;
                        const float r_xy = std::sqrt(rx_m * rx_m + ry_m * ry_m + 1e-5f);
                        const float rux = rx_m / r_xy;
                        const float ruy = ry_m / r_xy;
                        const float swirl_env = std::min(1.0f, r_xy / 0.14f) / (1.0f + r_xy * 0.65f);
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;

                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) continue;
                            const float act = std::min(1.25f, pfl[i] + pd[i] * 0.65f);
                            if (act < 0.015f) continue;

                            const float fz = (static_cast<float>(z) + 0.5f) * inv_nz;
                            const float h_norm = std::clamp((fz - ez0) * inv_z_span, 0.0f, 1.0f);

                            if (std::fabs(swirl_k) > 1e-5f) {
                                const float sw_f = swirl_k * swirl_env * act;
                                pu[i] = std::clamp(pu[i] - ruy * sw_f, -25.0f, 25.0f);
                                pv[i] = std::clamp(pv[i] + rux * sw_f, -25.0f, 25.0f);
                            }
                            if (std::fabs(taper_k) > 1e-5f) {
                                const float pf = -taper_k * (0.20f + 1.25f * h_norm) * swirl_env * act;
                                pu[i] = std::clamp(pu[i] + rux * pf, -25.0f, 25.0f);
                                pv[i] = std::clamp(pv[i] + ruy * pf, -25.0f, 25.0f);
                            }
                            if (std::fabs(spread_k) > 1e-5f) {
                                const float spf = spread_k * (1.0f - 0.55f * h_norm) * swirl_env * act;
                                pu[i] = std::clamp(pu[i] + rux * spf, -25.0f, 25.0f);
                                pv[i] = std::clamp(pv[i] + ruy * spf, -25.0f, 25.0f);
                            }
                        }
                    }
                }
            }
        }

        if (has_curve) {
            const int cbx0 = std::max(1, curve_bbox[0]);
            const int cby0 = std::max(1, curve_bbox[1]);
            const int cbz0 = std::max(1, curve_bbox[2]);
            const int cbx1 = std::min(nx - 1, curve_bbox[3]);
            const int cby1 = std::min(ny - 1, curve_bbox[4]);
            const int cbz1 = std::min(nz - 1, curve_bbox[5]);
            const float f_h = (p.flame_height > 0.05f) ? std::clamp(p.flame_height, 0.15f, 4.0f) : 1.0f;
            const float buoy_comp = dt * p.buoyancy * 0.0024f * (0.55f + 0.45f * f_h) * 0.72f;
            const float flow_spd = p.curve_flow_speed;
            const float suct_spd = p.curve_suction;
            const float swirl_spd = p.curve_swirl;
            const float pull_rate = 2.6f + 1.45f * std::max(0.0f, suct_spd);

#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int x = cbx0; x < cbx1; ++x) {
                for (int y = cby0; y < cby1; ++y) {
                    for (int z = cbz0; z < cbz1; ++z) {
                        const size_t i = idx(x, y, z);
                        if (ps[i]) continue;
                        const float cw = curve_w.ptr[i];
                        if (cw < 0.015f) continue;

                        const float tx_c = curve_tx.ptr[i];
                        const float ty_c = curve_ty.ptr[i];
                        const float tz_c = curve_tz.ptr[i];
                        const float n_x = curve_nx.ptr[i];
                        const float n_y = curve_ny.ptr[i];
                        const float n_z = curve_nz.ptr[i];

                        float sx_v = ty_c * n_z - tz_c * n_y;
                        float sy_v = tz_c * n_x - tx_c * n_z;
                        float sz_v = tx_c * n_y - ty_c * n_x;
                        const float slen = std::sqrt(sx_v * sx_v + sy_v * sy_v + sz_v * sz_v);
                        if (slen > 1e-4f) {
                            const float inv_s = 1.0f / slen;
                            sx_v *= inv_s;
                            sy_v *= inv_s;
                            sz_v *= inv_s;
                        }

                        const float vt_x = tx_c * flow_spd + n_x * suct_spd + sx_v * swirl_spd;
                        const float vt_y = ty_c * flow_spd + n_y * suct_spd + sy_v * swirl_spd;
                        const float vt_z = tz_c * flow_spd + n_z * suct_spd + sz_v * swirl_spd;
                        const float pull = 1.0f - fast_exp_neg(dt * pull_rate * cw);

                        pu[i] = std::clamp(pu[i] + (vt_x - pu[i]) * pull, -25.0f, 25.0f);
                        pv[i] = std::clamp(pv[i] + (vt_y - pv[i]) * pull, -25.0f, 25.0f);
                        const float t_over = std::max(0.0f, pt[i] - kAmbientTemp);
                        pw[i] = std::clamp(pw[i] + (vt_z - pw[i]) * pull - t_over * buoy_comp * cw, -25.0f, 25.0f);
                    }
                }
            }
        }
    }

    void apply_nuclear_mushroom_dynamics(const SolverParams& p, float dt) {
        if (p.emit_shape != 2) return;
        const float cx = 0.5f * (p.emit_min[0] + p.emit_max[0]);
        const float cy = 0.5f * (p.emit_min[1] + p.emit_max[1]);
        const float inv_nx = 1.0f / static_cast<float>(nx);
        const float inv_ny = 1.0f / static_cast<float>(ny);
        const float inv_nz = 1.0f / static_cast<float>(nz);
        const uint8_t* __restrict ps = mg[0].solid.data();
        const float* __restrict pd = density.ptr;
        float* __restrict pt = temp.ptr;
        float* __restrict pfl = flame.ptr;
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const int num_active = static_cast<int>(active_tile_list.size());
        const float cap_heat_blend = 1.0f - std::exp(-14.0f * dt);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * inv_nx;
                const float rx_n = fx - cx;
                for (int y = y0; y < y1; ++y) {
                    const float fy = (static_cast<float>(y) + 0.5f) * inv_ny;
                    const float ry_n = fy - cy;
                    const float r_xy = std::sqrt(rx_n * rx_n + ry_n * ry_n + 1e-6f);
                    const float ux = rx_n / r_xy;
                    const float uy = ry_n / r_xy;
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;

                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) continue;
                        const float act = std::min(1.5f, pfl[i] * 0.90f + pd[i] * 0.45f);
                        if (act < 0.015f) continue;

                        const float fz = (static_cast<float>(z) + 0.5f) * inv_nz;
                        if (fz > 0.10f && fz < 0.52f) {
                            if (r_xy < 0.15f) {
                                pw[i] = std::clamp(pw[i] + dt * 4.4f * act, -25.0f, 25.0f);
                            } else if (r_xy < 0.30f) {
                                const float inflow = dt * 1.5f * act;
                                pu[i] = std::clamp(pu[i] - ux * inflow, -25.0f, 25.0f);
                                pv[i] = std::clamp(pv[i] - uy * inflow, -25.0f, 25.0f);
                            }
                        } else if (fz >= 0.52f) {
                            if (fz >= 0.54f) {
                                const float cap_t = std::clamp((fz - 0.54f) / 0.34f, 0.0f, 1.0f);
                                if (fz > 0.72f) {
                                    const float ceil_damp = std::clamp((fz - 0.72f) / 0.24f, 0.0f, 1.0f);
                                    pw[i] = std::clamp(pw[i] - dt * 16.5f * ceil_damp, -25.0f, 25.0f);
                                }
                                if (r_xy < 0.40f) {
                                    const float spread = dt * 10.5f * cap_t * act * std::max(0.0f, 1.0f - r_xy * 1.5f);
                                    pu[i] = std::clamp(pu[i] + ux * spread, -25.0f, 25.0f);
                                    pv[i] = std::clamp(pv[i] + uy * spread, -25.0f, 25.0f);
                                }
                                if (r_xy >= 0.18f && fz <= 0.86f) {
                                    const float rim = std::clamp((r_xy - 0.18f) / 0.18f, 0.0f, 1.0f);
                                    pw[i] = std::clamp(pw[i] - dt * 6.5f * rim * act, -25.0f, 25.0f);
                                }
                                if (r_xy >= 0.20f && fz <= 0.64f) {
                                    const float under = dt * 2.2f * act;
                                    pu[i] = std::clamp(pu[i] - ux * under, -25.0f, 25.0f);
                                    pv[i] = std::clamp(pv[i] - uy * under, -25.0f, 25.0f);
                                }
                            }
                            if (r_xy < 0.34f && fz <= 0.85f && pd[i] > 0.25f) {
                                const float core_w = std::clamp(1.0f - r_xy / 0.34f, 0.0f, 1.0f);
                                const float target_cap_t = kAmbientTemp + 1950.0f * core_w * std::min(1.0f, pd[i] * 0.65f);
                                if (pt[i] < target_cap_t) pt[i] = pt[i] + cap_heat_blend * (target_cap_t - pt[i]);
                                const float cap_f = 1.45f * core_w * std::min(1.0f, pd[i] * 0.75f);
                                if (pfl[i] < cap_f) pfl[i] = cap_f;
                            }
                        }
                    }
                }
            }
        }
    }

    void vorticity_confinement(const SolverParams& p, float dt) {
        if (p.vorticity <= 1e-5f) return;
        const float refl_boost = 1.0f + 0.35f * std::max(0.0f, p.advection_reflection - 0.25f);
        const float safe_dx = std::max(p.dx, 1e-3f);
        const float inv2dx = 0.5f / safe_dx;
        const float eps_dt = p.vorticity * refl_boost * safe_dx * dt;
        const size_t sx_str = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy_str = static_cast<size_t>(nz);

        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const float* __restrict pt = temp.ptr;
        float* __restrict pd0 = density0.ptr;
        float* __restrict pf0 = fuel0.ptr;
        float* __restrict pt0 = temp0.ptr;
        float* __restrict pcx = curl_x.ptr;
        float* __restrict pcy = curl_y.ptr;
        float* __restrict pcz = curl_z.ptr;
        float* __restrict pcm = curl_mag.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const float baro_mul = std::clamp(p.baroclinic_strength, 0.0f, 4.0f);
        const float baro_k = baro_mul * 0.00055f * (0.4f + 0.12f * std::max(0.0f, p.buoyancy)) * (dt * 28.0f);
        const float stretch_k =
            std::clamp(0.14f + 0.12f * baro_mul + 0.18f * std::max(0.0f, p.advection_reflection), 0.0f, 0.45f) * dt;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx_str + static_cast<size_t>(y) * sy_str;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            pcx[i] = pcy[i] = pcz[i] = pcm[i] = 0.0f;
                            continue;
                        }
                        const float tc = pt[i], uc = pu[i], vc = pv[i], wc = pw[i];
                        const float txp = ps[i + sx_str] ? tc : pt[i + sx_str];
                        const float txm = ps[i - sx_str] ? tc : pt[i - sx_str];
                        const float typ = ps[i + sy_str] ? tc : pt[i + sy_str];
                        const float tym = ps[i - sy_str] ? tc : pt[i - sy_str];
                        const float uyp = ps[i + sy_str] ? uc : pu[i + sy_str];
                        const float uym = ps[i - sy_str] ? uc : pu[i - sy_str];
                        const float uzp = ps[i + 1] ? uc : pu[i + 1];
                        const float uzm = ps[i - 1] ? uc : pu[i - 1];
                        const float vxp = ps[i + sx_str] ? vc : pv[i + sx_str];
                        const float vxm = ps[i - sx_str] ? vc : pv[i - sx_str];
                        const float vzp = ps[i + 1] ? vc : pv[i + 1];
                        const float vzm = ps[i - 1] ? vc : pv[i - 1];
                        const float wxp = ps[i + sx_str] ? wc : pw[i + sx_str];
                        const float wxm = ps[i - sx_str] ? wc : pw[i - sx_str];
                        const float wyp = ps[i + sy_str] ? wc : pw[i + sy_str];
                        const float wym = ps[i - sy_str] ? wc : pw[i - sy_str];

                        const float bt_x = (typ - tym) * inv2dx * baro_k;
                        const float bt_y = -(txp - txm) * inv2dx * baro_k;
                        const float cx = ((wyp - wym) - (vzp - vzm)) * inv2dx + bt_x;
                        const float cy = ((uzp - uzm) - (wxp - wxm)) * inv2dx + bt_y;
                        const float cz = ((vxp - vxm) - (uyp - uym)) * inv2dx;
                        pcx[i] = cx;
                        pcy[i] = cy;
                        pcz[i] = cz;
                        pcm[i] = std::sqrt(cx * cx + cy * cy + cz * cz);
                    }
                }
            }
        }

        // Compute confinement + Covector vortex stretching (w . grad)u into temp buffers race-free
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx_str + static_cast<size_t>(y) * sy_str;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            pd0[i] = pf0[i] = pt0[i] = 0.0f;
                            continue;
                        }
                        const float mc = pcm[i];
                        const float gx = ((ps[i + sx_str] ? mc : pcm[i + sx_str]) - (ps[i - sx_str] ? mc : pcm[i - sx_str])) * inv2dx;
                        const float gy = ((ps[i + sy_str] ? mc : pcm[i + sy_str]) - (ps[i - sy_str] ? mc : pcm[i - sy_str])) * inv2dx;
                        const float gz = ((ps[i + 1] ? mc : pcm[i + 1]) - (ps[i - 1] ? mc : pcm[i - 1])) * inv2dx;
                        const float invl = 1.0f / (std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-5f);
                        const float Nx = gx * invl;
                        const float Ny = gy * invl;
                        const float Nz = gz * invl;
                        const float wx_v = pcx[i], wy_v = pcy[i], wz_v = pcz[i];
                        const float uc = pu[i], vc = pv[i], wc = pw[i];
                        const float st_x = (((ps[i + sx_str] ? uc : pu[i + sx_str]) - (ps[i - sx_str] ? uc : pu[i - sx_str])) * wx_v +
                                            ((ps[i + sy_str] ? uc : pu[i + sy_str]) - (ps[i - sy_str] ? uc : pu[i - sy_str])) * wy_v +
                                            ((ps[i + 1] ? uc : pu[i + 1]) - (ps[i - 1] ? uc : pu[i - 1])) * wz_v) * inv2dx * stretch_k;
                        const float st_y = (((ps[i + sx_str] ? vc : pv[i + sx_str]) - (ps[i - sx_str] ? vc : pv[i - sx_str])) * wx_v +
                                            ((ps[i + sy_str] ? vc : pv[i + sy_str]) - (ps[i - sy_str] ? vc : pv[i - sy_str])) * wy_v +
                                            ((ps[i + 1] ? vc : pv[i + 1]) - (ps[i - 1] ? vc : pv[i - 1])) * wz_v) * inv2dx * stretch_k;
                        const float st_z = (((ps[i + sx_str] ? wc : pw[i + sx_str]) - (ps[i - sx_str] ? wc : pw[i - sx_str])) * wx_v +
                                            ((ps[i + sy_str] ? wc : pw[i + sy_str]) - (ps[i - sy_str] ? wc : pw[i - sy_str])) * wy_v +
                                            ((ps[i + 1] ? wc : pw[i + 1]) - (ps[i - 1] ? wc : pw[i - 1])) * wz_v) * inv2dx * stretch_k;
                        pd0[i] = std::clamp(eps_dt * (Ny * wz_v - Nz * wy_v) + st_x, -6.0f, 6.0f);
                        pf0[i] = std::clamp(eps_dt * (Nz * wx_v - Nx * wz_v) + st_y, -6.0f, 6.0f);
                        pt0[i] = std::clamp(eps_dt * (Nx * wy_v - Ny * wx_v) + st_z, -6.0f, 6.0f);
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx_str + static_cast<size_t>(y) * sy_str;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) continue;
                        u.ptr[i] = std::clamp(u.ptr[i] + pd0[i], -25.0f, 25.0f);
                        v.ptr[i] = std::clamp(v.ptr[i] + pf0[i], -25.0f, 25.0f);
                        w.ptr[i] = std::clamp(w.ptr[i] + pt0[i], -25.0f, 25.0f);
                    }
                }
            }
        }
    }

    // Energy-gated Wavelet band-pass curl turbulence: injects crisp fine eddies strictly into high-shear plumes
    void apply_wavelet_turbulence(const SolverParams& p, float dt) {
        if (p.wavelet_detail <= 1e-4f) return;
        const float wav_str = std::clamp(p.wavelet_detail, 0.0f, 4.0f) * dt * 1.15f;
        const float curl_mul = (p.flame_curl_detail > 0.05f) ? std::clamp(p.flame_curl_detail, 0.1f, 4.0f) : 1.0f;
        const float f1 = std::min(0.28f, 0.105f * std::clamp(p.wind_noise_scale, 0.15f, 8.0f) * curl_mul);
        const float f2 = std::min(0.42f, f1 * 2.05f);
        const float ph = static_cast<float>(p.frame_index) * 0.13f;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict pd = density.ptr;
        const float* __restrict pfl = flame.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict pu = u.ptr;
        float* __restrict pv = v.ptr;
        float* __restrict pw = w.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

        // Copy velocity into scratch before in-place injection
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int bx, by, bz;
            tile_coords(active_tile_list[idx_t], bx, by, bz);
            const int rx0 = bx * 8, ry0 = by * 8, rz0 = bz * 8;
            for (int x = rx0; x < rx0 + 8; ++x) {
                for (int y = ry0; y < ry0 + 8; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(rz0);
                    std::memcpy(u0.ptr + off, pu + off, 8 * sizeof(float));
                    std::memcpy(v0.ptr + off, pv + off, 8 * sizeof(float));
                    std::memcpy(w0.ptr + off, pw + off, 8 * sizeof(float));
                }
            }
        }

        const float* __restrict ru = u0.ptr;
        const float* __restrict rv = v0.ptr;
        const float* __restrict rw = w0.ptr;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) continue;
                        const float act = std::min(1.0f, pd[i] + pfl[i]);
                        if (act < 0.02f) continue;

                        const float uc = ru[i], vc = rv[i], wc = rw[i];
                        const float avg_u = ((ps[i - sx] ? uc : ru[i - sx]) + (ps[i + sx] ? uc : ru[i + sx]) +
                                             (ps[i - sy] ? uc : ru[i - sy]) + (ps[i + sy] ? uc : ru[i + sy]) +
                                             (ps[i - 1] ? uc : ru[i - 1]) + (ps[i + 1] ? uc : ru[i + 1])) * (1.0f / 6.0f);
                        const float avg_v = ((ps[i - sx] ? vc : rv[i - sx]) + (ps[i + sx] ? vc : rv[i + sx]) +
                                             (ps[i - sy] ? vc : rv[i - sy]) + (ps[i + sy] ? vc : rv[i + sy]) +
                                             (ps[i - 1] ? vc : rv[i - 1]) + (ps[i + 1] ? vc : rv[i + 1])) * (1.0f / 6.0f);
                        const float avg_w = ((ps[i - sx] ? wc : rw[i - sx]) + (ps[i + sx] ? wc : rw[i + sx]) +
                                             (ps[i - sy] ? wc : rw[i - sy]) + (ps[i + sy] ? wc : rw[i + sy]) +
                                             (ps[i - 1] ? wc : rw[i - 1]) + (ps[i + 1] ? wc : rw[i + 1])) * (1.0f / 6.0f);
                        const float e_hp = std::fabs(uc - avg_u) + std::fabs(vc - avg_v) + std::fabs(wc - avg_w);
                        const float amp = wav_str * act * std::min(1.8f, 0.25f + e_hp * 2.2f);

                        const float x1c = static_cast<float>(origin_x + x) * f1 + ph;
                        const float y1c = static_cast<float>(origin_y + y) * f1 - ph * 0.8f;
                        const float z1c = static_cast<float>(origin_z + z) * f1 - ph * 1.3f;
                        const float ax = fast_tri_d(y1c + z1c * 1.41f);
                        const float ay = fast_tri_d(z1c + x1c * 1.33f);
                        const float az = fast_tri_d(x1c + y1c * 1.27f);
                        float wx_f = 1.27f * az - ay;
                        float wy_f = 1.41f * ax - az;
                        float wz_f = 1.33f * ay - ax;

                        const float x2c = static_cast<float>(origin_x + x) * f2 - ph * 1.7f;
                        const float y2c = static_cast<float>(origin_y + y) * f2 + ph * 1.4f;
                        const float z2c = static_cast<float>(origin_z + z) * f2 - ph * 2.2f;
                        const float bx_p = fast_tri_d(y2c + z2c * 1.53f);
                        const float by_p = fast_tri_d(z2c + x2c * 1.61f);
                        const float bz_p = fast_tri_d(x2c + y2c * 1.49f);
                        wx_f += 0.45f * (1.49f * bz_p - by_p);
                        wy_f += 0.45f * (1.53f * bx_p - bz_p);
                        wz_f += 0.45f * (1.61f * by_p - bx_p);

                        pu[i] = std::clamp(pu[i] + amp * wx_f, -25.0f, 25.0f);
                        pv[i] = std::clamp(pv[i] + amp * wy_f, -25.0f, 25.0f);
                        pw[i] = std::clamp(pw[i] + amp * wz_f, -25.0f, 25.0f);
                    }
                }
            }
        }
    }

    static void rb_smooth_dense_serial(MultigridLevel& lvl, float h, int sweeps, bool no_solid, SimdTier tier) noexcept {
        const int lx = lvl.nx, ly = lvl.ny, lz = lvl.nz;
        const size_t sx = static_cast<size_t>(ly) * static_cast<size_t>(lz);
        const size_t sy = static_cast<size_t>(lz);
        const float h2 = h * h;
        float* __restrict p = lvl.p.ptr;
        const float* __restrict rhs = lvl.rhs.ptr;
        const uint8_t* __restrict s = lvl.solid.data();
        [[maybe_unused]] constexpr float kInv6 = 1.0f / 6.0f;

        for (int sw = 0; sw < sweeps; ++sw) {
            for (int color = 0; color < 2; ++color) {
                for (int x = 1; x < lx - 1; ++x) {
                    for (int y = 1; y < ly - 1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        if (no_solid) {
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                rb_smooth_row_no_solid_avx512(p, rhs, row, 1, lz - 1, sx, sy, x + y, color, h2);
                                continue;
                            }
#else
                            (void)tier;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            rb_smooth_row_no_solid_avx2(p, rhs, row, 1, lz - 1, sx, sy, x + y, color, h2);
#else
                            const int z0 = 1 + (((x + y + 1) & 1) ^ color);
                            for (int z = z0; z < lz - 1; z += 2) {
                                const size_t i = row + static_cast<size_t>(z);
                                p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
                            }
#endif
                        } else {
                            const int z0 = 1 + (((x + y + 1) & 1) ^ color);
                            for (int z = z0; z < lz - 1; z += 2) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s[i]) {
                                    p[i] = 0.0f;
                                    continue;
                                }
                                const int cnt = 6 - (s[i - sx] != 0) - (s[i + sx] != 0) -
                                                (s[i - sy] != 0) - (s[i + sy] != 0) -
                                                (s[i - 1] != 0) - (s[i + 1] != 0);
                                if (cnt <= 0) continue;
                                const float sum_n = p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1];
                                p[i] = (sum_n + h2 * rhs[i]) / static_cast<float>(cnt);
                            }
                        }
                    }
                }
            }
        }
    }

    static void rb_smooth_dense(MultigridLevel& lvl, float h, int sweeps, bool no_solid = false) {
        const int lx = lvl.nx, ly = lvl.ny, lz = lvl.nz;
        const size_t sx = static_cast<size_t>(ly) * static_cast<size_t>(lz);
        const size_t sy = static_cast<size_t>(lz);
        const float h2 = h * h;
        float* __restrict p = lvl.p.ptr;
        const float* __restrict rhs = lvl.rhs.ptr;
        const uint8_t* __restrict s = lvl.solid.data();
        const SimdTier tier = active_simd_tier();
        [[maybe_unused]] constexpr float kInv6 = 1.0f / 6.0f;

#if defined(_OPENMP)
        #pragma omp parallel if (lvl.n > 8192)
#endif
        for (int sw = 0; sw < sweeps; ++sw) {
            for (int color = 0; color < 2; ++color) {
#if defined(_OPENMP)
                #pragma omp for collapse(2) schedule(static)
#endif
                for (int x = 1; x < lx - 1; ++x) {
                    for (int y = 1; y < ly - 1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        if (no_solid) {
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                rb_smooth_row_no_solid_avx512(p, rhs, row, 1, lz - 1, sx, sy, x + y, color, h2);
                                continue;
                            }
#else
                            (void)tier;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            rb_smooth_row_no_solid_avx2(p, rhs, row, 1, lz - 1, sx, sy, x + y, color, h2);
#else
                            const int z0 = 1 + (((x + y + 1) & 1) ^ color);
                            for (int z = z0; z < lz - 1; z += 2) {
                                const size_t i = row + static_cast<size_t>(z);
                                p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
                            }
#endif
                        } else {
                            const int z0 = 1 + (((x + y + 1) & 1) ^ color);
                            for (int z = z0; z < lz - 1; z += 2) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s[i]) {
                                    p[i] = 0.0f;
                                    continue;
                                }
                                const int cnt = 6 - (s[i - sx] != 0) - (s[i + sx] != 0) -
                                                (s[i - sy] != 0) - (s[i + sy] != 0) -
                                                (s[i - 1] != 0) - (s[i + 1] != 0);
                                if (cnt <= 0) continue;
                                const float sum_n = p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1];
                                p[i] = (sum_n + h2 * rhs[i]) / static_cast<float>(cnt);
                            }
                        }
                    }
                }
            }
        }
    }

    // Must be called from inside an active OpenMP parallel region.
    void rb_smooth_level0_sparse_in_omp(float h, int sweeps, bool no_solid, SimdTier tier) noexcept {
        MultigridLevel& lvl = mg[0];
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float h2 = h * h;
        float* __restrict p = lvl.p.ptr;
        const float* __restrict rhs = lvl.rhs.ptr;
        const uint8_t* __restrict s = lvl.solid.data();
        const uint8_t* __restrict ths = tile_has_solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());
        [[maybe_unused]] constexpr float kInv6 = 1.0f / 6.0f;

        for (int sw = 0; sw < sweeps; ++sw) {
            for (int color = 0; color < 2; ++color) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                    const int tid = active_tile_list[idx_t];
                    int x0, y0, z0, x1, y1, z1;
                    tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
                    if (no_solid || !ths[tid]) {
                        for (int x = x0; x < x1; ++x) {
                            for (int y = y0; y < y1; ++y) {
                                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
#if PG_HAS_AVX512_DISPATCH
                                if (tier == SimdTier::AVX512_FMA) {
                                    rb_smooth_row_no_solid_avx512(p, rhs, row, z0, z1, sx, sy, x + y, color, h2);
                                    continue;
                                }
#else
                                (void)tier;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                                rb_smooth_row_no_solid_avx2(p, rhs, row, z0, z1, sx, sy, x + y, color, h2);
#else
                                const int z_start = z0 + (((x + y + z0) & 1) ^ color);
                                for (int z = z_start; z < z1; z += 2) {
                                    const size_t i = row + static_cast<size_t>(z);
                                    p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] +
                                            p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
                                }
#endif
                            }
                        }
                    } else {
                        for (int x = x0; x < x1; ++x) {
                            for (int y = y0; y < y1; ++y) {
                                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                                const int z_start = z0 + (((x + y + z0) & 1) ^ color);
                                for (int z = z_start; z < z1; z += 2) {
                                    const size_t i = row + static_cast<size_t>(z);
                                    if (s[i]) {
                                        p[i] = 0.0f;
                                        continue;
                                    }
                                    const int cnt = 6 - (s[i - sx] != 0) - (s[i + sx] != 0) -
                                                    (s[i - sy] != 0) - (s[i + sy] != 0) -
                                                    (s[i - 1] != 0) - (s[i + 1] != 0);
                                    if (cnt <= 0) continue;
                                    const float sum_n = p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1];
                                    p[i] = (sum_n + h2 * rhs[i]) / static_cast<float>(cnt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Must be called from inside an active OpenMP parallel region.
    void rb_smooth_level1_sparse_in_omp(float h, int sweeps, bool no_solid) noexcept {
        MultigridLevel& lvl = mg[1];
        const size_t sx = static_cast<size_t>(lvl.ny) * static_cast<size_t>(lvl.nz);
        const size_t sy = static_cast<size_t>(lvl.nz);
        const float h2 = h * h;
        float* __restrict p = lvl.p.ptr;
        const float* __restrict rhs = lvl.rhs.ptr;
        const uint8_t* __restrict s = lvl.solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());
        constexpr float kInv6 = 1.0f / 6.0f;

        for (int sw = 0; sw < sweeps; ++sw) {
            for (int color = 0; color < 2; ++color) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                    int bx, by, bz;
                    tile_coords(active_tile_list[idx_t], bx, by, bz);
                    const int cx0 = std::max(1, bx * 4), cx1 = std::min(lvl.nx - 1, (bx + 1) * 4);
                    const int cy0 = std::max(1, by * 4), cy1 = std::min(lvl.ny - 1, (by + 1) * 4);
                    const int cz0 = std::max(1, bz * 4), cz1 = std::min(lvl.nz - 1, (bz + 1) * 4);
                    if (no_solid) {
                        for (int x = cx0; x < cx1; ++x) {
                            for (int y = cy0; y < cy1; ++y) {
                                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                                const int z_start = cz0 + (((x + y + cz0) & 1) ^ color);
                                for (int z = z_start; z < cz1; z += 2) {
                                    const size_t i = row + static_cast<size_t>(z);
                                    p[i] = (p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] +
                                            p[i - 1] + p[i + 1] + h2 * rhs[i]) * kInv6;
                                }
                            }
                        }
                    } else {
                        for (int x = cx0; x < cx1; ++x) {
                            for (int y = cy0; y < cy1; ++y) {
                                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                                const int z_start = cz0 + (((x + y + cz0) & 1) ^ color);
                                for (int z = z_start; z < cz1; z += 2) {
                                    const size_t i = row + static_cast<size_t>(z);
                                    if (s[i]) {
                                        p[i] = 0.0f;
                                        continue;
                                    }
                                    const int cnt = 6 - (s[i - sx] != 0) - (s[i + sx] != 0) -
                                                    (s[i - sy] != 0) - (s[i + sy] != 0) -
                                                    (s[i - 1] != 0) - (s[i + 1] != 0);
                                    if (cnt <= 0) continue;
                                    const float sum_n = p[i - sx] + p[i + sx] + p[i - sy] + p[i + sy] + p[i - 1] + p[i + 1];
                                    p[i] = (sum_n + h2 * rhs[i]) / static_cast<float>(cnt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static void restrict_solid_level(const MultigridLevel& fine, MultigridLevel& coarse) {
        std::fill(coarse.solid.begin(), coarse.solid.end(), 0);
        const int cx = coarse.nx, cy = coarse.ny, cz = coarse.nz;
        const uint8_t* __restrict fs = fine.solid.data();
        uint8_t* __restrict cs = coarse.solid.data();
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (coarse.n > 4096)
#endif
        for (int x = 1; x < cx - 1; ++x) {
            for (int y = 1; y < cy - 1; ++y) {
                for (int z = 1; z < cz - 1; ++z) {
                    const int x0 = x * 2, y0 = y * 2, z0 = z * 2;
                    bool any_fluid = false;
                    for (int dx_i = 0; dx_i < 2 && !any_fluid; ++dx_i) {
                        for (int dy_i = 0; dy_i < 2 && !any_fluid; ++dy_i) {
                            for (int dz_i = 0; dz_i < 2; ++dz_i) {
                                if (!fs[fine.idx(x0 + dx_i, y0 + dy_i, z0 + dz_i)]) {
                                    any_fluid = true;
                                    break;
                                }
                            }
                        }
                    }
                    cs[coarse.idx(x, y, z)] = any_fluid ? 0 : 1;
                }
            }
        }
    }

    void rebuild_tile_solid_flags(bool no_solid) {
        if (no_solid) {
            std::fill(tile_has_solid.begin(), tile_has_solid.end(), 0);
            return;
        }
        const uint8_t* __restrict s0 = mg[0].solid.data();
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 8) if (ntiles > 32)
#endif
        for (int t = 0; t < ntiles; ++t) {
            int bx, by, bz;
            tile_coords(t, bx, by, bz);
            const int x0 = std::max(0, bx * 8 - 1), x1 = std::min(nx, (bx + 1) * 8 + 1);
            const int y0 = std::max(0, by * 8 - 1), y1 = std::min(ny, (by + 1) * 8 + 1);
            const int z0 = std::max(0, bz * 8 - 1), z1 = std::min(nz, (bz + 1) * 8 + 1);
            uint8_t found = 0;
            for (int x = x0; x < x1 && !found; ++x) {
                for (int y = y0; y < y1 && !found; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        if (s0[row + static_cast<size_t>(z)]) {
                            found = 1;
                            break;
                        }
                    }
                }
            }
            tile_has_solid[t] = found;
        }
    }

    void ensure_coarse_solids(bool no_solid) {
        if (!mg_coarse_solid_dirty) return;
        if (no_solid) {
            std::fill(mg[1].solid.begin(), mg[1].solid.end(), 0);
            std::fill(mg[2].solid.begin(), mg[2].solid.end(), 0);
        } else {
            restrict_solid_level(mg[0], mg[1]);
            restrict_solid_level(mg[1], mg[2]);
        }
        rebuild_tile_solid_flags(no_solid);
        mg_coarse_solid_dirty = false;
    }

    static void compute_residual_and_restrict(MultigridLevel& fine, MultigridLevel& coarse, float h_fine, bool no_solid = false) {
        const int fx = fine.nx, fy = fine.ny, fz = fine.nz;
        const int cx = coarse.nx, cy = coarse.ny, cz = coarse.nz;
        const size_t fsx = static_cast<size_t>(fy) * static_cast<size_t>(fz);
        const size_t fsy = static_cast<size_t>(fz);
        const float inv_h2 = 1.0f / (h_fine * h_fine);
        const SimdTier tier = active_simd_tier();

        const float* __restrict fp = fine.p.ptr;
        const float* __restrict frhs = fine.rhs.ptr;
        float* __restrict fres = fine.res.ptr;
        const uint8_t* __restrict fs = fine.solid.data();
        float* __restrict crhs = coarse.rhs.ptr;

#if defined(_OPENMP)
        #pragma omp parallel if (fine.n > 8192)
        {
        #pragma omp for collapse(2) schedule(static)
#endif
        for (int x = 1; x < fx - 1; ++x) {
            for (int y = 1; y < fy - 1; ++y) {
                const size_t row = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                if (no_solid) {
#if PG_HAS_AVX512_DISPATCH
                    if (tier == SimdTier::AVX512_FMA) {
                        residual_row_no_solid_avx512(fp, frhs, fres, row, 1, fz - 1, fsx, fsy, inv_h2);
                        continue;
                    }
#else
                    (void)tier;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                    residual_row_no_solid_avx2(fp, frhs, fres, row, 1, fz - 1, fsx, fsy, inv_h2);
#else
                    for (int z = 1; z < fz - 1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                        fres[i] = frhs[i] - (6.0f * fp[i] - sum_n) * inv_h2;
                    }
#endif
                } else {
                    for (int z = 1; z < fz - 1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (fs[i]) {
                            fres[i] = 0.0f;
                            continue;
                        }
                        const int cnt = 6 - (fs[i - fsx] != 0) - (fs[i + fsx] != 0) -
                                        (fs[i - fsy] != 0) - (fs[i + fsy] != 0) -
                                        (fs[i - 1] != 0) - (fs[i + 1] != 0);
                        if (cnt <= 0) {
                            fres[i] = 0.0f;
                            continue;
                        }
                        const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                        const float lhs = (static_cast<float>(cnt) * fp[i] - sum_n) * inv_h2;
                        fres[i] = frhs[i] - lhs;
                    }
                }
            }
        }
#if defined(_OPENMP)
        #pragma omp single
        {
#endif
        std::memset(coarse.p.ptr, 0, coarse.n * sizeof(float));
        std::memset(coarse.rhs.ptr, 0, coarse.n * sizeof(float));
#if defined(_OPENMP)
        }
        #pragma omp for collapse(2) schedule(static)
#endif
        for (int x = 1; x < cx - 1; ++x) {
            for (int y = 1; y < cy - 1; ++y) {
                for (int z = 1; z < cz - 1; ++z) {
                    const int x0 = x * 2, y0 = y * 2, z0 = z * 2;
                    const size_t ci = coarse.idx(x, y, z);
                    if (no_solid) {
                        const size_t f00 = fine.idx(x0, y0, z0);
                        crhs[ci] = (fres[f00] + fres[f00 + 1] + fres[f00 + fsy] + fres[f00 + fsy + 1] +
                                    fres[f00 + fsx] + fres[f00 + fsx + 1] + fres[f00 + fsx + fsy] +
                                    fres[f00 + fsx + fsy + 1]) * 0.125f;
                    } else {
                        float sum = 0.0f;
                        int fl_cnt = 0;
                        for (int dx_i = 0; dx_i < 2; ++dx_i) {
                            for (int dy_i = 0; dy_i < 2; ++dy_i) {
                                for (int dz_i = 0; dz_i < 2; ++dz_i) {
                                    const size_t fi = fine.idx(x0 + dx_i, y0 + dy_i, z0 + dz_i);
                                    if (!fs[fi]) {
                                        sum += fres[fi];
                                        ++fl_cnt;
                                    }
                                }
                            }
                        }
                        crhs[ci] = (fl_cnt > 0) ? (sum / static_cast<float>(fl_cnt)) : 0.0f;
                    }
                }
            }
        }
#if defined(_OPENMP)
        }
#endif
    }

    // Must be called from inside an active OpenMP parallel region.
    void compute_residual_and_restrict_level0_sparse_in_omp(float h_fine, bool no_solid, SimdTier tier) noexcept {
        MultigridLevel& fine = mg[0];
        MultigridLevel& coarse = mg[1];
        const size_t fsx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t fsy = static_cast<size_t>(nz);
        const float inv_h2 = 1.0f / (h_fine * h_fine);
        const float* __restrict fp = fine.p.ptr;
        const float* __restrict frhs = fine.rhs.ptr;
        float* __restrict fres = fine.res.ptr;
        const uint8_t* __restrict fs = fine.solid.data();
        const uint8_t* __restrict ths = tile_has_solid.data();
        float* __restrict crhs = coarse.rhs.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp single nowait
        { std::memset(coarse.p.ptr, 0, coarse.n * sizeof(float)); }
        #pragma omp single nowait
        { std::memset(coarse.rhs.ptr, 0, coarse.n * sizeof(float)); }
        #pragma omp for schedule(static)
#else
        std::memset(coarse.p.ptr, 0, coarse.n * sizeof(float));
        std::memset(coarse.rhs.ptr, 0, coarse.n * sizeof(float));
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            const int tid = active_tile_list[idx_t];
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
            if (no_solid || !ths[tid]) {
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
#if PG_HAS_AVX512_DISPATCH
                        if (tier == SimdTier::AVX512_FMA) {
                            residual_row_no_solid_avx512(fp, frhs, fres, row, z0, z1, fsx, fsy, inv_h2);
                            continue;
                        }
#else
                        (void)tier;
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        residual_row_no_solid_avx2(fp, frhs, fres, row, z0, z1, fsx, fsy, inv_h2);
#else
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                            fres[i] = frhs[i] - (6.0f * fp[i] - sum_n) * inv_h2;
                        }
#endif
                    }
                }
            } else {
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (fs[i]) {
                                fres[i] = 0.0f;
                                continue;
                            }
                            const int cnt = 6 - (fs[i - fsx] != 0) - (fs[i + fsx] != 0) -
                                            (fs[i - fsy] != 0) - (fs[i + fsy] != 0) -
                                            (fs[i - 1] != 0) - (fs[i + 1] != 0);
                            if (cnt <= 0) {
                                fres[i] = 0.0f;
                                continue;
                            }
                            const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                            fres[i] = frhs[i] - (static_cast<float>(cnt) * fp[i] - sum_n) * inv_h2;
                        }
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            const int tid = active_tile_list[idx_t];
            int bx, by, bz;
            tile_coords(tid, bx, by, bz);
            const int cx0 = std::max(1, bx * 4), cx1 = std::min(coarse.nx - 1, (bx + 1) * 4);
            const int cy0 = std::max(1, by * 4), cy1 = std::min(coarse.ny - 1, (by + 1) * 4);
            const int cz0 = std::max(1, bz * 4), cz1 = std::min(coarse.nz - 1, (bz + 1) * 4);
            const bool tile_clear = no_solid || !ths[tid];
            for (int cx = cx0; cx < cx1; ++cx) {
                for (int cy = cy0; cy < cy1; ++cy) {
                    for (int cz = cz0; cz < cz1; ++cz) {
                        const int fx0 = cx * 2, fy0 = cy * 2, fz0 = cz * 2;
                        const size_t ci = coarse.idx(cx, cy, cz);
                        if (tile_clear) {
                            const size_t f00 = fine.idx(fx0, fy0, fz0);
                            crhs[ci] = (fres[f00] + fres[f00 + 1] + fres[f00 + fsy] + fres[f00 + fsy + 1] +
                                        fres[f00 + fsx] + fres[f00 + fsx + 1] + fres[f00 + fsx + fsy] +
                                        fres[f00 + fsx + fsy + 1]) * 0.125f;
                        } else {
                            float sum = 0.0f;
                            int fl_cnt = 0;
                            for (int dx_i = 0; dx_i < 2; ++dx_i) {
                                for (int dy_i = 0; dy_i < 2; ++dy_i) {
                                    for (int dz_i = 0; dz_i < 2; ++dz_i) {
                                        const size_t fi = fine.idx(fx0 + dx_i, fy0 + dy_i, fz0 + dz_i);
                                        if (!fs[fi]) {
                                            sum += fres[fi];
                                            ++fl_cnt;
                                        }
                                    }
                                }
                            }
                            crhs[ci] = (fl_cnt > 0) ? (sum / static_cast<float>(fl_cnt)) : 0.0f;
                        }
                    }
                }
            }
        }
    }

    // Must be called from inside an active OpenMP parallel region.
    void compute_residual_and_restrict_level1_to_2_sparse_in_omp(float h_fine, bool no_solid) noexcept {
        MultigridLevel& fine = mg[1];
        MultigridLevel& coarse = mg[2];
        const size_t fsx = static_cast<size_t>(fine.ny) * static_cast<size_t>(fine.nz);
        const size_t fsy = static_cast<size_t>(fine.nz);
        const float inv_h2 = 1.0f / (h_fine * h_fine);
        const float* __restrict fp = fine.p.ptr;
        const float* __restrict frhs = fine.rhs.ptr;
        float* __restrict fres = fine.res.ptr;
        const uint8_t* __restrict fs = fine.solid.data();
        float* __restrict crhs = coarse.rhs.ptr;
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp single nowait
        { std::memset(coarse.p.ptr, 0, coarse.n * sizeof(float)); }
        #pragma omp single nowait
        { std::memset(coarse.rhs.ptr, 0, coarse.n * sizeof(float)); }
        #pragma omp for schedule(static)
#else
        std::memset(coarse.p.ptr, 0, coarse.n * sizeof(float));
        std::memset(coarse.rhs.ptr, 0, coarse.n * sizeof(float));
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int bx, by, bz;
            tile_coords(active_tile_list[idx_t], bx, by, bz);
            const int fx0 = std::max(1, bx * 4), fx1 = std::min(fine.nx - 1, (bx + 1) * 4);
            const int fy0 = std::max(1, by * 4), fy1 = std::min(fine.ny - 1, (by + 1) * 4);
            const int fz0 = std::max(1, bz * 4), fz1 = std::min(fine.nz - 1, (bz + 1) * 4);
            if (no_solid) {
                for (int x = fx0; x < fx1; ++x) {
                    for (int y = fy0; y < fy1; ++y) {
                        const size_t row = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                        for (int z = fz0; z < fz1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                            fres[i] = frhs[i] - (6.0f * fp[i] - sum_n) * inv_h2;
                        }
                    }
                }
            } else {
                for (int x = fx0; x < fx1; ++x) {
                    for (int y = fy0; y < fy1; ++y) {
                        const size_t row = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                        for (int z = fz0; z < fz1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (fs[i]) {
                                fres[i] = 0.0f;
                                continue;
                            }
                            const int cnt = 6 - (fs[i - fsx] != 0) - (fs[i + fsx] != 0) -
                                            (fs[i - fsy] != 0) - (fs[i + fsy] != 0) -
                                            (fs[i - 1] != 0) - (fs[i + 1] != 0);
                            if (cnt <= 0) {
                                fres[i] = 0.0f;
                                continue;
                            }
                            const float sum_n = fp[i - fsx] + fp[i + fsx] + fp[i - fsy] + fp[i + fsy] + fp[i - 1] + fp[i + 1];
                            fres[i] = frhs[i] - (static_cast<float>(cnt) * fp[i] - sum_n) * inv_h2;
                        }
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int bx, by, bz;
            tile_coords(active_tile_list[idx_t], bx, by, bz);
            const int cx0 = std::max(1, bx * 2), cx1 = std::min(coarse.nx - 1, (bx + 1) * 2);
            const int cy0 = std::max(1, by * 2), cy1 = std::min(coarse.ny - 1, (by + 1) * 2);
            const int cz0 = std::max(1, bz * 2), cz1 = std::min(coarse.nz - 1, (bz + 1) * 2);
            for (int cx = cx0; cx < cx1; ++cx) {
                for (int cy = cy0; cy < cy1; ++cy) {
                    for (int cz = cz0; cz < cz1; ++cz) {
                        const int fx0 = cx * 2, fy0 = cy * 2, fz0 = cz * 2;
                        const size_t ci = coarse.idx(cx, cy, cz);
                        if (no_solid) {
                            const size_t f00 = fine.idx(fx0, fy0, fz0);
                            crhs[ci] = (fres[f00] + fres[f00 + 1] + fres[f00 + fsy] + fres[f00 + fsy + 1] +
                                        fres[f00 + fsx] + fres[f00 + fsx + 1] + fres[f00 + fsx + fsy] +
                                        fres[f00 + fsx + fsy + 1]) * 0.125f;
                        } else {
                            float sum = 0.0f;
                            int fl_cnt = 0;
                            for (int dx_i = 0; dx_i < 2; ++dx_i) {
                                for (int dy_i = 0; dy_i < 2; ++dy_i) {
                                    for (int dz_i = 0; dz_i < 2; ++dz_i) {
                                        const size_t fi = fine.idx(fx0 + dx_i, fy0 + dy_i, fz0 + dz_i);
                                        if (!fs[fi]) {
                                            sum += fres[fi];
                                            ++fl_cnt;
                                        }
                                    }
                                }
                            }
                            crhs[ci] = (fl_cnt > 0) ? (sum / static_cast<float>(fl_cnt)) : 0.0f;
                        }
                    }
                }
            }
        }
    }

    static void prolongate_and_correct_dense(const MultigridLevel& coarse, MultigridLevel& fine) {
        const int fx = fine.nx, fy = fine.ny, fz = fine.nz;
        const int cx_m = coarse.nx - 1, cy_m = coarse.ny - 1, cz_m = coarse.nz - 1;
        const float* __restrict cp = coarse.p.ptr;
        float* __restrict fp = fine.p.ptr;
        const uint8_t* __restrict fs = fine.solid.data();

#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (fine.n > 8192)
#endif
        for (int x = 1; x < fx - 1; ++x) {
            for (int y = 1; y < fy - 1; ++y) {
                const int cx = std::min(x >> 1, cx_m);
                const int cy = std::min(y >> 1, cy_m);
                const size_t frow = (static_cast<size_t>(x) * static_cast<size_t>(fy) + static_cast<size_t>(y)) *
                                    static_cast<size_t>(fz);
                for (int z = 1; z < fz - 1; ++z) {
                    const size_t fi = frow + static_cast<size_t>(z);
                    if (fs[fi]) continue;
                    const int cz = std::min(z >> 1, cz_m);
                    fp[fi] += cp[coarse.idx(cx, cy, cz)];
                }
            }
        }
    }

    // Must be called from inside an active OpenMP parallel region.
    void prolongate_and_correct_level2_to_1_sparse_in_omp(bool no_solid) noexcept {
        const MultigridLevel& coarse = mg[2];
        MultigridLevel& fine = mg[1];
        const int cx_m = coarse.nx - 1, cy_m = coarse.ny - 1, cz_m = coarse.nz - 1;
        const float* __restrict cp = coarse.p.ptr;
        float* __restrict fp = fine.p.ptr;
        const uint8_t* __restrict fs = fine.solid.data();
        const size_t fsx = static_cast<size_t>(fine.ny) * static_cast<size_t>(fine.nz);
        const size_t fsy = static_cast<size_t>(fine.nz);
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int bx, by, bz;
            tile_coords(active_tile_list[idx_t], bx, by, bz);
            const int fx0 = std::max(1, bx * 4), fx1 = std::min(fine.nx - 1, (bx + 1) * 4);
            const int fy0 = std::max(1, by * 4), fy1 = std::min(fine.ny - 1, (by + 1) * 4);
            const int fz0 = std::max(1, bz * 4), fz1 = std::min(fine.nz - 1, (bz + 1) * 4);
            for (int x = fx0; x < fx1; ++x) {
                const int cx = std::min(x >> 1, cx_m);
                for (int y = fy0; y < fy1; ++y) {
                    const int cy = std::min(y >> 1, cy_m);
                    const size_t frow = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                    for (int z = fz0; z < fz1; ++z) {
                        const size_t fi = frow + static_cast<size_t>(z);
                        if (!no_solid && fs[fi]) continue;
                        const int cz = std::min(z >> 1, cz_m);
                        fp[fi] += cp[coarse.idx(cx, cy, cz)];
                    }
                }
            }
        }
    }

    // Must be called from inside an active OpenMP parallel region.
    void prolongate_and_correct_level0_sparse_in_omp(bool no_solid) noexcept {
        const MultigridLevel& coarse = mg[1];
        const int cx_m = coarse.nx - 1, cy_m = coarse.ny - 1, cz_m = coarse.nz - 1;
        const float* __restrict cp = coarse.p.ptr;
        float* __restrict fp = mg[0].p.ptr;
        const uint8_t* __restrict fs = mg[0].solid.data();
        const uint8_t* __restrict ths = tile_has_solid.data();
        const size_t fsx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t fsy = static_cast<size_t>(nz);
        const int num_active = static_cast<int>(active_tile_list.size());

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            const int tid = active_tile_list[idx_t];
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
            const bool tile_clear = no_solid || !ths[tid];
            for (int x = x0; x < x1; ++x) {
                const int cx = std::min(x >> 1, cx_m);
                for (int y = y0; y < y1; ++y) {
                    const int cy = std::min(y >> 1, cy_m);
                    const size_t frow = static_cast<size_t>(x) * fsx + static_cast<size_t>(y) * fsy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t fi = frow + static_cast<size_t>(z);
                        if (!tile_clear && fs[fi]) continue;
                        const int cz = std::min(z >> 1, cz_m);
                        fp[fi] += cp[coarse.idx(cx, cy, cz)];
                    }
                }
            }
        }
    }

    void project_pressure_multigrid(const SolverParams& params, int v_cycles_override = -1) {
        const int num_active = static_cast<int>(active_tile_list.size());
        if (num_active == 0) {
            apply_domain_boundaries(params);
            return;
        }
        const float dx = std::max(params.dx, 1e-3f);
        const float inv_dx = 1.0f / dx;
        const float inv2dx = 0.5f * inv_dx;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);

        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const float* __restrict pexp = expansion.ptr;
        float* __restrict rhs0 = mg[0].rhs.ptr;
        float* __restrict p0 = mg[0].p.ptr;
        const uint8_t* __restrict s0 = mg[0].solid.data();
        const uint8_t* __restrict ths = tile_has_solid.data();
        float* __restrict out_u = u.ptr;
        float* __restrict out_v = v.ptr;
        float* __restrict out_w = w.ptr;

        const int v_cycles = (v_cycles_override > 0) ? v_cycles_override : std::clamp(params.pressure_iters, 1, 8);
        const bool is_sparse = (params.sparse_tiles != 0 && num_active < ntiles);
        const bool no_solid = !mg_has_any_solid;
        const SimdTier tier = active_simd_tier();
        ensure_coarse_solids(no_solid);

        if (is_sparse) {
            // Single fused OpenMP parallel region spans divergence, all V-cycles, and gradient projection
            // to eliminate ~20 thread sleep/wake barriers per frame under GOMP_SPINCOUNT=0.
#if defined(_OPENMP)
            #pragma omp parallel if (num_active > 16)
            {
            #pragma omp for schedule(static)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                const int tid = active_tile_list[idx_t];
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
                if (no_solid || !ths[tid]) {
                    for (int x = x0; x < x1; ++x) {
                        for (int y = y0; y < y1; ++y) {
                            const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                divergence_row_no_solid_avx512(pu, pv, pw, pexp, rhs0, p0, row, z0, z1, sx, sy, inv2dx);
                                continue;
                            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            divergence_row_no_solid_avx2(pu, pv, pw, pexp, rhs0, p0, row, z0, z1, sx, sy, inv2dx);
#else
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                const float div_u = ((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                                                     (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i];
                                rhs0[i] = -div_u;
                                p0[i] *= 0.72f;
                            }
#endif
                        }
                    }
                } else {
                    for (int x = x0; x < x1; ++x) {
                        for (int y = y0; y < y1; ++y) {
                            const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s0[i]) {
                                    rhs0[i] = 0.0f;
                                    p0[i] = 0.0f;
                                    continue;
                                }
                                const float div_u = ((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                                                     (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i];
                                rhs0[i] = -div_u;
                                p0[i] *= 0.72f;
                            }
                        }
                    }
                }
            }

            for (int vc = 0; vc < v_cycles; ++vc) {
                rb_smooth_level0_sparse_in_omp(dx, 2, no_solid, tier);
                compute_residual_and_restrict_level0_sparse_in_omp(dx, no_solid, tier);
                rb_smooth_level1_sparse_in_omp(dx * 2.0f, 2, no_solid);
                compute_residual_and_restrict_level1_to_2_sparse_in_omp(dx * 2.0f, no_solid);
#if defined(_OPENMP)
                #pragma omp single
                {
#endif
                rb_smooth_dense_serial(mg[2], dx * 4.0f, 6, no_solid, tier);
#if defined(_OPENMP)
                }
#endif
                prolongate_and_correct_level2_to_1_sparse_in_omp(no_solid);
                rb_smooth_level1_sparse_in_omp(dx * 2.0f, 2, no_solid);
                prolongate_and_correct_level0_sparse_in_omp(no_solid);
                rb_smooth_level0_sparse_in_omp(dx, 2, no_solid, tier);
            }

#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                const int tid = active_tile_list[idx_t];
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
                if (no_solid || !ths[tid]) {
                    for (int x = x0; x < x1; ++x) {
                        for (int y = y0; y < y1; ++y) {
                            const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                grad_proj_row_no_solid_avx512(out_u, out_v, out_w, p0, row, z0, z1, sx, sy, inv2dx);
                                continue;
                            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            grad_proj_row_no_solid_avx2(out_u, out_v, out_w, p0, row, z0, z1, sx, sy, inv2dx);
#else
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                out_u[i] = std::clamp(out_u[i] - (p0[i + sx] - p0[i - sx]) * inv2dx, -25.0f, 25.0f);
                                out_v[i] = std::clamp(out_v[i] - (p0[i + sy] - p0[i - sy]) * inv2dx, -25.0f, 25.0f);
                                out_w[i] = std::clamp(out_w[i] - (p0[i + 1] - p0[i - 1]) * inv2dx, -25.0f, 25.0f);
                            }
#endif
                        }
                    }
                } else {
                    for (int x = x0; x < x1; ++x) {
                        for (int y = y0; y < y1; ++y) {
                            const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s0[i]) continue;
                                const bool sx_p = (s0[i + sx] != 0), sx_m = (s0[i - sx] != 0);
                                const bool sy_p = (s0[i + sy] != 0), sy_m = (s0[i - sy] != 0);
                                const bool sz_p = (s0[i + 1] != 0), sz_m = (s0[i - 1] != 0);
                                const float dpx = (sx_p && sx_m) ? 0.0f
                                                : sx_p ? ((p0[i] - p0[i - sx]) * inv_dx)
                                                : sx_m ? ((p0[i + sx] - p0[i]) * inv_dx)
                                                       : ((p0[i + sx] - p0[i - sx]) * inv2dx);
                                const float dpy = (sy_p && sy_m) ? 0.0f
                                                : sy_p ? ((p0[i] - p0[i - sy]) * inv_dx)
                                                : sy_m ? ((p0[i + sy] - p0[i]) * inv_dx)
                                                       : ((p0[i + sy] - p0[i - sy]) * inv2dx);
                                const float dpz = (sz_p && sz_m) ? 0.0f
                                                : sz_p ? ((p0[i] - p0[i - 1]) * inv_dx)
                                                : sz_m ? ((p0[i + 1] - p0[i]) * inv_dx)
                                                       : ((p0[i + 1] - p0[i - 1]) * inv2dx);
                                out_u[i] = std::clamp(out_u[i] - dpx, -25.0f, 25.0f);
                                out_v[i] = std::clamp(out_v[i] - dpy, -25.0f, 25.0f);
                                out_w[i] = std::clamp(out_w[i] - dpz, -25.0f, 25.0f);
                            }
                        }
                    }
                }
            }
#if defined(_OPENMP)
            }
#endif
        } else {
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                const int tid = active_tile_list[idx_t];
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        if (no_solid || !ths[tid]) {
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                divergence_row_no_solid_avx512(pu, pv, pw, pexp, rhs0, p0, row, z0, z1, sx, sy, inv2dx);
                                continue;
                            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            divergence_row_no_solid_avx2(pu, pv, pw, pexp, rhs0, p0, row, z0, z1, sx, sy, inv2dx);
#else
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                rhs0[i] = -(((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                                             (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i]);
                                p0[i] *= 0.72f;
                            }
#endif
                        } else {
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s0[i]) { rhs0[i] = 0.0f; p0[i] = 0.0f; continue; }
                                rhs0[i] = -(((pu[i + sx] - pu[i - sx]) + (pv[i + sy] - pv[i - sy]) +
                                             (pw[i + 1] - pw[i - 1])) * inv2dx - pexp[i]);
                                p0[i] *= 0.72f;
                            }
                        }
                    }
                }
            }
            for (int vc = 0; vc < v_cycles; ++vc) {
                rb_smooth_dense(mg[0], dx, 2, no_solid);
                compute_residual_and_restrict(mg[0], mg[1], dx, no_solid);
                rb_smooth_dense(mg[1], dx * 2.0f, 2, no_solid);
                compute_residual_and_restrict(mg[1], mg[2], dx * 2.0f, no_solid);
                rb_smooth_dense(mg[2], dx * 4.0f, 8, no_solid);
                prolongate_and_correct_dense(mg[2], mg[1]);
                rb_smooth_dense(mg[1], dx * 2.0f, 2, no_solid);
                prolongate_and_correct_dense(mg[1], mg[0]);
                rb_smooth_dense(mg[0], dx, 2, no_solid);
            }
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                const int tid = active_tile_list[idx_t];
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(tid, x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        if (no_solid || !ths[tid]) {
#if PG_HAS_AVX512_DISPATCH
                            if (tier == SimdTier::AVX512_FMA) {
                                grad_proj_row_no_solid_avx512(out_u, out_v, out_w, p0, row, z0, z1, sx, sy, inv2dx);
                                continue;
                            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                            grad_proj_row_no_solid_avx2(out_u, out_v, out_w, p0, row, z0, z1, sx, sy, inv2dx);
#else
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                out_u[i] = std::clamp(out_u[i] - (p0[i + sx] - p0[i - sx]) * inv2dx, -25.0f, 25.0f);
                                out_v[i] = std::clamp(out_v[i] - (p0[i + sy] - p0[i - sy]) * inv2dx, -25.0f, 25.0f);
                                out_w[i] = std::clamp(out_w[i] - (p0[i + 1] - p0[i - 1]) * inv2dx, -25.0f, 25.0f);
                            }
#endif
                        } else {
                            for (int z = z0; z < z1; ++z) {
                                const size_t i = row + static_cast<size_t>(z);
                                if (s0[i]) continue;
                                const bool sx_p = (s0[i + sx] != 0), sx_m = (s0[i - sx] != 0);
                                const bool sy_p = (s0[i + sy] != 0), sy_m = (s0[i - sy] != 0);
                                const bool sz_p = (s0[i + 1] != 0), sz_m = (s0[i - 1] != 0);
                                const float dpx = (sx_p && sx_m) ? 0.0f
                                                : sx_p ? ((p0[i] - p0[i - sx]) * inv_dx)
                                                : sx_m ? ((p0[i + sx] - p0[i]) * inv_dx)
                                                       : ((p0[i + sx] - p0[i - sx]) * inv2dx);
                                const float dpy = (sy_p && sy_m) ? 0.0f
                                                : sy_p ? ((p0[i] - p0[i - sy]) * inv_dx)
                                                : sy_m ? ((p0[i + sy] - p0[i]) * inv_dx)
                                                       : ((p0[i + sy] - p0[i - sy]) * inv2dx);
                                const float dpz = (sz_p && sz_m) ? 0.0f
                                                : sz_p ? ((p0[i] - p0[i - 1]) * inv_dx)
                                                : sz_m ? ((p0[i + 1] - p0[i]) * inv_dx)
                                                       : ((p0[i + 1] - p0[i - 1]) * inv2dx);
                                out_u[i] = std::clamp(out_u[i] - dpx, -25.0f, 25.0f);
                                out_v[i] = std::clamp(out_v[i] - dpy, -25.0f, 25.0f);
                                out_w[i] = std::clamp(out_w[i] - dpz, -25.0f, 25.0f);
                            }
                        }
                    }
                }
            }
        }
        apply_domain_boundaries(params);
    }

    inline void trilinear_basis(float px, float py, float pz, size_t sx, size_t sy, size_t& out_i000,
                                float w_out[8]) const noexcept {
        const float max_x = std::max(0.0f, static_cast<float>(nx - 1) - 1e-4f);
        const float max_y = std::max(0.0f, static_cast<float>(ny - 1) - 1e-4f);
        const float max_z = std::max(0.0f, static_cast<float>(nz - 1) - 1e-4f);
        px = std::clamp(finite_or(px, 0.0f), 0.0f, max_x);
        py = std::clamp(finite_or(py, 0.0f), 0.0f, max_y);
        pz = std::clamp(finite_or(pz, 0.0f), 0.0f, max_z);
        const int x0 = std::clamp(static_cast<int>(px), 0, std::max(0, nx - 2));
        const int y0 = std::clamp(static_cast<int>(py), 0, std::max(0, ny - 2));
        const int z0 = std::clamp(static_cast<int>(pz), 0, std::max(0, nz - 2));
        const float tx_f = px - static_cast<float>(x0);
        const float ty_f = py - static_cast<float>(y0);
        const float tz_f = pz - static_cast<float>(z0);
        const float omx = 1.0f - tx_f;
        const float omy = 1.0f - ty_f;
        const float omz = 1.0f - tz_f;

        out_i000 = static_cast<size_t>(x0) * sx + static_cast<size_t>(y0) * sy + static_cast<size_t>(z0);
        const float w00 = omx * omy;
        const float w01 = omx * ty_f;
        const float w10 = tx_f * omy;
        const float w11 = tx_f * ty_f;
        w_out[0] = w00 * omz;
        w_out[1] = w00 * tz_f;
        w_out[2] = w01 * omz;
        w_out[3] = w01 * tz_f;
        w_out[4] = w10 * omz;
        w_out[5] = w10 * tz_f;
        w_out[6] = w11 * omz;
        w_out[7] = w11 * tz_f;
    }

    inline float gather_trilinear(const float* __restrict f, size_t i000, size_t sx, size_t sy,
                                  const float wt[8]) const noexcept {
        return wt[0] * f[i000] + wt[1] * f[i000 + 1] + wt[2] * f[i000 + sy] + wt[3] * f[i000 + sy + 1] +
               wt[4] * f[i000 + sx] + wt[5] * f[i000 + sx + 1] + wt[6] * f[i000 + sx + sy] +
               wt[7] * f[i000 + sx + sy + 1];
    }

    inline void gather_minmax(const float* __restrict f, size_t i000, size_t sx, size_t sy,
                              float& out_min, float& out_max) const noexcept {
        const float c0 = f[i000], c1 = f[i000 + 1], c2 = f[i000 + sy], c3 = f[i000 + sy + 1];
        const float c4 = f[i000 + sx], c5 = f[i000 + sx + 1], c6 = f[i000 + sx + sy], c7 = f[i000 + sx + sy + 1];
        out_min = std::min({c0, c1, c2, c3, c4, c5, c6, c7});
        out_max = std::max({c0, c1, c2, c3, c4, c5, c6, c7});
    }

    inline float compute_flame_value(const SolverParams& p, float tn, float fn) const noexcept {
        const float shrink = std::clamp(p.cooling_shrinkage, 0.0f, 1.0f);
        const float fl_cut = 560.0f + shrink * 320.0f;
        const float inv_fl_span = 1.0f / std::max(450.0f, 1400.0f - shrink * 240.0f);
        float fl_t = std::clamp((tn - fl_cut) * inv_fl_span, 0.0f, 2.0f);
        if (p.combustion_mode == 2) {
            fl_t = smoothstep_f(0.05f, 0.85f, fl_t) * 1.45f;
        } else {
            fl_t *= std::max(0.0f, 1.0f - shrink * 0.45f * std::max(0.0f, 1.0f - fl_t));
        }
        const float f_sharp =
            (p.flame_sharpness > 0.05f) ? std::clamp(p.flame_sharpness, 0.25f, 3.0f) : 1.0f;
        if (std::fabs(f_sharp - 1.0f) > 1e-3f && fl_t > 0.0f && fl_t < 1.0f) {
            fl_t = std::pow(fl_t, f_sharp);
        }
        const float fl_w = std::min(1.0f, 0.25f + 0.75f * fn);
        return fl_t * fl_w;
    }

    inline float compute_display_temp(const SolverParams& params, float tn, float fn, float fl) const noexcept {
        if (tn <= 330.0f) return 0.0f;
        if (params.premixed_blue > 1e-4f && fn > 0.24f && fl > 0.16f && tn > 880.0f) {
            const float zone = std::min(1.0f, (fn - 0.24f) * 2.2f) * std::min(1.0f, fl * 2.4f);
            return std::min(3950.0f, tn + std::clamp(params.premixed_blue, 0.0f, 2.0f) * 780.0f * zone);
        }
        return tn;
    }

    // Half-step Clamped MacCormack velocity advection (for Narain Advection-Reflection Mode 3)
    void advect_velocity_maccormack_step(const SolverParams& params, float dt_half) {
        const float inv_dx = 1.0f / std::max(params.dx, 1e-3f);
        const float dt_inv_dx = dt_half * inv_dx;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());
        const bool is_sparse = (params.sparse_tiles != 0 && num_active < ntiles);
        auto vox_active = [&](int vx, int vy, int vz) -> bool {
            return !is_sparse || tile_dilated[((vx >> 3) * ty + (vy >> 3)) * tz + (vz >> 3)] != 0;
        };

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            u0.ptr[i] = pu[i];
                            v0.ptr[i] = pv[i];
                            w0.ptr[i] = pw[i];
                            continue;
                        }
                        const float px = static_cast<float>(x) - dt_inv_dx * pu[i];
                        const float py = static_cast<float>(y) - dt_inv_dx * pv[i];
                        const float pz = static_cast<float>(z) - dt_inv_dx * pw[i];
                        size_t i000;
                        float wt[8];
                        trilinear_basis(px, py, pz, sx, sy, i000, wt);
                        u0.ptr[i] = gather_trilinear(pu, i000, sx, sy, wt);
                        v0.ptr[i] = gather_trilinear(pv, i000, sx, sy, wt);
                        w0.ptr[i] = gather_trilinear(pw, i000, sx, sy, wt);
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            curl_x.ptr[i] = pu[i];
                            curl_y.ptr[i] = pv[i];
                            curl_z.ptr[i] = pw[i];
                            continue;
                        }
                        const float fx = static_cast<float>(x) + dt_inv_dx * pu[i];
                        const float fy = static_cast<float>(y) + dt_inv_dx * pv[i];
                        const float fz = static_cast<float>(z) + dt_inv_dx * pw[i];
                        const int fx_i = std::clamp(safe_float_to_int(fx), 0, nx - 2);
                        const int fy_i = std::clamp(safe_float_to_int(fy), 0, ny - 2);
                        const int fz_i = std::clamp(safe_float_to_int(fz), 0, nz - 2);
                        if (is_sparse && (!vox_active(fx_i, fy_i, fz_i) || !vox_active(fx_i + 1, fy_i + 1, fz_i + 1))) {
                            curl_x.ptr[i] = u0.ptr[i];
                            curl_y.ptr[i] = v0.ptr[i];
                            curl_z.ptr[i] = w0.ptr[i];
                            continue;
                        }
                        const float bx = static_cast<float>(x) - dt_inv_dx * pu[i];
                        const float by = static_cast<float>(y) - dt_inv_dx * pv[i];
                        const float bz = static_cast<float>(z) - dt_inv_dx * pw[i];
                        size_t bi000, fi000;
                        float bw[8], fw[8];
                        trilinear_basis(bx, by, bz, sx, sy, bi000, bw);
                        trilinear_basis(fx, fy, fz, sx, sy, fi000, fw);
                        float umin, umax, vmin, vmax, wmin, wmax;
                        gather_minmax(pu, bi000, sx, sy, umin, umax);
                        gather_minmax(pv, bi000, sx, sy, vmin, vmax);
                        gather_minmax(pw, bi000, sx, sy, wmin, wmax);
                        const float rev_u = gather_trilinear(u0.ptr, fi000, sx, sy, fw);
                        const float rev_v = gather_trilinear(v0.ptr, fi000, sx, sy, fw);
                        const float rev_w = gather_trilinear(w0.ptr, fi000, sx, sy, fw);
                        curl_x.ptr[i] = std::clamp(u0.ptr[i] + 0.5f * (pu[i] - rev_u), umin, umax);
                        curl_y.ptr[i] = std::clamp(v0.ptr[i] + 0.5f * (pv[i] - rev_v), vmin, vmax);
                        curl_z.ptr[i] = std::clamp(w0.ptr[i] + 0.5f * (pw[i] - rev_w), wmin, wmax);
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                    const size_t cnt = static_cast<size_t>(z1 - z0);
                    std::memcpy(u.ptr + off, curl_x.ptr + off, cnt * sizeof(float));
                    std::memcpy(v.ptr + off, curl_y.ptr + off, cnt * sizeof(float));
                    std::memcpy(w.ptr + off, curl_z.ptr + off, cnt * sizeof(float));
                }
            }
        }
    }

    // Separable 3-Pass 1D [1, 2, 1]/4 Edge-Preserving Anti-Staircase Filter inside active bbox
    void smooth_display_separable(const SolverParams& params, const int out_bbox[6]) {
        const float vsmooth = std::clamp(params.volume_smoothness, 0.0f, 1.0f);
        if (vsmooth <= 1e-3f) return;

        const int gx0 = std::max(1, out_bbox[0]);
        const int gy0 = std::max(1, out_bbox[1]);
        const int gz0 = std::max(1, out_bbox[2]);
        const int gx1 = std::min(nx - 1, out_bbox[3]);
        const int gy1 = std::min(ny - 1, out_bbox[4]);
        const int gz1 = std::min(nz - 1, out_bbox[5]);
        if (gx0 >= gx1 || gy0 >= gy1 || gz0 >= gz1) return;

        const int px0 = std::max(1, gx0 - 1), px1 = std::min(nx - 1, gx1 + 1);
        const int py0 = std::max(1, gy0 - 1), py1 = std::min(ny - 1, gy1 + 1);
        const bool par_ok = ((gx1 - gx0) * (gy1 - gy0) > 64);
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict rd = density.ptr;
        const float* __restrict rfl = flame.ptr;
        const float* __restrict rt = temp.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        float* __restrict zd = density0.ptr;
        float* __restrict zfl = fuel0.ptr;
        float* __restrict zdt = temp0.ptr;
        float* __restrict yd = curl_x.ptr;
        float* __restrict yfl = curl_y.ptr;
        float* __restrict ydt = curl_z.ptr;
        float* __restrict pk_out = packed_dft.ptr;

        // Pass 1: Z-blur (stride 1, sequential cachelines)
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (par_ok)
#endif
        for (int x = px0; x < px1; ++x) {
            for (int y = py0; y < py1; ++y) {
                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                for (int z = gz0; z < gz1; ++z) {
                    const size_t i = row + static_cast<size_t>(z);
                    if (ps[i]) {
                        zd[i] = zfl[i] = zdt[i] = 0.0f;
                        continue;
                    }
                    const float dc = rd[i], fc = rfl[i], tc = std::max(0.0f, rt[i] - kAmbientTemp);
                    const float dl = ps[i - 1] ? dc : rd[i - 1];
                    const float dr = ps[i + 1] ? dc : rd[i + 1];
                    const float fl = ps[i - 1] ? fc : rfl[i - 1];
                    const float fr = ps[i + 1] ? fc : rfl[i + 1];
                    const float tl = ps[i - 1] ? tc : std::max(0.0f, rt[i - 1] - kAmbientTemp);
                    const float tr = ps[i + 1] ? tc : std::max(0.0f, rt[i + 1] - kAmbientTemp);
                    zd[i] = 0.25f * dl + 0.5f * dc + 0.25f * dr;
                    zfl[i] = 0.25f * fl + 0.5f * fc + 0.25f * fr;
                    zdt[i] = 0.25f * tl + 0.5f * tc + 0.25f * tr;
                }
            }
        }

        // Pass 2: Y-blur (clamp at domain boundaries & mirror across solid neighbors)
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (par_ok)
#endif
        for (int x = px0; x < px1; ++x) {
            for (int y = gy0; y < gy1; ++y) {
                const bool ym_ok = (y > py0);
                const bool yp_ok = (y + 1 < py1);
                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                for (int z = gz0; z < gz1; ++z) {
                    const size_t i = row + static_cast<size_t>(z);
                    if (ps[i]) {
                        yd[i] = yfl[i] = ydt[i] = 0.0f;
                        continue;
                    }
                    const float dc = zd[i], fc = zfl[i], tc = zdt[i];
                    const bool m_sol = (!ym_ok || ps[i - sy] != 0);
                    const bool p_sol = (!yp_ok || ps[i + sy] != 0);
                    yd[i] = 0.25f * (m_sol ? dc : zd[i - sy]) + 0.5f * dc + 0.25f * (p_sol ? dc : zd[i + sy]);
                    yfl[i] = 0.25f * (m_sol ? fc : zfl[i - sy]) + 0.5f * fc + 0.25f * (p_sol ? fc : zfl[i + sy]);
                    ydt[i] = 0.25f * (m_sol ? tc : zdt[i - sy]) + 0.5f * tc + 0.25f * (p_sol ? tc : zdt[i + sy]);
                }
            }
        }

        // Pass 3: X-blur + smooth Edge-Preserving blend into packed_dft
        const float one_m_sm = 1.0f - vsmooth;
        const float sharp_blend = 1.0f - smoothstep_f(0.28f, 0.42f, vsmooth);
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (par_ok)
#endif
        for (int x = gx0; x < gx1; ++x) {
            for (int y = gy0; y < gy1; ++y) {
                const bool xm_ok = (x > px0);
                const bool xp_ok = (x + 1 < px1);
                const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                for (int z = gz0; z < gz1; ++z) {
                    const size_t i = row + static_cast<size_t>(z);
                    if (ps[i]) continue;
                    const float ydc = yd[i], yfc = yfl[i], ytc = ydt[i];
                    const bool m_sol = (!xm_ok || ps[i - sx] != 0);
                    const bool p_sol = (!xp_ok || ps[i + sx] != 0);
                    const float d_sm = 0.25f * (m_sol ? ydc : yd[i - sx]) + 0.5f * ydc + 0.25f * (p_sol ? ydc : yd[i + sx]);
                    const float fl_sm = 0.25f * (m_sol ? yfc : yfl[i - sx]) + 0.5f * yfc + 0.25f * (p_sol ? yfc : yfl[i + sx]);
                    const float t_sm = kAmbientTemp + 0.25f * (m_sol ? ytc : ydt[i - sx]) + 0.5f * ytc + 0.25f * (p_sol ? ytc : ydt[i + sx]);
                    const float d_val = rd[i];
                    const float fl_val = rfl[i];

                    const float w_d_hi = vsmooth * (1.0f - 0.62f * std::min(1.0f, d_val * 0.75f));
                    const float w_fl_hi = vsmooth * (1.0f - 0.58f * std::min(1.0f, fl_val * 0.90f));
                    const float d_hi = std::max(0.0f, (1.0f - w_d_hi) * d_val + w_d_hi * d_sm);
                    const float fl_hi = std::max(0.0f, (1.0f - w_fl_hi) * fl_val + w_fl_hi * fl_sm);
                    const float t_hi = one_m_sm * rt[i] + vsmooth * t_sm;

                    float d_out = d_hi, fl_out = fl_hi, t_out = t_hi;
                    if (sharp_blend > 1e-4f) {
                        const float low_w = vsmooth * (1.0f - std::min(1.0f, d_val * 12.5f));
                        const float sharp_w = 0.22f * std::max(0.0f, 1.0f - vsmooth * 2.5f);
                        const float d_edge = smoothstep_f(0.04f, 0.12f, d_val);
                        const float d_lo = std::max(0.0f, (1.0f - d_edge) * ((1.0f - low_w) * d_val + low_w * d_sm) +
                                                          d_edge * (d_val + sharp_w * (d_val - d_sm)));
                        const float fsharp = 0.28f * std::max(0.0f, 1.0f - vsmooth * 2.5f);
                        const float f_edge = smoothstep_f(0.04f, 0.12f, fl_val);
                        const float fl_lo = std::max(0.0f, (1.0f - f_edge) * ((1.0f - vsmooth) * fl_val + vsmooth * fl_sm) +
                                                           f_edge * (fl_val + fsharp * (fl_val - fl_sm)));
                        d_out = d_hi + sharp_blend * (d_lo - d_hi);
                        fl_out = fl_hi + sharp_blend * (fl_lo - fl_hi);
                        t_out = t_hi + sharp_blend * (rt[i] - t_hi);
                    }
                    const size_t p3 = i * 3;
                    pk_out[p3 + 0] = d_out;
                    pk_out[p3 + 1] = fl_out;
                    pk_out[p3 + 2] = compute_display_temp(params, t_out, fuel.ptr[i], fl_out);
                }
            }
        }
    }

    void update_flame_light_info(const int out_bbox[6]) {
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        double sum_w = 0.0, sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
        const int lx0 = out_bbox[0], ly0 = out_bbox[1], lz0 = out_bbox[2];
        const int lx1 = out_bbox[3], ly1 = out_bbox[4], lz1 = out_bbox[5];
        if (lx0 < lx1 && ly0 < ly1 && lz0 < lz1) {
            const bool par_ok = ((lx1 - lx0) * (ly1 - ly0) > 64);
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) reduction(+:sum_w,sum_x,sum_y,sum_z) schedule(static) if (par_ok)
#endif
            for (int x = lx0; x < lx1; ++x) {
                for (int y = ly0; y < ly1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = lz0; z < lz1; ++z) {
                        const float fl = flame.ptr[row + static_cast<size_t>(z)];
                        if (fl > 0.08f) {
                            const double w_val = static_cast<double>(fl * fl);
                            sum_w += w_val;
                            sum_x += w_val * (static_cast<double>(x) + 0.5);
                            sum_y += w_val * (static_cast<double>(y) + 0.5);
                            sum_z += w_val * (static_cast<double>(z) + 0.5);
                        }
                    }
                }
            }
        }
        if (sum_w > 1e-4) {
            flame_light_info[0] = static_cast<float>(sum_x / (sum_w * static_cast<double>(nx)));
            flame_light_info[1] = static_cast<float>(sum_y / (sum_w * static_cast<double>(ny)));
            flame_light_info[2] = static_cast<float>(sum_z / (sum_w * static_cast<double>(nz)));
            flame_light_info[3] = static_cast<float>(std::min(12.0, std::sqrt(sum_w) * 0.085));
        } else {
            flame_light_info[0] = 0.5f;
            flame_light_info[1] = 0.5f;
            flame_light_info[2] = 0.25f;
            flame_light_info[3] = 0.0f;
        }
    }

    void advect_all(const SolverParams& params, float dt, int out_bbox[6], bool skip_velocity = false) {
        const float inv_dx = 1.0f / std::max(params.dx, 1e-3f);
        const float dt_inv_dx = dt * inv_dx;
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const float* __restrict pd = density.ptr;
        const float* __restrict pf = fuel.ptr;
        const float* __restrict pt = temp.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());
        const bool is_sparse = (params.sparse_tiles != 0 && num_active < ntiles);
        const int mode = skip_velocity ? 1 : std::clamp(params.advection_mode, 0, 3);
        auto vox_active = [&](int vx, int vy, int vz) -> bool {
            return !is_sparse || tile_dilated[((vx >> 3) * ty + (vy >> 3)) * tz + (vz >> 3)] != 0;
        };

        // Pass 1: Fused Semi-Lagrangian forward advection across active tiles
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        if (ps[i]) {
                            if (!skip_velocity) {
                                u0.ptr[i] = pu[i];
                                v0.ptr[i] = pv[i];
                                w0.ptr[i] = pw[i];
                            }
                            density0.ptr[i] = fuel0.ptr[i] = 0.0f;
                            temp0.ptr[i] = kAmbientTemp;
                            continue;
                        }
                        const float px = static_cast<float>(x) - dt_inv_dx * pu[i];
                        const float py = static_cast<float>(y) - dt_inv_dx * pv[i];
                        const float pz = static_cast<float>(z) - dt_inv_dx * pw[i];
                        size_t i000;
                        float wt[8];
                        trilinear_basis(px, py, pz, sx, sy, i000, wt);
                        if (!skip_velocity) {
                            u0.ptr[i] = gather_trilinear(pu, i000, sx, sy, wt);
                            v0.ptr[i] = gather_trilinear(pv, i000, sx, sy, wt);
                            w0.ptr[i] = gather_trilinear(pw, i000, sx, sy, wt);
                        }
                        density0.ptr[i] = gather_trilinear(pd, i000, sx, sy, wt);
                        fuel0.ptr[i] = gather_trilinear(pf, i000, sx, sy, wt);
                        temp0.ptr[i] = gather_trilinear(pt, i000, sx, sy, wt);
                    }
                }
            }
        }

        int ax0 = nx, ay0 = ny, az0 = nz;
        int ax1 = 0, ay1 = 0, az1 = 0;

        if (mode == 0) {
            // Fast 1-pass Semi-Lagrangian commit + bbox reduction
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) reduction(min : ax0, ay0, az0) reduction(max : ax1, ay1, az1) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                density.ptr[i] = fuel.ptr[i] = flame.ptr[i] = 0.0f;
                                temp.ptr[i] = kAmbientTemp;
                                const size_t p3 = i * 3;
                                packed_dft.ptr[p3 + 0] = packed_dft.ptr[p3 + 1] = packed_dft.ptr[p3 + 2] = 0.0f;
                                continue;
                            }
                            if (!skip_velocity) {
                                u.ptr[i] = u0.ptr[i];
                                v.ptr[i] = v0.ptr[i];
                                w.ptr[i] = w0.ptr[i];
                            }
                            const float dn = (density0.ptr[i] > 1e-4f) ? density0.ptr[i] : 0.0f;
                            const float fn = (fuel0.ptr[i] > 1e-4f) ? fuel0.ptr[i] : 0.0f;
                            const float tn = temp0.ptr[i];
                            const float fl = compute_flame_value(params, tn, fn);
                            density.ptr[i] = dn;
                            fuel.ptr[i] = fn;
                            temp.ptr[i] = tn;
                            flame.ptr[i] = fl;
                            const size_t p3 = i * 3;
                            packed_dft.ptr[p3 + 0] = dn;
                            packed_dft.ptr[p3 + 1] = fl;
                            packed_dft.ptr[p3 + 2] = compute_display_temp(params, tn, fn, fl);
                            if (dn > 0.015f || fl > 0.015f || tn > 350.0f) {
                                if (x < ax0) ax0 = x;
                                if (y < ay0) ay0 = y;
                                if (z < az0) az0 = z;
                                if (x + 1 > ax1) ax1 = x + 1;
                                if (y + 1 > ay1) ay1 = y + 1;
                                if (z + 1 > az1) az1 = z + 1;
                            }
                        }
                    }
                }
            }
        } else if (mode == 2) {
            // BFECC (Back-and-Forth Error Compensation & Correction)
            // Pass 2a: Compute error-compensated scalar source into curl_x/y/z (u0/v0/w0 are strictly read-only here)
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                curl_x.ptr[i] = curl_y.ptr[i] = 0.0f;
                                curl_z.ptr[i] = kAmbientTemp;
                                continue;
                            }
                            const float fx = static_cast<float>(x) + dt_inv_dx * pu[i];
                            const float fy = static_cast<float>(y) + dt_inv_dx * pv[i];
                            const float fz = static_cast<float>(z) + dt_inv_dx * pw[i];
                            const int fx_i = std::clamp(safe_float_to_int(fx), 0, nx - 2);
                            const int fy_i = std::clamp(safe_float_to_int(fy), 0, ny - 2);
                            const int fz_i = std::clamp(safe_float_to_int(fz), 0, nz - 2);
                            if (is_sparse && (!vox_active(fx_i, fy_i, fz_i) || !vox_active(fx_i + 1, fy_i + 1, fz_i + 1))) {
                                curl_x.ptr[i] = pd[i];
                                curl_y.ptr[i] = pf[i];
                                curl_z.ptr[i] = pt[i];
                                expansion.ptr[i] = u0.ptr[i];
                                curl_mag.ptr[i] = v0.ptr[i];
                                flame.ptr[i] = w0.ptr[i];
                                continue;
                            }
                            size_t fi000;
                            float fw[8];
                            trilinear_basis(fx, fy, fz, sx, sy, fi000, fw);
                            const float rev_d = gather_trilinear(density0.ptr, fi000, sx, sy, fw);
                            const float rev_f = gather_trilinear(fuel0.ptr, fi000, sx, sy, fw);
                            const float rev_t = gather_trilinear(temp0.ptr, fi000, sx, sy, fw);
                            curl_x.ptr[i] = pd[i] + 0.5f * (pd[i] - rev_d);
                            curl_y.ptr[i] = pf[i] + 0.5f * (pf[i] - rev_f);
                            curl_z.ptr[i] = pt[i] + 0.5f * (pt[i] - rev_t);
                            const float bx = static_cast<float>(x) - dt_inv_dx * pu[i];
                            const float by = static_cast<float>(y) - dt_inv_dx * pv[i];
                            const float bz = static_cast<float>(z) - dt_inv_dx * pw[i];
                            size_t bi000;
                            float bw[8];
                            trilinear_basis(bx, by, bz, sx, sy, bi000, bw);
                            float umin, umax, vmin, vmax, wmin, wmax;
                            gather_minmax(pu, bi000, sx, sy, umin, umax);
                            gather_minmax(pv, bi000, sx, sy, vmin, vmax);
                            gather_minmax(pw, bi000, sx, sy, wmin, wmax);
                            const float rev_u = gather_trilinear(u0.ptr, fi000, sx, sy, fw);
                            const float rev_v = gather_trilinear(v0.ptr, fi000, sx, sy, fw);
                            const float rev_w = gather_trilinear(w0.ptr, fi000, sx, sy, fw);
                            expansion.ptr[i] = std::clamp(u0.ptr[i] + 0.5f * (pu[i] - rev_u), umin, umax);
                            curl_mag.ptr[i] = std::clamp(v0.ptr[i] + 0.5f * (pv[i] - rev_v), vmin, vmax);
                            flame.ptr[i] = std::clamp(w0.ptr[i] + 0.5f * (pw[i] - rev_w), wmin, wmax);
                        }
                    }
                }
            }

            // Pass 2b: Backward sample from compensated field clamped to original stencil bounds
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                density0.ptr[i] = fuel0.ptr[i] = 0.0f;
                                temp0.ptr[i] = kAmbientTemp;
                                continue;
                            }
                            const float bx = static_cast<float>(x) - dt_inv_dx * pu[i];
                            const float by = static_cast<float>(y) - dt_inv_dx * pv[i];
                            const float bz = static_cast<float>(z) - dt_inv_dx * pw[i];
                            const int bx_i = std::clamp(safe_float_to_int(bx), 0, nx - 2);
                            const int by_i = std::clamp(safe_float_to_int(by), 0, ny - 2);
                            const int bz_i = std::clamp(safe_float_to_int(bz), 0, nz - 2);
                            if (is_sparse && (!vox_active(bx_i, by_i, bz_i) || !vox_active(bx_i + 1, by_i + 1, bz_i + 1))) {
                                continue;
                            }
                            size_t bi000;
                            float bw[8];
                            trilinear_basis(bx, by, bz, sx, sy, bi000, bw);
                            float dmin, dmax, fmin, fmax, tmin, tmax;
                            gather_minmax(pd, bi000, sx, sy, dmin, dmax);
                            gather_minmax(pf, bi000, sx, sy, fmin, fmax);
                            gather_minmax(pt, bi000, sx, sy, tmin, tmax);
                            const float dn = std::clamp(gather_trilinear(curl_x.ptr, bi000, sx, sy, bw), dmin, dmax);
                            const float fn = std::clamp(gather_trilinear(curl_y.ptr, bi000, sx, sy, bw), fmin, fmax);
                            const float tn = std::clamp(gather_trilinear(curl_z.ptr, bi000, sx, sy, bw), tmin, tmax);
                            density0.ptr[i] = (dn > 1e-4f) ? dn : 0.0f;
                            fuel0.ptr[i] = (fn > 1e-4f) ? fn : 0.0f;
                            temp0.ptr[i] = tn;
                        }
                    }
                }
            }

#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) reduction(min : ax0, ay0, az0) reduction(max : ax1, ay1, az1) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                density.ptr[i] = fuel.ptr[i] = flame.ptr[i] = 0.0f;
                                temp.ptr[i] = kAmbientTemp;
                                const size_t p3 = i * 3;
                                packed_dft.ptr[p3 + 0] = packed_dft.ptr[p3 + 1] = packed_dft.ptr[p3 + 2] = 0.0f;
                                continue;
                            }
                            u.ptr[i] = std::clamp(expansion.ptr[i], -25.0f, 25.0f);
                            v.ptr[i] = std::clamp(curl_mag.ptr[i], -25.0f, 25.0f);
                            w.ptr[i] = std::clamp(flame.ptr[i], -25.0f, 25.0f);
                            const float dn = density0.ptr[i];
                            const float fn = fuel0.ptr[i];
                            const float tn = temp0.ptr[i];
                            const float fl = compute_flame_value(params, tn, fn);
                            density.ptr[i] = dn;
                            fuel.ptr[i] = fn;
                            temp.ptr[i] = tn;
                            flame.ptr[i] = fl;
                            const size_t p3 = i * 3;
                            packed_dft.ptr[p3 + 0] = dn;
                            packed_dft.ptr[p3 + 1] = fl;
                            packed_dft.ptr[p3 + 2] = compute_display_temp(params, tn, fn, fl);
                            if (dn > 0.015f || fl > 0.015f || tn > 350.0f) {
                                if (x < ax0) ax0 = x;
                                if (y < ay0) ay0 = y;
                                if (z < az0) az0 = z;
                                if (x + 1 > ax1) ax1 = x + 1;
                                if (y + 1 > ay1) ay1 = y + 1;
                                if (z + 1 > az1) az1 = z + 1;
                            }
                        }
                    }
                }
            }
        } else {
            // Mode 1 (Clamped MacCormack) / Scalar Commit in Mode 3 (skip_velocity = true)
            // Keep pu/pv/pw immutable until Pass 2b so Pass 2 traces use u^n consistently.
            const float refl = std::clamp(params.advection_reflection, 0.0f, 1.0f);
            const bool refl_vel = (!skip_velocity && refl > 1e-4f);
            float* __restrict d_out_buf = flame.ptr;
            float* __restrict f_out_buf = expansion.ptr;
            float* __restrict t_out_buf = curl_mag.ptr;

#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                d_out_buf[i] = 0.0f;
                                f_out_buf[i] = 0.0f;
                                t_out_buf[i] = kAmbientTemp;
                                if (refl_vel) {
                                    curl_x.ptr[i] = pu[i];
                                    curl_y.ptr[i] = pv[i];
                                    curl_z.ptr[i] = pw[i];
                                }
                                continue;
                            }
                            const float fx = static_cast<float>(x) + dt_inv_dx * pu[i];
                            const float fy = static_cast<float>(y) + dt_inv_dx * pv[i];
                            const float fz = static_cast<float>(z) + dt_inv_dx * pw[i];
                            const int fx_i = std::clamp(safe_float_to_int(fx), 0, nx - 2);
                            const int fy_i = std::clamp(safe_float_to_int(fy), 0, ny - 2);
                            const int fz_i = std::clamp(safe_float_to_int(fz), 0, nz - 2);
                            if (is_sparse && (!vox_active(fx_i, fy_i, fz_i) || !vox_active(fx_i + 1, fy_i + 1, fz_i + 1))) {
                                d_out_buf[i] = (density0.ptr[i] > 1e-4f) ? density0.ptr[i] : 0.0f;
                                f_out_buf[i] = (fuel0.ptr[i] > 1e-4f) ? fuel0.ptr[i] : 0.0f;
                                t_out_buf[i] = temp0.ptr[i];
                                if (refl_vel) {
                                    curl_x.ptr[i] = u0.ptr[i];
                                    curl_y.ptr[i] = v0.ptr[i];
                                    curl_z.ptr[i] = w0.ptr[i];
                                }
                                continue;
                            }
                            const float bx = static_cast<float>(x) - dt_inv_dx * pu[i];
                            const float by = static_cast<float>(y) - dt_inv_dx * pv[i];
                            const float bz = static_cast<float>(z) - dt_inv_dx * pw[i];

                            size_t bi000, fi000;
                            float bw[8], fw[8];
                            trilinear_basis(bx, by, bz, sx, sy, bi000, bw);
                            trilinear_basis(fx, fy, fz, sx, sy, fi000, fw);

                            float dmin, dmax, fmin, fmax, tmin, tmax;
                            gather_minmax(pd, bi000, sx, sy, dmin, dmax);
                            gather_minmax(pf, bi000, sx, sy, fmin, fmax);
                            gather_minmax(pt, bi000, sx, sy, tmin, tmax);

                            const float rev_d = gather_trilinear(density0.ptr, fi000, sx, sy, fw);
                            const float rev_f = gather_trilinear(fuel0.ptr, fi000, sx, sy, fw);
                            const float rev_t = gather_trilinear(temp0.ptr, fi000, sx, sy, fw);

                            if (refl_vel) {
                                float umin, umax, vmin, vmax, wmin, wmax;
                                gather_minmax(pu, bi000, sx, sy, umin, umax);
                                gather_minmax(pv, bi000, sx, sy, vmin, vmax);
                                gather_minmax(pw, bi000, sx, sy, wmin, wmax);
                                const float rev_u = gather_trilinear(u0.ptr, fi000, sx, sy, fw);
                                const float rev_v = gather_trilinear(v0.ptr, fi000, sx, sy, fw);
                                const float rev_w = gather_trilinear(w0.ptr, fi000, sx, sy, fw);
                                const float mac_u = std::clamp(u0.ptr[i] + 0.5f * (pu[i] - rev_u), umin, umax);
                                const float mac_v = std::clamp(v0.ptr[i] + 0.5f * (pv[i] - rev_v), vmin, vmax);
                                const float mac_w = std::clamp(w0.ptr[i] + 0.5f * (pw[i] - rev_w), wmin, wmax);
                                curl_x.ptr[i] = std::clamp(u0.ptr[i] + refl * (mac_u - u0.ptr[i]), -25.0f, 25.0f);
                                curl_y.ptr[i] = std::clamp(v0.ptr[i] + refl * (mac_v - v0.ptr[i]), -25.0f, 25.0f);
                                curl_z.ptr[i] = std::clamp(w0.ptr[i] + refl * (mac_w - w0.ptr[i]), -25.0f, 25.0f);
                            }

                            const float dn = std::clamp(density0.ptr[i] + 0.5f * (pd[i] - rev_d), dmin, dmax);
                            const float fn = std::clamp(fuel0.ptr[i] + 0.5f * (pf[i] - rev_f), fmin, fmax);
                            const float tn = std::clamp(temp0.ptr[i] + 0.5f * (pt[i] - rev_t), tmin, tmax);

                            d_out_buf[i] = (dn > 1e-4f) ? dn : 0.0f;
                            f_out_buf[i] = (fn > 1e-4f) ? fn : 0.0f;
                            t_out_buf[i] = tn;
                        }
                    }
                }
            }

            // Pass 2b: Commit into main arrays + packed_dft + bbox reduction (safe after all stencil reads finished)
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) reduction(min : ax0, ay0, az0) reduction(max : ax1, ay1, az1) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) {
                                density.ptr[i] = fuel.ptr[i] = flame.ptr[i] = 0.0f;
                                temp.ptr[i] = kAmbientTemp;
                                const size_t p3 = i * 3;
                                packed_dft.ptr[p3 + 0] = packed_dft.ptr[p3 + 1] = packed_dft.ptr[p3 + 2] = 0.0f;
                                continue;
                            }
                            if (refl_vel) {
                                u.ptr[i] = curl_x.ptr[i];
                                v.ptr[i] = curl_y.ptr[i];
                                w.ptr[i] = curl_z.ptr[i];
                            } else if (!skip_velocity) {
                                u.ptr[i] = u0.ptr[i];
                                v.ptr[i] = v0.ptr[i];
                                w.ptr[i] = w0.ptr[i];
                            }
                            const float dn = d_out_buf[i];
                            const float fn = f_out_buf[i];
                            const float tn = t_out_buf[i];
                            const float fl = compute_flame_value(params, tn, fn);
                            density.ptr[i] = dn;
                            fuel.ptr[i] = fn;
                            temp.ptr[i] = tn;
                            flame.ptr[i] = fl;
                            const size_t p3 = i * 3;
                            packed_dft.ptr[p3 + 0] = dn;
                            packed_dft.ptr[p3 + 1] = fl;
                            packed_dft.ptr[p3 + 2] = compute_display_temp(params, tn, fn, fl);
                            if (dn > 0.015f || fl > 0.015f || tn > 350.0f) {
                                if (x < ax0) ax0 = x;
                                if (y < ay0) ay0 = y;
                                if (z < az0) az0 = z;
                                if (x + 1 > ax1) ax1 = x + 1;
                                if (y + 1 > ay1) ay1 = y + 1;
                                if (z + 1 > az1) az1 = z + 1;
                            }
                        }
                    }
                }
            }
        }

        if (ax0 < ax1 && ay0 < ay1 && az0 < az1) {
            out_bbox[0] = std::max(0, ax0 - 1);
            out_bbox[1] = std::max(0, ay0 - 1);
            out_bbox[2] = std::max(0, az0 - 1);
            out_bbox[3] = std::min(nx, ax1 + 1);
            out_bbox[4] = std::min(ny, ay1 + 1);
            out_bbox[5] = std::min(nz, az1 + 1);
            smooth_display_separable(params, out_bbox);
        } else {
            out_bbox[0] = out_bbox[1] = out_bbox[2] = 0;
            out_bbox[3] = out_bbox[4] = out_bbox[5] = 0;
        }
        update_flame_light_info(out_bbox);
    }

    void step_dual_rest(const SolverParams& params, float dt) {
        if (params.enable_dual_rest == 0) return;
        ensure_rest_buffers();
        const float inv_dx = 1.0f / std::max(params.dx, 1e-3f);
        const float dt_inv_dx = dt * inv_dx;
        const float inv_nx = 1.0f / static_cast<float>(nx);
        const float inv_ny = 1.0f / static_cast<float>(ny);
        const float inv_nz = 1.0f / static_cast<float>(nz);
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict pu = u.ptr;
        const float* __restrict pv = v.ptr;
        const float* __restrict pw = w.ptr;
        const uint8_t* __restrict ps = mg[0].solid.data();
        const int num_active = static_cast<int>(active_tile_list.size());

        // Gentle dt-scaled relaxation toward normalized world position prevents runaway UV stretching while tracking swirls
        const float reset_rate = ((std::max(0, params.frame_index) % 36) == 0) ? 9.8f : 1.08f;
        const float reset_blend = 1.0f - fast_exp_neg(reset_rate * dt);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                const float nx_w = (static_cast<float>(x) + 0.5f) * inv_nx;
                for (int y = y0; y < y1; ++y) {
                    const float ny_w = (static_cast<float>(y) + 0.5f) * inv_ny;
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        const float nz_w = (static_cast<float>(z) + 0.5f) * inv_nz;
                        if (ps[i]) {
                            rest_x0.ptr[i] = nx_w;
                            rest_y0.ptr[i] = ny_w;
                            rest_z0.ptr[i] = nz_w;
                            continue;
                        }
                        const float px = static_cast<float>(x) - dt_inv_dx * pu[i];
                        const float py = static_cast<float>(y) - dt_inv_dx * pv[i];
                        const float pz = static_cast<float>(z) - dt_inv_dx * pw[i];
                        size_t i000;
                        float wt[8];
                        trilinear_basis(px, py, pz, sx, sy, i000, wt);
                        const float ax = gather_trilinear(rest_x.ptr, i000, sx, sy, wt);
                        const float ay = gather_trilinear(rest_y.ptr, i000, sx, sy, wt);
                        const float az = gather_trilinear(rest_z.ptr, i000, sx, sy, wt);
                        rest_x0.ptr[i] = ax + reset_blend * (nx_w - ax);
                        rest_y0.ptr[i] = ay + reset_blend * (ny_w - ay);
                        rest_z0.ptr[i] = az + reset_blend * (nz_w - az);
                    }
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
        for (int idx_t = 0; idx_t < num_active; ++idx_t) {
            int x0, y0, z0, x1, y1, z1;
            tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
            for (int x = x0; x < x1; ++x) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                    for (int z = z0; z < z1; ++z) {
                        const size_t i = row + static_cast<size_t>(z);
                        const float rx = rest_x0.ptr[i];
                        const float ry = rest_y0.ptr[i];
                        const float rz = rest_z0.ptr[i];
                        rest_x.ptr[i] = rx;
                        rest_y.ptr[i] = ry;
                        rest_z.ptr[i] = rz;
                        const size_t p3 = i * 3;
                        packed_rest.ptr[p3 + 0] = rx;
                        packed_rest.ptr[p3 + 1] = ry;
                        packed_rest.ptr[p3 + 2] = rz;
                    }
                }
            }
        }
    }

    void step_particles(const SolverParams& params, float dt, const int out_bbox[6]) {
        const float dom_gx = static_cast<float>(nx) * std::max(params.dx, 1e-3f);
        const float dom_gy = static_cast<float>(ny) * std::max(params.dx, 1e-3f);
        const float dom_gz = static_cast<float>(nz) * std::max(params.dx, 1e-3f);
        const float inv_gx = 1.0f / std::max(1e-3f, dom_gx);
        const float inv_gy = 1.0f / std::max(1e-3f, dom_gy);
        const float inv_gz = 1.0f / std::max(1e-3f, dom_gz);
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const uint8_t* __restrict ps = mg[0].solid.data();

        int spawns = 0;
        const int max_spawns_per_step = std::max(1, static_cast<int>(std::lround(540.0f * dt)));
        const int bx0 = std::max(1, out_bbox[0]);
        const int by0 = std::max(1, out_bbox[1]);
        const int bz0 = std::max(1, out_bbox[2]);
        const int bx1 = std::min(nx - 1, out_bbox[3]);
        const int by1 = std::min(ny - 1, out_bbox[4]);
        const int bz1 = std::min(nz - 1, out_bbox[5]);
        const int fidx = std::max(0, params.frame_index);

        if (bx0 < bx1 && by0 < by1 && bz0 < bz1) {
            const uint32_t span_x = static_cast<uint32_t>(bx1 - bx0);
            const uint32_t span_y = static_cast<uint32_t>(by1 - by0);
            const uint32_t span_z = static_cast<uint32_t>(bz1 - bz0);
            for (int k = 0; k < kMaxParticles && spawns < max_spawns_per_step; ++k) {
                if (particles[k].age < particles[k].max_age) continue;
                const uint32_t base_seed =
                    static_cast<uint32_t>(fidx) * 73856093u ^ static_cast<uint32_t>(k) * 19349663u;
                const uint32_t hx = hash_u32(base_seed);
                const uint32_t hy = hash_u32(base_seed ^ 0x9e3779b9u);
                const uint32_t hz = hash_u32(base_seed ^ 0x85ebca6bu);
                const int rx = bx0 + static_cast<int>(hx % span_x);
                const int ry = by0 + static_cast<int>(hy % span_y);
                const int rz = bz0 + static_cast<int>(hz % span_z);
                const size_t ci = idx(rx, ry, rz);
                if (!ps[ci] && flame.ptr[ci] > 0.35f) {
                    const float jx = fast_hash31(rx, ry, rz, fidx + k) - 0.5f;
                    const float jy = fast_hash31(ry, rz, rx, fidx + k * 3) - 0.5f;
                    const float jz = fast_hash31(rz, rx, ry, fidx + k * 7) - 0.5f;
                    particles[k].x = std::clamp((static_cast<float>(rx) + 0.5f + jx) / static_cast<float>(nx), 0.02f, 0.98f);
                    particles[k].y = std::clamp((static_cast<float>(ry) + 0.5f + jy) / static_cast<float>(ny), 0.02f, 0.98f);
                    particles[k].z = std::clamp((static_cast<float>(rz) + 0.5f + jz) / static_cast<float>(nz), 0.02f, 0.98f);
                    particles[k].vx = finite_or(u.ptr[ci], 0.0f) * 1.15f;
                    particles[k].vy = finite_or(v.ptr[ci], 0.0f) * 1.15f;
                    particles[k].vz = finite_or(w.ptr[ci], 0.0f) * 1.25f + 0.45f;
                    particles[k].age = 0.0f;
                    particles[k].max_age = 0.65f + 1.15f * fast_hash31(rx + k, ry, rz, 17);
                    particles[k].temp_k = std::max(850.0f, finite_or(temp.ptr[ci], 850.0f));
                    ++spawns;
                }
            }
        }

        int out_n = 0;
        for (int k = 0; k < kMaxParticles; ++k) {
            auto& pt = particles[k];
            if (pt.age >= pt.max_age || pt.max_age <= 0.0f) continue;
            pt.age += dt;
            if (pt.age >= pt.max_age) continue;
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
                pt.age = pt.max_age;
                continue;
            }

            const float gx = pt.x * static_cast<float>(nx) - 0.5f;
            const float gy = pt.y * static_cast<float>(ny) - 0.5f;
            const float gz = pt.z * static_cast<float>(nz) - 0.5f;
            size_t i000;
            float wt[8];
            trilinear_basis(gx, gy, gz, sx, sy, i000, wt);
            const float fu = gather_trilinear(u.ptr, i000, sx, sy, wt);
            const float fv = gather_trilinear(v.ptr, i000, sx, sy, wt);
            const float fw = gather_trilinear(w.ptr, i000, sx, sy, wt);

            const float drag = std::min(1.0f, dt * 6.5f);
            pt.vx += (fu + fast_tri(pt.y * 9.0f + pt.age * 4.0f) * 1.6f - pt.vx) * drag;
            pt.vy += (fv + fast_tri(pt.z * 9.0f - pt.age * 3.5f) * 1.6f - pt.vy) * drag;
            pt.vz += (fw + 0.55f - pt.vz) * drag;

            const float nxp = pt.x + pt.vx * dt * inv_gx;
            const float nyp = pt.y + pt.vy * dt * inv_gy;
            const float nzp = pt.z + pt.vz * dt * inv_gz;
            pt.temp_k = kAmbientTemp + (finite_or(pt.temp_k, kAmbientTemp) - kAmbientTemp) * fast_exp_neg(dt * 1.45f / std::max(0.25f, pt.max_age));

            if (!(nxp >= 0.01f && nxp <= 0.99f && nyp >= 0.01f && nyp <= 0.99f && nzp >= 0.01f && nzp <= 0.99f &&
                  std::isfinite(pt.vx) && std::isfinite(pt.vy) && std::isfinite(pt.vz))) {
                pt.age = pt.max_age;
                continue;
            }
            const int sx_i = std::clamp(static_cast<int>(nxp * static_cast<float>(nx)), 0, nx - 1);
            const int sy_i = std::clamp(static_cast<int>(nyp * static_cast<float>(ny)), 0, ny - 1);
            const int sz_i = std::clamp(static_cast<int>(nzp * static_cast<float>(nz)), 0, nz - 1);
            if (ps[idx(sx_i, sy_i, sz_i)]) {
                pt.age = pt.max_age;
                continue;
            }
            pt.x = nxp;
            pt.y = nyp;
            pt.z = nzp;

            const size_t p3 = static_cast<size_t>(out_n) * 3;
            packed_particles.ptr[p3 + 0] = pt.x;
            packed_particles.ptr[p3 + 1] = pt.y;
            packed_particles.ptr[p3 + 2] = pt.z;
            packed_particle_vel.ptr[p3 + 0] = pt.vx;
            packed_particle_vel.ptr[p3 + 1] = pt.vy;
            packed_particle_vel.ptr[p3 + 2] = pt.vz;
            packed_particle_temp.ptr[out_n] = std::clamp((pt.temp_k - 360.0f) * (1.0f / 2600.0f), 0.0f, 1.0f);
            ++out_n;
        }
        active_particle_count = out_n;
    }

    static inline bool checked_mul3(size_t a, size_t b, size_t c, size_t& out) noexcept {
        if (a == 0 || b == 0 || c == 0) {
            out = 0;
            return true;
        }
        if (a > SIZE_MAX / b) return false;
        const size_t ab = a * b;
        if (ab > SIZE_MAX / c) return false;
        out = ab * c;
        return true;
    }

    int pack_active_bbox(const int bbox[6], float* out_dft, float* out_rest, int pack_rest,
                         size_t out_dft_floats = SIZE_MAX, size_t out_rest_floats = SIZE_MAX) {
        if (!out_dft) return 0;
        const int x0 = std::clamp(bbox[0], 0, nx);
        const int y0 = std::clamp(bbox[1], 0, ny);
        const int z0 = std::clamp(bbox[2], 0, nz);
        const int x1 = std::clamp(bbox[3], x0, nx);
        const int y1 = std::clamp(bbox[4], y0, ny);
        const int z1 = std::clamp(bbox[5], z0, nz);
        const int bx = x1 - x0, by = y1 - y0, bz = z1 - z0;
        if (bx <= 0 || by <= 0 || bz <= 0) return 1;

        size_t voxels = 0, req_floats = 0;
        if (!checked_mul3(static_cast<size_t>(bx), static_cast<size_t>(by), static_cast<size_t>(bz), voxels) ||
            voxels > SIZE_MAX / 3) {
            return 0;
        }
        req_floats = voxels * 3;
        if (out_dft_floats < req_floats) return 0;
        const bool want_rest = (pack_rest != 0 && out_rest != nullptr);
        if (want_rest && out_rest_floats < req_floats) return 0;
        const bool do_rest = (want_rest && rest_initialized);
        const bool zero_rest = (want_rest && !rest_initialized);

        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const size_t byz = static_cast<size_t>(by) * static_cast<size_t>(bz);
        const size_t z_floats = static_cast<size_t>(bz) * 3;

#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (bx * by > 64)
#endif
        for (int lx = 0; lx < bx; ++lx) {
            for (int ly = 0; ly < by; ++ly) {
                const size_t src = (static_cast<size_t>(x0 + lx) * sx + static_cast<size_t>(y0 + ly) * sy + static_cast<size_t>(z0)) * 3;
                const size_t dst = (static_cast<size_t>(lx) * byz + static_cast<size_t>(ly) * static_cast<size_t>(bz)) * 3;
                std::memcpy(out_dft + dst, packed_dft.ptr + src, z_floats * sizeof(float));
                if (do_rest) {
                    std::memcpy(out_rest + dst, packed_rest.ptr + src, z_floats * sizeof(float));
                } else if (zero_rest) {
                    std::memset(out_rest + dst, 0, z_floats * sizeof(float));
                }
            }
        }
        return 1;
    }

    int pack_active_bbox_upres2x(
        const int bbox[6],
        int out_bbox2x[6],
        float* out_dft2x,
        float* out_rest2x,
        int pack_rest,
        float wavelet_strength,
        size_t out_dft_floats = SIZE_MAX,
        size_t out_rest_floats = SIZE_MAX
    ) {
        const int x0 = std::clamp(bbox[0], 0, nx);
        const int y0 = std::clamp(bbox[1], 0, ny);
        const int z0 = std::clamp(bbox[2], 0, nz);
        const int x1 = std::clamp(bbox[3], x0, nx);
        const int y1 = std::clamp(bbox[4], y0, ny);
        const int z1 = std::clamp(bbox[5], z0, nz);
        out_bbox2x[0] = x0 * 2;
        out_bbox2x[1] = y0 * 2;
        out_bbox2x[2] = z0 * 2;
        out_bbox2x[3] = x1 * 2;
        out_bbox2x[4] = y1 * 2;
        out_bbox2x[5] = z1 * 2;
        const int bx = x1 - x0, by = y1 - y0, bz = z1 - z0;
        if (!out_dft2x || bx <= 0 || by <= 0 || bz <= 0) return out_dft2x ? 1 : 0;

        const int bx2 = bx * 2, by2 = by * 2, bz2 = bz * 2;
        size_t voxels = 0;
        if (!checked_mul3(static_cast<size_t>(bx2), static_cast<size_t>(by2), static_cast<size_t>(bz2), voxels) ||
            voxels > SIZE_MAX / 3) {
            return 0;
        }
        const size_t req_floats = voxels * 3;
        if (out_dft_floats < req_floats) return 0;
        const bool want_rest = (pack_rest != 0 && out_rest2x != nullptr);
        if (want_rest && out_rest_floats < req_floats) return 0;
        const bool do_rest = (want_rest && rest_initialized);
        const bool zero_rest = (want_rest && !rest_initialized);

        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const size_t byz2 = static_cast<size_t>(by2) * static_cast<size_t>(bz2);
        const float* __restrict pk = packed_dft.ptr;
        const float wav = std::clamp(finite_or(wavelet_strength, 0.0f), 0.0f, 3.0f);
        static constexpr float kQMulX = 2.67f / 2.19f;
        static constexpr float kQMulY = 2.81f / 2.19f;
        static constexpr float kQMulZ = 2.93f / 2.19f;

        auto gather3_basis = [&](float px, float py, float pz, float& od, float& ofl, float& ot,
                                 size_t& out_i000, float out_w8[8]) {
            trilinear_basis(px, py, pz, sx, sy, out_i000, out_w8);
            const size_t o[8] = {
                out_i000 * 3, (out_i000 + 1) * 3, (out_i000 + sy) * 3, (out_i000 + sy + 1) * 3,
                (out_i000 + sx) * 3, (out_i000 + sx + 1) * 3, (out_i000 + sx + sy) * 3, (out_i000 + sx + sy + 1) * 3,
            };
            od = out_w8[0] * pk[o[0]] + out_w8[1] * pk[o[1]] + out_w8[2] * pk[o[2]] + out_w8[3] * pk[o[3]] +
                 out_w8[4] * pk[o[4]] + out_w8[5] * pk[o[5]] + out_w8[6] * pk[o[6]] + out_w8[7] * pk[o[7]];
            ofl = out_w8[0] * pk[o[0] + 1] + out_w8[1] * pk[o[1] + 1] + out_w8[2] * pk[o[2] + 1] + out_w8[3] * pk[o[3] + 1] +
                  out_w8[4] * pk[o[4] + 1] + out_w8[5] * pk[o[5] + 1] + out_w8[6] * pk[o[6] + 1] + out_w8[7] * pk[o[7] + 1];
            ot = out_w8[0] * pk[o[0] + 2] + out_w8[1] * pk[o[1] + 2] + out_w8[2] * pk[o[2] + 2] + out_w8[3] * pk[o[3] + 2] +
                 out_w8[4] * pk[o[4] + 2] + out_w8[5] * pk[o[5] + 2] + out_w8[6] * pk[o[6] + 2] + out_w8[7] * pk[o[7] + 2];
        };

#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (bx2 * by2 > 64)
#endif
        for (int lx = 0; lx < bx2; ++lx) {
            for (int ly = 0; ly < by2; ++ly) {
                const float cx = static_cast<float>(x0) + 0.5f * static_cast<float>(lx) - 0.25f;
                const float cy = static_cast<float>(y0) + 0.5f * static_cast<float>(ly) - 0.25f;
                const size_t dst_row = static_cast<size_t>(lx) * byz2 + static_cast<size_t>(ly) * static_cast<size_t>(bz2);
                for (int lz = 0; lz < bz2; ++lz) {
                    const float cz = static_cast<float>(z0) + 0.5f * static_cast<float>(lz) - 0.25f;
                    float od, ofl, ot;
                    size_t i000;
                    float w8[8];
                    gather3_basis(cx, cy, cz, od, ofl, ot, i000, w8);
                    if (wav > 1e-4f && (od > 0.01f || ofl > 0.01f || ot > 340.0f)) {
                        const float ew = std::min(1.0f, ofl * 1.45f + od * 0.35f) * wav * 0.34f;
                        const float fcx = (cx + static_cast<float>(origin_x)) * 0.42f;
                        const float fcy = (cy + static_cast<float>(origin_y)) * 0.42f;
                        const float fcz = (cz + static_cast<float>(origin_z)) * 0.42f;
                        const float n1 = fast_tri_d(fcy + fcz * 1.37f);
                        const float n2 = fast_tri_d(fcz + fcx * 1.43f);
                        const float n3 = fast_tri_d(fcx + fcy * 1.29f);
                        const float qx = fast_tri_d(fcy * 2.19f + fcz * 2.81f);
                        const float qy = fast_tri_d(fcz * 2.19f + fcx * 2.93f);
                        const float qz = fast_tri_d(fcx * 2.19f + fcy * 2.67f);
                        const float sx_c = cx + ew * ((1.29f * n3 - n2) + 0.45f * (kQMulX * qz - qy));
                        const float sy_c = cy + ew * ((1.37f * n1 - n3) + 0.45f * (kQMulY * qx - qz));
                        const float sz_c = cz + ew * ((1.43f * n2 - n1) + 0.45f * (kQMulZ * qy - qx));
                        gather3_basis(sx_c, sy_c, sz_c, od, ofl, ot, i000, w8);
                        if (ofl > 0.05f) {
                            const float rim = smoothstep_f(0.05f, 0.95f, ofl);
                            ofl = std::min(2.0f, ofl * (0.90f + 0.30f * rim));
                        }
                    }
                    const size_t p3 = (dst_row + static_cast<size_t>(lz)) * 3;
                    out_dft2x[p3 + 0] = (od > 1e-4f) ? od : 0.0f;
                    out_dft2x[p3 + 1] = (ofl > 1e-4f) ? ofl : 0.0f;
                    out_dft2x[p3 + 2] = (ot > 330.0f) ? ot : 0.0f;
                    if (do_rest) {
                        out_rest2x[p3 + 0] = gather_trilinear(rest_x.ptr, i000, sx, sy, w8);
                        out_rest2x[p3 + 1] = gather_trilinear(rest_y.ptr, i000, sx, sy, w8);
                        out_rest2x[p3 + 2] = gather_trilinear(rest_z.ptr, i000, sx, sy, w8);
                    } else if (zero_rest) {
                        out_rest2x[p3 + 0] = 0.0f;
                        out_rest2x[p3 + 1] = 0.0f;
                        out_rest2x[p3 + 2] = 0.0f;
                    }
                }
            }
        }
        return 1;
    }

    int pack_active_bbox_rgba(
        const int bbox[6],
        int out_dims[3],
        float* out_rgba,
        int use_upres2x,
        float wavelet_strength,
        size_t out_rgba_floats = SIZE_MAX
    ) {
        const int x0 = std::clamp(bbox[0], 0, nx);
        const int y0 = std::clamp(bbox[1], 0, ny);
        const int z0 = std::clamp(bbox[2], 0, nz);
        const int x1 = std::clamp(bbox[3], x0, nx);
        const int y1 = std::clamp(bbox[4], y0, ny);
        const int z1 = std::clamp(bbox[5], z0, nz);
        const int bx = x1 - x0, by = y1 - y0, bz = z1 - z0;
        if (!out_rgba || !out_dims || bx <= 0 || by <= 0 || bz <= 0) {
            if (out_dims) { out_dims[0] = 0; out_dims[1] = 0; out_dims[2] = 0; }
            return (out_rgba && out_dims) ? 1 : 0;
        }
        const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const size_t sy = static_cast<size_t>(nz);
        const float* __restrict pk = packed_dft.ptr;
        const float* __restrict pful = fuel.ptr;

        if (!use_upres2x) {
            size_t voxels = 0;
            if (!checked_mul3(static_cast<size_t>(bx), static_cast<size_t>(by), static_cast<size_t>(bz), voxels) ||
                voxels > SIZE_MAX / 4 || out_rgba_floats < voxels * 4) {
                out_dims[0] = out_dims[1] = out_dims[2] = 0;
                return 0;
            }
            out_dims[0] = bx;
            out_dims[1] = by;
            out_dims[2] = bz;
            const size_t byx = static_cast<size_t>(by) * static_cast<size_t>(bx);
            // Cache-block (lx, ly, lz) into 16x16x8 tiles so strided source reads stay warm in L1/L2
            constexpr int kBlkX = 16, kBlkY = 16, kBlkZ = 8;
            const int nbx = (bx + kBlkX - 1) / kBlkX;
            const int nby = (by + kBlkY - 1) / kBlkY;
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static) if (nbx * nby > 4)
#endif
            for (int bxi = 0; bxi < nbx; ++bxi) {
                for (int byi = 0; byi < nby; ++byi) {
                    const int lx0 = bxi * kBlkX, lx1 = std::min(bx, lx0 + kBlkX);
                    const int ly0 = byi * kBlkY, ly1 = std::min(by, ly0 + kBlkY);
                    for (int lz0 = 0; lz0 < bz; lz0 += kBlkZ) {
                        const int lz1 = std::min(bz, lz0 + kBlkZ);
                        for (int lx = lx0; lx < lx1; ++lx) {
                            const size_t sx_off = static_cast<size_t>(x0 + lx) * sx;
                            for (int ly = ly0; ly < ly1; ++ly) {
                                const size_t srow = sx_off + static_cast<size_t>(y0 + ly) * sy;
                                const size_t dcol = static_cast<size_t>(ly) * static_cast<size_t>(bx) + static_cast<size_t>(lx);
                                for (int lz = lz0; lz < lz1; ++lz) {
                                    const size_t src = srow + static_cast<size_t>(z0 + lz);
                                    const size_t src3 = src * 3;
                                    const size_t dst4 = (static_cast<size_t>(lz) * byx + dcol) * 4;
                                    out_rgba[dst4 + 0] = pk[src3 + 0];
                                    out_rgba[dst4 + 1] = pk[src3 + 1];
                                    out_rgba[dst4 + 2] = pk[src3 + 2];
                                    out_rgba[dst4 + 3] = pful[src];
                                }
                            }
                        }
                    }
                }
            }
            return 1;
        }

        const int bx2 = bx * 2, by2 = by * 2, bz2 = bz * 2;
        size_t voxels = 0;
        if (!checked_mul3(static_cast<size_t>(bx2), static_cast<size_t>(by2), static_cast<size_t>(bz2), voxels) ||
            voxels > SIZE_MAX / 4 || out_rgba_floats < voxels * 4) {
            out_dims[0] = out_dims[1] = out_dims[2] = 0;
            return 0;
        }
        out_dims[0] = bx2;
        out_dims[1] = by2;
        out_dims[2] = bz2;
        const size_t byx2 = static_cast<size_t>(by2) * static_cast<size_t>(bx2);
        const float wav = std::clamp(finite_or(wavelet_strength, 0.0f), 0.0f, 3.0f);
        static constexpr float kQMulX = 2.67f / 2.19f;
        static constexpr float kQMulY = 2.81f / 2.19f;
        static constexpr float kQMulZ = 2.93f / 2.19f;

        auto gather4 = [&](float px, float py, float pz, float& od, float& ofl, float& ot, float& ofu) {
            size_t i000;
            float w8[8];
            trilinear_basis(px, py, pz, sx, sy, i000, w8);
            const size_t idx8[8] = {
                i000, i000 + 1, i000 + sy, i000 + sy + 1,
                i000 + sx, i000 + sx + 1, i000 + sx + sy, i000 + sx + sy + 1,
            };
            od = 0.0f; ofl = 0.0f; ot = 0.0f; ofu = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const size_t p3 = idx8[k] * 3;
                const float wk = w8[k];
                od += wk * pk[p3 + 0];
                ofl += wk * pk[p3 + 1];
                ot += wk * pk[p3 + 2];
                ofu += wk * pful[idx8[k]];
            }
        };

        constexpr int kBlkX = 8, kBlkY = 8, kBlkZ = 8;
        const int nbx = (bx2 + kBlkX - 1) / kBlkX;
        const int nby = (by2 + kBlkY - 1) / kBlkY;
#if defined(_OPENMP)
        #pragma omp parallel for collapse(2) schedule(static) if (nbx * nby > 4)
#endif
        for (int bxi = 0; bxi < nbx; ++bxi) {
            for (int byi = 0; byi < nby; ++byi) {
                const int lx0 = bxi * kBlkX, lx1 = std::min(bx2, lx0 + kBlkX);
                const int ly0 = byi * kBlkY, ly1 = std::min(by2, ly0 + kBlkY);
                for (int lz0 = 0; lz0 < bz2; lz0 += kBlkZ) {
                    const int lz1 = std::min(bz2, lz0 + kBlkZ);
                    for (int lx = lx0; lx < lx1; ++lx) {
                        const float cx = static_cast<float>(x0) + 0.5f * static_cast<float>(lx) - 0.25f;
                        for (int ly = ly0; ly < ly1; ++ly) {
                            const float cy = static_cast<float>(y0) + 0.5f * static_cast<float>(ly) - 0.25f;
                            const size_t dcol = static_cast<size_t>(ly) * static_cast<size_t>(bx2) + static_cast<size_t>(lx);
                            for (int lz = lz0; lz < lz1; ++lz) {
                                const float cz = static_cast<float>(z0) + 0.5f * static_cast<float>(lz) - 0.25f;
                                float od, ofl, ot, ofu;
                                gather4(cx, cy, cz, od, ofl, ot, ofu);
                                if (wav > 1e-4f && (od > 0.01f || ofl > 0.01f || ot > 340.0f)) {
                                    const float ew = std::min(1.0f, ofl * 1.45f + od * 0.35f) * wav * 0.34f;
                                    const float fcx = (cx + static_cast<float>(origin_x)) * 0.42f;
                                    const float fcy = (cy + static_cast<float>(origin_y)) * 0.42f;
                                    const float fcz = (cz + static_cast<float>(origin_z)) * 0.42f;
                                    const float n1 = fast_tri_d(fcy + fcz * 1.37f);
                                    const float n2 = fast_tri_d(fcz + fcx * 1.43f);
                                    const float n3 = fast_tri_d(fcx + fcy * 1.29f);
                                    const float qx = fast_tri_d(fcy * 2.19f + fcz * 2.81f);
                                    const float qy = fast_tri_d(fcz * 2.19f + fcx * 2.93f);
                                    const float qz = fast_tri_d(fcx * 2.19f + fcy * 2.67f);
                                    const float sx_c = cx + ew * ((1.29f * n3 - n2) + 0.45f * (kQMulX * qz - qy));
                                    const float sy_c = cy + ew * ((1.37f * n1 - n3) + 0.45f * (kQMulY * qx - qz));
                                    const float sz_c = cz + ew * ((1.43f * n2 - n1) + 0.45f * (kQMulZ * qy - qx));
                                    gather4(sx_c, sy_c, sz_c, od, ofl, ot, ofu);
                                    if (ofl > 0.05f) {
                                        const float rim = smoothstep_f(0.05f, 0.95f, ofl);
                                        ofl = std::min(2.0f, ofl * (0.90f + 0.30f * rim));
                                    }
                                }
                                const size_t dst4 = (static_cast<size_t>(lz) * byx2 + dcol) * 4;
                                out_rgba[dst4 + 0] = (od > 1e-4f) ? od : 0.0f;
                                out_rgba[dst4 + 1] = (ofl > 1e-4f) ? ofl : 0.0f;
                                out_rgba[dst4 + 2] = (ot > 330.0f) ? ot : 0.0f;
                                out_rgba[dst4 + 3] = (ofu > 1e-4f) ? ofu : 0.0f;
                            }
                        }
                    }
                }
            }
        }
        return 1;
    }

    void step(const SolverParams& params, int out_bbox[6]) {
        const SolverParams p = sanitize_params(params);
        const float dt = p.dt;
        update_solid_mask(p);
        ensure_coarse_solids(!mg_has_any_solid);
        rebuild_active_tiles(p);
        inject_emitter(p, dt);
        propagate_and_burn_surface(p, dt);
        combustion_buoyancy_turbulence(p, dt);
        apply_thermal_and_drag(p, dt);
        apply_shredding(p, dt);
        apply_curve_and_shape_forces(p, dt);
        apply_nuclear_mushroom_dynamics(p, dt);
        vorticity_confinement(p, dt);
        apply_wavelet_turbulence(p, dt);
        apply_viscosity(p, dt);

        if (p.advection_mode == 3) {
            // Narain Advection-Reflection + Covector Circulation Preservation
            const float half_dt = 0.5f * dt;
            const size_t sx = static_cast<size_t>(ny) * static_cast<size_t>(nz);
            const size_t sy = static_cast<size_t>(nz);
            const int num_active = static_cast<int>(active_tile_list.size());
            const float refl_k = std::clamp(p.advection_reflection > 1e-3f ? p.advection_reflection : 0.88f, 0.25f, 1.0f);
            const uint8_t* __restrict ps = mg[0].solid.data();

            advect_velocity_maccormack_step(p, half_dt);
            // Save unprojected u_half into density0/fuel0/temp0 (free until advect_all runs)
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t off = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy + static_cast<size_t>(z0);
                        const size_t cnt = static_cast<size_t>(z1 - z0);
                        std::memcpy(density0.ptr + off, u.ptr + off, cnt * sizeof(float));
                        std::memcpy(fuel0.ptr + off, v.ptr + off, cnt * sizeof(float));
                        std::memcpy(temp0.ptr + off, w.ptr + off, cnt * sizeof(float));
                    }
                }
            }
            project_pressure_multigrid(p, 1);
            // Reflect velocity: u_refl = u_mid + refl_k * (u_mid - u_half)
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if (num_active > 16)
#endif
            for (int idx_t = 0; idx_t < num_active; ++idx_t) {
                int x0, y0, z0, x1, y1, z1;
                tile_interior_bounds(active_tile_list[idx_t], x0, y0, z0, x1, y1, z1);
                for (int x = x0; x < x1; ++x) {
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = static_cast<size_t>(x) * sx + static_cast<size_t>(y) * sy;
                        for (int z = z0; z < z1; ++z) {
                            const size_t i = row + static_cast<size_t>(z);
                            if (ps[i]) continue;
                            u.ptr[i] = std::clamp(u.ptr[i] + refl_k * (u.ptr[i] - density0.ptr[i]), -25.0f, 25.0f);
                            v.ptr[i] = std::clamp(v.ptr[i] + refl_k * (v.ptr[i] - fuel0.ptr[i]), -25.0f, 25.0f);
                            w.ptr[i] = std::clamp(w.ptr[i] + refl_k * (w.ptr[i] - temp0.ptr[i]), -25.0f, 25.0f);
                        }
                    }
                }
            }
            advect_velocity_maccormack_step(p, half_dt);
            project_pressure_multigrid(p);
            advect_all(p, dt, out_bbox, true);
        } else {
            project_pressure_multigrid(p);
            advect_all(p, dt, out_bbox, false);
        }

        step_dual_rest(p, dt);
        step_particles(p, dt, out_bbox);
    }
};

} // namespace

extern "C" {

int sf_params_size(void) {
    return static_cast<int>(sizeof(SolverParams));
}

int sf_get_max_particles(void) {
    return SmokeFireSolver::kMaxParticles;
}

void* sf_create(int nx, int ny, int nz) {
    try {
        return new SmokeFireSolver(nx, ny, nz);
    } catch (...) {
        return nullptr;
    }
}

void sf_destroy(void* handle) {
    delete static_cast<SmokeFireSolver*>(handle);
}

void sf_reset(void* handle) {
    if (!handle) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->reset();
    } catch (...) {
    }
}

void sf_get_dims(void* handle, int out_dims[3]) {
    if (!handle || !out_dims) return;
    auto* s = static_cast<SmokeFireSolver*>(handle);
    out_dims[0] = s->nx;
    out_dims[1] = s->ny;
    out_dims[2] = s->nz;
}

void sf_set_solid_mask(void* handle, const uint8_t* mask) {
    if (!handle || !mask) return;
    auto* s = static_cast<SmokeFireSolver*>(handle);
    for (size_t i = 0; i < s->n; ++i) {
        const uint8_t v = mask[i] ? 1 : 0;
        s->custom_solid[i] = v;
        s->mg[0].solid[i] = v;
    }
    s->last_has_collider = 2;
    s->mg_coarse_solid_dirty = true;
    s->tiles_need_full_scan = true;
}

void sf_set_emitter_mask(void* handle, const uint8_t* mask) {
    if (!handle || !mask) return;
    auto* s = static_cast<SmokeFireSolver*>(handle);
    std::memcpy(s->emitter_mask.data(), mask, s->n);
    s->tiles_need_full_scan = true;
}

void sf_set_solid_velocity(void* handle, const float* vx, const float* vy, const float* vz) {
    if (!handle) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->set_solid_velocity(vx, vy, vz);
    } catch (...) {
    }
}

void sf_set_burnable_mask(void* handle, const uint8_t* mask, float initial_fuel) {
    if (!handle) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->set_burnable_mask(mask, initial_fuel);
    } catch (...) {
    }
}

void sf_shift_voxels(void* handle, int sx, int sy, int sz) {
    if (!handle) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->shift_voxels(sx, sy, sz);
    } catch (...) {
    }
}

void sf_reframe(void* handle, int new_nx, int new_ny, int new_nz, int shift_x, int shift_y, int shift_z) {
    if (!handle) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->reframe(new_nx, new_ny, new_nz, shift_x, shift_y, shift_z);
    } catch (...) {
    }
}

void sf_set_origin(void* handle, int ox, int oy, int oz) {
    if (!handle) return;
    static_cast<SmokeFireSolver*>(handle)->set_origin(ox, oy, oz);
}

void sf_get_origin(void* handle, int out_origin[3]) {
    if (!handle || !out_origin) return;
    auto* s = static_cast<SmokeFireSolver*>(handle);
    out_origin[0] = s->origin_x;
    out_origin[1] = s->origin_y;
    out_origin[2] = s->origin_z;
}

void sf_set_world_floor(void* handle, int enabled, int floor_voxel_z) {
    if (!handle) return;
    static_cast<SmokeFireSolver*>(handle)->set_world_floor(enabled, floor_voxel_z);
}

float* sf_get_packed_particle_temps(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->packed_particle_temp.ptr : nullptr;
}

void sf_get_flame_light_info(void* handle, float out_info[4]) {
    if (!handle || !out_info) return;
    auto* s = static_cast<SmokeFireSolver*>(handle);
    for (int k = 0; k < 4; ++k) out_info[k] = s->flame_light_info[k];
}

void sf_set_curve_guide(
    void* handle,
    const float* pts_and_tans,
    int count,
    const float dom_min[3],
    float dx,
    float tube_radius,
    int cyclic
) {
    if (!handle || !dom_min) return;
    if (count < 0 || count > 1000000) return;
    if (count > 0 && !pts_and_tans) return;
    if (!std::isfinite(dom_min[0]) || !std::isfinite(dom_min[1]) || !std::isfinite(dom_min[2])) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->set_curve_guide(pts_and_tans, count, dom_min, dx, tube_radius, cyclic);
    } catch (...) {
    }
}

void sf_step(void* handle, const SolverParams* params, int out_bbox[6]) {
    if (!handle || !params || !out_bbox) return;
    out_bbox[0] = out_bbox[1] = out_bbox[2] = 0;
    out_bbox[3] = out_bbox[4] = out_bbox[5] = 0;
    SolverParams local;
    std::memcpy(&local, params, sizeof(SolverParams));
    try {
        static_cast<SmokeFireSolver*>(handle)->step(local, out_bbox);
    } catch (...) {
    }
}

void sf_pack_active_bbox(void* handle, const int bbox[6], float* out_dft, float* out_rest, int pack_rest) {
    if (!handle || !bbox || !out_dft) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->pack_active_bbox(bbox, out_dft, out_rest, pack_rest);
    } catch (...) {
    }
}

int sf_pack_active_bbox_checked(
    void* handle,
    const int bbox[6],
    float* out_dft,
    size_t out_dft_floats,
    float* out_rest,
    size_t out_rest_floats,
    int pack_rest
) {
    if (!handle || !bbox || !out_dft) return 0;
    try {
        return static_cast<SmokeFireSolver*>(handle)->pack_active_bbox(
            bbox, out_dft, out_rest, pack_rest, out_dft_floats, out_rest_floats
        );
    } catch (...) {
        return 0;
    }
}

void sf_pack_active_bbox_upres2x(
    void* handle,
    const int bbox[6],
    int out_bbox2x[6],
    float* out_dft2x,
    float* out_rest2x,
    int pack_rest,
    float wavelet_strength
) {
    if (!handle || !bbox || !out_bbox2x || !out_dft2x) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->pack_active_bbox_upres2x(
            bbox, out_bbox2x, out_dft2x, out_rest2x, pack_rest, wavelet_strength
        );
    } catch (...) {
    }
}

int sf_pack_active_bbox_upres2x_checked(
    void* handle,
    const int bbox[6],
    int out_bbox2x[6],
    float* out_dft2x,
    size_t out_dft_floats,
    float* out_rest2x,
    size_t out_rest_floats,
    int pack_rest,
    float wavelet_strength
) {
    if (!handle || !bbox || !out_bbox2x || !out_dft2x) return 0;
    try {
        return static_cast<SmokeFireSolver*>(handle)->pack_active_bbox_upres2x(
            bbox, out_bbox2x, out_dft2x, out_rest2x, pack_rest, wavelet_strength, out_dft_floats, out_rest_floats
        );
    } catch (...) {
        return 0;
    }
}

void sf_pack_active_bbox_rgba(
    void* handle,
    const int bbox[6],
    int out_dims[3],
    float* out_rgba,
    int use_upres2x,
    float wavelet_strength
) {
    if (!handle || !bbox || !out_dims || !out_rgba) return;
    try {
        static_cast<SmokeFireSolver*>(handle)->pack_active_bbox_rgba(
            bbox, out_dims, out_rgba, use_upres2x, wavelet_strength
        );
    } catch (...) {
    }
}

int sf_pack_active_bbox_rgba_checked(
    void* handle,
    const int bbox[6],
    int out_dims[3],
    float* out_rgba,
    size_t out_rgba_floats,
    int use_upres2x,
    float wavelet_strength
) {
    if (!handle || !bbox || !out_dims || !out_rgba) return 0;
    try {
        return static_cast<SmokeFireSolver*>(handle)->pack_active_bbox_rgba(
            bbox, out_dims, out_rgba, use_upres2x, wavelet_strength, out_rgba_floats
        );
    } catch (...) {
        return 0;
    }
}

float* sf_get_density(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->density.ptr : nullptr;
}

float* sf_get_temperature(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->temp.ptr : nullptr;
}

float* sf_get_flame(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->flame.ptr : nullptr;
}

float* sf_get_fuel(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->fuel.ptr : nullptr;
}

float* sf_get_packed_dft(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->packed_dft.ptr : nullptr;
}

float* sf_get_velocity_x(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->u.ptr : nullptr;
}

float* sf_get_velocity_y(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->v.ptr : nullptr;
}

float* sf_get_velocity_z(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->w.ptr : nullptr;
}

int sf_get_particle_count(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->active_particle_count : 0;
}

float* sf_get_packed_particles(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->packed_particles.ptr : nullptr;
}

float* sf_get_packed_particle_velocities(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->packed_particle_vel.ptr : nullptr;
}

float* sf_get_packed_rest(void* handle) {
    if (!handle) return nullptr;
    try {
        auto* s = static_cast<SmokeFireSolver*>(handle);
        s->ensure_rest_buffers();
        return s->packed_rest.ptr;
    } catch (...) {
        return nullptr;
    }
}

float* sf_get_divergence(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->mg[0].rhs.ptr : nullptr;
}

int sf_get_active_tile_count(void* handle) {
    return handle ? static_cast<int>(static_cast<SmokeFireSolver*>(handle)->active_tile_list.size()) : 0;
}

int sf_get_total_tile_count(void* handle) {
    return handle ? static_cast<SmokeFireSolver*>(handle)->ntiles : 0;
}

int sf_simd_tier(void) {
    return static_cast<int>(active_simd_tier());
}

const char* sf_active_simd_name(void) {
    switch (active_simd_tier()) {
        case SimdTier::AVX512_FMA: return "AVX-512+FMA";
        case SimdTier::AVX2_FMA:   return "AVX2+FMA";
        default:                     return "Scalar";
    }
}

const char* sf_backend_info(void) {
#if defined(_OPENMP)
    switch (active_simd_tier()) {
        case SimdTier::AVX512_FMA: return "C++26 AVX-512+FMA+OpenMP SparseTile 3-Level Multigrid";
        case SimdTier::AVX2_FMA:   return "C++26 AVX2+FMA+OpenMP SparseTile 3-Level Multigrid";
        default:                     return "C++26 OpenMP SparseTile 3-Level Multigrid";
    }
#else
    switch (active_simd_tier()) {
        case SimdTier::AVX512_FMA: return "C++26 AVX-512+FMA SparseTile 3-Level Multigrid";
        case SimdTier::AVX2_FMA:   return "C++26 AVX2+FMA SparseTile 3-Level Multigrid";
        default:                     return "C++26 Scalar SparseTile 3-Level Multigrid";
    }
#endif
}

} // extern "C"
