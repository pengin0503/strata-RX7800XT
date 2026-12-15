// src/kernels/cuda/elementwise.cu - P2.S5 + PR #19 W2-04 + Wave 2 Lane 4: Wave32 roofline glue & superfusion.
#include "strata/kernels/elementwise.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mapped_copy_grid.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int kWarpSize = 32;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xFFFFFFFFull;
constexpr int kRx7800XtMaxGrid = 120;  // 2 workgroups/CU across 60 CUs
#else
constexpr unsigned kWarpFullMask = 0xFFFFFFFFu;
constexpr int kRx7800XtMaxGrid = 64;
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "elementwise.cu requires Wave32 (gfx1101)");
#endif

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_EW_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_EW_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#define STRATA_EW_DPP_WAVE32 1
#else
#define STRATA_EW_DPP_WAVE32 0
#endif

inline int ew_strtol_env(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline bool ew_is_gfx1101(int dev) {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int8_t> per_dev[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) dev;
    return false;
#endif
}

// STRATA_GFX11_ACT_SUPERFUSE: default ON on gfx1101 via lock-free std::atomic + std::strtol parser.
inline bool ew_act_superfuse_enabled() {
    static std::atomic<int> env_cache{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const int tri = strata::common::detail::env_flag_tristate("STRATA_GFX11_ACT_SUPERFUSE");
        if (tri >= 0) {
            env = tri;
        } else {
            const char* raw = std::getenv("STRATA_GFX11_ACT_SUPERFUSE");
            env = (raw != nullptr && raw[0] != '\0')
                      ? (ew_strtol_env("STRATA_GFX11_ACT_SUPERFUSE", 1) != 0 ? 1 : 0)
                      : -1;
        }
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return ew_is_gfx1101(dev);
}

struct alignas(4) EwBlockQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(EwBlockQ81) == 36, "EwBlockQ81 must match 36-byte block_q8_1 layout");

__device__ __forceinline__ float wave32_sum(float v) {
#if STRATA_EW_DPP_WAVE32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off);
    return v;
#endif
}

template <int O>
__device__ __forceinline__ float ew_wave32_xor_zero(float v) {
#if STRATA_EW_DPP_WAVE32
    static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | O, 0xF, 0xF, true));
#else
    return __shfl_xor_sync(kWarpFullMask, v, O, 32);
#endif
}

__device__ __forceinline__ float ew_wave32_max_sub8(float v) {
    v = fmaxf(v, ew_wave32_xor_zero<4>(v));
    v = fmaxf(v, ew_wave32_xor_zero<2>(v));
    v = fmaxf(v, ew_wave32_xor_zero<1>(v));
    return v;
}

__device__ __forceinline__ float ew_wave32_sum_sub8(float v) {
    v += ew_wave32_xor_zero<4>(v);
    v += ew_wave32_xor_zero<2>(v);
    v += ew_wave32_xor_zero<1>(v);
    return v;
}

__device__ __forceinline__ void doorbell_signal_seq(uint32_t* seq) {
    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: on RDNA3/4 flush volatile doorbell past L2/MALL to host
    __threadfence_system();
#endif
}

__device__ __forceinline__ void copy_vec_block(const float* __restrict__ x, float* x_out, int n) {
    if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) x_out & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xo4 = reinterpret_cast<float4*>(x_out);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) xo4[i] = x4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    }
}

inline bool is_aligned_f4(const void* a, const void* b, int64_t n) {
    return a != nullptr && b != nullptr && (n & 3) == 0 && ((uintptr_t) a & 15u) == 0u && ((uintptr_t) b & 15u) == 0u;
}

inline void require_aligned_f4(const char* what, const void* a, const void* b, int64_t n) {
    if (!is_aligned_f4(a, b, n)) {
        std::fprintf(stderr, "%s: count/width must be a multiple of 4 and both pointers 16-byte aligned\n", what);
        std::exit(1);
    }
}

inline unsigned grid_for(int64_t n, int threads = THREADS) { return (unsigned) ((n + threads - 1) / threads); }

inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void finish_launch(const char* what, void* stream) {
    check_launch(what);
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline bool universal_fused_act_enabled() {
    const char* e = std::getenv("STRATA_UNIVERSAL_FUSED_ACT");
    if (!e || !e[0]) return false;
    auto eq_ci = [](const char* a, const char* b) {
        for (; *a && *b; ++a, ++b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
            if (ca != *b) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(e, "1") || eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
embedding_gather_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                        const float* __restrict__ offsets, int64_t n, int code_bits, int code_bias,
                        int group_elems, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), scales[group]);
    out[i] = __fadd_rn(product, offsets ? offsets[group] : 0.0f);
}

__device__ __forceinline__ float softplus_dev(float x) {
    if (isnan(x)) return x;
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x > 20.0f ? x : log1pf(expf(x));
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t n, int64_t h_v) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t h = (n == h_v) ? i : (i % h_v);
    gate[i] = softplus_dev(alpha[i] + __ldg(dt + h)) * __ldg(ssm_a + h);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
gdn_gate_f4_kernel(const float4* __restrict__ alpha, const float4* __restrict__ dt,
                   const float4* __restrict__ ssm_a, float4* __restrict__ gate, int64_t n4, int64_t hv4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int64_t h = (n4 == hv4) ? i : (i % hv4);
    const float4 a = alpha[i], d = __ldg(dt + h), s = __ldg(ssm_a + h);
    gate[i] = make_float4(softplus_dev(a.x + d.x) * s.x, softplus_dev(a.y + d.y) * s.y,
                          softplus_dev(a.z + d.z) * s.z, softplus_dev(a.w + d.w) * s.w);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
scale_f4_kernel(float4* __restrict__ x, int64_t n4, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = x[i];
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        x[i] = v;
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
add_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
add_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 d = dst[i];
        const float4 s = src[i];
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        dst[i] = d;
    }
}

template <bool Bf16>
__device__ __forceinline__ uint16_t convert_half16(float v) {
    if constexpr (Bf16) return bf16_from_f32(v);
    else return f16_from_f32(v);
}

template <bool Bf16>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_half16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = convert_half16<Bf16>(x[i]);
}

template <bool Bf16>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_half16_f4_kernel(const float4* __restrict__ x, uint2* __restrict__ y, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        y[i] = make_uint2((uint32_t) convert_half16<Bf16>(v.x) | ((uint32_t) convert_half16<Bf16>(v.y) << 16),
                          (uint32_t) convert_half16<Bf16>(v.z) | ((uint32_t) convert_half16<Bf16>(v.w) << 16));
    }
}

// Wave 2 Lane 4: 16B uint4 store (8 half16 elements per thread from two float4 loads).
template <bool Bf16>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_half16_f4x2_kernel(const float4* __restrict__ x, uint4* __restrict__ y, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        const float4 a = x[i * 2];
        const float4 b = x[i * 2 + 1];
        y[i] = make_uint4((uint32_t) convert_half16<Bf16>(a.x) | ((uint32_t) convert_half16<Bf16>(a.y) << 16),
                          (uint32_t) convert_half16<Bf16>(a.z) | ((uint32_t) convert_half16<Bf16>(a.w) << 16),
                          (uint32_t) convert_half16<Bf16>(b.x) | ((uint32_t) convert_half16<Bf16>(b.y) << 16),
                          (uint32_t) convert_half16<Bf16>(b.z) | ((uint32_t) convert_half16<Bf16>(b.w) << 16));
    }
}

template <bool Fast>
__device__ __forceinline__ float silu_op(float v) {
    if constexpr (Fast) {
        if (isnan(v)) return v;
        if (!isfinite(v)) return v > 0.0f ? v : 0.0f;
        if (v >= 88.0f) return v;
        if (v <= -88.0f) return 0.0f;
        return __fdividef(v, 1.0f + __expf(-v));
    } else {
        const double d = (double) v;
        return (float) (d / (1.0 + exp(-d)));
    }
}

template <bool Fast>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, Fast ? 4 : 2)
silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_op<Fast>(x[i]);
}

template <bool Fast>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, Fast ? 4 : 2)
silu_f4_kernel(float4* __restrict__ x, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    x[i] = make_float4(silu_op<Fast>(v.x), silu_op<Fast>(v.y), silu_op<Fast>(v.z), silu_op<Fast>(v.w));
}

// Wave 2 Lane 4: 1-read/1-write fused silu(gate) * up -> block_q8_1 (8 lanes/block, safe Wave32 DPP).
template <bool Fast>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
silu_mul_q8_1_superfuse_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                               float4* __restrict__ out, EwBlockQ81* __restrict__ q8_1_out, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((i & ~31LL) >= n4) return;  // warp-uniform exit for safe DPP/shuffle
    const bool active = i < n4;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 g = gate[i];
        const float4 u = up[i];
        v = make_float4(silu_op<Fast>(g.x) * u.x, silu_op<Fast>(g.y) * u.y,
                        silu_op<Fast>(g.z) * u.z, silu_op<Fast>(g.w) * u.w);
        if (out != nullptr) out[i] = v;
    }
    const float lmax = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float lsum = (v.x + v.y) + (v.z + v.w);
    const float amax = ew_wave32_max_sub8(lmax);
    const float sum = ew_wave32_sum_sub8(lsum);
    if (!active) return;
    const int sub = (int) (i & 7);
    EwBlockQ81* blk = q8_1_out + (i >> 3);
    const float d = q8_1_finite(amax / 127.0f);
    if (sub == 0) blk->ds = q8_1_ds(d, sum);
    const uint32_t packed =
        (uint32_t) (uint8_t) q8_1_quant(v.x, d, amax) |
        ((uint32_t) (uint8_t) q8_1_quant(v.y, d, amax) << 8) |
        ((uint32_t) (uint8_t) q8_1_quant(v.z, d, amax) << 16) |
        ((uint32_t) (uint8_t) q8_1_quant(v.w, d, amax) << 24);
    __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
}

__device__ __forceinline__ float rms_inv_from_acc(float acc, float cols_f, float eps, int lane) {
    acc = wave32_sum(acc);
#if STRATA_EW_DPP_WAVE32
    (void) lane;
    const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
    return (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
#else
    float inv = 0.0f;
    if (lane == 0) {
        const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
        inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
    }
    return __shfl_sync(kWarpFullMask, inv, 0);
#endif
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                         int64_t cols, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float* r = x + row * cols;
    constexpr int kRegCap = 8;
    float reg[kRegCap];
    float acc = 0.0f;
    const bool cached = (cols <= (int64_t) (kRegCap * kWarpSize));
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegCap; ++k) {
            if ((int64_t) k * kWarpSize >= cols) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            const float v = (c < cols) ? r[c] : 0.0f;
            reg[k] = v;
            acc += v * v;
        }
    } else {
        for (int64_t c = lane; c < cols; c += kWarpSize) {
            const float v = r[c];
            acc += v * v;
        }
    }
    const float inv = rms_inv_from_acc(acc, (float) cols, eps, lane);
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegCap; ++k) {
            if ((int64_t) k * kWarpSize >= cols) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            if (c < cols) r[c] = (w ? reg[k] * __ldg(w + c) : reg[k]) * inv;
        }
    } else {
        for (int64_t c = lane; c < cols; c += kWarpSize) r[c] = (w ? r[c] * __ldg(w + c) : r[c]) * inv;
    }
}

__device__ __forceinline__ float4 rms_scale_f4(float4 v, const float4* __restrict__ w, int64_t c, float inv) {
    if (w != nullptr) {
        const float4 wc = __ldg(w + c);
        return make_float4((v.x * wc.x) * inv, (v.y * wc.y) * inv, (v.z * wc.z) * inv, (v.w * wc.w) * inv);
    }
    return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_f4_kernel(float4* __restrict__ x, const float4* __restrict__ w, int64_t rows,
                            int64_t cols4, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float4* r = x + row * cols4;
    constexpr int kRegF4 = 4;
    float4 reg[kRegF4];
    float acc = 0.0f;
    const bool cached = (cols4 <= (int64_t) (kRegF4 * kWarpSize));
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            const float4 v = (c < cols4) ? r[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[k] = v;
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) {
            const float4 v = r[c];
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float inv = rms_inv_from_acc(acc, (float) (cols4 << 2), eps, lane);
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            if (c < cols4) r[c] = rms_scale_f4(reg[k], w, c, inv);
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) r[c] = rms_scale_f4(r[c], w, c, inv);
    }
}

// Wave 2 Lane 4: 1-read/1-write fused rms_norm_weighted -> block_q8_1 (1 Wave32/row, zero LDS).
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_q8_1_superfuse_kernel(const float4* __restrict__ x, const float4* __restrict__ w,
                                        float4* __restrict__ x_out, EwBlockQ81* __restrict__ q8_1_out,
                                        int64_t rows, int64_t cols4, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int sub = lane & 7;
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const float4* r_in = x + row * cols4;
    float4* r_out = (x_out != nullptr) ? (x_out + row * cols4) : nullptr;
    EwBlockQ81* q8_row = q8_1_out + row * (cols4 >> 3);

    constexpr int kRegF4 = 4;
    float4 reg[kRegF4];
    float acc = 0.0f;
    const bool cached = (cols4 <= (int64_t) (kRegF4 * kWarpSize));
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            const float4 v = (c < cols4) ? r_in[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[k] = v;
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) {
            const float4 v = r_in[c];
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float inv = rms_inv_from_acc(acc, (float) (cols4 << 2), eps, lane);

    auto emit_q8_1 = [&](int64_t c, float4 v) {
        const bool active = c < cols4;
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            y = rms_scale_f4(v, w, c, inv);
            if (r_out != nullptr) r_out[c] = y;
        }
        const float lmax = fmaxf(fmaxf(0.0f, fabsf(y.x)), fmaxf(fabsf(y.y), fmaxf(fabsf(y.z), fabsf(y.w))));
        const float lsum = (y.x + y.y) + (y.z + y.w);
        const float amax = ew_wave32_max_sub8(lmax);
        const float sum = ew_wave32_sum_sub8(lsum);
        if (!active) return;
        EwBlockQ81* blk = q8_row + (c >> 3);
        const float d = q8_1_finite(amax / 127.0f);
        if (sub == 0) blk->ds = q8_1_ds(d, sum);
        const uint32_t packed =
            (uint32_t) (uint8_t) q8_1_quant(y.x, d, amax) |
            ((uint32_t) (uint8_t) q8_1_quant(y.y, d, amax) << 8) |
            ((uint32_t) (uint8_t) q8_1_quant(y.z, d, amax) << 16) |
            ((uint32_t) (uint8_t) q8_1_quant(y.w, d, amax) << 24);
        __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
    };

    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            emit_q8_1((int64_t) lane + (int64_t) k * kWarpSize, reg[k]);
        }
    } else {
        for (int64_t base = 0; base < cols4; base += kWarpSize) {
            const int64_t c = base + lane;
            const float4 v = (c < cols4) ? r_in[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            emit_q8_1(c, v);
        }
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
scatter_rows_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows, int64_t w4) {
    const int64_t r = blockIdx.x;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1, 1) doorbell_ring_kernel(uint32_t* seq) {
    __threadfence_system();
    doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1, 1)
doorbell_wait_kernel(const volatile uint32_t* flag, const volatile uint32_t* seq) {
    const uint32_t want = *seq;
    while (*flag != want) strata_spin_pause();
    __threadfence_system();
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = const_cast<const float4*>(src)[i];
}

template <bool MaskHits>
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                             const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                             const volatile uint32_t* wait_flag = nullptr, uint32_t wait_value = 0) {
    const int row = blockIdx.x;
    __shared__ __align__(16) int hit;
    if (threadIdx.x == 0) {
        if (wait_flag != nullptr) {
#if defined(__HIPCC__) && defined(_WIN32)
            uint32_t tdr_spins = 0;
            while (*wait_flag < wait_value) {
                strata_spin_pause();
                if (++tdr_spins > 60000000u) break;  // Win11 WDDM TDR safety guard (< 2s TdrDelay)
            }
#else
            while (*wait_flag < wait_value) strata_spin_pause();
#endif
            __threadfence_system();
        }
        int h = 0;
        if constexpr (MaskHits) {
            const int c = *count;
            for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        }
        hit = h;
    }
    __syncthreads();  // Full VMEM/system-fence visibility required before reading host-mapped src
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = const_cast<const float4*>(sr)[i];
    }
}

template <bool ExplicitValue>
__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                        float* w_out, uint32_t* seq, uint32_t value) {
    copy_vec_block(x, x_out, n);
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr && w != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (ExplicitValue) {
            *(volatile uint32_t*) seq = value;
            __threadfence_system();
        } else {
            doorbell_signal_seq(seq);
        }
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                            float* x_out, int32_t* ids_out, uint32_t* seq) {
    int any_miss = 0;
    if ((int) threadIdx.x < k) {
        const int32_t id = ids[threadIdx.x];
        ids_out[threadIdx.x] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        copy_vec_block(x, x_out, n);
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// Wave 2 Lane 4: 16B uint4 vectorized mapped int32 copy.
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_i32_from_mapped_u4_kernel(uint4* __restrict__ dst, const volatile uint4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = const_cast<const uint4*>(src)[i];
}

struct MappedCopies { MappedCopy c[8]; };

__device__ __forceinline__ void copy_mapped_range(MappedCopy c, int64_t i0, int64_t st) {
    if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15u) == 0u && ((uintptr_t) c.src & 15u) == 0u) {
        const volatile float4* s = (const volatile float4*) c.src;
        for (int64_t i = i0; i < (c.words >> 2); i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_packed_kernel(MappedCopies a, MappedCopyGrid g) {
    unsigned slot = 0;
    while (slot < 7 && blockIdx.x >= g.end[slot]) ++slot;
    const unsigned first = slot ? g.end[slot - 1] : 0;
    const int64_t i0 = (int64_t) (blockIdx.x - first) * blockDim.x + threadIdx.x;
    const int64_t st = (int64_t) (g.end[slot] - first) * blockDim.x;
    copy_mapped_range(a.c[slot], i0, st);
}

template <bool Compact>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_multi_kernel(MappedCopies a, MappedGrid grid) {
    MappedGrid::Slice slice{(int) blockIdx.y, (int) blockIdx.x, (int) gridDim.x};
    if constexpr (Compact) slice = grid.locate((int) blockIdx.x);
    const MappedCopy c = a.c[slice.copy];
    copy_mapped_range(c, (int64_t) slice.local * blockDim.x + threadIdx.x,
                      (int64_t) slice.width * blockDim.x);
}

template <bool Bf16>
void f32_to_half16_bulk_impl(const char* what, const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if (ew_act_superfuse_enabled() && (n & 7) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) y & 15u) == 0u) {
        const int64_t n8 = n >> 3;
        to_half16_f4x2_kernel<Bf16><<<grid_for(n8), THREADS, 0, (cudaStream_t) stream>>>((const float4*) x, (uint4*) y, n8);
    } else if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) y & 7u) == 0u) {
        const int64_t n4 = n >> 2;
        to_half16_f4_kernel<Bf16><<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((const float4*) x, (uint2*) y, n4);
    } else {
        to_half16_kernel<Bf16><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    }
    finish_launch(what, stream);
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0 || code_bits <= 0 || code_bits > 8 || (8 % code_bits) != 0 || group_elems <= 0) return;
    embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
    if ((h_v & 3) == 0 && is_aligned_f4(alpha, gate, n) && is_aligned_f4(dt, ssm_a, h_v)) {
        const int64_t n4 = n >> 2;
        gdn_gate_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>(
            (const float4*) alpha, (const float4*) dt, (const float4*) ssm_a, (float4*) gate, n4, h_v >> 2);
    } else {
        gdn_gate_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, n, h_v);
    }
    finish_launch("gdn_gate", stream);
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    if (is_aligned_f4(x, x, n)) {
        const int64_t n4 = n >> 2;
        scale_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4, s);
    } else {
        scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    }
    finish_launch("scale_inplace", stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (is_aligned_f4(dst, src, n)) {
        const int64_t n4 = n >> 2;
        add_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    } else {
        add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    }
    finish_launch("add_inplace", stream);
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    f32_to_half16_bulk_impl<false>("f32_to_f16_bulk", x, y, n, stream);
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    f32_to_half16_bulk_impl<true>("f32_to_bf16_bulk", x, y, n, stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const bool fast_act = universal_fused_act_enabled();
    if (is_aligned_f4(x, x, n)) {
        const int64_t n4 = n >> 2;
        if (fast_act) silu_f4_kernel<true><<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4);
        else silu_f4_kernel<false><<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4);
    } else {
        if (fast_act) silu_kernel<true><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
        else silu_kernel<false><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    }
    finish_launch("silu_inplace", stream);
}

void silu_mul_q8_1_superfuse(const float* gate, const float* up, float* out, uint8_t* q8_1_blocks,
                             int64_t n, void* stream) {
    if (n <= 0 || q8_1_blocks == nullptr) return;
    if ((n & 31) != 0 || !is_aligned_f4(gate, up, n) || (out != nullptr && !is_aligned_f4(out, gate, n)) ||
        ((uintptr_t) q8_1_blocks & 3u) != 0u || !ew_act_superfuse_enabled()) {
        std::fprintf(stderr, "silu_mul_q8_1_superfuse: requires 16B alignment, n%%32==0, and superfuse enabled\n");
        std::exit(1);
    }
    const int64_t n4 = n >> 2;
    const bool fast_act = universal_fused_act_enabled();
    if (fast_act) {
        silu_mul_q8_1_superfuse_kernel<true><<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>(
            (const float4*) gate, (const float4*) up, (float4*) out, (EwBlockQ81*) q8_1_blocks, n4);
    } else {
        silu_mul_q8_1_superfuse_kernel<false><<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>(
            (const float4*) gate, (const float4*) up, (float4*) out, (EwBlockQ81*) q8_1_blocks, n4);
    }
    finish_launch("silu_mul_q8_1_superfuse", stream);
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0 || width <= 0) return;
    if (rows == nullptr) { std::fprintf(stderr, "scatter_rows_f32: null rows\n"); std::exit(1); }
    require_aligned_f4("scatter_rows_f32", dst, src, width);
    scatter_rows_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width >> 2);
    check_launch("scatter_rows_f32");
}

void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0 || width <= 0) return;
    require_aligned_f4("copy_rows_from_mapped", dst, src, width);
    copy_rows_from_mapped_kernel<true><<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count);
    check_launch("copy_rows_from_mapped");
}

void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0 || width <= 0) return;
    require_aligned_f4("copy_rows_from_mapped_after", dst, src, width);
    copy_rows_from_mapped_kernel<true><<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count, (const volatile uint32_t*) flag, value);
    check_launch("copy_rows_from_mapped_after");
}

void copy_unmasked_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src,
                                         int64_t rows, int64_t width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    require_aligned_f4("copy_unmasked_rows_from_mapped_after", dst, src, width);
    copy_rows_from_mapped_kernel<false><<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width >> 2, nullptr, nullptr,
        (const volatile uint32_t*) flag, value);
    check_launch("copy_unmasked_rows_from_mapped_after");
}

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    require_aligned_f4("copy_from_mapped", dst, src, n);
    const int64_t n4 = n >> 2;
    const int blocks = (int) ((n4 + 255) / 256 < kRx7800XtMaxGrid ? (n4 + 255) / 256 : kRx7800XtMaxGrid);
    copy_from_mapped_kernel<<<blocks, THREADS, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish: k out of range\n"); std::exit(1); }
    doorbell_publish_kernel<true><<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq, value);
    check_launch("doorbell_publish_value");
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish: k out of range\n"); std::exit(1); }
    doorbell_publish_kernel<false><<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq, 0u);
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish_res: k out of range\n"); std::exit(1); }
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, d_res, n_expert, (int) n, (int) k, x_out, ids_out, d_seq);
    check_launch("doorbell_publish_res");
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (ew_act_superfuse_enabled() && is_aligned_f4(dst, src, n)) {
        const int64_t n4 = n >> 2;
        const unsigned bx = (unsigned) ((n4 + 127) / 128 < kRx7800XtMaxGrid ? (n4 + 127) / 128 : kRx7800XtMaxGrid);
        copy_i32_from_mapped_u4_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
            (uint4*) dst, (const volatile uint4*) src, n4);
    } else {
        const unsigned bx = (unsigned) ((n + 127) / 128 < kRx7800XtMaxGrid ? (n + 127) / 128 : kRx7800XtMaxGrid);
        copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile int32_t*) src, n);
    }
    check_launch("copy_i32_from_mapped");
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0 || copies == nullptr) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    const char* multi_e = std::getenv("STRATA_MTP_MULTI_COPY");
    if (multi_e != nullptr && multi_e[0] == '0') {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && is_aligned_f4(c.dst, c.src, c.words))
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            else
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
        }
        return;
    }
    MappedCopies a{};
    MappedGrid grid{};
    int widest = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        const int start = grid.total;
        grid.add(i, copies[i].words);
        if (grid.total - start > widest) widest = grid.total - start;
    }
    if (!grid.total) return;
    const char* packed = std::getenv("STRATA_MTP_MULTI_COPY_PACK_GRID");
    if (packed && packed[0] == '1' && packed[1] == '\0') {
        int64_t most = 0;
        for (int i = 0; i < n; ++i)
            if (copies[i].words > most) most = copies[i].words;
        const int64_t units = (most + 3) / 4;
        const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
        const unsigned legacy_blocks = (bx < 1 ? 1 : bx) * (unsigned) n;
        const MappedCopyGrid g = mapped_copy_grid(copies, n, THREADS);
        if (g.blocks && g.blocks < legacy_blocks) {
            copy_from_mapped_packed_kernel<<<g.blocks, THREADS, 0, (cudaStream_t) stream>>>(a, g);
            check_launch("copy_from_mapped_packed");
            return;
        }
    }
    // Keep the direct 2-D dispatch for equal sizes, especially tiny inputs.
    if (grid.total == widest * n)
        copy_from_mapped_multi_kernel<false><<<dim3(widest, n), THREADS, 0, (cudaStream_t) stream>>>(a, grid);
    else
        copy_from_mapped_multi_kernel<true><<<grid.total, THREADS, 0, (cudaStream_t) stream>>>(a, grid);
    check_launch("copy_from_mapped_multi");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
    doorbell_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq);
    finish_launch("doorbell_ring", stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    constexpr unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
    if (cols > 256 && (ew_act_superfuse_enabled() || universal_fused_act_enabled()) &&
        is_aligned_f4(x, w ? w : x, cols)) {
        rms_norm_weighted_f4_kernel<<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
            (float4*) x, (const float4*) w, rows, cols >> 2, eps);
    } else {
        rms_norm_weighted_kernel<<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
            x, w, rows, cols, eps);
    }
    finish_launch("rms_norm_weighted", stream);
}

void rms_norm_weighted_q8_1_superfuse(const float* x, const float* w, float* x_out, uint8_t* q8_1_blocks,
                                      int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0 || q8_1_blocks == nullptr) return;
    if ((cols & 31) != 0 || !is_aligned_f4(x, w ? w : x, cols) ||
        (x_out != nullptr && !is_aligned_f4(x_out, x, cols)) ||
        ((uintptr_t) q8_1_blocks & 3u) != 0u || !ew_act_superfuse_enabled()) {
        std::fprintf(stderr, "rms_norm_weighted_q8_1_superfuse: requires 16B alignment, cols%%32==0, and superfuse enabled\n");
        std::exit(1);
    }
    constexpr unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
    rms_norm_weighted_q8_1_superfuse_kernel<<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
        (const float4*) x, (const float4*) w, (float4*) x_out, (EwBlockQ81*) q8_1_blocks,
        rows, cols >> 2, eps);
    finish_launch("rms_norm_weighted_q8_1_superfuse", stream);
}

}  // namespace strata::kernels
