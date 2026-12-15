// src/kernels/cuda/shared_expert.cu - P2.S2: the shared expert.
//
// RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 HIP) exclusive:
//   - Pure Wave32 DPP FP64 butterfly reduction in warp_sum_d + STRATA_HIP_LDS_BARRIER().
//   - Wave32 __launch_bounds__, 128-bit float4/uint4 __ldg vectorization, dynamic env toggles,
//     and zero redundant cudaDeviceSynchronize() stalls (Delta-KLD = 0).
#include "strata/kernels/shared_expert.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr int THREADS = 128;
constexpr int kSeWave32Threads = 256;
constexpr int kScalarGateThreads = 256;
constexpr int kSeGfx1101Cus = 60;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

#if defined(__gfx1101__) || (defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32)
#define STRATA_SE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_SE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Lock-free tri-state env parser via std::strtol (never static const getenv, never atoi(getenv)).
inline int se_parse_env_tristate(const char* name) noexcept {
    const int st = strata::common::detail::env_flag_tristate(name);
    if (st >= 0) return st;
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return -1;
    char* end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (end != raw && *end == '\0') return (val != 0) ? 1 : 0;
    return -1;
}

inline int se_cached_env_tristate(std::atomic<int>& slot, const char* name) noexcept {
    int v = slot.load(std::memory_order_relaxed);
    if (v == -2) {
        v = se_parse_env_tristate(name);
        slot.store(v, std::memory_order_relaxed);
    }
    return v;
}

// Default ON on gfx1101 / HIP; override with STRATA_GFX11_SAMPLER_PLE_ROOFLINE=0|1.
inline bool se_roofline_enabled() noexcept {
    static std::atomic<int> cache{-2};
    const int st = se_cached_env_tristate(cache, "STRATA_GFX11_SAMPLER_PLE_ROOFLINE");
    if (st >= 0) return st == 1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_USE_HIP)
    return true;
#else
    return false;
#endif
}

template <bool NT>
__device__ __forceinline__ uint4 se_ld_u4(const uint4* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
        const uint64_t lo = __builtin_nontemporal_load(p64);
        const uint64_t hi = __builtin_nontemporal_load(p64 + 1);
        return make_uint4(static_cast<uint32_t>(lo & 0xFFFFFFFFull), static_cast<uint32_t>(lo >> 32),
                          static_cast<uint32_t>(hi & 0xFFFFFFFFull), static_cast<uint32_t>(hi >> 32));
#else
        return __ldg(ptr);
#endif
#else
        return __ldg(ptr);
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}
static_assert((kScalarGateThreads / 32u) * sizeof(double) <= kGfx1101MaxLdsBytes,
              "scalar_gate_kernel LDS exceeds gfx1101 65536 B/CU budget");
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "shared_expert.cu gfx1101 path requires Wave32");
#endif

bool native_bf16 = false;

inline bool is_aligned16(const void* p) {
    return ((uintptr_t) p & 15u) == 0;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    return strata::core::wave32_reduce_sum_f64(v);
}

__device__ __forceinline__ float se_warp_sum_f32(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

template <bool NATIVE>
__device__ __forceinline__ float swiglu_op(float g, float u) {
    if constexpr (NATIVE) {
        return __fdividef(g, 1.0f + __expf(-g)) * u;
    } else {
        const double x = (double) g;
        return (float) (x / (1.0 + exp(-x))) * u;
    }
}

template <bool NATIVE>
__global__ void __launch_bounds__(THREADS, 4)
swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = swiglu_op<NATIVE>(__ldg(gate + i), __ldg(up + i));
}

template <bool NATIVE>
__global__ void __launch_bounds__(THREADS, 4)
swiglu_vec4_kernel(const float4* __restrict__ gate4, const float4* __restrict__ up4,
                   float4* __restrict__ out4, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 g = __ldg(gate4 + i);
    const float4 u = __ldg(up4 + i);
    out4[i] = make_float4(swiglu_op<NATIVE>(g.x, u.x), swiglu_op<NATIVE>(g.y, u.y),
                          swiglu_op<NATIVE>(g.z, u.z), swiglu_op<NATIVE>(g.w, u.w));
}

// Vectorized gfx1101 Wave32 fused gate+up+SwiGLU with optional direct accumulation (60-CU tuned).
template <bool NATIVE, bool ACCUM>
__global__ void STRATA_SE_LAUNCH_BOUNDS(kSeWave32Threads, 4)
se_fused_gate_up_swiglu_accum_vec4_kernel(const float4* __restrict__ gate4, const float4* __restrict__ up4,
                                          float4* __restrict__ out4, int n4) {
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += stride) {
        const float4 g = __ldg(gate4 + i);
        const float4 u = __ldg(up4 + i);
        float4 r = make_float4(swiglu_op<NATIVE>(g.x, u.x), swiglu_op<NATIVE>(g.y, u.y),
                               swiglu_op<NATIVE>(g.z, u.z), swiglu_op<NATIVE>(g.w, u.w));
        if constexpr (ACCUM) {
            const float4 cur = out4[i];
            r.x += cur.x; r.y += cur.y; r.z += cur.z; r.w += cur.w;
        }
        out4[i] = r;
    }
}

template <bool NATIVE>
void launch_swiglu_impl(const float* gate, const float* up, float* out, int n, cudaStream_t cs) {
    if ((n & 3) == 0 && is_aligned16(gate) && is_aligned16(up) && is_aligned16(out)) {
        const int n4 = n >> 2;
        if (se_roofline_enabled()) {
            const unsigned raw_blocks = (unsigned) ((n4 + kSeWave32Threads - 1) / kSeWave32Threads);
            const unsigned cap_blocks = (unsigned) (kSeGfx1101Cus * 4);
            const unsigned grid = raw_blocks < cap_blocks ? raw_blocks : cap_blocks;
            se_fused_gate_up_swiglu_accum_vec4_kernel<NATIVE, false><<<grid, kSeWave32Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
                reinterpret_cast<float4*>(out), n4);
        } else {
            swiglu_vec4_kernel<NATIVE><<<(unsigned) ((n4 + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
                reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
                reinterpret_cast<float4*>(out), n4);
        }
    } else {
        swiglu_kernel<NATIVE><<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, out, n);
    }
}

void launch_swiglu(bool native_op, const float* gate, const float* up, float* out, int n, cudaStream_t cs) {
    if (native_op) launch_swiglu_impl<true>(gate, up, out, n, cs);
    else launch_swiglu_impl<false>(gate, up, out, n, cs);
}

__device__ __forceinline__ double bf16_pair_dot(uint32_t xb, uint32_t wb) {
    const double d0 = (double) f32_from_bf16((uint16_t) (xb & 0xFFFFu)) *
                      (double) f32_from_bf16((uint16_t) (wb & 0xFFFFu));
    const double d1 = (double) f32_from_bf16((uint16_t) (xb >> 16)) *
                      (double) f32_from_bf16((uint16_t) (wb >> 16));
    return d0 + d1;
}

// Per-token scalar gate: sigmoid(dot(x_bf16, w_bf16)) in FP64 with 128-bit uint4 coalesced loads when aligned.
template <bool NT_WEIGHTS = false>
__global__ void STRATA_SE_LAUNCH_BOUNDS(kScalarGateThreads, 4)
scalar_gate_kernel(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                   float* __restrict__ out, int n_embd) {
    __shared__ __align__(16) double scratch[kScalarGateThreads / 32];  // 8 warps: launch is <<<1, 256>>>
    double acc = 0.0;
    if ((n_embd & 7) == 0 && (((uintptr_t) x_bf16 | (uintptr_t) w_bf16) & 15u) == 0) {
        const int n8 = n_embd >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_bf16);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 xv = __ldg(x4 + i);
            const uint4 wv = se_ld_u4<NT_WEIGHTS>(w4 + i);
            acc += bf16_pair_dot(xv.x, wv.x) + bf16_pair_dot(xv.y, wv.y) +
                   bf16_pair_dot(xv.z, wv.z) + bf16_pair_dot(xv.w, wv.w);
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            acc += (double) f32_from_bf16(__ldg(x_bf16 + i)) * (double) f32_from_bf16(__ldg(w_bf16 + i));
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc = warp_sum_d(acc);
    if (lane == 0) scratch[warp] = acc;
    STRATA_HIP_LDS_BARRIER();
    const int nw = ((int) blockDim.x + 31) >> 5;
    if (warp == 0) {
        acc = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
        acc = warp_sum_d(acc);
        if (threadIdx.x == 0) out[0] = (float) (1.0 / (1.0 + exp(-acc)));
    }
}

/// The MoE block's final combination.
__global__ void __launch_bounds__(THREADS, 4)
moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                   const float* __restrict__ shared, float* __restrict__ y, int n_embd,
                   int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    double acc = 0.0;
    for (int e = 0; e < k; ++e) acc += (double) __ldg(weights + e) * (double) __ldg(parts + (size_t) e * n_embd + j);
    if (has_shared) acc += (double) __ldg(shared + j);
    y[j] = (float) acc;
}

__global__ void STRATA_SE_LAUNCH_BOUNDS(kSeWave32Threads, 4)
moe_combine_vec4_kernel(const float4* __restrict__ parts4, const float* __restrict__ weights,
                        const float4* __restrict__ shared4, float4* __restrict__ y4, int n4,
                        int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n4) return;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    for (int e = 0; e < k; ++e) {
        const double w = (double) __ldg(weights + e);
        const float4 p = __ldg(parts4 + (size_t) e * n4 + j);
        a0 += w * (double) p.x;
        a1 += w * (double) p.y;
        a2 += w * (double) p.z;
        a3 += w * (double) p.w;
    }
    if (has_shared) {
        const float4 s = __ldg(shared4 + j);
        a0 += (double) s.x;
        a1 += (double) s.y;
        a2 += (double) s.z;
        a3 += (double) s.w;
    }
    y4[j] = make_float4((float) a0, (float) a1, (float) a2, (float) a3);
}

template <bool APPLY_SIGMOID>
__global__ void __launch_bounds__(THREADS, 4)
scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gt = __ldg(g + t);
        if constexpr (APPLY_SIGMOID) gt = __fdividef(1.0f, 1.0f + __expf(-gt));
        out[(size_t) t * n + i] *= gt;
    }
}

template <bool APPLY_SIGMOID>
__global__ void __launch_bounds__(THREADS, 4)
scale_rows_vec4_kernel(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float gt = __ldg(g + t);
        if constexpr (APPLY_SIGMOID) gt = __fdividef(1.0f, 1.0f + __expf(-gt));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

template <bool APPLY_SIGMOID>
void launch_scale_rows(float* out, const float* g, int n_embd, int n_tok, cudaStream_t cs) {
    if ((n_embd & 3) == 0 && is_aligned16(out)) {
        const int n4 = n_embd >> 2;
        scale_rows_vec4_kernel<APPLY_SIGMOID><<<dim3((unsigned) ((n4 + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(out), g, n4);
    } else {
        scale_rows_kernel<APPLY_SIGMOID><<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, n_embd);
    }
}

inline bool se_env_flag_enabled(const char* name, bool default_val) {
    const int state = se_parse_env_tristate(name);
    return (state >= 0) ? (state == 1) : default_val;
}

// Fuses native BF16 scalar gate dot(x_f32, gate_inp_bf16) + sigmoid + row scale of `out` into a single launch
// per call (1 block per token, 256 threads = 8 Wave32s, 128-bit float4/uint4 loads). Saves 1 kernel launch + global g round-trip.
template <bool NT_WEIGHTS = true>
__global__ void STRATA_SE_LAUNCH_BOUNDS(kScalarGateThreads, 4)
fused_native_gate_scale_vec4_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gate_inp_bf16,
                                    float* __restrict__ g_out, float* __restrict__ out, int n_embd) {
    __shared__ __align__(16) float scratch[kScalarGateThreads / 32];
    const int t = blockIdx.x;
    const float* xt = x + (size_t) t * n_embd;
    float* ot = out + (size_t) t * n_embd;
    const int n8 = n_embd >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(xt);
    const uint4* w4 = reinterpret_cast<const uint4*>(gate_inp_bf16);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 wv = se_ld_u4<NT_WEIGHTS>(w4 + i);
        const float4 a0 = __ldg(x4 + 2 * i);
        const float4 a1 = __ldg(x4 + 2 * i + 1);
        acc = fmaf(__uint_as_float(wv.x << 16), a0.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), a0.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), a0.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), a0.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), a1.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), a1.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), a1.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), a1.w, acc);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc = se_warp_sum_f32(acc);
    if (lane == 0) scratch[warp] = acc;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        float s = (lane < (kScalarGateThreads / 32)) ? scratch[lane] : 0.0f;
        s = se_warp_sum_f32(s);
        if (lane == 0) {
            if (g_out != nullptr) g_out[t] = s;
            scratch[0] = __fdividef(1.0f, 1.0f + __expf(-s));
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const float scale = scratch[0];
    const int n4 = n_embd >> 2;
    float4* o4 = reinterpret_cast<float4*>(ot);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = o4[i];
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        o4[i] = v;
    }
}

bool fused_swiglu_q81_enabled() {
    return se_env_flag_enabled("STRATA_FUSED_SWIGLU_Q81", true);
}

bool fused_native_gate_scale_enabled() {
    return se_env_flag_enabled("STRATA_SE_FUSED_GATE_SCALE", se_roofline_enabled());
}

void require_q8k_divisible(int64_t n_ff) {
    if (n_ff % 256 != 0) {
        std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                             "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
        std::exit(1);
    }
}

void check_se_launch(const char* name, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(e));
        std::exit(1);
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(se));
            std::exit(1);
        }
    }
#else
    (void) stream;
#endif
}

}  // namespace

void shared_expert_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return native_bf16; }

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse) {
    const bool gate_deferred = (lfuse & 1) != 0, pair = (lfuse & 2) != 0;
    if (n_tok < 1 || n_tok > kVerifyMaxT || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens (16 in a wide build), native weights, scratch and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    const void* x_q8_1 = x_q8_1_ready ? x_q8_1_ready : nw.x_q8_1;
    if (!x_q8_1) {
        native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    const bool use_gu_il = (nw.q8_1_il != nullptr) && (n_tok >= 2) &&
                           (native_mmvq_il_supported(nw.gate_type, n_tok, (int) n_ff) ||
                            native_mmvq_il_supported(nw.up_type, n_tok, (int) n_ff));
    if (use_gu_il) {
        native_q8_1_interleave(x_q8_1, nw.q8_1_il, (int) n_embd, n_tok, stream);
        native_mmvq_il(nw.gate_type, nw.gate_data, x_q8_1, nw.q8_1_il, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.up_type, nw.up_data, x_q8_1, nw.q8_1_il, up, (int) n_embd, (int) n_ff, n_tok, stream);
    } else if (!(pair && nw.gate_type == nw.up_type &&
                 native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff,
                                  n_tok, stream))) {
        // Keep the existing interleaved and S26 pair paths ahead of generic fusion.
        const NativeMmvqProjection gu[] = {{nw.gate_type, (int) n_ff, nw.gate_data, gate},
                                           {nw.up_type, (int) n_ff, nw.up_data, up}};
        if (native_mmvq_fused(gu, 2, x_q8_1, (int) n_embd, n_tok, stream) != 3) {
            native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
            native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
        }
    }
    const int n = (int) (n_ff * n_tok);
    if (fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        launch_swiglu(true, gate, up, gate, n, cs);
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    if (nw.q8_1_il != nullptr && n_tok >= 2 && native_mmvq_il_supported(nw.down_type, n_tok, (int) n_embd)) {
        native_q8_1_interleave(nw.q8_1, nw.q8_1_il, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.down_type, nw.down_data, nw.q8_1, nw.q8_1_il, out, (int) n_ff, (int) n_embd, n_tok, stream);
    } else {
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    }
    if (gate_deferred) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    const bool batch = se_env_flag_enabled("STRATA_DEC_BATCH", true);
    const bool can_fuse_gs = native_bf16 && fused_native_gate_scale_enabled() &&
                             (n_embd & 7) == 0 && is_aligned16(x) && is_aligned16(gate_inp_bf16) && is_aligned16(out);
    if (can_fuse_gs && (batch || n_tok == 1)) {
        if (se_roofline_enabled()) {
            fused_native_gate_scale_vec4_kernel<true><<<(unsigned) n_tok, kScalarGateThreads, 0, cs>>>(
                x, gate_inp_bf16, g, out, (int) n_embd);
        } else {
            fused_native_gate_scale_vec4_kernel<false><<<(unsigned) n_tok, kScalarGateThreads, 0, cs>>>(
                x, gate_inp_bf16, g, out, (int) n_embd);
        }
    } else if (native_bf16 && batch && n_tok > 1) {
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        launch_scale_rows<true>(out, g, (int) n_embd, n_tok, cs);
    } else if (native_bf16 && n_tok == 1) {
        bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        launch_scale_rows<true>(out, g, (int) n_embd, 1, cs);
    } else if (native_bf16) {
        for (int t = 0; t < n_tok; ++t)
            bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
        launch_scale_rows<true>(out, g, (int) n_embd, n_tok, cs);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (se_roofline_enabled())
                scalar_gate_kernel<true><<<1, kScalarGateThreads, 0, cs>>>(x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t,
                                                                           (int) n_embd);
            else
                scalar_gate_kernel<false><<<1, kScalarGateThreads, 0, cs>>>(x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t,
                                                                            (int) n_embd);
        }
        launch_scale_rows<false>(out, g, (int) n_embd, n_tok, cs);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    auto quantize_down_intermediate = [&]() {
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            require_q8k_divisible(n_ff);
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    };

    auto run_gate_up_separate = [&]() {
        const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
        if ((native_gate || native_up) && !x_q8_1) {
            native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
            x_q8_1 = native->q8_1;
        }
        if (native_gate)
            native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
        if (native_up)
            native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    };

#if defined(STRATA_EXPERIMENTAL_SM60)
    if (strata::kernels::fuse_decode()) {
        bool paired = false;
        if (!native_gate && !native_up) {
            paired = s_gemv_pair_silu(x_q8_0, x_q8k, gate_form, gate_codes, gate_scales, gate_off,
                                      up_form, up_codes, up_scales, up_off, gate, n_embd, n_ff, 32,
                                      native_projection ? 2 : 0, stream);
        }
        if (!paired) run_gate_up_separate();

        if (paired) {
            quantize_down_intermediate();
        } else if (native_projection || native_down) {
            launch_swiglu(native_projection, gate, up, gate, (int) n_ff, cs);
            quantize_down_intermediate();
        } else if (down_form.act_kind == 1) {
            require_q8k_divisible(n_ff);
            swilu_quantize_q8_K(gate, up, gate, n_ff, 0, h_q8k, stream);
        } else {
            swilu_quantize_q8_0(gate, up, gate, n_ff, 0, h_q8_0, stream);
        }
    } else
#endif
    {
        run_gate_up_separate();
        if (native_projection && native_down && fused_swiglu_q81_enabled()) {
            native_swiglu_quantize_q8_1(gate, up, native->q8_1, (int) n_ff, 1, stream);
        } else {
            launch_swiglu(native_projection, gate, up, gate, (int) n_ff, cs);
            quantize_down_intermediate();
        }
    }
    if (native_down) {
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    }

    if (use_native) {
        const bool can_fuse_gs = fused_native_gate_scale_enabled() &&
                                 (n_embd & 7) == 0 && is_aligned16(x_f32) &&
                                 is_aligned16(gate_inp_bf16) && is_aligned16(out);
        if (can_fuse_gs) {
            fused_native_gate_scale_vec4_kernel<true><<<1u, kScalarGateThreads, 0, cs>>>(
                x_f32, gate_inp_bf16, g, out, (int) n_embd);
        } else {
            bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
            launch_scale_rows<true>(out, g, (int) n_embd, 1, cs);
        }
    } else {
        if (se_roofline_enabled())
            scalar_gate_kernel<true><<<1, kScalarGateThreads, 0, cs>>>(x_bf16, gate_inp_bf16, g, (int) n_embd);
        else
            scalar_gate_kernel<false><<<1, kScalarGateThreads, 0, cs>>>(x_bf16, gate_inp_bf16, g, (int) n_embd);
        launch_scale_rows<false>(out, g, (int) n_embd, 1, cs);
    }

    check_se_launch("shared_expert", stream);
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    if ((n_embd & 3) == 0 && is_aligned16(parts) && is_aligned16(y) && (shared == nullptr || is_aligned16(shared))) {
        const int n4 = (int) (n_embd >> 2);
        const int mc_threads = se_roofline_enabled() ? kSeWave32Threads : THREADS;
        const unsigned grid = (unsigned) ((n4 + mc_threads - 1) / mc_threads);
        moe_combine_vec4_kernel<<<grid, mc_threads, 0, cs>>>(
            reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
            reinterpret_cast<float4*>(y), n4, (int) k, shared != nullptr);
    } else {
        const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
        moe_combine_kernel<<<grid, THREADS, 0, cs>>>(parts, weights, shared, y, (int) n_embd,
                                                     (int) k, shared != nullptr);
    }
    check_se_launch("moe_combine", stream);
}

}  // namespace strata::kernels
