// src/kernels/cuda/ple.cu - P2.S4: the PLE block's GPU half.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 HIP) + sm_86 CUDA parity; Delta-KLD = 0.
#include "strata/kernels/ple.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
bool native_bf16 = false;
bool native_postops = false;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kPleWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kPleWarpFullMask = 0xffffffffu;
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "ple.cu gfx1101 path requires Wave32");
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_PLE_DPP_W32 1
#define STRATA_PLE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_PLE_DPP_W32 0
#define STRATA_PLE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

inline bool is_aligned16(const void* p) { return ((uintptr_t) p & 15u) == 0; }

// Dynamic env toggle (never static-const cached): default ON on RDNA3 Wave32 (gfx1101),
// opt-out via STRATA_SHELF_PLE_HC=0 (or false/off/no).
inline bool ple_shelf_hc_enabled() {
    const char* v = std::getenv("STRATA_SHELF_PLE_HC");
    if (v != nullptr && v[0] != '\0') {
        auto eq_ci = [](const char* a, const char* b) {
            while (*a != '\0' && *b != '\0') {
                char ca = *a++;
                char cb = *b++;
                if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
                if (ca != cb) return false;
            }
            return *a == '\0' && *b == '\0';
        };
        if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
        if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes")) return true;
        return std::strtol(v, nullptr, 10) != 0;
    }
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    return true;
#else
    return false;
#endif
}

template <int O>
__device__ __forceinline__ int ple_shfl_xor_i32(int v) {
    return strata::core::wave32_shfl_xor_i32<O>(v);
}

template <int O>
__device__ __forceinline__ double ple_shfl_xor_f64(double v) {
    return strata::core::wave32_shfl_xor_f64<O>(v);
}

__device__ __forceinline__ double ple_warp_sum_f64(double v) {
#if STRATA_PLE_DPP_W32
    v += ple_shfl_xor_f64<16>(v);
    v += ple_shfl_xor_f64<8>(v);
    v += ple_shfl_xor_f64<4>(v);
    v += ple_shfl_xor_f64<2>(v);
    v += ple_shfl_xor_f64<1>(v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kPleWarpFullMask, v, off);
#endif
    return v;
}

bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa < bb ? bb - aa < a_bytes : aa - bb < b_bytes;
}

STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized,
                                       float* __restrict__ evicted) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= NG_HC_DIM) return;
    float* column = history + (size_t) channel * NG_HIST;
    if (evicted != nullptr) evicted[channel] = column[0];
#pragma unroll
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = __ldg(normalized + channel);
}

// Rebuild the history of the accepted prefix from the window's final history and compact eviction log.
// One thread owns all rows of a channel; loading before storing keeps the in-place rewrite well-defined.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void history_restore_kernel(float* __restrict__ history, const float* __restrict__ evicted,
                                       const int32_t* __restrict__ keep_dev,
                                       const int32_t* __restrict__ window_tokens_dev) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= NG_HC_DIM) return;
    const int keep = *keep_dev;
    const int window_tokens = *window_tokens_dev;
    if (keep < 1 || window_tokens < 1 || keep > window_tokens) return;
    float rows[NG_HIST];
#pragma unroll
    for (int row = 0; row < NG_HIST; ++row) {
        int index = 0;
        const bool from_evicted = ple_history_restore_source(keep, row, window_tokens, index);
        rows[row] = from_evicted ? evicted[(size_t) index * NG_HC_DIM + channel]
                                 : history[(size_t) channel * NG_HIST + index];
    }
    float* column = history + (size_t) channel * NG_HIST;
#pragma unroll
    for (int row = 0; row < NG_HIST; ++row) column[row] = rows[row];
}

__device__ __forceinline__ double bf16_pair_dot(uint32_t xb, uint32_t wb) {
    return (double) f32_from_bf16((uint16_t) (xb & 0xFFFFu)) * (double) f32_from_bf16((uint16_t) (wb & 0xFFFFu)) +
           (double) f32_from_bf16((uint16_t) (xb >> 16)) * (double) f32_from_bf16((uint16_t) (wb >> 16));
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

/// Block-wide sum in double, broadcast to all threads (called once per block; no leading barrier needed).
__device__ double block_sum(double v, double* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = ple_warp_sum_f64(v);
    if (lane == 0) scratch[warp] = v;
    STRATA_HIP_LDS_BARRIER();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
    if (warp == 0) v = ple_warp_sum_f64(v);
    if (threadIdx.x == 0) scratch[0] = v;
    STRATA_HIP_LDS_BARRIER();
    return scratch[0];
}

/// `grouped_norm`, ONE BLOCK PER STREAM.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void gnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, int n_embd, float eps) {
    __shared__ __align__(16) double scratch[8];
    const int c = blockIdx.x;
    const float* xc = x + (size_t) c * n_embd;
    const float* wc = w + (size_t) c * n_embd;
    float* yc = y + (size_t) c * n_embd;

    double acc = 0.0;
    const bool vec4 = ((n_embd & 3) == 0) &&
                      ((((uintptr_t) xc | (uintptr_t) wc | (uintptr_t) yc) & 15u) == 0);
    if (vec4) {
        const int n4 = n_embd >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(xc);
        for (int d = threadIdx.x; d < n4; d += blockDim.x) {
            const float4 v = __ldg(x4 + d);
            // Exact ggml contract: product rounded in f32 before widening to f64.
            acc += (double) (v.x * v.x) + (double) (v.y * v.y) +
                   (double) (v.z * v.z) + (double) (v.w * v.w);
        }
        const float mean = (float) (block_sum(acc, scratch) / (double) n_embd);
        const float scale = 1.0f / sqrtf(mean + eps);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(wc);
        float4* __restrict__ y4 = reinterpret_cast<float4*>(yc);
        for (int d = threadIdx.x; d < n4; d += blockDim.x) {
            const float4 xv = __ldg(x4 + d);
            const float4 wv = __ldg(w4 + d);
            y4[d] = make_float4(xv.x * scale * wv.x, xv.y * scale * wv.y,
                                xv.z * scale * wv.z, xv.w * scale * wv.w);
        }
    } else {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            const float xv = __ldg(xc + d);
            acc += (double) (xv * xv);
        }
        const float mean = (float) (block_sum(acc, scratch) / (double) n_embd);
        const float scale = 1.0f / sqrtf(mean + eps);
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            yc[d] = __ldg(xc + d) * scale * __ldg(wc + d);
        }
    }
}

/// `s[c] = sum_d key[c][d]*query[c][d] / sqrt(n_embd)`, then signed sqrt and sigmoid.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void gate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                            float* __restrict__ gate, int n_embd, float inv_sqrt_n) {
    __shared__ __align__(16) double scratch[8];
    const int c = blockIdx.x;
    const float* kc = key + (size_t) c * n_embd;
    const float* qc = query + (size_t) c * n_embd;
    double acc = 0.0;
    if (((n_embd & 3) == 0) && ((((uintptr_t) kc | (uintptr_t) qc) & 15u) == 0)) {
        const int n4 = n_embd >> 2;
        const float4* __restrict__ k4 = reinterpret_cast<const float4*>(kc);
        const float4* __restrict__ q4 = reinterpret_cast<const float4*>(qc);
        for (int d = threadIdx.x; d < n4; d += blockDim.x) {
            const float4 kv = __ldg(k4 + d);
            const float4 qv = __ldg(q4 + d);
            acc += (double) (kv.x * qv.x) + (double) (kv.y * qv.y) +
                   (double) (kv.z * qv.z) + (double) (kv.w * qv.w);
        }
    } else {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            acc += (double) (__ldg(kc + d) * __ldg(qc + d));
        }
    }
    const double tot = block_sum(acc, scratch);
    if (threadIdx.x == 0) {
        const float s = (float) tot * inv_sqrt_n;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        gate[c] = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
}

/// `gated[c][d] = value[d] * gate[c]` - the value broadcast across the hc streams.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                             float* __restrict__ gated, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * hc) return;
    const int c = i / n_embd;
    gated[i] = __ldg(value + (i - c * n_embd)) * __ldg(gate + c);
}

STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void bcast_vec4_kernel(const float4* __restrict__ value4, const float* __restrict__ gate,
                                  float4* __restrict__ gated4, int n4, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4 * hc) return;
    const int c = i / n4;
    const float4 v = __ldg(value4 + (i - c * n4));
    const float g = __ldg(gate + c);
    gated4[i] = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
}

/// Depthwise causal dilated conv, then SiLU. One thread per channel.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void conv_kernel(const float* __restrict__ hist, const float* __restrict__ norm,
                            const uint16_t* __restrict__ kW, float* __restrict__ out, int hc_dim, int kern,
                            int dil, int nhist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int row = nhist - (kern - 1 - k) * dil;
        const float v = (row == nhist) ? __ldg(norm + c) : __ldg(hist + (size_t) row + (size_t) nhist * c);
        acc += f32_from_f16(__ldg(kW + k + kern * c)) * v;
    }
    out[c] = silu_f(acc);
}

/// `result = hidden + gated + conv`, elementwise over hc_dim.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void add3_kernel(const float* __restrict__ hidden, const float* __restrict__ gated,
                            const float* __restrict__ conv, float* __restrict__ result, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = __ldg(hidden + i) + __ldg(gated + i) + __ldg(conv + i);
}

STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void add3_vec4_kernel(const float4* __restrict__ hidden4, const float4* __restrict__ gated4,
                                 const float4* __restrict__ conv4, float4* __restrict__ result4, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 h = __ldg(hidden4 + i), g = __ldg(gated4 + i), c = __ldg(conv4 + i);
    result4[i] = make_float4(h.x + g.x + c.x, h.y + g.y + c.y, h.z + g.z + c.z, h.w + g.w + c.w);
}

/// `y[o] = sum_i bf16(x[i]) * bf16(w[o*n_in + i])`.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                 float* __restrict__ y, int n_in, int n_out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t) o * n_in;
    double acc = 0.0;
    if (((n_in & 7) == 0) && ((((uintptr_t) x | (uintptr_t) row) & 15u) == 0)) {
        const int n8 = n_in >> 3;
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x);
        const uint4* __restrict__ r4 = reinterpret_cast<const uint4*>(row);
        for (int i = 0; i < n8; ++i) {
            const uint4 xv = __ldg(x4 + i), rv = __ldg(r4 + i);
            acc += bf16_pair_dot(xv.x, rv.x) + bf16_pair_dot(xv.y, rv.y) +
                   bf16_pair_dot(xv.z, rv.z) + bf16_pair_dot(xv.w, rv.w);
        }
    } else {
        for (int i = 0; i < n_in; ++i) {
            acc += (double) f32_from_bf16(__ldg(x + i)) * (double) f32_from_bf16(__ldg(row + i));
        }
    }
    y[o] = (float) acc;
}

STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(__ldg(x + i));
}

STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void to_bf16_vec4_kernel(const float4* __restrict__ x4, uint2* __restrict__ y2, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = __ldg(x4 + i);
    y2[i] = make_uint2((uint32_t) bf16_from_f32(v.x) | ((uint32_t) bf16_from_f32(v.y) << 16),
                       (uint32_t) bf16_from_f32(v.z) | ((uint32_t) bf16_from_f32(v.w) << 16));
}

__constant__ int8_t kPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
STRATA_PLE_LAUNCH_BOUNDS(256, 4)
__global__ void ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    __shared__ __align__(16) int8_t s_iq4nl[16];
    if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kPleIq4Nl[threadIdx.x];
    STRATA_HIP_LDS_BARRIER();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / PLE_HEAD_DIM;
    const int e = (int) (i - r * PLE_HEAD_DIM), b = e >> 5, j = e & 31;
    const uint8_t* blk = raw + r * PLE_ROW_BYTES + b * 18;
    const float d = __half2float(__ushort_as_half((unsigned short) (__ldg(blk) | (__ldg(blk + 1) << 8))));
    const uint8_t q = __ldg(blk + 2 + (j & 15));
    out[i] = d * (float) s_iq4nl[j < 16 ? (q & 15) : (q >> 4)];
}

// Shelf Wave32 port (ple_gather_ngram4_vec16_kernel): 4 lanes per 32-element IQ4_NL block
// (64 blocks per 256-thread CTA). Eliminates 64-bit integer division by PLE_HEAD_DIM,
// broadcasts the FP16 scale via Wave32 __shfl (32x fewer scale loads), skips zero-scale
// blocks, and emits coalesced float4 stores while preserving exact split-half nibble parity.
STRATA_PLE_LAUNCH_BOUNDS(256, 4)
__global__ void ple_iq4nl_dequant_w32_kernel(const uint8_t* __restrict__ raw, int64_t n_blks,
                                             float4* __restrict__ out4) {
    __shared__ __align__(16) int8_t s_iq4nl[16];
    if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kPleIq4Nl[threadIdx.x];
    STRATA_HIP_LDS_BARRIER();
    const int64_t blk_idx = (int64_t) blockIdx.x * 64 + (threadIdx.x >> 2);
    if (blk_idx >= n_blks) return;
    const int sub = threadIdx.x & 3;
    const uint8_t* blk = raw + blk_idx * 18;
    int d_bits = 0;
    if (sub == 0) d_bits = (int) ((unsigned) __ldg(blk) | ((unsigned) __ldg(blk + 1) << 8));
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    d_bits = __shfl(d_bits, (int) (threadIdx.x & 28), 32);
#else
    d_bits = __shfl_sync(kPleWarpFullMask, d_bits, (int) (threadIdx.x & 28), 32);
#endif
    const float d = __half2float(__ushort_as_half((unsigned short) d_bits));
    float4* dst = out4 + blk_idx * 8;
    if (d == 0.0f) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dst[sub] = z;
        dst[4 + sub] = z;
        return;
    }
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2);
    const uint16_t p0 = __ldg(q16 + sub * 2);
    const uint16_t p1 = __ldg(q16 + sub * 2 + 1);
    const uint8_t b0 = (uint8_t) (p0 & 0xFFu), b1 = (uint8_t) (p0 >> 8);
    const uint8_t b2 = (uint8_t) (p1 & 0xFFu), b3 = (uint8_t) (p1 >> 8);
    dst[sub] = make_float4(d * (float) s_iq4nl[b0 & 15u], d * (float) s_iq4nl[b1 & 15u],
                           d * (float) s_iq4nl[b2 & 15u], d * (float) s_iq4nl[b3 & 15u]);
    dst[4 + sub] = make_float4(d * (float) s_iq4nl[b0 >> 4], d * (float) s_iq4nl[b1 >> 4],
                               d * (float) s_iq4nl[b2 >> 4], d * (float) s_iq4nl[b3 >> 4]);
}

// Shelf Wave32 fused gnorm(key) + gnorm(hidden->query) + gate in one block per stream.
// Holds each thread's float4 slices in registers across the exact FP64 ggml-contract
// reduction, eliminating global writes/reads of d_query and redundant d_key reloads.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void ple_gnorm_gate_w32_kernel(const float* __restrict__ key_in,
                                          const float* __restrict__ hidden,
                                          const float* __restrict__ w_key,
                                          const float* __restrict__ w_query,
                                          float* __restrict__ key_out,
                                          float* __restrict__ gate_out,
                                          int n_embd, float eps, float inv_sqrt_n) {
    constexpr int kMaxVec4 = 4;
    __shared__ __align__(16) double scratch_k[8];
    __shared__ __align__(16) double scratch_q[8];
    const int c = blockIdx.x;
    const int n4 = n_embd >> 2;
    const float4* __restrict__ k4 = reinterpret_cast<const float4*>(key_in + (size_t) c * n_embd);
    const float4* __restrict__ h4 = reinterpret_cast<const float4*>(hidden + (size_t) c * n_embd);
    const float4* __restrict__ wk4 = reinterpret_cast<const float4*>(w_key + (size_t) c * n_embd);
    const float4* __restrict__ wq4 = reinterpret_cast<const float4*>(w_query + (size_t) c * n_embd);
    float4* __restrict__ ko4 = reinterpret_cast<float4*>(key_out + (size_t) c * n_embd);

    float4 k_reg[kMaxVec4], q_reg[kMaxVec4];
    double acc_k = 0.0, acc_q = 0.0;
    int cnt = 0;
    for (int d = threadIdx.x; d < n4; d += blockDim.x) {
        const float4 kv = __ldg(k4 + d);
        const float4 qv = __ldg(h4 + d);
        k_reg[cnt] = kv;
        q_reg[cnt] = qv;
        ++cnt;
        acc_k += (double) (kv.x * kv.x) + (double) (kv.y * kv.y) +
                 (double) (kv.z * kv.z) + (double) (kv.w * kv.w);
        acc_q += (double) (qv.x * qv.x) + (double) (qv.y * qv.y) +
                 (double) (qv.z * qv.z) + (double) (qv.w * qv.w);
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc_k = ple_warp_sum_f64(acc_k);
    acc_q = ple_warp_sum_f64(acc_q);
    if (lane == 0) {
        scratch_k[warp] = acc_k;
        scratch_q[warp] = acc_q;
    }
    STRATA_HIP_LDS_BARRIER();
    const int nw = ((int) blockDim.x + 31) >> 5;
    double bk = (threadIdx.x < nw) ? scratch_k[threadIdx.x] : 0.0;
    double bq = (threadIdx.x < nw) ? scratch_q[threadIdx.x] : 0.0;
    if (warp == 0) {
        bk = ple_warp_sum_f64(bk);
        bq = ple_warp_sum_f64(bq);
    }
    if (threadIdx.x == 0) {
        scratch_k[0] = bk;
        scratch_q[0] = bq;
    }
    STRATA_HIP_LDS_BARRIER();

    const float scale_k = 1.0f / sqrtf((float) (scratch_k[0] / (double) n_embd) + eps);
    const float scale_q = 1.0f / sqrtf((float) (scratch_q[0] / (double) n_embd) + eps);

    double acc_dot = 0.0;
    int idx = 0;
    for (int d = threadIdx.x; d < n4; d += blockDim.x) {
        const float4 wk = __ldg(wk4 + d);
        const float4 wq = __ldg(wq4 + d);
        const float4 kv = k_reg[idx];
        const float4 qv = q_reg[idx];
        ++idx;
        const float4 nk = make_float4(kv.x * scale_k * wk.x, kv.y * scale_k * wk.y,
                                      kv.z * scale_k * wk.z, kv.w * scale_k * wk.w);
        const float4 nq = make_float4(qv.x * scale_q * wq.x, qv.y * scale_q * wq.y,
                                      qv.z * scale_q * wq.z, qv.w * scale_q * wq.w);
        ko4[d] = nk;
        acc_dot += (double) (nk.x * nq.x) + (double) (nk.y * nq.y) +
                   (double) (nk.z * nq.z) + (double) (nk.w * nq.w);
    }

    const double tot = block_sum(acc_dot, scratch_k);
    if (threadIdx.x == 0) {
        const float s = (float) tot * inv_sqrt_n;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        gate_out[c] = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
}

// Shelf Wave32 fused bcast_vec4(value * gate[c]) + gnorm(gated -> norm) in one block per stream.
// Keeps gated in registers across the exact FP64 reduction to avoid re-reading d_gated from VRAM.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void ple_bcast_gnorm_w32_kernel(const float* __restrict__ value,
                                           const float* __restrict__ gate,
                                           const float* __restrict__ w_conv,
                                           float* __restrict__ gated_out,
                                           float* __restrict__ norm_out,
                                           int n_embd, float eps) {
    constexpr int kMaxVec4 = 4;
    __shared__ __align__(16) double scratch[8];
    const int c = blockIdx.x;
    const int n4 = n_embd >> 2;
    const float g = __ldg(gate + c);
    const float4* __restrict__ v4 = reinterpret_cast<const float4*>(value);
    const float4* __restrict__ wc4 = reinterpret_cast<const float4*>(w_conv + (size_t) c * n_embd);
    float4* __restrict__ g4 = reinterpret_cast<float4*>(gated_out + (size_t) c * n_embd);
    float4* __restrict__ n4_out = reinterpret_cast<float4*>(norm_out + (size_t) c * n_embd);

    float4 g_reg[kMaxVec4];
    double acc = 0.0;
    int cnt = 0;
    for (int d = threadIdx.x; d < n4; d += blockDim.x) {
        const float4 v = __ldg(v4 + d);
        const float4 gv = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
        g_reg[cnt++] = gv;
        g4[d] = gv;
        acc += (double) (gv.x * gv.x) + (double) (gv.y * gv.y) +
               (double) (gv.z * gv.z) + (double) (gv.w * gv.w);
    }
    const float mean = (float) (block_sum(acc, scratch) / (double) n_embd);
    const float scale = 1.0f / sqrtf(mean + eps);
    int idx = 0;
    for (int d = threadIdx.x; d < n4; d += blockDim.x) {
        const float4 gv = g_reg[idx++];
        const float4 wv = __ldg(wc4 + d);
        n4_out[d] = make_float4(gv.x * scale * wv.x, gv.y * scale * wv.y,
                                gv.z * scale * wv.z, gv.w * scale * wv.w);
    }
}

// Shelf Wave32 fused causal dilated depthwise conv (ple_conv.hip) + SiLU + add3(hidden + gated + conv).
// Uses 64-bit uint2 load for the 4xFP16 conv taps and skips global d_conv writes when conv_out == nullptr.
STRATA_PLE_LAUNCH_BOUNDS(THREADS, 4)
__global__ void ple_conv_add3_w32_kernel(const float* __restrict__ hist,
                                         const float* __restrict__ norm,
                                         const uint16_t* __restrict__ kW,
                                         const float* __restrict__ hidden,
                                         const float* __restrict__ gated,
                                         float* __restrict__ conv_out,
                                         float* __restrict__ result,
                                         int hc_dim) {
    static_assert(PLE_CONV_KERNEL == 4 && NGRAM_SIZE == 3 && NG_HIST == 9,
                  "ple_conv_add3_w32_kernel assumes 4-tap dilation-3 history-9 geometry");
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(kW) + c);
    const float* hcol = hist + (size_t) NG_HIST * c;
    float acc = f32_from_f16((uint16_t) (w2.x & 0xFFFFu)) * __ldg(hcol + 0);
    acc += f32_from_f16((uint16_t) (w2.x >> 16)) * __ldg(hcol + 3);
    acc += f32_from_f16((uint16_t) (w2.y & 0xFFFFu)) * __ldg(hcol + 6);
    acc += f32_from_f16((uint16_t) (w2.y >> 16)) * __ldg(norm + c);
    const float cv = silu_f(acc);
    if (conv_out != nullptr) conv_out[c] = cv;
    result[c] = __ldg(hidden + c) + __ldg(gated + c) + cv;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ple_block: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void ple_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool ple_native_bf16_enabled() { return native_bf16; }
void ple_set_native_postops(bool enabled) { native_postops = enabled; }
bool ple_native_postops_enabled() { return native_postops; }

void ple_history_advance(float* hist, const float* normalized, void* stream) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (overlap(hist, (size_t) NG_HIST * NG_HC_DIM * sizeof(float),
                normalized, (size_t) NG_HC_DIM * sizeof(float)))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    history_advance_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized,
                                                                                                         nullptr);
    ck(cudaGetLastError(), "history advance launch");
}

void ple_history_advance_evict(float* hist, const float* normalized, float* evicted, void* stream) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance_evict: null history or normalized input");
    if (!stream) throw std::invalid_argument("ple_history_advance_evict: explicit stream required");
    if (overlap(hist, (size_t) NG_HIST * NG_HC_DIM * sizeof(float),
                normalized, (size_t) NG_HC_DIM * sizeof(float)) ||
        overlap(hist, (size_t) NG_HIST * NG_HC_DIM * sizeof(float), evicted, (size_t) NG_HC_DIM * sizeof(float)))
        throw std::invalid_argument("ple_history_advance_evict: history overlaps normalized input or eviction log");
    history_advance_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized,
                                                                                                         evicted);
    ck(cudaGetLastError(), "history advance with eviction launch");
}

void ple_history_restore(float* history, const float* evicted, const int32_t* keep,
                         const int32_t* window_tokens, void* stream) {
    if (history == nullptr || evicted == nullptr || keep == nullptr || window_tokens == nullptr)
        throw std::invalid_argument("ple_history_restore: null history, eviction log, or selector");
    if (!stream) throw std::invalid_argument("ple_history_restore: explicit stream required");
    if (overlap(history, (size_t) NG_HIST * NG_HC_DIM * sizeof(float),
                evicted, (size_t) NG_HIST * NG_HC_DIM * sizeof(float)))
        throw std::invalid_argument("ple_history_restore: history and eviction log overlap");
    history_restore_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(
        history, evicted, keep, window_tokens);
    ck(cudaGetLastError(), "history restore launch");
}

bool ple_block_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint64_t ple_block_scratch_bytes() {
    const size_t f = (size_t) (5 * NG_HC_DIM + NG_N_EMBD + NG_HC) * sizeof(float);
    const size_t q = (size_t) (NG_N_EMBD / 32) * 34;
    const size_t e = (size_t) NG_N_EMBD * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream) {
    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key && (!emb || !hidden || !hist_rows || !out.result || !scratch || !stream ||
                       !w.key_native_q8_1 ||
                       (w.key_native_type != 42 && w.key_native_type != 18 && w.key_native_type != 23 &&
                        w.key_native_type != 8)))
        throw std::invalid_argument("ple_block: native key requires Q2_0, IQ3_XXS, IQ4_XS or Q8_0 weights, input/output, private scratch and explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = NG_N_EMBD, hc = NG_HC, hc_dim = NG_HC_DIM;
    static_assert(NG_N_EMBD % 32 == 0 && NG_HC_DIM == NG_HC * NG_N_EMBD, "native PLE key geometry changed");
    const size_t float_bytes = (size_t) (5 * hc_dim + n_embd + hc) * sizeof(float);
    const size_t q8_bytes = (size_t) (n_embd / 32) * 34;
    cudaStream_t st = (cudaStream_t) stream;

    if (scratch == nullptr) {
        std::fprintf(stderr, "ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)\n");
        std::exit(1);
    }
    const size_t scratch_bytes = (size_t) ple_block_scratch_bytes();
    const struct Export { const float* pointer; size_t count; const char* name; } exports[] = {
        {out.key, (size_t) hc_dim, "key"}, {out.value, (size_t) n_embd, "value"},
        {out.gate, (size_t) hc, "gate"}, {out.gated, (size_t) hc_dim, "gated"},
        {out.normalized, (size_t) hc_dim, "normalized"}, {out.conv, (size_t) hc_dim, "conv"},
        {out.result, (size_t) hc_dim, "result"}
    };
    for (const auto& item : exports) {
        if (overlap(item.pointer, item.count * sizeof(float), scratch, scratch_bytes))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");
    }
    if (native_key) {
        const size_t native_bytes = native_q8_1_bytes(n_embd);
        const size_t weight_bytes = native_mmvq_weight_bytes(w.key_native_type, n_embd, hc_dim);
        if ((reinterpret_cast<uintptr_t>(w.key_native_data) & 3u) ||
            (reinterpret_cast<uintptr_t>(w.key_native_q8_1) & 3u))
            throw std::invalid_argument("ple_block: native key buffers require four-byte alignment");
        const struct Region { const void* pointer; size_t bytes; } regions[] = {
            {scratch, scratch_bytes}, {emb, (size_t) n_embd * 4},
            {hidden, (size_t) hc_dim * 4}, {hist_rows, (size_t) NG_HIST * hc_dim * 4},
            {w.key_native_data, weight_bytes}, {w.value_bf16, (size_t) n_embd * n_embd * 2},
            {w.norm_key, (size_t) hc_dim * 4}, {w.norm_query, (size_t) hc_dim * 4},
            {w.norm_conv, (size_t) hc_dim * 4}, {w.conv1d_f16, (size_t) PLE_CONV_KERNEL * hc_dim * 2}
        };
        for (const auto& region : regions)
            if (overlap(w.key_native_q8_1, native_bytes, region.pointer, region.bytes))
                throw std::invalid_argument("ple_block: native key scratch overlaps workspace, input or weight");
        for (const auto& item : exports)
            if (overlap(w.key_native_q8_1, native_bytes, item.pointer, item.count * sizeof(float)))
                throw std::invalid_argument(std::string("ple_block: native key scratch overlaps output ") + item.name);
    }
    uint8_t* base = (uint8_t*) scratch;
    float* d_key = (float*) base;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_bytes + 15) & ~(size_t) 15));

    if (w.pre_key != nullptr) {
        cudaMemcpyAsync(d_key, w.pre_key, (size_t) hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (w.key_bf16 != nullptr) {
        bf16_gemv_fp32_mmvf(emb, w.key_bf16, d_key, n_embd, hc_dim, stream);
    } else if (native_key) {
        native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1, d_key, n_embd, hc_dim, 1, stream);
    } else {
        quantize_q8_0(emb, d_act, n_embd, st);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, st);
    }
    const bool shelf_fused =
        !native_postops && ple_shelf_hc_enabled() && (n_embd & 3) == 0 && (n_embd >> 2) <= 4 * THREADS &&
        is_aligned16(d_key) && is_aligned16(hidden) && is_aligned16(d_value) && is_aligned16(d_gated) &&
        is_aligned16(d_norm) && is_aligned16(w.norm_key) && is_aligned16(w.norm_query) &&
        is_aligned16(w.norm_conv) && (((uintptr_t) w.conv1d_f16 & 7u) == 0);
    if (shelf_fused) {
        ple_gnorm_gate_w32_kernel<<<hc, THREADS, 0, st>>>(
            d_key, hidden, w.norm_key, w.norm_query, d_key, d_gate, n_embd, NG_RMS_EPS,
            1.0f / sqrtf((float) n_embd));
    } else if (!native_postops) {
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_key, w.norm_key, d_key, n_embd, NG_RMS_EPS);
        gnorm_kernel<<<hc, THREADS, 0, st>>>(hidden, w.norm_query, d_query, n_embd, NG_RMS_EPS);
    }

    if (w.pre_value != nullptr) {
        cudaMemcpyAsync(d_value, w.pre_value, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (native_bf16) {
        bf16_gemv_fp32_mmvf(emb, w.value_bf16, d_value, n_embd, n_embd, stream);
    } else {
        if ((n_embd & 3) == 0 && is_aligned16(emb) && (((uintptr_t) d_emb16 & 7u) == 0)) {
            const int n4 = n_embd >> 2;
            to_bf16_vec4_kernel<<<(n4 + THREADS - 1) / THREADS, THREADS, 0, st>>>(
                reinterpret_cast<const float4*>(emb), reinterpret_cast<uint2*>(d_emb16), n4);
        } else {
            to_bf16_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(emb, d_emb16, n_embd);
        }
        bf16_gemv_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_emb16, w.value_bf16, d_value, n_embd, n_embd);
    }

    const float* normalized_key = d_key;
    if (native_postops) {
        NativePlePostopsBuffers buffers{d_query, d_norm, d_gate, d_gated, d_norm, d_conv, out.result};
        native_ple_postops(d_key, hidden, d_value, hist_rows, w, buffers, stream);
        normalized_key = d_query;
    } else if (shelf_fused) {
        ple_bcast_gnorm_w32_kernel<<<hc, THREADS, 0, st>>>(
            d_value, d_gate, w.norm_conv, d_gated, d_norm, n_embd, NG_RMS_EPS);
        ple_conv_add3_w32_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(
            hist_rows, d_norm, w.conv1d_f16, hidden, d_gated, out.conv ? d_conv : nullptr, out.result, hc_dim);
    } else {
        gate_kernel<<<hc, THREADS, 0, st>>>(d_key, d_query, d_gate, n_embd, 1.0f / sqrtf((float) n_embd));
        if ((n_embd & 3) == 0 && is_aligned16(d_value) && is_aligned16(d_gated)) {
            const int n4 = n_embd >> 2, tot4 = n4 * hc;
            bcast_vec4_kernel<<<(tot4 + THREADS - 1) / THREADS, THREADS, 0, st>>>(
                reinterpret_cast<const float4*>(d_value), d_gate, reinterpret_cast<float4*>(d_gated), n4, hc);
        } else {
            bcast_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_value, d_gate, d_gated, n_embd, hc);
        }
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_gated, w.norm_conv, d_norm, n_embd, NG_RMS_EPS);
        conv_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(
            hist_rows, d_norm, w.conv1d_f16, d_conv, hc_dim, PLE_CONV_KERNEL, NGRAM_SIZE, NG_HIST);
        if ((hc_dim & 3) == 0 && is_aligned16(hidden) && is_aligned16(d_gated) &&
            is_aligned16(d_conv) && is_aligned16(out.result)) {
            const int n4 = hc_dim >> 2;
            add3_vec4_kernel<<<(n4 + THREADS - 1) / THREADS, THREADS, 0, st>>>(
                reinterpret_cast<const float4*>(hidden), reinterpret_cast<const float4*>(d_gated),
                reinterpret_cast<const float4*>(d_conv), reinterpret_cast<float4*>(out.result), n4);
        } else {
            add3_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(hidden, d_gated, d_conv, out.result, hc_dim);
        }
    }

    if (out.key) ck(cudaMemcpyAsync(out.key, normalized_key, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "key");
    if (out.value) ck(cudaMemcpyAsync(out.value, d_value, n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st), "value");
    if (out.gate) ck(cudaMemcpyAsync(out.gate, d_gate, hc * sizeof(float), cudaMemcpyDeviceToDevice, st), "gate");
    if (out.gated) ck(cudaMemcpyAsync(out.gated, d_gated, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "gated");
    if (out.normalized) ck(cudaMemcpyAsync(out.normalized, d_norm, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "norm");
    if (out.conv) ck(cudaMemcpyAsync(out.conv, d_conv, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "conv");
    ck(cudaGetLastError(), "launch");
}

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    if (!projected_key || !projected_value || !hidden || !hist_rows || !out.result || !scratch) return;
    const int n_embd = NG_N_EMBD, hc_dim = NG_HC_DIM;
    float* d_key = (float*) scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops(projected_key, hidden, projected_value, hist_rows, w, buffers, stream);
}

void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    if (ple_shelf_hc_enabled() && is_aligned16(out) && (((uintptr_t) raw & 1u) == 0)) {
        static_assert(PLE_HEAD_DIM % 32 == 0 && PLE_ROW_BYTES == (PLE_HEAD_DIM / 32) * 18,
                      "IQ4_NL block geometry mismatch");
        const int64_t n_blks = rows * (PLE_HEAD_DIM / 32);
        ple_iq4nl_dequant_w32_kernel<<<(unsigned) ((n_blks + 63) / 64), 256, 0, (cudaStream_t) stream>>>(
            raw, n_blks, reinterpret_cast<float4*>(out));
        return;
    }
    ple_iq4nl_dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(raw, n, out);
}

}  // namespace strata::kernels
