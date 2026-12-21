// src/kernels/cuda/gdn.cu - P2.S2: the gated delta-net's non-projection parts.
//
// See include/strata/kernels/gdn.hpp for the state layout (S, h_v, S) and for why the recurrence needs no
// barrier at all: every line of it touches only one (j, h) column, so one thread owns a column end to end.
#include "strata/kernels/gdn.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gdn.cu requires gfx1101 Wave32");
#endif

constexpr int JTHREADS = 32;   ///< threads along j, the state's fast axis
constexpr int MAX_H = 1;       ///< heads staged in shared memory per block

__device__ __forceinline__ float sigmoid_f(float x) {
    if (!isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
    if (x >= 88.0f) return 1.0f;
    if (x <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_safe_decay_exp(float g) {
    if (!isfinite(g)) return 0.0f;
    return expf(fminf(fmaxf(g, -80.0f), 0.0f));
}

__device__ __forceinline__ float gdn_safe_rsqrt(float denom) {
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
}

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// Wave s11p35: Pure-FP32 Neumaier double-float (48-bit mantissa precision, zero FP64 instructions on RDNA3).
struct GdnFp32Dd {
    float hi;
    float lo;
};

__device__ __forceinline__ GdnFp32Dd gdn_dd_add(GdnFp32Dd a, float x) {
    const float t = a.hi + x;
    const float c = (fabsf(a.hi) >= fabsf(x)) ? ((a.hi - t) + x) : ((x - t) + a.hi);
    return {t, a.lo + c};
}

__device__ __forceinline__ GdnFp32Dd gdn_dd_merge(GdnFp32Dd a, GdnFp32Dd b) {
    GdnFp32Dd r = gdn_dd_add(a, b.hi);
    r.lo += b.lo;
    return r;
}

template <int O>
__device__ __forceinline__ float shfl_xor_f32_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
    int bits = __float_as_int(v);
    if constexpr (O == 16) {
        bits = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        bits = __builtin_amdgcn_update_dpp(0, bits, 0x160 | O, 0xF, 0xF, true);
    }
    return __int_as_float(bits);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, O);
#endif
}

__device__ __forceinline__ float warp_sum_dd_f32(GdnFp32Dd v) {
    v = gdn_dd_merge(v, {shfl_xor_f32_dpp<16>(v.hi), shfl_xor_f32_dpp<16>(v.lo)});
    v = gdn_dd_merge(v, {shfl_xor_f32_dpp<8>(v.hi),  shfl_xor_f32_dpp<8>(v.lo)});
    v = gdn_dd_merge(v, {shfl_xor_f32_dpp<4>(v.hi),  shfl_xor_f32_dpp<4>(v.lo)});
    v = gdn_dd_merge(v, {shfl_xor_f32_dpp<2>(v.hi),  shfl_xor_f32_dpp<2>(v.lo)});
    v = gdn_dd_merge(v, {shfl_xor_f32_dpp<1>(v.hi),  shfl_xor_f32_dpp<1>(v.lo)});
    return v.hi + v.lo;
}

/// One step of the recurrence.  One thread per (h, j) column of the state.
__global__ void __launch_bounds__(JTHREADS, 8) gdn_step_kernel(float* __restrict__ state, const float* __restrict__ q,
                                const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ gate, const float* __restrict__ beta,
                                float* __restrict__ o, int S, int h_k, int h_v) {
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ __align__(16) float ks[128];
    __shared__ __align__(16) float qs[128];

    const int h = static_cast<int>(blockIdx.y);
    if (h >= h_v) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.x) * JTHREADS + lane;
    const int src = h % h_k;                       // MODULO head pairing
    const float* k_src = k + static_cast<size_t>(src) * S;
    const float* q_src = q + static_cast<size_t>(src) * S;

    if ((S & 3) == 0 && is_aligned_16(k_src) && is_aligned_16(q_src)) {
        const int s4 = S >> 2;
        const float4* k4 = reinterpret_cast<const float4*>(k_src);
        const float4* q4 = reinterpret_cast<const float4*>(q_src);
        float4* ks4 = reinterpret_cast<float4*>(ks);
        float4* qs4 = reinterpret_cast<float4*>(qs);
        for (int i = lane; i < s4; i += JTHREADS) {
            ks4[i] = k4[i];
            qs4[i] = q4[i];
        }
    } else {
        for (int i = lane; i < S; i += JTHREADS) {
            ks[i] = k_src[i];
            qs[i] = q_src[i];
        }
    }
#if defined(__HIPCC__) && (JTHREADS <= 32)
    ::strata::core::hip_lds_wait();
#else
    __syncthreads();
#endif
    if (j >= S) return;

    // Uniform per-head scalars loaded via RDNA3 scalar path (zero LDS traffic).
    const float dec = gdn_safe_decay_exp(gate[h]);
    const float b = beta[h];
    float* col = state + static_cast<size_t>(h) * S + j;        // (S, h_v, S) with j fastest
    const size_t stride = static_cast<size_t>(h_v) * S;

    // pass 1: decay the state and contract it against k.  Decay BEFORE the update - PROPERTY 5.
    float sk = 0.0f;
#pragma unroll 4
    for (int i = 0; i < S; ++i) {
        const float s = col[static_cast<size_t>(i) * stride] * dec;
        col[static_cast<size_t>(i) * stride] = s;
        sk += s * ks[i];
    }
    const float d = (v[static_cast<size_t>(h) * S + j] - sk) * b;
    // pass 2: the rank-1 update, then read out against q using the UPDATED state
    float dot = 0.0f;
#pragma unroll 4
    for (int i = 0; i < S; ++i) {
        const float s = col[static_cast<size_t>(i) * stride] + ks[i] * d;
        col[static_cast<size_t>(i) * stride] = s;
        dot += s * qs[i];
    }
    o[static_cast<size_t>(h) * S + j] = dot;
#else
    __shared__ __align__(16) float ks[MAX_H][128];
    __shared__ __align__(16) float qs[MAX_H][128];
    __shared__ __align__(16) float dec_s[MAX_H];
    __shared__ __align__(16) float beta_s[MAX_H];

    const int h0 = blockIdx.y * MAX_H;
    const int nh = min(MAX_H, h_v - h0);
    const int j = blockIdx.x * JTHREADS + threadIdx.x;

    // stage this block's q/k rows and its per-head scalars
    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const int src = h % h_k;                       // MODULO head pairing
        for (int i = threadIdx.x; i < S; i += JTHREADS) {
            ks[hi][i] = k[src * S + i];
            qs[hi][i] = q[src * S + i];
        }
        if (threadIdx.x == 0) {
            dec_s[hi] = gdn_safe_decay_exp(gate[h]);
            beta_s[hi] = beta[h];
        }
    }
#if defined(__HIPCC__) && (JTHREADS <= 32)
    ::strata::core::hip_lds_wait();
#else
    __syncthreads();
#endif
    if (j >= S) return;

    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const float dec = dec_s[hi], b = beta_s[hi];
        float* col = state + (size_t) h * S + j;        // (S, h_v, S) with j fastest
        const size_t stride = (size_t) h_v * S;

        // pass 1: decay the state and contract it against k.  Decay BEFORE the update - PROPERTY 5.
        float sk = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float s = col[(size_t) i * stride] * dec;
            col[(size_t) i * stride] = s;
            sk += s * ks[hi][i];
        }
        const float d = (v[(size_t) h * S + j] - sk) * b;
        // pass 2: the rank-1 update, then read out against q using the UPDATED state
        float dot = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float s = col[(size_t) i * stride] + ks[hi][i] * d;
            col[(size_t) i * stride] = s;
            dot += s * qs[hi][i];
        }
        o[(size_t) h * S + j] = dot;
    }
#endif
}

/// `ggml_ssm_conv`: out[c] = sum_i inp[i][c] * kW[c*d_conv + i], inp = [conv_state | x], and the state slides.
/// One thread per channel; d_conv is 4, so the serial work per thread is a 4-tap dot and an unrolled shift.
__global__ void __launch_bounds__(256, 4) gdn_conv_kernel(float* __restrict__ cs, const float* __restrict__ x,
                                const float* __restrict__ kW, float* __restrict__ out, int C, int dc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
#if defined(__HIP_PLATFORM_AMD__)
    const float xc = x[c];
    if (dc == 4) {
        const float s0 = st[0];
        const float s1 = st[1];
        const float s2 = st[2];
        float w0, w1, w2, w3;
        if (is_aligned_16(w)) {
            const float4 wv = *reinterpret_cast<const float4*>(w);
            w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
        } else {
            w0 = w[0]; w1 = w[1]; w2 = w[2]; w3 = w[3];
        }
        float acc = s0 * w0;
        acc += s1 * w1;
        acc += s2 * w2;
        acc += xc * w3;
        out[c] = acc;
        st[0] = s1;
        st[1] = s2;
        st[2] = xc;
        return;
    }
#endif
    float acc = 0.0f;
    for (int i = 0; i < dc - 1; ++i) acc += st[i] * w[i];   // kernel[0] reads the OLDEST state row
    acc += x[c] * w[dc - 1];                                // the new input lands in the LAST tap
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];     // slide: drop the oldest, append the newest
    if (dc >= 2) st[dc - 2] = x[c];
}

/// `build_gdn_l2_norm`, one warp per row: x / sqrt(sum(x^2) + eps) over the last axis.
/// Wave s11p35: Pure-FP32 Neumaier double-float + Wave32 DPP + rsqrtf (zero FP64 on RDNA3).
__global__ void __launch_bounds__(32, 8) gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    const int row = blockIdx.x;
    float* p = x + (size_t) row * cols;
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x);
    if (cols == 128 && is_aligned_16(p)) {
        float4* p4 = reinterpret_cast<float4*>(p);
        float4 v = p4[lane];
        GdnFp32Dd acc{0.0f, 0.0f};
        acc = gdn_dd_add(acc, fmaf(v.x, v.x, v.y * v.y));
        acc = gdn_dd_add(acc, fmaf(v.z, v.z, v.w * v.w));
        const float ssum = warp_sum_dd_f32(acc);
        const float inv = gdn_safe_rsqrt(ssum + eps);
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        p4[lane] = v;
        return;
    }
    if ((cols & 3) == 0 && is_aligned_16(p)) {
        const int c4 = cols >> 2;
        float4* p4 = reinterpret_cast<float4*>(p);
        GdnFp32Dd acc{0.0f, 0.0f};
        for (int i = lane; i < c4; i += 32) {
            const float4 v = p4[i];
            acc = gdn_dd_add(acc, fmaf(v.x, v.x, v.y * v.y));
            acc = gdn_dd_add(acc, fmaf(v.z, v.z, v.w * v.w));
        }
        const float ssum = warp_sum_dd_f32(acc);
        const float inv = gdn_safe_rsqrt(ssum + eps);
        for (int i = lane; i < c4; i += 32) {
            float4 v = p4[i];
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            p4[i] = v;
        }
        return;
    }
#endif
    GdnFp32Dd acc{0.0f, 0.0f};
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc = gdn_dd_add(acc, p[i] * p[i]);
    const float ssum = warp_sum_dd_f32(acc);
    const float inv = gdn_safe_rsqrt(ssum + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] *= inv;
}

/// y = rms_norm(o, eps) * ssm_norm * sigmoid(z), one warp per head, norm over that head's S values.
/// Wave s11p35: Pure-FP32 Neumaier double-float + Wave32 DPP + rsqrtf (zero FP64 on RDNA3).
__global__ void __launch_bounds__(32, 8) gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ ssm_norm, float* __restrict__ y, int S,
                                    float eps) {
    const int h = blockIdx.x;
    const float* po = o + (size_t) h * S;
    const float* pz = z + (size_t) h * S;
    float* py = y + (size_t) h * S;
    const float inv_s = (S > 0) ? (1.0f / static_cast<float>(S)) : 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x);
    if (S == 128 && is_aligned_16(po) && is_aligned_16(pz) && is_aligned_16(ssm_norm) && is_aligned_16(py)) {
        const float4 ov = reinterpret_cast<const float4*>(po)[lane];
        const float4 zv = reinterpret_cast<const float4*>(pz)[lane];
        const float4 nv = reinterpret_cast<const float4*>(ssm_norm)[lane];
        GdnFp32Dd acc{0.0f, 0.0f};
        acc = gdn_dd_add(acc, fmaf(ov.x, ov.x, ov.y * ov.y));
        acc = gdn_dd_add(acc, fmaf(ov.z, ov.z, ov.w * ov.w));
        const float ssum = warp_sum_dd_f32(acc);
        const float inv = gdn_safe_rsqrt(fmaf(ssum, inv_s, eps));
        float4 yv;
        yv.x = ov.x * inv * nv.x * sigmoid_f(zv.x);
        yv.y = ov.y * inv * nv.y * sigmoid_f(zv.y);
        yv.z = ov.z * inv * nv.z * sigmoid_f(zv.z);
        yv.w = ov.w * inv * nv.w * sigmoid_f(zv.w);
        reinterpret_cast<float4*>(py)[lane] = yv;
        return;
    }
    if ((S & 3) == 0 && is_aligned_16(po) && is_aligned_16(pz) && is_aligned_16(ssm_norm) && is_aligned_16(py)) {
        const int s4 = S >> 2;
        const float4* po4 = reinterpret_cast<const float4*>(po);
        const float4* pz4 = reinterpret_cast<const float4*>(pz);
        const float4* pn4 = reinterpret_cast<const float4*>(ssm_norm);
        float4* py4 = reinterpret_cast<float4*>(py);
        GdnFp32Dd acc{0.0f, 0.0f};
        for (int i = lane; i < s4; i += 32) {
            const float4 ov = po4[i];
            acc = gdn_dd_add(acc, fmaf(ov.x, ov.x, ov.y * ov.y));
            acc = gdn_dd_add(acc, fmaf(ov.z, ov.z, ov.w * ov.w));
        }
        const float ssum = warp_sum_dd_f32(acc);
        const float inv = gdn_safe_rsqrt(fmaf(ssum, inv_s, eps));
        for (int i = lane; i < s4; i += 32) {
            const float4 ov = po4[i];
            const float4 zv = pz4[i];
            const float4 nv = pn4[i];
            float4 yv;
            yv.x = ov.x * inv * nv.x * sigmoid_f(zv.x);
            yv.y = ov.y * inv * nv.y * sigmoid_f(zv.y);
            yv.z = ov.z * inv * nv.z * sigmoid_f(zv.z);
            yv.w = ov.w * inv * nv.w * sigmoid_f(zv.w);
            py4[i] = yv;
        }
        return;
    }
#endif
    GdnFp32Dd acc{0.0f, 0.0f};
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc = gdn_dd_add(acc, po[i] * po[i]);
    const float ssum = warp_sum_dd_f32(acc);
    const float inv = gdn_safe_rsqrt(fmaf(ssum, inv_s, eps));
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
}

inline void finish_gdn(void* stream, const char* what) {
#if defined(__HIP_PLATFORM_AMD__)
    (void) stream;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
#else
    const cudaError_t e = (stream == nullptr) ? cudaDeviceSynchronize() : cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
#endif
}

}  // namespace

void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
              const float* beta, float* o, const GdnShapes& s, void* stream) {
    if (s.S <= 0 || s.h_k <= 0 || s.h_v <= 0 || !state || !q || !k || !v || !gate || !beta || !o) return;
    if (s.S > 128) {
        std::fprintf(stderr, "gdn_step: S = %lld exceeds the staged 128 (`ks`/`qs` are [8][128])\n",
                     (long long) s.S);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((s.S + JTHREADS - 1) / JTHREADS),
                    (unsigned) ((s.h_v + MAX_H - 1) / MAX_H));
    gdn_step_kernel<<<grid, JTHREADS, 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta, o, (int) s.S,
                                                                  (int) s.h_k, (int) s.h_v);
    finish_gdn(stream, "gdn_step");
}

void gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                   int64_t d_conv, void* stream) {
    if (channels <= 0 || d_conv < 1 || !x || !kW || !out || (d_conv > 1 && !conv_state)) return;
    const int blocks = (int) ((channels + 255) / 256);
    gdn_conv_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(conv_state, x, kW, out, (int) channels,
                                                               (int) d_conv);
    finish_gdn(stream, "gdn_conv_step");
}

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0 || !x) return;
    if (cols > 1024) {
        std::fprintf(stderr, "gdn_l2_norm: cols = %lld exceeds the 1024-wide warp reduction\n", (long long) cols);
        std::exit(1);
    }
    gdn_l2_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, (int) cols, eps);
    finish_gdn(stream, "gdn_l2_norm");
}

/// `beta = sigmoid(beta)`, in place, over the `h_v` per-head scalars.
__global__ void __launch_bounds__(128, 4) gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) beta[i] = sigmoid_f(beta[i]);
}

void gdn_beta_gate(float* beta, int64_t h_v, void* stream) {
    if (beta == nullptr || h_v <= 0) return;
    const int n = (int) h_v;
    gdn_beta_gate_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, (cudaStream_t) stream>>>(beta, n);
    finish_gdn(stream, "gdn_beta_gate");
}

void gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                  float eps, void* stream) {
    if (h_v <= 0 || S <= 0 || !o || !z || !ssm_norm || !y) return;
    gdn_out_norm_kernel<<<(unsigned) h_v, 32, 0, (cudaStream_t) stream>>>(o, z, ssm_norm, y, (int) S, eps);
    finish_gdn(stream, "gdn_out_norm");
}

}  // namespace strata::kernels
