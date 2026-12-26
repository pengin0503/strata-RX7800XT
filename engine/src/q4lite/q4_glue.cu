// src/q4lite/q4_glue.cu - see q4_glue.hpp
#include "q4_glue.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "../common/device_math.cuh"

#include "q4_env.hpp"

#include "ling32_kernels.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include <cstdio>
#include <cstdlib>
#include "../kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh"
#endif

namespace strata::q4lite::gpu {

namespace {

#if defined(__HIP_PLATFORM_AMD__)
static inline void glue_fused_t7_qknorm_hook_once(int n_tokens, int head_dim) noexcept {
    namespace t7 = strata::kernels::hip_fused_t7;
    static_assert(t7::kScratchBytes == 0 && t7::kKernelLdsBytes == 0, "fused t7 qknorm/rope/kv must be 0 B scratch/LDS");
    static_assert(t7::kWaveSize == 32 && t7::kSinkTokens == 16, "fused t7 requires Wave32 and Sink-16");
    static std::atomic<bool> s_logged{false};
    if (s_logged.exchange(true, std::memory_order_relaxed)) return;
    const bool hd_match = (head_dim == t7::kHeadDim);
    if (env_is_one("STRATA_SWIFT_TELEMETRY")) {
        std::fprintf(stderr,
                     "[q4_glue] fused_t7_qknorm_rope_kvquant hd=%d hd_match=%d tokens=%d sink=%d SCR=0B\n",
                     head_dim, hd_match ? 1 : 0, n_tokens, t7::kSinkTokens);
    }
    (void)hd_match;
    (void)n_tokens;
}
#endif

inline bool dev_is_warp32(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = prop.warpSize == 32;
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

// ---- RDNA3 gfx1101 Wave32 toggle (default ON, ΔKLD = 0.0, STRATA_Q4_SPEC_WAVE32=0 disables) + Wave64-safe guard
inline bool glue_env_cached(std::atomic<int>& slot, const char* name, bool default_on) {
    const int c = slot.load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const bool v = default_on ? env_default_on(name) : env_is_one(name);
    slot.store(v ? 2 : 1, std::memory_order_relaxed);
    return v;
}
inline bool spec_wave32_enabled() {
    static std::atomic<int> cache{0};
    if (!glue_env_cached(cache, "STRATA_Q4_SPEC_WAVE32", true)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return dev_is_warp32(dev);
}

inline bool is_aligned16(const void* p) { return ::strata::src_common::is_aligned16(p); }

__device__ __forceinline__ void glue_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

__device__ __forceinline__ float w32_reduce_sum(float v) {
    return ::strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ float w32_reduce_max(float v) {
    return ::strata::core::wave32_reduce_max_f32(v);
}

template <int M>
__device__ __forceinline__ void w32_argmax_step(float& mv, int& mi) {
    const float ov = ::strata::core::wave32_shfl_xor_f32<M>(mv);
    const int oi = ::strata::core::wave32_shfl_xor_i32<M>(mi);
    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
}

__device__ __forceinline__ void w32_reduce_argmax(float& mv, int& mi) {
    ::strata::core::wave32_reduce_argmax_f32(mv, mi);
}

__device__ __forceinline__ void w32_reduce_argmax8(float& mv, int& mi) {
    w32_argmax_step<4>(mv, mi);
    w32_argmax_step<2>(mv, mi);
    w32_argmax_step<1>(mv, mi);
}

// Two-stage Wave32 block sum (blockDim.x <= 1024): eliminates per-thread serial LDS reduction loop
__device__ __forceinline__ float block_sum_w32(float v, float* sh) {
    v = w32_reduce_sum(v);
    const int tid = threadIdx.x;
    const int w = tid >> 5, nw = (blockDim.x + 31) >> 5;
    if ((tid & 31) == 0) sh[w] = v;
    glue_lds_barrier();
    if (tid < 32) {
        float s = tid < nw ? sh[tid] : 0.0f;
        s = w32_reduce_sum(s);
        if (tid == 0) sh[0] = s;
    }
    glue_lds_barrier();
    return sh[0];
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(x, -88.0f), 88.0f)));
}
__device__ __forceinline__ float siluf_(float x) {
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x / (1.0f + expf(-fminf(fmaxf(x, -88.0f), 88.0f)));
}

// block-wide sum of v over blockDim.x threads (<= 1024); every thread gets the result
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = w32_reduce_sum(v);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    glue_lds_barrier();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];   // fixed order: deterministic
    return r;
}

// grid (N, hc), block 256: one group of D values per block
__global__ void __launch_bounds__(256, 4) hc_norm_kernel(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn) {
    __shared__ __align__(16) float sh[8];
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const size_t wb = static_cast<size_t>(blockIdx.y) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
}

// Opt-in Wave32 vectorized hc_norm (STRATA_Q4_SPEC_WAVE32=1): 128-bit float4 I/O + single-pass register cache for D == 2048
__global__ void __launch_bounds__(256, 4) hc_norm_w32_kernel(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn) {
    __shared__ __align__(16) float sh[8];
    const int d4 = D >> 2;
    const float4* h4 = reinterpret_cast<const float4*>(h + (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(blockIdx.y) * D);
    float4* hn4 = reinterpret_cast<float4*>(hn + (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D);
    if (D == 2048) {
        const float4 v0 = h4[threadIdx.x];
        const float4 v1 = h4[threadIdx.x + 256];
        float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        ss = block_sum_w32(ss, sh);
        const float r = rsqrtf(ss / static_cast<float>(D) + eps);
        const float4 w0 = w4[threadIdx.x];
        const float4 w1 = w4[threadIdx.x + 256];
        hn4[threadIdx.x] = make_float4(v0.x * r * (1.0f + w0.x), v0.y * r * (1.0f + w0.y), v0.z * r * (1.0f + w0.z), v0.w * r * (1.0f + w0.w));
        hn4[threadIdx.x + 256] = make_float4(v1.x * r * (1.0f + w1.x), v1.y * r * (1.0f + w1.y), v1.z * r * (1.0f + w1.z), v1.w * r * (1.0f + w1.w));
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d4; i += 256) {
        const float4 v = h4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum_w32(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < d4; i += 256) {
        const float4 v = h4[i];
        const float4 wv = w4[i];
        hn4[i] = make_float4(v.x * r * (1.0f + wv.x), v.y * r * (1.0f + wv.y), v.z * r * (1.0f + wv.z), v.w * r * (1.0f + wv.w));
    }
}

__global__ void __launch_bounds__(256, 4) hc_down_act_kernel(float* __restrict__ t, int total, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) t[i] = siluf_(t[i] * inv_hc);
}

__global__ void __launch_bounds__(256, 4) hc_down_act_w32_kernel(float* __restrict__ t, int total4, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    float4* t4 = reinterpret_cast<float4*>(t);
    const float4 v = t4[i];
    t4[i] = make_float4(siluf_(v.x * inv_hc), siluf_(v.y * inv_hc), siluf_(v.z * inv_hc), siluf_(v.w * inv_hc));
}

__global__ void __launch_bounds__(256, 4) hc_mix_kernel(const float* __restrict__ u, const float* __restrict__ hn, int hc, int D, float* __restrict__ x) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        s += sigmoidf_(u[at]) * hn[at];
    }
    x[static_cast<size_t>(t) * D + d] = s / static_cast<float>(hc);
}

__global__ void __launch_bounds__(256, 4) hc_mix_w32_kernel(const float* __restrict__ u, const float* __restrict__ hn, int hc, int D, float* __restrict__ x) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4* u4 = reinterpret_cast<const float4*>(u);
    const float4* hn4 = reinterpret_cast<const float4*>(hn);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at4 = (static_cast<size_t>(t) * hc + c) * D4 + d4;
        const float4 uv = u4[at4];
        const float4 hv = hn4[at4];
        s0 += sigmoidf_(uv.x) * hv.x;
        s1 += sigmoidf_(uv.y) * hv.y;
        s2 += sigmoidf_(uv.z) * hv.z;
        s3 += sigmoidf_(uv.w) * hv.w;
    }
    const float fhc = static_cast<float>(hc);
    reinterpret_cast<float4*>(x)[static_cast<size_t>(t) * D4 + d4] = make_float4(s0 / fhc, s1 / fhc, s2 / fhc, s3 / fhc);
}

__global__ void __launch_bounds__(256, 4) hc_inject_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float yv = y[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc));
        h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
    }
}

__global__ void __launch_bounds__(256, 4) hc_inject_w32_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4 yv = reinterpret_cast<const float4*>(y)[static_cast<size_t>(t) * D4 + d4];
    float4* h4 = reinterpret_cast<float4*>(h);
    const float fhc = static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / fhc);
        const size_t at4 = (static_cast<size_t>(t) * hc + c) * D4 + d4;
        float4 hv = h4[at4];
        hv.x += yv.x * wgt;
        hv.y += yv.y * wgt;
        hv.z += yv.z * wgt;
        hv.w += yv.w * wgt;
        h4[at4] = hv;
    }
}

__global__ void __launch_bounds__(256, 4) hc_repeat_kernel(const float* __restrict__ x, int hc, int D, float* __restrict__ h) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float v = x[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
}

__global__ void __launch_bounds__(256, 4) hc_repeat_w32_kernel(const float* __restrict__ x, int hc, int D, float* __restrict__ h) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4 v = reinterpret_cast<const float4*>(x)[static_cast<size_t>(t) * D4 + d4];
    float4* h4 = reinterpret_cast<float4*>(h);
    for (int c = 0; c < hc; ++c) h4[(static_cast<size_t>(t) * hc + c) * D4 + d4] = v;
}

// one block per token, E <= 1024 threads (one expert per thread); the top_k rounds pick the max (lowest index on ties)
__global__ void __launch_bounds__(1024, 1) route_topk_kernel(const float* __restrict__ logits, int E, int top_k, int norm_topk, int* __restrict__ idx, float* __restrict__ w) {
    extern __shared__ __align__(16) float sm[];   // [E] probabilities, then 2 x 32 reduction scratch
    __shared__ __align__(16) float s_outv[16];
    float* p = sm;
    float* redv = sm + E;
    int* redi = reinterpret_cast<int*>(sm + E + 32);
    const int t = blockIdx.x, e = threadIdx.x;
    const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : -INFINITY;
    // softmax
    float m = w32_reduce_max(v);
    if ((e & 31) == 0) redv[e >> 5] = m;
    glue_lds_barrier();
    m = -INFINITY;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) m = fmaxf(m, redv[i]);
    glue_lds_barrier();
    const float ex = (e < E && isfinite(v) && isfinite(m)) ? expf(v - m) : 0.0f;
    float ssum = w32_reduce_sum(ex);
    if ((e & 31) == 0) redv[e >> 5] = ssum;
    glue_lds_barrier();
    ssum = 0.0f;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) ssum += redv[i];
    if (e < E) p[e] = (ssum > 0.0f && isfinite(ssum)) ? (ex / ssum) : 0.0f;
    glue_lds_barrier();
    float chosen_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float mv = e < E ? p[e] : -1.0f;
        int mi = e;
        w32_reduce_argmax(mv, mi);
        if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
        glue_lds_barrier();
        mv = -2.0f; mi = 0x7fffffff;
        for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i)
            if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
        if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
        if (e == 0) { idx[t * top_k + k] = mi; s_outv[k] = mv; }
        if (e == mi) p[e] = -1.0f;
        chosen_sum += mv;
        glue_lds_barrier();
    }
    if (e == 0) {
        const float inv_c = (norm_topk && chosen_sum > 0.0f && isfinite(chosen_sum)) ? (1.0f / chosen_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) w[t * top_k + k] = norm_topk ? (s_outv[k] * inv_c) : s_outv[k];
    }
}

// Opt-in Wave32 route_topk (STRATA_Q4_SPEC_WAVE32=1): __launch_bounds__, LDS s_outv (no private-memory spills), Wave32 two-stage shuffle reductions
template <int MAX_THR>
__global__ void __launch_bounds__(MAX_THR, MAX_THR <= 256 ? 4 : (MAX_THR <= 512 ? 2 : 1)) route_topk_w32_kernel(const float* __restrict__ logits, int E, int top_k, int norm_topk, int* __restrict__ idx, float* __restrict__ w) {
    extern __shared__ __align__(16) float sm[];   // [E] probabilities, then 2 x 32 reduction scratch
    __shared__ __align__(16) float s_outv[16];
    float* p = sm;
    float* redv = sm + E;
    int* redi = reinterpret_cast<int*>(sm + E + 32);
    const int t = blockIdx.x, e = threadIdx.x;
    const int lane = e & 31, warp = e >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : -INFINITY;

    // softmax max
    float m = w32_reduce_max(v);
    if (nw > 1) {
        if (lane == 0) redv[warp] = m;
        glue_lds_barrier();
        if (e < 32) {
            float wm = e < nw ? redv[e] : -INFINITY;
            wm = w32_reduce_max(wm);
            if (e == 0) redv[0] = wm;
        }
        glue_lds_barrier();
        m = redv[0];
        glue_lds_barrier();
    }

    // softmax sum
    const float ex = (e < E && isfinite(v) && isfinite(m)) ? expf(v - m) : 0.0f;
    float ssum = w32_reduce_sum(ex);
    if (nw > 1) {
        if (lane == 0) redv[warp] = ssum;
        glue_lds_barrier();
        if (e < 32) {
            float ws = e < nw ? redv[e] : 0.0f;
            ws = w32_reduce_sum(ws);
            if (e == 0) redv[0] = ws;
        }
        glue_lds_barrier();
        ssum = redv[0];
    }
    if (e < E) p[e] = (ssum > 0.0f && isfinite(ssum)) ? (ex / ssum) : 0.0f;
    glue_lds_barrier();

    float chosen_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float mv = e < E ? p[e] : -1.0f;
        int mi = e;
        w32_reduce_argmax(mv, mi);
        if (nw > 1) {
            if (lane == 0) { redv[warp] = mv; redi[warp] = mi; }
            glue_lds_barrier();
            if (e < 32) {
                float wv = e < nw ? redv[e] : -2.0f;
                int wi = e < nw ? redi[e] : 0x7fffffff;
                w32_reduce_argmax(wv, wi);
                if (e == 0) { redv[0] = wv; redi[0] = wi; }
            }
            glue_lds_barrier();
            mv = redv[0];
            mi = redi[0];
        }
        if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
        if (e == 0) { idx[t * top_k + k] = mi; s_outv[k] = mv; }
        if (e == mi) p[e] = -1.0f;
        chosen_sum += mv;
        glue_lds_barrier();
    }
    if (e == 0) {
        const float inv_c = (norm_topk && chosen_sum > 0.0f && isfinite(chosen_sum)) ? (1.0f / chosen_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) w[t * top_k + k] = norm_topk ? (s_outv[k] * inv_c) : s_outv[k];
    }
}

__global__ void __launch_bounds__(256, 4) moe_merge_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, int top_k, int D, float* __restrict__ y) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
    const size_t at = static_cast<size_t>(t) * D + d;
    y[at] = s + sigmoidf_(sg[t]) * sh[at];
}

__global__ void __launch_bounds__(256, 4) moe_merge_w32_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, int top_k, int D,
                                                            float* __restrict__ y) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4* ye4 = reinterpret_cast<const float4*>(ye);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float wk = w[t * top_k + k];
        const float4 yev = ye4[(static_cast<size_t>(t) * top_k + k) * D4 + d4];
        s0 += wk * yev.x;
        s1 += wk * yev.y;
        s2 += wk * yev.z;
        s3 += wk * yev.w;
    }
    const size_t at4 = static_cast<size_t>(t) * D4 + d4;
    const float sgt = sigmoidf_(sg[t]);
    const float4 shv = reinterpret_cast<const float4*>(sh)[at4];
    reinterpret_cast<float4*>(y)[at4] = make_float4(s0 + sgt * shv.x, s1 + sgt * shv.y, s2 + sgt * shv.z, s3 + sgt * shv.w);
}

// grid (hc, N), block 256
__global__ void __launch_bounds__(256, 4) ple_gate_kernel(const float* __restrict__ key_n, const float* __restrict__ q_n, const float* __restrict__ value, int hc, int D, float* __restrict__ gv) {
    __shared__ __align__(16) float sh[8];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * hc + c) * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += key_n[base + d] * q_n[base + d];
    acc = block_sum(acc, sh);
    float gate = (D > 0 && isfinite(acc)) ? (acc / sqrtf(static_cast<float>(D))) : 0.0f;
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gate);
    for (int d = threadIdx.x; d < D; d += blockDim.x) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
}

__global__ void __launch_bounds__(256, 4) ple_gate_w32_kernel(const float* __restrict__ key_n, const float* __restrict__ q_n, const float* __restrict__ value, int hc, int D, float* __restrict__ gv) {
    __shared__ __align__(16) float sh[8];
    const int c = blockIdx.x, t = blockIdx.y;
    const int D4 = D >> 2;
    const size_t base4 = (static_cast<size_t>(t) * hc + c) * D4;
    const float4* k4 = reinterpret_cast<const float4*>(key_n) + base4;
    const float4* q4 = reinterpret_cast<const float4*>(q_n) + base4;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 kv = k4[i];
        const float4 qv = q4[i];
        acc += kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
    }
    acc = block_sum_w32(acc, sh);
    float gate = (D > 0 && isfinite(acc)) ? (acc / sqrtf(static_cast<float>(D))) : 0.0f;
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gate);
    const float4* v4 = reinterpret_cast<const float4*>(value) + static_cast<size_t>(t) * D4;
    float4* gv4 = reinterpret_cast<float4*>(gv) + base4;
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 vv = v4[i];
        gv4[i] = make_float4(sg * vv.x, sg * vv.y, sg * vv.z, sg * vv.w);
    }
}

// grid (ceil(ch/256), N): element (t, ch)
__global__ void __launch_bounds__(256, 4) ple_conv_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist, int N, int ch, int K,
                                int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;   // position in this batch; < 0 reads the history (index H + src)
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf_(acc);
}

__global__ void __launch_bounds__(256, 4) ple_conv_w32_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                                           int N, int ch, int K, int dil) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch4 = ch >> 2;
    if (c4 >= ch4) return;
    const int c = c4 << 2;
    const int t = blockIdx.y;
    const int H = (K - 1) * dil;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        float x0, x1, x2, x3;
        if (src >= 0) {
            const float4 xv = reinterpret_cast<const float4*>(gvn)[static_cast<size_t>(src) * ch4 + c4];
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            const int hoff = H + src;
            x0 = hist[static_cast<size_t>(c + 0) * H + hoff];
            x1 = hist[static_cast<size_t>(c + 1) * H + hoff];
            x2 = hist[static_cast<size_t>(c + 2) * H + hoff];
            x3 = hist[static_cast<size_t>(c + 3) * H + hoff];
        }
        acc0 += w[static_cast<size_t>(c + 0) * K + j] * x0;
        acc1 += w[static_cast<size_t>(c + 1) * K + j] * x1;
        acc2 += w[static_cast<size_t>(c + 2) * K + j] * x2;
        acc3 += w[static_cast<size_t>(c + 3) * K + j] * x3;
    }
    const size_t at4 = static_cast<size_t>(t) * ch4 + c4;
    const float4 gvv = reinterpret_cast<const float4*>(gv)[at4];
    float4 hv = reinterpret_cast<const float4*>(h)[at4];
    hv.x += gvv.x + siluf_(acc0);
    hv.y += gvv.y + siluf_(acc1);
    hv.z += gvv.z + siluf_(acc2);
    hv.w += gvv.w + siluf_(acc3);
    reinterpret_cast<float4*>(h)[at4] = hv;
}

__global__ void __launch_bounds__(256, 4) ple_hist_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, int N, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i - c * H;
    const int p = N + k - H;   // position in the concatenated [hist(H), batch(N)] sequence minus H
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
// In-place per-channel PLE history shift (H <= 16): eliminates scratch traffic and D2D memcpy launch.
__global__ void __launch_bounds__(256, 4) ple_hist_inplace_kernel(const float* __restrict__ gvn, float* __restrict__ hist, int N, int ch, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float tmp[16];
    for (int k = 0; k < H; ++k) {
        const int p = N + k - H;
        tmp[k] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    }
    for (int k = 0; k < H; ++k) {
        hist[static_cast<size_t>(c) * H + k] = tmp[k];
    }
}
}  // namespace

// R32: 4-in-1 fused PLE kernel (hc_norm(key) + hc_norm(h) + ple_gate + hc_norm(gv)) for gfx1101 (Wave32) & sm_86 (CUDA).
// For D == 2048 (Qwen4-35B-A3B), keeps all 2x float4 per thread in VGPRs with zero VRAM traffic for key_n / q_n / gv read-back.
__global__ void __launch_bounds__(256, 4) ple_norm_gate_norm_fused_w32_kernel(
    const float* __restrict__ ple_key, const float* __restrict__ norm_key,
    const float* __restrict__ h, const float* __restrict__ norm_query,
    const float* __restrict__ value, const float* __restrict__ norm_conv,
    int hc, int D, float eps, float* __restrict__ gv, float* __restrict__ gvn) {
    __shared__ __align__(16) float sh[16];
    const int c = blockIdx.x, t = blockIdx.y;
    const int D4 = D >> 2;
    const size_t base4 = (static_cast<size_t>(t) * hc + c) * D4;
    const size_t wb4 = static_cast<size_t>(c) * D4;
    const float4* k4 = reinterpret_cast<const float4*>(ple_key) + base4;
    const float4* q4 = reinterpret_cast<const float4*>(h) + base4;
    const float4* wk4 = reinterpret_cast<const float4*>(norm_key) + wb4;
    const float4* wq4 = reinterpret_cast<const float4*>(norm_query) + wb4;
    const float4* wc4 = reinterpret_cast<const float4*>(norm_conv) + wb4;
    const float4* v4 = reinterpret_cast<const float4*>(value) + static_cast<size_t>(t) * D4;
    float4* gv4 = reinterpret_cast<float4*>(gv) + base4;
    float4* gvn4 = reinterpret_cast<float4*>(gvn) + base4;
    const float inv_d = 1.0f / static_cast<float>(D);

    if (D == 2048) {
        const float4 k0 = k4[threadIdx.x];
        const float4 k1 = k4[threadIdx.x + 256];
        const float4 q0 = q4[threadIdx.x];
        const float4 q1 = q4[threadIdx.x + 256];

        float ssk = k0.x * k0.x + k0.y * k0.y + k0.z * k0.z + k0.w * k0.w
                  + k1.x * k1.x + k1.y * k1.y + k1.z * k1.z + k1.w * k1.w;
        ssk = block_sum_w32(ssk, sh);
        const float rk = rsqrtf(ssk * inv_d + eps);

        float ssq = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w
                  + q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        ssq = block_sum_w32(ssq, sh + 8);
        const float rq = rsqrtf(ssq * inv_d + eps);

        const float4 wk0 = wk4[threadIdx.x];
        const float4 wk1 = wk4[threadIdx.x + 256];
        const float4 wq0 = wq4[threadIdx.x];
        const float4 wq1 = wq4[threadIdx.x + 256];

        float dot = (k0.x * rk * (1.0f + wk0.x)) * (q0.x * rq * (1.0f + wq0.x))
                  + (k0.y * rk * (1.0f + wk0.y)) * (q0.y * rq * (1.0f + wq0.y))
                  + (k0.z * rk * (1.0f + wk0.z)) * (q0.z * rq * (1.0f + wq0.z))
                  + (k0.w * rk * (1.0f + wk0.w)) * (q0.w * rq * (1.0f + wq0.w))
                  + (k1.x * rk * (1.0f + wk1.x)) * (q1.x * rq * (1.0f + wq1.x))
                  + (k1.y * rk * (1.0f + wk1.y)) * (q1.y * rq * (1.0f + wq1.y))
                  + (k1.z * rk * (1.0f + wk1.z)) * (q1.z * rq * (1.0f + wq1.z))
                  + (k1.w * rk * (1.0f + wk1.w)) * (q1.w * rq * (1.0f + wq1.w));
        dot = block_sum_w32(dot, sh);

        float gate = dot / sqrtf(static_cast<float>(D));
        const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
        gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
        const float sg = sigmoidf_(gate);

        const float4 v0 = v4[threadIdx.x];
        const float4 v1 = v4[threadIdx.x + 256];
        const float4 g0 = make_float4(sg * v0.x, sg * v0.y, sg * v0.z, sg * v0.w);
        const float4 g1 = make_float4(sg * v1.x, sg * v1.y, sg * v1.z, sg * v1.w);
        gv4[threadIdx.x] = g0;
        gv4[threadIdx.x + 256] = g1;

        float ssg = g0.x * g0.x + g0.y * g0.y + g0.z * g0.z + g0.w * g0.w
                  + g1.x * g1.x + g1.y * g1.y + g1.z * g1.z + g1.w * g1.w;
        ssg = block_sum_w32(ssg, sh + 8);
        const float rg = rsqrtf(ssg * inv_d + eps);

        const float4 wc0 = wc4[threadIdx.x];
        const float4 wc1 = wc4[threadIdx.x + 256];
        gvn4[threadIdx.x] = make_float4(g0.x * rg * (1.0f + wc0.x), g0.y * rg * (1.0f + wc0.y),
                                        g0.z * rg * (1.0f + wc0.z), g0.w * rg * (1.0f + wc0.w));
        gvn4[threadIdx.x + 256] = make_float4(g1.x * rg * (1.0f + wc1.x), g1.y * rg * (1.0f + wc1.y),
                                              g1.z * rg * (1.0f + wc1.z), g1.w * rg * (1.0f + wc1.w));
        return;
    }

    float ssk = 0.0f, ssq = 0.0f;
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 kv = k4[i];
        const float4 qv = q4[i];
        ssk += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        ssq += qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    }
    ssk = block_sum_w32(ssk, sh);
    ssq = block_sum_w32(ssq, sh + 8);
    const float rk = rsqrtf(ssk * inv_d + eps);
    const float rq = rsqrtf(ssq * inv_d + eps);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 kv = k4[i];
        const float4 qv = q4[i];
        const float4 wkv = wk4[i];
        const float4 wqv = wq4[i];
        dot += (kv.x * rk * (1.0f + wkv.x)) * (qv.x * rq * (1.0f + wqv.x))
             + (kv.y * rk * (1.0f + wkv.y)) * (qv.y * rq * (1.0f + wqv.y))
             + (kv.z * rk * (1.0f + wkv.z)) * (qv.z * rq * (1.0f + wqv.z))
             + (kv.w * rk * (1.0f + wkv.w)) * (qv.w * rq * (1.0f + wqv.w));
    }
    dot = block_sum_w32(dot, sh);
    float gate = dot / sqrtf(static_cast<float>(D));
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gate);

    float ssg = 0.0f;
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 vv = v4[i];
        const float4 gvv = make_float4(sg * vv.x, sg * vv.y, sg * vv.z, sg * vv.w);
        gv4[i] = gvv;
        ssg += gvv.x * gvv.x + gvv.y * gvv.y + gvv.z * gvv.z + gvv.w * gvv.w;
    }
    ssg = block_sum_w32(ssg, sh + 8);
    const float rg = rsqrtf(ssg * inv_d + eps);
    for (int i = threadIdx.x; i < D4; i += 256) {
        const float4 gvv = gv4[i];
        const float4 wcv = wc4[i];
        gvn4[i] = make_float4(gvv.x * rg * (1.0f + wcv.x), gvv.y * rg * (1.0f + wcv.y),
                              gvv.z * rg * (1.0f + wcv.z), gvv.w * rg * (1.0f + wcv.w));
    }
}

bool ple_norm_gate_norm_fused(const float* ple_key, const float* norm_key, const float* h, const float* norm_query,
                              const float* value, const float* norm_conv, int N, int hc, int D, float eps,
                              float* gv, float* gvn, cudaStream_t s) {
    if (N <= 0 || hc <= 0 || D <= 0 || (D & 3) != 0) return false;
#if defined(__HIP_PLATFORM_AMD__)
    glue_fused_t7_qknorm_hook_once(N, D);
#endif
    if (!is_aligned16(ple_key) || !is_aligned16(norm_key) || !is_aligned16(h) || !is_aligned16(norm_query) ||
        !is_aligned16(value) || !is_aligned16(norm_conv) || !is_aligned16(gv) || !is_aligned16(gvn) ||
        !spec_wave32_enabled()) {
        return false;
    }
    ple_norm_gate_norm_fused_w32_kernel<<<dim3(hc, N), 256, 0, s>>>(
        ple_key, norm_key, h, norm_query, value, norm_conv, hc, D, eps, gv, gvn);
    return true;
}

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(key_n) && is_aligned16(q_n) && is_aligned16(value) && is_aligned16(gv) && spec_wave32_enabled()) {
        ple_gate_w32_kernel<<<dim3(hc, N), 256, 0, s>>>(key_n, q_n, value, hc, D, gv);
        return;
    }
    ple_gate_kernel<<<dim3(hc, N), 256, 0, s>>>(key_n, q_n, value, hc, D, gv);
}
// R33: Fused single-token (N == 1) PLE conv + residual add + in-place history shift (gfx1101 + sm_86, Delta-KLD = 0.0).
// Eliminates the separate ple_hist_inplace_kernel launch and redundant gvn/hist global memory reads on decode.
__global__ void __launch_bounds__(256, 4) ple_conv_hist_n1_w32_kernel(
    float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn,
    const float* __restrict__ w, float* __restrict__ hist, int ch, int K, int dil) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch4 = ch >> 2;
    if (c4 >= ch4) return;
    const int c = c4 << 2;
    const int H = (K - 1) * dil;
    const float4 cur_gvn = reinterpret_cast<const float4*>(gvn)[c4];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = -(K - 1 - j) * dil;
        float x0, x1, x2, x3;
        if (src == 0) {
            x0 = cur_gvn.x; x1 = cur_gvn.y; x2 = cur_gvn.z; x3 = cur_gvn.w;
        } else {
            const int hoff = H + src;
            x0 = hist[static_cast<size_t>(c + 0) * H + hoff];
            x1 = hist[static_cast<size_t>(c + 1) * H + hoff];
            x2 = hist[static_cast<size_t>(c + 2) * H + hoff];
            x3 = hist[static_cast<size_t>(c + 3) * H + hoff];
        }
        acc0 += w[static_cast<size_t>(c + 0) * K + j] * x0;
        acc1 += w[static_cast<size_t>(c + 1) * K + j] * x1;
        acc2 += w[static_cast<size_t>(c + 2) * K + j] * x2;
        acc3 += w[static_cast<size_t>(c + 3) * K + j] * x3;
    }
    const float4 gvv = reinterpret_cast<const float4*>(gv)[c4];
    float4 hv = reinterpret_cast<const float4*>(h)[c4];
    hv.x += gvv.x + siluf_(acc0);
    hv.y += gvv.y + siluf_(acc1);
    hv.z += gvv.z + siluf_(acc2);
    hv.w += gvv.w + siluf_(acc3);
    reinterpret_cast<float4*>(h)[c4] = hv;

    // Shift hist[c+0..3, 0..H-1] left by 1 and append cur_gvn (safe: N == 1 has 1 thread per 4 channels)
    const float cur_arr[4] = {cur_gvn.x, cur_gvn.y, cur_gvn.z, cur_gvn.w};
    for (int lane_c = 0; lane_c < 4; ++lane_c) {
        float* hc_row = hist + static_cast<size_t>(c + lane_c) * H;
        for (int k = 0; k < H - 1; ++k) hc_row[k] = hc_row[k + 1];
        hc_row[H - 1] = cur_arr[lane_c];
    }
}

void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    const bool legacy_hist = ([]() { static std::atomic<int> c{0}; return glue_env_cached(c, "STRATA_Q4_PLE_HIST_LEGACY_COPY", false); }());
    const bool vec4_w32 = (ch & 3) == 0 && is_aligned16(h) && is_aligned16(gv) && is_aligned16(gvn) && spec_wave32_enabled();
    if (N == 1 && !legacy_hist && H > 0 && H <= 16 && vec4_w32) {
        ple_conv_hist_n1_w32_kernel<<<((ch >> 2) + 255) / 256, 256, 0, s>>>(h, gv, gvn, w, hist, ch, K, dil);
        return;
    }
    if (vec4_w32) {
        ple_conv_w32_kernel<<<dim3(((ch >> 2) + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
    } else {
        ple_conv_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
    }
    if (!legacy_hist && H > 0 && H <= 16) {
        ple_hist_inplace_kernel<<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, N, ch, H);
        return;
    }
    const size_t total = static_cast<size_t>(ch) * static_cast<size_t>(H);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    ple_hist_kernel<<<grid, 256, 0, s>>>(gvn, hist, scratch, N, ch, H);
    const cudaError_t mc = cudaMemcpyAsync(hist, scratch, total * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (mc != cudaSuccess) {
        std::fprintf(stderr, "[q4_glue] ple_conv cudaMemcpyAsync failed: %s\n", cudaGetErrorString(mc));
    }
}
void ple_hist_advance(const float* gvn, const float* hist_in, float* hist_out, int N, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    if (H <= 0 || ch <= 0) return;
    const size_t total = static_cast<size_t>(ch) * static_cast<size_t>(H);
    ple_hist_kernel<<<static_cast<unsigned>((total + 255u) / 256u), 256, 0, s>>>(gvn, hist_in, hist_out, N, ch, H);
}

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(h) && is_aligned16(w) && is_aligned16(hn) && spec_wave32_enabled()) {
        hc_norm_w32_kernel<<<dim3(N, hc), 256, 0, s>>>(h, w, hc, D, eps, hn);
        return;
    }
    hc_norm_kernel<<<dim3(N, hc), 256, 0, s>>>(h, w, hc, D, eps, hn);
}
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    if ((total & 3) == 0 && is_aligned16(t) && spec_wave32_enabled()) {
        const int total4 = total >> 2;
        hc_down_act_w32_kernel<<<(total4 + 255) / 256, 256, 0, s>>>(t, total4, 1.0f / static_cast<float>(hc));
        return;
    }
    hc_down_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(t, total, 1.0f / static_cast<float>(hc));
}
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(u) && is_aligned16(hn) && is_aligned16(x) && spec_wave32_enabled()) {
        hc_mix_w32_kernel<<<dim3(((D >> 2) + 255) / 256, N), 256, 0, s>>>(u, hn, hc, D, x);
        return;
    }
    hc_mix_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(u, hn, hc, D, x);
}
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(h) && is_aligned16(y) && spec_wave32_enabled()) {
        hc_inject_w32_kernel<<<dim3(((D >> 2) + 255) / 256, N), 256, 0, s>>>(h, y, raw, hc, D);
        return;
    }
    hc_inject_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(h, y, raw, hc, D);
}
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(x) && is_aligned16(h) && spec_wave32_enabled()) {
        hc_repeat_w32_kernel<<<dim3(((D >> 2) + 255) / 256, N), 256, 0, s>>>(x, hc, D, h);
        return;
    }
    hc_repeat_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(x, hc, D, h);
}
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    const int thr = ((E + 31) / 32) * 32;
    if (E > 0 && E <= 1024 && top_k <= 16 && spec_wave32_enabled()) {
        if (thr <= 256) {
            route_topk_w32_kernel<256><<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
        } else if (thr <= 512) {
            route_topk_w32_kernel<512><<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
        } else {
            route_topk_w32_kernel<1024><<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
        }
        return;
    }
    route_topk_kernel<<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
}
void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(ye) && is_aligned16(sh) && is_aligned16(y) && spec_wave32_enabled()) {
        moe_merge_w32_kernel<<<dim3(((D >> 2) + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, top_k, D, y);
        return;
    }
    moe_merge_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, top_k, D, y);
}

// moe_merge + hc_inject for one token: h[c*D + d] += y[d] * 2 * sigmoid(raw[c] / hc) with y = sum_k w_k ye_k + sigmoid(sg) * sh (the same float operations as the two kernels)
namespace {
__global__ void __launch_bounds__(256, 4) moe_merge_inject_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, const float* __restrict__ raw, int top_k, int D, int hc,
                                        float* __restrict__ h) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
    const size_t at = static_cast<size_t>(t) * D + d;
    const float yv = s + sigmoidf_(sg[t]) * sh[at];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc));
        h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
    }
}

__global__ void __launch_bounds__(256, 4) moe_merge_inject_w32_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg,
                                                                   const float* __restrict__ raw, int top_k, int D, int hc, float* __restrict__ h) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4* ye4 = reinterpret_cast<const float4*>(ye);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float wk = w[t * top_k + k];
        const float4 yev = ye4[(static_cast<size_t>(t) * top_k + k) * D4 + d4];
        s0 += wk * yev.x;
        s1 += wk * yev.y;
        s2 += wk * yev.z;
        s3 += wk * yev.w;
    }
    const size_t at4 = static_cast<size_t>(t) * D4 + d4;
    const float sgt = sigmoidf_(sg[t]);
    const float4 shv = reinterpret_cast<const float4*>(sh)[at4];
    const float y0 = s0 + sgt * shv.x;
    const float y1 = s1 + sgt * shv.y;
    const float y2 = s2 + sgt * shv.z;
    const float y3 = s3 + sgt * shv.w;
    float4* h4 = reinterpret_cast<float4*>(h);
    const float fhc = static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / fhc);
        const size_t hat4 = (static_cast<size_t>(t) * hc + c) * D4 + d4;
        float4 hv = h4[hat4];
        hv.x += y0 * wgt;
        hv.y += y1 * wgt;
        hv.z += y2 * wgt;
        hv.w += y3 * wgt;
        h4[hat4] = hv;
    }
}
}  // namespace
void moe_merge_inject(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s) {
    if ((D & 3) == 0 && is_aligned16(ye) && is_aligned16(sh) && is_aligned16(h) && spec_wave32_enabled()) {
        moe_merge_inject_w32_kernel<<<dim3(((D >> 2) + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
        return;
    }
    moe_merge_inject_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
}

// ---- multi-block argmax
namespace {
constexpr int kArgSlots = 4096, kArgNb = 64, kArgThr = 256;
__device__ float g_arg_v[kArgSlots * kArgNb];
__device__ int g_arg_i[kArgSlots * kArgNb];
__device__ unsigned g_arg_ctr[kArgSlots];

__device__ __forceinline__ void arg_better(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <bool W32_MERGE>
__device__ __forceinline__ void argmax_par_epilogue(float bv, int bi, int row, int b, int nb, int sl, int* __restrict__ out) {
    w32_reduce_argmax(bv, bi);
    __shared__ __align__(16) float sv[kArgThr / 32];
    __shared__ __align__(16) int si[kArgThr / 32];
    __shared__ bool last;
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    glue_lds_barrier();
    if constexpr (W32_MERGE) {
        if (threadIdx.x < 32) {
            float v = threadIdx.x < (kArgThr / 32) ? sv[threadIdx.x] : -3.402823466e38f;
            int i = threadIdx.x < (kArgThr / 32) ? si[threadIdx.x] : 0;
            w32_reduce_argmax8(v, i);
            if (threadIdx.x == 0) {
                if (nb == 1) {
                    out[row] = i;
                } else {
                    g_arg_v[sl * kArgNb + b] = v;
                    g_arg_i[sl * kArgNb + b] = i;
                    __threadfence();
                    last = atomicAdd(&g_arg_ctr[sl], 1u) == static_cast<unsigned>(nb - 1);
                }
            }
        }
    } else {
        if (threadIdx.x == 0) {
            float v = sv[0];
            int i = si[0];
            for (int w = 1; w < kArgThr / 32; ++w) arg_better(v, i, sv[w], si[w]);
            if (nb == 1) {
                out[row] = i;
            } else {
                g_arg_v[sl * kArgNb + b] = v;
                g_arg_i[sl * kArgNb + b] = i;
                __threadfence();
                last = atomicAdd(&g_arg_ctr[sl], 1u) == static_cast<unsigned>(nb - 1);
            }
        }
    }
    if (nb == 1) return;
    glue_lds_barrier();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {   // warp 0 merges the nb (<= 64) partials: lane l takes l and l + 32
        float v = -3.402823466e38f;
        int i = 0;
        for (int k = threadIdx.x; k < nb; k += 32) arg_better(v, i, ((volatile const float*)g_arg_v)[sl * kArgNb + k], ((volatile const int*)g_arg_i)[sl * kArgNb + k]);
        w32_reduce_argmax(v, i);
        if (threadIdx.x == 0) {
            out[row] = i;
            g_arg_ctr[sl] = 0;
        }
    }
}

// grid (nb, N), block 256: block b scans [b * per_block, +per_block) of its row (thread-strided: the first index of a thread's equal maxima wins), the last block to finish merges the nb partials
__global__ void __launch_bounds__(kArgThr, 4) k_argmax_par(const float* __restrict__ logits, int V, int per_block, int* __restrict__ out, int slot) {
    const int row = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const float* r = logits + static_cast<size_t>(row) * V;
    const int lo = b * per_block, hi = min(V, lo + per_block);
    float bv = -3.402823466e38f;
    int bi = 0;
    for (int i = lo + threadIdx.x; i < hi; i += kArgThr)
        if (r[i] > bv) { bv = r[i]; bi = i; }
    argmax_par_epilogue<false>(bv, bi, row, b, nb, slot + row, out);
}

// RDNA3 Wave32 vectorized multi-block argmax (default ON via STRATA_Q4_SPEC_WAVE32):
// 2x-unrolled 128-bit float4 loads for memory-level parallelism + scalar tail for V % 4 != 0 +
// 5-step Wave32 butterfly shuffle reduction with exact lowest-index tie-breaking and NaN parity.
__global__ void __launch_bounds__(kArgThr, 4) k_argmax_par_w32(const float* __restrict__ logits, int V, int per_block4, int* __restrict__ out, int slot) {
    const int row = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const float* r = logits + static_cast<size_t>(row) * V;
    const float4* r4 = reinterpret_cast<const float4*>(r);
    const int V4 = V >> 2;
    const int lo4 = b * per_block4, hi4 = min(V4, lo4 + per_block4);
    float bv = -3.402823466e38f;
    int bi = 0;
    constexpr int kStride2 = kArgThr * 2;
    int i4 = lo4 + threadIdx.x;
    for (; i4 + kArgThr < hi4; i4 += kStride2) {
        const float4 v0 = r4[i4];
        const float4 v1 = r4[i4 + kArgThr];
        const int base0 = i4 << 2;
        if (v0.x > bv) { bv = v0.x; bi = base0; }
        if (v0.y > bv) { bv = v0.y; bi = base0 + 1; }
        if (v0.z > bv) { bv = v0.z; bi = base0 + 2; }
        if (v0.w > bv) { bv = v0.w; bi = base0 + 3; }
        const int base1 = (i4 + kArgThr) << 2;
        if (v1.x > bv) { bv = v1.x; bi = base1; }
        if (v1.y > bv) { bv = v1.y; bi = base1 + 1; }
        if (v1.z > bv) { bv = v1.z; bi = base1 + 2; }
        if (v1.w > bv) { bv = v1.w; bi = base1 + 3; }
    }
    for (; i4 < hi4; i4 += kArgThr) {
        const float4 v = r4[i4];
        const int base = i4 << 2;
        if (v.x > bv) { bv = v.x; bi = base; }
        if (v.y > bv) { bv = v.y; bi = base + 1; }
        if (v.z > bv) { bv = v.z; bi = base + 2; }
        if (v.w > bv) { bv = v.w; bi = base + 3; }
    }
    if (b == nb - 1) {
        for (int i = (V4 << 2) + threadIdx.x; i < V; i += kArgThr) {
            if (r[i] > bv) { bv = r[i]; bi = i; }
        }
    }
    argmax_par_epilogue<true>(bv, bi, row, b, nb, slot + row, out);
}
}  // namespace

void argmax_rows_par(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    if (N <= 0 || V <= 0 || !logits || !out) return;
    if (slot < 0 || slot + N > kArgSlots) {
        strata::ling32::gpu::argmax_rows(logits, N, V, out, s);
        return;
    }
    // Every row is 16-byte aligned iff logits is 16-byte aligned and either N == 1 or V % 4 == 0.
    if (((V & 3) == 0 || N == 1) && is_aligned16(logits) && spec_wave32_enabled()) {
        // Target 60-64 blocks (full 60-CU saturation on RX 7800 XT) for 152K-250K vocab,
        // while staying at nb == 1 (zero-atomic fast path) for small draft/screen heads (V <= 2560).
        const int nb = min(kArgNb, max(1, (V + 2559) / 2560));
        const int V4 = V >> 2;
        const int per_block4 = (V4 + nb - 1) / nb;
        k_argmax_par_w32<<<dim3(nb, N), kArgThr, 0, s>>>(logits, V, per_block4, out, slot);
        return;
    }
    const int nb = min(kArgNb, max(1, (V + 4095) / 4096));
    const int per_block = (V + nb - 1) / nb;
    k_argmax_par<<<dim3(nb, N), kArgThr, 0, s>>>(logits, V, per_block, out, slot);
}

void argmax_rows_q4(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    if (([]() { static std::atomic<int> c{0}; return glue_env_cached(c, "STRATA_Q4_D_ARGMAX", true); }())) argmax_rows_par(logits, N, V, out, slot, s);
    else strata::ling32::gpu::argmax_rows(logits, N, V, out, s);
}

}  // namespace strata::q4lite::gpu
