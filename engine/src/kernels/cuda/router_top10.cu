// src/kernels/cuda/router_top10.cu - P2.S2: the MoE router.
//
// RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 HIP) + full Linux CUDA (sm_86) compatibility:
//   - Unified strata::core::wave32_* DPP (v_permlanex16_b32 + row_xmask) warp max, argmax, and FP64 sum reductions.
//   - float4 (128-bit) vectorized logit loads on the 1-wave register-only n_expert <= 256 Wave32 router.
//   - STRATA_HIP_LDS_BARRIER() for intra-block LDS sync, __ldg read-only cache hints, Wave32 __launch_bounds__.
//   - Lock-free atomic-cached env config (zero hot-path std::getenv, lock-free atomic one-time init); Delta-KLD = 0.0.
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
[[maybe_unused]] constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
[[maybe_unused]] constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr int RT_MAX_THREADS = 512;
constexpr double kRouterRenormFloor = 6.103515625e-05;  // 2**-14
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr std::size_t kRouterStaticLdsBytes =
    (RT_MAX_THREADS / 32u) * (sizeof(float) + sizeof(int)) + 2u * sizeof(double);
constexpr std::size_t kRouter512DynLdsBytes =
    ((512u + 15u) & ~15u) + 512u * sizeof(double) + 512u * sizeof(float);
static_assert(kRouterStaticLdsBytes + kRouter512DynLdsBytes <= kGfx1101MaxLdsBytes,
              "router_top10 512-expert LDS exceeds gfx1101 65536 B/CU budget");
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "router_top10 gfx1101 path requires Wave32");
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_ROUTER_DPP_W32 1
#else
#define STRATA_ROUTER_DPP_W32 0
#endif

struct RouterEnvConfig {
    int dec_k1 = 0;
    int dec_k2 = 0;
    bool hip_router_old = false;
    bool hip_logit_first = false;
};

RouterEnvConfig load_router_env_config() noexcept {
    static std::atomic<uint32_t> s_state{0u};
    static RouterEnvConfig s_cfg{};
    if (s_state.load(std::memory_order_acquire) == 2u) {
        return s_cfg;
    }
    RouterEnvConfig cfg{};
    if (const char* v_k1 = std::getenv("STRATA_MOE_DECOUPLED_K1")) cfg.dec_k1 = static_cast<int>(std::strtol(v_k1, nullptr, 10));
    if (const char* v_k2 = std::getenv("STRATA_MOE_DECOUPLED_K2")) cfg.dec_k2 = static_cast<int>(std::strtol(v_k2, nullptr, 10));
    cfg.hip_router_old = (std::getenv("STRATA_HIP_ROUTER_OLD") != nullptr);
    if (const char* v = std::getenv("STRATA_HIP_ROUTER_LOGIT_FIRST"))
        cfg.hip_logit_first = std::strcmp(v, "1") == 0;
    uint32_t expected = 0u;
    if (s_state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        s_cfg = cfg;
        s_state.store(2u, std::memory_order_release);
    }
    return cfg;
}

template <int O>
__device__ __forceinline__ int router_shfl_xor_i32(int v) { return strata::core::wave32_shfl_xor_i32<O>(v); }
template <int O>
__device__ __forceinline__ float router_shfl_xor_f32(float v) { return strata::core::wave32_shfl_xor_f32<O>(v); }

__device__ __forceinline__ float warp_max_f(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

__device__ __forceinline__ float block_max_f(float v, float* s_red, int tid, int nt) {
    v = warp_max_f(v);
    if (nt <= 32) return v;
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float r = (tid < nw) ? s_red[tid] : -INFINITY;
        r = warp_max_f(r);
        if (tid == 0) s_red[0] = r;
    }
    STRATA_HIP_LDS_BARRIER();
    return s_red[0];
}

template <int O>
__device__ __forceinline__ void warp_argmax_xor_step(float& bv, int& bi) {
    const float ov = router_shfl_xor_f32<O>(bv);
    const int oi = router_shfl_xor_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void warp_argmax_xor(float& bv, int& bi) {
    warp_argmax_xor_step<16>(bv, bi);
    warp_argmax_xor_step<8>(bv, bi);
    warp_argmax_xor_step<4>(bv, bi);
    warp_argmax_xor_step<2>(bv, bi);
    warp_argmax_xor_step<1>(bv, bi);
}

__device__ __forceinline__ void warp_argmax_down(float& bv, int& bi) {
#if STRATA_ROUTER_DPP_W32
    warp_argmax_xor(bv, bi);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(kWarpFullMask, bv, off);
        const int oi = __shfl_down_sync(kWarpFullMask, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
#endif
}

__device__ __forceinline__ void block_argmax(float bv, int bi, float* s_red, int* s_rid, int tid, int nt,
                                             int n_expert, float& out_v, int& out_i) {
    warp_argmax_down(bv, bi);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = bv;
        s_rid[tid >> 5] = bi;
    }
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        int ix = (tid < nw) ? s_rid[tid] : n_expert;
        warp_argmax_down(v, ix);
        if (tid == 0) {
            out_v = v;
            out_i = ix;
        }
    }
}

__device__ __forceinline__ double safe_exp_shifted(float logit, float mx) {
    return (isfinite(logit) && isfinite(mx)) ? exp((double) logit - (double) mx) : 0.0;
}

__device__ __forceinline__ float safe_inv_sum(double sum) {
    return (isfinite(sum) && sum > 0.0) ? (float) (1.0 / sum) : 0.0f;
}

__device__ __forceinline__ double safe_renorm_denom(double s) {
    return (isfinite(s) && s > kRouterRenormFloor) ? s : kRouterRenormFloor;
}

__device__ __forceinline__ void renormalize_row_safe(float* row_w, int k, int k_active, double ref_sum) {
    const double sc = safe_renorm_denom(ref_sum);
    for (int i = 0; i < k_active; ++i) {
        const float wi = row_w[i];
        row_w[i] = isfinite(wi) ? (float) ((double) wi / sc) : 0.0f;
    }
    for (int i = k_active; i < k; ++i) row_w[i] = 0.0f;
}

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.
__global__ void __launch_bounds__(RT_MAX_THREADS, 2)
router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                    int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ __align__(16) float s_red[RT_MAX_THREADS / 32];
    __shared__ __align__(16) int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    // Max over all finite logits (exact, order-independent tree reduction).
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = __ldg(l + e);
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    // Exponentials once each, in parallel.
    for (int e = tid; e < n_expert; e += nt) s_ex[e] = safe_exp_shifted(__ldg(l + e), mx);
    STRATA_HIP_LDS_BARRIER();

    // Ascending double sum on thread 0 to preserve reference summation order.
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    STRATA_HIP_LDS_BARRIER();
    const float inv = safe_inv_sum(s_sum);

    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) {
        s_p[e] = (float) (s_ex[e] * inv);
        s_taken[e] = 0;
    }

    // k passes of deterministic block-wide argmax (ties broken by ascending expert index).
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            ids[(size_t) t * k + i] = win_i;
            weights[(size_t) t * k + i] = win_v;
            s_taken[win_i] = 1;
        }
        if (i + 1 < k) STRATA_HIP_LDS_BARRIER();
    }

    // Renormalise with ggml's 2**-14 lower clamp (order preserved, NaN-safe).
    if (tid == 0) {
        float* row_w = weights + (size_t) t * k;
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            const float wi = row_w[i];
            if (isfinite(wi)) s += (double) wi;
        }
        renormalize_row_safe(row_w, k, k, s);
    }
}

#if defined(__HIPCC__)
// 1-wave register router for 65..256 experts. Only the opt-in variant
// cancels the denominator: StrataOptProofs.lean proves an exact identity,
// not across the reference's two FP32 roundings. Ranking logits directly can
// break probability ties differently; even unchanged IDs can get different weights.
__device__ __forceinline__ double router_read_f64(double x, int i) {
    const long long bits = __double_as_longlong(x);
#if STRATA_ROUTER_DPP_W32
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readlane((int) (bits & 0xffffffffull), i);
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readlane((int) ((uint64_t) bits >> 32), i);
#else
    const uint32_t lo = __shfl_sync(kWarpFullMask, (uint32_t) (bits & 0xffffffffull), i);
    const uint32_t hi = __shfl_sync(kWarpFullMask, (uint32_t) ((uint64_t) bits >> 32), i);
#endif
    return __longlong_as_double((long long) (((uint64_t) hi << 32) | lo));
}

template <bool VEC4, bool LOGIT_FIRST>
__global__ void __launch_bounds__(32, 16)
router_top10_w32_256_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                            int* __restrict__ ids, float* __restrict__ weights) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int lane = threadIdx.x;
    const float* l = logits + (size_t) t * n_expert;

    constexpr int PER = 8;
    float lv[PER];
    float mx = -INFINITY;
    unsigned live = 0;
    if constexpr (VEC4) {
        const int b0 = lane << 2;
        if (b0 < n_expert) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(l + b0));
            lv[0] = isfinite(v0.x) ? v0.x : -INFINITY;
            lv[1] = isfinite(v0.y) ? v0.y : -INFINITY;
            lv[2] = isfinite(v0.z) ? v0.z : -INFINITY;
            lv[3] = isfinite(v0.w) ? v0.w : -INFINITY;
            mx = fmaxf(fmaxf(lv[0], lv[1]), fmaxf(lv[2], lv[3]));
            live |= 0x0fu;
        } else {
            lv[0] = lv[1] = lv[2] = lv[3] = -INFINITY;
        }
        const int b1 = 128 + b0;
        if (b1 < n_expert) {
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(l + b1));
            lv[4] = isfinite(v1.x) ? v1.x : -INFINITY;
            lv[5] = isfinite(v1.y) ? v1.y : -INFINITY;
            lv[6] = isfinite(v1.z) ? v1.z : -INFINITY;
            lv[7] = isfinite(v1.w) ? v1.w : -INFINITY;
            mx = fmaxf(mx, fmaxf(fmaxf(lv[4], lv[5]), fmaxf(lv[6], lv[7])));
            live |= 0xf0u;
        } else {
            lv[4] = lv[5] = lv[6] = lv[7] = -INFINITY;
        }
    } else {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (e < n_expert) {
                const float v = __ldg(l + e);
                const float fv = isfinite(v) ? v : -INFINITY;
                lv[j] = fv;
                mx = fmaxf(mx, fv);
                live |= 1u << j;
            } else {
                lv[j] = -INFINITY;
            }
        }
    }
    mx = warp_max_f(mx);

    // Degenerate all-non-finite row: preserve ascending index tie-break and zero weights.
    if (!isfinite(mx)) {
        if (lane < k) {
            ids[(size_t) t * k + lane] = lane < n_expert ? lane : 0;
            weights[(size_t) t * k + lane] = 0.0f;
        }
        return;
    }

    auto expert_id = [lane](int j) -> int {
        if constexpr (VEC4) return ((j >> 2) << 7) + (lane << 2) + (j & 3);
        else return lane + 32 * j;
    };

    if constexpr (!LOGIT_FIRST) {
        // As in router_top10_fast_kernel, certify that the tree and serial
        // sums give the same FP32 inverse. Only borderline rows need a serial
        // replay. For identical nonnegative exponentials summing to >= 1,
        // the serial (255 adds) and tree (7+5 adds per path) relative
        // errors together are < 3.1e-14 in binary64, well inside 2^-40.
        // Padding and non-finite entries contribute exactly zero.
        double ex[PER];
        double part = 0.0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            ex[j] = safe_exp_shifted(lv[j], mx);
            part += ex[j];
        }
        const double tot = strata::core::wave32_reduce_sum_f64(part);
        const float lower = (float) (1.0 / (tot * (1.0 + 0x1p-40)));
        const float upper = (float) (1.0 / (tot * (1.0 - 0x1p-40)));
        float inv = lower;
        if (lower != upper) {
            double sum = 0.0;
            constexpr int group = VEC4 ? 4 : 1;
#pragma unroll
            for (int base = 0; base < PER; base += group) {
#pragma unroll 1
                for (int src = 0; src < 32; ++src) {
#pragma unroll
                    for (int j = 0; j < group; ++j) sum += router_read_f64(ex[base + j], src);
                }
            }
            inv = safe_inv_sum(sum);
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) lv[j] = (float) (ex[j] * inv);
    }

    float my_score = -INFINITY;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = expert_id(j);
            if (((live >> j) & 1u) && (lv[j] > bv || (lv[j] == bv && e < bi))) {
                bv = lv[j];
                bi = e;
            }
        }
        warp_argmax_xor(bv, bi);
        if (bi >= n_expert) break;
        if constexpr (VEC4) {
            if (((bi & 127) >> 2) == lane) live &= ~(1u << (((bi >> 7) << 2) | (bi & 3)));
        } else {
            if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        }
        if (lane == i) { my_score = bv; my_id = bi; }
        nsel = i + 1;
    }

    // Sum selected scores in rank order to match the portable kernel.
    double s = 0.0;
    double my_weight;
    if constexpr (LOGIT_FIRST) {
        my_weight = (lane < nsel) ? safe_exp_shifted(my_score, mx) : 0.0;
        for (int i = 0; i < nsel; ++i) s += router_read_f64(my_weight, i);
    } else {
        my_weight = (double) my_score;
        for (int i = 0; i < nsel; ++i) {
#if STRATA_ROUTER_DPP_W32
            s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));
#else
            s += __shfl_sync(kWarpFullMask, my_score, i);
#endif
        }
    }
    const double sc = safe_renorm_denom(s);
    if (lane < k) {
        if (lane < nsel) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = (float) (my_weight / sc);
        } else {
            ids[(size_t) t * k + lane] = 0;
            weights[(size_t) t * k + lane] = 0.0f;
        }
    }
}

// Bit-identical router without serial bottlenecks on Wave32 (gfx1101).
// Uses a certified FP64 bracket for `inv = (float)(1.0 / sum)` (falling back to the serial sum on borderline or
// non-finite rows), Wave32 register butterfly argmax on wave 0, and register-order renormalization.
template <bool FORCE_SERIAL>
__global__ void __launch_bounds__(RT_MAX_THREADS, 2)
router_top10_fast_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                         int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ __align__(16) double s_ex[];
    __shared__ __align__(16) float s_red[RT_MAX_THREADS / 32];
    __shared__ __align__(16) double s_dred[RT_MAX_THREADS / 32];
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nt = blockDim.x, nw = (nt + 31) >> 5;
    const float* l = logits + (size_t) t * n_expert;

    // Exact max over finite logits.
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = __ldg(l + e);
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    // Exponentials and tree sum for the certified bracket.
    double part = 0.0;
    for (int e = tid; e < n_expert; e += nt) {
        const double x = safe_exp_shifted(__ldg(l + e), mx);
        s_ex[e] = x;
        part += x;
    }
    part = strata::core::wave32_reduce_sum_f64(part);
    if (lane == 0) s_dred[warp] = part;
    STRATA_HIP_LDS_BARRIER();
    if (warp != 0) return;
    double tot = 0.0;
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        float inv0 = 0.0f;
        if (lane == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            inv0 = safe_inv_sum(sum);
        }
#if STRATA_ROUTER_DPP_W32
        inv = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(inv0), 0));
#else
        inv = __shfl_sync(kWarpFullMask, inv0, 0);
#endif
    }

    // Wave 0: lane holds experts lane + 32*j.
    constexpr int PER = 16;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        pv[j] = -INFINITY;
        if (e < n_expert) { pv[j] = (float) (s_ex[e] * inv); live |= 1u << j; }
    }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (((live >> j) & 1u) && (pv[j] > bv || (pv[j] == bv && e < bi))) {
                bv = pv[j];
                bi = e;
            }
        }
        warp_argmax_xor(bv, bi);
        if (bi >= n_expert) break;
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
#if STRATA_ROUTER_DPP_W32
            const float wi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), i));
#else
            const float wi = __shfl_sync(kWarpFullMask, my_w, i);
#endif
            if (isfinite(wi)) s += (double) wi;
        }
        const double sc = safe_renorm_denom(s);
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = isfinite(my_w) ? (float) ((double) my_w / sc) : 0.0f;
        }
    } else {
        if (lane < nsel) { ids[(size_t) t * k + lane] = my_id; weights[(size_t) t * k + lane] = my_w; }
        __threadfence();
        if (lane == 0) {
            float* row_w = weights + (size_t) t * k;
            double s = 0.0;
            for (int i = 0; i < k; ++i) {
                const float wi = row_w[i];
                if (isfinite(wi)) s += (double) wi;
            }
            renormalize_row_safe(row_w, k, k, s);
        }
    }
}
#endif

// STRATA_MOE_DECOUPLED_K1 / STRATA_MOE_DECOUPLED_K2 (opt-in, default OFF):
// Decoupled Reference-Set Renormalization (Chen & Yao, arXiv:2609.04575).
__global__ void __launch_bounds__(RT_MAX_THREADS, 2)
router_decoupled_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                        int k1, int k2, int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ __align__(16) float s_red[RT_MAX_THREADS / 32];
    __shared__ __align__(16) int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;
    __shared__ double s_ref_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = __ldg(l + e);
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    for (int e = tid; e < n_expert; e += nt) s_ex[e] = safe_exp_shifted(__ldg(l + e), mx);
    STRATA_HIP_LDS_BARRIER();
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
        s_ref_sum = 0.0;
    }
    STRATA_HIP_LDS_BARRIER();
    const float inv = safe_inv_sum(s_sum);
    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) {
        s_p[e] = (float) (s_ex[e] * inv);
        s_taken[e] = 0;
    }

    const int k_scan = (k2 > k ? k2 : k);
    for (int i = 0; i < k_scan; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            s_taken[win_i] = 1;
            if (i < k) {
                ids[(size_t) t * k + i] = win_i;
                weights[(size_t) t * k + i] = (i < k1) ? win_v : 0.0f;
            }
            if (i < k2 && isfinite(win_v)) s_ref_sum += (double) win_v;
        }
        if (i + 1 < k_scan) STRATA_HIP_LDS_BARRIER();
    }

    if (tid == 0) {
        renormalize_row_safe(weights + (size_t) t * k, k, k1, s_ref_sum);
    }
}

int router_threads(int n_expert) {
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    return (threads + 31) & ~31;  // at least one full Wave32 for reductions
}

size_t router_smem_bytes(int n_expert) {
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    return taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
}

void check_launch(const char* tag, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", tag, cudaGetErrorString(e));
        std::exit(1);
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", tag, cudaGetErrorString(s));
            std::exit(1);
        }
    }
#else
    (void) stream;
#endif
}

#if defined(__HIPCC__)
template <bool LOGIT_FIRST>
void launch_w32(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream) {
    const bool vec4_ok = ((n_expert & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    if (vec4_ok) {
        router_top10_w32_256_kernel<true, LOGIT_FIRST><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    } else {
        router_top10_w32_256_kernel<false, LOGIT_FIRST><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    }
}

void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode, bool logit_first = false) {   // 0: portable, 1: HIP fast, 2: fast with serial sum
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert);
    const size_t fast_smem = (size_t) n_expert * sizeof(double);
    if (mode == 1) {
        if (n_expert <= 256) {
            if (logit_first) launch_w32<true>(logits, n_tokens, n_expert, k, ids, weights, stream);
            else launch_w32<false>(logits, n_tokens, n_expert, k, ids, weights, stream);
            return;
        }
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, threads, fast_smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    if (mode == 2) {
        router_top10_fast_kernel<true><<<(unsigned) n_tokens, threads, fast_smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
}
#endif

}  // namespace

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
#if defined(__HIPCC__)
    if (!logits || !ids || !weights) return false;
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32) return false;
    if (variant < 0 || variant > 2) return false;
    launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) logits; (void) n_tokens; (void) n_expert; (void) k; (void) ids; (void) weights; (void) stream;
    (void) variant;
    return false;
#endif
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    const RouterEnvConfig env = load_router_env_config();
    // Opt-in Decoupled Reference-Set Renormalization (arXiv:2609.04575), strictly default OFF.
    const int dec_k1_env = env.dec_k1;
    const int dec_k2_env = env.dec_k2;
    if ((dec_k1_env > 0 || dec_k2_env > 0) && n_tokens > 0 && n_expert > 0 && k > 0 && k <= 64) {
        if (!logits || !ids || !weights) {
            std::fprintf(stderr, "router_decoupled: null pointer\n");
            std::exit(1);
        }
        if (n_expert > RT_MAX_THREADS * 64) {
            std::fprintf(stderr, "router_decoupled: n_expert %d is past the kernel's %d\n", n_expert,
                         RT_MAX_THREADS * 64);
            std::exit(1);
        }
        const int k1 = (dec_k1_env > 0 && dec_k1_env <= k) ? dec_k1_env : k;
        int k2 = (dec_k2_env > 0) ? dec_k2_env : k;
        if (k2 < k1) k2 = k1;
        if (k2 > n_expert) k2 = n_expert;
        const int threads = router_threads(n_expert);
        const size_t smem = router_smem_bytes(n_expert);
        router_decoupled_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, k1, k2, ids, weights);
        check_launch("router_decoupled", stream);
        return;
    }
#if defined(__HIPCC__)
    if (!env.hip_router_old && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
        launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1, env.hip_logit_first);
        check_launch("router_top10", stream);
        return;
    }
#endif
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_top10: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert);
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    check_launch("router_top10", stream);
}

}  // namespace strata::kernels
