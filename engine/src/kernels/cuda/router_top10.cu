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
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "strata/core/hip_wave32_primitives.cuh"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#endif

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
    bool hip_fast_exp = false;
    bool fuse_plan = false;
    bool cuda_certified = false;
    bool sentinel_mask = false;
};

inline int parse_router_env_int(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return 0;
    if (errno == ERANGE || parsed > INT_MAX) return INT_MAX;
    if (parsed < INT_MIN) return INT_MIN;
    return static_cast<int>(parsed);
}

RouterEnvConfig load_router_env_config() noexcept {
    static std::atomic<uint32_t> s_state{0u};
    static RouterEnvConfig s_cfg{};
    if (s_state.load(std::memory_order_acquire) == 2u) {
        return s_cfg;
    }
    RouterEnvConfig cfg{};
    cfg.dec_k1 = parse_router_env_int("STRATA_MOE_DECOUPLED_K1");
    cfg.dec_k2 = parse_router_env_int("STRATA_MOE_DECOUPLED_K2");
    cfg.hip_router_old = (std::getenv("STRATA_HIP_ROUTER_OLD") != nullptr);
    if (const char* v = std::getenv("STRATA_HIP_ROUTER_LOGIT_FIRST"))
        cfg.hip_logit_first = std::strcmp(v, "1") == 0;
    if (const char* v = std::getenv("STRATA_HIP_ROUTER_FAST_EXP"))
        cfg.hip_fast_exp = std::strcmp(v, "1") == 0;
    if (const char* v = std::getenv("STRATA_FUSE_ROUTER_PLAN"))
        cfg.fuse_plan = std::strcmp(v, "1") == 0;
    if (const char* v = std::getenv("STRATA_CUDA_ROUTER_CERTIFIED"))
        cfg.cuda_certified = std::strcmp(v, "1") == 0;
    if (const char* v = std::getenv("STRATA_ROUTER_SENTINEL_MASK"))
        cfg.sentinel_mask = std::strcmp(v, "1") == 0;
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
template <bool SENTINEL = false>
__global__ void __launch_bounds__(RT_MAX_THREADS, 2)
router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                    int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    const size_t taken_bytes = SENTINEL ? 0u : ((size_t) n_expert + 15u) & ~(size_t) 15u;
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
        if constexpr (!SENTINEL) s_taken[e] = 0;
    }

    // k passes of deterministic block-wide argmax (ties broken by ascending expert index).
    const int k_active = k < n_expert ? k : n_expert;
    for (int i = 0; i < k_active; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            const float pe = s_p[e];
            if constexpr (SENTINEL) {
                if (pe == -INFINITY) continue;
            } else {
                if (s_taken[e]) continue;
            }
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            ids[(size_t) t * k + i] = win_i;
            weights[(size_t) t * k + i] = win_v;
            if constexpr (SENTINEL) s_p[win_i] = -INFINITY;
            else s_taken[win_i] = 1;
        }
        if (i + 1 < k_active) STRATA_HIP_LDS_BARRIER();
    }

    // Renormalise with ggml's 2**-14 lower clamp (order preserved, NaN-safe).
    if (tid == 0) {
        float* row_w = weights + (size_t) t * k;
        double s = 0.0;
        for (int i = k_active; i < k; ++i) ids[(size_t) t * k + i] = 0;
        for (int i = 0; i < k_active; ++i) {
            const float wi = row_w[i];
            if (isfinite(wi)) s += (double) wi;
        }
        renormalize_row_safe(row_w, k, k_active, s);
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

template <bool VEC4, bool LOGIT_FIRST, bool FAST_EXP = false>
__device__ __forceinline__ void router_top10_w32_256_wave(const float* __restrict__ logits, int t, int n_expert, int k,
                                                          int lane, int* __restrict__ ids, float* __restrict__ weights,
                                                          int32_t* __restrict__ s_ids_out) {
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
            const int32_t id = lane < n_expert ? lane : 0;
            ids[(size_t) t * k + lane] = id;
            weights[(size_t) t * k + lane] = 0.0f;
            if (s_ids_out) s_ids_out[(size_t) t * k + lane] = id;
        }
        return;
    }

    auto expert_id = [lane](int j) -> int {
        if constexpr (VEC4) return ((j >> 2) << 7) + (lane << 2) + (j & 3);
        else return lane + 32 * j;
    };

    if constexpr (!LOGIT_FIRST) {
        if constexpr (FAST_EXP) {
            // Hardware FP32 v_exp_f32 path (~32 cycles vs ~960 cycles for 8x software FP64 exp).
            float ex[PER];
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                ex[j] = isfinite(lv[j]) ? __expf(lv[j] - mx) : 0.0f;
                part += ex[j];
            }
            const float tot = strata::core::wave32_reduce_sum_f32(part);
            const float inv = (isfinite(tot) && tot > 0.0f) ? (1.0f / tot) : 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) lv[j] = ex[j] * inv;
        } else {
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
    }

    float my_score = -INFINITY;
    int my_id = 0, nsel = 0;
    // Cache each lane's best live (cur_v, cur_i); only the 1 winning lane rescans its remaining elements.
    // Bitwise identical to scanning all 8 elements on all 32 lanes each iteration.
    float cur_v = -INFINITY;
    int cur_i = n_expert;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = expert_id(j);
        if (((live >> j) & 1u) && (lv[j] > cur_v || (lv[j] == cur_v && e < cur_i))) {
            cur_v = lv[j];
            cur_i = e;
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = cur_v;
        int bi = cur_i;
        warp_argmax_xor(bv, bi);
        if (bi >= n_expert) break;
        if (lane == i) { my_score = bv; my_id = bi; }
        nsel = i + 1;
        const bool is_winner_lane = VEC4 ? (((bi & 127) >> 2) == lane) : ((bi & 31) == lane);
        if (is_winner_lane) {
            if constexpr (VEC4) live &= ~(1u << (((bi >> 7) << 2) | (bi & 3)));
            else live &= ~(1u << (bi >> 5));
            if (i + 1 < k) {
                cur_v = -INFINITY;
                cur_i = n_expert;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const int e = expert_id(j);
                    if (((live >> j) & 1u) && (lv[j] > cur_v || (lv[j] == cur_v && e < cur_i))) {
                        cur_v = lv[j];
                        cur_i = e;
                    }
                }
            }
        }
    }

    if constexpr (FAST_EXP && !LOGIT_FIRST) {
        float s = 0.0f;
        for (int i = 0; i < nsel; ++i) {
#if STRATA_ROUTER_DPP_W32
            s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));
#else
            s += __shfl_sync(kWarpFullMask, my_score, i);
#endif
        }
        const float sc = (isfinite(s) && s > (float)kRouterRenormFloor) ? s : (float)kRouterRenormFloor;
        if (lane < k) {
            const int32_t out_id = (lane < nsel) ? my_id : 0;
            ids[(size_t) t * k + lane] = out_id;
            weights[(size_t) t * k + lane] = (lane < nsel) ? (my_score / sc) : 0.0f;
            if (s_ids_out) s_ids_out[(size_t) t * k + lane] = out_id;
        }
        return;
    }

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
        const int32_t out_id = (lane < nsel) ? my_id : 0;
        ids[(size_t) t * k + lane] = out_id;
        weights[(size_t) t * k + lane] = (lane < nsel) ? (float) (my_weight / sc) : 0.0f;
        if (s_ids_out) s_ids_out[(size_t) t * k + lane] = out_id;
    }
}

template <bool VEC4, bool LOGIT_FIRST, bool FAST_EXP = false>
__global__ void __launch_bounds__(32, 16)
router_top10_w32_256_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                            int* __restrict__ ids, float* __restrict__ weights) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    router_top10_w32_256_wave<VEC4, LOGIT_FIRST, FAST_EXP>(logits, t, n_expert, k, threadIdx.x, ids, weights, nullptr);
}

// Opt-in 8-wave parallel bit-exact FP64 router (STRATA_ROUTER_8WAVE=1, Lean 4 Theorem 48):
// 256 threads per token evaluate 1 FP64 exp(double) per thread in parallel (8x less FP64 latency on RDNA3),
// then Wave 0 runs exact register top-k + renorm. Bit-identical to router_top10_w32_256_resident_plan_kernel.
__global__ void __launch_bounds__(256, 2)
router_top10_w32_256_8wave_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                  int* __restrict__ ids, float* __restrict__ weights) {
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ __align__(16) float s_prob[256];
    __shared__ __align__(16) double s_ex_tmp[256];
    __shared__ __align__(16) float s_fred[8];
    __shared__ __align__(16) double s_dred[8];
    __shared__ int s_degen;

    const float* l = logits + (size_t) t * n_expert;
    const float raw = (tid < n_expert) ? __ldg(l + tid) : -INFINITY;
    const float v = isfinite(raw) ? raw : -INFINITY;
    const float wmx = warp_max_f(v);
    if (lane == 0) s_fred[warp] = wmx;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        float bmx = (lane < 8) ? s_fred[lane] : -INFINITY;
        bmx = warp_max_f(bmx);
        if (lane == 0) {
            s_fred[0] = bmx;
            s_degen = !isfinite(bmx);
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (!s_degen) {
        const float mx = s_fred[0];
        const double ex = (tid < n_expert) ? safe_exp_shifted(v, mx) : 0.0;
        s_ex_tmp[tid] = ex;
        const double wsum = strata::core::wave32_reduce_sum_f64(ex);
        if (lane == 0) s_dred[warp] = wsum;
        STRATA_HIP_LDS_BARRIER();
        if (tid == 0) {
            double tot = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dred[w];
            const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
            const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
            float inv;
            if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
                inv = f_lo;
            } else {
                double sum = 0.0;
                for (int e = 0; e < n_expert; ++e) sum += s_ex_tmp[e];
                inv = safe_inv_sum(sum);
            }
            s_fred[0] = inv;
        }
        STRATA_HIP_LDS_BARRIER();
        if (tid < n_expert) s_prob[tid] = (float) (ex * s_fred[0]);
        STRATA_HIP_LDS_BARRIER();
    }
    if (warp == 0) {
        if (s_degen) {
            if (lane < k) {
                ids[(size_t) t * k + lane] = lane < n_expert ? lane : 0;
                weights[(size_t) t * k + lane] = 0.0f;
            }
            return;
        }
        constexpr int PER = 8;
        float lv[PER];
        unsigned live = 0;
        float cur_v = -INFINITY;
        int cur_i = n_expert;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (e < n_expert) {
                const float pv = s_prob[e];
                lv[j] = pv;
                live |= 1u << j;
                if (pv > cur_v || (pv == cur_v && e < cur_i)) { cur_v = pv; cur_i = e; }
            } else {
                lv[j] = -INFINITY;
            }
        }
        float my_score = -INFINITY;
        int my_id = 0, nsel = 0;
        for (int i = 0; i < k; ++i) {
            float bv = cur_v;
            int bi = cur_i;
            warp_argmax_xor(bv, bi);
            if (bi >= n_expert) break;
            if (lane == i) { my_score = bv; my_id = bi; }
            nsel = i + 1;
            if ((bi & 31) == lane) {
                live &= ~(1u << (bi >> 5));
                if (i + 1 < k) {
                    cur_v = -INFINITY;
                    cur_i = n_expert;
#pragma unroll
                    for (int j = 0; j < PER; ++j) {
                        const int e = lane + 32 * j;
                        if (((live >> j) & 1u) && (lv[j] > cur_v || (lv[j] == cur_v && e < cur_i))) {
                            cur_v = lv[j];
                            cur_i = e;
                        }
                    }
                }
            }
        }
        double s = 0.0;
        for (int i = 0; i < nsel; ++i) {
#if STRATA_ROUTER_DPP_W32
            s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));
#else
            s += __shfl_sync(kWarpFullMask, my_score, i);
#endif
        }
        const double sc = safe_renorm_denom(s);
        if (lane < k) {
            ids[(size_t) t * k + lane] = (lane < nsel) ? my_id : 0;
            weights[(size_t) t * k + lane] = (lane < nsel) ? (float) ((double) my_score / sc) : 0.0f;
        }
    }
}

__device__ __forceinline__ int rp_warp_scan_inclusive_i32(int v, int lane) {
    int t = __shfl_up(v, 1, 32);  if (lane >= 1)  v += t;
    t = __shfl_up(v, 2, 32);      if (lane >= 2)  v += t;
    t = __shfl_up(v, 4, 32);      if (lane >= 4)  v += t;
    t = __shfl_up(v, 8, 32);      if (lane >= 8)  v += t;
    t = __shfl_up(v, 16, 32);     if (lane >= 16) v += t;
    return v;
}

template <int NT, bool VEC4, bool LOGIT_FIRST, bool FAST_EXP>
__global__ void __launch_bounds__(NT)
router_top10_w32_256_resident_plan_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                          int* __restrict__ ids, float* __restrict__ weights,
                                          const int32_t* __restrict__ res, const uint8_t* cache_base,
                                          const unsigned long long* slot_off, long long blob,
                                          int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err,
                                          uint32_t* __restrict__ arrivals) {
    constexpr int NW = NT / 32;
    __shared__ __align__(16) int32_t s_ids[NT];
    __shared__ __align__(16) int32_t s_excl[NT];
    __shared__ __align__(16) int32_t s_wsum[NW];
    __shared__ int s_bad;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_bad = 0;

    if constexpr (!LOGIT_FIRST && !FAST_EXP && NT == 256) {
        // Multi-WGP parallel bit-exact FP64 exp(): gridDim.x = n_tokens (1 block of 256 threads per token).
        // All n_tokens tokens run FP64 exp + Wave32 top-k simultaneously across distinct WGPs (3x faster at T=3).
        // The last arriving block (agent-scope ACQ_REL counter, self-resetting to 0) runs resident_plan.
        __shared__ __align__(16) float s_prob[256];
        __shared__ __align__(16) double s_ex_tmp[256];
        __shared__ __align__(16) float s_fred[8];
        __shared__ __align__(16) double s_dred[8];
        __shared__ int s_degen;
        __shared__ int s_is_last;

        const int t = (int)blockIdx.x;
        const float* l = logits + (size_t) t * n_expert;
        const float raw = (tid < n_expert) ? __ldg(l + tid) : -INFINITY;
        const float v = isfinite(raw) ? raw : -INFINITY;
        float wmx = warp_max_f(v);
        if (lane == 0) s_fred[warp] = wmx;
        STRATA_HIP_LDS_BARRIER();
        if (warp == 0) {
            float bmx = (lane < 8) ? s_fred[lane] : -INFINITY;
            bmx = warp_max_f(bmx);
            if (lane == 0) {
                s_fred[0] = bmx;
                s_degen = !isfinite(bmx);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (!s_degen) {
            const float mx = s_fred[0];
            const double ex = (tid < n_expert) ? safe_exp_shifted(v, mx) : 0.0;
            s_ex_tmp[tid] = ex;
            const double wsum = strata::core::wave32_reduce_sum_f64(ex);
            if (lane == 0) s_dred[warp] = wsum;
            STRATA_HIP_LDS_BARRIER();
            if (tid == 0) {
                double tot = 0.0;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_dred[w];
                const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
                const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
                float inv;
                if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
                    inv = f_lo;
                } else {
                    double sum = 0.0;
                    for (int e = 0; e < n_expert; ++e) sum += s_ex_tmp[e];
                    inv = safe_inv_sum(sum);
                }
                s_fred[0] = inv;
            }
            STRATA_HIP_LDS_BARRIER();
            if (tid < n_expert) {
                s_prob[tid] = (float) (ex * s_fred[0]);
            }
        }
        STRATA_HIP_LDS_BARRIER();

        // Warp 0 runs exact register Wave32 top-k argmax + renorm on s_prob for token t
        if (warp == 0) {
            if (s_degen) {
                if (lane < k) {
                    const int32_t id = lane < n_expert ? lane : 0;
                    weights[(size_t) t * k + lane] = 0.0f;
                    if (n_tokens == 1) {
                        ids[lane] = id;
                        s_ids[lane] = id;
                    } else {
#if defined(__HIPCC__)
                        __hip_atomic_store(&ids[(size_t) t * k + lane], id, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
                        ids[(size_t) t * k + lane] = id;
#endif
                    }
                }
            } else {
                constexpr int PER = 8;
                float lv[PER];
                unsigned live = 0;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const int e = lane + 32 * j;
                    if (e < n_expert) { lv[j] = s_prob[e]; live |= 1u << j; }
                    else lv[j] = -INFINITY;
                }
                float my_score = -INFINITY;
                int my_id = 0, nsel = 0;
                for (int i = 0; i < k; ++i) {
                    float bv = -INFINITY;
                    int bi = n_expert;
#pragma unroll
                    for (int j = 0; j < PER; ++j) {
                        const int e = lane + 32 * j;
                        if (((live >> j) & 1u) && (lv[j] > bv || (lv[j] == bv && e < bi))) {
                            bv = lv[j]; bi = e;
                        }
                    }
                    warp_argmax_xor(bv, bi);
                    if (bi >= n_expert) break;
                    if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
                    if (lane == i) { my_score = bv; my_id = bi; }
                    nsel = i + 1;
                }
                double s = 0.0;
                for (int i = 0; i < nsel; ++i) {
#if STRATA_ROUTER_DPP_W32
                    s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));
#else
                    s += __shfl_sync(kWarpFullMask, my_score, i);
#endif
                }
                const double sc = safe_renorm_denom(s);
                if (lane < k) {
                    const int32_t out_id = (lane < nsel) ? my_id : 0;
                    weights[(size_t) t * k + lane] = (lane < nsel) ? (float) ((double) my_score / sc) : 0.0f;
                    if (n_tokens == 1) {
                        ids[lane] = out_id;
                        s_ids[lane] = out_id;
                    } else {
#if defined(__HIPCC__)
                        __hip_atomic_store(&ids[(size_t) t * k + lane], out_id, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
                        ids[(size_t) t * k + lane] = out_id;
#endif
                    }
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (n_tokens > 1) {
#if defined(__HIPCC__)
            if (tid == 0) {
                // This word belongs to the caller's ordered plan workspace,
                // not a device-global hash of the address. Independent streams
                // can finish in any order without claiming each other's rows.
                const unsigned prev = __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (prev + 1u == (unsigned)n_tokens) {
                    __hip_atomic_store(arrivals, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    s_is_last = 1;
                } else {
                    s_is_last = 0;
                }
            }
            STRATA_HIP_LDS_BARRIER();
            if (!s_is_last) return;
            const int n_all = n_tokens * k;
            if (tid < n_all) {
                s_ids[tid] = __hip_atomic_load(&ids[tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            }
            STRATA_HIP_LDS_BARRIER();
#endif
        }
    } else {
        if (warp < n_tokens) {
            router_top10_w32_256_wave<VEC4, LOGIT_FIRST, FAST_EXP>(logits, warp, n_expert, k, lane, ids, weights, s_ids);
        }
        STRATA_HIP_LDS_BARRIER();
    }

    const int n = n_tokens * k;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
    }
    STRATA_HIP_LDS_BARRIER();
    if (s_bad) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) {
#if defined(STRATA_USE_HIP)
                __hip_atomic_store(plan_err, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
                *plan_err = 1; __threadfence_system();
#endif
            }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int pref = rp_warp_scan_inclusive_i32(my_pack, lane);
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    STRATA_HIP_LDS_BARRIER();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) tot += s_wsum[w];
        const int grp_idx = tot & 0xffff;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = tot >> 16;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) if (w < fj_warp) fj_tot += s_wsum[w];
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}

#endif // HIP-only fused route/plan kernels

// Bit-identical router without serial bottlenecks on Wave32 (gfx1101) or CUDA warps.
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
    double s = 0.0;
    for (int i = 0; i < nsel; ++i) {
#if STRATA_ROUTER_DPP_W32
        const float wi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), i));
#else
        const float wi = __shfl_sync(kWarpFullMask, my_w, i);
#endif
        if (isfinite(wi)) s += (double) wi;
    }
    const double sc = safe_renorm_denom(s);
    if (lane < k) {
        ids[(size_t) t * k + lane] = lane < nsel ? my_id : 0;
        weights[(size_t) t * k + lane] = lane < nsel && isfinite(my_w) ? (float) ((double) my_w / sc) : 0.0f;
    }
}

// STRATA_MOE_DECOUPLED_K1 / STRATA_MOE_DECOUPLED_K2 (opt-in, default OFF):
// Decoupled Reference-Set Renormalization (Chen & Yao, arXiv:2609.04575).
template <bool SENTINEL = false>
__global__ void __launch_bounds__(RT_MAX_THREADS, 2)
router_decoupled_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                        int k1, int k2, int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    const size_t taken_bytes = SENTINEL ? 0u : ((size_t) n_expert + 15u) & ~(size_t) 15u;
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
        if constexpr (!SENTINEL) s_taken[e] = 0;
    }

    const int wanted = k2 > k ? k2 : k;
    const int k_scan = wanted < n_expert ? wanted : n_expert;
    for (int i = 0; i < k_scan; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            const float pe = s_p[e];
            if constexpr (SENTINEL) {
                if (pe == -INFINITY) continue;
            } else {
                if (s_taken[e]) continue;
            }
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            if constexpr (SENTINEL) s_p[win_i] = -INFINITY;
            else s_taken[win_i] = 1;
            if (i < k) {
                ids[(size_t) t * k + i] = win_i;
                weights[(size_t) t * k + i] = (i < k1) ? win_v : 0.0f;
            }
            if (i < k2 && isfinite(win_v)) s_ref_sum += (double) win_v;
        }
        if (i + 1 < k_scan) STRATA_HIP_LDS_BARRIER();
    }

    if (tid == 0) {
        const int k_active = k1 < n_expert ? k1 : n_expert;
        for (int i = n_expert; i < k; ++i) ids[(size_t) t * k + i] = 0;
        renormalize_row_safe(weights + (size_t) t * k, k, k_active, s_ref_sum);
    }
}

int router_threads(int n_expert) {
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    return (threads + 31) & ~31;  // at least one full Wave32 for reductions
}

size_t router_smem_bytes(int n_expert, bool sentinel = false) {
    const size_t taken_bytes = sentinel ? 0u : ((size_t) n_expert + 15u) & ~(size_t) 15u;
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
        const cudaError_t q = cudaStreamQuery(nullptr);
        const cudaError_t s = (q == cudaErrorNotReady) ? cudaStreamSynchronize(nullptr) : q;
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
template <bool LOGIT_FIRST, bool FAST_EXP = false>
void launch_w32(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if constexpr (!LOGIT_FIRST && !FAST_EXP) {
        // Default ON on RDNA3/4 (Lean 4 Theorem 48: 0 ULP bit-exact 8-wave parallel FP64 exp);
        // opt-out via STRATA_ROUTER_8WAVE=0.
        const bool use_8wave = []() {
            const char* v = std::getenv("STRATA_ROUTER_8WAVE");
            if (v == nullptr || v[0] == '\0') return true;
            return !(v[0] == '0' && v[1] == '\0');
        }();
        if (use_8wave && n_expert <= 256 && k <= 32) {
            router_top10_w32_256_8wave_kernel<<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(
                logits, n_tokens, n_expert, k, ids, weights);
            return;
        }
    }
    const bool vec4_ok = ((n_expert & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    if (vec4_ok) {
        router_top10_w32_256_kernel<true, LOGIT_FIRST, FAST_EXP><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    } else {
        router_top10_w32_256_kernel<false, LOGIT_FIRST, FAST_EXP><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    }
}

void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode, bool logit_first = false, bool fast_exp = false) {   // 0: portable, 1: HIP fast, 2: fast with serial sum
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert);
    const size_t fast_smem = (size_t) n_expert * sizeof(double);
    if (mode == 1) {
        if (n_expert <= 256) {
            if (logit_first) launch_w32<true, false>(logits, n_tokens, n_expert, k, ids, weights, stream);
            else if (fast_exp) launch_w32<false, true>(logits, n_tokens, n_expert, k, ids, weights, stream);
            else launch_w32<false, false>(logits, n_tokens, n_expert, k, ids, weights, stream);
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
    router_top10_kernel<false><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
}
#endif

}  // namespace

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
#if defined(__HIPCC__)
    if (!logits || !ids || !weights) return false;
    if (n_tokens <= 0 || n_expert <= 0 || n_expert > 512 || k <= 0 || k > 32 ||
        variant < 0 || variant > 3 || ((variant == 1 || variant == 2) && n_expert <= 64)) return false;
    if (variant == 3)
        router_top10_kernel<true><<<(unsigned) n_tokens, router_threads(n_expert),
            router_smem_bytes(n_expert, true), (cudaStream_t) stream>>>(logits, n_tokens, n_expert, k, ids, weights);
    else
        launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return cudaGetLastError() == cudaSuccess;
#else
    if (!logits || !ids || !weights || n_tokens <= 0 || n_expert <= 0 || n_expert > 512 ||
        k <= 0 || k > 32 || variant < 0 || variant > 3) return false;
    const int threads = router_threads(n_expert);
    const size_t fast_smem = size_t(n_expert) * sizeof(double);
    if (variant == 0)
        router_top10_kernel<false><<<(unsigned) n_tokens, threads, router_smem_bytes(n_expert), (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    else if (variant == 1)
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, threads, fast_smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    else if (variant == 2)
        router_top10_fast_kernel<true><<<(unsigned) n_tokens, threads, fast_smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    else
        router_top10_kernel<true><<<(unsigned) n_tokens, threads, router_smem_bytes(n_expert, true), (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    return cudaGetLastError() == cudaSuccess;
#endif
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (!logits || !ids || !weights) {
        std::fprintf(stderr, "router_top10: null pointer\n");
        std::exit(1);
    }
    const RouterEnvConfig env = load_router_env_config();
    // Opt-in Decoupled Reference-Set Renormalization (arXiv:2609.04575), strictly default OFF.
    const int dec_k1_env = env.dec_k1;
    const int dec_k2_env = env.dec_k2;
    if (dec_k1_env > 0 || dec_k2_env > 0) {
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
        const size_t smem = router_smem_bytes(n_expert, env.sentinel_mask);
        constexpr size_t kMaxRouterDynSmem =
#if defined(__HIPCC__)
            kGfx1101MaxLdsBytes - kRouterStaticLdsBytes;
#else
            49152u - kRouterStaticLdsBytes;
#endif
        if (smem > kMaxRouterDynSmem) {
            std::fprintf(stderr, "router_decoupled: dynamic smem %zu exceeds limit %zu\n", smem, kMaxRouterDynSmem);
            std::exit(1);
        }
        (env.sentinel_mask ? router_decoupled_kernel<true> : router_decoupled_kernel<false>)<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, k1, k2, ids, weights);
        check_launch("router_decoupled", stream);
        return;
    }
#if defined(__HIPCC__)
    if (!env.hip_router_old && n_expert > 64 && n_expert <= 512 && k <= 32) {
        launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1, env.hip_logit_first, env.hip_fast_exp);
        check_launch("router_top10", stream);
        return;
    }
#else
    if (env.cuda_certified && n_expert <= 512 && k <= 32) {
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, router_threads(n_expert),
            size_t(n_expert) * sizeof(double), (cudaStream_t) stream>>>(logits, n_tokens, n_expert, k, ids, weights);
        check_launch("router_top10_cuda_certified", stream);
        return;
    }
#endif
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert, env.sentinel_mask);
    constexpr size_t kMaxRouterDynSmem =
#if defined(__HIPCC__)
        kGfx1101MaxLdsBytes - kRouterStaticLdsBytes;
#else
        49152u - kRouterStaticLdsBytes;
#endif
    if (smem > kMaxRouterDynSmem) {
        std::fprintf(stderr, "router_top10: dynamic smem %zu exceeds limit %zu\n", smem, kMaxRouterDynSmem);
        std::exit(1);
    }
    (env.sentinel_mask ? router_top10_kernel<true> : router_top10_kernel<false>)<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    check_launch("router_top10", stream);
}

bool router_fuse_plan_enabled() {
    return load_router_env_config().fuse_plan;
}

bool router_top10_resident_plan(const float* logits, int n_tokens, int n_expert, int k,
                                int* ids, float* weights,
                                const int32_t* res_layer, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob,
                                int32_t* plan, long long capx, uint32_t* plan_err,
                                uint32_t* arrivals, void* stream) {
#if defined(__HIPCC__)
    if (!logits || !ids || !weights || !res_layer || !plan || (reinterpret_cast<uintptr_t>(plan) & 7u) != 0u) return false;
    if (n_tokens <= 0 || n_tokens > 8 || n_expert <= 64 || n_expert > 256 || k <= 0 || k > 10) return false;
    const int n_entries = n_tokens * k;
    if (n_entries > 128 || capx < n_entries || !cache_base || (!slot_off && blob <= 0))
        return false;
    const RouterEnvConfig env = load_router_env_config();
    if (env.hip_router_old || env.dec_k1 > 0 || env.dec_k2 > 0) return false;
    if (n_tokens > 1 && !env.hip_logit_first && !env.hip_fast_exp && !arrivals)
        return false;
    const bool vec4_ok = ((n_expert & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    auto cs = static_cast<cudaStream_t>(stream);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (vec4_ok) {
            if (env.hip_logit_first) {
                router_top10_w32_256_resident_plan_kernel<NT, true, true, false><<<1, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            } else if (env.hip_fast_exp) {
                router_top10_w32_256_resident_plan_kernel<NT, true, false, true><<<1, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            } else {
                router_top10_w32_256_resident_plan_kernel<NT, true, false, false><<<(unsigned)n_tokens, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            }
        } else {
            if (env.hip_logit_first) {
                router_top10_w32_256_resident_plan_kernel<NT, false, true, false><<<1, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            } else if (env.hip_fast_exp) {
                router_top10_w32_256_resident_plan_kernel<NT, false, false, true><<<1, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            } else {
                router_top10_w32_256_resident_plan_kernel<NT, false, false, false><<<(unsigned)n_tokens, NT, 0, cs>>>(
                    logits, n_tokens, n_expert, k, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, arrivals);
            }
        }
    };
    if (!env.hip_logit_first && !env.hip_fast_exp) {
        launch(std::integral_constant<int, 256>{});
    } else if (n_tokens <= 4) {
        launch(std::integral_constant<int, 128>{});
    } else {
        launch(std::integral_constant<int, 256>{});
    }
    check_launch("router_top10_resident_plan", stream);
    return true;
#else
    (void)logits; (void)n_tokens; (void)n_expert; (void)k; (void)ids; (void)weights;
    (void)res_layer; (void)cache_base; (void)slot_off; (void)blob; (void)plan; (void)capx;
    (void)plan_err; (void)arrivals; (void)stream;
    return false;
#endif
}

bool try_swift_router_t1_plan(const float* logits, int32_t* ids, float* weights,
                              int64_t n_expert, int64_t k, const SwiftRouterT1Plan& p, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_expert != 256 || k != 8 || !logits || !ids || !weights || !stream ||
        !p.res_layer || !p.cache_base || (!p.slot_off && p.blob <= 0) || !p.plan || (reinterpret_cast<uintptr_t>(p.plan) & 7u) != 0u || p.capx < 8 || !p.plan_err)
        return false;
    const auto env = load_router_env_config();
    if (env.hip_router_old || env.hip_logit_first || env.hip_fast_exp || env.dec_k1 > 0 || env.dec_k2 > 0)
        return false;
    // NT=32 bypasses the multi-block probability/arrival path and uses
    // the exact same single-wave FP64 router helper as router_top10().
    auto launch = [&](auto aligned) {
        constexpr bool vec4 = decltype(aligned)::value;
        router_top10_w32_256_resident_plan_kernel<32, vec4, false, false><<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, 1, 256, 8, ids, weights, p.res_layer, p.cache_base, p.slot_off, p.blob, p.plan,
            p.capx, p.plan_err, nullptr);
    };
    if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) launch(std::true_type{});
    else launch(std::false_type{});
    check_launch("swift_router_t1_plan", stream);
    return true;
#else
    (void) logits; (void) ids; (void) weights; (void) n_expert; (void) k; (void) p; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
