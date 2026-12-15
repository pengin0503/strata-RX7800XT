// src/kernels/cuda/sampler.cu - P2.S2 + PR #19 W2-04: Wave32-tuned sampler chain (llama.cpp order).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// Greedy argmax: `sampler_greedy_kernel` (vectorized float4 fast-path when no penalties/bias;
// sm_90+ cluster variant `sampler_greedy_cluster_kernel`, opt-in gfx1101 split for uncaptured streams).
// Sampled chain (bit-exact across all three):
//   - SPLIT top_k (default): `sampler_split_part_kernel` + `sampler_split_merge_kernel`;
//   - `sampler_one_block_kernel` (`STRATA_SAMPLER_ONE_BLOCK=1`, or split fallback);
//   - `sampler_kernel` (`STRATA_OLD_SAMPLER=1`, 0.1.20 reference).
// All Wave32 reductions use `kWarpFullMask`, gfx1101 `__launch_bounds__`, and NaN/Inf guards (dKLD=0).
#include "strata/kernels/sampler.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/kernels/greedy_split.hpp"
#include "strata/kernels/verify_kernels.hpp"
#endif
#include "strata/kernels/slot_sample_runs.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kWarpFullMask = 0xFFFFFFFFu;
constexpr int kSelMax = 64;
constexpr int kNegInfBits = (int) 0xff800000u;

#if defined(__gfx1101__) || (defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32)
#define STRATA_SAMPLER_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_SAMPLER_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Lock-free tri-state env parser using std::strtol (never static const getenv, never atoi(getenv)).
inline int sampler_parse_env_tristate(const char* name) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return -1;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        for (; *a && *b; ++a, ++b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            if (ca != *b) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(s, "true") || eq_ci(s, "yes") || eq_ci(s, "on")) return 1;
    if (eq_ci(s, "false") || eq_ci(s, "no") || eq_ci(s, "off")) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end != s && *end == '\0') return (v != 0) ? 1 : 0;
    return -1;
}

inline int sampler_cached_env_tristate(std::atomic<int>& slot, const char* name) noexcept {
    int v = slot.load(std::memory_order_relaxed);
    if (v == -2) {
        v = sampler_parse_env_tristate(name);
        slot.store(v, std::memory_order_relaxed);
    }
    return v;
}

// Default ON on gfx1101 / HIP; override with STRATA_GFX11_SAMPLER_PLE_ROOFLINE=0|1.
inline bool sampler_ple_roofline_enabled() noexcept {
    static std::atomic<int> cache{-2};
    const int st = sampler_cached_env_tristate(cache, "STRATA_GFX11_SAMPLER_PLE_ROOFLINE");
    if (st >= 0) return st == 1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_USE_HIP)
    return true;
#else
    return false;
#endif
}

template <bool NT>
__device__ __forceinline__ float4 sampler_ld_f4(const float4* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
        const uint64_t lo = __builtin_nontemporal_load(p64);
        const uint64_t hi = __builtin_nontemporal_load(p64 + 1);
        float4 out;
        uint64_t tmp[2] = {lo, hi};
        __builtin_memcpy(&out, tmp, sizeof(float4));
        return out;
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

__device__ __forceinline__ float neg_inf_f32() { return __int_as_float(kNegInfBits); }
__device__ __forceinline__ float pos_inf_f32() { return __int_as_float(0x7f800000); }

__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// Strict total selection order: larger logit first, ties broken by smaller token id.
__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

#if STRATA_HIP_DEVICE_WAVE32
#define STRATA_SAMPLER_DPP_WAVE32 1
#else
#define STRATA_SAMPLER_DPP_WAVE32 0
#endif

// Canonical Wave32 DPP / CUDA __shfl_xor_sync shuffles & reductions via hip_wave32_primitives.cuh.
template <int M>
__device__ __forceinline__ int shfl_xor_i32(int x) {
    return strata::core::wave32_shfl_xor_i32<M>(x);
}

template <int M>
__device__ __forceinline__ float shfl_xor_f32(float x) {
    return strata::core::wave32_shfl_xor_f32<M>(x);
}

__device__ __forceinline__ bool warp_any_nonzero(unsigned v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __ballot(v != 0u) != 0ull;
#else
    return __ballot_sync(__activemask(), v != 0u) != 0u;
#endif
}

__device__ __forceinline__ int shfl_bcast0_i32(int x) {
#if STRATA_SAMPLER_DPP_WAVE32
    return __builtin_amdgcn_readfirstlane(x);
#else
    return __shfl_sync(kWarpFullMask, x, 0);
#endif
}

__device__ __forceinline__ double shfl_bcast0_f64(double x) {
#if STRATA_SAMPLER_DPP_WAVE32
    int w[2];
    __builtin_memcpy(w, &x, sizeof(double));
    w[0] = __builtin_amdgcn_readfirstlane(w[0]);
    w[1] = __builtin_amdgcn_readfirstlane(w[1]);
    double out;
    __builtin_memcpy(&out, w, sizeof(double));
    return out;
#else
    return __shfl_sync(kWarpFullMask, x, 0);
#endif
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

__device__ __forceinline__ void warp_reduce_first_xor(float& bv, int& bi) {
    take_first(bv, bi, shfl_xor_f32<16>(bv), shfl_xor_i32<16>(bi));
    take_first(bv, bi, shfl_xor_f32<8>(bv), shfl_xor_i32<8>(bi));
    take_first(bv, bi, shfl_xor_f32<4>(bv), shfl_xor_i32<4>(bi));
    take_first(bv, bi, shfl_xor_f32<2>(bv), shfl_xor_i32<2>(bi));
    take_first(bv, bi, shfl_xor_f32<1>(bv), shfl_xor_i32<1>(bi));
}

__device__ __forceinline__ void warp_reduce_first_down(float& bv, int& bi) {
#if STRATA_SAMPLER_DPP_WAVE32
    warp_reduce_first_xor(bv, bi);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(kWarpFullMask, bv, off);
        const int oi = __shfl_down_sync(kWarpFullMask, bi, off);
        take_first(bv, bi, ov, oi);
    }
#endif
}

// Block-wide argmax reduction to warp 0 lane 0 (returns true on lane 0 of warp 0).
__device__ __forceinline__ bool block_reduce_first(float& bv, int& bi, int n_vocab, float* sv, int* si) {
    warp_reduce_first_down(bv, bi);
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + kWarpSize - 1) >> 5);
        bv = lane < nw ? sv[lane] : neg_inf_f32();
        bi = lane < nw ? si[lane] : n_vocab;
        warp_reduce_first_down(bv, bi);
        return lane == 0;
    }
    return false;
}

// Philox 4x32-10 counter-based RNG: reproducible function of (seed, position).
__device__ __forceinline__ void philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                 uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// Gumbel-max coupling (`STRATA_SPEC_GUMBEL=1`): support-invariant draw keyed by (seed, counter, token).
__device__ __forceinline__ double gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

// apply_penalties in sampler_penalty_count.inl guards p.penalty_repeat > 0.0f against zero-repeat division.
#include "sampler_penalty_count.inl"

__device__ __forceinline__ const int* penalty_window_row(const int* history, int history_len, int t, int plen,
                                                         int& hlen) {
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    hlen = 0;
    if (hrow) {
        hlen = plen < history_len ? plen : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    return hrow;
}

__device__ __forceinline__ bool init_vocab_penalty_bitmap(unsigned int* penal_bits, int n_vocab,
                                                          const int* hrow, int hlen) {
    const int bits_words = (n_vocab + 31) / 32;
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            if (hrow[i] >= 0 && hrow[i] < n_vocab) {
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }
    return use_bits;
}

// One block per token greedy argmax; uses vectorized float4 loads when no penalties or bias.
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(1024, 1)
sampler_greedy_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                      int history_len, const SamplerParams p, int plen, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    int hlen = 0;
    const int* hrow = penalty_window_row(history, history_len, t, plen, hlen);
    extern __shared__ __align__(16) unsigned int penal_bits[];
    const bool use_bits = init_vocab_penalty_bitmap(penal_bits, n_vocab, hrow, hlen);

    float bv = neg_inf_f32();
    int best = n_vocab;
    if (p.logit_bias == nullptr && ((uintptr_t) l & 15u) == 0u && n_vocab >= 4) {
        const float4* l4 = reinterpret_cast<const float4*>(l);
        const int n4 = n_vocab >> 2;
        if (!use_bits) {
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 q = __ldg(l4 + i);
                const int v = i << 2;
                if (q.x > bv) { bv = q.x; best = v; }
                if (q.y > bv) { bv = q.y; best = v + 1; }
                if (q.z > bv) { bv = q.z; best = v + 2; }
                if (q.w > bv) { bv = q.w; best = v + 3; }
            }
            for (int v = (n4 << 2) + threadIdx.x; v < n_vocab; v += blockDim.x) {
                const float s = l[v];
                if (s > bv) { bv = s; best = v; }
            }
        } else {
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 q = __ldg(l4 + i);
                const int v = i << 2;
                const unsigned nib = (penal_bits[v >> 5] >> (v & 31)) & 0xFu;
                if (warp_any_nonzero(nib)) {
                    const float s0 = (nib & 1u) ? apply_penalties(q.x, known_hit_count(hrow, hlen, v, p.penalty_freq), p) : q.x;
                    const float s1 = (nib & 2u) ? apply_penalties(q.y, known_hit_count(hrow, hlen, v + 1, p.penalty_freq), p) : q.y;
                    const float s2 = (nib & 4u) ? apply_penalties(q.z, known_hit_count(hrow, hlen, v + 2, p.penalty_freq), p) : q.z;
                    const float s3 = (nib & 8u) ? apply_penalties(q.w, known_hit_count(hrow, hlen, v + 3, p.penalty_freq), p) : q.w;
                    if (s0 > bv) { bv = s0; best = v; }
                    if (s1 > bv) { bv = s1; best = v + 1; }
                    if (s2 > bv) { bv = s2; best = v + 2; }
                    if (s3 > bv) { bv = s3; best = v + 3; }
                } else {
                    if (q.x > bv) { bv = q.x; best = v; }
                    if (q.y > bv) { bv = q.y; best = v + 1; }
                    if (q.z > bv) { bv = q.z; best = v + 2; }
                    if (q.w > bv) { bv = q.w; best = v + 3; }
                }
            }
            for (int v = (n4 << 2) + threadIdx.x; v < n_vocab; v += blockDim.x) {
                const float s = apply_penalties(l[v], bitmap_hit_count(true, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                if (s > bv) { bv = s; best = v; }
            }
        }
    } else {
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            const float raw = p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
            const float s = apply_penalties(raw, bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
            if (s > bv) { bv = s; best = v; }
        }
    }

    __shared__ __align__(16) float sv[32];
    __shared__ __align__(16) int si[32];
    if (block_reduce_first(bv, best, n_vocab, sv, si)) {
        out[t] = (best < n_vocab) ? best : 0;
    }
}


#if !defined(__HIPCC__)
// sm_90+ thread-block cluster greedy argmax (no penalties/bias).
constexpr int kAmCtas = 8;
constexpr int kAmThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_AM_CLUSTER 1
#else
#define STRATA_AM_CLUSTER 0
#endif

__global__ void __launch_bounds__(kAmThreads)
sampler_greedy_cluster_kernel(const float* __restrict__ logits, int n_vocab, int* __restrict__ out) {
#if STRATA_AM_CLUSTER
    __shared__ __align__(16) float sv[32];
    __shared__ __align__(16) int si[32];
    __shared__ __align__(16) float cv[kAmCtas];
    __shared__ __align__(16) int ci[kAmCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float* l = logits + (size_t) blockIdx.y * n_vocab;
    float bv = neg_inf_f32();
    int best = n_vocab;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int) rank * kAmThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        if (x0 > bv) { bv = x0; best = v; }
        if (x1 > bv) { bv = x1; best = v + S; }
        if (x2 > bv) { bv = x2; best = v + 2 * S; }
        if (x3 > bv) { bv = x3; best = v + 3 * S; }
    }
    for (; v < n_vocab; v += S) {
        const float x = l[v];
        if (x > bv) { bv = x; best = v; }
    }
    (void) block_reduce_first(bv, best, n_vocab, sv, si);
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & (kWarpSize - 1));
    if (warp == 0) {
        bv = lane < kAmCtas ? cv[lane] : neg_inf_f32();
        best = lane < kAmCtas ? ci[lane] : n_vocab;
        warp_reduce_first_down(bv, best);
        if (lane == 0) out[blockIdx.y] = (best < n_vocab) ? best : 0;
    }
#else
    (void) logits; (void) n_vocab; (void) out;
    __trap();
#endif
}
#endif  // !__HIPCC__

__device__ __forceinline__ void softmax_normalize_warp(double* ex, int n, int lane) {
    strata::core::hip_lds_wait();
    double sum = 0.0;
    if (lane == 0) for (int i = 0; i < n; ++i) sum += ex[i];
    sum = shfl_bcast0_f64(sum);
    if (sum > 0.0 && isfinite(sum)) {
        for (int i = lane; i < n; i += kWarpSize) ex[i] = ex[i] / sum;
    } else {
        for (int i = lane; i < n; i += kWarpSize) ex[i] = (i == 0) ? 1.0 : 0.0;
    }
    strata::core::hip_lds_wait();
}

// Shared Wave32 top_p -> min_p -> temperature -> softmax probability chain.
// Writes normalized probabilities into `ex[0..n_keep)` and returns `n_keep` in every lane.
// Guards against all-NaN / all--inf shortlists without altering any finite path (dKLD=0).
__device__ int sampled_probs_warp(const float* sel_logit, int k, const SamplerParams& p, double* ex) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = neg_inf_f32();
    for (int i = lane; i < k; i += kWarpSize) mx = fmaxf(mx, sel_logit[i]);
    mx = warp_reduce_max_f32(mx);
    if (!isfinite(mx)) {
        if (lane == 0) ex[0] = 1.0;
        strata::core::hip_lds_wait();
        return 1;
    }
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += kWarpSize) ex[i] = exp((double) sel_logit[i] - (double) mx);
        softmax_normalize_warp(ex, k, lane);
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = shfl_bcast0_i32(cut);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        strata::core::hip_lds_wait();
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    if (n_keep <= 0) {
        if (lane == 0) ex[0] = 1.0;
        strata::core::hip_lds_wait();
        return 1;
    }
    float smx = neg_inf_f32();
    for (int i = lane; i < n_keep; i += kWarpSize) smx = fmaxf(smx, sel_logit[i] * inv_t);
    smx = warp_reduce_max_f32(smx);
    if (!isfinite(smx)) {
        if (lane == 0) ex[0] = 1.0;
        strata::core::hip_lds_wait();
        return 1;
    }
    for (int i = lane; i < n_keep; i += kWarpSize) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    softmax_normalize_warp(ex, n_keep, lane);
    return n_keep;
}

// One-warp tail: runs `sampled_probs_warp` then draws from Gumbel-max or Philox inverse-CDF.
template <bool kProb = false>
__device__ void sampled_tail_warp(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, double* ex, float* prob_out = nullptr,
                                  const int32_t* __restrict__ sub_to_id = nullptr) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int n_keep = sampled_probs_warp(sel_logit, k, p, ex);
    if (lane == 0) {
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
        if (p.gumbel) {
            double best = -1.0;
            for (int i = 0; i < n_keep; ++i) {
                const int id = sub_to_id != nullptr ? sub_to_id[sel_ids[i]] : sel_ids[i];
                const double r = ex[i] / gumbel_exp(p.seed, p.counter + (uint64_t) t, (uint32_t) id);
                if (r > best) { best = r; pick = sel_ids[i]; pi = i; }
            }
        } else {
            const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { pick = sel_ids[i]; pi = i; break; }
            }
        }
        out[t] = pick;
        if constexpr (kProb) *prob_out = n_keep > 0 ? (float) ex[pi] : 1.0f;
    }
}

template <bool UsePrevBound>
__device__ __forceinline__ void sampler_one_block_impl(const float* __restrict__ logits, int n_vocab, int t,
                                                       const int* __restrict__ history, int history_len,
                                                       const SamplerParams& p, int* __restrict__ out) {
    const float* l = logits + (size_t) t * n_vocab;

    int hlen = 0;
    const int* hrow = penalty_window_row(history, history_len, t, p.penalty_last_n, hlen);
    extern __shared__ __align__(16) unsigned int penal_bits[];
    const bool use_bits = init_vocab_penalty_bitmap(penal_bits, n_vocab, hrow, hlen);

    const int k = sampled_k(p.top_k, n_vocab);
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];
    __shared__ __align__(16) float sv[32];
    __shared__ __align__(16) int si[32];
    float prev_v = pos_inf_f32();
    int prev_i = -1;
    const bool vec4_ok = UsePrevBound && p.logit_bias == nullptr && ((uintptr_t) l & 15u) == 0u && n_vocab >= 4;
    const float4* l4 = vec4_ok ? reinterpret_cast<const float4*>(l) : nullptr;
    const int n4 = n_vocab >> 2;
    for (int i = 0; i < k; ++i) {
        float bv = neg_inf_f32();
        int best = n_vocab;
        if constexpr (UsePrevBound) {
            if (vec4_ok) {
                for (int idx = threadIdx.x; idx < n4; idx += blockDim.x) {
                    const float4 q = __ldg(l4 + idx);
                    const int v = idx << 2;
                    float s0 = q.x, s1 = q.y, s2 = q.z, s3 = q.w;
                    if (use_bits) {
                        const unsigned nib = (penal_bits[v >> 5] >> (v & 31)) & 0xFu;
                        if (warp_any_nonzero(nib)) {
                            if (nib & 1u) s0 = apply_penalties(s0, known_hit_count(hrow, hlen, v, p.penalty_freq), p);
                            if (nib & 2u) s1 = apply_penalties(s1, known_hit_count(hrow, hlen, v + 1, p.penalty_freq), p);
                            if (nib & 4u) s2 = apply_penalties(s2, known_hit_count(hrow, hlen, v + 2, p.penalty_freq), p);
                            if (nib & 8u) s3 = apply_penalties(s3, known_hit_count(hrow, hlen, v + 3, p.penalty_freq), p);
                        }
                    }
                    if ((s0 < prev_v || (s0 == prev_v && v > prev_i)) && s0 > bv) { bv = s0; best = v; }
                    if ((s1 < prev_v || (s1 == prev_v && (v + 1) > prev_i)) && s1 > bv) { bv = s1; best = v + 1; }
                    if ((s2 < prev_v || (s2 == prev_v && (v + 2) > prev_i)) && s2 > bv) { bv = s2; best = v + 2; }
                    if ((s3 < prev_v || (s3 == prev_v && (v + 3) > prev_i)) && s3 > bv) { bv = s3; best = v + 3; }
                }
                for (int v = (n4 << 2) + threadIdx.x; v < n_vocab; v += blockDim.x) {
                    const float s = apply_penalties(l[v], bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                    if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
                }
            } else {
                for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
                    const float raw = p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
                    const float s = apply_penalties(raw, bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                    if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
                }
            }
        } else {
            for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
                bool taken = false;
                for (int j = 0; j < i; ++j) if (sel_ids[j] == v) { taken = true; break; }
                if (taken) continue;
                const float raw = p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
                const float s = apply_penalties(raw, bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                if (s > bv) { bv = s; best = v; }
            }
        }
        if (block_reduce_first(bv, best, n_vocab, sv, si)) {
            sel_ids[i] = (best < n_vocab) ? best : 0;
            sel_logit[i] = bv;
        }
        STRATA_HIP_LDS_BARRIER();
        if constexpr (UsePrevBound) {
            prev_v = sel_logit[i];
            prev_i = sel_ids[i];
        }
    }
    if ((threadIdx.x >> 5) != 0) return;
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

// Reference sampled kernel (`STRATA_OLD_SAMPLER=1`).
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(1024, 1)
sampler_kernel(const float* __restrict__ logits, int n_vocab, int n_tokens,
               const int* __restrict__ history, int history_len, const SamplerParams p,
               int* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    sampler_one_block_impl<false>(logits, n_vocab, t, history, history_len, p, out);
}

// One-block sampled path (`STRATA_SAMPLER_ONE_BLOCK=1`, or split fallback): O(k * n_vocab).
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(1024, 1)
sampler_one_block_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                         int history_len, const SamplerParams p, int* __restrict__ out) {
    sampler_one_block_impl<true>(logits, n_vocab, blockIdx.x, history, history_len, p, out);
}

// ---- SPLIT top_k constants ----
constexpr int kSplitPerLane = 32;
constexpr int kSplitWarpSpan = kWarpSize * kSplitPerLane;
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;
constexpr int kSplitMaxBlocks = 64;
constexpr int kSplitMaxRows = 64;

template <typename Sink>
__device__ __forceinline__ void warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                 Sink&& sink) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + kWarpSize * m;
        pos[m] = 0;
        hv[m] = neg_inf_f32();
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = __ldg(&lists[(size_t) L * stride]);
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_reduce_first_xor(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = __ldg(&lists[(size_t) (lane + kWarpSize * m) * stride + pos[m]]);
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = neg_inf_f32();
                }
            }
        }
    }
}

__device__ __forceinline__ void warp_merge_direct(const int2* __restrict__ src, int n_blocks, int stride, int k,
                                                  int n_vocab, int* sel_ids, float* sel_logit) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    warp_merge_lists(src, n_blocks, stride, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    strata::core::hip_lds_wait();
}

// SPLIT STAGE 1: top_k of each 4,096-logit block (4 Wave32 warps per block).
template<bool Plain>
__device__ __forceinline__ void split_part_body(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                                               int history_len, const SamplerParams p, int k, int n_blocks,
                                               int2* __restrict__ cand) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int blo = (int) blockIdx.x * kSplitBlockSpan;

    int hlen = 0;
    const int* hrow = Plain ? nullptr : penalty_window_row(history, history_len, t, p.penalty_last_n, hlen);
    __shared__ __align__(16) unsigned int bits[kSplitBlockSpan / 32];
    __shared__ unsigned int s_warp_hits;
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSplitBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        if (threadIdx.x == 0) s_warp_hits = 0u;
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= blo && h < n_vocab && h - blo < kSplitBlockSpan) {
                const int off = h - blo;
                atomicOr(&bits[off >> 5], 1u << (off & 31));
                atomicOr(&s_warp_hits, 1u << (off >> 10));
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }

    const int lo = blo + warp * kSplitWarpSpan;
    const bool warp_has_hits = use_bits && (((s_warp_hits >> warp) & 1u) != 0u);
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) &&
                         (lo + kSplitWarpSpan <= n_vocab) &&
                         (Plain || p.logit_bias == nullptr || ((reinterpret_cast<uintptr_t>(p.logit_bias) & 15u) == 0u));
    float s[kSplitPerLane];
    if (vec4_ok) {
        const float4* l4 = reinterpret_cast<const float4*>(l) + (lo >> 2);
        const float4* b4 = (!Plain && p.logit_bias) ? (reinterpret_cast<const float4*>(p.logit_bias) + (lo >> 2)) : nullptr;
#pragma unroll
        for (int q = 0; q < kSplitPerLane / 4; ++q) {
            const float4 vq = __ldg(l4 + q * kWarpSize + lane);
            if (!Plain && b4 != nullptr) {
                const float4 bq = __ldg(b4 + q * kWarpSize + lane);
                s[4 * q + 0] = vq.x + bq.x;
                s[4 * q + 1] = vq.y + bq.y;
                s[4 * q + 2] = vq.z + bq.z;
                s[4 * q + 3] = vq.w + bq.w;
            } else {
                s[4 * q + 0] = vq.x;
                s[4 * q + 1] = vq.y;
                s[4 * q + 2] = vq.z;
                s[4 * q + 3] = vq.w;
            }
        }
        if (warp_has_hits) {
#pragma unroll
            for (int q = 0; q < kSplitPerLane / 4; ++q) {
                const int vbase = lo + (q << 7) + (lane << 2);
                const int bbase = vbase - blo;
                const unsigned nib = (bits[bbase >> 5] >> (bbase & 31)) & 0xFu;
                if (warp_any_nonzero(nib)) {
                    if (nib & 1u) s[4 * q + 0] = apply_penalties(s[4 * q + 0], known_hit_count(hrow, hlen, vbase + 0, p.penalty_freq), p);
                    if (nib & 2u) s[4 * q + 1] = apply_penalties(s[4 * q + 1], known_hit_count(hrow, hlen, vbase + 1, p.penalty_freq), p);
                    if (nib & 4u) s[4 * q + 2] = apply_penalties(s[4 * q + 2], known_hit_count(hrow, hlen, vbase + 2, p.penalty_freq), p);
                    if (nib & 8u) s[4 * q + 3] = apply_penalties(s[4 * q + 3], known_hit_count(hrow, hlen, vbase + 3, p.penalty_freq), p);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + kWarpSize * j + lane;
            s[j] = v < n_vocab ? (!Plain && p.logit_bias ? l[v] + p.logit_bias[v] : l[v]) : neg_inf_f32();
        }
        if (warp_has_hits) {
#pragma unroll
            for (int j = 0; j < kSplitPerLane; ++j) {
                const int v = lo + kWarpSize * j + lane, b = v - blo;
                if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31)))) {
                    s[j] = apply_penalties(s[j], known_hit_count(hrow, hlen, v, p.penalty_freq), p);
                }
            }
        }
    }

    __shared__ __align__(16) int2 wl[kSplitWarps][kSelMax + 1];
    float prev_v = pos_inf_f32();
    int prev_i = -1;
    int i = 0;
    if (vec4_ok) {
        for (; i < k; ++i) {
            float b0 = neg_inf_f32(), b1 = neg_inf_f32();
            int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
            for (int q = 0; q < kSplitPerLane / 4; ++q) {
                const int vbase = lo + (q << 7) + (lane << 2);
                const float x0 = s[4 * q + 0], x1 = s[4 * q + 1], x2 = s[4 * q + 2], x3 = s[4 * q + 3];
                if ((x0 < prev_v || (x0 == prev_v && vbase > prev_i)) && x0 > b0) { b0 = x0; i0 = vbase; }
                if ((x1 < prev_v || (x1 == prev_v && (vbase + 1) > prev_i)) && x1 > b1) { b1 = x1; i1 = vbase + 1; }
                if ((x2 < prev_v || (x2 == prev_v && (vbase + 2) > prev_i)) && x2 > b0) { b0 = x2; i0 = vbase + 2; }
                if ((x3 < prev_v || (x3 == prev_v && (vbase + 3) > prev_i)) && x3 > b1) { b1 = x3; i1 = vbase + 3; }
            }
            take_first(b0, i0, b1, i1);
            warp_reduce_first_xor(b0, i0);
            if (i0 >= n_vocab) break;
            if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
            prev_v = b0;
            prev_i = i0;
        }
    } else {
        for (; i < k; ++i) {
            float b0 = neg_inf_f32(), b1 = neg_inf_f32();
            int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
            for (int j = 0; j < kSplitPerLane; j += 2) {
                const int v0 = lo + kWarpSize * j + lane, v1 = v0 + kWarpSize;
                const float x0 = s[j], x1 = s[j + 1];
                if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
                if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
            }
            take_first(b0, i0, b1, i1);
            warp_reduce_first_xor(b0, i0);
            if (i0 >= n_vocab) break;
            if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
            prev_v = b0;
            prev_i = i0;
        }
    }
    for (int r = i + lane; r < k; r += kWarpSize) wl[warp][r] = make_int2(n_vocab, kNegInfBits);
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + blockIdx.x) * k;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax + 1, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

// Single-pass Wave32 DPP top-K candidate reduction in LDS (Delta-KLD = 0.0).
// Cuts global memory passes from O(k) to 1 pass over n_vocab (critical for graph-captured
// streams and single-block fallback), maintaining exact (logit, -token_id) total order.
constexpr int kSpWarps = 8;
constexpr int kSpThreads = kSpWarps * kWarpSize;

__device__ __forceinline__ bool better_cand(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void insert_sorted_warp_topk(int2* list, int k, float v, int id,
                                                        float& kth_v, int& kth_i, int lane) {
    if (lane == 0) {
        int pos = k - 1;
        while (pos > 0) {
            const int2 prev = list[pos - 1];
            const float pv = __int_as_float(prev.y);
            const int pi = prev.x;
            if (better_cand(v, id, pv, pi)) {
                list[pos] = prev;
                --pos;
            } else {
                break;
            }
        }
        list[pos] = make_int2(id, __float_as_int(v));
        const int2 tail = list[k - 1];
        kth_i = tail.x;
        kth_v = __int_as_float(tail.y);
    }
    strata::core::hip_lds_wait();
    kth_i = shfl_bcast0_i32(kth_i);
    kth_v = __int_as_float(shfl_bcast0_i32(__float_as_int(kth_v)));
}

__device__ __forceinline__ void flush_warp_candidates4(float (&sv_lane)[4], int (&si_lane)[4],
                                                       int2* warp_list, int k, int n_vocab,
                                                       float& kth_v, int& kth_i, int lane) {
    while (true) {
        float bv = neg_inf_f32();
        int bi = n_vocab;
        int best_slot = -1;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (si_lane[s] < n_vocab && better_cand(sv_lane[s], si_lane[s], kth_v, kth_i) &&
                better_cand(sv_lane[s], si_lane[s], bv, bi)) {
                bv = sv_lane[s];
                bi = si_lane[s];
                best_slot = s;
            }
        }
        if (!warp_any_nonzero(best_slot >= 0 ? 1u : 0u)) break;
        warp_reduce_first_xor(bv, bi);
        if (bi >= n_vocab || !better_cand(bv, bi, kth_v, kth_i)) break;
        insert_sorted_warp_topk(warp_list, k, bv, bi, kth_v, kth_i, lane);
        if (best_slot >= 0 && si_lane[best_slot] == bi) {
            si_lane[best_slot] = n_vocab;
            sv_lane[best_slot] = neg_inf_f32();
        }
    }
}

template <bool NT>
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kSpThreads, 4)
sampler_wave32_singlepass_topk_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int* __restrict__ history, int history_len,
                                      const SamplerParams p, int* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const float* l = logits + (size_t) t * n_vocab;

    int hlen = 0;
    const int* hrow = penalty_window_row(history, history_len, t, p.penalty_last_n, hlen);
    extern __shared__ __align__(16) unsigned int penal_bits[];
    const bool use_bits = init_vocab_penalty_bitmap(penal_bits, n_vocab, hrow, hlen);

    const int k = sampled_k(p.top_k, n_vocab);
    __shared__ __align__(16) int2 s_warp_topk[kSpWarps][kSelMax];
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];

    for (int i = lane; i < k; i += kWarpSize) {
        s_warp_topk[warp][i] = make_int2(n_vocab, kNegInfBits);
    }
    strata::core::hip_lds_wait();

    float kth_v = neg_inf_f32();
    int kth_i = n_vocab;
    const bool vec4_ok = (p.logit_bias == nullptr) && (((uintptr_t) l & 15u) == 0u) && (n_vocab >= 4);

    if (vec4_ok) {
        const float4* l4 = reinterpret_cast<const float4*>(l);
        const int n4 = n_vocab >> 2;
        for (int idx_base = warp * kWarpSize; idx_base < n4; idx_base += kSpThreads) {
            const int idx = idx_base + lane;
            float sv_lane[4] = {neg_inf_f32(), neg_inf_f32(), neg_inf_f32(), neg_inf_f32()};
            int si_lane[4] = {n_vocab, n_vocab, n_vocab, n_vocab};
            unsigned has_cand = 0u;
            if (idx < n4) {
                const float4 q = sampler_ld_f4<NT>(l4 + idx);
                const int v = idx << 2;
                sv_lane[0] = q.x; sv_lane[1] = q.y; sv_lane[2] = q.z; sv_lane[3] = q.w;
                si_lane[0] = v;   si_lane[1] = v + 1; si_lane[2] = v + 2; si_lane[3] = v + 3;
                if (use_bits) {
                    const unsigned nib = (penal_bits[v >> 5] >> (v & 31)) & 0xFu;
                    if (warp_any_nonzero(nib)) {
                        if (nib & 1u) sv_lane[0] = apply_penalties(sv_lane[0], known_hit_count(hrow, hlen, v, p.penalty_freq), p);
                        if (nib & 2u) sv_lane[1] = apply_penalties(sv_lane[1], known_hit_count(hrow, hlen, v + 1, p.penalty_freq), p);
                        if (nib & 4u) sv_lane[2] = apply_penalties(sv_lane[2], known_hit_count(hrow, hlen, v + 2, p.penalty_freq), p);
                        if (nib & 8u) sv_lane[3] = apply_penalties(sv_lane[3], known_hit_count(hrow, hlen, v + 3, p.penalty_freq), p);
                    }
                }
                has_cand = (better_cand(sv_lane[0], si_lane[0], kth_v, kth_i) ||
                            better_cand(sv_lane[1], si_lane[1], kth_v, kth_i) ||
                            better_cand(sv_lane[2], si_lane[2], kth_v, kth_i) ||
                            better_cand(sv_lane[3], si_lane[3], kth_v, kth_i)) ? 1u : 0u;
            }
            if (warp_any_nonzero(has_cand)) {
                flush_warp_candidates4(sv_lane, si_lane, &s_warp_topk[warp][0], k, n_vocab, kth_v, kth_i, lane);
            }
        }
        const int tail_start = n4 << 2;
        if (tail_start < n_vocab && warp == 0) {
            const int v = tail_start + lane;
            float sv_lane[4] = {neg_inf_f32(), neg_inf_f32(), neg_inf_f32(), neg_inf_f32()};
            int si_lane[4] = {n_vocab, n_vocab, n_vocab, n_vocab};
            unsigned has_cand = 0u;
            if (v < n_vocab) {
                sv_lane[0] = apply_penalties(l[v], bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                si_lane[0] = v;
                has_cand = better_cand(sv_lane[0], si_lane[0], kth_v, kth_i) ? 1u : 0u;
            }
            if (warp_any_nonzero(has_cand)) {
                flush_warp_candidates4(sv_lane, si_lane, &s_warp_topk[0][0], k, n_vocab, kth_v, kth_i, lane);
            }
        }
    } else {
        for (int v_base = warp * kWarpSize; v_base < n_vocab; v_base += kSpThreads) {
            const int v = v_base + lane;
            float sv_lane[4] = {neg_inf_f32(), neg_inf_f32(), neg_inf_f32(), neg_inf_f32()};
            int si_lane[4] = {n_vocab, n_vocab, n_vocab, n_vocab};
            unsigned has_cand = 0u;
            if (v < n_vocab) {
                const float raw = p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
                sv_lane[0] = apply_penalties(raw, bitmap_hit_count(use_bits, penal_bits, hrow, hlen, v, p.penalty_freq), p);
                si_lane[0] = v;
                has_cand = better_cand(sv_lane[0], si_lane[0], kth_v, kth_i) ? 1u : 0u;
            }
            if (warp_any_nonzero(has_cand)) {
                flush_warp_candidates4(sv_lane, si_lane, &s_warp_topk[warp][0], k, n_vocab, kth_v, kth_i, lane);
            }
        }
    }

    STRATA_HIP_LDS_BARRIER();
    if (warp != 0) return;
    warp_merge_direct(&s_warp_topk[0][0], kSpWarps, kSelMax, k, n_vocab, sel_ids, sel_logit);
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kSplitWarps * kWarpSize, 4)
sampler_split_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                          int history_len, const SamplerParams p, int k, int n_blocks, int2* __restrict__ cand) {
    split_part_body<false>(logits, n_vocab, history, history_len, p, k, n_blocks, cand);
}

#if defined(STRATA_USE_HIP)
// The split tail consumes the same sorted (ID, logit bits) pairs. Omit
// all penalty bitmap, count and bias code only when none is requested.
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kSplitWarps * kWarpSize, 4)
sampler_split_part_kernel_plain(const float* __restrict__ logits, int n_vocab, int k, int n_blocks, int2* __restrict__ cand) {
    split_part_body<true>(logits, n_vocab, nullptr, 0, SamplerParams{}, k, n_blocks, cand);
}

// Dedicated Wave32 greedy part kernel: float4 vectorized scan, 32 B LDS (vs 2.6 KiB in split_part_body),
// zero register array staging, bit-exact NaN/+inf/-inf/lowest-ID tie-breaking.
template <bool NT = false>
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kSplitWarps * kWarpSize, 4)
sampler_greedy_part_kernel(const float* __restrict__ logits, int n_vocab, int n_blocks, int2* __restrict__ cand) {
    const int t = (int) blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int lo = (int) blockIdx.x * kSplitBlockSpan + warp * kSplitWarpSpan;
    const int hi = lo + kSplitWarpSpan < n_vocab ? lo + kSplitWarpSpan : n_vocab;
    float bv = neg_inf_f32();
    int bi = n_vocab;
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && ((lo & 3) == 0) && ((hi - lo) >= 4)) {
            const int hi4 = hi & ~3;
            const float4* l4 = reinterpret_cast<const float4*>(l);
            for (int v4 = (lo >> 2) + lane; v4 < (hi4 >> 2); v4 += kWarpSize) {
                const float4 q = sampler_ld_f4<NT>(l4 + v4);
                const int base = v4 << 2;
                if (q.x > bv) { bv = q.x; bi = base; }
                if (q.y > bv) { bv = q.y; bi = base + 1; }
                if (q.z > bv) { bv = q.z; bi = base + 2; }
                if (q.w > bv) { bv = q.w; bi = base + 3; }
            }
            for (int v = hi4 + lane; v < hi; v += kWarpSize) {
                const float s = l[v];
                if (s > bv) { bv = s; bi = v; }
            }
        } else {
            for (int v = lo + lane; v < hi; v += kWarpSize) {
                const float s = l[v];
                if (s > bv) { bv = s; bi = v; }
            }
        }
    }
    warp_reduce_first_xor(bv, bi);
    __shared__ __align__(16) int2 wl[kSplitWarps];
    if (lane == 0) wl[warp] = make_int2(bi, __float_as_int(bv));
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        int2 c = lane < kSplitWarps ? wl[lane] : make_int2(n_vocab, kNegInfBits);
        float mv = __int_as_float(c.y);
        int mi = c.x;
        static_assert(kSplitWarps == 4, "expected 4 warps in sampler_greedy_part_kernel");
        take_first(mv, mi, shfl_xor_f32<2>(mv), shfl_xor_i32<2>(mi));
        take_first(mv, mi, shfl_xor_f32<1>(mv), shfl_xor_i32<1>(mi));
        if (lane == 0) cand[(size_t) t * n_blocks + blockIdx.x] = make_int2(mi, __float_as_int(mv));
    }
}

__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kWarpSize, 4)
sampler_greedy_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, int* __restrict__ out) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int2* row_cand = cand + (size_t) row * n_blocks;
    float bv = neg_inf_f32();
    int bi = n_vocab;
    for (int i = lane; i < n_blocks; i += kWarpSize) {
        const int2 c = row_cand[i];
        take_first(bv, bi, __int_as_float(c.y), c.x);
    }
    warp_reduce_first_xor(bv, bi);
    if (lane == 0) out[row] = bi < n_vocab ? bi : 0;
}
#endif

// SPLIT STAGE 2: one Wave32 warp per row merges block lists and runs the tail.
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kWarpSize, 4)
sampler_split_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, const SamplerParams p, int k,
                           int* __restrict__ out) {
    const int t = blockIdx.x;
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];
    warp_merge_direct(cand + (size_t) t * n_blocks * k, n_blocks, k, k, n_vocab, sel_ids, sel_logit);
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

// ---- COUPLED DRAFT SAMPLING ----
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(256, 2)
coupled_stage_kernel(const SamplerParams* __restrict__ mp, const int* __restrict__ mh,
                     SamplerParams* __restrict__ dp, int* __restrict__ ring, int cap, int gumbel) {
    const volatile int* s = (const volatile int*) mp;
    int* d = (int*) dp;
    for (int i = threadIdx.x; i < (int) (sizeof(SamplerParams) / sizeof(int)); i += blockDim.x) d[i] = s[i];
    __syncthreads();
    if (threadIdx.x == 0) dp->gumbel = gumbel != 0;
    const int h = strata::core::coupled_hist_len(((const volatile SamplerParams*) mp)->penalty_last_n, cap);
    const volatile int* vh = (const volatile int*) mh;
    for (int i = cap - h + (int) threadIdx.x; i < cap; i += blockDim.x) ring[i] = vh[i];
}

__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(1024, 1)
coupled_penalize_kernel(float* __restrict__ logits, int nv, const int* __restrict__ id_to_sub,
                        int id_vocab, const SamplerParams* __restrict__ dp, const int* __restrict__ ring,
                        int cap, int j) {
    const SamplerParams p = *dp;
    const int h = strata::core::coupled_hist_len(p.penalty_last_n, cap);
    if (h <= 0) return;
    const int* hrow = ring + strata::core::coupled_hist_start(cap, j, h);
    extern __shared__ __align__(16) unsigned int seen[];
    const int words = (nv + 31) / 32;
    for (int w = threadIdx.x; w < words; w += blockDim.x) seen[w] = 0u;
    STRATA_HIP_LDS_BARRIER();
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const int v = hrow[i];
        if (v < 0 || v >= id_vocab) continue;
        const int s = id_to_sub != nullptr ? id_to_sub[v] : v;
        if (s < 0 || s >= nv) continue;
        const unsigned bit = 1u << (s & 31);
        if (atomicOr(&seen[s >> 5], bit) & bit) continue;
        logits[s] = apply_penalties(logits[s], known_hit_count(hrow, h, v, p.penalty_freq), p);
    }
}

__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kWarpSize, 4)
coupled_merge_kernel(const int2* __restrict__ cand, int n_blocks, int nv, int kpart,
                     const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                     const int* __restrict__ sub_to_id, int* __restrict__ ring, int cap, int j,
                     int* __restrict__ out_id, float* __restrict__ out_prob) {
    const int lane = (int) threadIdx.x;
    SamplerParams p = *dp;
    p.counter = strata::core::coupled_draft_counter((int64_t) step_rec[0]);
    const int k = sampled_k(p.top_k, nv);
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];
    __shared__ __align__(16) int pick[1];
    __shared__ __align__(16) float prob[1];
    warp_merge_direct(cand, n_blocks, kpart, k, nv, sel_ids, sel_logit);
    if (p.greedy || !(p.temperature > 0.0f) || !isfinite(p.temperature)) {
        if (lane == 0) { pick[0] = sel_ids[0]; prob[0] = 1.0f; }
    } else {
        sampled_tail_warp<true>(sel_ids, sel_logit, k, p, 0, pick, ex, prob, sub_to_id);
    }
    strata::core::hip_lds_wait();
    if (lane == 0) {
        const int s = pick[0];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        *out_id = id;
        *out_prob = prob[0];
        ring[cap + j] = id;
    }
}

// ---- PROBABILISTIC DRAFT ACCEPTANCE ----
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kWarpSize, 4)
spec_draft_merge_kernel(const int2* __restrict__ cand, int n_blocks, int nv, int kpart,
                        const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                        const int* __restrict__ sub_to_id, int* __restrict__ ring, int cap, int j,
                        int* __restrict__ out_id, float* __restrict__ out_prob, int* __restrict__ qrow,
                        int gate_pick, float tscale) {
    const int lane = (int) threadIdx.x;
    SamplerParams p = *dp;
    p.temperature *= tscale;
    const int k = sampled_k(p.top_k, nv);
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];
    __shared__ __align__(16) int pick[1];
    __shared__ __align__(16) float prob[1];
    warp_merge_direct(cand, n_blocks, kpart, k, nv, sel_ids, sel_logit);
    int n_keep = 1;
    if (p.greedy || !(p.temperature > 0.0f) || !isfinite(p.temperature)) {
        if (lane == 0) { pick[0] = 0; prob[0] = 1.0f; ex[0] = 1.0; }
        strata::core::hip_lds_wait();
    } else {
        n_keep = sampled_probs_warp(sel_logit, k, p, ex);
        if (lane == 0) {
            const float u = philox_uniform(p.seed, strata::core::coupled_draft_counter((int64_t) step_rec[0]) |
                                                       strata::core::kSpecCtrDraft);
            double cum = 0.0;
            int pi = n_keep > 0 ? n_keep - 1 : 0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { pi = i; break; }
            }
            pick[0] = pi;
            prob[0] = n_keep > 0 ? (float) ex[gate_pick ? pi : 0] : 1.0f;
        }
        strata::core::hip_lds_wait();
    }
    for (int i = lane; i < strata::core::kSpecQEntries; i += kWarpSize) {
        if (i < n_keep) {
            const int s = sel_ids[i];
            qrow[i] = sub_to_id != nullptr ? sub_to_id[s] : s;
            ((float*) qrow)[strata::core::kSpecQEntries + i] = (float) ex[i];
        } else {
            qrow[i] = -1;
            ((float*) qrow)[strata::core::kSpecQEntries + i] = 0.0f;
        }
    }
    strata::core::hip_lds_wait();
    if (lane == 0) {
        const int s = sel_ids[pick[0]];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        *out_id = id;
        *out_prob = prob[0];
        ring[cap + j] = id;
    }
}

template <bool Augmented>
__global__ void STRATA_SAMPLER_LAUNCH_BOUNDS(kWarpSize, 4)
spec_verify_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, const SamplerParams p, int k, int T,
                         const int32_t* __restrict__ dtok, const int32_t* __restrict__ qbuf, int n_q,
                         int* __restrict__ out) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ __align__(16) int sel_ids[kSelMax];
    __shared__ __align__(16) float sel_logit[kSelMax];
    __shared__ __align__(16) double ex[kSelMax];
    __shared__ __align__(16) double rw[kSelMax];
    warp_merge_direct(cand + (size_t) t * n_blocks * k, n_blocks, k, k, n_vocab, sel_ids, sel_logit);
    const int n_keep = sampled_probs_warp(sel_logit, k, p, ex);
    const uint64_t pos = p.counter + (uint64_t) t;
    const int d = t < T - 1 ? dtok[t] : -1;
    const bool has_q = t < n_q;
    const int32_t* qid = has_q ? qbuf + (size_t) t * strata::core::kSpecQStride : nullptr;
    const float* qpr = has_q ? (const float*) (qid + strata::core::kSpecQEntries) : nullptr;
    const auto kind = strata::core::proposal::rowkind(t, T, n_q);

    int dec = 0, point = 1;
    if (lane == 0 && d >= 0) {
        double pd = 0.0;
        for (int i = 0; i < n_keep; ++i) if (sel_ids[i] == d) { pd = ex[i]; break; }
        double qd = -1.0;
        if (has_q) {
            for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i) {
                if (qid[i] == d) { qd = (double) qpr[i]; break; }
            }
        }
        point = qd > 0.0 ? 0 : 1;
        const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
        dec = (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) ? 1 : 2;
        if constexpr (Augmented) {
            if (has_q && (!(qd > 0.0) || !isfinite(qd))) dec = 3;
        }
    }
    if constexpr (Augmented) {
        if (lane == 0 && kind == strata::core::proposal::RowKind::MuOffer && (d < 0 || d >= n_vocab)) dec = 3;
        if (lane == 0 && kind == strata::core::proposal::RowKind::NullTail) { dec = 2; point = 0; }
    }
    dec = shfl_bcast0_i32(dec);
    point = shfl_bcast0_i32(point);
    if (dec == 2) {
        for (int i = lane; i < n_keep; i += kWarpSize) {
            double wi;
            if (point || qid == nullptr) {
                wi = sel_ids[i] == d ? 0.0 : ex[i];
            } else {
                double qi = 0.0;
                for (int j = 0; j < strata::core::kSpecQEntries && qid[j] >= 0; ++j) {
                    if (qid[j] == sel_ids[i]) { qi = (double) qpr[j]; break; }
                }
                wi = ex[i] - qi;
                if (wi < 0.0) wi = 0.0;
            }
            rw[i] = wi;
        }
        strata::core::hip_lds_wait();
    }
    if (lane == 0) {
        int tok;
        if (dec == 3) {
            tok = strata::core::proposal::kProposalSamplerErrorToken;
        } else if (dec == 0) {
            const float u = philox_uniform(p.seed, pos);
            double cum = 0.0;
            tok = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok = sel_ids[i]; break; }
            }
        } else if (dec == 1) {
            tok = d;
        } else {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += rw[i];
            if (!(sum > 0.0)) {
                if constexpr (Augmented) {
                    tok = kind == strata::core::proposal::RowKind::NullTail
                              ? strata::core::proposal::kProposalSamplerErrorToken : d;
                } else {
                    tok = d;
                }
            } else {
                const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrResid);
                double cum = 0.0;
                int last = -1;
                tok = sel_ids[0];
                bool done = false;
                for (int i = 0; i < n_keep; ++i) {
                    if (!(rw[i] > 0.0)) continue;
                    last = i;
                    cum += rw[i] / sum;
                    if ((double) u < cum) { tok = sel_ids[i]; done = true; break; }
                }
                if (!done && last >= 0) tok = sel_ids[last];
            }
        }
        out[t] = tok;
    }
}

enum class SampledPath { Split, OneBlock, Old };

bool env_flag(const char* name) {
    return sampler_parse_env_tristate(name) == 1;
}

bool gumbel_env() {
    return strata::core::coupled_gumbel_env();
}

SampledPath sampled_path() {
    return env_flag("STRATA_OLD_SAMPLER")         ? SampledPath::Old
           : env_flag("STRATA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                  : SampledPath::Split;
}

bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

#include "sampler_scratch_cache.inl"

int coupled_blocks(int nv) { return (nv + kSplitBlockSpan - 1) / kSplitBlockSpan; }
int coupled_kpart(int nv) { return nv < kSelMax ? nv : kSelMax; }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(STRATA_USE_HIP)
#if defined(STRATA_HEAD_CHECKS)
thread_local unsigned greedy_split_count = 0;
#endif

bool greedy_split_device() {
    static thread_local int last = -1;
    static thread_local bool allowed = false;
    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev != last) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        allowed = greedy_split::device(prop.gcnArchName, prop.warpSize);
        last = dev;
    }
    return allowed;
}

bool try_greedy_split(const float* logits, int rows, int vocab, const SamplerParams& p, int* out, void* stream) {
    static_assert(greedy_split::span == kSplitBlockSpan && greedy_split::max_blocks == kSplitMaxBlocks &&
                  greedy_split::max_rows == kSplitMaxRows && kSplitMaxBlocks == 2 * kWarpSize);
    if (!stream) return false;
    const int blocks = greedy_split::blocks(rows, vocab, p.penalty_last_n, p.logit_bias != nullptr);
    const int multi_env = sampler_parse_env_tristate("STRATA_ARGMAX_MULTI");
    const bool multi_req = (multi_env >= 0) ? (multi_env == 1)
                                            : (sampler_ple_roofline_enabled() ||
                                               greedy_split::requested(std::getenv("STRATA_ARGMAX_MULTI")));
    if (!blocks || !multi_req ||
        stream_capturing(stream) || !greedy_split_device() || !multi_block_head_ops()) return false;
    int2* scratch = split_scratch(stream, (size_t) rows * blocks);
    if (!scratch) return false;

    const bool use_nt = sampler_ple_roofline_enabled() && ((size_t) vocab * sizeof(float) >= 262144u);
    if (use_nt) {
        sampler_greedy_part_kernel<true><<<dim3(blocks, rows), kSplitWarps * kWarpSize, 0, (cudaStream_t) stream>>>(
            logits, vocab, blocks, scratch);
    } else {
        sampler_greedy_part_kernel<false><<<dim3(blocks, rows), kSplitWarps * kWarpSize, 0, (cudaStream_t) stream>>>(
            logits, vocab, blocks, scratch);
    }
    check_launch("sample_tokens greedy split");
    sampler_greedy_merge_kernel<<<rows, kWarpSize, 0, (cudaStream_t) stream>>>(scratch, blocks, vocab, out);
    check_launch("sample_tokens greedy merge");
#if defined(STRATA_HEAD_CHECKS)
    ++greedy_split_count;
#endif
    static const bool reported = [] {
        std::fprintf(stderr, "strata sampler: gfx1101 split greedy active (STRATA_ARGMAX_MULTI=1)\n");
        return true;
    }();
    (void) reported;
    return true;
}
#endif

void launch_draft_penalize_and_split(const char* tag, float* logits, int nv, const int32_t* id_to_sub,
                                     int id_vocab, const SamplerParams* params, int32_t* ring, int cap, int j,
                                     void* scratch, int n_blocks, int kpart, cudaStream_t s) {
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "%s: %d logits need scratch and at most %d blocks\n", tag, nv, kSplitMaxBlocks);
        std::exit(1);
    }
    coupled_penalize_kernel<<<1, 1024, (unsigned) ((nv + 31) / 32) * sizeof(unsigned), s>>>(
        logits, nv, id_to_sub, id_vocab, params, ring, cap, j);
    check_launch(tag);
#if defined(STRATA_USE_HIP)
    sampler_split_part_kernel_plain<<<dim3((unsigned) n_blocks, 1u), kSplitWarps * kWarpSize, 0, s>>>(
        logits, nv, kpart, n_blocks, (int2*) scratch);
#else
    sampler_split_part_kernel<<<dim3((unsigned) n_blocks, 1u), kSplitWarps * kWarpSize, 0, s>>>(
        logits, nv, nullptr, 0, SamplerParams{}, kpart, n_blocks, (int2*) scratch);
#endif
    check_launch(tag);
}

}  // namespace

#if defined(STRATA_HEAD_CHECKS) && defined(STRATA_USE_HIP)
unsigned greedy_split_launches() { return greedy_split_count; }

// Test-only entry point: compare every raw candidate (including logit
// bits), before the sampler tail could hide an incorrect runner-up.
void compare_split_parts(const float* logits, int rows, int n, int k, void* generic, void* plain, void* stream) {
    const int blocks = coupled_blocks(n);
    const dim3 grid(blocks, rows);
    sampler_split_part_kernel<<<grid, kSplitWarps * kWarpSize, 0, (cudaStream_t) stream>>>(
        logits, n, nullptr, 0, SamplerParams{}, k, blocks, (int2*) generic);
    check_launch("generic split test");
    sampler_split_part_kernel_plain<<<grid, kSplitWarps * kWarpSize, 0, (cudaStream_t) stream>>>(
        logits, n, k, blocks, (int2*) plain);
    check_launch("plain split test");
}
#endif

bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream) {
#if defined(__HIPCC__)
    (void) logits; (void) n_tokens; (void) n_vocab; (void) out; (void) stream;
    return false;
#else
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int st_ok = ok[dev].load(std::memory_order_acquire);
    if (st_ok == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        st_ok = runs ? 1 : 2;
        ok[dev].store(st_ok, std::memory_order_release);
    }
    if (st_ok != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_cluster_kernel, logits, n_vocab, out);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_tokens cluster launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

// The split backend indexes every row separately. Always reserve the
// same floor for a single row and a complete verify window: a grouped
// submission does not grow staging or change the fallback threshold.
static bool launch_split(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, void* stream, SampledPath path) {
    const int n_blocks = coupled_blocks(n_vocab);
    if (path != SampledPath::Split || n_blocks > kSplitMaxBlocks || n_tokens > kSplitMaxRows ||
        stream_capturing(stream)) return false;
    static_assert(kWindowMaxT <= kSlotRunMax && kSlotRunMax <= kSplitMaxRows);
    const size_t rows = (size_t) (n_tokens > kSlotRunMax ? n_tokens : kSlotRunMax);
    int2* scratch = split_scratch(stream, rows * n_blocks * kSelMax);
    if (!scratch) return false;
    const int k = sampled_k(p.top_k, n_vocab);
#if defined(STRATA_USE_HIP)
    bool plain_enabled = false;
    if (p.penalty_last_n <= 0 && !p.logit_bias) {
        const int plain_st = sampler_parse_env_tristate("STRATA_SAMPLER_PLAIN");
        plain_enabled = (plain_st >= 0) ? (plain_st == 1) : sampler_ple_roofline_enabled();
    }
    if (plain_enabled) {
        sampler_split_part_kernel_plain<<<dim3((unsigned) n_blocks, (unsigned) n_tokens), kSplitWarps * kWarpSize, 0,
                                          (cudaStream_t) stream>>>(logits, n_vocab, k, n_blocks, scratch);
    } else
#endif
    {
        sampler_split_part_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_tokens), kSplitWarps * kWarpSize, 0,
                                    (cudaStream_t) stream>>>(logits, n_vocab, history, history_len, p, k, n_blocks, scratch);
    }
    sampler_split_merge_kernel<<<(unsigned) n_tokens, kWarpSize, 0, (cudaStream_t) stream>>>(
        scratch, n_blocks, n_vocab, p, k, out);
    return true;
}

#if defined(STRATA_USE_HIP)
bool try_sample_slot_run(const float* logits, int rows, int vocab, const int* history, int stride,
                         const SamplerParams& params, int* out, void* stream) {
    if (!stream || rows < 2 || rows > kSlotRunMax || vocab <= 0 || params.greedy ||
        !(params.temperature > 0.0f) || !std::isfinite(params.temperature) ||
        (params.penalty_last_n > 0 && (!history || stride <= 0))) return false;
    SamplerParams p = params;
    p.gumbel = p.gumbel || gumbel_env();
    if (!launch_split(logits, rows, vocab, history, stride, p, out, stream, sampled_path())) return false;
    check_launch("sample_tokens");
    return true;
}
#endif

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p_in, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    SamplerParams p = p_in;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                               ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned) : 0;
    if (p.greedy || !(p.temperature > 0.0f) || !std::isfinite(p.temperature)) {
#if !defined(__HIPCC__)
        bool used_cluster = false;
        if (shmem == 0 && !p.logit_bias) {
            const int multi_st = sampler_parse_env_tristate("STRATA_ARGMAX_MULTI");
            const bool multi = (multi_st != 0);
            used_cluster = multi && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream);
        }
        if (!used_cluster) {
            sampler_greedy_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, p.penalty_last_n, out);
        }
#else
#if defined(STRATA_USE_HIP)
        if (!try_greedy_split(logits, n_tokens, n_vocab, p, out, stream))
#endif
        {
            sampler_greedy_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, p.penalty_last_n, out);
        }
#endif
    } else {
        if (!p.gumbel) p.gumbel = gumbel_env();
        const SampledPath path = sampled_path();
        if (path == SampledPath::Old) {
            sampler_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, n_tokens, history, history_len, p, out);
        } else if (!launch_split(logits, n_tokens, n_vocab, history, history_len, p, out, stream, path)) {
            if (sampler_ple_roofline_enabled() && path != SampledPath::OneBlock) {
                const bool use_nt = ((size_t) n_vocab * sizeof(float) >= 262144u);
                if (use_nt) {
                    sampler_wave32_singlepass_topk_kernel<true><<<(unsigned) n_tokens, kSpThreads, shmem, (cudaStream_t) stream>>>(
                        logits, n_vocab, history, history_len, p, out);
                } else {
                    sampler_wave32_singlepass_topk_kernel<false><<<(unsigned) n_tokens, kSpThreads, shmem, (cudaStream_t) stream>>>(
                        logits, n_vocab, history, history_len, p, out);
                }
            } else {
                sampler_one_block_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
                    logits, n_vocab, history, history_len, p, out);
            }
        }
    }
    check_launch("sample_tokens");
    if (stream == nullptr) {
        if (sampler_ple_roofline_enabled()) (void) cudaStreamSynchronize(nullptr);
        else (void) cudaDeviceSynchronize();
    }
}

size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0 || coupled_blocks(nv) > kSplitMaxBlocks) return 0;
    return (size_t) coupled_blocks(nv) * (size_t) kSelMax * sizeof(int2);
}

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream) {
    coupled_stage_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(mapped_params, mapped_hist, params, ring, cap,
                                                               gumbel_env() ? 1 : 0);
    check_launch("coupled_draft_stage");
}

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    launch_draft_penalize_and_split("coupled_draft_sample", logits, nv, id_to_sub, id_vocab, params, ring, cap, j,
                                    scratch, n_blocks, kpart, s);
    coupled_merge_kernel<<<1, kWarpSize, 0, s>>>((const int2*) scratch, n_blocks, nv, kpart, params, step_rec,
                                                 sub_to_id, ring, cap, j, out_id, out_prob);
    check_launch("coupled_draft merge");
}

template <bool Augmented>
static bool sample_tokens_spec_impl(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                                    const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                                    void* stream) {
    if constexpr (Augmented) {
        if (n_tokens < 1 || n_q < 0 || n_q > n_tokens || (n_q > 0 && qbuf == nullptr) ||
            (n_tokens > 1 && dtok == nullptr)) return false;
    }
    if (n_tokens <= 0 || n_vocab <= 0 || p.greedy || !(p.temperature > 0.0f) || !std::isfinite(p.temperature)) return false;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) return false;
    const int k = sampled_k(p.top_k, n_vocab);
    const int n_blocks = coupled_blocks(n_vocab);
    if (sampled_path() != SampledPath::Split || n_blocks > kSplitMaxBlocks || n_tokens > kSplitMaxRows ||
        stream_capturing(stream)) return false;
    int2* scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
    if (scratch == nullptr) return false;
    sampler_split_part_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_tokens), kSplitWarps * kWarpSize, 0,
                                (cudaStream_t) stream>>>(logits, n_vocab, history, history_len, p, k, n_blocks, scratch);
    spec_verify_merge_kernel<Augmented><<<(unsigned) n_tokens, kWarpSize, 0, (cudaStream_t) stream>>>(
        scratch, n_blocks, n_vocab, p, k, n_tokens, dtok, qbuf, n_q, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if constexpr (Augmented) return false;
        std::fprintf(stderr, "sample_tokens_spec launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t sync = sampler_ple_roofline_enabled()
                                     ? cudaStreamSynchronize(nullptr)
                                     : cudaDeviceSynchronize();
        if constexpr (Augmented) { if (sync != cudaSuccess) return false; }
    }
    return true;
}

bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream) {
    return sample_tokens_spec_impl<false>(logits, n_tokens, n_vocab, history, history_len, p, dtok, qbuf, n_q, out, stream);
}

bool sample_tokens_proposal(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                            const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                            void* stream) {
    return sample_tokens_spec_impl<true>(logits, n_tokens, n_vocab, history, history_len, p, dtok, qbuf, n_q, out, stream);
}

void spec_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                       const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                       void* scratch, int32_t* out_id, float* out_prob, int32_t* qrows, int gate_pick, float tscale,
                       void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    launch_draft_penalize_and_split("spec_draft_sample", logits, nv, id_to_sub, id_vocab, params, ring, cap, j,
                                    scratch, n_blocks, kpart, s);
    spec_draft_merge_kernel<<<1, kWarpSize, 0, s>>>((const int2*) scratch, n_blocks, nv, kpart, params, step_rec,
                                                    sub_to_id, ring, cap, j, out_id, out_prob,
                                                    qrows + (size_t) j * strata::core::kSpecQStride, gate_pick, tscale);
    check_launch("spec_draft merge");
}

}  // namespace strata::kernels
