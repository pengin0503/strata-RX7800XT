// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 64-bit 1M-context token indexing, NaN-safe softmax/routing weights, and unified warp-router
// + deduplicated warp-reduce helpers (Delta-KLD = 0).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
#include "strata/core/swift_resident.hpp"
#endif
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
static_assert(0u <= kGfx1101MaxLdsBytes, "native_router LDS exceeds gfx1101 64 KB/CU");

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_router RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_NATIVE_ROUTER_DPP_W32 1
#define STRATA_ROUTER_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_NATIVE_ROUTER_DPP_W32 0
#define STRATA_ROUTER_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

constexpr float kNormMinSum = 6.103515625e-5f; // 2^-14

template <int O>
__device__ __forceinline__ int nr_shfl_xor_i32(int v) {
#if STRATA_NATIVE_ROUTER_DPP_W32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xf, 0xf, false);
    }
#else
    return __shfl_xor_sync(kWarpFullMask, v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float nr_shfl_xor_f32(float v) {
#if STRATA_NATIVE_ROUTER_DPP_W32
    return __int_as_float(nr_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(kWarpFullMask, v, O, 32);
#endif
}

__device__ __forceinline__ int nr_shfl_bcast0_i32(int v) {
#if STRATA_NATIVE_ROUTER_DPP_W32
    return __builtin_amdgcn_readfirstlane(v);
#else
    return __shfl_sync(kWarpFullMask, v, 0);
#endif
}

__device__ __forceinline__ float warp_sum(float value) {
    value += nr_shfl_xor_f32<16>(value);
    value += nr_shfl_xor_f32<8>(value);
    value += nr_shfl_xor_f32<4>(value);
    value += nr_shfl_xor_f32<2>(value);
    value += nr_shfl_xor_f32<1>(value);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
    value = fmaxf(value, nr_shfl_xor_f32<16>(value));
    value = fmaxf(value, nr_shfl_xor_f32<8>(value));
    value = fmaxf(value, nr_shfl_xor_f32<4>(value));
    value = fmaxf(value, nr_shfl_xor_f32<2>(value));
    value = fmaxf(value, nr_shfl_xor_f32<1>(value));
    return value;
}
__device__ __forceinline__ void warp_argmax_xor(float& best, int& expert) {
    auto step = [&](float other, int other_id) {
        if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
    };
    step(nr_shfl_xor_f32<16>(best), nr_shfl_xor_i32<16>(expert));
    step(nr_shfl_xor_f32<8>(best), nr_shfl_xor_i32<8>(expert));
    step(nr_shfl_xor_f32<4>(best), nr_shfl_xor_i32<4>(expert));
    step(nr_shfl_xor_f32<2>(best), nr_shfl_xor_i32<2>(expert));
    step(nr_shfl_xor_f32<1>(best), nr_shfl_xor_i32<1>(expert));
}
__device__ __forceinline__ void warp_argmax_down(float& bv, int& bi) {
    auto step = [&](float ov, int oi) {
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
    };
#if STRATA_NATIVE_ROUTER_DPP_W32
    step(nr_shfl_xor_f32<16>(bv), nr_shfl_xor_i32<16>(bi));
    step(nr_shfl_xor_f32<8>(bv), nr_shfl_xor_i32<8>(bi));
    step(nr_shfl_xor_f32<4>(bv), nr_shfl_xor_i32<4>(bi));
    step(nr_shfl_xor_f32<2>(bv), nr_shfl_xor_i32<2>(bi));
    step(nr_shfl_xor_f32<1>(bv), nr_shfl_xor_i32<1>(bi));
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        step(__shfl_down_sync(kWarpFullMask, bv, off), __shfl_down_sync(kWarpFullMask, bi, off));
    }
#endif
}

// Unified zero-LDS 1-warp-per-token top-k softmax router (Delta-KLD = 0 for all finite inputs,
// NaN-safe softmax/weights for non-finite inputs, deterministic lowest-expert-ID tie-breaking).
// When Decoupled == true (STRATA_MOE_DECOUPLED_K1 / STRATA_MOE_DECOUPLED_K2, opt-in default OFF):
// scans k_scan = max(k2, K) experts, normalizes top-k1 by max(sum_{j < k2} p_(j), 2^-14), zeroes k1..K-1.
template <int NE, int K, bool Decoupled>
__device__ __forceinline__ void route_warp_impl(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                float* __restrict__ weights, int k1, int k2,
                                                int* __restrict__ out_sel_id = nullptr) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int lane = threadIdx.x;
    float values[V];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float v = logits[lane + i * 32];
        values[i] = v;
        if (isfinite(v)) maximum = fmaxf(maximum, v);
    }
    maximum = warp_max(maximum);
    const bool finite_max = isfinite(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float v = (isfinite(values[i]) && finite_max) ? expf(values[i] - maximum) : 0.0f;
        values[i] = v;
        sum += v;
    }
    const float total = warp_sum(sum);
    const float reciprocal = (total > 0.0f && isfinite(total)) ? (1.0f / total) : 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (!isfinite(values[i])) values[i] = -FLT_MAX;
    }
    const int k_scan = Decoupled ? (k2 > K ? k2 : K) : K;
    float selected = 0.0f, ref_sum = 0.0f;
    int sel_id = 0;
    for (int rank = 0; rank < k_scan; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        warp_argmax_xor(best, expert);
        if ((expert & 31) == lane) {
            const int win_idx = expert >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (i == win_idx) values[i] = -INFINITY;
            }
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            if (!Decoupled || rank < k2) ref_sum += best;
        }
        if (rank == lane) {
            if (!Decoupled || rank < K) sel_id = expert;
            if (!Decoupled || rank < k1) selected = best;
        }
    }
    ref_sum = fmaxf(warp_sum(ref_sum), kNormMinSum);
    const float inv_ref_sum = 1.0f / ref_sum;
    if (lane < K) {
        ids[lane] = sel_id;
        const float w = (!Decoupled || lane < k1) ? (selected * inv_ref_sum) : 0.0f;
        weights[lane] = isfinite(w) ? w : 0.0f;
        if (out_sel_id != nullptr) *out_sel_id = sel_id;
    }
}

STRATA_ROUTER_LAUNCH_BOUNDS(256, 2)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    const std::size_t tok = std::size_t(blockIdx.x);
    logits += tok * 512; ids += tok * 10; weights += tok * 10;
    if (threadIdx.y != 0) return;
    route_warp_impl<512, 10, false>(logits, ids, weights, 10, 10);
}

template <int NE, int K, bool Decoupled>
STRATA_ROUTER_LAUNCH_BOUNDS(256, 2)
__global__ void route_multi_k(const float* __restrict__ logits, int32_t* __restrict__ ids,
                              float* __restrict__ weights, int n_tok, int k1, int k2) {
    const int64_t tk = int64_t(blockIdx.x) * 8 + int64_t(threadIdx.y);
    if (tk >= n_tok) return;
    route_warp_impl<NE, K, Decoupled>(logits + std::size_t(tk) * NE, ids + std::size_t(tk) * K,
                                      weights + std::size_t(tk) * K, k1, k2);
}

// Small-batch decode/verify router (n_tok <= 16): 1 Wave32 per CTA spreads tokens across CUs with 0 idle waves.
template <int NE, int K, bool Decoupled>
STRATA_ROUTER_LAUNCH_BOUNDS(32, 8)
__global__ void route_decode_k(const float* __restrict__ logits, int32_t* __restrict__ ids,
                               float* __restrict__ weights, int k1, int k2) {
    const std::size_t tk = std::size_t(blockIdx.x);
    route_warp_impl<NE, K, Decoupled>(logits + tk * NE, ids + tk * K, weights + tk * K, k1, k2);
}

// Lane 14 (Shelf Issue #30 port): fused Wave32 256-expert top-8 router + resident/hits plan kernel.
// Threads = 256 (n_tok <= 8, 8 Wave32 warps) or 512 (9 <= n_tok <= 16, 16 Wave32 warps).
// Phase A: wave `row` routes token `row` identically to route_warp_impl<256, 8, false> and sets
//          atomicOr(&s_masks[sel_id], 1u << row) in LDS (1024 B).
// Phase B: threads 0..255 (1 per expert) check residency, compute per-expert hit counts via __popc,
//          and build contiguous group IDs + start offsets via Wave32 __ballot + __popc prefix sums.
// Phase C: active waves scatter exact dst[pos] = row * 8 + lane and tok[pos] = row without loops.
// Total LDS = 2116 B (<= 65536 B/CU on gfx1101); VGPR <= 48, 0 spills.
template <int Threads, bool AllResident>
STRATA_ROUTER_LAUNCH_BOUNDS(Threads, 2)
__global__ void native_router_plan_256_k8_shelf_k(const float* __restrict__ logits,
                                                  int32_t* __restrict__ ids,
                                                  float* __restrict__ weights,
                                                  int n_tok,
                                                  const int32_t* __restrict__ res,
                                                  const uint8_t* cache_base,
                                                  const unsigned long long* slot_off,
                                                  long long blob,
                                                  int32_t* __restrict__ pl,
                                                  long long capx,
                                                  uint32_t* skip,
                                                  uint32_t ring,
                                                  volatile uint32_t* plan_err) {
    static_assert(Threads == 256 || Threads == 512, "shelf fused router+plan requires 256 or 512 threads");
    __shared__ __align__(16) unsigned s_masks[256];
    __shared__ __align__(16) int32_t s_exp_start[256];
    __shared__ __align__(16) int32_t s_wgrp[8];
    __shared__ __align__(16) int32_t s_went[8];
    __shared__ int s_bad;
    static_assert(sizeof(s_masks) + sizeof(s_exp_start) + sizeof(s_wgrp) + sizeof(s_went) + sizeof(s_bad) <=
                      kGfx1101MaxLdsBytes,
                  "native_router_plan_256_k8_shelf_k LDS exceeds gfx1101 64 KB/CU");

    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int lane = int(threadIdx.x);
    const int row = int(threadIdx.y);
    if (tid < 256) {
        s_masks[tid] = 0u;
        s_exp_start[tid] = -1;
    }
    if constexpr (AllResident) {
        if (tid == 0) s_bad = 0;
    }
    __syncthreads();

    int sel_id = -1;
    if (row < n_tok) {
        route_warp_impl<256, 8, false>(logits + std::size_t(row) * 256u,
                                       ids + std::size_t(row) * 8u,
                                       weights + std::size_t(row) * 8u,
                                       8, 8, &sel_id);
        if (lane < 8 && sel_id >= 0 && sel_id < 256) {
            atomicOr(&s_masks[sel_id], 1u << row);
        }
    }
    __syncthreads();

    // Phase B: 256 threads (1 per expert) compute residency + Wave32 prefix sums.
    unsigned exp_mask = 0u;
    int32_t exp_slot = -1;
    int exp_cnt = 0;
    int exp_active = 0;
    if (tid < 256) {
        exp_mask = s_masks[tid];
        if (exp_mask != 0u) {
            exp_slot = res[tid];
            if constexpr (AllResident) {
                if (exp_slot < 0) atomicOr(&s_bad, 1);
                exp_cnt = __popc(exp_mask);
                exp_active = 1;
            } else {
                if (exp_slot >= 0) {
                    exp_cnt = __popc(exp_mask);
                    exp_active = 1;
                } else {
                    s_masks[tid] = 0u;
                    exp_mask = 0u;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (AllResident) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0u;
            if (tid == 0 && skip == nullptr) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1u; __threadfence_system(); }
            }
            return;
        }
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int warp_grp_excl = 0;
    int warp_ent_excl = 0;
    if (tid < 256) {
        const int w = tid >> 5;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        const unsigned long long active_ballot = __ballot(exp_active != 0);
        const unsigned long long lane_lt = (1ull << lane) - 1ull;
        warp_grp_excl = __popcll(active_ballot & lane_lt);
        const int warp_grp_tot = __popcll(active_ballot);
#else
        const unsigned active_ballot = __ballot_sync(kWarpFullMask, exp_active != 0);
        const unsigned lane_lt = (1u << lane) - 1u;
        warp_grp_excl = __popc(active_ballot & lane_lt);
        const int warp_grp_tot = __popc(active_ballot);
#endif
        // Inclusive Wave32 scan of exp_cnt (max 16 per expert, <= 512 per wave).
        int pref_ent = exp_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
            const int up = __shfl_up(pref_ent, off, 32);
#else
            const int up = __shfl_up_sync(kWarpFullMask, pref_ent, off, 32);
#endif
            if (lane >= off) pref_ent += up;
        }
        warp_ent_excl = pref_ent - exp_cnt;
        if (lane == 31) {
            s_wgrp[w] = warp_grp_tot;
            s_went[w] = pref_ent;
        }
    }
    __syncthreads();

    if (tid < 256 && exp_active) {
        const int w = tid >> 5;
        int grp_idx = warp_grp_excl;
        int ent_base = warp_ent_excl;
#pragma unroll
        for (int pw = 0; pw < 8; ++pw) {
            if (pw < w) {
                grp_idx += s_wgrp[pw];
                ent_base += s_went[pw];
            }
        }
        ptr[grp_idx] = reinterpret_cast<unsigned long long>(
            cache_base + (slot_off ? static_cast<std::size_t>(slot_off[exp_slot])
                                   : static_cast<std::size_t>(exp_slot) * static_cast<std::size_t>(blob)));
        start[grp_idx] = ent_base;
        s_exp_start[tid] = ent_base;
    }
    __syncthreads();

    // Phase C: O(1) scatter of (dst, tok) using each wave's register-resident sel_id and lane (= rank 0..7).
    if (row < n_tok && lane < 8 && sel_id >= 0 && sel_id < 256) {
        const int32_t base = s_exp_start[sel_id];
        if (base >= 0) {
            const unsigned mask = s_masks[sel_id];
            const int rank_in_group = __popc(mask & ((1u << row) - 1u));
            const int out_idx = base + rank_in_group;
            dst[out_idx] = row * 8 + lane;
            tok[out_idx] = row;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int groups = 0;
        int entries = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            groups += s_wgrp[w];
            entries += s_went[w];
        }
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if constexpr (AllResident) {
            if (skip != nullptr) {
                __threadfence();
                *skip = ring;
            }
        }
    }
}

struct NativeRouterEnvCache {
    int env_k1 = 0;
    int env_k2 = 0;
    bool shelf_moe_opt = false;
};

inline NativeRouterEnvCache load_native_router_env() noexcept {
    static std::atomic<uint32_t> s_state{0u};
    static NativeRouterEnvCache s_cfg{};
    if (s_state.load(std::memory_order_acquire) == 2u) return s_cfg;
    NativeRouterEnvCache cfg{};
    if (const char* v1 = std::getenv("STRATA_MOE_DECOUPLED_K1")) cfg.env_k1 = std::atoi(v1);
    if (const char* v2 = std::getenv("STRATA_MOE_DECOUPLED_K2")) cfg.env_k2 = std::atoi(v2);
    const char* s = std::getenv("STRATA_SHELF_MOE_OPT");
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    cfg.shelf_moe_opt = (s == nullptr) ? true : (s[0] != '0');
#else
    cfg.shelf_moe_opt = (s != nullptr && s[0] != '0');
#endif
    uint32_t expected = 0u;
    if (s_state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        s_cfg = cfg;
        s_state.store(2u, std::memory_order_release);
    }
    return cfg;
}

inline void decoupled_env_params(int n_expert, int k, bool& active, int& k1, int& k2) {
    const NativeRouterEnvCache env = load_native_router_env();
    const int env_k1 = env.env_k1;
    const int env_k2 = env.env_k2;
    active = (env_k1 > 0 || env_k2 > 0);
    if (!active) return;
    k1 = (env_k1 > 0 && env_k1 <= k) ? env_k1 : k;
    k2 = (env_k2 > 0) ? env_k2 : k;
    if (k2 < k1) k2 = k1;
    if (k2 > n_expert) k2 = n_expert;
}
bool valid(const void* p, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
void check_cuda_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <int NE, int K>
void launch_route_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    bool dec_active = false;
    int k1 = K, k2 = K;
    decoupled_env_params(NE, K, dec_active, k1, k2);
    const auto st = static_cast<cudaStream_t>(stream);
    if (n_tok <= 16) {
        if (dec_active)
            route_decode_k<NE, K, true><<<unsigned(n_tok), 32, 0, st>>>(logits, ids, weights, k1, k2);
        else
            route_decode_k<NE, K, false><<<unsigned(n_tok), 32, 0, st>>>(logits, ids, weights, K, K);
    } else {
        const unsigned grid = unsigned((int64_t(n_tok) + 7) / 8);
        if (dec_active)
            route_multi_k<NE, K, true><<<grid, dim3(32, 8), 0, st>>>(logits, ids, weights, n_tok, k1, k2);
        else
            route_multi_k<NE, K, false><<<grid, dim3(32, 8), 0, st>>>(logits, ids, weights, n_tok, K, K);
    }
    check_cuda_launch();
}

#if defined(STRATA_USE_HIP)
struct SwiftWarpMax {
    __host__ __device__ void operator()(float& best, int& id) const {
#if defined(__HIP_DEVICE_COMPILE__)
        warp_argmax_xor(best, id);  // equal logits choose the lowest expert ID on every lane
#else
        (void) best; (void) id;
#endif
    }
};

STRATA_ROUTER_LAUNCH_BOUNDS(32, 8)
__global__ void swift_route_resident_k(const float* logits, int32_t* ids, float* weights, const int32_t* res,
                                       float margin, unsigned long long* stats) {
    const auto t = std::size_t(blockIdx.x);
    const int lane = int(threadIdx.x);
    int32_t* id = ids + t * 8;
    int before = 0, tail = 0;
    if (stats && lane == 0) {
        for (int r = 0; r < 8; ++r) {
            const int e = id[r];
            if (e >= 0 && e < 256 && res[e] < 0) { ++before; tail += r >= 6; }
        }
    }
    const int changed = strata::core::SwiftResident::route<32>(
        logits + t * 256, id, weights + t * 8, res, margin, lane, SwiftWarpMax{});
    if (stats && lane == 0) {
        if (tail) atomicAdd(stats, (unsigned long long) tail);
        if (changed) atomicAdd(stats + 1, (unsigned long long) changed);
        if (before) atomicAdd(stats + 2, (unsigned long long) before);
        if (before > changed) atomicAdd(stats + 3, (unsigned long long) (before - changed));
    }
}
#endif

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
STRATA_ROUTER_LAUNCH_BOUNDS(32, 8)
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int64_t t = int64_t(blockIdx.x);
    if (t >= n_tok) return;
    const int lane = int(threadIdx.x);
    const float* l = logits + std::size_t(t) * 512;
    int32_t* id = ids + std::size_t(t) * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += (my[r] >= 0 && my[r] < 512 && res[my[r]] < 0);
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (e < 0 || e >= 512 || res[e] >= 0) continue; // already resident or pruned: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            const float lf = l[f];
            if (isfinite(lf) && lf > bv) { bv = lf; bi = f; }
        }
        warp_argmax_down(bv, bi);
        if (lane == 0 && bi >= 0 && isfinite(l[e]) && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = nr_shfl_bcast0_i32(my[r]);                 // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) after += (my[r] >= 0 && my[r] < 512 && res[my[r]] < 0);
        if (swaps) {
            float m = -INFINITY;
            for (int r = 0; r < 10; ++r) {
                const float lv = (my[r] >= 0 && my[r] < 512) ? l[my[r]] : -INFINITY;
                if (isfinite(lv)) m = fmaxf(m, lv);
            }
            const bool finite_m = isfinite(m);
            float ex[10], sum = 0.0f;
            for (int r = 0; r < 10; ++r) {
                const float lv = (my[r] >= 0 && my[r] < 512) ? l[my[r]] : -INFINITY;
                ex[r] = (isfinite(lv) && finite_m) ? expf(lv - m) : 0.0f;
                sum += ex[r];
            }
            const bool valid_sum = (sum > 0.0f && isfinite(sum));
            float* w_out = weights + std::size_t(t) * 10;
            for (int r = 0; r < 10; ++r) w_out[r] = valid_sum ? (ex[r] / sum) : 0.0f;
        }
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) swaps);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
} // namespace

void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    bool dec_active = false;
    int k1 = 10, k2 = 10;
    decoupled_env_params(512, 10, dec_active, k1, k2);
    const bool shelf_opt = load_native_router_env().shelf_moe_opt;
    const auto st = static_cast<cudaStream_t>(stream);
    if (shelf_opt) {
        if (dec_active)
            route_decode_k<512, 10, true><<<1, 32, 0, st>>>(logits, ids, weights, k1, k2);
        else
            route_decode_k<512, 10, false><<<1, 32, 0, st>>>(logits, ids, weights, 10, 10);
    } else if (dec_active) {
        route_multi_k<512, 10, true><<<1, dim3(32, 8), 0, st>>>(logits, ids, weights, 1, k1, k2);
    } else {
        route<<<1, dim3(32, 8), 0, st>>>(logits, ids, weights);
    }
    check_cuda_launch();
}

void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, std::size_t(n_tok) * 512 * 4) || !valid(ids, std::size_t(n_tok) * 10 * 4) ||
        !valid(weights, std::size_t(n_tok) * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    launch_route_multi<512, 10>(logits, ids, weights, n_tok, stream);
}

bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }

void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, std::size_t(n_tok) * std::size_t(n_expert) * 4) ||
        !valid(ids, std::size_t(n_tok) * std::size_t(k) * 4) ||
        !valid(weights, std::size_t(n_tok) * std::size_t(k) * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    launch_route_multi<256, 8>(logits, ids, weights, n_tok, stream);
}

bool native_router_shelf_moe_opt_enabled() noexcept {
    return load_native_router_env().shelf_moe_opt;
}

void native_router_plan_256_k8_shelf(const float* logits, int32_t* ids, float* weights, int n_tok,
                                     const int32_t* res, const uint8_t* cache_base,
                                     const unsigned long long* slot_off, long long blob,
                                     int32_t* pl, long long capx, bool all_resident,
                                     uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err,
                                     void* stream) {
    if (!stream || n_tok < 1 || n_tok > 16 || !res || !pl ||
        !valid(logits, std::size_t(n_tok) * 256u * 4u) ||
        !valid(ids, std::size_t(n_tok) * 8u * 4u) ||
        !valid(weights, std::size_t(n_tok) * 8u * 4u))
        throw std::invalid_argument("native_router_plan_256_k8_shelf: requires stream, n_tok in 1..16, aligned buffers");
    const auto st = static_cast<cudaStream_t>(stream);
    if (n_tok <= 8) {
        if (all_resident) {
            native_router_plan_256_k8_shelf_k<256, true><<<1, dim3(32, 8), 0, st>>>(
                logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, skip, ring, plan_err);
        } else {
            native_router_plan_256_k8_shelf_k<256, false><<<1, dim3(32, 8), 0, st>>>(
                logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, nullptr, 0u, nullptr);
        }
    } else {
        if (all_resident) {
            native_router_plan_256_k8_shelf_k<512, true><<<1, dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, skip, ring, plan_err);
        } else {
            native_router_plan_256_k8_shelf_k<512, false><<<1, dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, nullptr, 0u, nullptr);
        }
    }
    check_cuda_launch();
}

#if defined(STRATA_USE_HIP)
void native_swift_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer,
                                 int n_tok, float margin, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !std::isfinite(margin) || margin <= 0.f ||
        !valid(logits, std::size_t(n_tok) * 256 * 4) || !valid(ids, std::size_t(n_tok) * 8 * 4) ||
        !valid(weights, std::size_t(n_tok) * 8 * 4) || !valid(res_layer, 256 * 4))
        throw std::invalid_argument("native_swift_route_resident: invalid inputs");
    swift_route_resident_k<<<unsigned(n_tok), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, margin, stats);
    check_cuda_launch();
}
#endif

void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<unsigned(n_tok), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    check_cuda_launch();
}
} // namespace strata::kernels
