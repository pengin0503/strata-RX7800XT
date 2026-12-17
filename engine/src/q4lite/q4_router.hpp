// src/q4lite/q4_router.hpp - see q4_router.cu
#pragma once

#include <cstdint>

#if !defined(__has_include)
#include <cuda_runtime.h>
#define STRATA_Q4_ROUTER_HAS_RUNTIME 1
#elif __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_Q4_ROUTER_HAS_RUNTIME 1
#elif __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>
#define STRATA_Q4_ROUTER_HAS_RUNTIME 1
#else
#define STRATA_Q4_ROUTER_HAS_RUNTIME 0
#endif

namespace strata::q4lite::gpu {

inline constexpr int kRouterWaveSize = 32;
inline constexpr int kRouterMaxExperts = 512;
inline constexpr int kRouterMaxTopK = 16;
inline constexpr int kRouterMaxTokens = 16;
inline constexpr int kRouterDedupMaxSlots = 40;

inline constexpr bool router_fused_shape_ok(int E, int D, int top_k, int N) noexcept {
    return E > 0 && (E % 8) == 0 && E <= kRouterMaxExperts &&
           D > 0 && (D % 128) == 0 &&
           top_k > 0 && top_k <= kRouterMaxTopK &&
           N >= 1 && N <= kRouterMaxTokens;
}

inline constexpr int router_softmax_chunks(int E) noexcept {
    if (E <= 64) return 2;
    if (E <= 128) return 4;
    if (E <= 256) return 8;
    return 16;
}

bool router_fused_ok(int E, int D, int top_k, int N);
bool router_fused_builds_dedup_plan(int N, int top_k, int fast_router = -1, int router_n = -1);

#if STRATA_Q4_ROUTER_HAS_RUNTIME
// N = 1..16 tokens (ctr: N zeroed uint32): logits[E] = gate[E][D] . x, sg = sgw . x, idx / w = softmax -> top_k (lowest index on ties) -> renormalise when norm_topk.  ctr: one zeroed uint32, self-resetting.
// Supports E <= 512 (Wave32 in-register softmax + Top-K specialized for E <= 64, 128, 256, 512).
// Optional dedup_plan: when non-null and N*top_k <= 40 on the batched path, builds the 16-byte-aligned Mix1DedupPlan in-place inside the last block.
// Optional fast_router / router_n (-1 = read env, 0 = off, 1 = on) allow callers to hoist env lookups once per forward().
void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan = nullptr, int fast_router = -1, int router_n = -1);
void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan = nullptr, int fast_router = -1, int router_n = -1);
// out_a = A . x, out_b = B . x for two fp32 [rows_each, D] matrices (one token).
void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s, int fast_router = -1, int router_n = -1);
#endif

}  // namespace strata::q4lite::gpu
