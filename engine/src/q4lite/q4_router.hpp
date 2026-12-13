// src/q4lite/q4_router.hpp - see q4_router.cu
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

bool router_fused_ok(int E, int D, int top_k, int N);
bool router_fused_builds_dedup_plan(int N, int top_k);
// N = 1..4 tokens (ctr: N zeroed uint32): logits[E] = gate[E][D] . x, sg = sgw . x, idx / w = softmax -> top_k (lowest index on ties) -> renormalise when norm_topk.  ctr: one zeroed uint32, self-resetting.
// Optional dedup_plan: when non-null and N*top_k <= 40 on the batched path, builds the 16-byte-aligned Mix1DedupPlan in-place inside the last block.
void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan = nullptr);
void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan = nullptr);
// out_a = A . x, out_b = B . x for two fp32 [rows_each, D] matrices (one token).
void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s);

}  // namespace strata::q4lite::gpu
