// Copyright (c) 2026 pengin0503 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Pure-C ABI for heterogeneous RTX 3060 (sm_86) DFlash2 drafter engine
// (libstrata_cuda_dflash2_sm86.so), loaded via dlopen() from the HIP strata
// binary so HIP and CUDA headers/runtimes never collide.
//
// Memory-safety invariants (PCIe Gen3 x4 + ClosedRM 595.x):
//   - ZERO cudaHostRegisterMapped / zero-copy host-mapped GPU writes.
//   - Strictly cudaHostAlloc + cudaMemcpyAsync DMA for all H2D / D2H transfers.
//   - Pre-captured CUDA Graphs (n_new = 1..8) with dual-stream fork on sm_86.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StrataDf2CudaConfig {
    const char* df2p_path;
    int32_t device_id;      /* CUDA device ordinal (default 0 = RTX 3060) */
    int32_t max_drafts;     /* 1..7 (e.g. 5 for --spec 6) */
    int32_t enable_fork;    /* 1 = dual-stream context+block overlap on sm_86 */
    int32_t enable_causal;  /* 0 = non-causal default; 1 = causal */
} StrataDf2CudaConfig;

typedef struct StrataDf2CudaInfo {
    int32_t N;
    int32_t L;
    int32_t NH;
    int32_t NKV;
    int32_t HD;
    int32_t I;
    int32_t window;
    int32_t group;
    int32_t rank;
    int32_t mask_token;
    int64_t vocab;
    float theta;
    float eps;
    int32_t n_taps;
    int32_t taps[16];
    int32_t is_q4;
    int32_t pred_q4;
    uint64_t vram_bytes;
    char pack_tap[64];
    char pack_source[128];
    char device_name[128];
} StrataDf2CudaInfo;

typedef struct StrataDf2CudaStats {
    uint64_t vram_bytes;
    uint64_t draft_calls;
    uint64_t ctx_calls;
    uint64_t ctx_rows;
    double draft_total_ms;
    double ctx_total_ms;
    char device_name[128];
} StrataDf2CudaStats;

/* Optional receipt of the last collected draft, never capture/profile events.
 * Wire counts include packet padding. Old callers keep their exact stats ABI. */
typedef struct StrataDf2CudaExecution {
    uint64_t serial, graph_captures, h2d_bytes, d2h_bytes;
    int32_t device_id, n_new, n_drafts, layers, head_type, screened, bf16_ring;
    int32_t forked, block_arena, demand_graph, mask_prefix;
} StrataDf2CudaExecution;
int strata_df2_cuda_get_execution(void* handle,StrataDf2CudaExecution* out);

/* Load DF2P pack weights and allocate KV ring & workspace on RTX 3060. */
void* strata_df2_cuda_open(
    const StrataDf2CudaConfig* cfg,
    StrataDf2CudaInfo* out_info,
    char* err_buf,
    size_t err_cap);

/* Bind the pruned draft LM-head weights (copied once from host) and mask_token
 * FP32 embedding vector [N], then pre-capture CUDA Graphs for n_new = 1..8.
 * Supported head_type: 14 (Q6_K), 8 (Q8_0), 30 (BF16).
 * vocab_ids may be NULL if head covers full vocab [0..n_dvocab-1]. */
int strata_df2_cuda_bind_head(
    void* handle,
    int32_t head_type,
    const void* host_head_weights,
    int64_t n_dvocab,
    int64_t row_bytes,
    const int32_t* vocab_ids,
    const float* mask_emb_f32,
    uint64_t* out_vram_bytes,
    char* err_buf,
    size_t err_cap);

/* Update active max_drafts (1..7) and re-capture graphs if needed. */
int strata_df2_cuda_set_max_drafts(
    void* handle,
    int32_t max_drafts,
    char* err_buf,
    size_t err_cap);

/* Prefill / catch-up context update from host taps [n_rows][n_taps * N] FP32. */
int strata_df2_cuda_context(
    void* handle,
    const float* taps_host,
    int64_t n_rows,
    int64_t pos0,
    char* err_buf,
    size_t err_cap);

/* Asynchronous draft launch from host taps [n_new][n_taps * N] FP32 and host
 * anchor embedding [N] FP32. Copies into internal pinned buffers immediately so
 * caller buffers may be reused right after launch returns. */
int strata_df2_cuda_draft_launch(
    void* handle,
    const float* taps_host,
    int32_t n_new,
    int64_t pos0,
    int32_t anchor,
    const float* anchor_emb_f32,
    char* err_buf,
    size_t err_cap);

/* Synchronize pending draft launch and return ndraft token IDs and probs. */
int strata_df2_cuda_draft_finish(
    void* handle,
    int32_t* out_drafts,
    float* out_probs,
    char* err_buf,
    size_t err_cap);

/* Invalidate KV ring epoch (used on new request / rewind). */
int strata_df2_cuda_invalidate_ring(
    void* handle,
    char* err_buf,
    size_t err_cap);

/* Query runtime stats. */
int strata_df2_cuda_get_stats(
    void* handle,
    StrataDf2CudaStats* out_stats);

/* Standalone unit self-test for Q6_K packed head kernel vs CPU FP32 reference. */
int strata_df2_cuda_selftest_q6k_head(
    int32_t device_id,
    char* err_buf,
    size_t err_cap);

/* Print per-stage CUDA event breakdown (ms/round) for one ungraphed n_new draft. */
int strata_df2_cuda_profile_breakdown(
    void* handle,
    const float* taps_host,
    int32_t n_new,
    int64_t pos0,
    int32_t anchor,
    const float* anchor_emb_f32,
    int32_t iters);

/* Release all RTX 3060 VRAM, pinned buffers, streams, graphs, and handle. */
void strata_df2_cuda_close(void* handle);

#ifdef __cplusplus
}
#endif
