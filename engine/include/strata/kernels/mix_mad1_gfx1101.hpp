// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/kernels/mix_mad1_gfx1101.hpp
// Opt-in RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1:
// - FWHT128 vector transform
// - mix.mad1 (u2/u3/u4/u5, L=12, run_rows=256) dense & expert GEMV
// - Batched top-K heterogeneous-bitwidth MoE (gate_up -> fused SwiGLU+FWHT128 -> weighted down)
// - i8 + BF16 Group128 GEMV (lm_head.weight 248320 x 2048)
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Device-side descriptor for one MIX1 v1 mix.mad1 expert matrix (RowF32 scale).
struct Mix1ExpertDesc {
    const uint8_t* codes;  // device pointer to packed uB codes [N, K]
    const float* scale;    // device pointer to float32 row scales [N]
    int32_t bits;          // 2, 3, or 4
    int32_t pad;
};

/// Unnormalized 128-point Fast Walsh-Hadamard Transform on a vector x[K] (K % 128 == 0).
void mix_fwht128_f32(const float* d_x, float* d_x_rot, int K, void* stream);

/// Streaming sub-run parallel Wave32 GEMV for MIX1 v1 mix.mad1 (run_rows=256, L=12, g=1).
void mix_mad1_gemv_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Batched top-K MoE layer for MIX1 v1 (handles mixed u2/u3/u4 experts in one launch per phase):
/// 1) d_x_rot[n_embd] = fwht128(d_x)
/// 2) d_gu[top_k, 2*n_ff] = gate_up(d_x_rot) for d_top_ids[0..top_k-1]
/// 3) d_h_rot[top_k, n_ff] = fwht128(silu(gate) * up)
/// 4) d_out[n_embd] = sum_{s=0..top_k-1} d_top_weights[s] * down(d_h_rot[s])
/// Scratch requirements:
///   d_x_rot : n_embd floats
///   d_gu    : top_k * 2 * n_ff floats
///   d_h_rot : top_k * n_ff floats
void mix_mad1_moe_topk_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Wave32 HIP GEMV for MIX1 v1 i8 + BF16 Group128 scale (e.g., lm_head.weight 248320 x 2048).
void mix_i8_bf16g_gemv_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Wave32 HIP GEMV for MIX1 v1 plain BF16 matrices (HC down/up/inject, indexer, PLE).
/// Supports arbitrary N >= 1 and K divisible by 4.
void mix_bf16_gemv_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
void mix_swiglu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n,
    void* stream);

/// Wave 8B: Fused SwiGLU + FWHT128 for batched shared expert [T, K] (K % 128 == 0).
void mix_swiglu_fwht128_batch_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out_rot,
    int T,
    int K,
    void* stream);

/// Wave 9A: Fused SwiGLU + FWHT128 directly to FP16 [T, K] for prefill shared expert.
void mix_swiglu_fwht128_batch_f16(
    const float* d_gate,
    const float* d_up,
    uint16_t* d_out_rot_f16,
    int T,
    int K,
    void* stream);

/// Wave 9A: Fused FWHT128 + FP16 conversion (optionally also writing FP32 d_x_rot if non-null).
void mix_fwht128_batch_to_f16(
    const float* d_x,
    float* d_x_rot_f32,
    uint16_t* d_x_rot_f16,
    int T,
    int K,
    void* stream);

/// Wave 9A: Fused gather_rows + FP32->FP16 for MoE prefill input (eliminates p_moe_in FP32 round-trip).
void mix_gather_rows_f32_to_f16(
    const float* d_src,
    const int* d_idx,
    uint16_t* d_dst_f16,
    int M,
    int D,
    void* stream);

/// Wave 8B: Fused GDN (a, b) FP32 GEMV + softplus/sigmoid gate/beta computation (-30 dispatches/round).
void mix_gdn_ab_gates_batch_f32(
    const float* d_w_a,
    const float* d_w_b,
    const float* d_x,
    const float* d_dt_bias,
    const float* d_ssm_a,
    float* d_gate,
    float* d_beta,
    int T,
    int hv,
    int K,
    void* stream);

/// Fused routed + gated shared expert merge directly into HC residual streams:
/// h[c*D + d] += (routed[d] + sigmoid(sg[0]) * shared[d]) * 2 * sigmoid(raw[c] / hc).
void mix_moe_add_shared_hc_inject_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int hc,
    int D,
    void* stream);

/// Fused HC down (BF16 [hc_rank, hc*D]) + silu(t / hc) + optional inject (BF16 [hc, hc*D])
/// in a single Wave32 kernel launch using 128-bit uint4 BF16 loads.
void mix_hc_down_inject_bf16_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int hc_rank,
    int hc,
    int D,
    void* stream);

/// Fused HC up (BF16 [hc*D, hc_rank]) + hc_mix (mean_c sigmoid(u[c,d]) * hn[c,d])
/// with LDS-cached t[hc_rank] and single 128-bit uint4 BF16 load per lane (hc_rank == 256).
void mix_hc_up_mix_bf16_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int hc,
    int D,
    int hc_rank,
    void* stream);

// ---- Batched T-token (T = 1..4) kernels for MTP speculative verify windows ----
// All batched inputs/outputs are row-major [T, dim]. When T == 1, they delegate to the 1-token kernels.

void mix_fwht128_batch_f32(const float* d_x, float* d_x_rot, int T, int K, void* stream);

void mix_mad1_gemv_batch_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int T,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

// Bit-exact fused 2-matrix and 3-matrix batched GEMV sharing x_rot [T, K].
// Eliminates per-projection launch gaps and 64-block tail waste on 60-CU gfx1101 (Delta-KLD = 0.000).
void mix_mad1_gemv_pair_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream);

void mix_mad1_gemv_triple_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const uint8_t* d_codes2, const void* d_scale2, float* d_y2, int N2,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream);

void mix_mad1_moe_topk_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

void mix_i8_bf16g_gemv_batch_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream);

void mix_bf16_gemv_batch_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream);

// Model- & quant-agnostic multi-output BF16 GEMV sharing input d_x[T, K] in a single launch.
void mix_bf16_gemv_triple_batch_f32(
    const uint16_t* d_w0, int N0, float* d_y0,
    const uint16_t* d_w1, int N1, float* d_y1,
    const uint16_t* d_w2, int N2, float* d_y2,
    const float* d_x,
    int T,
    int K,
    void* stream);

void mix_bf16_gemv_quad_batch_f32(
    const uint16_t* d_w0, int N0, float* d_y0,
    const uint16_t* d_w1, int N1, float* d_y1,
    const uint16_t* d_w2, int N2, float* d_y2,
    const uint16_t* d_w3, int N3, float* d_y3,
    const float* d_x,
    int T,
    int K,
    void* stream);

void mix_hc_down_inject_bf16_batch_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int T,
    int hc_rank,
    int hc,
    int D,
    void* stream);

void mix_hc_up_mix_bf16_batch_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int T,
    int hc,
    int D,
    int hc_rank,
    void* stream);

void mix_moe_add_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int hc,
    int D,
    void* stream);

/// One deduplicated expert group (16 bytes, single 128-bit load/store; supports T <= 5).
struct alignas(16) Mix1DedupGroup {
    int32_t eid;
    uint8_t count;
    uint8_t pad;
    uint8_t slots[5];
    uint8_t toks[5];
};

/// Device-side plan for deduplicated batched MoE across T <= 5 tokens (M = T * top_k <= 40).
struct Mix1DedupPlan {
    Mix1DedupGroup groups[40];
};

/// Deduplicated batched top-K MoE for T = 2..4 (M = T * top_k <= 32):
/// Deduplicates experts shared across verify tokens so each unique expert's gate_up and down
/// weights are loaded and decoded ONCE, writing per-slot down outputs to d_down_tmp[M, n_embd].
/// Follow with mix_moe_combine_shared_hc_inject_batch_f32 for bit-exact weighted sum + HC inject.
void mix_mad1_moe_topk_dedup_gate_up_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

void mix_mad1_moe_topk_dedup_down_batch_f32(
    const Mix1ExpertDesc* d_down_table,
    const float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    const Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

void mix_mad1_moe_topk_dedup_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Fused per-slot weighted MoE combine (bit-exact order 0..top_k-1) + gated shared + HC inject.
void mix_moe_combine_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_down_tmp,
    const float* d_top_weights,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int top_k,
    int hc,
    int D,
    void* stream);

/// Quantize i8+BF16-Group128 matrix [N, K] on GPU into 4-bit symmetric Group128 [N, K/2] + BF16 scale [N, K/128]
/// for fast MTP speculative draft lm_head (target verification still uses full i8 lm_head -> exact match).
void mix_quantize_i8_to_q4_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N,
    int K,
    void* stream);

/// Wave32 HIP GEMV for 4-bit symmetric Group128 matrix [N, K] (2x lower bandwidth for MTP draft lm_head).
void mix_q4_bf16g_gemv_f32(
    const uint8_t* d_q4_codes,
    const uint16_t* d_q4_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Zero-copy GDN gates helper for strata-mix verify window:
/// gate = ssm_a * softplus(a + dt_bias), beta = sigmoid(b).
void mix_gdn_gates_f32(
    const float* d_a,
    const float* d_b,
    const float* d_dt_bias,
    const float* d_ssm_a,
    float* d_gate,
    float* d_beta,
    int hv,
    int T,
    void* stream);

/// Dequantize a MIX1 v1 mix.mad1 matrix [N, K] (u2/u3/u4/u5) into row-major FP16 [N, K] for RDNA3 WMMA GEMM.
void mix_mad1_dequant_to_f16_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    uint16_t* d_w_f16,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Convert float32 buffer [n] to FP16 [n] (round-to-nearest-even).
void mix_f32_to_f16_f32(const float* d_in, uint16_t* d_out, int n, void* stream);

/// Native RDNA 3 (gfx1101) WMMA FP16->FP32 GEMM: Y[M, N] = X[M, K] * W[N, K]^T (all row-major, N%64==0, K%32==0).
/// Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 directly (avoids rocBLAS non-WMMA fallback on gfx1101).
void mix_f16_wmma_gemm_f32(
    const uint16_t* d_x_f16,
    const uint16_t* d_w_f16,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream);

/// Convert BF16 buffer [n] to FP16 [n] for WMMA GEMM.
void mix_bf16_to_f16_f32(const uint16_t* d_in, uint16_t* d_out, int n, void* stream);

/// Load-balanced 4-token task descriptor for batched prefill MoE (zero hot-expert stragglers).
struct alignas(8) Mix1PrefillTask {
    uint16_t expert;
    uint16_t count;    // 1..4
    int32_t offset;    // start slot in gathered [M_slots, dim]
};

/// Gather rows from src[*, dim] into dst[count, dim] using device indices d_idx[count].
void mix_gather_rows_f32(const float* d_src, const int32_t* d_idx, float* d_dst, int count, int dim, void* stream);

/// Scatter-add weighted expert outputs dst[d_tok[i], dim] += d_w[i] * src[i, dim] (for batched prefill MoE).
void mix_scatter_add_weighted_f32(
    const float* d_src,
    const int32_t* d_tok_idx,
    const float* d_weights,
    float* d_dst,
    int count,
    int dim,
    void* stream);

/// Fused SwiGLU + FWHT128 on [count, 2*n_ff] -> [count, n_ff] (for batched prefill MoE).
void mix_moe_swiglu_fwht128_batch_f32(const float* d_gu, float* d_h_rot, int count, int n_ff, void* stream);

/// Indexed Q4 quantization for FR-Spec 48K (49,152 rows = 49.5 MiB < 64 MiB MALL):
/// Quantizes rows d_row_ids[0..N_sub-1] of i8+BF16-Group128 [N_full, K] into compact Q4 [N_sub, K/2].
void mix_quantize_i8_to_q4_indexed_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    const int32_t* d_row_ids,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N_sub,
    int K,
    void* stream);

/// Remap a single device argmax index in [0..N_sub-1] back to the full vocabulary ID via d_row_ids.
void mix_remap_token_id_f32(int32_t* d_arg, const int32_t* d_row_ids, int N_sub, void* stream);

/// Broadcast add for MTP: R[t][c][d] = h2[t][c][d] + e2[t][d] (128-bit float4 I/O).
void mix_add_bcast_f32(
    const float* d_h2,
    const float* d_e2,
    float* d_R,
    int T,
    int hc,
    int D,
    void* stream);

/// GPU FP16 rank-R lm_head LoRA add (single-token or batched T <= 4, R <= 64):
///   z[t, r] = dot(A_f16[r, :], x[t, :])
///   logits[t, v] += eff_scale * dot(B_f16[v, :], z[t, :])
/// Reads B_f16 once across all T tokens in the batch.
void mix_lm_head_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_logits,
    int T,
    int V,
    int R,
    int D,
    float eff_scale,
    void* stream);

/// Gather FP16 rows dst[i, 0..cols-1] = src[d_ids[i], 0..cols-1] (for FR-Spec 48K LoRA B slice).
void mix_gather_f16_rows_f32(
    const uint16_t* d_src,
    const int32_t* d_ids,
    uint16_t* d_dst,
    int n_rows,
    int cols,
    void* stream);

/// Small-N BF16 GEMM (N <= 16, e.g., hc.inject N=4, K=8192) to avoid slow rocBLAS fallback in prefill.
void mix_bf16_gemm_small_n_f32(
    const uint16_t* d_w_bf16,
    const float* d_x_f32,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream);

/// Single-launch Fused MAD1-dequant-to-LDS + RDNA3 WMMA FP16 Grouped MoE Prefill:
/// Replaces all per-expert dequant + WMMA + scalar task launches with 1 kernel launch per layer.
/// Each Mix1PrefillTask has count in 1..16 (exact BM=16 WMMA tile).
void mix_mad1_moe_prefill_wmma_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// BM=64 variant of fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE Prefill (cuts weight dequant 2x for cnt > 32).
void mix_mad1_moe_prefill_wmma_bm64_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Fused MoE SwiGLU + FWHT128 + FP16 output (eliminates p_hrot f32 write + f32_to_f16 read in prefill).
void mix_moe_swiglu_fwht128_batch_f16(
    const float* d_gu,
    uint16_t* d_h_rot_f16,
    int count,
    int n_ff,
    void* stream);

/// Prefill router post-pass after WMMA logits[N, E]: softmax + top-K (normalized) + shared gate sigmoid(dot(sgw, x)).
void mix_router_topk_sg_f32(
    const float* d_logits,
    const float* d_x,
    const float* d_sgw,
    float* d_sg,
    int32_t* d_idx,
    float* d_w,
    int N,
    int E,
    int D,
    int top_k,
    bool norm_topk,
    void* stream);

/// Multi-layer GPU FP16 dense LoRA add (handles arbitrary rank R <= 512, T <= 5):
///   z[t, r] = dot(A_f16[r, :], x[t, :])
///   y[t, n] += scale * dot(B_f16[n, :], z[t, :])
void mix_dense_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_y,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream);

/// Fused MoE rank-2 GPU FP16 LoRA down add directly into d_down_tmp[T * top_k, D]:
/// Computes silu(gate)*up on the fly from d_gu[slot, 2*n_ff], projects via A[e, 2, n_ff] & B[e, D, 2].
void mix_moe_lora_down_r2_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    float scale,
    void* stream);

/// Paired GPU FP16 dense LoRA add sharing a single A projection (handles arbitrary rank R, T <= 5 fast-path):
///   z[t, r]    = dot(A_f16[r, :], x[t, :])          (computed ONCE)
///   out1[t, n] += scale1 * dot(B1_f16[n, :], z[t, :])
///   out2[t, n] += scale2 * dot(B2_f16[n, :], z[t, :])
void mix_dense_lora_pair_shared_a_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B1_f16,
    const uint16_t* d_B2_f16,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream);

/// General-rank (1 <= R <= 64) fused MoE GPU FP16 LoRA down add directly into d_down_tmp[T * top_k, D]:
/// Supports both dedup decode and prefill layouts; fast-paths R == 2 to mix_moe_lora_down_r2_add_f16_f32.
void mix_moe_lora_down_general_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream);

/// Fused HC RMSNorm writing both FP32 (for hc_mix/inject) and FP16 (for hc.down WMMA) in one pass.
void mix_hc_norm_f32_f16(
    const float* d_h,
    const float* d_w,
    int N,
    int hc,
    int D,
    float eps,
    float* d_hn_f32,
    uint16_t* d_hn_f16,
    void* stream);

/// Fused HC down activation (silu(t / hc)) writing directly to FP16 for hc.up WMMA.
void mix_hc_down_act_f16(
    const float* d_t,
    uint16_t* d_t_f16,
    int N,
    int rank,
    int hc,
    void* stream);

/// Zero-atomic fused prefill MoE combine + shared MLP + HC inject (replaces memset + atomic scatter_add + moe_add_shared_hc_inject).
/// d_tok_slots[n * top_k] holds the grouped row index in d_dn_out for each (tok, k); d_rw[n * top_k] holds the top-K routing weight.
void mix_pf_moe_combine_hc_inject_f32(
    float* d_h,
    const float* d_dn_out,
    const int32_t* d_tok_slots,
    const float* d_rw,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int n,
    int top_k,
    int hc,
    int D,
    void* stream);


/// Maximum number of LoRA adapter slots fused into a single batch GEMV kernel launch.
constexpr int kMixLoraBatchMaxSlots = 16;

/// Per-slot descriptor for fused multi-LoRA batch GEMV (2D dense or 3D MoE).
/// - 2D dense: A_f16 [rank, K_in], B_f16 [N_out, rank], n_exp = 0 (unused).
/// - 3D MoE:   A_f16 [n_exp, rank, K_in], B_f16 [n_exp, N_out, rank], n_exp > 0.
struct StrataMixLoraSlotArg {
    const uint16_t* A_f16;
    const uint16_t* B_f16;
    int rank;
    float eff_scale;
    int n_exp;
};

/// Fused Multi-LoRA Batch 2D Dense GEMV (up to 16 slots in one kernel launch):
/// Loads each K-tile of x[t, :] into __shared__ LDS once per block, skips slots with
/// eff_scale == 0.0f, computes z_i = A_i @ x in FP32, and accumulates
///   y[t, n] += sum_i (eff_scale_i * dot(B_i[n, :], z_i))
/// in FP32 before a single write-back to d_y.
void launch_mix_lora_batch_2d_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream);

/// Per-slot descriptor for fused multi-LoRA Q8_0 batch GEMV (2D dense or 3D MoE).
/// - 2D dense: A_q8 [rank, K_in] Q8_0, B_q8 [N_out, rank] Q8_0, n_exp = 0 (unused).
/// - 3D MoE:   A_q8 [n_exp, rank, K_in] Q8_0, B_q8 [n_exp, N_out, rank] Q8_0, n_exp > 0.
struct StrataMixLoraQ8SlotArg {
    const void* A_q8;  // raw Q8_0 bytes [rank, ceil(K_in/32) * 34]
    const void* B_q8;  // raw Q8_0 bytes [N_out, ceil(rank/32) * 34]
    int rank;
    float eff_scale;
    int n_exp;
};

/// Fused Multi-LoRA Batch 2D Dense Q8_0 GEMV (up to 16 slots in one kernel launch):
/// Loads each K-tile of x[t, :] into __shared__ LDS once per block, skips slots with
/// eff_scale == 0.0f, computes z_i = A_i_q8 @ x in FP32, and accumulates
///   y[t, n] += sum_i (eff_scale_i * dot(B_i_q8[n, :], z_i))
/// in FP32 before a single write-back to d_y.
void launch_mix_lora_batch_2d_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream);

/// Fused Multi-LoRA Batch 3D MoE GEMV (up to 16 slots in one kernel launch):
/// For each active expert slot s in [0, T * top_k) with expert id e = d_top_ids[s]:
/// Loads each K-tile of x into __shared__ LDS once per block, skips slots with
/// eff_scale == 0.0f (or e >= n_exp), computes z_i = A_i[e] @ x in FP32, and accumulates
///   y[s, n] += sum_i (eff_scale_i * dot(B_i[e, n, :], z_i))
/// in FP32 before a single write-back to d_y.
/// When broadcast_x is false (default), d_x has shape [T * top_k, K_in];
/// when broadcast_x is true, d_x has shape [T, K_in] and is broadcast across top_k.
void launch_mix_lora_batch_3d_moe_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x = false);

/// Fused Multi-LoRA Batch 3D MoE Native Q8_0 GEMV (up to 16 slots in one kernel launch):
/// For each active expert slot s in [0, T * top_k) with expert id e = d_top_ids[s]:
/// Loads each K-tile of x into __shared__ LDS once per block, skips slots with
/// eff_scale == 0.0f (or e >= n_exp), computes z_i = A_i_q8[e] @ x in FP32, and accumulates
///   y[s * eff_y_stride + y_col_offset + n] += sum_i (eff_scale_i * dot(B_i_q8[e, n, :], z_i))
/// in FP32 before a single write-back to d_y (eff_y_stride = (y_stride > 0) ? y_stride : N_out).
/// Supports both R % 32 == 0 and arbitrary R continuous linear Q8_0 block packing.
/// When broadcast_x is false (default), d_x has shape [T * top_k, K_in];
/// when broadcast_x is true, d_x has shape [T, K_in] and is broadcast across top_k.
void launch_mix_lora_batch_3d_moe_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x = false,
    int y_stride = 0,
    int y_col_offset = 0);


/// Native Q8_0 dense LoRA add (Wave32 DPP reduction, fast-path T=1..5 + fallback for T > 5):
///   z[t, r] = dot(dequant_q8(A[r, :]), x[t, :])
///   out[t, n] += scale * dot(dequant_q8(B[n, :]), z[t, :])
/// Supports both R % 32 == 0 fast-path and arbitrary R (continuous linear Q8_0 block packing).
void mix_dense_lora_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B_q8,
    const float* d_x,
    float* d_z,
    float* d_out,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream);

/// Paired native Q8_0 dense LoRA add sharing a single A projection (fast-path T=1..5 + fallback):
///   z[t, r] = dot(dequant_q8(A[r, :]), x[t, :])       (computed ONCE)
///   out1[t, n] += scale1 * dot(dequant_q8(B1[n, :]), z[t, :])
///   out2[t, n] += scale2 * dot(dequant_q8(B2[n, :]), z[t, :])
void mix_dense_lora_pair_shared_a_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B1_q8,
    const uint8_t* d_B2_q8,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream);

/// Fused MoE gate/up FP16 LoRA add (1 <= R <= 64):
/// For each slot s in [0, T*top_k), token t = s / top_k, expert e = d_top_ids[s] (skipped if e < 0),
/// adds scale * B[e] @ (A[e] @ x[t]) into d_gu[s, (is_up ? n_ff : 0) .. +n_ff-1].
void mix_moe_lora_gate_up_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream);

/// Fused MoE gate/up native Q8_0 LoRA add (1 <= R <= 64):
/// For each slot s in [0, T*top_k), token t = s / top_k, expert e = d_top_ids[s] (skipped if e < 0),
/// adds scale * dequant_q8(B[e]) @ (dequant_q8(A[e]) @ x[t]) into d_gu[s, (is_up ? n_ff : 0) .. +n_ff-1].
void mix_moe_lora_gate_up_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream);

/// General-rank (1 <= R <= 64) fused MoE native Q8_0 LoRA down add directly into d_down_tmp[T * top_k, D]:
/// Computes silu(gate) * up tiled in LDS, then applies Q8_0 A[e] and B[e] for expert e = d_top_ids[s].
void mix_moe_lora_down_general_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream);

/// Wave 16: GPU-side prefill MoE router plan builder (zero CPU sync, zero D2H/H2D DMA).
/// d_plan_buf must hold at least (4 * E + 3) int32 elements; d_plan_buf[0] receives total n_tasks.
void mix_pf_router_build_plan_gpu(
    const int32_t* d_ridx,
    const float* d_rw,
    int32_t* d_plan_buf,
    int32_t* d_gather,
    int32_t* d_tok_slots,
    float* d_scatter_w,
    int32_t* d_slot_eid,
    Mix1PrefillTask* d_tasks,
    int M_slots,
    int E,
    int top_k,
    int moe_tile,
    void* stream);

/// Device-task-count variant of mix_mad1_moe_prefill_wmma_f32 (launched with upper-bound max_tasks;
/// blocks with blockIdx.y >= d_n_tasks[0] early-exit cleanly).
void mix_mad1_moe_prefill_wmma_dev_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int max_tasks,
    const int32_t* d_n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Device-task-count variant of mix_mad1_moe_prefill_wmma_bm64_f32 (honors STRATA_MIX_BM64_TEMPLATE_SPLIT=1).
void mix_mad1_moe_prefill_wmma_bm64_dev_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int max_tasks,
    const int32_t* d_n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Wave 13B: Token-confidence-gated dynamic Top-K pruning (ACE/BEAM).
/// Keeps top experts until cumulative softmax mass >= mass_thresh (at least min_k experts),
/// sets pruned slots to eid = -1 and weight = 0.0f, and renormalizes surviving weights to 1.0f.
void mix_router_prune_mass_f32(
    int32_t* d_ridx,
    float* d_rw,
    int N,
    int top_k,
    int min_k,
    float mass_thresh,
    void* stream);

}  // namespace strata::kernels
