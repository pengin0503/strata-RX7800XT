#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) Batched FP16 WMMA & DFlash-2 Kernels
//
// Accelerates BOTH:
//   1. DFlash-2 speculative decoding (M=16 batched target verify + 5-layer
//      non-causal block-diffusion drafter + Top-16 Markov candidate selector)
//   2. WMMA Batched Prefill (M=16..512+ prompt prefill)
//
// Lean 4 Verified Invariants: Theorems 72-76 in proofs/lean/StrataOptProofs.lean
// ============================================================================

#include <cstdint>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip {

#ifdef STRATA_ENABLE_HIP

// --- Load-Time 16-Row Tile-SOA Weight Repack (0 B extra permanent VRAM, Lean Thm 77) ---

void launch_repack_iq3xxs_tile16_soa(
    const uint8_t* d_src_iq3xxs,
    uint8_t* d_dst_repack16,
    int N, int K,
    hipStream_t stream);

void launch_repack_q4k_tile16_soa(
    const uint8_t* d_src_q4k,
    uint8_t* d_dst_repack16,
    int N, int K,
    hipStream_t stream);

// --- Unified Batched RDNA3 FP16 WMMA GEMM Kernels (X: [M, K] FP16, Y: [M, N] FP32) ---

void launch_gemm_wmma_iq3xxs(
    const uint8_t* d_w_iq3xxs,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t stream,
    bool repacked16 = false);

void launch_gemm_wmma_iq3xxs_pair(
    const uint8_t* d_w0_iq3xxs,
    const uint8_t* d_w1_iq3xxs,
    const uint16_t* d_x_f16,
    float* d_y0_f32,
    float* d_y1_f32,
    int M, int N, int K,
    hipStream_t stream,
    bool repacked16 = false);

void launch_gemm_wmma_iq3xxs_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs,
    const uint8_t* d_w_up_iq3xxs,
    const uint16_t* d_x_f16,
    float* d_out_f32,      // optional (may be nullptr if no FFN Down LoRA)
    uint16_t* d_out_f16,
    int M, int N, int K,
    hipStream_t stream,
    bool repacked16 = false);

void launch_gemm_wmma_q4k(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int M, int N, int K,
    float output_mult,     // 1.0f for normal GEMM; logit_scale for LM-head
    float softcap,         // 0.0f for normal GEMM; 20.0f for target LM-head
    hipStream_t stream,
    bool repacked16 = false);

void launch_gemm_wmma_q4k_fused_gate_up_silu(
    const uint8_t* d_w_gate_q4k,
    const uint8_t* d_w_up_q4k,
    const uint16_t* d_x_f16,
    uint16_t* d_out_f16,
    int M, int N, int K,
    hipStream_t stream,
    bool repacked16 = false);

void launch_gemm_wmma_q8_0(
    const uint8_t* d_w_q8_0,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t stream);

void launch_gemm_wmma_bf16(
    const uint16_t* d_w_bf16,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t stream);

// --- Wave-4 Multi-Token M<=16 Sequential-HBM sudot4 IQ3_XXS GEMM (500+ GB/s!) ---

void launch_quantize_f16_to_q8_1_batched(
    const uint16_t* d_x_f16,
    uint8_t* d_xq8_1,
    int M, int K,
    hipStream_t stream);

void launch_gemm_sudot4_iq3xxs_m16(
    const uint8_t* d_w_iq3xxs,
    const uint8_t* d_xq8_1,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t stream);

void launch_gemm_sudot4_iq3xxs_fused_gu_silu_m16(
    const uint8_t* d_w_gate_iq3xxs,
    const uint8_t* d_w_up_iq3xxs,
    const uint8_t* d_xq8_1,
    float* d_out_f32,
    uint16_t* d_out_f16,
    int M, int N, int K,
    hipStream_t stream);

// --- Batched Target & Shared Ops ---

void launch_embd_q4k_batched(
    const uint8_t* d_tok_embd_q4k,
    const int32_t* d_tokens,
    float* d_out_f32,
    int M, int H,
    int apply_embd_norm,
    float eps,
    hipStream_t stream);

void launch_f32_to_f16_batched(
    const float* d_in,
    uint16_t* d_out,
    int total_elems,
    hipStream_t stream);

void launch_rmsnorm_batched_f16(
    const float* d_in_f32,
    const float* d_w_f32,
    float* d_out_f32,      // optional (may be nullptr)
    uint16_t* d_out_f16,   // optional (may be nullptr)
    int M, int H,
    float eps,
    hipStream_t stream);

void launch_post_norm_res_next_norm_batched_f16(
    float* d_res_f32,
    const float* d_sub_f32,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_f32,     // optional (may be nullptr)
    uint16_t* d_norm_f16,
    int M, int H,
    float eps_post,
    float eps_next,
    hipStream_t stream);

void launch_post_norm_add_residual_batched(
    float* d_res_f32,
    const float* d_sub_f32,
    const float* d_w_post,
    int M, int H,
    float eps_post,
    hipStream_t stream);

void launch_qknorm_rope_kvstore_batched(
    float* d_q,             // [M, n_q_heads * 128]
    float* d_k,             // [M, n_kv_heads * 128]
    const float* d_v,       // [M, n_kv_heads * 128]
    const float* d_q_norm,  // [128] (may be nullptr)
    const float* d_k_norm,  // [128] (may be nullptr)
    uint16_t* d_k_cache,    // [kv_cap, n_kv_heads, 128] FP16 (may be nullptr to skip store)
    uint16_t* d_v_cache,    // [kv_cap, n_kv_heads, 128] FP16 (may be nullptr to skip store)
    int M,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int kv_cap,
    int apply_rope,
    int is_neox,            // 0 = Interleaved (Muse Glimmer target), 1 = NeoX (DFlash-2 drafter)
    float rope_theta,
    float eps,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_gqa_attn_causal_gated_batched(
    const float* d_q,        // [M, 32 * 128]
    const float* d_gate,     // [M, 32 * 128]
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_out_f32,        // optional (may be nullptr)
    uint16_t* d_out_f16,
    int M,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

// --- 256K Global Q8_0 KV Cache Ops (136 B/head = 4x f16 scales + 128x int8, Lean Thm 78) ---

void launch_qknorm_kvstore_q8_batched(
    float* d_q,              // [M, n_q_heads * 128]
    float* d_k,              // [M, n_kv_heads * 128]
    const float* d_v,        // [M, n_kv_heads * 128]
    const float* d_q_norm,   // [128]
    const float* d_k_norm,   // [128]
    uint8_t* d_k_cache_q8,   // [kv_cap, n_kv_heads, 136]
    uint8_t* d_v_cache_q8,   // [kv_cap, n_kv_heads, 136]
    int M,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int kv_cap,
    float eps,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_gqa_attn_causal_gated_q8_batched(
    const float* d_q,        // [M, 32 * 128]
    const float* d_gate,     // [M, 32 * 128]
    const uint8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q8,
    float* d_out_f32,        // optional (may be nullptr)
    uint16_t* d_out_f16,     // optional (may be nullptr)
    int M,
    int start_pos,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_silu_mul_batched_f16(
    const float* d_gate,
    const float* d_up,
    float* d_out_f32,        // optional (may be nullptr)
    uint16_t* d_out_f16,
    int total_elems,
    hipStream_t stream);

void launch_lora_add_batched_f32(
    const float* d_a,
    const float* d_b,
    const float* d_x,
    float* d_tmp,            // [M * rank]
    float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale,
    hipStream_t stream);

void launch_lora_add_batched_f16(
    const uint16_t* d_a,
    const uint16_t* d_b,
    const float* d_x,
    float* d_tmp,            // [M * rank]
    float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale,
    hipStream_t stream);

void launch_lora_embd_batched_f32(
    const float* d_lora_a,
    const float* d_lora_b,
    const int32_t* d_tokens,
    float scale,
    float* d_out,
    int M, int H, int V, int rank,
    hipStream_t stream);

void launch_argmax_batched_f32(
    const float* d_logits,   // [M, V]
    int M, int V,
    int32_t* d_out_ids,      // [M]
    hipStream_t stream);

// --- DFlash-2 Specific Ops ---

// Gather/copy 5 target layer taps into contiguous [M, 5 * H] FP16 buffer
void launch_df2_pack_tap_f16(
    const float* d_layer_inp, // [M, H]
    uint16_t* d_taps_f16,     // [M, 5 * H]
    int tap_slot,             // 0..4
    int M, int H,
    hipStream_t stream);

// DFlash-2 two-side grouped dynamic conv (kernel_size=2, group_size=16, H=6656)
// side == 0: out_f16 = conv(x_f32, dyn, base, 0)
// side == 1: res_f32 += conv(x_f32, dyn, base, 1)
void launch_df2_conv(
    const float* d_x_f32,     // [M, H]
    const float* d_dyn_f32,   // [M, 1664]
    const float* d_base_f32,  // [2, 2, H]
    float* d_res_f32,         // [M, H] (in/out when side==1; nullptr when side==0)
    uint16_t* d_out_f16,      // [M, H] (out when side==0; nullptr when side==1)
    int M, int H, int side,
    hipStream_t stream);

// DFlash-2 context KV injection: K-norm + NeoX RoPE + store into 2064-slot ring
void launch_df2_inject_kv(
    const float* d_k_in,      // [M, 8 * 128]
    const float* d_v_in,      // [M, 8 * 128]
    const float* d_k_norm,    // [128]
    uint16_t* d_k_ring,       // [kv_cap, 8, 128]
    uint16_t* d_v_ring,       // [kv_cap, 8, 128]
    int M, int start_pos, int kv_cap,
    float rope_theta, float eps,
    hipStream_t stream);

// DFlash-2 non-causal bidirectional GQA-4 (32Q / 8KV) attention over ring + block
void launch_df2_bidir_attn_gqa4(
    const float* d_q,         // [M, 32 * 128]
    const float* d_k_blk,     // [M, 8 * 128]
    const float* d_v_blk,     // [M, 8 * 128]
    const uint16_t* d_k_ring, // [kv_cap, 8, 128]
    const uint16_t* d_v_ring, // [kv_cap, 8, 128]
    uint16_t* d_out_f16,      // [M, 32 * 128]
    int M, int ctx_len, int swa_window, int kv_cap,
    hipStream_t stream,
    const int32_t* d_ctx_len_ptr = nullptr);

// DFlash-2 Top-16 per slot (slots 1..M-1) + BF16 Candidate Selector Markov Walk
void launch_df2_topk16_and_select(
    const float* d_logits,          // [M_slots, V] (logits for slots 1..15)
    const float* d_gate_f32,        // [M_slots, 256]
    const uint16_t* d_pred_cb_bf16, // [V, 256] BF16
    const uint16_t* d_succ_cb_bf16, // [V, 256] BF16
    int32_t anchor_tok,
    int M_slots,                    // 15
    int V,                          // 202048
    int rank,                       // 256
    float* d_part_val,              // scratch [M_slots * 64 * 16]
    int32_t* d_part_idx,            // scratch [M_slots * 64 * 16]
    float* d_top16_val,             // scratch [M_slots * 16]
    int32_t* d_top16_idx,           // scratch [M_slots * 16]
    int32_t* d_out_draft_toks,      // [M_slots + 1] (out[0]=anchor, out[1..M_slots]=drafts)
    int use_selector,               // 1 = Markov walk, 0 = raw argmax (for A/B)
    hipStream_t stream,
    const int32_t* d_anchor_ptr = nullptr);

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip
