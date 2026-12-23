#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — End-to-End RX 7800 XT (gfx1101) HIP Kernel API
// Lightweight standalone TU for ~2s incremental rebuilds.
// ============================================================================

#include <cstdint>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::e2e_hip {

#ifdef STRATA_ENABLE_HIP

void launch_embd_q4k(
    const uint8_t* d_tok_embd_q4k,
    int32_t token_id,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p62: GPU-resident BF16 token_embd lookup (vectorized uint4 fast path).
void launch_embd_bf16(
    const uint16_t* d_tok_embd_bf16,
    int32_t token_id,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p63: GPU-resident Q6_K (qtype == 14U, 210 B / 256 elems) token_embd lookup.
void launch_embd_q6k(
    const uint8_t* d_tok_embd_q6k,
    int32_t token_id,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p63: GPU-resident Q8_0 (qtype == 8U, 34 B / 32 elems) token_embd lookup.
void launch_embd_q8_0(
    const uint8_t* d_tok_embd_q8_0,
    int32_t token_id,
    float* d_out,
    int H,
    hipStream_t stream);

void launch_lora_embd_f32(
    const float* d_lora_a,   // [rank, V] or [V, rank] — GGUF dims (1, V) -> contiguous V floats per rank
    const float* d_lora_b,   // [H, rank] — GGUF dims (1, H) -> contiguous H floats per rank
    int32_t token_id,
    float scale,
    float* d_out,
    int H,
    int V,
    int rank,
    hipStream_t stream);

void launch_rmsnorm(
    const float* d_in,
    const float* d_w,
    float* d_out,
    int H,
    float eps,
    hipStream_t stream);

void launch_post_norm_add_residual(
    float* d_res,
    const float* d_in,
    const float* d_w,
    int H,
    float eps,
    hipStream_t stream);

void launch_post_norm_res_next_norm_f32(
    float* d_res,
    const float* d_sub,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_out,
    int H,
    float eps_post,
    float eps_next,
    hipStream_t stream);

void launch_gemv_q8_0_fused_kv_f32(
    const uint8_t* d_wk_q8_0,
    const uint8_t* d_wv_q8_0,
    const float* d_x,
    float* d_k,
    float* d_v,
    int N_kv,
    int K,
    hipStream_t stream);

// --- Wave 3 RDNA3 fdot2 + FP16-LUT + Branchless XOR-Sign IQ3_XXS Kernels ---
void launch_f32_to_f16(
    const float* d_in,
    uint16_t* d_out,
    int N,
    hipStream_t stream);

void launch_post_norm_res_next_norm_f16(
    float* d_res,
    const float* d_sub,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_f32,     // optional (may be nullptr if no LoRA)
    uint16_t* d_norm_f16,
    int H,
    float eps_post,
    float eps_next,
    hipStream_t stream);

void launch_gemv_iq3xxs_fdot2(
    const uint8_t* d_w_iq3xxs,
    const uint16_t* d_x_f16,
    float* d_y,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_iq3xxs_fdot2_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs,
    const uint8_t* d_w_up_iq3xxs,
    const uint16_t* d_x_f16,
    float* d_out_f32,      // optional (may be nullptr if no FFN Down LoRA)
    uint16_t* d_out_f16,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_iq3xxs(
    const uint8_t* d_w_iq3xxs,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_iq3xxs_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs,
    const uint8_t* d_w_up_iq3xxs,
    const float* d_x,
    float* d_out,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_q8_0(
    const uint8_t* d_w_q8_0,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    hipStream_t stream);

void launch_qknorm_rope_kvstore(
    float* d_q,             // [32 * 128] in/out
    float* d_k,             // [2 * 128]  in/out
    const float* d_v,       // [2 * 128]  in
    const float* d_q_norm,  // [128]
    const float* d_k_norm,  // [128]
    uint16_t* d_k_cache,    // [slots, 2, 128] FP16
    uint16_t* d_v_cache,    // [slots, 2, 128] FP16
    int pos,
    int kv_slot,
    int apply_rope,         // 1 for SWA local, 0 for Global NoPE
    float rope_theta,
    float eps,
    hipStream_t stream);

void launch_gqa16_attn_gated(
    const float* d_q,        // [32 * 128]
    const float* d_gate,     // [32 * 128]
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_out,            // [32 * 128]
    int pos,
    int is_swa,
    int swa_window, int swa_cap,
    hipStream_t stream);

void launch_lmhead_q4k_softcap(
    const uint8_t* d_w_q4k,
    const float* d_x,
    float* d_logits,
    int V,
    int K,
    float output_mult,
    float softcap,
    hipStream_t stream);

void launch_argmax_f32(
    const float* d_logits,
    int V,
    int32_t* d_out_id,
    float* d_out_val,
    hipStream_t stream);

void launch_lora_add_f32(
    const float* d_a,     // [rank, in_dim] row-major (GGUF ne0=in_dim, ne1=rank)
    const float* d_b,     // [out_dim, rank] row-major (GGUF ne0=rank, ne1=out_dim)
    const float* d_x,     // [in_dim]
    float* d_tmp,         // [rank]
    float* d_y,           // [out_dim] in/out
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    hipStream_t stream);

void launch_lora_add_f16(
    const uint16_t* d_a,  // [rank, in_dim] FP16
    const uint16_t* d_b,  // [out_dim, rank] FP16
    const float* d_x,     // [in_dim]
    float* d_tmp,         // [rank]
    float* d_y,           // [out_dim] in/out
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    hipStream_t stream);

void launch_silu_mul_inplace(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int N,
    hipStream_t stream);

// --- Wave 1 Optimized Q8_1 + sudot4 + LDS + ntload + Fused Norm Kernels ---
// block_q8_1_e2e: 36 bytes per 32 elements (half d, half s, int8_t qs[32])
void launch_quantize_f32_to_q8_1(
    const float* d_in,
    uint8_t* d_out_q8_1,
    int K,
    hipStream_t stream);

void launch_rmsnorm_q8_1(
    const float* d_in,
    const float* d_w,
    float* d_out_f32,
    uint8_t* d_out_q8_1,
    int H,
    float eps,
    hipStream_t stream);

void launch_post_norm_res_next_norm_q8_1(
    float* d_res,
    const float* d_sub,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_f32,
    uint8_t* d_norm_q8_1,
    int H,
    float eps_post,
    float eps_next,
    hipStream_t stream);

void launch_gemv_iq3xxs_q8_1(
    const uint8_t* d_w_iq3xxs,
    const uint8_t* d_xq8_1,
    float* d_y,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_iq3xxs_q8_1_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs,
    const uint8_t* d_w_up_iq3xxs,
    const uint8_t* d_xq8_1,
    float* d_out_f32,
    uint8_t* d_out_q8_1,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_q8_0_q8_1_fused_kv(
    const uint8_t* d_wk_q8_0,
    const uint8_t* d_wv_q8_0,
    const uint8_t* d_xq8_1,
    float* d_k,
    float* d_v,
    int N_kv,
    int K,
    hipStream_t stream);

void launch_lmhead_q4k_q8_1_softcap(
    const uint8_t* d_w_q4k,
    const uint8_t* d_xq8_1,
    float* d_logits,
    int V,
    int K,
    float output_mult,
    float softcap,
    hipStream_t stream);

// --- Wave 5 Indirect-State Kernels for Zero-Recapture HIP Graph Decode ---
struct StepStateDev {
  int32_t token_id;
  int32_t pos;
};

void launch_embd_q4k_indirect(
    const uint8_t* d_tok_embd_q4k,
    const StepStateDev* d_state,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p62: Capture-safe indirect BF16 token_embd lookup for HIP-Graph decode.
void launch_embd_bf16_indirect(
    const uint16_t* d_tok_embd_bf16,
    const StepStateDev* d_state,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p63: Capture-safe indirect Q6_K token_embd lookup for HIP-Graph decode.
void launch_embd_q6k_indirect(
    const uint8_t* d_tok_embd_q6k,
    const StepStateDev* d_state,
    float* d_out,
    int H,
    hipStream_t stream);

// Wave s11p63: Capture-safe indirect Q8_0 token_embd lookup for HIP-Graph decode.
void launch_embd_q8_0_indirect(
    const uint8_t* d_tok_embd_q8_0,
    const StepStateDev* d_state,
    float* d_out,
    int H,
    hipStream_t stream);

void launch_lora_embd_f32_indirect(
    const float* d_lora_a,
    const float* d_lora_b,
    const StepStateDev* d_state,
    float scale,
    float* d_out,
    int H,
    int V,
    int rank,
    hipStream_t stream);

void launch_qknorm_rope_kvstore_indirect(
    float* d_q,
    float* d_k,
    const float* d_v,
    const float* d_q_norm,
    const float* d_k_norm,
    uint16_t* d_k_cache,
    uint16_t* d_v_cache,
    const StepStateDev* d_state,
    int is_swa,
    int swa_cap,
    float rope_theta,
    float eps,
    hipStream_t stream);

void launch_gqa16_attn_gated_indirect(
    const float* d_q,
    const float* d_gate,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_out,
    const StepStateDev* d_state,
    int is_swa,
    int swa_window, int swa_cap,
    hipStream_t stream);

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::e2e_hip
