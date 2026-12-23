#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) Batched FP16 WMMA & DFlash-2 Kernels
//
// Accelerates BOTH:
//   1. DFlash-2 speculative decoding (M=16 batched target verify + 5-layer
//      non-causal block-diffusion drafter + Top-16 Markov candidate selector)
//   2. WMMA Batched Prefill (M=16..512+ prompt prefill)
//
// Lean 4 Verified Invariants: Theorems 72-102 in proofs/lean/StrataOptProofs.lean
// ============================================================================

#include <cstddef>
#include <cstdint>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#include "glimmer_lora_packed_gfx1101.hpp"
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

void launch_repack_iq3s_tile16_soa(
    const uint8_t* d_src_iq3s,
    uint8_t* d_dst_repack16,
    int N, int K,
    hipStream_t stream);

void launch_repack_q5k_tile16_soa(
    const uint8_t* d_src_q5k,
    uint8_t* d_dst_repack16,
    int N, int K,
    hipStream_t stream);

void launch_repack_q6k_tile16_soa(
    const uint8_t* d_src_q6k,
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

// --- Experimental IQ3_XXS signed-grid x Q8_1 int8 WMMA path ---
void init_iq3_signed_grid();
void launch_quantize_f16_to_i8_packed(
    const uint16_t* d_x_f16, int8_t* d_q, float* d_scale,
    int M, int K, hipStream_t stream);
void launch_gemm_wmma_iq3xxs_i8_fused_gate_up_silu(
    const uint8_t* d_w_gate, const uint8_t* d_w_up,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream,
    int8_t* d_out_q8 = nullptr, float* d_out_scale = nullptr);

void launch_gemm_wmma_iq3xxs_i8(
    const uint8_t* d_w, const int8_t* d_xq8, const float* d_xscale,
    float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_iq3xxs_i8_pair(
    const uint8_t* d_w0, const uint8_t* d_w1,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_y0, float* d_y1, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_iq3s_i8(
    const uint8_t* d_w, const int8_t* d_xq8, const float* d_xscale,
    float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_iq3s_i8_pair(
    const uint8_t* d_w0, const uint8_t* d_w1,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_y0, float* d_y1, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_iq3s_i8_fused_gate_up_silu(
    const uint8_t* d_w_gate, const uint8_t* d_w_up,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream,
    int8_t* d_out_q8 = nullptr, float* d_out_scale = nullptr,
    bool xxs_gate = false);
void launch_gemm_wmma_iq3s_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_q5k_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_gemm_wmma_q6k_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream);
void launch_lmhead_wmma_q6k_argmax(
    const uint8_t* d_w_q6k_rep16, const uint16_t* d_x_f16,
    float* d_logits_fallback, float* d_part_val, int32_t* d_part_idx,
    int32_t* d_out_ids, int M, int V, int K,
    float output_mult, float softcap, hipStream_t stream);
void launch_gemm_wmma_q4k(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int M, int N, int K,
    float output_mult,     // 1.0f for normal GEMM; logit_scale for LM-head
    float softcap,         // 0.0f for normal GEMM; 20.0f for target LM-head
    hipStream_t stream,
    bool repacked16 = false);

// S11P43 Track 3 / S11P44 Track 2+4: Fused DFlash-2 Draft QKV / KV Q4_K WMMA (M<=16)
void launch_gemm_wmma_q4k_qkv_m16(
    const uint8_t* d_wq_q4k,
    const uint8_t* d_wk_q4k,
    const uint8_t* d_wv_q4k,
    const uint16_t* d_x_f16,
    float* d_yq_f32,
    float* d_yk_f32,
    float* d_yv_f32,
    int M, int Nq, int Nk, int Nv, int K,
    hipStream_t stream,
    bool repacked16 = false,
    bool use_bn4 = false);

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

void launch_gemm_wmma_q8_0_kv_pair(
    const uint8_t* d_wk_q8_0,
    const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16,
    float* d_yk_f32,
    float* d_yv_f32,
    int M, int N, int K,
    hipStream_t stream);

// S11P43 Track 1 / S11P44 Track 6: Zero-memset, zero-atomic fused W_k + W_v Q8_0 Split-K=4 partial kernel
inline constexpr int kKvPairPartSplitK = 4;

void launch_gemm_wmma_q8_0_kv_pair_part(
    const uint8_t* d_wk_q8_0,
    const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16,
    float* d_yk_part_f32,   // [4, M, N] FP32
    float* d_yv_part_f32,   // [4, M, N] FP32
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

// Wave s11p62: Batched GPU-resident BF16 token_embd lookup + optional weightless RMSNorm.
void launch_embd_bf16_batched(
    const uint16_t* d_tok_embd_bf16,
    const int32_t* d_tokens,
    float* d_out_f32,
    int M, int H,
    int apply_embd_norm,
    float eps,
    hipStream_t stream);

// Wave s11p63: Batched GPU-resident Q6_K (qtype == 14U) token_embd + optional weightless RMSNorm.
void launch_embd_q6k_batched(
    const uint8_t* d_tok_embd_q6k,
    const int32_t* d_tokens,
    float* d_out_f32,
    int M, int H,
    int apply_embd_norm,
    float eps,
    hipStream_t stream);

// Wave s11p80: Batched & single GPU-resident IQ3_S (qtype == 21U) token_embd (KLDQ-v4 MCKP-IQ3_S).
void launch_embd_iq3s_batched(
    const uint8_t* d_tok_embd_iq3s,
    const int32_t* d_tokens,
    float* d_out_f32,
    int M, int H,
    int apply_embd_norm,
    float eps,
    hipStream_t stream);

void launch_embd_iq3s_single(
    const uint8_t* d_tok_embd_iq3s,
    int32_t token_id,
    float* d_out_f32,
    int H,
    hipStream_t stream);

// Wave s11p63: Batched GPU-resident Q8_0 (qtype == 8U) token_embd + optional weightless RMSNorm.
void launch_embd_q8_0_batched(
    const uint8_t* d_tok_embd_q8_0,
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

void launch_rmsnorm_batched_f16_i8(
    const float* d_in_f32,
    const float* d_w_f32,
    float* d_out_f32,
    uint16_t* d_out_f16,
    int8_t* d_out_q8,
    float* d_out_scale,
    int M, int H,
    float eps,
    hipStream_t stream);

void launch_post_norm_res_next_norm_batched_f16_i8(
    float* d_res_f32,
    const float* d_sub_f32,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_f32,
    uint16_t* d_norm_f16,
    int8_t* d_norm_q8,
    float* d_norm_scale,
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
    const int32_t* d_pos_ptr = nullptr,
    const float* d_k_part = nullptr,
    const float* d_v_part = nullptr,
    int part_stride = 0);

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
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr,
    float* d_out_q8_scale = nullptr,
    void* d_splitk_scratch_540k = nullptr);

void launch_gqa_attn_wmma_prefill_f16(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr, float* d_out_q8_scale = nullptr);

void launch_gqa_attn_wmma_prefill_q8(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache, const uint8_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr, float* d_out_q8_scale = nullptr);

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
    const int32_t* d_pos_ptr = nullptr,
    const float* d_k_part = nullptr,
    const float* d_v_part = nullptr,
    int part_stride = 0);

// S11P43 Track 8A: Split-K=4 Flash2 Q8 Verify (540,672 B <= idle d_logits_ 808,192 B)
inline constexpr int         kFlash2SplitKDefaultSplits = 4;
inline constexpr int         kFlash2SplitKMaxM          = 16;
inline constexpr std::size_t kFlash2SplitKPartOElem     =
    static_cast<std::size_t>(kFlash2SplitKDefaultSplits) * kFlash2SplitKMaxM * 32ULL * 128ULL;
inline constexpr std::size_t kFlash2SplitKMLElem        =
    static_cast<std::size_t>(kFlash2SplitKDefaultSplits) * kFlash2SplitKMaxM * 32ULL;
inline constexpr std::size_t kFlash2SplitKBytes         =
    kFlash2SplitKPartOElem * sizeof(uint16_t) + 2ULL * kFlash2SplitKMLElem * sizeof(float);
inline constexpr std::size_t kFlash2SplitKMinLogitsF32  =
    (kFlash2SplitKBytes + sizeof(float) - 1ULL) / sizeof(float);

void launch_gqa_attn_flash2_q8_prefill_splitk(
    const float* d_q,
    const float* d_gate,
    const uint8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q8,
    void* d_scratch_540k,
    float* d_out_f32,
    uint16_t* d_out_f16,
    int M,
    int start_pos,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr,
    float* d_out_q8_scale = nullptr,
    uint32_t* d_tickets = nullptr);

// Dedicated Q8_0 Split-K workspace constants (Lean Theorem 92: 66,560 B exact).
inline constexpr int         kQ8SplitKDefaultSplits = 4;
inline constexpr std::size_t kQ8SplitKMLFloats      = static_cast<std::size_t>(kQ8SplitKDefaultSplits) * 32ULL;  // 128
inline constexpr std::size_t kQ8SplitKOFloats       = kQ8SplitKMLFloats * 128ULL;                                 // 16,384
inline constexpr std::size_t kQ8SplitKWsFloats      = 2ULL * kQ8SplitKMLFloats + kQ8SplitKOFloats;                // 16,640 (66,560 B)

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
    const int32_t* d_pos_ptr = nullptr,
    float* d_splitk_ws = nullptr,   // optional [kQ8SplitKWsFloats] (66,560 B); required for Split-K
    int8_t* d_out_q8 = nullptr,
    float* d_out_q8_scale = nullptr);

// --- Q8_0 256K Tiled FlashAttention-2 Prefill & Split-K Decode (Session 11 Part 4/5) ---
void launch_gqa_attn_flash2_q8_prefill(
    const float* d_q,            // [M, 32 * 128]
    const float* d_gate,         // [M, 32 * 128]
    const uint8_t* d_k_cache_q8, // [kv_cap, 2, 136]
    const uint8_t* d_v_cache_q8, // [kv_cap, 2, 136]
    float* d_out_f32,            // optional (may be nullptr)
    uint16_t* d_out_f16,         // optional (may be nullptr)
    int M,
    int start_pos,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_gqa_attn_q8_splitk_decode(
    const float* d_q,            // [1, 32 * 128]
    const float* d_gate,         // [1, 32 * 128]
    const uint8_t* d_k_cache_q8, // [kv_cap, 2, 136]
    const uint8_t* d_v_cache_q8, // [kv_cap, 2, 136]
    float* d_part_m,             // [0..128)      (512 B; required, non-null)
    float* d_part_l,             // [128..256)    (512 B; required, non-null)
    float* d_part_o,             // [256..16640)  (65,536 B; required, non-null)
    float* d_out_f32,            // optional (may be nullptr)
    uint16_t* d_out_f16,         // optional (may be nullptr)
    int start_pos,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

// --- 16-Node Zero-Entropy Tree Verification Ops (Wave32, 0 B LDS) ---

void launch_qknorm_rope_tree_batched(
    float* d_q,                      // [M, n_q_heads * 128]
    float* d_k,                      // [M, n_kv_heads * 128]
    const float* d_v,                // [M, n_kv_heads * 128]
    const float* d_q_norm,           // [128] (may be nullptr)
    const float* d_k_norm,           // [128] (may be nullptr)
    uint16_t* d_k_tree_cache,        // [>= tree_kv_base + M, n_kv_heads, 128] FP16
    uint16_t* d_v_tree_cache,        // [>= tree_kv_base + M, n_kv_heads, 128] FP16
    const int32_t* d_tree_depth,     // [M] per-node depth relative to base_pos
    int M,                           // 1..16
    int base_pos,                    // ignored if d_pos_ptr != nullptr
    int n_q_heads,
    int n_kv_heads,
    int tree_kv_base,                // scratch base slot (e.g. kv_cap or 0)
    int apply_rope,
    int is_neox,                     // 0 = Interleaved (Glimmer target), 1 = NeoX
    float rope_theta,
    float eps,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const float* d_k_part = nullptr,
    const float* d_v_part = nullptr,
    int part_stride = 0);

void launch_qknorm_tree_kvstore_q8_batched(
    float* d_q,                      // [M, n_q_heads * 128]
    float* d_k,                      // [M, n_kv_heads * 128]
    const float* d_v,                // [M, n_kv_heads * 128]
    const float* d_q_norm,           // [128] (may be nullptr)
    const float* d_k_norm,           // [128] (may be nullptr)
    uint8_t* d_k_tree_cache_q8,      // [>= tree_kv_base + M, n_kv_heads, 136] Q8_0
    uint8_t* d_v_tree_cache_q8,      // [>= tree_kv_base + M, n_kv_heads, 136] Q8_0
    int M,                           // 1..16
    int n_q_heads,
    int n_kv_heads,
    int tree_kv_base,                // scratch base slot (e.g. kv_cap or 0)
    float eps,
    hipStream_t stream,
    const float* d_k_part = nullptr,
    const float* d_v_part = nullptr,
    int part_stride = 0);

void launch_gqa_attn_tree_gated_batched(
    const float* d_q,                // [M, 32 * 128]
    const float* d_gate,             // [M, 32 * 128]
    const uint16_t* d_k_cache,       // prefix KV ring [kv_cap, 2, 128] FP16
    const uint16_t* d_v_cache,       // prefix KV ring [kv_cap, 2, 128] FP16
    const uint16_t* d_k_tree_cache,  // tree KV scratch [>= tree_kv_base + M, 2, 128] FP16
    const uint16_t* d_v_tree_cache,  // tree KV scratch [>= tree_kv_base + M, 2, 128] FP16
    const int32_t* d_tree_depth,     // [M] per-node depth relative to base_pos
    const uint16_t* d_tree_masks,    // [M] bit c (0..M-1) = node m attends to tree node c
    float* d_out_f32,                // optional (may be nullptr)
    uint16_t* d_out_f16,             // optional (may be nullptr)
    int M,                           // 1..16
    int base_pos,                    // ignored if d_pos_ptr != nullptr
    int is_swa,
    int swa_window,
    int kv_cap,
    int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_gqa_attn_tree_gated_q8_batched(
    const float* d_q,                // [M, 32 * 128]
    const float* d_gate,             // [M, 32 * 128]
    const uint8_t* d_k_cache_q8,     // prefix KV [kv_cap, 2, 136] Q8_0
    const uint8_t* d_v_cache_q8,     // prefix KV [kv_cap, 2, 136] Q8_0
    const uint8_t* d_k_tree_q8,      // tree KV scratch [>= tree_kv_base + M, 2, 136] Q8_0
    const uint8_t* d_v_tree_q8,      // tree KV scratch [>= tree_kv_base + M, 2, 136] Q8_0
    const uint16_t* d_tree_masks,    // [M] bit c (0..M-1) = node m attends to tree node c
    float* d_out_f32,                // optional (may be nullptr)
    uint16_t* d_out_f16,             // optional (may be nullptr)
    int M,                           // 1..16
    int base_pos,                    // ignored if d_pos_ptr != nullptr
    int kv_cap,
    int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

void launch_tree_kv_compact_accepted(
    uint16_t* d_k_cache,             // dst prefix KV ring [kv_cap, n_kv_heads, 128] FP16
    uint16_t* d_v_cache,             // dst prefix KV ring [kv_cap, n_kv_heads, 128] FP16
    const uint16_t* d_k_tree_cache,  // src tree KV scratch [>= tree_kv_base + 16, n_kv_heads, 128]
    const uint16_t* d_v_tree_cache,  // src tree KV scratch [>= tree_kv_base + 16, n_kv_heads, 128]
    const int32_t* d_accepted_nodes, // [L] indices in 0..15 along accepted path
    int accepted_len,                // ignored if d_accepted_len != nullptr
    int base_pos,                    // ignored if d_pos_ptr != nullptr
    int n_kv_heads,
    int is_swa,
    int kv_cap,
    int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const int32_t* d_accepted_len = nullptr);

void launch_tree_kv_compact_accepted_q8(
    uint8_t* d_k_cache_q8,           // dst prefix KV [kv_cap, n_kv_heads, 136] Q8_0
    uint8_t* d_v_cache_q8,           // dst prefix KV [kv_cap, n_kv_heads, 136] Q8_0
    const uint8_t* d_k_tree_q8,      // src tree KV scratch [>= tree_kv_base + 16, n_kv_heads, 136]
    const uint8_t* d_v_tree_q8,      // src tree KV scratch [>= tree_kv_base + 16, n_kv_heads, 136]
    const int32_t* d_accepted_nodes, // [L] indices in 0..15 along accepted path
    int accepted_len,                // ignored if d_accepted_len != nullptr
    int base_pos,                    // ignored if d_pos_ptr != nullptr
    int n_kv_heads,
    int kv_cap,
    int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const int32_t* d_accepted_len = nullptr);

// --- Wave s11p45: Opt-in 256K Global Q4_0 KV Cache Ops (72 B/head = 4x f16 scales + 64 B nibbles) ---
// Inspired by vLLM PR #76050 (Muse-Glimmer-1.5-30B 13 Global layers with 4-bit KV = 18 KiB/64-tok/L).
inline constexpr std::size_t kKvQ4HeadBytes = 72ULL;

void launch_qknorm_kvstore_q4_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_cache_q4,           // [kv_cap, n_kv_heads, 72] Q4_0
    uint8_t* d_v_cache_q4,           // [kv_cap, n_kv_heads, 72] Q4_0
    int M, int start_pos, int n_q_heads, int n_kv_heads, int kv_cap,
    float eps, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const float* d_k_part = nullptr,
    const float* d_v_part = nullptr,
    int part_stride = 0);

void launch_gqa_attn_flash2_q4_prefill_splitk(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    void* d_scratch_540k,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr, float* d_out_q8_scale = nullptr,
    uint32_t* d_tickets = nullptr);

void launch_gqa_attn_flash2_q4_prefill(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    int8_t* d_out_q8 = nullptr, float* d_out_q8_scale = nullptr);

void launch_gqa_attn_causal_gated_q4_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    float* d_splitk_ws = nullptr,
    int8_t* d_out_q8 = nullptr, float* d_out_q8_scale = nullptr);

void launch_qknorm_tree_kvstore_q4_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_tree_cache_q4, uint8_t* d_v_tree_cache_q4,
    int M, int n_q_heads, int n_kv_heads, int tree_kv_base,
    float eps, hipStream_t stream,
    const float* d_k_part = nullptr, const float* d_v_part = nullptr, int part_stride = 0);

void launch_gqa_attn_tree_gated_q4_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    const uint8_t* d_k_tree_q4, const uint8_t* d_v_tree_q4,
    const uint16_t* d_tree_masks,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int base_pos, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr = nullptr);

void launch_tree_kv_compact_accepted_q4(
    uint8_t* d_k_cache_q4, uint8_t* d_v_cache_q4,
    const uint8_t* d_k_tree_q4, const uint8_t* d_v_tree_q4,
    const int32_t* d_accepted_nodes, int accepted_len,
    int base_pos, int n_kv_heads, int kv_cap, int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const int32_t* d_accepted_len = nullptr);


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

struct LoraQkvgSlotA {
  const void* d_a;   // const uint16_t* if is_f16!=0, const float* if is_f16==0; nullptr=inactive
  float* d_tmp;      // pre-allocated [M * rank] scratch slice (e.g. inside d_blora_tmp_)
  int rank;          // 1..16
  int is_f16;        // 1=FP16 A, 0=FP32 A
};

void launch_lora_phase_b_wmma_f16(
    const uint16_t* d_b,
    const float* d_tmp,
    float* d_y,
    int out_dim, int rank, float scale,
    hipStream_t stream);

void launch_lora_phase_b_wmma_f32(
    const float* d_b,
    const float* d_tmp,
    float* d_y,
    int out_dim, int rank, float scale,
    hipStream_t stream);

// NOTE: caller must pre-zero each non-null slot's `d_tmp` before calling
// because Phase-A accumulates split-K partials with atomicAdd.
void launch_lora_qkvg_phase_a_shared_x_mixed(
    const LoraQkvgSlotA& s0,
    const LoraQkvgSlotA& s1,
    const LoraQkvgSlotA& s2,
    const LoraQkvgSlotA& s3,
    const float* d_x,
    int M, int in_dim,
    hipStream_t stream);

bool launch_lora_packed_group_gfx1101(
    const strata::glimmer::lora_packed::GlimmerPackedLoraGroup& group,
    const float* d_x,
    float* d_tmp,
    std::size_t tmp_cap_floats,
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

// DFlash-2 Drafter Fusion (STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1; defined in glimmer_df2_draft_fused_gfx1101.hpp)
bool df2_draft_fuse_enabled() noexcept;

void launch_df2_conv_s1_res_rmsnorm_f16(
    const float* d_x_f32,
    const float* d_dyn_f32,
    const float* d_base_f32,
    float* d_res_f32,
    const float* d_w_next,
    float* d_out_f32,
    uint16_t* d_out_f16,
    int M, int H, float eps,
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

// Wave s11p46: 5-layer batched DFlash-2 context KV injection (200 B POD, HIP-graph-safe).
struct Df2KvInject5Args {
  const float* k_in[5];
  const float* v_in[5];
  const float* k_norm[5];
  uint16_t* k_ring[5];
  uint16_t* v_ring[5];
};

void launch_df2_inject_kv_5layers(
    const Df2KvInject5Args& args,
    int num_layers, int M, int start_pos, int kv_cap,
    float rope_theta, float eps,
    hipStream_t stream);

// DFlash-2 non-causal bidirectional GQA-4 (32Q / 8KV) attention over ring + block
inline constexpr int kSplitHeads = 4 * 16 * 32;
inline constexpr int kSplitScratchBytes = kSplitHeads * (128 * sizeof(uint16_t) + 2 * sizeof(float));

void launch_df2_bidir_attn_gqa4(
    const float* d_q,         // [M, 32 * 128]
    const float* d_k_blk,     // [M, 8 * 128]
    const float* d_v_blk,     // [M, 8 * 128]
    const uint16_t* d_k_ring, // [kv_cap, 8, 128]
    const uint16_t* d_v_ring, // [kv_cap, 8, 128]
    uint16_t* d_out_f16,      // [M, 32 * 128]
    int M, int ctx_len, int swa_window, int kv_cap,
    hipStream_t stream,
    const int32_t* d_ctx_len_ptr = nullptr,
    void* split_scratch = nullptr);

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

// --- Session 11 Part 5/6: Fused M<=16 Q4_K LM-Head + Argmax-Per-Tile (STRATA_GLIMMER_LMHEAD_SPLIT=1/0, BN=64|32) ---
void launch_lmhead_wmma_q4k_argmax(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_logits_fallback,     // used only when STRATA_GLIMMER_LMHEAD_SPLIT=0 or M > 16
    float* d_part_val,            // [M * ((V + 31) / 32)] FP32
    int32_t* d_part_idx,          // [M * ((V + 31) / 32)] int32_t
    int32_t* d_out_ids,           // [M] int32_t
    int M, int V, int K,
    float output_mult,
    float softcap,
    hipStream_t stream,
    bool repacked16 = false);

// --- Session 11 Part 6: DFlash-2 M=15 Direct-A & Fused Top-2 Q4_K LM-Head (STRATA_GLIMMER_DF2_LMHEAD_FUSED=0|1|2) ---
void launch_gemm_wmma_q4k_direct_a(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_logits_out,
    int M, int N, int K,
    float output_mult,
    float softcap,
    hipStream_t stream,
    bool repacked16 = false);

void launch_df2_lmhead_q4k_top2_and_select(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_logits_scratch,        // unused logits buffer aliased for Top-2 partials (>= M_slots * ((V+31)/32) * 4 floats)
    const float* d_gate_f32,
    const uint16_t* d_pred_cb_bf16,
    const uint16_t* d_succ_cb_bf16,
    int32_t anchor_tok,
    int M_slots,                    // 15
    int V,                          // 202048
    int K,                          // 6656
    int rank,                       // 256
    float output_mult,
    float* d_top16_val,             // [M_slots * 16]
    int32_t* d_top16_idx,           // [M_slots * 16]
    int32_t* d_out_draft_toks,      // [M_slots + 1]
    int use_selector,
    hipStream_t stream,
    bool repacked16 = false,
    const int32_t* d_anchor_ptr = nullptr);


// --- Track 2: 2-Stage INT4-G16 Draft Head (FWHT-128/64 + g-major INT8, 0 LDS / 0 barriers) ---

inline constexpr int kDf2Int4Group = 16;
inline constexpr int kDf2Int4HadBlock128 = 128;
inline constexpr int kDf2Int4HadBlock64 = 64;
inline constexpr int kDf2Int4MaxBatch = 8;

inline constexpr size_t df2_align256(size_t n) noexcept {
  return (n + 255ULL) & ~size_t{255};
}

inline constexpr size_t df2_int4_g16_xq_bytes(int n_in, int max_batch) noexcept {
  const size_t slots = static_cast<size_t>(n_in / kDf2Int4Group) * static_cast<size_t>(max_batch);
  return df2_align256(slots * 4ULL * sizeof(int32_t));
}

inline constexpr size_t df2_int4_g16_xsum_bytes(int n_in, int max_batch) noexcept {
  const size_t slots = static_cast<size_t>(n_in / kDf2Int4Group) * static_cast<size_t>(max_batch);
  return df2_align256(slots * sizeof(int32_t));
}

inline constexpr size_t df2_int4_g16_sx_bytes(int n_in, int max_batch) noexcept {
  const size_t slots = static_cast<size_t>(n_in / kDf2Int4Group) * static_cast<size_t>(max_batch);
  return df2_align256(slots * sizeof(float));
}

// Total caller-owned scratch size (48 KiB = 49152 B for n_in=4096, max_batch=8).
inline constexpr size_t df2_int4_g16_scratch_bytes(int n_in, int max_batch) noexcept {
  return df2_int4_g16_xq_bytes(n_in, max_batch) +
         df2_int4_g16_xsum_bytes(n_in, max_batch) +
         df2_int4_g16_sx_bytes(n_in, max_batch);
}

// Non-owning, caller-owned preallocated scratch views (ZERO hipMalloc during capture,
// ZERO static float* s_scratch). Slice a single 256 B-aligned device allocation of
// size df2_int4_g16_scratch_bytes(n_in, max_batch) via Df2Int4G16Scratch::from_arena().
struct Df2Int4G16Scratch {
  int32_t* d_xq = nullptr;    // [n_groups, max_batch, 4] packed int8x4 (g-major)
  int32_t* d_xsum = nullptr;  // [n_groups, max_batch]    sum(xq_i8) per 16-elem group
  float* d_sx = nullptr;      // [n_groups, max_batch]    amax / 127.0f per 16-elem group
  int max_n_in = 0;
  int max_batch = 0;

  [[nodiscard]] bool valid(int n_in, int n_batch) const noexcept {
    return d_xq != nullptr && d_xsum != nullptr && d_sx != nullptr &&
           n_in > 0 && n_in <= max_n_in && n_batch > 0 && n_batch <= max_batch &&
           ((reinterpret_cast<uintptr_t>(d_xq) & 255ULL) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(d_xsum) & 255ULL) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(d_sx) & 255ULL) == 0ULL);
  }

  static Df2Int4G16Scratch from_arena(void* base_256b, int n_in, int max_batch) noexcept {
    Df2Int4G16Scratch s{};
    if (base_256b == nullptr || n_in <= 0 || max_batch <= 0) return s;
    auto* p = static_cast<uint8_t*>(base_256b);
    const size_t xq_b = df2_int4_g16_xq_bytes(n_in, max_batch);
    const size_t xsum_b = df2_int4_g16_xsum_bytes(n_in, max_batch);
    s.d_xq = reinterpret_cast<int32_t*>(p);
    s.d_xsum = reinterpret_cast<int32_t*>(p + xq_b);
    s.d_sx = reinterpret_cast<float*>(p + xq_b + xsum_b);
    s.max_n_in = n_in;
    s.max_batch = max_batch;
    return s;
  }
};

// Dispatches 2-stage INT4-G16 draft head GEMM (FWHT-128/64 + group INT8 prep ->
// g-major 2-col/thread 0-LDS 0-barrier compute). Returns false if arguments or
// scratch are invalid or n_batch is outside [2, 8] (no internal allocation ever).
bool launch_df2_draft_head_int4_g16(
    const uint32_t* d_q_pack,
    const uint16_t* d_u_pack,
    const float* d_d_row,
    const int8_t* d_signs,
    const float* d_x,
    float* d_out,
    int n_in,
    int64_t n_out,
    int64_t stride_n,
    int n_batch,
    const Df2Int4G16Scratch& scratch,
    hipStream_t stream);


// Wave s11p59: Host C++ -> HIP ABI Bridges (GSQ-RCO Mixed Wave32 & Quantized LM-Head W3).
// Non-inline declarations with single definitions in glimmer_dflash2_gfx1101.hip (zero ODR issues).
bool launch_gsq_rco_gemv_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept;

bool launch_gsq_rco_gemm_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t m_batch,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept;

bool launch_gsq_rco_gemm_f16_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const uint16_t* d_x_f16,
    float* d_y,
    int32_t m_batch,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept;

bool launch_lmhead_quant_fused_softcap_argmax_w3(
    uint32_t lmhead_quant_id,
    const uint8_t* d_w_bytes,
    const float* d_x_f32,
    float* d_part_val,
    int32_t* d_part_idx,
    int32_t* d_out_ids,
    int32_t M,
    int32_t V,
    int32_t K,
    float output_mult,
    float softcap,
    hipStream_t stream) noexcept;

bool launch_gemm_wmma_tile16_f16_splitk_1wave(
    uint32_t qtype,
    const uint8_t* d_w,
    const uint16_t* d_x_f16,
    float* d_y_part_f32,
    int M, int N, int K,
    hipStream_t stream) noexcept;

bool launch_gemm_wmma_tile16_f16_kv_pair_splitk_1wave(
    uint32_t qtype_k,
    uint32_t qtype_v,
    const uint8_t* d_wk,
    const uint8_t* d_wv,
    const uint16_t* d_x_f16,
    float* d_yk_part_f32,
    float* d_yv_part_f32,
    int M, int N, int K,
    hipStream_t stream) noexcept;

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip

#include "glimmer_df2_int4_dispatch_gfx1101.hpp"
