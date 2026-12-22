#pragma once

#include "glimmer_config.hpp"
#include "glimmer_hybrid_kv_cache.hpp"
#include "glimmer_layer_offload_prefetch.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace strata::glimmer::cpu {

struct CpuZen5Schedule {
  uint32_t l2_row_tile = 16U;
  uint32_t nta_prefetch_lines = 12U;
  bool has_vpdpbssd = false;
};

[[nodiscard]] CpuZen5Schedule plan_zen5_matmul_schedule(size_t in_dim) noexcept;

// Centered RMSNorm: y[i] = (x[i] / rms(x, eps)) * (weight_shift + w[i])
// For Muse Glimmer 1.5:
//   - Pre-attention / pre-FFN norms: eps = 1e-5, weight_shift = 1.0f
//   - Post-attention / post-FFN norms: eps = 1e-8, weight_shift = 1.0f
//   - Final output_norm: eps = 1e-5, weight_shift = 0.0f
void centered_rmsnorm(std::span<const float> x,
                      std::span<const float> w,
                      std::span<float> y,
                      float eps,
                      float weight_shift) noexcept;

// Weightless per-head RMSNorm + optional split-half NeoX RoPE (local SWA layers only).
// For Q heads, scales output by (qk_scale_factor / sqrt(head_dim)).
void qk_norm_and_rope_head(std::span<float> head_vec,
                           uint32_t abs_pos,
                           bool is_query,
                           bool apply_rope,
                           float rope_theta = GlimmerConfig::kRopeThetaLocal,
                           float eps = GlimmerConfig::kPreNormEps,
                           float qk_scale_factor = GlimmerConfig::kQkScaleFactor) noexcept;

// 16:1 GQA single-token decode attention + elementwise sigmoid(gate_act) * attn_out.
// q_scaled: [num_q_heads * head_dim] (already QK-normed & scaled by qk_scale_factor / sqrt(d))
// k_cache, v_cache: [seq_len * num_kv_heads * head_dim]
// gate_act: [num_q_heads * head_dim] (output of self_attn.gate_proj(x_norm))
// out: [num_q_heads * head_dim]
void gated_gqa_decode_f32(std::span<const float> q_scaled,
                          std::span<const float> k_cache,
                          std::span<const float> v_cache,
                          std::span<const float> gate_act,
                          std::span<float> out,
                          uint32_t seq_len,
                          uint32_t num_q_heads,
                          uint32_t num_kv_heads,
                          uint32_t head_dim,
                          uint32_t swa_window_or_zero) noexcept;

// SwiGLU elementwise activation: out[i] = silu(gate[i]) * up[i]
void swiglu_f32(std::span<const float> gate,
                std::span<const float> up,
                std::span<float> out) noexcept;

// Final LM-head logit scaling & softcapping:
// logits[i] = softcap * tanh((logits[i] * output_multiplier) / softcap)
void apply_final_logit_softcap(std::span<float> logits,
                               float output_multiplier = GlimmerConfig::kOutputMultiplier,
                               float softcap = GlimmerConfig::kFinalLogitSoftcap) noexcept;

// Dense row-major matrix-vector product: y[o] = sum_k W[o * k_dim + k] * x[k]
void matmul_f32(std::span<const float> w_row_major,
                std::span<const float> x,
                std::span<float> y,
                size_t out_dim,
                size_t in_dim) noexcept;

// Residual add: dst[i] += src[i] (sanitizing non-finite inputs)
void add_inplace_f32(std::span<float> dst, std::span<const float> src) noexcept;

// Numerically stable softmax over logits into probs (sums to 1.0)
void softmax_f32(std::span<const float> logits, std::span<float> probs) noexcept;

// Deterministic top-k / top-p sampler (temperature <= 0 => greedy argmax)
[[nodiscard]] int32_t sample_top_k_top_p(std::span<const float> logits,
                                         float temperature,
                                         uint32_t top_k,
                                         float top_p,
                                         uint64_t& rng_state) noexcept;

// Self-contained numerical verification of all Glimmer 1.5 CPU reference ops.
[[nodiscard]] bool run_cpu_backend_self_test(std::string* err = nullptr);

}  // namespace strata::glimmer::cpu
