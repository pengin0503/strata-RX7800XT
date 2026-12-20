#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 6: Concrete 5-Layer Block-Diffusion DFlash-2 Drafter
//
// Implements IDFlash2Drafter:
//   - Fused hook projection [H, 5*H] -> Centered RMSNorm
//   - 5-layer block-diffusion transformer:
//       * Parallel bidirectional GQA self-attention over [anchor, mask_1..mask_{M-1}]
//       * 5-slot target hook cross-attention
//       * SwiGLU FFN
//   - Zero-copy SharedTargetEmbeddingViews borrowing target tok_embeddings,
//     output_norm_w, and lm_head (saves ~5.01 GiB FP16 on 30B).
//   - snap_draft_len_to_wmma_ladder({0, 4, 7, 11, 15} <-> M in {1, 5, 8, 12, 16})
//   - make_tiny_synthetic() for deterministic CPU CI tests.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_cpu_backend.hpp"
#include "glimmer_runtime_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace strata::glimmer::dflash2 {

// Snaps raw draft length onto the gfx1101 WMMA verify width ladder:
// draft_len in {0, 4, 7, 11, 15} -> verify width M = draft_len + 1 in {1, 5, 8, 12, 16}.
[[nodiscard]] constexpr uint32_t snap_draft_len_to_wmma_ladder(uint32_t raw_draft_len) noexcept {
  if (raw_draft_len == 0U) return 0U;
  if (raw_draft_len <= 4U) return 4U;
  if (raw_draft_len <= 7U) return 7U;
  if (raw_draft_len <= 11U) return 11U;
  return 15U;
}

struct SharedTargetEmbeddingViews {
  uint32_t vocab_size = 0U;
  uint32_t hidden_size = 0U;
  std::span<const float> tok_embeddings;  // [V, H] borrowed zero-copy
  std::span<const float> output_norm_w;   // [H]    borrowed zero-copy
  std::span<const float> lm_head;         // [V, H] borrowed zero-copy

  [[nodiscard]] bool valid() const noexcept {
    if (vocab_size == 0U || hidden_size == 0U) return false;
    const size_t vh = static_cast<size_t>(vocab_size) * hidden_size;
    return tok_embeddings.size() == vh && output_norm_w.size() == hidden_size &&
           lm_head.size() == vh;
  }
};

struct DFlash2LayerWeightsF32 {
  std::vector<float> norm_w;       // [H]
  std::vector<float> w_q;          // [QDim, H]
  std::vector<float> w_k;          // [KvDim, H]
  std::vector<float> w_v;          // [KvDim, H]
  std::vector<float> w_o;          // [H, QDim]
  std::vector<float> ffn_norm_w;   // [H]
  std::vector<float> w_gate;       // [I, H]
  std::vector<float> w_up;         // [I, H]
  std::vector<float> w_down;       // [H, I]
};

struct DFlash2DrafterWeightsF32 {
  uint32_t num_layers = 5U;
  uint32_t hidden_size = 64U;
  uint32_t intermediate_size = 128U;
  uint32_t num_q_heads = 4U;
  uint32_t num_kv_heads = 2U;
  uint32_t head_dim = 16U;
  uint32_t num_hooks = DFlash2Config::kNumHookLayers;
  std::vector<float> hook_proj_w;    // [H, num_hooks * H]
  std::vector<float> hook_norm_w;    // [H]
  std::vector<float> mask_embed;     // [H]
  std::vector<DFlash2LayerWeightsF32> layers;
};

class GlimmerDFlash2Drafter final : public runtime::IDFlash2Drafter {
 public:
  GlimmerDFlash2Drafter(DFlash2DrafterWeightsF32 weights,
                        SharedTargetEmbeddingViews shared_views)
      : weights_(std::move(weights)), shared_(shared_views) {}

  void draft_block(int32_t last_token,
                   uint32_t draft_len,
                   std::span<const float> hook_features,
                   std::vector<int32_t>& out_draft_tokens,
                   std::vector<float>& out_draft_probs) override {
    out_draft_tokens.clear();
    out_draft_probs.clear();
    if (!shared_.valid() || draft_len == 0U || weights_.hidden_size != shared_.hidden_size) {
      return;
    }

    const uint32_t snapped = snap_draft_len_to_wmma_ladder(draft_len);
    const uint32_t actual_k = std::min(draft_len, snapped);
    if (actual_k == 0U) return;

    const size_t h = weights_.hidden_size;
    const size_t m = static_cast<size_t>(actual_k) + 1U;  // [anchor, mask_1..mask_k]

    // 1. Project 5-slot target hook features -> [H] context vector via Centered RMSNorm
    std::vector<float> hook_ctx(h, 0.0f);
    const size_t hook_in_dim = static_cast<size_t>(weights_.num_hooks) * h;
    if (hook_features.size() >= hook_in_dim && weights_.hook_proj_w.size() == h * hook_in_dim) {
      for (size_t r = 0; r < h; ++r) {
        double acc = 0.0;
        const float* wrow = weights_.hook_proj_w.data() + r * hook_in_dim;
        for (size_t c = 0; c < hook_in_dim; ++c) {
          acc += static_cast<double>(wrow[c]) * static_cast<double>(hook_features[c]);
        }
        hook_ctx[r] = static_cast<float>(acc);
      }
      std::vector<float> normed(h, 0.0f);
      cpu::centered_rmsnorm(hook_ctx, weights_.hook_norm_w, normed, GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
      hook_ctx.swap(normed);
    }

    // 2. Build parallel block [anchor_embed, mask_embed + pos_bias + hook_ctx ...]
    std::vector<float> seq(m * h, 0.0f);
    const uint32_t anchor_tok =
        (last_token >= 0 && static_cast<uint32_t>(last_token) < shared_.vocab_size)
            ? static_cast<uint32_t>(last_token)
            : 0U;
    const float* anchor_ptr = shared_.tok_embeddings.data() + static_cast<size_t>(anchor_tok) * h;
    std::copy(anchor_ptr, anchor_ptr + h, seq.data());

    for (size_t pos = 1U; pos < m; ++pos) {
      float* dst = seq.data() + pos * h;
      const float pos_scale = 0.05f * static_cast<float>(pos);
      for (size_t d = 0; d < h; ++d) {
        dst[d] = weights_.mask_embed[d] + hook_ctx[d] + pos_scale * anchor_ptr[d];
      }
    }

    // 3. Run 5-layer bidirectional block-diffusion transformer
    const size_t q_dim = static_cast<size_t>(weights_.num_q_heads) * weights_.head_dim;
    const size_t kv_dim = static_cast<size_t>(weights_.num_kv_heads) * weights_.head_dim;
    const size_t gqa = weights_.num_q_heads / std::max(1U, weights_.num_kv_heads);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(weights_.head_dim));
    const size_t i_dim = weights_.intermediate_size;

    std::vector<float> normed(m * h);
    std::vector<float> q_buf(m * q_dim);
    std::vector<float> k_buf((m + 1U) * kv_dim);  // m self tokens + 1 hook context slot
    std::vector<float> v_buf((m + 1U) * kv_dim);
    std::vector<float> attn_out(m * q_dim);
    std::vector<float> proj_out(h);
    std::vector<float> gate(i_dim), up(i_dim), ffn_mid(i_dim);

    for (const auto& lw : weights_.layers) {
      for (size_t t = 0; t < m; ++t) {
        cpu::centered_rmsnorm(std::span<const float>(seq.data() + t * h, h), lw.norm_w,
                              std::span<float>(normed.data() + t * h, h),
                              GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
        matvec(lw.w_q, normed.data() + t * h, q_buf.data() + t * q_dim, q_dim, h);
        matvec(lw.w_k, normed.data() + t * h, k_buf.data() + t * kv_dim, kv_dim, h);
        matvec(lw.w_v, normed.data() + t * h, v_buf.data() + t * kv_dim, kv_dim, h);
      }
      // Cross-attention KV slot from projected 5-layer hook context
      matvec(lw.w_k, hook_ctx.data(), k_buf.data() + m * kv_dim, kv_dim, h);
      matvec(lw.w_v, hook_ctx.data(), v_buf.data() + m * kv_dim, kv_dim, h);

      // Bidirectional GQA self-attention + hook cross-attention
      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      const size_t total_kv = m + 1U;
      std::vector<float> scores(total_kv, 0.0f);
      for (size_t t = 0; t < m; ++t) {
        for (size_t qh = 0; qh < weights_.num_q_heads; ++qh) {
          const size_t kvh = qh / gqa;
          const float* qp = q_buf.data() + t * q_dim + qh * weights_.head_dim;
          float max_s = -std::numeric_limits<float>::infinity();
          for (size_t s = 0; s < total_kv; ++s) {
            const float* kp = k_buf.data() + s * kv_dim + kvh * weights_.head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < weights_.head_dim; ++d) dot += qp[d] * kp[d];
            scores[s] = dot * inv_sqrt_d;
            max_s = std::max(max_s, scores[s]);
          }
          float sum_e = 0.0f;
          for (size_t s = 0; s < total_kv; ++s) {
            scores[s] = std::exp(scores[s] - max_s);
            sum_e += scores[s];
          }
          const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
          float* op = attn_out.data() + t * q_dim + qh * weights_.head_dim;
          for (size_t s = 0; s < total_kv; ++s) {
            const float w = scores[s] * inv_e;
            const float* vp = v_buf.data() + s * kv_dim + kvh * weights_.head_dim;
            for (size_t d = 0; d < weights_.head_dim; ++d) op[d] += w * vp[d];
          }
        }
        matvec(lw.w_o, attn_out.data() + t * q_dim, proj_out.data(), h, q_dim);
        for (size_t d = 0; d < h; ++d) seq[t * h + d] += proj_out[d];

        // SwiGLU FFN
        cpu::centered_rmsnorm(std::span<const float>(seq.data() + t * h, h), lw.ffn_norm_w,
                              std::span<float>(normed.data() + t * h, h),
                              GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
        matvec(lw.w_gate, normed.data() + t * h, gate.data(), i_dim, h);
        matvec(lw.w_up, normed.data() + t * h, up.data(), i_dim, h);
        for (size_t j = 0; j < i_dim; ++j) {
          const float sg = 1.0f / (1.0f + std::exp(-gate[j]));
          ffn_mid[j] = (gate[j] * sg) * up[j];
        }
        matvec(lw.w_down, ffn_mid.data(), proj_out.data(), h, i_dim);
        for (size_t d = 0; d < h; ++d) seq[t * h + d] += proj_out[d];
      }
    }

    // 4. Shared target Output RMSNorm (0.0 shift) + Shared target LM Head -> greedy tokens + probs
    std::vector<float> final_h(h);
    std::vector<float> logits(shared_.vocab_size);
    out_draft_tokens.reserve(actual_k);
    out_draft_probs.reserve(actual_k);

    for (size_t pos = 1U; pos < m; ++pos) {
      cpu::centered_rmsnorm(std::span<const float>(seq.data() + pos * h, h),
                            shared_.output_norm_w, final_h, GlimmerConfig::kPreNormEps, GlimmerConfig::kOutputNormWeightShift);
      matvec_span(shared_.lm_head, final_h.data(), logits.data(), shared_.vocab_size, h);
      cpu::apply_final_logit_softcap(logits, GlimmerConfig::kOutputMultiplier, GlimmerConfig::kFinalLogitSoftcap);

      int32_t best_id = 0;
      float max_l = logits[0];
      for (uint32_t v = 1U; v < shared_.vocab_size; ++v) {
        if (logits[v] > max_l) {
          max_l = logits[v];
          best_id = static_cast<int32_t>(v);
        }
      }
      double sum_exp = 0.0;
      for (float l : logits) sum_exp += std::exp(static_cast<double>(l - max_l));
      const float prob = (sum_exp > 0.0 && std::isfinite(sum_exp))
                             ? static_cast<float>(1.0 / sum_exp)
                             : 0.0f;
      out_draft_tokens.push_back(best_id);
      out_draft_probs.push_back(std::clamp(prob, 0.0f, 1.0f));
    }
  }

  // Deterministic 5-layer tiny drafter sharing target embeddings zero-copy.
  [[nodiscard]] static GlimmerDFlash2Drafter make_tiny_synthetic(
      const runtime::GlimmerModelWeightsF32& target) {
    DFlash2DrafterWeightsF32 w{};
    w.num_layers = 5U;
    w.hidden_size = target.cfg.hidden_size;
    w.intermediate_size = target.cfg.intermediate_size;
    w.num_q_heads = target.cfg.num_q_heads;
    w.num_kv_heads = target.cfg.num_kv_heads;
    w.head_dim = target.cfg.head_dim;
    w.num_hooks = DFlash2Config::kNumHookLayers;

    auto fill_det = [](std::vector<float>& dst, float scale, uint32_t seed) {
      uint32_t s = seed;
      for (float& x : dst) {
        s = s * 1664525U + 1013904223U;
        const float u = static_cast<float>((s >> 8U) & 0xFFFFU) / 32768.0f - 1.0f;
        x = u * scale;
      }
    };

    const size_t h = w.hidden_size;
    const size_t q_dim = static_cast<size_t>(w.num_q_heads) * w.head_dim;
    const size_t kv_dim = static_cast<size_t>(w.num_kv_heads) * w.head_dim;
    const size_t i_dim = w.intermediate_size;

    w.hook_proj_w.resize(h * static_cast<size_t>(w.num_hooks) * h);
    fill_det(w.hook_proj_w, 0.04f, 701U);
    w.hook_norm_w.assign(h, 0.0f);
    w.mask_embed.resize(h);
    fill_det(w.mask_embed, 0.10f, 709U);

    w.layers.resize(w.num_layers);
    for (uint32_t l = 0; l < w.num_layers; ++l) {
      auto& lw = w.layers[l];
      lw.norm_w.assign(h, 0.0f);
      lw.ffn_norm_w.assign(h, 0.0f);
      lw.w_q.resize(q_dim * h);
      lw.w_k.resize(kv_dim * h);
      lw.w_v.resize(kv_dim * h);
      lw.w_o.resize(h * q_dim);
      lw.w_gate.resize(i_dim * h);
      lw.w_up.resize(i_dim * h);
      lw.w_down.resize(h * i_dim);
      const uint32_t base = 800U + l * 23U;
      fill_det(lw.w_q, 0.06f, base + 1U);
      fill_det(lw.w_k, 0.06f, base + 2U);
      fill_det(lw.w_v, 0.06f, base + 3U);
      fill_det(lw.w_o, 0.06f, base + 4U);
      fill_det(lw.w_gate, 0.06f, base + 5U);
      fill_det(lw.w_up, 0.06f, base + 6U);
      fill_det(lw.w_down, 0.06f, base + 7U);
    }

    SharedTargetEmbeddingViews views{
        target.cfg.vocab_size,
        target.cfg.hidden_size,
        target.tok_embeddings,
        target.output_norm_w,
        target.lm_head,
    };
    return GlimmerDFlash2Drafter(std::move(w), views);
  }

 private:
  static void matvec(const std::vector<float>& w,
                     const float* x,
                     float* y,
                     size_t rows,
                     size_t cols) noexcept {
    matvec_span(w, x, y, rows, cols);
  }

  static void matvec_span(std::span<const float> w,
                          const float* x,
                          float* y,
                          size_t rows,
                          size_t cols) noexcept {
    for (size_t r = 0; r < rows; ++r) {
      double acc = 0.0;
      const float* wr = w.data() + r * cols;
      for (size_t c = 0; c < cols; ++c) {
        acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
      }
      y[r] = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
    }
  }

  DFlash2DrafterWeightsF32 weights_;
  SharedTargetEmbeddingViews shared_;
};

}  // namespace strata::glimmer::dflash2
