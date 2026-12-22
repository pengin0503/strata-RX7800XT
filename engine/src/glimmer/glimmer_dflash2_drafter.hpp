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
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace strata::glimmer::dflash2 {

// Wave s11p53: Opt-in proposer penalty alignment (RedStrata-inspired, default OFF).
inline constexpr bool kDefaultEnableProposerPenaltyAlign = false;
inline constexpr uint32_t kProposerPenaltyWindowTokens = 256U;

struct DFlash2PenaltyConfig {
  bool enable_proposer_penalty_align = kDefaultEnableProposerPenaltyAlign;
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  uint32_t penalty_window = kProposerPenaltyWindowTokens;
};

inline void apply_proposer_penalties(
    std::span<float> logits,
    std::span<const int32_t> reply_history,
    const DFlash2PenaltyConfig& cfg) noexcept {
  if (!cfg.enable_proposer_penalty_align || logits.empty() || reply_history.empty()) return;
  const float rep = (std::isfinite(cfg.repeat_penalty) && cfg.repeat_penalty > 0.0f)
                        ? cfg.repeat_penalty
                        : 1.0f;
  const float pres = std::isfinite(cfg.presence_penalty) ? cfg.presence_penalty : 0.0f;
  const float freq = std::isfinite(cfg.frequency_penalty) ? cfg.frequency_penalty : 0.0f;
  if (rep == 1.0f && pres == 0.0f && freq == 0.0f) return;
  const size_t window = (cfg.penalty_window == 0U)
                            ? reply_history.size()
                            : std::min<size_t>(reply_history.size(), cfg.penalty_window);
  const size_t start = reply_history.size() - window;
  const size_t vocab = logits.size();
  // Count unique token occurrences within the bounded window (<= 256 tokens).
  for (size_t i = start; i < reply_history.size(); ++i) {
    const int32_t tok = reply_history[i];
    if (tok < 0 || static_cast<size_t>(tok) >= vocab) continue;
    // Skip if already processed earlier in the window.
    bool seen_before = false;
    for (size_t j = start; j < i; ++j) {
      if (reply_history[j] == tok) {
        seen_before = true;
        break;
      }
    }
    if (seen_before) continue;
    uint32_t count = 1U;
    for (size_t j = i + 1U; j < reply_history.size(); ++j) {
      if (reply_history[j] == tok) ++count;
    }
    float& lv = logits[static_cast<size_t>(tok)];
    if (!std::isfinite(lv)) continue;
    if (rep != 1.0f) {
      lv = (lv > 0.0f) ? (lv / rep) : (lv * rep);
    }
    lv -= pres + freq * static_cast<float>(count);
    if (!std::isfinite(lv)) lv = 0.0f;
  }
}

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

  void set_penalty_config(const DFlash2PenaltyConfig& cfg) noexcept { penalty_cfg_ = cfg; }
  [[nodiscard]] const DFlash2PenaltyConfig& penalty_config() const noexcept { return penalty_cfg_; }
  void set_reply_history_view(std::span<const int32_t> history) noexcept { reply_history_view_ = history; }
  void clear_reply_history_view() noexcept { reply_history_view_ = {}; }

  [[nodiscard]] bool weights_valid() const noexcept {
    if (weights_.hidden_size == 0U || weights_.num_q_heads == 0U ||
        weights_.num_kv_heads == 0U || weights_.head_dim == 0U ||
        weights_.intermediate_size == 0U ||
        (weights_.num_q_heads % weights_.num_kv_heads) != 0U) {
      return false;
    }
    const size_t h = weights_.hidden_size;
    const size_t q_dim = static_cast<size_t>(weights_.num_q_heads) * weights_.head_dim;
    const size_t kv_dim = static_cast<size_t>(weights_.num_kv_heads) * weights_.head_dim;
    const size_t i_dim = weights_.intermediate_size;
    if (weights_.mask_embed.size() != h || weights_.hook_norm_w.size() != h) {
      return false;
    }
    for (const auto& lw : weights_.layers) {
      if (lw.norm_w.size() != h || lw.ffn_norm_w.size() != h ||
          lw.w_q.size() != q_dim * h || lw.w_k.size() != kv_dim * h ||
          lw.w_v.size() != kv_dim * h || lw.w_o.size() != h * q_dim ||
          lw.w_gate.size() != i_dim * h || lw.w_up.size() != i_dim * h ||
          lw.w_down.size() != h * i_dim) {
        return false;
      }
    }
    return true;
  }

  void draft_block(int32_t last_token,
                   uint32_t draft_len,
                   std::span<const float> hook_features,
                   std::vector<int32_t>& out_draft_tokens,
                   std::vector<float>& out_draft_probs) override {
    out_draft_tokens.clear();
    out_draft_probs.clear();
    if (!shared_.valid() || !weights_valid() || draft_len == 0U ||
        weights_.hidden_size != shared_.hidden_size) {
      return;
    }

    const uint32_t snapped = snap_draft_len_to_wmma_ladder(draft_len);
    const uint32_t actual_k = std::min(draft_len, snapped);
    if (actual_k == 0U) return;

    const size_t h = weights_.hidden_size;
    const size_t m = static_cast<size_t>(actual_k) + 1U;  // [anchor, mask_1..mask_k]

    // Wave s11p37: reuse member scratch buffers across draft_block() calls (zero per-call heap churn).
    const size_t q_dim_init = static_cast<size_t>(weights_.num_q_heads) * weights_.head_dim;
    const size_t kv_dim_init = static_cast<size_t>(weights_.num_kv_heads) * weights_.head_dim;
    thread_local ScratchBuffers scratch_;
    scratch_.ensure(m, h, q_dim_init, kv_dim_init, weights_.intermediate_size, shared_.vocab_size);

    // 1. Project 5-slot target hook features -> [H] context vector via Centered RMSNorm
    auto& hook_ctx = scratch_.hook_ctx;
    std::fill(hook_ctx.begin(), hook_ctx.begin() + static_cast<std::ptrdiff_t>(h), 0.0f);
    const size_t hook_in_dim = static_cast<size_t>(weights_.num_hooks) * h;
    if (hook_features.size() >= hook_in_dim && weights_.hook_proj_w.size() == h * hook_in_dim) {
      matvec_span(weights_.hook_proj_w, hook_features.data(), scratch_.hook_normed.data(), h, hook_in_dim);
      cpu::centered_rmsnorm(
          std::span<const float>(scratch_.hook_normed.data(), h),
          weights_.hook_norm_w,
          std::span<float>(hook_ctx.data(), h),
          GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
    }

    // 2. Build parallel block [anchor_embed, mask_embed + pos_bias + hook_ctx ...]
    auto& seq = scratch_.seq;
    std::fill(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(m * h), 0.0f);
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

    auto& normed = scratch_.normed;
    auto& q_buf = scratch_.q_buf;
    auto& k_buf = scratch_.k_buf;
    auto& v_buf = scratch_.v_buf;
    auto& attn_out = scratch_.attn_out;
    auto& proj_out = scratch_.proj_out;
    auto& gate = scratch_.gate;
    auto& up = scratch_.up;
    auto& ffn_mid = scratch_.ffn_mid;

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
      std::fill(attn_out.begin(), attn_out.begin() + static_cast<std::ptrdiff_t>(m * q_dim), 0.0f);
      const size_t total_kv = m + 1U;
      auto& scores = scratch_.scores;
      std::fill(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(total_kv), 0.0f);
      for (size_t t = 0; t < m; ++t) {
        for (size_t qh = 0; qh < weights_.num_q_heads; ++qh) {
          const size_t kvh = qh / gqa;
          const float* qp = q_buf.data() + t * q_dim + qh * weights_.head_dim;
          float max_s = -std::numeric_limits<float>::infinity();
          for (size_t s = 0; s < total_kv; ++s) {
            const float* kp = k_buf.data() + s * kv_dim + kvh * weights_.head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < weights_.head_dim; ++d) dot += qp[d] * kp[d];
            const float sc = dot * inv_sqrt_d;
            scores[s] = std::isfinite(sc) ? sc : -std::numeric_limits<float>::infinity();
            if (std::isfinite(scores[s]) && scores[s] > max_s) max_s = scores[s];
          }
          float sum_e = 0.0f;
          if (std::isfinite(max_s)) {
            for (size_t s = 0; s < total_kv; ++s) {
              const float d = scores[s] - max_s;
              const float e = (std::isfinite(scores[s]) && d > -88.0f) ? std::exp(d) : 0.0f;
              scores[s] = std::isfinite(e) ? e : 0.0f;
              sum_e += scores[s];
            }
          } else {
            for (size_t s = 0; s < total_kv; ++s) scores[s] = 0.0f;
          }
          const float inv_e = (sum_e > 0.0f && std::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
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
          const float g = std::isfinite(gate[j]) ? std::clamp(gate[j], -88.0f, 88.0f) : 0.0f;
          const float sg = 1.0f / (1.0f + std::exp(-g));
          ffn_mid[j] = (g * sg) * (std::isfinite(up[j]) ? up[j] : 0.0f);
        }
        matvec(lw.w_down, ffn_mid.data(), proj_out.data(), h, i_dim);
        for (size_t d = 0; d < h; ++d) seq[t * h + d] += proj_out[d];
      }
    }

    // 4. Shared target Output RMSNorm (0.0 shift) + Shared target LM Head -> greedy tokens + probs
    auto& final_h = scratch_.final_h;
    auto& logits = scratch_.logits;
    out_draft_tokens.reserve(actual_k);
    out_draft_probs.reserve(actual_k);

    for (size_t pos = 1U; pos < m; ++pos) {
      cpu::centered_rmsnorm(std::span<const float>(seq.data() + pos * h, h),
                            shared_.output_norm_w, final_h, GlimmerConfig::kPreNormEps, GlimmerConfig::kOutputNormWeightShift);
      matvec_span(shared_.lm_head, final_h.data(), logits.data(), shared_.vocab_size, h);
      cpu::apply_final_logit_softcap(logits, GlimmerConfig::kOutputMultiplier, GlimmerConfig::kFinalLogitSoftcap);
      if (penalty_cfg_.enable_proposer_penalty_align && !reply_history_view_.empty()) {
        apply_proposer_penalties(
            std::span<float>(logits.data(), shared_.vocab_size),
            reply_history_view_,
            penalty_cfg_);
      }

      int32_t best_id = 0;
      float max_l = -std::numeric_limits<float>::infinity();
      bool found_finite = false;
      for (uint32_t v = 0U; v < shared_.vocab_size; ++v) {
        const float lv = logits[v];
        if (std::isfinite(lv) && (!found_finite || lv > max_l)) {
          max_l = lv;
          best_id = static_cast<int32_t>(v);
          found_finite = true;
        }
      }
      double sum_exp = 0.0;
      if (found_finite) {
        for (uint32_t v = 0U; v < shared_.vocab_size; ++v) {
          const float lv = logits[v];
          if (std::isfinite(lv)) {
            sum_exp += std::exp(static_cast<double>(lv) - static_cast<double>(max_l));
          }
        }
      }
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
#if defined(__AVX2__) && defined(__FMA__)
    for (size_t r = 0; r < rows; ++r) {
      const float* wr = w.data() + r * cols;
      __m256 acc0 = _mm256_setzero_ps();
      __m256 acc1 = _mm256_setzero_ps();
      size_t c = 0;
      for (; c + 16 <= cols; c += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c + 8), _mm256_loadu_ps(x + c + 8), acc1);
      }
      for (; c + 8 <= cols; c += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), acc0);
      }
      acc0 = _mm256_add_ps(acc0, acc1);
      __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
      s = _mm_add_ps(s, _mm_movehl_ps(s, s));
      s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
      float sum = _mm_cvtss_f32(s);
      for (; c < cols; ++c) sum += wr[c] * x[c];
      y[r] = std::isfinite(sum) ? sum : 0.0f;
    }
#else
    for (size_t r = 0; r < rows; ++r) {
      double acc = 0.0;
      const float* wr = w.data() + r * cols;
      for (size_t c = 0; c < cols; ++c) {
        acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
      }
      y[r] = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
    }
#endif
  }

  struct ScratchBuffers {
    std::vector<float> hook_ctx;
    std::vector<float> hook_normed;
    std::vector<float> seq;
    std::vector<float> normed;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_out;
    std::vector<float> proj_out;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> ffn_mid;
    std::vector<float> scores;
    std::vector<float> final_h;
    std::vector<float> logits;

    void ensure(size_t m, size_t h, size_t q_dim, size_t kv_dim, size_t i_dim, size_t vocab) {
      auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n, 0.0f); };
      grow(hook_ctx, h);
      grow(hook_normed, h);
      grow(seq, m * h);
      grow(normed, m * h);
      grow(q_buf, m * q_dim);
      grow(k_buf, (m + 1U) * kv_dim);
      grow(v_buf, (m + 1U) * kv_dim);
      grow(attn_out, m * q_dim);
      grow(proj_out, h);
      grow(gate, i_dim);
      grow(up, i_dim);
      grow(ffn_mid, i_dim);
      grow(scores, m + 1U);
      grow(final_h, h);
      grow(logits, vocab);
    }
  };

  DFlash2DrafterWeightsF32 weights_;
  SharedTargetEmbeddingViews shared_;
  DFlash2PenaltyConfig penalty_cfg_{};
  std::span<const int32_t> reply_history_view_{};

};

}  // namespace strata::glimmer::dflash2
