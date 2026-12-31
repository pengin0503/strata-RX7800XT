#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::nemochonk {

// Configuration for NemoChonk GDP (Gated DeltaProduct, Householder-3) recurrent replay layer.
// Ports ggml-org/llama.cpp#35025 (in-place recurrent replay for zero-checkpoint-restore MTP
// rollback) with exact upstream GDP step math from ggml-org/llama.cpp#35028.
struct GdpReplayConfig {
  uint32_t dim = kDim;
  uint32_t num_qk_heads = kGdpNumQkHeads;
  uint32_t num_v_heads = kGdpNumVHeads;
  uint32_t qk_dim = kGdpQkDim;
  uint32_t v_dim = kGdpVDim;
  uint32_t conv_kernel = kGdpConvKernel;       // k = 4
  uint32_t n_upd = kGdpHouseholderOrder;       // 3 updates per token
  uint32_t n_rs_seq = 3U;                      // Max speculative rollback window; pending capacity = (n_rs_seq + 1) * 3
  float l2_norm_eps = 1.0e-6f;                 // L2-norm epsilon for q and k
  float rms_norm_eps = 1.0e-6f;                // Per-head RMSNorm epsilon
  float ssm_decay_min = -20.0f;                // Lower clamp for log-space decay g in [ssm_decay_min, 0.0]
  bool conv_apply_silu = true;                 // Apply SiLU after depthwise causal conv1d

  bool valid() const noexcept {
    if (dim == 0U || num_qk_heads == 0U || num_v_heads == 0U ||
        (num_v_heads % num_qk_heads != 0U) || qk_dim == 0U || v_dim == 0U ||
        conv_kernel < 1U || n_upd != kGdpHouseholderOrder ||
        !std::isfinite(l2_norm_eps) || l2_norm_eps <= 0.0f ||
        !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f ||
        !std::isfinite(ssm_decay_min) || ssm_decay_min > 0.0f) {
      return false;
    }
    auto checked_mul = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
      if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
      out = a * b;
      return true;
    };
    const uint64_t u32_max = std::numeric_limits<uint32_t>::max();
    const uint64_t sz_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t pend_tok = static_cast<uint64_t>(n_rs_seq) + 1ULL;
    uint64_t pend_upd = 0ULL;
    uint64_t qk_tot = 0ULL, v_tot = 0ULL, k_tot = 0ULL, v_upd_tot = 0ULL, qkv_tot = 0ULL;
    uint64_t state_plane = 0ULL, state_tot = 0ULL, conv_tot = 0ULL;
    uint64_t w_qkv_tot = 0ULL, w_out_tot = 0ULL, w_head_tot = 0ULL;
    uint64_t pend_k_tot = 0ULL, pend_v_tot = 0ULL;
    if (!checked_mul(pend_tok, static_cast<uint64_t>(n_upd), pend_upd) ||
        pend_tok > u32_max || pend_upd > u32_max) {
      return false;
    }
    if (!checked_mul(num_qk_heads, qk_dim, qk_tot) || qk_tot > u32_max ||
        !checked_mul(num_v_heads, v_dim, v_tot) || v_tot > u32_max ||
        !checked_mul(static_cast<uint64_t>(n_upd), qk_tot, k_tot) || k_tot > u32_max ||
        !checked_mul(static_cast<uint64_t>(n_upd), v_tot, v_upd_tot) || v_upd_tot > u32_max ||
        qk_tot > u32_max - k_tot ||
        (qk_tot + k_tot) > u32_max - v_upd_tot) {
      return false;
    }
    qkv_tot = qk_tot + k_tot + v_upd_tot;
    if (!checked_mul(qk_dim, v_dim, state_plane) ||
        !checked_mul(num_v_heads, state_plane, state_tot) || state_tot > sz_max ||
        !checked_mul(qkv_tot, static_cast<uint64_t>(conv_kernel - 1U), conv_tot) || conv_tot > sz_max ||
        !checked_mul(qkv_tot, dim, w_qkv_tot) || w_qkv_tot > sz_max ||
        !checked_mul(v_tot, dim, w_out_tot) || w_out_tot > sz_max ||
        !checked_mul(num_v_heads, dim, w_head_tot) || w_head_tot > sz_max ||
        !checked_mul(pend_upd, qk_dim, pend_k_tot) || pend_k_tot > sz_max ||
        !checked_mul(pend_upd, v_dim, pend_v_tot) || pend_v_tot > sz_max) {
      return false;
    }
    return true;
  }

  uint32_t max_pending_tokens() const noexcept {
    const uint64_t v = static_cast<uint64_t>(n_rs_seq) + 1ULL;
    return static_cast<uint32_t>(std::min<uint64_t>(v, std::numeric_limits<uint32_t>::max()));
  }
  uint32_t max_pending_updates() const noexcept {
    const uint64_t v = (static_cast<uint64_t>(n_rs_seq) + 1ULL) * static_cast<uint64_t>(n_upd);
    return static_cast<uint32_t>(std::min<uint64_t>(v, std::numeric_limits<uint32_t>::max()));
  }
};

// Layer weights for a single NemoChonk GDP sublayer (#35028).
struct GdpLayerWeights {
  const float* conv_weight = nullptr; // [dim, conv_kernel] (oldest tap j=0 .. current tap j=k-1)
  const float* conv_bias = nullptr;   // [dim] (optional)
  const float* w_q = nullptr;         // [num_qk_heads * qk_dim, dim]
  const float* w_k = nullptr;         // [num_qk_heads * n_upd * qk_dim, dim]
  const float* w_v = nullptr;         // [num_v_heads * n_upd * v_dim, dim]
  const float* w_beta = nullptr;      // [num_v_heads * n_upd, dim]
  const float* w_decay = nullptr;     // [num_v_heads, dim]
  const float* dt_bias = nullptr;     // [num_v_heads] (optional; 0.0f if null)
  const float* a_log = nullptr;       // [num_v_heads] (optional; 0.0f -> exp(0)=1 if null)
  const float* wo_gate = nullptr;     // [num_v_heads * v_dim, dim]
  const float* ssm_norm = nullptr;    // [v_dim] (optional; 1.0f if null)
  const float* w_out = nullptr;       // [dim, num_v_heads * v_dim]

  bool valid() const noexcept {
    return conv_weight != nullptr && w_q != nullptr && w_k != nullptr && w_v != nullptr &&
           w_beta != nullptr && w_decay != nullptr && wo_gate != nullptr && w_out != nullptr;
  }
};

// Telemetry counters for recurrent replay verification.
struct GdpReplayStats {
  uint64_t checkpoint_restores = 0; // Must remain 0 under recurrent replay
  uint64_t replayed_updates = 0;    // Actual delta-rule updates recomputed on partial acceptance
  uint64_t full_accept_swaps = 0;  // Commit already-computed recurrent state without replay
  uint64_t accepted_tokens = 0;     // Total committed/accepted tokens
  uint64_t speculative_calls = 0;   // Number of step_speculative() calls
  uint64_t speculative_drafted = 0; // Total speculative draft tokens evaluated
  uint64_t sequential_tokens = 0;   // Total tokens processed via step_sequential()
};

namespace detail {

inline float sanitize_f32(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

inline float safe_sigmoid_f32(float x) noexcept {
  if (std::isnan(x)) {
    return 0.5f;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0f) ? 1.0f : 0.0f;
  }
  if (x >= 0.0f) {
    return 1.0f / (1.0f + std::exp(-x));
  }
  const float ex = std::exp(x);
  return ex / (1.0f + ex);
}

inline float safe_silu_f32(float x) noexcept {
  if (std::isnan(x)) {
    return 0.0f;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0f) ? 104.0f : 0.0f;
  }
  return x * safe_sigmoid_f32(x);
}

inline float safe_softplus_f32(float x) noexcept {
  if (std::isnan(x)) {
    return 0.0f;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0f) ? 104.0f : 0.0f;
  }
  const float ax = std::fabs(x);
  return std::log1p(std::exp(-ax)) + std::fmax(x, 0.0f);
}

// Exact upstream #35028 log-space decay:
//   g = clamp(softplus(w_decay(x) + dt_bias) * (-exp(A_log)), ssm_decay_min, 0.0)
inline float compute_gdp_decay_g(float decay_proj,
                                 float dt_bias,
                                 float a_log,
                                 float ssm_decay_min) noexcept {
  const float sp = safe_softplus_f32(sanitize_f32(decay_proj) + sanitize_f32(dt_bias));
  const float safe_a_log = std::clamp(sanitize_f32(a_log), -40.0f, 40.0f);
  const float neg_exp_a = -std::exp(safe_a_log);
  const float raw_g = sp * neg_exp_a;
  if (!std::isfinite(raw_g)) {
    return ssm_decay_min;
  }
  return std::clamp(raw_g, ssm_decay_min, 0.0f);
}

inline void l2_normalize_f32(const float* in, float* out, uint32_t n, float eps) noexcept {
  double sum_sq = 0.0;
  for (uint32_t i = 0U; i < n; ++i) {
    const float v = sanitize_f32(in[i]);
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float inv_norm =
      static_cast<float>(1.0 / std::sqrt(sum_sq + static_cast<double>(eps)));
  for (uint32_t i = 0U; i < n; ++i) {
    out[i] = sanitize_f32(in[i]) * inv_norm;
  }
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
  double acc = 0.0;
  for (uint32_t i = 0U; i < n; ++i) {
    acc += static_cast<double>(sanitize_f32(a[i])) * static_cast<double>(sanitize_f32(b[i]));
  }
  return sanitize_f32(static_cast<float>(acc));
}

inline void gemv_f32(const float* mat,
                     const float* vec,
                     float* out,
                     uint32_t rows,
                     uint32_t cols) noexcept {
  for (uint32_t r = 0U; r < rows; ++r) {
    const float* row = mat + static_cast<size_t>(r) * static_cast<size_t>(cols);
    out[r] = dot_f32(row, vec, cols);
  }
}

} // namespace detail

// In-place GDP Householder-3 recurrent replay engine for a single NemoChonk GDP layer.
//
// Maintains:
//   - One committed recurrent state S: [num_v_heads, v_dim, qk_dim]
//   - One committed causal conv1d history window: [conv_kernel - 1, dim]
//   - Pending ring/slot buffers for speculative decoding (capacity = (n_rs_seq + 1) * 3 updates):
//       pk:  [(n_rs_seq + 1) * 3, num_qk_heads, qk_dim]  (L2-normalized keys)
//       pv:  [(n_rs_seq + 1) * 3, num_v_heads, v_dim]    (values)
//       pgb: [(n_rs_seq + 1) * 3, num_v_heads, 2]        (packed (g, beta); g zero-padded for u=1..2)
//     plus pending conv1d inputs:
//       conv_pending: [n_rs_seq + 1, dim]                (logically forming [window | pending])
//
// During step_speculative(x_draft, n_draft, weights, y_draft_out), the committed state S and
// committed conv_window are NOT overwritten. On partial acceptance of n_rep tokens (0 <= n_rep <= n_draft),
// replay_accepted(n_rep) commits the accepted prefix (replays partial or adopts full verified state)
// and shifts conv_window across [window | pending] by n_rep tokens, with 0 full state checkpoint restores.
class GdpRecurrentReplayLayer {
 public:
  explicit GdpRecurrentReplayLayer(const GdpReplayConfig& cfg = GdpReplayConfig{}) : cfg_(cfg) {
    if (cfg_.valid()) {
      allocate_buffers();
    }
  }

  bool is_valid() const noexcept { return valid_; }
  const GdpReplayConfig& config() const noexcept { return cfg_; }
  const GdpReplayStats& stats() const noexcept { return stats_; }

  uint64_t checkpoint_restores() const noexcept { return stats_.checkpoint_restores; }
  uint64_t replayed_updates() const noexcept { return stats_.replayed_updates; }
  uint64_t accepted_tokens() const noexcept { return stats_.accepted_tokens; }

  uint32_t pending_tokens() const noexcept { return pending_tokens_; }
  uint32_t pending_updates() const noexcept { return pending_tokens_ * cfg_.n_upd; }
  uint32_t max_pending_tokens() const noexcept { return cfg_.max_pending_tokens(); }
  uint32_t max_pending_updates() const noexcept { return cfg_.max_pending_updates(); }

  const std::vector<float>& state() const noexcept { return state_; }
  const std::vector<float>& conv_window() const noexcept { return conv_window_; }
  const std::vector<float>& pk_buffer() const noexcept { return pk_; }
  const std::vector<float>& pv_buffer() const noexcept { return pv_; }
  const std::vector<float>& pgb_buffer() const noexcept { return pgb_; }

  void reset() noexcept {
    std::fill(state_.begin(), state_.end(), 0.0f);
    std::fill(work_state_.begin(), work_state_.end(), 0.0f);
    std::fill(conv_window_.begin(), conv_window_.end(), 0.0f);
    std::fill(conv_pending_.begin(), conv_pending_.end(), 0.0f);
    std::fill(pk_.begin(), pk_.end(), 0.0f);
    std::fill(pv_.begin(), pv_.end(), 0.0f);
    std::fill(pgb_.begin(), pgb_.end(), 0.0f);
    pending_head_tok_ = 0U;
    pending_tokens_ = 0U;
    stats_ = GdpReplayStats{};
  }

  // Direct non-speculative sequential decode of 1 token.
  // Requires no uncommitted speculative tokens pending.
  bool step_sequential(const float* x_in, const GdpLayerWeights& weights, float* y_out) {
    if (!valid_ || x_in == nullptr || y_out == nullptr || !weights.valid() || pending_tokens_ != 0U) {
      return false;
    }

    const uint32_t dim = cfg_.dim;
    const uint32_t k = cfg_.conv_kernel;
    const uint32_t win_len = k - 1U;

    // 1. Causal depthwise conv1d over [conv_window_ | x_in]
    for (uint32_t c = 0U; c < dim; ++c) {
      const float* cw = weights.conv_weight + static_cast<size_t>(c) * static_cast<size_t>(k);
      double acc = (weights.conv_bias != nullptr)
                       ? static_cast<double>(detail::sanitize_f32(weights.conv_bias[c]))
                       : 0.0;
      for (uint32_t j = 0U; j < win_len; ++j) {
        acc += static_cast<double>(detail::sanitize_f32(cw[j])) *
               static_cast<double>(conv_window_[static_cast<size_t>(j) * dim + c]);
      }
      const float x_c = detail::sanitize_f32(x_in[c]);
      acc += static_cast<double>(detail::sanitize_f32(cw[win_len])) * static_cast<double>(x_c);
      const float pre = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
      scratch_conv_out_[c] = cfg_.conv_apply_silu ? detail::safe_silu_f32(pre) : pre;
    }

    // Advance committed conv_window_ by 1 token
    if (win_len > 0U) {
      for (uint32_t j = 0U; j + 1U < win_len; ++j) {
        std::copy_n(conv_window_.data() + static_cast<size_t>(j + 1U) * dim,
                    dim,
                    conv_window_.data() + static_cast<size_t>(j) * dim);
      }
      for (uint32_t c = 0U; c < dim; ++c) {
        conv_window_[static_cast<size_t>(win_len - 1U) * dim + c] = detail::sanitize_f32(x_in[c]);
      }
    }

    // 2. Project inputs & run 3 Householder/delta updates in-place onto committed state_
    project_token(x_in, scratch_conv_out_.data(), weights);
    apply_token_updates_with_readout(state_.data(),
                                     scratch_q_hat_.data(),
                                     scratch_k_hat_.data(),
                                     scratch_v_.data(),
                                     scratch_gb_.data(),
                                     scratch_gate_.data(),
                                     weights,
                                     y_out);

    ++stats_.accepted_tokens;
    ++stats_.sequential_tokens;
    return true;
  }

  // Speculative multi-token forward pass for n_draft tokens (each = 3 updates).
  // Stores pending inputs into ring/slot buffers (pk, pv, pgb) and conv_pending without
  // overwriting the committed state S or committed conv_window.
  // Call replay_accepted(n_rep) afterwards to commit 0 <= n_rep <= n_draft accepted tokens.
  bool step_speculative(const float* x_draft,
                        uint32_t n_draft,
                        const GdpLayerWeights& weights,
                        float* y_draft_out) {
    if (!valid_ || x_draft == nullptr || y_draft_out == nullptr || !weights.valid() ||
        n_draft == 0U || n_draft > cfg_.max_pending_tokens() || pending_tokens_ != 0U) {
      return false;
    }

    const uint32_t dim = cfg_.dim;
    const uint32_t k = cfg_.conv_kernel;
    const uint32_t cap_tok = cfg_.max_pending_tokens();
    const uint32_t n_upd = cfg_.n_upd;

    // Copy committed state into transient forward-pass scratch buffer so committed state_ is untouched.
    // This is NOT a checkpoint restore; state_ remains the authoritative committed state.
    std::copy(state_.begin(), state_.end(), work_state_.begin());

    // Store all n_draft conv1d inputs into the pending ring buffer [window | pending]
    for (uint32_t t = 0U; t < n_draft; ++t) {
      const uint32_t slot_tok = (pending_head_tok_ + t) % cap_tok;
      const float* x_t = x_draft + static_cast<size_t>(t) * dim;
      float* pend_t = conv_pending_.data() + static_cast<size_t>(slot_tok) * dim;
      for (uint32_t c = 0U; c < dim; ++c) {
        pend_t[c] = detail::sanitize_f32(x_t[c]);
      }
    }

    // Evaluate each speculative draft token sequentially on work_state_ while recording (pk, pv, pgb)
    for (uint32_t t = 0U; t < n_draft; ++t) {
      const uint32_t slot_tok = (pending_head_tok_ + t) % cap_tok;
      const float* x_t = x_draft + static_cast<size_t>(t) * dim;
      float* y_t = y_draft_out + static_cast<size_t>(t) * dim;

      // 1. Causal depthwise conv1d over [conv_window_ | conv_pending_] at offset t
      for (uint32_t c = 0U; c < dim; ++c) {
        const float* cw = weights.conv_weight + static_cast<size_t>(c) * static_cast<size_t>(k);
        double acc = (weights.conv_bias != nullptr)
                         ? static_cast<double>(detail::sanitize_f32(weights.conv_bias[c]))
                         : 0.0;
        for (uint32_t j = 0U; j < k; ++j) {
          const uint32_t logical_idx = t + j;
          const float tap_val = read_window_or_pending(logical_idx, c);
          acc += static_cast<double>(detail::sanitize_f32(cw[j])) * static_cast<double>(tap_val);
        }
        const float pre = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
        scratch_conv_out_[c] = cfg_.conv_apply_silu ? detail::safe_silu_f32(pre) : pre;
      }

      // 2. Project q, k, v, beta, g, wo_gate
      project_token(x_t, scratch_conv_out_.data(), weights);

      // 3. Store the 3 updates for token t into pending ring/slot buffers (pk_, pv_, pgb_)
      const size_t k_stride = static_cast<size_t>(cfg_.num_qk_heads) * cfg_.qk_dim * n_upd;
      const size_t v_stride = static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim * n_upd;
      const size_t gb_stride = static_cast<size_t>(cfg_.num_v_heads) * 2U * n_upd;
      std::copy_n(scratch_k_hat_.data(), k_stride, pk_.data() + slot_tok * k_stride);
      std::copy_n(scratch_v_.data(), v_stride, pv_.data() + slot_tok * v_stride);
      std::copy_n(scratch_gb_.data(), gb_stride, pgb_.data() + slot_tok * gb_stride);

      // 4. Advance transient work_state_ and compute speculative output y_t
      apply_token_updates_with_readout(work_state_.data(),
                                       scratch_q_hat_.data(),
                                       scratch_k_hat_.data(),
                                       scratch_v_.data(),
                                       scratch_gb_.data(),
                                       scratch_gate_.data(),
                                       weights,
                                       y_t);
    }

    pending_tokens_ = n_draft;
    ++stats_.speculative_calls;
    stats_.speculative_drafted += n_draft;
    return true;
  }

  // Commit partial (or full/zero) acceptance of n_rep tokens (0 <= n_rep <= pending_tokens_).
  // Partial acceptance replays n_rep * 3 updates; full acceptance swaps in the verified state
  // with 0 full state checkpoint restores, and aligns conv_window_ across [window | pending].
  bool replay_accepted(uint32_t n_rep) {
    if (!valid_ || n_rep > pending_tokens_) {
      return false;
    }

    const uint32_t dim = cfg_.dim;
    const uint32_t win_len = cfg_.conv_kernel - 1U;
    const uint32_t cap_tok = cfg_.max_pending_tokens();
    const uint32_t n_upd = cfg_.n_upd;

    const size_t k_stride = static_cast<size_t>(cfg_.num_qk_heads) * cfg_.qk_dim;
    const size_t v_stride = static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim;
    const size_t gb_stride = static_cast<size_t>(cfg_.num_v_heads) * 2U;

    // Fully accepted windows already have the exact committed recurrent state.
    const bool full_accept = n_rep != 0U && n_rep == pending_tokens_;
    if (full_accept) {
      state_.swap(work_state_);
      ++stats_.full_accept_swaps;
    }
    // Partial acceptance recomputes only the accepted updates.
    if (!full_accept) for (uint32_t t = 0U; t < n_rep; ++t) {
      const uint32_t slot_tok = (pending_head_tok_ + t) % cap_tok;
      for (uint32_t u = 0U; u < n_upd; ++u) {
        const uint32_t slot_upd = slot_tok * n_upd + u;
        const float* k_u = pk_.data() + static_cast<size_t>(slot_upd) * k_stride;
        const float* v_u = pv_.data() + static_cast<size_t>(slot_upd) * v_stride;
        const float* gb_u = pgb_.data() + static_cast<size_t>(slot_upd) * gb_stride;
        apply_single_update_in_place(state_.data(), k_u, v_u, gb_u, /*q_u=*/nullptr, /*o_out=*/nullptr);
      }
    }

    // 2. Align committed conv1d history window across [window | pending] by shifting n_rep tokens
    if (n_rep > 0U && win_len > 0U) {
      for (uint32_t j = 0U; j < win_len; ++j) {
        const uint32_t src_idx = n_rep + j;
        float* dst_row = scratch_new_window_.data() + static_cast<size_t>(j) * dim;
        const float* src_row = src_idx < win_len
            ? conv_window_.data() + static_cast<size_t>(src_idx) * dim
            : conv_pending_.data() + static_cast<size_t>((pending_head_tok_ + src_idx - win_len) % cap_tok) * dim;
        std::copy_n(src_row, dim, dst_row);
      }
      conv_window_.swap(scratch_new_window_);
    }

    // 3. Advance ring head and clear pending window
    pending_head_tok_ = (pending_head_tok_ + n_rep) % cap_tok;
    pending_tokens_ = 0U;

    if (!full_accept) stats_.replayed_updates += static_cast<uint64_t>(n_rep) * static_cast<uint64_t>(n_upd);
    stats_.accepted_tokens += static_cast<uint64_t>(n_rep);
    return true;
  }

  // Convenience helper to discard all uncommitted pending tokens (equivalent to replay_accepted(0)).
  bool discard_pending() { return replay_accepted(0U); }

  // Read the packed (g, beta) pair stored in pending buffer for draft token t and update u (0..2).
  // Useful for diagnostics and exact zero-padding verification.
  bool peek_pending_gb(uint32_t draft_tok_idx,
                       uint32_t upd_idx,
                       uint32_t v_head,
                       float* out_g,
                       float* out_beta) const noexcept {
    if (!valid_ || draft_tok_idx >= pending_tokens_ || upd_idx >= cfg_.n_upd ||
        v_head >= cfg_.num_v_heads || out_g == nullptr || out_beta == nullptr) {
      return false;
    }
    const uint32_t cap_tok = cfg_.max_pending_tokens();
    const uint32_t slot_tok = (pending_head_tok_ + draft_tok_idx) % cap_tok;
    const uint32_t slot_upd = slot_tok * cfg_.n_upd + upd_idx;
    const size_t gb_stride = static_cast<size_t>(cfg_.num_v_heads) * 2U;
    const size_t base = static_cast<size_t>(slot_upd) * gb_stride + static_cast<size_t>(v_head) * 2U;
    *out_g = pgb_[base + 0U];
    *out_beta = pgb_[base + 1U];
    return true;
  }

 private:
  void allocate_buffers() {
    const size_t state_elems =
        static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim * cfg_.qk_dim;
    const size_t win_len = static_cast<size_t>(cfg_.conv_kernel - 1U);
    const size_t cap_tok = static_cast<size_t>(cfg_.max_pending_tokens());
    const size_t cap_upd = static_cast<size_t>(cfg_.max_pending_updates());

    state_.assign(state_elems, 0.0f);
    work_state_.assign(state_elems, 0.0f);

    conv_window_.assign(win_len * cfg_.dim, 0.0f);
    conv_pending_.assign(cap_tok * cfg_.dim, 0.0f);
    scratch_new_window_.assign(win_len * cfg_.dim, 0.0f);

    pk_.assign(cap_upd * cfg_.num_qk_heads * cfg_.qk_dim, 0.0f);
    pv_.assign(cap_upd * cfg_.num_v_heads * cfg_.v_dim, 0.0f);
    pgb_.assign(cap_upd * cfg_.num_v_heads * 2U, 0.0f);

    scratch_conv_out_.assign(cfg_.dim, 0.0f);
    scratch_q_raw_.assign(static_cast<size_t>(cfg_.num_qk_heads) * cfg_.qk_dim, 0.0f);
    scratch_q_hat_.assign(static_cast<size_t>(cfg_.num_qk_heads) * cfg_.qk_dim, 0.0f);
    scratch_k_raw_.assign(static_cast<size_t>(cfg_.n_upd) * cfg_.num_qk_heads * cfg_.qk_dim, 0.0f);
    scratch_k_hat_.assign(static_cast<size_t>(cfg_.n_upd) * cfg_.num_qk_heads * cfg_.qk_dim, 0.0f);
    scratch_v_.assign(static_cast<size_t>(cfg_.n_upd) * cfg_.num_v_heads * cfg_.v_dim, 0.0f);
    scratch_beta_raw_.assign(static_cast<size_t>(cfg_.n_upd) * cfg_.num_v_heads, 0.0f);
    scratch_decay_raw_.assign(cfg_.num_v_heads, 0.0f);
    scratch_gb_.assign(static_cast<size_t>(cfg_.n_upd) * cfg_.num_v_heads * 2U, 0.0f);
    scratch_gate_raw_.assign(static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim, 0.0f);
    scratch_gate_.assign(static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim, 0.0f);
    scratch_head_read_.assign(static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim, 0.0f);
    scratch_head_out_.assign(static_cast<size_t>(cfg_.num_v_heads) * cfg_.v_dim, 0.0f);

    valid_ = true;
  }

  float read_window_or_pending(uint32_t logical_idx, uint32_t channel) const noexcept {
    const uint32_t win_len = cfg_.conv_kernel - 1U;
    const uint32_t dim = cfg_.dim;
    if (logical_idx < win_len) {
      return conv_window_[static_cast<size_t>(logical_idx) * dim + channel];
    }
    const uint32_t p = logical_idx - win_len;
    const uint32_t slot_tok = (pending_head_tok_ + p) % cfg_.max_pending_tokens();
    return conv_pending_[static_cast<size_t>(slot_tok) * dim + channel];
  }

  // Exact upstream #35028 projections and parameterizations for a single token.
  void project_token(const float* x_in, const float* conv_out, const GdpLayerWeights& weights) {
    const uint32_t dim = cfg_.dim;
    const uint32_t n_qk = cfg_.num_qk_heads;
    const uint32_t n_v = cfg_.num_v_heads;
    const uint32_t qk_dim = cfg_.qk_dim;
    const uint32_t v_dim = cfg_.v_dim;
    const uint32_t n_upd = cfg_.n_upd;

    // Q, K, V projections from conv_out
    detail::gemv_f32(weights.w_q, conv_out, scratch_q_raw_.data(), n_qk * qk_dim, dim);
    detail::gemv_f32(weights.w_k, conv_out, scratch_k_raw_.data(), n_upd * n_qk * qk_dim, dim);
    detail::gemv_f32(weights.w_v, conv_out, scratch_v_.data(), n_upd * n_v * v_dim, dim);

    // beta, decay, wo_gate projections from x_in
    detail::gemv_f32(weights.w_beta, x_in, scratch_beta_raw_.data(), n_upd * n_v, dim);
    detail::gemv_f32(weights.w_decay, x_in, scratch_decay_raw_.data(), n_v, dim);
    detail::gemv_f32(weights.wo_gate, x_in, scratch_gate_raw_.data(), n_v * v_dim, dim);

    // L2-normalize Q per QK head (eps = 1e-6)
    for (uint32_t h = 0U; h < n_qk; ++h) {
      const size_t off = static_cast<size_t>(h) * qk_dim;
      detail::l2_normalize_f32(
          scratch_q_raw_.data() + off, scratch_q_hat_.data() + off, qk_dim, cfg_.l2_norm_eps);
    }

    // L2-normalize K per (update u, QK head h) (eps = 1e-6)
    // Layout: [u, h, qk_dim]
    for (uint32_t u = 0U; u < n_upd; ++u) {
      for (uint32_t h = 0U; h < n_qk; ++h) {
        const size_t off = (static_cast<size_t>(u) * n_qk + h) * qk_dim;
        detail::l2_normalize_f32(
            scratch_k_raw_.data() + off, scratch_k_hat_.data() + off, qk_dim, cfg_.l2_norm_eps);
      }
    }

    // Pack (g, beta) for updates u = 0..2:
    //   beta = sigmoid(w_beta(x))
    //   g = clamp(softplus(w_decay(x) + dt_bias) * (-exp(A_log)), ssm_decay_min, 0.0) on u == 0
    //   g = 0.0f (zero-padded) for u == 1..2
    for (uint32_t u = 0U; u < n_upd; ++u) {
      for (uint32_t h = 0U; h < n_v; ++h) {
        const float beta_uh =
            detail::safe_sigmoid_f32(scratch_beta_raw_[static_cast<size_t>(u) * n_v + h]);
        float g_uh = 0.0f;
        if (u == 0U) {
          const float dt_b = (weights.dt_bias != nullptr) ? weights.dt_bias[h] : 0.0f;
          const float a_l = (weights.a_log != nullptr) ? weights.a_log[h] : 0.0f;
          g_uh = detail::compute_gdp_decay_g(scratch_decay_raw_[h], dt_b, a_l, cfg_.ssm_decay_min);
        }
        const size_t gb_off = (static_cast<size_t>(u) * n_v + h) * 2U;
        scratch_gb_[gb_off + 0U] = g_uh;
        scratch_gb_[gb_off + 1U] = beta_uh;
      }
    }

    // Output gate: silu(wo_gate(x))
    const size_t gate_elems = static_cast<size_t>(n_v) * v_dim;
    for (size_t i = 0U; i < gate_elems; ++i) {
      scratch_gate_[i] = detail::safe_silu_f32(scratch_gate_raw_[i]);
    }
  }

  // Unified single delta-rule update step (used identically by sequential, speculative, and replay):
  //   1) S <- S * exp(g_u)            (decay applied on u=0; g_u == 0 => exp(0) == 1 on u=1..2)
  //   2) p = S * k_u
  //   3) S <- S + beta_u * (v_u - p) * k_u^T
  //   4) if (o_out != nullptr && q_u != nullptr): o_out = S * q_u
  void apply_single_update_in_place(float* state_ptr,
                                    const float* k_u,
                                    const float* v_u,
                                    const float* gb_u,
                                    const float* q_u,
                                    float* o_out) const noexcept {
    const uint32_t n_qk = cfg_.num_qk_heads;
    const uint32_t n_v = cfg_.num_v_heads;
    const uint32_t qk_dim = cfg_.qk_dim;
    const uint32_t v_dim = cfg_.v_dim;
    const uint32_t heads_per_qk = n_v / n_qk;

    for (uint32_t hv = 0U; hv < n_v; ++hv) {
      const uint32_t hqk = hv / heads_per_qk;
      const float g = std::clamp(detail::sanitize_f32(gb_u[static_cast<size_t>(hv) * 2U + 0U]),
                                 cfg_.ssm_decay_min, 0.0f);
      const float beta = std::clamp(detail::sanitize_f32(gb_u[static_cast<size_t>(hv) * 2U + 1U]),
                                    0.0f, 1.0f);
      const float alpha = (g == 0.0f) ? 1.0f : std::exp(g);

      float* S = state_ptr + static_cast<size_t>(hv) * v_dim * qk_dim;
      const float* kh = k_u + static_cast<size_t>(hqk) * qk_dim;
      const float* vh = v_u + static_cast<size_t>(hv) * v_dim;

      // Apply decay if g != 0 (u == 0)
      if (alpha != 1.0f) {
        const size_t mat_elems = static_cast<size_t>(v_dim) * qk_dim;
        for (size_t idx = 0U; idx < mat_elems; ++idx) {
          S[idx] = detail::sanitize_f32(S[idx] * alpha);
        }
      }

      // Rank-1 Householder/delta update: S[v, :] += beta * (vh[v] - <S[v, :], kh>) * kh
      for (uint32_t v = 0U; v < v_dim; ++v) {
        float* S_row = S + static_cast<size_t>(v) * qk_dim;
        const float p_v = detail::dot_f32(S_row, kh, qk_dim);
        const float delta = detail::sanitize_f32(beta * (detail::sanitize_f32(vh[v]) - p_v));
        for (uint32_t d = 0U; d < qk_dim; ++d) {
          S_row[d] = detail::sanitize_f32(S_row[d] + delta * detail::sanitize_f32(kh[d]));
        }
      }

      // Optional state readout o = S * q_u (q_u is zero-padded for u=0..1, q_hat for u=2)
      if (o_out != nullptr && q_u != nullptr) {
        const float* qh = q_u + static_cast<size_t>(hqk) * qk_dim;
        float* oh = o_out + static_cast<size_t>(hv) * v_dim;
        for (uint32_t v = 0U; v < v_dim; ++v) {
          const float* S_row = S + static_cast<size_t>(v) * qk_dim;
          oh[v] = detail::dot_f32(S_row, qh, qk_dim);
        }
      }
    }
  }

  // Runs all 3 updates for 1 token (only the final state readout is needed),
  // followed by per-head RMSNorm + ssm_norm + silu(wo_gate(x)) + w_out projection.
  void apply_token_updates_with_readout(float* state_ptr,
                                        const float* q_hat,
                                        const float* k_hat_3,
                                        const float* v_3,
                                        const float* gb_3,
                                        const float* gate_silu,
                                        const GdpLayerWeights& weights,
                                        float* y_out) {
    const uint32_t n_qk = cfg_.num_qk_heads;
    const uint32_t n_v = cfg_.num_v_heads;
    const uint32_t qk_dim = cfg_.qk_dim;
    const uint32_t v_dim = cfg_.v_dim;
    const uint32_t n_upd = cfg_.n_upd;

    const size_t k_stride = static_cast<size_t>(n_qk) * qk_dim;
    const size_t v_stride = static_cast<size_t>(n_v) * v_dim;
    const size_t gb_stride = static_cast<size_t>(n_v) * 2U;

    for (uint32_t u = 0U; u < n_upd; ++u) {
      const float* k_u = k_hat_3 + static_cast<size_t>(u) * k_stride;
      const float* v_u = v_3 + static_cast<size_t>(u) * v_stride;
      const float* gb_u = gb_3 + static_cast<size_t>(u) * gb_stride;
      // Intermediate readouts were overwritten before use; only the final
      // query is visible to the output projection.
      const bool last = u + 1U == n_upd;
      apply_single_update_in_place(state_ptr, k_u, v_u, gb_u,
                                   last ? q_hat : nullptr, last ? scratch_head_read_.data() : nullptr);
    }

    // Per-head RMSNorm + ssm_norm + silu(wo_gate(x))
    for (uint32_t hv = 0U; hv < n_v; ++hv) {
      const float* oh = scratch_head_read_.data() + static_cast<size_t>(hv) * v_dim;
      const float* gh = gate_silu + static_cast<size_t>(hv) * v_dim;
      float* out_h = scratch_head_out_.data() + static_cast<size_t>(hv) * v_dim;

      double sum_sq = 0.0;
      for (uint32_t v = 0U; v < v_dim; ++v) {
        sum_sq += static_cast<double>(oh[v]) * static_cast<double>(oh[v]);
      }
      const float inv_rms = static_cast<float>(
          1.0 / std::sqrt((sum_sq / static_cast<double>(v_dim)) + static_cast<double>(cfg_.rms_norm_eps)));

      for (uint32_t v = 0U; v < v_dim; ++v) {
        const float norm_w = (weights.ssm_norm != nullptr) ? detail::sanitize_f32(weights.ssm_norm[v]) : 1.0f;
        out_h[v] = (oh[v] * inv_rms * norm_w) * gh[v];
      }
    }

    // Output projection [dim, num_v_heads * v_dim]
    detail::gemv_f32(weights.w_out, scratch_head_out_.data(), y_out, cfg_.dim, n_v * v_dim);
  }

  GdpReplayConfig cfg_{};
  bool valid_ = false;
  GdpReplayStats stats_{};

  // Committed state (never overwritten during speculative forward pass)
  std::vector<float> state_;       // [num_v_heads, v_dim, qk_dim]
  std::vector<float> conv_window_; // [conv_kernel - 1, dim]

  // Transient forward-pass scratch state for speculative batch evaluation
  std::vector<float> work_state_;  // [num_v_heads, v_dim, qk_dim]

  // Pending ring/slot buffers sized (n_rs_seq + 1) * 3 updates + conv1d pending tokens
  std::vector<float> conv_pending_; // [n_rs_seq + 1, dim]
  std::vector<float> pk_;           // [(n_rs_seq + 1) * 3, num_qk_heads, qk_dim]
  std::vector<float> pv_;           // [(n_rs_seq + 1) * 3, num_v_heads, v_dim]
  std::vector<float> pgb_;          // [(n_rs_seq + 1) * 3, num_v_heads, 2]
  uint32_t pending_head_tok_ = 0U;
  uint32_t pending_tokens_ = 0U;

  // Per-step scratch buffers (zero heap allocations on hot path)
  std::vector<float> scratch_new_window_;
  std::vector<float> scratch_conv_out_;
  std::vector<float> scratch_q_raw_;
  std::vector<float> scratch_q_hat_;
  std::vector<float> scratch_k_raw_;
  std::vector<float> scratch_k_hat_;
  std::vector<float> scratch_v_;
  std::vector<float> scratch_beta_raw_;
  std::vector<float> scratch_decay_raw_;
  std::vector<float> scratch_gb_;
  std::vector<float> scratch_gate_raw_;
  std::vector<float> scratch_gate_;
  std::vector<float> scratch_head_read_;
  std::vector<float> scratch_head_out_;
};

} // namespace strata::nemochonk
