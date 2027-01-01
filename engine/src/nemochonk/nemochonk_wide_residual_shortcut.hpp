#pragma once

#include "nemochonk_config.hpp"
#include "strata/common/model_recipe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// Upstream ggml-org/llama.cpp#35028 Wide Residual (3-stream) + shortcut_moe_pos1
// + relu_clamp(16)^2 + router_bias_space ("logit" vs "score") + ffn_routed_norm.

inline constexpr uint32_t kWideResidualStreams = kWideResiduals; // 3
inline constexpr float kWideResidualDefaultEps = 1e-6f;
inline constexpr float kWideResidualDefaultMaxForget = 1.0f;

inline float safe_sigmoid(float x) noexcept {
  if (std::isnan(x)) return 0.5f;
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float z = std::exp(x);
  return z / (1.0f + z);
}

inline float compute_mix_diag(float retention_logit,
                              float max_forget = kWideResidualDefaultMaxForget) noexcept {
  const float mf = std::isfinite(max_forget) ? std::clamp(max_forget, 0.0f, 1.0f) : 0.0f;
  return 1.0f - mf * safe_sigmoid(-retention_logit);
}

inline float compute_write_weight(float write_logit) noexcept {
  return 2.0f * safe_sigmoid(write_logit);
}

// Squared-ReLU with symmetric tanh clamp: bounded strictly in [0, limit^2] (default [0, 256]).
inline float build_relu_clamp_sqr(float x, float limit = kSquaredReluTanhClamp) noexcept {
  if (std::isnan(x) || !std::isfinite(limit) || limit <= 0.0f) return 0.0f;
  const float y = limit * std::tanh(x / limit);
  const float r = (y > 0.0f) ? y : 0.0f;
  return std::clamp(r * r, 0.0f, limit * limit);
}

inline void build_relu_clamp_sqr_vec(const float* in, float* out, std::size_t n,
                                     float limit = kSquaredReluTanhClamp) noexcept {
  if (!in || !out) return;
  for (std::size_t i = 0; i < n; ++i) out[i] = build_relu_clamp_sqr(in[i], limit);
}

inline bool rms_norm(const float* x, const float* weight, float* out, uint32_t dim,
                     float eps = kWideResidualDefaultEps) noexcept {
  if (!x || !out || dim == 0U || !std::isfinite(eps) || eps < 0.0f) return false;
  double sum_sq = 0.0;
  for (uint32_t d = 0U; d < dim; ++d) {
    const double v = static_cast<double>(x[d]);
    sum_sq += v * v;
  }
  const double denom = sum_sq / static_cast<double>(dim) + static_cast<double>(eps);
  const float inv_rms = (denom > 0.0) ? static_cast<float>(1.0 / std::sqrt(denom)) : 0.0f;
  for (uint32_t d = 0U; d < dim; ++d) {
    out[d] = weight ? (x[d] * inv_rms * weight[d]) : (x[d] * inv_rms);
  }
  return true;
}

inline bool apply_ffn_routed_norm(float* routed_out, const float* ffn_routed_norm_w, uint32_t dim,
                                  float eps = kWideResidualDefaultEps) noexcept {
  if (!routed_out || dim == 0U) return false;
  return ffn_routed_norm_w ? rms_norm(routed_out, ffn_routed_norm_w, routed_out, dim, eps) : true;
}

struct WideResidualState {
  uint32_t n_stream = kWideResidualStreams;
  uint32_t dim = kDim;
  std::vector<float> streams; // row-major [n_stream, dim]

  WideResidualState() = default;
  WideResidualState(uint32_t dim_in, uint32_t n_stream_in = kWideResidualStreams)
      : n_stream(n_stream_in),
        dim(dim_in),
        streams(static_cast<std::size_t>(n_stream_in) * static_cast<std::size_t>(dim_in), 0.0f) {}

  float* stream_ptr(uint32_t s) noexcept {
    return streams.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(dim);
  }
  const float* stream_ptr(uint32_t s) const noexcept {
    return streams.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(dim);
  }
  bool valid() const noexcept {
    return n_stream > 0U && dim > 0U &&
           streams.size() == static_cast<std::size_t>(n_stream) * static_cast<std::size_t>(dim);
  }
};

inline bool init_wide_residual_streams(const float* embedding, float* streams,
                                       uint32_t dim = kDim,
                                       uint32_t n_stream = kWideResidualStreams) noexcept {
  if (!embedding || !streams || dim == 0U || n_stream == 0U) return false;
  for (uint32_t s = 0U; s < n_stream; ++s) {
    std::copy(embedding, embedding + dim, streams + static_cast<std::size_t>(s) * dim);
  }
  return true;
}

inline WideResidualState init_wide_residual_streams(const std::vector<float>& embedding,
                                                    uint32_t n_stream = kWideResidualStreams) {
  const uint32_t dim = static_cast<uint32_t>(embedding.size());
  WideResidualState state(dim, n_stream);
  if (dim > 0U && n_stream > 0U) {
    init_wide_residual_streams(embedding.data(), state.streams.data(), dim, n_stream);
  }
  return state;
}

inline bool read(const float* streams, const float* weights, const float* rms_norm_w, float* out,
                 uint32_t dim = kDim, uint32_t n_stream = kWideResidualStreams,
                 float eps = kWideResidualDefaultEps) noexcept {
  if (!streams || !weights || !out || dim == 0U || n_stream == 0U) return false;
  for (uint32_t d = 0U; d < dim; ++d) {
    double acc = 0.0;
    for (uint32_t s = 0U; s < n_stream; ++s) {
      acc += static_cast<double>(weights[s]) *
             static_cast<double>(streams[static_cast<std::size_t>(s) * dim + d]);
    }
    out[d] = static_cast<float>(acc);
  }
  return rms_norm(out, rms_norm_w, out, dim, eps);
}

inline std::vector<float> read(const WideResidualState& state, const float* weights,
                               const float* rms_norm_w, float eps = kWideResidualDefaultEps) {
  if (!state.valid()) return {};
  std::vector<float> out(state.dim, 0.0f);
  if (!read(state.streams.data(), weights, rms_norm_w, out.data(), state.dim, state.n_stream, eps)) {
    return {};
  }
  return out;
}

inline bool write(float* streams, const float* mix_diag, const float* write_w, const float* update,
                  uint32_t dim = kDim, uint32_t n_stream = kWideResidualStreams) noexcept {
  if (!streams || !mix_diag || !write_w || !update || dim == 0U || n_stream == 0U) return false;
  for (uint32_t s = 0U; s < n_stream; ++s) {
    const float m = mix_diag[s], w = write_w[s];
    float* row = streams + static_cast<std::size_t>(s) * dim;
    for (uint32_t d = 0U; d < dim; ++d) row[d] = m * row[d] + w * update[d];
  }
  return true;
}

inline bool write(WideResidualState& state, const float* mix_diag, const float* write_w,
                  const float* update) noexcept {
  return state.valid() && write(state.streams.data(), mix_diag, write_w, update, state.dim, state.n_stream);
}

inline bool write_from_logits(float* streams, const float* retention_logits,
                              const float* write_logits, float max_forget, const float* update,
                              uint32_t dim = kDim,
                              uint32_t n_stream = kWideResidualStreams) noexcept {
  if (!streams || !retention_logits || !write_logits || !update || dim == 0U || n_stream == 0U) {
    return false;
  }
  for (uint32_t s = 0U; s < n_stream; ++s) {
    const float m = compute_mix_diag(retention_logits[s], max_forget);
    const float w = compute_write_weight(write_logits[s]);
    float* row = streams + static_cast<std::size_t>(s) * dim;
    for (uint32_t d = 0U; d < dim; ++d) row[d] = m * row[d] + w * update[d];
  }
  return true;
}

inline bool write_from_logits(WideResidualState& state, const float* retention_logits,
                              const float* write_logits, float max_forget,
                              const float* update) noexcept {
  return state.valid() && write_from_logits(state.streams.data(), retention_logits, write_logits,
                                            max_forget, update, state.dim, state.n_stream);
}

// Top-10 MoE Router (router_bias_space: "logit" vs "score")
using common::RouterBiasSpace;
inline bool parse_router_bias_space(std::string_view space, RouterBiasSpace* out) noexcept {
  const auto d=common::parse_router_bias_space(space);
  if (!out || d==RouterBiasSpace::Invalid) return false;
  *out=d;
  return true;
}

struct UpstreamRouterConfig {
  RouterBiasSpace bias_space = RouterBiasSpace::Score;
  bool normalized_sigmoid = true;
  float routed_scale = kMoeRoutedScale; // 3.16f
  uint32_t top_k = kMoeTopK;            // 10
};

struct RouteTop10Result {
  std::array<uint32_t, kMoeTopK> expert_ids{};
  std::array<float, kMoeTopK> weights{};
  std::array<float, kMoeTopK> raw_sigmoids{};
  std::array<float, kMoeTopK> selection_scores{};
  uint32_t count = 0U;
  float raw_sigmoid_sum = 0.0f;
  bool valid = false;
};

inline RouteTop10Result route_top10_upstream(const float* logits, const float* bias,
                                             uint32_t num_experts,
                                             const UpstreamRouterConfig& cfg = {}) {
  RouteTop10Result res{};
  if (!logits || num_experts == 0U || cfg.top_k == 0U || cfg.top_k > kMoeTopK ||
      cfg.top_k > num_experts || !std::isfinite(cfg.routed_scale) ||
      (cfg.bias_space != RouterBiasSpace::Score && cfg.bias_space != RouterBiasSpace::Logit)) {
    return res;
  }

  struct Candidate { uint32_t id; float selection; float sig; };
  std::array<Candidate, kMoeTopK> cands{};
  const auto better = [](const Candidate& a, const Candidate& b) {
    return (a.selection != b.selection) ? (a.selection > b.selection) : (a.id < b.id);
  };
  const size_t k = cfg.top_k;
  size_t used = 0;
  for (uint32_t e = 0U; e < num_experts; ++e) {
    const float l = std::isfinite(logits[e]) ? logits[e] : -80.0f;
    const float b = (bias && std::isfinite(bias[e])) ? bias[e] : 0.0f;
    const float sig = safe_sigmoid(l);
    Candidate cand{e, (cfg.bias_space == RouterBiasSpace::Logit) ? (l + b) : (sig + b), sig};
    if (used == k && !better(cand, cands[k - 1])) continue;
    size_t i = std::min(used, k - 1);
    while (i > 0U && better(cand, cands[i - 1])) {
      cands[i] = cands[i - 1];
      --i;
    }
    cands[i] = cand;
    if (used < k) ++used;
  }

  double sig_sum = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    res.expert_ids[i] = cands[i].id;
    res.selection_scores[i] = cands[i].selection;
    res.raw_sigmoids[i] = cands[i].sig;
    sig_sum += static_cast<double>(cands[i].sig);
  }
  res.count = cfg.top_k;
  res.raw_sigmoid_sum = static_cast<float>(sig_sum);

  const double inv_norm = (cfg.normalized_sigmoid && sig_sum > 1e-20) ? (1.0 / sig_sum) : 1.0;
  for (std::size_t i = 0; i < k; ++i) {
    res.weights[i] = (cfg.normalized_sigmoid && sig_sum <= 1e-20)
                         ? 0.0f
                         : static_cast<float>(static_cast<double>(res.raw_sigmoids[i]) * inv_norm *
                                              static_cast<double>(cfg.routed_scale));
  }
  res.valid = true;
  return res;
}

inline RouteTop10Result route_top10_upstream(const float* logits, const float* bias,
                                             uint32_t num_experts,
                                             std::string_view router_bias_space,
                                             bool normalized_sigmoid = true,
                                             float routed_scale = kMoeRoutedScale,
                                             uint32_t top_k = kMoeTopK) {
  UpstreamRouterConfig cfg{};
  if (!parse_router_bias_space(router_bias_space, &cfg.bias_space)) return RouteTop10Result{};
  cfg.normalized_sigmoid = normalized_sigmoid;
  cfg.routed_scale = routed_scale;
  cfg.top_k = top_k;
  return route_top10_upstream(logits, bias, num_experts, cfg);
}

struct WideResidualBlockParams {
  std::array<float, kWideResidualStreams> hc_attn_read{1.0f, 0.0f, 0.0f};
  const float* attn_norm_w = nullptr;
  std::array<float, kWideResidualStreams> attn_retention_logits{0.0f, 0.0f, 0.0f};
  std::array<float, kWideResidualStreams> attn_write_logits{0.0f, 0.0f, 0.0f};
  std::array<float, kWideResidualStreams> hc_moe_read{0.0f, 1.0f, 0.0f};
  const float* ffn_pre_exp_norm_w = nullptr;
  std::array<float, kWideResidualStreams> hc_ffn_read{0.0f, 0.0f, 1.0f};
  const float* ffn_norm_w = nullptr;
  const float* ffn_routed_norm_w = nullptr;
  std::array<float, kWideResidualStreams> ffn_retention_logits{0.0f, 0.0f, 0.0f};
  std::array<float, kWideResidualStreams> ffn_write_logits{0.0f, 0.0f, 0.0f};
  float max_forget = kWideResidualDefaultMaxForget;
  float rms_eps = kWideResidualDefaultEps;
  bool shortcut_moe_pos1 = kShortcutMoePos1;
};

struct ShortcutMoeInputs {
  std::vector<float> cur;
  std::vector<float> shortcut;
};

struct MoeBranchOutputs {
  std::vector<float> routed_out;
  std::vector<float> shared_out;
};

// Executes one Wide Residual block with exact upstream llama.cpp#35028 shortcut_moe_pos1 ordering.
template <typename AttnFn, typename MoeFn>
inline bool run_wide_residual_shortcut_block(WideResidualState& state,
                                             const WideResidualBlockParams& params,
                                             AttnFn&& attn_fn, MoeFn&& moe_fn,
                                             ShortcutMoeInputs* captured_inputs = nullptr) {
  if (!state.valid() || state.n_stream != kWideResidualStreams) return false;

  std::vector<float> shortcut;
  if (params.shortcut_moe_pos1) {
    shortcut = read(state, params.hc_moe_read.data(), params.ffn_pre_exp_norm_w, params.rms_eps);
    if (shortcut.size() != state.dim) return false;
  }

  const auto attn_in = read(state, params.hc_attn_read.data(), params.attn_norm_w, params.rms_eps);
  if (attn_in.size() != state.dim) return false;
  const std::vector<float> attn_out = attn_fn(attn_in);
  if (attn_out.size() != state.dim) return false;
  if (!write_from_logits(state, params.attn_retention_logits.data(),
                         params.attn_write_logits.data(), params.max_forget, attn_out.data())) {
    return false;
  }

  const auto cur = read(state, params.hc_ffn_read.data(), params.ffn_norm_w, params.rms_eps);
  if (cur.size() != state.dim) return false;

  const std::vector<float>& routed_in = params.shortcut_moe_pos1 ? shortcut : cur;
  if (captured_inputs) {
    captured_inputs->cur = cur;
    captured_inputs->shortcut = routed_in;
  }

  MoeBranchOutputs moe = moe_fn(cur, routed_in);
  if (moe.routed_out.size() != state.dim || moe.shared_out.size() != state.dim) return false;
  if (!apply_ffn_routed_norm(moe.routed_out.data(), params.ffn_routed_norm_w, state.dim,
                             params.rms_eps)) {
    return false;
  }

  for (uint32_t d = 0U; d < state.dim; ++d) moe.routed_out[d] += moe.shared_out[d];
  return write_from_logits(state, params.ffn_retention_logits.data(),
                           params.ffn_write_logits.data(), params.max_forget, moe.routed_out.data());
}

} // namespace strata::nemochonk
