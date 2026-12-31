#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_config.hpp"
#include "nemochonk_mtp_controller.hpp"
#include "nemochonk_sampler.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Upstream ggml-org/llama.cpp#35052 (ngxson) Built-In MTP Drafter Constants
// ============================================================================
// NemoChonk-Nano-95B-A7B stores the built-in Multi-Token Prediction (MTP)
// drafter layer at il = n_layer = 40 (`blk.40.*`) inside a combined GGUF, OR
// as a separate draft GGUF passed via `-md` / `--mtp`. Passing `--no-mtp`
// disables MTP cleanly with zero overhead and graceful standard decode fallback.

inline constexpr uint32_t kBuiltinMtpLayerIndex = 40U;
inline constexpr uint32_t kMtpMinDraftK = 1U;
inline constexpr uint32_t kMtpDefaultDraftK = 2U; // Empirically optimal on RX 7800 XT
inline constexpr uint32_t kMtpMaxDraftK = 3U;
inline constexpr float kMtpDefaultRmsEps = 1.0e-5f;

enum class MtpSourceMode : uint8_t {
  Disabled = 0,     // --no-mtp or no MTP weights present in main/draft GGUF
  CombinedGguf = 1, // has_builtin_mtp: blk.40.* loaded from main GGUF
  SeparateGguf = 2, // has_separate_mtp: -md / --mtp separate draft GGUF
};

inline constexpr std::string_view mtp_source_mode_name(MtpSourceMode mode) noexcept {
  switch (mode) {
    case MtpSourceMode::Disabled:
      return "disabled";
    case MtpSourceMode::CombinedGguf:
      return "combined_gguf";
    case MtpSourceMode::SeparateGguf:
      return "separate_gguf";
  }
  return "disabled";
}

struct BuiltinMtpConfig {
  uint32_t il = kBuiltinMtpLayerIndex; // Upstream llama.cpp#35052: il = n_layer = 40
  uint32_t dim = kDim;
  uint32_t vocab_size = kVocabSize;

  // DSA Sparse-MQA attention dimensions
  uint32_t n_heads = kDsaNumHeads;
  uint32_t n_kv_heads = kDsaNumKvHeads;
  uint32_t head_dim = kDsaHeadDim;
  uint32_t dsa_top_k = kDsaTopK;
  float rope_theta = kRopeTheta;

  // Routed MoE FFN dimensions
  uint32_t n_routed_experts = kMoeNumRoutedExperts;
  uint32_t moe_top_k = kMoeTopK;
  uint32_t moe_expert_dim = kMoeExpertHiddenDim;
  uint32_t moe_shared_dim = 0U; // Optional shared expert hidden dim (0 = disabled)
  float moe_routed_scale = kMoeRoutedScale;

  float rms_eps = kMtpDefaultRmsEps;

  // Speculative rollout depth (K in 1..3; default K=2 on RX 7800 XT)
  uint32_t draft_k = kMtpDefaultDraftK;

  // Layout & mode flags matching llama.cpp#35052
  bool has_builtin_mtp = false;  // blk.40.* present in main GGUF
  bool has_separate_mtp = false; // -md / --mtp separate draft GGUF supplied
  bool no_mtp = false;           // --no-mtp explicit disable
  std::string separate_mtp_path;
};

namespace detail {

inline bool parse_u32_strict_mtp(std::string_view sv, uint32_t& out) noexcept {
  if (sv.empty()) return false;
  uint32_t val = 0U;
  const char* begin = sv.data();
  const char* end = sv.data() + sv.size();
  const auto res = std::from_chars(begin, end, val, 10);
  if (res.ec != std::errc{} || res.ptr != end) return false;
  out = val;
  return true;
}

inline float sanitize_f32_mtp(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

inline float sigmoid_f32_mtp(float x) noexcept {
  if (!std::isfinite(x)) return (x > 0.0f) ? 1.0f : 0.0f;
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

inline float silu_f32_mtp(float x) noexcept {
  return sanitize_f32_mtp(x * sigmoid_f32_mtp(x));
}

inline float squared_relu_tanh_clamp16_mtp(float x) noexcept {
  if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
  const float t = kSquaredReluTanhClamp * std::tanh(x / kSquaredReluTanhClamp);
  return t * t;
}

inline float dot_f32_mtp(const float* a, const float* b, size_t n) noexcept {
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sanitize_f32_mtp(static_cast<float>(acc));
}

inline void gemv_f32_mtp(const float* mat,
                         const float* x,
                         float* y,
                         size_t rows,
                         size_t cols) noexcept {
  for (size_t r = 0; r < rows; ++r) {
    y[r] = dot_f32_mtp(mat + r * cols, x, cols);
  }
}

inline void rms_norm_f32_mtp(const float* x,
                             const float* weight,
                             float* out,
                             size_t dim,
                             float eps) noexcept {
  double sum_sq = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double v = static_cast<double>(sanitize_f32_mtp(x[i]));
    sum_sq += v * v;
  }
  const double mean_sq = (dim > 0U) ? (sum_sq / static_cast<double>(dim)) : 0.0;
  const double inv_rms = 1.0 / std::sqrt(mean_sq + static_cast<double>(eps));
  for (size_t i = 0; i < dim; ++i) {
    const double v = static_cast<double>(sanitize_f32_mtp(x[i])) * inv_rms *
                     static_cast<double>(sanitize_f32_mtp(weight[i]));
    out[i] = sanitize_f32_mtp(static_cast<float>(v));
  }
}

inline void apply_rope_inplace_mtp(float* vec,
                                   uint32_t n_heads,
                                   uint32_t head_dim,
                                   uint32_t pos,
                                   float rope_theta) noexcept {
  const uint32_t half_dim = head_dim / 2U;
  const double pos_d = static_cast<double>(pos);
  const double theta_d = static_cast<double>(rope_theta > 0.0f ? rope_theta : kRopeTheta);
  for (uint32_t h = 0; h < n_heads; ++h) {
    float* head = vec + static_cast<size_t>(h) * head_dim;
    for (uint32_t j = 0; j < half_dim; ++j) {
      const double exponent = (2.0 * static_cast<double>(j)) / static_cast<double>(head_dim);
      const double angle = pos_d / std::pow(theta_d, exponent);
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      const double x0 = static_cast<double>(head[2U * j]);
      const double x1 = static_cast<double>(head[2U * j + 1U]);
      head[2U * j] = sanitize_f32_mtp(static_cast<float>(x0 * c - x1 * s));
      head[2U * j + 1U] = sanitize_f32_mtp(static_cast<float>(x0 * s + x1 * c));
    }
  }
}

// One set of angles per position, shared across Q and K heads. Precompute
// denominators at load; division (not reciprocal multiplication) retains parity.
inline void apply_rope_angles_mtp(float* vec, uint32_t n_heads, uint32_t head_dim,
                                 std::span<const double> cosine,
                                 std::span<const double> sine) noexcept {
  for (uint32_t h = 0; h < n_heads; ++h) {
    float* head = vec + static_cast<size_t>(h) * head_dim;
    for (uint32_t j = 0; j < head_dim / 2U; ++j) {
      const double c = cosine[j], s = sine[j];
      const double x0 = head[2U * j], x1 = head[2U * j + 1U];
      head[2U * j] = sanitize_f32_mtp(static_cast<float>(x0 * c - x1 * s));
      head[2U * j + 1U] = sanitize_f32_mtp(static_cast<float>(x0 * s + x1 * c));
    }
  }
}

} // namespace detail

// Resolves active MTP mode from BuiltinMtpConfig:
//   1. --no-mtp forces Disabled.
//   2. Separate -md / --mtp draft GGUF takes precedence when explicitly supplied.
//   3. Combined main GGUF blk.40.* is used automatically when present.
//   4. Otherwise gracefully falls back to Disabled.
inline MtpSourceMode resolve_mtp_source_mode(const BuiltinMtpConfig& cfg) noexcept {
  if (cfg.no_mtp) return MtpSourceMode::Disabled;
  if (cfg.has_separate_mtp) return MtpSourceMode::SeparateGguf;
  if (cfg.has_builtin_mtp) return MtpSourceMode::CombinedGguf;
  return MtpSourceMode::Disabled;
}

// Strict CLI parser for MTP options (zero raw atoi, zero static getenv):
//   --no-mtp         : disable built-in and separate MTP drafter
//   --mtp <path>     : load separate MTP draft GGUF
//   -md <path>       : llama.cpp alias for separate MTP draft GGUF
//   --mtp-k <1..3>   : set speculative draft rollout steps K (default 2)
inline bool parse_mtp_cli_args(std::span<const std::string_view> args,
                               BuiltinMtpConfig& cfg,
                               std::string* out_error = nullptr) {
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--no-mtp") {
      cfg.no_mtp = true;
      cfg.has_separate_mtp = false;
      cfg.separate_mtp_path.clear();
    } else if (arg == "--mtp" || arg == "-md") {
      if (i + 1U >= args.size() || args[i + 1U].empty()) {
        if (out_error) *out_error = "Missing path argument for " + std::string(arg);
        return false;
      }
      cfg.separate_mtp_path = std::string(args[++i]);
      cfg.has_separate_mtp = true;
      cfg.no_mtp = false;
    } else if (arg == "--mtp-k") {
      if (i + 1U >= args.size()) {
        if (out_error) *out_error = "Missing integer argument for --mtp-k";
        return false;
      }
      uint32_t k_val = 0U;
      if (!detail::parse_u32_strict_mtp(args[++i], k_val) ||
          k_val < kMtpMinDraftK || k_val > kMtpMaxDraftK) {
        if (out_error) *out_error = "--mtp-k must be an integer in [1, 3]";
        return false;
      }
      cfg.draft_k = k_val;
    }
  }
  return true;
}

// ============================================================================
// GGUF Tensor Table & Canonical MTP Tensor Name Resolution
// ============================================================================
// Lightweight tensor container representing parsed F32 weights from either:
//   - Main combined GGUF (containing `token_embd.weight`, `output.weight`, and `blk.40.*`), OR
//   - Separate `-md` / `--mtp` draft GGUF (containing `blk.0.*` or `nextn.*` MTP weights).

class MtpGgufTensorTable {
 public:
  void insert(std::string name, std::vector<float> values) {
    tensors_[std::move(name)] = std::move(values);
  }

  bool contains(std::string_view name) const {
    return strata::common::find_string(tensors_, name) != tensors_.end();
  }

  const std::vector<float>* find(std::string_view name) const {
    const auto it = strata::common::find_string(tensors_, name);
    if (it == tensors_.end()) return nullptr;
    return &it->second;
  }

  size_t size() const noexcept { return tensors_.size(); }

 private:
  strata::common::OwnedStringMap<std::vector<float>> tensors_;
};

// Detects upstream llama.cpp#35052 combined-GGUF MTP tensors at `blk.<il>.nextn.*`.
inline bool detect_combined_mtp_in_gguf(const MtpGgufTensorTable& main_gguf,
                                        uint32_t il = kBuiltinMtpLayerIndex) {
  const std::string pfx = "blk." + std::to_string(il) + ".";
  return main_gguf.contains(pfx + "nextn.enorm.weight") &&
         main_gguf.contains(pfx + "nextn.hnorm.weight") &&
         main_gguf.contains(pfx + "nextn.eh_proj.weight") &&
         main_gguf.contains(pfx + "nextn.shared_head_norm.weight");
}

// Detects separate `-md` / `--mtp` GGUF MTP tensors (`blk.0.nextn.*`, `nextn.*`, or `blk.40.nextn.*`).
inline bool detect_separate_mtp_in_gguf(const MtpGgufTensorTable& draft_gguf,
                                        uint32_t il = kBuiltinMtpLayerIndex) {
  auto has_with_prefix = [&](const std::string& pfx) -> bool {
    return draft_gguf.contains(pfx + "nextn.enorm.weight") &&
           draft_gguf.contains(pfx + "nextn.hnorm.weight") &&
           draft_gguf.contains(pfx + "nextn.eh_proj.weight") &&
           draft_gguf.contains(pfx + "nextn.shared_head_norm.weight");
  };
  return has_with_prefix("blk.0.") || has_with_prefix("") ||
         has_with_prefix("blk." + std::to_string(il) + ".");
}

// Canonical in-memory representation of the single MTP drafter layer (il = 40)
// plus shared token embedding and output lm_head matrices.
struct BuiltinMtpWeights {
  // Shared main-model tensors
  std::vector<float> tok_embd; // [vocab_size, dim]
  std::vector<float> output;   // [vocab_size, dim]

  // Megatron-norm MTP projection & output head norm (llama.cpp#35052)
  std::vector<float> nextn_enorm;            // [dim]
  std::vector<float> nextn_hnorm;            // [dim]
  std::vector<float> nextn_eh_proj;          // [dim, 2 * dim]
  std::vector<float> nextn_shared_head_norm; // [dim]

  // DSA Sparse-MQA attention weights
  std::vector<float> attn_norm;   // [dim]
  std::vector<float> attn_q;      // [n_heads * head_dim, dim]
  std::vector<float> attn_k;      // [n_kv_heads * head_dim, dim]
  std::vector<float> attn_v;      // [n_kv_heads * head_dim, dim]
  std::vector<float> attn_output; // [dim, n_heads * head_dim]

  // Routed MoE FFN weights
  std::vector<float> ffn_norm;           // [dim]
  std::vector<float> ffn_gate_inp;       // [n_routed_experts, dim]
  std::vector<float> ffn_router_bias;    // optional [n_routed_experts]
  std::vector<float> ffn_gate_exps;      // optional [n_routed_experts, moe_expert_dim, dim] (SwiGLU)
  std::vector<float> ffn_up_exps;        // [n_routed_experts, moe_expert_dim, dim]
  std::vector<float> ffn_down_exps;      // [n_routed_experts, dim, moe_expert_dim]

  // Optional shared expert FFN weights
  std::vector<float> ffn_gate_shexp; // optional [moe_shared_dim, dim]
  std::vector<float> ffn_up_shexp;   // optional [moe_shared_dim, dim]
  std::vector<float> ffn_down_shexp; // optional [dim, moe_shared_dim]

  bool validate(const BuiltinMtpConfig& cfg, std::string* out_error = nullptr) const {
    auto fail = [&](std::string msg) -> bool {
      if (out_error) *out_error = std::move(msg);
      return false;
    };

    if (cfg.dim == 0U || cfg.vocab_size == 0U) {
      return fail("Invalid MTP config: dim and vocab_size must be > 0.");
    }
    if (cfg.n_heads == 0U || cfg.n_kv_heads == 0U || cfg.head_dim == 0U ||
        (cfg.head_dim % 2U) != 0U || (cfg.n_heads % cfg.n_kv_heads) != 0U) {
      return fail("Invalid MTP DSA-MQA head geometry.");
    }
    if (cfg.n_routed_experts == 0U || cfg.moe_top_k == 0U || cfg.moe_expert_dim == 0U) {
      return fail("Invalid MTP MoE expert geometry.");
    }
    if (!std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0.0f) {
      return fail("Invalid MTP config: rms_eps must be finite and > 0.");
    }
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f) {
      return fail("Invalid MTP config: rope_theta must be finite and > 0.");
    }
    if (!std::isfinite(cfg.moe_routed_scale)) {
      return fail("Invalid MTP config: moe_routed_scale must be finite.");
    }

    auto checked_mul = [](size_t a, size_t b, size_t& out) -> bool {
      if (a != 0U && b > std::numeric_limits<size_t>::max() / a) return false;
      out = a * b;
      return true;
    };

    const size_t dim = cfg.dim;
    const size_t vocab = cfg.vocab_size;
    size_t q_dim = 0U, kv_dim = 0U, vocab_dim = 0U, two_dim = 0U, eh_proj_sz = 0U;
    size_t q_dim_dim = 0U, kv_dim_dim = 0U, n_exp_dim = 0U, exp_plane = 0U, exp_total = 0U;
    const size_t n_exp = cfg.n_routed_experts;
    const size_t exp_dim = cfg.moe_expert_dim;
    if (!checked_mul(static_cast<size_t>(cfg.n_heads), cfg.head_dim, q_dim) ||
        !checked_mul(static_cast<size_t>(cfg.n_kv_heads), cfg.head_dim, kv_dim) ||
        !checked_mul(vocab, dim, vocab_dim) ||
        !checked_mul(2U, dim, two_dim) ||
        !checked_mul(dim, two_dim, eh_proj_sz) ||
        !checked_mul(q_dim, dim, q_dim_dim) ||
        !checked_mul(kv_dim, dim, kv_dim_dim) ||
        !checked_mul(n_exp, dim, n_exp_dim) ||
        !checked_mul(n_exp, exp_dim, exp_plane) ||
        !checked_mul(exp_plane, dim, exp_total)) {
      return fail("MTP weight tensor dimensions overflow size_t.");
    }

    if (tok_embd.size() != vocab_dim) return fail("tok_embd size mismatch.");
    if (output.size() != vocab_dim) return fail("output lm_head size mismatch.");
    if (nextn_enorm.size() != dim) return fail("nextn.enorm size mismatch.");
    if (nextn_hnorm.size() != dim) return fail("nextn.hnorm size mismatch.");
    if (nextn_eh_proj.size() != eh_proj_sz) return fail("nextn.eh_proj size mismatch.");
    if (nextn_shared_head_norm.size() != dim) return fail("nextn.shared_head_norm size mismatch.");

    if (attn_norm.size() != dim) return fail("attn_norm size mismatch.");
    if (attn_q.size() != q_dim_dim) return fail("attn_q size mismatch.");
    if (attn_k.size() != kv_dim_dim) return fail("attn_k size mismatch.");
    if (attn_v.size() != kv_dim_dim) return fail("attn_v size mismatch.");
    if (attn_output.size() != q_dim_dim) return fail("attn_output size mismatch.");

    if (ffn_norm.size() != dim) return fail("ffn_norm size mismatch.");
    if (ffn_gate_inp.size() != n_exp_dim) return fail("ffn_gate_inp size mismatch.");
    if (!ffn_router_bias.empty() && ffn_router_bias.size() != n_exp) {
      return fail("ffn_router_bias size mismatch.");
    }
    if (!ffn_gate_exps.empty() && ffn_gate_exps.size() != exp_total) {
      return fail("ffn_gate_exps size mismatch.");
    }
    if (ffn_up_exps.size() != exp_total) return fail("ffn_up_exps size mismatch.");
    if (ffn_down_exps.size() != exp_total) return fail("ffn_down_exps size mismatch.");

    if (cfg.moe_shared_dim > 0U) {
      const size_t sh = cfg.moe_shared_dim;
      size_t sh_dim = 0U;
      if (!checked_mul(sh, dim, sh_dim)) {
        return fail("Shared expert weights dimensions overflow size_t.");
      }
      if (ffn_up_shexp.size() != sh_dim || ffn_down_shexp.size() != sh_dim) {
        return fail("Shared expert weights size mismatch.");
      }
      if (!ffn_gate_shexp.empty() && ffn_gate_shexp.size() != sh_dim) {
        return fail("Shared expert gate weights size mismatch.");
      }
    }
    return true;
  }
};

namespace detail {

inline bool load_mtp_layer_from_table(const MtpGgufTensorTable& mtp_table,
                                      const MtpGgufTensorTable& main_table,
                                      const std::string& prefix,
                                      const BuiltinMtpConfig& cfg,
                                      BuiltinMtpWeights& out,
                                      std::string* out_error) {
  auto fetch_required = [&](const MtpGgufTensorTable& primary,
                            const MtpGgufTensorTable* fallback,
                            const std::string& key,
                            std::vector<float>& dst) -> bool {
    if (const auto* v = primary.find(key)) {
      dst = *v;
      return true;
    }
    if (fallback != nullptr) {
      if (const auto* v = fallback->find(key)) {
        dst = *v;
        return true;
      }
    }
    if (out_error) *out_error = "Missing required MTP GGUF tensor: " + key;
    return false;
  };

  auto fetch_optional = [&](const MtpGgufTensorTable& primary,
                            const std::string& key,
                            std::vector<float>& dst) {
    if (const auto* v = primary.find(key)) {
      dst = *v;
    } else {
      dst.clear();
    }
  };

  // Shared token_embd & output lm_head (prefer main_table, allow separate GGUF override if main omits)
  if (!fetch_required(main_table, &mtp_table, "token_embd.weight", out.tok_embd)) return false;
  if (const auto* out_w = main_table.find("output.weight")) {
    out.output = *out_w;
  } else if (const auto* out_w_mtp = mtp_table.find("output.weight")) {
    out.output = *out_w_mtp;
  } else {
    // Tied embedding fallback if output.weight is absent
    out.output = out.tok_embd;
  }

  // Megatron-norm MTP tensors
  if (!fetch_required(mtp_table, nullptr, prefix + "nextn.enorm.weight", out.nextn_enorm)) {
    return false;
  }
  if (!fetch_required(mtp_table, nullptr, prefix + "nextn.hnorm.weight", out.nextn_hnorm)) {
    return false;
  }
  if (!fetch_required(mtp_table, nullptr, prefix + "nextn.eh_proj.weight", out.nextn_eh_proj)) {
    return false;
  }
  if (!fetch_required(mtp_table, nullptr, prefix + "nextn.shared_head_norm.weight",
                      out.nextn_shared_head_norm)) {
    return false;
  }

  // DSA-MQA attention tensors
  if (!fetch_required(mtp_table, nullptr, prefix + "attn_norm.weight", out.attn_norm)) return false;
  if (!fetch_required(mtp_table, nullptr, prefix + "attn_q.weight", out.attn_q)) return false;
  if (!fetch_required(mtp_table, nullptr, prefix + "attn_k.weight", out.attn_k)) return false;
  if (!fetch_required(mtp_table, nullptr, prefix + "attn_v.weight", out.attn_v)) return false;
  if (!fetch_required(mtp_table, nullptr, prefix + "attn_output.weight", out.attn_output)) {
    return false;
  }

  // Routed MoE FFN tensors
  if (!fetch_required(mtp_table, nullptr, prefix + "ffn_norm.weight", out.ffn_norm)) return false;
  if (!fetch_required(mtp_table, nullptr, prefix + "ffn_gate_inp.weight", out.ffn_gate_inp)) {
    return false;
  }
  fetch_optional(mtp_table, prefix + "exp_probs_b.bias", out.ffn_router_bias);
  if (out.ffn_router_bias.empty()) {
    fetch_optional(mtp_table, prefix + "ffn_gate_inp.bias", out.ffn_router_bias);
  }
  fetch_optional(mtp_table, prefix + "ffn_gate_exps.weight", out.ffn_gate_exps);
  if (!fetch_required(mtp_table, nullptr, prefix + "ffn_up_exps.weight", out.ffn_up_exps)) {
    return false;
  }
  if (!fetch_required(mtp_table, nullptr, prefix + "ffn_down_exps.weight", out.ffn_down_exps)) {
    return false;
  }

  // Optional shared expert tensors
  fetch_optional(mtp_table, prefix + "ffn_gate_shexp.weight", out.ffn_gate_shexp);
  fetch_optional(mtp_table, prefix + "ffn_up_shexp.weight", out.ffn_up_shexp);
  fetch_optional(mtp_table, prefix + "ffn_down_shexp.weight", out.ffn_down_shexp);

  return out.validate(cfg, out_error);
}

} // namespace detail

// ============================================================================
// MTP Forward Step & Speculative Rollout Result Structures
// ============================================================================

struct MtpStepOutput {
  bool ok = false;
  std::vector<float> cur_hidden; // [dim] post-MoE hidden state fed into next MTP step
  std::vector<float> out_norm;   // [dim] rms_norm(cur, nextn.shared_head_norm)
  std::vector<float> logits;     // [vocab_size] shared lm_head logits
  std::vector<uint32_t> selected_experts;
  std::string error;
};

struct MtpDraftRollout {
  bool ok = false;
  bool mtp_active = false;
  MtpSourceMode source_mode = MtpSourceMode::Disabled;
  uint32_t requested_k = 0U;
  uint32_t drafted_k = 0U;
  std::vector<uint32_t> draft_tokens;
  std::vector<std::vector<float>> draft_logits;
  std::vector<float> final_hidden;
  std::string error;
};

struct MtpSpeculativeStepOutcome {
  bool ok = false;
  bool used_mtp = false;
  MtpDraftRollout draft;
  SpeculativeVerifyResult verify;
  uint32_t next_draft_k = 0U;
  uint32_t committed_kv_len = 0U;
  std::string error;
};

// ============================================================================
// BuiltinMtpDrafter (Exact Port of ggml-org/llama.cpp#35052)
// ============================================================================
class BuiltinMtpDrafter {
 public:
  BuiltinMtpDrafter() = default;

  // Load MTP drafter according to BuiltinMtpConfig:
  //   - If cfg.no_mtp is true -> Disabled mode (graceful fallback).
  //   - If separate_gguf != nullptr and has separate MTP weights -> SeparateGguf mode.
  //   - Else if main_gguf has `blk.<il>.nextn.*` -> CombinedGguf mode (`il = 40`).
  //   - Else -> Disabled mode (graceful fallback, returns true with active == false).
  bool load(const BuiltinMtpConfig& cfg,
            const MtpGgufTensorTable& main_gguf,
            const MtpGgufTensorTable* separate_gguf = nullptr,
            std::string* out_error = nullptr) {
    reset_state();
    cfg_ = cfg;
    cfg_.draft_k = std::clamp(cfg_.draft_k, kMtpMinDraftK, kMtpMaxDraftK);

    if (cfg_.no_mtp) {
      cfg_.has_builtin_mtp = false;
      cfg_.has_separate_mtp = false;
      source_mode_ = MtpSourceMode::Disabled;
      loaded_ = false;
      return true;
    }

    const bool sep_present =
        (separate_gguf != nullptr) && detect_separate_mtp_in_gguf(*separate_gguf, cfg_.il);
    const bool combined_present = detect_combined_mtp_in_gguf(main_gguf, cfg_.il);

    cfg_.has_separate_mtp = sep_present;
    cfg_.has_builtin_mtp = combined_present;

    const MtpSourceMode target_mode = resolve_mtp_source_mode(cfg_);
    if (target_mode == MtpSourceMode::Disabled) {
      source_mode_ = MtpSourceMode::Disabled;
      loaded_ = false;
      return true; // Graceful missing-MTP fallback
    }

    if (target_mode == MtpSourceMode::SeparateGguf) {
      auto has_all_four = [&](const std::string& pfx) -> bool {
        return separate_gguf->contains(pfx + "nextn.eh_proj.weight") &&
               separate_gguf->contains(pfx + "nextn.enorm.weight") &&
               separate_gguf->contains(pfx + "nextn.hnorm.weight") &&
               separate_gguf->contains(pfx + "nextn.shared_head_norm.weight");
      };
      std::string prefix = "blk.0.";
      if (!has_all_four(prefix)) {
        if (has_all_four("")) {
          prefix = "";
        } else {
          prefix = "blk." + std::to_string(cfg_.il) + ".";
        }
      }
      if (!detail::load_mtp_layer_from_table(*separate_gguf, main_gguf, prefix, cfg_, weights_,
                                             out_error)) {
        reset_state();
        source_mode_ = MtpSourceMode::Disabled;
        loaded_ = false;
        return false;
      }
      source_mode_ = MtpSourceMode::SeparateGguf;
      loaded_ = true;
      return true;
    }

    // CombinedGguf (`blk.40.*` inside main GGUF)
    const std::string prefix = "blk." + std::to_string(cfg_.il) + ".";
    if (!detail::load_mtp_layer_from_table(main_gguf, main_gguf, prefix, cfg_, weights_,
                                           out_error)) {
      reset_state();
      source_mode_ = MtpSourceMode::Disabled;
      loaded_ = false;
      return false;
    }
    source_mode_ = MtpSourceMode::CombinedGguf;
    loaded_ = true;
    return true;
  }

  bool is_active() const noexcept {
    return loaded_ && source_mode_ != MtpSourceMode::Disabled && !cfg_.no_mtp;
  }

  MtpSourceMode source_mode() const noexcept { return source_mode_; }
  const BuiltinMtpConfig& config() const noexcept { return cfg_; }
  uint32_t kv_length() const noexcept { return static_cast<uint32_t>(k_cache_.size()); }

  void reset_kv() {
    k_cache_.clear();
    v_cache_.clear();
  }

  void truncate_kv(uint32_t new_len) {
    if (new_len < k_cache_.size()) {
      k_cache_.resize(new_len);
      v_cache_.resize(new_len);
    }
  }

  // Exact Megatron-norm MTP single-step forward pass (llama.cpp#35052):
  //   1. e = rms_norm(tok_embd[tok], nextn.enorm)
  //   2. h = rms_norm(trunk_hidden, nextn.hnorm)
  //   3. x = eh_proj(concat(e, h))
  //   4. residual = x + dsa_mqa(rms_norm(x, attn_norm))
  //   5. cur = residual + moe(rms_norm(residual, ffn_norm), routed)
  //   6. out = rms_norm(cur, nextn.shared_head_norm) -> shared output lm_head logits
  MtpStepOutput forward_step(uint32_t tok,
                             std::span<const float> trunk_hidden,
                             uint32_t pos) {
    MtpStepOutput res{};
    if (!is_active()) {
      res.error = "Built-in MTP drafter is inactive or disabled.";
      return res;
    }
    if (tok >= cfg_.vocab_size) {
      res.error = "Input token ID out of vocabulary range.";
      return res;
    }
    if (trunk_hidden.size() != cfg_.dim) {
      res.error = "trunk_hidden dimension mismatch.";
      return res;
    }

    if (pos >= kMaxPositionEmbeddings || pos > k_cache_.size()) {
      res.error = "MTP position out of bounds or non-contiguous with KV cache.";
      return res;
    }

    const size_t dim = cfg_.dim;
    const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

    // 1. e = rms_norm(tok_embd[tok], nextn.enorm)
    // Norm directly into the consumer's concatenated input.
    scratch_concat_eh_.resize(2U * dim);
    const float* tok_vec = weights_.tok_embd.data() + static_cast<size_t>(tok) * dim;
    detail::rms_norm_f32_mtp(tok_vec, weights_.nextn_enorm.data(), scratch_concat_eh_.data(), dim, cfg_.rms_eps);
    detail::rms_norm_f32_mtp(trunk_hidden.data(), weights_.nextn_hnorm.data(),
                             scratch_concat_eh_.data() + dim, dim, cfg_.rms_eps);

    scratch_x_.resize(dim);
    detail::gemv_f32_mtp(weights_.nextn_eh_proj.data(), scratch_concat_eh_.data(), scratch_x_.data(),
                         dim, 2U * dim);

    // 4. residual = x + dsa_mqa(rms_norm(x, attn_norm))
    scratch_x_attn_norm_.resize(dim);
    detail::rms_norm_f32_mtp(scratch_x_.data(), weights_.attn_norm.data(), scratch_x_attn_norm_.data(),
                             dim, cfg_.rms_eps);

    scratch_q_.resize(q_dim);
    std::vector<float> k(kv_dim, 0.0f);
    std::vector<float> v(kv_dim, 0.0f);
    detail::gemv_f32_mtp(weights_.attn_q.data(), scratch_x_attn_norm_.data(), scratch_q_.data(), q_dim, dim);
    detail::gemv_f32_mtp(weights_.attn_k.data(), scratch_x_attn_norm_.data(), k.data(), kv_dim, dim);
    detail::gemv_f32_mtp(weights_.attn_v.data(), scratch_x_attn_norm_.data(), v.data(), kv_dim, dim);

    const uint32_t half = cfg_.head_dim / 2U;
    if (rope_denominators_.size() != half || rope_theta_cached_ != cfg_.rope_theta ||
        rope_dim_cached_ != cfg_.head_dim) {
      rope_denominators_.resize(half);
      const double theta = static_cast<double>(cfg_.rope_theta > 0.0f ? cfg_.rope_theta : kRopeTheta);
      for (uint32_t j = 0; j < half; ++j) {
        rope_denominators_[j] = std::pow(theta, (2.0 * static_cast<double>(j)) / cfg_.head_dim);
      }
      rope_theta_cached_ = cfg_.rope_theta;
      rope_dim_cached_ = cfg_.head_dim;
    }
    rope_cos_.resize(half);
    rope_sin_.resize(half);
    for (uint32_t j = 0; j < half; ++j) {
      const double angle = static_cast<double>(pos) / rope_denominators_[j];
      rope_cos_[j] = std::cos(angle);
      rope_sin_[j] = std::sin(angle);
    }
    detail::apply_rope_angles_mtp(scratch_q_.data(), cfg_.n_heads, cfg_.head_dim, rope_cos_, rope_sin_);
    detail::apply_rope_angles_mtp(k.data(), cfg_.n_kv_heads, cfg_.head_dim, rope_cos_, rope_sin_);

    // Reuse an existing speculative slot on replacement. Do not reserve
    // exactly size+1; geometric growth avoids quadratic vector relocation.
    if (pos < k_cache_.size()) {
      k_cache_.resize(static_cast<size_t>(pos) + 1U);
      v_cache_.resize(static_cast<size_t>(pos) + 1U);
      k_cache_[pos].swap(k);
      v_cache_[pos].swap(v);
    } else {
      k_cache_.push_back(std::move(k));
      v_cache_.push_back(std::move(v));
    }

    const size_t seq_len = k_cache_.size();
    const uint32_t heads_per_kv = cfg_.n_heads / cfg_.n_kv_heads;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(cfg_.head_dim));
    scratch_attn_ctx_.assign(q_dim, 0.0f);
    scratch_scores_.resize(seq_len);
    scratch_active_pos_.resize(seq_len);

    for (uint32_t hq = 0; hq < cfg_.n_heads; ++hq) {
      const uint32_t hkv = hq / heads_per_kv;
      const float* q_ptr = scratch_q_.data() + static_cast<size_t>(hq) * cfg_.head_dim;

      double max_s = -std::numeric_limits<double>::infinity();
      for (size_t t = 0; t < seq_len; ++t) {
        const float* k_ptr = k_cache_[t].data() + static_cast<size_t>(hkv) * cfg_.head_dim;
        const double sc = static_cast<double>(detail::dot_f32_mtp(q_ptr, k_ptr, cfg_.head_dim)) *
                          inv_sqrt_d;
        scratch_scores_[t] = std::isfinite(sc) ? sc : -std::numeric_limits<double>::infinity();
        scratch_active_pos_[t] = t;
        max_s = std::max(max_s, scratch_scores_[t]);
      }

      size_t keep_len = seq_len;
      if (cfg_.dsa_top_k > 0U && seq_len > cfg_.dsa_top_k) {
        keep_len = cfg_.dsa_top_k;
        std::partial_sort(scratch_active_pos_.begin(),
                          scratch_active_pos_.begin() + static_cast<std::ptrdiff_t>(keep_len),
                          scratch_active_pos_.end(),
                          [this](size_t a, size_t b) {
                            if (scratch_scores_[a] != scratch_scores_[b]) {
                              return scratch_scores_[a] > scratch_scores_[b];
                            }
                            return a < b;
                          });
      }

      double sum_exp = 0.0;
      scratch_weights_attn_.resize(keep_len);
      for (size_t i = 0; i < keep_len; ++i) {
        const double w = std::isfinite(max_s)
                             ? std::exp(scratch_scores_[scratch_active_pos_[i]] - max_s)
                             : 0.0;
        scratch_weights_attn_[i] = w;
        sum_exp += w;
      }

      float* ctx_ptr = scratch_attn_ctx_.data() + static_cast<size_t>(hq) * cfg_.head_dim;
      const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
      scratch_value_acc_.assign(cfg_.head_dim, 0.0);
      for (size_t i = 0; i < keep_len; ++i) {
        const float* v_ptr = v_cache_[scratch_active_pos_[i]].data() + static_cast<size_t>(hkv) * cfg_.head_dim;
        const double w = scratch_weights_attn_[i] * inv_sum;
        for (uint32_t d = 0; d < cfg_.head_dim; ++d) {
          scratch_value_acc_[d] += w * static_cast<double>(v_ptr[d]);
        }
      }
      for (uint32_t d = 0; d < cfg_.head_dim; ++d)
        ctx_ptr[d] = detail::sanitize_f32_mtp(static_cast<float>(scratch_value_acc_[d]));
    }

    scratch_attn_out_.resize(dim);
    detail::gemv_f32_mtp(weights_.attn_output.data(), scratch_attn_ctx_.data(),
                         scratch_attn_out_.data(), dim, q_dim);

    scratch_residual_.resize(dim);
    for (size_t i = 0; i < dim; ++i) {
      scratch_residual_[i] = detail::sanitize_f32_mtp(scratch_x_[i] + scratch_attn_out_[i]);
    }

    // 5. cur = residual + moe(rms_norm(residual, ffn_norm), routed)
    scratch_res_ffn_norm_.resize(dim);
    detail::rms_norm_f32_mtp(scratch_residual_.data(), weights_.ffn_norm.data(),
                             scratch_res_ffn_norm_.data(), dim, cfg_.rms_eps);

    const size_t n_exp = cfg_.n_routed_experts;
    const size_t top_k = std::min<size_t>(cfg_.moe_top_k, n_exp);
    const size_t exp_dim = cfg_.moe_expert_dim;

    scratch_router_logits_.resize(n_exp);
    detail::gemv_f32_mtp(weights_.ffn_gate_inp.data(), scratch_res_ffn_norm_.data(),
                         scratch_router_logits_.data(), n_exp, dim);

    scratch_router_sig_.resize(n_exp);
    scratch_router_sel_.resize(n_exp);
    scratch_exp_ids_.resize(n_exp);
    for (size_t e_idx = 0; e_idx < n_exp; ++e_idx) {
      const float s = detail::sigmoid_f32_mtp(scratch_router_logits_[e_idx]);
      scratch_router_sig_[e_idx] = s;
      const float raw_bias =
          weights_.ffn_router_bias.empty() ? 0.0f : weights_.ffn_router_bias[e_idx];
      const float bias = std::isfinite(raw_bias) ? raw_bias : 0.0f;
      const float sel = s + bias;
      scratch_router_sel_[e_idx] =
          std::isfinite(sel) ? sel : -std::numeric_limits<float>::infinity();
      scratch_exp_ids_[e_idx] = static_cast<uint32_t>(e_idx);
    }

    std::partial_sort(scratch_exp_ids_.begin(),
                      scratch_exp_ids_.begin() + static_cast<std::ptrdiff_t>(top_k),
                      scratch_exp_ids_.end(),
                      [this](uint32_t a, uint32_t b) {
                        if (scratch_router_sel_[a] != scratch_router_sel_[b]) {
                          return scratch_router_sel_[a] > scratch_router_sel_[b];
                        }
                        return a < b;
                      });

    double sig_sum = 0.0;
    for (size_t i = 0; i < top_k; ++i) {
      sig_sum += static_cast<double>(scratch_router_sig_[scratch_exp_ids_[i]]);
    }
    const double weight_scale =
        (sig_sum > 0.0) ? (static_cast<double>(cfg_.moe_routed_scale) / sig_sum) : 0.0;

    scratch_moe_out_.assign(dim, 0.0f);
    scratch_exp_hidden_.resize(exp_dim);
    scratch_exp_out_.resize(dim);
    const bool has_gate_exps = !weights_.ffn_gate_exps.empty();

    res.selected_experts.reserve(top_k);
    for (size_t i = 0; i < top_k; ++i) {
      const uint32_t eid = scratch_exp_ids_[i];
      res.selected_experts.push_back(eid);
      const float route_w =
          detail::sanitize_f32_mtp(static_cast<float>(
              static_cast<double>(scratch_router_sig_[eid]) * weight_scale));
      if (route_w == 0.0f) continue;

      const size_t up_off = static_cast<size_t>(eid) * exp_dim * dim;
      const size_t down_off = static_cast<size_t>(eid) * dim * exp_dim;
      const float* w_up = weights_.ffn_up_exps.data() + up_off;
      const float* w_down = weights_.ffn_down_exps.data() + down_off;

      if (has_gate_exps) {
        const float* w_gate = weights_.ffn_gate_exps.data() + up_off;
        for (size_t j = 0; j < exp_dim; ++j) {
          const float g = detail::dot_f32_mtp(w_gate + j * dim, scratch_res_ffn_norm_.data(), dim);
          const float u = detail::dot_f32_mtp(w_up + j * dim, scratch_res_ffn_norm_.data(), dim);
          scratch_exp_hidden_[j] = detail::sanitize_f32_mtp(detail::silu_f32_mtp(g) * u);
        }
      } else {
        for (size_t j = 0; j < exp_dim; ++j) {
          const float u = detail::dot_f32_mtp(w_up + j * dim, scratch_res_ffn_norm_.data(), dim);
          scratch_exp_hidden_[j] = detail::squared_relu_tanh_clamp16_mtp(u);
        }
      }

      detail::gemv_f32_mtp(w_down, scratch_exp_hidden_.data(), scratch_exp_out_.data(), dim, exp_dim);
      for (size_t d = 0; d < dim; ++d) {
        scratch_moe_out_[d] =
            detail::sanitize_f32_mtp(scratch_moe_out_[d] + route_w * scratch_exp_out_[d]);
      }
    }

    // Optional shared expert
    if (cfg_.moe_shared_dim > 0U && !weights_.ffn_up_shexp.empty() &&
        !weights_.ffn_down_shexp.empty()) {
      const size_t sh = cfg_.moe_shared_dim;
      scratch_sh_hidden_.resize(sh);
      const bool has_sh_gate = !weights_.ffn_gate_shexp.empty();
      for (size_t j = 0; j < sh; ++j) {
        const float u = detail::dot_f32_mtp(weights_.ffn_up_shexp.data() + j * dim,
                                            scratch_res_ffn_norm_.data(), dim);
        if (has_sh_gate) {
          const float g = detail::dot_f32_mtp(weights_.ffn_gate_shexp.data() + j * dim,
                                              scratch_res_ffn_norm_.data(), dim);
          scratch_sh_hidden_[j] = detail::sanitize_f32_mtp(detail::silu_f32_mtp(g) * u);
        } else {
          scratch_sh_hidden_[j] = detail::squared_relu_tanh_clamp16_mtp(u);
        }
      }
      scratch_sh_out_.resize(dim);
      detail::gemv_f32_mtp(weights_.ffn_down_shexp.data(), scratch_sh_hidden_.data(),
                           scratch_sh_out_.data(), dim, sh);
      for (size_t d = 0; d < dim; ++d) {
        scratch_moe_out_[d] = detail::sanitize_f32_mtp(scratch_moe_out_[d] + scratch_sh_out_[d]);
      }
    }

    res.cur_hidden.resize(dim, 0.0f);
    for (size_t d = 0; d < dim; ++d) {
      res.cur_hidden[d] = detail::sanitize_f32_mtp(scratch_residual_[d] + scratch_moe_out_[d]);
    }

    // 6. out = rms_norm(cur, nextn.shared_head_norm) -> shared output lm_head logits
    res.out_norm.resize(dim, 0.0f);
    detail::rms_norm_f32_mtp(res.cur_hidden.data(), weights_.nextn_shared_head_norm.data(),
                             res.out_norm.data(), dim, cfg_.rms_eps);

    res.logits.resize(cfg_.vocab_size, 0.0f);
    detail::gemv_f32_mtp(weights_.output.data(), res.out_norm.data(), res.logits.data(),
                         cfg_.vocab_size, dim);

    res.ok = true;
    return res;
  }

  // Autoregressive K-step speculative draft rollout (K in 1..3; default K=2).
  // When MTP is disabled (--no-mtp or missing weights), returns a clean fallback rollout
  // with `ok = true, mtp_active = false, drafted_k = 0`.
  MtpDraftRollout draft_k_steps(uint32_t last_committed_token,
                                std::span<const float> trunk_hidden,
                                uint32_t start_pos,
                                uint32_t requested_k,
                                const SamplingConfig& sampling,
                                Xoshiro256PlusPlus& rng) {
    MtpDraftRollout rollout{};
    rollout.source_mode = source_mode_;
    rollout.requested_k = requested_k;

    if (!is_active() || requested_k == 0U) {
      rollout.ok = true;
      rollout.mtp_active = false;
      rollout.drafted_k = 0U;
      return rollout;
    }

    const uint32_t k = std::clamp(requested_k, kMtpMinDraftK, kMtpMaxDraftK);
    if (static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(k) >
        static_cast<uint64_t>(kMaxPositionEmbeddings)) {
      rollout.ok = false;
      rollout.error = "MTP draft rollout exceeds max position embeddings.";
      return rollout;
    }
    rollout.mtp_active = true;
    rollout.draft_tokens.reserve(k);
    rollout.draft_logits.reserve(k);

    uint32_t cur_tok = last_committed_token;
    std::vector<float> cur_hidden(trunk_hidden.begin(), trunk_hidden.end());

    for (uint32_t step = 0; step < k; ++step) {
      MtpStepOutput step_out = forward_step(cur_tok, cur_hidden, start_pos + step);
      if (!step_out.ok) {
        rollout.ok = false;
        rollout.error = step_out.error;
        truncate_kv(start_pos);
        return rollout;
      }

      const uint32_t next_tok = sample_token(step_out.logits, sampling, rng);
      rollout.draft_tokens.push_back(next_tok);
      rollout.draft_logits.push_back(std::move(step_out.logits));

      cur_tok = next_tok;
      cur_hidden = std::move(step_out.cur_hidden);
    }

    rollout.drafted_k = static_cast<uint32_t>(rollout.draft_tokens.size());
    rollout.final_hidden = std::move(cur_hidden);
    rollout.ok = true;
    return rollout;
  }

  // Convenience overload using cfg_.draft_k (default K=2).
  MtpDraftRollout draft_steps(uint32_t last_committed_token,
                              std::span<const float> trunk_hidden,
                              uint32_t start_pos,
                              const SamplingConfig& sampling,
                              Xoshiro256PlusPlus& rng) {
    return draft_k_steps(last_committed_token, trunk_hidden, start_pos, cfg_.draft_k, sampling,
                         rng);
  }

  // Lossless speculative verification integration (Leviathan et al. / Chen et al., Delta-KLD = 0.0)
  // coupled with MTP KV-cache rollback and AdaptiveMtpController feedback.
  // - If `draft` was inactive (e.g. --no-mtp), falls back to standard 1-token sampling from
  //   `target_logits[0]`.
  // - Otherwise verifies `draft.draft_tokens` against `target_logits` (size K+1), rolls back
  //   rejected MTP KV entries to `base_pos + num_accepted`, and updates `controller`.
  MtpSpeculativeStepOutcome verify_and_commit(
      const MtpDraftRollout& draft,
      uint32_t base_pos,
      const std::vector<std::vector<float>>& target_logits,
      const SamplingConfig& sampling,
      Xoshiro256PlusPlus& rng,
      AdaptiveMtpController* controller = nullptr) {
    MtpSpeculativeStepOutcome outcome{};
    outcome.draft = draft;

    if (!draft.ok) {
      outcome.ok = false;
      outcome.error = draft.error.empty() ? "Invalid MTP draft rollout." : draft.error;
      return outcome;
    }

    // Graceful non-MTP fallback (--no-mtp or missing MTP layer)
    if (!draft.mtp_active || draft.draft_tokens.empty()) {
      if (target_logits.empty()) {
        outcome.ok = false;
        outcome.error = "Missing target_logits[0] for non-MTP decode fallback.";
        return outcome;
      }
      const uint32_t tok = sample_token(target_logits[0], sampling, rng);
      outcome.used_mtp = false;
      outcome.verify.valid = true;
      outcome.verify.num_drafted = 0U;
      outcome.verify.num_accepted = 0U;
      outcome.verify.all_accepted = false;
      outcome.verify.first_rejected_index = -1;
      outcome.verify.bonus_or_correction_token = tok;
      if (base_pos >= kMaxPositionEmbeddings) {
        outcome.ok = false;
        outcome.error = "MTP base_pos exceeds max position embeddings.";
        return outcome;
      }
      outcome.verify.emitted_tokens = {tok};
      outcome.committed_kv_len = base_pos + 1U;
      outcome.next_draft_k = controller ? controller->current_draft_k() : 0U;
      outcome.ok = true;
      return outcome;
    }

    outcome.used_mtp = true;
    outcome.verify = verify_mtp_draft_step_from_logits(
        draft.draft_tokens, target_logits, draft.draft_logits, sampling, rng);
    if (!outcome.verify.valid) {
      outcome.ok = false;
      outcome.error = outcome.verify.error;
      truncate_kv(base_pos);
      return outcome;
    }

    // Roll back MTP KV cache for any rejected speculative draft positions
    if (static_cast<uint64_t>(base_pos) + static_cast<uint64_t>(outcome.verify.num_accepted) >
        static_cast<uint64_t>(kMaxPositionEmbeddings)) {
      outcome.ok = false;
      outcome.error = "MTP committed KV length exceeds max position embeddings.";
      truncate_kv(base_pos);
      return outcome;
    }
    const uint32_t accepted_kv_len = base_pos + outcome.verify.num_accepted;
    truncate_kv(accepted_kv_len);
    outcome.committed_kv_len = accepted_kv_len;

    if (controller != nullptr) {
      outcome.next_draft_k =
          controller->observe(outcome.verify.num_drafted, outcome.verify.num_accepted);
    } else {
      outcome.next_draft_k = cfg_.draft_k;
    }
    outcome.ok = true;
    return outcome;
  }

 private:
  void reset_state() {
    weights_ = {};
    k_cache_.clear();
    v_cache_.clear();
    source_mode_ = MtpSourceMode::Disabled;
    loaded_ = false;
  }

  BuiltinMtpConfig cfg_{};
  BuiltinMtpWeights weights_{};
  std::vector<std::vector<float>> k_cache_;
  std::vector<std::vector<float>> v_cache_;
  std::vector<double> rope_denominators_, rope_cos_, rope_sin_, scratch_value_acc_;
  float rope_theta_cached_ = 0.0f;
  uint32_t rope_dim_cached_ = 0U;
  std::vector<float> scratch_concat_eh_;
  std::vector<float> scratch_x_;
  std::vector<float> scratch_x_attn_norm_;
  std::vector<float> scratch_q_;
  std::vector<float> scratch_attn_ctx_;
  std::vector<double> scratch_scores_;
  std::vector<size_t> scratch_active_pos_;
  std::vector<double> scratch_weights_attn_;
  std::vector<float> scratch_attn_out_;
  std::vector<float> scratch_residual_;
  std::vector<float> scratch_res_ffn_norm_;
  std::vector<float> scratch_router_logits_;
  std::vector<float> scratch_router_sig_;
  std::vector<float> scratch_router_sel_;
  std::vector<uint32_t> scratch_exp_ids_;
  std::vector<float> scratch_moe_out_;
  std::vector<float> scratch_exp_hidden_;
  std::vector<float> scratch_exp_out_;
  std::vector<float> scratch_sh_hidden_;
  std::vector<float> scratch_sh_out_;
  MtpSourceMode source_mode_ = MtpSourceMode::Disabled;
  bool loaded_ = false;
};

} // namespace strata::nemochonk
