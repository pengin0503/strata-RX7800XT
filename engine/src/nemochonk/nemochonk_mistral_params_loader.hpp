#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_safetensors_reader.hpp"
#include "nemochonk_tekken_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// NemoChonk-Nano-95B-A7B-Preview Native Mistral Loader Constants
// Ported from ddalcu/mlx-serve#1853:
//   - Native Mistral `params.json` discovery & 95B strict validation
//   - `consolidated.safetensors.index.json` shard resolution + `--no-vision`
//   - Native `tekken.json` v15 header/config/vocab validator
//   - `Caps.prompt_last_row` prefill optimization preserving [1, T, H] for MTP
// ============================================================================

inline constexpr uint32_t kMistral95BDim = kDim;                         // 3072
inline constexpr uint32_t kMistral95BNumSublayers = kNumSublayers;       // 72
inline constexpr uint32_t kMistral95BNumBlocks =
    kNumGdpLayers + kNumDsaLayers;                                       // 40 (blk.0..39; blk.40 is MTP)
inline constexpr uint32_t kMistral95BDsaHeadDim = kDsaHeadDim;           // 256
inline constexpr uint32_t kMistral95BGdpHeadDim = kGdpQkDim;             // 128
inline constexpr uint32_t kMistral95BVocabSize = kVocabSize;             // 262144
inline constexpr uint32_t kMistral95BMoeNumExperts = kMoeNumRoutedExperts; // 512
inline constexpr uint32_t kMistral95BMoeTopK = kMoeTopK;                 // 10
inline constexpr uint32_t kMistral95BMoeSharedExperts = kMoeNumSharedExperts; // 1
inline constexpr uint32_t kMistral95BMoeLatentSize = kMoeExpertLatentDim; // 768
inline constexpr uint32_t kMistral95BHyperConnectionCount = kWideResiduals; // 3
inline constexpr uint32_t kMistral95BGdpHouseholderRank = kGdpHouseholderOrder; // 3
inline constexpr uint32_t kMistral95BGdpConvKernel = kGdpConvKernel;     // 4
inline constexpr uint32_t kMistral95BDsaIndexerTopK = kDsaTopK;          // 2048

inline constexpr uint32_t kTekkenV15DefaultVocabSize = 261144U;
inline constexpr uint32_t kTekkenV15DefaultNumSpecialTokens = 1000U;
inline constexpr uint32_t kTekkenV15TotalVocabSize =
    kTekkenV15DefaultVocabSize + kTekkenV15DefaultNumSpecialTokens;       // 262144
inline constexpr std::string_view kTekkenV15ExpectedVersion = "v15";

inline constexpr uint64_t kMaxMistralParamsJsonBytes = 4ULL * 1024ULL * 1024ULL;  // 4 MiB
inline constexpr uint64_t kMaxTekkenJsonHeaderBytes = 128ULL * 1024ULL * 1024ULL; // 128 MiB

// ============================================================================
// Structured Native Mistral `params.json` Representation (95B-Exclusive)
// ============================================================================

struct MistralMoeParams95B {
  uint32_t num_experts = 0;
  uint32_t num_experts_per_tok = 0;
  bool shared_expert = false;
  uint32_t num_shared_experts = 0;
  uint32_t latent_size = 0;
  uint32_t expert_hidden_dim = 0;
  float routed_scale = 0.0f;
};

struct MistralWideResidualParams95B {
  uint32_t hyper_connection_count = 0;
  float retention_init = kWideResidualRetentionInit;
};

struct MistralGdpParams95B {
  uint32_t householder_rank = 0;
  uint32_t conv_kernel = 0;
  uint32_t num_qk_heads = 0;
  uint32_t num_v_heads = 0;
  uint32_t qk_dim = 0;
  uint32_t v_dim = 0;
};

struct MistralDsaParams95B {
  uint32_t indexer_top_k = 0;
  uint32_t num_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t indexer_heads = 0;
  uint32_t indexer_head_dim = 0;
};

struct MistralMtpParams95B {
  bool enabled = false;
  uint32_t num_layers = 0;
  bool has_mtp_linear_weight = false;
  std::string mtp_linear_tensor_name;
};

struct MistralParams95B {
  std::string model_name;
  std::string hybrid_pattern;
  uint32_t dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t n_layers = 0;
  uint32_t head_dim = 0;
  uint32_t vocab_size = 0;
  bool tied_embeddings = false;
  float rope_theta = kRopeTheta;
  uint32_t max_position_embeddings = kMaxPositionEmbeddings;

  MistralMoeParams95B moe{};
  MistralWideResidualParams95B wide_residual{};
  MistralGdpParams95B gdp{};
  MistralDsaParams95B dsa{};
  MistralMtpParams95B mtp{};
};

struct MistralParamsLoadResult {
  bool ok = false;
  MistralParams95B params{};
  std::vector<std::string> errors;
  std::vector<std::string> warnings;

  std::string format_diagnostics() const {
    std::ostringstream oss;
    for (size_t i = 0; i < errors.size(); ++i) {
      if (i > 0) oss << "; ";
      oss << "ERROR: " << errors[i];
    }
    for (size_t i = 0; i < warnings.size(); ++i) {
      if (!errors.empty() || i > 0) oss << "; ";
      oss << "WARN: " << warnings[i];
    }
    return oss.str();
  }
};

namespace mistral_loader_detail {

inline bool read_required_u32(const detail::JsonValue& obj,
                              const std::string& key,
                              uint32_t& out,
                              std::vector<std::string>& errors,
                              std::string_view context) {
  const auto* v = obj.find(key);
  if (!v) {
    errors.push_back(std::string(context) + ": missing required integer field '" + key + "'");
    return false;
  }
  uint32_t parsed = 0;
  if (!v->as_u32(parsed)) {
    errors.push_back(std::string(context) + ": field '" + key + "' must be a non-negative uint32");
    return false;
  }
  out = parsed;
  return true;
}

inline bool read_optional_u32(const detail::JsonValue& obj,
                              const std::string& key,
                              uint32_t& out,
                              std::vector<std::string>& errors,
                              std::string_view context) {
  const auto* v = obj.find(key);
  if (!v) return false;
  uint32_t parsed = 0;
  if (!v->as_u32(parsed)) {
    errors.push_back(std::string(context) + ": field '" + key + "' must be a non-negative uint32");
    return false;
  }
  out = parsed;
  return true;
}

inline bool read_optional_f32(const detail::JsonValue& obj,
                              const std::string& key,
                              float& out,
                              std::vector<std::string>& errors,
                              std::string_view context) {
  const auto* v = obj.find(key);
  if (!v) return false;
  double parsed = 0.0;
  if (!v->as_f64(parsed) || !std::isfinite(parsed) ||
      std::fabs(parsed) > static_cast<double>(std::numeric_limits<float>::max()) ||
      !std::isfinite(static_cast<float>(parsed))) {
    errors.push_back(std::string(context) + ": field '" + key + "' must be a finite float32 number");
    return false;
  }
  out = static_cast<float>(parsed);
  return true;
}

inline bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

inline bool ends_with(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

} // namespace mistral_loader_detail

// ============================================================================
// Tensor Classification Helpers (Pixtral Vision & MTP Linear Detection)
// ============================================================================

inline bool is_pixtral_vision_tensor(std::string_view tensor_name) noexcept {
  if (mistral_loader_detail::starts_with(tensor_name, "vision_encoder.")) return true;
  if (mistral_loader_detail::starts_with(tensor_name, "vision_language_adapter.")) return true;
  if (tensor_name.find(".vision_encoder.") != std::string_view::npos) return true;
  if (tensor_name.find(".vision_language_adapter.") != std::string_view::npos) return true;
  return false;
}

inline bool is_mtp_linear_weight_tensor(std::string_view tensor_name) noexcept {
  if (tensor_name == "mtp_linear.weight") return true;
  if (mistral_loader_detail::ends_with(tensor_name, ".mtp_linear.weight")) return true;
  return false;
}

// ============================================================================
// Pillar 1: Native Mistral `params.json` Parser & Strict 95B Validator
// ============================================================================

inline MistralParamsLoadResult parse_and_validate_mistral_params_95b(std::string_view json_text) {
  MistralParamsLoadResult res{};

  if (json_text.empty()) {
    res.errors.push_back("params.json is empty");
    return res;
  }

  detail::JsonValue root;
  detail::MiniJsonParser parser(json_text);
  std::string parse_err;
  if (!parser.parse(root, &parse_err) || root.kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back(parse_err.empty() ? "params.json root must be a JSON object"
                                           : ("params.json parse error: " + parse_err));
    return res;
  }

  auto& p = res.params;

  if (const auto* mn = root.find("model_name")) {
    if (mn->kind == detail::JsonValue::Kind::String) {
      p.model_name = mn->str_val;
    } else {
      res.errors.push_back("params.json: 'model_name' must be a string");
    }
  }

  if (const auto* hp = root.find("hybrid_pattern")) {
    if (hp->kind == detail::JsonValue::Kind::String) {
      p.hybrid_pattern = hp->str_val;
    } else {
      res.errors.push_back("params.json: 'hybrid_pattern' must be a string");
    }
  } else if (const auto* pat = root.find("pattern")) {
    if (pat->kind == detail::JsonValue::Kind::String) {
      p.hybrid_pattern = pat->str_val;
    } else {
      res.errors.push_back("params.json: 'pattern' must be a string");
    }
  }

  // Core required fields
  mistral_loader_detail::read_required_u32(root, "dim", p.dim, res.errors, "params.json");
  mistral_loader_detail::read_required_u32(root, "n_layers", p.n_layers, res.errors, "params.json");
  mistral_loader_detail::read_required_u32(root, "head_dim", p.head_dim, res.errors, "params.json");
  mistral_loader_detail::read_required_u32(root, "vocab_size", p.vocab_size, res.errors, "params.json");

  mistral_loader_detail::read_optional_u32(root, "hidden_dim", p.hidden_dim, res.errors, "params.json");
  if (mistral_loader_detail::read_optional_f32(root, "rope_theta", p.rope_theta, res.errors, "params.json") &&
      p.rope_theta <= 0.0f) {
    res.errors.push_back("params.json: 'rope_theta' must be > 0");
  }
  mistral_loader_detail::read_optional_u32(
      root, "max_position_embeddings", p.max_position_embeddings, res.errors, "params.json");

  if (const auto* te = root.find("tied_embeddings")) {
    if (te->kind != detail::JsonValue::Kind::Bool) {
      res.errors.push_back("params.json: 'tied_embeddings' must be a boolean");
    } else {
      p.tied_embeddings = te->bool_val;
    }
  }

  // MoE block (required)
  const auto* moe_v = root.find("moe");
  if (!moe_v || moe_v->kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back("params.json: missing required 'moe' object");
  } else {
    mistral_loader_detail::read_required_u32(
        *moe_v, "num_experts", p.moe.num_experts, res.errors, "params.json.moe");

    if (moe_v->find("num_experts_per_tok")) {
      mistral_loader_detail::read_required_u32(
          *moe_v, "num_experts_per_tok", p.moe.num_experts_per_tok, res.errors, "params.json.moe");
    } else if (moe_v->find("top_k")) {
      mistral_loader_detail::read_required_u32(
          *moe_v, "top_k", p.moe.num_experts_per_tok, res.errors, "params.json.moe");
    } else {
      res.errors.push_back("params.json.moe: missing required field 'num_experts_per_tok'");
    }

    if (const auto* se = moe_v->find("shared_expert")) {
      if (se->kind == detail::JsonValue::Kind::Bool) {
        p.moe.shared_expert = se->bool_val;
        p.moe.num_shared_experts = se->bool_val ? 1U : 0U;
      } else if (se->kind == detail::JsonValue::Kind::Number) {
        uint32_t cnt = 0;
        if (!se->as_u32(cnt)) {
          res.errors.push_back("params.json.moe: 'shared_expert' numeric count must be non-negative uint32");
        } else {
          p.moe.num_shared_experts = cnt;
          p.moe.shared_expert = (cnt > 0U);
        }
      } else if (se->kind == detail::JsonValue::Kind::Object) {
        uint32_t cnt = 1U;
        if (se->find("count")) {
          mistral_loader_detail::read_optional_u32(
              *se, "count", cnt, res.errors, "params.json.moe.shared_expert");
        } else if (se->find("num_shared_experts")) {
          mistral_loader_detail::read_optional_u32(
              *se, "num_shared_experts", cnt, res.errors, "params.json.moe.shared_expert");
        }
        p.moe.num_shared_experts = cnt;
        p.moe.shared_expert = (cnt > 0U);
      } else {
        res.errors.push_back(
            "params.json.moe: 'shared_expert' must be a boolean, non-negative integer, or object");
      }
    } else if (const auto* nse = moe_v->find("num_shared_experts")) {
      uint32_t cnt = 0;
      if (!nse->as_u32(cnt)) {
        res.errors.push_back("params.json.moe: 'num_shared_experts' must be a non-negative uint32");
      } else {
        p.moe.num_shared_experts = cnt;
        p.moe.shared_expert = (cnt > 0U);
      }
    } else {
      res.errors.push_back("params.json.moe: missing required field 'shared_expert'");
    }

    if (moe_v->find("latent_size")) {
      mistral_loader_detail::read_required_u32(
          *moe_v, "latent_size", p.moe.latent_size, res.errors, "params.json.moe");
    } else if (moe_v->find("expert_latent_dim")) {
      mistral_loader_detail::read_required_u32(
          *moe_v, "expert_latent_dim", p.moe.latent_size, res.errors, "params.json.moe");
    } else {
      res.errors.push_back("params.json.moe: missing required field 'latent_size'");
    }

    mistral_loader_detail::read_optional_u32(
        *moe_v, "expert_hidden_dim", p.moe.expert_hidden_dim, res.errors, "params.json.moe");
    if (mistral_loader_detail::read_optional_f32(
            *moe_v, "routed_scale", p.moe.routed_scale, res.errors, "params.json.moe") &&
        p.moe.routed_scale < 0.0f) {
      res.errors.push_back("params.json.moe: 'routed_scale' must be >= 0");
    }
  }

  // Wide residual block (required)
  const auto* wr_v = root.find("wide_residual");
  if (!wr_v || wr_v->kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back("params.json: missing required 'wide_residual' object");
  } else {
    mistral_loader_detail::read_required_u32(*wr_v,
                                             "hyper_connection_count",
                                             p.wide_residual.hyper_connection_count,
                                             res.errors,
                                             "params.json.wide_residual");
    if (mistral_loader_detail::read_optional_f32(*wr_v,
                                                 "retention_init",
                                                 p.wide_residual.retention_init,
                                                 res.errors,
                                                 "params.json.wide_residual") &&
        (p.wide_residual.retention_init < 0.0f || p.wide_residual.retention_init > 1.0f)) {
      res.errors.push_back("params.json.wide_residual: 'retention_init' must be in [0, 1]");
    }
  }

  // GDP block (required)
  const auto* gdp_v = root.find("gdp");
  if (!gdp_v || gdp_v->kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back("params.json: missing required 'gdp' object");
  } else {
    mistral_loader_detail::read_required_u32(
        *gdp_v, "householder_rank", p.gdp.householder_rank, res.errors, "params.json.gdp");
    mistral_loader_detail::read_required_u32(
        *gdp_v, "conv_kernel", p.gdp.conv_kernel, res.errors, "params.json.gdp");
    mistral_loader_detail::read_optional_u32(
        *gdp_v, "num_qk_heads", p.gdp.num_qk_heads, res.errors, "params.json.gdp");
    mistral_loader_detail::read_optional_u32(
        *gdp_v, "num_v_heads", p.gdp.num_v_heads, res.errors, "params.json.gdp");
    mistral_loader_detail::read_optional_u32(
        *gdp_v, "qk_dim", p.gdp.qk_dim, res.errors, "params.json.gdp");
    mistral_loader_detail::read_optional_u32(
        *gdp_v, "v_dim", p.gdp.v_dim, res.errors, "params.json.gdp");
  }

  // DSA block (required)
  const auto* dsa_v = root.find("dsa");
  if (!dsa_v || dsa_v->kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back("params.json: missing required 'dsa' object");
  } else {
    mistral_loader_detail::read_required_u32(
        *dsa_v, "indexer_top_k", p.dsa.indexer_top_k, res.errors, "params.json.dsa");
    mistral_loader_detail::read_optional_u32(
        *dsa_v, "num_heads", p.dsa.num_heads, res.errors, "params.json.dsa");
    mistral_loader_detail::read_optional_u32(
        *dsa_v, "num_kv_heads", p.dsa.num_kv_heads, res.errors, "params.json.dsa");
    mistral_loader_detail::read_optional_u32(
        *dsa_v, "head_dim", p.dsa.head_dim, res.errors, "params.json.dsa");
    mistral_loader_detail::read_optional_u32(
        *dsa_v, "indexer_heads", p.dsa.indexer_heads, res.errors, "params.json.dsa");
    mistral_loader_detail::read_optional_u32(
        *dsa_v, "indexer_head_dim", p.dsa.indexer_head_dim, res.errors, "params.json.dsa");
  }

  // MTP block (optional in params.json; also cross-validated via index weight_map)
  if (const auto* mtp_v = root.find("mtp")) {
    if (mtp_v->kind == detail::JsonValue::Kind::Bool) {
      p.mtp.enabled = mtp_v->bool_val;
      p.mtp.num_layers = mtp_v->bool_val ? 1U : 0U;
    } else if (mtp_v->kind == detail::JsonValue::Kind::Number) {
      uint32_t nl = 0;
      if (!mtp_v->as_u32(nl)) {
        res.errors.push_back("params.json: 'mtp' numeric layer count must be non-negative uint32");
      } else {
        p.mtp.num_layers = nl;
        p.mtp.enabled = (nl > 0U);
      }
    } else if (mtp_v->kind == detail::JsonValue::Kind::Object) {
      if (const auto* en = mtp_v->find("enabled")) {
        if (en->kind != detail::JsonValue::Kind::Bool) {
          res.errors.push_back("params.json.mtp: 'enabled' must be a boolean");
        } else {
          p.mtp.enabled = en->bool_val;
        }
      }
      if (mtp_v->find("num_layers")) {
        mistral_loader_detail::read_optional_u32(
            *mtp_v, "num_layers", p.mtp.num_layers, res.errors, "params.json.mtp");
        if (p.mtp.num_layers > 0U) p.mtp.enabled = true;
      } else if (p.mtp.enabled && p.mtp.num_layers == 0U) {
        p.mtp.num_layers = 1U;
      }
      if (const auto* lin = mtp_v->find("mtp_linear.weight")) {
        if (lin->kind == detail::JsonValue::Kind::Bool) {
          p.mtp.has_mtp_linear_weight = lin->bool_val;
          if (lin->bool_val) {
            p.mtp.enabled = true;
            if (p.mtp.num_layers == 0U) p.mtp.num_layers = 1U;
            p.mtp.mtp_linear_tensor_name = "mtp_linear.weight";
          }
        } else if (lin->kind == detail::JsonValue::Kind::String && !lin->str_val.empty()) {
          p.mtp.has_mtp_linear_weight = is_mtp_linear_weight_tensor(lin->str_val);
          p.mtp.mtp_linear_tensor_name = lin->str_val;
          if (p.mtp.has_mtp_linear_weight) {
            p.mtp.enabled = true;
            if (p.mtp.num_layers == 0U) p.mtp.num_layers = 1U;
          }
        } else {
          res.errors.push_back("params.json.mtp: 'mtp_linear.weight' must be a boolean or tensor name string");
        }
      }
      if (const auto* has_lin = mtp_v->find("has_mtp_linear_weight")) {
        if (has_lin->kind != detail::JsonValue::Kind::Bool) {
          res.errors.push_back("params.json.mtp: 'has_mtp_linear_weight' must be a boolean");
        } else {
          p.mtp.has_mtp_linear_weight = has_lin->bool_val;
          if (has_lin->bool_val) {
            p.mtp.enabled = true;
            if (p.mtp.num_layers == 0U) p.mtp.num_layers = 1U;
            if (p.mtp.mtp_linear_tensor_name.empty()) {
              p.mtp.mtp_linear_tensor_name = "mtp_linear.weight";
            }
          }
        }
      }
      if (const auto* tname = mtp_v->find("linear_weight_name")) {
        if (tname->kind != detail::JsonValue::Kind::String) {
          res.errors.push_back("params.json.mtp: 'linear_weight_name' must be a string");
        } else if (is_mtp_linear_weight_tensor(tname->str_val)) {
          p.mtp.has_mtp_linear_weight = true;
          p.mtp.mtp_linear_tensor_name = tname->str_val;
          p.mtp.enabled = true;
          if (p.mtp.num_layers == 0U) p.mtp.num_layers = 1U;
        }
      }
    } else {
      res.errors.push_back("params.json: 'mtp' must be a boolean, integer, or object");
    }
  }

  // Strict NemoChonk-Nano-95B-A7B-Preview architecture validation (reject 422B / non-95B)
  if (p.dim != kMistral95BDim) {
    res.errors.push_back("unsupported model dim=" + std::to_string(p.dim) +
                         " (NemoChonk-Nano-95B requires dim=3072; non-95B/422B configs rejected)");
  }
  if (p.n_layers != kMistral95BNumSublayers && p.n_layers != kMistral95BNumBlocks) {
    res.errors.push_back("unsupported n_layers=" + std::to_string(p.n_layers) +
                         " (NemoChonk-Nano-95B requires n_layers=72 sublayers or 40 blocks)");
  }
  if (p.head_dim != kMistral95BDsaHeadDim && p.head_dim != kMistral95BGdpHeadDim) {
    res.errors.push_back("unsupported head_dim=" + std::to_string(p.head_dim) +
                         " (NemoChonk-Nano-95B requires head_dim=256 [DSA] or 128 [GDP])");
  }
  if (p.vocab_size != kMistral95BVocabSize) {
    res.errors.push_back("unsupported vocab_size=" + std::to_string(p.vocab_size) +
                         " (NemoChonk-Nano-95B requires vocab_size=262144)");
  }
  if (p.hidden_dim != 0U && p.hidden_dim != kHiddenDim) {
    res.errors.push_back("unsupported hidden_dim=" + std::to_string(p.hidden_dim) +
                         " (NemoChonk-Nano-95B requires hidden_dim=12288)");
  }
  if (p.tied_embeddings != kTiedEmbeddings) {
    res.errors.push_back("tied_embeddings=true is invalid for NemoChonk-Nano-95B (expected false)");
  }
  if (!p.hybrid_pattern.empty()) {
    const PatternSummary ps = parse_hybrid_pattern(p.hybrid_pattern);
    if (!ps.valid || p.hybrid_pattern != kHybridPattern) {
      res.errors.push_back("hybrid_pattern does not match NemoChonk-Nano-95B 72-sublayer layout");
    }
  }

  if (moe_v && moe_v->kind == detail::JsonValue::Kind::Object) {
    if (p.moe.num_experts != kMistral95BMoeNumExperts) {
      res.errors.push_back("unsupported moe.num_experts=" + std::to_string(p.moe.num_experts) +
                           " (NemoChonk-Nano-95B requires num_experts=512)");
    }
    if (p.moe.num_experts_per_tok != kMistral95BMoeTopK) {
      res.errors.push_back("unsupported moe.num_experts_per_tok=" +
                           std::to_string(p.moe.num_experts_per_tok) +
                           " (NemoChonk-Nano-95B requires num_experts_per_tok=10)");
    }
    if (!p.moe.shared_expert || p.moe.num_shared_experts != kMistral95BMoeSharedExperts) {
      res.errors.push_back("unsupported moe.shared_expert configuration (NemoChonk-Nano-95B requires 1 shared expert)");
    }
    if (p.moe.latent_size != kMistral95BMoeLatentSize) {
      res.errors.push_back("unsupported moe.latent_size=" + std::to_string(p.moe.latent_size) +
                           " (NemoChonk-Nano-95B requires latent_size=768)");
    }
  }

  if (wr_v && wr_v->kind == detail::JsonValue::Kind::Object) {
    if (p.wide_residual.hyper_connection_count != kMistral95BHyperConnectionCount) {
      res.errors.push_back("unsupported wide_residual.hyper_connection_count=" +
                           std::to_string(p.wide_residual.hyper_connection_count) +
                           " (NemoChonk-Nano-95B requires hyper_connection_count=3)");
    }
  }

  if (gdp_v && gdp_v->kind == detail::JsonValue::Kind::Object) {
    if (p.gdp.householder_rank != kMistral95BGdpHouseholderRank) {
      res.errors.push_back("unsupported gdp.householder_rank=" +
                           std::to_string(p.gdp.householder_rank) +
                           " (NemoChonk-Nano-95B requires householder_rank=3)");
    }
    if (p.gdp.conv_kernel != kMistral95BGdpConvKernel) {
      res.errors.push_back("unsupported gdp.conv_kernel=" + std::to_string(p.gdp.conv_kernel) +
                           " (NemoChonk-Nano-95B requires conv_kernel=4)");
    }
  }

  if (dsa_v && dsa_v->kind == detail::JsonValue::Kind::Object) {
    if (p.dsa.indexer_top_k != kMistral95BDsaIndexerTopK) {
      res.errors.push_back("unsupported dsa.indexer_top_k=" + std::to_string(p.dsa.indexer_top_k) +
                           " (NemoChonk-Nano-95B requires indexer_top_k=2048)");
    }
  }

  res.ok = res.errors.empty();
  return res;
}

inline MistralParamsLoadResult load_mistral_params_95b_file(const std::string& params_json_path) {
  MistralParamsLoadResult res{};
  std::string io_err;
  ScopedFile f = ScopedFile::open_read(params_json_path, &io_err);
  if (!f.is_open()) {
    res.errors.push_back(io_err.empty() ? ("failed to open params.json: " + params_json_path)
                                        : io_err);
    return res;
  }
  std::string content;
  if (!f.read_bounded_string(static_cast<size_t>(kMaxMistralParamsJsonBytes), content, &io_err)) {
    res.errors.push_back(io_err.empty() ? ("failed to read params.json: " + params_json_path)
                                        : io_err);
    return res;
  }
  return parse_and_validate_mistral_params_95b(content);
}

// ============================================================================
// Pillar 2: `consolidated.safetensors.index.json` Parser + `--no-vision`
// ============================================================================

struct ConsolidatedIndexOptions {
  bool no_vision = true;              // Skip Pixtral vision_encoder.* / vision_language_adapter.* for 0-SSD text-only mode
  bool require_non_empty = true;      // Require at least one active text tensor
  uint64_t zero_ssd_budget_bytes = 0; // Optional 0-SSD RAM budget check (0 = disabled)
};

struct ConsolidatedIndexPlan {
  bool ok = false;
  bool no_vision_applied = false;

  uint64_t declared_total_size_bytes = 0;
  uint64_t active_weight_bytes = 0;
  uint64_t skipped_vision_weight_bytes = 0;
  bool exact_tensor_size_accounting = false;

  uint32_t total_index_tensors = 0;
  uint32_t active_tensor_count = 0;
  uint32_t skipped_vision_tensor_count = 0;

  bool has_mtp_linear_weight = false;
  std::string mtp_linear_tensor_name;
  std::string mtp_linear_shard;

  // Tensor -> shard filename for tensors retained in the active load plan
  strata::common::OwnedStringMap<std::string> active_weight_map;
  // Sorted list of skipped Pixtral vision tensors (populated when no_vision=true)
  std::vector<std::string> skipped_vision_tensors;
  // Sorted unique shard filenames required by active tensors
  std::vector<std::string> active_shards;
  // Sorted unique shard filenames that ONLY held skipped vision tensors
  std::vector<std::string> skipped_vision_only_shards;

  std::vector<std::string> errors;
  std::vector<std::string> warnings;

  std::optional<std::string> resolve_shard(std::string_view tensor_name) const {
    const auto it = strata::common::find_string(active_weight_map, tensor_name);
    if (it == active_weight_map.end()) return std::nullopt;
    return it->second;
  }

  bool has_active_tensor(std::string_view tensor_name) const {
    return strata::common::find_string(active_weight_map, tensor_name) != active_weight_map.end();
  }
};

// Parses `consolidated.safetensors.index.json`, resolves tensor -> shard mappings,
// detects `mtp_linear.weight`, and accounts for total weight bytes with optional
// `--no-vision` skipping of Pixtral `vision_encoder.*` / `vision_language_adapter.*` tensors.
// If `tensor_byte_sizes` is non-null and covers tensors in `weight_map`, exact per-tensor
// byte accounting is computed for both active text tensors and skipped vision tensors;
// otherwise `metadata.total_size` (and optional `metadata.vision_size`) is used.
inline ConsolidatedIndexPlan parse_consolidated_index_95b(
    std::string_view index_json_text,
    const ConsolidatedIndexOptions& opts = ConsolidatedIndexOptions{},
    const std::unordered_map<std::string, uint64_t>* tensor_byte_sizes = nullptr) {
  ConsolidatedIndexPlan plan{};
  plan.no_vision_applied = opts.no_vision;

  if (index_json_text.empty()) {
    plan.errors.push_back("consolidated.safetensors.index.json is empty");
    return plan;
  }

  detail::JsonValue root;
  detail::MiniJsonParser parser(index_json_text);
  std::string parse_err;
  if (!parser.parse(root, &parse_err) || root.kind != detail::JsonValue::Kind::Object) {
    plan.errors.push_back(parse_err.empty()
                              ? "consolidated.safetensors.index.json root must be a JSON object"
                              : ("index JSON parse error: " + parse_err));
    return plan;
  }

  uint64_t declared_vision_bytes = 0;
  bool has_declared_vision_bytes = false;

  if (const auto* meta = root.find("metadata")) {
    if (meta->kind != detail::JsonValue::Kind::Object) {
      plan.errors.push_back("consolidated.safetensors.index.json 'metadata' must be a JSON object");
      return plan;
    }
    if (const auto* ts = meta->find("total_size")) {
      bool parsed_ok = false;
      if (ts->kind == detail::JsonValue::Kind::Number) {
        parsed_ok = ts->as_u64(plan.declared_total_size_bytes);
      } else if (ts->kind == detail::JsonValue::Kind::String) {
        parsed_ok = parse_u64_strict(ts->str_val, plan.declared_total_size_bytes);
      }
      if (!parsed_ok) {
        plan.errors.push_back("metadata.total_size must be a non-negative uint64");
        return plan;
      }
    }
    if (const auto* vs = meta->find("vision_size")) {
      bool parsed_ok = false;
      if (vs->kind == detail::JsonValue::Kind::Number) {
        parsed_ok = vs->as_u64(declared_vision_bytes);
      } else if (vs->kind == detail::JsonValue::Kind::String) {
        parsed_ok = parse_u64_strict(vs->str_val, declared_vision_bytes);
      }
      if (!parsed_ok) {
        plan.errors.push_back("metadata.vision_size must be a non-negative uint64");
        return plan;
      }
      has_declared_vision_bytes = true;
    }
  }

  const auto* wm = root.find("weight_map");
  if (!wm || wm->kind != detail::JsonValue::Kind::Object) {
    plan.errors.push_back("consolidated.safetensors.index.json missing 'weight_map' object");
    return plan;
  }

  std::set<std::string> active_shard_set;
  std::set<std::string> vision_shard_set;
  uint64_t summed_active_bytes = 0;
  uint64_t summed_vision_bytes = 0;
  bool all_tensors_sized = (tensor_byte_sizes != nullptr && !wm->obj_val.empty());
  bool size_overflow = false;

  plan.active_weight_map.reserve(wm->obj_val.size());

  for (const auto& [tensor_name, shard_val] : wm->obj_val) {
    if (tensor_name.empty()) {
      plan.errors.push_back("weight_map contains an empty tensor name");
      return plan;
    }
    if (shard_val.kind != detail::JsonValue::Kind::String ||
        !is_safe_shard_filename(shard_val.str_val)) {
      plan.errors.push_back("unsafe or invalid shard filename in weight_map for tensor '" +
                            tensor_name + "'");
      return plan;
    }

    ++plan.total_index_tensors;

    uint64_t t_bytes = 0;
    if (tensor_byte_sizes != nullptr) {
      const auto it = tensor_byte_sizes->find(tensor_name);
      if (it != tensor_byte_sizes->end()) {
        t_bytes = it->second;
      } else {
        all_tensors_sized = false;
      }
    }

    const bool is_vision = is_pixtral_vision_tensor(tensor_name);
    if (opts.no_vision && is_vision) {
      ++plan.skipped_vision_tensor_count;
      plan.skipped_vision_tensors.push_back(tensor_name);
      vision_shard_set.insert(shard_val.str_val);
      summed_vision_bytes = checked_add_u64(summed_vision_bytes, t_bytes, &size_overflow);
      continue;
    }

    ++plan.active_tensor_count;
    plan.active_weight_map.emplace(tensor_name, shard_val.str_val);
    active_shard_set.insert(shard_val.str_val);
    summed_active_bytes = checked_add_u64(summed_active_bytes, t_bytes, &size_overflow);

    if (is_mtp_linear_weight_tensor(tensor_name)) {
      plan.has_mtp_linear_weight = true;
      plan.mtp_linear_tensor_name = tensor_name;
      plan.mtp_linear_shard = shard_val.str_val;
    }
  }

  if (size_overflow) {
    plan.errors.push_back("weight byte accounting overflowed uint64_t");
    return plan;
  }

  std::sort(plan.skipped_vision_tensors.begin(), plan.skipped_vision_tensors.end());
  plan.active_shards.assign(active_shard_set.begin(), active_shard_set.end());
  for (const auto& vs : vision_shard_set) {
    if (active_shard_set.find(vs) == active_shard_set.end()) {
      plan.skipped_vision_only_shards.push_back(vs);
    }
  }

  if (opts.require_non_empty && plan.active_tensor_count == 0U) {
    plan.errors.push_back("consolidated.safetensors.index.json has zero active tensors");
    return plan;
  }

  if (all_tensors_sized) {
    plan.exact_tensor_size_accounting = true;
    plan.active_weight_bytes = summed_active_bytes;
    plan.skipped_vision_weight_bytes = summed_vision_bytes;
    if (plan.declared_total_size_bytes == 0ULL) {
      bool ovf = false;
      plan.declared_total_size_bytes =
          checked_add_u64(summed_active_bytes, summed_vision_bytes, &ovf);
      if (ovf) {
        plan.errors.push_back("combined total weight bytes overflowed uint64_t");
        return plan;
      }
    }
  } else {
    plan.exact_tensor_size_accounting = false;
    if (opts.zero_ssd_budget_bytes > 0ULL && plan.declared_total_size_bytes == 0ULL) {
      plan.errors.push_back(
          "cannot verify 0-SSD RAM budget: missing metadata.total_size and per-tensor sizes");
      return plan;
    }
    if (opts.no_vision && has_declared_vision_bytes &&
        declared_vision_bytes <= plan.declared_total_size_bytes) {
      plan.skipped_vision_weight_bytes = declared_vision_bytes;
      plan.active_weight_bytes = plan.declared_total_size_bytes - declared_vision_bytes;
    } else if (summed_vision_bytes > plan.declared_total_size_bytes) {
      plan.errors.push_back("summed vision weight bytes exceed metadata.total_size");
      return plan;
    } else {
      plan.skipped_vision_weight_bytes = summed_vision_bytes;
      plan.active_weight_bytes = plan.declared_total_size_bytes - summed_vision_bytes;
    }
  }

  if (opts.zero_ssd_budget_bytes > 0ULL && plan.active_weight_bytes > opts.zero_ssd_budget_bytes) {
    plan.errors.push_back("active text weight bytes (" + std::to_string(plan.active_weight_bytes) +
                          ") exceed 0-SSD RAM budget (" +
                          std::to_string(opts.zero_ssd_budget_bytes) + ")");
    return plan;
  }

  plan.ok = plan.errors.empty();
  return plan;
}

inline ConsolidatedIndexPlan load_consolidated_index_95b_file(
    const std::string& index_json_path,
    const ConsolidatedIndexOptions& opts = ConsolidatedIndexOptions{},
    const std::unordered_map<std::string, uint64_t>* tensor_byte_sizes = nullptr) {
  ConsolidatedIndexPlan plan{};
  std::string io_err;
  ScopedFile f = ScopedFile::open_read(index_json_path, &io_err);
  if (!f.is_open()) {
    plan.errors.push_back(io_err.empty() ? ("failed to open index file: " + index_json_path)
                                         : io_err);
    return plan;
  }
  std::string content;
  if (!f.read_bounded_string(static_cast<size_t>(kMaxSafetensorsIndexBytes), content, &io_err)) {
    plan.errors.push_back(io_err.empty() ? ("failed to read index file: " + index_json_path)
                                         : io_err);
    return plan;
  }
  return parse_consolidated_index_95b(content, opts, tensor_byte_sizes);
}

// ============================================================================
// Pillar 3: Native `tekken.json` v15 Header / Vocab Metadata Validator
// ============================================================================

struct TekkenV15Header {
  std::string version;
  std::string pattern;
  uint32_t default_vocab_size = 0;
  uint32_t default_num_special_tokens = 0;
  uint32_t total_vocab_size = 0;
  uint32_t num_vocab_tokens = 0;
  size_t special_tokens_array_count = 0;
  size_t vocab_array_count = 0;
  bool has_bos = false;
  bool has_eos = false;
  bool has_think_tokens = false;
  bool has_inst_tokens = false;
};

struct TekkenV15LoadResult {
  bool ok = false;
  TekkenV15Header header{};
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

inline TekkenV15LoadResult parse_and_validate_tekken_v15(std::string_view json_text,
                                                         bool validate_vocab_entries = false) {
  TekkenV15LoadResult res{};
  if (json_text.empty()) {
    res.errors.push_back("tekken.json is empty");
    return res;
  }

  detail::JsonValue root;
  detail::MiniJsonParser parser(json_text);
  std::string parse_err;
  if (!parser.parse(root, &parse_err) || root.kind != detail::JsonValue::Kind::Object) {
    res.errors.push_back(parse_err.empty() ? "tekken.json root must be a JSON object"
                                           : ("tekken.json parse error: " + parse_err));
    return res;
  }

  const detail::JsonValue* cfg = root.find("config");
  const detail::JsonValue* src =
      (cfg && cfg->kind == detail::JsonValue::Kind::Object) ? cfg : &root;

  auto& h = res.header;

  // Version check (strict "v15")
  const detail::JsonValue* ver_v = src->find("version");
  if (!ver_v) ver_v = src->find("tekken_version");
  if (!ver_v) ver_v = root.find("version");
  if (!ver_v) {
    res.errors.push_back("tekken.json missing required 'version' field (expected \"v15\")");
  } else if (ver_v->kind == detail::JsonValue::Kind::String) {
    h.version = ver_v->str_val;
  } else {
    res.errors.push_back("tekken.json 'version' must be a string (expected \"v15\")");
  }

  if (const auto* pat = src->find("pattern")) {
    if (pat->kind == detail::JsonValue::Kind::String) {
      h.pattern = pat->str_val;
    } else {
      res.errors.push_back("tekken.json config.pattern must be a string");
    }
  }

  mistral_loader_detail::read_required_u32(
      *src, "default_vocab_size", h.default_vocab_size, res.errors, "tekken.json.config");
  mistral_loader_detail::read_required_u32(*src,
                                           "default_num_special_tokens",
                                           h.default_num_special_tokens,
                                           res.errors,
                                           "tekken.json.config");
  mistral_loader_detail::read_optional_u32(
      *src, "num_vocab_tokens", h.num_vocab_tokens, res.errors, "tekken.json.config");

  if (!h.version.empty() && h.version != kTekkenV15ExpectedVersion) {
    res.errors.push_back("tekken.json version mismatch: got \"" + h.version +
                         "\", expected \"v15\"");
  }
  if (h.default_vocab_size != kTekkenV15DefaultVocabSize) {
    res.errors.push_back("tekken.json default_vocab_size mismatch: got " +
                         std::to_string(h.default_vocab_size) + ", expected 261144");
  }
  if (h.default_num_special_tokens != kTekkenV15DefaultNumSpecialTokens) {
    res.errors.push_back("tekken.json default_num_special_tokens mismatch: got " +
                         std::to_string(h.default_num_special_tokens) + ", expected 1000");
  }

  bool ovf = false;
  const uint64_t total_u64 = checked_add_u64(static_cast<uint64_t>(h.default_vocab_size),
                                             static_cast<uint64_t>(h.default_num_special_tokens),
                                             &ovf);
  if (ovf || total_u64 != static_cast<uint64_t>(kTekkenV15TotalVocabSize)) {
    res.errors.push_back("tekken.json total vocab (default_vocab_size + default_num_special_tokens) "
                         "must equal 262144");
  } else {
    h.total_vocab_size = static_cast<uint32_t>(total_u64);
  }

  // Inspect special_tokens if present
  if (const auto* st = root.find("special_tokens")) {
    if (st->kind != detail::JsonValue::Kind::Array) {
      res.errors.push_back("tekken.json 'special_tokens' must be an array");
    } else {
      h.special_tokens_array_count = st->arr_val.size();
      bool found_think_open = false;
      bool found_think_close = false;
      bool found_inst_open = false;
      bool found_inst_close = false;
      std::unordered_set<uint32_t> seen_special_ranks;
      seen_special_ranks.reserve(st->arr_val.size());
      for (const auto& item : st->arr_val) {
        if (item.kind != detail::JsonValue::Kind::Object) {
          res.errors.push_back("tekken.json special_tokens entry must be an object");
          break;
        }
        const auto* rank_v = item.find("rank");
        const auto* tok_v = item.find("token_str");
        uint32_t rank = 0;
        if (!rank_v || !rank_v->as_u32(rank) ||
            (h.default_num_special_tokens > 0U && rank >= h.default_num_special_tokens)) {
          res.errors.push_back("tekken.json special_tokens entry has missing or out-of-bounds rank");
          break;
        }
        if (!seen_special_ranks.insert(rank).second) {
          res.errors.push_back("tekken.json special_tokens contains duplicate rank");
          break;
        }
        if (!tok_v || tok_v->kind != detail::JsonValue::Kind::String) {
          res.errors.push_back("tekken.json special_tokens entry missing string token_str");
          break;
        }
        if (tok_v->str_val == kTokBos) h.has_bos = true;
        if (tok_v->str_val == kTokEos) h.has_eos = true;
        if (tok_v->str_val == kTokThink) found_think_open = true;
        if (tok_v->str_val == kTokThinkEnd) found_think_close = true;
        if (tok_v->str_val == kTokInst) found_inst_open = true;
        if (tok_v->str_val == kTokInstEnd) found_inst_close = true;
      }
      h.has_think_tokens = found_think_open && found_think_close;
      h.has_inst_tokens = found_inst_open && found_inst_close;
    }
  }

  // Inspect vocab array if present
  if (const auto* vocab = root.find("vocab")) {
    if (vocab->kind != detail::JsonValue::Kind::Array) {
      res.errors.push_back("tekken.json 'vocab' must be an array");
    } else {
      h.vocab_array_count = vocab->arr_val.size();
      if (validate_vocab_entries) {
        std::unordered_set<uint32_t> seen_vocab_ranks;
        seen_vocab_ranks.reserve(vocab->arr_val.size());
        for (const auto& entry : vocab->arr_val) {
          if (entry.kind != detail::JsonValue::Kind::Object) {
            res.errors.push_back("tekken.json vocab entry must be an object");
            break;
          }
          const auto* rank_v = entry.find("rank");
          const auto* b64_v = entry.find("token_bytes");
          uint32_t rank = 0;
          if (!rank_v || !rank_v->as_u32(rank) ||
              (h.default_vocab_size > 0U && rank >= h.default_vocab_size)) {
            res.errors.push_back("tekken.json vocab entry has missing or out-of-bounds rank");
            break;
          }
          if (!seen_vocab_ranks.insert(rank).second) {
            res.errors.push_back("tekken.json vocab contains duplicate rank");
            break;
          }
          if (!b64_v || b64_v->kind != detail::JsonValue::Kind::String) {
            res.errors.push_back("tekken.json vocab entry missing base64 token_bytes");
            break;
          }
          std::string decoded;
          std::string b64_err;
          if (!tekken_detail::base64_decode(b64_v->str_val, decoded, &b64_err) || decoded.empty()) {
            res.errors.push_back("tekken.json vocab entry has invalid or empty base64 token_bytes");
            break;
          }
        }
      }
    }
  }

  res.ok = res.errors.empty();
  return res;
}

inline TekkenV15LoadResult load_tekken_v15_file(const std::string& tekken_json_path,
                                                bool validate_vocab_entries = false) {
  TekkenV15LoadResult res{};
  std::string io_err;
  ScopedFile f = ScopedFile::open_read(tekken_json_path, &io_err);
  if (!f.is_open()) {
    res.errors.push_back(io_err.empty() ? ("failed to open tekken.json: " + tekken_json_path)
                                        : io_err);
    return res;
  }
  std::string content;
  if (!f.read_bounded_string(static_cast<size_t>(kMaxTekkenJsonHeaderBytes), content, &io_err)) {
    res.errors.push_back(io_err.empty() ? ("failed to read tekken.json: " + tekken_json_path)
                                        : io_err);
    return res;
  }
  return parse_and_validate_tekken_v15(content, validate_vocab_entries);
}

// ============================================================================
// Pillar 4: `Caps.prompt_last_row` Prefill Optimization (`PromptLastRowPlan`)
// ============================================================================
// Computes only the final prompt row's logits [1, V] on prompt prefill, saving
// the ~3.22 GB FP32 full-sequence lm_head projection (e.g. T=3072, V=262144 ->
// 3,221,225,472 bytes = 3.22 GB) while keeping the full [1, T, H] hidden states
// completely intact for `blk.40` MTP speculative drafting!

struct Caps {
  bool prompt_last_row = true;
  bool preserve_full_hidden_for_mtp = true;
  bool text_only_no_vision = true;
};

struct PromptLastRowPlan {
  uint32_t prompt_tokens = 0;                 // T
  uint32_t hidden_dim = kMistral95BDim;       // H (3072)
  uint32_t vocab_size = kMistral95BVocabSize; // V (262144)
  bool prompt_last_row_enabled = true;
  bool preserve_full_hidden_for_mtp = true;

  uint32_t projected_rows = 0;                // 1 when prompt_last_row_enabled, else T
  uint32_t last_row_index = 0;                // T - 1

  uint64_t full_logits_fp32_bytes = 0;        // T * V * 4
  uint64_t optimized_logits_fp32_bytes = 0;   // projected_rows * V * 4
  uint64_t saved_logits_fp32_bytes = 0;       // full - optimized
  uint64_t preserved_hidden_fp32_bytes = 0;   // T * H * 4 (full [1, T, H] retained for blk.40 MTP)

  static std::optional<PromptLastRowPlan> build(uint32_t prompt_tokens,
                                                const Caps& caps = Caps{},
                                                uint32_t hidden_dim = kMistral95BDim,
                                                uint32_t vocab_size = kMistral95BVocabSize,
                                                std::string* err = nullptr) {
    if (prompt_tokens == 0U || hidden_dim == 0U || vocab_size == 0U) {
      if (err) *err = "PromptLastRowPlan requires non-zero prompt_tokens, hidden_dim, and vocab_size";
      return std::nullopt;
    }

    bool ovf = false;
    const uint64_t full_elems =
        checked_mul_u64(static_cast<uint64_t>(prompt_tokens), static_cast<uint64_t>(vocab_size), &ovf);
    const uint64_t full_bytes = checked_mul_u64(full_elems, 4ULL, &ovf);

    const uint32_t proj_rows = caps.prompt_last_row ? 1U : prompt_tokens;
    const uint64_t opt_elems =
        checked_mul_u64(static_cast<uint64_t>(proj_rows), static_cast<uint64_t>(vocab_size), &ovf);
    const uint64_t opt_bytes = checked_mul_u64(opt_elems, 4ULL, &ovf);

    const uint64_t hidden_elems =
        checked_mul_u64(static_cast<uint64_t>(prompt_tokens), static_cast<uint64_t>(hidden_dim), &ovf);
    const uint64_t hidden_bytes = checked_mul_u64(hidden_elems, 4ULL, &ovf);

    if (ovf) {
      if (err) *err = "PromptLastRowPlan byte calculation overflowed uint64_t";
      return std::nullopt;
    }

    PromptLastRowPlan plan{};
    plan.prompt_tokens = prompt_tokens;
    plan.hidden_dim = hidden_dim;
    plan.vocab_size = vocab_size;
    plan.prompt_last_row_enabled = caps.prompt_last_row;
    plan.preserve_full_hidden_for_mtp = caps.preserve_full_hidden_for_mtp;
    plan.projected_rows = proj_rows;
    plan.last_row_index = prompt_tokens - 1U;
    plan.full_logits_fp32_bytes = full_bytes;
    plan.optimized_logits_fp32_bytes = opt_bytes;
    plan.saved_logits_fp32_bytes = checked_sub_u64(full_bytes, opt_bytes);
    plan.preserved_hidden_fp32_bytes = hidden_bytes;
    return plan;
  }

  // Returns a read-only pointer to row (T - 1) inside full [1, T, H] hidden states
  // without mutating or truncating the [1, T, H] buffer needed by blk.40 MTP.
  const float* last_row_hidden_ptr(const float* hidden_1_T_H,
                                   size_t hidden_count,
                                   std::string* err = nullptr) const {
    if (!hidden_1_T_H) {
      if (err) *err = "null hidden_1_T_H buffer";
      return nullptr;
    }
    bool ovf = false;
    const uint64_t expected_u64 =
        checked_mul_u64(static_cast<uint64_t>(prompt_tokens), static_cast<uint64_t>(hidden_dim), &ovf);
    if (ovf || expected_u64 != static_cast<uint64_t>(hidden_count)) {
      if (err) *err = "hidden_1_T_H element count does not match T * H";
      return nullptr;
    }
    const size_t offset =
        static_cast<size_t>(last_row_index) * static_cast<size_t>(hidden_dim);
    return hidden_1_T_H + offset;
  }

  // Projects ONLY the final prompt row [1, H] through lm_head [V, H] -> [1, V],
  // leaving the full [1, T, H] hidden_states buffer completely untouched for blk.40 MTP.
  bool project_lm_head_last_row(const float* hidden_1_T_H,
                                size_t hidden_count,
                                const float* lm_head_V_H,
                                size_t lm_head_count,
                                std::vector<float>& out_logits_1_V,
                                std::string* err = nullptr) const {
    out_logits_1_V.clear();
    const float* last_row = last_row_hidden_ptr(hidden_1_T_H, hidden_count, err);
    if (!last_row) return false;
    if (!lm_head_V_H) {
      if (err) *err = "null lm_head_V_H buffer";
      return false;
    }
    bool ovf = false;
    const uint64_t expected_w_u64 =
        checked_mul_u64(static_cast<uint64_t>(vocab_size), static_cast<uint64_t>(hidden_dim), &ovf);
    if (ovf || expected_w_u64 != static_cast<uint64_t>(lm_head_count)) {
      if (err) *err = "lm_head_V_H element count does not match V * H";
      return false;
    }

    const size_t V = static_cast<size_t>(vocab_size);
    const size_t H = static_cast<size_t>(hidden_dim);
    out_logits_1_V.resize(V);
    for (size_t v = 0; v < V; ++v) {
      const float* w_row = lm_head_V_H + v * H;
      double acc = 0.0;
      for (size_t h = 0; h < H; ++h) {
        acc += static_cast<double>(last_row[h]) * static_cast<double>(w_row[h]);
      }
      out_logits_1_V[v] = static_cast<float>(acc);
    }
    return true;
  }

  // Reference full-sequence lm_head projection [1, T, H] x [V, H]^T -> [T, V].
  bool project_lm_head_full_sequence(const float* hidden_1_T_H,
                                     size_t hidden_count,
                                     const float* lm_head_V_H,
                                     size_t lm_head_count,
                                     std::vector<float>& out_logits_T_V,
                                     std::string* err = nullptr) const {
    out_logits_T_V.clear();
    if (!last_row_hidden_ptr(hidden_1_T_H, hidden_count, err)) return false;
    if (!lm_head_V_H) {
      if (err) *err = "null lm_head_V_H buffer";
      return false;
    }
    bool ovf = false;
    const uint64_t expected_w_u64 =
        checked_mul_u64(static_cast<uint64_t>(vocab_size), static_cast<uint64_t>(hidden_dim), &ovf);
    if (ovf || expected_w_u64 != static_cast<uint64_t>(lm_head_count)) {
      if (err) *err = "lm_head_V_H element count does not match V * H";
      return false;
    }
    const uint64_t total_out_u64 =
        checked_mul_u64(static_cast<uint64_t>(prompt_tokens), static_cast<uint64_t>(vocab_size), &ovf);
    if (ovf || total_out_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "full-sequence logit buffer size overflow";
      return false;
    }

    const size_t T = static_cast<size_t>(prompt_tokens);
    const size_t V = static_cast<size_t>(vocab_size);
    const size_t H = static_cast<size_t>(hidden_dim);
    out_logits_T_V.resize(static_cast<size_t>(total_out_u64));

    for (size_t t = 0; t < T; ++t) {
      const float* h_row = hidden_1_T_H + t * H;
      float* out_row = out_logits_T_V.data() + t * V;
      for (size_t v = 0; v < V; ++v) {
        const float* w_row = lm_head_V_H + v * H;
        double acc = 0.0;
        for (size_t h = 0; h < H; ++h) {
          acc += static_cast<double>(h_row[h]) * static_cast<double>(w_row[h]);
        }
        out_row[v] = static_cast<float>(acc);
      }
    }
    return true;
  }
};

// ============================================================================
// Unified Native Mistral Checkpoint Discovery (params.json + index + tekken.json)
// ============================================================================

struct MistralNativeBundle {
  bool ok = false;
  Caps caps{};
  MistralParamsLoadResult params_result{};
  ConsolidatedIndexPlan index_plan{};
  TekkenV15LoadResult tekken_result{};
  std::vector<std::string> errors;
};

inline MistralNativeBundle discover_and_load_mistral_native_dir(
    const std::string& checkpoint_dir,
    const ConsolidatedIndexOptions& index_opts = ConsolidatedIndexOptions{},
    bool validate_tekken_vocab_entries = false) {
  MistralNativeBundle bundle{};
  bundle.caps.prompt_last_row = true;
  bundle.caps.preserve_full_hidden_for_mtp = true;
  bundle.caps.text_only_no_vision = index_opts.no_vision;

  if (checkpoint_dir.empty()) {
    bundle.errors.push_back("checkpoint directory path is empty");
    return bundle;
  }
  const std::string base =
      (checkpoint_dir.back() == '/') ? checkpoint_dir : (checkpoint_dir + "/");

  bundle.params_result = load_mistral_params_95b_file(base + "params.json");
  bundle.index_plan =
      load_consolidated_index_95b_file(base + "consolidated.safetensors.index.json", index_opts);
  bundle.tekken_result =
      load_tekken_v15_file(base + "tekken.json", validate_tekken_vocab_entries);

  for (const auto& e : bundle.params_result.errors) bundle.errors.push_back(e);
  for (const auto& e : bundle.index_plan.errors) bundle.errors.push_back(e);
  for (const auto& e : bundle.tekken_result.errors) bundle.errors.push_back(e);

  // Propagate `mtp_linear.weight` detection from index weight_map into params.mtp.
  if (bundle.index_plan.has_mtp_linear_weight) {
    bundle.params_result.params.mtp.has_mtp_linear_weight = true;
    bundle.params_result.params.mtp.enabled = true;
    if (bundle.params_result.params.mtp.num_layers == 0U) {
      bundle.params_result.params.mtp.num_layers = 1U;
    }
    bundle.params_result.params.mtp.mtp_linear_tensor_name =
        bundle.index_plan.mtp_linear_tensor_name;
  }

  // Cross-validate vocab_size consistency between params.json and tekken.json
  if (bundle.params_result.ok && bundle.tekken_result.ok &&
      bundle.params_result.params.vocab_size != bundle.tekken_result.header.total_vocab_size) {
    bundle.errors.push_back("vocab_size mismatch between params.json and tekken.json");
  }

  bundle.ok = bundle.errors.empty();
  return bundle;
}

} // namespace strata::nemochonk
