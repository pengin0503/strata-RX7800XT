#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_gguf_reader.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Upstream ggml-org/llama.cpp#35028 + #35052 NemoChonk GGUF schema constants.
inline constexpr std::string_view kUpstreamArchitectureKey = "general.architecture";
inline constexpr std::string_view kUpstreamArchitectureValue = "nemochonk";

inline constexpr std::string_view kKeyBlockCount = "nemochonk.block_count";
inline constexpr std::string_view kKeyRouterBiasSpace = "nemochonk.router_bias_space";
inline constexpr std::string_view kKeySsmDecayMin = "nemochonk.ssm.decay_min";
inline constexpr std::string_view kKeySsmConvKernel = "nemochonk.ssm.conv_kernel";
inline constexpr std::string_view kKeySsmStateSize = "nemochonk.ssm.state_size";
inline constexpr std::string_view kKeySsmGroupCount = "nemochonk.ssm.group_count";
inline constexpr std::string_view kKeySsmTimeStepRank = "nemochonk.ssm.time_step_rank";
inline constexpr std::string_view kKeySsmInnerSize = "nemochonk.ssm.inner_size";
inline constexpr std::string_view kKeySsmHouseholderCount = "nemochonk.ssm.householder_count";
inline constexpr std::string_view kKeyHyperConnectionCount = "nemochonk.hyper_connection_count";
inline constexpr std::string_view kKeyMoeLatentSize = "nemochonk.moe_latent_size";
inline constexpr std::string_view kKeyExpertCount = "nemochonk.expert_count";
inline constexpr std::string_view kKeyExpertUsedCount = "nemochonk.expert_used_count";
inline constexpr std::string_view kKeyExpertSharedCount = "nemochonk.expert_shared_count";
inline constexpr std::string_view kKeyExpertWeightsScale = "nemochonk.expert_weights_scale";
inline constexpr std::string_view kKeyExpertWeightsNorm = "nemochonk.expert_weights_norm";
inline constexpr std::string_view kKeyNextnPredictLayers = "nemochonk.nextn_predict_layers";
inline constexpr std::string_view kKeyIndexerHeadCount = "nemochonk.attention.indexer.head_count";
inline constexpr std::string_view kKeyIndexerKeyLength = "nemochonk.attention.indexer.key_length";
inline constexpr std::string_view kKeyIndexerTopK = "nemochonk.attention.indexer.top_k";

inline constexpr std::array<std::string_view, 19> kUpstreamMetadataKeys = {
    kKeyRouterBiasSpace,     kKeySsmDecayMin,          kKeySsmConvKernel,
    kKeySsmStateSize,        kKeySsmGroupCount,        kKeySsmTimeStepRank,
    kKeySsmInnerSize,        kKeySsmHouseholderCount,  kKeyHyperConnectionCount,
    kKeyMoeLatentSize,       kKeyExpertCount,          kKeyExpertUsedCount,
    kKeyExpertSharedCount,   kKeyExpertWeightsScale,   kKeyExpertWeightsNorm,
    kKeyNextnPredictLayers,  kKeyIndexerHeadCount,     kKeyIndexerKeyLength,
    kKeyIndexerTopK,
};

inline constexpr uint32_t kUpstreamTrunkBlockCount = 40U;
inline constexpr uint32_t kUpstreamBuiltinMtpBlockId = 40U;
inline constexpr uint32_t kUpstreamGdpBlockCount = 32U;
inline constexpr uint32_t kUpstreamDsaBlockCount = 8U;
inline constexpr uint32_t kUpstreamDenseFfnBlockCount = 4U;
inline constexpr uint32_t kUpstreamMoeFfnBlockCount = 28U;
inline constexpr uint32_t kUpstreamMixerOnlyBlockCount = 8U;

inline constexpr uint32_t kUpstreamSsmConvKernel = 4U;
inline constexpr uint32_t kUpstreamSsmStateSize = 128U;
inline constexpr uint32_t kUpstreamSsmGroupCount = 24U;
inline constexpr uint32_t kUpstreamSsmTimeStepRank = 24U;
inline constexpr uint32_t kUpstreamSsmInnerSize = 1536U;
inline constexpr uint32_t kUpstreamSsmHouseholderCount = 3U;
inline constexpr uint32_t kUpstreamHyperConnectionCount = 3U;
inline constexpr uint32_t kUpstreamMoeLatentSize = 768U;
inline constexpr uint32_t kUpstreamExpertCount = 512U;
inline constexpr uint32_t kUpstreamExpertUsedCount = 10U;
inline constexpr uint32_t kUpstreamExpertSharedCount = 1U;
inline constexpr float kUpstreamExpertWeightsScale = 3.16f;
inline constexpr float kUpstreamExpertWeightsScaleTol = 1e-3f;
inline constexpr bool kUpstreamExpertWeightsNorm = true;
inline constexpr uint32_t kUpstreamMaxNextnPredictLayers = 1U;
inline constexpr uint32_t kUpstreamIndexerHeadCount = 4U;
inline constexpr uint32_t kUpstreamIndexerKeyLength = 128U;
inline constexpr uint32_t kUpstreamIndexerTopK = 2048U;

inline constexpr std::string_view kRouterBiasSpaceLogit = "logit";
inline constexpr std::string_view kRouterBiasSpaceScore = "score";

enum class RouterBiasSpace : uint8_t { Invalid = 0, Logit = 1, Score = 2 };

inline RouterBiasSpace parse_router_bias_space(std::string_view value) noexcept {
  if (value == kRouterBiasSpaceLogit) return RouterBiasSpace::Logit;
  if (value == kRouterBiasSpaceScore) return RouterBiasSpace::Score;
  return RouterBiasSpace::Invalid;
}

inline std::string_view router_bias_space_name(RouterBiasSpace space) noexcept {
  static constexpr std::array<std::string_view, 3> kNames = {
      "invalid", kRouterBiasSpaceLogit, kRouterBiasSpaceScore};
  const size_t idx = static_cast<size_t>(space);
  return (idx < kNames.size()) ? kNames[idx] : kNames[0];
}

// 72-sublayer -> 40-trunk-block folding ([M*][-E]? semantics) + optional blk.40 MTP.
enum class UpstreamMixerKind : uint8_t { GdpLinear = 0, DsaSparse = 1 };
enum class UpstreamFfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct UpstreamFoldedBlock {
  uint32_t block_id = 0U;
  UpstreamMixerKind mixer = UpstreamMixerKind::GdpLinear;
  UpstreamFfnKind ffn = UpstreamFfnKind::None;
  std::optional<uint32_t> mixer_sublayer_index;
  std::optional<uint32_t> ffn_sublayer_index;
  bool is_mtp = false;

  bool has_ffn() const noexcept { return ffn != UpstreamFfnKind::None; }
  bool is_moe() const noexcept { return ffn == UpstreamFfnKind::Moe; }
  bool is_dense() const noexcept { return ffn == UpstreamFfnKind::Dense; }
  bool is_mixer_only() const noexcept { return ffn == UpstreamFfnKind::None; }
  bool is_gdp() const noexcept { return mixer == UpstreamMixerKind::GdpLinear; }
  bool is_dsa() const noexcept { return mixer == UpstreamMixerKind::DsaSparse; }
};

struct UpstreamFoldedLayout {
  bool valid = false;
  std::string error;

  std::vector<UpstreamFoldedBlock> blocks;
  uint32_t consumed_sublayers = 0U;
  uint32_t trunk_block_count = 0U;
  uint32_t gdp_block_count = 0U;
  uint32_t dsa_block_count = 0U;
  uint32_t dense_ffn_block_count = 0U;
  uint32_t moe_ffn_block_count = 0U;
  uint32_t mixer_only_block_count = 0U;
  bool has_builtin_mtp_block = false;

  std::vector<uint32_t> gdp_block_ids;
  std::vector<uint32_t> dsa_block_ids;
  std::vector<uint32_t> dense_block_ids;
  std::vector<uint32_t> moe_block_ids;
  std::vector<uint32_t> mixer_only_block_ids;
  std::vector<uint32_t> sublayer_to_block_id;
};

inline constexpr std::array<uint32_t, kUpstreamMoeFfnBlockCount> kCanonicalUpstreamMoeBlockIds = {
    3U,  4U,  5U,  7U,  8U,  9U,  10U, 12U, 13U, 14U, 15U, 17U, 18U, 19U,
    20U, 22U, 23U, 24U, 25U, 27U, 28U, 29U, 30U, 32U, 33U, 34U, 36U, 37U,
};
inline constexpr std::array<uint32_t, kUpstreamDsaBlockCount> kCanonicalUpstreamDsaBlockIds = {
    3U, 7U, 12U, 17U, 22U, 27U, 32U, 36U,
};
inline constexpr std::array<uint32_t, kUpstreamDenseFfnBlockCount> kCanonicalUpstreamDenseBlockIds = {
    0U, 1U, 38U, 39U,
};
inline constexpr std::array<uint32_t, kUpstreamMixerOnlyBlockCount>
    kCanonicalUpstreamMixerOnlyBlockIds = {2U, 6U, 11U, 16U, 21U, 26U, 31U, 35U};

inline UpstreamFoldedLayout fold_hybrid_pattern_to_upstream_blocks(
    std::string_view pattern = kHybridPattern,
    bool include_builtin_mtp = false) {
  UpstreamFoldedLayout out{};
  if (pattern.empty()) {
    out.error = "hybrid pattern is empty";
    return out;
  }

  out.sublayer_to_block_id.resize(pattern.size(), 0U);
  out.blocks.reserve(kUpstreamTrunkBlockCount + (include_builtin_mtp ? 1U : 0U));

  size_t pos = 0U;
  while (pos < pattern.size()) {
    UpstreamFoldedBlock blk{};
    blk.block_id = static_cast<uint32_t>(out.blocks.size());
    if (pattern[pos] == 'M') {
      blk.mixer = UpstreamMixerKind::GdpLinear;
      ++out.gdp_block_count;
      out.gdp_block_ids.push_back(blk.block_id);
    } else if (pattern[pos] == '*') {
      blk.mixer = UpstreamMixerKind::DsaSparse;
      ++out.dsa_block_count;
      out.dsa_block_ids.push_back(blk.block_id);
    } else {
      out.error = "expected mixer token ('M' or '*') at sublayer index " + std::to_string(pos);
      return out;
    }
    blk.mixer_sublayer_index = static_cast<uint32_t>(pos);
    out.sublayer_to_block_id[pos++] = blk.block_id;

    if (pos < pattern.size() && (pattern[pos] == '-' || pattern[pos] == 'E')) {
      if (pattern[pos] == '-') {
        blk.ffn = UpstreamFfnKind::Dense;
        ++out.dense_ffn_block_count;
        out.dense_block_ids.push_back(blk.block_id);
      } else {
        blk.ffn = UpstreamFfnKind::Moe;
        ++out.moe_ffn_block_count;
        out.moe_block_ids.push_back(blk.block_id);
      }
      blk.ffn_sublayer_index = static_cast<uint32_t>(pos);
      out.sublayer_to_block_id[pos++] = blk.block_id;
    } else {
      ++out.mixer_only_block_count;
      out.mixer_only_block_ids.push_back(blk.block_id);
    }
    out.blocks.push_back(blk);
  }

  out.consumed_sublayers = static_cast<uint32_t>(pos);
  out.trunk_block_count = static_cast<uint32_t>(out.blocks.size());
  const bool canonical =
      (out.consumed_sublayers == kNumSublayers) &&
      (out.trunk_block_count == kUpstreamTrunkBlockCount) &&
      (out.gdp_block_count == kUpstreamGdpBlockCount) &&
      (out.dsa_block_count == kUpstreamDsaBlockCount) &&
      (out.dense_ffn_block_count == kUpstreamDenseFfnBlockCount) &&
      (out.moe_ffn_block_count == kUpstreamMoeFfnBlockCount) &&
      (out.mixer_only_block_count == kUpstreamMixerOnlyBlockCount);
  if (!canonical) {
    out.error = "folded trunk block counts do not match canonical NemoChonk 72->40 schema";
    return out;
  }

  if (include_builtin_mtp) {
    out.blocks.push_back(UpstreamFoldedBlock{kUpstreamBuiltinMtpBlockId,
                                             UpstreamMixerKind::DsaSparse,
                                             UpstreamFfnKind::Moe, std::nullopt, std::nullopt, true});
    out.has_builtin_mtp_block = true;
  }
  out.valid = true;
  return out;
}

// Upstream GGUF tensor name catalog (llama.cpp#35028 + #35052).
inline constexpr std::string_view kTensorTokenEmbd = "token_embd.weight";
inline constexpr std::string_view kTensorOutputNorm = "output_norm.weight";
inline constexpr std::string_view kTensorOutput = "output.weight";
inline constexpr std::string_view kTensorHcHeadRead = "hc_head_read.weight";

inline constexpr std::string_view kTensorMtpEhProj = "blk.40.nextn.eh_proj.weight";
inline constexpr std::string_view kTensorMtpEnorm = "blk.40.nextn.enorm.weight";
inline constexpr std::string_view kTensorMtpHnorm = "blk.40.nextn.hnorm.weight";
inline constexpr std::string_view kTensorMtpSharedHeadNorm = "blk.40.nextn.shared_head_norm.weight";

inline constexpr std::array<std::string_view, 4> kRequiredBuiltinMtpTensors = {
    kTensorMtpEhProj, kTensorMtpEnorm, kTensorMtpHnorm, kTensorMtpSharedHeadNorm,
};

inline constexpr std::array<std::string_view, 7> kUpstreamHcBlockSuffixes = {
    "hc_attn_read.weight", "hc_attn_write.weight", "hc_attn_mix.weight",
    "hc_ffn_read.weight",  "hc_ffn_write.weight",  "hc_ffn_mix.weight",
    "hc_moe_read.weight",
};

inline constexpr std::array<std::string_view, 10> kUpstreamMoeBlockSuffixes = {
    "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight", "moe_latent_down.weight",
    "moe_latent_up.weight",    "ffn_gate_inp.weight",    "ffn_exp_probs_b.bias",
    "ffn_up_exps.weight",      "ffn_down_exps.weight",   "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
};

inline constexpr std::array<std::string_view, 5> kUpstreamIndexerPrefixes = {
    "indexer_attn_k.", "indexer_attn_q_b.", "indexer_proj.", "indexer_k_norm.", "indexer_q_norm.",
};

inline constexpr std::array<std::string_view, 6> kUpstreamSsmPrefixes = {
    "ssm_conv1d.", "ssm_alpha.", "ssm_beta.", "ssm_a", "ssm_dt.", "ssm_norm.",
};

inline constexpr std::array<std::string_view, 4> kUpstreamMtpNextnSuffixes = {
    "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
};

enum class UpstreamTensorKind : uint8_t {
  Unknown = 0,
  TokenEmbedding = 1,
  OutputNorm = 2,
  OutputLmHead = 3,
  HcHeadRead = 4,
  HcAttn = 5,
  HcFfn = 6,
  HcMoeRead = 7,
  AttnNorm = 8,
  DsaAttention = 9,
  DsaIndexer = 10,
  GdpSsm = 11,
  FfnNorm = 12,
  DenseFfn = 13,
  MoePreExpNorm = 14,
  MoeRoutedNorm = 15,
  MoeLatent = 16,
  MoeRouter = 17,
  MoeRoutedExps = 18,
  MoeSharedExp = 19,
  MtpNextn = 20,
};

struct UpstreamTensorMatch {
  bool matched = false;
  UpstreamTensorKind kind = UpstreamTensorKind::Unknown;
  std::optional<uint32_t> block_id;
  std::string_view suffix;
  bool is_mtp_block = false;
  bool is_routed_expert = false;
};

namespace detail {

inline bool is_valid_tensor_leaf(std::string_view leaf) noexcept {
  return leaf == "weight" || leaf == "bias" || leaf == "scale" || leaf == "weight_scale";
}

inline bool match_prefixed_leaf(std::string_view suffix, std::string_view prefix) noexcept {
  if (!suffix.starts_with(prefix)) return false;
  if (prefix.back() == '.') return is_valid_tensor_leaf(suffix.substr(prefix.size()));
  if (suffix.size() == prefix.size()) return true;
  return suffix[prefix.size()] == '.' && is_valid_tensor_leaf(suffix.substr(prefix.size() + 1U));
}

struct SuffixRule {
  std::string_view suffix;
  UpstreamTensorKind kind;
  bool routed = false;
};

inline constexpr std::array<std::pair<std::string_view, UpstreamTensorKind>, 4> kGlobalTensorRules = {{
    {kTensorTokenEmbd, UpstreamTensorKind::TokenEmbedding},
    {kTensorOutputNorm, UpstreamTensorKind::OutputNorm},
    {kTensorOutput, UpstreamTensorKind::OutputLmHead},
    {kTensorHcHeadRead, UpstreamTensorKind::HcHeadRead},
}};

inline constexpr std::array<SuffixRule, 32> kBlockSuffixRules = {{
    {"hc_attn_read.weight", UpstreamTensorKind::HcAttn},
    {"hc_attn_write.weight", UpstreamTensorKind::HcAttn},
    {"hc_attn_mix.weight", UpstreamTensorKind::HcAttn},
    {"hc_ffn_read.weight", UpstreamTensorKind::HcFfn},
    {"hc_ffn_write.weight", UpstreamTensorKind::HcFfn},
    {"hc_ffn_mix.weight", UpstreamTensorKind::HcFfn},
    {"hc_moe_read.weight", UpstreamTensorKind::HcMoeRead},
    {"ffn_pre_exp_norm.weight", UpstreamTensorKind::MoePreExpNorm},
    {"ffn_routed_norm.weight", UpstreamTensorKind::MoeRoutedNorm},
    {"moe_latent_down.weight", UpstreamTensorKind::MoeLatent},
    {"moe_latent_up.weight", UpstreamTensorKind::MoeLatent},
    {"ffn_gate_inp.weight", UpstreamTensorKind::MoeRouter},
    {"ffn_exp_probs_b.bias", UpstreamTensorKind::MoeRouter},
    {"ffn_up_exps.weight", UpstreamTensorKind::MoeRoutedExps, true},
    {"ffn_down_exps.weight", UpstreamTensorKind::MoeRoutedExps, true},
    {"ffn_up_shexp.weight", UpstreamTensorKind::MoeSharedExp},
    {"ffn_down_shexp.weight", UpstreamTensorKind::MoeSharedExp},
    {"ffn_norm.weight", UpstreamTensorKind::FfnNorm},
    {"ffn_gate.weight", UpstreamTensorKind::DenseFfn},
    {"ffn_up.weight", UpstreamTensorKind::DenseFfn},
    {"ffn_down.weight", UpstreamTensorKind::DenseFfn},
    {"ssm_in.weight", UpstreamTensorKind::GdpSsm},
    {"ssm_out.weight", UpstreamTensorKind::GdpSsm},
    {"attn_qkv.weight", UpstreamTensorKind::GdpSsm},
    {"attn_gate.weight", UpstreamTensorKind::GdpSsm},
    {"attn_norm.weight", UpstreamTensorKind::AttnNorm},
    {"attn_q.weight", UpstreamTensorKind::DsaAttention},
    {"attn_k.weight", UpstreamTensorKind::DsaAttention},
    {"attn_v.weight", UpstreamTensorKind::DsaAttention},
    {"attn_output.weight", UpstreamTensorKind::DsaAttention},
    {"attn_q_norm.weight", UpstreamTensorKind::DsaAttention},
    {"attn_k_norm.weight", UpstreamTensorKind::DsaAttention},
}};

inline void validate_exact_u32_kv(const GgufReader& reader,
                                  std::string_view key,
                                  uint32_t expected,
                                  bool required,
                                  std::vector<std::string>& errors) {
  const GgufValue* kv = reader.get_kv(key);
  if (!kv) {
    if (required) errors.push_back("missing required upstream metadata key: " + std::string(key));
    return;
  }
  const auto val = kv->as_u64_widening();
  if (!val) {
    errors.push_back("invalid non-unsigned-integer type for metadata key: " + std::string(key));
    return;
  }
  if (*val != static_cast<uint64_t>(expected)) {
    errors.push_back("metadata key " + std::string(key) + " expected " +
                     std::to_string(expected) + ", got " + std::to_string(*val));
  }
}

inline std::optional<double> get_f32_or_f64(const GgufValue& kv) noexcept {
  if (auto f = kv.as_f32()) return static_cast<double>(*f);
  if (auto d = kv.as_f64()) return *d;
  return std::nullopt;
}

} // namespace detail

inline std::string make_upstream_block_tensor_name(uint32_t block_id, std::string_view suffix) {
  return "blk." + std::to_string(block_id) + "." + std::string(suffix);
}

inline UpstreamTensorMatch classify_upstream_tensor_name(std::string_view name) noexcept {
  UpstreamTensorMatch m{};
  if (name.empty()) return m;

  for (const auto& [gname, kind] : detail::kGlobalTensorRules) {
    if (name == gname) {
      m.matched = true;
      m.kind = kind;
      m.suffix = name;
      return m;
    }
  }

  constexpr std::string_view kBlkPrefix = "blk.";
  if (!name.starts_with(kBlkPrefix)) return m;
  const size_t dot = name.find('.', kBlkPrefix.size());
  if (dot == std::string_view::npos || dot == kBlkPrefix.size() || dot + 1U >= name.size()) return m;

  uint32_t bid = 0U;
  if (!parse_u32_strict(name.substr(kBlkPrefix.size(), dot - kBlkPrefix.size()), bid)) return m;

  const std::string_view suffix = name.substr(dot + 1U);
  m.block_id = bid;
  m.suffix = suffix;
  m.is_mtp_block = (bid == kUpstreamBuiltinMtpBlockId);

  for (std::string_view mtp_s : kUpstreamMtpNextnSuffixes) {
    if (suffix == mtp_s) {
      if (bid == kUpstreamBuiltinMtpBlockId) {
        m.matched = true;
        m.kind = UpstreamTensorKind::MtpNextn;
      }
      return m;
    }
  }

  for (const auto& rule : detail::kBlockSuffixRules) {
    if (suffix == rule.suffix) {
      m.matched = true;
      m.kind = rule.kind;
      m.is_routed_expert = rule.routed;
      return m;
    }
  }

  for (std::string_view idx_p : kUpstreamIndexerPrefixes) {
    if (detail::match_prefixed_leaf(suffix, idx_p)) {
      m.matched = true;
      m.kind = UpstreamTensorKind::DsaIndexer;
      return m;
    }
  }
  for (std::string_view ssm_p : kUpstreamSsmPrefixes) {
    if (detail::match_prefixed_leaf(suffix, ssm_p)) {
      m.matched = true;
      m.kind = UpstreamTensorKind::GdpSsm;
      return m;
    }
  }
  return m;
}

// Upstream #35028 / #35052 GGUF header validator & MTP status classifier.
enum class UpstreamMtpStatus : uint8_t {
  MtpAbsent = 0,
  BuiltinBlk40Present = 1,
  SeparateMtpDraftNeeded = 2,
};

inline std::string_view upstream_mtp_status_name(UpstreamMtpStatus status) noexcept {
  static constexpr std::array<std::string_view, 3> kNames = {
      "MTP_ABSENT", "BUILTIN_BLK40_PRESENT", "SEPARATE_MTP_DRAFT_NEEDED"};
  const size_t idx = static_cast<size_t>(status);
  return (idx < kNames.size()) ? kNames[idx] : kNames[0];
}

struct UpstreamValidationOptions {
  bool require_all_metadata_keys = true;
  bool mtp_requested = false;
  bool reject_unknown_tensors = false;
};

struct UpstreamValidationResult {
  bool valid = false;
  UpstreamMtpStatus mtp_status = UpstreamMtpStatus::MtpAbsent;
  RouterBiasSpace router_bias_space = RouterBiasSpace::Invalid;
  uint32_t nextn_predict_layers = 0U;
  uint32_t ssm_householder_count = 0U;

  uint32_t matched_tensor_count = 0U;
  uint32_t unknown_tensor_count = 0U;
  uint32_t routed_expert_tensor_count = 0U;
  uint32_t builtin_mtp_nextn_tensor_count = 0U;
  bool has_all_builtin_mtp_nextn_tensors = false;
  bool has_any_blk40_tensor = false;

  std::vector<uint32_t> observed_moe_block_ids;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

inline UpstreamValidationResult validate_upstream_nemochonk_gguf(
    const GgufReader& reader,
    const UpstreamValidationOptions& options = UpstreamValidationOptions{}) {
  UpstreamValidationResult res{};
  if (!reader.is_parsed()) {
    res.errors.emplace_back("GgufReader has not parsed a GGUF file");
    return res;
  }

  const bool req = options.require_all_metadata_keys;

  if (const auto arch = reader.get_string(kUpstreamArchitectureKey); !arch) {
    res.errors.emplace_back("missing required metadata key: general.architecture");
  } else if (*arch != kUpstreamArchitectureValue) {
    res.errors.push_back("unexpected general.architecture: expected 'nemochonk', got '" + *arch + "'");
  }

  if (reader.get_kv(kKeyBlockCount) != nullptr) {
    const uint32_t expected = (reader.get_u64(kKeyBlockCount) == kUpstreamTrunkBlockCount + 1U &&
                               reader.get_u64("nemochonk.nextn_predict_layers") == 1U)
                                ? kUpstreamTrunkBlockCount + 1U : kUpstreamTrunkBlockCount;
    detail::validate_exact_u32_kv(reader, kKeyBlockCount, expected, false, res.errors);
  }

  if (const GgufValue* rbs = reader.get_kv(kKeyRouterBiasSpace)) {
    if (const std::string* s = rbs->as_string(); !s) {
      res.errors.emplace_back("nemochonk.router_bias_space must be a string ('logit' or 'score')");
    } else {
      res.router_bias_space = parse_router_bias_space(*s);
      if (res.router_bias_space == RouterBiasSpace::Invalid) {
        res.errors.push_back("invalid nemochonk.router_bias_space '" + *s +
                             "' (expected 'logit' or 'score')");
      }
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.router_bias_space");
  }

  if (const GgufValue* hh = reader.get_kv(kKeySsmHouseholderCount)) {
    if (const auto val = hh->as_u64_widening(); !val) {
      res.errors.emplace_back("nemochonk.ssm.householder_count must be an unsigned integer");
    } else {
      if (*val <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        res.ssm_householder_count = static_cast<uint32_t>(*val);
      }
      if (*val != static_cast<uint64_t>(kUpstreamSsmHouseholderCount)) {
        res.errors.push_back("invalid nemochonk.ssm.householder_count " + std::to_string(*val) +
                             " (expected 3)");
      }
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.ssm.householder_count");
  }

  if (const GgufValue* dm = reader.get_kv(kKeySsmDecayMin)) {
    const auto val = detail::get_f32_or_f64(*dm);
    if (!val || !std::isfinite(*val) || *val < 0.0 || *val >= 1.0) {
      res.errors.emplace_back("invalid nemochonk.ssm.decay_min (expected finite float in [0, 1))");
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.ssm.decay_min");
  }

  static constexpr std::array<std::pair<std::string_view, uint32_t>, 13> kExactU32Keys = {{
      {kKeySsmConvKernel, kUpstreamSsmConvKernel},
      {kKeySsmStateSize, kUpstreamSsmStateSize},
      {kKeySsmGroupCount, kUpstreamSsmGroupCount},
      {kKeySsmTimeStepRank, kUpstreamSsmTimeStepRank},
      {kKeySsmInnerSize, kUpstreamSsmInnerSize},
      {kKeyHyperConnectionCount, kUpstreamHyperConnectionCount},
      {kKeyMoeLatentSize, kUpstreamMoeLatentSize},
      {kKeyExpertCount, kUpstreamExpertCount},
      {kKeyExpertUsedCount, kUpstreamExpertUsedCount},
      {kKeyExpertSharedCount, kUpstreamExpertSharedCount},
      {kKeyIndexerHeadCount, kUpstreamIndexerHeadCount},
      {kKeyIndexerKeyLength, kUpstreamIndexerKeyLength},
      {kKeyIndexerTopK, kUpstreamIndexerTopK},
  }};
  for (const auto& [key, expected] : kExactU32Keys) {
    detail::validate_exact_u32_kv(reader, key, expected, req, res.errors);
  }

  if (const GgufValue* ews = reader.get_kv(kKeyExpertWeightsScale)) {
    const auto val = detail::get_f32_or_f64(*ews);
    if (!val || !std::isfinite(*val) ||
        std::fabs(*val - static_cast<double>(kUpstreamExpertWeightsScale)) >
            static_cast<double>(kUpstreamExpertWeightsScaleTol)) {
      res.errors.emplace_back("invalid nemochonk.expert_weights_scale (expected ~3.16)");
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.expert_weights_scale");
  }

  if (const GgufValue* ewn = reader.get_kv(kKeyExpertWeightsNorm)) {
    if (const auto val = ewn->as_bool(); !val || *val != kUpstreamExpertWeightsNorm) {
      res.errors.emplace_back("invalid nemochonk.expert_weights_norm (expected true)");
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.expert_weights_norm");
  }

  bool has_nextn_kv = false;
  if (const GgufValue* nl = reader.get_kv(kKeyNextnPredictLayers)) {
    has_nextn_kv = true;
    const auto val = nl->as_u64_widening();
    if (!val || *val > static_cast<uint64_t>(kUpstreamMaxNextnPredictLayers)) {
      res.errors.emplace_back("invalid nemochonk.nextn_predict_layers (expected 0 or 1)");
    } else {
      res.nextn_predict_layers = static_cast<uint32_t>(*val);
    }
  } else if (req) {
    res.errors.emplace_back("missing required upstream metadata key: nemochonk.nextn_predict_layers");
  }

  std::set<std::string_view> found_mtp_nextn;
  std::set<uint32_t> observed_moe_blocks;
  for (const auto& t : reader.tensors()) {
    const UpstreamTensorMatch m = classify_upstream_tensor_name(t.name);
    if (!m.matched) {
      ++res.unknown_tensor_count;
      if (options.reject_unknown_tensors) res.errors.push_back("unrecognized upstream tensor name: " + t.name);
      continue;
    }
    if (m.block_id && *m.block_id > kUpstreamBuiltinMtpBlockId) {
      res.errors.push_back("tensor block index exceeds upstream max blk.40: " + t.name);
      continue;
    }
    ++res.matched_tensor_count;
    if (m.block_id && *m.block_id == kUpstreamBuiltinMtpBlockId) {
      res.has_any_blk40_tensor = true;
    }
    if (m.kind == UpstreamTensorKind::MtpNextn) found_mtp_nextn.insert(m.suffix);
    if (m.is_routed_expert) {
      ++res.routed_expert_tensor_count;
      if (m.block_id && *m.block_id < kUpstreamTrunkBlockCount) observed_moe_blocks.insert(*m.block_id);
    }
  }

  res.observed_moe_block_ids.assign(observed_moe_blocks.begin(), observed_moe_blocks.end());
  res.builtin_mtp_nextn_tensor_count = static_cast<uint32_t>(found_mtp_nextn.size());
  res.has_all_builtin_mtp_nextn_tensors = (found_mtp_nextn.size() == kRequiredBuiltinMtpTensors.size());

  if (res.has_all_builtin_mtp_nextn_tensors) {
    if (has_nextn_kv && res.nextn_predict_layers == 0U) {
      res.warnings.emplace_back(
          "blk.40.nextn.* tensors present despite nemochonk.nextn_predict_layers == 0");
    }
    res.mtp_status = UpstreamMtpStatus::BuiltinBlk40Present;
  } else if (res.nextn_predict_layers == 1U || res.has_any_blk40_tensor) {
    res.mtp_status = UpstreamMtpStatus::SeparateMtpDraftNeeded;
    res.warnings.emplace_back(
        res.has_any_blk40_tensor
            ? "partial blk.40 tensors found without complete blk.40.nextn.* set; use separate --mtp draft"
            : "nemochonk.nextn_predict_layers == 1 without built-in blk.40.nextn.* tensors; separate --mtp draft GGUF required");
  } else {
    res.mtp_status = options.mtp_requested ? UpstreamMtpStatus::SeparateMtpDraftNeeded
                                           : UpstreamMtpStatus::MtpAbsent;
  }

  res.valid = res.errors.empty();
  return res;
}

} // namespace strata::nemochonk
