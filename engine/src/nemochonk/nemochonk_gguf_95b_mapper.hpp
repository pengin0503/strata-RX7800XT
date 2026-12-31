#pragma once

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gguf_reader.hpp"
#include "nemochonk_gguf_upstream_schema.hpp"
#include "nemochonk_quant_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Hardware & quality constants for 0-SSD 95B-A7B auto-placement.
inline constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kBytesPerGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kRx7800XtUsableVramBytes = 15515569356ULL;
inline constexpr uint64_t kDdr5UsableRamBytes = 28ULL * kBytesPerGiB;
inline constexpr uint32_t kReasoningLoopRiskBpwX1000 = 2100U;
inline constexpr uint32_t kNaiveCpuMoeCutoffBlock = 28U;

enum class CommunityGgufFlavor : uint8_t { Unknown = 0, LlamaCpp = 1, Unsloth = 2, Bartowski = 3, OxOx = 4 };

inline std::string_view community_gguf_flavor_name(CommunityGgufFlavor flavor) noexcept {
  static constexpr std::array<std::string_view, 5> kNames = {
      "unknown", "llama.cpp", "unsloth", "bartowski", "ox-ox"};
  const size_t idx = static_cast<size_t>(flavor);
  return (idx < kNames.size()) ? kNames[idx] : kNames[0];
}

enum class MappedTensorRole : uint8_t {
  Unknown = 0,
  TokenEmbedding = 1,
  OutputNorm = 2,
  OutputLmHead = 3,
  SublayerNorm = 4,
  WideResidual = 5,
  GdpInProj = 6,
  GdpConv1d = 7,
  GdpHouseholder = 8,
  GdpOutProj = 9,
  DsaQkvProj = 10,
  DsaIndexer = 11,
  DsaOutProj = 12,
  MoeRouterGate = 13,
  MoeSharedExpert = 14,
  MoeRoutedExpertGateUpDown = 15,
  MoeRoutedExpertLatent = 16,
  DenseFfn = 17,
  MtpDrafter = 18,
  QscaleGridMarker = 19,
};

inline std::string_view mapped_tensor_role_name(MappedTensorRole role) noexcept {
  static constexpr std::array<std::string_view, 20> kNames = {
      "UNKNOWN",           "TOKEN_EMBEDDING",     "OUTPUT_NORM",
      "OUTPUT_LM_HEAD",    "SUBLAYER_NORM",       "WIDE_RESIDUAL",
      "GDP_IN_PROJ",       "GDP_CONV1D",          "GDP_HOUSEHOLDER",
      "GDP_OUT_PROJ",      "DSA_QKV_PROJ",        "DSA_INDEXER",
      "DSA_OUT_PROJ",      "MOE_ROUTER_GATE",     "MOE_SHARED_EXPERT",
      "MOE_ROUTED_EXPERT", "MOE_ROUTED_EXPERT_LATENT", "DENSE_FFN",
      "MTP_DRAFTER",       "QSCALE_E4M3_GRID_MARKER",
  };
  const size_t idx = static_cast<size_t>(role);
  return (idx < kNames.size()) ? kNames[idx] : kNames[0];
}

struct MappedGgufTensor {
  uint32_t shard_index = 0;
  std::string original_name;
  std::string canonical_name;
  MappedTensorRole role = MappedTensorRole::Unknown;
  std::optional<uint32_t> sublayer_index;
  std::optional<SublayerKind> sublayer_kind;
  std::optional<uint32_t> expert_index;
  uint32_t ggml_type_id = 0;
  std::string codec_name;
  uint32_t effective_bpw_x1000 = 0;
  uint64_t num_elements = 0;
  uint64_t byte_size = 0;
  uint64_t absolute_offset = 0;
  GgufTensorTier tier = GgufTensorTier::VramResident;
  bool is_routed_expert = false;
  bool is_qscale_grid_marker = false;
  bool never_multiply_scale = false;
  bool reasoning_loop_risk = false;
};

struct SublayerMappingSummary {
  uint32_t sublayer_index = 0;
  SublayerKind kind = SublayerKind::GdpLinear;
  uint32_t tensor_count = 0;
  uint64_t vram_bytes = 0;
  uint64_t routed_expert_bytes = 0;
  bool has_router = false;
  bool has_shared_expert = false;
  bool has_routed_experts = false;
  uint32_t hot_experts_assigned = 0;
  uint32_t cold_experts_assigned = 0;
  uint64_t hot_expert_vram_bytes = 0;
  uint64_t cold_expert_ram_bytes = 0;
};

struct AutoZeroSsdConfig {
  uint64_t vram_usable_bytes = kRx7800XtUsableVramBytes;
  uint64_t ram_usable_bytes = kDdr5UsableRamBytes;
  uint32_t context_tokens = 131072U;
  bool fp8_dsa_kv = true;
  uint64_t runtime_vram_overhead_bytes = 1280ULL * kBytesPerMiB;
  uint64_t runtime_ram_overhead_bytes = 2048ULL * kBytesPerMiB;
  uint32_t routed_experts_per_layer = kMoeNumRoutedExperts;
  uint32_t max_hot_experts_per_layer = kMoeNumRoutedExperts;
  TrunkScaleMode requested_trunk_scale_mode = TrunkScaleMode::E4M3GridRoundOnly;
  float qscale_ratio_rel_tol = kDefaultQscaleRatioRelTol;
  HostKvFootprint host_kv{};
};

struct AutoZeroSsdPlacement {
  bool valid = false;
  bool fits_vram = false;
  bool fits_ram = false;
  bool zero_ssd_feasible = false;
  uint64_t vram_usable_bytes = 0;
  uint64_t ram_usable_bytes = 0;
  uint64_t vram_trunk_bytes = 0;
  uint64_t dsa_kv_bytes = 0;
  uint64_t gdp_state_bytes = kGdpTotalStateBytes;
  uint64_t runtime_vram_overhead_bytes = 0;
  uint64_t runtime_ram_overhead_bytes = 0;
  uint64_t total_routed_expert_bytes = 0;
  uint32_t hot_experts_per_layer = 0;
  uint32_t cold_experts_per_layer = 0;
  uint64_t hot_expert_vram_bytes = 0;
  uint64_t cold_expert_ram_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t total_ram_bytes = 0;
  uint64_t vram_headroom_bytes = 0;
  uint64_t ram_headroom_bytes = 0;
  uint64_t vram_overflow_bytes = 0;
  uint64_t ram_overflow_bytes = 0;
  uint64_t ssd_spill_bytes = 0;
};

struct QscaleGuardReport {
  bool guard_enforced = true;
  bool passed = true;
  uint32_t qscale_tensor_count = 0;
  TrunkScaleMode active_mode = TrunkScaleMode::PreConvertedDirect;
  std::vector<std::string> grid_marker_tensors;
  std::vector<TrunkQscaleInspection> inspections;
  std::string error;
};

struct Gguf95bMapResult {
  bool valid = false;
  CommunityGgufFlavor flavor = CommunityGgufFlavor::Unknown;
  PatternSummary pattern_summary{};
  std::vector<MappedGgufTensor> mapped_tensors;
  std::array<SublayerMappingSummary, kNumSublayers> sublayers{};

  bool has_token_embd = false;
  bool has_output_lm_head = false;
  bool has_output_norm = false;
  bool has_mtp_drafter = false;

  uint32_t gdp_sublayers_mapped = 0;
  uint32_t dsa_sublayers_mapped = 0;
  uint32_t moe_sublayers_mapped = 0;
  uint32_t dense_sublayers_mapped = 0;
  uint32_t moe_sublayers_past_block_27 = 0;
  bool all_28_moe_sublayers_mapped = false;
  std::vector<uint32_t> mapped_moe_sublayer_indices;
  std::vector<uint32_t> missing_moe_sublayer_indices;

  bool reasoning_loop_risk = false;
  bool uniform_2bit_routed_experts = false;
  uint32_t min_routed_expert_bpw_x1000 = 0;
  uint32_t max_routed_expert_bpw_x1000 = 0;
  uint32_t avg_routed_expert_bpw_x1000 = 0;

  QscaleGuardReport qscale_guard{};
  AutoZeroSsdPlacement placement{};

  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

namespace detail {

inline bool any_contains(std::string_view sv, std::initializer_list<std::string_view> needles) noexcept {
  for (std::string_view n : needles) {
    if (sv.find(n) != std::string_view::npos) return true;
  }
  return false;
}

inline bool contains_icase(std::string_view haystack, std::string_view needle) noexcept {
  if (needle.empty()) return true;
  if (needle.size() > haystack.size()) return false;
  auto lo = [](char c) noexcept -> char {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
  };
  for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (size_t j = 0; j < needle.size(); ++j) {
      if (lo(haystack[i + j]) != lo(needle[j])) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

inline bool is_mtp_tensor_name(std::string_view name) noexcept {
  return name.starts_with("mtp.") || name.starts_with("mtp_") ||
         name.starts_with("nextn.") || name.starts_with("nextn_") ||
         name.find(".mtp.") != std::string_view::npos ||
         name.find(".nextn.") != std::string_view::npos;
}

inline bool is_qscale_weight_name(std::string_view name) noexcept {
  return name.find("qscale_weight") != std::string_view::npos;
}

inline bool is_shared_expert_name(std::string_view name) noexcept {
  return any_contains(name, {"shexp", "shared_exp", "shared_expert"});
}

inline bool split_sublayer_name(std::string_view name,
                                uint32_t& out_idx,
                                std::string_view& out_suffix) noexcept {
  for (std::string_view prefix : {"blk.", "layers.", "model.layers."}) {
    if (!name.starts_with(prefix)) continue;
    const size_t start = prefix.size(), dot = name.find('.', start);
    if (dot == std::string_view::npos || dot == start) continue;
    uint32_t idx = 0U;
    if (!parse_u32_strict(name.substr(start, dot - start), idx)) continue;
    out_idx = idx;
    out_suffix = name.substr(dot + 1U);
    return true;
  }
  return false;
}

inline std::optional<uint32_t> extract_unfused_expert_index(std::string_view suffix) noexcept {
  for (std::string_view marker : {"experts.", "ffn_gate.", "ffn_up.", "ffn_down.", "ffn_gate_up."}) {
    const size_t pos = suffix.find(marker);
    if (pos == std::string_view::npos) continue;
    const size_t start = pos + marker.size(), dot = suffix.find('.', start);
    if (dot == std::string_view::npos || dot == start) continue;
    uint32_t eid = 0U;
    if (parse_u32_strict(suffix.substr(start, dot - start), eid)) return eid;
  }
  return std::nullopt;
}

inline bool is_routed_expert_suffix(std::string_view full_name,
                                    std::string_view suffix,
                                    std::optional<uint32_t>& out_expert_idx) noexcept {
  out_expert_idx.reset();
  if (is_shared_expert_name(full_name)) return false;
  if (any_contains(full_name, {".exps.", "_exps.", "_exps_"}) ||
      full_name.ends_with(".exps") || full_name.ends_with("_exps")) {
    return true;
  }
  if (auto eid = extract_unfused_expert_index(suffix)) {
    out_expert_idx = eid;
    return true;
  }
  return false;
}

inline uint32_t compute_effective_bpw_x1000(std::string_view codec_name,
                                            const QuantCodecRegistry& reg) noexcept {
  constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
  if (auto prim = primitive_dtype_bytes(codec_name)) {
    return static_cast<uint32_t>(std::min<uint64_t>((*prim) * 8000ULL, kMaxU32));
  }
  const auto spec = reg.find((codec_name == "F16") ? std::string_view("FP16") : codec_name);
  if (!spec || spec->block_size == 0U) return 0U;
  const uint64_t extra = (static_cast<uint64_t>(spec->scale_bytes_per_block) * 8000ULL) /
                         static_cast<uint64_t>(spec->block_size);
  return static_cast<uint32_t>(std::min(static_cast<uint64_t>(spec->bits_per_weight_x1000) + extra, kMaxU32));
}

inline CommunityGgufFlavor detect_community_flavor(const GgufReader& reader) {
  static constexpr std::array<std::pair<std::string_view, CommunityGgufFlavor>, 6> kFlavorTokens = {{
      {"ox-ox", CommunityGgufFlavor::OxOx},
      {"ox_ox", CommunityGgufFlavor::OxOx},
      {"unsloth", CommunityGgufFlavor::Unsloth},
      {"bartowski", CommunityGgufFlavor::Bartowski},
      {"llama.cpp", CommunityGgufFlavor::LlamaCpp},
      {"ggml", CommunityGgufFlavor::LlamaCpp},
  }};
  for (std::string_view key : {"general.quantized_by", "general.name", "general.basename",
                               "general.repo_url", "general.author", "general.description"}) {
    if (auto val = reader.get_string(key)) {
      for (const auto& [tok, flv] : kFlavorTokens) {
        if (contains_icase(*val, tok)) return flv;
      }
    }
  }
  for (const auto& t : reader.tensors()) {
    if (t.name.starts_with("blk.") || t.name == kTensorTokenEmbd) return CommunityGgufFlavor::LlamaCpp;
  }
  return CommunityGgufFlavor::Unknown;
}

// Overflow-safe per-layer ceil(bytes * k / n), clamped to bytes.
inline uint64_t ceil_scaled_bytes(uint64_t bytes,
                                  uint32_t hot_k,
                                  uint32_t total_n,
                                  bool* overflow = nullptr) noexcept {
  if (hot_k == 0U || total_n == 0U || bytes == 0ULL) return 0ULL;
  if (hot_k >= total_n) return bytes;
  const uint64_t k = static_cast<uint64_t>(hot_k), n = static_cast<uint64_t>(total_n);
  bool mul_ovf = false;
  const uint64_t num = checked_mul_u64(bytes, k, &mul_ovf);
  uint64_t res = 0ULL;
  if (mul_ovf) {
    const uint64_t part1 = checked_mul_u64(bytes / n, k, overflow);
    const uint64_t rem_k = checked_mul_u64(bytes % n, k, overflow);
    const uint64_t part2 = ceil_div_u64_safe(rem_k, n);
    res = checked_add_u64(part1, part2, overflow);
  } else {
    res = ceil_div_u64_safe(num, n);
  }
  return std::min(res, bytes);
}

inline uint64_t compute_hot_bytes_for_k(
    const std::array<SublayerMappingSummary, kNumSublayers>& sublayers,
    uint32_t hot_k,
    uint32_t total_experts_per_layer,
    bool* overflow = nullptr) noexcept {
  if (hot_k == 0U || total_experts_per_layer == 0U) return 0ULL;
  uint64_t sum = 0ULL;
  for (const auto& sl : sublayers) {
    if (sl.kind == SublayerKind::MoeFfn && sl.routed_expert_bytes > 0ULL) {
      sum = checked_add_u64(
          sum, ceil_scaled_bytes(sl.routed_expert_bytes, hot_k, total_experts_per_layer, overflow),
          overflow);
    }
  }
  return sum;
}

} // namespace detail

// Direct community-GGUF 95B tensor mapper & auto-0-SSD placement planner.
class Gguf95bMapper {
 public:
  bool register_custom_quant_type(uint32_t ggml_type_id, const QuantFormatSpec& spec) {
    return reader_.register_future_quant_codec(ggml_type_id, spec);
  }
  bool register_custom_ggml_type_alias(uint32_t ggml_type_id, std::string codec_name) {
    return reader_.register_ggml_type_mapping(ggml_type_id, std::move(codec_name));
  }
  GgufReader& reader() noexcept { return reader_; }
  const GgufReader& reader() const noexcept { return reader_; }

  static TrunkQscaleInspection enforce_qscale_e4m3_guard(
      float max_abs_w,
      float qscale,
      TrunkScaleMode requested_mode = TrunkScaleMode::E4M3GridRoundOnly,
      float rel_tol = kDefaultQscaleRatioRelTol) {
    TrunkQscaleInspection res = inspect_trunk_qscale_weight(max_abs_w, qscale, rel_tol);
    if (requested_mode == TrunkScaleMode::InvalidMultiplyScale) {
      res.valid_e4m3_grid_marker = false;
      res.recommended_mode = TrunkScaleMode::E4M3GridRoundOnly;
      res.diagnostic =
          "Rejected InvalidMultiplyScale: qscale_weight is an FP8 E4M3 grid marker "
          "(max|W/s| == 448); never multiply W * qscale_weight.";
    }
    return res;
  }

  Gguf95bMapResult map_and_plan_from_file(
      const std::string& gguf_path,
      const AutoZeroSsdConfig& cfg = AutoZeroSsdConfig{},
      const GgufReaderLimits& limits = GgufReaderLimits{}) {
    Gguf95bMapResult res{};
    std::string parse_err;
    if (!reader_.open_pack_and_parse(gguf_path, &parse_err, limits)) {
      res.errors.push_back("GGUF parse failed: " + parse_err);
      return res;
    }
    return map_and_plan_from_reader(reader_, cfg);
  }

  Gguf95bMapResult map_and_plan_from_reader(
      const GgufReader& reader,
      const AutoZeroSsdConfig& cfg = AutoZeroSsdConfig{}) const {
    Gguf95bMapResult res{};
    res.flavor = detail::detect_community_flavor(reader);

    std::string mode_err;
    if (!validate_trunk_scale_mode(cfg.requested_trunk_scale_mode, &mode_err)) {
      res.qscale_guard.passed = false;
      res.qscale_guard.error = mode_err;
      res.errors.push_back(mode_err);
    }

    std::string pattern_str(kHybridPattern);
    if (auto pat_kv = reader.get_string("nemochonk.hybrid_pattern"); pat_kv && !pat_kv->empty()) {
      pattern_str = *pat_kv;
    }
    std::vector<SublayerKind> kinds;
    res.pattern_summary = parse_hybrid_pattern(pattern_str, &kinds);
    if (!res.pattern_summary.valid || pattern_str != kHybridPattern) {
      res.errors.push_back("GGUF hybrid_pattern does not match NemoChonk-Nano-95B 72-sublayer layout");
      return res;
    }
    for (uint32_t i = 0; i < kNumSublayers; ++i) {
      res.sublayers[i].sublayer_index = i;
      res.sublayers[i].kind = kinds[i];
    }

    const bool folded_mtp = reader.get_u64(kKeyBlockCount) == kUpstreamTrunkBlockCount + 1U &&
                            reader.get_u64("nemochonk.nextn_predict_layers") == 1U;
    if (auto blk_cnt = reader.get_u64(kKeyBlockCount);
        blk_cnt && *blk_cnt != kNumSublayers && *blk_cnt != 40ULL && !folded_mtp) {
      res.errors.push_back("nemochonk.block_count mismatch (expected 72 or 40 trunk blocks, optionally plus one MTP block)");
    }
    if (auto exp_cnt = reader.get_u64(kKeyExpertCount); exp_cnt && *exp_cnt != kMoeNumRoutedExperts) {
      res.errors.push_back("nemochonk.expert_count mismatch (expected 512)");
    }

    const bool folded = folded_mtp || reader.get_u64(kKeyBlockCount) == kUpstreamTrunkBlockCount;
    const auto layout = folded ? fold_hybrid_pattern_to_upstream_blocks(pattern_str) : UpstreamFoldedLayout{};
    res.mapped_tensors.reserve(reader.tensors().size());
    uint64_t routed_elem_sum = 0ULL, vram_trunk_bytes = 0ULL, total_routed_expert_bytes = 0ULL;
    long double routed_bpw_weighted_sum = 0.0L;
    uint32_t routed_tensor_count = 0U, routed_low_bpw_count = 0U, max_routed_bpw = 0U;
    uint32_t min_routed_bpw = std::numeric_limits<uint32_t>::max();
    bool byte_ovf = false;

    for (const auto& t : reader.tensors()) {
      MappedGgufTensor m{};
      m.shard_index = t.shard_index;
      m.original_name = t.name;
      m.ggml_type_id = t.ggml_type_id;
      m.codec_name = t.codec_name;
      m.effective_bpw_x1000 = detail::compute_effective_bpw_x1000(t.codec_name, reader.codec_registry());
      m.num_elements = t.num_elements;
      m.byte_size = t.byte_size;
      m.absolute_offset = t.absolute_offset;

      classify_and_map_tensor(t, kinds, folded ? &layout : nullptr, m, res);

      if (m.is_qscale_grid_marker) {
        ++res.qscale_guard.qscale_tensor_count;
        res.qscale_guard.active_mode = TrunkScaleMode::E4M3GridRoundOnly;
        res.qscale_guard.grid_marker_tensors.push_back(m.original_name);
        verify_qscale_tensor_payload_if_available(reader, t, cfg, res);
      }

      if (m.is_routed_expert) {
        m.tier = GgufTensorTier::Ddr5RamHotVramCache;
        total_routed_expert_bytes = checked_add_u64(total_routed_expert_bytes, m.byte_size, &byte_ovf);
        ++routed_tensor_count;
        if (m.effective_bpw_x1000 > 0U) {
          min_routed_bpw = std::min(min_routed_bpw, m.effective_bpw_x1000);
          max_routed_bpw = std::max(max_routed_bpw, m.effective_bpw_x1000);
          routed_elem_sum = checked_add_u64(routed_elem_sum, m.num_elements, &byte_ovf);
          routed_bpw_weighted_sum +=
              static_cast<long double>(m.num_elements) * static_cast<long double>(m.effective_bpw_x1000);
        }
        if (m.codec_name == "IQ2_XXS" ||
            (m.effective_bpw_x1000 > 0U && m.effective_bpw_x1000 <= kReasoningLoopRiskBpwX1000)) {
          m.reasoning_loop_risk = true;
          ++routed_low_bpw_count;
        }
      } else {
        m.tier = GgufTensorTier::VramResident;
        vram_trunk_bytes = checked_add_u64(vram_trunk_bytes, m.byte_size, &byte_ovf);
      }

      if (m.sublayer_index && *m.sublayer_index < kNumSublayers) {
        auto& sl = res.sublayers[*m.sublayer_index];
        ++sl.tensor_count;
        if (m.is_routed_expert) {
          sl.routed_expert_bytes = checked_add_u64(sl.routed_expert_bytes, m.byte_size, &byte_ovf);
          sl.has_routed_experts = true;
        } else {
          sl.vram_bytes = checked_add_u64(sl.vram_bytes, m.byte_size, &byte_ovf);
          if (m.role == MappedTensorRole::MoeRouterGate) sl.has_router = true;
          if (m.role == MappedTensorRole::MoeSharedExpert) sl.has_shared_expert = true;
        }
      }
      res.mapped_tensors.push_back(std::move(m));
    }

    if (byte_ovf) {
      res.errors.push_back("u64 byte size overflow while aggregating GGUF tensors");
      return res;
    }

    for (uint32_t i = 0; i < kNumSublayers; ++i) {
      const auto& sl = res.sublayers[i];
      if (sl.kind == SublayerKind::GdpLinear && sl.tensor_count > 0U) ++res.gdp_sublayers_mapped;
      else if (sl.kind == SublayerKind::DsaSparse && sl.tensor_count > 0U) ++res.dsa_sublayers_mapped;
      else if (sl.kind == SublayerKind::DenseFfn && sl.tensor_count > 0U) ++res.dense_sublayers_mapped;
      else if (sl.kind == SublayerKind::MoeFfn) {
        if (sl.has_routed_experts) {
          ++res.moe_sublayers_mapped;
          res.mapped_moe_sublayer_indices.push_back(i);
          if (i >= kNaiveCpuMoeCutoffBlock) ++res.moe_sublayers_past_block_27;
        } else {
          res.missing_moe_sublayer_indices.push_back(i);
        }
      }
    }
    res.all_28_moe_sublayers_mapped =
        (res.moe_sublayers_mapped == kNumMoeLayers) && res.missing_moe_sublayer_indices.empty();

    if (routed_tensor_count > 0U && min_routed_bpw != std::numeric_limits<uint32_t>::max()) {
      res.min_routed_expert_bpw_x1000 = min_routed_bpw;
      res.max_routed_expert_bpw_x1000 = max_routed_bpw;
      if (routed_elem_sum > 0ULL) {
        res.avg_routed_expert_bpw_x1000 =
            static_cast<uint32_t>(std::llround(routed_bpw_weighted_sum / static_cast<long double>(routed_elem_sum)));
      }
      res.uniform_2bit_routed_experts = (routed_low_bpw_count == routed_tensor_count);
      if (routed_low_bpw_count > 0U ||
          (res.avg_routed_expert_bpw_x1000 > 0U &&
           res.avg_routed_expert_bpw_x1000 <= kReasoningLoopRiskBpwX1000)) {
        res.reasoning_loop_risk = true;
        res.warnings.push_back(
            "Routed experts use uniform/ultra-low 2-bit quantization (IQ2_XXS or <= 2.1 bpw): "
            "reasoning_loop_risk=true.");
      }
    }

    res.placement = compute_auto_zero_ssd_placement(
        res.sublayers, vram_trunk_bytes, total_routed_expert_bytes, cfg, res.errors);

    const uint32_t total_exp = cfg.routed_experts_per_layer;
    const uint32_t hot_k = res.placement.hot_experts_per_layer;
    const uint32_t cold_k = res.placement.cold_experts_per_layer;
    for (auto& sl : res.sublayers) {
      if (sl.kind == SublayerKind::MoeFfn && sl.routed_expert_bytes > 0ULL && total_exp > 0U) {
        sl.hot_experts_assigned = hot_k;
        sl.cold_experts_assigned = cold_k;
        sl.hot_expert_vram_bytes = detail::ceil_scaled_bytes(sl.routed_expert_bytes, hot_k, total_exp);
        sl.cold_expert_ram_bytes = sl.routed_expert_bytes - sl.hot_expert_vram_bytes;
      }
    }

    res.valid = res.errors.empty() && res.qscale_guard.passed && res.placement.valid;
    return res;
  }

 private:
  static void classify_and_map_tensor(const GgufParsedTensor& t,
                                      const std::vector<SublayerKind>& kinds,
                                      const UpstreamFoldedLayout* layout,
                                      MappedGgufTensor& m,
                                      Gguf95bMapResult& res) {
    const std::string_view name = t.name;

    if (detail::is_qscale_weight_name(name)) {
      m.role = MappedTensorRole::QscaleGridMarker;
      m.is_qscale_grid_marker = true;
      m.never_multiply_scale = true;
      m.canonical_name = std::string(name) + "[E4M3_GRID_MARKER]";
      uint32_t sl_idx = 0U;
      std::string_view suffix;
      if (detail::split_sublayer_name(name, sl_idx, suffix)) {
        if (sl_idx < kNumSublayers) {
          m.sublayer_index = sl_idx;
          m.sublayer_kind = kinds[sl_idx];
        } else {
          res.errors.push_back("qscale_weight sublayer index out of range (>= 72): " + t.name);
        }
      }
      return;
    }

    if (detail::is_mtp_tensor_name(name)) {
      m.role = MappedTensorRole::MtpDrafter;
      m.canonical_name = "mtp." + std::string(name);
      res.has_mtp_drafter = true;
      return;
    }

    if (name == kTensorTokenEmbd || name == "tok_embeddings.weight" ||
        name == "model.embed_tokens.weight" || name == "embed_tokens.weight") {
      m.role = MappedTensorRole::TokenEmbedding;
      m.canonical_name = std::string(kTensorTokenEmbd);
      res.has_token_embd = true;
      return;
    }
    if (name == kTensorOutputNorm || name == "norm.weight" || name == "model.norm.weight") {
      m.role = MappedTensorRole::OutputNorm;
      m.canonical_name = std::string(kTensorOutputNorm);
      res.has_output_norm = true;
      return;
    }
    if (name == kTensorOutput || name == "lm_head.weight") {
      m.role = MappedTensorRole::OutputLmHead;
      m.canonical_name = std::string(kTensorOutput);
      res.has_output_lm_head = true;
      return;
    }

    uint32_t sl_idx = 0U;
    std::string_view suffix;
    if (!detail::split_sublayer_name(name, sl_idx, suffix)) {
      m.canonical_name = std::string(name);
      return;
    }
    // Public GGUF files fold each optional FFN into its preceding mixer block.
    if (layout) {
      if (sl_idx == kUpstreamBuiltinMtpBlockId) {
        m.role = MappedTensorRole::MtpDrafter;
        m.canonical_name = "mtp." + std::string(suffix);
        res.has_mtp_drafter = true;
        return;
      }
      if (sl_idx >= layout->blocks.size()) {
        res.errors.push_back("out-of-range folded GGUF block: " + t.name);
        return;
      }
      const auto& block = layout->blocks[sl_idx];
      const bool ffn = suffix.starts_with("ffn_") || suffix.starts_with("hc_ffn_") ||
                       suffix.starts_with("hc_moe_") || suffix.starts_with("moe_") ||
                       suffix == "exp_probs_b.bias";
      const auto index = ffn ? block.ffn_sublayer_index : block.mixer_sublayer_index;
      if (!index) {
        res.errors.push_back("unexpected FFN on mixer-only block: " + t.name);
        return;
      }
      sl_idx = *index;
    }
    if (sl_idx >= kNumSublayers) {
      if (sl_idx == kNumSublayers) {
        m.role = MappedTensorRole::MtpDrafter;
        m.canonical_name = "mtp." + std::string(suffix);
        res.has_mtp_drafter = true;
      } else {
        res.errors.push_back("GGUF tensor sublayer index out of range (>= 72): " + t.name);
        m.canonical_name = std::string(name);
      }
      return;
    }

    const SublayerKind kind = kinds[sl_idx];
    m.sublayer_index = sl_idx;
    m.sublayer_kind = kind;
    const std::string blk_prefix = "blk." + std::to_string(sl_idx) + ".";
    auto assign = [&](MappedTensorRole role, std::string_view sub) {
      m.role = role;
      m.canonical_name = blk_prefix + std::string(sub) + std::string(suffix);
    };

    if (detail::any_contains(suffix, {"wide_res", "residual_retention", "residual_scale"})) {
      assign(MappedTensorRole::WideResidual, "wide_res.");
      return;
    }
    if (suffix.find("norm") != std::string_view::npos &&
        !detail::is_shared_expert_name(name) && suffix.find("exps") == std::string_view::npos) {
      assign(MappedTensorRole::SublayerNorm, "norm.");
      return;
    }

    switch (kind) {
      case SublayerKind::GdpLinear:
        if (suffix.find("conv") != std::string_view::npos) {
          assign(MappedTensorRole::GdpConv1d, "gdp.conv1d.");
        } else if (detail::any_contains(suffix, {"ssm_a", "ssm_dt", "ssm_beta", "ssm_alpha",
                                                 "householder", "a_log", "dt_bias", "decay"})) {
          assign(MappedTensorRole::GdpHouseholder, "gdp.householder.");
        } else if (detail::any_contains(suffix, {"ssm_out", "gdp_out", "attn_output", "o_proj", "wo."})) {
          assign(MappedTensorRole::GdpOutProj, "gdp.out.");
        } else {
          assign(MappedTensorRole::GdpInProj, "gdp.in.");
        }
        return;

      case SublayerKind::DsaSparse:
        if (detail::any_contains(suffix, {"indexer", "sparse_idx"})) {
          assign(MappedTensorRole::DsaIndexer, "dsa.indexer.");
        } else if (detail::any_contains(suffix, {"attn_output", "dsa_out", "o_proj", "wo."})) {
          assign(MappedTensorRole::DsaOutProj, "dsa.out.");
        } else {
          assign(MappedTensorRole::DsaQkvProj, "dsa.qkv.");
        }
        return;

      case SublayerKind::MoeFfn: {
        if (detail::is_shared_expert_name(name)) {
          assign(MappedTensorRole::MoeSharedExpert, "moe.shared.");
          return;
        }
        std::optional<uint32_t> eid;
        if (detail::is_routed_expert_suffix(name, suffix, eid)) {
          m.is_routed_expert = true;
          m.expert_index = eid;
          if (suffix.find("latent") != std::string_view::npos) {
            assign(MappedTensorRole::MoeRoutedExpertLatent, "moe.routed.latent.");
          } else {
            assign(MappedTensorRole::MoeRoutedExpertGateUpDown, "moe.routed.");
          }
          return;
        }
        if (detail::any_contains(suffix, {"gate_inp", "router", "moe_gate"}) || suffix == "gate.weight") {
          assign(MappedTensorRole::MoeRouterGate, "moe.router.");
        } else {
          assign(MappedTensorRole::Unknown, "moe.aux.");
        }
        return;
      }

      case SublayerKind::DenseFfn:
        assign(MappedTensorRole::DenseFfn, "dense.");
        return;
    }
  }

  static void verify_qscale_tensor_payload_if_available(const GgufReader& reader,
                                                        const GgufParsedTensor& qscale_t,
                                                        const AutoZeroSsdConfig& cfg,
                                                        Gguf95bMapResult& res) {
    if (!reader.is_parsed() || qscale_t.codec_name != "F32" || qscale_t.num_elements != 1ULL) return;
    if (checked_add_u64(qscale_t.absolute_offset, qscale_t.byte_size) > reader.tensor_file_size(qscale_t)) return;

    const size_t pos = qscale_t.name.rfind("qscale_weight");
    if (pos == std::string::npos) return;
    std::string weight_name = qscale_t.name;
    weight_name.replace(pos, std::string_view("qscale_weight").size(), "weight");
    const GgufParsedTensor* weight_t = reader.find_tensor(weight_name);
    constexpr uint64_t kMaxInspectBytes = 16ULL * kBytesPerMiB;
    const bool is_f32 = (weight_t != nullptr && weight_t->codec_name == "F32");
    const bool is_bf16 = (weight_t != nullptr && weight_t->codec_name == "BF16");
    if (!weight_t || (!is_f32 && !is_bf16) || weight_t->num_elements == 0ULL ||
        weight_t->byte_size > kMaxInspectBytes ||
        checked_add_u64(weight_t->absolute_offset, weight_t->byte_size) > reader.tensor_file_size(*weight_t)) {
      return;
    }

    std::vector<uint8_t> q_bytes, w_bytes;
    if (!reader.read_tensor_bytes(qscale_t.name, q_bytes, nullptr, 16ULL) || q_bytes.size() != sizeof(float) ||
        !reader.read_tensor_bytes(weight_t->name, w_bytes, nullptr, kMaxInspectBytes) ||
        w_bytes.size() != weight_t->byte_size) {
      return;
    }

    float qscale = 0.0f, max_abs_w = 0.0f;
    std::memcpy(&qscale, q_bytes.data(), sizeof(float));
    if (is_f32) {
      for (size_t i = 0; i < w_bytes.size() / sizeof(float); ++i) {
        float v = 0.0f;
        std::memcpy(&v, w_bytes.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v)) {
          res.qscale_guard.passed = false;
          res.qscale_guard.error = "non-finite weight detected in F32 tensor " + weight_t->name;
          res.errors.push_back(res.qscale_guard.error);
          return;
        }
        max_abs_w = std::max(max_abs_w, std::fabs(v));
      }
    } else {
      for (size_t i = 0; i < w_bytes.size() / sizeof(uint16_t); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, w_bytes.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        const uint32_t bits = static_cast<uint32_t>(raw) << 16U;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(float));
        if (!std::isfinite(v)) {
          res.qscale_guard.passed = false;
          res.qscale_guard.error = "non-finite weight detected in BF16 tensor " + weight_t->name;
          res.errors.push_back(res.qscale_guard.error);
          return;
        }
        max_abs_w = std::max(max_abs_w, std::fabs(v));
      }
    }

    const TrunkQscaleInspection insp = enforce_qscale_e4m3_guard(
        max_abs_w, qscale, cfg.requested_trunk_scale_mode, cfg.qscale_ratio_rel_tol);
    res.qscale_guard.inspections.push_back(insp);
    if (!insp.valid_e4m3_grid_marker) {
      res.qscale_guard.passed = false;
      res.qscale_guard.error = insp.diagnostic;
      res.errors.push_back("qscale_weight E4M3 guard failed for " + qscale_t.name + ": " + insp.diagnostic);
    }
  }

  static AutoZeroSsdPlacement compute_auto_zero_ssd_placement(
      const std::array<SublayerMappingSummary, kNumSublayers>& sublayers,
      uint64_t vram_trunk_bytes,
      uint64_t total_routed_expert_bytes,
      const AutoZeroSsdConfig& cfg,
      std::vector<std::string>& errors) {
    AutoZeroSsdPlacement p{};
    p.vram_usable_bytes = cfg.vram_usable_bytes;
    p.ram_usable_bytes = cfg.ram_usable_bytes;
    p.vram_trunk_bytes = vram_trunk_bytes;
    p.runtime_vram_overhead_bytes = cfg.runtime_vram_overhead_bytes;
    p.runtime_ram_overhead_bytes = cfg.runtime_ram_overhead_bytes;
    p.total_routed_expert_bytes = total_routed_expert_bytes;
    p.gdp_state_bytes = kGdpTotalStateBytes;

    if (cfg.routed_experts_per_layer == 0U || cfg.routed_experts_per_layer > kMoeNumRoutedExperts) {
      errors.push_back("invalid routed_experts_per_layer in AutoZeroSsdConfig");
      return p;
    }
    if (cfg.context_tokens > kMaxPositionEmbeddings) {
      errors.push_back("context_tokens exceeds 1M max position embeddings");
      return p;
    }

    bool ovf = false;
    const uint64_t kv_per_tok = cfg.fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL);
    p.dsa_kv_bytes = checked_mul_u64(static_cast<uint64_t>(cfg.context_tokens), kv_per_tok, &ovf);
    if (cfg.host_kv.ram_bytes) p.dsa_kv_bytes = cfg.host_kv.gpu_bytes;
    uint64_t vram_fixed = checked_add_u64(p.vram_trunk_bytes, p.dsa_kv_bytes, &ovf);
    vram_fixed = checked_add_u64(vram_fixed, p.gdp_state_bytes, &ovf);
    vram_fixed = checked_add_u64(vram_fixed, p.runtime_vram_overhead_bytes, &ovf);
    if (ovf) {
      errors.push_back("u64 overflow computing fixed VRAM footprint");
      return p;
    }

    const uint32_t max_k = std::min(cfg.max_hot_experts_per_layer, cfg.routed_experts_per_layer);
    uint32_t best_k = 0U;
    uint64_t best_hot_bytes = 0ULL;
    if (vram_fixed <= p.vram_usable_bytes && total_routed_expert_bytes > 0ULL && max_k > 0U) {
      const uint64_t avail_vram = p.vram_usable_bytes - vram_fixed;
      for (uint32_t lo = 0U, hi = max_k; lo <= hi;) {
        const uint32_t mid = lo + (hi - lo) / 2U;
        bool hot_ovf = false;
        const uint64_t hb = detail::compute_hot_bytes_for_k(sublayers, mid, cfg.routed_experts_per_layer, &hot_ovf);
        if (!hot_ovf && hb <= avail_vram) {
          best_k = mid;
          best_hot_bytes = hb;
          if (mid == max_k) break;
          lo = mid + 1U;
        } else {
          if (mid == 0U) break;
          hi = mid - 1U;
        }
      }
    }

    p.hot_experts_per_layer = best_k;
    p.cold_experts_per_layer = cfg.routed_experts_per_layer - best_k;
    p.hot_expert_vram_bytes = std::min(best_hot_bytes, total_routed_expert_bytes);
    p.cold_expert_ram_bytes = total_routed_expert_bytes - p.hot_expert_vram_bytes;
    p.total_vram_bytes = checked_add_u64(vram_fixed, p.hot_expert_vram_bytes, &ovf);
    p.total_ram_bytes = checked_add_u64(p.cold_expert_ram_bytes, p.runtime_ram_overhead_bytes, &ovf);
    p.total_ram_bytes = checked_add_u64(p.total_ram_bytes, cfg.host_kv.ram_bytes, &ovf);
    if (ovf) {
      errors.push_back("u64 overflow computing total VRAM/RAM footprint");
      return p;
    }

    p.fits_vram = (p.total_vram_bytes <= p.vram_usable_bytes);
    p.fits_ram = (p.total_ram_bytes <= p.ram_usable_bytes);
    p.vram_headroom_bytes = p.fits_vram ? (p.vram_usable_bytes - p.total_vram_bytes) : 0ULL;
    p.ram_headroom_bytes = p.fits_ram ? (p.ram_usable_bytes - p.total_ram_bytes) : 0ULL;
    p.vram_overflow_bytes = p.fits_vram ? 0ULL : (p.total_vram_bytes - p.vram_usable_bytes);
    p.ram_overflow_bytes = p.fits_ram ? 0ULL : (p.total_ram_bytes - p.ram_usable_bytes);
    p.ssd_spill_bytes = checked_add_u64(p.vram_overflow_bytes, p.ram_overflow_bytes, &ovf);
    p.zero_ssd_feasible = p.fits_vram && p.fits_ram && (p.ssd_spill_bytes == 0ULL);
    p.valid = !ovf;
    return p;
  }

  GgufReader reader_;
};

} // namespace strata::nemochonk
