#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// Verified architectural constants for mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano).
// Hybrid 72-sublayer layout: 32 GDP linear-attention + 8 DSA sparse-MQA + 28 MoE FFN + 4 Dense FFN,
// plus 1 built-in MTP speculative drafter layer (text-only core scope; Pixtral vision optional/deferred).
inline constexpr std::string_view kModelName = "NemoChonk-Nano-95B-A7B-Preview";
inline constexpr std::string_view kHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr uint32_t kNumSublayers = 72;
inline constexpr uint32_t kNumGdpLayers = 32;
inline constexpr uint32_t kNumDsaLayers = 8;
inline constexpr uint32_t kNumMoeLayers = 28;
inline constexpr uint32_t kNumDenseLayers = 4;
inline constexpr uint32_t kNumMtpLayers = 1;

inline constexpr uint32_t kDim = 3072;
inline constexpr uint32_t kHiddenDim = 12288;
inline constexpr uint32_t kVocabSize = 262144;
inline constexpr bool kTiedEmbeddings = false;
inline constexpr uint32_t kMaxPositionEmbeddings = 1048576; // 1M tokens
inline constexpr float kRopeTheta = 10000.0f;
inline constexpr uint32_t kWideResiduals = 3;
inline constexpr float kWideResidualRetentionInit = 0.999f;

// GDP (Linear Attention) parameters
inline constexpr uint32_t kGdpNumQkHeads = 24;
inline constexpr uint32_t kGdpNumVHeads = 24;
inline constexpr uint32_t kGdpQkDim = 128;
inline constexpr uint32_t kGdpVDim = 64;
inline constexpr uint32_t kGdpConvKernel = 4;
inline constexpr uint32_t kGdpHouseholderOrder = 3;
inline constexpr uint32_t kGdpQProjDim = kGdpNumQkHeads * kGdpQkDim;                          // 3072
inline constexpr uint32_t kGdpKProjDim = kGdpHouseholderOrder * kGdpNumQkHeads * kGdpQkDim;   // 9216
inline constexpr uint32_t kGdpVProjDim = kGdpHouseholderOrder * kGdpNumVHeads * kGdpVDim;     // 4608
inline constexpr uint32_t kGdpQkvProjDim = kGdpQProjDim + kGdpKProjDim + kGdpVProjDim;        // 16896
static_assert(kGdpQProjDim == 3072U && kGdpKProjDim == 9216U && kGdpVProjDim == 4608U &&
                  kGdpQkvProjDim == 16896U,
              "GDP Householder-3 QKV projection width must equal 16896 (3072 + 9216 + 4608)");

// DSA (Sparse-MQA Attention + FP8 Indexer) parameters
inline constexpr uint32_t kDsaNumHeads = 16;
inline constexpr uint32_t kDsaNumKvHeads = 1;
inline constexpr uint32_t kDsaHeadDim = 256;
inline constexpr uint32_t kDsaTopK = 2048;
inline constexpr uint32_t kDsaIndexerHeads = 4;
inline constexpr uint32_t kDsaIndexerHeadDim = 128;

// Exact FP8 KV + FP8 Indexer byte footprint per token:
// Per DSA layer: K(256B) + V(256B) + Indexer key(128B) = 640B
// Across 8 DSA layers: 5,120B = 5 KiB/token -> 5 GiB at 1M tokens.
inline constexpr uint64_t kDsaFp8KvBytesPerLayerPerToken =
    static_cast<uint64_t>(2U * kDsaNumKvHeads * kDsaHeadDim + kDsaIndexerHeadDim); // 640 B
inline constexpr uint64_t kDsaFp8KvBytesPerToken =
    static_cast<uint64_t>(kNumDsaLayers) * kDsaFp8KvBytesPerLayerPerToken; // 5120 B (5 KiB)

// MoE (512 routed experts, top-10 + 1 shared expert, bottleneck latent)
inline constexpr uint32_t kMoeNumRoutedExperts = 512;
inline constexpr uint32_t kMoeTopK = 10;
inline constexpr uint32_t kMoeNumSharedExperts = 1;
inline constexpr uint32_t kMoeExpertHiddenDim = 4096;
inline constexpr uint32_t kMoeExpertLatentDim = 768;
inline constexpr float kMoeRoutedScale = 3.16f;
inline constexpr float kSquaredReluTanhClamp = 16.0f;
inline constexpr bool kShortcutMoePos1 = true;

// Parameter count breakdown (in raw parameter counts, matching 95.2B total / 6.7B active)
inline constexpr uint64_t kTotalParams = 95200000000ULL;
inline constexpr uint64_t kActiveParams = 6700000000ULL;
inline constexpr uint64_t kRoutedExpertParams = 72352000000ULL; // ~76% of checkpoint
inline constexpr uint64_t kTrunkAndSharedParams = kTotalParams - kRoutedExpertParams; // ~22.85B

enum class SublayerKind : uint8_t {
  GdpLinear = 0, // 'M'
  DsaSparse = 1, // '*'
  MoeFfn = 2,    // 'E'
  DenseFfn = 3,  // '-'
};

enum class ReasoningEffort : uint8_t {
  Low = 0,
  High = 1,
  Max = 2,
};

// Critical checkpoint loading guard:
// Native NemoChonk checkpoints store BF16 trunk weights with qscale_weight as an E4M3 grid marker
// (max|W/scale| == 448), NOT a dequantization multiplier. Multiplying W by qscale_weight divides
// weights by ~4000 and collapses generation into repetitive garbage.
enum class TrunkScaleMode : uint8_t {
  E4M3GridRoundOnly = 0,  // Safe: round W to E4M3 grid using qscale_weight, do NOT multiply W by qscale_weight
  PreConvertedDirect = 1, // Safe: already converted GGUF/Strata weight without separate qscale_weight
  InvalidMultiplyScale = 2, // Forbidden bug mode: rejected by loader validation
};

struct SamplingConfig {
  float temperature = 1.0f;
  float top_p = 1.0f;
  float min_p = 0.005f;
  ReasoningEffort effort = ReasoningEffort::Low;
  uint32_t max_tokens = 4096;
};

struct PatternSummary {
  uint32_t total = 0;
  uint32_t gdp = 0;
  uint32_t dsa = 0;
  uint32_t moe = 0;
  uint32_t dense = 0;
  bool valid = false;
};

inline PatternSummary parse_hybrid_pattern(std::string_view pattern,
                                           std::vector<SublayerKind>* out_kinds = nullptr) {
  PatternSummary s{};
  if (out_kinds) {
    out_kinds->clear();
    out_kinds->reserve(pattern.size());
  }
  for (char c : pattern) {
    switch (c) {
      case 'M':
        ++s.gdp;
        if (out_kinds) out_kinds->push_back(SublayerKind::GdpLinear);
        break;
      case '*':
        ++s.dsa;
        if (out_kinds) out_kinds->push_back(SublayerKind::DsaSparse);
        break;
      case 'E':
        ++s.moe;
        if (out_kinds) out_kinds->push_back(SublayerKind::MoeFfn);
        break;
      case '-':
        ++s.dense;
        if (out_kinds) out_kinds->push_back(SublayerKind::DenseFfn);
        break;
      default:
        if (out_kinds) out_kinds->clear();
        s.valid = false;
        return s;
    }
    ++s.total;
  }
  s.valid = (s.total == kNumSublayers && s.gdp == kNumGdpLayers && s.dsa == kNumDsaLayers &&
             s.moe == kNumMoeLayers && s.dense == kNumDenseLayers);
  return s;
}

inline bool validate_trunk_scale_mode(TrunkScaleMode mode, std::string* reason = nullptr) {
  if (mode == TrunkScaleMode::E4M3GridRoundOnly || mode == TrunkScaleMode::PreConvertedDirect) {
    return true;
  }
  if (reason) {
    if (mode == TrunkScaleMode::InvalidMultiplyScale) {
      *reason = "Forbidden qscale_weight rescaling: NemoChonk BF16 trunk qscale_weight is an E4M3 "
                "grid marker (max|W/scale|==448), not a dequantization multiplier.";
    } else {
      *reason = "Unrecognized TrunkScaleMode enum value.";
    }
  }
  return false;
}

inline std::vector<std::string> audit_sampling_config(const SamplingConfig& cfg) {
  std::vector<std::string> warnings;
  if (cfg.top_p < 1.0f) {
    warnings.emplace_back(
        "top_p < 1.0 can trigger repetitive/infinite generation on NemoChonk-Nano; use top_p=1.0 + min_p=0.005.");
  }
  if ((cfg.effort == ReasoningEffort::High || cfg.effort == ReasoningEffort::Max) &&
      cfg.max_tokens < 4096U) {
    warnings.emplace_back(
        "max_tokens < 4096 at high/max reasoning effort risks exhausting token budget inside [THINK].");
  }
  if (cfg.min_p <= 0.0f || cfg.min_p > 0.2f) {
    warnings.emplace_back("Recommended min_p for NemoChonk-Nano is 0.005.");
  }
  return warnings;
}

// Fixed-size recurrent state bytes per GDP layer (FP32 state + conv4 window):
// State per layer: 24 heads * 128 qk_dim * 64 v_dim * 4B = 786,432 B (768 KiB)
// Conv4 ring buffer per layer: 4 * 3072 * 2B = 24,576 B (24 KiB)
inline constexpr uint64_t kGdpStateBytesPerLayer =
    static_cast<uint64_t>(kGdpNumVHeads) * kGdpQkDim * kGdpVDim * 4ULL +
    static_cast<uint64_t>(kGdpConvKernel) * kDim * 2ULL; // 811,008 B (~792 KiB)
inline constexpr uint64_t kGdpTotalStateBytes =
    static_cast<uint64_t>(kNumGdpLayers) * kGdpStateBytesPerLayer; // ~24.75 MiB total

} // namespace strata::nemochonk
