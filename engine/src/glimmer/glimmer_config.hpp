#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__has_include)
#if __has_include("strata/common/model_recipe.hpp")
#include "strata/common/model_recipe.hpp"
#else
#include "../../include/strata/common/model_recipe.hpp"
#endif
#else
#include "../../include/strata/common/model_recipe.hpp"
#endif

namespace strata::glimmer {

// ============================================================================
// Meta Muse Glimmer 1.5 30B Verified Architecture Specification
// Released 2026-12-18 (Apache 2.0): 29.6B Dense Multimodal Transformer
//   - Text decoder: 27.854B (52 layers, 3:1 [SWA, SWA, SWA, Global])
//   - Perception Encoder: ~1.8B ViT-G/14 (50 layers, image + video)
//   - Companion Drafter: DFlash-2 (~2.8B, 5 layers, block_size=16)
// ============================================================================
struct GlimmerConfig {
  static constexpr std::string_view kModelName = "Muse-Glimmer-1.5-30B";
  static constexpr std::string_view kGgufArchitecture = "muse-glimmer";
  static constexpr std::string_view kDFlashArchitecture = "dflash";

  // Text decoder geometry
  static constexpr uint32_t kNumLayers = 52;
  static constexpr uint32_t kNumSwaLayers = 39;     // layer_idx % 4 != 3
  static constexpr uint32_t kNumGlobalLayers = 13;  // layer_idx % 4 == 3
  static constexpr uint32_t kGlobalPeriod = 4;      // [SWA, SWA, SWA, Global]
  static constexpr uint32_t kSwaWindow = 2048;      // power of 2
  // A batched forward stores all M keys before the first query reads its window.
  static constexpr int kMaxPrefillRows = 512;
  static constexpr uint32_t target_swa_capacity(uint32_t window) noexcept {
    return window + kMaxPrefillRows;
  }
  static constexpr uint32_t kMaxContext = 524288;   // 512K tokens (Wave s11p64)

  static constexpr uint32_t kHiddenSize = 6656;        // 26 * 256 = 416 * 16
  static constexpr uint32_t kIntermediateSize = 19968; // 78 * 256 = 1248 * 16 (3x hidden, SwiGLU)
  static constexpr uint32_t kNumQHeads = 32;
  static constexpr uint32_t kNumKvHeads = 2;           // 16:1 GQA ratio
  static constexpr uint32_t kGqaGroupSize = kNumQHeads / kNumKvHeads;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kQDim = kNumQHeads * kHeadDim;   // 4096
  static constexpr uint32_t kKvDim = kNumKvHeads * kHeadDim; // 256
  static constexpr uint32_t kVocabSize = 202048;             // 200,000 BPE + 2,048 special
  static constexpr bool kTieWordEmbeddings = false;
  static constexpr bool kAttentionBias = false;
  static constexpr bool kHasGatedAttention = true; // self_attn.gate_proj [4096, 6656]

  // Normalization, RoPE, QK-scale & Logit Softcapping
  static constexpr float kRopeThetaLocal = 500000.0f; // Local SWA layers only (split-half NeoX)
  static constexpr float kRopeThetaGlobal = 0.0f;     // Global layers are NoPE
  static constexpr float kPreNormEps = 1e-5f;         // input_layernorm, pre_ffw_norm, output_norm
  static constexpr float kPostNormEps = 1e-8f;        // post_attention_norm, post_ffw_norm
  static constexpr float kBlockNormWeightShift = 1.0f; // Centered RMSNorm: (x/rms)*(1.0 + w)
  static constexpr float kOutputNormWeightShift = 0.0f;
  static constexpr float kQkScaleFactor = 3.87f;      // Applied to Q after weightless QK-norm
  static constexpr float kAttnScale =
      3.87f * 0.08838834764831845f;                   // 3.87 / sqrt(128)
  static constexpr float kOutputMultiplier = 0.19611613513818404f; // 1 / sqrt(6656/256)
  static constexpr float kFinalLogitSoftcap = 20.0f;  // 20 * tanh((logits * mult) / 20)

  // Quantization (QAD INT4w/INT8a group-256)
  static constexpr uint32_t kQadGroupSize = 256;

  // RDNA3 (RX 7800 XT gfx1101) WMMA tile invariants
  static constexpr uint32_t kWmmaM = 16;
  static constexpr uint32_t kWmmaN = 16;
  static constexpr uint32_t kWmmaK = 16;
  static constexpr uint32_t kHiddenWmmaTiles = kHiddenSize / kWmmaN;        // 416
  static constexpr uint32_t kInterWmmaTiles = kIntermediateSize / kWmmaN;   // 1248
  static constexpr uint32_t kQProjWmmaTiles = kQDim / kWmmaN;               // 256
  static constexpr uint32_t kKvProjWmmaTiles = kKvDim / kWmmaN;             // 16

  // Special token IDs (200,000 + offset in extra_special_tokens)
  static constexpr int32_t kBosTokenId = 200000;   // <|begin_of_text|>
  static constexpr int32_t kEosTokenId = 200001;   // <|end_of_text|> (STOP)
  static constexpr int32_t kEomTokenId = 200007;   // <|eom|> (NOT STOP)
  static constexpr int32_t kEotTokenId = 200008;   // <|eot|> (STOP)
  static constexpr int32_t kPadTokenId = 200018;   // <|finetune_right_pad|>
  static constexpr int32_t kStartTokenId = 200022; // <|start|>
  static constexpr int32_t kMessageTokenId = 200023; // <|message|>
  static constexpr int32_t kVideoTokenId = 200091; // <|video|>
  static constexpr int32_t kImageTokenId = 200092; // <|patch|>

  // Runtime mutable parameters (initialized to official defaults; overridable from GGUF)
  uint32_t num_layers = kNumLayers;
  uint32_t hidden_size = kHiddenSize;
  uint32_t intermediate_size = kIntermediateSize;
  uint32_t num_q_heads = kNumQHeads;
  uint32_t num_kv_heads = kNumKvHeads;
  uint32_t head_dim = kHeadDim;
  uint32_t vocab_size = kVocabSize;
  uint32_t max_context = kMaxContext;
  uint32_t swa_window = kSwaWindow;
  uint32_t global_period = kGlobalPeriod;
  // Optional per-layer sliding-window pattern from the GGUF Bool array form
  // (1 = SWA, 0 = global). Kept distinct from global_period so a file whose
  // compact mask is not the fixed 4-layer layout is not silently rounded.
  bool has_swa_pattern = false;
  std::vector<uint8_t> swa_pattern;
  float rope_theta_local = kRopeThetaLocal;
  float pre_norm_eps = kPreNormEps;
  float post_norm_eps = kPostNormEps;
  float qk_scale_factor = kQkScaleFactor;
  float output_multiplier = kOutputMultiplier;
  float final_logit_softcap = kFinalLogitSoftcap;

  [[nodiscard]] static constexpr bool is_global_layer(uint32_t layer_idx) noexcept {
    return (layer_idx % kGlobalPeriod) == (kGlobalPeriod - 1U);
  }

  [[nodiscard]] static constexpr bool is_swa_layer(uint32_t layer_idx) noexcept {
    return !is_global_layer(layer_idx);
  }

  [[nodiscard]] static constexpr uint32_t compact_layer_index(uint32_t layer_idx) noexcept {
    return is_global_layer(layer_idx) ? (layer_idx / kGlobalPeriod)
                                      : (layer_idx - (layer_idx / kGlobalPeriod));
  }

  // Resolve a layer from the retained file pattern when present, otherwise
  // from the integer period (or its omitted-key default).
  [[nodiscard]] bool layer_is_global(uint32_t layer_idx) const noexcept {
    if (has_swa_pattern) {
      return layer_idx < swa_pattern.size() && swa_pattern[layer_idx] == 0U;
    }
    return global_period > 0U &&
           (layer_idx % global_period) == (global_period - 1U);
  }

  [[nodiscard]] uint32_t global_layer_count() const noexcept {
    uint32_t count = 0U;
    for (uint32_t l = 0U; l < num_layers; ++l) {
      if (layer_is_global(l)) ++count;
    }
    return count;
  }

  // Execution-plan check for the fixed 52-layer / period-4 graph. File
  // recognition accepts any consistent pattern; only this handoff rejects a
  // layout the fixed graph cannot represent.
  [[nodiscard]] bool matches_fixed_layer_layout(std::string* err = nullptr) const {
    if (num_layers != kNumLayers) {
      if (err) *err = "layer count does not match the fixed graph";
      return false;
    }
    if (has_swa_pattern) {
      if (swa_pattern.size() != num_layers) {
        if (err) *err = "sliding_window_pattern length does not match block_count";
        return false;
      }
      for (uint32_t l = 0U; l < num_layers; ++l) {
        if ((swa_pattern[l] == 0U) != is_global_layer(l)) {
          if (err) {
            *err = "sliding_window_pattern differs from fixed layer layout at layer " +
                   std::to_string(l);
          }
          return false;
        }
      }
      return true;
    }
    if (global_period != kGlobalPeriod) {
      if (err) *err = "global_period does not match the fixed graph";
      return false;
    }
    return true;
  }

  [[nodiscard]] bool validate(std::string* err = nullptr) const {
    if (num_layers == 0 || hidden_size == 0 || intermediate_size == 0) {
      if (err) *err = "glimmer config dimensions must be positive";
      return false;
    }
    if (num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0) {
      if (err) *err = "num_q_heads must be a positive multiple of num_kv_heads";
      return false;
    }
    if (head_dim == 0 || (head_dim % 32U) != 0) {
      if (err) *err = "head_dim must be a positive multiple of 32";
      return false;
    }
    if (swa_window == 0 || (swa_window & (swa_window - 1U)) != 0) {
      if (err) *err = "swa_window must be a power of 2";
      return false;
    }
    if (global_period == 0) {
      if (err) *err = "global_period must be positive";
      return false;
    }
    if (has_swa_pattern) {
      if (swa_pattern.size() != num_layers) {
        if (err) *err = "sliding_window_pattern length must equal block_count";
        return false;
      }
      for (uint8_t v : swa_pattern) {
        if (v > 1U) {
          if (err) *err = "sliding_window_pattern values must be 0 or 1";
          return false;
        }
      }
    }
    if (vocab_size == 0U) {
      if (err) *err = "vocab_size must be positive";
      return false;
    }
    if (max_context == 0U || max_context > kMaxContext) {
      if (err) *err = "max_context must be within [1, kMaxContext]";
      return false;
    }
    if (!std::isfinite(qk_scale_factor) || qk_scale_factor <= 0.0f) {
      if (err) *err = "qk_scale_factor must be finite and positive";
      return false;
    }
    if (!std::isfinite(rope_theta_local) || rope_theta_local < 0.0f) {
      if (err) *err = "rope_theta_local must be finite and non-negative";
      return false;
    }
    if (num_q_heads > (std::numeric_limits<uint32_t>::max() / head_dim) ||
        num_kv_heads > (std::numeric_limits<uint32_t>::max() / head_dim)) {
      if (err) *err = "num_q_heads/num_kv_heads * head_dim overflows uint32_t";
      return false;
    }
    if (!std::isfinite(final_logit_softcap) || final_logit_softcap <= 0.0f ||
        !std::isfinite(output_multiplier) || output_multiplier <= 0.0f) {
      if (err) *err = "final_logit_softcap and output_multiplier must be finite and positive";
      return false;
    }
    if (!std::isfinite(pre_norm_eps) || pre_norm_eps <= 0.0f ||
        !std::isfinite(post_norm_eps) || post_norm_eps <= 0.0f) {
      if (err) *err = "pre_norm_eps and post_norm_eps must be finite and positive";
      return false;
    }
    return true;
  }
};

static_assert(GlimmerConfig::kNumSwaLayers + GlimmerConfig::kNumGlobalLayers ==
              GlimmerConfig::kNumLayers);
static_assert((GlimmerConfig::kSwaWindow & (GlimmerConfig::kSwaWindow - 1U)) == 0);
static_assert(GlimmerConfig::kHiddenSize % GlimmerConfig::kQadGroupSize == 0);
static_assert(GlimmerConfig::kIntermediateSize % GlimmerConfig::kQadGroupSize == 0);
static_assert(GlimmerConfig::kHiddenSize % GlimmerConfig::kWmmaN == 0);
static_assert(GlimmerConfig::kIntermediateSize % GlimmerConfig::kWmmaN == 0);
static_assert(GlimmerConfig::kQDim % GlimmerConfig::kWmmaN == 0);
static_assert(GlimmerConfig::kKvDim % GlimmerConfig::kWmmaN == 0);
static_assert(GlimmerConfig::compact_layer_index(0) == 0);
static_assert(GlimmerConfig::compact_layer_index(3) == 0);
static_assert(GlimmerConfig::compact_layer_index(50) == 38);
static_assert(GlimmerConfig::compact_layer_index(51) == 12);

// ============================================================================
// DFlash-2 Companion Drafter Config (~2.8B, 5 layers, block_size = 16)
// ============================================================================
struct DFlash2Config {
  static constexpr uint32_t kNumLayers = 5;
  static constexpr uint32_t kHiddenSize = GlimmerConfig::kHiddenSize;
  static constexpr uint32_t kIntermediateSize = GlimmerConfig::kIntermediateSize;
  static constexpr uint32_t kNumQHeads = 32;
  static constexpr uint32_t kNumKvHeads = 8; // Differs from target's 2 KV heads
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kSwaWindow = 2048;
  static constexpr uint32_t kBlockSize = 16;      // 1 anchor + 15 masked draft tokens
  static constexpr uint32_t kMaxDraftTokens = 15;
  static constexpr uint32_t kNumHookLayers = 5;
  static constexpr std::array<uint32_t, kNumHookLayers> kTargetLayerIds = {1, 13, 25, 37, 49};
  static constexpr int32_t kMaskTokenId = 201818;
  static constexpr uint32_t kConvGroupSize = 16;
  static constexpr uint32_t kConvKernelSize = 2;
  static constexpr uint32_t kSelectorRank = 256;
  static constexpr uint32_t kSelectorTopK = 16;
  static constexpr bool kIsCausal = false;

  uint32_t num_layers = kNumLayers;
  uint32_t num_kv_heads = kNumKvHeads;
  uint32_t block_size = kBlockSize;
  std::array<uint32_t, kNumHookLayers> target_layer_ids = kTargetLayerIds;
  int32_t mask_token_id = kMaskTokenId;
  uint32_t conv_group_size = kConvGroupSize;
  uint32_t conv_kernel_size = kConvKernelSize;
  uint32_t selector_rank = kSelectorRank;
  uint32_t selector_top_k = kSelectorTopK;
};

static_assert(DFlash2Config::kBlockSize == GlimmerConfig::kWmmaM,
              "DFlash-2 M=16 must match RDNA3 WMMA M=16 tile");
static_assert(DFlash2Config::kHiddenSize % DFlash2Config::kConvGroupSize == 0);

// ============================================================================
// Strata Common ModelArchRecipe Builder
// ============================================================================
[[nodiscard]] constexpr strata::common::ModelArchRecipe build_glimmer_arch_recipe() noexcept {
  strata::common::ModelArchRecipe recipe{};
  recipe.name = GlimmerConfig::kGgufArchitecture;
  recipe.vocab_size = GlimmerConfig::kVocabSize;
  recipe.hidden_size = GlimmerConfig::kHiddenSize;
  recipe.num_layers = GlimmerConfig::kNumLayers;
  recipe.head_dim = GlimmerConfig::kHeadDim;
  recipe.num_q_heads = GlimmerConfig::kNumQHeads;
  recipe.num_kv_heads = GlimmerConfig::kNumKvHeads;
  recipe.num_experts = 0;
  recipe.top_k = 0;
  recipe.rope_kind = strata::common::RopeKind::NeoX;
  recipe.max_context = GlimmerConfig::kMaxContext;
  return recipe;
}

[[nodiscard]] constexpr strata::common::LayerBlockRecipe build_glimmer_layer_recipe(
    uint32_t layer_idx) noexcept {
  strata::common::LayerBlockRecipe blk{};
  blk.attn = GlimmerConfig::is_global_layer(layer_idx)
                 ? strata::common::AttentionKind::Gqa
                 : strata::common::AttentionKind::SlidingWindow;
  blk.ffn = strata::common::FfnKind::DenseSwiGlu;
  blk.layer_idx = layer_idx;
  blk.has_shared_expert = false;
  return blk;
}

}  // namespace strata::glimmer
