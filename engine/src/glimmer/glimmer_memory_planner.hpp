#pragma once

#include "glimmer_config.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace strata::glimmer::mem {

inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Exact add-on byte constants (RX 7800 XT 16 GiB target stack)
inline constexpr uint64_t kDFlash2Q4_0Bytes = 1589137900ULL;      // 1.48 GiB (bartowski Q4_0)
inline constexpr uint64_t kDFlash2Q4_KBytes = 1650000000ULL;      // 1.65 GB (dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf)
inline constexpr uint64_t kMmprojQ4KMBytes = 1664299827ULL;       // 1.55 GiB (Unsloth Q4_K_M)
inline constexpr uint64_t kCoderDistillLoraBytes = 200ULL * kMiB; // 209,715,200 B (Fable-5.1 Coder LoRA FP16)
inline constexpr uint64_t kCoderDistillLoraQ8Bytes = 107ULL * kMiB; // ~106.2 MiB (Q8_0 LoRA)
inline constexpr uint64_t kRefusalControlVecBytes = 1426063ULL;   // 1.36 MiB (refusal-direction CV)

[[nodiscard]] constexpr uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
  const uint64_t mx = std::numeric_limits<uint64_t>::max();
  return (a > mx - b) ? mx : (a + b);
}

// Exact parameter counts for Muse Glimmer 1.5 30B (52L text decoder = 27.854B)
struct ModelParams {
  static constexpr uint64_t kAttnQ =
      uint64_t{GlimmerConfig::kHiddenSize} * GlimmerConfig::kQDim;   // 27,262,976
  static constexpr uint64_t kAttnK =
      uint64_t{GlimmerConfig::kHiddenSize} * GlimmerConfig::kKvDim;  //  1,703,936
  static constexpr uint64_t kAttnV =
      uint64_t{GlimmerConfig::kHiddenSize} * GlimmerConfig::kKvDim;  //  1,703,936
  static constexpr uint64_t kAttnO =
      uint64_t{GlimmerConfig::kQDim} * GlimmerConfig::kHiddenSize;   // 27,262,976
  static constexpr uint64_t kAttnGate =
      uint64_t{GlimmerConfig::kHiddenSize} * GlimmerConfig::kQDim;   // 27,262,976
  static constexpr uint64_t kFfnEach =
      uint64_t{GlimmerConfig::kHiddenSize} * GlimmerConfig::kIntermediateSize; // 132,907,008
  static constexpr uint64_t kLayerMat =
      kAttnQ + kAttnK + kAttnV + kAttnO + kAttnGate + (3ULL * kFfnEach);       // 483,917,824
  static constexpr uint64_t kLayerNorm = 4ULL * GlimmerConfig::kHiddenSize;    // 26,624 (4 block norms)
  static constexpr uint64_t kEmbed =
      uint64_t{GlimmerConfig::kVocabSize} * GlimmerConfig::kHiddenSize;        // 1,344,831,488
  static constexpr uint64_t kEmbedBf16Bytes = kEmbed * 2ULL;                   // 2,689,662,976 B (~2.69 GB)
  static constexpr uint64_t kEmbedQ8_0Bytes = (kEmbed / 32ULL) * 34ULL;        // 1,428,883,456 B (1,362.69 MiB)
  static constexpr uint64_t kEmbedQ6KBytes  = (kEmbed / 256ULL) * 210ULL;      // 1,103,182,080 B (1,052.08 MiB)
  static constexpr uint64_t kEmbedQ4KBytes  = (kEmbed / 256ULL) * 144ULL;      //   756,467,712 B (  721.42 MiB)
  static constexpr uint64_t kEmbedIq3SBytes = (kEmbed / 256ULL) * 110ULL;
  static constexpr uint64_t kLmHead = kEmbed;
  static constexpr uint64_t kKvElemsPerTokLayer =
      2ULL * GlimmerConfig::kNumKvHeads * GlimmerConfig::kHeadDim;             // 512
};

enum class WeightQuant : uint8_t {
  kBf16,
  kQ8_0,
  kQ6_K,
  kQ5_K,
  kQ4_K,            // Official Meta QAD lossless Q4_K (15.69 GB)
  kQ4_K_M,
  kIq4Xs,
  kQ3_K_M,
  kIq3S,            // Sweet spot for full-VRAM RX 7800 XT 16 GiB (12.52 GB)
  kIq3Xxs,
  kQ2_K,
  kIq2M,            // Sweet spot for full-VRAM RTX 3060 12 GiB (9.85 GB)
  kIq2S,
  kIq2Xs,
  kIq2Xxs,
  kKldqQ3KM,        // Akahsizrr KLDQ-v4 MCKP-Q3_K_M (12.74 GiB, Mean KL 0.0309, Top-1 92.98%)
  kKldqIq3S,        // Akahsizrr KLDQ-v4 MCKP-IQ3_S  (11.66 GiB, pairs with dflash-Q4_0 = 13.14 GiB)
  kUdQ3KXl,         // Unsloth UD-Q3_K_XL            (13.15 GiB, Mean KL 0.0309, Top-1 92.33%)
  kMagnitudeIq3Xxs, // magnitudedev IQ3_XXS scale-only QAD (11.29 GB, Eval KL 0.06468 vs Q4_K 0.09468, Top-1 92.481%)
  kGsqRcoIq3Xxs,    // ISTA-DASLab GSQ-RCO IQ3_XXS (9.94 GB GPU + 2.69 GB BF16 embd CPU RAM = 12.63 GB, 93.66 avg)
  kGsqRcoIq3S,      // ISTA-DASLab GSQ-RCO IQ3_S   (10.75 GB GPU + 2.69 GB BF16 embd CPU RAM = 13.44 GB, 92.80 avg)
  kGsqRcoIq2S       // ISTA-DASLab GSQ-RCO IQ2_S   (9.12 GB GPU + 2.69 GB BF16 embd CPU RAM = 11.81 GB, 92.15 avg)
};

enum class KvFormat : uint8_t {
  kQ4_0,    // Recommended 64K-128K Global KV (18 B / 32 elems: 234 MiB @ 64K, 468 MiB @ 128K)
  kQ4_1,    // Recommended Global KV (llama.cpp PR #35154: 20 B / 32 elems)
  kFp8E4M3,
  kQ8_0,    // Recommended 32K-128K Global KV on Magnitude IQ3_XXS (34 B / 32 elems: 221 MiB @ 32K, 884 MiB @ 128K)
  kK8V4,    // Asymmetric K=Q8_0 (34 B) + V=Q4_0 (18 B) = 416 B/tok/L (saves 416 MiB @ 256K, unlocks 512K Headless)
  kFp16     // Recommended Local SWA KV (78.00 MiB fixed for 39L x 2048)
};

enum class Residency : uint8_t {
  kDisabled = 0,
  kGpuVram = 1,
  kPinnedHostRam = 2,
  kAuto = 3
};

struct QuantSpec {
  std::string_view name;
  uint32_t block_elems;
  uint32_t block_bytes;
  uint64_t measured_file_bytes;
  bool is_mixed_recipe;
};

struct QuantQualityMeta {
  double mean_kl = 0.0;
  double top1_pct = 0.0;
};

[[nodiscard]] constexpr QuantSpec get_quant_spec(WeightQuant q) noexcept {
  switch (q) {
    case WeightQuant::kBf16:            return {"BF16",              1,   2,   55730000000ULL, false};
    case WeightQuant::kQ8_0:            return {"Q8_0",              32,  34,  29610000000ULL, false};
    case WeightQuant::kQ6_K:            return {"Q6_K",              256, 210, 22870000000ULL, false};
    case WeightQuant::kQ5_K:            return {"Q5_K",              256, 176, 19810000000ULL, true};
    case WeightQuant::kQ4_K:            return {"Q4_K",              256, 144, 15690000000ULL, false};
    case WeightQuant::kQ4_K_M:          return {"Q4_K_M",            256, 144, 16940000000ULL, true};
    case WeightQuant::kIq4Xs:           return {"IQ4_XS",            256, 136, 15220000000ULL, true};
    case WeightQuant::kQ3_K_M:          return {"Q3_K_M",            256, 110, 13680000000ULL, true};
    case WeightQuant::kIq3S:            return {"IQ3_S",             256, 110, 12520000000ULL, true};
    case WeightQuant::kIq3Xxs:          return {"IQ3_XXS",           256, 98,  11140000000ULL, true};
    case WeightQuant::kQ2_K:            return {"Q2_K",              256, 84,  10690000000ULL, true};
    case WeightQuant::kIq2M:            return {"IQ2_M",             256, 86,   9850000000ULL, true};
    case WeightQuant::kIq2S:            return {"IQ2_S",             256, 82,   9130000000ULL, true};
    case WeightQuant::kIq2Xs:           return {"IQ2_XS",            256, 74,   8710000000ULL, true};
    case WeightQuant::kIq2Xxs:          return {"IQ2_XXS",           256, 66,   7960000000ULL, true};
    case WeightQuant::kKldqQ3KM:        return {"KLDQ-v4-Q3_K_M",    256, 110, 13679470510ULL, true};
    case WeightQuant::kKldqIq3S:        return {"KLDQ-v4-IQ3_S",     256, 110, 12519829668ULL, true};
    case WeightQuant::kUdQ3KXl:         return {"UD-Q3_K_XL",        256, 114, 14119704986ULL, true};
    case WeightQuant::kMagnitudeIq3Xxs: return {"Magnitude-IQ3_XXS", 256, 98,  11290000000ULL, true};
    case WeightQuant::kGsqRcoIq3Xxs:    return {"GSQ-RCO-IQ3_XXS",   256, 98,   9940000000ULL, true};
    case WeightQuant::kGsqRcoIq3S:      return {"GSQ-RCO-IQ3_S",     256, 110, 10750000000ULL, true};
    case WeightQuant::kGsqRcoIq2S:      return {"GSQ-RCO-IQ2_S",     256, 82,   9120000000ULL, true};
  }
  return {"Q4_K", 256, 144, 15690000000ULL, false};
}

[[nodiscard]] constexpr QuantQualityMeta get_quant_quality(WeightQuant q) noexcept {
  switch (q) {
    case WeightQuant::kKldqQ3KM:        return {0.0309,  92.98};
    case WeightQuant::kUdQ3KXl:         return {0.0309,  92.33};
    case WeightQuant::kMagnitudeIq3Xxs: return {0.06468, 92.481};
    default:                            return {0.0, 0.0};
  }
}

[[nodiscard]] inline bool parse_weight_quant(std::string_view s, WeightQuant& out) noexcept {
  if (s == "BF16" || s == "bf16") { out = WeightQuant::kBf16; return true; }
  if (s == "Q8_0" || s == "q8_0") { out = WeightQuant::kQ8_0; return true; }
  if (s == "Q6_K" || s == "q6_k") { out = WeightQuant::kQ6_K; return true; }
  if (s == "Q5_K" || s == "q5_k") { out = WeightQuant::kQ5_K; return true; }
  if (s == "Q4_K" || s == "q4_k") { out = WeightQuant::kQ4_K; return true; }
  if (s == "Q4_K_M" || s == "q4_k_m") { out = WeightQuant::kQ4_K_M; return true; }
  if (s == "IQ4_XS" || s == "iq4_xs") { out = WeightQuant::kIq4Xs; return true; }
  if (s == "Q3_K_M" || s == "q3_k_m") { out = WeightQuant::kQ3_K_M; return true; }
  if (s == "IQ3_S" || s == "iq3_s") { out = WeightQuant::kIq3S; return true; }
  if (s == "IQ3_XXS" || s == "iq3_xxs") { out = WeightQuant::kIq3Xxs; return true; }
  if (s == "Q2_K" || s == "q2_k") { out = WeightQuant::kQ2_K; return true; }
  if (s == "IQ2_M" || s == "iq2_m") { out = WeightQuant::kIq2M; return true; }
  if (s == "IQ2_S" || s == "iq2_s") { out = WeightQuant::kIq2S; return true; }
  if (s == "IQ2_XS" || s == "iq2_xs") { out = WeightQuant::kIq2Xs; return true; }
  if (s == "IQ2_XXS" || s == "iq2_xxs") { out = WeightQuant::kIq2Xxs; return true; }
  if (s == "KLDQ-v4-Q3_K_M" || s == "kldq-v4-q3_k_m" || s == "MCKP-Q3_K_M" || s == "mckp-q3_k_m") {
    out = WeightQuant::kKldqQ3KM;
    return true;
  }
  if (s == "KLDQ-v4-IQ3_S" || s == "kldq-v4-iq3_s" || s == "MCKP-IQ3_S" || s == "mckp-iq3_s") {
    out = WeightQuant::kKldqIq3S;
    return true;
  }
  if (s == "UD-Q3_K_XL" || s == "ud-q3_k_xl") {
    out = WeightQuant::kUdQ3KXl;
    return true;
  }
  if (s == "Magnitude-IQ3_XXS" || s == "magnitude-iq3_xxs" || s == "magnitude-iq3xxs") {
    out = WeightQuant::kMagnitudeIq3Xxs;
    return true;
  }
  if (s == "GSQ-RCO-IQ3_XXS" || s == "gsq-rco-iq3_xxs" || s == "gsq-rco-iq3xxs") {
    out = WeightQuant::kGsqRcoIq3Xxs;
    return true;
  }
  if (s == "GSQ-RCO-IQ3_S" || s == "gsq-rco-iq3_s") {
    out = WeightQuant::kGsqRcoIq3S;
    return true;
  }
  if (s == "GSQ-RCO-IQ2_S" || s == "gsq-rco-iq2_s") {
    out = WeightQuant::kGsqRcoIq2S;
    return true;
  }
  return false;
}

[[nodiscard]] constexpr uint64_t layer_bytes_exact(WeightQuant q) noexcept {
  const auto s = get_quant_spec(q);
  const uint64_t mat_bytes = (ModelParams::kLayerMat / s.block_elems) * s.block_bytes;
  return mat_bytes + (ModelParams::kLayerNorm * 4ULL);
}

[[nodiscard]] constexpr uint64_t kv_bytes(uint32_t layers, uint32_t tokens,
                                          KvFormat fmt) noexcept {
  const uint64_t elems = uint64_t{layers} * tokens * ModelParams::kKvElemsPerTokLayer;
  switch (fmt) {
    case KvFormat::kQ4_0:    return (elems / 32ULL) * 18ULL;
    case KvFormat::kQ4_1:    return (elems / 32ULL) * 20ULL;
    case KvFormat::kFp8E4M3: return elems;
    case KvFormat::kQ8_0:    return (elems / 32ULL) * 34ULL;
    case KvFormat::kK8V4:    return (elems / 64ULL) * 52ULL;  // K=34B + V=18B per 64 KV elems
    case KvFormat::kFp16:    return elems * 2ULL;
  }
  return elems * 2ULL;
}

[[nodiscard]] constexpr uint64_t activation_buffer_bytes(
    uint32_t ubatch = 512,
    uint32_t verify_tokens = 16,
    uint64_t backend_workspace = 256ULL * kMiB) noexcept {
  const uint64_t ffn = uint64_t{ubatch} * GlimmerConfig::kIntermediateSize * 4ULL * 2ULL;
  const uint64_t hid = uint64_t{ubatch} * GlimmerConfig::kHiddenSize * 4ULL * 4ULL;
  const uint64_t attn = uint64_t{ubatch} * GlimmerConfig::kQDim * 4ULL * 2ULL;
  const uint64_t logits = uint64_t{verify_tokens} * GlimmerConfig::kVocabSize * 4ULL;
  return ffn + hid + attn + logits + backend_workspace;
}

// ============================================================================
// Target Hardware Profiles (RX 7800 XT gfx1101 primary + RTX 3060 sm_86 preserved)
// ============================================================================
struct TargetHardware {
  std::string_view name;
  std::string_view arch;
  uint64_t vram_total_bytes;
  uint64_t vram_reserve_bytes;
  uint64_t ram_total_bytes;
  uint64_t host_runtime_bytes;
  uint64_t mall_cache_bytes;
  double vram_bw_gbs;
};

inline constexpr TargetHardware kRx7800XtDisplay{
    "AMD Radeon RX 7800 XT (Display)", "gfx1101",
    16ULL * kGiB, 1024ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 64ULL * kMiB, 624.0};

inline constexpr TargetHardware kRx7800XtDesktop{
    "AMD Radeon RX 7800 XT (Desktop)", "gfx1101",
    16ULL * kGiB, 768ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 64ULL * kMiB, 624.0};

inline constexpr TargetHardware kRx7800XtHeadless{
    "AMD Radeon RX 7800 XT (Headless)", "gfx1101",
    16ULL * kGiB, 512ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 64ULL * kMiB, 624.0};

// Preserved untouched per user constraint
inline constexpr TargetHardware kRtx3060_12G{
    "NVIDIA GeForce RTX 3060 12GB", "sm_86",
    12ULL * kGiB, 768ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 3ULL * kMiB, 360.0};

struct PlanRequest {
  WeightQuant quant = WeightQuant::kMagnitudeIq3Xxs;
  uint32_t context_len = 131072;
  KvFormat swa_kv_fmt = KvFormat::kFp16;
  KvFormat global_kv_fmt = KvFormat::kQ8_0;
  Residency dflash2 = Residency::kGpuVram;
  uint64_t dflash2_bytes = kDFlash2Q4_0Bytes;
  Residency vision = Residency::kDisabled;
  uint64_t vision_bytes = kMmprojQ4KMBytes;
  Residency lora = Residency::kDisabled;
  uint64_t lora_bytes = kCoderDistillLoraBytes;
  Residency control_vector = Residency::kDisabled;
  uint64_t control_vector_bytes = kRefusalControlVecBytes;
  uint32_t ubatch = 512;
  uint64_t vram_safety_floor_bytes = 0ULL;  // 0 => defaults to hw.vram_reserve_bytes
  bool enforce_zero_ssd = true;
  // Wave s11p57: optional CPU-resident token_embd (0 GPU VRAM, accounted in ram_pinned).
  Residency token_embd = Residency::kGpuVram;
  uint64_t token_embd_bytes = 0ULL;
  // Wave s11p64: DDR5 RAM KV tiering & Vision RAM loan controls (0-SSD).
  Residency global_kv = Residency::kGpuVram;  // kGpuVram | kPinnedHostRam | kAuto
  uint64_t max_ram_kv_bytes = 0ULL;           // 0 = unlimited up to hw.ram_total_bytes
  bool vision_ram_loan = false;               // explicit alias forcing mmproj -> kPinnedHostRam
};

struct ResidencyPlan {
  bool feasible = false;
  uint32_t gpu_layers = 0;
  uint32_t ram_layers = 0;
  uint64_t vram_used = 0;
  uint64_t vram_usable = 0;
  uint64_t vram_margin = 0;
  uint64_t ram_pinned = 0;
  uint64_t kv_swa_bytes = 0;
  uint64_t kv_glob_bytes = 0;
  uint64_t act_bytes = 0;
  uint64_t adapter_vram_bytes = 0;
  Residency resolved_vision = Residency::kDisabled;
  // Wave s11p58: propagated token_embd residency (default kGpuVram; kPinnedHostRam for 0-VRAM BF16).
  uint64_t resolved_token_embd_bytes = 0;
  Residency resolved_token_embd = Residency::kGpuVram;
  // Wave s11p64: DDR5 Global KV tier resolution.
  Residency resolved_global_kv = Residency::kGpuVram;
  uint64_t kv_glob_ram_bytes = 0ULL;
};

[[nodiscard]] constexpr ResidencyPlan plan_0ssd(const TargetHardware& hw,
                                                const PlanRequest& req) noexcept {
  ResidencyPlan p{};
  const auto spec = get_quant_spec(req.quant);
  const uint64_t usable_vram =
      hw.vram_total_bytes - std::min(hw.vram_total_bytes, hw.vram_reserve_bytes);
  p.vram_usable = usable_vram;
  const uint64_t per_layer = layer_bytes_exact(req.quant);

  p.kv_swa_bytes = kv_bytes(GlimmerConfig::kNumSwaLayers,
                            GlimmerConfig::target_swa_capacity(GlimmerConfig::kSwaWindow), req.swa_kv_fmt);
  p.kv_glob_bytes = kv_bytes(GlimmerConfig::kNumGlobalLayers,
                             req.context_len, req.global_kv_fmt);
  p.act_bytes = activation_buffer_bytes(
      req.ubatch, req.dflash2 == Residency::kDisabled ? 1U : DFlash2Config::kBlockSize);
  p.adapter_vram_bytes = sat_add_u64(
      (req.lora == Residency::kGpuVram ? req.lora_bytes : 0ULL),
      (req.control_vector == Residency::kGpuVram ? req.control_vector_bytes : 0ULL));

  // Most measured file sizes already cover the embedding. Only GSQ-RCO
  // reports transformer bytes alone. KLDQ-v4 IQ3_S has a known included
  // embedding, so it can be subtracted and placed independently.
  const uint64_t included = req.quant == WeightQuant::kKldqIq3S ? ModelParams::kEmbedIq3SBytes : 0ULL;
  const bool separate = req.quant == WeightQuant::kGsqRcoIq3Xxs ||
                        req.quant == WeightQuant::kGsqRcoIq3S ||
                        req.quant == WeightQuant::kGsqRcoIq2S;
  const uint64_t default_embd = separate ? ModelParams::kEmbedBf16Bytes : included;
  p.resolved_token_embd_bytes = req.token_embd_bytes ? req.token_embd_bytes : default_embd;
  const uint64_t total_weights = spec.measured_file_bytes - included;
  // Wave s11p62: usable_vram already subtracted hw.vram_reserve_bytes; only enforce an extra
  // safety_floor on kAuto when explicitly requested (> 0) to avoid double-counting hw.vram_reserve_bytes.
  const uint64_t auto_floor = req.vram_safety_floor_bytes;

  const uint64_t vram_base_no_glob_kv = sat_add_u64(
      sat_add_u64(p.kv_swa_bytes, p.act_bytes),
      sat_add_u64(p.adapter_vram_bytes,
                  req.dflash2 == Residency::kGpuVram ? req.dflash2_bytes : 0ULL));

  // Wave s11p64: Resolve Global KV tier (GPU VRAM vs pinned DDR5 RAM).
  Residency eff_global_kv = req.global_kv;
  if (req.global_kv == Residency::kAuto) {
    const uint64_t fixed_weights = req.token_embd == Residency::kGpuVram
        ? sat_add_u64(total_weights, p.resolved_token_embd_bytes) : total_weights;
    const uint64_t fixed_vision =
        req.vision == Residency::kGpuVram ? req.vision_bytes : 0ULL;
    const uint64_t needed_with_gpu_kv = sat_add_u64(
        sat_add_u64(sat_add_u64(vram_base_no_glob_kv, p.kv_glob_bytes), fixed_weights),
        fixed_vision);
    if (needed_with_gpu_kv <= usable_vram &&
        (usable_vram - needed_with_gpu_kv) >= auto_floor) {
      eff_global_kv = Residency::kGpuVram;
    } else if (req.max_ram_kv_bytes == 0ULL || p.kv_glob_bytes <= req.max_ram_kv_bytes) {
      eff_global_kv = Residency::kPinnedHostRam;
    } else {
      eff_global_kv = Residency::kGpuVram;
    }
  }
  p.resolved_global_kv = eff_global_kv;
  const uint64_t kv_glob_vram_bytes =
      (eff_global_kv == Residency::kGpuVram) ? p.kv_glob_bytes : 0ULL;
  p.kv_glob_ram_bytes =
      (eff_global_kv == Residency::kPinnedHostRam) ? p.kv_glob_bytes : 0ULL;

  uint64_t vram_aux = sat_add_u64(vram_base_no_glob_kv, kv_glob_vram_bytes);

  // Wave s11p62: Resolve token_embd Residency (supports kGpuVram, kPinnedHostRam, kAuto)
  // and charge GPU-resident token_embd_bytes to vram_aux BEFORE resolving vision == kAuto.
  Residency eff_token_embd = req.token_embd;
  if (req.token_embd == Residency::kAuto) {
    const uint64_t needed_with_gpu_embd =
        sat_add_u64(sat_add_u64(vram_aux, total_weights), p.resolved_token_embd_bytes);
    if (needed_with_gpu_embd <= usable_vram &&
        (usable_vram - needed_with_gpu_embd) >= auto_floor) {
      eff_token_embd = Residency::kGpuVram;
    } else {
      eff_token_embd = Residency::kPinnedHostRam;
    }
  }
  p.resolved_token_embd = eff_token_embd;
  vram_aux = sat_add_u64(vram_aux, eff_token_embd == Residency::kGpuVram ? p.resolved_token_embd_bytes : 0ULL);

  // Resolve Vision (mmproj) Residency::kAuto:
  // Place mmproj in GPU VRAM iff ALL 52 model layers + aux (incl. GPU embd) + mmproj leave >= auto_floor margin;
  // otherwise auto-fallback to Pinned Host DDR5 RAM.
  Residency eff_vision = req.vision_ram_loan ? Residency::kPinnedHostRam : req.vision;
  if (!req.vision_ram_loan && req.vision == Residency::kAuto) {
    const uint64_t needed_with_gpu_vision =
        sat_add_u64(sat_add_u64(vram_aux, total_weights), req.vision_bytes);
    if (needed_with_gpu_vision <= usable_vram &&
        (usable_vram - needed_with_gpu_vision) >= auto_floor) {
      eff_vision = Residency::kGpuVram;
    } else {
      eff_vision = Residency::kPinnedHostRam;
    }
  }
  p.resolved_vision = eff_vision;

  vram_aux = sat_add_u64(vram_aux, eff_vision == Residency::kGpuVram ? req.vision_bytes : 0ULL);

  if (vram_aux > usable_vram) {
    return p;
  }

  const uint64_t vram_for_weights = usable_vram - vram_aux;

  if (total_weights <= vram_for_weights) {
    p.gpu_layers = GlimmerConfig::kNumLayers;
    p.ram_layers = 0;
    p.vram_used = sat_add_u64(vram_aux, total_weights);
  } else {
    const uint64_t deficit = total_weights - vram_for_weights;
    const uint64_t offload_layers =
        (deficit / per_layer) + ((deficit % per_layer) != 0ULL ? 1ULL : 0ULL);
    if (offload_layers > GlimmerConfig::kNumLayers) {
      return p;
    }
    p.ram_layers = static_cast<uint32_t>(offload_layers);
    p.gpu_layers = GlimmerConfig::kNumLayers - p.ram_layers;
    const uint64_t offloaded_bytes = std::min(total_weights, uint64_t{p.ram_layers} * per_layer);
    p.vram_used = sat_add_u64(vram_aux, total_weights - offloaded_bytes);
  }

  uint64_t ram_p = sat_add_u64(hw.host_runtime_bytes, uint64_t{p.ram_layers} * per_layer);
  ram_p = sat_add_u64(ram_p, req.dflash2 == Residency::kPinnedHostRam ? req.dflash2_bytes : 0ULL);
  ram_p = sat_add_u64(ram_p, eff_vision == Residency::kPinnedHostRam ? req.vision_bytes : 0ULL);
  ram_p = sat_add_u64(ram_p, req.lora == Residency::kPinnedHostRam ? req.lora_bytes : 0ULL);
  ram_p = sat_add_u64(ram_p, req.control_vector == Residency::kPinnedHostRam ? req.control_vector_bytes : 0ULL);
  ram_p = sat_add_u64(ram_p, eff_token_embd == Residency::kPinnedHostRam ? p.resolved_token_embd_bytes : 0ULL);
  ram_p = sat_add_u64(ram_p, p.kv_glob_ram_bytes);
  p.ram_pinned = ram_p;

  const bool ram_ok = !req.enforce_zero_ssd || (p.ram_pinned <= hw.ram_total_bytes);
  if (p.vram_used <= usable_vram && ram_ok) {
    p.feasible = true;
    p.vram_margin = usable_vram - p.vram_used;
  }
  return p;
}

// ============================================================================
// Auto-Profile Modes (Chat vs Coder) for RX 7800 XT 16 GiB
// ============================================================================
enum class ProfileMode : uint8_t {
  kChat = 0,   // reasoning_effort=low|medium, Magnitude IQ3_XXS or KLDQ-v4 MCKP-Q3_K_M
  kCoder = 1   // reasoning_effort=high|xhigh, Magnitude IQ3_XXS + DFlash-2 Q4_0 + Coder LoRA
};

struct AutoTuneProfile {
  ProfileMode mode;
  std::string_view default_effort;
  std::string_view alt_effort;
  WeightQuant recommended_quant;
  bool enable_lora;
  bool enable_dflash2;
  bool enable_control_vector;
  KvFormat global_kv_32k;
  KvFormat global_kv_long;
};

[[nodiscard]] constexpr AutoTuneProfile get_auto_tune_profile(ProfileMode mode) noexcept {
  if (mode == ProfileMode::kCoder) {
    return AutoTuneProfile{
        ProfileMode::kCoder,
        "high",
        "xhigh",
        WeightQuant::kMagnitudeIq3Xxs,
        /*enable_lora=*/true,
        /*enable_dflash2=*/true,
        /*enable_control_vector=*/true,
        KvFormat::kQ8_0,
        KvFormat::kQ8_0,
    };
  }
  return AutoTuneProfile{
      ProfileMode::kChat,
      "low",
      "medium",
      WeightQuant::kKldqQ3KM,
      /*enable_lora=*/false,
      /*enable_dflash2=*/false,
      /*enable_control_vector=*/true,
      KvFormat::kQ8_0,
      KvFormat::kQ4_0,
  };
}

// ============================================================================
// Preserved Phase 1 Presets (RX 7800 XT + RTX 3060 sm_86 untouched)
// ============================================================================
[[nodiscard]] constexpr PlanRequest preset_7800xt_iq3s_dflash_128k() noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kIq3S;
  r.context_len = 131072;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = KvFormat::kQ4_1;
  r.dflash2 = Residency::kGpuVram;
  r.dflash2_bytes = 1880000000ULL;
  r.vision = Residency::kDisabled;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_q4k_partial_dflash_128k() noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kQ4_K;
  r.context_len = 131072;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = KvFormat::kQ4_1;
  r.dflash2 = Residency::kGpuVram;
  r.dflash2_bytes = 1880000000ULL;
  r.vision = Residency::kDisabled;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_rtx3060_iq2m_128k() noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kIq2M;
  r.context_len = 131072;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = KvFormat::kQ4_0;
  r.dflash2 = Residency::kDisabled;
  r.vision = Residency::kDisabled;
  return r;
}

// ============================================================================
// Phase 2 & Phase 3 RX 7800 XT 16 GiB Target Stack Presets
// ============================================================================
[[nodiscard]] constexpr PlanRequest preset_7800xt_magnitude_iq3xxs(
    uint32_t context_len = 131072,
    bool enable_dflash2 = true,
    bool enable_lora = true,
    bool enable_control_vector = true,
    bool enable_mmproj_cpu = false) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kMagnitudeIq3Xxs;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  // Magnitude IQ3_XXS (11.29 GB) leaves enough VRAM for full Q8_0 Global KV even at 131K!
  r.global_kv_fmt = (context_len <= 131072U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = enable_dflash2 ? Residency::kGpuVram : Residency::kDisabled;
  r.dflash2_bytes = kDFlash2Q4_0Bytes;
  r.vision = enable_mmproj_cpu ? Residency::kPinnedHostRam : Residency::kDisabled;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.lora = enable_lora ? Residency::kGpuVram : Residency::kDisabled;
  r.lora_bytes = kCoderDistillLoraBytes;
  r.control_vector = enable_control_vector ? Residency::kGpuVram : Residency::kDisabled;
  r.control_vector_bytes = kRefusalControlVecBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_kldq_q3km(
    uint32_t context_len = 32768,
    bool enable_lora = true,
    bool enable_control_vector = true,
    bool enable_mmproj_cpu = false) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kKldqQ3KM;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 32768U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = Residency::kDisabled;
  r.vision = enable_mmproj_cpu ? Residency::kPinnedHostRam : Residency::kDisabled;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.lora = enable_lora ? Residency::kGpuVram : Residency::kDisabled;
  r.lora_bytes = kCoderDistillLoraBytes;
  r.control_vector = enable_control_vector ? Residency::kGpuVram : Residency::kDisabled;
  r.control_vector_bytes = kRefusalControlVecBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_kldq_iq3s_dflash_q40(
    uint32_t context_len = 32768,
    bool enable_lora = true,
    bool enable_control_vector = true) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kKldqIq3S;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 32768U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = Residency::kGpuVram;
  r.dflash2_bytes = kDFlash2Q4_0Bytes;
  r.vision = Residency::kDisabled;
  r.lora = enable_lora ? Residency::kGpuVram : Residency::kDisabled;
  r.lora_bytes = kCoderDistillLoraBytes;
  r.control_vector = enable_control_vector ? Residency::kGpuVram : Residency::kDisabled;
  r.control_vector_bytes = kRefusalControlVecBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_unsloth_ud_q3kxl_mmproj_cpu(
    uint32_t context_len = 32768,
    bool enable_lora = false,
    bool enable_control_vector = false) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kUdQ3KXl;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 32768U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = Residency::kDisabled;
  r.vision = Residency::kPinnedHostRam;  // --no-mmproj-offload -> CPU pinned RAM
  r.vision_bytes = kMmprojQ4KMBytes;
  r.lora = enable_lora ? Residency::kGpuVram : Residency::kDisabled;
  r.lora_bytes = kCoderDistillLoraBytes;
  r.control_vector = enable_control_vector ? Residency::kGpuVram : Residency::kDisabled;
  r.control_vector_bytes = kRefusalControlVecBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest build_7800xt_auto_profile(
    ProfileMode mode,
    uint32_t context_len = 32768,
    bool enable_mmproj_cpu = false) noexcept {
  if (mode == ProfileMode::kCoder) {
    return preset_7800xt_magnitude_iq3xxs(
        context_len, /*dflash2=*/true, /*lora=*/true, /*cv=*/true, enable_mmproj_cpu);
  }
  return preset_7800xt_kldq_q3km(context_len, /*lora=*/false, /*cv=*/true, enable_mmproj_cpu);
}

// Compile-time invariants (Phase 1 + Phase 2 + Phase 3 RX 7800 XT + RTX 3060 preserved)
static_assert(plan_0ssd(kRx7800XtDesktop, PlanRequest{.quant = WeightQuant::kGsqRcoIq3S})
                  .resolved_token_embd_bytes == ModelParams::kEmbedBf16Bytes);
static_assert(plan_0ssd(kRx7800XtDesktop, PlanRequest{.quant = WeightQuant::kMagnitudeIq3Xxs})
                  .resolved_token_embd_bytes == 0);
static_assert(kv_bytes(39, 2048, KvFormat::kFp16) == 81788928ULL,
              "39 SWA layers x 2048 tokens FP16 must equal 78.00 MiB");
static_assert(kv_bytes(39, 2048, KvFormat::kFp16) + kv_bytes(13, 32768, KvFormat::kQ8_0) == 299ULL * kMiB);
static_assert(kv_bytes(39, 2048, KvFormat::kFp16) + kv_bytes(13, 65536, KvFormat::kQ4_0) == 312ULL * kMiB);
static_assert(kv_bytes(39, 2048, KvFormat::kFp16) + kv_bytes(13, 131072, KvFormat::kQ4_0) == 546ULL * kMiB);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_iq3s_dflash_128k()).feasible);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_iq3s_dflash_128k()).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_q4k_partial_dflash_128k()).feasible);
static_assert(plan_0ssd(kRtx3060_12G, preset_rtx3060_iq2m_128k()).feasible);
static_assert(plan_0ssd(kRtx3060_12G, preset_rtx3060_iq2m_128k()).gpu_layers == 52);

// Magnitude IQ3_XXS (11.29 GB): 52/52 GPU + DFlash-2 + LoRA + CV + full Q8_0 131K KV with >1.5 GiB margin!
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_magnitude_iq3xxs(65536)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_magnitude_iq3xxs(131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_magnitude_iq3xxs(131072)).vram_margin >= 1536ULL * kMiB);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_kldq_q3km(32768)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_kldq_q3km(131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_kldq_iq3s_dflash_q40(32768)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_kldq_iq3s_dflash_q40(131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_unsloth_ud_q3kxl_mmproj_cpu(32768)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_unsloth_ud_q3kxl_mmproj_cpu(131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtHeadless, build_7800xt_auto_profile(ProfileMode::kCoder, 131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtHeadless, build_7800xt_auto_profile(ProfileMode::kChat, 131072)).gpu_layers == 52);

// Wave s11p57: ISTA-DASLab GSQ-RCO-IQ3_XXS (9.94 GB GPU + 2.69 GB BF16 token_embd CPU RAM)
// + DFlash-2 Q4_K (1.65 GB GPU) = 11.59 GB GPU weights+drafter, 0-SSD on RX 7800 XT 16 GiB.
[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs(
    uint32_t context_len = 131072,
    bool enable_dflash2 = true,
    bool enable_lora = true,
    bool enable_control_vector = true,
    bool enable_mmproj_cpu = false) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kGsqRcoIq3Xxs;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 131072U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = enable_dflash2 ? Residency::kGpuVram : Residency::kDisabled;
  r.dflash2_bytes = kDFlash2Q4_KBytes;
  r.vision = enable_mmproj_cpu ? Residency::kPinnedHostRam : Residency::kDisabled;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.lora = enable_lora ? Residency::kGpuVram : Residency::kDisabled;
  r.lora_bytes = kCoderDistillLoraBytes;
  r.control_vector = enable_control_vector ? Residency::kGpuVram : Residency::kDisabled;
  r.control_vector_bytes = kRefusalControlVecBytes;
  r.token_embd = Residency::kPinnedHostRam;
  r.token_embd_bytes = ModelParams::kEmbedBf16Bytes;
  return r;
}

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs(131072)).feasible);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs(131072)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs(131072)).ram_pinned >= ModelParams::kEmbedBf16Bytes);

// Wave s11p62: Full-GPU GSQ-RCO presets (BF16 token_embd on GPU + auto/GPU mmproj).
[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_full_gpu(
    uint32_t context_len = 32768,
    bool enable_dflash2 = false,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kGsqRcoIq3Xxs;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 65536U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = enable_dflash2 ? Residency::kGpuVram : Residency::kDisabled;
  r.dflash2_bytes = kDFlash2Q4_0Bytes;
  r.vision = vision;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.token_embd = token_embd;
  r.token_embd_bytes = ModelParams::kEmbedBf16Bytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq2s_full_gpu(
    uint32_t context_len = 32768,
    bool enable_dflash2 = true,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kGsqRcoIq2S;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = (context_len <= 32768U) ? KvFormat::kQ8_0 : KvFormat::kQ4_0;
  r.dflash2 = enable_dflash2 ? Residency::kGpuVram : Residency::kDisabled;
  r.dflash2_bytes = kDFlash2Q4_0Bytes;
  r.vision = vision;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.token_embd = token_embd;
  r.token_embd_bytes = ModelParams::kEmbedBf16Bytes;
  return r;
}

// Compile-time proofs for Wave s11p62 full-GPU GSQ-RCO residency:
// 1. IQ3_XXS + BF16 token_embd + mmproj (no DFlash-2) fits 100% GPU on Desktop 32K Q8.
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, false, Residency::kAuto, Residency::kAuto)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, false, Residency::kAuto, Residency::kAuto)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, false, Residency::kAuto, Residency::kAuto)).resolved_vision == Residency::kGpuVram);
// 2. IQ2_S all-4 (weights + BF16 token_embd + DFlash-2 Q4_0 + mmproj) fits 100% GPU on Headless 32K Q8.
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq2s_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq2s_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq2s_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).resolved_vision == Residency::kGpuVram);
// 3. IQ3_XXS + BF16 token_embd + DFlash-2 Q4_0 + auto mmproj cleanly offloads mmproj to Pinned RAM on Desktop.
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_full_gpu(32768, true, Residency::kAuto, Residency::kAuto)).resolved_vision == Residency::kPinnedHostRam);


// Wave s11p63: Quantized token_embd helpers (Q6_K / Q8_0 / Q4_K / BF16) + All-4-on-GPU presets.
enum class EmbdQuant : uint8_t {
  kBf16 = 0,
  kQ8_0 = 1,
  kQ6_K = 2,
  kQ4_K = 3,
  kIQ3_S = 4
};

[[nodiscard]] constexpr uint64_t embed_bytes(EmbdQuant q) noexcept {
  switch (q) {
    case EmbdQuant::kQ8_0: return ModelParams::kEmbedQ8_0Bytes;
    case EmbdQuant::kQ6_K: return ModelParams::kEmbedQ6KBytes;
    case EmbdQuant::kQ4_K: return ModelParams::kEmbedQ4KBytes;
    case EmbdQuant::kIQ3_S: return ModelParams::kEmbedIq3SBytes;
    case EmbdQuant::kBf16:
    default:               return ModelParams::kEmbedBf16Bytes;
  }
}

[[nodiscard]] inline bool parse_embd_quant(std::string_view sv, EmbdQuant& out) noexcept {
  if (sv == "iq3_s" || sv == "IQ3_S") { out = EmbdQuant::kIQ3_S; return true; }
  if (sv == "bf16" || sv == "BF16") { out = EmbdQuant::kBf16; return true; }
  if (sv == "q8_0" || sv == "Q8_0" || sv == "q8") { out = EmbdQuant::kQ8_0; return true; }
  if (sv == "q6_k" || sv == "Q6_K" || sv == "q6") { out = EmbdQuant::kQ6_K; return true; }
  if (sv == "q4_k" || sv == "Q4_K" || sv == "q4") { out = EmbdQuant::kQ4_K; return true; }
  return false;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(
    uint32_t context_len = 131072,
    KvFormat global_kv_fmt = KvFormat::kK8V4,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r{};
  r.quant = WeightQuant::kGsqRcoIq3Xxs;
  r.context_len = context_len;
  r.swa_kv_fmt = KvFormat::kFp16;
  r.global_kv_fmt = global_kv_fmt;
  r.dflash2 = Residency::kGpuVram;
  r.dflash2_bytes = kDFlash2Q4_0Bytes;
  r.vision = vision;
  r.vision_bytes = kMmprojQ4KMBytes;
  r.token_embd = token_embd;
  r.token_embd_bytes = ModelParams::kEmbedQ6KBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4(
    uint32_t context_len = 131072,
    KvFormat global_kv_fmt = KvFormat::kK8V4,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(context_len, global_kv_fmt, vision, token_embd);
  r.token_embd_bytes = ModelParams::kEmbedQ8_0Bytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4(
    uint32_t context_len = 131072,
    KvFormat global_kv_fmt = KvFormat::kK8V4,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(context_len, global_kv_fmt, vision, token_embd);
  r.token_embd_bytes = ModelParams::kEmbedQ4KBytes;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3s_q6k_embd_all4(
    uint32_t context_len = 65536,
    KvFormat global_kv_fmt = KvFormat::kQ8_0,
    Residency vision = Residency::kAuto,
    Residency token_embd = Residency::kAuto) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(context_len, global_kv_fmt, vision, token_embd);
  r.quant = WeightQuant::kGsqRcoIq3S;
  return r;
}

// Compile-time proofs for Wave s11p63 quantized token_embd all-4-on-GPU residency:
static_assert(ModelParams::kEmbedBf16Bytes == 2689662976ULL);
static_assert(ModelParams::kEmbedQ8_0Bytes == 1428883456ULL);
static_assert(ModelParams::kEmbedQ6KBytes  == 1103182080ULL);
static_assert(ModelParams::kEmbedQ4KBytes  ==  756467712ULL);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(131072, KvFormat::kK8V4)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(131072, KvFormat::kK8V4)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(131072, KvFormat::kK8V4)).resolved_vision == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(131072, KvFormat::kK8V4)).vram_margin == 832410849ULL);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4(131072, KvFormat::kK8V4)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4(131072, KvFormat::kK8V4)).resolved_vision == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4(131072, KvFormat::kK8V4)).vram_margin == 506709473ULL);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4(131072, KvFormat::kK8V4)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4(131072, KvFormat::kK8V4)).resolved_vision == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4(131072, KvFormat::kK8V4)).vram_margin == 1179125217ULL);

static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3s_q6k_embd_all4(65536, KvFormat::kQ8_0)).resolved_token_embd == Residency::kGpuVram);
static_assert(plan_0ssd(kRx7800XtDesktop, preset_7800xt_gsq_rco_iq3s_q6k_embd_all4(65536, KvFormat::kQ8_0)).resolved_vision == Residency::kGpuVram);

// ============================================================================
// Wave s11p64: 512K Cap + Vision RAM Loan + DDR5 Global KV Tiering Presets
// ============================================================================
[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q6k_embd_512k_visloan(
    KvFormat global_kv_fmt = KvFormat::kK8V4) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(
      GlimmerConfig::kMaxContext, global_kv_fmt, Residency::kPinnedHostRam, Residency::kGpuVram);
  r.vision_ram_loan = true;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q4k_embd_512k_all4_headless() noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4(
      GlimmerConfig::kMaxContext, KvFormat::kQ4_0, Residency::kGpuVram, Residency::kGpuVram);
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3xxs_q8_embd_512k_ddr5_kv(
    KvFormat global_kv_fmt = KvFormat::kQ8_0) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4(
      GlimmerConfig::kMaxContext, global_kv_fmt, Residency::kGpuVram, Residency::kGpuVram);
  r.global_kv = Residency::kPinnedHostRam;
  r.max_ram_kv_bytes = 8ULL * kGiB;
  return r;
}

[[nodiscard]] constexpr PlanRequest preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(
    KvFormat global_kv_fmt = KvFormat::kQ8_0) noexcept {
  PlanRequest r = preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4(
      GlimmerConfig::kMaxContext, global_kv_fmt, Residency::kGpuVram, Residency::kGpuVram);
  r.quant = WeightQuant::kGsqRcoIq3S;
  r.token_embd_bytes = ModelParams::kEmbedQ8_0Bytes;
  r.global_kv = Residency::kPinnedHostRam;
  r.max_ram_kv_bytes = 8ULL * kGiB;
  return r;
}

// Compile-time proofs for Wave s11p65 (512K max context + 32 GiB DDR5 RAM safety budget):
inline constexpr uint64_t kHostOsReserveBytes = 6ULL * kGiB;       // conservative Ubuntu desktop reserve
inline constexpr uint64_t kUsablePinnedRam32G = 32ULL * kGiB - kHostOsReserveBytes;  // 26 GiB

static_assert(kRx7800XtDisplay.ram_total_bytes == 32ULL * kGiB);
static_assert(kRx7800XtDesktop.ram_total_bytes == 32ULL * kGiB);
static_assert(kRx7800XtHeadless.ram_total_bytes == 32ULL * kGiB);
static_assert(GlimmerConfig::kMaxContext == 524288U);
static_assert(kRx7800XtDisplay.vram_total_bytes - kRx7800XtDisplay.vram_reserve_bytes == 15360ULL * kMiB);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_512k_visloan(KvFormat::kK8V4)).feasible);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_512k_visloan(KvFormat::kK8V4)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3xxs_q6k_embd_512k_visloan(KvFormat::kK8V4)).ram_pinned <= kUsablePinnedRam32G);
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_512k_all4_headless()).feasible);
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_512k_all4_headless()).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtHeadless, preset_7800xt_gsq_rco_iq3xxs_q4k_embd_512k_all4_headless()).ram_pinned <= kUsablePinnedRam32G);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(KvFormat::kQ8_0)).feasible);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(KvFormat::kQ8_0)).gpu_layers == 52);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(KvFormat::kQ8_0)).resolved_global_kv == Residency::kPinnedHostRam);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(KvFormat::kQ8_0)).ram_pinned <= 32ULL * kGiB);
static_assert(plan_0ssd(kRx7800XtDisplay, preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv(KvFormat::kQ8_0)).ram_pinned + 8ULL * kGiB <= kUsablePinnedRam32G);

}  // namespace strata::glimmer::mem
