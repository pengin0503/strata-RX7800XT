#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_config.hpp"
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../include/strata/common/checked_io.hpp"
#endif
#if __has_include("strata/quant/scalar_codecs.hpp")
#include "strata/quant/scalar_codecs.hpp"
#else
#include "../../include/strata/quant/scalar_codecs.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// GGUF stores whole blocks per row. File type labels such as Q4_K_M and
// rounded bits-per-weight estimates used in residency plans are not wire types.
struct GgmlBlockLayout {
  uint32_t id;
  const char* name;
  uint32_t elements;
  uint32_t bytes;
};

inline constexpr GgmlBlockLayout kGgmlBlockLayouts[] = {
    {0, "F32", 1, 4},         {1, "F16", 1, 2},         {2, "Q4_0", 32, 18},
    {3, "Q4_1", 32, 20},      {6, "Q5_0", 32, 22},      {7, "Q5_1", 32, 24},
    {8, "Q8_0", 32, 34},      {9, "Q8_1", 32, 36},      {10, "Q2_K", 256, 84},
    {11, "Q3_K", 256, 110},   {12, "Q4_K", 256, 144},   {13, "Q5_K", 256, 176},
    {14, "Q6_K", 256, 210},   {15, "Q8_K", 256, 292},   {16, "IQ2_XXS", 256, 66},
    {17, "IQ2_XS", 256, 74},  {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50},
    {20, "IQ4_NL", 32, 18},   {21, "IQ3_S", 256, 110},  {22, "IQ2_S", 256, 82},
    {23, "IQ4_XS", 256, 136}, {24, "I8", 1, 1},         {25, "I16", 1, 2},
    {26, "I32", 1, 4},        {27, "I64", 1, 8},        {28, "F64", 1, 8},
    {29, "IQ1_M", 256, 56},   {30, "BF16", 1, 2},       {39, "MXFP4", 32, 17},
    {40, "NVFP4", 64, 36},     {41, "Q1_0", 128, 18},       {42, "Q2_0", 64, 18},
};

inline constexpr const GgmlBlockLayout* ggml_block_layout(uint32_t id) noexcept {
  for (const auto& layout : kGgmlBlockLayouts)
    if (layout.id == id) return &layout;
  return nullptr;
}
inline constexpr const GgmlBlockLayout* ggml_block_layout(std::string_view name) noexcept {
  for (const auto& layout : kGgmlBlockLayouts)
    if (layout.name == name) return &layout;
  return nullptr;
}

// Physical fixed-block bytes are a different contract from nominal bpw or
// executable-kernel support. row_width==0 is a flat packed wire (tail block
// allowed); nonzero row_width is GGUF where every row must own full blocks.
inline std::optional<uint64_t> fixed_block_wire_bytes(uint32_t block_elements, uint32_t block_bytes,
                                                       uint64_t elements,
                                                       uint64_t row_width = 0) noexcept {
  if (!block_elements || !block_bytes) return std::nullopt;
  if (row_width && (!elements || elements % row_width != 0 || row_width % block_elements != 0))
    return std::nullopt;
  const uint64_t blocks = elements / block_elements + (elements % block_elements != 0);
  uint64_t bytes = 0;
  if (!strata::common::checked_mul_u64(blocks, block_bytes, bytes)) return std::nullopt;
  return bytes;
}

inline std::optional<uint64_t> ggml_tensor_bytes(uint32_t type_id, uint64_t row_width,
                                                 uint64_t num_elements) noexcept {
  const auto* layout = ggml_block_layout(type_id);
  if (!layout || !row_width) return std::nullopt;
  return fixed_block_wire_bytes(layout->elements, layout->bytes, num_elements, row_width);
}

// Quantization-agnostic codec descriptor so future quantization formats (IQ3 variants,
// Block-GTQ, ternary/1.58-bit, dynamic mixed-bpw, NVFP4/MXFP4, custom formats) plug in
// with zero hardcoded engine assumptions.
struct QuantFormatSpec {
  std::string name;
  uint32_t block_size = 32;            // weights per quantization block
  uint32_t bits_per_weight_x1000 = 0;  // fixed-point milli-bits/weight (e.g., 4250 = 4.250 bpw)
  uint32_t scale_bytes_per_block = 0;  // extra metadata bytes per block (included if effective_bpw_x1000 == 0)
  uint32_t alignment_bytes = 32;
  bool supports_rdna3_gpu = true;
  bool supports_zen5_avx512 = true;
  bool reasoning_quality_safe = true;  // false for ultra-low uniform 2-bit quants prone to reasoning loops
  // Zero means planning only/legacy nominal sizing. A custom fixed wire
  // must declare the COMPLETE per-block size, including its scale/metadata.
  uint32_t exact_block_bytes = 0;
};

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, bool* overflow = nullptr) noexcept {
  uint64_t out = 0ULL;
  if (!strata::common::checked_mul_u64(a, b, out)) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return out;
}

inline uint64_t checked_add_u64(uint64_t a, uint64_t b, bool* overflow = nullptr) noexcept {
  uint64_t out = 0ULL;
  if (!strata::common::checked_add_u64(a, b, out)) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return out;
}

inline constexpr uint64_t ceil_div_u64_safe(uint64_t num, uint64_t den) noexcept {
  return (den == 0ULL) ? 0ULL : ((num / den) + ((num % den) != 0ULL ? 1ULL : 0ULL));
}

// Shared IEEE 754 binary16 / OCP MXFP4 E2M1 / E8M0 scalar codecs delegated to strata::quant.
inline constexpr std::array<float, 16> kSharedMxfp4E2M1Lut = {{
    strata::quant::kMxfp4E2M1Lut[0],  strata::quant::kMxfp4E2M1Lut[1],
    strata::quant::kMxfp4E2M1Lut[2],  strata::quant::kMxfp4E2M1Lut[3],
    strata::quant::kMxfp4E2M1Lut[4],  strata::quant::kMxfp4E2M1Lut[5],
    strata::quant::kMxfp4E2M1Lut[6],  strata::quant::kMxfp4E2M1Lut[7],
    strata::quant::kMxfp4E2M1Lut[8],  strata::quant::kMxfp4E2M1Lut[9],
    strata::quant::kMxfp4E2M1Lut[10], strata::quant::kMxfp4E2M1Lut[11],
    strata::quant::kMxfp4E2M1Lut[12], strata::quant::kMxfp4E2M1Lut[13],
    strata::quant::kMxfp4E2M1Lut[14], strata::quant::kMxfp4E2M1Lut[15],
}};

inline float decode_e8m0_scale_canonical(uint8_t e8m0) noexcept {
  return strata::quant::e8m0_to_fp32(e8m0);
}

inline float fp16_bits_to_f32_canonical(uint16_t h) noexcept {
  return strata::quant::fp16_to_fp32(h);
}

inline uint16_t f32_to_fp16_bits_canonical(float f) noexcept {
  return strata::quant::fp32_to_fp16(f);
}

// Computes packed byte footprint for `num_params` weights in a given QuantFormatSpec.
// Fixed-wire descriptors use exact block bytes; planning-only formats retain
// nominal integer ceiling arithmetic. Both include allocation alignment.
inline uint64_t packed_weight_bytes(uint64_t num_params,
                                    const QuantFormatSpec& spec,
                                    bool* overflow = nullptr) {
  if (num_params == 0 || spec.block_size == 0) return 0;
  uint64_t total = 0;
  if (spec.exact_block_bytes != 0U) {
    const auto wire = fixed_block_wire_bytes(spec.block_size, spec.exact_block_bytes, num_params);
    if (!wire) {
      if (overflow) *overflow = true;
      return std::numeric_limits<uint64_t>::max();
    }
    total = *wire;
  } else {
    // Round param count up to whole blocks.
    const uint64_t bs = static_cast<uint64_t>(spec.block_size);
    bool ovf = false;
    const uint64_t blocks = (num_params / bs) + ((num_params % bs) != 0 ? 1ULL : 0ULL);
    const uint64_t padded_params = checked_mul_u64(blocks, bs, &ovf);
    if (ovf) {
      if (overflow) *overflow = true;
      return std::numeric_limits<uint64_t>::max();
    }

    // Payload bytes from bits_per_weight_x1000: ceil(padded_params * bpw_x1000 / 8000).
    const uint64_t milli_bits = checked_mul_u64(padded_params, spec.bits_per_weight_x1000, &ovf);
    if (ovf) {
      if (overflow) *overflow = true;
      return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t payload_bytes = (milli_bits / 8000ULL) + ((milli_bits % 8000ULL) != 0 ? 1ULL : 0ULL);
    const uint64_t scale_bytes = checked_mul_u64(blocks, spec.scale_bytes_per_block, &ovf);
    if (ovf) {
      if (overflow) *overflow = true;
      return std::numeric_limits<uint64_t>::max();
    }

    if (payload_bytes > std::numeric_limits<uint64_t>::max() - scale_bytes) {
      if (overflow) *overflow = true;
      return std::numeric_limits<uint64_t>::max();
    }
    total = payload_bytes + scale_bytes;
  }
  if (spec.alignment_bytes > 1) {
    const uint64_t align = static_cast<uint64_t>(spec.alignment_bytes);
    const uint64_t rem = total % align;
    if (rem != 0) {
      const uint64_t pad = align - rem;
      if (total > std::numeric_limits<uint64_t>::max() - pad) {
        if (overflow) *overflow = true;
        return std::numeric_limits<uint64_t>::max();
      }
      total += pad;
    }
  }
  return total;
}

class QuantCodecRegistry {
 public:
  QuantCodecRegistry() { register_builtins(); }

  bool register_codec(const QuantFormatSpec& spec) {
    if (spec.name.empty() || spec.block_size == 0 || spec.bits_per_weight_x1000 == 0 ||
        spec.alignment_bytes == 0) {
      return false;
    }
    QuantFormatSpec normalized = spec;
    if (const auto* layout = ggml_block_layout(spec.name)) {
      if (spec.block_size != layout->elements ||
          (spec.exact_block_bytes && spec.exact_block_bytes != layout->bytes)) return false;
      normalized.exact_block_bytes = layout->bytes;
    }
    codecs_[spec.name] = std::move(normalized);
    return true;
  }

  const QuantFormatSpec* find_spec(std::string_view name) const {
    auto it = strata::common::find_string(codecs_, name);
    return it == codecs_.end() ? nullptr : &it->second;
  }
  // Existing value-returning API stays available. Internals use the borrowed
  // spec and do not allocate/copy a name for each tensor or layer.
  std::optional<QuantFormatSpec> find(std::string_view name) const {
    const auto* spec = find_spec(name);
    return spec ? std::optional<QuantFormatSpec>(*spec) : std::nullopt;
  }

  std::vector<std::string> list_names() const {
    std::vector<std::string> out;
    out.reserve(codecs_.size());
    for (const auto& kv : codecs_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
  }

 private:
  void register_builtins() {
    // Trunk / high-precision formats
    register_codec({"BF16", 1, 16000, 0, 64, true, true, true});
    register_codec({"FP16", 1, 16000, 0, 64, true, true, true, 2});
    register_codec({"MXFP8", 32, 8000, 1, 64, true, true, true, 33});
    register_codec({"Q8_0", 32, 8000, 2, 64, true, true, true});
    // Native routed-expert format (4-bit codes + 1B E8M0 scale / 32 weights = 4.25 bpw)
    register_codec({"MXFP4", 32, 4000, 1, 64, true, true, true});
    // Sub-4-bit & 0-SSD-friendly quantization formats
    register_codec({"Q4_K_M", 256, 4850, 0, 64, true, true, true});
    register_codec({"BlockGTQ_3_5b", 64, 3500, 0, 64, true, true, true});
    register_codec({"IQ3_M", 256, 3660, 0, 64, true, true, true});
    register_codec({"IQ3_S", 256, 3440, 0, 64, true, true, true});
    register_codec({"IQ3_XS", 256, 3300, 0, 64, true, true, true});
    register_codec({"IQ3_XXS", 256, 3060, 0, 64, true, true, true});
    register_codec({"BlockGTQ_3_0b", 64, 3000, 0, 64, true, true, true, 28});
    register_codec({"BlockGTQ_2_75b", 64, 2750, 0, 64, true, true, true});
    register_codec({"IQ2_M", 256, 2700, 0, 64, true, true, true});
    register_codec({"IQ2_S", 256, 2500, 0, 64, true, true, false});
    register_codec({"IQ2_XS", 256, 2310, 0, 64, true, true, false});
    register_codec({"IQ2_XXS", 256, 2063, 0, 64, true, true, false});

    // Provide planning estimates for the remaining GGML block formats.
    // Recognizing their layout alone does not imply kernel support.
    for (const auto& layout : kGgmlBlockLayouts) {
      if (layout.elements == 1 || codecs_.contains(layout.name)) continue;
      const uint32_t bpw = (layout.bytes * 8000U + layout.elements / 2U) / layout.elements;
      register_codec({layout.name, layout.elements, bpw, 0, 64, false, false, bpw > 2100U});
    }
  }

  strata::common::OwnedStringMap<QuantFormatSpec> codecs_;
};

// Heterogeneous quantization plan: allows keeping trunk & hot experts at higher precision
// while storing cold routed experts in any current or future compact quantization format.
struct HostKvFootprint {
  uint64_t gpu_bytes = 0; // indexer and peak hot slots
  uint64_t ram_bytes = 0; // full page-rounded host KV, independent of expert weights
};

struct HeterogeneousQuantPlan {
  std::string trunk_codec = "Q4_K_M";           // GDP + DSA + Dense + Shared + Embed/LMHead + MTP
  std::string hot_expert_codec = "IQ3_XS";      // VRAM-resident hot routed experts
  std::string cold_expert_codec = "IQ3_XXS";    // DDR5 RAM-resident cold routed experts
  uint32_t hot_experts_per_layer = 32;          // out of 512 routed experts per MoE layer
  uint32_t context_tokens = 131072;             // 128K default (supports up to 1M)
  bool fp8_dsa_kv = true;                       // 5 KiB/tok when true, 10 KiB/tok when FP16
  uint64_t runtime_vram_overhead_bytes = 1280ULL * 1024ULL * 1024ULL; // 1.25 GiB activations/HIP workspaces
  uint64_t runtime_ram_overhead_bytes = 2048ULL * 1024ULL * 1024ULL;  // 2.0 GiB OS/staging buffer headroom
  HostKvFootprint host_kv{};
};

struct ResidencyBudget {
  uint64_t vram_budget_bytes = 14800ULL * 1024ULL * 1024ULL; // RX 7800 XT 16GB usable under ROCm Linux
  uint64_t ram_budget_bytes = 28672ULL * 1024ULL * 1024ULL;  // 32GB DDR5 usable under Linux
};

struct ZeroSsdPlanResult {
  bool valid = false;
  bool fits_vram = false;
  bool fits_ram = false;
  bool zero_ssd_feasible = false;
  bool reasoning_quality_warning = false;
  uint64_t trunk_bytes = 0;
  uint64_t dsa_kv_bytes = 0;
  uint64_t gdp_state_bytes = kGdpTotalStateBytes;
  uint64_t hot_expert_bytes = 0;
  uint64_t cold_expert_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t total_ram_bytes = 0;
  uint64_t ssd_spill_bytes = 0;
  std::string error;
};

inline ZeroSsdPlanResult evaluate_zero_ssd_plan(const QuantCodecRegistry& reg,
                                                const HeterogeneousQuantPlan& plan,
                                                const ResidencyBudget& budget) {
  ZeroSsdPlanResult res{};
  if (plan.hot_experts_per_layer > kMoeNumRoutedExperts) {
    res.error = "hot_experts_per_layer exceeds 512 routed experts";
    return res;
  }
  if (plan.context_tokens > kMaxPositionEmbeddings) {
    res.error = "context_tokens exceeds 1M max position embeddings";
    return res;
  }
  const auto* trunk_spec = reg.find_spec(plan.trunk_codec);
  const auto* hot_spec = reg.find_spec(plan.hot_expert_codec);
  const auto* cold_spec = reg.find_spec(plan.cold_expert_codec);
  if (!trunk_spec || !hot_spec || !cold_spec) {
    res.error = "unknown quantization codec in plan";
    return res;
  }

  bool ovf = false;
  const uint64_t hot_count = plan.hot_experts_per_layer;
  const uint64_t params_per_expert_slot = kRoutedExpertParams / kMoeNumRoutedExperts;
  const uint64_t hot_params = checked_mul_u64(params_per_expert_slot, hot_count, &ovf);
  const uint64_t cold_params = kRoutedExpertParams - hot_params;

  res.trunk_bytes = packed_weight_bytes(kTrunkAndSharedParams, *trunk_spec, &ovf);
  res.hot_expert_bytes = packed_weight_bytes(hot_params, *hot_spec, &ovf);
  res.cold_expert_bytes = packed_weight_bytes(cold_params, *cold_spec, &ovf);

  const uint64_t kv_per_tok = plan.fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL);
  res.dsa_kv_bytes = checked_mul_u64(static_cast<uint64_t>(plan.context_tokens), kv_per_tok, &ovf);
  if (plan.host_kv.ram_bytes) res.dsa_kv_bytes = plan.host_kv.gpu_bytes;
  res.gdp_state_bytes = kGdpTotalStateBytes;

  uint64_t vram_acc = checked_add_u64(res.trunk_bytes, res.hot_expert_bytes, &ovf);
  vram_acc = checked_add_u64(vram_acc, res.dsa_kv_bytes, &ovf);
  vram_acc = checked_add_u64(vram_acc, res.gdp_state_bytes, &ovf);
  res.total_vram_bytes = checked_add_u64(vram_acc, plan.runtime_vram_overhead_bytes, &ovf);
  res.total_ram_bytes = checked_add_u64(res.cold_expert_bytes, plan.runtime_ram_overhead_bytes, &ovf);
  res.total_ram_bytes = checked_add_u64(res.total_ram_bytes, plan.host_kv.ram_bytes, &ovf);

  if (ovf) {
    res.error = "u64 byte arithmetic overflow";
    return res;
  }

  // If VRAM overflows slightly, trunk/hot experts cannot silently spill to SSD; report exact deficit.
  res.fits_vram = (res.total_vram_bytes <= budget.vram_budget_bytes);
  res.fits_ram = (res.total_ram_bytes <= budget.ram_budget_bytes);
  res.zero_ssd_feasible = res.fits_vram && res.fits_ram;
  res.ssd_spill_bytes = checked_add_u64(
      res.fits_vram ? 0ULL : (res.total_vram_bytes - budget.vram_budget_bytes),
      res.fits_ram ? 0ULL : (res.total_ram_bytes - budget.ram_budget_bytes), &ovf);
  if (ovf) {
    res.error = "u64 byte arithmetic overflow";
    return res;
  }
  res.reasoning_quality_warning =
      (!trunk_spec->reasoning_quality_safe || !hot_spec->reasoning_quality_safe ||
       !cold_spec->reasoning_quality_safe);
  res.valid = true;
  return res;
}

} // namespace strata::nemochonk
