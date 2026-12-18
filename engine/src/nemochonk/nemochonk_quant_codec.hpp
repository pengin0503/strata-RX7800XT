#pragma once

#include "nemochonk_config.hpp"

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
};

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, bool* overflow = nullptr) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return a * b;
}

inline uint64_t checked_add_u64(uint64_t a, uint64_t b, bool* overflow = nullptr) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return a + b;
}

inline constexpr uint64_t ceil_div_u64_safe(uint64_t num, uint64_t den) noexcept {
  return (den == 0ULL) ? 0ULL : ((num / den) + ((num % den) != 0ULL ? 1ULL : 0ULL));
}

// Shared IEEE 754 binary16 / OCP MXFP4 E2M1 / E8M0 scalar codecs (single source of truth).
inline constexpr std::array<float, 16> kSharedMxfp4E2M1Lut = {{
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
}};

inline float decode_e8m0_scale_canonical(uint8_t e8m0) noexcept {
  if (e8m0 == 255U) return 0.0f;
  return std::ldexp(1.0f, static_cast<int>(e8m0) - 127);
}

inline float fp16_bits_to_f32_canonical(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>(h & 0x7C00U) >> 10U;
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);
  if (exp == 0U) {
    if (mant == 0U) return std::bit_cast<float>(sign);
    const float val = std::ldexp(static_cast<float>(mant), -24);
    return (sign != 0U) ? -val : val;
  }
  if (exp == 31U) {
    return (mant == 0U) ? std::bit_cast<float>(sign | 0x7F800000U)
                        : std::numeric_limits<float>::quiet_NaN();
  }
  return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (mant << 13U));
}

inline uint16_t f32_to_fp16_bits_canonical(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  const uint32_t abs_bits = bits & 0x7FFFFFFFU;
  if (abs_bits >= 0x47800000U) {
    return static_cast<uint16_t>(sign | ((abs_bits > 0x7F800000U) ? 0x7E00U : 0x7BFFU));
  }
  if (abs_bits < 0x38800000U) {
    const uint32_t exp = abs_bits >> 23U;
    if (exp < 102U) return static_cast<uint16_t>(sign);
    const uint32_t mant = (abs_bits & 0x007FFFFFU) | 0x00800000U;
    const uint32_t shift = 113U - exp;
    const uint32_t rounded = (mant + (uint32_t{1U} << (shift + 12U))) >> (shift + 13U);
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t exp = ((abs_bits >> 23U) - 112U) << 10U;
  const uint32_t mant = (abs_bits & 0x007FFFFFU) >> 13U;
  const uint32_t rem = abs_bits & 0x00001FFFU;
  uint32_t h = sign | exp | mant;
  if (rem > 0x00001000U || (rem == 0x00001000U && (h & 1U) != 0U)) ++h;
  return static_cast<uint16_t>(h);
}

// Computes packed byte footprint for `num_params` weights in a given QuantFormatSpec.
// Uses exact integer ceiling arithmetic in milli-bits/weight, plus block alignment padding.
inline uint64_t packed_weight_bytes(uint64_t num_params,
                                    const QuantFormatSpec& spec,
                                    bool* overflow = nullptr) {
  if (num_params == 0 || spec.block_size == 0) return 0;
  // Round param count up to whole blocks.
  const uint64_t bs = static_cast<uint64_t>(spec.block_size);
  const uint64_t blocks = (num_params / bs) + ((num_params % bs) != 0 ? 1ULL : 0ULL);
  const uint64_t padded_params = checked_mul_u64(blocks, bs, overflow);

  // Payload bytes from bits_per_weight_x1000: ceil(padded_params * bpw_x1000 / 8000).
  const uint64_t milli_bits = checked_mul_u64(padded_params, spec.bits_per_weight_x1000, overflow);
  if (overflow && *overflow) return std::numeric_limits<uint64_t>::max();
  const uint64_t payload_bytes = (milli_bits / 8000ULL) + ((milli_bits % 8000ULL) != 0 ? 1ULL : 0ULL);
  const uint64_t scale_bytes = checked_mul_u64(blocks, spec.scale_bytes_per_block, overflow);
  if (overflow && *overflow) return std::numeric_limits<uint64_t>::max();

  if (payload_bytes > std::numeric_limits<uint64_t>::max() - scale_bytes) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  uint64_t total = payload_bytes + scale_bytes;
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
    if (spec.name.empty() || spec.block_size == 0 || spec.bits_per_weight_x1000 == 0) {
      return false;
    }
    codecs_[spec.name] = spec;
    return true;
  }

  std::optional<QuantFormatSpec> find(std::string_view name) const {
    auto it = codecs_.find(std::string(name));
    if (it == codecs_.end()) return std::nullopt;
    return it->second;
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
    register_codec({"FP16", 1, 16000, 0, 64, true, true, true});
    register_codec({"MXFP8", 32, 8000, 1, 64, true, true, true});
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
    register_codec({"BlockGTQ_3_0b", 64, 3000, 0, 64, true, true, true});
    register_codec({"BlockGTQ_2_75b", 64, 2750, 0, 64, true, true, true});
    register_codec({"IQ2_M", 256, 2700, 0, 64, true, true, true});
    register_codec({"IQ2_S", 256, 2500, 0, 64, true, true, false});
    register_codec({"IQ2_XS", 256, 2310, 0, 64, true, true, false});
    register_codec({"IQ2_XXS", 256, 2063, 0, 64, true, true, false});
  }

  std::unordered_map<std::string, QuantFormatSpec> codecs_;
};

// Heterogeneous quantization plan: allows keeping trunk & hot experts at higher precision
// while storing cold routed experts in any current or future compact quantization format.
struct HeterogeneousQuantPlan {
  std::string trunk_codec = "Q4_K_M";           // GDP + DSA + Dense + Shared + Embed/LMHead + MTP
  std::string hot_expert_codec = "IQ3_XS";      // VRAM-resident hot routed experts
  std::string cold_expert_codec = "IQ3_XXS";    // DDR5 RAM-resident cold routed experts
  uint32_t hot_experts_per_layer = 32;          // out of 512 routed experts per MoE layer
  uint32_t context_tokens = 131072;             // 128K default (supports up to 1M)
  bool fp8_dsa_kv = true;                       // 5 KiB/tok when true, 10 KiB/tok when FP16
  uint64_t runtime_vram_overhead_bytes = 1280ULL * 1024ULL * 1024ULL; // 1.25 GiB activations/HIP workspaces
  uint64_t runtime_ram_overhead_bytes = 2048ULL * 1024ULL * 1024ULL;  // 2.0 GiB OS/staging buffer headroom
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
  auto trunk_spec = reg.find(plan.trunk_codec);
  auto hot_spec = reg.find(plan.hot_expert_codec);
  auto cold_spec = reg.find(plan.cold_expert_codec);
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
  res.gdp_state_bytes = kGdpTotalStateBytes;

  uint64_t vram_acc = checked_add_u64(res.trunk_bytes, res.hot_expert_bytes, &ovf);
  vram_acc = checked_add_u64(vram_acc, res.dsa_kv_bytes, &ovf);
  vram_acc = checked_add_u64(vram_acc, res.gdp_state_bytes, &ovf);
  res.total_vram_bytes = checked_add_u64(vram_acc, plan.runtime_vram_overhead_bytes, &ovf);
  res.total_ram_bytes = checked_add_u64(res.cold_expert_bytes, plan.runtime_ram_overhead_bytes, &ovf);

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
