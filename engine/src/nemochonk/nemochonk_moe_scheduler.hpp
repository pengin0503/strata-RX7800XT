#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::nemochonk {

// 512-Expert Top-10 NORMALIZED_SIGMOID Router + Hot-VRAM / Cold-DDR5 0-SSD Tiered Scheduler.
// Avoids the `--n-cpu-moe 28` block-index bug by explicitly mapping all 28 MoE sublayers across
// the 72-sublayer hybrid layout (sublayers 0..71).

struct RoutedExpertPick {
  uint16_t expert_id = 0;
  float weight = 0.0f;
};

// Reference NORMALIZED_SIGMOID router with load-balancing bias and routed_scale=3.16.
// Selection uses (sigmoid(logit) + bias), while output weights normalize sigmoid(logit) over Top-10
// and multiply by routed_scale (matching Mistral 5 Nano router semantics).
inline std::array<RoutedExpertPick, kMoeTopK> route_512_top10_normalized_sigmoid(
    const float* logits,
    const float* load_balance_bias,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale) {
  std::array<RoutedExpertPick, kMoeTopK> out{};
  if (!logits || num_experts < kMoeTopK || num_experts > 65536U) return out;

  std::vector<float> sig(num_experts, 0.0f);
  std::vector<float> score(num_experts, -std::numeric_limits<float>::infinity());
  std::vector<uint16_t> idx(num_experts);

  for (uint32_t i = 0; i < num_experts; ++i) {
    idx[i] = static_cast<uint16_t>(i);
    const float x = std::isfinite(logits[i]) ? logits[i] : -80.0f;
    const float s = (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                                : (std::exp(x) / (1.0f + std::exp(x)));
    const float b = (load_balance_bias && std::isfinite(load_balance_bias[i]))
                        ? load_balance_bias[i]
                        : 0.0f;
    sig[i] = s;
    score[i] = s + b;
  }

  auto cmp = [&score](uint16_t a, uint16_t b) {
    if (score[a] != score[b]) return score[a] > score[b];
    return a < b;
  };
  std::nth_element(idx.begin(), idx.begin() + kMoeTopK, idx.end(), cmp);
  std::sort(idx.begin(), idx.begin() + kMoeTopK, cmp);

  float sum_sig = 0.0f;
  for (uint32_t k = 0; k < kMoeTopK; ++k) sum_sig += sig[idx[k]];
  const float inv_sum = (sum_sig > 1e-12f) ? (routed_scale / sum_sig) : 0.0f;

  for (uint32_t k = 0; k < kMoeTopK; ++k) {
    out[k].expert_id = idx[k];
    out[k].weight = sig[idx[k]] * inv_sum;
  }
  return out;
}

// Squared-ReLU with tanh clamp 16: (clamp_tanh(max(0, x), 16))^2
inline float squared_relu_tanh_clamp16(float x) {
  if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
  const float clamped = kSquaredReluTanhClamp * std::tanh(x / kSquaredReluTanhClamp);
  return clamped * clamped;
}

enum class ExpertResidencyTier : uint8_t {
  VramHot = 0, // Resident in RX 7800 XT 16GB VRAM hot cache
  RamCold = 1, // Resident in 32GB DDR5-5600 RAM (0-SSD: never on NVMe)
};

// Per-MoE-layer 0-SSD Dual-Pool Expert Residency Tracker (Hot VRAM LRU + Cold DDR5 RAM).
// Guarantee: every expert ID in [0, 512) is always in exactly one of {VramHot, RamCold}.
class ZeroSsdExpertTierCache {
 public:
  explicit ZeroSsdExpertTierCache(uint32_t vram_hot_capacity_per_layer, bool decaying_heat = false)
      : decaying_heat_(decaying_heat), capacity_(std::min<uint32_t>(vram_hot_capacity_per_layer, kMoeNumRoutedExperts)) {
    tier_.fill(ExpertResidencyTier::RamCold);
    last_used_.fill(0);
    hit_count_.fill(0);
  }

  uint32_t hot_capacity() const { return capacity_; }
  uint32_t hot_count() const { return hot_count_; }
  uint32_t cold_count() const { return kMoeNumRoutedExperts - hot_count_; }

  ExpertResidencyTier tier_of(uint16_t expert_id) const {
    if (expert_id >= kMoeNumRoutedExperts) return ExpertResidencyTier::RamCold;
    return tier_[expert_id];
  }

  // Record expert access; returns true if VRAM hit, false if served from DDR5 RAM.
  // Promotes frequently accessed experts (accesses >= promote_threshold) into VRAM via LRU eviction.
  bool access(uint16_t expert_id, uint32_t promote_threshold = 2, bool allow_promotion = true) {
    if (expert_id >= kMoeNumRoutedExperts) return false;
    ++tick_;
    // #11874, an epoch-based half-life of 256 selections per layer. Halve
    // every score together so ranking has a common scale; never on the
    // default LRU path. One selection contributes 16 fixed-point units.
    if (decaying_heat_) {
      if ((tick_ & 255U) == 0U) for (auto& h : hit_count_) h /= 2U;
      hit_count_[expert_id] += 16U; // bounded by <8192 under periodic halving
    }
    last_used_[expert_id] = tick_;
    if (!decaying_heat_ && hit_count_[expert_id] < std::numeric_limits<uint32_t>::max()) ++hit_count_[expert_id];

    if (tier_[expert_id] == ExpertResidencyTier::VramHot) {
      ++vram_hits_;
      return true;
    }

    ++ram_hits_;
    if (allow_promotion && capacity_ > 0 && (decaying_heat_ ? hit_count_[expert_id] / 16U : hit_count_[expert_id]) >= promote_threshold) {
      promote_to_vram(expert_id);
    }
    return false;
  }

  uint64_t vram_hits() const { return vram_hits_; }
  uint64_t ram_hits() const { return ram_hits_; }

  // Conservation invariant check: hot + cold == 512 and hot <= capacity.
  bool verify_zero_ssd_conservation() const {
    uint32_t h = 0;
    for (auto t : tier_) {
      if (t == ExpertResidencyTier::VramHot) ++h;
    }
    return (h == hot_count_) && (h <= capacity_) && (hot_count_ + cold_count() == kMoeNumRoutedExperts);
  }

 private:
  void promote_to_vram(uint16_t expert_id) {
    if (tier_[expert_id] == ExpertResidencyTier::VramHot || capacity_ == 0) return;
    if (hot_count_ >= capacity_) {
      // Evict LRU hot expert back to DDR5 RAM (never SSD).
      uint16_t victim = 0;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      bool found = false;
      for (uint16_t i = 0; i < kMoeNumRoutedExperts; ++i) {
        if (tier_[i] == ExpertResidencyTier::VramHot &&
            (!found || (decaying_heat_ && hit_count_[i] != hit_count_[victim]
                         ? hit_count_[i] < hit_count_[victim] : last_used_[i] < oldest))) {
          oldest = last_used_[i];
          victim = i;
          found = true;
        }
      }
      if (found) {
        // Moving a slab over PCIe costs work. Require >1.2*victim heat
        // plus two selections before replacing an already resident expert.
        if (decaying_heat_ && 5U * hit_count_[expert_id] <= 6U * hit_count_[victim] + 160U) return;
        tier_[victim] = ExpertResidencyTier::RamCold;
        --hot_count_;
      }
    }
    tier_[expert_id] = ExpertResidencyTier::VramHot;
    ++hot_count_;
  }

  bool decaying_heat_ = false;
  uint32_t capacity_ = 0;
  uint32_t hot_count_ = 0;
  uint64_t tick_ = 0;
  uint64_t vram_hits_ = 0;
  uint64_t ram_hits_ = 0;
  std::array<ExpertResidencyTier, kMoeNumRoutedExperts> tier_{};
  std::array<uint64_t, kMoeNumRoutedExperts> last_used_{};
  std::array<uint32_t, kMoeNumRoutedExperts> hit_count_{};
};

// Returns the exact sublayer indices (0..71) of all 28 MoE layers so offload rules never miss
// late MoE layers (unlike naive `--n-cpu-moe 28` which only inspects sublayers 0..27).
inline std::vector<uint32_t> extract_all_moe_sublayer_indices(
    std::string_view pattern = kHybridPattern) {
  std::vector<SublayerKind> kinds;
  auto summary = parse_hybrid_pattern(pattern, &kinds);
  std::vector<uint32_t> moe_indices;
  if (!summary.valid) return moe_indices;
  moe_indices.reserve(kNumMoeLayers);
  for (uint32_t i = 0; i < kinds.size(); ++i) {
    if (kinds[i] == SublayerKind::MoeFfn) moe_indices.push_back(i);
  }
  return moe_indices;
}

} // namespace strata::nemochonk
