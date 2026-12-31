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
// Keep only winners in score order. This removes three heap allocations and
// all-expert intermediate writes while preserving tie-breaking and the exact
// float normalization order. A smaller valid top-k uses the same primitive.
inline std::array<RoutedExpertPick, kMoeTopK> route_topk_normalized_sigmoid(
    const float* logits, const float* load_balance_bias, uint32_t num_experts,
    uint32_t top_k, float routed_scale = kMoeRoutedScale) noexcept {
  std::array<RoutedExpertPick, kMoeTopK> out{};
  if (!logits || top_k == 0U || top_k > kMoeTopK || num_experts < top_k ||
      num_experts > 65536U) return out;
  struct Winner { uint16_t id; float sigmoid, score; };
  std::array<Winner, kMoeTopK> best{};
  uint32_t used=0;
  for (uint32_t i=0;i<num_experts;++i) {
    const float x=std::isfinite(logits[i]) ? logits[i] : -80.0f;
    const float e=std::exp(x >= 0.0f ? -x : x);
    const float sig=x >= 0.0f ? 1.0f/(1.0f+e) : e/(1.0f+e);
    const float bias=load_balance_bias && std::isfinite(load_balance_bias[i]) ? load_balance_bias[i] : 0.0f;
    const float score=sig+bias;
    // IDs are visited in increasing order, so a tied candidate never
    // displaces an earlier winner.
    if (used==top_k && score <= best[used-1].score) continue;
    uint32_t pos=used < top_k ? used++ : top_k-1U;
    while (pos && score > best[pos-1U].score) {
      best[pos]=best[pos-1U]; --pos;
    }
    best[pos]={static_cast<uint16_t>(i),sig,score};
  }
  float sum_sig=0.0f;
  for (uint32_t k=0;k<top_k;++k) sum_sig+=best[k].sigmoid;
  const float inv_sum=sum_sig>1e-12f ? routed_scale/sum_sig : 0.0f;
  for (uint32_t k=0;k<top_k;++k) out[k]={best[k].id,best[k].sigmoid*inv_sum};
  return out;
}

inline std::array<RoutedExpertPick, kMoeTopK> route_512_top10_normalized_sigmoid(
    const float* logits,
    const float* load_balance_bias,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale) noexcept {
  return route_topk_normalized_sigmoid(logits,load_balance_bias,num_experts,kMoeTopK,routed_scale);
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
    prev_.fill(kNoExpert);
    next_.fill(kNoExpert);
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
      if (!decaying_heat_) { unlink_hot(expert_id); push_recent(expert_id); }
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
  static constexpr uint16_t kNoExpert=std::numeric_limits<uint16_t>::max();
  void unlink_hot(uint16_t id) noexcept {
    const auto p=prev_[id],n=next_[id];
    if (p!=kNoExpert) next_[p]=n; else oldest_hot_=n;
    if (n!=kNoExpert) prev_[n]=p; else newest_hot_=p;
    prev_[id]=next_[id]=kNoExpert;
  }
  void push_recent(uint16_t id) noexcept {
    prev_[id]=newest_hot_; next_[id]=kNoExpert;
    if (newest_hot_!=kNoExpert) next_[newest_hot_]=id; else oldest_hot_=id;
    newest_hot_=id;
  }
  void promote_to_vram(uint16_t expert_id) {
    if (tier_[expert_id] == ExpertResidencyTier::VramHot || capacity_ == 0) return;
    if (hot_count_ >= capacity_) {
      // Evict LRU hot expert back to DDR5 RAM (never SSD).
      uint16_t victim = 0;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      bool found = false;
      if (!decaying_heat_) {
        victim=oldest_hot_;
        found=victim!=kNoExpert;
      } else {
        for (uint16_t i = 0; i < kMoeNumRoutedExperts; ++i) {
          if (tier_[i] == ExpertResidencyTier::VramHot &&
              (!found || (hit_count_[i] != hit_count_[victim]
                           ? hit_count_[i] < hit_count_[victim] : last_used_[i] < oldest))) {
            oldest = last_used_[i]; victim = i; found = true;
          }
        }
      }
      if (found) {
        // Moving a slab over PCIe costs work. Require >1.2*victim heat
        // plus two selections before replacing an already resident expert.
        if (decaying_heat_ && 5U * hit_count_[expert_id] <= 6U * hit_count_[victim] + 160U) return;
        if (!decaying_heat_) unlink_hot(victim);
        tier_[victim] = ExpertResidencyTier::RamCold;
        --hot_count_;
      }
    }
    tier_[expert_id] = ExpertResidencyTier::VramHot;
    if (!decaying_heat_) push_recent(expert_id);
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
  std::array<uint16_t,kMoeNumRoutedExperts> prev_{},next_{};
  uint16_t oldest_hot_=kNoExpert,newest_hot_=kNoExpert;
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
