#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_moe_scheduler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::nemochonk {

// AMD RX 7800 XT (gfx1101 / RDNA3) 64 MiB Infinity Cache (MALL) hardware constants.
inline constexpr uint64_t kMallTotalBytes = 64ULL * 1024ULL * 1024ULL;          // 67,108,864 B
inline constexpr uint64_t kMallCacheLineBytes = 256ULL;                         // 256 B MALL line
inline constexpr uint64_t kMinSafetyGuardbandBytes = 2ULL * 1024ULL * 1024ULL;  // 2,097,152 B (>= 2 MiB)
inline constexpr uint64_t kDefaultDraftShortlistBytes = 6ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultExpertSlotBytes = 512ULL * 1024ULL;           // 512 KiB quantized hot slice

inline constexpr double kRx7800XtVramBandwidthGBs = 624.0;   // 256-bit GDDR6 @ 19.5 Gbps
inline constexpr double kRx7800XtMallBandwidthGBs = 2700.0;  // 64 MiB Infinity Cache effective BW

inline constexpr uint32_t kTotalRoutedExpertEntries = kNumMoeLayers * kMoeNumRoutedExperts;  // 28 * 512 = 14,336
inline constexpr uint32_t kMaxHotExpertSlots = 512;

constexpr uint64_t align_up_256(uint64_t bytes) noexcept {
  const uint64_t rem = bytes % kMallCacheLineBytes;
  if (rem == 0ULL) return bytes;
  const uint64_t add = kMallCacheLineBytes - rem;
  if (bytes > std::numeric_limits<uint64_t>::max() - add) {
    return (std::numeric_limits<uint64_t>::max() / kMallCacheLineBytes) * kMallCacheLineBytes;
  }
  return bytes + add;
}

constexpr uint64_t align_down_256(uint64_t bytes) noexcept {
  return (bytes / kMallCacheLineBytes) * kMallCacheLineBytes;
}

constexpr bool is_aligned_256(uint64_t value) noexcept {
  return (value % kMallCacheLineBytes) == 0ULL;
}

enum class MallRegionKind : uint8_t {
  PinnedRecurrentState = 0,
  DraftShortlist = 1,
  HotRoutedExperts = 2,
  SafetyGuardband = 3,
};

struct MallRegionLayout {
  MallRegionKind kind = MallRegionKind::PinnedRecurrentState;
  uint64_t offset_bytes = 0;
  uint64_t capacity_bytes = 0;
  uint64_t used_bytes = 0;
  bool evictable = false;
};

struct MallBudgetConfig {
  uint64_t total_mall_bytes = kMallTotalBytes;
  uint64_t pinned_state_budget_bytes = align_up_256(kGdpTotalStateBytes);
  uint64_t draft_shortlist_budget_bytes = kDefaultDraftShortlistBytes;
  uint64_t safety_guardband_bytes = kMinSafetyGuardbandBytes;
  uint64_t expert_slot_bytes = kDefaultExpertSlotBytes;

  // Decay-weighted EMA + LFU hotness scoring parameters.
  float ema_decay_factor = 0.92f;
  uint32_t decay_interval_activations = 64;
  uint32_t min_activations_to_promote = 2;
  float promotion_hysteresis = 1.05f;
  float lfu_log_weight = 0.25f;

  // If true, immediately pins all 32 GDP layers (up to region capacity) on construction.
  bool pin_all_gdp_layers_on_init = true;
};

struct BandwidthBoostEstimate {
  double mall_hit_rate = 0.0;
  double vram_bandwidth_gbs = kRx7800XtVramBandwidthGBs;
  double mall_bandwidth_gbs = kRx7800XtMallBandwidthGBs;
  double effective_bandwidth_gbs = kRx7800XtVramBandwidthGBs;
  double boost_multiplier = 1.0;
};

struct MallTelemetry {
  uint64_t total_activations = 0;
  uint64_t mall_hits = 0;
  uint64_t mall_misses = 0;
  double hit_rate = 0.0;

  uint64_t pinned_state_resident_bytes = 0;
  uint64_t draft_shortlist_resident_bytes = 0;
  uint64_t hot_experts_resident_bytes = 0;
  uint64_t safety_guardband_bytes = 0;
  uint64_t total_resident_bytes = 0;

  uint32_t resident_expert_count = 0;
  uint32_t max_hot_expert_slots = 0;
  uint64_t promotions = 0;
  uint64_t evictions = 0;

  uint64_t estimated_vram_bytes_saved = 0;
  double estimated_vram_bandwidth_saved_gib = 0.0;
  double effective_bandwidth_boost = 1.0;
};

// Strict 64 MiB (67,108,864 B) Infinity Cache (MALL) residency manager for RX 7800 XT (gfx1101).
// Zero heap allocations on all paths; uses fixed-capacity arrays only.
class Mall64MiBResidencyManager {
 public:
  explicit Mall64MiBResidencyManager(const MallBudgetConfig& cfg = MallBudgetConfig{}) noexcept {
    configure(cfg);
  }

  void configure(const MallBudgetConfig& cfg) noexcept {
    // Enforce hard 64 MiB ceiling and >= 2 MiB guardband invariant.
    const uint64_t raw_total = std::min<uint64_t>(cfg.total_mall_bytes, kMallTotalBytes);
    const uint64_t effective_total =
        std::max<uint64_t>(kMinSafetyGuardbandBytes, align_down_256(raw_total));

    uint64_t guardband = align_up_256(std::max<uint64_t>(cfg.safety_guardband_bytes, kMinSafetyGuardbandBytes));
    if (guardband > effective_total) {
      guardband = effective_total;
    }

    uint64_t remaining = effective_total - guardband;

    const uint64_t pinned_req = align_up_256(cfg.pinned_state_budget_bytes);
    const uint64_t pinned_cap = std::min<uint64_t>(pinned_req, remaining);
    remaining -= pinned_cap;

    const uint64_t draft_req = align_up_256(cfg.draft_shortlist_budget_bytes);
    const uint64_t draft_cap = std::min<uint64_t>(draft_req, remaining);
    remaining -= draft_cap;

    const uint64_t experts_cap = align_down_256(remaining);

    regions_[0] = MallRegionLayout{
        MallRegionKind::PinnedRecurrentState,
        0ULL,
        pinned_cap,
        0ULL,
        false,
    };
    regions_[1] = MallRegionLayout{
        MallRegionKind::DraftShortlist,
        pinned_cap,
        draft_cap,
        0ULL,
        false,
    };
    regions_[2] = MallRegionLayout{
        MallRegionKind::HotRoutedExperts,
        pinned_cap + draft_cap,
        experts_cap,
        0ULL,
        true,
    };
    regions_[3] = MallRegionLayout{
        MallRegionKind::SafetyGuardband,
        pinned_cap + draft_cap + experts_cap,
        guardband,
        guardband,
        false,
    };

    const uint64_t slot_req = std::max<uint64_t>(cfg.expert_slot_bytes, kMallCacheLineBytes);
    expert_slot_bytes_ = align_up_256(slot_req);
    const uint64_t raw_slots = (expert_slot_bytes_ > 0ULL) ? (experts_cap / expert_slot_bytes_) : 0ULL;
    max_hot_expert_slots_ = static_cast<uint32_t>(
        std::min<uint64_t>(raw_slots, static_cast<uint64_t>(kMaxHotExpertSlots)));

    ema_decay_factor_ = (std::isfinite(cfg.ema_decay_factor) && cfg.ema_decay_factor > 0.0f &&
                         cfg.ema_decay_factor <= 1.0f)
                            ? cfg.ema_decay_factor
                            : 0.92f;
    decay_interval_ = std::max<uint32_t>(cfg.decay_interval_activations, 1U);
    min_activations_to_promote_ = std::max<uint32_t>(cfg.min_activations_to_promote, 1U);
    promotion_hysteresis_ = (std::isfinite(cfg.promotion_hysteresis) && cfg.promotion_hysteresis >= 1.0f)
                                ? cfg.promotion_hysteresis
                                : 1.05f;
    lfu_log_weight_ = (std::isfinite(cfg.lfu_log_weight) && cfg.lfu_log_weight >= 0.0f)
                          ? cfg.lfu_log_weight
                          : 0.25f;

    reset_dynamic_state();

    if (cfg.pin_all_gdp_layers_on_init) {
      pin_all_gdp_layers();
    }
  }

  void reset_dynamic_state() noexcept {
    ema_score_.fill(0.0f);
    last_epoch_.fill(0ULL);
    last_step_.fill(0ULL);
    lfu_count_.fill(0U);
    resident_slot_.fill(-1);
    touched_flag_.fill(0U);
    active_count_ = 0U;

    for (auto& slot : slots_) {
      slot.occupied = false;
      slot.layer = 0U;
      slot.expert_id = 0U;
      slot.offset_bytes = 0ULL;
    }

    resident_expert_count_ = 0U;
    regions_[2].used_bytes = 0ULL;

    gdp_layer_pinned_.fill(false);
    regions_[0].used_bytes = 0ULL;
    regions_[1].used_bytes = 0ULL;
    draft_shortlist_rows_ = 0U;

    step_ = 0ULL;
    epoch_ = 0ULL;
    total_activations_ = 0ULL;
    mall_hits_ = 0ULL;
    mall_misses_ = 0ULL;
    promotions_ = 0ULL;
    evictions_ = 0ULL;
    estimated_vram_bytes_saved_ = 0ULL;
  }

  // Region 1: Pinned Recurrent State (GDP Householder-3 + Conv1D delay lines; never evicted).
  bool pin_gdp_layer(uint32_t gdp_layer, uint64_t state_bytes = kGdpStateBytesPerLayer) noexcept {
    if (gdp_layer >= kNumGdpLayers) return false;
    if (gdp_layer_pinned_[gdp_layer]) return true;
    const uint64_t aligned = align_up_256(state_bytes);
    if (aligned > regions_[0].capacity_bytes ||
        regions_[0].used_bytes > regions_[0].capacity_bytes - aligned) {
      return false;
    }
    gdp_layer_pinned_[gdp_layer] = true;
    regions_[0].used_bytes += aligned;
    return true;
  }

  uint32_t pin_all_gdp_layers(uint64_t state_bytes_per_layer = kGdpStateBytesPerLayer) noexcept {
    uint32_t pinned = 0U;
    for (uint32_t l = 0; l < kNumGdpLayers; ++l) {
      if (pin_gdp_layer(l, state_bytes_per_layer)) {
        ++pinned;
      }
    }
    return pinned;
  }

  bool is_gdp_layer_pinned(uint32_t gdp_layer) const noexcept {
    return (gdp_layer < kNumGdpLayers) && gdp_layer_pinned_[gdp_layer];
  }

  // Attempts to set pinned recurrent state bytes directly; fails without mutating if over budget.
  bool try_set_pinned_state_bytes(uint64_t bytes) noexcept {
    const uint64_t aligned = align_up_256(bytes);
    if (aligned > regions_[0].capacity_bytes) return false;
    regions_[0].used_bytes = aligned;
    const uint64_t per_layer = align_up_256(kGdpStateBytesPerLayer);
    const uint64_t covered = (per_layer > 0ULL) ? (aligned / per_layer) : 0ULL;
    for (uint32_t l = 0U; l < kNumGdpLayers; ++l) {
      gdp_layer_pinned_[l] = (static_cast<uint64_t>(l) < covered);
    }
    return true;
  }

  // Region 2: FR-Spec / Quantized Draft Shortlist (hot vocabulary rows for MTP draft head).
  bool try_set_draft_shortlist(uint32_t vocab_rows, uint64_t bytes_per_row) noexcept {
    if (vocab_rows == 0U || bytes_per_row == 0ULL) {
      regions_[1].used_bytes = 0ULL;
      draft_shortlist_rows_ = 0U;
      return true;
    }
    const uint64_t rows64 = static_cast<uint64_t>(vocab_rows);
    if (rows64 > std::numeric_limits<uint64_t>::max() / bytes_per_row) {
      return false;
    }
    const uint64_t aligned = align_up_256(rows64 * bytes_per_row);
    if (aligned > regions_[1].capacity_bytes) {
      return false;
    }
    regions_[1].used_bytes = aligned;
    draft_shortlist_rows_ = vocab_rows;
    return true;
  }

  uint32_t draft_shortlist_rows() const noexcept { return draft_shortlist_rows_; }

  // Region 3: Hot Routed MoE Experts — O(1), zero-heap-allocation decode hot path.
  // Returns true if (layer, expert_id) was resident in MALL (hit), false on miss.
  bool record_expert_activation(uint32_t layer, uint16_t expert_id) noexcept {
    if (layer >= kNumMoeLayers || expert_id >= kMoeNumRoutedExperts) {
      return false;
    }

    ++total_activations_;
    ++step_;
    epoch_ = step_ / decay_interval_;

    const uint32_t idx = flat_index(layer, expert_id);
    if (touched_flag_[idx] == 0U) {
      touched_flag_[idx] = 1U;
      if (active_count_ < kTotalRoutedExpertEntries) {
        active_indices_[active_count_++] = static_cast<uint16_t>(idx);
      }
    }

    apply_lazy_decay(idx);
    ema_score_[idx] += 1.0f;
    last_step_[idx] = step_;
    if (lfu_count_[idx] < std::numeric_limits<uint16_t>::max()) {
      ++lfu_count_[idx];
    }

    if (resident_slot_[idx] >= 0) {
      ++mall_hits_;
      estimated_vram_bytes_saved_ += expert_slot_bytes_;
      return true;
    }

    ++mall_misses_;
    return false;
  }

  // Evaluates active non-resident candidates against current MALL residents using
  // decay-weighted EMA + log-LFU hotness scoring, promoting hot experts and
  // deterministically evicting cold experts. Zero heap allocations.
  // Returns the number of promotions performed in this pass.
  uint32_t promote_hot_experts() noexcept {
    if (max_hot_expert_slots_ == 0U || active_count_ == 0U) {
      return 0U;
    }

    uint32_t promoted_this_pass = 0U;

    // 1) Fill any empty slots with the hottest qualifying non-resident candidates.
    while (resident_expert_count_ < max_hot_expert_slots_) {
      const int32_t best_idx = find_hottest_non_resident();
      if (best_idx < 0) break;

      const int32_t free_slot = find_free_slot();
      if (free_slot < 0) break;

      place_in_slot(static_cast<uint32_t>(free_slot), static_cast<uint32_t>(best_idx));
      ++promotions_;
      ++promoted_this_pass;
    }

    // 2) Replace cold resident experts with strictly hotter non-resident candidates (with hysteresis).
    // Bounded by max_hot_expert_slots_ to guarantee deterministic O(slots * active) worst case.
    for (uint32_t iter = 0; iter < max_hot_expert_slots_; ++iter) {
      const int32_t best_cand = find_hottest_non_resident();
      if (best_cand < 0) break;

      const int32_t victim_slot = find_coldest_resident_slot();
      if (victim_slot < 0) break;

      const uint32_t cand_u = static_cast<uint32_t>(best_cand);
      const uint32_t victim_idx = flat_index(slots_[static_cast<uint32_t>(victim_slot)].layer,
                                             slots_[static_cast<uint32_t>(victim_slot)].expert_id);

      const float cand_score = effective_hotness_score(cand_u);
      const float victim_score = effective_hotness_score(victim_idx);

      if (cand_score <= victim_score * promotion_hysteresis_) {
        break;
      }

      // Deterministic eviction of cold expert, reusing its 256-byte aligned MALL slot.
      resident_slot_[victim_idx] = -1;
      slots_[static_cast<uint32_t>(victim_slot)].occupied = false;
      --resident_expert_count_;
      regions_[2].used_bytes = static_cast<uint64_t>(resident_expert_count_) * expert_slot_bytes_;
      ++evictions_;

      place_in_slot(static_cast<uint32_t>(victim_slot), cand_u);
      ++promotions_;
      ++promoted_this_pass;
    }

    return promoted_this_pass;
  }

  bool is_mall_resident(uint32_t layer, uint16_t expert_id) const noexcept {
    if (layer >= kNumMoeLayers || expert_id >= kMoeNumRoutedExperts) {
      return false;
    }
    return resident_slot_[flat_index(layer, expert_id)] >= 0;
  }

  // Returns the 256-byte-aligned MALL offset for a resident expert, or UINT64_MAX if not resident.
  uint64_t expert_mall_offset(uint32_t layer, uint16_t expert_id) const noexcept {
    if (layer >= kNumMoeLayers || expert_id >= kMoeNumRoutedExperts) {
      return std::numeric_limits<uint64_t>::max();
    }
    const int16_t slot = resident_slot_[flat_index(layer, expert_id)];
    if (slot < 0) return std::numeric_limits<uint64_t>::max();
    return slots_[static_cast<uint32_t>(slot)].offset_bytes;
  }

  // Computes effective memory bandwidth boost via harmonic mean (Amdahl's law) over
  // RX 7800 XT GDDR6 (624 GB/s) and 64 MiB Infinity Cache (~2700 GB/s).
  static BandwidthBoostEstimate compute_effective_bandwidth_boost_for_hit_rate(
      double hit_rate,
      double vram_bw_gbs = kRx7800XtVramBandwidthGBs,
      double mall_bw_gbs = kRx7800XtMallBandwidthGBs) noexcept {
    BandwidthBoostEstimate out{};
    const double h = (std::isfinite(hit_rate)) ? std::clamp(hit_rate, 0.0, 1.0) : 0.0;
    const double v_bw = (std::isfinite(vram_bw_gbs) && vram_bw_gbs > 0.0)
                            ? vram_bw_gbs
                            : kRx7800XtVramBandwidthGBs;
    const double m_bw = (std::isfinite(mall_bw_gbs) && mall_bw_gbs > 0.0)
                            ? mall_bw_gbs
                            : kRx7800XtMallBandwidthGBs;

    const double inv_eff = (h / m_bw) + ((1.0 - h) / v_bw);
    const double eff_bw = (inv_eff > 0.0) ? (1.0 / inv_eff) : v_bw;

    out.mall_hit_rate = h;
    out.vram_bandwidth_gbs = v_bw;
    out.mall_bandwidth_gbs = m_bw;
    out.effective_bandwidth_gbs = eff_bw;
    out.boost_multiplier = eff_bw / v_bw;
    return out;
  }

  BandwidthBoostEstimate compute_effective_bandwidth_boost(
      double vram_bw_gbs = kRx7800XtVramBandwidthGBs,
      double mall_bw_gbs = kRx7800XtMallBandwidthGBs) const noexcept {
    return compute_effective_bandwidth_boost_for_hit_rate(hit_rate(), vram_bw_gbs, mall_bw_gbs);
  }

  double hit_rate() const noexcept {
    if (total_activations_ == 0ULL) return 0.0;
    return static_cast<double>(mall_hits_) / static_cast<double>(total_activations_);
  }

  uint64_t total_resident_bytes() const noexcept {
    return regions_[0].used_bytes + regions_[1].used_bytes + regions_[2].used_bytes +
           regions_[3].used_bytes;
  }

  uint64_t total_capacity_bytes() const noexcept {
    return regions_[0].capacity_bytes + regions_[1].capacity_bytes + regions_[2].capacity_bytes +
           regions_[3].capacity_bytes;
  }

  uint64_t expert_slot_bytes() const noexcept { return expert_slot_bytes_; }
  uint32_t max_hot_expert_slots() const noexcept { return max_hot_expert_slots_; }
  uint32_t resident_expert_count() const noexcept { return resident_expert_count_; }

  const std::array<MallRegionLayout, 4>& regions() const noexcept { return regions_; }

  const MallRegionLayout& region(MallRegionKind kind) const noexcept {
    return regions_[static_cast<size_t>(kind)];
  }

  MallTelemetry telemetry() const noexcept {
    MallTelemetry t{};
    t.total_activations = total_activations_;
    t.mall_hits = mall_hits_;
    t.mall_misses = mall_misses_;
    t.hit_rate = hit_rate();

    t.pinned_state_resident_bytes = regions_[0].used_bytes;
    t.draft_shortlist_resident_bytes = regions_[1].used_bytes;
    t.hot_experts_resident_bytes = regions_[2].used_bytes;
    t.safety_guardband_bytes = regions_[3].used_bytes;
    t.total_resident_bytes = total_resident_bytes();

    t.resident_expert_count = resident_expert_count_;
    t.max_hot_expert_slots = max_hot_expert_slots_;
    t.promotions = promotions_;
    t.evictions = evictions_;

    t.estimated_vram_bytes_saved = estimated_vram_bytes_saved_;
    t.estimated_vram_bandwidth_saved_gib =
        static_cast<double>(estimated_vram_bytes_saved_) / (1024.0 * 1024.0 * 1024.0);
    t.effective_bandwidth_boost = compute_effective_bandwidth_boost().boost_multiplier;
    return t;
  }

  // Verifies all structural, alignment, guardband, and residency invariants.
  bool verify_invariants() const noexcept {
    if (total_capacity_bytes() > kMallTotalBytes) return false;
    if (total_resident_bytes() > kMallTotalBytes) return false;
    if (regions_[3].capacity_bytes < kMinSafetyGuardbandBytes) return false;
    if (regions_[3].used_bytes < kMinSafetyGuardbandBytes) return false;

    uint64_t expected_offset = 0ULL;
    for (const auto& r : regions_) {
      if (!is_aligned_256(r.offset_bytes)) return false;
      if (!is_aligned_256(r.capacity_bytes)) return false;
      if (r.offset_bytes != expected_offset) return false;
      if (r.used_bytes > r.capacity_bytes) return false;
      expected_offset += r.capacity_bytes;
    }
    if (expected_offset > kMallTotalBytes) return false;

    if (resident_expert_count_ > max_hot_expert_slots_) return false;
    if (regions_[2].used_bytes !=
        static_cast<uint64_t>(resident_expert_count_) * expert_slot_bytes_) {
      return false;
    }

    uint32_t occupied_slots = 0U;
    for (uint32_t s = 0; s < max_hot_expert_slots_; ++s) {
      if (slots_[s].occupied) {
        ++occupied_slots;
        if (!is_aligned_256(slots_[s].offset_bytes)) return false;
        if (slots_[s].offset_bytes < regions_[2].offset_bytes ||
            slots_[s].offset_bytes + expert_slot_bytes_ >
                regions_[2].offset_bytes + regions_[2].capacity_bytes) {
          return false;
        }
        const uint32_t idx = flat_index(slots_[s].layer, slots_[s].expert_id);
        if (resident_slot_[idx] != static_cast<int16_t>(s)) return false;
      }
    }
    if (occupied_slots != resident_expert_count_) return false;

    return true;
  }

 private:
  struct HotExpertSlot {
    bool occupied = false;
    uint32_t layer = 0U;
    uint16_t expert_id = 0U;
    uint64_t offset_bytes = 0ULL;
  };

  static constexpr uint32_t flat_index(uint32_t layer, uint16_t expert_id) noexcept {
    return layer * kMoeNumRoutedExperts + static_cast<uint32_t>(expert_id);
  }

  static constexpr uint32_t layer_from_flat(uint32_t idx) noexcept {
    return idx / kMoeNumRoutedExperts;
  }

  static constexpr uint16_t expert_from_flat(uint32_t idx) noexcept {
    return static_cast<uint16_t>(idx % kMoeNumRoutedExperts);
  }

  // Fast integer exponentiation for decay^delta without heap or libm overhead on small deltas.
  static float fast_powf(float base, uint32_t exp) noexcept {
    float result = 1.0f;
    float factor = base;
    uint32_t e = exp;
    while (e > 0U) {
      if ((e & 1U) != 0U) {
        result *= factor;
      }
      factor *= factor;
      e >>= 1U;
    }
    return result;
  }

  void apply_lazy_decay(uint32_t idx) noexcept {
    const uint64_t prev = last_epoch_[idx];
    if (prev < epoch_) {
      const uint64_t delta = epoch_ - prev;
      if (delta >= 256ULL) {
        ema_score_[idx] = 0.0f;
      } else {
        ema_score_[idx] *= fast_powf(ema_decay_factor_, static_cast<uint32_t>(delta));
      }
      last_epoch_[idx] = epoch_;
    }
  }

  float effective_hotness_score(uint32_t idx) const noexcept {
    float ema = ema_score_[idx];
    const uint64_t prev = last_epoch_[idx];
    if (prev < epoch_) {
      const uint64_t delta = epoch_ - prev;
      ema = (delta >= 256ULL) ? 0.0f : (ema * fast_powf(ema_decay_factor_, static_cast<uint32_t>(delta)));
    }
    const float lfu_bonus =
        (lfu_log_weight_ > 0.0f && lfu_count_[idx] > 0U)
            ? (lfu_log_weight_ * std::log1p(static_cast<float>(lfu_count_[idx])))
            : 0.0f;
    // Scale LFU bonus gently when EMA has fully decayed so newly hot experts can evict stale ones.
    const float freshness = (ema > 1e-4f) ? 1.0f : 0.05f;
    return ema + lfu_bonus * freshness;
  }

  int32_t find_free_slot() const noexcept {
    for (uint32_t s = 0; s < max_hot_expert_slots_; ++s) {
      if (!slots_[s].occupied) return static_cast<int32_t>(s);
    }
    return -1;
  }

  int32_t find_hottest_non_resident() const noexcept {
    int32_t best_idx = -1;
    float best_score = -1.0f;
    uint64_t best_step = 0ULL;

    for (uint32_t i = 0; i < active_count_; ++i) {
      const uint32_t idx = static_cast<uint32_t>(active_indices_[i]);
      if (resident_slot_[idx] >= 0) continue;
      if (lfu_count_[idx] < min_activations_to_promote_) continue;

      const float score = effective_hotness_score(idx);
      if (score <= 0.0f) continue;

      const uint64_t step = last_step_[idx];
      if (best_idx < 0 || score > best_score ||
          (score == best_score && (step > best_step ||
                                   (step == best_step && idx < static_cast<uint32_t>(best_idx))))) {
        best_idx = static_cast<int32_t>(idx);
        best_score = score;
        best_step = step;
      }
    }
    return best_idx;
  }

  int32_t find_coldest_resident_slot() const noexcept {
    int32_t victim_slot = -1;
    float worst_score = std::numeric_limits<float>::infinity();
    uint64_t worst_step = std::numeric_limits<uint64_t>::max();
    uint32_t worst_idx = 0U;

    for (uint32_t s = 0; s < max_hot_expert_slots_; ++s) {
      if (!slots_[s].occupied) continue;
      const uint32_t idx = flat_index(slots_[s].layer, slots_[s].expert_id);
      const float score = effective_hotness_score(idx);
      const uint64_t step = last_step_[idx];

      if (victim_slot < 0 || score < worst_score ||
          (score == worst_score && (step < worst_step ||
                                    (step == worst_step && idx > worst_idx)))) {
        victim_slot = static_cast<int32_t>(s);
        worst_score = score;
        worst_step = step;
        worst_idx = idx;
      }
    }
    return victim_slot;
  }

  void place_in_slot(uint32_t slot, uint32_t idx) noexcept {
    slots_[slot].occupied = true;
    slots_[slot].layer = layer_from_flat(idx);
    slots_[slot].expert_id = expert_from_flat(idx);
    slots_[slot].offset_bytes = regions_[2].offset_bytes +
                                static_cast<uint64_t>(slot) * expert_slot_bytes_;
    resident_slot_[idx] = static_cast<int16_t>(slot);
    ++resident_expert_count_;
    regions_[2].used_bytes = static_cast<uint64_t>(resident_expert_count_) * expert_slot_bytes_;
  }

  std::array<MallRegionLayout, 4> regions_{};
  uint64_t expert_slot_bytes_ = kDefaultExpertSlotBytes;
  uint32_t max_hot_expert_slots_ = 0U;
  uint32_t resident_expert_count_ = 0U;

  float ema_decay_factor_ = 0.92f;
  uint32_t decay_interval_ = 64U;
  uint32_t min_activations_to_promote_ = 2U;
  float promotion_hysteresis_ = 1.05f;
  float lfu_log_weight_ = 0.25f;

  uint64_t step_ = 0ULL;
  uint64_t epoch_ = 0ULL;
  uint64_t total_activations_ = 0ULL;
  uint64_t mall_hits_ = 0ULL;
  uint64_t mall_misses_ = 0ULL;
  uint64_t promotions_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  uint64_t estimated_vram_bytes_saved_ = 0ULL;

  std::array<bool, kNumGdpLayers> gdp_layer_pinned_{};
  uint32_t draft_shortlist_rows_ = 0U;

  std::array<HotExpertSlot, kMaxHotExpertSlots> slots_{};
  std::array<float, kTotalRoutedExpertEntries> ema_score_{};
  std::array<uint64_t, kTotalRoutedExpertEntries> last_epoch_{};
  std::array<uint64_t, kTotalRoutedExpertEntries> last_step_{};
  std::array<uint16_t, kTotalRoutedExpertEntries> lfu_count_{};
  std::array<int16_t, kTotalRoutedExpertEntries> resident_slot_{};
  std::array<uint8_t, kTotalRoutedExpertEntries> touched_flag_{};
  std::array<uint16_t, kTotalRoutedExpertEntries> active_indices_{};
  uint32_t active_count_ = 0U;
};

}  // namespace strata::nemochonk
