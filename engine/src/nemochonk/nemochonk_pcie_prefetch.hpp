#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_moe_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <limits>
#include <memory>
#include <string_view>

namespace strata::nemochonk {

// Hardware & 0-SSD budget constants for RX 7800 XT (16 GiB VRAM) at 128K context.
// Default hot-expert VRAM pool cap: ~1.74 GiB (1,782 MiB = 1,868,562,432 B).
inline constexpr uint64_t kRx7800XtVramTotalBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultVramHotExpertBudgetBytes = 1782ULL * 1024ULL * 1024ULL;

// PCIe Gen4 x16 effective unidirectional H2D DMA bandwidth (~24 GB/s).
inline constexpr double kDefaultPcieGen4x16BandwidthGBps = 24.0;

// Default packed size of one NemoChonk-Nano routed expert in MXFP4 (4.25 bpw, 64B aligned).
// 72.352B routed params / (28 MoE layers * 512 experts) = 5,046,875 params/expert -> ~2.56 MiB.
inline constexpr uint64_t kDefaultExpertBytesMxfp4 = 2681216ULL;

inline constexpr uint32_t kPingPongSlotCount = 2U;
inline constexpr uint32_t kTotalModelRoutedExperts = kNumMoeLayers * kMoeNumRoutedExperts;
inline constexpr uint32_t kInvalidHotPoolIndex = std::numeric_limits<uint32_t>::max();

// Zen 5 (Ryzen 7 9700X) cache-line geometry & non-temporal (NTA) streaming staging hints.
// Staging cold DDR5-5600 routed experts into pinned PCIe Gen4 x16 DMA buffers with PREFETCHNTA
// avoids evicting hot activations and router tables from the 32 MiB L3 cache.
inline constexpr std::size_t kZen5CacheLineBytes = 64U;
inline constexpr std::size_t kZen5NtaPrefetchStrideBytes = 64U;
inline constexpr std::size_t kZen5NtaDefaultLookaheadLines = 8U; // 512 B lookahead on DDR5-5600

inline void prefetch_nta_line(const void* ptr) noexcept {
  if (!ptr) return;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(ptr, 0, 0);
#else
  (void)ptr;
#endif
}

// Issues non-temporal (NTA) prefetch hints across [src, src + min(byte_size, max_bytes_hint))
// at 64-byte Zen 5 cache-line stride. Safe for nullptr, byte_size == 0, sub-cache-line sizes,
// and unaligned pointers/tails. Returns the number of cache-line NTA hints issued.
inline std::size_t prefetch_cold_expert_block_nta(
    const void* src,
    std::size_t byte_size,
    std::size_t max_bytes_hint = 0U) noexcept {
  if (!src || byte_size == 0U) {
    return 0U;
  }
  const std::size_t effective_bytes =
      (max_bytes_hint > 0U && max_bytes_hint < byte_size) ? max_bytes_hint : byte_size;
  const auto* base = static_cast<const uint8_t*>(src);
  std::size_t lines_issued = 0U;
  for (std::size_t offset = 0U; offset < effective_bytes; offset += kZen5NtaPrefetchStrideBytes) {
    prefetch_nta_line(base + offset);
    ++lines_issued;
  }
  return lines_issued;
}

// Stages a cold DDR5-5600 expert block into a pinned PCIe DMA buffer while issuing Zen 5 NTA
// lookahead prefetches to prevent L3 cache thrashing on Ryzen 7 9700X.
// Safe on nullptr, byte_size == 0, unaligned addresses, and arbitrary boundary sizes.
// Returns the number of bytes staged (0 on invalid arguments or zero size).
inline std::size_t stage_cold_expert_block_nta(
    void* dst_pinned_dma,
    const void* src_cold_ddr5,
    std::size_t byte_size,
    std::size_t lookahead_lines = kZen5NtaDefaultLookaheadLines) noexcept {
  if (!dst_pinned_dma || !src_cold_ddr5 || byte_size == 0U) {
    return 0U;
  }
  auto* dst = static_cast<uint8_t*>(dst_pinned_dma);
  const auto* src = static_cast<const uint8_t*>(src_cold_ddr5);
  const std::size_t max_lines = std::numeric_limits<std::size_t>::max() / kZen5NtaPrefetchStrideBytes;
  const std::size_t safe_lines = std::min(lookahead_lines, max_lines);
  const std::size_t lookahead_bytes = std::min(safe_lines * kZen5NtaPrefetchStrideBytes, byte_size);

  if (lookahead_bytes > 0U) {
    (void)prefetch_cold_expert_block_nta(src, byte_size, lookahead_bytes);
  }

  std::size_t offset = 0U;
  while (offset < byte_size) {
    const std::size_t chunk =
        std::min<std::size_t>(kZen5NtaPrefetchStrideBytes, byte_size - offset);
    if (lookahead_bytes > 0U && lookahead_bytes < byte_size &&
        offset < (byte_size - lookahead_bytes)) {
      prefetch_nta_line(src + offset + lookahead_bytes);
    }
    std::memcpy(dst + offset, src + offset, chunk);
    offset += chunk;
  }
  return byte_size;
}

// Strict ping-pong double-buffer slot state machine:
//   IDLE -> PREFETCHING -> READY -> IN_USE -> IDLE
// Optional cancellation from PREFETCHING/READY -> IDLE is permitted only via cancel_prefetch().
enum class PingPongSlotState : uint8_t {
  IDLE = 0,
  PREFETCHING = 1,
  READY = 2,
  IN_USE = 3,
  CLAIMING = 4,
};

inline constexpr bool is_legal_slot_transition(PingPongSlotState from,
                                               PingPongSlotState to,
                                               bool allow_cancel = false) noexcept {
  if (from == PingPongSlotState::IDLE && to == PingPongSlotState::CLAIMING) return true;
  if (from == PingPongSlotState::CLAIMING && to == PingPongSlotState::PREFETCHING) return true;
  if (from == PingPongSlotState::IDLE && to == PingPongSlotState::PREFETCHING) return true;
  if (from == PingPongSlotState::PREFETCHING && to == PingPongSlotState::READY) return true;
  if (from == PingPongSlotState::READY && to == PingPongSlotState::IN_USE) return true;
  if (from == PingPongSlotState::IN_USE && to == PingPongSlotState::IDLE) return true;
  if (allow_cancel &&
      (from == PingPongSlotState::CLAIMING || from == PingPongSlotState::PREFETCHING ||
       from == PingPongSlotState::READY) &&
      to == PingPongSlotState::IDLE) {
    return true;
  }
  return false;
}

// Describes the intervening non-MoE sublayers (GDP, DSA, Dense) immediately preceding
// each of the 28 MoE sublayers in the 72-sublayer hybrid layout.
struct MoeInterLayerWindow {
  uint32_t moe_layer_idx = 0;
  uint32_t sublayer_idx = 0;
  uint32_t preceding_gdp_layers = 0;
  uint32_t preceding_dsa_layers = 0;
  uint32_t preceding_dense_layers = 0;
};

// Zero-allocation compile-time/runtime parser mapping all 28 MoE layers and their
// preceding GDP/DSA/Dense compute windows from kHybridPattern.
inline constexpr std::array<MoeInterLayerWindow, kNumMoeLayers> build_moe_interlayer_windows(
    std::string_view pattern = kHybridPattern) noexcept {
  std::array<MoeInterLayerWindow, kNumMoeLayers> windows{};
  uint32_t moe_idx = 0;
  uint32_t gdp_acc = 0;
  uint32_t dsa_acc = 0;
  uint32_t dense_acc = 0;

  for (uint32_t sub = 0; sub < static_cast<uint32_t>(pattern.size()); ++sub) {
    const char c = pattern[sub];
    if (c == 'M') {
      ++gdp_acc;
    } else if (c == '*') {
      ++dsa_acc;
    } else if (c == '-') {
      ++dense_acc;
    } else if (c == 'E') {
      if (moe_idx < kNumMoeLayers) {
        windows[moe_idx] = MoeInterLayerWindow{
            moe_idx, sub, gdp_acc, dsa_acc, dense_acc};
        ++moe_idx;
      }
      gdp_acc = 0;
      dsa_acc = 0;
      dense_acc = 0;
    }
  }
  return windows;
}

// Zero-heap-allocation hot-path 512-expert Top-10 NORMALIZED_SIGMOID router.
// Matches route_512_top10_normalized_sigmoid() semantics without dynamic allocation.
inline std::array<RoutedExpertPick, kMoeTopK> route_512_top10_noalloc(
    const float* logits,
    const float* load_balance_bias,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale) noexcept {
  std::array<RoutedExpertPick, kMoeTopK> out{};
  if (!logits || num_experts < kMoeTopK || num_experts > kMoeNumRoutedExperts) {
    return out;
  }

  std::array<float, kMoeNumRoutedExperts> sig{};
  std::array<float, kMoeNumRoutedExperts> score{};
  std::array<uint16_t, kMoeNumRoutedExperts> idx{};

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

  auto cmp = [&score](uint16_t a, uint16_t b) noexcept {
    if (score[a] != score[b]) return score[a] > score[b];
    return a < b;
  };
  std::nth_element(idx.begin(),
                   idx.begin() + static_cast<std::ptrdiff_t>(kMoeTopK),
                   idx.begin() + static_cast<std::ptrdiff_t>(num_experts),
                   cmp);
  std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kMoeTopK), cmp);

  float sum_sig = 0.0f;
  for (uint32_t k = 0; k < kMoeTopK; ++k) {
    sum_sig += sig[idx[k]];
  }
  const float inv_sum = (sum_sig > 1e-12f) ? (routed_scale / sum_sig) : 0.0f;

  for (uint32_t k = 0; k < kMoeTopK; ++k) {
    out[k].expert_id = idx[k];
    out[k].weight = sig[idx[k]] * inv_sum;
  }
  return out;
}

struct PciePrefetchConfig {
  // Strict 0-SSD VRAM budget covering BOTH ping-pong staging buffers and hot-expert cache.
  uint64_t vram_budget_bytes = kDefaultVramHotExpertBudgetBytes;
  uint64_t expert_bytes = kDefaultExpertBytesMxfp4;

  uint32_t num_moe_layers = kNumMoeLayers;
  uint32_t num_experts_per_layer = kMoeNumRoutedExperts;
  uint32_t top_k = kMoeTopK;

  // PCIe Gen4 x16 DMA performance model.
  double pcie_bandwidth_gbps = kDefaultPcieGen4x16BandwidthGBps;
  double dma_launch_overhead_us = 4.0;

  // RX 7800 XT single-token decode compute-hiding windows (microseconds).
  double gdp_sublayer_compute_us = 120.0;
  double dsa_sublayer_compute_us = 350.0;
  double dense_sublayer_compute_us = 180.0;
  double moe_shared_expert_compute_us = 90.0;

  // Frequency-decayed LRU parameters.
  float decay_factor = 0.92f;
  uint64_t decay_period_ticks = 64ULL;
  float promote_threshold = 1.5f;
  bool admission_requires_higher_freq = true;

  // Toggle router-logit lookahead prefetching (layer L -> layer L+1).
  bool enable_lookahead_prefetch = true;
};

struct alignas(kZen5CacheLineBytes) PingPongSlot {
  std::atomic<PingPongSlotState> state{PingPongSlotState::IDLE};
  uint32_t target_moe_layer = 0;
  uint32_t expert_count = 0;
  uint64_t dma_bytes = 0;
  double dma_duration_us = 0.0;
  double hide_window_us = 0.0;
  uint64_t sequence_id = 0;
  uint64_t nta_staged_bytes = 0;
  uint64_t nta_prefetched_lines = 0;
  std::array<uint16_t, kMoeTopK> expert_ids{};

  PingPongSlotState load_state() const noexcept {
    return state.load(std::memory_order_acquire);
  }

  bool contains_expert(uint16_t expert_id) const noexcept {
    for (uint32_t i = 0; i < expert_count; ++i) {
      if (expert_ids[i] == expert_id) return true;
    }
    return false;
  }
};

static_assert(alignof(PingPongSlot) == kZen5CacheLineBytes,
              "PingPongSlot must be 64-byte Zen 5 cache-line aligned to prevent false sharing");
static_assert((sizeof(PingPongSlot) % kZen5CacheLineBytes) == 0U,
              "PingPongSlot size must be a multiple of 64 bytes for clean ping-pong array stride");

struct LayerDispatchResult {
  uint32_t moe_layer = 0;
  uint32_t vram_hits = 0;
  uint32_t prefetch_hits = 0;
  uint32_t demand_misses = 0;
  uint64_t prefetch_dma_bytes = 0;
  uint64_t demand_dma_bytes = 0;
  double hidden_dma_us = 0.0;
  double exposed_stall_us = 0.0;
  int32_t acquired_slot = -1;
};

struct PciePrefetchStats {
  uint64_t total_expert_accesses = 0;
  uint64_t vram_cache_hits = 0;
  uint64_t prefetch_hits = 0;
  uint64_t demand_misses = 0;

  uint64_t dma_bytes_transferred = 0;
  uint64_t prefetch_dma_bytes = 0;
  uint64_t demand_dma_bytes = 0;

  double hidden_dma_us = 0.0;
  double exposed_stall_us = 0.0;

  uint64_t promotions = 0;
  uint64_t evictions = 0;
  uint64_t rejected_transitions = 0;
  uint64_t prefetches_scheduled = 0;
  uint64_t prefetches_cancelled = 0;
  uint64_t nta_staged_bytes = 0;
  uint64_t nta_prefetched_lines = 0;

  uint64_t ssd_spill_bytes = 0;
  uint64_t ssd_spill_count = 0;

  uint64_t vram_used_bytes = 0;
  uint64_t vram_peak_bytes = 0;
  uint64_t vram_budget_bytes = 0;

  double vram_hit_rate() const noexcept {
    if (total_expert_accesses == 0) return 0.0;
    return static_cast<double>(vram_cache_hits) / static_cast<double>(total_expert_accesses);
  }

  double effective_hit_rate() const noexcept {
    if (total_expert_accesses == 0) return 0.0;
    return static_cast<double>(vram_cache_hits + prefetch_hits) /
           static_cast<double>(total_expert_accesses);
  }

  double dma_hide_ratio() const noexcept {
    const double total_dma_us = hidden_dma_us + exposed_stall_us;
    if (total_dma_us <= 0.0) return 1.0;
    return hidden_dma_us / total_dma_us;
  }
};

// Header-only async PCIe Gen4 x16 double-buffered (ping-pong) prefetch & frequency-decayed
// LRU hot-expert VRAM cache manager for NemoChonk-Nano-95B-A7B (RX 7800 XT 16 GiB, 0-SSD).
//
// Hot-path allocation guarantee:
//   All metadata tables are allocated once at construction inside a fixed-capacity block.
//   Zero dynamic heap allocations occur during lookahead prefetch, slot transitions,
//   layer dispatch, or frequency-decayed LRU promotion/eviction.
class PciePrefetchEngine {
 public:
  explicit PciePrefetchEngine(const PciePrefetchConfig& cfg = PciePrefetchConfig{})
      : cfg_(sanitize_config(cfg)),
        windows_(build_moe_interlayer_windows(kHybridPattern)),
        storage_(std::make_unique<FixedStorage>()) {
    // Partition vram_budget_bytes strictly between:
    //   1. Ping-pong double-buffered staging slots (2 * staging_experts_per_slot * expert_bytes)
    //   2. Frequency-decayed LRU hot-expert VRAM cache (hot_cache_budget_bytes)
    // Invariant: staging_reserved_bytes_ + hot_count_ * expert_bytes <= vram_budget_bytes ALWAYS.
    const uint64_t max_total_experts_in_vram =
        (cfg_.expert_bytes > 0) ? (cfg_.vram_budget_bytes / cfg_.expert_bytes) : 0ULL;

    // Reserve ping-pong staging slots (up to top_k per slot), leaving room for hot cache
    // whenever possible, and never exceeding vram_budget_bytes.
    uint32_t desired_staging_per_slot = cfg_.top_k;
    while (desired_staging_per_slot > 0 &&
           static_cast<uint64_t>(desired_staging_per_slot) * kPingPongSlotCount >
               max_total_experts_in_vram) {
      --desired_staging_per_slot;
    }
    staging_experts_per_slot_ = desired_staging_per_slot;
    staging_reserved_bytes_ =
        static_cast<uint64_t>(staging_experts_per_slot_) * kPingPongSlotCount * cfg_.expert_bytes;

    const uint64_t hot_cache_budget = cfg_.vram_budget_bytes - staging_reserved_bytes_;
    const uint64_t max_hot_by_budget =
        (cfg_.expert_bytes > 0) ? (hot_cache_budget / cfg_.expert_bytes) : 0ULL;
    const uint64_t total_model_experts =
        static_cast<uint64_t>(cfg_.num_moe_layers) * cfg_.num_experts_per_layer;
    max_hot_experts_ = static_cast<uint32_t>(std::min(max_hot_by_budget, total_model_experts));

    stats_.vram_budget_bytes = cfg_.vram_budget_bytes;
    stats_.vram_used_bytes = staging_reserved_bytes_;
    stats_.vram_peak_bytes = staging_reserved_bytes_;

    reset_metadata();
  }

  PciePrefetchEngine(const PciePrefetchEngine&) = delete;
  PciePrefetchEngine& operator=(const PciePrefetchEngine&) = delete;

  const PciePrefetchConfig& config() const noexcept { return cfg_; }
  uint32_t staging_experts_per_slot() const noexcept { return staging_experts_per_slot_; }
  uint64_t staging_reserved_bytes() const noexcept { return staging_reserved_bytes_; }
  uint32_t max_hot_experts() const noexcept { return max_hot_experts_; }
  uint32_t hot_expert_count() const noexcept { return hot_count_; }
  uint64_t vram_budget_bytes() const noexcept { return cfg_.vram_budget_bytes; }
  uint64_t vram_used_bytes() const noexcept {
    return staging_reserved_bytes_ + static_cast<uint64_t>(hot_count_) * cfg_.expert_bytes;
  }

  const PciePrefetchStats& stats() const noexcept { return stats_; }

  PingPongSlotState slot_state(uint32_t slot_idx) const noexcept {
    if (slot_idx >= kPingPongSlotCount) return PingPongSlotState::IDLE;
    return slots_[slot_idx].load_state();
  }

  const PingPongSlot& slot(uint32_t slot_idx) const noexcept {
    assert(slot_idx < kPingPongSlotCount);
    return slots_[slot_idx];
  }

  ExpertResidencyTier tier_of(uint32_t moe_layer, uint16_t expert_id) const noexcept {
    if (!is_valid_expert(moe_layer, expert_id)) return ExpertResidencyTier::RamCold;
    return storage_->experts[flat_index(moe_layer, expert_id)].tier;
  }

  float effective_frequency_of(uint32_t moe_layer, uint16_t expert_id) const noexcept {
    if (!is_valid_expert(moe_layer, expert_id)) return 0.0f;
    return compute_decayed_freq(storage_->experts[flat_index(moe_layer, expert_id)], tick_);
  }

  // Returns the compute-hiding window (microseconds) available from GDP, DSA, Dense,
  // and MoE shared-expert sublayers immediately preceding `moe_layer`.
  double compute_hide_window_us(uint32_t moe_layer) const noexcept {
    if (moe_layer >= kNumMoeLayers) return cfg_.moe_shared_expert_compute_us;
    const MoeInterLayerWindow& w = windows_[moe_layer];
    return static_cast<double>(w.preceding_gdp_layers) * cfg_.gdp_sublayer_compute_us +
           static_cast<double>(w.preceding_dsa_layers) * cfg_.dsa_sublayer_compute_us +
           static_cast<double>(w.preceding_dense_layers) * cfg_.dense_sublayer_compute_us +
           cfg_.moe_shared_expert_compute_us;
  }

  // Estimates PCIe Gen4 x16 H2D DMA duration (microseconds) for `bytes`.
  double estimate_dma_us(uint64_t bytes) const noexcept {
    if (bytes == 0) return 0.0;
    const double bytes_per_us = cfg_.pcie_bandwidth_gbps * 1000.0; // GB/s * 1e9 / 1e6 = 1e3 B/us
    return cfg_.dma_launch_overhead_us + (static_cast<double>(bytes) / bytes_per_us);
  }

  // Strict race-free CAS transition on a ping-pong slot.
  // Rejects any illegal state transition and increments rejected_transitions.
  bool try_transition_slot(uint32_t slot_idx,
                           PingPongSlotState expected,
                           PingPongSlotState desired,
                           bool allow_cancel = false) noexcept {
    if (slot_idx >= kPingPongSlotCount ||
        !is_legal_slot_transition(expected, desired, allow_cancel)) {
      ++stats_.rejected_transitions;
      return false;
    }
    PingPongSlotState exp = expected;
    if (!slots_[slot_idx].state.compare_exchange_strong(
            exp, desired, std::memory_order_acq_rel, std::memory_order_acquire)) {
      ++stats_.rejected_transitions;
      return false;
    }
    return true;
  }

  // Schedules an async PCIe Gen4 x16 lookahead prefetch for `next_moe_layer` into an IDLE
  // ping-pong slot (IDLE -> PREFETCHING). Only cold experts (not in Hot VRAM) are queued
  // for DMA from pinned host DDR5 RAM.
  // Returns the chosen slot index (0 or 1), or -1 if disabled / no IDLE slot available.
  int32_t schedule_lookahead_prefetch(uint32_t next_moe_layer,
                                      const uint16_t* predicted_experts,
                                      uint32_t count,
                                      double custom_hide_window_us = -1.0) noexcept {
    if (!cfg_.enable_lookahead_prefetch || next_moe_layer >= cfg_.num_moe_layers ||
        !predicted_experts || count == 0 || staging_experts_per_slot_ == 0) {
      return -1;
    }

    // Pre-check if any predicted expert is cold before claiming a ping-pong slot.
    bool any_cold = false;
    for (uint32_t i = 0; i < count; ++i) {
      const uint16_t eid = predicted_experts[i];
      if (eid < cfg_.num_experts_per_layer &&
          storage_->experts[flat_index(next_moe_layer, eid)].tier != ExpertResidencyTier::VramHot) {
        any_cold = true;
        break;
      }
    }
    if (!any_cold) {
      return -1;
    }

    // Acquire an IDLE ping-pong slot exclusively via IDLE -> CLAIMING before mutating fields.
    int32_t chosen_slot = -1;
    for (uint32_t attempt = 0; attempt < kPingPongSlotCount; ++attempt) {
      const uint32_t idx = (next_slot_hint_ + attempt) % kPingPongSlotCount;
      PingPongSlotState expected = PingPongSlotState::IDLE;
      if (slots_[idx].state.compare_exchange_strong(
              expected,
              PingPongSlotState::CLAIMING,
              std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        chosen_slot = static_cast<int32_t>(idx);
        next_slot_hint_ = (idx + 1U) % kPingPongSlotCount;
        break;
      }
    }
    if (chosen_slot < 0) {
      return -1;
    }

    PingPongSlot& s = slots_[static_cast<uint32_t>(chosen_slot)];
    s.target_moe_layer = next_moe_layer;
    s.expert_count = 0;
    s.dma_bytes = 0;
    s.nta_staged_bytes = 0;
    s.nta_prefetched_lines = 0;
    s.sequence_id = ++prefetch_seq_;
    s.hide_window_us = (custom_hide_window_us >= 0.0) ? custom_hide_window_us
                                                      : compute_hide_window_us(next_moe_layer);

    const uint32_t limit = std::min(count, staging_experts_per_slot_);
    for (uint32_t i = 0; i < count && s.expert_count < limit; ++i) {
      const uint16_t eid = predicted_experts[i];
      if (eid >= cfg_.num_experts_per_layer) continue;
      if (storage_->experts[flat_index(next_moe_layer, eid)].tier == ExpertResidencyTier::VramHot) {
        continue;
      }
      if (s.contains_expert(eid)) continue;
      s.expert_ids[s.expert_count++] = eid;
      s.dma_bytes += cfg_.expert_bytes;
    }

    if (s.expert_count == 0) {
      s.state.store(PingPongSlotState::IDLE, std::memory_order_release);
      return -1;
    }

    s.dma_duration_us = estimate_dma_us(s.dma_bytes);
    // Publish populated metadata with release semantics (CLAIMING -> PREFETCHING).
    s.state.store(PingPongSlotState::PREFETCHING, std::memory_order_release);
    ++stats_.prefetches_scheduled;
    return chosen_slot;
  }

  // Zero-allocation convenience overload: runs NORMALIZED_SIGMOID Top-10 router on
  // lookahead logits (layer L -> layer L+1) and schedules async prefetch.
  int32_t schedule_lookahead_from_logits(uint32_t next_moe_layer,
                                         const float* router_logits,
                                         const float* load_balance_bias = nullptr,
                                         double custom_hide_window_us = -1.0) noexcept {
    if (!router_logits || next_moe_layer >= cfg_.num_moe_layers) return -1;
    const auto picks = route_512_top10_noalloc(
        router_logits, load_balance_bias, cfg_.num_experts_per_layer, kMoeRoutedScale);
    std::array<uint16_t, kMoeTopK> ids{};
    for (uint32_t k = 0; k < kMoeTopK; ++k) {
      ids[k] = picks[k].expert_id;
    }
    return schedule_lookahead_prefetch(
        next_moe_layer, ids.data(), std::min(cfg_.top_k, kMoeTopK), custom_hide_window_us);
  }

  // Issues Zen 5 NTA streaming prefetch hints for a cold DDR5-5600 expert block bound to
  // an active PREFETCHING ping-pong slot. Zero heap allocation; safe on boundary sizes.
  std::size_t prefetch_slot_cold_expert_nta(uint32_t slot_idx,
                                            const void* src_cold_ddr5,
                                            std::size_t byte_size,
                                            std::size_t max_bytes_hint = 0U) noexcept {
    if (slot_idx >= kPingPongSlotCount ||
        slots_[slot_idx].load_state() != PingPongSlotState::PREFETCHING) {
      return 0U;
    }
    const std::size_t lines = prefetch_cold_expert_block_nta(src_cold_ddr5, byte_size, max_bytes_hint);
    slots_[slot_idx].nta_prefetched_lines += static_cast<uint64_t>(lines);
    stats_.nta_prefetched_lines += static_cast<uint64_t>(lines);
    return lines;
  }

  // Stages a cold DDR5-5600 expert block into a pinned PCIe Gen4 x16 DMA staging buffer
  // for an active PREFETCHING ping-pong slot using Zen 5 NTA lookahead hints.
  std::size_t stage_slot_cold_expert_nta(
      uint32_t slot_idx,
      void* dst_pinned_dma,
      const void* src_cold_ddr5,
      std::size_t byte_size,
      std::size_t lookahead_lines = kZen5NtaDefaultLookaheadLines) noexcept {
    if (slot_idx >= kPingPongSlotCount ||
        slots_[slot_idx].load_state() != PingPongSlotState::PREFETCHING) {
      return 0U;
    }
    const std::size_t staged =
        stage_cold_expert_block_nta(dst_pinned_dma, src_cold_ddr5, byte_size, lookahead_lines);
    if (staged > 0U) {
      const uint64_t lines = static_cast<uint64_t>(
          (staged + kZen5NtaPrefetchStrideBytes - 1U) / kZen5NtaPrefetchStrideBytes);
      slots_[slot_idx].nta_staged_bytes += static_cast<uint64_t>(staged);
      slots_[slot_idx].nta_prefetched_lines += lines;
      stats_.nta_staged_bytes += static_cast<uint64_t>(staged);
      stats_.nta_prefetched_lines += lines;
    }
    return staged;
  }

  // Marks async DMA transfer finished on `slot_idx` (PREFETCHING -> READY).
  bool complete_prefetch_slot(uint32_t slot_idx) noexcept {
    return try_transition_slot(
        slot_idx, PingPongSlotState::PREFETCHING, PingPongSlotState::READY, false);
  }

  // Cancels an unused prefetch slot (PREFETCHING or READY -> IDLE).
  bool cancel_prefetch_slot(uint32_t slot_idx) noexcept {
    if (slot_idx >= kPingPongSlotCount) {
      ++stats_.rejected_transitions;
      return false;
    }
    PingPongSlotState cur = slots_[slot_idx].load_state();
    if (cur == PingPongSlotState::PREFETCHING || cur == PingPongSlotState::READY) {
      if (slots_[slot_idx].state.compare_exchange_strong(
              cur, PingPongSlotState::CLAIMING,
              std::memory_order_acq_rel, std::memory_order_acquire)) {
        slots_[slot_idx].expert_count = 0;
        slots_[slot_idx].dma_bytes = 0;
        slots_[slot_idx].dma_duration_us = 0.0;
        slots_[slot_idx].nta_staged_bytes = 0;
        slots_[slot_idx].nta_prefetched_lines = 0;
        slots_[slot_idx].state.store(PingPongSlotState::IDLE, std::memory_order_release);
        ++stats_.prefetches_cancelled;
        return true;
      }
      ++stats_.rejected_transitions;
    } else {
      ++stats_.rejected_transitions;
    }
    return false;
  }

  // Begins MoE layer execution:
  //   1. If `prefetched_slot` matches `moe_layer`, acquires it (READY -> IN_USE; or completes
  //      PREFETCHING -> READY -> IN_USE) and accounts for hidden vs exposed DMA time.
  //   2. Resolves each actual routed expert as VRAM cache hit, prefetch hit, or demand miss.
  //   3. Updates frequency-decayed LRU metadata and performs cap-bounded promotion/eviction.
  //
  // Leaves `result.acquired_slot` in IN_USE so the caller can overlap lookahead prefetching
  // for `moe_layer + 1` into the opposite ping-pong slot before calling `end_moe_layer()`.
  LayerDispatchResult begin_moe_layer(uint32_t moe_layer,
                                      const uint16_t* actual_experts,
                                      uint32_t count,
                                      int32_t prefetched_slot = -1) noexcept {
    LayerDispatchResult res{};
    res.moe_layer = moe_layer;
    res.acquired_slot = -1;
    if (moe_layer >= cfg_.num_moe_layers || !actual_experts || count == 0) {
      return res;
    }

    // Acquire matching prefetch slot into IN_USE if available.
    if (prefetched_slot >= 0 && static_cast<uint32_t>(prefetched_slot) < kPingPongSlotCount) {
      const uint32_t sidx = static_cast<uint32_t>(prefetched_slot);
      PingPongSlot& s = slots_[sidx];
      const PingPongSlotState st = s.load_state();
      if ((st == PingPongSlotState::PREFETCHING || st == PingPongSlotState::READY) &&
          s.target_moe_layer == moe_layer) {
        if (st == PingPongSlotState::PREFETCHING) {
          (void)complete_prefetch_slot(sidx);
        }
        if (try_transition_slot(sidx, PingPongSlotState::READY, PingPongSlotState::IN_USE, false)) {
          res.acquired_slot = prefetched_slot;
          res.prefetch_dma_bytes = s.dma_bytes;
          const double hidden = std::min(s.dma_duration_us, s.hide_window_us);
          const double exposed = std::max(0.0, s.dma_duration_us - s.hide_window_us);
          res.hidden_dma_us += hidden;
          res.exposed_stall_us += exposed;
          stats_.prefetch_dma_bytes += s.dma_bytes;
          stats_.dma_bytes_transferred += s.dma_bytes;
        }
      }
    }

    // Pin active hot experts in this layer during dispatch so none are self-evicted mid-layer.
    const uint32_t bounded_count = std::min(count, kMoeTopK);
    std::array<uint32_t, kMoeTopK> pinned_indices{};
    uint32_t pinned_n = 0;

    for (uint32_t i = 0; i < bounded_count; ++i) {
      const uint16_t eid = actual_experts[i];
      if (eid >= cfg_.num_experts_per_layer) continue;
      const uint32_t fidx = flat_index(moe_layer, eid);
      ExpertMeta& meta = storage_->experts[fidx];
      if (meta.tier == ExpertResidencyTier::VramHot && meta.pinned_refcount < 255U) {
        ++meta.pinned_refcount;
        pinned_indices[pinned_n++] = fidx;
      }
    }

    uint64_t demand_bytes = 0;
    for (uint32_t i = 0; i < bounded_count; ++i) {
      const uint16_t eid = actual_experts[i];
      if (eid >= cfg_.num_experts_per_layer) continue;

      ++tick_;
      ++stats_.total_expert_accesses;

      const uint32_t fidx = flat_index(moe_layer, eid);
      ExpertMeta& meta = storage_->experts[fidx];

      // Update exponentially decayed access frequency in O(1).
      meta.decayed_freq = compute_decayed_freq(meta, tick_) + 1.0f;
      meta.last_tick = tick_;

      if (meta.tier == ExpertResidencyTier::VramHot) {
        ++res.vram_hits;
        ++stats_.vram_cache_hits;
      } else {
        const bool in_prefetch_slot =
            (res.acquired_slot >= 0) &&
            slots_[static_cast<uint32_t>(res.acquired_slot)].contains_expert(eid);
        if (in_prefetch_slot) {
          ++res.prefetch_hits;
          ++stats_.prefetch_hits;
        } else {
          ++res.demand_misses;
          ++stats_.demand_misses;
          demand_bytes += cfg_.expert_bytes;
        }

        // Frequency-decayed LRU promotion into Hot VRAM cache (strictly bounded by cap).
        if (max_hot_experts_ > 0 && meta.decayed_freq >= cfg_.promote_threshold) {
          try_promote_to_vram(fidx);
          // Pin newly promoted expert for the rest of this layer so it cannot be self-evicted.
          if (meta.tier == ExpertResidencyTier::VramHot &&
              meta.pinned_refcount < 255U && pinned_n < kMoeTopK) {
            ++meta.pinned_refcount;
            pinned_indices[pinned_n++] = fidx;
          }
        }
      }
    }

    // Unpin experts pinned for this layer's dispatch.
    for (uint32_t i = 0; i < pinned_n; ++i) {
      ExpertMeta& meta = storage_->experts[pinned_indices[i]];
      if (meta.pinned_refcount > 0) {
        --meta.pinned_refcount;
      }
    }

    // Account for synchronous demand-miss PCIe DMA.
    // Without lookahead prefetch, only the MoE shared-expert compute can overlap demand DMA.
    if (demand_bytes > 0) {
      res.demand_dma_bytes = demand_bytes;
      const double demand_dma_us = estimate_dma_us(demand_bytes);
      const double demand_overlap_budget =
          (res.acquired_slot < 0) ? cfg_.moe_shared_expert_compute_us : 0.0;
      const double demand_hidden = std::min(demand_dma_us, demand_overlap_budget);
      const double demand_exposed = std::max(0.0, demand_dma_us - demand_overlap_budget);
      res.hidden_dma_us += demand_hidden;
      res.exposed_stall_us += demand_exposed;
      stats_.demand_dma_bytes += demand_bytes;
      stats_.dma_bytes_transferred += demand_bytes;
    }

    stats_.hidden_dma_us += res.hidden_dma_us;
    stats_.exposed_stall_us += res.exposed_stall_us;

    const uint64_t used = vram_used_bytes();
    assert(used <= cfg_.vram_budget_bytes);
    stats_.vram_used_bytes = used;
    if (used > stats_.vram_peak_bytes) {
      stats_.vram_peak_bytes = used;
    }
    return res;
  }

  // Releases an IN_USE ping-pong slot back to IDLE (IN_USE -> IDLE).
  bool end_moe_layer(int32_t slot_idx) noexcept {
    if (slot_idx < 0) return true;
    const uint32_t sidx = static_cast<uint32_t>(slot_idx);
    if (sidx >= kPingPongSlotCount) {
      ++stats_.rejected_transitions;
      return false;
    }
    PingPongSlotState expected = PingPongSlotState::IN_USE;
    if (!slots_[sidx].state.compare_exchange_strong(
            expected, PingPongSlotState::CLAIMING,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
      ++stats_.rejected_transitions;
      return false;
    }
    slots_[sidx].expert_count = 0;
    slots_[sidx].dma_bytes = 0;
    slots_[sidx].dma_duration_us = 0.0;
    slots_[sidx].nta_staged_bytes = 0;
    slots_[sidx].nta_prefetched_lines = 0;
    slots_[sidx].state.store(PingPongSlotState::IDLE, std::memory_order_release);
    return true;
  }

  // Strict conservation, budget, and 0-SSD invariant verifier.
  bool verify_invariants() const noexcept {
    const uint64_t used = vram_used_bytes();
    if (used > cfg_.vram_budget_bytes) return false;
    if (stats_.vram_peak_bytes > cfg_.vram_budget_bytes) return false;
    if (hot_count_ > max_hot_experts_) return false;
    if (stats_.ssd_spill_bytes != 0 || stats_.ssd_spill_count != 0) return false;

    const uint32_t total = cfg_.num_moe_layers * cfg_.num_experts_per_layer;
    uint32_t counted_hot = 0;
    for (uint32_t i = 0; i < total; ++i) {
      const ExpertMeta& m = storage_->experts[i];
      if (m.tier == ExpertResidencyTier::VramHot) {
        ++counted_hot;
        if (m.hot_pool_index >= hot_count_) return false;
        if (storage_->hot_pool[m.hot_pool_index] != i) return false;
      } else {
        if (m.hot_pool_index != kInvalidHotPoolIndex) return false;
      }
    }
    return counted_hot == hot_count_;
  }

 private:
  struct ExpertMeta {
    float decayed_freq = 0.0f;
    uint64_t last_tick = 0;
    uint32_t hot_pool_index = kInvalidHotPoolIndex;
    ExpertResidencyTier tier = ExpertResidencyTier::RamCold;
    uint8_t pinned_refcount = 0;
  };

  struct FixedStorage {
    std::array<ExpertMeta, kTotalModelRoutedExperts> experts{};
    std::array<uint32_t, kTotalModelRoutedExperts> hot_pool{};
  };

  static PciePrefetchConfig sanitize_config(PciePrefetchConfig c) noexcept {
    if (c.num_moe_layers == 0 || c.num_moe_layers > kNumMoeLayers) {
      c.num_moe_layers = kNumMoeLayers;
    }
    if (c.num_experts_per_layer == 0 || c.num_experts_per_layer > kMoeNumRoutedExperts) {
      c.num_experts_per_layer = kMoeNumRoutedExperts;
    }
    if (c.top_k == 0 || c.top_k > kMoeTopK) {
      c.top_k = kMoeTopK;
    }
    if (!std::isfinite(c.pcie_bandwidth_gbps) || c.pcie_bandwidth_gbps <= 0.0) {
      c.pcie_bandwidth_gbps = kDefaultPcieGen4x16BandwidthGBps;
    }
    if (!std::isfinite(c.dma_launch_overhead_us) || c.dma_launch_overhead_us < 0.0) {
      c.dma_launch_overhead_us = 0.0;
    }
    if (!std::isfinite(c.decay_factor) || c.decay_factor <= 0.0f || c.decay_factor > 1.0f) {
      c.decay_factor = 0.92f;
    }
    if (c.decay_period_ticks == 0) {
      c.decay_period_ticks = 64ULL;
    }
    if (!std::isfinite(c.promote_threshold) || c.promote_threshold < 0.0f) {
      c.promote_threshold = 1.5f;
    }
    return c;
  }

  void reset_metadata() noexcept {
    for (auto& e : storage_->experts) {
      e = ExpertMeta{};
    }
    storage_->hot_pool.fill(0U);
    hot_count_ = 0;
    tick_ = 0;
    prefetch_seq_ = 0;
    next_slot_hint_ = 0;
  }

  bool is_valid_expert(uint32_t moe_layer, uint16_t expert_id) const noexcept {
    return moe_layer < cfg_.num_moe_layers && expert_id < cfg_.num_experts_per_layer;
  }

  uint32_t flat_index(uint32_t moe_layer, uint16_t expert_id) const noexcept {
    return moe_layer * cfg_.num_experts_per_layer + static_cast<uint32_t>(expert_id);
  }

  float compute_decayed_freq(const ExpertMeta& m, uint64_t now_tick) const noexcept {
    if (m.decayed_freq <= 0.0f) return 0.0f;
    if (now_tick <= m.last_tick || cfg_.decay_factor >= 1.0f) return m.decayed_freq;
    const uint64_t delta = now_tick - m.last_tick;
    const float periods =
        static_cast<float>(delta) / static_cast<float>(cfg_.decay_period_ticks);
    return m.decayed_freq * std::pow(cfg_.decay_factor, periods);
  }

  // Promotes `candidate_fidx` from Pinned DDR5 RAM into Hot VRAM cache.
  // Enforces strict VRAM cap and frequency-decayed LRU eviction (never spills to SSD).
  void try_promote_to_vram(uint32_t candidate_fidx) noexcept {
    ExpertMeta& cand = storage_->experts[candidate_fidx];
    if (cand.tier == ExpertResidencyTier::VramHot || max_hot_experts_ == 0) return;

    if (hot_count_ < max_hot_experts_) {
      // Strictly verify budget before committing.
      if (vram_used_bytes() + cfg_.expert_bytes > cfg_.vram_budget_bytes) return;
      const uint32_t pool_idx = hot_count_++;
      storage_->hot_pool[pool_idx] = candidate_fidx;
      cand.hot_pool_index = pool_idx;
      cand.tier = ExpertResidencyTier::VramHot;
      ++stats_.promotions;
      return;
    }

    // Cache full: select unpinned victim with lowest (decayed_freq, last_tick).
    uint32_t victim_pool_idx = kInvalidHotPoolIndex;
    float victim_freq = std::numeric_limits<float>::infinity();
    uint64_t victim_tick = std::numeric_limits<uint64_t>::max();

    for (uint32_t p = 0; p < hot_count_; ++p) {
      const uint32_t fidx = storage_->hot_pool[p];
      const ExpertMeta& m = storage_->experts[fidx];
      if (m.pinned_refcount > 0) continue;
      const float eff = compute_decayed_freq(m, tick_);
      const bool strictly_colder = (eff < victim_freq - 1e-6f);
      const bool tie_older_lru = (std::fabs(eff - victim_freq) <= 1e-6f && m.last_tick < victim_tick);
      if (strictly_colder || tie_older_lru) {
        victim_freq = eff;
        victim_tick = m.last_tick;
        victim_pool_idx = p;
      }
    }

    if (victim_pool_idx == kInvalidHotPoolIndex) {
      // All hot experts are currently pinned in-use; skip promotion to preserve cap.
      return;
    }

    const float cand_freq = compute_decayed_freq(cand, tick_);
    if (cfg_.admission_requires_higher_freq && cand_freq <= victim_freq) {
      return;
    }

    // Evict victim back to pinned DDR5 RAM (0-SSD: never NVMe) and admit candidate in place.
    const uint32_t victim_fidx = storage_->hot_pool[victim_pool_idx];
    ExpertMeta& victim = storage_->experts[victim_fidx];
    victim.tier = ExpertResidencyTier::RamCold;
    victim.hot_pool_index = kInvalidHotPoolIndex;

    storage_->hot_pool[victim_pool_idx] = candidate_fidx;
    cand.hot_pool_index = victim_pool_idx;
    cand.tier = ExpertResidencyTier::VramHot;

    ++stats_.evictions;
    ++stats_.promotions;
  }

  PciePrefetchConfig cfg_{};
  std::array<MoeInterLayerWindow, kNumMoeLayers> windows_{};
  std::unique_ptr<FixedStorage> storage_;

  std::array<PingPongSlot, kPingPongSlotCount> slots_{};
  uint32_t staging_experts_per_slot_ = 0;
  uint64_t staging_reserved_bytes_ = 0;
  uint32_t max_hot_experts_ = 0;
  uint32_t hot_count_ = 0;
  uint64_t tick_ = 0;
  uint64_t prefetch_seq_ = 0;
  uint32_t next_slot_hint_ = 0;
  PciePrefetchStats stats_{};
};

} // namespace strata::nemochonk
