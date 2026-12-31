// C++20 verification test suite for NC3-T5:
// Async PCIe Gen4 x16 Pinned-Host-Memory Double-Buffered Hot-Expert Prefetch &
// Frequency-Decayed LRU Promotion Engine for RX 7800 XT (NemoChonk-Nano-95B-A7B).
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_pcie_prefetch.cpp -o /tmp/test_pcie_prefetch && /tmp/test_pcie_prefetch

#include "nemochonk_config.hpp"
#include "nemochonk_moe_scheduler.hpp"
#include "nemochonk_pcie_prefetch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

// Global allocation hook to prove zero dynamic heap allocation on the hot decode path.
namespace {
std::atomic<bool> g_track_hot_allocs{false};
std::atomic<uint64_t> g_hot_alloc_count{0};

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define NEMOCHONK_TEST_NOINLINE __attribute__((noinline))
#else
#define NEMOCHONK_TEST_NOINLINE
#endif

NEMOCHONK_TEST_NOINLINE void* operator new(std::size_t sz) {
  if (g_track_hot_allocs.load(std::memory_order_relaxed)) {
    g_hot_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

NEMOCHONK_TEST_NOINLINE void operator delete(void* p) noexcept {
  std::free(p);
}

NEMOCHONK_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept {
  ::operator delete(p);
}

namespace {

using strata::nemochonk::ExpertResidencyTier;
using strata::nemochonk::LayerDispatchResult;
using strata::nemochonk::PciePrefetchConfig;
using strata::nemochonk::PciePrefetchEngine;
using strata::nemochonk::PingPongSlot;
using strata::nemochonk::PingPongSlotState;
using strata::nemochonk::kZen5CacheLineBytes;
using strata::nemochonk::prefetch_cold_expert_block_nta;
using strata::nemochonk::prefetch_nta_line;
using strata::nemochonk::stage_cold_expert_block_nta;
using strata::nemochonk::build_moe_interlayer_windows;
using strata::nemochonk::kDefaultExpertBytesMxfp4;
using strata::nemochonk::kDefaultPcieGen4x16BandwidthGBps;
using strata::nemochonk::kDefaultVramHotExpertBudgetBytes;
using strata::nemochonk::kHybridPattern;
using strata::nemochonk::kMoeNumRoutedExperts;
using strata::nemochonk::kMoeTopK;
using strata::nemochonk::kNumDsaLayers;
using strata::nemochonk::kNumGdpLayers;
using strata::nemochonk::kNumMoeLayers;
using strata::nemochonk::route_512_top10_noalloc;
using strata::nemochonk::route_512_top10_normalized_sigmoid;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void test_hybrid_windows_and_dma_model() {
  const auto windows = build_moe_interlayer_windows(kHybridPattern);
  uint32_t total_gdp_before_moe = 0;
  uint32_t total_dsa_before_moe = 0;
  for (uint32_t i = 0; i < kNumMoeLayers; ++i) {
    check(windows[i].moe_layer_idx == i, "window moe_layer_idx matches index");
    check(windows[i].sublayer_idx < strata::nemochonk::kNumSublayers,
          "window sublayer_idx within 72-sublayer layout");
    total_gdp_before_moe += windows[i].preceding_gdp_layers;
    total_dsa_before_moe += windows[i].preceding_dsa_layers;
  }
  // Pattern ends with "M-M-" (2 trailing GDP after last MoE), so 30 GDP + 8 DSA precede MoE layers.
  check(total_gdp_before_moe == kNumGdpLayers - 2U, "30 GDP sublayers precede MoE layers");
  check(total_dsa_before_moe == kNumDsaLayers, "all 8 DSA sublayers precede MoE layers");

  PciePrefetchEngine engine;
  check(engine.vram_budget_bytes() == kDefaultVramHotExpertBudgetBytes,
        "default VRAM hot-expert pool cap is ~1.74 GiB (1782 MiB)");
  check(engine.vram_used_bytes() <= engine.vram_budget_bytes(),
        "initial VRAM used within budget");
  check(engine.max_hot_experts() > 600U,
        "1.74 GiB budget holds >600 MXFP4 hot experts plus ping-pong staging");
  check(engine.verify_invariants(), "initial engine invariants hold");

  // Verify PCIe Gen4 x16 ~24 GB/s DMA timing calculation.
  const double dma_1_expert_us = engine.estimate_dma_us(kDefaultExpertBytesMxfp4);
  const double expected_us =
      engine.config().dma_launch_overhead_us +
      static_cast<double>(kDefaultExpertBytesMxfp4) / (kDefaultPcieGen4x16BandwidthGBps * 1000.0);
  check(std::fabs(dma_1_expert_us - expected_us) < 1e-6,
        "PCIe Gen4 x16 DMA timing matches 24 GB/s model");

  // DSA-preceded MoE layer (layer 0 has 3 GDP + 1 DSA + 2 Dense) has larger hide window than
  // single-GDP-preceded MoE layer (layer 1 has 1 GDP).
  check(engine.compute_hide_window_us(0) > engine.compute_hide_window_us(1),
        "DSA-preceded MoE layer has larger compute hide window than GDP-only MoE layer");
}

void test_ping_pong_state_machine_and_race_freedom() {
  PciePrefetchConfig cfg{};
  cfg.vram_budget_bytes = 64ULL * kDefaultExpertBytesMxfp4;
  PciePrefetchEngine engine(cfg);

  check(engine.slot_state(0) == PingPongSlotState::IDLE, "slot 0 starts IDLE");
  check(engine.slot_state(1) == PingPongSlotState::IDLE, "slot 1 starts IDLE");

  // Reject illegal transitions from IDLE.
  check(!engine.try_transition_slot(0, PingPongSlotState::IDLE, PingPongSlotState::READY),
        "reject IDLE -> READY");
  check(!engine.try_transition_slot(0, PingPongSlotState::IDLE, PingPongSlotState::IN_USE),
        "reject IDLE -> IN_USE");
  check(!engine.cancel_prefetch_slot(0), "reject cancel on IDLE slot");
  check(engine.slot_state(0) == PingPongSlotState::IDLE, "slot 0 remains IDLE after rejections");

  // Legal ping-pong lifecycle:
  // Layer 0 prefetched into slot 0 -> READY -> IN_USE;
  // while slot 0 is IN_USE, Layer 1 prefetches into slot 1 -> PREFETCHING -> READY.
  const std::array<uint16_t, kMoeTopK> l0_experts = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::array<uint16_t, kMoeTopK> l1_experts = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};

  const int32_t s0 = engine.schedule_lookahead_prefetch(0, l0_experts.data(), kMoeTopK);
  check(s0 == 0, "first prefetch selects slot 0");
  check(engine.slot_state(0) == PingPongSlotState::PREFETCHING, "slot 0 is PREFETCHING");

  // Reject illegal transitions from PREFETCHING.
  check(!engine.try_transition_slot(0, PingPongSlotState::PREFETCHING, PingPongSlotState::IN_USE),
        "reject PREFETCHING -> IN_USE");
  check(!engine.try_transition_slot(0, PingPongSlotState::PREFETCHING, PingPongSlotState::IDLE, false),
        "reject uncancelled PREFETCHING -> IDLE");

  check(engine.complete_prefetch_slot(0), "slot 0 PREFETCHING -> READY");
  check(engine.slot_state(0) == PingPongSlotState::READY, "slot 0 is READY");

  // Reject illegal transition READY -> PREFETCHING.
  check(!engine.try_transition_slot(0, PingPongSlotState::READY, PingPongSlotState::PREFETCHING),
        "reject READY -> PREFETCHING");

  // Begin Layer 0: slot 0 transitions READY -> IN_USE.
  const LayerDispatchResult r0 = engine.begin_moe_layer(0, l0_experts.data(), kMoeTopK, s0);
  check(r0.acquired_slot == 0, "Layer 0 acquired slot 0");
  check(engine.slot_state(0) == PingPongSlotState::IN_USE, "slot 0 is IN_USE");
  check(r0.prefetch_hits == kMoeTopK && r0.demand_misses == 0,
        "all 10 prefetched cold experts hit in slot 0");

  // While slot 0 is IN_USE, schedule Layer 1 prefetch -> MUST pick slot 1 (ping-pong!).
  const int32_t s1 = engine.schedule_lookahead_prefetch(1, l1_experts.data(), kMoeTopK);
  check(s1 == 1, "overlapping prefetch selects ping-pong partner slot 1");
  check(engine.slot_state(1) == PingPongSlotState::PREFETCHING, "slot 1 is PREFETCHING");

  // While both slots are busy (slot 0 IN_USE, slot 1 PREFETCHING), a 3rd prefetch cannot steal either.
  const int32_t s_none = engine.schedule_lookahead_prefetch(2, l0_experts.data(), kMoeTopK);
  check(s_none == -1, "no slot available while both ping-pong slots are active");

  // Reject illegal transitions on IN_USE slot 0.
  check(!engine.try_transition_slot(0, PingPongSlotState::IN_USE, PingPongSlotState::PREFETCHING),
        "reject IN_USE -> PREFETCHING");
  check(!engine.try_transition_slot(0, PingPongSlotState::IN_USE, PingPongSlotState::READY),
        "reject IN_USE -> READY");
  check(!engine.cancel_prefetch_slot(0), "reject cancel on IN_USE slot");

  // Complete slot 1 DMA and release slot 0.
  check(engine.complete_prefetch_slot(1), "slot 1 PREFETCHING -> READY");
  check(engine.end_moe_layer(r0.acquired_slot), "slot 0 IN_USE -> IDLE");
  check(engine.slot_state(0) == PingPongSlotState::IDLE, "slot 0 returned to IDLE");

  // Execute Layer 1 on slot 1 while prefetching Layer 2 back into slot 0.
  const LayerDispatchResult r1 = engine.begin_moe_layer(1, l1_experts.data(), kMoeTopK, s1);
  check(r1.acquired_slot == 1, "Layer 1 acquired slot 1");
  check(engine.slot_state(1) == PingPongSlotState::IN_USE, "slot 1 is IN_USE");
  const int32_t s2 = engine.schedule_lookahead_prefetch(2, l0_experts.data(), kMoeTopK);
  check(s2 == 0, "ping-pong wraps back to slot 0 while slot 1 is IN_USE");
  check(engine.cancel_prefetch_slot(0), "explicit cancel PREFETCHING -> IDLE succeeds");
  check(engine.slot_state(0) == PingPongSlotState::IDLE, "cancelled slot 0 is IDLE");
  check(engine.end_moe_layer(r1.acquired_slot), "slot 1 IN_USE -> IDLE");
  check(engine.stats().rejected_transitions >= 8ULL, "illegal transitions counted");
  check(engine.verify_invariants(), "invariants hold after ping-pong state machine test");

  // Multi-threaded atomic CAS race test: two threads race to transition slot 0 IDLE -> PREFETCHING.
  std::atomic<int> winners{0};
  std::atomic<bool> start_flag{false};
  auto racer = [&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
    }
    if (engine.try_transition_slot(0, PingPongSlotState::IDLE, PingPongSlotState::PREFETCHING)) {
      winners.fetch_add(1, std::memory_order_relaxed);
    }
  };
  std::thread t1(racer);
  std::thread t2(racer);
  start_flag.store(true, std::memory_order_release);
  t1.join();
  t2.join();
  check(winners.load() == 1, "atomic CAS guarantees exactly one thread wins IDLE -> PREFETCHING");
  check(engine.cancel_prefetch_slot(0), "cleanup raced slot back to IDLE");
}

void test_adversarial_zipf_and_uniform_vram_cap_and_zero_spill() {
  // Tight adversarial VRAM budget: 20 staging experts (2 * 10) + 140 hot experts = 160 experts total.
  // Across 28 layers * 512 experts = 14,336 experts, VRAM can hold <1% of total experts!
  PciePrefetchConfig cfg{};
  cfg.vram_budget_bytes = 160ULL * kDefaultExpertBytesMxfp4;
  cfg.promote_threshold = 1.5f;
  cfg.decay_factor = 0.94f;
  cfg.decay_period_ticks = 128ULL;

  // 1) Adversarial Zipf workload (heavy skew across 512 experts per layer).
  {
    PciePrefetchEngine zipf_engine(cfg);
    check(zipf_engine.max_hot_experts() == 140U, "exact hot expert capacity under tight budget");

    // Precompute Zipf(s=1.25) CDF over 512 experts.
    std::array<double, kMoeNumRoutedExperts> cdf{};
    double sum = 0.0;
    for (uint32_t i = 0; i < kMoeNumRoutedExperts; ++i) {
      sum += 1.0 / std::pow(static_cast<double>(i + 1U), 1.25);
      cdf[i] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (uint32_t token = 0; token < 60; ++token) {
      int32_t pending_slot = -1;
      for (uint32_t layer = 0; layer < kNumMoeLayers; ++layer) {
        std::array<uint16_t, kMoeTopK> picks{};
        uint32_t picked = 0;
        while (picked < kMoeTopK) {
          const double r = u01(rng);
          const auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
          const uint16_t eid = static_cast<uint16_t>(
              std::min<std::ptrdiff_t>(it - cdf.begin(),
                                       static_cast<std::ptrdiff_t>(kMoeNumRoutedExperts - 1U)));
          bool dup = false;
          for (uint32_t j = 0; j < picked; ++j) {
            if (picks[j] == eid) dup = true;
          }
          if (!dup) picks[picked++] = eid;
        }

        const LayerDispatchResult res =
            zipf_engine.begin_moe_layer(layer, picks.data(), kMoeTopK, pending_slot);
        check(zipf_engine.vram_used_bytes() <= cfg.vram_budget_bytes,
              "Zipf: vram_used_bytes <= vram_budget_bytes at every layer");
        check(zipf_engine.end_moe_layer(res.acquired_slot), "Zipf: release slot succeeds");
        pending_slot = -1;
      }
    }

    check(zipf_engine.verify_invariants(), "Zipf: full conservation and budget invariants hold");
    check(zipf_engine.stats().ssd_spill_bytes == 0ULL &&
              zipf_engine.stats().ssd_spill_count == 0ULL,
          "Zipf: strict 0-SSD spill guarantee");
    check(zipf_engine.stats().vram_peak_bytes <= cfg.vram_budget_bytes,
          "Zipf: peak VRAM never exceeded budget");
    check(zipf_engine.stats().vram_hit_rate() > 0.25,
          "Zipf: skewed workload achieves meaningful hot-VRAM hit rate even at <1% capacity");
  }

  // 2) Adversarial Uniform Random workload (worst-case thrashing across all 512 experts).
  {
    PciePrefetchEngine unif_engine(cfg);
    std::mt19937 rng(1337);
    std::uniform_int_distribution<uint16_t> dist(0, static_cast<uint16_t>(kMoeNumRoutedExperts - 1U));

    for (uint32_t token = 0; token < 40; ++token) {
      for (uint32_t layer = 0; layer < kNumMoeLayers; ++layer) {
        std::array<uint16_t, kMoeTopK> picks{};
        for (uint32_t k = 0; k < kMoeTopK; ++k) {
          picks[k] = dist(rng);
        }
        const LayerDispatchResult res = unif_engine.begin_moe_layer(layer, picks.data(), kMoeTopK);
        check(unif_engine.vram_used_bytes() <= cfg.vram_budget_bytes,
              "Uniform: vram_used_bytes <= vram_budget_bytes at every layer");
        check(unif_engine.end_moe_layer(res.acquired_slot), "Uniform: release slot succeeds");
      }
    }

    check(unif_engine.verify_invariants(), "Uniform: full conservation and budget invariants hold");
    check(unif_engine.stats().ssd_spill_bytes == 0ULL &&
              unif_engine.stats().ssd_spill_count == 0ULL,
          "Uniform: strict 0-SSD spill guarantee");
    check(unif_engine.stats().vram_peak_bytes <= cfg.vram_budget_bytes,
          "Uniform: peak VRAM never exceeded budget");
  }

  // 3) Extreme zero-budget and single-expert-budget edge cases.
  {
    PciePrefetchConfig zero_cfg{};
    zero_cfg.vram_budget_bytes = 0ULL;
    PciePrefetchEngine zero_engine(zero_cfg);
    std::array<uint16_t, kMoeTopK> picks = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    check(zero_engine.schedule_lookahead_prefetch(0, picks.data(), kMoeTopK) == -1,
          "zero budget disables staging prefetch cleanly");
    const auto res = zero_engine.begin_moe_layer(0, picks.data(), kMoeTopK);
    check(res.demand_misses == kMoeTopK, "zero budget serves all experts from pinned DDR5 RAM");
    check(zero_engine.vram_used_bytes() == 0ULL, "zero budget keeps vram_used_bytes == 0");
    check(zero_engine.verify_invariants(), "zero budget maintains all invariants");
  }
}

void test_lookahead_prefetch_hit_and_stall_improvement() {
  // Generate deterministic router logits for 28 MoE layers across 12 tokens.
  // Verify route_512_top10_noalloc matches route_512_top10_normalized_sigmoid bit-for-bit.
  constexpr uint32_t kTokens = 12;
  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 1.5f);

  std::vector<std::array<float, kMoeNumRoutedExperts>> all_logits(kTokens * kNumMoeLayers);
  std::array<float, kMoeNumRoutedExperts> bias{};
  for (uint32_t i = 0; i < kMoeNumRoutedExperts; ++i) {
    bias[i] = (i < 16U) ? 0.35f : 0.0f;
  }
  for (auto& vec : all_logits) {
    for (float& x : vec) x = norm(rng);
  }

  // Bit-for-bit parity check on router helper.
  const auto ref_picks =
      route_512_top10_normalized_sigmoid(all_logits[0].data(), bias.data());
  const auto noalloc_picks = route_512_top10_noalloc(all_logits[0].data(), bias.data());
  for (uint32_t k = 0; k < kMoeTopK; ++k) {
    check(ref_picks[k].expert_id == noalloc_picks[k].expert_id,
          "route_512_top10_noalloc expert_id matches reference");
    check(std::fabs(ref_picks[k].weight - noalloc_picks[k].weight) < 1e-6f,
          "route_512_top10_noalloc weight matches reference");
  }

  PciePrefetchConfig base_cfg{};
  base_cfg.vram_budget_bytes = kDefaultVramHotExpertBudgetBytes;

  PciePrefetchConfig no_prefetch_cfg = base_cfg;
  no_prefetch_cfg.enable_lookahead_prefetch = false;

  PciePrefetchConfig prefetch_cfg = base_cfg;
  prefetch_cfg.enable_lookahead_prefetch = true;

  PciePrefetchEngine baseline(no_prefetch_cfg);
  PciePrefetchEngine lookahead(prefetch_cfg);

  for (uint32_t t = 0; t < kTokens; ++t) {
    // Baseline: no lookahead prefetching.
    for (uint32_t l = 0; l < kNumMoeLayers; ++l) {
      const auto& logits = all_logits[t * kNumMoeLayers + l];
      const auto picks = route_512_top10_noalloc(logits.data(), bias.data());
      std::array<uint16_t, kMoeTopK> ids{};
      for (uint32_t k = 0; k < kMoeTopK; ++k) ids[k] = picks[k].expert_id;
      const auto res = baseline.begin_moe_layer(l, ids.data(), kMoeTopK, -1);
      check(baseline.end_moe_layer(res.acquired_slot), "baseline release");
    }

    // Lookahead: prefetch layer 0 before entering MoE 0, then while MoE L is IN_USE
    // prefetch MoE L+1 into the ping-pong partner slot.
    int32_t next_slot = lookahead.schedule_lookahead_from_logits(
        0, all_logits[t * kNumMoeLayers].data(), bias.data());
    for (uint32_t l = 0; l < kNumMoeLayers; ++l) {
      if (next_slot >= 0) {
        check(lookahead.complete_prefetch_slot(static_cast<uint32_t>(next_slot)),
              "complete lookahead DMA before MoE execution");
      }
      const auto& logits = all_logits[t * kNumMoeLayers + l];
      const auto picks = route_512_top10_noalloc(logits.data(), bias.data());
      std::array<uint16_t, kMoeTopK> ids{};
      for (uint32_t k = 0; k < kMoeTopK; ++k) ids[k] = picks[k].expert_id;

      const auto res = lookahead.begin_moe_layer(l, ids.data(), kMoeTopK, next_slot);

      // Overlap prefetch for layer L+1 while layer L's slot is IN_USE!
      int32_t upcoming_slot = -1;
      if (l + 1U < kNumMoeLayers) {
        upcoming_slot = lookahead.schedule_lookahead_from_logits(
            l + 1U, all_logits[t * kNumMoeLayers + (l + 1U)].data(), bias.data());
        if (res.acquired_slot >= 0) {
          check(upcoming_slot != res.acquired_slot,
                "layer L+1 prefetch uses opposite ping-pong slot while layer L is IN_USE");
        }
      }

      check(lookahead.end_moe_layer(res.acquired_slot), "lookahead release slot");
      next_slot = upcoming_slot;
    }
  }

  check(baseline.verify_invariants(), "baseline invariants hold");
  check(lookahead.verify_invariants(), "lookahead invariants hold");

  check(lookahead.stats().prefetch_hits > 0ULL, "lookahead produces prefetch hits");
  check(baseline.stats().prefetch_hits == 0ULL, "baseline has zero prefetch hits");
  check(lookahead.stats().effective_hit_rate() > baseline.stats().effective_hit_rate() + 0.40,
        "lookahead significantly improves effective hit rate (VRAM + prefetch hits)");
  check(lookahead.stats().hidden_dma_us > baseline.stats().hidden_dma_us * 1.5,
        "lookahead hides significantly more PCIe DMA microseconds behind GDP/DSA sublayers");
  check(lookahead.stats().exposed_stall_us < baseline.stats().exposed_stall_us,
        "lookahead reduces exposed PCIe stall microseconds");
}

void test_frequency_decayed_lru_eviction_correctness() {
  // Small cache: 20 staging + 4 hot experts = 24 experts budget.
  PciePrefetchConfig cfg{};
  cfg.vram_budget_bytes = 24ULL * kDefaultExpertBytesMxfp4;
  cfg.num_moe_layers = 1;
  cfg.promote_threshold = 1.5f;
  cfg.decay_factor = 0.5f;
  cfg.decay_period_ticks = 10ULL;
  cfg.admission_requires_higher_freq = true;

  PciePrefetchEngine engine(cfg);
  check(engine.max_hot_experts() == 4U, "hot cache capacity is exactly 4 experts");

  // Warm up experts {0, 1, 2, 3} so all 4 are promoted into Hot VRAM.
  const std::array<uint16_t, 4> phase_a = {0, 1, 2, 3};
  for (int rep = 0; rep < 4; ++rep) {
    (void)engine.begin_moe_layer(0, phase_a.data(), 4);
  }
  for (uint16_t e : phase_a) {
    check(engine.tier_of(0, e) == ExpertResidencyTier::VramHot,
          "phase A expert promoted to VramHot");
  }
  check(engine.hot_expert_count() == 4U, "hot cache full at 4/4");

  // Scan-resistance test: single access to cold experts {100, 101, 102, 103} must NOT evict phase A.
  const std::array<uint16_t, 4> scan_noise = {100, 101, 102, 103};
  (void)engine.begin_moe_layer(0, scan_noise.data(), 4);
  for (uint16_t e : phase_a) {
    check(engine.tier_of(0, e) == ExpertResidencyTier::VramHot,
          "scan-resistance: one-hit cold experts do not evict hot phase A experts");
  }
  for (uint16_t e : scan_noise) {
    check(engine.tier_of(0, e) == ExpertResidencyTier::RamCold,
          "scan-resistance: one-hit experts stay in RamCold");
  }

  // Phase shift: repeatedly access new hot set {20, 21, 22, 23}.
  // As ticks advance, phase A's frequency decays exponentially while phase B's frequency climbs,
  // causing clean eviction of phase A back to RamCold and promotion of phase B to VramHot.
  const std::array<uint16_t, 4> phase_b = {20, 21, 22, 23};
  for (int rep = 0; rep < 12; ++rep) {
    (void)engine.begin_moe_layer(0, phase_b.data(), 4);
  }

  for (uint16_t e : phase_b) {
    check(engine.tier_of(0, e) == ExpertResidencyTier::VramHot,
          "phase B expert promoted after phase A decayed");
  }
  for (uint16_t e : phase_a) {
    check(engine.tier_of(0, e) == ExpertResidencyTier::RamCold,
          "decayed phase A expert evicted back to RamCold");
  }
  check(engine.stats().evictions >= 4ULL, "at least 4 evictions recorded");
  check(engine.vram_used_bytes() <= cfg.vram_budget_bytes, "VRAM cap strictly respected on eviction");
  check(engine.verify_invariants(), "invariants hold after frequency-decayed LRU eviction");
}

void test_zero_heap_allocation_on_hot_decode_path() {
  PciePrefetchConfig cfg{};
  cfg.vram_budget_bytes = kDefaultVramHotExpertBudgetBytes;
  PciePrefetchEngine engine(cfg);

  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};
  for (uint32_t i = 0; i < kMoeNumRoutedExperts; ++i) {
    logits[i] = static_cast<float>((i * 37U) % 512U) * 0.01f - 2.0f;
    bias[i] = 0.0f;
  }

  // Enable global heap allocation tracking strictly during the hot decode loop.
  g_hot_alloc_count.store(0ULL, std::memory_order_relaxed);
  g_track_hot_allocs.store(true, std::memory_order_release);

  int32_t next_slot = engine.schedule_lookahead_from_logits(0, logits.data(), bias.data());
  for (uint32_t token = 0; token < 5; ++token) {
    for (uint32_t l = 0; l < kNumMoeLayers; ++l) {
      if (next_slot >= 0) {
        (void)engine.complete_prefetch_slot(static_cast<uint32_t>(next_slot));
      }
      const auto picks = route_512_top10_noalloc(logits.data(), bias.data());
      std::array<uint16_t, kMoeTopK> ids{};
      for (uint32_t k = 0; k < kMoeTopK; ++k) ids[k] = picks[k].expert_id;

      const auto res = engine.begin_moe_layer(l, ids.data(), kMoeTopK, next_slot);
      const uint32_t next_layer = (l + 1U) % kNumMoeLayers;
      const int32_t upcoming =
          engine.schedule_lookahead_from_logits(next_layer, logits.data(), bias.data());
      (void)engine.end_moe_layer(res.acquired_slot);
      next_slot = upcoming;
    }
  }
  if (next_slot >= 0) {
    (void)engine.cancel_prefetch_slot(static_cast<uint32_t>(next_slot));
  }

  g_track_hot_allocs.store(false, std::memory_order_release);
  const uint64_t allocs = g_hot_alloc_count.load(std::memory_order_relaxed);

  check(allocs == 0ULL, "zero dynamic heap allocations on hot decode path");
  check(engine.verify_invariants(), "invariants hold after zero-alloc hot decode loop");
}

void test_zen5_cacheline_alignment_of_ping_pong_slots() {
  static_assert(alignof(PingPongSlot) == 64U,
                "PingPongSlot must be 64-byte aligned for Zen 5");
  static_assert((sizeof(PingPongSlot) % 64U) == 0U,
                "PingPongSlot sizeof must be a 64-byte multiple");

  PciePrefetchEngine engine;
  const auto addr0 = reinterpret_cast<std::uintptr_t>(&engine.slot(0));
  const auto addr1 = reinterpret_cast<std::uintptr_t>(&engine.slot(1));

  check((addr0 % kZen5CacheLineBytes) == 0U,
        "ping-pong slot 0 descriptor is 64-byte aligned at runtime");
  check((addr1 % kZen5CacheLineBytes) == 0U,
        "ping-pong slot 1 descriptor is 64-byte aligned at runtime");
  check(addr1 > addr0 && (addr1 - addr0) >= kZen5CacheLineBytes,
        "ping-pong slot 0 and slot 1 reside on distinct 64-byte Zen 5 cache lines");
  check((addr1 - addr0) == sizeof(PingPongSlot),
        "ping-pong slot stride matches sizeof(PingPongSlot)");
}

void test_zen5_nta_streaming_prefetch_and_staging_boundaries() {
  // Nullptr and zero-length safety.
  prefetch_nta_line(nullptr);
  check(prefetch_cold_expert_block_nta(nullptr, 0U) == 0U,
        "NTA prefetch handles nullptr + 0 safely");
  check(prefetch_cold_expert_block_nta(nullptr, 256U) == 0U,
        "NTA prefetch handles nullptr + non-zero safely");

  std::vector<uint8_t> src_buf(4096U + 128U, 0U);
  for (std::size_t i = 0; i < src_buf.size(); ++i) {
    src_buf[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
  }
  check(prefetch_cold_expert_block_nta(src_buf.data(), 0U) == 0U,
        "NTA prefetch handles valid ptr + 0 bytes safely");

  // Boundary sizes including sub-cache-line, exact cache-line, +/-1, and multi-page sizes.
  const std::array<std::size_t, 14> boundary_sizes = {
      1U, 7U, 31U, 63U, 64U, 65U, 127U, 128U, 129U, 511U, 512U, 513U, 4095U, 4097U};
  const std::array<std::size_t, 4> unaligned_offsets = {0U, 1U, 17U, 63U};

  for (std::size_t off : unaligned_offsets) {
    for (std::size_t sz : boundary_sizes) {
      const std::size_t expected_lines = (sz + kZen5CacheLineBytes - 1U) / kZen5CacheLineBytes;
      const std::size_t lines = prefetch_cold_expert_block_nta(src_buf.data() + off, sz);
      check(lines == expected_lines,
            "NTA prefetch line count matches ceil(size/64) on boundary/unaligned input");

      // Verify stage_cold_expert_block_nta with sentinel guard bytes before and after dst.
      constexpr std::size_t kGuard = 32U;
      constexpr uint8_t kSentinel = 0xA5U;
      std::vector<uint8_t> dst_buf(kGuard + off + sz + kGuard, kSentinel);
      const std::size_t staged =
          stage_cold_expert_block_nta(dst_buf.data() + kGuard + off, src_buf.data() + off, sz);
      check(staged == sz, "NTA staging returns exact staged byte count");
      check(std::memcmp(dst_buf.data() + kGuard + off, src_buf.data() + off, sz) == 0,
            "NTA staging copies exact cold DDR5 bytes into pinned DMA buffer");
      for (std::size_t g = 0; g < kGuard + off; ++g) {
        check(dst_buf[g] == kSentinel, "NTA staging preserves leading guard bytes");
      }
      for (std::size_t g = kGuard + off + sz; g < dst_buf.size(); ++g) {
        check(dst_buf[g] == kSentinel, "NTA staging preserves trailing guard bytes");
      }
    }
  }

  // Clamped max_bytes_hint check.
  check(prefetch_cold_expert_block_nta(src_buf.data(), 4096U, 256U) == 4U,
        "NTA prefetch respects max_bytes_hint clamp");

  // Null / zero staging safety.
  std::array<uint8_t, 64> tmp{};
  check(stage_cold_expert_block_nta(nullptr, src_buf.data(), 64U) == 0U,
        "NTA staging rejects nullptr dst safely");
  check(stage_cold_expert_block_nta(tmp.data(), nullptr, 64U) == 0U,
        "NTA staging rejects nullptr src safely");
  check(stage_cold_expert_block_nta(tmp.data(), src_buf.data(), 0U) == 0U,
        "NTA staging handles zero size safely");

  // Engine integration: slot-scoped NTA staging requires PREFETCHING state and does 0 heap allocs.
  PciePrefetchEngine engine;
  std::vector<uint8_t> pinned_dma_slot(2049U, 0U);
  check(engine.stage_slot_cold_expert_nta(0U, pinned_dma_slot.data(), src_buf.data(), 2049U) == 0U,
        "engine rejects NTA staging on IDLE slot");
  check(engine.prefetch_slot_cold_expert_nta(0U, src_buf.data(), 2049U) == 0U,
        "engine rejects NTA prefetch on IDLE slot");

  const std::array<uint16_t, 2> cold_ids = {12U, 34U};
  const int32_t slot_idx = engine.schedule_lookahead_prefetch(0U, cold_ids.data(), 2U);
  check(slot_idx == 0, "schedule_lookahead_prefetch acquires slot 0 for NTA staging test");

  g_hot_alloc_count.store(0ULL, std::memory_order_relaxed);
  g_track_hot_allocs.store(true, std::memory_order_release);

  const std::size_t prefetched_lines =
      engine.prefetch_slot_cold_expert_nta(static_cast<uint32_t>(slot_idx), src_buf.data(), 257U);
  const std::size_t staged_bytes = engine.stage_slot_cold_expert_nta(
      static_cast<uint32_t>(slot_idx), pinned_dma_slot.data(), src_buf.data(), 2049U);

  g_track_hot_allocs.store(false, std::memory_order_release);

  check(g_hot_alloc_count.load(std::memory_order_relaxed) == 0ULL,
        "engine NTA prefetch & staging perform zero heap allocations");
  check(prefetched_lines == 5U, "slot NTA prefetch records 5 lines for 257 bytes");
  check(staged_bytes == 2049U, "slot NTA staging copies exact 2049 boundary bytes");
  check(std::memcmp(pinned_dma_slot.data(), src_buf.data(), 2049U) == 0,
        "slot NTA staging buffer matches cold source bytes");
  check(engine.slot(0U).nta_staged_bytes == 2049ULL,
        "slot metadata tracks nta_staged_bytes");
  check(engine.stats().nta_staged_bytes == 2049ULL,
        "engine stats track nta_staged_bytes");
  check(engine.stats().nta_prefetched_lines == 5ULL + 33ULL,
        "engine stats track total nta_prefetched_lines");

  check(engine.complete_prefetch_slot(0U), "complete slot 0 after NTA staging");
  check(engine.cancel_prefetch_slot(0U), "cleanup slot 0 back to IDLE");
  check(engine.slot(0U).nta_staged_bytes == 0ULL,
        "slot NTA metadata resets cleanly on cancel");
  check(engine.verify_invariants(), "invariants hold after Zen 5 NTA staging test");
}

void test_gen3_deadline_budget_and_transfer_accounting() {
  using strata::common::pcie_complete_units;
  using strata::common::pcie_transfer_us;
  // A 2.681 MB expert takes ~818 us at 3.3 GB/s; a 200 us window cannot
  // hide it. Unknown rates and nonfinite windows do not admit transfers.
  check(pcie_complete_units(kDefaultExpertBytesMxfp4,10,3.3,4.0,200.0)==0,"Gen3 tight window admits no speculative payload");
  check(pcie_complete_units(kDefaultExpertBytesMxfp4,10,3.3,4.0,1700.0)==2,"Gen3 admits two complete experts");
  check(pcie_complete_units(64,10,0.0,4.0,1000.0)==0,"unknown link admits no transfer");
  check(pcie_complete_units(64,10,3.3,4.0,std::numeric_limits<double>::infinity())==0,"unknown window admits no transfer");
  check(pcie_complete_units(UINT64_MAX,10,3.3,4.0,1000.0)==0,"no unit-byte overflow");
  const auto timeline=strata::common::estimate_serial_dma_pipeline(44,8,0,2,0.59,11.54,4.29);
  check(timeline.valid && timeline.exposed_dma_ms>0.0,"two slots cannot hide unlimited DMA before resident compute");
  check(!strata::common::estimate_serial_dma_pipeline(44,8,0,0,.59,11.54,4.29).valid,"no staging slots no full-layer DMA");
  PciePrefetchConfig cfg{};
  cfg.pcie_bandwidth_gbps=3.3;
  cfg.deadline_limited_prefetch=true;
  cfg.promote_threshold=100.0f;
  PciePrefetchEngine budgeted(cfg);
  PciePrefetchConfig legacy=cfg;
  legacy.deadline_limited_prefetch=false;
  PciePrefetchEngine baseline(legacy);
  check(budgeted.vram_used_bytes()<baseline.vram_used_bytes(),"deadline-sized staging avoids reserving permanently unusable slots");
  const std::array<uint16_t,10> pred={1,1,999,2,3,4,5,6,7,8};
  check(budgeted.schedule_lookahead_prefetch(0,pred.data(),10,200.0)==-1,"no partial expert issued on missed deadline");
  const auto chosen=baseline.schedule_lookahead_prefetch(0,pred.data(),10,2000.0);
  check(chosen>=0,"cold distinct expert plan exists");
  check(baseline.slot(static_cast<uint32_t>(chosen)).expert_count==8,"duplicate and invalid predictions do not occupy slot");
  const uint64_t dma=baseline.slot(static_cast<uint32_t>(chosen)).dma_bytes;
  std::array<uint8_t,16> src{},dst{};
  check(baseline.stage_slot_cold_expert_nta(static_cast<uint32_t>(chosen),dst.data(),src.data(),
                                          static_cast<std::size_t>(dma)+1)==0,"refuse staging beyond promised extent");
  check(baseline.complete_prefetch_slot(static_cast<uint32_t>(chosen)),"model completed prefetch");
  check(baseline.cancel_prefetch_slot(static_cast<uint32_t>(chosen)),"discard completed prefetch");
  const auto after=baseline.stats();
  check(after.completed_prefetch_dma_bytes==dma && after.discarded_ready_dma_bytes==dma &&
        after.dma_bytes_transferred==dma,"discarded completed prefetch still consumes link traffic");
  const std::array<uint16_t,3> repetition={21,21,22};
  const auto demand=baseline.begin_moe_layer(0,repetition.data(),3);
  check(demand.demand_dma_bytes==2*cfg.expert_bytes,"duplicate route IDs transfer each weight once per layer");
  const auto slot2=baseline.schedule_lookahead_prefetch(0,pred.data(),10);
  check(slot2>=0&&baseline.complete_prefetch_slot(static_cast<uint32_t>(slot2)),"next prefetch completes");
  const std::array<uint16_t,2> actual={1,99};
  const auto use=baseline.begin_moe_layer(0,actual.data(),2,slot2);
  check(use.prefetch_hits==1 && baseline.stats().unused_consumed_prefetch_bytes==7*cfg.expert_bytes,
        "consumed slot reports overfetch that actual router did not use");
  check(baseline.end_moe_layer(use.acquired_slot),"release consumed slot");
  PciePrefetchConfig disabled=cfg;
  disabled.enable_lookahead_prefetch=false;
  PciePrefetchEngine no_lookahead(disabled);
  check(no_lookahead.vram_used_bytes()==0,"disabled lookahead reserves no staging memory");
  check(!strata::nemochonk::decide_cpu_expert_policy(std::numeric_limits<double>::quiet_NaN(),false,true).disable_cpu_pool,
        "invalid PCIe calibration does not disable CPU fallback");
}

} // namespace

static_assert(strata::nemochonk::decide_cpu_expert_policy(24.0, false, false).calibrate_against_pcie);
static_assert(!strata::nemochonk::decide_cpu_expert_policy(24.0, false, true).calibrate_against_pcie &&
              strata::nemochonk::decide_cpu_expert_policy(24.0, false, true).disable_cpu_pool);
static_assert(!strata::nemochonk::decide_cpu_expert_policy(16.0, false, false).calibrate_against_pcie &&
              !strata::nemochonk::decide_cpu_expert_policy(16.0, false, false).disable_cpu_pool);
static_assert(!strata::nemochonk::decide_cpu_expert_policy(24.0, true, false).calibrate_against_pcie &&
              !strata::nemochonk::decide_cpu_expert_policy(24.0, true, false).disable_cpu_pool);

int main() {
  test_hybrid_windows_and_dma_model();
  test_ping_pong_state_machine_and_race_freedom();
  test_adversarial_zipf_and_uniform_vram_cap_and_zero_spill();
  test_lookahead_prefetch_hit_and_stall_improvement();
  test_frequency_decayed_lru_eviction_correctness();
  test_zero_heap_allocation_on_hot_decode_path();
  test_zen5_cacheline_alignment_of_ping_pong_slots();
  test_zen5_nta_streaming_prefetch_and_staging_boundaries();
  test_gen3_deadline_budget_and_transfer_accounting();

  if (g_failures > 0) {
    std::cerr << "[SUMMARY] FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "[PASS] All NC3-T5 PCIe Gen4 x16 ping-pong prefetch & frequency-decayed LRU tests passed.\n";
  return 0;
}
