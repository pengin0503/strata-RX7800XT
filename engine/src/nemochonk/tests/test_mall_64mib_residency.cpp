#include "nemochonk_mall_64mib_residency.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>

// Global allocation counter to prove zero heap allocations on the decode hot path.
namespace {

std::atomic<bool> g_track_heap_allocs{false};
std::atomic<uint64_t> g_heap_alloc_count{0};

struct ScopedHeapAllocGuard {
  ScopedHeapAllocGuard() noexcept {
    g_heap_alloc_count.store(0ULL, std::memory_order_seq_cst);
    g_track_heap_allocs.store(true, std::memory_order_seq_cst);
  }
  ~ScopedHeapAllocGuard() noexcept {
    g_track_heap_allocs.store(false, std::memory_order_seq_cst);
  }
  uint64_t count() const noexcept {
    return g_heap_alloc_count.load(std::memory_order_seq_cst);
  }
};

}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define MALL_TEST_NOINLINE __attribute__((noinline))
#else
#define MALL_TEST_NOINLINE
#endif

MALL_TEST_NOINLINE void* operator new(std::size_t size) {
  if (g_track_heap_allocs.load(std::memory_order_relaxed)) {
    g_heap_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  void* ptr = std::malloc(size == 0 ? 1U : size);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

MALL_TEST_NOINLINE void* operator new[](std::size_t size) {
  if (g_track_heap_allocs.load(std::memory_order_relaxed)) {
    g_heap_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  void* ptr = std::malloc(size == 0 ? 1U : size);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

MALL_TEST_NOINLINE void operator delete(void* ptr) noexcept { std::free(ptr); }
MALL_TEST_NOINLINE void operator delete[](void* ptr) noexcept { std::free(ptr); }
MALL_TEST_NOINLINE void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
MALL_TEST_NOINLINE void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace {

using namespace strata::nemochonk;

// Deterministic xorshift64* PRNG for repeatable Zipfian routing workloads.
struct SplitRng {
  uint64_t state = 0x9E3779B97F4A7C15ULL;

  uint64_t next_u64() noexcept {
    uint64_t x = state;
    x ^= x >> 12U;
    x ^= x << 25U;
    x ^= x >> 27U;
    state = x;
    return x * 2685821657736338717ULL;
  }

  double next_unit() noexcept {
    return static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
  }
};

void test_default_layout_and_256b_alignment() {
  auto mgr = std::make_unique<Mall64MiBResidencyManager>();
  assert(mgr->verify_invariants());
  assert(mgr->total_capacity_bytes() == kMallTotalBytes);
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);

  const auto& regions = mgr->regions();
  assert(regions[0].kind == MallRegionKind::PinnedRecurrentState);
  assert(regions[1].kind == MallRegionKind::DraftShortlist);
  assert(regions[2].kind == MallRegionKind::HotRoutedExperts);
  assert(regions[3].kind == MallRegionKind::SafetyGuardband);

  uint64_t expected_offset = 0ULL;
  for (const auto& r : regions) {
    assert(is_aligned_256(r.offset_bytes));
    assert(is_aligned_256(r.capacity_bytes));
    assert(r.offset_bytes == expected_offset);
    assert(r.used_bytes <= r.capacity_bytes);
    expected_offset += r.capacity_bytes;
  }
  assert(expected_offset == kMallTotalBytes);

  // Safety guardband must always be >= 2 MiB.
  assert(regions[3].capacity_bytes >= kMinSafetyGuardbandBytes);
  assert(regions[3].used_bytes >= kMinSafetyGuardbandBytes);

  // All 32 GDP layers should be pinned by default and never evicted.
  for (uint32_t l = 0; l < kNumGdpLayers; ++l) {
    assert(mgr->is_gdp_layer_pinned(l));
  }
  assert(regions[0].used_bytes == align_up_256(kGdpTotalStateBytes));

  // FR-Spec draft shortlist: 4096 hot vocab rows * 1536 bytes/row (Q4 @ dim=3072) = 6 MiB.
  assert(mgr->try_set_draft_shortlist(4096U, 1536ULL));
  assert(mgr->draft_shortlist_rows() == 4096U);
  assert(mgr->region(MallRegionKind::DraftShortlist).used_bytes == 6ULL * 1024ULL * 1024ULL);
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);
  assert(mgr->verify_invariants());

  std::cout << "[PASS] test_default_layout_and_256b_alignment\n";
}

void test_adversarial_oversubscription_and_alignment() {
  // 1) Adversarial config requesting > 64 MiB, 0 guardband, and unaligned sizes.
  MallBudgetConfig evil{};
  evil.total_mall_bytes = 256ULL * 1024ULL * 1024ULL;
  evil.pinned_state_budget_bytes = 100ULL * 1024ULL * 1024ULL + 13ULL;
  evil.draft_shortlist_budget_bytes = 50ULL * 1024ULL * 1024ULL + 77ULL;
  evil.safety_guardband_bytes = 12345ULL;  // Below 2 MiB minimum and unaligned.
  evil.expert_slot_bytes = 300001ULL;      // Unaligned slot size.

  auto mgr = std::make_unique<Mall64MiBResidencyManager>(evil);
  assert(mgr->verify_invariants());
  assert(mgr->total_capacity_bytes() <= kMallTotalBytes);
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);
  assert(mgr->region(MallRegionKind::SafetyGuardband).capacity_bytes >= kMinSafetyGuardbandBytes);
  for (const auto& r : mgr->regions()) {
    assert(is_aligned_256(r.offset_bytes));
    assert(is_aligned_256(r.capacity_bytes));
  }
  assert(is_aligned_256(mgr->expert_slot_bytes()));

  // 2) Adversarial config with small unaligned budgets leaving room for experts.
  MallBudgetConfig unaligned{};
  unaligned.total_mall_bytes = kMallTotalBytes - 17ULL;
  unaligned.pinned_state_budget_bytes = 12ULL * 1024ULL * 1024ULL + 33ULL;
  unaligned.draft_shortlist_budget_bytes = 4ULL * 1024ULL * 1024ULL + 99ULL;
  unaligned.safety_guardband_bytes = 2ULL * 1024ULL * 1024ULL + 5ULL;
  unaligned.expert_slot_bytes = 262144ULL + 19ULL;  // Unaligned ~256 KiB.
  unaligned.pin_all_gdp_layers_on_init = false;

  mgr->configure(unaligned);
  assert(mgr->verify_invariants());
  assert(mgr->total_capacity_bytes() <= kMallTotalBytes);
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);
  assert(mgr->region(MallRegionKind::SafetyGuardband).capacity_bytes >= kMinSafetyGuardbandBytes);
  for (const auto& r : mgr->regions()) {
    assert(is_aligned_256(r.offset_bytes));
    assert(is_aligned_256(r.capacity_bytes));
  }
  assert(is_aligned_256(mgr->expert_slot_bytes()));

  // Attempt runtime oversubscription of pinned state and draft shortlist.
  assert(!mgr->try_set_pinned_state_bytes(100ULL * 1024ULL * 1024ULL));
  assert(!mgr->try_set_draft_shortlist(262144U, 4096ULL));
  assert(!mgr->try_set_draft_shortlist(std::numeric_limits<uint32_t>::max(),
                                       std::numeric_limits<uint64_t>::max()));
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);

  // Attempt out-of-bounds layer and expert IDs.
  assert(!mgr->record_expert_activation(kNumMoeLayers, 0U));
  assert(!mgr->record_expert_activation(0U, static_cast<uint16_t>(kMoeNumRoutedExperts)));
  assert(!mgr->is_mall_resident(kNumMoeLayers, 0U));
  assert(!mgr->is_mall_resident(0U, static_cast<uint16_t>(kMoeNumRoutedExperts)));

  // Flood all 28 * 512 = 14,336 routed experts twice to maximize pressure.
  for (uint32_t pass = 0; pass < 2U; ++pass) {
    for (uint32_t layer = 0; layer < kNumMoeLayers; ++layer) {
      for (uint16_t exp = 0; exp < static_cast<uint16_t>(kMoeNumRoutedExperts); ++exp) {
        (void)mgr->record_expert_activation(layer, exp);
      }
    }
    (void)mgr->promote_hot_experts();
    assert(mgr->total_resident_bytes() <= kMallTotalBytes);
    assert(mgr->verify_invariants());
  }

  // Verify every resident expert has a 256-byte-aligned MALL offset inside Region 2.
  const auto& exp_region = mgr->region(MallRegionKind::HotRoutedExperts);
  uint32_t counted_resident = 0U;
  for (uint32_t layer = 0; layer < kNumMoeLayers; ++layer) {
    for (uint16_t exp = 0; exp < static_cast<uint16_t>(kMoeNumRoutedExperts); ++exp) {
      if (mgr->is_mall_resident(layer, exp)) {
        ++counted_resident;
        const uint64_t off = mgr->expert_mall_offset(layer, exp);
        assert(is_aligned_256(off));
        assert(off >= exp_region.offset_bytes);
        assert(off + mgr->expert_slot_bytes() <= exp_region.offset_bytes + exp_region.capacity_bytes);
      }
    }
  }
  assert(counted_resident == mgr->resident_expert_count());
  assert(counted_resident == mgr->max_hot_expert_slots());
  assert(mgr->total_resident_bytes() <= kMallTotalBytes);

  std::cout << "[PASS] test_adversarial_oversubscription_and_alignment\n";
}

void test_zipfian_hot_expert_workload_and_zero_heap_alloc() {
  MallBudgetConfig cfg{};
  cfg.total_mall_bytes = kMallTotalBytes;
  cfg.pinned_state_budget_bytes = align_up_256(kGdpTotalStateBytes);
  cfg.draft_shortlist_budget_bytes = kDefaultDraftShortlistBytes;
  cfg.safety_guardband_bytes = kMinSafetyGuardbandBytes;
  cfg.expert_slot_bytes = kDefaultExpertSlotBytes;  // 512 KiB -> 62 slots in ~31.25 MiB
  cfg.ema_decay_factor = 0.94f;
  cfg.decay_interval_activations = 128U;
  cfg.min_activations_to_promote = 2U;
  cfg.promotion_hysteresis = 1.05f;
  cfg.lfu_log_weight = 0.20f;

  auto mgr = std::make_unique<Mall64MiBResidencyManager>(cfg);
  assert(mgr->try_set_draft_shortlist(4096U, 1536ULL));
  assert(mgr->max_hot_expert_slots() >= 60U);
  assert(mgr->verify_invariants());

  // Build a skewed Zipfian distribution over a hot working set of 40 (layer, expert) pairs
  // (drawn across all 28 MoE layers) taking ~88% of traffic, plus a cold long tail of 12%
  // spread across the remaining 14,296 experts.
  constexpr uint32_t kHotSetSize = 40U;
  std::array<uint32_t, kHotSetSize> hot_layers{};
  std::array<uint16_t, kHotSetSize> hot_experts{};
  std::array<double, kHotSetSize> zipf_cdf{};

  double norm = 0.0;
  for (uint32_t i = 0; i < kHotSetSize; ++i) {
    hot_layers[i] = i % kNumMoeLayers;
    hot_experts[i] = static_cast<uint16_t>((i * 13U + 7U) % kMoeNumRoutedExperts);
    norm += 1.0 / std::pow(static_cast<double>(i + 1U), 1.15);
  }
  double accum = 0.0;
  for (uint32_t i = 0; i < kHotSetSize; ++i) {
    accum += (1.0 / std::pow(static_cast<double>(i + 1U), 1.15)) / norm;
    zipf_cdf[i] = accum;
  }
  zipf_cdf[kHotSetSize - 1U] = 1.0;

  SplitRng rng{};
  constexpr uint32_t kDecodeSteps = 4000U;

  // Enforce ZERO heap allocations across the entire decode hot path.
  {
    ScopedHeapAllocGuard no_allocs;

    for (uint32_t step = 0; step < kDecodeSteps; ++step) {
      const double u = rng.next_unit();
      uint32_t layer = 0U;
      uint16_t exp = 0U;
      if (u < 0.88) {
        const double z = rng.next_unit();
        uint32_t pick = 0U;
        while (pick + 1U < kHotSetSize && zipf_cdf[pick] < z) {
          ++pick;
        }
        layer = hot_layers[pick];
        exp = hot_experts[pick];
      } else {
        layer = static_cast<uint32_t>(rng.next_u64() % kNumMoeLayers);
        exp = static_cast<uint16_t>(100U + (rng.next_u64() % (kMoeNumRoutedExperts - 100U)));
      }

      (void)mgr->record_expert_activation(layer, exp);
      if ((step + 1U) % 32U == 0U) {
        (void)mgr->promote_hot_experts();
      }
    }

    const MallTelemetry tel = mgr->telemetry();
    const BandwidthBoostEstimate bw = mgr->compute_effective_bandwidth_boost();

    assert(no_allocs.count() == 0ULL);
    assert(tel.total_activations == kDecodeSteps);
    assert(tel.hit_rate > 0.70);
    assert(tel.total_resident_bytes <= kMallTotalBytes);
    assert(tel.estimated_vram_bytes_saved == tel.mall_hits * mgr->expert_slot_bytes());
    assert(tel.estimated_vram_bandwidth_saved_gib > 1.0);
    assert(bw.boost_multiplier > 2.0);
    assert(bw.effective_bandwidth_gbs > 1200.0);
    assert(bw.effective_bandwidth_gbs <= kRx7800XtMallBandwidthGBs);
  }

  // Verify the hottest Zipfian experts are resident in MALL.
  uint32_t top20_resident = 0U;
  for (uint32_t i = 0; i < 20U; ++i) {
    if (mgr->is_mall_resident(hot_layers[i], hot_experts[i])) {
      ++top20_resident;
    }
  }
  assert(top20_resident == 20U);

  // Verify pinned GDP layers were never evicted.
  for (uint32_t l = 0; l < kNumGdpLayers; ++l) {
    assert(mgr->is_gdp_layer_pinned(l));
  }
  assert(mgr->verify_invariants());

  const MallTelemetry final_tel = mgr->telemetry();
  std::cout << "[PASS] test_zipfian_hot_expert_workload_and_zero_heap_alloc"
            << " (hit_rate=" << (final_tel.hit_rate * 100.0) << "%"
            << ", bw_boost=" << final_tel.effective_bandwidth_boost << "x"
            << ", saved_gib=" << final_tel.estimated_vram_bandwidth_saved_gib
            << ", heap_allocs=0)\n";
}

void test_deterministic_cold_eviction_and_repeatability() {
  MallBudgetConfig cfg{};
  cfg.expert_slot_bytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB slots -> ~15 slots in 31.25 MiB
  cfg.ema_decay_factor = 0.85f;
  cfg.decay_interval_activations = 16U;
  cfg.min_activations_to_promote = 2U;
  cfg.promotion_hysteresis = 1.05f;
  cfg.lfu_log_weight = 0.15f;

  auto mgr1 = std::make_unique<Mall64MiBResidencyManager>(cfg);
  auto mgr2 = std::make_unique<Mall64MiBResidencyManager>(cfg);
  const uint32_t cap = mgr1->max_hot_expert_slots();
  assert(cap >= 10U && cap <= 20U);

  auto run_workload = [cap](Mall64MiBResidencyManager& m) {
    // Phase 1: Fill all slots with Set A (layer 0, experts 0..cap-1).
    for (uint32_t round = 0; round < 5U; ++round) {
      for (uint16_t e = 0; e < static_cast<uint16_t>(cap); ++e) {
        (void)m.record_expert_activation(0U, e);
      }
    }
    (void)m.promote_hot_experts();
    for (uint16_t e = 0; e < static_cast<uint16_t>(cap); ++e) {
      assert(m.is_mall_resident(0U, e));
    }

    // Phase 2: Shift completely to Set B (layer 1, experts 100..100+cap-1).
    for (uint32_t round = 0; round < 20U; ++round) {
      for (uint16_t e = 0; e < static_cast<uint16_t>(cap); ++e) {
        (void)m.record_expert_activation(1U, static_cast<uint16_t>(100U + e));
      }
      (void)m.promote_hot_experts();
    }
  };

  {
    ScopedHeapAllocGuard no_allocs;
    run_workload(*mgr1);
    run_workload(*mgr2);
    assert(no_allocs.count() == 0ULL);
  }

  // All Set A experts must have been evicted, and all Set B experts must be resident.
  for (uint16_t e = 0; e < static_cast<uint16_t>(cap); ++e) {
    assert(!mgr1->is_mall_resident(0U, e));
    assert(mgr1->is_mall_resident(1U, static_cast<uint16_t>(100U + e)));
    // Deterministic repeatability: identical residency and exact same slot offsets.
    assert(mgr1->expert_mall_offset(1U, static_cast<uint16_t>(100U + e)) ==
           mgr2->expert_mall_offset(1U, static_cast<uint16_t>(100U + e)));
  }

  const MallTelemetry t1 = mgr1->telemetry();
  const MallTelemetry t2 = mgr2->telemetry();
  assert(t1.evictions >= cap);
  assert(t1.evictions == t2.evictions);
  assert(t1.promotions == t2.promotions);
  assert(t1.mall_hits == t2.mall_hits);
  assert(t1.total_resident_bytes <= kMallTotalBytes);
  assert(mgr1->verify_invariants());
  assert(mgr2->verify_invariants());

  // Pinned GDP state must remain untouched after evictions.
  for (uint32_t l = 0; l < kNumGdpLayers; ++l) {
    assert(mgr1->is_gdp_layer_pinned(l));
  }

  std::cout << "[PASS] test_deterministic_cold_eviction_and_repeatability"
            << " (slots=" << cap << ", evictions=" << t1.evictions << ")\n";
}

void test_bandwidth_boost_edge_cases() {
  const auto b0 = Mall64MiBResidencyManager::compute_effective_bandwidth_boost_for_hit_rate(0.0);
  assert(std::fabs(b0.boost_multiplier - 1.0) < 1e-9);
  assert(std::fabs(b0.effective_bandwidth_gbs - kRx7800XtVramBandwidthGBs) < 1e-9);

  const auto b1 = Mall64MiBResidencyManager::compute_effective_bandwidth_boost_for_hit_rate(1.0);
  assert(std::fabs(b1.effective_bandwidth_gbs - kRx7800XtMallBandwidthGBs) < 1e-6);
  assert(b1.boost_multiplier > 4.0);

  const auto b75 = Mall64MiBResidencyManager::compute_effective_bandwidth_boost_for_hit_rate(0.75);
  assert(b75.boost_multiplier > 2.3 && b75.boost_multiplier < 2.5);

  // Clamping out-of-range / NaN inputs safely.
  const auto b_nan = Mall64MiBResidencyManager::compute_effective_bandwidth_boost_for_hit_rate(
      std::numeric_limits<double>::quiet_NaN());
  assert(std::fabs(b_nan.boost_multiplier - 1.0) < 1e-9);

  const auto b_hi = Mall64MiBResidencyManager::compute_effective_bandwidth_boost_for_hit_rate(5.0);
  assert(std::fabs(b_hi.effective_bandwidth_gbs - kRx7800XtMallBandwidthGBs) < 1e-6);

  std::cout << "[PASS] test_bandwidth_boost_edge_cases\n";
}

}  // namespace

int main() {
  test_default_layout_and_256b_alignment();
  test_adversarial_oversubscription_and_alignment();
  test_zipfian_hot_expert_workload_and_zero_heap_alloc();
  test_deterministic_cold_eviction_and_repeatability();
  test_bandwidth_boost_edge_cases();
  std::cout << "ALL MALL 64 MiB RESIDENCY TESTS PASSED\n";
  return 0;
}
