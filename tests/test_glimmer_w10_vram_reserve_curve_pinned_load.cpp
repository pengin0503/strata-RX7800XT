#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "../engine/src/glimmer/glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"

using namespace strata::glimmer::w10_vram_pinload;

namespace {

int g_tests_passed = 0;

void pass(const char* name) {
  ++g_tests_passed;
  std::cout << "[PASS] " << name << "\n";
}

void test_constants_and_static_checks() {
  static_assert(kVramReserveMinMiB == 128ULL);
  static_assert(kVramReserveMaxMiB == 512ULL);
  static_assert(kVramReserveDivisor == 16ULL);
  static_assert(kLegacyStaticFloorMiB == 1280ULL);
  static_assert(kPinnedChunkBytes == 64ULL * 1024ULL * 1024ULL);
  static_assert(kMinLoaderThreads == 2U);
  static_assert(kMaxLoaderThreads == 8U);
  static_assert(compute_vram_safety_reserve_mib_w10(1024ULL) == 128ULL);
  static_assert(compute_vram_safety_reserve_mib_w10(4096ULL) == 256ULL);
  static_assert(compute_vram_safety_reserve_mib_w10(16384ULL) == 512ULL);
  pass("constants_and_static_checks");
}

void test_vram_curve_clamping() {
  // 0 MiB -> clamped to 128 MiB floor
  assert(compute_vram_safety_reserve_mib_w10(0ULL) == 128ULL);
  // 1 GiB (1024 MiB) -> 1024 / 16 = 64 -> clamped to 128 MiB
  assert(compute_vram_safety_reserve_mib_w10(1024ULL) == 128ULL);
  // 2 GiB (2048 MiB) -> 2048 / 16 = 128 MiB (exact lower knee)
  assert(compute_vram_safety_reserve_mib_w10(2048ULL) == 128ULL);
  // 4 GiB (4096 MiB) -> 4096 / 16 = 256 MiB (linear region)
  assert(compute_vram_safety_reserve_mib_w10(4096ULL) == 256ULL);
  // 8 GiB (8192 MiB) -> 8192 / 16 = 512 MiB (exact upper knee)
  assert(compute_vram_safety_reserve_mib_w10(8192ULL) == 512ULL);
  // 15,000 MiB (RX 7800 XT typical live free) -> clamped to 512 MiB
  assert(compute_vram_safety_reserve_mib_w10(15000ULL) == 512ULL);
  // 16 GiB (16384 MiB) -> clamped to 512 MiB
  assert(compute_vram_safety_reserve_mib_w10(16384ULL) == 512ULL);
  // Huge value -> clamped to 512 MiB without overflow
  assert(compute_vram_safety_reserve_mib_w10(std::numeric_limits<uint64_t>::max()) == 512ULL);
  pass("vram_curve_clamping");
}

void test_rx7800xt_768mib_recovery_and_hip_graph_residency() {
  // RX 7800 XT 16 GB with ~15,000 MiB live free.
  // A 100%-resident model requiring 14,200 MiB overflows the legacy 1,280 MiB
  // double-counted floor (usable = 13,720 MiB), knocking layers out of VRAM
  // and breaking HIP-Graph residency, but fits comfortably under the 512 MiB
  // W10 curve (usable = 14,488 MiB, recovering +768 MiB).
  const uint64_t live_free_mib = kRx7800XtTypicalLiveFreeMiB;  // 15000 MiB
  const uint64_t model_required_mib = 14200ULL;

  const VramBudgetReport r =
      evaluate_vram_budget_w10(live_free_mib, model_required_mib, /*enabled=*/true);

  assert(r.curve_enabled == true);
  assert(r.curve_reserve_mib == 512ULL);
  assert(r.legacy_reserve_mib == 1280ULL);
  assert(r.effective_reserve_mib == 512ULL);
  assert(r.recovered_mib == 768ULL);
  assert(r.legacy_usable_vram_mib == 13720ULL);
  assert(r.usable_vram_mib == 14488ULL);
  assert(r.usable_vram_mib - r.legacy_usable_vram_mib == 768ULL);
  assert(r.legacy_full_resident_hip_graph == false);
  assert(r.full_resident_hip_graph == true);

  // When disabled, falls back to legacy 1,280 MiB floor (0 MiB recovered).
  const VramBudgetReport r_off =
      evaluate_vram_budget_w10(live_free_mib, model_required_mib, /*enabled=*/false);
  assert(r_off.curve_enabled == false);
  assert(r_off.effective_reserve_mib == 1280ULL);
  assert(r_off.recovered_mib == 0ULL);
  assert(r_off.full_resident_hip_graph == false);

  std::cout << "  [INFO] RX 7800 XT live_free=" << r.live_free_mib
            << " MiB | legacy_floor=" << r.legacy_reserve_mib
            << " MiB (usable=" << r.legacy_usable_vram_mib
            << " MiB, hip_graph=" << r.legacy_full_resident_hip_graph
            << ") | w10_curve=" << r.effective_reserve_mib
            << " MiB (usable=" << r.usable_vram_mib
            << " MiB, hip_graph=" << r.full_resident_hip_graph
            << ") | recovered=+" << r.recovered_mib << " MiB\n";
  pass("rx7800xt_768mib_recovery_and_hip_graph_residency");
}

void test_pinned_loader_partitioning_and_balance() {
  // Simulate 2 GGUF shards totaling 1,000 MiB (non-multiple of 64 MiB).
  const std::vector<GgufShardDesc> shards = {
      {0U, 600ULL * kMiB, 0ULL},
      {1U, 400ULL * kMiB, 64ULL * kMiB},
  };
  const uint64_t total_expected = 1000ULL * kMiB;
  const uint64_t host_free_bytes = 32ULL * kGiB;

  const auto plan = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/4U, host_free_bytes, kPinnedChunkBytes, /*feature_enabled=*/true);

  assert(plan.status == PinPlanStatus::kOk);
  assert(plan.approved == true);
  assert(plan.enabled == true);
  assert(plan.effective_threads == 4U);
  assert(plan.chunk_bytes == 64ULL * kMiB);
  assert(plan.pinned_bytes == 4ULL * 64ULL * kMiB);  // 256 MiB ring
  assert(plan.total_shard_bytes == total_expected);
  assert(plan.sum_chunk_bytes() == total_expected);
  assert(plan.pinned_bytes <= plan.max_allowed_pinned_bytes);

  // Every chunk must be <= 64 MiB and assigned to a valid thread in [0, 4).
  for (const auto& c : plan.chunks) {
    assert(c.length_bytes > 0ULL && c.length_bytes <= kPinnedChunkBytes);
    assert(c.thread_id < plan.effective_threads);
  }
  // Shard 0: ceil(600/64) = 10 chunks; Shard 1: ceil(400/64) = 7 chunks -> 17 total.
  assert(plan.chunks.size() == 17U);
  // Load imbalance across 4 threads should be at most 1 full chunk (64 MiB).
  assert(plan.max_thread_bytes() - plan.min_thread_bytes() <= kPinnedChunkBytes);

  pass("pinned_loader_partitioning_and_balance");
}

void test_pinned_loader_thread_clamping() {
  const std::vector<GgufShardDesc> shards = {
      {0U, 512ULL * kMiB, 0ULL},
  };
  const uint64_t host_free_bytes = 16ULL * kGiB;

  const auto p_low = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/1U, host_free_bytes, kPinnedChunkBytes, true);
  assert(p_low.approved == true);
  assert(p_low.effective_threads == 2U);
  assert(p_low.pinned_bytes == 2ULL * 64ULL * kMiB);

  const auto p_high = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/16U, host_free_bytes, kPinnedChunkBytes, true);
  assert(p_high.approved == true);
  assert(p_high.effective_threads == 8U);
  assert(p_high.pinned_bytes == 8ULL * 64ULL * kMiB);

  pass("pinned_loader_thread_clamping");
}

void test_pinned_ram_guardrail_rejection_and_boundary() {
  const std::vector<GgufShardDesc> shards = {
      {0U, 4ULL * kGiB, 0ULL},
  };

  // 4 threads * 64 MiB = 256 MiB pinned ring required.
  // Exact 75% boundary requires host_free >= 256 MiB * 4 / 3 = 341.333... MiB.
  const uint64_t low_host_free_bytes = 256ULL * kMiB;  // 75% = 192 MiB < 256 MiB -> reject
  const auto p_reject = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/4U, low_host_free_bytes, kPinnedChunkBytes, true);
  assert(p_reject.status == PinPlanStatus::kRejectedLowHostRam);
  assert(p_reject.approved == false);
  assert(p_reject.chunks.empty());
  assert(p_reject.max_allowed_pinned_bytes == 192ULL * kMiB);
  assert(p_reject.pinned_bytes == 256ULL * kMiB);

  // Just below exact integer limit: 341 MiB * 3 / 4 = 255.75 MiB < 256 MiB -> reject
  assert(!check_pinned_ram_guardrail(256ULL * kMiB, 341ULL * kMiB));
  // 342 MiB * 3 / 4 = 256.5 MiB >= 256 MiB -> accept
  assert(check_pinned_ram_guardrail(256ULL * kMiB, 342ULL * kMiB));

  const auto p_accept = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/4U, 342ULL * kMiB, kPinnedChunkBytes, true);
  assert(p_accept.status == PinPlanStatus::kOk);
  assert(p_accept.approved == true);

  // Zero free host RAM -> reject
  const auto p_zero = PinnedParallelWeightLoaderPlan::build(
      shards, /*n_threads=*/2U, 0ULL, kPinnedChunkBytes, true);
  assert(p_zero.status == PinPlanStatus::kRejectedLowHostRam);
  assert(p_zero.approved == false);

  pass("pinned_ram_guardrail_rejection_and_boundary");
}

void test_pinned_loader_error_guards() {
  const std::vector<GgufShardDesc> shards = {
      {0U, 128ULL * kMiB, 0ULL},
  };
  const auto p_bad_chunk = PinnedParallelWeightLoaderPlan::build(
      shards, 4U, 8ULL * kGiB, /*staging_chunk_bytes=*/0ULL, true);
  assert(p_bad_chunk.status == PinPlanStatus::kRejectedInvalidChunkSize);
  assert(p_bad_chunk.approved == false);

  const std::vector<GgufShardDesc> ovf_shards = {
      {0U, std::numeric_limits<uint64_t>::max(), 0ULL},
      {1U, 1ULL, 0ULL},
  };
  const auto p_ovf = PinnedParallelWeightLoaderPlan::build(
      ovf_shards, 4U, 8ULL * kGiB, kPinnedChunkBytes, true);
  assert(p_ovf.status == PinPlanStatus::kRejectedOverflow);
  assert(p_ovf.approved == false);

  pass("pinned_loader_error_guards");
}

void test_env_kill_switch() {
  unsetenv(kEnvVramCurvePinLoad);
  assert(env_w10_vram_curve_pinload_enabled() == true);

  setenv(kEnvVramCurvePinLoad, "", 1);
  assert(env_w10_vram_curve_pinload_enabled() == true);

  setenv(kEnvVramCurvePinLoad, "1", 1);
  assert(env_w10_vram_curve_pinload_enabled() == true);

  setenv(kEnvVramCurvePinLoad, "0", 1);
  assert(env_w10_vram_curve_pinload_enabled() == false);

  // Verify kill-switch disables both curve and pinned parallel loader.
  assert(effective_vram_safety_reserve_mib_w10(
             15000ULL, env_w10_vram_curve_pinload_enabled()) == kLegacyStaticFloorMiB);

  const std::vector<GgufShardDesc> shards = {
      {0U, 256ULL * kMiB, 0ULL},
  };
  const auto plan_off = PinnedParallelWeightLoaderPlan::build(shards, 4U, 16ULL * kGiB);
  assert(plan_off.status == PinPlanStatus::kFallbackDisabled);
  assert(plan_off.enabled == false);
  assert(plan_off.approved == false);
  assert(plan_off.effective_threads == 1U);
  assert(plan_off.pinned_bytes == 0ULL);
  assert(plan_off.sum_chunk_bytes() == 256ULL * kMiB);

  // Restore default
  unsetenv(kEnvVramCurvePinLoad);
  assert(env_w10_vram_curve_pinload_enabled() == true);
  pass("env_kill_switch");
}

}  // namespace

int main() {
  test_constants_and_static_checks();
  test_vram_curve_clamping();
  test_rx7800xt_768mib_recovery_and_hip_graph_residency();
  test_pinned_loader_partitioning_and_balance();
  test_pinned_loader_thread_clamping();
  test_pinned_ram_guardrail_rejection_and_boundary();
  test_pinned_loader_error_guards();
  test_env_kill_switch();

  std::cout << "ALL_TESTS_PASSED=" << g_tests_passed << "/8\n";
  return 0;
}
