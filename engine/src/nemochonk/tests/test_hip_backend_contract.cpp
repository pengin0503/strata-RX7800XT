// C++20 Host Contract Verification Test for RDNA3 gfx1101 Hybrid GPU+CPU Backend Bridge
// (RX 7800 XT 16GB VRAM + Ryzen 7 9700X 32GB DDR5, 0-SSD).
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk -Iengine/src engine/src/nemochonk/tests/test_hip_backend_contract.cpp -o /tmp/test_hip_backend_contract && /tmp/test_hip_backend_contract

#include "nemochonk_config.hpp"
#include "hip/nemochonk_hip_backend.hpp"
#include "nemochonk_moe_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;
using namespace strata::nemochonk::hip;

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void test_launch_dims_bounds_contract() {
  // Valid Wave32 configurations
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 1U, 1U, 32U, 1U, 1U}) == BackendStatus::Ok,
        "Wave32 block=32 must pass");
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{12U, 65535U, 1U, 256U, 1U, 1U}) == BackendStatus::Ok,
        "grid.y == 65535 boundary must pass");
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{kGfx1101MaxGridX, 1U, 65535U, 1024U, 1U, 1U}) ==
            BackendStatus::Ok,
        "Max grid.x/grid.z and block=1024 must pass");

  // Invalid grid.y > 65535
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{12U, 65536U, 1U, 256U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "grid.y == 65536 must be rejected");
  // Invalid grid.z > 65535
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 1U, 65536U, 256U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "grid.z == 65536 must be rejected");
  // Invalid grid.x > 0x7FFFFFFF
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{0x80000000U, 1U, 1U, 256U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "grid.x > 0x7FFFFFFF must be rejected");
  // Zero grid/block dimensions
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{0U, 1U, 1U, 256U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "grid.x == 0 must be rejected");
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 0U, 1U, 256U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "grid.y == 0 must be rejected");
  // Non-Wave32 block sizes
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 1U, 1U, 31U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "block.x == 31 (non-Wave32) must be rejected");
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 1U, 1U, 48U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "block.x == 48 (non-Wave32) must be rejected");
  check(validate_gfx1101_launch_dims(Gfx1101LaunchDims{1U, 1U, 1U, 1056U, 1U, 1U}) ==
            BackendStatus::InvalidLaunchDims,
        "block.x == 1056 (> 1024) must be rejected");
}

void test_zero_ssd_budget_enforcement() {
  // Default RX 7800 XT 14.50 GiB VRAM + Ryzen 7 9700X 28 GiB RAM config must satisfy 0-SSD.
  HybridBudgetConfig valid_cfg{};
  const HybridBudgetReport rep = evaluate_zero_ssd_budget(valid_cfg);
  check(rep.zero_ssd_valid, "Default hybrid config must satisfy 0-SSD budget");
  check(rep.status == BackendStatus::Ok, "Default hybrid config status must be Ok");
  check(rep.ssd_spill_bytes == 0ULL, "Default config must have ssd_spill_bytes == 0");
  check(rep.vram_total_bytes <= valid_cfg.vram_safe_cap_bytes,
        "VRAM usage must fit within 14.50 GiB RX 7800 XT cap");
  check(rep.ram_total_bytes <= valid_cfg.ram_safe_cap_bytes,
        "RAM usage must fit within 28 GiB DDR5 safe cap");
  check(rep.total_routed_experts == kNumMoeLayers * kMoeNumRoutedExperts,
        "Total routed experts must equal 28 * 512 = 14336");
  check(rep.total_vram_hot_slots + rep.total_ram_cold_slots == rep.total_routed_experts,
        "Hot VRAM + Cold DDR5 expert slots must conserve all 14336 routed experts");

  // Over-VRAM budget must be rejected with ssd_spill_bytes > 0.
  HybridBudgetConfig vram_overflow = valid_cfg;
  vram_overflow.vram_hot_experts_per_layer = 384U; // 28 * 384 * 1.5 MiB = ~16.1 GiB > 14.5 GiB
  const HybridBudgetReport rep_vram = evaluate_zero_ssd_budget(vram_overflow);
  check(!rep_vram.zero_ssd_valid, "VRAM overflow config must be rejected");
  check(rep_vram.status == BackendStatus::BudgetExceeded, "VRAM overflow must return BudgetExceeded");
  check(rep_vram.ssd_spill_bytes > 0ULL, "VRAM overflow must report non-zero spill");

  // Over-RAM budget must be rejected.
  HybridBudgetConfig ram_overflow = valid_cfg;
  ram_overflow.bytes_per_routed_expert = 4ULL * kMiB; // 11648 * 4 MiB > 28 GiB
  const HybridBudgetReport rep_ram = evaluate_zero_ssd_budget(ram_overflow);
  check(!rep_ram.zero_ssd_valid, "DDR5 RAM overflow config must be rejected");
  check(rep_ram.status == BackendStatus::BudgetExceeded, "RAM overflow must return BudgetExceeded");

  // Coordinator init must refuse over-budget configs.
  HybridBackendCoordinator coord;
  check(coord.init(vram_overflow, 4096ULL) == BackendStatus::BudgetExceeded,
        "Coordinator::init must reject over-VRAM 0-SSD violation");
  check(!coord.is_initialized(), "Coordinator must remain uninitialized after failed init");
}

void test_hybrid_moe_split_and_lru_promotion() {
  HybridBudgetConfig cfg{};
  cfg.vram_hot_experts_per_layer = 16U;
  cfg.promote_threshold = 2U;

  HybridMoeExecutionPlanner planner(cfg);
  const auto& moe_subs = planner.moe_sublayer_indices();
  check(moe_subs.size() == kNumMoeLayers, "Planner must track all 28 MoE sublayers");
  check(moe_subs.back() >= 28U && moe_subs.back() < kNumSublayers,
        "Late MoE sublayers (>= 28) must be mapped (avoiding --n-cpu-moe 28 bug)");
  check(planner.sublayer_to_moe_index(moe_subs.front()) == 0,
        "First MoE sublayer must map to moe_layer 0");
  check(planner.sublayer_to_moe_index(moe_subs.back()) == static_cast<int32_t>(kNumMoeLayers - 1U),
        "Last MoE sublayer must map to moe_layer 27");
  check(planner.sublayer_to_moe_index(0U) == -1,
        "Sublayer 0 ('M' GDP) must not map to an MoE layer");

  // Generate deterministic Top-10 routed experts using NORMALIZED_SIGMOID router.
  std::vector<float> logits(kMoeNumRoutedExperts, -2.0f);
  std::vector<float> bias(kMoeNumRoutedExperts, 0.0f);
  for (uint32_t i = 0U; i < 10U; ++i) {
    logits[i * 17U] = 3.0f - 0.1f * static_cast<float>(i);
  }
  const auto top10 = route_512_top10_normalized_sigmoid(logits.data(), bias.data());

  // Pass 1: all 10 experts start cold in DDR5 RAM (access count becomes 1 < threshold 2).
  HybridMoeLayerPlan plan1{};
  check(planner.plan_moe_layer_dispatch(0U, top10, &plan1) == BackendStatus::Ok,
        "Pass 1 plan must succeed");
  check(plan1.vram_hot_ids.empty(), "Pass 1: all 10 experts should initially be cold in DDR5");
  check(plan1.ram_cold_ids.size() == kMoeTopK, "Pass 1: all 10 experts should go to CPU cold pool");
  check(plan1.promote_to_vram_ids.empty(), "Pass 1: no promotions yet before threshold=2");

  // Pass 2: same 10 experts accessed again -> served from DDR5 on this pass, promoted to VRAM LRU.
  HybridMoeLayerPlan plan2{};
  check(planner.plan_moe_layer_dispatch(0U, top10, &plan2) == BackendStatus::Ok,
        "Pass 2 plan must succeed");
  check(plan2.ram_cold_ids.size() == kMoeTopK, "Pass 2: served from DDR5 while promoting");
  check(plan2.promote_to_vram_ids.size() == kMoeTopK,
        "Pass 2: all 10 experts should trigger VRAM promotion");
  check(planner.layer_cache(0U).hot_count() == kMoeTopK,
        "Pass 2: layer 0 hot_count should now be 10");

  // Pass 3: same 10 experts are now hot in RX 7800 XT VRAM.
  HybridMoeLayerPlan plan3{};
  check(planner.plan_moe_layer_dispatch(0U, top10, &plan3) == BackendStatus::Ok,
        "Pass 3 plan must succeed");
  check(plan3.vram_hot_ids.size() == kMoeTopK, "Pass 3: all 10 experts should hit RX 7800 XT VRAM");
  check(plan3.ram_cold_ids.empty(), "Pass 3: zero cold experts on warm repeat");

  // Pass 4: mixed batch (5 already-hot + 5 never-seen cold experts).
  std::array<RoutedExpertPick, kMoeTopK> mixed{};
  for (uint32_t k = 0U; k < 5U; ++k) {
    mixed[k] = top10[k];
  }
  for (uint32_t k = 5U; k < kMoeTopK; ++k) {
    mixed[k] = RoutedExpertPick{static_cast<uint16_t>(300U + k), 0.25f};
  }
  HybridMoeLayerPlan plan4{};
  check(planner.plan_moe_layer_dispatch(0U, mixed, &plan4) == BackendStatus::Ok,
        "Pass 4 mixed plan must succeed");
  check(plan4.vram_hot_ids.size() == 5U, "Pass 4: exactly 5 experts routed to GPU VRAM");
  check(plan4.ram_cold_ids.size() == 5U, "Pass 4: exactly 5 experts routed to CPU DDR5");
  check(plan4.vram_hot_ids.size() + plan4.ram_cold_ids.size() == kMoeTopK,
        "Hot + Cold partition must always sum to Top-10");

  // Trigger LRU eviction (capacity = 16) by promoting 12 more distinct cold experts.
  for (uint32_t pass = 0U; pass < 2U; ++pass) {
    std::array<RoutedExpertPick, kMoeTopK> fresh{};
    for (uint32_t k = 0U; k < kMoeTopK; ++k) {
      fresh[k] = RoutedExpertPick{static_cast<uint16_t>(400U + k), 0.316f};
    }
    HybridMoeLayerPlan tmp{};
    check(planner.plan_moe_layer_dispatch(0U, fresh, &tmp) == BackendStatus::Ok,
          "LRU eviction stress plan must succeed");
  }
  check(planner.layer_cache(0U).hot_count() <= cfg.vram_hot_experts_per_layer,
        "Hot count must never exceed VRAM capacity after LRU eviction");
  check(planner.verify_all_layers_zero_ssd(),
        "0-SSD conservation invariant must hold across all 28 MoE layers");
}

void test_pinned_h2d_ring_buffer_lifecycle() {
  PinnedH2DRingBuffer ring;
  constexpr uint32_t kSlots = 4U;
  constexpr uint64_t kSlotBytes = 256ULL;

  check(ring.init(kSlots, kSlotBytes) == BackendStatus::Ok, "Ring buffer init must succeed");
  check(ring.capacity() == kSlots && ring.free_count() == kSlots,
        "Fresh ring buffer must have all slots free");

  check(ring.init(1U, std::numeric_limits<uint64_t>::max()) == BackendStatus::InvalidArgument,
        "Unrepresentable H2D slot size must fail before allocation");
  check(ring.init(2U, static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) ==
            BackendStatus::InvalidArgument,
        "Unrepresentable aggregate H2D size must fail before allocation");
  check(ring.capacity() == kSlots && ring.slot_bytes() == kSlotBytes,
        "Invalid replacement must preserve the existing ring");
  check(ring.stage_and_enqueue_h2d(0U, 0U, nullptr, kSlotBytes, nullptr) == BackendStatus::InvalidArgument &&
            ring.free_count() == kSlots,
        "Null payload must not publish stale bytes or reserve a slot");

  std::array<PromotionTicket, kSlots> tickets{};
  for (uint32_t i = 0U; i < kSlots; ++i) {
    std::vector<uint8_t> payload(kSlotBytes, static_cast<uint8_t>(0xA0U + i));
    const BackendStatus st = ring.stage_and_enqueue_h2d(
        i, static_cast<uint16_t>(10U + i), payload.data(), kSlotBytes, nullptr, &tickets[i]);
    check(st == BackendStatus::Ok, "Staging within capacity must succeed");
    const uint8_t* staged = ring.inspect_slot_bytes(tickets[i].slot_index);
    check(staged != nullptr && staged[0] == static_cast<uint8_t>(0xA0U + i) &&
              staged[kSlotBytes - 1U] == static_cast<uint8_t>(0xA0U + i),
          "Pinned staging slot must preserve exact payload bytes");
  }

  check(ring.in_flight_count() == kSlots && ring.free_count() == 0U,
        "Full ring buffer must report 0 free slots");

  check(ring.init(kSlots, kSlotBytes) == BackendStatus::RingBufferFull &&
            ring.in_flight_count() == kSlots,
        "Ring reconfiguration must not discard in-flight transfers");

  // Backpressure test: 5th enqueue must fail with RingBufferFull (no unbounded allocation).
  std::vector<uint8_t> extra(kSlotBytes, uint8_t{0xFFU});
  check(ring.stage_and_enqueue_h2d(4U, 99U, extra.data(), kSlotBytes, nullptr) ==
            BackendStatus::RingBufferFull,
        "Full ring buffer must return RingBufferFull");

  // Reject oversized payload.
  check(ring.stage_and_enqueue_h2d(0U, 1U, extra.data(), kSlotBytes + 1ULL, nullptr) ==
            BackendStatus::InvalidArgument,
        "Oversized payload must return InvalidArgument");

  // Retire one slot and verify wrap-around reuse.
  check(ring.retire_slot(tickets[0].slot_index) == BackendStatus::Ok, "Retire slot 0 must succeed");
  check(ring.free_count() == 1U, "One slot must be free after retiring slot 0");
  PromotionTicket reused{};
  check(ring.stage_and_enqueue_h2d(5U, 123U, extra.data(), kSlotBytes, nullptr, &reused) ==
            BackendStatus::Ok,
        "Re-enqueue after retirement must succeed");
  check(reused.slot_index == tickets[0].slot_index, "Ring buffer must reuse retired slot");

  check(ring.drain_all() == BackendStatus::Ok, "drain_all must succeed");
  check(ring.in_flight_count() == 0U && ring.free_count() == kSlots,
        "drain_all must return all slots to Free");
  check(ring.total_promotions_completed() == 5ULL,
        "Total completed promotions must equal 5");
  check(ring.total_promoted_bytes() == 5ULL * kSlotBytes,
        "Total promoted bytes must match 5 * slot_bytes");
}

void test_concurrent_hybrid_moe_execution_parity() {
  HybridBudgetConfig cfg{};
  cfg.vram_hot_experts_per_layer = 32U;
  cfg.h2d_ring_slots = 8U;
  cfg.cpu_worker_threads = 4U;
  cfg.promote_threshold = 2U;

  HybridBackendCoordinator coord;
  // Use compact 1 KiB staging slots in host contract test to keep test memory tiny.
  check(coord.init(cfg, 1024ULL) == BackendStatus::Ok, "Coordinator init must succeed");

  constexpr uint32_t kTestDim = 128U;
  std::vector<float> shared_out(kTestDim, 0.0f);
  std::vector<float> shortcut(kTestDim, 0.0f);
  for (uint32_t d = 0U; d < kTestDim; ++d) {
    shared_out[d] = 0.05f * static_cast<float>(d + 1U);
    shortcut[d] = -0.02f * static_cast<float>(d);
  }

  // Deterministic synthetic expert output generator (identical formula for GPU-hot & CPU-cold).
  auto eval_expert = [kTestDim](uint32_t layer, uint16_t eid, float* out) {
    const float base = 0.01f * static_cast<float>(eid + 1U) + 0.1f * static_cast<float>(layer + 1U);
    for (uint32_t d = 0U; d < kTestDim; ++d) {
      out[d] = base * std::sin(0.03f * static_cast<float>(d + eid));
    }
  };

  std::atomic<uint32_t> gpu_calls{0U};
  std::atomic<uint32_t> cpu_calls{0U};

  ExpertEvalFn gpu_fn = [&](uint32_t layer, uint16_t eid, float* out) {
    gpu_calls.fetch_add(1U, std::memory_order_relaxed);
    eval_expert(layer, eid, out);
  };
  ExpertEvalFn cpu_fn = [&](uint32_t layer, uint16_t eid, float* out) {
    cpu_calls.fetch_add(1U, std::memory_order_relaxed);
    eval_expert(layer, eid, out);
  };

  std::array<RoutedExpertPick, kMoeTopK> top10{};
  for (uint32_t k = 0U; k < kMoeTopK; ++k) {
    top10[k] = RoutedExpertPick{static_cast<uint16_t>(20U + k * 7U), 0.316f};
  }

  // Compute sequential reference output.
  std::vector<float> ref_out(kTestDim, 0.0f);
  for (uint32_t k = 0U; k < kMoeTopK; ++k) {
    std::vector<float> tmp(kTestDim, 0.0f);
    eval_expert(3U, top10[k].expert_id, tmp.data());
    for (uint32_t d = 0U; d < kTestDim; ++d) {
      ref_out[d] = std::fma(top10[k].weight, tmp[d], ref_out[d]);
    }
  }
  for (uint32_t d = 0U; d < kTestDim; ++d) {
    ref_out[d] += shared_out[d] + shortcut[d];
  }

  // Without a staging provider, repeated hot-looking IDs remain CPU-only.
  for (int i = 0; i < 3; ++i) {
    std::vector<float> out(kTestDim, 0.0f);
    HybridMoeLayerPlan plan{};
    check(coord.execute_hybrid_moe_token(4U, top10, gpu_fn, cpu_fn, shared_out.data(),
              shortcut.data(), out.data(), kTestDim, true, &plan) == BackendStatus::Ok &&
          plan.vram_hot_ids.empty() && plan.promote_to_vram_ids.empty() &&
          plan.ram_cold_ids.size() == kMoeTopK,
          "No device-ready promotion should be simulated without a payload provider");
  }
  check(coord.stats().h2d_promotions_enqueued == 0ULL,
        "Missing weights must not enqueue a transfer");
  check(coord.init(cfg, 1024ULL) == BackendStatus::Ok, "Reset host simulation after CPU-only contract");
  gpu_calls.store(0U);
  cpu_calls.store(0U);

  const std::array<uint8_t, 1024U> test_weights{};
  const auto lookup = [&](uint32_t, uint16_t, uint64_t* bytes) -> const void* {
    *bytes = test_weights.size();
    return test_weights.data();
  };

  // Run 3 tokens on MoE layer 3:
  //   Token 0: all 10 cold on CPU pool
  //   Token 1: all 10 cold on CPU pool + promoted to VRAM (8 staged + 2 backpressured or drained)
  //   Token 2: all 10 hot on GPU path
  for (uint32_t tok = 0U; tok < 3U; ++tok) {
    std::vector<float> out(kTestDim, 0.0f);
    HybridMoeLayerPlan plan{};
    const BackendStatus st = coord.execute_hybrid_moe_token(
        3U, top10, gpu_fn, cpu_fn, shared_out.data(), shortcut.data(),
        out.data(), kTestDim, true, &plan, lookup);
    check(st == BackendStatus::Ok, "Hybrid MoE token execution must succeed");

    float max_err = 0.0f;
    for (uint32_t d = 0U; d < kTestDim; ++d) {
      max_err = std::max(max_err, std::fabs(out[d] - ref_out[d]));
    }
    check(max_err < 1e-5f, "Hybrid GPU+CPU output must match sequential reference within 1e-5");

    if (tok == 1U) {
      check(coord.h2d_ring().drain_all() == BackendStatus::Ok,
            "Draining H2D promotion ring after token 1 must succeed");
    }
  }

  check(gpu_calls.load() == 10U, "Token 2 must execute all 10 promoted experts on GPU hot path");
  check(cpu_calls.load() == 20U, "Tokens 0 & 1 must execute 20 cold experts on CPU AVX-512 pool");
  check(coord.stats().moe_layers_executed == 3ULL, "Stats must record 3 MoE layer executions");
  check(coord.stats().h2d_promotions_enqueued == 8ULL,
        "Ring capacity 8 should enqueue 8 promotions on token 1");
  check(coord.stats().h2d_promotions_backpressured == 2ULL,
        "Remaining 2 promotions on token 1 should cleanly hit ring backpressure");
}

void test_wide_residual3_accum_contract() {
  constexpr uint32_t kToks = 4U;
  constexpr uint32_t kTestDim = 64U;
  const size_t stride = static_cast<size_t>(kToks) * static_cast<size_t>(kTestDim);

  std::vector<float> streams(kWideResiduals * stride, 1.0f);
  std::vector<float> delta(stride, 0.5f);
  std::vector<float> readout(stride, 0.0f);

  // Inject NaN/Inf to verify finite sanitization.
  streams[0] = std::numeric_limits<float>::quiet_NaN();
  delta[1] = std::numeric_limits<float>::infinity();

  const std::array<float, kWideResiduals> retention = {0.999f, 0.998f, 0.997f};
  const std::array<float, kWideResiduals> mix_in = {1.0f, 0.5f, 0.25f};
  const std::array<float, kWideResiduals> mix_out = {0.5f, 0.3f, 0.2f};

  check(wide_residual3_accum_host_ref(streams.data(), delta.data(), retention.data(),
                                      mix_in.data(), mix_out.data(), readout.data(),
                                      kToks, kTestDim) == BackendStatus::Ok,
        "Wide-residual 3-stream accumulation must succeed");

  // Check element 0 (stream 0 was NaN -> sanitized to 0, updated = 0 + 1.0 * 0.5 = 0.5)
  check(std::isfinite(streams[0]) && std::fabs(streams[0] - 0.5f) < 1e-6f,
        "NaN stream state must be sanitized to 0 before retention update");
  // Check element 1 (delta was +Inf -> sanitized to 0, stream 0 = 0.999 * 1.0 = 0.999)
  check(std::isfinite(streams[1]) && std::fabs(streams[1] - 0.999f) < 1e-6f,
        "Inf branch_delta must be sanitized to 0");
  // Check clean element 2
  const float s0 = 0.999f * 1.0f + 1.0f * 0.5f;
  const float s1 = 0.998f * 1.0f + 0.5f * 0.5f;
  const float s2 = 0.997f * 1.0f + 0.25f * 0.5f;
  const float expected_ro = 0.5f * s0 + 0.3f * s1 + 0.2f * s2;
  check(std::fabs(readout[2] - expected_ro) < 1e-5f,
        "Wide-residual 3-stream weighted readout must match exact FMA formula");

  // Null streams must be rejected.
  check(wide_residual3_accum_host_ref(nullptr, delta.data(), nullptr, nullptr, nullptr,
                                      readout.data(), kToks, kTestDim) ==
            BackendStatus::InvalidArgument,
        "Null streams pointer must return InvalidArgument");
}

void test_phase5_gdp_bf16_gated_norm_and_alias_guard() {
  HybridBudgetConfig cfg{};
  cfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(cfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 5 GDP test");

  // 1a. BF16 conv-state decode fusion (rollback_replay_active=false, n_tokens=1)
  constexpr uint32_t kBatch = 1U;
  constexpr uint32_t kCh = 32U;
  std::vector<float> x_in(kBatch * kCh, 0.75f);
  std::vector<bf16_t> state_bf16(kBatch * kCh * 3U, f32_to_bf16_rne(0.25f));
  std::vector<float> state_f32(kBatch * kCh * 3U, 0.25f);
  std::vector<float> weight(kCh * 4U, 0.5f);
  std::vector<float> bias(kCh, 0.1f);
  std::vector<float> y_out(kBatch * kCh, 0.0f);

  ConvStatePrecision selected_prec = ConvStatePrecision::F32_RollbackSafe;
  GdpBf16GatedNormDispatchDesc conv_bf16{};
  conv_bf16.op = GdpBf16GatedNormOp::ConvStateBf16OrF32Rollback;
  conv_bf16.x_in = x_in.data();
  conv_bf16.conv_state_bf16 = state_bf16.data();
  conv_bf16.weight = weight.data();
  conv_bf16.bias = bias.data();
  conv_bf16.y_out = y_out.data();
  conv_bf16.batch_size = kBatch;
  conv_bf16.channels = kCh;
  conv_bf16.apply_silu = true;
  conv_bf16.rollback_replay_active = false;
  conv_bf16.n_tokens = 1U;
  conv_bf16.selected_precision_out = &selected_prec;

  check(coord.dispatch_gdp_bf16_gated_norm(conv_bf16) == BackendStatus::Ok,
        "BF16 single-token conv-state decode fusion must succeed");
  check(selected_prec == ConvStatePrecision::BF16_DecodeFused,
        "Single-token non-rollback must select BF16_DecodeFused");
  check(std::isfinite(y_out[0]) && y_out[0] > 0.0f,
        "BF16 conv-state output must be finite and positive");
  check(coord.dispatch_stats().gdp_bf16_conv_fused_calls == 1ULL,
        "Telemetry must count BF16 conv-state fused invocation");

  // 1b. F32 rollback guard (#34787): rollback_replay_active=true forces F32 path
  GdpBf16GatedNormDispatchDesc conv_rb = conv_bf16;
  conv_rb.conv_state_f32 = state_f32.data();
  conv_rb.rollback_replay_active = true;
  conv_rb.n_tokens = 1U;
  check(coord.dispatch_gdp_bf16_gated_norm(conv_rb) == BackendStatus::Ok,
        "F32 rollback path must succeed when rollback_replay_active=true");
  check(selected_prec == ConvStatePrecision::F32_RollbackSafe,
        "rollback_replay_active=true must force F32_RollbackSafe");

  // Multi-token (n_tokens=4) also forces F32 rollback path
  conv_rb.rollback_replay_active = false;
  conv_rb.n_tokens = 4U;
  check(coord.dispatch_gdp_bf16_gated_norm(conv_rb) == BackendStatus::Ok,
        "Multi-token conv-state must route to F32 rollback path");
  check(selected_prec == ConvStatePrecision::F32_RollbackSafe,
        "n_tokens != 1 must force F32_RollbackSafe");
  check(coord.dispatch_stats().gdp_bf16_conv_f32_rollback_calls == 2ULL,
        "Telemetry must count both F32 rollback invocations");

  // 1c. GDP BF16 prologue fusion (#34787)
  constexpr uint32_t kHeads = 4U;
  constexpr uint32_t kQkDim = 64U;
  std::vector<float> q_in(kHeads * kQkDim, 0.5f);
  std::vector<float> k_in(kHeads * kQkDim, -0.25f);
  std::vector<float> alpha_in(kHeads, 0.2f);
  std::vector<float> beta_raw(kHeads, 0.0f);
  std::vector<bf16_t> q_out_bf16(kHeads * kQkDim, 0U);
  std::vector<bf16_t> k_out_bf16(kHeads * kQkDim, 0U);
  std::vector<float> gate_out(kHeads, 0.0f);
  std::vector<float> beta_out(kHeads, 0.0f);

  GdpBf16GatedNormDispatchDesc prologue{};
  prologue.op = GdpBf16GatedNormOp::PrologueBf16;
  prologue.q_in = q_in.data();
  prologue.k_in = k_in.data();
  prologue.alpha_in = alpha_in.data();
  prologue.beta_raw = beta_raw.data();
  prologue.q_out_bf16 = q_out_bf16.data();
  prologue.k_out_bf16 = k_out_bf16.data();
  prologue.gate_out = gate_out.data();
  prologue.beta_out = beta_out.data();
  prologue.batch_size = 1U;
  prologue.num_heads = kHeads;
  prologue.qk_dim = kQkDim;
  prologue.q_scale = 1.0f;
  prologue.k_scale = 1.0f;
  check(coord.dispatch_gdp_bf16_gated_norm(prologue) == BackendStatus::Ok,
        "GDP BF16 prologue fusion must succeed");
  check(std::fabs(beta_out[0] - 0.5f) < 1e-5f, "sigmoid(0) in prologue must equal 0.5");
  check(gate_out[0] <= 0.0f && gate_out[0] >= -20.0f, "Softplus decay gate must lie in [-20, 0]");
  check(coord.dispatch_stats().gdp_bf16_prologue_calls == 1ULL,
        "Telemetry must count GDP BF16 prologue invocation");

  // 1d. RMS norm gated W32 (#34808) — disjoint, exact-alias in-place, and partial-overlap rejection
  constexpr uint32_t kRows = 2U;
  constexpr uint32_t kDimN = 64U;
  std::vector<float> norm_x(kRows * kDimN + 4U, 1.5f);
  std::vector<float> norm_w(kDimN, 1.0f);
  std::vector<float> norm_g(kRows * kDimN, 0.8f);
  std::vector<float> norm_out(kRows * kDimN, 0.0f);

  GdpBf16GatedNormDispatchDesc rms_desc{};
  rms_desc.op = GdpBf16GatedNormOp::RmsNormGatedW32;
  rms_desc.x_in = norm_x.data();
  rms_desc.weight = norm_w.data();
  rms_desc.gate_in = norm_g.data();
  rms_desc.out = norm_out.data();
  rms_desc.num_rows = kRows;
  rms_desc.dim = kDimN;
  rms_desc.rms_eps = 1.0e-6f;
  rms_desc.gate_op = GateUnaryOp::SiLU;
  check(coord.dispatch_gdp_bf16_gated_norm(rms_desc) == BackendStatus::Ok,
        "Disjoint RMS norm gated W32 must succeed");

  // Exact alias (out == x_in) is allowed for elementwise in-place fusion
  std::vector<float> inplace_x(norm_x.begin(), norm_x.begin() + static_cast<std::ptrdiff_t>(kRows * kDimN));
  rms_desc.x_in = inplace_x.data();
  rms_desc.out = inplace_x.data();
  rms_desc.gate_op = GateUnaryOp::Sigmoid;
  check(coord.dispatch_gdp_bf16_gated_norm(rms_desc) == BackendStatus::Ok,
        "Exact-alias in-place RMS norm gated W32 must succeed");

  // Partial overlap (out == x_in + 1) MUST be rejected by alias-safety guard
  rms_desc.x_in = norm_x.data();
  rms_desc.out = norm_x.data() + 1;
  check(coord.dispatch_gdp_bf16_gated_norm(rms_desc) == BackendStatus::AliasSafetyViolation,
        "Partial-overlap RMS norm gated W32 must be rejected with AliasSafetyViolation");
  check(coord.dispatch_stats().gdp_rms_norm_gated_calls == 2ULL,
        "Telemetry must count only the 2 valid RMS norm gated calls");
  check(coord.dispatch_stats().gdp_alias_safety_rejections == 1ULL,
        "Telemetry must count partial-overlap alias rejection");

  // 1e. Strided output gate (#34808) — valid strided disjoint vs unsafe non-contiguous same-base alias
  std::vector<float> mul_in(32U, 2.0f);
  std::vector<float> strided_gate(64U, 0.5f);
  std::vector<float> strided_out(32U, 0.0f);

  StridedView4D view{};
  view.ne[0] = 8U;
  view.ne[1] = 4U;
  view.ne[2] = 1U;
  view.ne[3] = 1U;
  view.stride[0] = 2ULL;  // non-contiguous stride
  view.stride[1] = 16ULL;
  view.stride[2] = 64ULL;
  view.stride[3] = 64ULL;
  view.offset = 0ULL;

  GdpBf16GatedNormDispatchDesc strided_desc{};
  strided_desc.op = GdpBf16GatedNormOp::ContUnaryMulStridedW32;
  strided_desc.mul_in = mul_in.data();
  strided_desc.gate_base = strided_gate.data();
  strided_desc.gate_buffer_bytes = strided_gate.size() * sizeof(float);
  strided_desc.gate_view = view;
  strided_desc.out = strided_out.data();
  strided_desc.gate_op = GateUnaryOp::Sigmoid;
  check(coord.dispatch_gdp_bf16_gated_norm(strided_desc) == BackendStatus::Ok,
        "Disjoint strided output gate must succeed");
  check(coord.dispatch_stats().gdp_cont_unary_mul_strided_calls == 1ULL,
        "Telemetry must count strided output gate invocation");

  // Same-base alias on non-contiguous strided view must be rejected
  strided_desc.out = strided_gate.data();
  strided_desc.gate_buffer_bytes = strided_out.size() * sizeof(float);
  check(coord.dispatch_gdp_bf16_gated_norm(strided_desc) == BackendStatus::AliasSafetyViolation,
        "Non-contiguous same-base strided alias must be rejected");
  check(coord.dispatch_stats().gdp_alias_safety_rejections == 2ULL,
        "Telemetry must count second alias-safety rejection");
}

void test_phase5_dsa_prefill_fused_dispatch() {
  HybridBudgetConfig cfg{};
  cfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(cfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 5 DSA prefill test");

  // 2a. dsaSparseMqaPrefill MTP fast path (0 < T < 16) and long prefill path (T >= 16)
  constexpr uint32_t kHeads = 2U;
  constexpr uint32_t kHeadDim = 64U;
  constexpr uint32_t kTAll = 32U;
  constexpr uint32_t kTopK = 8U;

  std::vector<float> k_cache(kTAll * kHeadDim, 0.2f);
  std::vector<float> v_cache(kTAll * kHeadDim, 0.5f);

  auto run_mqa = [&](uint32_t t_q, hip_gfx1101::DsaPrefillPath expected_path) {
    std::vector<float> q(t_q * kHeads * kHeadDim, 0.1f);
    std::vector<int32_t> k_idx(t_q * kTopK, 0);
    for (uint32_t t = 0U; t < t_q; ++t) {
      for (uint32_t s = 0U; s < kTopK; ++s) {
        k_idx[t * kTopK + s] = static_cast<int32_t>(s % kTAll);
      }
    }
    std::vector<float> out(t_q * kHeads * kHeadDim, 0.0f);
    hip_gfx1101::DsaSparseMqaPrefillStats mqa_stats{};

    DsaPrefillFusedDispatchDesc desc{};
    desc.op = DsaPrefillFusedOp::DsaSparseMqaPrefill;
    desc.q = q.data();
    desc.k_cache = k_cache.data();
    desc.v_cache = v_cache.data();
    desc.k_idx = k_idx.data();
    desc.out = out.data();
    desc.num_q_tokens = t_q;
    desc.num_heads = kHeads;
    desc.head_dim = kHeadDim;
    desc.t_all = kTAll;
    desc.kv_stride = kHeadDim;
    desc.topk = kTopK;
    desc.q_offset = 10U;
    desc.sm_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    desc.causal = true;
    desc.mqa_stats_out = &mqa_stats;

    check(coord.dispatch_dsa_prefill_fused(desc) == BackendStatus::Ok,
          "dsaSparseMqaPrefill dispatch must succeed");
    check(mqa_stats.path == expected_path, "dsaSparseMqaPrefill must select expected path");
    check(mqa_stats.scratch_bytes == 0ULL, "Zero-copy prefill must use 0 scratch bytes");
    check(std::isfinite(out[0]) && std::fabs(out[0] - 0.5f) < 1e-4f,
          "Uniform V=0.5 attention output must equal 0.5");
  };

  run_mqa(4U, hip_gfx1101::DsaPrefillPath::kMtpVerifyFast);
  run_mqa(20U, hip_gfx1101::DsaPrefillPath::kFusedFlashLongPrefill);
  check(coord.dispatch_stats().dsa_sparse_mqa_prefill_calls == 2ULL,
        "Telemetry must count both dsaSparseMqaPrefill calls");
  check(coord.dispatch_stats().dsa_sparse_mqa_prefill_mtp_fast_calls == 1ULL,
        "Telemetry must count 1 MTP fast-path call");

  // 2b. INDEXER_Q_TILE=512 tiled Lightning Indexer scoring with early causal tile-skip
  constexpr uint32_t kIdxQ = 16U;
  constexpr uint32_t kIdxTAll = 256U;  // 4 KV tiles of 64; q_offset=0 -> tiles 1..3 skipped!
  constexpr uint32_t kIdxHeads = 4U;
  constexpr uint32_t kIdxDim = 32U;
  constexpr uint32_t kIdxTopK = 8U;

  std::vector<float> q_idx(kIdxQ * kIdxHeads * kIdxDim, 0.25f);
  std::vector<float> k_idx_vecs(kIdxTAll * kIdxDim, 0.5f);
  std::vector<float> idx_w(kIdxQ * kIdxHeads, 1.0f);
  std::vector<int32_t> topk_idx(kIdxQ * kIdxTopK, -1);
  std::vector<float> topk_scores(kIdxQ * kIdxTopK, 0.0f);
  hip_gfx1101::DsaIndexerTiledStats idx_stats{};

  DsaPrefillFusedDispatchDesc idx_desc{};
  idx_desc.op = DsaPrefillFusedOp::DsaIndexerScoresTiled512;
  idx_desc.q_idx = q_idx.data();
  idx_desc.k_idx_vecs = k_idx_vecs.data();
  idx_desc.idx_head_weights = idx_w.data();
  idx_desc.topk_indices_out = topk_idx.data();
  idx_desc.topk_scores_out = topk_scores.data();
  idx_desc.num_q_tokens = kIdxQ;
  idx_desc.t_all = kIdxTAll;
  idx_desc.q_offset = 0U;
  idx_desc.num_idx_heads = kIdxHeads;
  idx_desc.idx_head_dim = kIdxDim;
  idx_desc.topk = kIdxTopK;
  idx_desc.weights_per_token = true;
  idx_desc.use_relu = true;
  idx_desc.causal = true;
  idx_desc.indexer_stats_out = &idx_stats;

  check(coord.dispatch_dsa_prefill_fused(idx_desc) == BackendStatus::Ok,
        "INDEXER_Q_TILE=512 dispatch must succeed");
  check(idx_stats.q_tile_size == hip_gfx1101::kIndexerQTile,
        "Indexer q_tile_size must equal INDEXER_Q_TILE=512 at T_all=256");
  check(!idx_stats.materialized_3d_scores,
        "Indexer must never materialize 3D [T, H_idx, T_all] scores");
  check(idx_stats.skipped_causal_tile_pairs == 3ULL,
        "Early causal tile-skip must skip 3 future KV tiles out of 4");
  check(topk_idx[0] == 0 && topk_idx[1] == -1,
        "Query token 0 under causal mask must only attend to position 0");
  check(coord.dispatch_stats().dsa_indexer_scores_tiled512_calls == 1ULL,
        "Telemetry must count tiled indexer invocation");
  check(coord.dispatch_stats().dsa_indexer_causal_tiles_skipped == 3ULL,
        "Telemetry must accumulate skipped causal tile pairs");

  // 2c. gdpConvSiluL2 strided depthwise causal Conv1d + SiLU + per-head L2-norm
  constexpr uint32_t kGdpToks = 4U;
  constexpr uint32_t kNumQkHeads = 2U;
  constexpr uint32_t kNumVHeads = 2U;
  constexpr uint32_t kQkDim = 32U;
  constexpr uint32_t kVDim = 32U;
  constexpr uint32_t kConvCh = (2U * kNumQkHeads * kQkDim) + (kNumVHeads * kVDim);
  constexpr uint32_t kProjStride = kConvCh + 16U;  // extra gate columns skipped zero-copy

  std::vector<float> in_proj(kGdpToks * kProjStride, 0.5f);
  std::vector<float> conv_w(kConvCh * 4U, 0.25f);
  std::vector<float> q_out(kGdpToks * kNumQkHeads * kQkDim, 0.0f);
  std::vector<float> k_out(kGdpToks * kNumQkHeads * kQkDim, 0.0f);
  std::vector<float> v_out(kGdpToks * kNumVHeads * kVDim, 0.0f);
  std::vector<float> conv_state_out(kConvCh * 3U, 0.0f);

  DsaPrefillFusedDispatchDesc gdp_desc{};
  gdp_desc.op = DsaPrefillFusedOp::GdpConvSiluL2Strided;
  gdp_desc.in_proj = in_proj.data();
  gdp_desc.conv_weight = conv_w.data();
  gdp_desc.q_out = q_out.data();
  gdp_desc.k_out = k_out.data();
  gdp_desc.v_out = v_out.data();
  gdp_desc.conv_state_out = conv_state_out.data();
  gdp_desc.num_tokens = kGdpToks;
  gdp_desc.in_proj_stride = kProjStride;
  gdp_desc.gdp_q_offset = 0U;
  gdp_desc.gdp_k_offset = kNumQkHeads * kQkDim;
  gdp_desc.gdp_v_offset = 2U * kNumQkHeads * kQkDim;
  gdp_desc.num_qk_heads = kNumQkHeads;
  gdp_desc.num_v_heads = kNumVHeads;
  gdp_desc.qk_dim = kQkDim;
  gdp_desc.v_dim = kVDim;

  check(coord.dispatch_dsa_prefill_fused(gdp_desc) == BackendStatus::Ok,
        "gdpConvSiluL2 dispatch must succeed");
  float q_norm_sq = 0.0f;
  for (uint32_t d = 0U; d < kQkDim; ++d) {
    q_norm_sq += q_out[d] * q_out[d];
  }
  check(std::fabs(q_norm_sq - 1.0f) < 1e-3f,
        "gdpConvSiluL2 Q head output must be L2-normalized to unit norm");
  check(coord.dispatch_stats().gdp_conv_silu_l2_strided_calls == 1ULL,
        "Telemetry must count gdpConvSiluL2 invocation");
}

void test_phase5_qwen4_inline_kv_attention_and_reuse_bridge() {
  HybridBudgetConfig cfg{};
  cfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(cfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Qwen4 reuse test");

  // Verify Qwen4 reuse bridge lane planners on gfx1101 Wave32
  Gfx1101ReuseBridgeConfig rcfg{};
  rcfg.enable_l1_fused_gemv = true;
  rcfg.enable_l2_wmma_prefill = true;
  rcfg.enable_l3_k8v4_hadamard = true;
  rcfg.enable_l8_hybrid_traits = true;
  rcfg.l4_verify.enable_smallbatch_verify = true;
  coord.configure_qwen4_reuse_bridge(rcfg);

  const auto l1_plan = plan_l1_fused_gemv(coord.qwen4_reuse_bridge_config(), GgmlQuantId::IQ2_S, kDim, 768U, 1U);
  const auto l2_plan = plan_l2_wmma_prefill(coord.qwen4_reuse_bridge_config(), GgmlQuantId::Q4_K, 64U, 768U, kDim);
  const auto l3_plan = plan_l3_k8v4_split_kv(coord.qwen4_reuse_bridge_config(), 2048U, kDsaNumHeads, 1U, kDsaHeadDim);
  const auto l4_plan = plan_l4_spec_verify_smallbatch(coord.qwen4_reuse_bridge_config(), GgmlQuantId::Q8_0, kDim, 1024U, 4U);
  const auto l8_sum = build_l8_hybrid_attn_reuse_summary(coord.qwen4_reuse_bridge_config());
  check(l1_plan.valid && l2_plan.valid && l3_plan.valid && l4_plan.valid && l8_sum.valid,
        "All Qwen4 gfx1101 reuse bridge lanes (L1/L2/L3/L4/L8) must produce valid plans");

  // Verify inline quantized KV dequant-in-attention for Q8_0, Q4_0, and F8_E4M3 with kv_rows gather
  constexpr uint32_t kPoolRows = 16U;
  constexpr uint32_t kKvHeads = 2U;
  constexpr uint32_t kQHeads = 4U;
  constexpr uint32_t kHeadDim = 64U;
  const std::array<int32_t, 6> kv_rows = {12, 3, 9, 0, 15, 7};
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::mt19937 rng(42U);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  std::vector<float> q_in(kQHeads * kHeadDim);
  for (float& v : q_in) v = dist(rng);

  // Disabled-by-default check
  {
    QuantizedKvPool pool{};
    check(pool.init(KvCacheQuantType::F8_E4M3, KvCacheQuantType::F8_E4M3, kPoolRows, kKvHeads, kHeadDim),
          "KV pool init must succeed");
    std::vector<float> out(kQHeads * kHeadDim, 0.0f);
    InlineKvAttnStatus ist = InlineKvAttnStatus::Ok;
    Qwen4InlineKvAttnDispatchDesc d{};
    d.cfg.enable_inline_dequant_attn = false;
    d.q_in = q_in.data();
    d.pool = &pool;
    d.kv_rows = kv_rows;
    d.n_kv_active = static_cast<uint32_t>(kv_rows.size());
    d.n_head = kQHeads;
    d.attn_scale = scale;
    d.out = out.data();
    d.inline_status_out = &ist;
    check(coord.dispatch_qwen4_inline_kv_attention(d) == BackendStatus::DisabledByConfig,
          "Disabled inline KV attention config must return DisabledByConfig");
    check(ist == InlineKvAttnStatus::DisabledByConfig,
          "Inline status must report DisabledByConfig");
  }

  const std::array<KvCacheQuantType, 3> quant_types = {
      KvCacheQuantType::Q8_0,
      KvCacheQuantType::Q4_0,
      KvCacheQuantType::F8_E4M3,
  };

  uint64_t expected_saved_total = 0ULL;
  for (KvCacheQuantType qt : quant_types) {
    QuantizedKvPool pool{};
    check(pool.init(qt, qt, kPoolRows, kKvHeads, kHeadDim), "QuantizedKvPool init must succeed");
    for (uint32_t r = 0U; r < kPoolRows; ++r) {
      for (uint32_t h = 0U; h < kKvHeads; ++h) {
        std::vector<float> kv(kHeadDim);
        std::vector<float> vv(kHeadDim);
        for (uint32_t d = 0U; d < kHeadDim; ++d) {
          kv[d] = dist(rng);
          vv[d] = dist(rng);
        }
        check(pool.write_row(r, h, kv.data(), vv.data()), "Pool row write must succeed");
      }
    }

    std::vector<float> out_inline(kQHeads * kHeadDim, 0.0f);
    std::vector<float> out_unfused(kQHeads * kHeadDim, 0.0f);
    KvScratchSavingsReport savings{};
    uint64_t unfused_scratch = 0ULL;

    Qwen4InlineKvAttnDispatchDesc desc{};
    desc.cfg.enable_inline_dequant_attn = true;
    desc.cfg.enable_multislot_kv_rows = true;
    desc.cfg.wmma_fp16_fragment_round = true;
    desc.cfg.k_type = qt;
    desc.cfg.v_type = qt;
    desc.q_in = q_in.data();
    desc.pool = &pool;
    desc.kv_rows = kv_rows;
    desc.n_kv_active = static_cast<uint32_t>(kv_rows.size());
    desc.n_head = kQHeads;
    desc.attn_scale = scale;
    desc.out = out_inline.data();
    desc.savings_out = &savings;

    check(coord.dispatch_qwen4_inline_kv_attention(desc) == BackendStatus::Ok,
          "Qwen4 inline KV attention dispatch must succeed");
    check(flash_attention_unfused_fp16_materialized_ref(
              q_in.data(), pool, kv_rows, static_cast<uint32_t>(kv_rows.size()),
              kQHeads, scale, out_unfused.data(), &unfused_scratch) == InlineKvAttnStatus::Ok,
          "Unfused FP16 reference must succeed");

    float max_diff = 0.0f;
    for (size_t i = 0U; i < out_inline.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(out_inline[i] - out_unfused[i]));
    }
    check(max_diff < 1e-5f,
          "Inline quantized KV attention must match unfused FP16-materialized reference within 1e-5");
    check(savings.total_scratch_saved_bytes == unfused_scratch && unfused_scratch > 0ULL,
          "Reported FP16 scratch savings must exactly match eliminated scratch bytes");
    expected_saved_total += savings.total_scratch_saved_bytes;
  }

  check(coord.dispatch_stats().qwen4_inline_kv_attention_calls == 3ULL,
        "Telemetry must count all 3 quantized inline KV attention dispatches (Q8_0/Q4_0/F8_E4M3)");
  check(coord.dispatch_stats().qwen4_inline_kv_scratch_saved_bytes == expected_saved_total,
        "Telemetry must accumulate total saved FP16 KV scratch bytes");
}

void test_phase6_descriptors_capabilities_and_telemetry() {
  // Verify kernel registry completeness
  check(kHipKernelRegistry.size() == static_cast<std::size_t>(HipKernelId::Count),
        "Kernel registry must cover all HipKernelId entries");
  for (std::size_t i = 0U; i < kHipKernelRegistry.size(); ++i) {
    const HipKernelRegistryEntry* e = get_hip_kernel_entry(static_cast<HipKernelId>(i));
    check(e != nullptr && !e->name.empty() && e->wave32_required && e->zero_ssd_safe,
          "Every kernel registry entry must be valid, Wave32, and 0-SSD safe");
  }

  // Verify ROCm 10.2 gfx1101 Phase 6 capability resolution
  Phase6RoutingConfig rocm102_cfg{};
  const uint32_t all_caps = resolve_phase6_capabilities(rocm102_cfg);
  check(all_caps == phase6_flag_bits(Phase6CapabilityFlag::AllRocm102Gfx1101),
        "Default ROCm 10.2 gfx1101 config must enable all 4 Phase 6 capabilities");
  check(has_phase6_capability_flag(all_caps, Phase6CapabilityFlag::GdpWmmaChunkPrefill) &&
            has_phase6_capability_flag(all_caps, Phase6CapabilityFlag::DsaGfx11SplitKSafe) &&
            has_phase6_capability_flag(all_caps, Phase6CapabilityFlag::TopKStridedSafeGate) &&
            has_phase6_capability_flag(all_caps, Phase6CapabilityFlag::Int64IndexerOffset1M),
        "All 4 Phase 6 flags must be individually queryable");

  // Non-ROCm-10.2, non-gfx11, and Wave64 configs must disable Phase 6 capabilities
  Phase6RoutingConfig old_rocm = rocm102_cfg;
  old_rocm.rocm_minor = 1U;
  check(resolve_phase6_capabilities(old_rocm) == 0U, "ROCm 10.1 must not advertise Phase 6 caps");

  Phase6RoutingConfig wrong_arch = rocm102_cfg;
  wrong_arch.gcn_arch_name = "gfx90a";
  check(resolve_phase6_capabilities(wrong_arch) == 0U, "Non-gfx11 arch must disable Phase 6 caps");

  Phase6RoutingConfig wave64 = rocm102_cfg;
  wave64.warp_size = 64U;
  check(resolve_phase6_capabilities(wave64) == 0U, "Wave64 must disable Phase 6 caps");

  // Coordinator Phase 6 capability-gated hook routing + telemetry
  HybridBudgetConfig bcfg{};
  bcfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(bcfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 6 test");

  // Unregistered hook must return UnsupportedCapability
  check(coord.dispatch_phase6_kernel(HipKernelId::GdpWmmaChunkPrefill, nullptr) ==
            BackendStatus::UnsupportedCapability,
        "Unregistered Phase 6 hook must return UnsupportedCapability");

  uint32_t hook_hits = 0U;
  auto dummy_hook = [](const void*, void* ctx) -> BackendStatus {
    auto* counter = static_cast<uint32_t*>(ctx);
    ++(*counter);
    return BackendStatus::Ok;
  };
  Phase6DispatchHooks hooks{};
  hooks.gdp_wmma_chunk_prefill = dummy_hook;
  hooks.dsa_gfx11_splitk_safe = dummy_hook;
  hooks.topk_strided_safe_gate = dummy_hook;
  hooks.int64_indexer_offset_1m = dummy_hook;
  hooks.user_ctx = &hook_hits;
  coord.register_phase6_hooks(hooks);

  check(coord.dispatch_phase6_kernel(HipKernelId::GdpWmmaChunkPrefill, nullptr) == BackendStatus::Ok,
        "GdpWmmaChunkPrefill hook dispatch must succeed");
  check(coord.dispatch_phase6_kernel(HipKernelId::DsaGfx11SplitKSafe, nullptr) == BackendStatus::Ok,
        "DsaGfx11SplitKSafe hook dispatch must succeed");
  check(coord.dispatch_phase6_kernel(HipKernelId::TopKStridedSafeGate, nullptr) == BackendStatus::Ok,
        "TopKStridedSafeGate hook dispatch must succeed");
  check(coord.dispatch_phase6_kernel(HipKernelId::Int64IndexerOffset1M, nullptr) == BackendStatus::Ok,
        "Int64IndexerOffset1M hook dispatch must succeed");
  check(hook_hits == 4U, "All 4 registered Phase 6 hooks must have executed once");

  // Disabling a single capability flag blocks that hook cleanly
  Phase6RoutingConfig partial_cfg = rocm102_cfg;
  partial_cfg.enable_topk_strided_safe_gate = false;
  coord.configure_phase6_routing(partial_cfg);
  check(!coord.has_phase6_capability(Phase6CapabilityFlag::TopKStridedSafeGate),
        "TopKStridedSafeGate must be cleared when disabled in routing config");
  check(coord.dispatch_phase6_kernel(HipKernelId::TopKStridedSafeGate, nullptr) ==
            BackendStatus::UnsupportedCapability,
        "Disabled Phase 6 capability must reject dispatch");

  check(coord.dispatch_stats().phase6_gdp_wmma_chunk_prefill_calls == 1ULL &&
            coord.dispatch_stats().phase6_dsa_gfx11_splitk_safe_calls == 1ULL &&
            coord.dispatch_stats().phase6_topk_strided_safe_gate_calls == 1ULL &&
            coord.dispatch_stats().phase6_int64_indexer_offset_1m_calls == 1ULL &&
            coord.dispatch_stats().total_dispatches() == 4ULL,
        "HipDispatchStats must accurately record all 4 Phase 6 dispatches");

  coord.reset_dispatch_stats();
  check(coord.dispatch_stats().total_dispatches() == 0ULL,
        "reset_dispatch_stats must zero all telemetry counters");
  HipDispatchStats counts;
  counts.dequant_gemv_calls=1;
  counts.rope_calls=2;
  counts.decode_fastpath_submissions=3;
  check(counts.total_dispatches()==6ULL,"GPU submission counters counted once");
  counts.reset();
  check(counts.total_dispatches()==0ULL,"GPU submission counters reset");

}

void test_phase6_live_wired_gdp_wmma_and_dsa_splitk_safe() {
  HybridBudgetConfig bcfg{};
  bcfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(bcfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 6 live test");

  // 1. Live-wired dispatch_gdp_wmma_chunk_prefill (vllm#75390)
  {
    constexpr int32_t kNumSeqs = 1;
    constexpr int32_t kSeqLen = 72;  // 2 chunks: 64 + 8
    constexpr int32_t kHeads = 2;
    constexpr int32_t kKDim = 16;
    constexpr int32_t kVDim = 16;
    const std::array<int32_t, 2> cu_seqlens = {0, kSeqLen};

    std::vector<float> q(static_cast<size_t>(kSeqLen * kHeads * kKDim), 0.1f);
    std::vector<float> k(static_cast<size_t>(kSeqLen * kHeads * kKDim), 0.15f);
    std::vector<float> v(static_cast<size_t>(kSeqLen * kHeads * kVDim), 0.25f);
    std::vector<float> g(static_cast<size_t>(kSeqLen * kHeads), -0.05f);
    std::vector<float> beta(static_cast<size_t>(kSeqLen * kHeads), 0.2f);
    std::vector<float> o_wmma(static_cast<size_t>(kSeqLen * kHeads * kVDim), 0.0f);
    std::vector<float> o_scalar(static_cast<size_t>(kSeqLen * kHeads * kVDim), 0.0f);
    std::vector<float> final_state(static_cast<size_t>(kNumSeqs * kHeads * kKDim * kVDim), 0.0f);
    std::vector<float> ckpts;
    GdpWmmaLdsBudget lds_budget{};

    GdpWmmaChunkPrefillDispatchDesc desc{};
    desc.cfg.num_heads = kHeads;
    desc.cfg.k_dim = kKDim;
    desc.cfg.v_dim = kVDim;
    desc.cfg.chunk_size = 64;
    desc.cfg.force_scalar = false;
    desc.cfg.wmma_dtype = GdpWmmaInputDtype::FP16;
    desc.cfg.checkpoint_interval = 1;
    desc.q_in = q.data();
    desc.k_in = k.data();
    desc.v_in = v.data();
    desc.g_in = g.data();
    desc.beta_in = beta.data();
    desc.cu_seqlens = cu_seqlens.data();
    desc.num_seqs = kNumSeqs;
    desc.o_out = o_wmma.data();
    desc.final_state_out = final_state.data();
    desc.checkpoint_h_out = &ckpts;
    desc.lds_budget_out = &lds_budget;

    check(coord.dispatch_gdp_wmma_chunk_prefill(desc) == BackendStatus::Ok,
          "Live-wired dispatch_gdp_wmma_chunk_prefill (FP16 WMMA) must succeed");
    check(lds_budget.fits_gfx1101_64kib && lds_budget.within_32kib_sweetspot,
          "GDP WMMA LDS budget must fit within 32 KiB sweetspot on gfx1101");
    check(!ckpts.empty(), "Prefill checkpoints must be populated when checkpoint_interval == 1");

    // Compare against F32 scalar fallback
    desc.cfg.force_scalar = true;
    desc.o_out = o_scalar.data();
    desc.checkpoint_h_out = nullptr;
    check(coord.dispatch_gdp_wmma_chunk_prefill(desc) == BackendStatus::Ok,
          "Live-wired dispatch_gdp_wmma_chunk_prefill (force_scalar=true) must succeed");
    float max_diff = 0.0f;
    for (size_t i = 0U; i < o_wmma.size(); ++i) {
      check(std::isfinite(o_wmma[i]) && std::isfinite(o_scalar[i]),
            "GDP WMMA and scalar outputs must be finite");
      max_diff = std::max(max_diff, std::fabs(o_wmma[i] - o_scalar[i]));
    }
    check(max_diff < 1e-2f, "GDP WMMA FP16 prefill must match F32 scalar fallback within 1e-2");
    check(coord.dispatch_stats().phase6_gdp_wmma_chunk_prefill_calls == 2ULL,
          "Telemetry must count both live GDP WMMA chunk prefill dispatches");
  }

  // 2. Live-wired dispatch_dsa_splitk_topk_safe: all 4 sub-ops
  {
    // 2a. Non-Po2 Split-K Decode (head_dim_qk = 96 non-Po2, num_selected_kv = 600 > 512)
    DsaSplitKDecodeConfig scfg{};
    scfg.batch_size = 1;
    scfg.num_heads = 2;
    scfg.head_dim_qk = 96;  // non-power-of-two
    scfg.head_dim_v = 64;
    scfg.num_selected_kv = 600;
    scfg.num_splits = 4;

    std::vector<float> q(static_cast<size_t>(scfg.num_heads * scfg.head_dim_qk), 0.12f);
    std::vector<float> k_cache(static_cast<size_t>(scfg.num_selected_kv * scfg.head_dim_qk), 0.08f);
    std::vector<float> v_cache(static_cast<size_t>(scfg.num_selected_kv * scfg.head_dim_v), 0.35f);
    std::vector<int32_t> topk_idx(static_cast<size_t>(scfg.num_selected_kv), 0);
    for (int32_t i = 0; i < scfg.num_selected_kv; ++i) {
      topk_idx[static_cast<size_t>(i)] = i;
    }
    std::vector<float> out_split(static_cast<size_t>(scfg.num_heads * scfg.head_dim_v), 0.0f);
    std::vector<float> out_ref(static_cast<size_t>(scfg.num_heads * scfg.head_dim_v), 0.0f);

    DsaSplitKTopKSafeDispatchDesc sdesc{};
    sdesc.op = DsaSplitKTopKSafeOp::SplitKDecode;
    sdesc.splitk_cfg = scfg;
    sdesc.q_in = q.data();
    sdesc.k_cache = k_cache.data();
    sdesc.v_cache = v_cache.data();
    sdesc.topk_indices = topk_idx.data();
    sdesc.out = out_split.data();

    check(coord.dispatch_dsa_splitk_topk_safe(sdesc) == BackendStatus::Ok,
          "Live-wired DSA SplitKDecode must succeed for non-Po2 head_dim > 512 tokens");
    check(dsa_gfx11_single_pass_decode_ref(q.data(), k_cache.data(), v_cache.data(),
                                           topk_idx.data(), out_ref.data(), scfg),
          "Single-pass reference decode must succeed");
    float max_err = 0.0f;
    for (size_t i = 0U; i < out_split.size(); ++i) {
      max_err = std::max(max_err, std::fabs(out_split[i] - out_ref[i]));
    }
    check(max_err < 1e-5f, "Split-K decode must match single-pass reference within 1e-5");

    // 2b. int64_t FP8 Indexer Logits (vllm#75400): row=2048 * stride=1,048,576 > INT32_MAX
    constexpr int32_t kIdxRows = 1;
    constexpr int32_t kIdxCols = 8;
    constexpr int32_t kIdxStride = 1048576;
    constexpr int32_t kIdxRowStart = 2048;
    constexpr int64_t kWindowBase = static_cast<int64_t>(kIdxRowStart) * static_cast<int64_t>(kIdxStride);
    std::vector<float> q_idx(static_cast<size_t>(kIdxRows * 2 * 4), 1.0f);
    std::vector<float> hw(static_cast<size_t>(kIdxRows * 2), 0.5f);
    std::vector<uint8_t> k_fp8(static_cast<size_t>(kIdxCols * 4), 0x38U);  // 1.0 in E4M3FN
    std::vector<float> logits_win(static_cast<size_t>(kIdxCols), 0.0f);
    int64_t max_off = 0;

    DsaSplitKTopKSafeDispatchDesc idesc{};
    idesc.op = DsaSplitKTopKSafeOp::Fp8IndexerLogitsI64;
    idesc.q_idx = q_idx.data();
    idesc.head_weights = hw.data();
    idesc.k_idx_fp8 = k_fp8.data();
    idesc.logits_out = logits_win.data();
    idesc.logits_window_base_i64 = kWindowBase;
    idesc.logits_window_len = kIdxCols;
    idesc.row_start = kIdxRowStart;
    idesc.num_rows = kIdxRows;
    idesc.num_cols = kIdxCols;
    idesc.row_stride = kIdxStride;
    idesc.idx_heads = 2;
    idesc.idx_dim = 4;
    idesc.k_scale = 1.0f;
    idesc.max_computed_offset_i64_out = &max_off;

    check(coord.dispatch_dsa_splitk_topk_safe(idesc) == BackendStatus::Ok,
          "Live-wired Fp8IndexerLogitsI64 at 1M context offset must succeed");
    check(max_off > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
          "Computed int64_t indexer offset must exceed INT32_MAX without overflow");

    // 256 MB cap rejection check on oversized [num_rows, num_cols]
    DsaSplitKTopKSafeDispatchDesc over_cap = idesc;
    over_cap.num_rows = 1024;
    over_cap.num_cols = 131072;  // 1024 * 131072 * 4 = 512 MiB > 256 MiB cap
    check(coord.dispatch_dsa_splitk_topk_safe(over_cap) == BackendStatus::BudgetExceeded,
          "Fp8IndexerLogitsI64 exceeding 256 MiB cap must return BudgetExceeded");

    // 2c. Non-Donating RMSNorm (vllm#75400): residual untouched + alias rejection
    constexpr int32_t kNormRows = 2;
    constexpr int32_t kNormDim = 16;
    std::vector<float> x_in(static_cast<size_t>(kNormRows * kNormDim), 0.5f);
    std::vector<float> res_in(static_cast<size_t>(kNormRows * kNormDim), 1.25f);
    const std::vector<float> res_orig = res_in;
    std::vector<float> w_norm(static_cast<size_t>(kNormDim), 1.0f);
    std::vector<float> norm_out(static_cast<size_t>(kNormRows * kNormDim), 0.0f);

    DsaSplitKTopKSafeDispatchDesc ndesc{};
    ndesc.op = DsaSplitKTopKSafeOp::NonDonatingRmsNorm;
    ndesc.x_in = x_in.data();
    ndesc.residual_in = res_in.data();
    ndesc.weight = w_norm.data();
    ndesc.norm_out = norm_out.data();
    ndesc.num_rows = kNormRows;
    ndesc.dim = kNormDim;
    ndesc.shortcut_moe_pos1 = true;

    check(coord.dispatch_dsa_splitk_topk_safe(ndesc) == BackendStatus::Ok,
          "Live-wired NonDonatingRmsNorm must succeed on disjoint output");
    check(res_in == res_orig, "NonDonatingRmsNorm must leave residual_in bit-for-bit untouched");

    // Overlapping residual_in == norm_out must fail with AliasSafetyViolation
    ndesc.norm_out = res_in.data();
    check(coord.dispatch_dsa_splitk_topk_safe(ndesc) == BackendStatus::AliasSafetyViolation,
          "NonDonatingRmsNorm with aliased residual must return AliasSafetyViolation");

    // 2d. TopKPerRowDecode strided safety gate (vllm#69176)
    std::vector<float> strided_logits = {0.1f, 99.0f, 3.5f, 88.0f, 1.2f, 77.0f, 5.0f, 66.0f};
    std::array<int32_t, 2> topk_out_idx = {-1, -1};
    std::array<float, 2> topk_out_val = {0.0f, 0.0f};
    TopKDecodeRoute route = TopKDecodeRoute::FastSplitContiguous;

    DsaSplitKTopKSafeDispatchDesc tdesc{};
    tdesc.op = DsaSplitKTopKSafeOp::TopKPerRowDecode;
    tdesc.topk_logits = strided_logits.data();
    tdesc.topk_indices_out = topk_out_idx.data();
    tdesc.topk_values_out = topk_out_val.data();
    tdesc.num_rows = 1;
    tdesc.width = 4;
    tdesc.stride0 = 8;
    tdesc.stride1 = 2;  // strided
    tdesc.topk_k = 2;
    tdesc.selected_route_out = &route;

    check(coord.dispatch_dsa_splitk_topk_safe(tdesc) == BackendStatus::Ok,
          "Live-wired strided TopKPerRowDecode must succeed");
    check(route == TopKDecodeRoute::UnsplitSingleBlockStrided,
          "Strided TopKPerRowDecode must select UnsplitSingleBlockStrided");
    check(topk_out_idx[0] == 3 && topk_out_idx[1] == 1,
          "Strided TopKPerRowDecode must return exact indices {3, 1}");
    check(select_topk_per_row_decode_route(262144, 1) == TopKDecodeRoute::FastSplitContiguous &&
              select_topk_per_row_decode_route(262144, 2) == TopKDecodeRoute::UnsplitSingleBlockStrided,
          "Width >= 200k must split ONLY when stride1 == 1 and stay unsplit when stride1 != 1");
  }
}

void test_phase7_gdp_fused_gates_decode_contract() {
  HybridBudgetConfig bcfg{};
  bcfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(bcfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 7 GDP test");

  constexpr uint32_t kBatch = 1U;
  constexpr uint32_t kSpecLen = 4U;  // spec_len = 1..4
  constexpr uint32_t kHeads = 2U;
  constexpr uint32_t kDk = 8U;
  constexpr uint32_t kDv = 8U;
  const uint32_t total_toks = kBatch * kSpecLen;

  std::vector<float> q(static_cast<size_t>(total_toks * kHeads * kDk), 0.5f);
  std::vector<float> k(static_cast<size_t>(total_toks * kHeads * kDk), 0.25f);
  std::vector<float> v(static_cast<size_t>(total_toks * kHeads * kDv), 1.0f);
  std::vector<float> z(static_cast<size_t>(total_toks * kHeads * kDv), 1.0f);
  std::vector<float> alpha(static_cast<size_t>(total_toks * kHeads), 0.1f);
  std::vector<float> beta_raw(static_cast<size_t>(total_toks * kHeads), 0.0f);
  std::vector<float> ssm_state(static_cast<size_t>(kBatch * kHeads * kDk * kDv), 0.0f);
  std::vector<float> out(static_cast<size_t>(total_toks * kHeads * kDv), -1.0f);

  // Token 0: active, Token 1: PAD_SLOT_ID (-1), Token 2: NULL_BLOCK_ID (0), Token 3: active
  const std::array<int32_t, 4> slot_map = {10, kGdpPadSlotId, 12, 13};
  const std::array<int32_t, 4> blk_tbl = {1, 2, kGdpNullBlockId, 3};
  GdpFusedGatesDecodeStats gstats{};

  GdpFusedGatesDecodeDispatchDesc desc{};
  desc.q_in = q.data();
  desc.k_in = k.data();
  desc.v_in = v.data();
  desc.z_gate = z.data();
  desc.alpha_in = alpha.data();
  desc.beta_raw = beta_raw.data();
  desc.block_table = blk_tbl.data();
  desc.slot_mapping = slot_map.data();
  desc.ssm_state = ssm_state.data();
  desc.out = out.data();
  desc.batch_size = kBatch;
  desc.spec_len = kSpecLen;
  desc.num_heads = kHeads;
  desc.head_dim_k = kDk;
  desc.head_dim_v = kDv;
  desc.stats_out = &gstats;

  check(coord.dispatch_gdp_fused_gates_decode(desc) == BackendStatus::Ok,
        "dispatch_gdp_fused_gates_decode (spec_len=4) must succeed");
  check(gstats.launches_before == 19U && gstats.launches_after == 1U,
        "GDP fused gates decode must report 19->1 launch reduction");
  check(gstats.active_tokens == 2U && gstats.skipped_pad_slots == 1U &&
            gstats.skipped_null_blocks == 1U,
        "GDP fused gates decode must skip PAD_SLOT_ID=-1 and NULL_BLOCK_ID=0");
  check(out[0] > 0.0f && std::isfinite(out[0]), "Active token 0 output must be positive & finite");
  check(out[1U * kHeads * kDv] == 0.0f && out[2U * kHeads * kDv] == 0.0f,
        "Skipped PAD_SLOT_ID and NULL_BLOCK_ID outputs must be zeroed");
  check(coord.dispatch_stats().phase7_gdp_fused_gates_decode_calls == 1ULL &&
            coord.dispatch_stats().phase7_gdp_launches_saved == 18ULL,
        "Telemetry must record 1 fused call and 18 launches saved");

  // Reject out-of-range spec_len (0 and 5)
  desc.spec_len = 0U;
  check(coord.dispatch_gdp_fused_gates_decode(desc) == BackendStatus::InvalidArgument,
        "spec_len == 0 must be rejected");
  desc.spec_len = 5U;
  check(coord.dispatch_gdp_fused_gates_decode(desc) == BackendStatus::InvalidArgument,
        "spec_len == 5 (> 4) must be rejected");
}

void test_phase7_moe_wmma_mxfp4_and_warmup_contract() {
  HybridBudgetConfig bcfg{};
  bcfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(bcfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 7 MoE test");

  // 1. Startup RDNA3 WMMA Tile Warmup (vllm#69480: eliminates ~250 ms first-prefill stall)
  check(!coord.wmma_tiles_warmed(), "Tiles must not be marked warmed before warmup call");
  Rdna3WmmaWarmupReport wrep1{};
  check(coord.warmup_rdna3_wmma_tiles(Rdna3WmmaWarmupConfig{}, &wrep1) == BackendStatus::Ok,
        "warmup_rdna3_wmma_tiles must succeed");
  check(wrep1.tiles_warmed == 3U && wrep1.warmed_skinny_path && wrep1.warmed_narrow_path &&
            wrep1.warmed_wmma_16x16x16_path && !wrep1.already_warmed &&
            wrep1.estimated_stall_eliminated_ms == 250U,
        "Warmup must cover skinny, narrow, and WMMA 16x16x16 tiles and report 250 ms elimination");
  check(coord.wmma_tiles_warmed(), "Coordinator must report wmma_tiles_warmed() == true");

  // Second call without force_re_warmup is a fast no-op
  Rdna3WmmaWarmupReport wrep2{};
  check(coord.warmup_rdna3_wmma_tiles(Rdna3WmmaWarmupConfig{}, &wrep2) == BackendStatus::Ok,
        "Second warmup call must succeed as cached no-op");
  check(wrep2.already_warmed && wrep2.tiles_warmed == 0U,
        "Second warmup call must report already_warmed == true");
  check(coord.dispatch_stats().phase7_wmma_warmup_calls == 1ULL,
        "Cached warmup must not increment warmup call counter");

  // 2. MoE WMMA MXFP4 RDNA3 path selection (M<=5 vs 6<=M<16 vs M>=16) + CLAMPED_RELU2_NO_MUL
  constexpr uint32_t kN = 4U;
  constexpr uint32_t kK = 32U;
  // Packed E2M1 nibble 0x2 = +1.0f, 0xA = -1.0f; E8M0 = 127 -> scale = 1.0f
  std::vector<uint8_t> weights(kN * (kK / 2U), 0x22U);  // Row 0..3: all +1.0f
  // Make Row 1 all -1.0f (nibble 0xA -> 0xAA)
  std::fill(weights.begin() + static_cast<std::ptrdiff_t>(kK / 2U),
            weights.begin() + static_cast<std::ptrdiff_t>(2U * (kK / 2U)), uint8_t{0xAAU});
  std::vector<uint8_t> scales(kN * 1U, 127U);

  auto run_m = [&](uint32_t m_tokens, MoeWmmaMxfp4Path expected_path, float act_val) {
    std::vector<float> acts(static_cast<size_t>(m_tokens * kK), act_val);
    std::vector<float> out(static_cast<size_t>(m_tokens * kN), 0.0f);
    MoeWmmaMxfp4Stats mstats{};
    MoeWmmaMxfp4DispatchDesc mdesc{};
    mdesc.activations = acts.data();
    mdesc.mxfp4_weights = weights.data();
    mdesc.mxfp4_scales = scales.data();
    mdesc.output = out.data();
    mdesc.num_tokens_m = m_tokens;
    mdesc.out_features_n = kN;
    mdesc.in_features_k = kK;
    mdesc.activation = MoeActivationKind::ClampedRelu2NoMul;
    mdesc.relu2_clamp_max = 16.0f;
    mdesc.apply_activation = true;
    mdesc.stats_out = &mstats;

    check(coord.dispatch_moe_wmma_mxfp4_rdna3(mdesc) == BackendStatus::Ok,
          "dispatch_moe_wmma_mxfp4_rdna3 must succeed");
    check(mstats.selected_path == expected_path,
          "dispatch_moe_wmma_mxfp4_rdna3 must select expected M-regime path");
    check(mstats.bf16_hbm_materialized_bytes == 0ULL,
          "MXFP4 MoE must have zero BF16 HBM materialization");
    check(mstats.activation == MoeActivationKind::ClampedRelu2NoMul,
          "Activation must be CLAMPED_RELU2_NO_MUL");
    // Row 0 dot = 32 * act_val * 1.0 -> clamped_relu2
    const float raw0 = static_cast<float>(kK) * act_val;
    const float exp0 = std::min(raw0 * raw0, 16.0f);
    check(std::fabs(out[0] - exp0) < 1e-4f,
          "CLAMPED_RELU2_NO_MUL positive output must match min(x^2, 16.0)");
    // Row 1 dot = -32 * act_val < 0 -> clamped to 0.0
    check(out[1] == 0.0f, "CLAMPED_RELU2_NO_MUL negative output must be 0.0");
  };

  run_m(1U, MoeWmmaMxfp4Path::SkinnyDecodeMLe5, 0.0625f);   // dot = 2.0 -> relu2 = 4.0
  run_m(5U, MoeWmmaMxfp4Path::SkinnyDecodeMLe5, 0.25f);     // dot = 8.0 -> clamped to 16.0
  run_m(6U, MoeWmmaMxfp4Path::NarrowTiledM6To15, 0.0625f);  // dot = 2.0 -> 4.0
  run_m(15U, MoeWmmaMxfp4Path::NarrowTiledM6To15, 0.25f);   // dot = 8.0 -> 16.0
  run_m(16U, MoeWmmaMxfp4Path::Wmma16x16x16MGe16, 0.0625f); // dot = 2.0 -> 4.0
  run_m(32U, MoeWmmaMxfp4Path::Wmma16x16x16MGe16, 0.25f);   // dot = 8.0 -> 16.0

  check(coord.dispatch_stats().phase7_moe_wmma_mxfp4_calls == 6ULL &&
            coord.dispatch_stats().phase7_moe_skinny_decode_calls == 2ULL &&
            coord.dispatch_stats().phase7_moe_narrow_tiled_calls == 2ULL &&
            coord.dispatch_stats().phase7_moe_wmma_16x16x16_calls == 2ULL,
        "Telemetry must record 2 skinny, 2 narrow tiled, and 2 WMMA 16x16x16 MoE calls");
}

void test_phase7_fp8_mqa_layout_cap_and_mtp_shortcut_guard() {
  HybridBudgetConfig bcfg{};
  bcfg.cpu_worker_threads = 2U;
  HybridBackendCoordinator coord;
  check(coord.init(bcfg, 1024ULL) == BackendStatus::Ok, "Coordinator init for Phase 7 layout/MTP test");

  // 1. Default cache_layout = "NORMAL" + max_abs_err <= 3.58e-7 + VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 256
  const Fp8PagedMqaLogitsConfig& mqa_cfg = coord.fp8_paged_mqa_logits_config();
  check(mqa_cfg.cache_layout == "NORMAL", "Default ROCm FP8 paged MQA cache_layout must be NORMAL");
  check(mqa_cfg.sparse_indexer_max_logits_mb == 256U,
        "Default VLLM_SPARSE_INDEXER_MAX_LOGITS_MB must be 256");
  check(mqa_cfg.max_abs_err_budget <= 3.58e-7f + 1e-12f,
        "ROCm FP8 paged MQA NORMAL max_abs_err budget must be <= 3.58e-7");
  check(is_normal_fp8_paged_mqa_layout("NORMAL") && !is_normal_fp8_paged_mqa_layout("SHUFFLED"),
        "Layout validator must accept NORMAL and reject SHUFFLED");
  check(parse_sparse_indexer_max_logits_mb("256") == 256U &&
            parse_sparse_indexer_max_logits_mb("512") == 512U &&
            parse_sparse_indexer_max_logits_mb("invalid", 256U) == 256U &&
            parse_sparse_indexer_max_logits_mb(nullptr, 256U) == 256U,
        "Safe strtol parser for VLLM_SPARSE_INDEXER_MAX_LOGITS_MB must handle valid and invalid strings");
  // At 128K context (131072), 256 MiB / (131072 * 4B) = 512 query rows max
  check(compute_capped_indexer_q_rows(131072U, 256U) == 512U,
        "256 MiB cap at 128K context must bound query rows to 512");
  check(validate_fp8_paged_mqa_logits_config(mqa_cfg, 512U, 131072U),
        "512 x 131072 FP32 logits (exact 256 MiB) must pass cap check");
  check(!validate_fp8_paged_mqa_logits_config(mqa_cfg, 513U, 131072U),
        "513 x 131072 FP32 logits (> 256 MiB) must fail cap check");
  Fp8PagedMqaLogitsConfig shuffled_cfg = mqa_cfg;
  shuffled_cfg.cache_layout = "SHUFFLED";
  check(!validate_fp8_paged_mqa_logits_config(shuffled_cfg, 1U, 1024U),
        "Non-NORMAL cache_layout must be rejected");

  // 2. MTP Shortcut Pre-Norm Ordering Guard (Mistral5#13)
  std::array<float, 32> residual_buf{};
  std::array<float, 32> shortcut_buf{};

  // 2a. Correct order: mlp.shortcut_norm(residual) BEFORE in-place post_attention_layernorm
  MtpShortcutPreNormGuardState good_state{};
  good_state.shortcut_moe_pos1 = true;
  good_state.in_place_post_attn_norm = true;
  good_state.residual_ptr = residual_buf.data();
  good_state.shortcut_out_ptr = shortcut_buf.data();
  good_state.tensor_bytes = residual_buf.size() * sizeof(float);

  check(coord.enforce_mtp_shortcut_pre_norm_order(
            &good_state, MtpShortcutNormStep::ShortcutNormCompleted) == BackendStatus::Ok,
        "Running mlp.shortcut_norm(residual) first with disjoint output must succeed");
  check(coord.enforce_mtp_shortcut_pre_norm_order(
            &good_state, MtpShortcutNormStep::PostAttentionLayernormCompleted) == BackendStatus::Ok,
        "Running in-place post_attention_layernorm AFTER shortcut_norm must succeed");
  check(good_state.ordering_violations == 0ULL, "Valid ordering must record 0 violations");

  // 2b. Violation: in-place post_attention_layernorm attempted BEFORE mlp.shortcut_norm(residual)
  MtpShortcutPreNormGuardState bad_order{};
  bad_order.shortcut_moe_pos1 = true;
  bad_order.in_place_post_attn_norm = true;
  bad_order.residual_ptr = residual_buf.data();
  bad_order.shortcut_out_ptr = shortcut_buf.data();
  bad_order.tensor_bytes = residual_buf.size() * sizeof(float);

  check(coord.enforce_mtp_shortcut_pre_norm_order(
            &bad_order, MtpShortcutNormStep::PostAttentionLayernormCompleted) ==
            BackendStatus::AliasSafetyViolation,
        "In-place post_attention_layernorm BEFORE shortcut_norm must return AliasSafetyViolation");
  check(bad_order.ordering_violations == 1ULL, "Ordering violation counter must increment");

  // 2c. Violation: shortcut_norm output aliases residual buffer
  MtpShortcutPreNormGuardState aliased_out = bad_order;
  aliased_out.step = MtpShortcutNormStep::NotStarted;
  aliased_out.shortcut_out_ptr = residual_buf.data();
  check(coord.enforce_mtp_shortcut_pre_norm_order(
            &aliased_out, MtpShortcutNormStep::ShortcutNormCompleted) ==
            BackendStatus::AliasSafetyViolation,
        "Shortcut norm writing into aliased residual buffer must return AliasSafetyViolation");

  check(coord.dispatch_stats().phase7_mtp_shortcut_order_checks == 4ULL &&
            coord.dispatch_stats().phase7_mtp_shortcut_order_violations == 2ULL,
        "Telemetry must record 4 MTP shortcut checks and 2 violations");
}

} // namespace

int main() {
  test_launch_dims_bounds_contract();
  test_zero_ssd_budget_enforcement();
  test_hybrid_moe_split_and_lru_promotion();
  test_pinned_h2d_ring_buffer_lifecycle();
  test_concurrent_hybrid_moe_execution_parity();
  test_wide_residual3_accum_contract();
  test_phase5_gdp_bf16_gated_norm_and_alias_guard();
  test_phase5_dsa_prefill_fused_dispatch();
  test_phase5_qwen4_inline_kv_attention_and_reuse_bridge();
  test_phase6_descriptors_capabilities_and_telemetry();
  test_phase6_live_wired_gdp_wmma_and_dsa_splitk_safe();
  test_phase7_gdp_fused_gates_decode_contract();
  test_phase7_moe_wmma_mxfp4_and_warmup_contract();
  test_phase7_fp8_mqa_layout_cap_and_mtp_shortcut_guard();

  if (g_failures > 0) {
    std::cerr << "FAILED: " << g_failures << " of " << g_checks << " contract check(s) failed.\n";
    return EXIT_FAILURE;
  }
  std::cout << "[PASS] All " << g_checks
            << " RDNA3 gfx1101 Hybrid GPU+CPU Backend Contract checks passed (14 test suites).\n";
  return EXIT_SUCCESS;
}
