#include "engine/gpu_mcu/r24_micro_fsm_lifecycle.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace strata::r24::gpu_mcu;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    ++g_failures;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct MockDeviceWorker {
  FsmControlBlock* control{nullptr};
  FsmLdsArena arena{};
  DeviceFsmHooks hooks{};
  bool hang_on_boot{false};
  bool hang_on_stop{false};
  std::atomic<bool> force_terminate_thread{false};
  std::thread worker{};

  void start_thread() {
    worker = std::thread([this]() {
      if (hang_on_boot) {
        while (!force_terminate_thread.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return;
      }

      control->started.store(static_cast<std::uint32_t>(FsmStartState::kRunning),
                             std::memory_order_release);

      std::uint32_t last_epoch = 0u;
      while (!force_terminate_thread.load(std::memory_order_acquire)) {
        if (control->stop_requested.load(std::memory_order_acquire) != 0u) {
          if (hang_on_stop) {
            // Simulate wedged GPU-MCU that never acknowledges stop
            while (!force_terminate_thread.load(std::memory_order_acquire)) {
              std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            return;
          }
          break;
        }

        const std::uint32_t req_epoch = control->epoch.load(std::memory_order_acquire);
        if (req_epoch != 0u && req_epoch != last_epoch) {
          last_epoch = req_epoch;
          const FsmFaultCode fault = execute_epoch_in_lds(arena, *control, req_epoch, hooks);
          if (fault != FsmFaultCode::kNone) {
            control->fault_layer.store(arena.run_ctx.fault_layer, std::memory_order_release);
            control->fault_node.store(arena.run_ctx.fault_node, std::memory_order_release);
            control->fault_code.store(static_cast<std::uint32_t>(fault),
                                      std::memory_order_release);
          } else {
            control->completed_epoch.store(req_epoch, std::memory_order_release);
          }
          continue;
        }

        std::this_thread::sleep_for(std::chrono::microseconds(hooks.idle_poll_sleep_us));
      }

      control->started.store(static_cast<std::uint32_t>(FsmStartState::kStopped),
                             std::memory_order_release);
    });
  }

  void join_thread() {
    force_terminate_thread.store(true, std::memory_order_release);
    if (worker.joinable()) {
      worker.join();
    }
  }

  ~MockDeviceWorker() { join_thread(); }
};

FsmLdsArena make_40_layer_arena() {
  FsmLdsArena arena{};
  arena.config.num_layers = kDefaultModelLayers;  // 40 layers
  arena.config.num_nodes = 8u;
  arena.config.num_variants = 4u;
  arena.config.spin_limit = 8192u;
  arena.config.wgp_count = kRdna3WgpCount;
  arena.config.wave_size = kRdna3WaveSize;

  // Populate VariantTable
  for (std::uint32_t v = 0u; v < 4u; ++v) {
    arena.variant_table[v].kernel_object = 0x10000000ULL + static_cast<std::uint64_t>(v) * 0x1000ULL;
    arena.variant_table[v].private_segment_size = 64u;
    arena.variant_table[v].group_segment_size = 4096u;
    arena.variant_table[v].grid_size_x = 30u * 256u;
    arena.variant_table[v].workgroup_size_x = 256u;
    arena.variant_table[v].workgroup_size_y = 1u;
    arena.variant_table[v].workgroup_size_z = 1u;
    arena.variant_table[v].setup_dims = 1u;
  }

  // Populate KernargSource
  arena.kernarg_sources[0].base_ptr = 0x20000000ULL;
  arena.kernarg_sources[0].layer_stride_bytes = 256u;
  arena.kernarg_sources[0].size_bytes = 128u;
  arena.kernarg_sources[1].base_ptr = 0x30000000ULL;
  arena.kernarg_sources[1].layer_stride_bytes = 512u;
  arena.kernarg_sources[1].size_bytes = 256u;

  // Populate RetainedPackets
  arena.retained_packets[0].header = 0x1402u;
  arena.retained_packets[1].header = 0x1402u;

  // PlanNodes exercising all 13 instruction flags
  // Node 0: In-WGP Router + DynamicMoE
  arena.plan_nodes[0].node_id = 0u;
  arena.plan_nodes[0].flags = kNodeInWgpRouter | kNodeDynamicMoE;
  arena.plan_nodes[0].variant_idx = 0u;
  arena.plan_nodes[0].aux_param0 = 2u;

  // Node 1: Dispatch (chain capable)
  arena.plan_nodes[1].node_id = 1u;
  arena.plan_nodes[1].flags = kNodeDispatch | kNodeChainCapable;
  arena.plan_nodes[1].packet_idx = 0u;
  arena.plan_nodes[1].variant_idx = 1u;
  arena.plan_nodes[1].kernarg_idx = 0u;

  // Node 2: WaitChain
  arena.plan_nodes[2].node_id = 2u;
  arena.plan_nodes[2].flags = kNodeWaitChain;
  arena.plan_nodes[2].wait_signal_slot = 0u;
  arena.plan_nodes[2].wait_expected_value = 1u;

  // Node 3: In-WGP Combine HC4 + ForceBarrier
  arena.plan_nodes[3].node_id = 3u;
  arena.plan_nodes[3].flags = kNodeInWgpCombineHc4 | kNodeForceBarrier;

  // Node 4: Dispatch + Wait (non-chain)
  arena.plan_nodes[4].node_id = 4u;
  arena.plan_nodes[4].flags = kNodeDispatch | kNodeWait;
  arena.plan_nodes[4].packet_idx = 1u;
  arena.plan_nodes[4].variant_idx = 2u;
  arena.plan_nodes[4].kernarg_idx = 1u;
  arena.plan_nodes[4].wait_signal_slot = 1u;
  arena.plan_nodes[4].wait_expected_value = 1u;

  // Node 5: SpecDraft + SpecAccept + MonitorSteer
  arena.plan_nodes[5].node_id = 5u;
  arena.plan_nodes[5].flags = kNodeInWgpSpecDraft | kNodeInWgpSpecAccept | kNodeInWgpMonitorSteer;
  arena.plan_nodes[5].aux_param1 = 0xA5u;

  // Node 6: LoopBranch (loop once back to node 5 -> total 2 passes of node 5 per layer)
  arena.plan_nodes[6].node_id = 6u;
  arena.plan_nodes[6].flags = kNodeLoopBranch;
  arena.plan_nodes[6].branch_target = 5u;
  arena.plan_nodes[6].aux_param0 = 1u;

  // Node 7: End
  arena.plan_nodes[7].node_id = 7u;
  arena.plan_nodes[7].flags = kNodeEnd;

  // Populate 40-layer schedule
  for (std::uint16_t l = 0u; l < static_cast<std::uint16_t>(kDefaultModelLayers); ++l) {
    arena.layer_schedule[l].layer_index = l;
    arena.layer_schedule[l].start_node = 0u;
    arena.layer_schedule[l].node_count = 8u;
    arena.layer_schedule[l].kv_slot_index = l;
    arena.layer_schedule[l].layer_flags = 1u;
    arena.layer_schedule[l].moe_route_mask = 0x3u;
    arena.layer_schedule[l].layer_weight_base = 0x80000000ULL + static_cast<std::uint64_t>(l) * 0x10000ULL;
    arena.layer_schedule[l].layer_kernarg_delta = static_cast<std::uint64_t>(l) * 16u;
  }

  return arena;
}

void test_lds_budget_and_alignment() {
  std::printf("=== Test 1: 64 KiB LDS Budget & Alignment ===\n");
  std::printf("  sizeof(FsmConfig)          = %zu B (align=%zu)\n", sizeof(FsmConfig), alignof(FsmConfig));
  std::printf("  sizeof(FsmRunContext)      = %zu B (align=%zu)\n", sizeof(FsmRunContext), alignof(FsmRunContext));
  std::printf("  sizeof(WgpMailbox)         = %zu B (align=%zu)\n", sizeof(WgpMailbox), alignof(WgpMailbox));
  std::printf("  sizeof(PlanNode[64])       = %zu B (align=%zu)\n", sizeof(PlanNode[kMaxPlanNodes]), alignof(PlanNode));
  std::printf("  sizeof(KernargSource[64])  = %zu B (align=%zu)\n", sizeof(KernargSource[kMaxKernargSources]), alignof(KernargSource));
  std::printf("  sizeof(VariantEntry[32])   = %zu B (align=%zu)\n", sizeof(VariantEntry[kMaxVariants]), alignof(VariantEntry));
  std::printf("  sizeof(AqlKernelDispatchPacket[32]) = %zu B (align=%zu)\n", sizeof(AqlKernelDispatchPacket[kMaxRetainedPackets]), alignof(AqlKernelDispatchPacket));
  std::printf("  sizeof(LayerSchedule[64])  = %zu B (align=%zu)\n", sizeof(LayerScheduleEntry[kMaxScheduleLayers]), alignof(LayerScheduleEntry));
  std::printf("  sizeof(scratch)            = %zu B\n", kFsmScratchBytes);
  std::printf("  sizeof(FsmLdsArena)        = %zu B (%.2f KiB / 64.00 KiB cap, %zu B headroom)\n",
              sizeof(FsmLdsArena), static_cast<double>(sizeof(FsmLdsArena)) / 1024.0,
              kRdna3MaxLdsBytes - sizeof(FsmLdsArena));

  CHECK(sizeof(FsmLdsArena) <= kRdna3MaxLdsBytes);
  CHECK(sizeof(FsmLdsArena) <= kCoreFsmLdsTargetBytes);
  CHECK(alignof(FsmLdsArena) >= 16u);
  CHECK(alignof(FsmControlBlock) >= 16u);

  // Verify all 13 node instruction flags are unique single-bit masks
  const std::uint32_t all_flags[] = {
      kNodeDispatch,        kNodeWait,             kNodeWaitChain,      kNodeChainCapable,
      kNodeForceBarrier,    kNodeDynamicMoE,       kNodeInWgpRouter,    kNodeInWgpCombineHc4,
      kNodeInWgpSpecAccept, kNodeInWgpSpecDraft,   kNodeInWgpMonitorSteer, kNodeLoopBranch,
      kNodeEnd,
  };
  std::uint32_t combined = 0u;
  for (std::uint32_t f : all_flags) {
    CHECK(f != 0u);
    CHECK((f & (f - 1u)) == 0u);
    CHECK((combined & f) == 0u);
    combined |= f;
  }

  // Verify default lifecycle timeout contract values
  const LifecycleConfig def_cfg{};
  CHECK(def_cfg.boot_timeout_ms == 2000u);
  CHECK(def_cfg.exec_timeout_mtp_ms == 10000u);
  CHECK(def_cfg.exec_timeout_batch_ms == 15000u);
  CHECK(def_cfg.stop_timeout_ms == 5000u);
  CHECK(def_cfg.stop_retry_timeout_ms == 5000u);

  // Verify non-zero 32-bit epoch wraparound
  CHECK(next_nonzero_epoch(0u) == 1u);
  CHECK(next_nonzero_epoch(1u) == 2u);
  CHECK(next_nonzero_epoch(std::numeric_limits<std::uint32_t>::max()) == 1u);
}

void test_wait_chain_backoff_policy() {
  std::printf("=== Test 2: 3-Stage WaitChain Backoff & Periodic Stop Poll ===\n");
  CHECK(wait_chain_sleep_units(0u) == 2u);
  CHECK(wait_chain_sleep_units(31u) == 2u);
  CHECK(wait_chain_sleep_units(32u) == 16u);
  CHECK(wait_chain_sleep_units(127u) == 16u);
  CHECK(wait_chain_sleep_units(128u) == 127u);
  CHECK(wait_chain_sleep_units(10000u) == 127u);

  // Stop requested observed at spin 4096 boundary
  WaitChainTelemetry stats{};
  const WaitChainOutcome stop_out = execute_wait_chain_backoff(
      10000u,
      []() noexcept { return false; },
      []() noexcept { return true; },
      [](std::uint32_t) noexcept {},
      &stats);
  CHECK(stop_out == WaitChainOutcome::kStopRequested);
  CHECK(stats.spins == 4096u);
  CHECK(stats.stop_polls == 1u);
  CHECK(stats.stage1_sleeps == 32u);
  CHECK(stats.stage2_sleeps == 96u);
  CHECK(stats.stage3_sleeps == 4096u - 128u);

  // Fault on spin limit
  WaitChainTelemetry fault_stats{};
  const WaitChainOutcome fault_out = execute_wait_chain_backoff(
      500u,
      []() noexcept { return false; },
      []() noexcept { return false; },
      [](std::uint32_t) noexcept {},
      &fault_stats);
  CHECK(fault_out == WaitChainOutcome::kSpinLimitFault);
  CHECK(fault_stats.spins == 500u);
  CHECK(fault_stats.stage1_sleeps == 32u);
  CHECK(fault_stats.stage2_sleeps == 96u);
  CHECK(fault_stats.stage3_sleeps == 500u - 128u);
}

void test_normal_boot_multi_epoch_stop_free() {
  std::printf("=== Test 3: Normal Boot -> Multi-Epoch -> Stop -> Drain -> Free ===\n");
  FsmControlBlock control{};
  FsmLdsArena arena = make_40_layer_arena();
  MockDeviceWorker device{};
  device.control = &control;
  device.arena = arena;

  std::atomic<int> drain_calls{0};
  std::atomic<int> free_vram_calls{0};
  std::atomic<int> free_queue_calls{0};
  std::atomic<int> free_code_calls{0};

  ResourceHandleSet handles{0x101u, 0x202u, 0x303u, 0x404u};
  RuntimeBackend backend{};
  backend.launch_resident_fsm = [&](FsmControlBlock*, const FsmLdsArena*) {
    device.start_thread();
    return true;
  };
  backend.drain_after_producer_stop = [&](std::uint64_t ctrl_q, std::uint64_t work_q) {
    CHECK(ctrl_q == 0x202u);
    CHECK(work_q == 0x303u);
    drain_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  backend.free_vram_arena = [&](std::uint64_t h) {
    CHECK(h == 0x101u);
    free_vram_calls.fetch_add(1, std::memory_order_relaxed);
  };
  backend.free_queue = [&](std::uint64_t) { free_queue_calls.fetch_add(1, std::memory_order_relaxed); };
  backend.free_code_object = [&](std::uint64_t h) {
    CHECK(h == 0x404u);
    free_code_calls.fetch_add(1, std::memory_order_relaxed);
  };

  LifecycleConfig cfg{};
  cfg.boot_timeout_ms = 500u;
  cfg.exec_timeout_mtp_ms = 2000u;
  cfg.exec_timeout_batch_ms = 3000u;
  cfg.stop_timeout_ms = 1000u;
  cfg.stop_retry_timeout_ms = 1000u;

  {
    MicroFsmController ctrl(&control, &arena, handles, backend, cfg);
    CHECK(ctrl.start() == LifecycleStatus::kOk);
    CHECK(ctrl.device_start_state() == FsmStartState::kRunning);
    CHECK(!ctrl.is_poisoned());

    const EpochResult ep1 = ctrl.run_epoch(ExecMode::kMtp);
    CHECK(ep1.status == LifecycleStatus::kOk);
    CHECK(ep1.epoch == 1u);

    const EpochResult ep2 = ctrl.run_epoch(ExecMode::kBatch);
    CHECK(ep2.status == LifecycleStatus::kOk);
    CHECK(ep2.epoch == 2u);

    const EpochResult ep3 = ctrl.run_epoch(ExecMode::kMtp);
    CHECK(ep3.status == LifecycleStatus::kOk);
    CHECK(ep3.epoch == 3u);

    CHECK(control.layers_completed.load(std::memory_order_acquire) == 3u * kDefaultModelLayers);
    CHECK(ctrl.stop() == LifecycleStatus::kOk);
    CHECK(ctrl.device_start_state() == FsmStartState::kStopped);
    CHECK(ctrl.is_drain_completed());
    CHECK(drain_calls.load() == 1);

    const QuarantineStatus q = ctrl.shutdown();
    CHECK(q == QuarantineStatus::kReleasedClean);
    CHECK(ctrl.is_released());
    CHECK(ctrl.shutdown() == QuarantineStatus::kAlreadyReleased);
  }

  CHECK(free_vram_calls.load() == 1);
  CHECK(free_queue_calls.load() == 2);
  CHECK(free_code_calls.load() == 1);
}

void test_boot_timeout_quarantine_zero_frees() {
  std::printf("=== Test 4: Boot Timeout Quarantine (0 Frees) ===\n");
  FsmControlBlock control{};
  FsmLdsArena arena = make_40_layer_arena();
  MockDeviceWorker device{};
  device.control = &control;
  device.arena = arena;
  device.hang_on_boot = true;

  std::atomic<int> total_frees{0};
  std::atomic<int> drain_calls{0};

  ResourceHandleSet handles{0xAAA1u, 0xAAA2u, 0xAAA3u, 0xAAA4u};
  RuntimeBackend backend{};
  backend.launch_resident_fsm = [&](FsmControlBlock*, const FsmLdsArena*) {
    device.start_thread();
    return true;
  };
  backend.drain_after_producer_stop = [&](std::uint64_t, std::uint64_t) {
    drain_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  backend.free_vram_arena = [&](std::uint64_t) { total_frees.fetch_add(1); };
  backend.free_queue = [&](std::uint64_t) { total_frees.fetch_add(1); };
  backend.free_code_object = [&](std::uint64_t) { total_frees.fetch_add(1); };

  LifecycleConfig cfg{};
  cfg.boot_timeout_ms = 30u;  // Short timeout for deterministic fast unit test

  {
    MicroFsmController ctrl(&control, &arena, handles, backend, cfg);
    const LifecycleStatus st = ctrl.start();
    CHECK(st == LifecycleStatus::kBootTimeout);
    CHECK(ctrl.is_poisoned());
    CHECK(ctrl.device_start_state() == FsmStartState::kLaunchPending);

    // Subsequent epoch must be rejected because controller is poisoned
    const EpochResult ep = ctrl.run_epoch(ExecMode::kMtp);
    CHECK(ep.status == LifecycleStatus::kPoisoned);

    // Shutdown must refuse to free VRAM/queues/code-object
    const QuarantineStatus q = ctrl.shutdown();
    CHECK(q == QuarantineStatus::kRetainedPoisoned);
    CHECK(!ctrl.is_released());
  }

  // Even after destructor runs, zero frees and zero drains must have occurred
  CHECK(total_frees.load() == 0);
  CHECK(drain_calls.load() == 0);
}

void test_run_fault_stop_quarantine() {
  std::printf("=== Test 5: Run Fault -> Unconfirmed Stop -> Quarantine ===\n");
  FsmControlBlock control{};
  FsmLdsArena arena = make_40_layer_arena();
  MockDeviceWorker device{};
  device.control = &control;
  device.arena = arena;
  device.hang_on_stop = true;
  device.hooks.on_inject_fault = [](std::uint32_t layer_idx, std::uint32_t node_idx) {
    return (layer_idx == 17u && node_idx == 2u);
  };

  std::atomic<int> total_frees{0};
  std::atomic<int> drain_calls{0};
  std::atomic<int> stop_doorbell_rings{0};

  ResourceHandleSet handles{0xBBB1u, 0xBBB2u, 0xBBB3u, 0xBBB4u};
  RuntimeBackend backend{};
  backend.launch_resident_fsm = [&](FsmControlBlock*, const FsmLdsArena*) {
    device.start_thread();
    return true;
  };
  backend.ring_stop_doorbell = [&]() { stop_doorbell_rings.fetch_add(1); };
  backend.drain_after_producer_stop = [&](std::uint64_t, std::uint64_t) {
    drain_calls.fetch_add(1);
    return true;
  };
  backend.free_vram_arena = [&](std::uint64_t) { total_frees.fetch_add(1); };
  backend.free_queue = [&](std::uint64_t) { total_frees.fetch_add(1); };
  backend.free_code_object = [&](std::uint64_t) { total_frees.fetch_add(1); };

  LifecycleConfig cfg{};
  cfg.boot_timeout_ms = 500u;
  cfg.exec_timeout_mtp_ms = 1000u;
  cfg.stop_timeout_ms = 25u;
  cfg.stop_retry_timeout_ms = 25u;

  {
    MicroFsmController ctrl(&control, &arena, handles, backend, cfg);
    CHECK(ctrl.start() == LifecycleStatus::kOk);

    const EpochResult ep = ctrl.run_epoch(ExecMode::kMtp);
    CHECK(ep.status == LifecycleStatus::kDeviceFault);
    CHECK(ep.fault_code == FsmFaultCode::kInjectedDeviceFault);
    CHECK(ep.fault_layer == 17u);
    CHECK(ep.fault_node == 2u);

    // Stop fails across primary + retry windows -> poisoned & quarantined
    CHECK(ctrl.stop() == LifecycleStatus::kStopTimeout);
    CHECK(stop_doorbell_rings.load() == 2);  // Primary + retry
    CHECK(ctrl.is_poisoned());
    CHECK(drain_calls.load() == 0);

    const QuarantineStatus q = ctrl.shutdown();
    CHECK(q == QuarantineStatus::kRetainedPoisoned);
    CHECK(!ctrl.is_released());
  }

  CHECK(total_frees.load() == 0);
  CHECK(drain_calls.load() == 0);
}

void test_40_layer_single_epoch_schedule() {
  std::printf("=== Test 6: 40-Layer Single-Epoch Execution ===\n");
  FsmControlBlock control{};
  FsmLdsArena arena = make_40_layer_arena();

  std::vector<std::uint64_t> dispatched_kernargs;
  dispatched_kernargs.reserve(80u);
  std::uint32_t observed_barriers = 0u;
  std::uint32_t wait_calls = 0u;

  DeviceFsmHooks hooks{};
  hooks.on_dispatch_packet = [&](const AqlKernelDispatchPacket& pkt, std::uint32_t layer_idx,
                                 std::uint32_t node_idx) {
    if (node_idx == 1u) {
      const std::uint64_t expected_ka =
          0x20000000ULL + static_cast<std::uint64_t>(layer_idx) * 256ULL +
          static_cast<std::uint64_t>(layer_idx) * 16ULL;
      CHECK(pkt.kernarg_address == expected_ka);
    } else if (node_idx == 4u) {
      const std::uint64_t expected_ka =
          0x30000000ULL + static_cast<std::uint64_t>(layer_idx) * 512ULL +
          static_cast<std::uint64_t>(layer_idx) * 16ULL;
      CHECK(pkt.kernarg_address == expected_ka);
    }
    dispatched_kernargs.push_back(pkt.kernarg_address);
    return true;
  };
  hooks.on_poll_signal = [&](std::uint32_t, std::uint32_t, std::uint32_t) {
    ++wait_calls;
    return true;
  };
  hooks.on_force_barrier = [&](std::uint32_t, std::uint32_t) { ++observed_barriers; };

  const FsmFaultCode fc = execute_epoch_in_lds(arena, control, 1u, hooks);
  CHECK(fc == FsmFaultCode::kNone);
  CHECK(arena.run_ctx.completed_layers == 40u);
  CHECK(arena.run_ctx.dispatched_packets == 80u);  // 2 dispatches per layer * 40 layers
  CHECK(dispatched_kernargs.size() == 80u);
  CHECK(observed_barriers == 40u);
  CHECK(wait_calls == 80u);
  CHECK(arena.run_ctx.spec_accepted_tokens == 80u);  // 2 passes of node 5 via kNodeLoopBranch
  CHECK(arena.run_ctx.spec_drafted_tokens == 80u);
  CHECK(arena.run_ctx.monitor_steer_state == 0xA5u);
  CHECK(control.layers_completed.load(std::memory_order_acquire) == 40u);
  CHECK(control.packets_dispatched.load(std::memory_order_acquire) == 80u);
}

}  // namespace

int main() {
  test_lds_budget_and_alignment();
  test_wait_chain_backoff_policy();
  test_normal_boot_multi_epoch_stop_free();
  test_boot_timeout_quarantine_zero_frees();
  test_run_fault_stop_quarantine();
  test_40_layer_single_epoch_schedule();

  if (g_failures == 0) {
    std::printf("\nALL R24 LANE 03 MICRO-FSM LIFECYCLE TESTS PASSED (0 failures).\n");
    return EXIT_SUCCESS;
  }
  std::fprintf(stderr, "\nR24 LANE 03 MICRO-FSM LIFECYCLE TESTS FAILED (%d failures).\n", g_failures);
  return EXIT_FAILURE;
}
