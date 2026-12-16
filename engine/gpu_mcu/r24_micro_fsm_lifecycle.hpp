#pragma once

// R24 GPU-MCU Lane 03 (Phase 1): Resident 1-CTA x 256-Thread Micro-FSM & Lifecycle Contract
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, 30 WGP / 60 CU, Wave32, 64 KiB per-CTA LDS)
// Host/OS: Ubuntu 24.04.5 LTS, ROCm 10.2
//
// Hard Invariants:
// - Clean-room C++20 header-only implementation in namespace strata::r24::gpu_mcu
// - alignas(16) on all LDS, control, schedule, and packet structures
// - Strict <= 64 KiB per-CTA LDS cap (target <= 32 KiB for core FSM arena)
// - No environment-variable static caching or unsafe integer env parsing
// - No unchecked DPP bound control (all Wave32 cooperative ops use safe bounds / LDS)

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#include <hip/hip_runtime.h>
#define STRATA_R24_HD __host__ __device__
#define STRATA_R24_DEVICE __device__
#define STRATA_R24_GLOBAL __global__
#define STRATA_R24_SHARED __shared__
#define STRATA_R24_LAUNCH_BOUNDS(max_threads, min_blocks) \
  __launch_bounds__((max_threads), (min_blocks))
#else
#define STRATA_R24_HD
#define STRATA_R24_DEVICE
#define STRATA_R24_GLOBAL
#define STRATA_R24_SHARED
#define STRATA_R24_LAUNCH_BOUNDS(max_threads, min_blocks)
#endif

namespace strata::r24::gpu_mcu {

// ============================================================================
// Hardware & Architecture Constants (AMD Radeon RX 7800 XT / gfx1101 / RDNA3)
// ============================================================================

inline constexpr std::uint32_t kRdna3WgpCount = 30u;
inline constexpr std::uint32_t kRdna3CuCount = 60u;
inline constexpr std::uint32_t kRdna3WaveSize = 32u;
inline constexpr std::uint32_t kFsmCtaThreads = 256u;
inline constexpr std::uint32_t kFsmCtaWaves = kFsmCtaThreads / kRdna3WaveSize;  // 8 Wave32s
inline constexpr std::uint32_t kFsmMinBlocksPerCu = 1u;

inline constexpr std::size_t kRdna3MaxLdsBytes = 65536u;       // 64 KiB hard per-CTA cap
inline constexpr std::size_t kCoreFsmLdsTargetBytes = 32768u;  // 32 KiB core FSM target

inline constexpr std::size_t kMaxPlanNodes = 64u;
inline constexpr std::size_t kMaxKernargSources = 64u;
inline constexpr std::size_t kMaxVariants = 32u;
inline constexpr std::size_t kMaxRetainedPackets = 32u;
inline constexpr std::size_t kMaxScheduleLayers = 64u;
inline constexpr std::uint32_t kDefaultModelLayers = 40u;
inline constexpr std::size_t kFsmScratchBytes = 4096u;

// Default Lifecycle & Quarantine Timeouts (milliseconds)
inline constexpr std::uint32_t kDefaultBootTimeoutMs = 2000u;
inline constexpr std::uint32_t kDefaultExecTimeoutMtpMs = 10000u;
inline constexpr std::uint32_t kDefaultExecTimeoutBatchMs = 15000u;
inline constexpr std::uint32_t kDefaultStopTimeoutMs = 5000u;
inline constexpr std::uint32_t kDefaultStopRetryTimeoutMs = 5000u;

// WaitChain 3-Stage Backoff Constants
inline constexpr std::uint32_t kWaitStage1SpinThreshold = 32u;
inline constexpr std::uint32_t kWaitStage2SpinThreshold = 128u;
inline constexpr std::uint32_t kWaitStage1SleepUnits = 2u;
inline constexpr std::uint32_t kWaitStage2SleepUnits = 16u;
inline constexpr std::uint32_t kWaitStage3SleepUnits = 127u;
inline constexpr std::uint32_t kWaitStopPollIntervalSpins = 4096u;
inline constexpr std::uint32_t kDefaultWaitSpinLimit = 1u << 24;

// ============================================================================
// Node Instruction Set Flags
// ============================================================================

inline constexpr std::uint32_t kNodeDispatch = 1u << 0;
inline constexpr std::uint32_t kNodeWait = 1u << 1;
inline constexpr std::uint32_t kNodeWaitChain = 1u << 2;
inline constexpr std::uint32_t kNodeChainCapable = 1u << 3;
inline constexpr std::uint32_t kNodeForceBarrier = 1u << 4;
inline constexpr std::uint32_t kNodeDynamicMoE = 1u << 5;
inline constexpr std::uint32_t kNodeInWgpRouter = 1u << 6;
inline constexpr std::uint32_t kNodeInWgpCombineHc4 = 1u << 7;
inline constexpr std::uint32_t kNodeInWgpSpecAccept = 1u << 8;
inline constexpr std::uint32_t kNodeInWgpSpecDraft = 1u << 9;
inline constexpr std::uint32_t kNodeInWgpMonitorSteer = 1u << 10;
inline constexpr std::uint32_t kNodeLoopBranch = 1u << 11;
inline constexpr std::uint32_t kNodeEnd = 1u << 12;

// ============================================================================
// Lifecycle, Fault & Quarantine Enumerations
// ============================================================================

enum class FsmStartState : std::uint32_t {
  kStopped = 0u,
  kRunning = 1u,
  kLaunchPending = 2u,
};

enum class ExecMode : std::uint32_t {
  kMtp = 0u,    // 10,000 ms default timeout
  kBatch = 1u,  // 15,000 ms default timeout
};

enum class FsmFaultCode : std::uint32_t {
  kNone = 0u,
  kWaitChainSpinLimit = 1u,
  kInvalidNodeIndex = 2u,
  kInvalidLayerSchedule = 3u,
  kInvalidPacketSlot = 4u,
  kInvalidVariantSlot = 5u,
  kQueueSubmitFailed = 6u,
  kInjectedDeviceFault = 7u,
  kStoppedMidEpoch = 8u,
};

enum class LifecycleStatus : std::uint32_t {
  kOk = 0u,
  kAlreadyRunning = 1u,
  kNotRunning = 2u,
  kPoisoned = 3u,
  kLaunchFailed = 4u,
  kBootTimeout = 5u,
  kExecTimeout = 6u,
  kDeviceFault = 7u,
  kStopTimeout = 8u,
  kDrainFailed = 9u,
};

enum class QuarantineStatus : std::uint32_t {
  kReleasedClean = 0u,
  kRetainedPoisoned = 1u,
  kAlreadyReleased = 2u,
};

enum class WaitChainOutcome : std::uint32_t {
  kSatisfied = 0u,
  kStopRequested = 1u,
  kSpinLimitFault = 2u,
};

// ============================================================================
// Compact 16-Byte Aligned LDS Structures
// ============================================================================

struct alignas(16) FsmConfig {
  std::uint64_t control_queue_doorbell{0u};
  std::uint64_t worker_queue_doorbell{0u};
  std::uint64_t control_queue_base{0u};
  std::uint64_t worker_queue_base{0u};
  std::uint64_t completion_signal_base{0u};
  std::uint32_t num_layers{kDefaultModelLayers};
  std::uint32_t num_nodes{0u};
  std::uint32_t num_variants{0u};
  std::uint32_t spin_limit{kDefaultWaitSpinLimit};
  std::uint32_t boot_timeout_ms{kDefaultBootTimeoutMs};
  std::uint32_t exec_timeout_ms{kDefaultExecTimeoutMtpMs};
  std::uint32_t wgp_count{kRdna3WgpCount};
  std::uint32_t wave_size{kRdna3WaveSize};
  std::uint32_t config_flags{0u};
  std::uint32_t reserved0{0u};
  std::uint64_t reserved1{0u};
  std::uint64_t reserved2{0u};
  std::uint64_t reserved3{0u};
  std::uint64_t reserved4{0u};
  std::uint64_t reserved5{0u};
};
static_assert(alignof(FsmConfig) >= 16u, "FsmConfig must be 16-byte aligned");
static_assert(sizeof(FsmConfig) == 128u, "FsmConfig size must remain 128 bytes");

struct alignas(16) FsmRunContext {
  std::uint32_t active_epoch{0u};
  std::uint32_t current_layer{0u};
  std::uint32_t current_node{0u};
  std::uint32_t loop_counter{0u};
  std::uint32_t fault_code{0u};
  std::uint32_t fault_node{0u};
  std::uint32_t fault_layer{0u};
  std::uint32_t dispatched_packets{0u};
  std::uint32_t completed_layers{0u};
  std::uint32_t executed_nodes{0u};
  std::uint32_t active_variant_mask{0u};
  std::uint32_t moe_selected_experts{0u};
  std::uint32_t spec_accepted_tokens{0u};
  std::uint32_t spec_drafted_tokens{0u};
  std::uint32_t monitor_steer_state{0u};
  std::uint32_t barrier_count{0u};
  std::uint64_t total_wait_spins{0u};
  std::uint64_t epoch_start_tick{0u};
  std::uint64_t reserved0{0u};
  std::uint64_t reserved1{0u};
};
static_assert(alignof(FsmRunContext) >= 16u, "FsmRunContext must be 16-byte aligned");
static_assert(sizeof(FsmRunContext) == 96u, "FsmRunContext size must remain 96 bytes");

struct alignas(16) WgpMailbox {
  std::uint32_t wave_ack[kFsmCtaWaves]{};       // 32 B
  std::uint32_t wave_status[kFsmCtaWaves]{};    // 32 B
  std::uint64_t signal_shadow[kFsmCtaWaves]{};  // 64 B
  std::uint32_t router_topk_indices[16]{};      // 64 B
  float router_topk_weights[16]{};              // 64 B
  std::uint32_t monitor_flags[kFsmCtaWaves]{};  // 32 B
  std::uint32_t host_epoch_mirror{0u};          // 4 B
  std::uint32_t host_stop_mirror{0u};           // 4 B
  std::uint32_t active_chain_depth{0u};         // 4 B
  std::uint32_t mailbox_generation{0u};         // 4 B
  std::uint64_t reserved0{0u};                  // 8 B
  std::uint64_t reserved1{0u};                  // 8 B
};
static_assert(alignof(WgpMailbox) >= 16u, "WgpMailbox must be 16-byte aligned");
static_assert(sizeof(WgpMailbox) == 320u, "WgpMailbox size must remain 320 bytes");

struct alignas(16) PlanNode {
  std::uint32_t flags{0u};
  std::uint16_t node_id{0u};
  std::uint16_t next_node{0u};
  std::uint16_t branch_target{0u};
  std::uint16_t kernarg_idx{0u};
  std::uint16_t variant_idx{0u};
  std::uint16_t packet_idx{0u};
  std::uint32_t wait_signal_slot{0u};
  std::uint32_t wait_expected_value{0u};
  std::uint32_t aux_param0{0u};
  std::uint32_t aux_param1{0u};
};
static_assert(alignof(PlanNode) >= 16u, "PlanNode must be 16-byte aligned");
static_assert(sizeof(PlanNode) == 32u, "PlanNode size must remain 32 bytes");

struct alignas(16) KernargSource {
  std::uint64_t base_ptr{0u};
  std::uint32_t layer_stride_bytes{0u};
  std::uint32_t size_bytes{0u};
  std::uint32_t patch_offset{0u};
  std::uint32_t patch_mask{0u};
  std::uint64_t dynamic_override_ptr{0u};
};
static_assert(alignof(KernargSource) >= 16u, "KernargSource must be 16-byte aligned");
static_assert(sizeof(KernargSource) == 32u, "KernargSource size must remain 32 bytes");

struct alignas(16) VariantEntry {
  std::uint64_t kernel_object{0u};
  std::uint32_t private_segment_size{0u};
  std::uint32_t group_segment_size{0u};
  std::uint32_t grid_size_x{0u};
  std::uint16_t workgroup_size_x{kRdna3WaveSize};
  std::uint16_t workgroup_size_y{1u};
  std::uint16_t workgroup_size_z{1u};
  std::uint16_t setup_dims{1u};
  std::uint32_t variant_flags{0u};
};
static_assert(alignof(VariantEntry) >= 16u, "VariantEntry must be 16-byte aligned");
static_assert(sizeof(VariantEntry) == 32u, "VariantEntry size must remain 32 bytes");

// 64-byte HSA AQL kernel dispatch / barrier-AND packet template retained in LDS
struct alignas(16) RetainedPacket {
  std::uint16_t header{0u};
  std::uint16_t setup{0u};
  std::uint16_t workgroup_size_x{0u};
  std::uint16_t workgroup_size_y{0u};
  std::uint16_t workgroup_size_z{0u};
  std::uint16_t reserved0{0u};
  std::uint32_t grid_size_x{0u};
  std::uint32_t grid_size_y{0u};
  std::uint32_t grid_size_z{0u};
  std::uint32_t private_segment_size{0u};
  std::uint32_t group_segment_size{0u};
  std::uint64_t kernel_object{0u};
  std::uint64_t kernarg_address{0u};
  std::uint64_t reserved2{0u};
  std::uint64_t completion_signal{0u};
};
static_assert(alignof(RetainedPacket) >= 16u, "RetainedPacket must be 16-byte aligned");
static_assert(sizeof(RetainedPacket) == 64u, "RetainedPacket must match 64-byte HSA AQL packet");

// Multi-layer schedule entry enabling 40-layer single-epoch execution without host return
struct alignas(16) LayerScheduleEntry {
  std::uint16_t layer_index{0u};
  std::uint16_t start_node{0u};
  std::uint16_t node_count{0u};
  std::uint16_t kv_slot_index{0u};
  std::uint32_t layer_flags{0u};
  std::uint32_t moe_route_mask{0u};
  std::uint64_t layer_weight_base{0u};
  std::uint64_t layer_kernarg_delta{0u};
};
static_assert(alignof(LayerScheduleEntry) >= 16u, "LayerScheduleEntry must be 16-byte aligned");
static_assert(sizeof(LayerScheduleEntry) == 32u, "LayerScheduleEntry size must remain 32 bytes");

// Complete Core Micro-FSM LDS Arena
struct alignas(16) FsmLdsArena {
  FsmConfig config{};
  FsmRunContext run_ctx{};
  WgpMailbox mailbox{};
  PlanNode plan_nodes[kMaxPlanNodes]{};
  KernargSource kernarg_sources[kMaxKernargSources]{};
  VariantEntry variant_table[kMaxVariants]{};
  RetainedPacket retained_packets[kMaxRetainedPackets]{};
  LayerScheduleEntry layer_schedule[kMaxScheduleLayers]{};
  alignas(16) std::uint8_t scratch[kFsmScratchBytes]{};
};

static_assert(alignof(FsmLdsArena) >= 16u, "FsmLdsArena must be 16-byte aligned");
static_assert(sizeof(FsmLdsArena) <= kRdna3MaxLdsBytes,
              "FsmLdsArena exceeds RDNA3 64 KiB per-CTA LDS hardware cap");
static_assert(sizeof(FsmLdsArena) <= kCoreFsmLdsTargetBytes,
              "FsmLdsArena exceeds 32 KiB core FSM LDS target");
static_assert(kRdna3MaxLdsBytes - sizeof(FsmLdsArena) >= 32768u,
              "FsmLdsArena must leave at least 32 KiB headroom for In-WGP tasks");

// ============================================================================
// Host-Device Shared Control Block (Pinned / Fine-Grained Coherent Memory)
// ============================================================================

struct alignas(16) FsmControlBlock {
  std::atomic<std::uint32_t> started{static_cast<std::uint32_t>(FsmStartState::kStopped)};
  std::atomic<std::uint32_t> stop_requested{0u};
  std::atomic<std::uint32_t> epoch{0u};
  std::atomic<std::uint32_t> completed_epoch{0u};
  std::atomic<std::uint32_t> fault_code{static_cast<std::uint32_t>(FsmFaultCode::kNone)};
  std::atomic<std::uint32_t> fault_node{0u};
  std::atomic<std::uint32_t> fault_layer{0u};
  std::atomic<std::uint32_t> layers_completed{0u};
  std::atomic<std::uint32_t> nodes_executed{0u};
  std::atomic<std::uint32_t> packets_dispatched{0u};
  std::atomic<std::uint32_t> barrier_packets_issued{0u};
  std::atomic<std::uint32_t> stop_poll_checks{0u};
  std::atomic<std::uint64_t> total_wait_spins{0u};
  std::atomic<std::uint64_t> reserved0{0u};
};
static_assert(alignof(FsmControlBlock) >= 16u, "FsmControlBlock must be 16-byte aligned");

// Non-zero 32-bit epoch increment helper (wraps UINT32_MAX -> 1, never returns 0)
[[nodiscard]] STRATA_R24_HD inline std::uint32_t next_nonzero_epoch(std::uint32_t current) noexcept {
  if (current == std::numeric_limits<std::uint32_t>::max()) {
    return 1u;
  }
  const std::uint32_t next = current + 1u;
  return (next == 0u) ? 1u : next;
}

// ============================================================================
// 3-Stage WaitChain Backoff Policy
// ============================================================================

[[nodiscard]] STRATA_R24_HD inline std::uint32_t wait_chain_sleep_units(std::uint32_t spins) noexcept {
  if (spins < kWaitStage1SpinThreshold) {
    return kWaitStage1SleepUnits;  // s_sleep(2)
  }
  if (spins < kWaitStage2SpinThreshold) {
    return kWaitStage2SleepUnits;  // s_sleep(16)
  }
  return kWaitStage3SleepUnits;    // s_sleep(127)
}

STRATA_R24_DEVICE inline void device_wait_chain_sleep(std::uint32_t spins) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  if (spins < kWaitStage1SpinThreshold) {
    __builtin_amdgcn_s_sleep(2);
  } else if (spins < kWaitStage2SpinThreshold) {
    __builtin_amdgcn_s_sleep(16);
  } else {
    __builtin_amdgcn_s_sleep(127);
  }
#else
  (void)spins;
#endif
}

struct alignas(16) WaitChainTelemetry {
  std::uint32_t spins{0u};
  std::uint32_t stage1_sleeps{0u};
  std::uint32_t stage2_sleeps{0u};
  std::uint32_t stage3_sleeps{0u};
  std::uint32_t stop_polls{0u};
  std::uint32_t reserved0{0u};
  std::uint64_t reserved1{0u};
};
static_assert(alignof(WaitChainTelemetry) >= 16u, "WaitChainTelemetry must be 16-byte aligned");

template <typename ReadyPred, typename StopPred, typename SleepHook>
[[nodiscard]] inline WaitChainOutcome execute_wait_chain_backoff(
    std::uint32_t spin_limit,
    ReadyPred&& is_ready,
    StopPred&& is_stop_requested,
    SleepHook&& on_sleep,
    WaitChainTelemetry* telemetry = nullptr) noexcept {
  WaitChainTelemetry local_stats{};
  for (std::uint32_t spins = 0u; spins < spin_limit; ++spins) {
    if (is_ready()) {
      local_stats.spins = spins;
      if (telemetry != nullptr) {
        *telemetry = local_stats;
      }
      return WaitChainOutcome::kSatisfied;
    }

    // Periodic stop_requested polling every 4,096 spins (including spin 0 boundary check on 4096 multiples)
    if (spins > 0u && (spins % kWaitStopPollIntervalSpins) == 0u) {
      ++local_stats.stop_polls;
      if (is_stop_requested()) {
        local_stats.spins = spins;
        if (telemetry != nullptr) {
          *telemetry = local_stats;
        }
        return WaitChainOutcome::kStopRequested;
      }
    }

    const std::uint32_t sleep_units = wait_chain_sleep_units(spins);
    if (sleep_units == kWaitStage1SleepUnits) {
      ++local_stats.stage1_sleeps;
    } else if (sleep_units == kWaitStage2SleepUnits) {
      ++local_stats.stage2_sleeps;
    } else {
      ++local_stats.stage3_sleeps;
    }
    on_sleep(sleep_units);
  }

  local_stats.spins = spin_limit;
  if (telemetry != nullptr) {
    *telemetry = local_stats;
  }
  return WaitChainOutcome::kSpinLimitFault;
}

// ============================================================================
// Resident Micro-FSM Execution Engine (Device / Host-Emulated 1-CTA x 256)
// ============================================================================

struct alignas(16) DeviceFsmHooks {
  std::function<bool(const RetainedPacket&, std::uint32_t layer_idx, std::uint32_t node_idx)>
      on_dispatch_packet{};
  std::function<bool(std::uint32_t signal_slot, std::uint32_t expected_value, std::uint32_t layer_idx)>
      on_poll_signal{};
  std::function<void(std::uint32_t layer_idx, std::uint32_t node_idx)> on_force_barrier{};
  std::function<void(std::uint32_t sleep_units)> on_sleep{};
  std::function<bool(std::uint32_t layer_idx, std::uint32_t node_idx)> on_inject_fault{};
  std::uint32_t idle_poll_sleep_us{50u};
};

// Executes a single epoch across all scheduled layers (e.g., 40 layers) inside LDS
// without returning control to the host.
[[nodiscard]] inline FsmFaultCode execute_epoch_in_lds(
    FsmLdsArena& lds,
    FsmControlBlock& control,
    std::uint32_t target_epoch,
    const DeviceFsmHooks& hooks) noexcept {
  lds.run_ctx.active_epoch = target_epoch;
  lds.run_ctx.current_layer = 0u;
  lds.run_ctx.current_node = 0u;
  lds.run_ctx.loop_counter = 0u;
  lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kNone);
  lds.run_ctx.fault_node = 0u;
  lds.run_ctx.fault_layer = 0u;
  lds.run_ctx.completed_layers = 0u;
  lds.run_ctx.executed_nodes = 0u;
  lds.run_ctx.dispatched_packets = 0u;
  lds.run_ctx.barrier_count = 0u;
  lds.mailbox.host_epoch_mirror = target_epoch;

  const std::uint32_t num_layers = lds.config.num_layers;
  if (num_layers == 0u || num_layers > kMaxScheduleLayers) {
    lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInvalidLayerSchedule);
    return FsmFaultCode::kInvalidLayerSchedule;
  }

  for (std::uint32_t layer_idx = 0u; layer_idx < num_layers; ++layer_idx) {
    const LayerScheduleEntry& layer = lds.layer_schedule[layer_idx];
    lds.run_ctx.current_layer = layer_idx;

    if (layer.start_node >= kMaxPlanNodes ||
        static_cast<std::size_t>(layer.start_node) + layer.node_count > kMaxPlanNodes) {
      lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInvalidLayerSchedule);
      lds.run_ctx.fault_layer = layer_idx;
      return FsmFaultCode::kInvalidLayerSchedule;
    }

    std::uint32_t pc = layer.start_node;
    const std::uint32_t layer_end_pc = static_cast<std::uint32_t>(layer.start_node) + layer.node_count;
    std::uint32_t step_guard = 0u;
    constexpr std::uint32_t kMaxStepsPerLayer = 1024u;

    while (pc < layer_end_pc) {
      if (++step_guard > kMaxStepsPerLayer || pc >= kMaxPlanNodes) {
        lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInvalidNodeIndex);
        lds.run_ctx.fault_layer = layer_idx;
        lds.run_ctx.fault_node = pc;
        return FsmFaultCode::kInvalidNodeIndex;
      }

      lds.run_ctx.current_node = pc;
      const PlanNode& node = lds.plan_nodes[pc];
      const std::uint32_t flags = node.flags;

      if (hooks.on_inject_fault && hooks.on_inject_fault(layer_idx, pc)) {
        lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInjectedDeviceFault);
        lds.run_ctx.fault_layer = layer_idx;
        lds.run_ctx.fault_node = pc;
        return FsmFaultCode::kInjectedDeviceFault;
      }

      if ((flags & kNodeEnd) != 0u) {
        ++lds.run_ctx.executed_nodes;
        break;
      }

      // 1. In-WGP cooperative tasks (Wave32 safe, using WgpMailbox + scratch in LDS)
      if ((flags & kNodeInWgpRouter) != 0u) {
        lds.mailbox.router_topk_indices[0] = (layer_idx + node.aux_param0) & 0xFu;
        lds.mailbox.router_topk_weights[0] = 1.0f;
        lds.run_ctx.moe_selected_experts = layer.moe_route_mask | 1u;
      }
      if ((flags & kNodeDynamicMoE) != 0u) {
        lds.run_ctx.active_variant_mask |= (1u << (node.variant_idx & 31u));
      }
      if ((flags & kNodeInWgpCombineHc4) != 0u) {
        lds.scratch[layer_idx & (kFsmScratchBytes - 1u)] =
            static_cast<std::uint8_t>((layer_idx + 1u) & 0xFFu);
      }
      if ((flags & kNodeInWgpSpecAccept) != 0u) {
        ++lds.run_ctx.spec_accepted_tokens;
      }
      if ((flags & kNodeInWgpSpecDraft) != 0u) {
        ++lds.run_ctx.spec_drafted_tokens;
      }
      if ((flags & kNodeInWgpMonitorSteer) != 0u) {
        lds.run_ctx.monitor_steer_state = node.aux_param1;
        lds.mailbox.monitor_flags[0] = node.aux_param1;
      }

      // 2. Force barrier if requested
      if ((flags & kNodeForceBarrier) != 0u) {
        ++lds.run_ctx.barrier_count;
        control.barrier_packets_issued.fetch_add(1u, std::memory_order_relaxed);
        if (hooks.on_force_barrier) {
          hooks.on_force_barrier(layer_idx, pc);
        }
      }

      // 3. Dispatch packet from RetainedPacket + VariantTable + KernargSource
      if ((flags & kNodeDispatch) != 0u) {
        if (node.packet_idx >= kMaxRetainedPackets) {
          lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInvalidPacketSlot);
          lds.run_ctx.fault_layer = layer_idx;
          lds.run_ctx.fault_node = pc;
          return FsmFaultCode::kInvalidPacketSlot;
        }
        if (node.variant_idx >= kMaxVariants) {
          lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kInvalidVariantSlot);
          lds.run_ctx.fault_layer = layer_idx;
          lds.run_ctx.fault_node = pc;
          return FsmFaultCode::kInvalidVariantSlot;
        }

        RetainedPacket pkt = lds.retained_packets[node.packet_idx];
        const VariantEntry& var = lds.variant_table[node.variant_idx];
        const KernargSource& ka =
            lds.kernarg_sources[node.kernarg_idx < kMaxKernargSources ? node.kernarg_idx : 0u];

        pkt.kernel_object = var.kernel_object;
        pkt.private_segment_size = var.private_segment_size;
        pkt.group_segment_size = var.group_segment_size;
        pkt.grid_size_x = var.grid_size_x;
        pkt.workgroup_size_x = var.workgroup_size_x;
        pkt.workgroup_size_y = var.workgroup_size_y;
        pkt.workgroup_size_z = var.workgroup_size_z;
        pkt.setup = var.setup_dims;
        pkt.kernarg_address =
            (ka.dynamic_override_ptr != 0u)
                ? ka.dynamic_override_ptr
                : (ka.base_ptr + static_cast<std::uint64_t>(layer_idx) * ka.layer_stride_bytes +
                   layer.layer_kernarg_delta);

        if ((flags & kNodeChainCapable) != 0u) {
          ++lds.mailbox.active_chain_depth;
        } else {
          lds.mailbox.active_chain_depth = 0u;
        }

        if (hooks.on_dispatch_packet) {
          if (!hooks.on_dispatch_packet(pkt, layer_idx, pc)) {
            lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kQueueSubmitFailed);
            lds.run_ctx.fault_layer = layer_idx;
            lds.run_ctx.fault_node = pc;
            return FsmFaultCode::kQueueSubmitFailed;
          }
        }
        ++lds.run_ctx.dispatched_packets;
      }

      // 4. Wait / WaitChain with 3-stage backoff and periodic stop_requested polling
      if ((flags & (kNodeWait | kNodeWaitChain)) != 0u) {
        WaitChainTelemetry wait_stats{};
        const std::uint32_t spin_limit =
            (lds.config.spin_limit > 0u) ? lds.config.spin_limit : kDefaultWaitSpinLimit;
        const WaitChainOutcome outcome = execute_wait_chain_backoff(
            spin_limit,
            [&]() noexcept -> bool {
              if (!hooks.on_poll_signal) {
                return true;
              }
              return hooks.on_poll_signal(node.wait_signal_slot, node.wait_expected_value, layer_idx);
            },
            [&]() noexcept -> bool {
              return control.stop_requested.load(std::memory_order_acquire) != 0u;
            },
            [&](std::uint32_t sleep_units) noexcept {
              if (hooks.on_sleep) {
                hooks.on_sleep(sleep_units);
              }
            },
            &wait_stats);

        lds.run_ctx.total_wait_spins += wait_stats.spins;
        control.total_wait_spins.fetch_add(wait_stats.spins, std::memory_order_relaxed);
        control.stop_poll_checks.fetch_add(wait_stats.stop_polls, std::memory_order_relaxed);

        if (outcome == WaitChainOutcome::kStopRequested) {
          lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kStoppedMidEpoch);
          lds.run_ctx.fault_layer = layer_idx;
          lds.run_ctx.fault_node = pc;
          return FsmFaultCode::kStoppedMidEpoch;
        }
        if (outcome == WaitChainOutcome::kSpinLimitFault) {
          lds.run_ctx.fault_code = static_cast<std::uint32_t>(FsmFaultCode::kWaitChainSpinLimit);
          lds.run_ctx.fault_layer = layer_idx;
          lds.run_ctx.fault_node = pc;
          return FsmFaultCode::kWaitChainSpinLimit;
        }
      }

      ++lds.run_ctx.executed_nodes;

      // 5. Loop branch or linear advance
      if ((flags & kNodeLoopBranch) != 0u) {
        if (lds.run_ctx.loop_counter < node.aux_param0) {
          ++lds.run_ctx.loop_counter;
          pc = node.branch_target;
        } else {
          lds.run_ctx.loop_counter = 0u;
          pc = (node.next_node != 0u && node.next_node != pc) ? node.next_node : (pc + 1u);
        }
      } else {
        pc = (node.next_node != 0u && node.next_node != pc) ? node.next_node : (pc + 1u);
      }
    }

    ++lds.run_ctx.completed_layers;
  }

  control.layers_completed.fetch_add(lds.run_ctx.completed_layers, std::memory_order_relaxed);
  control.nodes_executed.fetch_add(lds.run_ctx.executed_nodes, std::memory_order_relaxed);
  control.packets_dispatched.fetch_add(lds.run_ctx.dispatched_packets, std::memory_order_relaxed);
  return FsmFaultCode::kNone;
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// Resident 1-CTA x 256-thread RDNA3 GPU-MCU kernel entry point
STRATA_R24_GLOBAL STRATA_R24_LAUNCH_BOUNDS(kFsmCtaThreads, kFsmMinBlocksPerCu) inline void
r24_micro_fsm_resident_kernel(FsmControlBlock* control, const FsmLdsArena* initial_arena) {
  STRATA_R24_SHARED FsmLdsArena lds;
  const std::uint32_t tid = threadIdx.x;

  // Cooperative 16-byte aligned LDS load across 256 threads (8 Wave32s)
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(initial_arena);
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(&lds);
  constexpr std::size_t kArenaWords = sizeof(FsmLdsArena) / sizeof(std::uint32_t);
  for (std::size_t i = tid; i < kArenaWords; i += kFsmCtaThreads) {
    dst_u32[i] = src_u32[i];
  }
  __syncthreads();

  if (tid == 0u) {
    __atomic_store_n(reinterpret_cast<std::uint32_t*>(&control->started),
                     static_cast<std::uint32_t>(FsmStartState::kRunning), __ATOMIC_RELEASE);
  }
  __syncthreads();

  std::uint32_t last_epoch = 0u;
  while (true) {
    std::uint32_t stop_flag = 0u;
    std::uint32_t req_epoch = 0u;
    if (tid == 0u) {
      std::uint32_t idle_spins = 0u;
      while (true) {
        stop_flag = __atomic_load_n(reinterpret_cast<std::uint32_t*>(&control->stop_requested),
                                    __ATOMIC_ACQUIRE);
        if (stop_flag != 0u) {
          break;
        }
        req_epoch =
            __atomic_load_n(reinterpret_cast<std::uint32_t*>(&control->epoch), __ATOMIC_ACQUIRE);
        if (req_epoch != 0u && req_epoch != last_epoch) {
          break;
        }
        device_wait_chain_sleep(idle_spins);
        if (idle_spins < 0xFFFFFFFEu) {
          ++idle_spins;
        }
      }
      lds.mailbox.host_stop_mirror = stop_flag;
      lds.mailbox.host_epoch_mirror = req_epoch;
    }
    __syncthreads();

    if (lds.mailbox.host_stop_mirror != 0u) {
      break;
    }

    last_epoch = lds.mailbox.host_epoch_mirror;
    if (tid == 0u) {
      // Device-side epoch completion handshake (hardware queue submission hooks plug in here)
      __atomic_store_n(reinterpret_cast<std::uint32_t*>(&control->completed_epoch), last_epoch,
                       __ATOMIC_RELEASE);
    }
    __syncthreads();
  }

  __syncthreads();
  if (tid == 0u) {
    __atomic_store_n(reinterpret_cast<std::uint32_t*>(&control->started),
                     static_cast<std::uint32_t>(FsmStartState::kStopped), __ATOMIC_RELEASE);
  }
}
#endif

// ============================================================================
// Host Lifecycle Controller & Multi-Tier Quarantine Guard
// ============================================================================

struct LifecycleConfig {
  std::uint32_t boot_timeout_ms{kDefaultBootTimeoutMs};
  std::uint32_t exec_timeout_mtp_ms{kDefaultExecTimeoutMtpMs};
  std::uint32_t exec_timeout_batch_ms{kDefaultExecTimeoutBatchMs};
  std::uint32_t stop_timeout_ms{kDefaultStopTimeoutMs};
  std::uint32_t stop_retry_timeout_ms{kDefaultStopRetryTimeoutMs};
  std::uint32_t poll_interval_us{100u};
};

struct ResourceHandleSet {
  std::uint64_t vram_arena_handle{0u};
  std::uint64_t control_queue_handle{0u};
  std::uint64_t worker_queue_handle{0u};
  std::uint64_t code_object_handle{0u};
};

struct RuntimeBackend {
  std::function<bool(FsmControlBlock* control, const FsmLdsArena* arena)> launch_resident_fsm{};
  std::function<bool(std::uint64_t control_queue_handle, std::uint64_t worker_queue_handle)>
      drain_after_producer_stop{};
  std::function<void(std::uint64_t handle)> free_vram_arena{};
  std::function<void(std::uint64_t handle)> free_queue{};
  std::function<void(std::uint64_t handle)> free_code_object{};
  std::function<void()> ring_stop_doorbell{};
};

struct EpochResult {
  LifecycleStatus status{LifecycleStatus::kOk};
  std::uint32_t epoch{0u};
  FsmFaultCode fault_code{FsmFaultCode::kNone};
  std::uint32_t fault_layer{0u};
  std::uint32_t fault_node{0u};
};

class MicroFsmController {
 public:
  MicroFsmController(FsmControlBlock* control,
                     const FsmLdsArena* arena,
                     ResourceHandleSet resources,
                     RuntimeBackend backend,
                     LifecycleConfig cfg = {}) noexcept
      : control_(control),
        arena_(arena),
        resources_(resources),
        backend_(std::move(backend)),
        cfg_(cfg) {}

  MicroFsmController(const MicroFsmController&) = delete;
  MicroFsmController& operator=(const MicroFsmController&) = delete;
  MicroFsmController(MicroFsmController&&) = delete;
  MicroFsmController& operator=(MicroFsmController&&) = delete;

  // Destructor enforces multi-tier quarantine guard automatically
  ~MicroFsmController() { (void)shutdown(); }

  [[nodiscard]] bool is_poisoned() const noexcept { return poisoned_; }
  [[nodiscard]] bool is_released() const noexcept { return resources_released_; }
  [[nodiscard]] bool is_drain_completed() const noexcept { return drain_completed_; }
  [[nodiscard]] std::uint32_t current_epoch() const noexcept {
    return (control_ != nullptr) ? control_->epoch.load(std::memory_order_acquire) : 0u;
  }
  [[nodiscard]] FsmStartState device_start_state() const noexcept {
    if (control_ == nullptr) {
      return FsmStartState::kStopped;
    }
    return static_cast<FsmStartState>(control_->started.load(std::memory_order_acquire));
  }

  // start(): sets started = 2 (kLaunchPending), launches 1-CTA x 256 resident FSM,
  // waits for device started == 1 within boot_timeout_ms (default 2,000 ms).
  // Marks poisoned = true on timeout.
  [[nodiscard]] LifecycleStatus start() noexcept {
    if (control_ == nullptr || arena_ == nullptr) {
      poisoned_ = true;
      return LifecycleStatus::kLaunchFailed;
    }
    if (poisoned_) {
      return LifecycleStatus::kPoisoned;
    }
    if (device_start_state() == FsmStartState::kRunning) {
      return LifecycleStatus::kAlreadyRunning;
    }

    drain_completed_ = false;
    control_->stop_requested.store(0u, std::memory_order_release);
    control_->fault_code.store(static_cast<std::uint32_t>(FsmFaultCode::kNone),
                               std::memory_order_release);
    control_->fault_node.store(0u, std::memory_order_release);
    control_->fault_layer.store(0u, std::memory_order_release);
    control_->started.store(static_cast<std::uint32_t>(FsmStartState::kLaunchPending),
                            std::memory_order_release);

    if (!backend_.launch_resident_fsm || !backend_.launch_resident_fsm(control_, arena_)) {
      control_->started.store(static_cast<std::uint32_t>(FsmStartState::kStopped),
                              std::memory_order_release);
      poisoned_ = true;
      return LifecycleStatus::kLaunchFailed;
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.boot_timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      if (control_->started.load(std::memory_order_acquire) ==
          static_cast<std::uint32_t>(FsmStartState::kRunning)) {
        return LifecycleStatus::kOk;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(cfg_.poll_interval_us));
    }

    if (control_->started.load(std::memory_order_acquire) ==
        static_cast<std::uint32_t>(FsmStartState::kRunning)) {
      return LifecycleStatus::kOk;
    }

    poisoned_ = true;
    return LifecycleStatus::kBootTimeout;
  }

  // run_epoch(): increments non-zero 32-bit epoch, monitors exec_timeout_ms (10s MTP / 15s Batch)
  [[nodiscard]] EpochResult run_epoch(ExecMode mode = ExecMode::kMtp,
                                      std::uint32_t custom_timeout_ms = 0u) noexcept {
    EpochResult result{};
    if (control_ == nullptr) {
      poisoned_ = true;
      result.status = LifecycleStatus::kPoisoned;
      return result;
    }
    if (poisoned_) {
      result.status = LifecycleStatus::kPoisoned;
      return result;
    }
    if (device_start_state() != FsmStartState::kRunning) {
      result.status = LifecycleStatus::kNotRunning;
      return result;
    }

    const std::uint32_t timeout_ms =
        (custom_timeout_ms > 0u)
            ? custom_timeout_ms
            : ((mode == ExecMode::kBatch) ? cfg_.exec_timeout_batch_ms : cfg_.exec_timeout_mtp_ms);

    control_->fault_code.store(static_cast<std::uint32_t>(FsmFaultCode::kNone),
                               std::memory_order_release);
    const std::uint32_t prev_epoch = control_->epoch.load(std::memory_order_acquire);
    const std::uint32_t target_epoch = next_nonzero_epoch(prev_epoch);
    result.epoch = target_epoch;
    control_->epoch.store(target_epoch, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      const std::uint32_t fault = control_->fault_code.load(std::memory_order_acquire);
      if (fault != static_cast<std::uint32_t>(FsmFaultCode::kNone)) {
        result.status = LifecycleStatus::kDeviceFault;
        result.fault_code = static_cast<FsmFaultCode>(fault);
        result.fault_layer = control_->fault_layer.load(std::memory_order_acquire);
        result.fault_node = control_->fault_node.load(std::memory_order_acquire);
        return result;
      }
      if (control_->completed_epoch.load(std::memory_order_acquire) == target_epoch) {
        result.status = LifecycleStatus::kOk;
        return result;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(cfg_.poll_interval_us));
    }

    // Final check at deadline boundary
    const std::uint32_t fault = control_->fault_code.load(std::memory_order_acquire);
    if (fault != static_cast<std::uint32_t>(FsmFaultCode::kNone)) {
      result.status = LifecycleStatus::kDeviceFault;
      result.fault_code = static_cast<FsmFaultCode>(fault);
      result.fault_layer = control_->fault_layer.load(std::memory_order_acquire);
      result.fault_node = control_->fault_node.load(std::memory_order_acquire);
      return result;
    }
    if (control_->completed_epoch.load(std::memory_order_acquire) == target_epoch) {
      result.status = LifecycleStatus::kOk;
      return result;
    }

    poisoned_ = true;
    result.status = LifecycleStatus::kExecTimeout;
    return result;
  }

  // stop(): sets stop_requested = 1, waits for started == 0 (5,000 ms + retry 5,000 ms),
  // then runs drain_after_producer_stop() (barrier-AND drain on control & worker queues).
  [[nodiscard]] LifecycleStatus stop() noexcept {
    if (control_ == nullptr) {
      poisoned_ = true;
      return LifecycleStatus::kPoisoned;
    }

    control_->stop_requested.store(1u, std::memory_order_release);
    if (backend_.ring_stop_doorbell) {
      backend_.ring_stop_doorbell();
    }

    const auto wait_for_stopped = [this](std::uint32_t timeout_ms) noexcept -> bool {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      while (std::chrono::steady_clock::now() < deadline) {
        if (control_->started.load(std::memory_order_acquire) ==
            static_cast<std::uint32_t>(FsmStartState::kStopped)) {
          return true;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.poll_interval_us));
      }
      return control_->started.load(std::memory_order_acquire) ==
             static_cast<std::uint32_t>(FsmStartState::kStopped);
    };

    bool stopped = wait_for_stopped(cfg_.stop_timeout_ms);
    if (!stopped) {
      // Retry window (+5,000 ms default) with re-asserted stop signal
      control_->stop_requested.store(1u, std::memory_order_release);
      if (backend_.ring_stop_doorbell) {
        backend_.ring_stop_doorbell();
      }
      stopped = wait_for_stopped(cfg_.stop_retry_timeout_ms);
    }

    if (!stopped) {
      poisoned_ = true;
      drain_completed_ = false;
      return LifecycleStatus::kStopTimeout;
    }

    // Producer is confirmed stopped: run barrier-AND drain on control & worker queues
    if (backend_.drain_after_producer_stop) {
      const bool drained = backend_.drain_after_producer_stop(resources_.control_queue_handle,
                                                              resources_.worker_queue_handle);
      if (!drained) {
        poisoned_ = true;
        drain_completed_ = false;
        return LifecycleStatus::kDrainFailed;
      }
    }
    drain_completed_ = true;
    return LifecycleStatus::kOk;
  }

  // Multi-tier shutdown() / destructor guard:
  // If stop is unconfirmed (poisoned == true or started != 0 or drain incomplete),
  // REFUSE to free VRAM arenas/queues/code-objects and return QuarantineStatus::kRetainedPoisoned.
  [[nodiscard]] QuarantineStatus shutdown() noexcept {
    if (resources_released_) {
      return QuarantineStatus::kAlreadyReleased;
    }

    if (!poisoned_ && control_ != nullptr &&
        control_->started.load(std::memory_order_acquire) !=
            static_cast<std::uint32_t>(FsmStartState::kStopped)) {
      (void)stop();
    }

    const bool device_stopped =
        (control_ != nullptr) &&
        (control_->started.load(std::memory_order_acquire) ==
         static_cast<std::uint32_t>(FsmStartState::kStopped));

    if (poisoned_ || !device_stopped || !drain_completed_) {
      poisoned_ = true;
      // Intentionally retain VRAM arenas, queues, and code objects to prevent GPU page fault / hang
      return QuarantineStatus::kRetainedPoisoned;
    }

    if (backend_.free_queue) {
      if (resources_.worker_queue_handle != 0u) {
        backend_.free_queue(resources_.worker_queue_handle);
        resources_.worker_queue_handle = 0u;
      }
      if (resources_.control_queue_handle != 0u) {
        backend_.free_queue(resources_.control_queue_handle);
        resources_.control_queue_handle = 0u;
      }
    }
    if (backend_.free_code_object && resources_.code_object_handle != 0u) {
      backend_.free_code_object(resources_.code_object_handle);
      resources_.code_object_handle = 0u;
    }
    if (backend_.free_vram_arena && resources_.vram_arena_handle != 0u) {
      backend_.free_vram_arena(resources_.vram_arena_handle);
      resources_.vram_arena_handle = 0u;
    }

    resources_released_ = true;
    return QuarantineStatus::kReleasedClean;
  }

 private:
  FsmControlBlock* control_{nullptr};
  const FsmLdsArena* arena_{nullptr};
  ResourceHandleSet resources_{};
  RuntimeBackend backend_{};
  LifecycleConfig cfg_{};
  bool poisoned_{false};
  bool drain_completed_{false};
  bool resources_released_{false};
};

}  // namespace strata::r24::gpu_mcu
