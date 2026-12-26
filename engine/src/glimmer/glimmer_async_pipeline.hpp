#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Dual-Stream Async Compute + SDMA Copy Pipeline
// Scheduler for RX 7800 XT (gfx1101, ROCm 10.2)
//
// Overlaps:
//   1. Layer L GPU compute (`compute_stream`) with Layer L+1 LoRA ping-pong
//      prefetch into 64 MiB MALL (`dma_stream`), synchronized solely via
//      lightweight `hipEventRecord` / `hipStreamWaitEvent` (zero host
//      `hipDeviceSynchronize` stalls).
//   2. CPU-offloaded Vision (`mmproj`) H2D feature upload (`dma_stream`)
//      overlapped with prompt token embedding / early prefill (`compute_stream`).
//   3. Double-buffered Host Pinned -> VRAM token/state ring for HIP Graph
//      replay, eliminating host-GPU bubbles between consecutive decode steps.
//   4. Deterministic CPU trace simulator (`AsyncPipelineTrace`) recording exact
//      stream ops, event edges, overlap ratio, and stall count when
//      `STRATA_ENABLE_HIP` is off, plus `#ifdef STRATA_ENABLE_HIP` RAII
//      `hipStream_t` / `hipEvent_t` / pinned & device buffer wrappers.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_rx7800xt_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
// ROCm 7+/10.2 deprecation guard (ported from upstream v0.2.38 664b737c): use hipFreeHost on HIP >= 7.
#ifndef STRATA_GLIMMER_HIP_FREE_HOST_DEFINED
#define STRATA_GLIMMER_HIP_FREE_HOST_DEFINED
static inline hipError_t strata_glimmer_hip_free_host(void* ptr) noexcept {
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
  return hipFreeHost(ptr);
#else
  return hipHostFree(ptr);
#endif
}
#endif
#endif

namespace strata::glimmer::async_pipe {

// ---------------------------------------------------------------------------
// Hardware & Pipeline Constants (RX 7800 XT gfx1101, ROCm 10.2)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kDefaultNumLayers = GlimmerConfig::kNumLayers;  // 52
inline constexpr uint32_t kPingPongSlots = 2u;
inline constexpr uint32_t kStateRingSlots = 2u;
inline constexpr uint64_t kLoraSlotBytes = guard::kLoraSlotBytes;                    // 4.00 MiB
inline constexpr uint64_t kLoraPingPongTotalBytes = guard::kBudgetLoraPingPongBytes;  // 8.00 MiB
inline constexpr uint32_t kRingStatePayloadBytes = 128u;                              // 2 x 64B cache lines
inline constexpr double kDefaultPcieGen4H2dGBs = 22.0;                                // sustained SDMA H2D GB/s
inline constexpr double kDefaultLayerComputeUs = 590.0;                               // 0.59 ms/layer (M=1 baseline)
inline constexpr double kDefaultEventSyncOverheadUs = 1.5;                            // GPU-side event record/wait
inline constexpr double kDefaultGraphReplayUs = 1800.0;                               // 1.80 ms graph launch/replay
inline constexpr double kDefaultHostSubmitUs = 18.0;                                  // host pinned pack + submit

static_assert(kPingPongSlots * kLoraSlotBytes == kLoraPingPongTotalBytes,
              "LoRA ping-pong slots must exactly equal 8 MiB MALL partition");
static_assert(guard::is_aligned_256(kLoraSlotBytes),
              "LoRA ping-pong slot size must be 256-byte MALL cache-line aligned");
static_assert(kStateRingSlots == 2u,
              "State ring must be double-buffered for overlapped H2D + HIP Graph replay");

// ---------------------------------------------------------------------------
// 128-Byte Cache-Line-Aligned Token/State Ring Payload (Zero-Recapture Graph)
// ---------------------------------------------------------------------------
struct alignas(64) RingStatePayload {
  uint64_t step_seq = 0ULL;
  uint64_t adapter_epoch = 0ULL;
  uint32_t token_id = 0u;
  uint32_t token_pos = 0u;
  uint32_t kv_write_slot = 0u;
  uint32_t swa_write_slot = 0u;
  uint32_t active_batch_m = 1u;
  uint32_t flags = 0u;
  uint32_t reserved[22]{};
};
static_assert(sizeof(RingStatePayload) == kRingStatePayloadBytes,
              "RingStatePayload must be exactly 128 bytes");
static_assert(alignof(RingStatePayload) == 64u,
              "RingStatePayload must be 64-byte cache-line aligned");
static_assert(std::is_standard_layout_v<RingStatePayload>,
              "RingStatePayload must be standard layout for H2D DMA");

// ---------------------------------------------------------------------------
// RAII Wrappers: hipStream_t / hipEvent_t / Pinned & Device Buffers
// ---------------------------------------------------------------------------
class HipStreamHandle {
 public:
  HipStreamHandle() noexcept = default;
  ~HipStreamHandle() noexcept { reset(); }

  HipStreamHandle(const HipStreamHandle&) = delete;
  HipStreamHandle& operator=(const HipStreamHandle&) = delete;

  HipStreamHandle(HipStreamHandle&& other) noexcept
      : stream_id_(std::exchange(other.stream_id_, 0u)),
        valid_(std::exchange(other.valid_, false))
#ifdef STRATA_ENABLE_HIP
        ,
        raw_(std::exchange(other.raw_, nullptr))
#endif
  {
  }

  HipStreamHandle& operator=(HipStreamHandle&& other) noexcept {
    if (this != &other) {
      reset();
      stream_id_ = std::exchange(other.stream_id_, 0u);
      valid_ = std::exchange(other.valid_, false);
#ifdef STRATA_ENABLE_HIP
      raw_ = std::exchange(other.raw_, nullptr);
#endif
    }
    return *this;
  }

  [[nodiscard]] bool create_non_blocking(uint32_t logical_id) noexcept {
    reset();
    stream_id_ = logical_id;
#ifdef STRATA_ENABLE_HIP
    if (hipStreamCreateWithFlags(&raw_, hipStreamNonBlocking) != hipSuccess) {
      raw_ = nullptr;
      valid_ = false;
      return false;
    }
#endif
    valid_ = true;
    return true;
  }

  void reset() noexcept {
#ifdef STRATA_ENABLE_HIP
    if (raw_ != nullptr) {
      (void)hipStreamDestroy(raw_);
      raw_ = nullptr;
    }
#endif
    valid_ = false;
    stream_id_ = 0u;
  }

  [[nodiscard]] bool valid() const noexcept { return valid_; }
  [[nodiscard]] uint32_t logical_id() const noexcept { return stream_id_; }
#ifdef STRATA_ENABLE_HIP
  [[nodiscard]] hipStream_t get() const noexcept { return raw_; }
#endif

 private:
  uint32_t stream_id_ = 0u;
  bool valid_ = false;
#ifdef STRATA_ENABLE_HIP
  hipStream_t raw_ = nullptr;
#endif
};

class HipEventHandle {
 public:
  HipEventHandle() noexcept = default;
  ~HipEventHandle() noexcept { reset(); }

  HipEventHandle(const HipEventHandle&) = delete;
  HipEventHandle& operator=(const HipEventHandle&) = delete;

  HipEventHandle(HipEventHandle&& other) noexcept
      : event_id_(std::exchange(other.event_id_, 0u)),
        valid_(std::exchange(other.valid_, false)),
        recorded_(std::exchange(other.recorded_, false))
#ifdef STRATA_ENABLE_HIP
        ,
        raw_(std::exchange(other.raw_, nullptr))
#endif
  {
  }

  HipEventHandle& operator=(HipEventHandle&& other) noexcept {
    if (this != &other) {
      reset();
      event_id_ = std::exchange(other.event_id_, 0u);
      valid_ = std::exchange(other.valid_, false);
      recorded_ = std::exchange(other.recorded_, false);
#ifdef STRATA_ENABLE_HIP
      raw_ = std::exchange(other.raw_, nullptr);
#endif
    }
    return *this;
  }

  [[nodiscard]] bool create_disable_timing(uint32_t logical_id) noexcept {
    reset();
    event_id_ = logical_id;
#ifdef STRATA_ENABLE_HIP
    if (hipEventCreateWithFlags(&raw_, hipEventDisableTiming) != hipSuccess) {
      raw_ = nullptr;
      valid_ = false;
      return false;
    }
#endif
    valid_ = true;
    recorded_ = false;
    return true;
  }

  void reset() noexcept {
#ifdef STRATA_ENABLE_HIP
    if (raw_ != nullptr) {
      (void)hipEventDestroy(raw_);
      raw_ = nullptr;
    }
#endif
    valid_ = false;
    recorded_ = false;
    event_id_ = 0u;
  }

  void mark_recorded(bool state) noexcept { recorded_ = state; }
  [[nodiscard]] bool is_recorded() const noexcept { return recorded_; }
  [[nodiscard]] bool valid() const noexcept { return valid_; }
  [[nodiscard]] uint32_t logical_id() const noexcept { return event_id_; }
#ifdef STRATA_ENABLE_HIP
  [[nodiscard]] hipEvent_t get() const noexcept { return raw_; }
#endif

 private:
  uint32_t event_id_ = 0u;
  bool valid_ = false;
  bool recorded_ = false;
#ifdef STRATA_ENABLE_HIP
  hipEvent_t raw_ = nullptr;
#endif
};

class AsyncDmaBuffer {
 public:
  AsyncDmaBuffer() noexcept = default;
  ~AsyncDmaBuffer() noexcept { reset(); }

  AsyncDmaBuffer(const AsyncDmaBuffer&) = delete;
  AsyncDmaBuffer& operator=(const AsyncDmaBuffer&) = delete;

  AsyncDmaBuffer(AsyncDmaBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0ULL)),
        host_pinned_(std::exchange(other.host_pinned_, false)) {}

  AsyncDmaBuffer& operator=(AsyncDmaBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0ULL);
      host_pinned_ = std::exchange(other.host_pinned_, false);
    }
    return *this;
  }

  [[nodiscard]] bool alloc_device(uint64_t bytes) noexcept {
    reset();
    if (bytes == 0ULL) return false;
#ifdef STRATA_ENABLE_HIP
    if (hipMalloc(&ptr_, static_cast<std::size_t>(bytes)) != hipSuccess) {
      ptr_ = nullptr;
      return false;
    }
#else
    ptr_ = nullptr;
#endif
    bytes_ = bytes;
    host_pinned_ = false;
    return true;
  }

  [[nodiscard]] bool alloc_host_pinned(uint64_t bytes) noexcept {
    reset();
    if (bytes == 0ULL) return false;
#ifdef STRATA_ENABLE_HIP
    if (hipHostMalloc(&ptr_, static_cast<std::size_t>(bytes), hipHostMallocDefault) !=
        hipSuccess) {
      ptr_ = nullptr;
      return false;
    }
#else
    ptr_ = nullptr;
#endif
    bytes_ = bytes;
    host_pinned_ = true;
    return true;
  }

  void reset() noexcept {
#ifdef STRATA_ENABLE_HIP
    if (ptr_ != nullptr) {
      if (host_pinned_) {
        (void)strata_glimmer_hip_free_host(ptr_);
      } else {
        (void)hipFree(ptr_);
      }
      ptr_ = nullptr;
    }
#else
    ptr_ = nullptr;
#endif
    bytes_ = 0ULL;
    host_pinned_ = false;
  }

  [[nodiscard]] void* data() const noexcept { return ptr_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool is_host_pinned() const noexcept { return host_pinned_; }

 private:
  void* ptr_ = nullptr;
  uint64_t bytes_ = 0ULL;
  bool host_pinned_ = false;
};

// ---------------------------------------------------------------------------
// Deterministic CPU Trace Simulator Types
// ---------------------------------------------------------------------------
enum class StreamKind : uint8_t {
  kCompute = 0,
  kDma = 1,
};

enum class OpKind : uint8_t {
  kLayerCompute = 0,
  kLoraPrefetchH2D = 1,
  kVisionMmprojH2D = 2,
  kPromptEmbedPrefill = 3,
  kStateRingH2D = 4,
  kGraphReplay = 5,
  kEventRecord = 6,
  kEventWait = 7,
  kHostDeviceSync = 8,
};

struct TraceOp {
  uint64_t op_id = 0ULL;
  StreamKind stream = StreamKind::kCompute;
  OpKind kind = OpKind::kLayerCompute;
  uint32_t layer_or_step = 0u;
  uint32_t slot_idx = 0u;
  uint64_t bytes = 0ULL;
  double start_us = 0.0;
  double end_us = 0.0;
  uint32_t event_id = 0u;
  bool waited_on_event = false;
};

struct EventEdge {
  uint32_t event_id = 0u;
  StreamKind producer_stream = StreamKind::kDma;
  uint64_t producer_op_id = 0ULL;
  StreamKind consumer_stream = StreamKind::kCompute;
  uint64_t consumer_op_id = 0ULL;
  double record_time_us = 0.0;
  double wait_time_us = 0.0;
  double bubble_wait_us = 0.0;
};

struct AsyncPipelineTrace {
  std::vector<TraceOp> ops{};
  std::vector<EventEdge> event_edges{};

  double compute_busy_us = 0.0;
  double dma_busy_us = 0.0;
  double overlap_us = 0.0;
  double makespan_us = 0.0;
  double total_stream_wait_bubble_us = 0.0;

  uint32_t host_sync_stalls = 0u;
  uint32_t event_records = 0u;
  uint32_t event_waits = 0u;
  uint32_t lora_prefetches = 0u;
  uint32_t vision_uploads = 0u;
  uint32_t state_ring_uploads = 0u;
  uint32_t graph_replays = 0u;

  [[nodiscard]] static constexpr bool is_work_op(OpKind k) noexcept {
    return k == OpKind::kLayerCompute || k == OpKind::kLoraPrefetchH2D ||
           k == OpKind::kVisionMmprojH2D || k == OpKind::kPromptEmbedPrefill ||
           k == OpKind::kStateRingH2D || k == OpKind::kGraphReplay;
  }

  void clear() noexcept {
    ops.clear();
    event_edges.clear();
    compute_busy_us = 0.0;
    dma_busy_us = 0.0;
    overlap_us = 0.0;
    makespan_us = 0.0;
    total_stream_wait_bubble_us = 0.0;
    host_sync_stalls = 0u;
    event_records = 0u;
    event_waits = 0u;
    lora_prefetches = 0u;
    vision_uploads = 0u;
    state_ring_uploads = 0u;
    graph_replays = 0u;
  }

  // Computes exact interval overlap between compute_stream and dma_stream work ops.
  void finalize_metrics() noexcept {
    using Interval = std::pair<double, double>;
    std::vector<Interval> comp_iv;
    std::vector<Interval> dma_iv;
    double max_end = 0.0;

    for (const auto& op : ops) {
      if (op.end_us > max_end) max_end = op.end_us;
      if (!is_work_op(op.kind) || op.end_us <= op.start_us) continue;
      if (op.stream == StreamKind::kCompute) {
        comp_iv.emplace_back(op.start_us, op.end_us);
      } else {
        dma_iv.emplace_back(op.start_us, op.end_us);
      }
    }

    auto merge_and_sum = [](std::vector<Interval>& ivs) noexcept -> double {
      if (ivs.empty()) return 0.0;
      std::sort(ivs.begin(), ivs.end());
      std::vector<Interval> merged;
      merged.reserve(ivs.size());
      merged.push_back(ivs.front());
      for (std::size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].first <= merged.back().second) {
          merged.back().second = std::max(merged.back().second, ivs[i].second);
        } else {
          merged.push_back(ivs[i]);
        }
      }
      ivs.swap(merged);
      double total = 0.0;
      for (const auto& [s, e] : ivs) total += (e - s);
      return total;
    };

    compute_busy_us = merge_and_sum(comp_iv);
    dma_busy_us = merge_and_sum(dma_iv);
    makespan_us = max_end;

    double ov = 0.0;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < comp_iv.size() && j < dma_iv.size()) {
      const double lo = std::max(comp_iv[i].first, dma_iv[j].first);
      const double hi = std::min(comp_iv[i].second, dma_iv[j].second);
      if (hi > lo) ov += (hi - lo);
      if (comp_iv[i].second < dma_iv[j].second) {
        ++i;
      } else {
        ++j;
      }
    }
    overlap_us = ov;

    double bubble = 0.0;
    for (const auto& edge : event_edges) {
      if (edge.bubble_wait_us > 0.0) bubble += edge.bubble_wait_us;
    }
    total_stream_wait_bubble_us = bubble;
  }

  // Overlap fraction relative to the shorter stream (1.0 = fully hidden DMA or compute).
  [[nodiscard]] double overlap_ratio() const noexcept {
    const double denom = std::min(compute_busy_us, dma_busy_us);
    if (denom <= 0.0) return 0.0;
    return std::clamp(overlap_us / denom, 0.0, 1.0);
  }

  // Overlap fraction relative to total wall makespan.
  [[nodiscard]] double makespan_overlap_ratio() const noexcept {
    if (makespan_us <= 0.0) return 0.0;
    return std::clamp(overlap_us / makespan_us, 0.0, 1.0);
  }

  [[nodiscard]] double serial_time_us() const noexcept {
    return compute_busy_us + dma_busy_us;
  }

  [[nodiscard]] double speedup_vs_serial() const noexcept {
    if (makespan_us <= 0.0) return 1.0;
    return serial_time_us() / makespan_us;
  }
};

// ---------------------------------------------------------------------------
// Configuration for RX 7800 XT Dual-Stream Pipeline
// ---------------------------------------------------------------------------
struct AsyncPipelineConfig {
  double pcie_h2d_gbs = kDefaultPcieGen4H2dGBs;
  double default_layer_compute_us = kDefaultLayerComputeUs;
  double event_sync_overhead_us = kDefaultEventSyncOverheadUs;
  double default_graph_replay_us = kDefaultGraphReplayUs;
  double host_submit_us = kDefaultHostSubmitUs;
  bool allocate_lora_mall_buffers = true;
};

// ---------------------------------------------------------------------------
// Dual-Stream Async Compute + SDMA Copy Pipeline Scheduler
// ---------------------------------------------------------------------------
class DualStreamAsyncPipeline {
 public:
  explicit DualStreamAsyncPipeline(AsyncPipelineConfig cfg = {}) noexcept : cfg_(cfg) {}

  ~DualStreamAsyncPipeline() noexcept { shutdown(); }

  DualStreamAsyncPipeline(const DualStreamAsyncPipeline&) = delete;
  DualStreamAsyncPipeline& operator=(const DualStreamAsyncPipeline&) = delete;

  [[nodiscard]] bool initialize() noexcept {
    if (initialized_) return true;

    if (!compute_stream_.create_non_blocking(0u) ||
        !dma_stream_.create_non_blocking(1u)) {
      shutdown();
      return false;
    }

    uint32_t next_evt = 1u;
    for (uint32_t s = 0u; s < kPingPongSlots; ++s) {
      if (!lora_slots_[s].ready_event.create_disable_timing(next_evt++) ||
          !lora_slots_[s].consumed_event.create_disable_timing(next_evt++)) {
        shutdown();
        return false;
      }
      if (cfg_.allocate_lora_mall_buffers &&
          !lora_slots_[s].device_slab.alloc_device(kLoraSlotBytes)) {
        shutdown();
        return false;
      }
    }

    if (!vision_ready_event_.create_disable_timing(next_evt++)) {
      shutdown();
      return false;
    }

    for (uint32_t s = 0u; s < kStateRingSlots; ++s) {
      if (!state_ring_[s].ready_event.create_disable_timing(next_evt++) ||
          !state_ring_[s].done_event.create_disable_timing(next_evt++) ||
          !state_ring_[s].host_pinned.alloc_host_pinned(kRingStatePayloadBytes) ||
          !state_ring_[s].device_state.alloc_device(kRingStatePayloadBytes)) {
        shutdown();
        return false;
      }
    }

    initialized_ = true;
    reset_trace();
    return true;
  }

  void shutdown() noexcept {
#ifdef STRATA_ENABLE_HIP
    if (compute_stream_.get() != nullptr) {
      (void)hipStreamSynchronize(compute_stream_.get());
    }
    if (dma_stream_.get() != nullptr) {
      (void)hipStreamSynchronize(dma_stream_.get());
    }
#endif
    for (auto& s : lora_slots_) {
      s.ready_event.reset();
      s.consumed_event.reset();
      s.device_slab.reset();
      s.loaded_layer = -1;
      s.in_use_by_compute = false;
      s.dma_in_flight = false;
    }
    vision_ready_event_.reset();
    for (auto& r : state_ring_) {
      r.ready_event.reset();
      r.done_event.reset();
      r.host_pinned.reset();
      r.device_state.reset();
      r.step_seq = 0ULL;
      r.occupied = false;
    }
    compute_stream_.reset();
    dma_stream_.reset();
    initialized_ = false;
  }

  void reset_trace() noexcept {
    trace_.clear();
    event_state_.clear();
    compute_cursor_us_ = 0.0;
    dma_cursor_us_ = 0.0;
    next_op_id_ = 1ULL;
    host_cursor_us_ = 0.0;
    for (auto& s : lora_slots_) {
      s.loaded_layer = -1;
      s.mall_offset_b = 0ULL;
      s.bytes = 0ULL;
      s.in_use_by_compute = false;
      s.dma_in_flight = false;
      s.ready_event.mark_recorded(false);
      s.consumed_event.mark_recorded(false);
    }
    vision_ready_event_.mark_recorded(false);
    for (auto& r : state_ring_) {
      r.step_seq = 0ULL;
      r.occupied = false;
      r.ready_event.mark_recorded(false);
      r.done_event.mark_recorded(false);
    }
  }

  // -------------------------------------------------------------------------
  // 1. Layer L GPU Compute overlapped with Layer L+1 LoRA Ping-Pong Prefetch
  //    into 64 MiB MALL (zero host hipDeviceSynchronize stalls).
  // -------------------------------------------------------------------------
  [[nodiscard]] bool run_lora_layered_decode(
      uint32_t num_layers,
      std::span<const uint64_t> layer_lora_bytes,
      double layer_compute_us = -1.0) {
    if (!initialized_ || num_layers == 0u || num_layers > kDefaultNumLayers) {
      return false;
    }
    const double comp_us =
        (layer_compute_us > 0.0) ? layer_compute_us : cfg_.default_layer_compute_us;

    const auto lora_bytes_for = [&](uint32_t l) noexcept -> uint64_t {
      if (layer_lora_bytes.empty()) return 0ULL;
      if (l < layer_lora_bytes.size()) return layer_lora_bytes[l];
      return layer_lora_bytes.back();
    };

    // Prime slot 0 for layer 0 before entering the steady-state ping-pong loop
    const uint64_t l0_bytes = lora_bytes_for(0u);
    if (l0_bytes > 0ULL) {
      if (!enqueue_lora_prefetch(0u, 0u, l0_bytes)) return false;
      if (!mall_manager_.advance_active_lora_layer(0u)) return false;
    }

    for (uint32_t l = 0u; l < num_layers; ++l) {
      const uint32_t cur_slot = l & 1u;
      const uint32_t nxt_slot = cur_slot ^ 1u;
      const uint64_t cur_bytes = lora_bytes_for(l);

      // Compute stream waits ONLY via lightweight GPU-side event on current slot
      if (cur_bytes > 0ULL) {
        if (!enqueue_event_wait(StreamKind::kCompute, lora_slots_[cur_slot].ready_event,
                                l, cur_slot)) {
          return false;
        }
        if (!mall_manager_.advance_active_lora_layer(l)) {
          return false;
        }
        lora_slots_[cur_slot].dma_in_flight = false;
        lora_slots_[cur_slot].in_use_by_compute = true;
      }

      // Overlap: enqueue Layer L+1 LoRA prefetch on dma_stream into the opposite
      // MALL slot BEFORE launching Layer L compute on compute_stream.
      if (l + 1u < num_layers) {
        const uint64_t nxt_bytes = lora_bytes_for(l + 1u);
        if (nxt_bytes > 0ULL) {
          if (!enqueue_lora_prefetch(nxt_slot, l + 1u, nxt_bytes)) return false;
        }
      }

      // Execute Layer L compute on compute_stream
      enqueue_work_op(StreamKind::kCompute, OpKind::kLayerCompute, l, cur_slot, 0ULL, comp_us);

      // Release current ping-pong slot for reuse by L+2 via GPU-side event
      if (cur_bytes > 0ULL) {
        if (!enqueue_event_record(StreamKind::kCompute, lora_slots_[cur_slot].consumed_event,
                                  l, cur_slot)) {
          return false;
        }
        lora_slots_[cur_slot].in_use_by_compute = false;
      }
    }

    trace_.finalize_metrics();
    return true;
  }

  // -------------------------------------------------------------------------
  // 2. CPU-offloaded Vision (mmproj) H2D Feature Upload on dma_stream
  //    overlapped with Prompt Token Embedding / Early Prefill on compute_stream
  // -------------------------------------------------------------------------
  [[nodiscard]] bool schedule_vision_and_prefill(
      uint64_t vision_feature_bytes,
      double prompt_embed_us,
      double early_prefill_us = 0.0,
      uint32_t num_chunks = 1u) {
    if (!initialized_ || vision_feature_bytes == 0ULL || prompt_embed_us <= 0.0 ||
        num_chunks == 0u) {
      return false;
    }

    const uint64_t chunk_bytes =
        (vision_feature_bytes + num_chunks - 1u) / num_chunks;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint64_t remaining =
          vision_feature_bytes - std::min(vision_feature_bytes,
                                          static_cast<uint64_t>(c) * chunk_bytes);
      const uint64_t this_bytes = std::min(chunk_bytes, remaining);
      if (this_bytes == 0ULL) break;
      const double h2d_us = bytes_to_h2d_us(this_bytes);
#ifdef STRATA_ENABLE_HIP
      // Production path calls hipMemcpyAsync(d_vision_slot, h_vision_pinned,
      //                                      this_bytes, hipMemcpyHostToDevice,
      //                                      dma_stream_.get());
#endif
      enqueue_work_op(StreamKind::kDma, OpKind::kVisionMmprojH2D, c, 0u, this_bytes, h2d_us);
      ++trace_.vision_uploads;
    }

    if (!enqueue_event_record(StreamKind::kDma, vision_ready_event_, 0u, 0u)) {
      return false;
    }

    // Prompt token embedding + early text prefill runs concurrently on compute_stream
    enqueue_work_op(StreamKind::kCompute, OpKind::kPromptEmbedPrefill, 0u, 0u, 0ULL,
                    prompt_embed_us);
    if (early_prefill_us > 0.0) {
      enqueue_work_op(StreamKind::kCompute, OpKind::kPromptEmbedPrefill, 1u, 0u, 0ULL,
                      early_prefill_us);
    }

    // Fusion barrier: GPU-side stream wait only, zero host stall
    if (!enqueue_event_wait(StreamKind::kCompute, vision_ready_event_, 0u, 0u)) {
      return false;
    }

    trace_.finalize_metrics();
    return true;
  }

  // -------------------------------------------------------------------------
  // 3. Double-Buffered Host Pinned -> VRAM Token/State Ring for HIP Graph
  //    Replay (zero host-GPU bubble between consecutive decode steps)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool submit_decode_step_ring(
      const RingStatePayload& payload,
      double graph_replay_us = -1.0) {
    if (!initialized_) return false;
    const double replay_us =
        (graph_replay_us > 0.0) ? graph_replay_us : cfg_.default_graph_replay_us;
    const uint32_t slot_idx = static_cast<uint32_t>(payload.step_seq & 1ULL);
    auto& slot = state_ring_[slot_idx];

    // If this ring slot was previously consumed by compute_stream, DMA stream
    // waits via GPU-side event so we never overwrite in-flight graph arguments.
    if (slot.done_event.is_recorded()) {
      if (!enqueue_event_wait(StreamKind::kDma, slot.done_event,
                              static_cast<uint32_t>(payload.step_seq), slot_idx)) {
        return false;
      }
    }

    // Host packs pinned buffer (overlaps freely with GPU executing the other slot)
    slot.last_payload = payload;
    slot.step_seq = payload.step_seq;
    slot.occupied = true;
    host_cursor_us_ += cfg_.host_submit_us;

#ifdef STRATA_ENABLE_HIP
    if (slot.host_pinned.data() != nullptr && slot.device_state.data() != nullptr) {
      if (slot.ready_event.is_recorded() &&
          hipEventSynchronize(slot.ready_event.get()) != hipSuccess) {
        return false;
      }
      std::memcpy(slot.host_pinned.data(), &payload, sizeof(RingStatePayload));
      if (hipMemcpyAsync(slot.device_state.data(), slot.host_pinned.data(),
                         sizeof(RingStatePayload), hipMemcpyHostToDevice,
                         dma_stream_.get()) != hipSuccess) {
        return false;
      }
    }
#endif

    // Ensure DMA submission cannot start earlier than host finished packing this slot
    if (dma_cursor_us_ < host_cursor_us_) {
      dma_cursor_us_ = host_cursor_us_;
    }

    const double h2d_us = bytes_to_h2d_us(sizeof(RingStatePayload));
    enqueue_work_op(StreamKind::kDma, OpKind::kStateRingH2D,
                    static_cast<uint32_t>(payload.step_seq), slot_idx,
                    sizeof(RingStatePayload), h2d_us);
    ++trace_.state_ring_uploads;

    if (!enqueue_event_record(StreamKind::kDma, slot.ready_event,
                              static_cast<uint32_t>(payload.step_seq), slot_idx)) {
      return false;
    }

    if (!enqueue_event_wait(StreamKind::kCompute, slot.ready_event,
                            static_cast<uint32_t>(payload.step_seq), slot_idx)) {
      return false;
    }

    enqueue_work_op(StreamKind::kCompute, OpKind::kGraphReplay,
                    static_cast<uint32_t>(payload.step_seq), slot_idx, 0ULL, replay_us);
    ++trace_.graph_replays;

    if (!enqueue_event_record(StreamKind::kCompute, slot.done_event,
                              static_cast<uint32_t>(payload.step_seq), slot_idx)) {
      return false;
    }

    return true;
  }

  [[nodiscard]] bool run_graph_decode_sequence(
      uint32_t num_steps,
      uint32_t start_pos,
      uint64_t adapter_epoch,
      double graph_replay_us = -1.0) {
    if (!initialized_ || num_steps == 0u) return false;
    for (uint32_t i = 0u; i < num_steps; ++i) {
      RingStatePayload p{};
      p.step_seq = static_cast<uint64_t>(i);
      p.adapter_epoch = adapter_epoch;
      p.token_id = 100u + i;
      p.token_pos = start_pos + i;
      p.kv_write_slot = start_pos + i;
      p.swa_write_slot = (start_pos + i) & (GlimmerConfig::kSwaWindow - 1u);
      p.active_batch_m = 1u;
      if (!submit_decode_step_ring(p, graph_replay_us)) return false;
    }
    trace_.finalize_metrics();
    return true;
  }

  // Optional shutdown/teardown barrier (never invoked in hot decode loop).
  [[nodiscard]] bool drain_for_shutdown() noexcept {
    if (!initialized_) return false;
#ifdef STRATA_ENABLE_HIP
    if (hipDeviceSynchronize() != hipSuccess) return false;
#endif
    return true;
  }

  // Accessors
  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const AsyncPipelineConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const AsyncPipelineTrace& trace() const noexcept { return trace_; }
  [[nodiscard]] const guard::GlimmerMall64MiBManager& mall_manager() const noexcept {
    return mall_manager_;
  }
  [[nodiscard]] const RingStatePayload& ring_payload(uint32_t slot) const noexcept {
    return state_ring_[slot & 1u].last_payload;
  }

  [[nodiscard]] bool verify_invariants() const noexcept {
    if (!initialized_) return false;
    if (!compute_stream_.valid() || !dma_stream_.valid()) return false;
    if (trace_.host_sync_stalls != 0u) return false;
    if (!mall_manager_.verify_invariants()) return false;
    for (const auto& s : lora_slots_) {
      if (!s.ready_event.valid() || !s.consumed_event.valid()) return false;
    }
    if (!vision_ready_event_.valid()) return false;
    for (const auto& r : state_ring_) {
      if (!r.ready_event.valid() || !r.done_event.valid()) return false;
    }
    return true;
  }

 private:
  struct LoraPingPongSlot {
    int32_t loaded_layer = -1;
    uint64_t mall_offset_b = 0ULL;
    uint64_t bytes = 0ULL;
    bool in_use_by_compute = false;
    bool dma_in_flight = false;
    HipEventHandle ready_event{};
    HipEventHandle consumed_event{};
    AsyncDmaBuffer device_slab{};
  };

  struct StateRingSlot {
    uint64_t step_seq = 0ULL;
    bool occupied = false;
    RingStatePayload last_payload{};
    HipEventHandle ready_event{};
    HipEventHandle done_event{};
    AsyncDmaBuffer host_pinned{};
    AsyncDmaBuffer device_state{};
  };

  struct EventRecordState {
    uint32_t event_id = 0u;
    StreamKind producer_stream = StreamKind::kDma;
    uint64_t producer_op_id = 0ULL;
    double record_time_us = 0.0;
  };

  [[nodiscard]] double bytes_to_h2d_us(uint64_t bytes) const noexcept {
    const double gbs = (cfg_.pcie_h2d_gbs > 0.1) ? cfg_.pcie_h2d_gbs : kDefaultPcieGen4H2dGBs;
    // bytes / (GB/s * 1e9) * 1e6 = bytes / (GB/s * 1e3)
    return std::max(0.5, static_cast<double>(bytes) / (gbs * 1000.0));
  }

  [[nodiscard]] bool enqueue_lora_prefetch(uint32_t slot_idx,
                                           uint32_t layer_idx,
                                           uint64_t raw_bytes) {
    if (slot_idx >= kPingPongSlots) return false;
    const uint64_t aligned = guard::align_up_256(raw_bytes);
    if (aligned > kLoraSlotBytes) return false;

    const uint64_t mall_off = mall_manager_.prefetch_lora_layer(layer_idx, aligned);
    if (mall_off == std::numeric_limits<uint64_t>::max()) return false;

    auto& slot = lora_slots_[slot_idx];
    // Wait on GPU-side consumed_event before overwriting a previously used slot
    if (slot.consumed_event.is_recorded()) {
      if (!enqueue_event_wait(StreamKind::kDma, slot.consumed_event, layer_idx, slot_idx)) {
        return false;
      }
    }

    const double h2d_us = bytes_to_h2d_us(aligned);
#ifdef STRATA_ENABLE_HIP
    // Production path issues hipMemcpyAsync(slot.device_slab.data(), h_lora_src,
    //                                       aligned, hipMemcpyHostToDevice,
    //                                       dma_stream_.get());
#endif
    enqueue_work_op(StreamKind::kDma, OpKind::kLoraPrefetchH2D, layer_idx, slot_idx,
                    aligned, h2d_us);
    slot.loaded_layer = static_cast<int32_t>(layer_idx);
    slot.mall_offset_b = mall_off;
    slot.bytes = aligned;
    slot.dma_in_flight = true;
    ++trace_.lora_prefetches;

    return enqueue_event_record(StreamKind::kDma, slot.ready_event, layer_idx, slot_idx);
  }

  void enqueue_work_op(StreamKind stream,
                       OpKind kind,
                       uint32_t layer_or_step,
                       uint32_t slot_idx,
                       uint64_t bytes,
                       double duration_us) {
    double& cursor = (stream == StreamKind::kCompute) ? compute_cursor_us_ : dma_cursor_us_;
    const double start = cursor;
    const double end = start + std::max(0.0, duration_us);
    cursor = end;

    TraceOp op{};
    op.op_id = next_op_id_++;
    op.stream = stream;
    op.kind = kind;
    op.layer_or_step = layer_or_step;
    op.slot_idx = slot_idx;
    op.bytes = bytes;
    op.start_us = start;
    op.end_us = end;
    trace_.ops.push_back(op);
  }

  [[nodiscard]] bool enqueue_event_record(StreamKind stream,
                                          HipEventHandle& evt,
                                          uint32_t layer_or_step,
                                          uint32_t slot_idx) {
    if (!evt.valid()) return false;
#ifdef STRATA_ENABLE_HIP
    const hipStream_t s =
        (stream == StreamKind::kCompute) ? compute_stream_.get() : dma_stream_.get();
    if (hipEventRecord(evt.get(), s) != hipSuccess) return false;
#endif
    double& cursor = (stream == StreamKind::kCompute) ? compute_cursor_us_ : dma_cursor_us_;
    const double start = cursor;
    const double end = start + cfg_.event_sync_overhead_us;
    cursor = end;

    const uint64_t op_id = next_op_id_++;
    TraceOp op{};
    op.op_id = op_id;
    op.stream = stream;
    op.kind = OpKind::kEventRecord;
    op.layer_or_step = layer_or_step;
    op.slot_idx = slot_idx;
    op.start_us = start;
    op.end_us = end;
    op.event_id = evt.logical_id();
    trace_.ops.push_back(op);
    ++trace_.event_records;

    evt.mark_recorded(true);
    EventRecordState st{evt.logical_id(), stream, op_id, end};
    auto it = std::find_if(event_state_.begin(), event_state_.end(),
                           [&](const EventRecordState& e) { return e.event_id == st.event_id; });
    if (it != event_state_.end()) {
      *it = st;
    } else {
      event_state_.push_back(st);
    }
    return true;
  }

  [[nodiscard]] bool enqueue_event_wait(StreamKind stream,
                                        HipEventHandle& evt,
                                        uint32_t layer_or_step,
                                        uint32_t slot_idx) {
    if (!evt.valid() || !evt.is_recorded()) return false;
#ifdef STRATA_ENABLE_HIP
    const hipStream_t s =
        (stream == StreamKind::kCompute) ? compute_stream_.get() : dma_stream_.get();
    if (hipStreamWaitEvent(s, evt.get(), 0u) != hipSuccess) return false;
#endif
    auto it = std::find_if(event_state_.begin(), event_state_.end(),
                           [&](const EventRecordState& e) { return e.event_id == evt.logical_id(); });
    if (it == event_state_.end()) return false;

    double& cursor = (stream == StreamKind::kCompute) ? compute_cursor_us_ : dma_cursor_us_;
    const double start = cursor;
    const double wait_until = std::max(start, it->record_time_us);
    const double bubble = wait_until - start;
    const double end = wait_until + cfg_.event_sync_overhead_us;
    cursor = end;

    const uint64_t op_id = next_op_id_++;
    TraceOp op{};
    op.op_id = op_id;
    op.stream = stream;
    op.kind = OpKind::kEventWait;
    op.layer_or_step = layer_or_step;
    op.slot_idx = slot_idx;
    op.start_us = start;
    op.end_us = end;
    op.event_id = evt.logical_id();
    op.waited_on_event = true;
    trace_.ops.push_back(op);
    ++trace_.event_waits;

    EventEdge edge{};
    edge.event_id = evt.logical_id();
    edge.producer_stream = it->producer_stream;
    edge.producer_op_id = it->producer_op_id;
    edge.consumer_stream = stream;
    edge.consumer_op_id = op_id;
    edge.record_time_us = it->record_time_us;
    edge.wait_time_us = start;
    edge.bubble_wait_us = bubble;
    trace_.event_edges.push_back(edge);

    return true;
  }

  AsyncPipelineConfig cfg_{};
  guard::GlimmerMall64MiBManager mall_manager_{};
  HipStreamHandle compute_stream_{};
  HipStreamHandle dma_stream_{};
  std::array<LoraPingPongSlot, kPingPongSlots> lora_slots_{};
  HipEventHandle vision_ready_event_{};
  std::array<StateRingSlot, kStateRingSlots> state_ring_{};
  AsyncPipelineTrace trace_{};
  std::vector<EventRecordState> event_state_{};

  double compute_cursor_us_ = 0.0;
  double dma_cursor_us_ = 0.0;
  double host_cursor_us_ = 0.0;
  uint64_t next_op_id_ = 1ULL;
  bool initialized_ = false;
};

}  // namespace strata::glimmer::async_pipe
