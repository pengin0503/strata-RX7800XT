#pragma once

// RDNA3 gfx1101 (RX 7800 XT 16GB VRAM) + Ryzen 7 9700X (32GB DDR5, AVX-512)
// Hybrid GPU+CPU Backend Bridge, Stream/Ring-Buffer Coordinator, and 0-SSD Budget Enforcer
// for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
// Invariants: 0-SSD (ssd_spill_bytes==0), gfx1101 Wave32 launch bounds, CPU-only buildable,
// zero static getenv, zero raw atoi, zero unchecked hipMalloc/hipMemcpyAsync, zero hipGraph.

#include "../nemochonk_config.hpp"
#if __has_include("strata/common/http_json_core.hpp")
#include "strata/common/http_json_core.hpp"
#else
#include "../../../include/strata/common/http_json_core.hpp"
#endif
#include "../nemochonk_dsa_kv.hpp"
#include "../nemochonk_moe_scheduler.hpp"
#include "nemochonk_qwen4_gfx1101_reuse_bridge.hpp"

#if !defined(__HIPCC__)
#include "nemochonk_dsa_prefill_fused_gfx1101.hip"
#include "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"
#include "nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip"
#include "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../nemochonk_rdna3_v0238_adapt.hpp"
#if __has_include("strata/gfx1101/rdna3_external_wave5_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#else
#include "../../../include/strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#endif

// Wave s11p77: NemoChonk RDNA3 v0238 memory policy & Wave 5 CU-mode occupancy invariants.
static_assert(::strata::nemochonk::rdna3_v0238::kPpPoolMaxChunk == 4096U);
static_assert(::strata::gfx1101::ext_wave5::estimated_waves_per_simd_cu_mode(128u, 64u, 32768u) >= 2u);

#ifdef NEMOCHONK_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace strata::nemochonk::hip {

// 1. Hardware Constants & gfx1101 Launch Bounds Contract
inline constexpr uint32_t kGfx1101Wave32 = 32U;
inline constexpr uint32_t kGfx1101MaxGridX = 0x7FFFFFFFU;
inline constexpr uint32_t kGfx1101MaxGridY = 65535U;
inline constexpr uint32_t kGfx1101MaxGridZ = 65535U;
inline constexpr uint32_t kGfx1101MaxBlockThreads = 1024U;

inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

inline constexpr uint64_t kRx7800XtTotalVramBytes = 16ULL * kGiB;
inline constexpr uint64_t kRx7800XtSafeVramCapBytes = 14848ULL * kMiB; // 14.50 GiB
inline constexpr uint64_t kRyzen9700xTotalRamBytes = 32ULL * kGiB;
inline constexpr uint64_t kRyzen9700xSafeRamCapBytes = 28ULL * kGiB;
inline constexpr uint32_t kRyzen9700xDefaultAvx512Workers = 6U;
inline constexpr uint32_t kDefaultH2DRingSlots = 8U;
inline constexpr uint32_t kSdmaBlackoutEarlySublayers = 3U;

enum class BackendStatus : uint8_t {
  Ok = 0,
  InvalidArgument = 1,
  InvalidLaunchDims = 2,
  BudgetExceeded = 3,
  SsdSpillForbidden = 4,
  RingBufferFull = 5,
  HipRuntimeError = 6,
  NotInitialized = 7,
  DisabledByConfig = 8,
  AliasSafetyViolation = 9,
  UnsupportedCapability = 10,
};

struct Gfx1101LaunchDims {
  uint32_t grid_x = 1U, grid_y = 1U, grid_z = 1U;
  uint32_t block_x = kGfx1101Wave32, block_y = 1U, block_z = 1U;
};

inline BackendStatus validate_gfx1101_launch_dims(const Gfx1101LaunchDims& d) noexcept {
  if (d.grid_x == 0U || d.grid_y == 0U || d.grid_z == 0U ||
      d.grid_x > kGfx1101MaxGridX || d.grid_y > kGfx1101MaxGridY || d.grid_z > kGfx1101MaxGridZ ||
      d.block_x == 0U || d.block_y == 0U || d.block_z == 0U ||
      d.block_x > kGfx1101MaxBlockThreads || d.block_y > kGfx1101MaxBlockThreads ||
      d.block_z > kGfx1101MaxBlockThreads) {
    return BackendStatus::InvalidLaunchDims;
  }
  const uint64_t tpb = static_cast<uint64_t>(d.block_x) * d.block_y * d.block_z;
  if (tpb == 0ULL || tpb > kGfx1101MaxBlockThreads || (tpb % kGfx1101Wave32) != 0ULL) {
    return BackendStatus::InvalidLaunchDims;
  }
  return BackendStatus::Ok;
}

// 2. Strict 0-SSD Hybrid Memory Budget Accounting (RX 7800 XT + 32GB DDR5)
struct HybridBudgetConfig {
  uint64_t vram_safe_cap_bytes = kRx7800XtSafeVramCapBytes;
  uint64_t ram_safe_cap_bytes = kRyzen9700xSafeRamCapBytes;
  uint64_t vram_trunk_and_shared_bytes = 6144ULL * kMiB;
  uint64_t bytes_per_routed_expert = 1536ULL * 1024ULL;
  uint32_t vram_hot_experts_per_layer = 96U;
  uint32_t h2d_ring_slots = kDefaultH2DRingSlots;
  uint32_t dsa_max_context_tokens = 131072U;
  bool dsa_fp8_cache = true;
  uint32_t cpu_worker_threads = kRyzen9700xDefaultAvx512Workers;
  uint32_t promote_threshold = 2U;
  bool enable_early_layer_sdma_blackout = true;
  bool enable_rdna3_v0238_policy = true;
  bool enable_wave5_runtime_tuning = true;
  bool direct_pin_opt_in = false;
  uint32_t pp_pool_max_chunk = ::strata::nemochonk::rdna3_v0238::kPpPoolMaxChunk;
  uint32_t max_num_seqs = 8U;
  uint32_t spec_align = 1U;
  bool decaying_expert_heat = false;
};

struct HybridBudgetReport {
  uint64_t vram_trunk_bytes = 0ULL;
  uint64_t vram_gdp_state_bytes = 0ULL;
  uint64_t vram_dsa_kv_bytes = 0ULL;
  uint64_t vram_hot_experts_bytes = 0ULL;
  uint64_t vram_staging_bytes = 0ULL;
  uint64_t vram_total_bytes = 0ULL;
  uint64_t ram_cold_experts_bytes = 0ULL;
  uint64_t ram_pinned_staging_bytes = 0ULL;
  uint64_t ram_total_bytes = 0ULL;
  uint64_t ssd_spill_bytes = 0ULL;
  uint32_t total_routed_experts = 0U;
  uint32_t total_vram_hot_slots = 0U;
  uint32_t total_ram_cold_slots = 0U;
  ::strata::nemochonk::rdna3_v0238::RuntimeMemoryPolicy memory_policy{};
  uint32_t prefill_cap_tokens = 0U;
  uint64_t recommended_pool_chunk_bytes = 0ULL;
  BackendStatus status = BackendStatus::Ok;
  bool zero_ssd_valid = false;
};

inline HybridBudgetReport evaluate_zero_ssd_budget(const HybridBudgetConfig& cfg) noexcept {
  HybridBudgetReport r{};
  if (cfg.vram_hot_experts_per_layer > kMoeNumRoutedExperts || cfg.h2d_ring_slots == 0U ||
      cfg.bytes_per_routed_expert == 0ULL || cfg.promote_threshold == 0U) {
    r.status = BackendStatus::InvalidArgument;
    return r;
  }

  DsaKvConfig kv_cfg{};
  kv_cfg.max_context_tokens = cfg.dsa_max_context_tokens;
  kv_cfg.page_size_tokens = 64U;
  kv_cfg.top_k = kDsaTopK;
  kv_cfg.fp8_cache = cfg.dsa_fp8_cache;
  const DsaKvLayout kv_layout = compute_dsa_kv_layout(kv_cfg);
  if (!kv_layout.valid) {
    r.status = BackendStatus::InvalidArgument;
    return r;
  }

  const uint32_t cold_per_layer = kMoeNumRoutedExperts - cfg.vram_hot_experts_per_layer;
  r.total_routed_experts = kNumMoeLayers * kMoeNumRoutedExperts;
  r.total_vram_hot_slots = kNumMoeLayers * cfg.vram_hot_experts_per_layer;
  r.total_ram_cold_slots = kNumMoeLayers * cold_per_layer;

  auto sat_mul_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max() : (a * b);
  };
  auto sat_add_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
    return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
  };
  r.vram_trunk_bytes = cfg.vram_trunk_and_shared_bytes;
  r.vram_gdp_state_bytes = kGdpTotalStateBytes;
  r.vram_dsa_kv_bytes = kv_layout.total_bytes;
  r.vram_hot_experts_bytes = sat_mul_u64(static_cast<uint64_t>(r.total_vram_hot_slots), cfg.bytes_per_routed_expert);
  r.vram_staging_bytes = sat_mul_u64(static_cast<uint64_t>(cfg.h2d_ring_slots), cfg.bytes_per_routed_expert);
  r.vram_total_bytes = sat_add_u64(
      sat_add_u64(sat_add_u64(r.vram_trunk_bytes, r.vram_gdp_state_bytes), r.vram_dsa_kv_bytes),
      sat_add_u64(r.vram_hot_experts_bytes, r.vram_staging_bytes));

  r.ram_cold_experts_bytes = sat_mul_u64(static_cast<uint64_t>(r.total_ram_cold_slots), cfg.bytes_per_routed_expert);
  r.ram_pinned_staging_bytes = sat_mul_u64(static_cast<uint64_t>(cfg.h2d_ring_slots), cfg.bytes_per_routed_expert);
  r.ram_total_bytes = sat_add_u64(r.ram_cold_experts_bytes, r.ram_pinned_staging_bytes);

  if (cfg.enable_rdna3_v0238_policy) {
    r.memory_policy = ::strata::nemochonk::rdna3_v0238::make_gfx1101_memory_policy(
        cfg.vram_safe_cap_bytes, cfg.direct_pin_opt_in);
    r.memory_policy.pp_max = std::min(r.memory_policy.pp_max, cfg.pp_pool_max_chunk);
    r.prefill_cap_tokens = ::strata::nemochonk::rdna3_v0238::select_prefill_cap(r.vram_hot_experts_bytes);
    r.recommended_pool_chunk_bytes =
        ::strata::nemochonk::rdna3_v0238::tail_clamped_pool_chunk(r.vram_staging_bytes);
  } else {
    r.memory_policy.pp_max = cfg.pp_pool_max_chunk;
    r.memory_policy.pp_defer = false;
    r.prefill_cap_tokens = 16384U;
    r.recommended_pool_chunk_bytes = r.vram_staging_bytes;
  }

  const uint64_t vram_ov = (r.vram_total_bytes > cfg.vram_safe_cap_bytes) ? (r.vram_total_bytes - cfg.vram_safe_cap_bytes) : 0ULL;
  const uint64_t ram_ov = (r.ram_total_bytes > cfg.ram_safe_cap_bytes) ? (r.ram_total_bytes - cfg.ram_safe_cap_bytes) : 0ULL;
  r.ssd_spill_bytes = vram_ov + ram_ov;
  if (r.ssd_spill_bytes > 0ULL) {
    r.status = BackendStatus::BudgetExceeded;
    r.zero_ssd_valid = false;
  } else {
    r.status = BackendStatus::Ok;
    r.zero_ssd_valid = (r.total_vram_hot_slots + r.total_ram_cold_slots == r.total_routed_experts);
  }
  return r;
}

// 3. Pinned H2D Promotion Ring Buffer (HIP Pinned or Host Aligned Fallback)
enum class RingSlotState : uint8_t { Free = 0, Staged = 1, InFlight = 2 };

struct PromotionTicket {
  uint32_t slot_index = 0U;
  uint32_t moe_layer = 0U;
  uint16_t expert_id = 0U;
  uint64_t byte_size = 0ULL;
  uint64_t sequence_id = 0ULL;
  bool deferred_sdma_blackout = false;
};

// Linux AMDGPU TTM pinned-memory cap (85% of /sys/module/ttm/parameters/pages_limit, 4 KiB pages;
// ported from upstream v0.2.38 cc50e59). Returns 0 when unavailable (non-Linux or sysfs unreadable).
inline uint64_t nemochonk_ttm_pinned_cap_bytes() noexcept {
#if defined(__linux__)
  FILE* fp = std::fopen("/sys/module/ttm/parameters/pages_limit", "r");
  if (!fp) return 0ULL;
  unsigned long long pages = 0ULL;
  const int ok = std::fscanf(fp, "%llu", &pages);
  std::fclose(fp);
  if (ok == 1 && pages > 0ULL) {
    const double cap = static_cast<double>(pages) * 4096.0 * 0.85;
    if (cap > 0.0) return static_cast<uint64_t>(cap);
  }
#endif
  return 0ULL;
}

class PinnedH2DRingBuffer {
 public:
  PinnedH2DRingBuffer() = default;
  ~PinnedH2DRingBuffer() { release(); }
  PinnedH2DRingBuffer(const PinnedH2DRingBuffer&) = delete;
  PinnedH2DRingBuffer& operator=(const PinnedH2DRingBuffer&) = delete;

  BackendStatus init(uint32_t num_slots, uint64_t slot_bytes) {
    constexpr auto max_bytes = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (num_slots == 0U || slot_bytes == 0ULL || slot_bytes > max_bytes / num_slots ||
        num_slots > slots_.max_size()) {
      return BackendStatus::InvalidArgument;
    }
#ifdef NEMOCHONK_ENABLE_HIP
    const uint64_t ttm_cap = nemochonk_ttm_pinned_cap_bytes();
    if (ttm_cap > 0ULL && static_cast<uint64_t>(num_slots) * slot_bytes > ttm_cap) {
      return BackendStatus::BudgetExceeded;
    }
#endif
    if (in_flight_count_ != 0U) return BackendStatus::RingBufferFull;
    release();
    const size_t bytes = static_cast<size_t>(slot_bytes);
    try {
      slots_.resize(num_slots);
      for (auto& slot : slots_) {
#ifdef NEMOCHONK_ENABLE_HIP
        if (hipHostMalloc(&slot.pinned_host_ptr, bytes, hipHostMallocDefault) != hipSuccess ||
            hipEventCreateWithFlags(&slot.transfer_done, hipEventDisableTiming) != hipSuccess) {
          release();
          return BackendStatus::HipRuntimeError;
        }
#else
        slot.host_storage.assign(bytes, uint8_t{0});
#endif
      }
    } catch (const std::bad_alloc&) {
      release();
      return BackendStatus::BudgetExceeded;
    }
    num_slots_ = num_slots;
    slot_bytes_ = slot_bytes;
    initialized_ = true;
    head_ = in_flight_count_ = 0U;
    next_seq_ = 1ULL;
    total_promoted_bytes_ = total_promotions_completed_ = 0ULL;
    return BackendStatus::Ok;
  }

  void release() {
#ifdef NEMOCHONK_ENABLE_HIP
    for (auto& s : slots_) {
      if (s.state == RingSlotState::InFlight && s.transfer_done != nullptr) {
        (void)hipEventSynchronize(s.transfer_done);
        s.state = RingSlotState::Free;
      }
      if (s.transfer_done) { (void)hipEventDestroy(s.transfer_done); s.transfer_done = nullptr; }
      if (s.pinned_host_ptr) { (void)hipHostFree(s.pinned_host_ptr); s.pinned_host_ptr = nullptr; }
    }
#endif
    slots_.clear();
    initialized_ = false;
    num_slots_ = head_ = in_flight_count_ = 0U;
    slot_bytes_ = 0ULL;
  }

  bool is_initialized() const noexcept { return initialized_; }
  uint32_t capacity() const noexcept { return num_slots_; }
  uint64_t slot_bytes() const noexcept { return slot_bytes_; }
  uint32_t in_flight_count() const noexcept { return in_flight_count_; }
  uint32_t free_count() const noexcept { return (num_slots_ >= in_flight_count_) ? (num_slots_ - in_flight_count_) : 0U; }
  uint64_t total_promoted_bytes() const noexcept { return total_promoted_bytes_; }
  uint64_t total_promotions_completed() const noexcept { return total_promotions_completed_; }

  BackendStatus stage_and_enqueue_h2d(uint32_t moe_layer, uint16_t expert_id, const void* src_host_data,
                                      uint64_t byte_size, void* dst_device_ptr,
#ifdef NEMOCHONK_ENABLE_HIP
                                      hipStream_t h2d_stream,
#endif
                                      PromotionTicket* out_ticket = nullptr) {
    if (!initialized_) return BackendStatus::NotInitialized;
    if (!src_host_data || moe_layer >= kNumMoeLayers || expert_id >= kMoeNumRoutedExperts ||
        byte_size == 0ULL || byte_size > slot_bytes_) {
      return BackendStatus::InvalidArgument;
    }
#ifdef NEMOCHONK_ENABLE_HIP
    if (dst_device_ptr == nullptr) {
      return BackendStatus::InvalidArgument;
    }
    // Reap completed in-flight transfers so the 8-slot H2D ring never wedges permanently.
    for (uint32_t i = 0U; i < num_slots_; ++i) {
      if (slots_[i].state == RingSlotState::InFlight && slots_[i].transfer_done != nullptr) {
        const hipError_t qerr = hipEventQuery(slots_[i].transfer_done);
        if (qerr == hipSuccess) {
          total_promoted_bytes_ += slots_[i].byte_size;
          ++total_promotions_completed_;
          slots_[i].state = RingSlotState::Free;
          slots_[i].byte_size = 0ULL;
          if (in_flight_count_ > 0U) --in_flight_count_;
        } else if (qerr != hipErrorNotReady) {
          return BackendStatus::HipRuntimeError;
        }
      }
    }
#endif
    if (in_flight_count_ >= num_slots_) return BackendStatus::RingBufferFull;

    uint32_t chosen = num_slots_;
    for (uint32_t probe = 0U; probe < num_slots_; ++probe) {
      const uint32_t idx = (head_ + probe) % num_slots_;
      if (slots_[idx].state == RingSlotState::Free) {
        chosen = idx;
        head_ = (idx + 1U) % num_slots_;
        break;
      }
    }
    if (chosen >= num_slots_) return BackendStatus::RingBufferFull;

    Slot& slot = slots_[chosen];
    void* staging_ptr = slot_host_ptr(chosen);
    std::memcpy(staging_ptr, src_host_data, static_cast<size_t>(byte_size));

    slot.state = RingSlotState::Staged;
    slot.moe_layer = moe_layer;
    slot.expert_id = expert_id;
    slot.byte_size = byte_size;
    slot.sequence_id = next_seq_++;

#ifdef NEMOCHONK_ENABLE_HIP
    if (hipMemcpyAsync(dst_device_ptr, staging_ptr, static_cast<size_t>(byte_size), hipMemcpyHostToDevice, h2d_stream) != hipSuccess) {
      slot.state = RingSlotState::Free;
      return BackendStatus::HipRuntimeError;
    }
    if (hipEventRecord(slot.transfer_done, h2d_stream) != hipSuccess) {
      (void)hipStreamSynchronize(h2d_stream);
      slot.state = RingSlotState::Free;
      return BackendStatus::HipRuntimeError;
    }
#else
    (void)dst_device_ptr;
#endif

    slot.state = RingSlotState::InFlight;
    ++in_flight_count_;
    if (out_ticket) *out_ticket = {chosen, moe_layer, expert_id, byte_size, slot.sequence_id, false};
    return BackendStatus::Ok;
  }

  BackendStatus retire_slot(uint32_t slot_index) {
    if (!initialized_) return BackendStatus::NotInitialized;
    if (slot_index >= num_slots_) return BackendStatus::InvalidArgument;
    Slot& slot = slots_[slot_index];
    if (slot.state == RingSlotState::Free) return BackendStatus::Ok;
#ifdef NEMOCHONK_ENABLE_HIP
    if (slot.transfer_done && hipEventSynchronize(slot.transfer_done) != hipSuccess) return BackendStatus::HipRuntimeError;
#endif
    total_promoted_bytes_ += slot.byte_size;
    ++total_promotions_completed_;
    slot.state = RingSlotState::Free;
    slot.byte_size = 0ULL;
    if (in_flight_count_ > 0U) --in_flight_count_;
    return BackendStatus::Ok;
  }

  BackendStatus drain_all() {
    if (!initialized_) return BackendStatus::NotInitialized;
    for (uint32_t i = 0U; i < num_slots_; ++i) {
      if (slots_[i].state != RingSlotState::Free) {
        if (const BackendStatus st = retire_slot(i); st != BackendStatus::Ok) return st;
      }
    }
    return BackendStatus::Ok;
  }

  const uint8_t* inspect_slot_bytes(uint32_t slot_index) const noexcept {
    if (!initialized_ || slot_index >= num_slots_) return nullptr;
#ifdef NEMOCHONK_ENABLE_HIP
    return static_cast<const uint8_t*>(slots_[slot_index].pinned_host_ptr);
#else
    return slots_[slot_index].host_storage.data();
#endif
  }

 private:
  struct Slot {
    RingSlotState state = RingSlotState::Free;
    uint32_t moe_layer = 0U;
    uint16_t expert_id = 0U;
    uint64_t byte_size = 0ULL;
    uint64_t sequence_id = 0ULL;
#ifdef NEMOCHONK_ENABLE_HIP
    void* pinned_host_ptr = nullptr;
    hipEvent_t transfer_done = nullptr;
#else
    std::vector<uint8_t> host_storage;
#endif
  };

  void* slot_host_ptr(uint32_t idx) noexcept {
#ifdef NEMOCHONK_ENABLE_HIP
    return slots_[idx].pinned_host_ptr;
#else
    return slots_[idx].host_storage.data();
#endif
  }

  bool initialized_ = false;
  uint32_t num_slots_ = 0U;
  uint64_t slot_bytes_ = 0ULL;
  uint32_t head_ = 0U;
  uint32_t in_flight_count_ = 0U;
  uint64_t next_seq_ = 1ULL;
  uint64_t total_promoted_bytes_ = 0ULL;
  uint64_t total_promotions_completed_ = 0ULL;
  std::vector<Slot> slots_;
};

// 4. Hybrid MoE Layer Execution Plan (Hot VRAM GPU vs Cold DDR5 AVX-512 CPU)
struct HybridMoeLayerPlan {
  uint32_t moe_layer = 0U;
  uint32_t sublayer_index = 0U;
  std::vector<uint16_t> vram_hot_ids;
  std::vector<float> vram_hot_weights;
  std::vector<uint16_t> ram_cold_ids;
  std::vector<float> ram_cold_weights;
  std::vector<uint16_t> promote_to_vram_ids;
  bool sdma_blackout_active = false;
};

class HybridMoeExecutionPlanner {
 public:
  explicit HybridMoeExecutionPlanner(const HybridBudgetConfig& cfg = HybridBudgetConfig{})
      : cfg_(cfg), moe_sublayer_indices_(extract_all_moe_sublayer_indices(kHybridPattern)) {
    caches_.reserve(kNumMoeLayers);
    for (uint32_t l = 0U; l < kNumMoeLayers; ++l) caches_.emplace_back(cfg_.vram_hot_experts_per_layer, cfg_.decaying_expert_heat);
    sublayer_to_moe_.fill(-1);
    for (uint32_t m = 0U; m < static_cast<uint32_t>(moe_sublayer_indices_.size()); ++m) {
      if (moe_sublayer_indices_[m] < kNumSublayers) sublayer_to_moe_[moe_sublayer_indices_[m]] = static_cast<int32_t>(m);
    }
  }

  const HybridBudgetConfig& config() const noexcept { return cfg_; }
  const std::vector<uint32_t>& moe_sublayer_indices() const noexcept { return moe_sublayer_indices_; }
  int32_t sublayer_to_moe_index(uint32_t sublayer_index) const noexcept {
    return (sublayer_index < kNumSublayers) ? sublayer_to_moe_[sublayer_index] : -1;
  }

  BackendStatus plan_moe_layer_dispatch(uint32_t moe_layer, const std::array<RoutedExpertPick, kMoeTopK>& routed_top10,
                                        HybridMoeLayerPlan* out_plan,
                                        bool allow_promotion = true) {
    if (!out_plan || moe_layer >= kNumMoeLayers || moe_layer >= moe_sublayer_indices_.size()) {
      return BackendStatus::InvalidArgument;
    }
    HybridMoeLayerPlan& plan = *out_plan;
    plan.moe_layer = moe_layer;
    plan.sublayer_index = moe_sublayer_indices_[moe_layer];
    plan.vram_hot_ids.clear(); plan.vram_hot_weights.clear();
    plan.ram_cold_ids.clear(); plan.ram_cold_weights.clear();
    plan.promote_to_vram_ids.clear();
    plan.vram_hot_ids.reserve(kMoeTopK); plan.vram_hot_weights.reserve(kMoeTopK);
    plan.ram_cold_ids.reserve(kMoeTopK); plan.ram_cold_weights.reserve(kMoeTopK);
    plan.sdma_blackout_active = cfg_.enable_early_layer_sdma_blackout && (plan.sublayer_index < kSdmaBlackoutEarlySublayers);

    ZeroSsdExpertTierCache& cache = caches_[moe_layer];
    for (uint32_t k = 0U; k < kMoeTopK; ++k) {
      const uint16_t eid = routed_top10[k].expert_id;
      const float w = std::isfinite(routed_top10[k].weight) ? routed_top10[k].weight : 0.0f;
      if (eid >= kMoeNumRoutedExperts) return BackendStatus::InvalidArgument;
      const ExpertResidencyTier before = cache.tier_of(eid);
      const bool vram_hit = cache.access(eid, cfg_.promote_threshold, allow_promotion);
      if (vram_hit) {
        plan.vram_hot_ids.push_back(eid);
        plan.vram_hot_weights.push_back(w);
      } else {
        plan.ram_cold_ids.push_back(eid);
        plan.ram_cold_weights.push_back(w);
        if (before == ExpertResidencyTier::RamCold && cache.tier_of(eid) == ExpertResidencyTier::VramHot) {
          plan.promote_to_vram_ids.push_back(eid);
        }
      }
    }
    return BackendStatus::Ok;
  }

  bool verify_all_layers_zero_ssd() const noexcept {
    if (caches_.size() != kNumMoeLayers) return false;
    for (const auto& c : caches_) {
      if (!c.verify_zero_ssd_conservation()) return false;
    }
    return true;
  }

  const ZeroSsdExpertTierCache& layer_cache(uint32_t moe_layer) const { return caches_.at(moe_layer); }

  uint64_t total_vram_hits() const noexcept {
    uint64_t sum = 0ULL;
    for (const auto& c : caches_) sum += c.vram_hits();
    return sum;
  }

  uint64_t total_ram_hits() const noexcept {
    uint64_t sum = 0ULL;
    for (const auto& c : caches_) sum += c.ram_hits();
    return sum;
  }

 private:
  HybridBudgetConfig cfg_{};
  std::vector<uint32_t> moe_sublayer_indices_;
  std::array<int32_t, kNumSublayers> sublayer_to_moe_{};
  std::vector<ZeroSsdExpertTierCache> caches_;
};

// 5. Wide-Residual 3-Stream Host Reference (Matches gfx1101 HIP Kernel)
inline BackendStatus wide_residual3_accum_host_ref(float* streams, const float* branch_delta, const float* retention,
                                                   const float* mix_in, const float* mix_out, float* readout,
                                                   uint32_t num_tokens, uint32_t dim = kDim) noexcept {
  if (!streams) return BackendStatus::InvalidArgument;
  if (num_tokens == 0U || dim == 0U) return BackendStatus::Ok;

  const uint64_t stride = static_cast<uint64_t>(num_tokens) * dim;
  std::array<float, kWideResiduals> ret{}, min_w{}, mout_w{};
  for (uint32_t s = 0U; s < kWideResiduals; ++s) {
    ret[s] = (retention && std::isfinite(retention[s])) ? retention[s] : kWideResidualRetentionInit;
    min_w[s] = (mix_in && std::isfinite(mix_in[s])) ? mix_in[s] : 1.0f;
    mout_w[s] = (mix_out && std::isfinite(mix_out[s])) ? mix_out[s] : (1.0f / static_cast<float>(kWideResiduals));
  }

  for (uint64_t idx = 0ULL; idx < stride; ++idx) {
    const float delta = (branch_delta && std::isfinite(branch_delta[idx])) ? branch_delta[idx] : 0.0f;
    float sum_out = 0.0f;
    for (uint32_t s = 0U; s < kWideResiduals; ++s) {
      const uint64_t off = static_cast<uint64_t>(s) * stride + idx;
      const float updated = std::fma(ret[s], std::isfinite(streams[off]) ? streams[off] : 0.0f, min_w[s] * delta);
      streams[off] = updated;
      sum_out = std::fma(mout_w[s], updated, sum_out);
    }
    if (readout) readout[idx] = sum_out;
  }
  return BackendStatus::Ok;
}

// 6. Lightweight Ryzen 7 9700X Cold-Expert Worker Pool
class ColdExpertThreadPool {
 public:
  explicit ColdExpertThreadPool(uint32_t num_workers = kRyzen9700xDefaultAvx512Workers) {
    const uint32_t clamped = std::min<uint32_t>(num_workers, 16U);
    workers_.reserve(clamped);
    for (uint32_t i = 0U; i < clamped; ++i) workers_.emplace_back([this]() { worker_loop(); });
  }
  ~ColdExpertThreadPool() { shutdown(); }
  ColdExpertThreadPool(const ColdExpertThreadPool&) = delete;
  ColdExpertThreadPool& operator=(const ColdExpertThreadPool&) = delete;

  uint32_t worker_count() const noexcept { return static_cast<uint32_t>(workers_.size()); }

  std::future<void> submit(std::function<void()> task) {
    auto promise = std::make_shared<std::promise<void>>();
    std::future<void> fut = promise->get_future();
    auto run_guarded = [](std::function<void()>& t, const std::shared_ptr<std::promise<void>>& p) noexcept {
      try {
        t();
        p->set_value();
      } catch (...) {
        p->set_exception(std::current_exception());
      }
    };
    bool run_inline = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_ || workers_.empty()) {
        run_inline = true;
      } else {
        tasks_.push([t = std::move(task), p = promise, run_guarded]() mutable {
          run_guarded(t, p);
        });
      }
    }
    if (run_inline) {
      run_guarded(task, promise);
      return fut;
    }
    cv_.notify_one();
    return fut;
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) { if (w.joinable()) w.join(); }
    workers_.clear();
  }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop();
      }
      task();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::function<void()>> tasks_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
};

// 6b. Phase 5/6 ABI Mirrors (__HIPCC__) + Kernel Registry + Phase 6 Capabilities + HipDispatchStats
#if defined(__HIPCC__)
using bf16_t = uint16_t;
enum class GateUnaryOp : uint8_t { SiLU = 0, Sigmoid = 1 };
enum class ConvStatePrecision : uint8_t { F32_RollbackSafe = 0, BF16_DecodeFused = 1 };

struct StridedView4D {
  uint32_t ne[4] = {1U, 1U, 1U, 1U};
  uint64_t stride[4] = {1ULL, 1ULL, 1ULL, 1ULL};
  uint64_t offset = 0ULL;
};

inline ConvStatePrecision select_gdp_conv_state_precision(bool rollback_replay_active, uint32_t n_tokens) noexcept {
  return (rollback_replay_active || n_tokens != 1U) ? ConvStatePrecision::F32_RollbackSafe
                                                    : ConvStatePrecision::BF16_DecodeFused;
}

inline bool can_use_bf16_conv_fusion(bool rollback_replay_active, uint32_t n_tokens) noexcept {
  return select_gdp_conv_state_precision(rollback_replay_active, n_tokens) == ConvStatePrecision::BF16_DecodeFused;
}

inline bool can_fuse_alias_safe(const void* out_ptr, size_t out_bytes, const void* in_ptr, size_t in_bytes) noexcept {
  if (out_bytes == 0U || in_bytes == 0U) return true;
  if (!out_ptr || !in_ptr) return false;
  const uintptr_t ob = reinterpret_cast<uintptr_t>(out_ptr), ib = reinterpret_cast<uintptr_t>(in_ptr);
  const uintptr_t mx = std::numeric_limits<uintptr_t>::max();
  if (out_bytes > (mx - ob) || in_bytes > (mx - ib)) return false;
  const uintptr_t oe = ob + out_bytes, ie = ib + in_bytes;
  return (ob == ib && oe == ie) || (oe <= ib || ie <= ob);
}

inline bool can_fuse_strided_alias_safe(const void* out_ptr, size_t out_bytes, const void* in_ptr, size_t in_bytes,
                                        bool in_is_contiguous_matching_out) noexcept {
  if (!can_fuse_alias_safe(out_ptr, out_bytes, in_ptr, in_bytes)) return false;
  return (out_bytes == 0U || in_bytes == 0U) || in_is_contiguous_matching_out || (out_ptr != in_ptr);
}

inline bool is_contiguous_view_4d(const StridedView4D& view) noexcept {
  if (view.offset != 0ULL) return false;
  uint64_t expected = 1ULL;
  for (uint32_t d = 0U; d < 4U; ++d) {
    if (view.ne[d] > 1U && view.stride[d] != expected) return false;
    expected *= view.ne[d];
  }
  return true;
}

} // namespace strata::nemochonk::hip

namespace strata::nemochonk::hip_gfx1101 {
inline constexpr uint32_t kPrefillWaveSize = 32U;
inline constexpr uint32_t kPrefillBlockThreads = 256U;
inline constexpr uint32_t kPrefillWavesPerBlock = 8U;
inline constexpr uint32_t kPrefillDsaHeadDim = 256U;
inline constexpr uint32_t kPrefillDsaMtpFastThreshold = 16U;
inline constexpr uint32_t kIndexerQTile = 512U;
inline constexpr uint32_t kIndexerKvTile = 64U;
inline constexpr uint32_t kIndexerNumHeads = 4U;
inline constexpr uint32_t kIndexerHeadDim = 128U;
inline constexpr uint64_t kIndexerMaxScratchBytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kGdpPrefillQkDim = 128U;
inline constexpr float kGdpDefaultL2Eps = 1.0e-6f;

enum class DsaPrefillPath : uint8_t { kNone = 0U, kMtpVerifyFast = 1U, kFusedFlashLongPrefill = 2U };

struct DsaSparseMqaPrefillStats {
  DsaPrefillPath path = DsaPrefillPath::kNone;
  uint64_t scratch_bytes = 0ULL;
  uint64_t valid_kv_pairs = 0ULL;
};

struct DsaIndexerTiledStats {
  uint32_t q_tile_size = 0U;
  uint32_t kv_tile_size = kIndexerKvTile;
  uint64_t total_tile_pairs = 0ULL;
  uint64_t evaluated_tile_pairs = 0ULL;
  uint64_t skipped_causal_tile_pairs = 0ULL;
  uint64_t scratch_bytes = 0ULL;
  bool materialized_3d_scores = false;
};

inline uint32_t compute_bounded_indexer_q_tile(uint32_t t_all) noexcept {
  if (t_all == 0U) return 0U;
  const uint64_t max_rows = kIndexerMaxScratchBytes / (static_cast<uint64_t>(t_all) * sizeof(float));
  return (max_rows == 0ULL) ? 1U : static_cast<uint32_t>(std::min<uint64_t>(kIndexerQTile, max_rows));
}

inline uint64_t compute_indexer_tiled_scratch_bytes(uint32_t q_tile_rows, uint32_t t_all) noexcept {
  return static_cast<uint64_t>(q_tile_rows) * t_all * sizeof(float);
}
} // namespace strata::nemochonk::hip_gfx1101

namespace strata::nemochonk::hip {
inline constexpr int32_t kGdpWmmaChunkBT = 64;
inline constexpr int32_t kGdpWmmaMaxDim = 128;
inline constexpr uint32_t kGdpWmmaMaxLdsBytes = 65536U;
inline constexpr uint32_t kGdpWmmaSweetspotLdsBytes = 32768U;

enum class GdpWmmaInputDtype : uint8_t { FP16 = 0, BF16 = 1 };

struct GdpChunkIndex {
  int32_t seq_id = 0, local_chunk_id = 0;
  int64_t token_offset = 0;
  int32_t chunk_len = 0;
};

struct GdpChunkPrefillConfig {
  int32_t num_heads = static_cast<int32_t>(kGdpNumVHeads);
  int32_t k_dim = kGdpWmmaMaxDim;
  int32_t v_dim = kGdpWmmaMaxDim;
  int32_t chunk_size = kGdpWmmaChunkBT;
  float q_scale = 0.0f;
  bool force_scalar = false;
  GdpWmmaInputDtype wmma_dtype = GdpWmmaInputDtype::FP16;
  int32_t checkpoint_interval = 0;
};

struct GdpWmmaLdsBudget {
  uint32_t stage1_kkt_bytes = 0U, stage2_wu_bytes = 0U, stage3_delta_h_bytes = 0U, stage4_chunk_o_bytes = 0U, peak_bytes = 0U;
  bool fits_gfx1101_64kib = false, within_32kib_sweetspot = false;
};

inline GdpWmmaLdsBudget compute_gdp_wmma_lds_budget(int32_t bt, int32_t k_dim, int32_t v_dim, bool force_scalar) noexcept {
  GdpWmmaLdsBudget b{};
  if (bt <= 0 || k_dim <= 0 || v_dim <= 0) return b;
  const uint32_t u_bt = static_cast<uint32_t>(bt), u_k = static_cast<uint32_t>(k_dim), u_v = static_cast<uint32_t>(v_dim);
  const uint32_t eb = force_scalar ? 4U : 2U;
  b.stage1_kkt_bytes = u_bt * u_bt * 4U + u_bt * std::min(u_k, 32U) * eb + u_bt * 8U;
  b.stage2_wu_bytes = u_bt * u_bt * eb + u_bt * std::min(std::max(u_k, u_v), 32U) * eb + u_bt * 8U;
  b.stage3_delta_h_bytes = 32U * 32U * 4U + u_bt * 32U * eb * 2U + u_bt * 4U;
  b.stage4_chunk_o_bytes = u_bt * u_bt * 4U + u_bt * 32U * eb * 2U + u_bt * 4U;
  b.peak_bytes = std::max({b.stage1_kkt_bytes, b.stage2_wu_bytes, b.stage3_delta_h_bytes, b.stage4_chunk_o_bytes});
  b.fits_gfx1101_64kib = (b.peak_bytes <= kGdpWmmaMaxLdsBytes);
  b.within_32kib_sweetspot = (b.peak_bytes <= kGdpWmmaSweetspotLdsBytes);
  return b;
}

inline bool validate_gdp_wmma_config(const GdpChunkPrefillConfig& cfg) noexcept {
  if (cfg.num_heads <= 0 || cfg.k_dim <= 0 || cfg.v_dim <= 0 || cfg.k_dim > kGdpWmmaMaxDim ||
      cfg.v_dim > kGdpWmmaMaxDim || cfg.chunk_size <= 0 || cfg.chunk_size > kGdpWmmaChunkBT || cfg.checkpoint_interval < 0) {
    return false;
  }
  return compute_gdp_wmma_lds_budget(cfg.chunk_size, cfg.k_dim, cfg.v_dim, cfg.force_scalar).fits_gfx1101_64kib;
}

inline constexpr int32_t kDsaSafeMlaNopeDim = 512;
inline constexpr int32_t kDsaSafeMlaRopeDim = 64;
inline constexpr int32_t kDsaSafeMlaTotalQkDim = kDsaSafeMlaNopeDim + kDsaSafeMlaRopeDim;
inline constexpr int64_t kDsaSafeTopKSplitWidthThreshold = 200000;
inline constexpr int32_t kDsaSafeTopKMaxSupportedK = 2048;
inline constexpr float kDsaSafeDefaultRmsEps = 1.0e-6f;

struct DsaSplitKDecodeConfig {
  int32_t batch_size = 1, num_heads = 16;
  int32_t head_dim_qk = kDsaSafeMlaTotalQkDim, head_dim_v = kDsaSafeMlaNopeDim;
  int32_t num_selected_kv = 1024, num_splits = 8;
  float scale = 0.0f;
};

inline bool is_valid_dsa_splitk_config(const DsaSplitKDecodeConfig& c) noexcept {
  return c.batch_size > 0 && c.num_heads > 0 && c.head_dim_qk > 0 && c.head_dim_v > 0 && c.num_selected_kv > 0 && c.num_splits > 0;
}

inline bool can_run_non_donating_rms_norm(const float* residual_in, const float* norm_out,
                                          const float* residual_sum_out, size_t num_elems, bool shortcut_moe_pos1) noexcept {
  if (!residual_in || !norm_out) return false;
  if (!shortcut_moe_pos1 || num_elems == 0U) return true;
  if (num_elems > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
  const uintptr_t bytes = static_cast<uintptr_t>(num_elems * sizeof(float));
  const uintptr_t rb = reinterpret_cast<uintptr_t>(residual_in);
  const uintptr_t ob = reinterpret_cast<uintptr_t>(norm_out);
  if (bytes > std::numeric_limits<uintptr_t>::max() - rb ||
      bytes > std::numeric_limits<uintptr_t>::max() - ob) return false;
  const uintptr_t re = rb + bytes, oe = ob + bytes;
  if (!(oe <= rb || re <= ob)) return false;
  if (residual_sum_out) {
    const uintptr_t sb = reinterpret_cast<uintptr_t>(residual_sum_out);
    if (bytes > std::numeric_limits<uintptr_t>::max() - sb) return false;
    const uintptr_t se = sb + bytes;
    if (!(se <= rb || re <= sb)) return false;
  }
  return true;
}

enum class TopKDecodeRoute : uint8_t { FastSplitContiguous = 0, UnsplitSingleBlockStrided = 1 };

inline TopKDecodeRoute select_topk_per_row_decode_route(int64_t width, int64_t stride1) noexcept {
  return (stride1 == 1 && width >= kDsaSafeTopKSplitWidthThreshold) ? TopKDecodeRoute::FastSplitContiguous
                                                                    : TopKDecodeRoute::UnsplitSingleBlockStrided;
}
#endif // defined(__HIPCC__)

enum class HipKernelId : uint8_t {
  GdpConv4Step = 0,
  GdpHouseholder3Step = 1,
  DsaIndexerScorePaged = 2,
  DsaSparseMqaDecode = 3,
  MoeRouterTop10 = 4,
  MoeSqReluTanh16 = 5,
  MoeCombineShortcutPos1 = 6,
  WideResidual3Accum = 7,
  GdpBf16ConvStateFused = 8,
  GdpBf16ConvStateF32Rollback = 9,
  GdpBf16PrologueFused = 10,
  GdpRmsNormGatedW32 = 11,
  GdpContUnaryMulStridedW32 = 12,
  DsaSparseMqaPrefill = 13,
  DsaIndexerScoresTiled512 = 14,
  GdpConvSiluL2Strided = 15,
  Qwen4InlineKvAttention = 16,
  GdpWmmaChunkPrefill = 17,
  DsaGfx11SplitKSafe = 18,
  TopKStridedSafeGate = 19,
  Int64IndexerOffset1M = 20,
  GdpFusedGatesDecode = 21,
  MoeWmmaMxfp4Rdna3 = 22,
  Rdna3WmmaTileWarmup = 23,
  Count = 24,
};

enum class HipKernelPhase : uint8_t {
  Phase1To4Core = 0,
  Phase5FusedAndReuse = 1,
  Phase6Rocm102Descriptor = 2,
  Phase7Rdna3FusedAndMxfp4 = 3,
};

enum class Phase6CapabilityFlag : uint32_t {
  None = 0U,
  GdpWmmaChunkPrefill = 1U << 0U,
  DsaGfx11SplitKSafe = 1U << 1U,
  TopKStridedSafeGate = 1U << 2U,
  Int64IndexerOffset1M = 1U << 3U,
  AllRocm102Gfx1101 = (1U << 0U) | (1U << 1U) | (1U << 2U) | (1U << 3U),
};

constexpr uint32_t phase6_flag_bits(Phase6CapabilityFlag flag) noexcept { return static_cast<uint32_t>(flag); }

constexpr bool has_phase6_capability_flag(uint32_t mask, Phase6CapabilityFlag flag) noexcept {
  const uint32_t bits = phase6_flag_bits(flag);
  return bits != 0U && ((mask & bits) == bits);
}

struct HipKernelRegistryEntry {
  HipKernelId id = HipKernelId::GdpConv4Step;
  std::string_view name = "";
  HipKernelPhase phase = HipKernelPhase::Phase1To4Core;
  Phase6CapabilityFlag required_phase6_flag = Phase6CapabilityFlag::None;
  bool wave32_required = true;
  bool zero_ssd_safe = true;
  std::string_view target_tu_hint = "";
};

inline constexpr std::array<HipKernelRegistryEntry, static_cast<std::size_t>(HipKernelId::Count)>
    kHipKernelRegistry = {{
        {HipKernelId::GdpConv4Step, "nemochonk_gdp_conv4_step_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_householder3_gfx1101.hip"},
        {HipKernelId::GdpHouseholder3Step, "nemochonk_gdp_householder3_step_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_householder3_gfx1101.hip"},
        {HipKernelId::DsaIndexerScorePaged, "nemochonk_dsa_indexer_score_paged_gfx1101", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_dsa_indexer_topk2048_gfx1101.hip"},
        {HipKernelId::DsaSparseMqaDecode, "nemochonk_dsa_sparse_mqa_decode_gfx1101", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_dsa_indexer_topk2048_gfx1101.hip"},
        {HipKernelId::MoeRouterTop10, "nemochonk_moe_router_top10_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_moe_router_sqrelu_gfx1101.hip"},
        {HipKernelId::MoeSqReluTanh16, "nemochonk_sqrelu_tanh16_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_moe_router_sqrelu_gfx1101.hip"},
        {HipKernelId::MoeCombineShortcutPos1, "nemochonk_moe_combine_shortcut_pos1_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_moe_router_sqrelu_gfx1101.hip"},
        {HipKernelId::WideResidual3Accum, "nemochonk_wide_residual3_accum_gfx1101_kernel", HipKernelPhase::Phase1To4Core, Phase6CapabilityFlag::None, true, true, "nemochonk_hip_dispatch_gfx1101.hip"},
        {HipKernelId::GdpBf16ConvStateFused, "gdp_conv_state_bf16_fused_kernel", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"},
        {HipKernelId::GdpBf16ConvStateF32Rollback, "gdp_conv_state_f32_rollback", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"},
        {HipKernelId::GdpBf16PrologueFused, "gdp_prologue_bf16_fused_kernel", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"},
        {HipKernelId::GdpRmsNormGatedW32, "rms_norm_gated_w32_fused_kernel", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"},
        {HipKernelId::GdpContUnaryMulStridedW32, "cont_unary_mul_strided_w32_kernel", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"},
        {HipKernelId::DsaSparseMqaPrefill, "dsa_sparse_mqa_prefill_w32", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_dsa_prefill_fused_gfx1101.hip"},
        {HipKernelId::DsaIndexerScoresTiled512, "dsa_indexer_scores_tiled_w32", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_dsa_prefill_fused_gfx1101.hip"},
        {HipKernelId::GdpConvSiluL2Strided, "gdp_conv_silu_l2_strided_w32", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_dsa_prefill_fused_gfx1101.hip"},
        {HipKernelId::Qwen4InlineKvAttention, "qwen4_inline_quant_kv_attention_w32", HipKernelPhase::Phase5FusedAndReuse, Phase6CapabilityFlag::None, true, true, "nemochonk_qwen4_gfx1101_reuse_bridge.hpp"},
        {HipKernelId::GdpWmmaChunkPrefill, "nemochonk_gdp_wmma_chunk_prefill_gfx1101", HipKernelPhase::Phase6Rocm102Descriptor, Phase6CapabilityFlag::GdpWmmaChunkPrefill, true, true, "nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip"},
        {HipKernelId::DsaGfx11SplitKSafe, "nemochonk_dsa_gfx11_splitk_safe_gfx1101", HipKernelPhase::Phase6Rocm102Descriptor, Phase6CapabilityFlag::DsaGfx11SplitKSafe, true, true, "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"},
        {HipKernelId::TopKStridedSafeGate, "nemochonk_topk_strided_safe_gate_gfx1101", HipKernelPhase::Phase6Rocm102Descriptor, Phase6CapabilityFlag::TopKStridedSafeGate, true, true, "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"},
        {HipKernelId::Int64IndexerOffset1M, "nemochonk_int64_indexer_offset_1m_gfx1101", HipKernelPhase::Phase6Rocm102Descriptor, Phase6CapabilityFlag::Int64IndexerOffset1M, true, true, "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"},
        {HipKernelId::GdpFusedGatesDecode, "nemochonk_gdp_fused_gates_decode_gfx1101_kernel", HipKernelPhase::Phase7Rdna3FusedAndMxfp4, Phase6CapabilityFlag::None, true, true, "nemochonk_gdp_fused_gates_decode_gfx1101.hip"},
        {HipKernelId::MoeWmmaMxfp4Rdna3, "nemochonk_moe_wmma_mxfp4_rdna3_gfx1101_kernel", HipKernelPhase::Phase7Rdna3FusedAndMxfp4, Phase6CapabilityFlag::None, true, true, "nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip"},
        {HipKernelId::Rdna3WmmaTileWarmup, "nemochonk_rdna3_wmma_tile_warmup_gfx1101", HipKernelPhase::Phase7Rdna3FusedAndMxfp4, Phase6CapabilityFlag::None, true, true, "nemochonk_hip_dispatch_gfx1101.hip"},
    }};

constexpr const HipKernelRegistryEntry* get_hip_kernel_entry(HipKernelId id) noexcept {
  const std::size_t idx = static_cast<std::size_t>(id);
  return (idx < kHipKernelRegistry.size()) ? &kHipKernelRegistry[idx] : nullptr;
}

struct Phase6RoutingConfig {
  uint32_t rocm_major = 10U;
  uint32_t rocm_minor = 2U;
  std::string_view gcn_arch_name = "gfx1101";
  uint32_t warp_size = kGfx1101Wave32;
  uint32_t max_context_tokens = kMaxPositionEmbeddings;
  bool enable_gdp_wmma_chunk_prefill = true;
  bool enable_dsa_gfx11_splitk_safe = true;
  bool enable_topk_strided_safe_gate = true;
  bool enable_int64_indexer_offset_1m = true;
};

inline uint32_t resolve_phase6_capabilities(const Phase6RoutingConfig& cfg) noexcept {
  if (cfg.warp_size != kGfx1101Wave32 || !is_gfx11_wmma_arch_name(cfg.gcn_arch_name) ||
      !(cfg.rocm_major > 10U || (cfg.rocm_major == 10U && cfg.rocm_minor >= 2U))) {
    return phase6_flag_bits(Phase6CapabilityFlag::None);
  }
  uint32_t mask = 0U;
  if (cfg.enable_gdp_wmma_chunk_prefill) mask |= phase6_flag_bits(Phase6CapabilityFlag::GdpWmmaChunkPrefill);
  if (cfg.enable_dsa_gfx11_splitk_safe) mask |= phase6_flag_bits(Phase6CapabilityFlag::DsaGfx11SplitKSafe);
  if (cfg.enable_topk_strided_safe_gate) mask |= phase6_flag_bits(Phase6CapabilityFlag::TopKStridedSafeGate);
  if (cfg.enable_int64_indexer_offset_1m && cfg.max_context_tokens > 0U) {
    mask |= phase6_flag_bits(Phase6CapabilityFlag::Int64IndexerOffset1M);
  }
  return mask;
}

using Phase6DispatchHookFn = BackendStatus (*)(const void* args, void* user_ctx);

struct Phase6DispatchHooks {
  Phase6DispatchHookFn gdp_wmma_chunk_prefill = nullptr;
  Phase6DispatchHookFn dsa_gfx11_splitk_safe = nullptr;
  Phase6DispatchHookFn topk_strided_safe_gate = nullptr;
  Phase6DispatchHookFn int64_indexer_offset_1m = nullptr;
  void* user_ctx = nullptr;
};

struct HipDispatchStats {
  // Stage-7/10 submissions have separate accounting: a graph submission
  // is not a measured completion nor the number of layers executed.
  uint64_t dequant_gemv_calls = 0ULL;
  uint64_t rope_calls = 0ULL;
  uint64_t decode_fastpath_submissions = 0ULL;
  uint64_t gdp_conv4_calls = 0ULL;
  uint64_t gdp_householder3_calls = 0ULL;
  uint64_t dsa_indexer_score_calls = 0ULL;
  uint64_t dsa_sparse_mqa_decode_calls = 0ULL;
  uint64_t moe_router_top10_calls = 0ULL;
  uint64_t moe_sqrelu_tanh16_calls = 0ULL;
  uint64_t moe_combine_shortcut_calls = 0ULL;
  uint64_t wide_residual3_accum_calls = 0ULL;

  uint64_t gdp_bf16_conv_fused_calls = 0ULL;
  uint64_t gdp_bf16_conv_f32_rollback_calls = 0ULL;
  uint64_t gdp_bf16_prologue_calls = 0ULL;
  uint64_t gdp_rms_norm_gated_calls = 0ULL;
  uint64_t gdp_cont_unary_mul_strided_calls = 0ULL;
  uint64_t gdp_alias_safety_rejections = 0ULL;

  uint64_t dsa_sparse_mqa_prefill_calls = 0ULL;
  uint64_t dsa_sparse_mqa_prefill_mtp_fast_calls = 0ULL;
  uint64_t dsa_indexer_scores_tiled512_calls = 0ULL;
  uint64_t dsa_indexer_causal_tiles_skipped = 0ULL;
  uint64_t gdp_conv_silu_l2_strided_calls = 0ULL;

  uint64_t qwen4_inline_kv_attention_calls = 0ULL;
  uint64_t qwen4_inline_kv_scratch_saved_bytes = 0ULL;

  uint64_t phase6_gdp_wmma_chunk_prefill_calls = 0ULL;
  uint64_t phase6_dsa_gfx11_splitk_safe_calls = 0ULL;
  uint64_t phase6_topk_strided_safe_gate_calls = 0ULL;
  uint64_t phase6_int64_indexer_offset_1m_calls = 0ULL;

  uint64_t phase7_gdp_fused_gates_decode_calls = 0ULL;
  uint64_t phase7_gdp_launches_saved = 0ULL;
  uint64_t phase7_moe_wmma_mxfp4_calls = 0ULL;
  uint64_t phase7_moe_skinny_decode_calls = 0ULL;
  uint64_t phase7_moe_narrow_tiled_calls = 0ULL;
  uint64_t phase7_moe_wmma_16x16x16_calls = 0ULL;
  uint64_t phase7_wmma_warmup_calls = 0ULL;
  uint64_t phase7_mtp_shortcut_order_checks = 0ULL;
  uint64_t phase7_mtp_shortcut_order_violations = 0ULL;

  uint64_t wave5_gemm_plan_calls = 0ULL;
  uint64_t wave5_streamk_workspace_peak_bytes = 0ULL;
  uint32_t wave5_last_wgm = 0U;
  uint32_t wave5_last_waves_per_simd = 0U;
  uint32_t v0238_last_wmma_prefill_bucket = 0U;
  bool v0238_pp_defer_active = false;

  void record(HipKernelId id) noexcept {
    switch (id) {
      case HipKernelId::GdpConv4Step: ++gdp_conv4_calls; break;
      case HipKernelId::GdpHouseholder3Step: ++gdp_householder3_calls; break;
      case HipKernelId::DsaIndexerScorePaged: ++dsa_indexer_score_calls; break;
      case HipKernelId::DsaSparseMqaDecode: ++dsa_sparse_mqa_decode_calls; break;
      case HipKernelId::MoeRouterTop10: ++moe_router_top10_calls; break;
      case HipKernelId::MoeSqReluTanh16: ++moe_sqrelu_tanh16_calls; break;
      case HipKernelId::MoeCombineShortcutPos1: ++moe_combine_shortcut_calls; break;
      case HipKernelId::WideResidual3Accum: ++wide_residual3_accum_calls; break;
      case HipKernelId::GdpBf16ConvStateFused: ++gdp_bf16_conv_fused_calls; break;
      case HipKernelId::GdpBf16ConvStateF32Rollback: ++gdp_bf16_conv_f32_rollback_calls; break;
      case HipKernelId::GdpBf16PrologueFused: ++gdp_bf16_prologue_calls; break;
      case HipKernelId::GdpRmsNormGatedW32: ++gdp_rms_norm_gated_calls; break;
      case HipKernelId::GdpContUnaryMulStridedW32: ++gdp_cont_unary_mul_strided_calls; break;
      case HipKernelId::DsaSparseMqaPrefill: ++dsa_sparse_mqa_prefill_calls; break;
      case HipKernelId::DsaIndexerScoresTiled512: ++dsa_indexer_scores_tiled512_calls; break;
      case HipKernelId::GdpConvSiluL2Strided: ++gdp_conv_silu_l2_strided_calls; break;
      case HipKernelId::Qwen4InlineKvAttention: ++qwen4_inline_kv_attention_calls; break;
      case HipKernelId::GdpWmmaChunkPrefill: ++phase6_gdp_wmma_chunk_prefill_calls; break;
      case HipKernelId::DsaGfx11SplitKSafe: ++phase6_dsa_gfx11_splitk_safe_calls; break;
      case HipKernelId::TopKStridedSafeGate: ++phase6_topk_strided_safe_gate_calls; break;
      case HipKernelId::Int64IndexerOffset1M: ++phase6_int64_indexer_offset_1m_calls; break;
      case HipKernelId::GdpFusedGatesDecode: ++phase7_gdp_fused_gates_decode_calls; break;
      case HipKernelId::MoeWmmaMxfp4Rdna3: ++phase7_moe_wmma_mxfp4_calls; break;
      case HipKernelId::Rdna3WmmaTileWarmup: ++phase7_wmma_warmup_calls; break;
      case HipKernelId::Count: break;
    }
  }

  uint64_t total_dispatches() const noexcept {
    return dequant_gemv_calls + rope_calls + decode_fastpath_submissions +
           gdp_conv4_calls + gdp_householder3_calls + dsa_indexer_score_calls +
           dsa_sparse_mqa_decode_calls + moe_router_top10_calls + moe_sqrelu_tanh16_calls +
           moe_combine_shortcut_calls + wide_residual3_accum_calls + gdp_bf16_conv_fused_calls +
           gdp_bf16_conv_f32_rollback_calls + gdp_bf16_prologue_calls + gdp_rms_norm_gated_calls +
           gdp_cont_unary_mul_strided_calls + dsa_sparse_mqa_prefill_calls +
           dsa_indexer_scores_tiled512_calls + gdp_conv_silu_l2_strided_calls +
           qwen4_inline_kv_attention_calls + phase6_gdp_wmma_chunk_prefill_calls +
           phase6_dsa_gfx11_splitk_safe_calls + phase6_topk_strided_safe_gate_calls +
           phase6_int64_indexer_offset_1m_calls + phase7_gdp_fused_gates_decode_calls +
           phase7_moe_wmma_mxfp4_calls + phase7_wmma_warmup_calls;
  }

  void reset() noexcept { *this = HipDispatchStats{}; }
};

// Typed Phase 5 & Phase 6 Dispatch Descriptors
enum class GdpBf16GatedNormOp : uint8_t {
  ConvStateBf16OrF32Rollback = 0,
  PrologueBf16 = 1,
  RmsNormGatedW32 = 2,
  ContUnaryMulStridedW32 = 3,
};

struct GdpBf16GatedNormDispatchDesc {
  GdpBf16GatedNormOp op = GdpBf16GatedNormOp::ConvStateBf16OrF32Rollback;
  const float* x_in = nullptr;
  bf16_t* conv_state_bf16 = nullptr;
  float* conv_state_f32 = nullptr;
  const float* weight = nullptr;
  const float* bias = nullptr;
  float* y_out = nullptr;
  uint32_t batch_size = 0U;
  uint32_t channels = 0U;
  bool apply_silu = true;
  bool rollback_replay_active = false;
  uint32_t n_tokens = 1U;
  ConvStatePrecision* selected_precision_out = nullptr;

  const float* q_in = nullptr;
  const float* k_in = nullptr;
  const float* alpha_in = nullptr;
  const float* dt_bias = nullptr;
  const float* a_log = nullptr;
  const float* beta_raw = nullptr;
  bf16_t* q_out_bf16 = nullptr;
  bf16_t* k_out_bf16 = nullptr;
  float* gate_out = nullptr;
  float* beta_out = nullptr;
  uint32_t num_heads = 0U;
  uint32_t qk_dim = 0U;
  float q_scale = 1.0f;
  float k_scale = 1.0f;
  float norm_eps = 1.0e-6f;
  float decay_min = -20.0f;

  const float* gate_in = nullptr;
  float* out = nullptr;
  uint32_t num_rows = 0U;
  uint32_t dim = 0U;
  float rms_eps = 1.0e-6f;
  GateUnaryOp gate_op = GateUnaryOp::SiLU;

  const float* mul_in = nullptr;
  const float* gate_base = nullptr;
  size_t gate_buffer_bytes = 0U;
  StridedView4D gate_view{};
};

enum class DsaPrefillFusedOp : uint8_t {
  DsaSparseMqaPrefill = 0,
  DsaIndexerScoresTiled512 = 1,
  GdpConvSiluL2Strided = 2,
};

struct DsaPrefillFusedDispatchDesc {
  DsaPrefillFusedOp op = DsaPrefillFusedOp::DsaSparseMqaPrefill;
  const float* q = nullptr;
  const float* k_cache = nullptr;
  const float* v_cache = nullptr;
  const int32_t* k_idx = nullptr;
  float* out = nullptr;
  uint32_t num_q_tokens = 0U;
  uint32_t num_heads = 0U;
  uint32_t head_dim = 0U;
  uint32_t t_all = 0U;
  uint32_t kv_stride = 0U;
  uint32_t topk = 0U;
  uint32_t q_offset = 0U;
  float sm_scale = 1.0f;
  bool causal = true;
  hip_gfx1101::DsaSparseMqaPrefillStats* mqa_stats_out = nullptr;

  const float* q_idx = nullptr;
  const float* k_idx_vecs = nullptr;
  const float* idx_head_weights = nullptr;
  float* tile_scores_out = nullptr;
  int32_t* topk_indices_out = nullptr;
  float* topk_scores_out = nullptr;
  uint32_t q_tile_start = 0U;
  uint32_t q_tile_len = 0U;
  uint32_t num_idx_heads = 0U;
  uint32_t idx_head_dim = 0U;
  bool weights_per_token = true;
  bool use_relu = true;
  hip_gfx1101::DsaIndexerTiledStats* indexer_stats_out = nullptr;

  const float* in_proj = nullptr;
  const float* conv_state_in = nullptr;
  const float* conv_weight = nullptr;
  const float* conv_bias = nullptr;
  float* q_out = nullptr;
  float* k_out = nullptr;
  float* v_out = nullptr;
  float* conv_state_out = nullptr;
  uint32_t num_tokens = 0U;
  uint32_t in_proj_stride = 0U;
  uint32_t gdp_q_offset = 0U;
  uint32_t gdp_k_offset = 0U;
  uint32_t gdp_v_offset = 0U;
  uint32_t num_qk_heads = 0U;
  uint32_t num_v_heads = 0U;
  uint32_t qk_dim = 0U;
  uint32_t v_dim = 0U;
  float l2_eps = hip_gfx1101::kGdpDefaultL2Eps;
};

struct Qwen4InlineKvAttnDispatchDesc {
  InlineQuantKvAttnConfig cfg{};
  const float* q_in = nullptr;
  const QuantizedKvPool* pool = nullptr;
  std::span<const int32_t> kv_rows{};
  uint32_t n_kv_active = 0U;
  uint32_t n_head = 0U;
  float attn_scale = 1.0f;
  float* out = nullptr;
  KvScratchSavingsReport* savings_out = nullptr;
  InlineKvAttnStatus* inline_status_out = nullptr;
};

struct GdpWmmaChunkPrefillDispatchDesc {
  GdpChunkPrefillConfig cfg{};
  const float* q_in = nullptr;
  const float* k_in = nullptr;
  const float* v_in = nullptr;
  const float* g_in = nullptr;
  const float* beta_in = nullptr;
  const int32_t* cu_seqlens = nullptr;
  int32_t num_seqs = 0;
  const float* initial_state = nullptr;
  float* o_out = nullptr;
  float* final_state_out = nullptr;
  std::vector<float>* checkpoint_h_out = nullptr;
  GdpWmmaLdsBudget* lds_budget_out = nullptr;
  const GdpChunkIndex* d_chunks = nullptr;
  const int32_t* d_seq_chunk_offs = nullptr;
  int32_t num_chunks = 0;
  float* d_g_cum = nullptr;
  float* d_a_inv = nullptr;
  float* d_w_buf = nullptr;
  float* d_u_buf = nullptr;
  float* d_h_chunks = nullptr;
  float* d_v_new = nullptr;
  float* d_checkpoint_h_out = nullptr;
};

enum class DsaSplitKTopKSafeOp : uint8_t {
  SplitKDecode = 0,
  Fp8IndexerLogitsI64 = 1,
  NonDonatingRmsNorm = 2,
  TopKPerRowDecode = 3,
};

struct DsaSplitKTopKSafeDispatchDesc {
  DsaSplitKTopKSafeOp op = DsaSplitKTopKSafeOp::SplitKDecode;
  DsaSplitKDecodeConfig splitk_cfg{};
  const float* q_in = nullptr;
  const float* k_cache = nullptr;
  const float* v_cache = nullptr;
  const int32_t* topk_indices = nullptr;
  float* out = nullptr;
  float* d_partial_m = nullptr;
  float* d_partial_l = nullptr;
  float* d_partial_o = nullptr;

  const float* q_idx = nullptr;
  const float* head_weights = nullptr;
  const uint8_t* k_idx_fp8 = nullptr;
  float* logits_out = nullptr;
  int64_t logits_window_base_i64 = 0;
  int64_t logits_window_len = 0;
  int32_t row_start = 0;
  int32_t num_rows = 0;
  int32_t num_cols = 0;
  int32_t row_stride = 0;
  int32_t idx_heads = 0;
  int32_t idx_dim = 0;
  float k_scale = 1.0f;
  int64_t* max_computed_offset_i64_out = nullptr;

  const float* x_in = nullptr;
  const float* residual_in = nullptr;
  const float* weight = nullptr;
  float* norm_out = nullptr;
  float* residual_sum_out = nullptr;
  int32_t dim = 0;
  float rms_eps = kDsaSafeDefaultRmsEps;
  bool shortcut_moe_pos1 = kShortcutMoePos1;

  const float* topk_logits = nullptr;
  int32_t* topk_indices_out = nullptr;
  float* topk_values_out = nullptr;
  int64_t width = 0;
  int64_t stride0 = 0;
  int64_t stride1 = 1;
  int32_t topk_k = 0;
  TopKDecodeRoute* selected_route_out = nullptr;
};

// Phase 7 Contracts: GDP Fused Gates Decode, MXFP4 WMMA MoE, Tile Warmup,
// FP8 Paged MQA "NORMAL" Layout + 256 MB Cap, and MTP Shortcut Pre-Norm Guard
inline constexpr uint32_t kGdpFusedGatesBaselineLaunches = 19U;
inline constexpr uint32_t kGdpFusedGatesFusedLaunches = 1U;
inline constexpr uint32_t kGdpFusedGatesMinSpecLen = 1U;
inline constexpr uint32_t kGdpFusedGatesMaxSpecLen = 4U;
inline constexpr int32_t kGdpNullBlockId = 0;
inline constexpr int32_t kGdpPadSlotId = -1;

struct GdpFusedGatesDecodeStats {
  uint32_t launches_before = kGdpFusedGatesBaselineLaunches;
  uint32_t launches_after = kGdpFusedGatesFusedLaunches;
  uint32_t active_tokens = 0U;
  uint32_t skipped_pad_slots = 0U;
  uint32_t skipped_null_blocks = 0U;
};

struct GdpFusedGatesDecodeDispatchDesc {
  const float* q_in = nullptr;
  const float* k_in = nullptr;
  const float* v_in = nullptr;
  const float* z_gate = nullptr;
  const float* alpha_in = nullptr;
  const float* beta_raw = nullptr;
  const float* dt_bias = nullptr;
  const float* a_log = nullptr;
  const int32_t* block_table = nullptr;
  const int32_t* slot_mapping = nullptr;
  float* ssm_state = nullptr;
  float* out = nullptr;
  uint32_t batch_size = 0U;
  uint32_t spec_len = 1U;
  uint32_t num_heads = 0U;
  uint32_t head_dim_k = 0U;
  uint32_t head_dim_v = 0U;
  float norm_eps = 1.0e-6f;
  float decay_min = -20.0f;
  GdpFusedGatesDecodeStats* stats_out = nullptr;
};

inline BackendStatus gdp_fused_gates_decode_host_ref(const GdpFusedGatesDecodeDispatchDesc& d) noexcept {
  if (d.spec_len < kGdpFusedGatesMinSpecLen || d.spec_len > kGdpFusedGatesMaxSpecLen ||
      d.batch_size == 0U || d.num_heads == 0U || d.head_dim_k == 0U || d.head_dim_v == 0U ||
      !d.q_in || !d.k_in || !d.v_in || !d.alpha_in || !d.beta_raw || !d.ssm_state || !d.out) {
    return BackendStatus::InvalidArgument;
  }

  GdpFusedGatesDecodeStats st{};
  const uint32_t nh = d.num_heads, dk = d.head_dim_k, dv = d.head_dim_v;
  std::vector<float> qn, kn;
  try {
    qn.assign(dk, 0.0f);
    kn.assign(dk, 0.0f);
  } catch (const std::bad_alloc&) {
    return BackendStatus::BudgetExceeded;
  }

  for (uint32_t b = 0U; b < d.batch_size; ++b) {
    for (uint32_t s = 0U; s < d.spec_len; ++s) {
      const uint32_t tok = b * d.spec_len + s;
      const bool is_pad = (d.slot_mapping && d.slot_mapping[tok] == kGdpPadSlotId);
      const bool is_null = (d.block_table && d.block_table[tok] == kGdpNullBlockId);
      if (is_pad || is_null) {
        if (is_pad) ++st.skipped_pad_slots;
        if (is_null) ++st.skipped_null_blocks;
        std::memset(d.out + static_cast<size_t>(tok) * nh * dv, 0, static_cast<size_t>(nh) * dv * sizeof(float));
        continue;
      }

      ++st.active_tokens;
      for (uint32_t h = 0U; h < nh; ++h) {
        const size_t th = static_cast<size_t>(tok) * nh + h;
        const size_t qb = th * dk, vb = th * dv;
        const size_t sb = (static_cast<size_t>(b) * nh + h) * dk * dv;

        const float alpha = d.alpha_in[th] + (d.dt_bias ? d.dt_bias[h] : 0.0f);
        const float sp = (alpha > 20.0f) ? alpha : std::log1p(std::exp(alpha));
        const float decay = std::exp(std::clamp(-(d.a_log ? std::exp(d.a_log[h]) : 1.0f) * sp, d.decay_min, 0.0f));
        const float beta = 1.0f / (1.0f + std::exp(-d.beta_raw[th]));

        float q_sq = 0.0f, k_sq = 0.0f;
        for (uint32_t i = 0U; i < dk; ++i) {
          q_sq = std::fma(d.q_in[qb + i], d.q_in[qb + i], q_sq);
          k_sq = std::fma(d.k_in[qb + i], d.k_in[qb + i], k_sq);
        }
        const float inv_q = 1.0f / std::sqrt(q_sq + d.norm_eps);
        const float inv_k = 1.0f / std::sqrt(k_sq + d.norm_eps);
        for (uint32_t i = 0U; i < dk; ++i) {
          qn[i] = d.q_in[qb + i] * inv_q;
          kn[i] = d.k_in[qb + i] * inv_k;
        }

        for (uint32_t j = 0U; j < dv; ++j) {
          float pred = 0.0f;
          for (uint32_t i = 0U; i < dk; ++i) {
            const size_t idx = sb + static_cast<size_t>(i) * dv + j;
            d.ssm_state[idx] *= decay;
            pred = std::fma(kn[i], d.ssm_state[idx], pred);
          }
          const float delta = beta * (d.v_in[vb + j] - pred);
          float o_val = 0.0f;
          for (uint32_t i = 0U; i < dk; ++i) {
            const size_t idx = sb + static_cast<size_t>(i) * dv + j;
            d.ssm_state[idx] = std::fma(kn[i], delta, d.ssm_state[idx]);
            o_val = std::fma(qn[i], d.ssm_state[idx], o_val);
          }
          if (d.z_gate) {
            const float z = d.z_gate[vb + j];
            o_val *= z / (1.0f + std::exp(-z));
          }
          d.out[vb + j] = o_val;
        }
      }
    }
  }
  if (d.stats_out) *d.stats_out = st;
  return BackendStatus::Ok;
}

// 7b. MoE WMMA MXFP4 RDNA3 (vllm#68201 + #69480 + Mistral5#13)
inline constexpr uint32_t kMoeSkinnyDecodeMaxM = 5U;
inline constexpr uint32_t kMoeWmmaMinM = 16U;
inline constexpr uint32_t kMoeMxfp4GroupSize = 32U;
inline constexpr float kMoeClampedRelu2Max = 16.0f;

enum class MoeWmmaMxfp4Path : uint8_t { SkinnyDecodeMLe5 = 0, NarrowTiledM6To15 = 1, Wmma16x16x16MGe16 = 2 };
enum class MoeActivationKind : uint8_t { ClampedRelu2NoMul = 0, SiluAndMul = 1 };

constexpr MoeWmmaMxfp4Path select_moe_wmma_mxfp4_path(uint32_t m) noexcept {
  return (m <= kMoeSkinnyDecodeMaxM) ? MoeWmmaMxfp4Path::SkinnyDecodeMLe5
         : (m < kMoeWmmaMinM)        ? MoeWmmaMxfp4Path::NarrowTiledM6To15
                                     : MoeWmmaMxfp4Path::Wmma16x16x16MGe16;
}

inline float decode_mxfp4_e2m1_nibble(uint8_t nibble) noexcept {
  static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return ((nibble & 0x8U) != 0U) ? -kLut[nibble & 0x7U] : kLut[nibble & 0x7U];
}

inline float decode_mxfp4_e8m0_scale(uint8_t e8m0) noexcept {
  return (e8m0 == 0xFFU) ? 0.0f : std::ldexp(1.0f, static_cast<int32_t>(e8m0) - 127);
}

inline float apply_clamped_relu2_no_mul(float x, float clamp_max = kMoeClampedRelu2Max) noexcept {
  if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
  return std::min(x * x, clamp_max);
}

struct MoeWmmaMxfp4Stats {
  MoeWmmaMxfp4Path selected_path = MoeWmmaMxfp4Path::SkinnyDecodeMLe5;
  MoeActivationKind activation = MoeActivationKind::ClampedRelu2NoMul;
  uint64_t bf16_hbm_materialized_bytes = 0ULL;
  uint32_t tile_m = 0U, tile_n = 16U, tile_k = 16U;
};

struct MoeWmmaMxfp4DispatchDesc {
  const float* activations = nullptr;
  const uint8_t* mxfp4_weights = nullptr;
  const uint8_t* mxfp4_scales = nullptr;
  float* output = nullptr;
  uint32_t num_tokens_m = 0U;
  uint32_t out_features_n = 0U;
  uint32_t in_features_k = 0U;
  MoeActivationKind activation = MoeActivationKind::ClampedRelu2NoMul;
  float relu2_clamp_max = kMoeClampedRelu2Max;
  bool apply_activation = true;
  MoeWmmaMxfp4Stats* stats_out = nullptr;
};

inline BackendStatus moe_wmma_mxfp4_rdna3_host_ref(const MoeWmmaMxfp4DispatchDesc& d) noexcept {
  if (d.num_tokens_m == 0U || d.out_features_n == 0U || d.in_features_k == 0U || (d.in_features_k % 2U) != 0U ||
      !d.activations || !d.mxfp4_weights || !d.mxfp4_scales || !d.output) {
    return BackendStatus::InvalidArgument;
  }
  const MoeWmmaMxfp4Path path = select_moe_wmma_mxfp4_path(d.num_tokens_m);
  const uint32_t k_packed = d.in_features_k / 2U;
  const uint32_t num_groups = (d.in_features_k + kMoeMxfp4GroupSize - 1U) / kMoeMxfp4GroupSize;

  for (uint32_t m = 0U; m < d.num_tokens_m; ++m) {
    const float* a_row = d.activations + static_cast<size_t>(m) * d.in_features_k;
    float* out_row = d.output + static_cast<size_t>(m) * d.out_features_n;
    for (uint32_t n = 0U; n < d.out_features_n; ++n) {
      const uint8_t* w_row = d.mxfp4_weights + static_cast<size_t>(n) * k_packed;
      const uint8_t* s_row = d.mxfp4_scales + static_cast<size_t>(n) * num_groups;
      float acc = 0.0f;
      for (uint32_t k = 0U; k < d.in_features_k; k += 2U) {
        const uint8_t packed = w_row[k >> 1U];
        const float sc = decode_mxfp4_e8m0_scale(s_row[k / kMoeMxfp4GroupSize]);
        acc = std::fma(a_row[k], decode_mxfp4_e2m1_nibble(packed & 0x0FU) * sc, acc);
        acc = std::fma(a_row[k + 1U], decode_mxfp4_e2m1_nibble((packed >> 4U) & 0x0FU) * sc, acc);
      }
      if (d.apply_activation && d.activation == MoeActivationKind::ClampedRelu2NoMul) {
        acc = apply_clamped_relu2_no_mul(acc, d.relu2_clamp_max);
      }
      out_row[n] = acc;
    }
  }
  if (d.stats_out) {
    const uint32_t tm = (path == MoeWmmaMxfp4Path::Wmma16x16x16MGe16) ? 16U
                        : (path == MoeWmmaMxfp4Path::NarrowTiledM6To15) ? 8U : 1U;
    *d.stats_out = {path, d.activation, 0ULL, tm, 16U, 16U};
  }
  return BackendStatus::Ok;
}

// 7c. RDNA3 WMMA Startup Tile Warmup (vllm#69480)
inline constexpr uint32_t kRdna3WmmaWarmupEstimatedStallMs = 250U;

struct Rdna3WmmaWarmupConfig {
  bool warm_m_skinny = true;
  bool warm_m_narrow = true;
  bool warm_m_wmma = true;
  uint32_t tile_n = 16U;
  uint32_t tile_k = 32U;
  bool force_re_warmup = false;
};

struct Rdna3WmmaWarmupReport {
  uint32_t tiles_warmed = 0U;
  bool warmed_skinny_path = false;
  bool warmed_narrow_path = false;
  bool warmed_wmma_16x16x16_path = false;
  bool already_warmed = false;
  uint32_t estimated_stall_eliminated_ms = kRdna3WmmaWarmupEstimatedStallMs;
  BackendStatus status = BackendStatus::Ok;
};

// 7d. ROCm FP8 Paged MQA Logits Layout ("NORMAL") & Sparse Indexer Logits Cap (256 MB)
inline constexpr std::string_view kDefaultFp8PagedMqaCacheLayout = "NORMAL";
inline constexpr float kFp8PagedMqaNormalMaxAbsErr = 3.58e-7f;
inline constexpr uint32_t kDefaultSparseIndexerMaxLogitsMb = 256U;
inline constexpr uint64_t kDefaultSparseIndexerMaxLogitsBytes =
    static_cast<uint64_t>(kDefaultSparseIndexerMaxLogitsMb) * kMiB;

struct Fp8PagedMqaLogitsConfig {
  std::string_view cache_layout = kDefaultFp8PagedMqaCacheLayout;
  uint32_t sparse_indexer_max_logits_mb = kDefaultSparseIndexerMaxLogitsMb;
  float max_abs_err_budget = kFp8PagedMqaNormalMaxAbsErr;
};

constexpr bool is_normal_fp8_paged_mqa_layout(std::string_view layout) noexcept {
  return layout == kDefaultFp8PagedMqaCacheLayout;
}

inline uint32_t parse_sparse_indexer_max_logits_mb(const char* raw_value,
                                                   uint32_t default_mb = kDefaultSparseIndexerMaxLogitsMb) noexcept {
  if (!raw_value || raw_value[0] == '\0') return default_mb;
  uint64_t parsed = 0ULL;
  if (!strata::common::parse_u64_strict(raw_value, 1ULL, 65536ULL, parsed)) return default_mb;
  return static_cast<uint32_t>(parsed);
}

inline uint32_t compute_capped_indexer_q_rows(uint32_t t_all, uint32_t max_logits_mb = kDefaultSparseIndexerMaxLogitsMb,
                                              uint32_t elem_bytes = static_cast<uint32_t>(sizeof(float))) noexcept {
  if (t_all == 0U || max_logits_mb == 0U || elem_bytes == 0U) return 0U;
  const uint64_t max_rows = (static_cast<uint64_t>(max_logits_mb) * kMiB) / (static_cast<uint64_t>(t_all) * elem_bytes);
  if (max_rows == 0ULL) return 1U;
  return static_cast<uint32_t>(std::min<uint64_t>(max_rows, std::numeric_limits<uint32_t>::max()));
}

inline bool validate_fp8_paged_mqa_logits_config(const Fp8PagedMqaLogitsConfig& cfg, uint32_t q_rows, uint32_t t_all,
                                                 uint32_t elem_bytes = static_cast<uint32_t>(sizeof(float))) noexcept {
  if (!is_normal_fp8_paged_mqa_layout(cfg.cache_layout) || cfg.sparse_indexer_max_logits_mb == 0U || elem_bytes == 0U) {
    return false;
  }
  const uint64_t limit_bytes = static_cast<uint64_t>(cfg.sparse_indexer_max_logits_mb) * kMiB;
  const uint64_t rows_cols = static_cast<uint64_t>(q_rows) * static_cast<uint64_t>(t_all);
  if (rows_cols > limit_bytes / static_cast<uint64_t>(elem_bytes)) {
    return false;
  }
  return rows_cols * static_cast<uint64_t>(elem_bytes) <= limit_bytes;
}

// 7e. MTP Shortcut Pre-Norm Order Guard (Mistral5#13)
enum class MtpShortcutNormStep : uint8_t {
  NotStarted = 0,
  ShortcutNormCompleted = 1,
  PostAttentionLayernormCompleted = 2,
};

struct MtpShortcutPreNormGuardState {
  MtpShortcutNormStep step = MtpShortcutNormStep::NotStarted;
  bool shortcut_moe_pos1 = kShortcutMoePos1;
  bool in_place_post_attn_norm = true;
  const void* residual_ptr = nullptr;
  const void* shortcut_out_ptr = nullptr;
  size_t tensor_bytes = 0U;
  uint64_t ordering_violations = 0ULL;
};

inline BackendStatus enforce_mtp_shortcut_pre_norm_order(MtpShortcutPreNormGuardState* state,
                                                         MtpShortcutNormStep requested_step) noexcept {
  if (!state) return BackendStatus::InvalidArgument;
  const bool guarded = state->shortcut_moe_pos1 && state->in_place_post_attn_norm;
  switch (requested_step) {
    case MtpShortcutNormStep::NotStarted:
      state->step = MtpShortcutNormStep::NotStarted;
      return BackendStatus::Ok;
    case MtpShortcutNormStep::ShortcutNormCompleted: {
      if (guarded && state->step == MtpShortcutNormStep::PostAttentionLayernormCompleted) {
        ++state->ordering_violations;
        return BackendStatus::AliasSafetyViolation;
      }
      if (guarded && state->residual_ptr && state->shortcut_out_ptr && state->tensor_bytes > 0U) {
        const uintptr_t rb = reinterpret_cast<uintptr_t>(state->residual_ptr);
        const uintptr_t ob = reinterpret_cast<uintptr_t>(state->shortcut_out_ptr);
        const uintptr_t mx = std::numeric_limits<uintptr_t>::max();
        if (state->tensor_bytes > (mx - rb) || state->tensor_bytes > (mx - ob) ||
            !((ob + state->tensor_bytes) <= rb || (rb + state->tensor_bytes) <= ob)) {
          ++state->ordering_violations;
          return BackendStatus::AliasSafetyViolation;
        }
      }
      state->step = MtpShortcutNormStep::ShortcutNormCompleted;
      return BackendStatus::Ok;
    }
    case MtpShortcutNormStep::PostAttentionLayernormCompleted:
      if (guarded && state->step != MtpShortcutNormStep::ShortcutNormCompleted) {
        ++state->ordering_violations;
        return BackendStatus::AliasSafetyViolation;
      }
      state->step = MtpShortcutNormStep::PostAttentionLayernormCompleted;
      return BackendStatus::Ok;
  }
  return BackendStatus::InvalidArgument;
}

// 7. Hybrid GPU+CPU Backend Coordinator (Streams + Ring Buffer + AVX-512 Pool)
struct HybridExecutionStats {
  uint64_t moe_layers_executed = 0ULL;
  uint64_t gpu_hot_expert_evals = 0ULL;
  uint64_t cpu_cold_expert_evals = 0ULL;
  uint64_t h2d_promotions_enqueued = 0ULL;
  uint64_t h2d_promotions_deferred_blackout = 0ULL;
  uint64_t h2d_promotions_backpressured = 0ULL;
};

using ExpertEvalFn = std::function<void(uint32_t, uint16_t, float*)>;

#ifdef NEMOCHONK_ENABLE_HIP
hipError_t dispatch_gdp_bf16_gated_norm_gfx1101(const GdpBf16GatedNormDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t dispatch_dsa_prefill_fused_gfx1101(const DsaPrefillFusedDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t dispatch_gdp_wmma_chunk_prefill(const GdpWmmaChunkPrefillDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t dispatch_dsa_splitk_topk_safe(const DsaSplitKTopKSafeDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t dispatch_gdp_fused_gates_decode(const GdpFusedGatesDecodeDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t dispatch_moe_wmma_mxfp4_rdna3(const MoeWmmaMxfp4DispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats);
hipError_t warmup_rdna3_wmma_tiles(const Rdna3WmmaWarmupConfig& cfg, hipStream_t stream, Rdna3WmmaWarmupReport* out_report, HipDispatchStats* stats);
#endif

struct Wave5GemmRuntimePlan {
  uint32_t wgm = 1U;
  uint32_t waves_per_simd = 0U;
  uint64_t streamk_grid = 0ULL;
  uint64_t streamk_workspace_bytes = 0ULL;
  ::strata::gfx1101::ext_wave5::ReductionMode reduction_mode =
      ::strata::gfx1101::ext_wave5::ReductionMode::Tree;
};

inline Wave5GemmRuntimePlan build_wave5_gemm_plan_gfx1101(
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t mt_m, uint32_t mt_n, uint32_t mt_k,
    uint32_t threads_per_wg, uint32_t vgprs_per_thread, uint32_t lds_bytes_per_wg,
    size_t ws_budget_bytes = ::strata::gfx1101::ext_wave5::kStreamKMaxWsBytes) noexcept {
  namespace w5 = ::strata::gfx1101::ext_wave5;
  Wave5GemmRuntimePlan plan{};
  const uint32_t grid_m = w5::ceil_div_u32(m, mt_m);
  const uint32_t grid_n = w5::ceil_div_u32(n, mt_n);
  const size_t tiles = static_cast<size_t>(grid_m) * static_cast<size_t>(grid_n);
  const size_t iters_per_tile = std::max<size_t>(1U, w5::ceil_div_sz(k, mt_k));
  plan.wgm = w5::select_wgm_navi32(grid_m, grid_n, 1U, w5::kNumCUs);
  plan.waves_per_simd =
      w5::estimated_waves_per_simd_cu_mode(threads_per_wg, vgprs_per_thread, lds_bytes_per_wg);
  const uint32_t occ_per_cu = std::max<uint32_t>(1U, plan.waves_per_simd);
  plan.streamk_grid = w5::select_streamk_grid_60cu(
      m, n, k, 1U, mt_m, mt_n, mt_k, occ_per_cu, ws_budget_bytes, w5::kNumCUs);
  plan.reduction_mode = w5::select_streamk_reduction_60cu(tiles, iters_per_tile, w5::kNumCUs);
  plan.streamk_workspace_bytes = (plan.streamk_grid != tiles && plan.streamk_grid > 0ULL)
      ? static_cast<uint64_t>(w5::streamk_workspace_bytes(
            mt_m, mt_n, static_cast<size_t>(plan.streamk_grid), plan.reduction_mode, 4U))
      : 0ULL;
  return plan;
}

class HybridBackendCoordinator {
 public:
  HybridBackendCoordinator() = default;
  ~HybridBackendCoordinator() { shutdown(); }
  HybridBackendCoordinator(const HybridBackendCoordinator&) = delete;
  HybridBackendCoordinator& operator=(const HybridBackendCoordinator&) = delete;

  BackendStatus init(const HybridBudgetConfig& cfg, uint64_t staging_slot_bytes = 0ULL) {
    shutdown();
    const HybridBudgetReport report = evaluate_zero_ssd_budget(cfg);
    if (!report.zero_ssd_valid) return report.status;

    cfg_ = cfg;
    budget_report_ = report;
    planner_ = std::make_unique<HybridMoeExecutionPlanner>(cfg_);
    cpu_pool_ = std::make_unique<ColdExpertThreadPool>(cfg_.cpu_worker_threads);

    const uint64_t effective_slot_bytes = (staging_slot_bytes > 0ULL) ? staging_slot_bytes : cfg_.bytes_per_routed_expert;
    if (const BackendStatus rb_st = h2d_ring_.init(cfg_.h2d_ring_slots, effective_slot_bytes); rb_st != BackendStatus::Ok) {
      shutdown();
      return rb_st;
    }

#ifdef NEMOCHONK_ENABLE_HIP
    if (hipStreamCreateWithFlags(&compute_stream_, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&h2d_stream_, hipStreamNonBlocking) != hipSuccess) {
      shutdown();
      return BackendStatus::HipRuntimeError;
    }
#endif

    initialized_ = true;
    stats_ = HybridExecutionStats{};
    dispatch_stats_.reset();
    memory_policy_ = budget_report_.memory_policy;
    dispatch_stats_.v0238_pp_defer_active = memory_policy_.pp_defer;
    const bool tight_16gb = (cfg_.vram_safe_cap_bytes <= kRx7800XtTotalVramBytes);
    capture_buckets_ = cfg_.enable_wave5_runtime_tuning
        ? ::strata::gfx1101::ext_wave5::compute_capture_buckets(
              cfg_.max_num_seqs, tight_16gb, cfg_.spec_align)
        : ::strata::gfx1101::ext_wave5::CaptureBucketList{};
    last_wave5_gemm_plan_ = Wave5GemmRuntimePlan{};
    phase6_caps_mask_ = resolve_phase6_capabilities(phase6_cfg_);
    wmma_tiles_warmed_ = false;
    return BackendStatus::Ok;
  }

  void shutdown() {
#ifdef NEMOCHONK_ENABLE_HIP
    if (compute_stream_) (void)hipStreamSynchronize(compute_stream_);
    if (h2d_stream_) (void)hipStreamSynchronize(h2d_stream_);
#endif
    h2d_ring_.release();
#ifdef NEMOCHONK_ENABLE_HIP
    if (compute_stream_) { (void)hipStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (h2d_stream_) { (void)hipStreamDestroy(h2d_stream_); h2d_stream_ = nullptr; }
#endif
    if (cpu_pool_) { cpu_pool_->shutdown(); cpu_pool_.reset(); }
    planner_.reset();
    initialized_ = false;
  }

  bool is_initialized() const noexcept { return initialized_; }
  const HybridBudgetReport& budget_report() const noexcept { return budget_report_; }
  const HybridExecutionStats& stats() const noexcept { return stats_; }
  const HipDispatchStats& dispatch_stats() const noexcept { return dispatch_stats_; }
  void reset_dispatch_stats() noexcept { dispatch_stats_.reset(); }
  PinnedH2DRingBuffer& h2d_ring() noexcept { return h2d_ring_; }
  HybridMoeExecutionPlanner* planner() noexcept { return planner_.get(); }

  void configure_phase6_routing(const Phase6RoutingConfig& cfg) noexcept {
    phase6_cfg_ = cfg;
    phase6_caps_mask_ = resolve_phase6_capabilities(phase6_cfg_);
  }
  const Phase6RoutingConfig& phase6_routing_config() const noexcept { return phase6_cfg_; }
  uint32_t phase6_capabilities() const noexcept { return phase6_caps_mask_; }
  bool has_phase6_capability(Phase6CapabilityFlag flag) const noexcept {
    return has_phase6_capability_flag(phase6_caps_mask_, flag);
  }
  void register_phase6_hooks(const Phase6DispatchHooks& hooks) noexcept { phase6_hooks_ = hooks; }

  void configure_qwen4_reuse_bridge(const Gfx1101ReuseBridgeConfig& cfg) noexcept { reuse_cfg_ = cfg; }
  const Gfx1101ReuseBridgeConfig& qwen4_reuse_bridge_config() const noexcept { return reuse_cfg_; }

  void configure_fp8_paged_mqa_logits(const Fp8PagedMqaLogitsConfig& cfg) noexcept { fp8_mqa_cfg_ = cfg; }
  const Fp8PagedMqaLogitsConfig& fp8_paged_mqa_logits_config() const noexcept { return fp8_mqa_cfg_; }
  bool wmma_tiles_warmed() const noexcept { return wmma_tiles_warmed_; }

  const ::strata::nemochonk::rdna3_v0238::RuntimeMemoryPolicy& memory_policy() const noexcept {
    return memory_policy_;
  }
  const ::strata::gfx1101::ext_wave5::CaptureBucketList& capture_buckets() const noexcept {
    return capture_buckets_;
  }
  uint32_t select_capture_bucket(uint32_t active_seqs) const noexcept {
    for (size_t i = 0U; i < capture_buckets_.count; ++i) {
      if (capture_buckets_.values[i] >= active_seqs) return capture_buckets_.values[i];
    }
    return 0U;
  }
  uint32_t plan_pp_chunk_size(size_t prompt_len, uint64_t disp_tot = 0ULL,
                              uint64_t disp_unbacked = 0ULL, uint32_t base_chunk = 1024U) const noexcept {
    namespace v0238 = ::strata::nemochonk::rdna3_v0238;
    if (!cfg_.enable_rdna3_v0238_policy || !v0238::allow_pp_pool_borrow(disp_tot, disp_unbacked)) {
      return std::min(base_chunk, memory_policy_.pp_max);
    }
    return std::min(v0238::adaptive_pp_chunk_size(prompt_len, base_chunk), memory_policy_.pp_max);
  }
  const Wave5GemmRuntimePlan& last_wave5_gemm_plan() const noexcept { return last_wave5_gemm_plan_; }

#ifdef NEMOCHONK_ENABLE_HIP
  hipStream_t compute_stream() const noexcept { return compute_stream_; }
  hipStream_t h2d_stream() const noexcept { return h2d_stream_; }
#endif

  BackendStatus execute_hybrid_moe_token(
      uint32_t moe_layer, const std::array<RoutedExpertPick, kMoeTopK>& routed_top10,
      const ExpertEvalFn& gpu_hot_eval, const ExpertEvalFn& cpu_cold_eval,
      const float* shared_expert_out, const float* shortcut_residual, float* output_dim,
      uint32_t dim = kDim, bool apply_shortcut_moe_pos1 = kShortcutMoePos1,
      HybridMoeLayerPlan* out_plan = nullptr,
      const std::function<const void*(uint32_t, uint16_t, uint64_t*)>& host_weight_lookup = nullptr) {
    if (!initialized_ || !planner_ || !cpu_pool_) return BackendStatus::NotInitialized;
    if (!output_dim || dim == 0U || !gpu_hot_eval || !cpu_cold_eval) return BackendStatus::InvalidArgument;

    HybridMoeLayerPlan local_plan{};
    // A planner hit is not a device residency receipt. The native path has
    // no device slot/eviction owner to publish after the DMA completes.
#ifdef NEMOCHONK_ENABLE_HIP
    constexpr bool allow_promotion = false;
#else
    // Only an explicit payload callback enables the host simulation.
    const bool allow_promotion = static_cast<bool>(host_weight_lookup);
#endif
    if (const BackendStatus st = planner_->plan_moe_layer_dispatch(
            moe_layer, routed_top10, &local_plan, allow_promotion);
        st != BackendStatus::Ok) {
      return st;
    }

    const size_t n_hot = local_plan.vram_hot_ids.size();
    const size_t n_cold = local_plan.ram_cold_ids.size();

    std::vector<std::vector<float>> cold_outputs(n_cold);
    std::vector<std::future<void>> cold_futures;
    struct ColdFuturesJoinGuard {
      std::vector<std::future<void>>& futures;
      ~ColdFuturesJoinGuard() noexcept {
        for (auto& f : futures) {
          if (f.valid()) f.wait();
        }
      }
    } cold_join_guard{cold_futures};
    cold_futures.reserve(n_cold);
    for (size_t i = 0U; i < n_cold; ++i) {
      cold_outputs[i].assign(dim, 0.0f);
      const uint16_t eid = local_plan.ram_cold_ids[i];
      float* dst = cold_outputs[i].data();
      cold_futures.push_back(cpu_pool_->submit([&cpu_cold_eval, moe_layer, eid, dst]() {
        cpu_cold_eval(moe_layer, eid, dst);
      }));
    }

    std::vector<std::vector<float>> hot_outputs(n_hot);
    for (size_t i = 0U; i < n_hot; ++i) {
      hot_outputs[i].assign(dim, 0.0f);
      gpu_hot_eval(moe_layer, local_plan.vram_hot_ids[i], hot_outputs[i].data());
    }

    for (uint16_t promo_eid : local_plan.promote_to_vram_ids) {
      if (local_plan.sdma_blackout_active) { ++stats_.h2d_promotions_deferred_blackout; continue; }
      uint64_t payload_bytes = 0ULL;
      const void* src_ptr = host_weight_lookup(moe_layer, promo_eid, &payload_bytes);
      if (!src_ptr || payload_bytes == 0ULL || payload_bytes > h2d_ring_.slot_bytes()) continue;
      PromotionTicket ticket{};
      const BackendStatus st = h2d_ring_.stage_and_enqueue_h2d(
          moe_layer, promo_eid, src_ptr, payload_bytes, nullptr,
#ifdef NEMOCHONK_ENABLE_HIP
          h2d_stream_,
#endif
          &ticket);
      if (st == BackendStatus::Ok) ++stats_.h2d_promotions_enqueued;
      else if (st == BackendStatus::RingBufferFull) ++stats_.h2d_promotions_backpressured;
    }

    for (auto& f : cold_futures) f.get();

    for (uint32_t d = 0U; d < dim; ++d) {
      float acc = 0.0f;
      for (size_t i = 0U; i < n_hot; ++i) {
        if (std::isfinite(local_plan.vram_hot_weights[i]) && std::isfinite(hot_outputs[i][d])) {
          acc = std::fma(local_plan.vram_hot_weights[i], hot_outputs[i][d], acc);
        }
      }
      for (size_t i = 0U; i < n_cold; ++i) {
        if (std::isfinite(local_plan.ram_cold_weights[i]) && std::isfinite(cold_outputs[i][d])) {
          acc = std::fma(local_plan.ram_cold_weights[i], cold_outputs[i][d], acc);
        }
      }
      if (shared_expert_out && std::isfinite(shared_expert_out[d])) acc += shared_expert_out[d];
      if (apply_shortcut_moe_pos1 && shortcut_residual && std::isfinite(shortcut_residual[d])) acc += shortcut_residual[d];
      output_dim[d] = acc;
    }

    ++stats_.moe_layers_executed;
    stats_.gpu_hot_expert_evals += static_cast<uint64_t>(n_hot);
    stats_.cpu_cold_expert_evals += static_cast<uint64_t>(n_cold);
    if (out_plan) *out_plan = std::move(local_plan);
    return BackendStatus::Ok;
  }

  BackendStatus dispatch_gdp_bf16_gated_norm(const GdpBf16GatedNormDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    switch (desc.op) {
      case GdpBf16GatedNormOp::ConvStateBf16OrF32Rollback: {
        const ConvStatePrecision prec = select_gdp_conv_state_precision(desc.rollback_replay_active, desc.n_tokens);
        if (desc.selected_precision_out) *desc.selected_precision_out = prec;
        const HipKernelId kid = (prec == ConvStatePrecision::BF16_DecodeFused)
                                    ? HipKernelId::GdpBf16ConvStateFused
                                    : HipKernelId::GdpBf16ConvStateF32Rollback;
        if (desc.batch_size == 0U || desc.channels == 0U) { dispatch_stats_.record(kid); return BackendStatus::Ok; }
        const uint64_t y_elems = static_cast<uint64_t>(desc.batch_size) * static_cast<uint64_t>(desc.channels);
        if (y_elems > std::numeric_limits<size_t>::max() / sizeof(float)) return BackendStatus::InvalidArgument;
        const size_t y_bytes = static_cast<size_t>(y_elems) * sizeof(float);
        if (!can_fuse_alias_safe(desc.y_out, y_bytes, desc.x_in, y_bytes)) {
          ++dispatch_stats_.gdp_alias_safety_rejections;
          return BackendStatus::AliasSafetyViolation;
        }
        if (prec == ConvStatePrecision::BF16_DecodeFused) {
          if (!desc.x_in || !desc.conv_state_bf16 || !desc.weight || !desc.y_out) return BackendStatus::InvalidArgument;
#if !defined(__HIPCC__)
          if (!gdp_conv_state_bf16_fused(desc.x_in, desc.conv_state_bf16, desc.weight, desc.bias, desc.y_out,
                                         desc.batch_size, desc.channels, desc.apply_silu,
                                         desc.rollback_replay_active, desc.n_tokens)) {
            return BackendStatus::InvalidArgument;
          }
#else
          if (dispatch_gdp_bf16_gated_norm_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
            return BackendStatus::HipRuntimeError;
          }
#endif
        } else {
          if (!desc.x_in || !desc.conv_state_f32 || !desc.weight || !desc.y_out) return BackendStatus::InvalidArgument;
#if !defined(__HIPCC__)
          if (!gdp_conv_state_f32_rollback(desc.x_in, desc.conv_state_f32, desc.weight, desc.bias, desc.y_out,
                                           desc.batch_size, desc.channels, desc.apply_silu)) {
            return BackendStatus::InvalidArgument;
          }
#else
          if (dispatch_gdp_bf16_gated_norm_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
            return BackendStatus::HipRuntimeError;
          }
#endif
        }
        dispatch_stats_.record(kid);
        return BackendStatus::Ok;
      }

      case GdpBf16GatedNormOp::PrologueBf16: {
        if (desc.batch_size == 0U || desc.num_heads == 0U || desc.qk_dim == 0U) {
          dispatch_stats_.record(HipKernelId::GdpBf16PrologueFused);
          return BackendStatus::Ok;
        }
        if (!desc.q_in || !desc.k_in || !desc.alpha_in || !desc.beta_raw ||
            !desc.q_out_bf16 || !desc.k_out_bf16 || !desc.gate_out || !desc.beta_out) {
          return BackendStatus::InvalidArgument;
        }
#if !defined(__HIPCC__)
        if (!gdp_prologue_bf16_fused(desc.q_in, desc.k_in, desc.alpha_in, desc.dt_bias, desc.a_log, desc.beta_raw,
                                     desc.q_out_bf16, desc.k_out_bf16, desc.gate_out, desc.beta_out,
                                     desc.batch_size, desc.num_heads, desc.qk_dim,
                                     desc.q_scale, desc.k_scale, desc.norm_eps, desc.decay_min)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (dispatch_gdp_bf16_gated_norm_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::GdpBf16PrologueFused);
        return BackendStatus::Ok;
      }

      case GdpBf16GatedNormOp::RmsNormGatedW32: {
        if (desc.num_rows == 0U || desc.dim == 0U) {
          dispatch_stats_.record(HipKernelId::GdpRmsNormGatedW32);
          return BackendStatus::Ok;
        }
        if (!desc.x_in || !desc.gate_in || !desc.out) return BackendStatus::InvalidArgument;
        const uint64_t io_elems = static_cast<uint64_t>(desc.num_rows) * static_cast<uint64_t>(desc.dim);
        if (io_elems > std::numeric_limits<size_t>::max() / sizeof(float)) return BackendStatus::InvalidArgument;
        const size_t io_bytes = static_cast<size_t>(io_elems) * sizeof(float);
        const size_t w_bytes = static_cast<size_t>(desc.dim) * sizeof(float);
        if (!can_fuse_alias_safe(desc.out, io_bytes, desc.x_in, io_bytes) ||
            !can_fuse_alias_safe(desc.out, io_bytes, desc.gate_in, io_bytes) ||
            (desc.weight && !can_fuse_alias_safe(desc.out, io_bytes, desc.weight, w_bytes))) {
          ++dispatch_stats_.gdp_alias_safety_rejections;
          return BackendStatus::AliasSafetyViolation;
        }
#if !defined(__HIPCC__)
        if (!rms_norm_gated_w32_fused(desc.x_in, desc.weight, desc.gate_in, desc.out,
                                      desc.num_rows, desc.dim, desc.rms_eps, desc.gate_op)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (dispatch_gdp_bf16_gated_norm_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::GdpRmsNormGatedW32);
        return BackendStatus::Ok;
      }

      case GdpBf16GatedNormOp::ContUnaryMulStridedW32: {
        if (!desc.mul_in || !desc.gate_base || !desc.out) return BackendStatus::InvalidArgument;
        uint64_t total = 1ULL;
        for (int d = 0; d < 4; ++d) {
          const uint64_t n = static_cast<uint64_t>(desc.gate_view.ne[d]);
          if (n == 0ULL) { dispatch_stats_.record(HipKernelId::GdpContUnaryMulStridedW32); return BackendStatus::Ok; }
          if (total > (std::numeric_limits<size_t>::max() / sizeof(float)) / n) return BackendStatus::InvalidArgument;
          total *= n;
        }
        const size_t out_bytes = static_cast<size_t>(total) * sizeof(float);
        if (!can_fuse_alias_safe(desc.out, out_bytes, desc.mul_in, out_bytes) ||
            !can_fuse_strided_alias_safe(desc.out, out_bytes, desc.gate_base, desc.gate_buffer_bytes,
                                         is_contiguous_view_4d(desc.gate_view))) {
          ++dispatch_stats_.gdp_alias_safety_rejections;
          return BackendStatus::AliasSafetyViolation;
        }
        uint64_t max_gate_off = desc.gate_view.offset;
        for (int d = 0; d < 4; ++d) {
          const uint64_t span_n = static_cast<uint64_t>(desc.gate_view.ne[d]) - 1ULL;
          if (span_n > 0ULL && desc.gate_view.stride[d] > (std::numeric_limits<uint64_t>::max() - max_gate_off) / span_n) {
            return BackendStatus::InvalidArgument;
          }
          max_gate_off += span_n * desc.gate_view.stride[d];
        }
        if (max_gate_off >= std::numeric_limits<size_t>::max() / sizeof(float) ||
            desc.gate_buffer_bytes < static_cast<size_t>(max_gate_off + 1ULL) * sizeof(float)) {
          return BackendStatus::InvalidArgument;
        }
#if !defined(__HIPCC__)
        if (!cont_unary_mul_strided_w32(desc.mul_in, desc.gate_base, desc.gate_buffer_bytes,
                                        desc.gate_view, desc.out, desc.gate_op)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (dispatch_gdp_bf16_gated_norm_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::GdpContUnaryMulStridedW32);
        return BackendStatus::Ok;
      }
    }
    return BackendStatus::InvalidArgument;
  }

  BackendStatus dispatch_dsa_prefill_fused(const DsaPrefillFusedDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    switch (desc.op) {
      case DsaPrefillFusedOp::DsaSparseMqaPrefill: {
        if (!desc.q || !desc.k_cache || !desc.v_cache || !desc.k_idx || !desc.out ||
            desc.num_q_tokens == 0U || desc.num_heads == 0U || desc.head_dim == 0U ||
            desc.head_dim > hip_gfx1101::kPrefillDsaHeadDim || (desc.head_dim % kGfx1101Wave32) != 0U ||
            desc.t_all == 0U || desc.kv_stride < desc.head_dim || desc.topk == 0U) {
          return BackendStatus::InvalidArgument;
        }
#if !defined(__HIPCC__)
        const auto st = hip_gfx1101::dsa_sparse_mqa_prefill_w32_host(
            desc.q, desc.k_cache, desc.v_cache, desc.k_idx, desc.out,
            desc.num_q_tokens, desc.num_heads, desc.head_dim, desc.t_all,
            desc.kv_stride, desc.topk, desc.q_offset, desc.sm_scale, desc.causal);
        if (desc.mqa_stats_out) *desc.mqa_stats_out = st;
#else
        if (dispatch_dsa_prefill_fused_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::DsaSparseMqaPrefill);
        if (desc.num_q_tokens < hip_gfx1101::kPrefillDsaMtpFastThreshold) {
          ++dispatch_stats_.dsa_sparse_mqa_prefill_mtp_fast_calls;
        }
        return BackendStatus::Ok;
      }

      case DsaPrefillFusedOp::DsaIndexerScoresTiled512: {
        if (!desc.q_idx || !desc.k_idx_vecs || !desc.topk_indices_out || desc.num_q_tokens == 0U || desc.t_all == 0U ||
            desc.num_idx_heads == 0U || desc.num_idx_heads > hip_gfx1101::kIndexerNumHeads ||
            desc.idx_head_dim == 0U || desc.idx_head_dim > hip_gfx1101::kIndexerHeadDim ||
            (desc.idx_head_dim % kGfx1101Wave32) != 0U || desc.topk == 0U) {
          return BackendStatus::InvalidArgument;
        }
#if !defined(__HIPCC__)
        const auto st = hip_gfx1101::dsa_indexer_scores_tiled_w32_host(
            desc.q_idx, desc.k_idx_vecs, desc.idx_head_weights, desc.topk_indices_out, desc.topk_scores_out,
            desc.num_q_tokens, desc.t_all, desc.q_offset, desc.num_idx_heads, desc.idx_head_dim, desc.topk,
            desc.weights_per_token, desc.use_relu, desc.causal);
        dispatch_stats_.dsa_indexer_causal_tiles_skipped += st.skipped_causal_tile_pairs;
        if (desc.indexer_stats_out) *desc.indexer_stats_out = st;
#else
        if (dispatch_dsa_prefill_fused_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::DsaIndexerScoresTiled512);
        return BackendStatus::Ok;
      }

      case DsaPrefillFusedOp::GdpConvSiluL2Strided: {
        if (!desc.in_proj || !desc.conv_weight || !desc.q_out || !desc.k_out || !desc.v_out ||
            desc.num_tokens == 0U || desc.num_qk_heads == 0U || desc.num_v_heads == 0U ||
            desc.qk_dim == 0U || desc.qk_dim > hip_gfx1101::kGdpPrefillQkDim || (desc.qk_dim % kGfx1101Wave32) != 0U ||
            desc.v_dim == 0U || desc.v_dim > hip_gfx1101::kGdpPrefillQkDim || (desc.v_dim % kGfx1101Wave32) != 0U) {
          return BackendStatus::InvalidArgument;
        }
#if !defined(__HIPCC__)
        hip_gfx1101::gdp_conv_silu_l2_strided_w32_host(
            desc.in_proj, desc.conv_state_in, desc.conv_weight, desc.conv_bias,
            desc.q_out, desc.k_out, desc.v_out, desc.conv_state_out,
            desc.num_tokens, desc.in_proj_stride, desc.gdp_q_offset, desc.gdp_k_offset, desc.gdp_v_offset,
            desc.num_qk_heads, desc.num_v_heads, desc.qk_dim, desc.v_dim, desc.l2_eps);
#else
        if (dispatch_dsa_prefill_fused_gfx1101(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::GdpConvSiluL2Strided);
        return BackendStatus::Ok;
      }
    }
    return BackendStatus::InvalidArgument;
  }

  BackendStatus dispatch_qwen4_inline_kv_attention(const Qwen4InlineKvAttnDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    if (!desc.pool) {
      if (desc.inline_status_out) *desc.inline_status_out = InlineKvAttnStatus::InvalidArgument;
      return BackendStatus::InvalidArgument;
    }
    KvScratchSavingsReport local_savings{};
    const InlineKvAttnStatus st = flash_attention_inline_quant_kv_ref(
        desc.cfg, desc.q_in, *desc.pool, desc.kv_rows, desc.n_kv_active,
        desc.n_head, desc.attn_scale, desc.out, &local_savings);
    if (desc.inline_status_out) *desc.inline_status_out = st;
    if (st == InlineKvAttnStatus::DisabledByConfig) return BackendStatus::DisabledByConfig;
    if (st != InlineKvAttnStatus::Ok) return BackendStatus::InvalidArgument;
    if (desc.savings_out) *desc.savings_out = local_savings;
    dispatch_stats_.record(HipKernelId::Qwen4InlineKvAttention);
    dispatch_stats_.qwen4_inline_kv_scratch_saved_bytes += local_savings.total_scratch_saved_bytes;
    return BackendStatus::Ok;
  }

  BackendStatus dispatch_phase6_kernel(HipKernelId id, const void* args) {
    if (!initialized_) return BackendStatus::NotInitialized;
    const HipKernelRegistryEntry* entry = get_hip_kernel_entry(id);
    if (!entry || entry->phase != HipKernelPhase::Phase6Rocm102Descriptor) return BackendStatus::InvalidArgument;
    if (!has_phase6_capability(entry->required_phase6_flag)) return BackendStatus::UnsupportedCapability;
    Phase6DispatchHookFn hook = nullptr;
    switch (id) {
      case HipKernelId::GdpWmmaChunkPrefill: hook = phase6_hooks_.gdp_wmma_chunk_prefill; break;
      case HipKernelId::DsaGfx11SplitKSafe: hook = phase6_hooks_.dsa_gfx11_splitk_safe; break;
      case HipKernelId::TopKStridedSafeGate: hook = phase6_hooks_.topk_strided_safe_gate; break;
      case HipKernelId::Int64IndexerOffset1M: hook = phase6_hooks_.int64_indexer_offset_1m; break;
      default: return BackendStatus::InvalidArgument;
    }
    if (!hook) return BackendStatus::UnsupportedCapability;
    const BackendStatus st = hook(args, phase6_hooks_.user_ctx);
    if (st == BackendStatus::Ok) dispatch_stats_.record(id);
    return st;
  }

  BackendStatus dispatch_gdp_wmma_chunk_prefill(const GdpWmmaChunkPrefillDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    if (!has_phase6_capability(Phase6CapabilityFlag::GdpWmmaChunkPrefill)) return BackendStatus::UnsupportedCapability;
    if (!validate_gdp_wmma_config(desc.cfg)) return BackendStatus::InvalidArgument;
    const GdpWmmaLdsBudget lds_budget = compute_gdp_wmma_lds_budget(
        desc.cfg.chunk_size, desc.cfg.k_dim, desc.cfg.v_dim, desc.cfg.force_scalar);
    if (desc.lds_budget_out) *desc.lds_budget_out = lds_budget;
    if (cfg_.enable_wave5_runtime_tuning) {
      const uint32_t waves_per_simd =
          ::strata::gfx1101::ext_wave5::estimated_waves_per_simd_cu_mode(256U, 64U, lds_budget.peak_bytes);
      if (waves_per_simd == 0U) return BackendStatus::InvalidLaunchDims;
      dispatch_stats_.wave5_last_waves_per_simd = waves_per_simd;
    }
    if (cfg_.enable_rdna3_v0238_policy) {
      const int pair_count = (desc.num_chunks > 0) ? desc.num_chunks : desc.cfg.chunk_size;
      dispatch_stats_.v0238_last_wmma_prefill_bucket = static_cast<uint32_t>(
          ::strata::nemochonk::rdna3_v0238::select_wmma_prefill_bucket(pair_count));
    }
#if !defined(__HIPCC__)
    if (!gdp_chunk_prefill_4stage_host(desc.q_in, desc.k_in, desc.v_in, desc.g_in, desc.beta_in,
                                       desc.cu_seqlens, desc.num_seqs, desc.initial_state,
                                       desc.o_out, desc.final_state_out, desc.checkpoint_h_out, desc.cfg)) {
      return BackendStatus::InvalidArgument;
    }
#else
    if (strata::nemochonk::hip::dispatch_gdp_wmma_chunk_prefill(desc, compute_stream_, nullptr) != hipSuccess) {
      return BackendStatus::HipRuntimeError;
    }
#endif
    dispatch_stats_.record(HipKernelId::GdpWmmaChunkPrefill);
    return BackendStatus::Ok;
  }

  BackendStatus dispatch_dsa_splitk_topk_safe(const DsaSplitKTopKSafeDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    switch (desc.op) {
      case DsaSplitKTopKSafeOp::SplitKDecode:
        if (!has_phase6_capability(Phase6CapabilityFlag::DsaGfx11SplitKSafe)) return BackendStatus::UnsupportedCapability;
        if (!is_valid_dsa_splitk_config(desc.splitk_cfg)) return BackendStatus::InvalidArgument;
#if !defined(__HIPCC__)
        if (!dsa_gfx11_splitk_decode_host(desc.q_in, desc.k_cache, desc.v_cache, desc.topk_indices, desc.out, desc.splitk_cfg)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (strata::nemochonk::hip::dispatch_dsa_splitk_topk_safe(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::DsaGfx11SplitKSafe);
        return BackendStatus::Ok;

      case DsaSplitKTopKSafeOp::Fp8IndexerLogitsI64:
        if (!has_phase6_capability(Phase6CapabilityFlag::Int64IndexerOffset1M)) return BackendStatus::UnsupportedCapability;
        if (desc.num_rows > 0 && desc.num_cols > 0 &&
            !validate_fp8_paged_mqa_logits_config(fp8_mqa_cfg_, static_cast<uint32_t>(desc.num_rows), static_cast<uint32_t>(desc.num_cols))) {
          return BackendStatus::BudgetExceeded;
        }
#if !defined(__HIPCC__)
        if (!dsa_fp8_indexer_logits_i64_host(desc.q_idx, desc.head_weights, desc.k_idx_fp8, desc.logits_out,
                                             desc.logits_window_base_i64, desc.logits_window_len,
                                             desc.row_start, desc.num_rows, desc.num_cols, desc.row_stride,
                                             desc.idx_heads, desc.idx_dim, desc.k_scale, desc.max_computed_offset_i64_out)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (strata::nemochonk::hip::dispatch_dsa_splitk_topk_safe(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::Int64IndexerOffset1M);
        return BackendStatus::Ok;

      case DsaSplitKTopKSafeOp::NonDonatingRmsNorm: {
        if (!has_phase6_capability(Phase6CapabilityFlag::DsaGfx11SplitKSafe)) return BackendStatus::UnsupportedCapability;
        if (desc.num_rows < 0 || desc.dim <= 0) return BackendStatus::InvalidArgument;
        const size_t total = static_cast<size_t>(desc.num_rows) * static_cast<size_t>(desc.dim);
        if (!can_run_non_donating_rms_norm(desc.residual_in, desc.norm_out, desc.residual_sum_out, total, desc.shortcut_moe_pos1)) {
          ++dispatch_stats_.gdp_alias_safety_rejections;
          return BackendStatus::AliasSafetyViolation;
        }
#if !defined(__HIPCC__)
        if (!dsa_non_donating_rms_norm_host(desc.x_in, desc.residual_in, desc.weight, desc.norm_out, desc.residual_sum_out,
                                            desc.num_rows, desc.dim, desc.rms_eps, desc.shortcut_moe_pos1)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (strata::nemochonk::hip::dispatch_dsa_splitk_topk_safe(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::DsaGfx11SplitKSafe);
        return BackendStatus::Ok;
      }

      case DsaSplitKTopKSafeOp::TopKPerRowDecode:
        if (!has_phase6_capability(Phase6CapabilityFlag::TopKStridedSafeGate)) return BackendStatus::UnsupportedCapability;
#if !defined(__HIPCC__)
        if (!top_k_per_row_decode_host(desc.topk_logits, desc.topk_indices_out, desc.topk_values_out,
                                       desc.num_rows, desc.width, desc.stride0, desc.stride1, desc.topk_k,
                                       desc.selected_route_out)) {
          return BackendStatus::InvalidArgument;
        }
#else
        if (strata::nemochonk::hip::dispatch_dsa_splitk_topk_safe(desc, compute_stream_, nullptr) != hipSuccess) {
          return BackendStatus::HipRuntimeError;
        }
#endif
        dispatch_stats_.record(HipKernelId::TopKStridedSafeGate);
        return BackendStatus::Ok;
    }
    return BackendStatus::InvalidArgument;
  }

  BackendStatus dispatch_gdp_fused_gates_decode(const GdpFusedGatesDecodeDispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
#if !defined(__HIPCC__)
    const BackendStatus st = gdp_fused_gates_decode_host_ref(desc);
#else
    const BackendStatus st =
        (strata::nemochonk::hip::dispatch_gdp_fused_gates_decode(desc, compute_stream_, nullptr) == hipSuccess)
            ? BackendStatus::Ok
            : BackendStatus::HipRuntimeError;
#endif
    if (st == BackendStatus::Ok) {
      dispatch_stats_.record(HipKernelId::GdpFusedGatesDecode);
      dispatch_stats_.phase7_gdp_launches_saved += (kGdpFusedGatesBaselineLaunches - kGdpFusedGatesFusedLaunches);
    }
    return st;
  }

  BackendStatus dispatch_moe_wmma_mxfp4_rdna3(const MoeWmmaMxfp4DispatchDesc& desc) {
    if (!initialized_) return BackendStatus::NotInitialized;
    const MoeWmmaMxfp4Path path = select_moe_wmma_mxfp4_path(desc.num_tokens_m);
    if (cfg_.enable_wave5_runtime_tuning) {
      const uint32_t tm = (path == MoeWmmaMxfp4Path::Wmma16x16x16MGe16) ? 16U
                          : (path == MoeWmmaMxfp4Path::NarrowTiledM6To15) ? 8U : 1U;
      last_wave5_gemm_plan_ = build_wave5_gemm_plan_gfx1101(
          desc.num_tokens_m, desc.out_features_n, desc.in_features_k,
          tm, 16U, 16U, 128U, 64U, 32768U);
      ++dispatch_stats_.wave5_gemm_plan_calls;
      dispatch_stats_.wave5_last_wgm = last_wave5_gemm_plan_.wgm;
      dispatch_stats_.wave5_last_waves_per_simd = last_wave5_gemm_plan_.waves_per_simd;
      dispatch_stats_.wave5_streamk_workspace_peak_bytes = std::max(
          dispatch_stats_.wave5_streamk_workspace_peak_bytes,
          last_wave5_gemm_plan_.streamk_workspace_bytes);
    }
#if !defined(__HIPCC__)
    const BackendStatus st = moe_wmma_mxfp4_rdna3_host_ref(desc);
#else
    const BackendStatus st =
        (strata::nemochonk::hip::dispatch_moe_wmma_mxfp4_rdna3(desc, compute_stream_, nullptr) == hipSuccess)
            ? BackendStatus::Ok
            : BackendStatus::HipRuntimeError;
#endif
    if (st == BackendStatus::Ok) {
      dispatch_stats_.record(HipKernelId::MoeWmmaMxfp4Rdna3);
      if (path == MoeWmmaMxfp4Path::SkinnyDecodeMLe5) ++dispatch_stats_.phase7_moe_skinny_decode_calls;
      else if (path == MoeWmmaMxfp4Path::NarrowTiledM6To15) ++dispatch_stats_.phase7_moe_narrow_tiled_calls;
      else ++dispatch_stats_.phase7_moe_wmma_16x16x16_calls;
    }
    return st;
  }

  BackendStatus warmup_rdna3_wmma_tiles(const Rdna3WmmaWarmupConfig& cfg = Rdna3WmmaWarmupConfig{},
                                        Rdna3WmmaWarmupReport* out_report = nullptr) {
    if (!initialized_) return BackendStatus::NotInitialized;
    if (cfg.tile_n == 0U || cfg.tile_k == 0U || (cfg.tile_k % 2U) != 0U) return BackendStatus::InvalidArgument;
    Rdna3WmmaWarmupReport rep{};
    if (wmma_tiles_warmed_ && !cfg.force_re_warmup) {
      rep.already_warmed = true;
      if (out_report) *out_report = rep;
      return BackendStatus::Ok;
    }

#if defined(__HIPCC__)
    if (strata::nemochonk::hip::warmup_rdna3_wmma_tiles(cfg, compute_stream_, &rep, nullptr) != hipSuccess) {
      return BackendStatus::HipRuntimeError;
    }
#else
    const uint32_t n_groups = ((cfg.tile_k - 1U) / kMoeMxfp4GroupSize) + 1U;
    std::vector<uint8_t> dummy_w(static_cast<size_t>(cfg.tile_n) * (cfg.tile_k / 2U), 0x22U);
    std::vector<uint8_t> dummy_s(static_cast<size_t>(cfg.tile_n) * n_groups, 127U);

    auto run_dummy = [&](uint32_t m_tokens) -> BackendStatus {
      std::vector<float> dummy_a(static_cast<size_t>(m_tokens) * cfg.tile_k, 0.25f);
      std::vector<float> dummy_o(static_cast<size_t>(m_tokens) * cfg.tile_n, 0.0f);
      MoeWmmaMxfp4DispatchDesc d{dummy_a.data(), dummy_w.data(), dummy_s.data(), dummy_o.data(),
                                 m_tokens, cfg.tile_n, cfg.tile_k, MoeActivationKind::ClampedRelu2NoMul};
      return moe_wmma_mxfp4_rdna3_host_ref(d);
    };

    if (cfg.warm_m_skinny) { if (auto st = run_dummy(1U); st != BackendStatus::Ok) return st; rep.warmed_skinny_path = true; ++rep.tiles_warmed; }
    if (cfg.warm_m_narrow) { if (auto st = run_dummy(8U); st != BackendStatus::Ok) return st; rep.warmed_narrow_path = true; ++rep.tiles_warmed; }
    if (cfg.warm_m_wmma)   { if (auto st = run_dummy(16U); st != BackendStatus::Ok) return st; rep.warmed_wmma_16x16x16_path = true; ++rep.tiles_warmed; }
#endif

    wmma_tiles_warmed_ = (rep.tiles_warmed > 0U);
    dispatch_stats_.record(HipKernelId::Rdna3WmmaTileWarmup);
    if (out_report) *out_report = rep;
    return BackendStatus::Ok;
  }

  BackendStatus enforce_mtp_shortcut_pre_norm_order(MtpShortcutPreNormGuardState* state,
                                                    MtpShortcutNormStep requested_step) noexcept {
    const BackendStatus st = strata::nemochonk::hip::enforce_mtp_shortcut_pre_norm_order(state, requested_step);
    ++dispatch_stats_.phase7_mtp_shortcut_order_checks;
    if (st == BackendStatus::AliasSafetyViolation) ++dispatch_stats_.phase7_mtp_shortcut_order_violations;
    return st;
  }

 private:
  bool initialized_ = false;
  HybridBudgetConfig cfg_{};
  HybridBudgetReport budget_report_{};
  HybridExecutionStats stats_{};
  HipDispatchStats dispatch_stats_{};
  Phase6RoutingConfig phase6_cfg_{};
  uint32_t phase6_caps_mask_ = 0U;
  Phase6DispatchHooks phase6_hooks_{};
  Gfx1101ReuseBridgeConfig reuse_cfg_{};
  Fp8PagedMqaLogitsConfig fp8_mqa_cfg_{};
  ::strata::nemochonk::rdna3_v0238::RuntimeMemoryPolicy memory_policy_{};
  ::strata::gfx1101::ext_wave5::CaptureBucketList capture_buckets_{};
  Wave5GemmRuntimePlan last_wave5_gemm_plan_{};
  bool wmma_tiles_warmed_ = false;
  std::unique_ptr<HybridMoeExecutionPlanner> planner_;
  std::unique_ptr<ColdExpertThreadPool> cpu_pool_;
  PinnedH2DRingBuffer h2d_ring_;
#ifdef NEMOCHONK_ENABLE_HIP
  hipStream_t compute_stream_ = nullptr;
  hipStream_t h2d_stream_ = nullptr;
#endif
};

// 8. HIP Dispatch Entry-Point Declarations (Implemented in nemochonk_hip_dispatch_gfx1101.hip)
#ifdef NEMOCHONK_ENABLE_HIP
hipError_t dispatch_gdp_conv4_gfx1101(const float* d_x_in, float* d_conv_state, const float* d_weight,
    const float* d_bias, float* d_y_out, uint32_t batch_size, uint32_t channels, bool apply_silu, hipStream_t stream);
hipError_t dispatch_gdp_householder3_gfx1101(float* d_state, const float* d_q, const float* d_k_h3,
    const float* d_v_h3, const float* d_beta_h3, const float* d_decay_raw, const float* d_decay_scale,
    const float* d_z_gate, const float* d_rms_weight, float* d_out, uint32_t batch_size, uint32_t num_heads,
    float rms_eps, hipStream_t stream);
hipError_t dispatch_dsa_indexer_score_gfx1101(const float* d_q_idx, const float* d_idx_head_weights,
    const uint8_t* d_kv_pool, const uint32_t* d_block_table, float* d_scores_out, uint32_t seq_len,
    uint32_t dsa_layer, float idx_k_scale, bool use_relu, hipStream_t stream);
hipError_t dispatch_dsa_sparse_mqa_gfx1101(const float* d_q_heads, const uint8_t* d_kv_pool,
    const uint32_t* d_block_table, const uint32_t* d_selected_pos, float* d_out_heads, uint32_t seq_len,
    uint32_t num_selected, uint32_t dsa_layer, float sm_scale, float k_scale, float v_scale, hipStream_t stream);
hipError_t dispatch_moe_router_top10_gfx1101(const float* d_logits, const float* d_load_balance_bias,
    uint16_t* d_out_expert_ids, float* d_out_expert_weights, uint32_t num_tokens, uint32_t num_experts,
    float routed_scale, hipStream_t stream);
hipError_t dispatch_moe_sqrelu_tanh16_gfx1101(const float* d_input, float* d_output, uint64_t num_elements, hipStream_t stream);
hipError_t dispatch_moe_combine_shortcut_pos1_gfx1101(const float* d_routed_expert_outs, const float* d_expert_weights,
    const float* d_shared_expert_out, const float* d_shortcut_residual, float* d_output, uint32_t num_tokens,
    uint32_t dim, bool apply_shortcut_moe_pos1, hipStream_t stream);
hipError_t dispatch_wide_residual3_accum_gfx1101(float* d_streams, const float* d_branch_delta,
    const float* d_retention, const float* d_mix_in, const float* d_mix_out, float* d_readout,
    uint32_t num_tokens, uint32_t dim, hipStream_t stream);
HipDispatchStats& global_hip_dispatch_stats() noexcept;
hipError_t dispatch_gdp_bf16_gated_norm_gfx1101(const GdpBf16GatedNormDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_dsa_prefill_fused_gfx1101(const DsaPrefillFusedDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_qwen4_inline_kv_attention_gfx1101(const Qwen4InlineKvAttnDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_phase6_descriptor_gfx1101(HipKernelId id, uint32_t active_caps_mask, const Phase6DispatchHooks* hooks,
    const void* args, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_gdp_wmma_chunk_prefill(const GdpWmmaChunkPrefillDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_dsa_splitk_topk_safe(const DsaSplitKTopKSafeDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_gdp_fused_gates_decode(const GdpFusedGatesDecodeDispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t dispatch_moe_wmma_mxfp4_rdna3(const MoeWmmaMxfp4DispatchDesc& desc, hipStream_t stream, HipDispatchStats* stats = nullptr);
hipError_t warmup_rdna3_wmma_tiles(const Rdna3WmmaWarmupConfig& cfg, hipStream_t stream,
    Rdna3WmmaWarmupReport* out_report = nullptr, HipDispatchStats* stats = nullptr);
#endif // NEMOCHONK_ENABLE_HIP

} // namespace strata::nemochonk::hip
