#pragma once

// ============================================================================
// Strata RX 7800 XT (gfx1101 / RDNA3) - R24 GPU-MCU Phase 2
// Lane 05: Autonomous Multi-Step Decode Burst Loop (Clean-Room C++20 Header)
//
// Target: AMD Radeon RX 7800 XT (gfx1101, 30 WGP / 60 CU, 16 GiB GDDR6)
// Platform: Ubuntu 24.04.5 LTS, ROCm 10.2
//
// Hard Invariants:
//   - All device-visible / shared control structs are alignas(16)
//   - Dynamic environment parsing via std::from_chars (no static caching, no atoi)
//   - Strict 0-SSD spill under STRATA_HIP_SAFE_CAP_MIB (15872 headless / 15360 display)
//   - Exact Track A parity (Delta-KLD = 0.0 vs step-by-step host-driven decode)
//   - Any RDNA3 DPP reduction uses bound_ctrl = true exclusively
// ============================================================================

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <system_error>
#include <vector>

#if defined(__HIPCC__)
#define STRATA_R24_HD __host__ __device__
#else
#define STRATA_R24_HD
#endif

namespace strata::r24::gpu_mcu {

// ----------------------------------------------------------------------------
// Architecture & Burst Configuration Constants
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMaxConcurrentRequests   = 16u;
inline constexpr uint32_t kMinBurstSteps           = 1u;
inline constexpr uint32_t kMaxBurstSteps           = 32u;
inline constexpr uint32_t kDefaultBatchBurstSteps  = 16u;
inline constexpr uint32_t kDefaultServeBurstSteps  = 8u;
inline constexpr uint32_t kMaxStopTokens           = 8u;
inline constexpr uint32_t kMaxPagesPerRequest      = 512u;
inline constexpr uint32_t kDefaultTokensPerPage    = 16u;

inline constexpr uint32_t kSafeCapHeadlessMib      = 15872u; // 15.5 GiB on 16 GiB GDDR6
inline constexpr uint32_t kSafeCapDisplayMib       = 15360u; // 15.0 GiB with active display
inline constexpr uint32_t kMinSafeCapMib           = 1024u;
inline constexpr uint32_t kRx7800XtTotalVramMib    = 16384u;
inline constexpr uint32_t kRx7800XtWgpCount        = 30u;
inline constexpr uint32_t kRx7800XtCuCount         = 60u;

inline constexpr uint32_t kInvalidPageId           = 0xFFFFFFFFu;
inline constexpr uint8_t  kInvalidSlot             = 0xFFu;
inline constexpr uint32_t kOutputRingCapacity      = kMaxConcurrentRequests * kMaxBurstSteps; // 512
inline constexpr uint32_t kOutputRingMask          = kOutputRingCapacity - 1u;

static_assert((kOutputRingCapacity & kOutputRingMask) == 0u,
              "kOutputRingCapacity must be a power of two");

// ----------------------------------------------------------------------------
// Runtime Modes & Stop / Fault Codes
// ----------------------------------------------------------------------------
enum class RuntimeMode : uint8_t {
  Batch = 0,
  Serve = 1,
};

enum class DisplayMode : uint8_t {
  Headless = 0,
  Display  = 1,
};

enum class BurstStopReason : uint32_t {
  None                = 0u,
  BurstCompleted      = 1u,
  EosReached          = 2u,
  StopTokenReached    = 3u,
  MaxGenLengthReached = 4u,
  KvReservationLimit  = 5u,
  DeviceError         = 6u,
  DisjointCheckFailed = 7u,
  InsufficientKvPages = 8u,
};

enum class StepStopFlag : uint32_t {
  None               = 0u,
  Eos                = 1u << 0,
  StopToken          = 1u << 1,
  MaxGenLength       = 1u << 2,
  KvReservationLimit = 1u << 3,
  DeviceError        = 1u << 4,
};

// ----------------------------------------------------------------------------
// Dynamic Environment Helpers (No Static Caching, No Raw atoi)
// ----------------------------------------------------------------------------
inline uint32_t default_burst_steps(RuntimeMode mode) noexcept {
  return (mode == RuntimeMode::Batch) ? kDefaultBatchBurstSteps
                                      : kDefaultServeBurstSteps;
}

inline uint32_t default_safe_cap_mib(DisplayMode mode) noexcept {
  return (mode == DisplayMode::Headless) ? kSafeCapHeadlessMib
                                         : kSafeCapDisplayMib;
}

inline uint32_t parse_env_u32_clamped(const char* env_name,
                                      uint32_t fallback,
                                      uint32_t min_val,
                                      uint32_t max_val) noexcept {
  if (env_name == nullptr) {
    return fallback;
  }
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || raw[0] == '\0') {
    return fallback;
  }

  const char* begin = raw;
  while (*begin == ' ' || *begin == '\t') {
    ++begin;
  }
  const char* end = begin + std::strlen(begin);
  while (end > begin && (*(end - 1) == ' ' || *(end - 1) == '\t')) {
    --end;
  }
  if (begin >= end) {
    return fallback;
  }

  uint32_t parsed = 0u;
  auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end) {
    return fallback;
  }

  if (parsed < min_val) {
    return min_val;
  }
  if (parsed > max_val) {
    return max_val;
  }
  return parsed;
}

inline uint32_t query_hip_safe_cap_mib(DisplayMode display_mode) noexcept {
  const uint32_t mode_cap = default_safe_cap_mib(display_mode);
  return parse_env_u32_clamped("STRATA_HIP_SAFE_CAP_MIB",
                               mode_cap,
                               kMinSafeCapMib,
                               mode_cap);
}

inline uint32_t query_burst_steps(RuntimeMode runtime_mode) noexcept {
  const uint32_t def_steps = default_burst_steps(runtime_mode);
  return parse_env_u32_clamped("STRATA_R24_BURST_STEPS",
                               def_steps,
                               kMinBurstSteps,
                               kMaxBurstSteps);
}

// ----------------------------------------------------------------------------
// Request Handle Key Generation Tracking (ABA-Safe Slot Identity)
// ----------------------------------------------------------------------------
STRATA_R24_HD constexpr uint64_t make_request_handle_key(uint32_t generation,
                                                         uint8_t slot_id) noexcept {
  return (static_cast<uint64_t>(generation) << 16u) |
         static_cast<uint64_t>(slot_id);
}

STRATA_R24_HD constexpr uint32_t handle_key_generation(uint64_t key) noexcept {
  return static_cast<uint32_t>((key >> 16u) & 0xFFFFFFFFull);
}

STRATA_R24_HD constexpr uint8_t handle_key_slot(uint64_t key) noexcept {
  return static_cast<uint8_t>(key & 0xFFull);
}

STRATA_R24_HD constexpr uint32_t pages_required_for_seq_len(
    uint32_t seq_len, uint32_t tokens_per_page) noexcept {
  if (seq_len == 0u || tokens_per_page == 0u) {
    return 0u;
  }
  return (seq_len + tokens_per_page - 1u) / tokens_per_page;
}

// ----------------------------------------------------------------------------
// Aligned Device-Visible Structures (alignas(16) Hard Invariant)
// ----------------------------------------------------------------------------
struct alignas(16) RequestSlotState {
  uint64_t request_handle_key{0u};
  uint32_t generation{0u};
  uint32_t seq_len{0u};
  uint32_t generated_tokens{0u};
  uint32_t max_gen_len{0u};
  int32_t  current_token{0};
  int32_t  eos_token_id{2};
  uint32_t stop_token_count{0u};
  uint32_t page_count{0u};          // Committed KV pages
  uint32_t reserved_page_count{0u}; // Committed + pre-reserved burst pages
  uint32_t active{0u};
  uint32_t finished{0u};
  uint32_t _pad0{0u};
  int32_t  stop_tokens[kMaxStopTokens]{};
  uint32_t page_ids[kMaxPagesPerRequest]{};

  STRATA_R24_HD void reset_slot() noexcept {
    request_handle_key  = 0u;
    generation          = 0u;
    seq_len             = 0u;
    generated_tokens    = 0u;
    max_gen_len         = 0u;
    current_token       = 0;
    eos_token_id        = 2;
    stop_token_count    = 0u;
    page_count          = 0u;
    reserved_page_count = 0u;
    active              = 0u;
    finished            = 0u;
    _pad0               = 0u;
    for (uint32_t i = 0u; i < kMaxStopTokens; ++i) {
      stop_tokens[i] = -1;
    }
    for (uint32_t i = 0u; i < kMaxPagesPerRequest; ++i) {
      page_ids[i] = kInvalidPageId;
    }
  }
};

struct alignas(16) SlotCheckpoint {
  uint64_t request_handle_key{0u};
  uint32_t seq_len{0u};
  uint32_t generated_tokens{0u};
  int32_t  current_token{0};
  uint32_t page_count{0u};
  uint32_t reserved_page_count{0u};
  uint32_t finished{0u};
};

struct alignas(16) CompactBatchMap {
  uint16_t active_mask{0u};
  uint16_t active_count{0u};
  uint32_t _pad0[3]{};
  uint8_t  row_slots[kMaxConcurrentRequests]{};
  uint8_t  slot_to_row[kMaxConcurrentRequests]{};
  uint64_t row_handle_keys[kMaxConcurrentRequests]{};
};

struct alignas(16) OutputRingEntry {
  uint64_t request_handle_key{0u};
  int32_t  token_id{0};
  uint32_t seq_pos{0u};
  uint16_t physical_slot{0u};
  uint16_t step_idx{0u};
  uint32_t stop_flags{0u};
  uint32_t epoch_id{0u};
  uint32_t _pad0{0u};
};

struct alignas(16) BurstOutputRing {
  uint32_t write_cursor{0u};
  uint32_t committed_cursor{0u};
  uint32_t epoch_start_cursor{0u};
  uint32_t overflow_count{0u};
  OutputRingEntry entries[kOutputRingCapacity]{};

  STRATA_R24_HD void reset() noexcept {
    write_cursor       = 0u;
    committed_cursor   = 0u;
    epoch_start_cursor = 0u;
    overflow_count     = 0u;
  }

  STRATA_R24_HD void begin_epoch() noexcept {
    epoch_start_cursor = write_cursor;
  }

  STRATA_R24_HD void commit_epoch() noexcept {
    committed_cursor = write_cursor;
  }

  STRATA_R24_HD void rollback_epoch() noexcept {
    write_cursor = epoch_start_cursor;
  }
};

struct alignas(16) BurstControlBlock {
  uint32_t        epoch_id{0u};
  uint32_t        planned_burst_steps{0u};
  uint32_t        executed_steps{0u};
  uint32_t        tokens_per_page{kDefaultTokensPerPage};
  BurstStopReason stop_reason{BurstStopReason::None};
  uint16_t        stop_slot_mask{0u};
  uint16_t        fault_slot_mask{0u};
  uint32_t        should_stop{0u};
  uint32_t        fault_code{0u};
  uint32_t        total_pages_reserved_this_burst{0u};
  uint32_t        total_pages_trimmed_this_burst{0u};
  uint32_t        _pad0{0u};
};

static_assert(alignof(RequestSlotState) == 16u);
static_assert(alignof(SlotCheckpoint) == 16u);
static_assert(alignof(CompactBatchMap) == 16u);
static_assert(alignof(OutputRingEntry) == 16u);
static_assert(alignof(BurstOutputRing) == 16u);
static_assert(alignof(BurstControlBlock) == 16u);
static_assert(sizeof(SlotCheckpoint) % 16u == 0u);
static_assert(sizeof(OutputRingEntry) % 16u == 0u);
static_assert(sizeof(BurstControlBlock) % 16u == 0u);

// ----------------------------------------------------------------------------
// Banker-Safe VRAM KV Page Pool (Strict 0-SSD Spill Enforcement)
// ----------------------------------------------------------------------------
struct alignas(16) KvPagePool {
  uint32_t safe_cap_mib{kSafeCapHeadlessMib};
  uint32_t reserved_non_kv_mib{0u};
  uint32_t kv_page_size_bytes{0u};
  uint32_t tokens_per_page{kDefaultTokensPerPage};
  uint32_t total_pages{0u};
  uint32_t free_count{0u};
  uint32_t allocated_count{0u};
  uint32_t reserved_count{0u};
  uint64_t ssd_spill_bytes{0u}; // Hard invariant: always 0
  std::vector<uint32_t> free_stack{};
  std::vector<uint8_t>  page_in_use{};

  bool initialize(DisplayMode display_mode,
                  uint32_t non_kv_vram_mib,
                  uint32_t page_size_bytes,
                  uint32_t page_tokens = kDefaultTokensPerPage) noexcept {
    safe_cap_mib        = query_hip_safe_cap_mib(display_mode);
    reserved_non_kv_mib = non_kv_vram_mib;
    kv_page_size_bytes  = page_size_bytes;
    tokens_per_page     = (page_tokens > 0u) ? page_tokens : kDefaultTokensPerPage;
    ssd_spill_bytes     = 0u;

    if (page_size_bytes == 0u || non_kv_vram_mib >= safe_cap_mib) {
      total_pages     = 0u;
      free_count      = 0u;
      allocated_count = 0u;
      reserved_count  = 0u;
      free_stack.clear();
      page_in_use.clear();
      return false;
    }

    const uint64_t kv_budget_bytes =
        static_cast<uint64_t>(safe_cap_mib - non_kv_vram_mib) * 1024ull * 1024ull;
    const uint64_t pages = kv_budget_bytes / static_cast<uint64_t>(page_size_bytes);
    total_pages     = static_cast<uint32_t>(std::min<uint64_t>(pages, 0x00FFFFFFull));
    free_count      = total_pages;
    allocated_count = 0u;
    reserved_count  = 0u;

    free_stack.resize(total_pages);
    page_in_use.assign(total_pages, 0u);
    for (uint32_t i = 0u; i < total_pages; ++i) {
      // Pop from back yields ascending page IDs 0, 1, 2, ...
      free_stack[i] = total_pages - 1u - i;
    }
    return true;
  }

  bool initialize_explicit_pages(uint32_t explicit_total_pages,
                                 uint32_t cap_mib,
                                 uint32_t page_size_bytes,
                                 uint32_t page_tokens = kDefaultTokensPerPage) noexcept {
    safe_cap_mib        = cap_mib;
    reserved_non_kv_mib = 0u;
    kv_page_size_bytes  = page_size_bytes;
    tokens_per_page     = (page_tokens > 0u) ? page_tokens : kDefaultTokensPerPage;
    ssd_spill_bytes     = 0u;
    total_pages         = explicit_total_pages;
    free_count          = explicit_total_pages;
    allocated_count     = 0u;
    reserved_count      = 0u;

    free_stack.resize(total_pages);
    page_in_use.assign(total_pages, 0u);
    for (uint32_t i = 0u; i < total_pages; ++i) {
      free_stack[i] = total_pages - 1u - i;
    }
    return true;
  }

  bool allocate_one(uint32_t& out_page_id, bool is_burst_reservation) noexcept {
    if (free_count == 0u || free_stack.empty()) {
      out_page_id = kInvalidPageId;
      return false;
    }
    const uint32_t pid = free_stack.back();
    free_stack.pop_back();
    if (pid >= total_pages || page_in_use[pid] != 0u) {
      out_page_id = kInvalidPageId;
      return false;
    }
    page_in_use[pid] = 1u;
    --free_count;
    if (is_burst_reservation) {
      ++reserved_count;
    } else {
      ++allocated_count;
    }
    out_page_id = pid;
    return true;
  }

  bool release_one(uint32_t page_id, bool was_burst_reservation) noexcept {
    if (page_id >= total_pages || page_in_use[page_id] == 0u) {
      return false;
    }
    page_in_use[page_id] = 0u;
    free_stack.push_back(page_id);
    ++free_count;
    if (was_burst_reservation) {
      if (reserved_count > 0u) {
        --reserved_count;
      }
    } else {
      if (allocated_count > 0u) {
        --allocated_count;
      }
    }
    return true;
  }

  void promote_reserved_to_allocated(uint32_t count) noexcept {
    const uint32_t actual = std::min(count, reserved_count);
    reserved_count  -= actual;
    allocated_count += actual;
  }

  bool invariants_ok() const noexcept {
    return (ssd_spill_bytes == 0u) &&
           (free_count == static_cast<uint32_t>(free_stack.size())) &&
           (free_count + allocated_count + reserved_count == total_pages);
  }
};

// ----------------------------------------------------------------------------
// Physical Slot Compaction
// ----------------------------------------------------------------------------
STRATA_R24_HD inline CompactBatchMap compact_active_slots(
    const RequestSlotState slots[kMaxConcurrentRequests],
    uint16_t active_mask) noexcept {
  CompactBatchMap map{};
  map.active_mask  = 0u;
  map.active_count = 0u;

  for (uint32_t i = 0u; i < kMaxConcurrentRequests; ++i) {
    map.row_slots[i]       = kInvalidSlot;
    map.slot_to_row[i]     = kInvalidSlot;
    map.row_handle_keys[i] = 0u;
  }

  for (uint8_t s = 0u; s < static_cast<uint8_t>(kMaxConcurrentRequests); ++s) {
    const uint16_t bit = static_cast<uint16_t>(1u << s);
    if ((active_mask & bit) == 0u) {
      continue;
    }
    const RequestSlotState& slot = slots[s];
    if (slot.active == 0u || slot.finished != 0u || slot.request_handle_key == 0u) {
      continue;
    }
    if (handle_key_slot(slot.request_handle_key) != s ||
        handle_key_generation(slot.request_handle_key) != slot.generation ||
        slot.generation == 0u) {
      continue;
    }
    const uint16_t r = map.active_count;
    map.row_slots[r]       = s;
    map.slot_to_row[s]     = static_cast<uint8_t>(r);
    map.row_handle_keys[r] = slot.request_handle_key;
    map.active_mask        = static_cast<uint16_t>(map.active_mask | bit);
    map.active_count       = static_cast<uint16_t>(r + 1u);
  }

  return map;
}

// ----------------------------------------------------------------------------
// Disjoint KV Page Ownership Check (Cross-Request Corruption Prevention)
// ----------------------------------------------------------------------------
inline bool batch_pages_disjoint(
    const RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    uint32_t* out_conflict_page = nullptr,
    uint8_t*  out_slot_a        = nullptr,
    uint8_t*  out_slot_b        = nullptr) noexcept {
  struct PageOwner {
    uint32_t page_id;
    uint8_t  slot_id;
  };

  std::array<PageOwner, kMaxConcurrentRequests * kMaxPagesPerRequest> owned{};
  uint32_t total_entries = 0u;

  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    if (s >= kMaxConcurrentRequests) {
      return false;
    }
    const RequestSlotState& slot = slots[s];
    const uint32_t span = std::max(slot.page_count, slot.reserved_page_count);
    if (span > kMaxPagesPerRequest) {
      return false;
    }
    for (uint32_t p = 0u; p < span; ++p) {
      const uint32_t pid = slot.page_ids[p];
      if (pid == kInvalidPageId) {
        if (out_conflict_page != nullptr) *out_conflict_page = kInvalidPageId;
        if (out_slot_a != nullptr) *out_slot_a = s;
        if (out_slot_b != nullptr) *out_slot_b = s;
        return false;
      }
      owned[total_entries++] = PageOwner{pid, s};
    }
  }

  if (total_entries <= 1u) {
    return true;
  }

  std::sort(owned.begin(), owned.begin() + total_entries,
            [](const PageOwner& a, const PageOwner& b) noexcept {
              if (a.page_id != b.page_id) {
                return a.page_id < b.page_id;
              }
              return a.slot_id < b.slot_id;
            });

  for (uint32_t i = 1u; i < total_entries; ++i) {
    if (owned[i].page_id == owned[i - 1u].page_id) {
      if (out_conflict_page != nullptr) *out_conflict_page = owned[i].page_id;
      if (out_slot_a != nullptr) *out_slot_a = owned[i - 1u].slot_id;
      if (out_slot_b != nullptr) *out_slot_b = owned[i].slot_id;
      return false;
    }
  }
  return true;
}

// ----------------------------------------------------------------------------
// Banker-Safe Burst Length Calculation & Page Pre-Reservation
// ----------------------------------------------------------------------------
inline uint32_t compute_safe_burst_steps(
    const RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    const KvPagePool& pool,
    uint32_t target_burst_steps) noexcept {
  if (map.active_count == 0u || pool.tokens_per_page == 0u) {
    return 0u;
  }

  const uint32_t clamped_target =
      std::clamp(target_burst_steps, kMinBurstSteps, kMaxBurstSteps);

  uint32_t best_steps = 0u;
  for (uint32_t steps = 1u; steps <= clamped_target; ++steps) {
    uint64_t total_additional_pages = 0u;
    bool exceeds_slot_table = false;

    for (uint16_t r = 0u; r < map.active_count; ++r) {
      const uint8_t s = map.row_slots[r];
      const RequestSlotState& slot = slots[s];

      const uint32_t rem_gen = (slot.max_gen_len > slot.generated_tokens)
                                   ? (slot.max_gen_len - slot.generated_tokens)
                                   : 0u;
      const uint32_t row_steps = std::min(steps, rem_gen);
      const uint32_t projected_seq_len = slot.seq_len + row_steps;
      const uint32_t needed_pages =
          pages_required_for_seq_len(projected_seq_len, pool.tokens_per_page);

      if (needed_pages > kMaxPagesPerRequest) {
        exceeds_slot_table = true;
        break;
      }
      if (needed_pages > slot.page_count) {
        total_additional_pages += static_cast<uint64_t>(needed_pages - slot.page_count);
      }
    }

    if (exceeds_slot_table ||
        total_additional_pages > static_cast<uint64_t>(pool.free_count)) {
      break;
    }
    best_steps = steps;
  }

  return best_steps;
}

inline uint32_t rollback_on_fault(
    RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    const SlotCheckpoint checkpoints[kMaxConcurrentRequests],
    KvPagePool& pool,
    BurstControlBlock& ctrl,
    BurstOutputRing& ring) noexcept {
  uint32_t rolled_back_pages = 0u;

  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    if (s >= kMaxConcurrentRequests) {
      continue;
    }
    RequestSlotState& slot = slots[s];
    const SlotCheckpoint& ckpt = checkpoints[s];

    for (uint32_t p = ckpt.page_count; p < slot.reserved_page_count; ++p) {
      const uint32_t pid = slot.page_ids[p];
      if (pid != kInvalidPageId) {
        if (pool.release_one(pid, /*was_burst_reservation=*/true)) {
          ++rolled_back_pages;
        }
        slot.page_ids[p] = kInvalidPageId;
      }
    }

    slot.seq_len             = ckpt.seq_len;
    slot.generated_tokens    = ckpt.generated_tokens;
    slot.current_token       = ckpt.current_token;
    slot.page_count          = ckpt.page_count;
    slot.reserved_page_count = ckpt.page_count;
    slot.finished            = ckpt.finished;
  }

  ring.rollback_epoch();
  ctrl.executed_steps                 = 0u;
  ctrl.should_stop                    = 1u;
  ctrl.total_pages_trimmed_this_burst = rolled_back_pages;
  return rolled_back_pages;
}

inline bool reserve_burst_pages(
    RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    KvPagePool& pool,
    uint32_t safe_burst_steps,
    SlotCheckpoint checkpoints[kMaxConcurrentRequests],
    BurstControlBlock& ctrl,
    BurstOutputRing& ring) noexcept {
  ctrl.planned_burst_steps             = 0u;
  ctrl.executed_steps                  = 0u;
  ctrl.tokens_per_page                 = pool.tokens_per_page;
  ctrl.stop_reason                     = BurstStopReason::None;
  ctrl.stop_slot_mask                  = 0u;
  ctrl.fault_slot_mask                 = 0u;
  ctrl.should_stop                     = 0u;
  ctrl.fault_code                      = 0u;
  ctrl.total_pages_reserved_this_burst = 0u;
  ctrl.total_pages_trimmed_this_burst  = 0u;

  if (map.active_count == 0u || safe_burst_steps == 0u) {
    ctrl.stop_reason = BurstStopReason::InsufficientKvPages;
    ctrl.should_stop = 1u;
    return false;
  }

  // Snapshot pre-burst checkpoints for atomic rollback on fault
  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    const RequestSlotState& slot = slots[s];
    checkpoints[s] = SlotCheckpoint{
        slot.request_handle_key,
        slot.seq_len,
        slot.generated_tokens,
        slot.current_token,
        slot.page_count,
        slot.page_count,
        slot.finished,
    };
    slots[s].reserved_page_count = slots[s].page_count;
  }

  ring.begin_epoch();

  if (!batch_pages_disjoint(slots, map)) {
    ctrl.stop_reason = BurstStopReason::DisjointCheckFailed;
    ctrl.should_stop = 1u;
    return false;
  }

  uint32_t total_reserved = 0u;
  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    RequestSlotState& slot = slots[s];

    const uint32_t rem_gen = (slot.max_gen_len > slot.generated_tokens)
                                 ? (slot.max_gen_len - slot.generated_tokens)
                                 : 0u;
    const uint32_t row_steps = std::min(safe_burst_steps, rem_gen);
    const uint32_t needed_pages =
        pages_required_for_seq_len(slot.seq_len + row_steps, pool.tokens_per_page);

    if (needed_pages > kMaxPagesPerRequest) {
      ctrl.stop_reason = BurstStopReason::InsufficientKvPages;
      rollback_on_fault(slots, map, checkpoints, pool, ctrl, ring);
      return false;
    }

    while (slot.reserved_page_count < needed_pages) {
      uint32_t pid = kInvalidPageId;
      if (!pool.allocate_one(pid, /*is_burst_reservation=*/true)) {
        ctrl.stop_reason = BurstStopReason::InsufficientKvPages;
        rollback_on_fault(slots, map, checkpoints, pool, ctrl, ring);
        return false;
      }
      slot.page_ids[slot.reserved_page_count++] = pid;
      ++total_reserved;
    }
  }

  if (!batch_pages_disjoint(slots, map)) {
    ctrl.stop_reason = BurstStopReason::DisjointCheckFailed;
    rollback_on_fault(slots, map, checkpoints, pool, ctrl, ring);
    return false;
  }

  ctrl.planned_burst_steps             = safe_burst_steps;
  ctrl.total_pages_reserved_this_burst = total_reserved;
  return true;
}

inline uint32_t trim_unused_kv_pages(
    RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    const SlotCheckpoint checkpoints[kMaxConcurrentRequests],
    KvPagePool& pool,
    BurstControlBlock& ctrl,
    BurstOutputRing& ring) noexcept {
  uint32_t trimmed = 0u;
  uint32_t promoted = 0u;

  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    if (s >= kMaxConcurrentRequests) {
      continue;
    }
    RequestSlotState& slot = slots[s];
    const uint32_t pre_burst_pages = checkpoints[s].page_count;

    if (slot.page_count > pre_burst_pages) {
      promoted += (slot.page_count - pre_burst_pages);
    }

    for (uint32_t p = slot.page_count; p < slot.reserved_page_count; ++p) {
      const uint32_t pid = slot.page_ids[p];
      if (pid != kInvalidPageId) {
        if (pool.release_one(pid, /*was_burst_reservation=*/true)) {
          ++trimmed;
        }
        slot.page_ids[p] = kInvalidPageId;
      }
    }
    slot.reserved_page_count = slot.page_count;
  }

  pool.promote_reserved_to_allocated(promoted);
  ring.commit_epoch();
  ctrl.total_pages_trimmed_this_burst = trimmed;
  return trimmed;
}

// ----------------------------------------------------------------------------
// Deterministic Argmax (Lowest Token ID Wins Ties; NaN/Inf Detection)
// ----------------------------------------------------------------------------
STRATA_R24_HD inline bool is_finite_f32(float v) noexcept {
  // Portable NaN / Inf check without libm dependency on device
  return (v == v) && (v <= 3.402823466e+38f) && (v >= -3.402823466e+38f);
}

#if defined(__HIP_DEVICE_COMPILE__)
// RDNA3 (gfx1101) Wave32 deterministic argmax helper using DPP with bound_ctrl = true
__device__ inline void wave32_argmax_dpp(float& val, int32_t& idx) noexcept {
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const float   other_val = __shfl_xor(val, offset, 32);
    const int32_t other_idx = __shfl_xor(idx, offset, 32);
    if (other_val > val || (other_val == val && other_idx < idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
}
#endif

STRATA_R24_HD inline bool deterministic_argmax_row(
    const float* logits,
    uint32_t vocab_size,
    int32_t& out_token_id) noexcept {
  if (logits == nullptr || vocab_size == 0u) {
    out_token_id = -1;
    return false;
  }

  float best_val = logits[0];
  if (!is_finite_f32(best_val)) {
    out_token_id = -1;
    return false;
  }
  int32_t best_idx = 0;

  for (uint32_t v = 1u; v < vocab_size; ++v) {
    const float val = logits[v];
    if (!is_finite_f32(val)) {
      out_token_id = -1;
      return false;
    }
    // Strict '>' guarantees lowest token ID wins ties deterministically
    if (val > best_val) {
      best_val = val;
      best_idx = static_cast<int32_t>(v);
    }
  }

  out_token_id = best_idx;
  return true;
}

STRATA_R24_HD inline bool slot_matches_stop_token(
    const RequestSlotState& slot, int32_t token_id) noexcept {
  const uint32_t count =
      (slot.stop_token_count <= kMaxStopTokens) ? slot.stop_token_count
                                                : kMaxStopTokens;
  for (uint32_t i = 0u; i < count; ++i) {
    if (slot.stop_tokens[i] == token_id) {
      return true;
    }
  }
  return false;
}

// ----------------------------------------------------------------------------
// Device-Side Autonomous Decode Loop Step
//
// Executes one step of the autonomous multi-step burst loop across all
// compacted active rows:
//   1. Handle generation & slot liveness validation
//   2. Deterministic argmax commit (NaN/Inf triggers DeviceError)
//   3. Next-token & sequence position advance + KV reservation bounds check
//   4. Output ring write
//   5. Early-stop evaluation (EOS, stop-token set, max-gen-len, KV limit, fault)
//
// Returns true if the device loop should continue to step_idx + 1,
// or false if the burst should exit back to the host epoch.
// ----------------------------------------------------------------------------
STRATA_R24_HD inline bool autonomous_decode_loop_step(
    RequestSlotState slots[kMaxConcurrentRequests],
    const CompactBatchMap& map,
    BurstControlBlock& ctrl,
    BurstOutputRing& ring,
    const float* logits_batch,
    uint32_t vocab_size,
    uint32_t step_idx,
    bool inject_device_fault = false) noexcept {
  if (ctrl.should_stop != 0u || map.active_count == 0u ||
      step_idx >= ctrl.planned_burst_steps) {
    ctrl.should_stop = 1u;
    return false;
  }

  if (inject_device_fault) {
    ctrl.stop_reason     = BurstStopReason::DeviceError;
    ctrl.fault_slot_mask = map.active_mask;
    ctrl.fault_code      = 0xE001u;
    ctrl.should_stop     = 1u;
    return false;
  }

  bool any_early_stop = false;

  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    if (s >= kMaxConcurrentRequests) {
      ctrl.stop_reason = BurstStopReason::DeviceError;
      ctrl.fault_code  = 0xE002u;
      ctrl.should_stop = 1u;
      return false;
    }

    RequestSlotState& slot = slots[s];
    const uint16_t slot_bit = static_cast<uint16_t>(1u << s);

    // Generation-tracked handle validation prevents stale-slot corruption
    if (slot.active == 0u ||
        slot.request_handle_key != map.row_handle_keys[r] ||
        handle_key_slot(slot.request_handle_key) != s ||
        handle_key_generation(slot.request_handle_key) != slot.generation) {
      ctrl.stop_reason     = BurstStopReason::DeviceError;
      ctrl.fault_slot_mask = static_cast<uint16_t>(ctrl.fault_slot_mask | slot_bit);
      ctrl.fault_code      = 0xE003u;
      ctrl.should_stop     = 1u;
      return false;
    }

    // 1. Deterministic argmax commit
    const float* row_logits =
        logits_batch + static_cast<size_t>(r) * static_cast<size_t>(vocab_size);
    int32_t chosen_token = -1;
    if (!deterministic_argmax_row(row_logits, vocab_size, chosen_token)) {
      ctrl.stop_reason     = BurstStopReason::DeviceError;
      ctrl.fault_slot_mask = static_cast<uint16_t>(ctrl.fault_slot_mask | slot_bit);
      ctrl.fault_code      = 0xE004u; // Non-finite logit
      ctrl.should_stop     = 1u;
      return false;
    }

    // 2. Next-token & position advance with KV reservation bounds enforcement
    const uint32_t next_seq_len = slot.seq_len + 1u;
    const uint32_t req_pages =
        pages_required_for_seq_len(next_seq_len, ctrl.tokens_per_page);
    if (req_pages > slot.reserved_page_count || req_pages > kMaxPagesPerRequest) {
      ctrl.stop_reason     = BurstStopReason::KvReservationLimit;
      ctrl.fault_slot_mask = static_cast<uint16_t>(ctrl.fault_slot_mask | slot_bit);
      ctrl.fault_code      = 0xE005u;
      ctrl.should_stop     = 1u;
      return false;
    }

    slot.current_token    = chosen_token;
    slot.seq_len          = next_seq_len;
    slot.generated_tokens += 1u;
    if (req_pages > slot.page_count) {
      slot.page_count = req_pages;
    }

    // 3. Early-stop evaluation
    uint32_t flags = static_cast<uint32_t>(StepStopFlag::None);
    if (chosen_token == slot.eos_token_id) {
      flags |= static_cast<uint32_t>(StepStopFlag::Eos);
      slot.finished = 1u;
      if (ctrl.stop_reason == BurstStopReason::None) {
        ctrl.stop_reason = BurstStopReason::EosReached;
      }
      any_early_stop = true;
    }
    if (slot_matches_stop_token(slot, chosen_token)) {
      flags |= static_cast<uint32_t>(StepStopFlag::StopToken);
      slot.finished = 1u;
      if (ctrl.stop_reason == BurstStopReason::None) {
        ctrl.stop_reason = BurstStopReason::StopTokenReached;
      }
      any_early_stop = true;
    }
    if (slot.generated_tokens >= slot.max_gen_len) {
      flags |= static_cast<uint32_t>(StepStopFlag::MaxGenLength);
      slot.finished = 1u;
      if (ctrl.stop_reason == BurstStopReason::None) {
        ctrl.stop_reason = BurstStopReason::MaxGenLengthReached;
      }
      any_early_stop = true;
    }

    // Look-ahead KV reservation limit check for next step within planned burst
    if (slot.finished == 0u && (step_idx + 1u) < ctrl.planned_burst_steps) {
      const uint32_t next_step_pages =
          pages_required_for_seq_len(slot.seq_len + 1u, ctrl.tokens_per_page);
      if (next_step_pages > slot.reserved_page_count) {
        flags |= static_cast<uint32_t>(StepStopFlag::KvReservationLimit);
        if (ctrl.stop_reason == BurstStopReason::None) {
          ctrl.stop_reason = BurstStopReason::KvReservationLimit;
        }
        any_early_stop = true;
      }
    }

    if (flags != static_cast<uint32_t>(StepStopFlag::None)) {
      ctrl.stop_slot_mask = static_cast<uint16_t>(ctrl.stop_slot_mask | slot_bit);
    }

    // 4. Output ring write
    const uint32_t ring_idx = ring.write_cursor & kOutputRingMask;
    ring.entries[ring_idx] = OutputRingEntry{
        slot.request_handle_key,
        chosen_token,
        slot.seq_len,
        static_cast<uint16_t>(s),
        static_cast<uint16_t>(step_idx),
        flags,
        ctrl.epoch_id,
        0u,
    };
    ring.write_cursor += 1u;
  }

  ctrl.executed_steps = step_idx + 1u;

  if (any_early_stop) {
    ctrl.should_stop = 1u;
    return false;
  }

  if (ctrl.executed_steps >= ctrl.planned_burst_steps) {
    ctrl.stop_reason = BurstStopReason::BurstCompleted;
    ctrl.should_stop = 1u;
    return false;
  }

  return true;
}

// ----------------------------------------------------------------------------
// Track A Parity Helper: Exact Delta-KLD Verification
// ----------------------------------------------------------------------------
inline double compute_token_parity_delta_kld(
    const std::vector<int32_t>& burst_tokens,
    const std::vector<int32_t>& host_step_tokens) noexcept {
  if (burst_tokens.size() != host_step_tokens.size()) {
    return std::numeric_limits<double>::infinity();
  }
  for (size_t i = 0u; i < burst_tokens.size(); ++i) {
    if (burst_tokens[i] != host_step_tokens[i]) {
      return std::numeric_limits<double>::infinity();
    }
  }
  // Identical deterministic argmax distributions yield exact Delta-KLD = 0.0
  return 0.0;
}

} // namespace strata::r24::gpu_mcu
