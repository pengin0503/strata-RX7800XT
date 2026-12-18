#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>

namespace strata::nemochonk {

// Lazy double-buffered pinned host staging ring for NemoChonk-95B adaptive PCIe expert swaps.
// Ported from KurrynDev13/Basalt-Ada#71 ("serve/tiers: stage pageable adaptive swaps through
// pinned host buffers") to prevent WDDM/ROCm pageable H2D DMA sync stalls and deadlocks.

inline constexpr uint32_t kStagingBankCount = 2U;
inline constexpr uint32_t kStagingSlotsPerBank = 16U;
inline constexpr uint32_t kStagingTotalSlots = kStagingBankCount * kStagingSlotsPerBank;

// Default packed size of one NemoChonk-Nano routed expert in MXFP4 (64B aligned, ~2.56 MiB).
inline constexpr uint64_t kDefaultStagingSlotBytes = 2681216ULL;

// Fixed upper bound on coalesced pinned extents for strict O(1) worst-case range lookups.
inline constexpr size_t kMaxPinnedExtents = 64U;

struct StagingEventHandle {
  uint64_t id = 0;
  bool recorded = false;
  bool completed = true;
};

struct PinnedStagingConfig {
  size_t slot_capacity_bytes = static_cast<size_t>(kDefaultStagingSlotBytes);
};

// Hardware/runtime backend callbacks. Any null callback falls back to a built-in pure-C++
// host implementation so the ring works identically under ROCm/HIP and standalone unit tests.
struct PinnedStagingBackendOps {
  void* user_ctx = nullptr;

  void* (*alloc_pinned)(void* ctx, size_t bytes) = nullptr;
  void (*free_pinned)(void* ctx, void* ptr, size_t bytes) = nullptr;

  bool (*submit_async_h2d)(void* ctx,
                           void* dst,
                           const void* src,
                           size_t bytes,
                           uint32_t bank_idx,
                           bool is_staged) = nullptr;

  bool (*copy_sync_h2d)(void* ctx, void* dst, const void* src, size_t bytes) = nullptr;

  bool (*record_bank_event)(void* ctx, uint32_t bank_idx, StagingEventHandle& ev) = nullptr;
  bool (*sync_bank_event)(void* ctx, uint32_t bank_idx, StagingEventHandle& ev) = nullptr;
  void (*destroy_bank_event)(void* ctx, uint32_t bank_idx, StagingEventHandle& ev) = nullptr;
};

struct SwapTransferRequest {
  void* dst_device = nullptr;
  const void* src_host = nullptr;
  uint64_t src_offset = 0;
  size_t bytes = 0;
  uint32_t expert_id = 0;
  bool use_offset_check = false;
};

struct SwapRoundResult {
  uint32_t total_requests = 0;
  uint32_t direct_pinned_dma = 0;
  uint32_t staged_pinned_dma = 0;
  uint32_t sync_fallback_copies = 0;
  uint32_t oversized_fallbacks = 0;
  uint32_t alloc_fail_fallbacks = 0;
  uint32_t drain_sync_copies = 0;
  uint32_t deferred_enqueued = 0;
  uint32_t invalid_skipped = 0;
  uint32_t bank_flips = 0;
  uint32_t bank_waits = 0;
  bool any_evict_pageable = false;
  bool staging_allocated_this_round = false;
};

struct PinnedStagingStats {
  uint64_t total_rounds = 0;
  uint64_t all_pinned_rounds = 0;
  uint64_t pageable_rounds = 0;
  uint64_t drain_rounds = 0;

  uint64_t direct_pinned_dma_count = 0;
  uint64_t direct_pinned_dma_bytes = 0;
  uint64_t staged_pinned_dma_count = 0;
  uint64_t staged_pinned_dma_bytes = 0;

  uint64_t sync_fallback_count = 0;
  uint64_t sync_fallback_bytes = 0;
  uint64_t oversized_fallback_count = 0;
  uint64_t alloc_fail_fallback_count = 0;
  uint64_t drain_sync_count = 0;

  uint64_t deferred_enqueued_count = 0;
  uint64_t bank_flips = 0;
  uint64_t bank_waits = 0;

  uint64_t staging_alloc_attempts = 0;
  uint64_t staging_alloc_failures = 0;
  size_t staging_bytes_allocated = 0;
};

// Fixed-capacity coalescing interval table providing strict O(1) worst-case containment checks
// (at most log2(kMaxPinnedExtents) = 6 comparisons) with zero heap allocations and zero driver
// pointer-attribute queries.
template <typename AddrT>
class PinnedExtentTable {
 public:
  struct Extent {
    AddrT begin = 0;
    AddrT end = 0;
  };

  void clear() noexcept { count_ = 0; }

  size_t size() const noexcept { return count_; }

  const Extent& extent(size_t idx) const noexcept { return extents_[idx]; }

  bool register_range(AddrT begin, AddrT len) noexcept {
    if (len == 0) return false;
    if (len > std::numeric_limits<AddrT>::max() - begin) return false;
    const AddrT end = begin + len;

    // Identify all existing extents that overlap or are adjacent to [begin, end).
    // Two half-open intervals [a, b) and [c, d) overlap or touch iff a <= d && c <= b.
    size_t first = count_;
    size_t last = 0;
    for (size_t i = 0; i < count_; ++i) {
      if (extents_[i].begin <= end && begin <= extents_[i].end) {
        if (first == count_) first = i;
        last = i + 1U;
      }
    }

    if (first < last) {
      const AddrT merged_begin = std::min(begin, extents_[first].begin);
      const AddrT merged_end = std::max(end, extents_[last - 1U].end);
      extents_[first] = Extent{merged_begin, merged_end};
      const size_t removed = (last - first) - 1U;
      if (removed > 0) {
        for (size_t i = last; i < count_; ++i) {
          extents_[i - removed] = extents_[i];
        }
        count_ -= removed;
      }
      return true;
    }

    if (count_ >= kMaxPinnedExtents) return false;

    size_t ins = 0;
    while (ins < count_ && extents_[ins].begin < begin) {
      ++ins;
    }
    for (size_t i = count_; i > ins; --i) {
      extents_[i] = extents_[i - 1U];
    }
    extents_[ins] = Extent{begin, end};
    ++count_;
    return true;
  }

  bool contains(AddrT begin, AddrT len) const noexcept {
    if (len == 0 || count_ == 0) return false;
    if (len > std::numeric_limits<AddrT>::max() - begin) return false;
    const AddrT end = begin + len;

    // Binary search for the last coalesced extent with extent.begin <= begin.
    size_t lo = 0;
    size_t hi = count_;
    while (lo < hi) {
      const size_t mid = lo + ((hi - lo) >> 1U);
      if (extents_[mid].begin <= begin) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    if (lo == 0) return false;
    const Extent& cand = extents_[lo - 1U];
    return cand.begin <= begin && end <= cand.end;
  }

 private:
  std::array<Extent, kMaxPinnedExtents> extents_{};
  size_t count_ = 0;
};

// Lazy double-buffered 2x16 pinned host staging ring with O(1) pinned-extent tracking.
class PinnedStagingRing {
 public:
  explicit PinnedStagingRing(const PinnedStagingConfig& cfg = PinnedStagingConfig{},
                             const PinnedStagingBackendOps& ops = PinnedStagingBackendOps{}) noexcept
      : slot_capacity_bytes_(cfg.slot_capacity_bytes), ops_(ops) {}

  ~PinnedStagingRing() noexcept { release(); }

  PinnedStagingRing(const PinnedStagingRing&) = delete;
  PinnedStagingRing& operator=(const PinnedStagingRing&) = delete;
  PinnedStagingRing(PinnedStagingRing&&) = delete;
  PinnedStagingRing& operator=(PinnedStagingRing&&) = delete;

  // Register a pinned host weight-file offset extent [offset, offset + len).
  bool register_pinned_offset_extent(uint64_t offset, uint64_t len) noexcept {
    return offset_extents_.register_range(offset, len);
  }

  // Register a pinned spare host pointer extent [ptr, ptr + len).
  bool register_pinned_spare_extent(const void* ptr, size_t len) noexcept {
    if (ptr == nullptr || len == 0) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    return spare_extents_.register_range(addr, static_cast<uintptr_t>(len));
  }

  void clear_pinned_extents() noexcept {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    offset_extents_.clear();
    spare_extents_.clear();
  }

  // Pure-C++ O(1) range check across registered pinned offset extents.
  bool offset_pinned(uint64_t offset, uint64_t len) const noexcept {
    return offset_extents_.contains(offset, len);
  }

  // Pure-C++ O(1) range check across registered pinned spare host pointer extents.
  bool spare_pinned(const void* ptr, size_t len) const noexcept {
    if (ptr == nullptr || len == 0) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    return spare_extents_.contains(addr, static_cast<uintptr_t>(len));
  }

  bool is_transfer_pinned(const SwapTransferRequest& req) const noexcept {
    if (req.bytes == 0 || req.src_host == nullptr) return false;
    if (req.use_offset_check) {
      if (offset_pinned(req.src_offset, static_cast<uint64_t>(req.bytes))) {
        return true;
      }
    }
    return spare_pinned(req.src_host, req.bytes);
  }

  size_t offset_extent_count() const noexcept { return offset_extents_.size(); }
  size_t spare_extent_count() const noexcept { return spare_extents_.size(); }

  size_t slot_capacity_bytes() const noexcept { return slot_capacity_bytes_; }
  size_t staging_bytes_allocated() const noexcept { return adapt_stage_bytes_; }
  bool is_staging_allocated() const noexcept { return adapt_stage_ != nullptr; }
  uint32_t active_bank() const noexcept { return cur_bank_; }

  bool bank_busy(uint32_t bank_idx) const noexcept {
    if (bank_idx >= kStagingBankCount) return false;
    return adapt_stage_busy_[bank_idx];
  }

  const StagingEventHandle& bank_event(uint32_t bank_idx) const noexcept {
    return adapt_stage_ev_[bank_idx < kStagingBankCount ? bank_idx : 0U];
  }

  const PinnedStagingStats& stats() const noexcept { return stats_; }

  // Synchronizes any in-flight staging banks so all staged H2D transfers have completed.
  void drain_banks() noexcept {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    for (uint32_t b = 0; b < kStagingBankCount; ++b) {
      if (adapt_stage_busy_[b]) {
        sync_bank(b);
      }
    }
    cur_slot_in_bank_ = 0;
  }

  // Executes an adaptive expert swap round:
  //   - defer_copies == false (drain path): drains in-flight banks and copies synchronously on
  //     the calling thread without allocating staging buffers or enqueueing deferred transfers.
  //   - !any_evict_pageable (all-pinned round): allocates ZERO staging buffers and submits
  //     zero-copy direct pinned async H2D DMA.
  //   - any_evict_pageable (partly/all-pageable round): lazily allocates the 2x16 pinned
  //     staging ring, stages pageable payloads via std::memcpy, and submits async pinned H2D.
  //     Allocation failures or oversized payloads fall back cleanly to synchronous copies and
  //     are excluded from deferred queues.
  SwapRoundResult execute_swap_round(const SwapTransferRequest* reqs,
                                     size_t count,
                                     bool defer_copies = true) noexcept {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    SwapRoundResult res{};
    ++stats_.total_rounds;

    if (reqs == nullptr || count == 0) {
      if (!defer_copies) {
        drain_banks();
        ++stats_.drain_rounds;
      } else {
        ++stats_.all_pinned_rounds;
      }
      return res;
    }

    // Step 1: Scan round to determine whether any valid transfer originates from pageable memory.
    bool any_evict_pageable = false;
    for (size_t i = 0; i < count; ++i) {
      const SwapTransferRequest& req = reqs[i];
      if (!is_valid_request(req)) continue;
      if (!is_transfer_pinned(req)) {
        any_evict_pageable = true;
        break;
      }
    }
    res.any_evict_pageable = any_evict_pageable;

    // Step 2: Drain path (defer_copies == false) -> sync existing banks and copy synchronously.
    if (!defer_copies) {
      ++stats_.drain_rounds;
      drain_banks();
      for (size_t i = 0; i < count; ++i) {
        const SwapTransferRequest& req = reqs[i];
        ++res.total_requests;
        if (!is_valid_request(req)) {
          ++res.invalid_skipped;
          continue;
        }
        if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
          ++res.sync_fallback_copies;
          ++res.drain_sync_copies;
          ++stats_.sync_fallback_count;
          ++stats_.drain_sync_count;
          stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          ++res.invalid_skipped;
        }
      }
      return res;
    }

    // Step 3: All-pinned round -> zero staging allocation, direct pinned async DMA fast path.
    if (!any_evict_pageable) {
      ++stats_.all_pinned_rounds;
      for (size_t i = 0; i < count; ++i) {
        const SwapTransferRequest& req = reqs[i];
        ++res.total_requests;
        if (!is_valid_request(req)) {
          ++res.invalid_skipped;
          continue;
        }
        if (invoke_submit_async(req.dst_device, req.src_host, req.bytes, 0U, false)) {
          ++res.direct_pinned_dma;
          ++res.deferred_enqueued;
          ++stats_.direct_pinned_dma_count;
          ++stats_.deferred_enqueued_count;
          stats_.direct_pinned_dma_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          // Async submission failure falls back to sync and is excluded from deferred queue.
          if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
            ++res.sync_fallback_copies;
            ++stats_.sync_fallback_count;
            stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
          } else {
            ++res.invalid_skipped;
          }
        }
      }
      return res;
    }

    // Step 4: Partly/all-pageable round -> lazy 2x16 pinned staging ring allocation.
    ++stats_.pageable_rounds;
    const bool was_allocated = (adapt_stage_ != nullptr);
    const bool ring_ready = ensure_staging_allocated();
    if (!was_allocated && ring_ready) {
      res.staging_allocated_this_round = true;
    }

    for (size_t i = 0; i < count; ++i) {
      const SwapTransferRequest& req = reqs[i];
      ++res.total_requests;
      if (!is_valid_request(req)) {
        ++res.invalid_skipped;
        continue;
      }

      // Pinned transfers inside a mixed round still take the zero-copy direct DMA fast path.
      if (is_transfer_pinned(req)) {
        if (invoke_submit_async(req.dst_device, req.src_host, req.bytes, 0U, false)) {
          ++res.direct_pinned_dma;
          ++res.deferred_enqueued;
          ++stats_.direct_pinned_dma_count;
          ++stats_.deferred_enqueued_count;
          stats_.direct_pinned_dma_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
            ++res.sync_fallback_copies;
            ++stats_.sync_fallback_count;
            stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
          } else {
            ++res.invalid_skipped;
          }
        }
        continue;
      }

      // Pageable transfer: check oversized payload first, then staging allocation availability.
      if (req.bytes > slot_capacity_bytes_) {
        if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
          ++res.sync_fallback_copies;
          ++res.oversized_fallbacks;
          ++stats_.sync_fallback_count;
          ++stats_.oversized_fallback_count;
          stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          ++res.invalid_skipped;
        }
        continue;
      }

      if (!ring_ready || adapt_stage_ == nullptr) {
        if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
          ++res.sync_fallback_copies;
          ++res.alloc_fail_fallbacks;
          ++stats_.sync_fallback_count;
          ++stats_.alloc_fail_fallback_count;
          stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          ++res.invalid_skipped;
        }
        continue;
      }

      // Before writing into slot 0 of cur_bank_, wait if that bank is still in flight.
      if (cur_slot_in_bank_ == 0U && adapt_stage_busy_[cur_bank_]) {
        if (!sync_bank(cur_bank_)) {
          if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
            ++res.sync_fallback_copies;
            ++stats_.sync_fallback_count;
            stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
          } else {
            ++res.invalid_skipped;
          }
          continue;
        }
        ++res.bank_waits;
      }

      uint8_t* slot_ptr = staging_slot_ptr(cur_bank_, cur_slot_in_bank_);
      std::memcpy(slot_ptr, req.src_host, req.bytes);

      if (invoke_submit_async(req.dst_device, slot_ptr, req.bytes, cur_bank_, true)) {
        ++res.staged_pinned_dma;
        ++res.deferred_enqueued;
        ++stats_.staged_pinned_dma_count;
        ++stats_.deferred_enqueued_count;
        stats_.staged_pinned_dma_bytes += static_cast<uint64_t>(req.bytes);

        ++cur_slot_in_bank_;
        if (cur_slot_in_bank_ == kStagingSlotsPerBank) {
          seal_and_flip_bank(res);
        }
      } else {
        // Submission failure: fall back to sync and exclude from deferred queue.
        if (invoke_copy_sync(req.dst_device, req.src_host, req.bytes)) {
          ++res.sync_fallback_copies;
          ++stats_.sync_fallback_count;
          stats_.sync_fallback_bytes += static_cast<uint64_t>(req.bytes);
        } else {
          ++res.invalid_skipped;
        }
      }
    }

    // Seal any partially filled bank at round end so the next round can overlap on the other bank.
    if (cur_slot_in_bank_ > 0U) {
      seal_and_flip_bank(res);
    }

    return res;
  }

  // Clean RAII release of all staging banks and event handles. Safe to call multiple times.
  void release() noexcept {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    drain_banks();
    for (uint32_t b = 0; b < kStagingBankCount; ++b) {
      if (adapt_stage_ev_[b].recorded || adapt_stage_ev_[b].id != 0) {
        invoke_destroy_event(b, adapt_stage_ev_[b]);
      }
      adapt_stage_ev_[b] = StagingEventHandle{};
      adapt_stage_busy_[b] = false;
    }
    if (adapt_stage_ != nullptr) {
      invoke_free_pinned(adapt_stage_, adapt_stage_bytes_);
      adapt_stage_ = nullptr;
      adapt_stage_bytes_ = 0;
      adapt_stage_from_driver_ = false;
      stats_.staging_bytes_allocated = 0;
    }
    cur_bank_ = 0;
    cur_slot_in_bank_ = 0;
  }

 private:
  static bool is_valid_request(const SwapTransferRequest& req) noexcept {
    return req.dst_device != nullptr && req.src_host != nullptr && req.bytes > 0;
  }

  bool ensure_staging_allocated() noexcept {
    if (adapt_stage_ != nullptr) return true;
    if (slot_capacity_bytes_ == 0) {
      ++stats_.staging_alloc_attempts;
      ++stats_.staging_alloc_failures;
      return false;
    }
    if (slot_capacity_bytes_ > std::numeric_limits<size_t>::max() / kStagingTotalSlots) {
      ++stats_.staging_alloc_attempts;
      ++stats_.staging_alloc_failures;
      return false;
    }
    if ((ops_.alloc_pinned != nullptr) != (ops_.free_pinned != nullptr)) {
      ++stats_.staging_alloc_attempts;
      ++stats_.staging_alloc_failures;
      return false;
    }
    const size_t total_bytes = slot_capacity_bytes_ * static_cast<size_t>(kStagingTotalSlots);
    ++stats_.staging_alloc_attempts;
    const bool use_driver = (ops_.alloc_pinned != nullptr);
    void* mem = invoke_alloc_pinned(total_bytes);
    if (mem == nullptr) {
      ++stats_.staging_alloc_failures;
      return false;
    }
    adapt_stage_ = mem;
    adapt_stage_bytes_ = total_bytes;
    adapt_stage_from_driver_ = use_driver;
    stats_.staging_bytes_allocated = total_bytes;
    return true;
  }

  uint8_t* staging_slot_ptr(uint32_t bank_idx, uint32_t slot_idx) const noexcept {
    const size_t linear_slot =
        static_cast<size_t>(bank_idx) * static_cast<size_t>(kStagingSlotsPerBank) +
        static_cast<size_t>(slot_idx);
    return static_cast<uint8_t*>(adapt_stage_) + (linear_slot * slot_capacity_bytes_);
  }

  bool seal_and_flip_bank(SwapRoundResult& res) noexcept {
    const bool ok = invoke_record_event(cur_bank_, adapt_stage_ev_[cur_bank_]);
    adapt_stage_busy_[cur_bank_] = true;
    cur_bank_ = (cur_bank_ + 1U) % kStagingBankCount;
    cur_slot_in_bank_ = 0U;
    ++res.bank_flips;
    ++stats_.bank_flips;
    return ok;
  }

  bool sync_bank(uint32_t bank_idx) noexcept {
    if (!invoke_sync_event(bank_idx, adapt_stage_ev_[bank_idx])) {
      return false;
    }
    adapt_stage_busy_[bank_idx] = false;
    ++stats_.bank_waits;
    return true;
  }

  void* invoke_alloc_pinned(size_t bytes) noexcept {
    if (ops_.alloc_pinned != nullptr) {
      return ops_.alloc_pinned(ops_.user_ctx, bytes);
    }
    return ::operator new(bytes, std::align_val_t{64}, std::nothrow);
  }

  void invoke_free_pinned(void* ptr, size_t bytes) noexcept {
    if (adapt_stage_from_driver_ && ops_.free_pinned != nullptr) {
      ops_.free_pinned(ops_.user_ctx, ptr, bytes);
      return;
    }
    ::operator delete(ptr, std::align_val_t{64});
  }

  bool invoke_submit_async(void* dst,
                           const void* src,
                           size_t bytes,
                           uint32_t bank_idx,
                           bool is_staged) noexcept {
    if (ops_.submit_async_h2d != nullptr) {
      return ops_.submit_async_h2d(ops_.user_ctx, dst, src, bytes, bank_idx, is_staged);
    }
    std::memcpy(dst, src, bytes);
    return true;
  }

  bool invoke_copy_sync(void* dst, const void* src, size_t bytes) noexcept {
    if (ops_.copy_sync_h2d != nullptr) {
      return ops_.copy_sync_h2d(ops_.user_ctx, dst, src, bytes);
    }
    std::memcpy(dst, src, bytes);
    return true;
  }

  bool invoke_record_event(uint32_t bank_idx, StagingEventHandle& ev) noexcept {
    if (ops_.record_bank_event != nullptr) {
      return ops_.record_bank_event(ops_.user_ctx, bank_idx, ev);
    }
    ++ev.id;
    ev.recorded = true;
    ev.completed = false;
    return true;
  }

  bool invoke_sync_event(uint32_t bank_idx, StagingEventHandle& ev) noexcept {
    if (ops_.sync_bank_event != nullptr) {
      return ops_.sync_bank_event(ops_.user_ctx, bank_idx, ev);
    }
    ev.completed = true;
    return true;
  }

  void invoke_destroy_event(uint32_t bank_idx, StagingEventHandle& ev) noexcept {
    if (ops_.destroy_bank_event != nullptr) {
      ops_.destroy_bank_event(ops_.user_ctx, bank_idx, ev);
      return;
    }
    ev = StagingEventHandle{};
  }

  PinnedExtentTable<uint64_t> offset_extents_{};
  PinnedExtentTable<uintptr_t> spare_extents_{};

  size_t slot_capacity_bytes_ = static_cast<size_t>(kDefaultStagingSlotBytes);
  PinnedStagingBackendOps ops_{};

  // Lazy double-buffered 2x16 pinned host staging ring state.
  mutable std::recursive_mutex mu_{};
  void* adapt_stage_ = nullptr;
  size_t adapt_stage_bytes_ = 0;
  bool adapt_stage_from_driver_ = false;
  std::array<StagingEventHandle, kStagingBankCount> adapt_stage_ev_{};
  std::array<bool, kStagingBankCount> adapt_stage_busy_{false, false};

  uint32_t cur_bank_ = 0;
  uint32_t cur_slot_in_bank_ = 0;
  PinnedStagingStats stats_{};
};

}  // namespace strata::nemochonk
