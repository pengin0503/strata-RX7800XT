#ifndef STRATA_COMMON_PINNED_EXTENT_RING_HPP
#define STRATA_COMMON_PINNED_EXTENT_RING_HPP

// engine/include/strata/common/pinned_extent_ring.hpp
// Shared fixed-capacity coalescing pinned-extent interval table and
// multi-bank ring-buffer slot/epoch/cursor/wraparound bookkeeping for
// asynchronous H2D pinned staging rings.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace strata::common {

// ============================================================================
// Staging Event Handle & Coalescing Pinned-Extent Table (O(log MaxExtents) Lookup, external sync)
// ============================================================================

struct StagingEventHandle {
  uint64_t id = 0ULL;
  bool recorded = false;
  bool completed = true;
};

template <typename AddrT, size_t MaxExtents = 64U>
class PinnedExtentTable {
 public:
  static_assert(std::is_unsigned_v<AddrT> && !std::is_same_v<AddrT, bool>,
                "PinnedExtentTable requires a non-bool unsigned AddrT");
  static constexpr size_t kMaxExtents = MaxExtents;

  struct Extent {
    AddrT begin = 0;
    AddrT end = 0;
  };

  void clear() noexcept { count_ = 0U; }

  size_t size() const noexcept { return count_; }

  const Extent& extent(size_t idx) const noexcept { return extents_[idx]; }

  bool register_range(AddrT begin, AddrT len) noexcept {
    if (len == 0) return false;
    if (len > std::numeric_limits<AddrT>::max() - begin) return false;
    const AddrT end = begin + len;

    // Two half-open intervals [a, b) and [c, d) overlap or touch iff a <= d && c <= b.
    size_t first = count_;
    size_t last = 0U;
    for (size_t i = 0U; i < count_; ++i) {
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
      if (removed > 0U) {
        for (size_t i = last; i < count_; ++i) {
          extents_[i - removed] = extents_[i];
        }
        count_ -= removed;
      }
      return true;
    }

    if (count_ >= MaxExtents) return false;

    size_t ins = 0U;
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
    if (len == 0 || count_ == 0U) return false;
    if (len > std::numeric_limits<AddrT>::max() - begin) return false;
    const AddrT end = begin + len;

    size_t lo = 0U;
    size_t hi = count_;
    while (lo < hi) {
      const size_t mid = lo + ((hi - lo) >> 1U);
      if (extents_[mid].begin <= begin) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    if (lo == 0U) return false;
    const Extent& cand = extents_[lo - 1U];
    return cand.begin <= begin && end <= cand.end;
  }

 private:
  std::array<Extent, MaxExtents> extents_{};
  size_t count_ = 0U;
};

// ============================================================================
// Multi-Bank Staging Ring Cursor (Bank / Slot / Epoch / Wraparound Bookkeeping)
// ============================================================================

template <uint32_t BankCount = 2U, uint32_t SlotsPerBank = 16U>
class StagingRingCursor {
 public:
  static constexpr uint32_t kBankCount = BankCount;
  static constexpr uint32_t kSlotsPerBank = SlotsPerBank;
  static constexpr uint32_t kTotalSlots = BankCount * SlotsPerBank;

  static_assert(BankCount > 0U, "StagingRingCursor requires BankCount > 0");
  static_assert(SlotsPerBank > 0U, "StagingRingCursor requires SlotsPerBank > 0");
  static_assert(static_cast<uint64_t>(BankCount) <=
                    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) /
                        static_cast<uint64_t>(SlotsPerBank),
                "StagingRingCursor BankCount * SlotsPerBank overflows uint32_t");

  void reset() noexcept {
    cur_bank_ = 0U;
    cur_slot_ = 0U;
    epoch_ = 0ULL;
    for (uint32_t b = 0U; b < BankCount; ++b) {
      bank_busy_[b] = false;
      bank_events_[b] = StagingEventHandle{};
    }
  }

  uint32_t cur_bank() const noexcept { return cur_bank_; }
  uint32_t cur_slot() const noexcept { return cur_slot_; }
  uint64_t epoch() const noexcept { return epoch_; }

  bool bank_full() const noexcept { return cur_slot_ >= SlotsPerBank; }

  bool bank_busy(uint32_t bank_idx) const noexcept {
    return bank_idx < BankCount ? bank_busy_[bank_idx] : false;
  }

  void set_bank_busy(uint32_t bank_idx, bool busy) noexcept {
    if (bank_idx < BankCount) {
      bank_busy_[bank_idx] = busy;
    }
  }

  StagingEventHandle& bank_event(uint32_t bank_idx) noexcept {
    return bank_events_[bank_idx < BankCount ? bank_idx : (BankCount - 1U)];
  }

  const StagingEventHandle& bank_event(uint32_t bank_idx) const noexcept {
    return bank_events_[bank_idx < BankCount ? bank_idx : (BankCount - 1U)];
  }

  void reset_cur_slot() noexcept { cur_slot_ = 0U; }

  uint32_t advance_slot() noexcept {
    const uint32_t slot = cur_slot_;
    if (cur_slot_ < SlotsPerBank) {
      ++cur_slot_;
    }
    return slot;
  }

  uint32_t flip_bank() noexcept {
    const uint32_t prev = cur_bank_;
    bank_busy_[prev] = true;
    cur_bank_ = (cur_bank_ + 1U) % BankCount;
    cur_slot_ = 0U;
    ++epoch_;
    return cur_bank_;
  }

  static constexpr size_t linear_slot_index(uint32_t bank_idx, uint32_t slot_idx) noexcept {
    return static_cast<size_t>(bank_idx) * static_cast<size_t>(SlotsPerBank) +
           static_cast<size_t>(slot_idx);
  }

  static constexpr size_t slot_offset_bytes(uint32_t bank_idx,
                                            uint32_t slot_idx,
                                            size_t slot_capacity_bytes) noexcept {
    return linear_slot_index(bank_idx, slot_idx) * slot_capacity_bytes;
  }

 private:
  std::array<StagingEventHandle, BankCount> bank_events_{};
  std::array<bool, BankCount> bank_busy_{};
  uint32_t cur_bank_ = 0U;
  uint32_t cur_slot_ = 0U;
  uint64_t epoch_ = 0ULL;
};

}  // namespace strata::common

#endif  // STRATA_COMMON_PINNED_EXTENT_RING_HPP
