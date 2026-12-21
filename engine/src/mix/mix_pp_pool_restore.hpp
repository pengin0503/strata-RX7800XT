// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// Track 1: Port of Strata 0.2.36.1 [pp-pool] staging slot tracking & safe restore
// on reset/stop (#10519).
// Upstream reference: Niko1221/Strata commit 04fead52f0d02db8fd803fd8061823343f2bc03d
// Target: pengin0503/strata-RX7800XT (Linux RX 7800 XT gfx1101)
//
// Header-only C++20 tracker with zero heap allocations on the hot path when
// pre-sized via constructor or reserve().
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::mix {

struct DirtyStagingSlot {
    int layer = 0;
    int slot_idx = 0;
    int original_expert_id = -1;
};

enum class RestoreReason : std::uint8_t {
    NormalCompletion = 0,
    Reset = 1,
    CancelStopped = 2,
    PrefillOnlyMaxTokensZero = 3,
};

// Tracks every borrowed [pp-pool] staging slot write (layer, slot_idx,
// original_expert_id) during fetch_prefill_readahead / prefill staging.
//
// Invariants:
//   1. Unique keys: each (layer, slot_idx) appears at most once in dirty_.
//   2. First-write wins: repeated overwrites to the same (layer, slot_idx)
//      preserve the original pre-prefill expert ID.
//   3. Bounded capacity: dirty_.size() <= capacity_ at all times; once
//      reserved, note_staging_write() performs zero heap allocations.
//   4. Idempotent restore: pp_end_restore() invokes the restore callback once
//      per dirty slot and clears dirty_ (preserving reserved storage), so a
//      subsequent pp_end_restore() call is a no-op returning 0.
class PpPoolStagingRestoreTracker {
public:
    explicit PpPoolStagingRestoreTracker(std::size_t capacity = 0)
        : capacity_(capacity) {
        if (capacity_ > 0) {
            dirty_.reserve(capacity_);
        }
    }

    // Pre-allocates storage for up to `capacity` unique dirty staging slots.
    // Call during engine initialization / before the prefill hot path.
    // If shrinking below the currently tracked dirty count, capacity is
    // clamped to dirty_.size() so active restore entries are never lost.
    void reserve(std::size_t capacity) {
        capacity_ = (capacity < dirty_.size()) ? dirty_.size() : capacity;
        dirty_.reserve(capacity_);
    }

    // Records a borrowed [pp-pool] staging slot write before overwriting the
    // slot contents. Deduplicates repeated writes to the same (layer, slot_idx)
    // while keeping the ORIGINAL expert ID.
    //
    // Returns true if the slot is tracked (newly inserted or already present),
    // or false if indices are negative or the bounded capacity is exhausted.
    bool note_staging_write(int layer, int slot_idx, int original_expert_id) noexcept {
        if (layer < 0 || slot_idx < 0) {
            return false;
        }
        if (slot_idx + 1 > stg_used_hi_) {
            stg_used_hi_ = slot_idx + 1;
        }
        for (const DirtyStagingSlot& entry : dirty_) {
            if (entry.layer == layer && entry.slot_idx == slot_idx) {
                // Preserve the ORIGINAL expert ID recorded before first overwrite.
                return true;
            }
        }
        if (dirty_.size() >= capacity_) {
            ++overflow_count_;
            return false;
        }
        dirty_.push_back(DirtyStagingSlot{layer, slot_idx, original_expert_id});
        return true;
    }

    // Restores all overwritten staging slots by invoking:
    //   restore_fn(int layer, int slot_idx, int original_expert_id)
    // on normal completion, reset, cancel (stopped), or prefill-only
    // (max_tokens=0) requests, then clears the ledger without releasing
    // reserved capacity. Idempotent if called multiple times.
    //
    // Returns the number of slots restored by this call.
    template <typename Callback>
    std::size_t pp_end_restore(
        Callback&& restore_fn,
        RestoreReason reason = RestoreReason::NormalCompletion
    ) {
        const std::size_t count = dirty_.size();
        last_restore_reason_ = reason;
        if (count == 0) {
            stg_used_hi_ = 0;
            return 0;
        }
        for (const DirtyStagingSlot& entry : dirty_) {
            restore_fn(entry.layer, entry.slot_idx, entry.original_expert_id);
        }
        dirty_.clear();
        stg_used_hi_ = 0;
        total_restores_ += count;
        return count;
    }

    [[nodiscard]] std::size_t dirty_count() const noexcept { return dirty_.size(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t reserved_capacity() const noexcept { return dirty_.capacity(); }
    [[nodiscard]] std::size_t overflow_count() const noexcept { return overflow_count_; }
    [[nodiscard]] int stg_used_hi() const noexcept { return stg_used_hi_; }
    [[nodiscard]] std::size_t total_restores() const noexcept { return total_restores_; }
    [[nodiscard]] RestoreReason last_restore_reason() const noexcept { return last_restore_reason_; }
    [[nodiscard]] bool has_dirty() const noexcept { return !dirty_.empty(); }
    [[nodiscard]] const std::vector<DirtyStagingSlot>& dirty_slots() const noexcept { return dirty_; }

    void reset_stats() noexcept {
        overflow_count_ = 0;
        total_restores_ = 0;
    }

private:
    std::size_t capacity_ = 0;
    int stg_used_hi_ = 0;
    std::size_t overflow_count_ = 0;
    std::size_t total_restores_ = 0;
    RestoreReason last_restore_reason_ = RestoreReason::NormalCompletion;
    std::vector<DirtyStagingSlot> dirty_;
};

}  // namespace strata::mix
