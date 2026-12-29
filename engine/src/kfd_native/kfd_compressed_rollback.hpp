#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Glimmer port 44 (host-side guard/planner only, default OFF):
// one-time qualification of the last 64 FP16 Global KV rows across a
// compression-boundary edit. Design:
// docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p44
//
// KERNEL PART REMAINING (not implemented here): before prepare_store evicts
// the next 64-row cold block, copy 64x13x1024 = 851,968 B (832 KiB) on the
// same compute queue, drain all queues, and restore the retained rows before
// reusing them. No code in this slice arms a snapshot, so enabling the flag
// is behavior-identical to OFF until that device-side work lands.
// Never run untestable kernel code from the host-only slice.

#include "kfd_global_kv_2bit.hpp"
#include "kfd_serve_prefix.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::kfd {

// Descriptor of the single retained FP16 window at a compression boundary.
// The 832 KiB payload itself is owned by the (not yet implemented) VRAM copy.
struct CompressedRollbackSnapshot {
    using Layout = kv2bit::GlobalKvPool2BitLayout;
    static constexpr size_t kMaxRows = Layout::Config::kGroupSize; // 64

    size_t saved_end{0};          // absolute end of the retained FP16 rows
    size_t valid_rows{0};         // [0, 64] valid rows ending at saved_end
    size_t physical_end{0};       // physical KV write tail at save
    uint32_t blocks_at_save{0};   // evicted_blocks immediately before the last eviction
    uint64_t owner{0};            // series / model / codec / ring-generation identity
    uint64_t cache_generation{0}; // prefix_cache.cache_generation at save
    bool armed{false};            // set ONLY after the ordered VRAM copy completes

    [[nodiscard]] constexpr size_t window_start() const noexcept {
        const size_t rows = std::min(valid_rows, kMaxRows);
        return saved_end > rows ? saved_end - rows : 0;
    }
};

enum class RollbackStatus : uint8_t {
    NotArmed = 0,
    OwnerMismatch,
    GenerationMismatch,
    OutsideCompressedRange,
    WriteTailMismatch,
    BlocksMismatch,
    EditOutOfWindow,
    Eligible,
};

struct RollbackCheck {
    RollbackStatus status{RollbackStatus::NotArmed};
    size_t edit_rows{0};
    size_t keep{0};
};

// Pure qualification guard. `lcp` is the longest common prefix of the cached
// IDs and the new prompt; `keep = lcp` is the first recomputed token.
// Both `keep` and `keep + 1` must require exactly `blocks_at_save`, the cold
// block count immediately before the last eviction (design doc section 44).
[[nodiscard]] constexpr RollbackCheck check_compressed_rollback(
        const CompressedRollbackSnapshot& snap, size_t cache_end, size_t lcp,
        uint32_t current_blocks, uint64_t cache_generation, uint64_t owner) noexcept {
    using Layout = CompressedRollbackSnapshot::Layout;
    RollbackCheck out{};
    if (!snap.armed) return out; // status = NotArmed
    if (owner != snap.owner) {
        out.status = RollbackStatus::OwnerMismatch;
        return out;
    }
    if (cache_generation != snap.cache_generation) {
        out.status = RollbackStatus::GenerationMismatch;
        return out;
    }
    if (cache_end <= Layout::kHot || cache_end > Layout::Config::kMaxCtx ||
        snap.saved_end <= Layout::kHot || snap.saved_end > cache_end ||
        snap.saved_end > Layout::Config::kMaxCtx ||
        snap.valid_rows == 0 || snap.valid_rows > CompressedRollbackSnapshot::kMaxRows) {
        out.status = RollbackStatus::OutsideCompressedRange;
        return out;
    }
    if (snap.physical_end != cache_end) {
        out.status = RollbackStatus::WriteTailMismatch;
        return out;
    }
    const auto saved_end32 = static_cast<uint32_t>(snap.saved_end);
    const auto cache_end32 = static_cast<uint32_t>(cache_end);
    const auto saved_blocks = Layout::blocks_for(saved_end32);
    if (saved_blocks == 0 || snap.blocks_at_save + 1u != saved_blocks ||
        current_blocks != saved_blocks ||
        current_blocks != Layout::blocks_for(cache_end32)) {
        out.status = RollbackStatus::BlocksMismatch;
        return out;
    }
    if (lcp >= snap.saved_end) {
        out.status = RollbackStatus::EditOutOfWindow;
        return out;
    }
    out.edit_rows = snap.saved_end - lcp;
    out.keep = lcp;
    if (out.edit_rows > snap.valid_rows || lcp < snap.window_start() ||
        Layout::blocks_for(static_cast<uint32_t>(lcp)) != snap.blocks_at_save ||
        Layout::blocks_for(static_cast<uint32_t>(lcp + 1u)) != snap.blocks_at_save) {
        out.status = RollbackStatus::EditOutOfWindow;
        return out;
    }
    out.status = RollbackStatus::Eligible;
    return out;
}

// Host-side planner/guard wrapping LiveSwaReuse::plan.
// OFF (enabled == false) is bit-identical to the pre-port44 decision.
// ON with an unarmed snapshot (always true in this slice) is also identical.
class CompressedRollbackState {
public:
    CompressedRollbackSnapshot snapshot{};
    bool enabled{false};

    [[nodiscard]] glimmer::serve_prefix::PrefixReuseDecision plan(
            const LiveSwaReuse& live, const glimmer::serve_prefix::PrefixKvCacheState& cache,
            const std::vector<int32_t>& prompt, std::optional<uint32_t> evicted_blocks,
            uint64_t owner = 0) const noexcept {
        auto d = live.plan(cache, prompt, evicted_blocks);
        if (!enabled || prompt.empty() || !cache.has_q8_global_kv || !evicted_blocks ||
            !live.tracked || live.generation != cache.cache_generation ||
            cache.swa_window <= 0 ||
            live.target_capacity <= static_cast<size_t>(cache.swa_window) ||
            live.draft_capacity < live.draft_window) return d;

        const auto chk = check_compressed_rollback(snapshot, cache.cached_tokens.size(),
                                                   d.lcp, *evicted_blocks,
                                                   cache.cache_generation, owner);
        if (chk.status != RollbackStatus::Eligible) return d;

        // Do not admit a rollback candidate unless the live SWA and Draft
        // rings still retain the restored prefix (same guard as LiveSwaReuse).
        const size_t keep = std::min(d.lcp, prompt.size() - 1u);
        if (!keep || keep != chk.keep ||
            live.target_first > LiveSwaReuse::first(keep, cache.swa_window) ||
            (live.draft_window &&
             live.draft_first > LiveSwaReuse::first(prompt.size(), live.draft_window))) return d;

        // KERNEL PART REMAINING: restore the 64 retained FP16 rows on the same
        // CQ and invalidate the last cold block + associated index before
        // committing this candidate to run_generation().
        d.reuse_len = keep;
        d.prefill_len = prompt.size() - keep;
        d.hit = true;
        d.invalidated_by_swa_wrap = false;
        d.reason = "compressed_rollback_candidate";
        return d;
    }
};

} // namespace strata::kfd
