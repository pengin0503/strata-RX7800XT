#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT

#include "../glimmer/glimmer_serve_prefix_reuse.hpp"
#include "kfd_global_kv_2bit.hpp"
#include <optional>

namespace strata::kfd {

// KFD row prefill reserves more physical slots than the attention window.
// Track the oldest guaranteed live position in each ring, including writes
// from earlier turns that extended beyond the current (edited) history.
struct LiveSwaReuse {
    using Cache = glimmer::serve_prefix::PrefixKvCacheState;
    size_t target_capacity, draft_window, draft_capacity;
    size_t target_first{}, draft_first{};
    uint64_t generation{};
    bool tracked{};
    bool exact_target_start{}; // opt-in: first query counts itself in the causal window

    static constexpr size_t first(size_t end, size_t width) noexcept {
        return end > width ? end - width : 0;
    }

    void record(const Cache& cache, size_t reused, size_t prompt_end,
                size_t prefill_store_end) noexcept {
        const auto end = cache.cached_tokens.size();
        tracked = end >= prompt_end && prompt_end != 0;
        generation = cache.cache_generation;
        if (!reused) target_first = draft_first = 0;
        // Padded target rows can evict live history even without decoding.
        target_first = std::max(target_first, first(std::max(end, prefill_store_end), target_capacity));
        if (draft_window) {
            // Prompt projection skips expired blocks. Only committed answer
            // rows enter the Tree16 draft ring.
            draft_first = std::max({draft_first, first(prompt_end, draft_window),
                                    first(end, draft_capacity)});
        }
    }

    [[nodiscard]] glimmer::serve_prefix::PrefixReuseDecision plan(
            const Cache& cache, const std::vector<int32_t>& prompt,
            std::optional<uint32_t> evicted_blocks = std::nullopt) const noexcept {
        auto d = cache.plan_reuse(prompt, /*current_lora_epoch=*/0);
        if (!d.invalidated_by_swa_wrap || !tracked || generation != cache.cache_generation ||
            cache.swa_window <= 0 ||
            target_capacity <= static_cast<size_t>(cache.swa_window) ||
            draft_capacity < draft_window) return d;

        // Target attention resumes at the first changed token. Draft
        // attention starts only after the entire new suffix is projected.
        const auto keep = std::min(d.lcp, prompt.size() - 1);
        if (!keep || target_first > first(keep+static_cast<size_t>(exact_target_start), cache.swa_window) ||
            (draft_window && draft_first > first(prompt.size(), draft_window))) return d;
        if (cache.has_q8_global_kv) {
            // Both compressed codecs evict in groups of 64. At the first
            // recomputed token (keep + 1 stored rows) no older FP16 row
            // may be needed. Never roll back or guess the eviction count.
            using Layout = kv2bit::GlobalKvPool2BitLayout;
            const auto end = cache.cached_tokens.size();
            if (!evicted_blocks || end > Layout::Config::kMaxCtx ||
                *evicted_blocks != Layout::blocks_for(static_cast<uint32_t>(end)) ||
                *evicted_blocks != Layout::blocks_for(static_cast<uint32_t>(keep + 1))) return d;
        }
        d.reuse_len = keep;
        d.prefill_len = prompt.size() - keep;
        d.hit = true;
        d.invalidated_by_swa_wrap = false;
        d.reason = cache.has_q8_global_kv ? "compressed_retained_prefix" : "swa_retained_prefix";
        return d;
    }
};

} // namespace strata::kfd
