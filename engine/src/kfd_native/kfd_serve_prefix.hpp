#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT

#include "../glimmer/glimmer_serve_prefix_reuse.hpp"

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
            const Cache& cache, const std::vector<int32_t>& prompt) const noexcept {
        auto d = cache.plan_reuse(prompt, /*current_lora_epoch=*/0);
        if (!d.invalidated_by_swa_wrap || !tracked || generation != cache.cache_generation ||
            cache.has_q8_global_kv || cache.swa_window <= 0 ||
            target_capacity <= static_cast<size_t>(cache.swa_window) ||
            draft_capacity < draft_window) return d;

        // Target attention resumes at the first changed token. Draft
        // attention starts only after the entire new suffix is projected.
        const auto keep = std::min(d.lcp, prompt.size() - 1);
        if (!keep || target_first > first(keep, cache.swa_window) ||
            (draft_window && draft_first > first(prompt.size(), draft_window))) return d;
        d.reuse_len = keep;
        d.prefill_len = prompt.size() - keep;
        d.hit = true;
        d.invalidated_by_swa_wrap = false;
        d.reason = "swa_retained_prefix";
        return d;
    }
};

} // namespace strata::kfd
