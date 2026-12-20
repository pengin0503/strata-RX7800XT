// engine/include/strata/core/nvme_expert_prefetch_plan.hpp
// Shared 32 GB DDR5 + NVMe 3-tier MoE expert prefetch & telemetry helper for
// Qwen4-35B-A3B (40L, 256E) and Qwen4-Flash (48L, 512E, 10 routed + 1 shared).
//
// Bridges unwired Strata primitives:
//   - core/mira_tier_policy.hpp   (mira_admission_score)
//   - core/router_lookahead_v2.hpp (LookaheadPrediction / LatestLookaheadMailbox)
//
// Design goals (for permanent 32 GB DDR5 + 14.50 GiB Safe HIP Cap + NVMe hosts):
//   1. Phase-split hit-rate tracking (prefill vs steady-state decode never conflated).
//   2. Router-lookahead priority queue: ranks predicted Layer L+1 misses by
//      mira_admission_score so coalesced single-blob NVMe reads maximize hit yield.
//   3. Zero heap allocation on the hot path; strictly opt-in (PR #11 Wave 2).
#pragma once

#include "strata/core/mira_tier_policy.hpp"
#include "strata/core/router_lookahead_v2.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace strata::core {

struct PhaseSplitHitStats {
    uint64_t prefill_hits = 0;
    uint64_t prefill_misses = 0;
    uint64_t decode_vram_hits = 0;
    uint64_t decode_ram_hits = 0;
    uint64_t decode_nvme_reads = 0;

    void record_prefill(bool hit) noexcept {
        if (hit) ++prefill_hits; else ++prefill_misses;
    }
    void record_decode(bool vram_hit, bool ram_hit) noexcept {
        if (vram_hit) ++decode_vram_hits;
        else if (ram_hit) ++decode_ram_hits;
        else ++decode_nvme_reads;
    }

    double decode_memory_hit_rate() const noexcept {
        const double mem_hits = static_cast<double>(decode_vram_hits) + static_cast<double>(decode_ram_hits);
        const double tot = mem_hits + static_cast<double>(decode_nvme_reads);
        if (tot == 0.0) return 1.0;
        return mem_hits / tot;
    }

    double prefill_hit_rate() const noexcept {
        const double tot = static_cast<double>(prefill_hits) + static_cast<double>(prefill_misses);
        if (tot == 0.0) return 1.0;
        return static_cast<double>(prefill_hits) / tot;
    }
};

struct PrefetchJob {
    int32_t layer = -1;
    int32_t expert = -1;
    float priority = 0.0f;
};

struct PrefetchBatch {
    std::array<PrefetchJob, 16> jobs{};
    int count = 0;
};

/// Build a deduplicated, priority-sorted NVMe/RAM prefetch batch for Layer `next_layer`
/// from a `LookaheadPrediction`, filtering out experts already resident in VRAM.
/// `is_vram_resident(layer, expert)` and `ema_freq(layer, expert)` are caller callbacks.
template <typename ResidentFn, typename EmaFn>
inline PrefetchBatch build_lookahead_prefetch_batch(
    int32_t next_layer,
    const LookaheadPrediction& pred,
    int max_jobs,
    ResidentFn&& is_vram_resident,
    EmaFn&& ema_freq,
    float mira_alpha = 0.7f) noexcept(
        std::is_nothrow_invocable_r_v<bool, ResidentFn&, int32_t, int32_t> &&
        std::is_nothrow_invocable_r_v<float, EmaFn&, int32_t, int32_t>) {
    PrefetchBatch out{};
    const std::size_t total = (std::min)(pred.experts.size(), pred.confidences.size());
    const int cap = (std::max)(0, (std::min)(max_jobs, 16));
    if (next_layer < 0 || total == 0 || cap == 0) return out;

    std::array<PrefetchJob, 16> tmp{};
    int n = 0;
    for (std::size_t i = 0; i < total; ++i) {
        const auto ex64 = static_cast<int64_t>(pred.experts[i]);
        if (ex64 < 0 || ex64 > static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) continue;
        const int32_t ex = static_cast<int32_t>(ex64);
        if (is_vram_resident(next_layer, ex)) continue;
        const float score = mira_admission_score(ema_freq(next_layer, ex), pred.confidences[i], mira_alpha);
        // Deduplicate, retaining the highest priority score for a repeated expert.
        bool dup = false;
        for (int j = 0; j < n; ++j) {
            if (tmp[j].expert == ex) {
                tmp[j].priority = (std::max)(tmp[j].priority, score);
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (n < 16) {
            tmp[n++] = PrefetchJob{next_layer, ex, score};
        } else {
            int min_idx = 0;
            for (int j = 1; j < n; ++j) {
                if (tmp[j].priority < tmp[min_idx].priority) min_idx = j;
            }
            if (score > tmp[min_idx].priority) {
                tmp[min_idx] = PrefetchJob{next_layer, ex, score};
            }
        }
    }

    std::sort(tmp.begin(), tmp.begin() + n, [](const PrefetchJob& a, const PrefetchJob& b) {
        return a.priority > b.priority;
    });

    out.count = (std::min)(n, cap);
    for (int i = 0; i < out.count; ++i) out.jobs[i] = tmp[i];
    return out;
}

}  // namespace strata::core
