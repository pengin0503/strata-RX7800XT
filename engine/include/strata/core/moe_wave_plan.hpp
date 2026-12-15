// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 Harin Mani Karri
// Copyright (c) 2026 Strata Contributors
//
// include/strata/core/moe_wave_plan.hpp - Layer-Major NVMe Prefill Wave Planner (`pe128` + Order A)
// and gfx1101 Verify-Window Expert-ID Deduplicated Grouped Wave32 Planner (`Gfx11MoeDedupWavePlan`).
//
// Given the routed experts across a prompt chunk [0, T), computes prompt-end recency weights:
//   w_pe(e) = sum_{t in T(e)} 2^{-(T - 1 - t) / 128}
// and builds an Order A wave schedule over a bounded cache of S slots:
//   - Wave 0: all currently resident active experts R (0 disk reads!)
//   - Pin budget P = min(|R|, max(0, floor((W * S - |U|) / (W - 1)))) keeps the hottest w_pe residents
//     pinned across waves so they survive prefill into decode token 1 without re-reading.
//   - Misses M = U \ R are sorted ASCENDING by w_pe(e), so cold misses stream first and the hottest
//     prompt-end misses land in the FINAL wave and remain resident when decode begins!
//   - Every distinct miss in U is read AT MOST ONCE (<= 1.00 reads/expert; ~0.98-1.00 on warm cache).
//
// For speculative decode verify windows (T = 1..5), `Gfx11MoeDedupWavePlan` deduplicates routed
// experts by expert ID across the entire verify window so each active expert's quantized weight
// matrix is streamed from VRAM/MALL exactly ONCE across all tokens in the window that route to it.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

namespace strata::core {

struct MoeWavePlan {
    /// Experts already resident in cache (Wave 0, zero NVMe reads).
    std::vector<int32_t> wave0_residents;
    /// Subset of `wave0_residents` (highest w_pe) to pin across cold waves so they survive into decode.
    std::vector<int32_t> pinned_residents;
    /// Cold misses partitioned into sequential waves; misses are ordered ASCENDING by w_pe so the
    /// hottest prompt-end experts land in the final wave and stay resident for decode token 1.
    std::vector<std::vector<int32_t>> cold_waves;
    /// Total distinct misses scheduled across all cold waves (= sum of cold_waves[w].size()).
    size_t total_misses = 0;
    /// Total distinct active experts (= wave0_residents.size() + total_misses).
    size_t total_active = 0;
    /// Expected reads per active expert (= total_misses / total_active, <= 1.0).
    double reads_per_expert() const noexcept {
        return total_active > 0 ? static_cast<double>(total_misses) / static_cast<double>(total_active) : 0.0;
    }
};

/// Compute `pe128` prompt-end recency score for each expert e in [0, n_experts):
///   w_pe[e] = sum_{t, k : ids[t * top_k + k] == e} 2^{-(T - 1 - t) / half_life}
inline std::vector<float> compute_pe128_scores(
    const int32_t* token_expert_ids, int64_t n_tokens, int64_t top_k, int64_t n_experts,
    double half_life = 128.0) {
    std::vector<float> w(static_cast<size_t>(std::max<int64_t>(0, n_experts)), 0.0f);
    if (!token_expert_ids || n_tokens <= 0 || top_k <= 0 || n_experts <= 0) return w;
    const double inv_hl = 1.0 / std::max(1.0, half_life);
    const int64_t t_end = n_tokens - 1;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float decay = static_cast<float>(std::exp2(-static_cast<double>(t_end - t) * inv_hl));
        const int32_t* row = token_expert_ids + t * top_k;
        for (int64_t k = 0; k < top_k; ++k) {
            const int32_t e = row[k];
            if (e >= 0 && e < n_experts) w[static_cast<size_t>(e)] += decay;
        }
    }
    return w;
}

/// Build an Order A wave plan for `active_experts` given:
///   - `is_resident[e]`: non-zero iff expert `e` is already in cache
///   - `w_pe[e]`: prompt-end recency weight (from `compute_pe128_scores`)
///   - `cache_slots`: total cache capacity S (>= 1)
///   - `max_wave_slots`: optional cap per cold wave (e.g., S/2 for double-buffered I/O overlap); 0 = auto
inline MoeWavePlan plan_moe_waves(
    const std::vector<int32_t>& active_experts,
    const std::vector<uint8_t>& is_resident,
    const std::vector<float>& w_pe,
    int cache_slots,
    int max_wave_slots = 0) {
    MoeWavePlan plan{};
    const int S = std::max(1, cache_slots);

    // 1. Deduplicate and split U into residents R and misses M.
    std::vector<int32_t> uniq = active_experts;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    std::vector<int32_t> R, M;
    R.reserve(uniq.size());
    M.reserve(uniq.size());
    for (int32_t e : uniq) {
        if (e < 0) continue;
        const bool res = (static_cast<size_t>(e) < is_resident.size() && is_resident[static_cast<size_t>(e)] != 0);
        if (res) R.push_back(e);
        else     M.push_back(e);
    }

    auto score_of = [&](int32_t e) -> float {
        return (static_cast<size_t>(e) < w_pe.size()) ? w_pe[static_cast<size_t>(e)] : 0.0f;
    };

    // Sort residents DESCENDING by w_pe so hottest prompt-end residents are pinned first.
    std::sort(R.begin(), R.end(), [&](int32_t a, int32_t b) {
        const float sa = score_of(a), sb = score_of(b);
        return (sa != sb) ? (sa > sb) : (a < b);
    });
    // Sort misses ASCENDING by w_pe (Order A): coldest misses stream in early waves,
    // hottest prompt-end misses stream in the LAST wave so they stay resident for decode!
    std::sort(M.begin(), M.end(), [&](int32_t a, int32_t b) {
        const float sa = score_of(a), sb = score_of(b);
        return (sa != sb) ? (sa < sb) : (a < b);
    });

    plan.wave0_residents = R;
    plan.total_misses = M.size();
    plan.total_active = R.size() + M.size();
    if (M.empty()) {
        plan.pinned_residents = R;
        return plan;
    }

    const int U = static_cast<int>(plan.total_active);
    const int nR = static_cast<int>(R.size());
    const int nM = static_cast<int>(M.size());

    // Compute minimum wave count W >= 2 when U > S, else W = 1 (all fit in S simultaneously!).
    int W = 1;
    int P = 0;
    if (U <= S) {
        // Every active expert (R + M) fits simultaneously in S! Pin all residents R.
        P = nR;
        W = 1;
    } else {
        // Choose W >= 2 waves; pin budget P = floor((W * S - U) / (W - 1)) clamped to [0, min(nR, S - 1)].
        // Ensure at least 1 unpinned slot exists for streaming misses.
        const int wave_cap_hint = (max_wave_slots > 0) ? std::min(S, max_wave_slots) : S;
        const int min_waves_for_m = std::max(1, (nM + wave_cap_hint - 1) / wave_cap_hint);
        W = std::max(2, min_waves_for_m + (nR > 0 ? 1 : 0));
        // Pinning formula: across W total waves (1 resident wave + (W-1) cold waves),
        // keeping P residents pinned leaves (S - P) slots per cold wave, holding (W-1)*(S - P) >= nM ->
        // P <= floor(((W-1)*S - nM) / (W - 1)) = S - ceil(nM / (W-1)), equivalently when W includes wave0:
        // P = floor((W * S - U) / (W - 1)) when nR <= S.
        const int64_t num = static_cast<int64_t>(W) * S - U;
        const int p_formula = (num > 0) ? static_cast<int>(num / (W - 1)) : 0;
        const int max_p_for_m = std::max(0, S - std::min(S, nM));
        P = std::min({nR, S - 1, std::max(p_formula, max_p_for_m)});
        if (P < 0) P = 0;
    }

    plan.pinned_residents.assign(R.begin(), R.begin() + P);

    const int avail_slots = std::max(1, S - P);
    const int wave_sz = (max_wave_slots > 0) ? std::max(1, std::min(avail_slots, max_wave_slots)) : avail_slots;

    for (size_t off = 0; off < M.size(); off += static_cast<size_t>(wave_sz)) {
        const size_t end = std::min(M.size(), off + static_cast<size_t>(wave_sz));
        plan.cold_waves.emplace_back(M.begin() + static_cast<ptrdiff_t>(off),
                                     M.begin() + static_cast<ptrdiff_t>(end));
    }
    return plan;
}

// ---------------------------------------------------------------------------
// gfx1101 (RX 7800 XT) Verify-Window Expert-ID Deduplicated Wave32 Plan
// ---------------------------------------------------------------------------
inline constexpr int32_t kGfx11MoeDedupMaxVerifyT = 5;
inline constexpr int32_t kGfx11MoeDedupMaxTopK = 16;
inline constexpr int32_t kGfx11MoeDedupWaveSize = 32;
inline constexpr int32_t kGfx11MoeDedupNumCUs = 60;
inline constexpr int32_t kGfx11MoeDedupTargetBlocksPerCu = 4;
inline constexpr int32_t kGfx11MoeDedupMaxPersistentBlocksY = kGfx11MoeDedupNumCUs;

/// Deduplicated grouped Wave32 schedule for a speculative verify window (T = 1..5).
/// Groups all active routed experts across tokens [0, n_tokens) by expert ID so each
/// unique active expert's quantized weight matrix is streamed from VRAM/MALL ONCE
/// across every token in the verify window that routes to it.
struct Gfx11MoeDedupWavePlan {
    int32_t n_tokens = 0;
    int32_t top_k = 0;
    int32_t n_groups = 0;
    int32_t n_entries = 0;
    int32_t max_group_multiplicity = 0;
    int32_t persistent_blocks_y = 0;

    /// Unique active expert ID per group [0, n_groups), ordered descending by multiplicity then expert_id.
    std::vector<int32_t> group_expert_ids;
    /// CSR offsets [0, n_groups + 1] into entry_* arrays (matches `grp_start` kernel ABI).
    std::vector<int32_t> group_start;
    /// Bitmask of tokens in [0, min(n_tokens, 8)) routing to each group's expert.
    std::vector<uint8_t> group_token_mask;

    /// Token index in [0, n_tokens) for each flattened entry (matches `ent_tok` kernel ABI).
    std::vector<int32_t> entry_token;
    /// Router rank in [0, top_k) for each flattened entry.
    std::vector<int32_t> entry_rank;
    /// Exact destination slot `token * top_k + rank` (matches `ent_dst` kernel ABI).
    std::vector<int32_t> entry_dst;
    /// Router weight for each flattened `(token, rank)` entry.
    std::vector<float> entry_weight;

    /// Average number of token-expert evaluations served per single weight stream (>= 1.0 when non-empty).
    double weight_reuse_ratio() const noexcept {
        return (n_groups > 0) ? (static_cast<double>(n_entries) / static_cast<double>(n_groups)) : 0.0;
    }

    /// Fraction of quantized weight matrix streams eliminated by verify-window deduplication in [0, 1).
    double weight_stream_savings() const noexcept {
        return (n_entries > 0) ? (1.0 - static_cast<double>(n_groups) / static_cast<double>(n_entries)) : 0.0;
    }

    bool valid() const noexcept {
        if (n_tokens < 0 || top_k < 0 || n_groups < 0 || n_entries < 0) return false;
        const size_t ng = static_cast<size_t>(n_groups);
        const size_t ne = static_cast<size_t>(n_entries);
        if (group_expert_ids.size() != ng || group_token_mask.size() != ng) return false;
        if (group_start.size() != ng + 1u) return false;
        if (group_start.front() != 0 || group_start.back() != n_entries) return false;
        if (entry_token.size() != ne || entry_rank.size() != ne ||
            entry_dst.size() != ne || entry_weight.size() != ne) {
            return false;
        }
        return true;
    }
};

/// Build a verify-window expert-ID deduplicated Wave32 plan for `n_tokens` (typically T = 1..5)
/// and `top_k` routed experts per token.
///
/// - `token_expert_ids`: row-major `[n_tokens, top_k]` routed expert IDs (negative or >= n_experts skipped).
/// - `token_expert_weights`: optional row-major `[n_tokens, top_k]` router weights (defaults to 1.0f if null).
/// - `n_experts`: optional upper bound on valid expert IDs (`<= 0` disables upper bound check).
/// - `max_persistent_groups`: upper cap on persistent `gridDim.y` (default 60 CUs on gfx1101).
inline Gfx11MoeDedupWavePlan build_gfx11_moe_dedup_wave_plan(
    const int32_t* token_expert_ids,
    const float* token_expert_weights,
    int32_t n_tokens,
    int32_t top_k,
    int32_t n_experts = -1,
    int32_t max_persistent_groups = kGfx11MoeDedupMaxPersistentBlocksY) {
    Gfx11MoeDedupWavePlan plan{};
    plan.n_tokens = std::max<int32_t>(0, n_tokens);
    plan.top_k = std::max<int32_t>(0, top_k);
    plan.group_start.push_back(0);

    if (!token_expert_ids || n_tokens <= 0 || top_k <= 0) {
        return plan;
    }

    struct RawEntry {
        int32_t expert_id;
        int32_t token;
        int32_t rank;
        int32_t dst;
        float weight;
    };

    std::vector<RawEntry> raw;
    raw.reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k));
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t base = t * top_k;
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = token_expert_ids[base + k];
            if (eid < 0) continue;
            if (n_experts > 0 && eid >= n_experts) continue;
            const float w = token_expert_weights ? token_expert_weights[base + k] : 1.0f;
            raw.push_back(RawEntry{eid, t, k, base + k, w});
        }
    }

    if (raw.empty()) {
        return plan;
    }

    std::sort(raw.begin(), raw.end(), [](const RawEntry& a, const RawEntry& b) {
        if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
        if (a.token != b.token) return a.token < b.token;
        return a.rank < b.rank;
    });

    struct GroupSpan {
        int32_t expert_id;
        size_t begin;
        size_t end;
        uint8_t token_mask;
    };

    std::vector<GroupSpan> spans;
    spans.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        size_t j = i + 1;
        uint8_t mask = (raw[i].token < 8) ? static_cast<uint8_t>(1u << raw[i].token) : 0u;
        while (j < raw.size() && raw[j].expert_id == raw[i].expert_id) {
            if (raw[j].token < 8) mask = static_cast<uint8_t>(mask | (1u << raw[j].token));
            ++j;
        }
        spans.push_back(GroupSpan{raw[i].expert_id, i, j, mask});
        i = j;
    }

    // Schedule highest-multiplicity shared experts first across the 60 CUs to minimize wave tail latency.
    std::sort(spans.begin(), spans.end(), [](const GroupSpan& a, const GroupSpan& b) {
        const size_t ca = a.end - a.begin;
        const size_t cb = b.end - b.begin;
        if (ca != cb) return ca > cb;
        return a.expert_id < b.expert_id;
    });

    plan.n_groups = static_cast<int32_t>(spans.size());
    plan.n_entries = static_cast<int32_t>(raw.size());
    plan.group_expert_ids.reserve(spans.size());
    plan.group_start.reserve(spans.size() + 1u);
    plan.group_token_mask.reserve(spans.size());
    plan.entry_token.reserve(raw.size());
    plan.entry_rank.reserve(raw.size());
    plan.entry_dst.reserve(raw.size());
    plan.entry_weight.reserve(raw.size());

    int32_t cursor = 0;
    int32_t max_mult = 0;
    for (const GroupSpan& sp : spans) {
        const int32_t count = static_cast<int32_t>(sp.end - sp.begin);
        if (count > max_mult) max_mult = count;
        plan.group_expert_ids.push_back(sp.expert_id);
        plan.group_token_mask.push_back(sp.token_mask);
        for (size_t idx = sp.begin; idx < sp.end; ++idx) {
            const RawEntry& e = raw[idx];
            plan.entry_token.push_back(e.token);
            plan.entry_rank.push_back(e.rank);
            plan.entry_dst.push_back(e.dst);
            plan.entry_weight.push_back(e.weight);
        }
        cursor += count;
        plan.group_start.push_back(cursor);
    }

    plan.max_group_multiplicity = max_mult;
    const int32_t cap_y = std::max<int32_t>(1, max_persistent_groups);
    plan.persistent_blocks_y = std::min(plan.n_groups, cap_y);
    return plan;
}

}  // namespace strata::core
