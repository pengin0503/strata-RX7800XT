// Host-only opt-in grouping and readiness-tier permutation. No HIP calls, device math, or precision changes.
//
// Readiness-tier work-queue partitioning (Tier 0 VRAM resident -> Tier 1 pinned host RAM -> Tier 2 unpinned/file
// stager) combined with within-tier row-count (length-aware) MMQ group formation is extrapolated from:
//   - Multi-V-VM/GPUOS: Yiwei Yang, Xiangyu Gao, Yuan Zhou, Yuhang Gan, Yusheng Zheng, and Andi Quinn,
//     "GPUOS: An Operating-System Architecture for Shared GPU Execution" (https://github.com/Multi-V-VM/GPUOS,
//     manuscript §3 and §5.3).
//   - Reza Nourai and Behnam Bastani, "The GPU Needs an Operating System", arXiv:2611.08720
//     (https://arxiv.org/abs/2611.08720).
#pragma once

#include "../../include/strata/prefill/moe_metadata.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::prefill::detail {

inline bool mmq_resident_sort_flag(const char* value) {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

inline bool mmq_resident_sort_requested() {
    return mmq_resident_sort_flag(std::getenv("STRATA_MMQ_RESIDENT_SORT_NE"));
}

// STRATA_MMQ_GROUP_SORT=1: the same row-count order for the full 16-expert groups only; the last, partial group keeps
// its experts in ID order. A full group's launch has 160 * ntx (gate/up) or 320 * ntx (down) tiles, at or above the
// 90 % tile efficiency on the cards' SM counts, so it runs one block per tile with no stream-k K split whatever its tile
// width: each expert's rows get the same bits in any full group. The partial group can take the stream-k split, whose
// K boundaries depend on the group's tile count - leaving it unchanged keeps the prompt's bits.
inline bool mmq_group_sort_requested() {
    return mmq_resident_sort_flag(std::getenv("STRATA_MMQ_GROUP_SORT"));
}

// STRATA_MMQ_TIER_SORT=1: GPUOS-inspired readiness-tier + row-count expert ordering across staged (!stream_all) and
// layer-major (lm_run) MMQ prefill walks on any GPU architecture (from Volta sm_70 V100 through Ada sm_89 and newer,
// as well as AMD RDNA3 gfx1101).
inline bool mmq_tier_sort_requested() {
    return mmq_resident_sort_flag(std::getenv("STRATA_MMQ_TIER_SORT"));
}

// Operand readiness tier for an expert `e`:
//   0: VRAM-resident in the expert cache (`layer_resident[e] >= 0`)
//   1: Page-locked (pinned) host RAM (`layer_pinned[e] != 0`)
//   2: Unpinned host / file tier (staged via background Stager threads)
inline int mmq_expert_tier(int32_t e, const int32_t* layer_resident, const char* layer_pinned = nullptr) {
    if (layer_resident != nullptr && layer_resident[(size_t) e] >= 0) return 0;
    if (layer_pinned != nullptr && layer_pinned[(size_t) e] != 0) return 1;
    return 2;
}

// How many of `n` ordered experts the sort may move: all of them (STRATA_MMQ_RESIDENT_SORT_NE / STRATA_MMQ_TIER_SORT),
// or the full groups of `group` experts (STRATA_MMQ_GROUP_SORT).
inline size_t mmq_resident_sort_span(size_t n, size_t group, bool keep_tail) {
    return keep_tail && group > 0 ? n - n % group : n;
}

inline bool mmq_resident_sort_eligible(bool requested, bool use_mmq, bool native_layout, bool has_cache,
                                       const int32_t* layer_resident, int64_t n_expert,
                                       bool stream_all, bool layer_stream_empty,
                                       bool allow_staged_tiers = false) {
    // native-layout packs too: slot/src/off are built the same way for both layouts, and nothing reads off[e + 1] as a
    // count (4x GP100, sm_60: 1.2K prompt 7.27 -> 5.32 s, 35K 63.3 -> 54.1 s, the same bits)
    (void) native_layout;
    if (!requested || !use_mmq || n_expert <= 0) return false;
    // In the staged walk (!stream_all) with STRATA_MMQ_TIER_SORT=1, bounds_host, Stager jobs (job_of), and stage_one
    // are all built after `order` is finalized and index by `order[j]` directly, so partially cached and uncached
    // layers are eligible too.
    if (allow_staged_tiers && !stream_all) return true;
    // In the streamed walk (stream_all) or resident-only sort, non-resident experts stream in fixed ascending ID order
    // (`seq`), so only layers whose experts are all VRAM-resident may reorder `order`.
    if (!has_cache || !layer_resident || !layer_stream_empty) return false;
    for (int64_t e = 0; e < n_expert; ++e) if (layer_resident[e] < 0) return false;
    return true;
}

// Preconditions are established by the existing caller: IDs were range-checked and counted;
// order contains each positive-count GPU-local expert once in ID order; off has count.size()+1 entries;
// routes fits its original int32 offsets.
// After sorting, off[e] is an expert-indexed START, not an ID-prefix end at off[e+1].
// Only order[0, span) is sorted (span >= order.size(): all of it); the entries after it keep their positions.
// When `layer_resident` or `layer_pinned` is supplied, experts in order[0, span) are partitioned by readiness tier
// (Tier 0 VRAM resident, Tier 1 pinned host RAM, Tier 2 unpinned/file stager) and sorted by ascending row count
// within each tier. On a fully resident layer every expert has tier 0, reducing identically to row-count sort.
// Experts outside `order` (e.g. CPU-shared `on_cpu` or peer `on_peer` blocks) keep their existing `off[e]` starts.
inline void mmq_resident_sort_order(int64_t routes, const std::vector<int32_t>& count,
                                   std::vector<int32_t>& off, std::vector<int32_t>& order,
                                   size_t span = SIZE_MAX,
                                   const int32_t* layer_resident = nullptr,
                                   const char* layer_pinned = nullptr) {
    const bool use_tiers = layer_resident != nullptr || layer_pinned != nullptr;
    // Comparator defines a strict total order on unique expert IDs (ties broken by a < b), so in-place std::sort
    // produces the exact same permutation as std::stable_sort with zero per-step temporary heap allocation.
    std::sort(order.begin(), order.begin() + (ptrdiff_t) (std::min)(span, order.size()), [&](int32_t a, int32_t b) {
        if (use_tiers) {
            const int ta = mmq_expert_tier(a, layer_resident, layer_pinned);
            const int tb = mmq_expert_tier(b, layer_resident, layer_pinned);
            if (ta != tb) return ta < tb;
        }
        return count[(size_t) a] != count[(size_t) b]
            ? count[(size_t) a] < count[(size_t) b] : a < b;
    });
    for (size_t e = 0; e + 1 < off.size(); ++e)
        if (count[e] == 0) off[e] = 0;
    int32_t cursor = 0;
    for (int32_t e : order) {
        off[(size_t) e] = cursor;
        cursor += count[(size_t) e];
    }
    if (!off.empty() && (int64_t) cursor == routes) off.back() = cursor;
}

// Build slot/src exactly once after the final order is known. The caller has checked the IDs
// and reserved fill for all experts. Token-major traversal preserves rank and within-expert
// order without a runtime division for each of the tokens * k routes.
template<class Id>
inline void mmq_scatter_rows(const Id* ids, int64_t tokens, int32_t k,
                             const std::vector<int32_t>& off, std::vector<int32_t>& fill,
                             int32_t* slot, int32_t* src) {
    fill.assign(off.begin(), off.end() - 1);
    size_t i = 0;
    for (int64_t token = 0; token < tokens; ++token) {
        for (int32_t rank = 0; rank < k; ++rank, ++i) {
            const int32_t p = fill[(size_t)ids[i]]++;
            slot[i] = p;
            src[(size_t)p] = (int32_t)token;
        }
    }
}

// Layer-major host row scatter (with host-side route weights): token-major traversal
// eliminates per-route 64-bit integer division (`i / k`) and per-element `byte_ids` branching.
template<class Id>
inline void mmq_lm_scatter_rows(const Id* ids, const float* weights, int64_t tokens, int32_t k,
                                const std::vector<int32_t>& off, std::vector<int32_t>& fill,
                                int32_t* row_tok, float* row_w) {
    fill.assign(off.begin(), off.end() - 1);
    size_t i = 0;
    for (int64_t token = 0; token < tokens; ++token) {
        const int32_t tok = static_cast<int32_t>(token);
        for (int32_t rank = 0; rank < k; ++rank, ++i) {
            const int32_t p = fill[static_cast<size_t>(ids[i])]++;
            row_tok[p] = tok;
            row_w[static_cast<size_t>(p)] = weights[i];
        }
    }
}

// Layer-major host route-index scatter (device-weights mode): monomorphized on Id type
// to eliminate per-element `byte_ids` branching.
template<class Id>
inline void mmq_lm_scatter_route_idx(const Id* ids, int32_t routes,
                                     const std::vector<int32_t>& off, std::vector<int32_t>& fill,
                                     int32_t* row_tok) {
    fill.assign(off.begin(), off.end() - 1);
    for (int32_t i = 0; i < routes; ++i) {
        row_tok[fill[static_cast<size_t>(ids[i])]++] = i;
    }
}

// Single-device GPU-only host grouping. The inverse permutation is
// reconstructed on the device, never staged. Keep each increment sequenced
// even for repeated routed IDs. Avoid writing through a uint16_t alias.
template<class Id>
inline void mmq_scatter_slots(const Id* ids, int32_t routes, const std::vector<int32_t>& off,
                              std::vector<int32_t>& fill, int32_t* packed) {
    fill.assign(off.begin(), off.end() - 1);
    if (moe_slot16(routes)) {
        for (int32_t i = 0; i < routes; i += 2) {
            const uint32_t lo = uint32_t(fill[ids[i]]++);
            const uint32_t hi = uint32_t(fill[ids[i+1]]++);
            const uint32_t word = lo | (hi << 16);
            std::memcpy(packed + i/2, &word, sizeof(word));
        }
    } else {
        for (int32_t i = 0; i < routes; ++i) packed[i] = fill[ids[i]]++;
    }
}

// A single layer-major group's CSR payload: tokens in first-appearance
// order, immediately followed by nu+1 offsets; no uninitialized capacity
// crosses PCIe. 'slot' starts and ends all -1. Capacity: 2*rows+1 words.
template<class TokenAt, class Place>
inline int32_t mmq_compact_csr_impl(int32_t rows, std::vector<int32_t>& slot, std::vector<int32_t>& fill,
                                    int32_t* table, TokenAt token_at, Place place) {
    int32_t nu = 0;
    const auto cap = (std::min)(slot.size(), size_t(rows));
    if (fill.size() < cap) fill.resize(cap);
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t t = token_at(r);
        auto& u = slot[t];
        if (u == -1) {
            table[nu] = t;
            u = nu++;
            fill[u] = 1;
        } else {
            ++fill[u];
        }
    }
    int32_t* offsets = table + nu;
    int32_t start = 0;
    for (int32_t u = 0; u < nu; ++u) {
        const auto n = fill[u];
        offsets[u] = fill[u] = start;
        start += n;
    }
    offsets[nu] = rows;
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t t = token_at(r);
        place(r, t, fill[slot[t]]++);
    }
    for (int32_t u = 0; u < nu; ++u) slot[table[u]] = -1;
    return nu;
}

inline int32_t mmq_compact_csr(const int32_t* ids, const float* weights, int32_t rows,
                               std::vector<int32_t>& slot, std::vector<int32_t>& fill,
                               int32_t* table, int32_t* ordered, float* out_weights) {
    return mmq_compact_csr_impl(rows, slot, fill, table, [&](int r) { return ids[r]; },
        [&](int r, int, int p) {
            ordered[p] = r;
            std::memcpy(out_weights + p, weights + r, sizeof(float));
        });
}

// Each row is visited exactly once during placement. Strip its low
// rank bits in situ, leaving ordinary token IDs for the expert kernels.
// Keep the exact CSR order even when ranks are permuted across groups.
inline int32_t mmq_device_weight_csr(int32_t* routes, int32_t rows, std::vector<int32_t>& slot,
                                     std::vector<int32_t>& fill, int32_t* table, int32_t* ordered) {
    return mmq_compact_csr_impl(rows, slot, fill, table, [&](int r) { return routes[r] >> 3; },
        [&](int r, int t, int p) {
            ordered[p] = (r << 3) | (routes[r] & 7);
            routes[r] = t;
        });
}

// Layer-major prefill (`lm_experts`): orders `uniq` by readiness tier (Tier 0 VRAM resident, Tier 1 pinned host RAM,
// Tier 2 unpinned/file stager) and by ascending row count `count[e]` within each tier. When `keep_tier2_id_order` is
// true (`STRATA_LM_PREFETCH=1`), Tier 2 experts keep ascending ID order so their prefetched `Stager` job indices stay
// monotonic for `Stager::pass` and `Stager::issued_one`. Updates `off[e]` as each expert's contiguous row start in
// `uniq` order.
inline void mmq_lm_sort_uniq(const std::vector<int32_t>& count, std::vector<int32_t>& off,
                             std::vector<int32_t>& uniq, const int32_t* layer_resident,
                             const char* layer_pinned, bool keep_tier2_id_order) {
    // Strict total order on unique expert IDs -> in-place std::sort with zero per-step heap allocation.
    std::sort(uniq.begin(), uniq.end(), [&](int32_t a, int32_t b) {
        const int ta = mmq_expert_tier(a, layer_resident, layer_pinned);
        const int tb = mmq_expert_tier(b, layer_resident, layer_pinned);
        if (ta != tb) return ta < tb;
        if (ta == 2 && keep_tier2_id_order) return a < b;
        return count[(size_t) a] != count[(size_t) b]
            ? count[(size_t) a] < count[(size_t) b] : a < b;
    });
    for (size_t e = 0; e + 1 < off.size(); ++e)
        if (count[e] == 0) off[e] = 0;
    int32_t cursor = 0;
    for (int32_t e : uniq) {
        off[(size_t) e] = cursor;
        cursor += count[(size_t) e];
    }
    if (!off.empty()) off.back() = cursor;
}

}  // namespace strata::prefill::detail
