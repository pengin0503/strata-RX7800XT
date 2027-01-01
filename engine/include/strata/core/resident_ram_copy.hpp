#pragma once
#ifndef STRATA_CORE_RESIDENT_RAM_COPY_HPP
#define STRATA_CORE_RESIDENT_RAM_COPY_HPP
// The resident RAM copy of the experts: how STRATA_RESIDENT_PIN is read, the mode the automatic RAM copy takes when the
// expert arena does not fit, and the line printed when a RAM budget is cut to the available memory.  Header-only, no GPU.
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// A borrowed RAM exchange buffer can be written asynchronously even if
// a subsequent driver call fails. Track the device+stream before each
// submission and fence every touched stream before leaving its owner.
// A failed fence never short-circuits the other streams.
template<class Home, class Fence>
class PendingResidentCopies {
public:
    explicit PendingResidentCopies(Fence fence) : fence_(std::move(fence)) {}
    PendingResidentCopies(const PendingResidentCopies&) = delete;
    PendingResidentCopies& operator=(const PendingResidentCopies&) = delete;
    ~PendingResidentCopies() { (void) finish(); }
    void track(const Home& h) {
        for (const auto& prior : homes_)
            if (prior.dev == h.dev && prior.stream == h.stream) return;
        homes_.push_back(h);
    }
    bool finish() {
        bool ok = true;
        for (const auto& home : homes_)
            if (!fence_(home)) ok = false;
        homes_.clear();
        return ok;
    }
private:
    Fence fence_;
    std::vector<Home> homes_;
};

inline constexpr std::size_t kZen5CacheLineBytes = 64u;
inline constexpr uint64_t kUbuntuDisplayVramCapMiB = 15360u;
inline constexpr const char* kEnvLearnedExpertPlacement = "STRATA_LEARNED_EXPERT_PLACEMENT";

/// Overflow-safe round-up to a 64B Zen 5 cache-line boundary.
inline constexpr uint64_t align_up_cacheline_64(uint64_t bytes) noexcept {
    constexpr uint64_t kMask = static_cast<uint64_t>(kZen5CacheLineBytes - 1u);
    if (bytes > (std::numeric_limits<uint64_t>::max)() - kMask) {
        return 0u;  // overflow sentinel (< bytes for any overflowing input)
    }
    return (bytes + kMask) & ~kMask;
}

/// True when `ptr` is non-null and aligned to a 64B Zen 5 cache line.
inline bool is_cacheline_64_aligned(const void* ptr) noexcept {
    return ptr != nullptr && (reinterpret_cast<std::uintptr_t>(ptr) & (kZen5CacheLineBytes - 1u)) == 0u;
}

/// STRATA_RESIDENT_PIN: "0" keeps the RAM copy pageable (ordinary memory, not locked); unset or any other value keeps it
/// page-locked, the default.  One reading for --resident-experts, --resident-budget-gib and the automatic RAM copy.
inline bool resident_pin_from_env(const char* value) {
    return !(value != nullptr && std::strcmp(value, "0") == 0);
}

/// The automatic RAM copy (the engine's own fallback when the expert arena does not fit RAM): the --resident-experts form
/// with a budget (the hottest experts in RAM, the rest read from the files), page-locked unless STRATA_RESIDENT_PIN=0,
/// read the same way as for the flags.  `pin_env`: the variable's value, nullptr when unset.
struct AutoRamCopyMode { bool resident_cpu_experts; bool pin; bool soft; };
/// Opt-in STRATA_STRICT_ZERO_SSD=1 (default OFF): forbids silent fallback to SSD/DirectFile/partial-RAM.
inline bool strict_zero_ssd_from_env(
    const char* value = strata::common::default_env_lookup("STRATA_STRICT_ZERO_SSD")) noexcept {
    return strata::common::is_exact_one(value);
}

/// Opt-in STRATA_LEARNED_EXPERT_PLACEMENT=1 (default OFF): enables latency-weighted placement utility
/// (hit_prob * miss_latency_us / expert_bytes) with per-layer residency floor protection.
inline bool learned_expert_placement_from_env(
    const char* value = strata::common::default_env_lookup(kEnvLearnedExpertPlacement)) noexcept {
    return strata::common::is_exact_one(value);
}

inline AutoRamCopyMode auto_ram_copy_mode(const char* pin_env, bool strict_zero_ssd = false) {
    return AutoRamCopyMode{true, resident_pin_from_env(pin_env), !strict_zero_ssd};
}

/// Latency-weighted utility score: (hit_prob * miss_latency_us) / expert_bytes.
/// Returns 0.0 for non-finite, non-positive, or zero-byte inputs.
inline double latency_weighted_placement_utility(double hit_prob, double miss_latency_us,
                                                 uint64_t expert_bytes) noexcept {
    if (!std::isfinite(hit_prob) || !std::isfinite(miss_latency_us) ||
        hit_prob <= 0.0 || miss_latency_us <= 0.0 || expert_bytes == 0u) {
        return 0.0;
    }
    const double p = std::clamp(hit_prob, 0.0, 1.0);
    const double u = (p * miss_latency_us) / static_cast<double>(expert_bytes);
    return std::isfinite(u) ? u : 0.0;
}

/// Candidate descriptor for latency-weighted expert placement under partial residency (e.g. 15360 MiB cap).
struct ExpertPlacementCandidate {
    int32_t layer = 0;
    int32_t expert = 0;
    double hit_prob = 0.0;
    double miss_latency_us = 1.0;
    uint64_t expert_bytes = 0;
};

/// Plan expert placement using latency-weighted utility (`hit_prob * miss_latency_us / expert_bytes`)
/// with a per-layer residency floor so high-miss-cost layers do not starve under tight memory caps.
/// Returns selected `(layer, expert)` pairs in placement priority order within `budget_bytes`
/// (accounting for 64B Zen 5 cache-line aligned blob strides).
inline std::vector<std::pair<int32_t, int32_t>> plan_learned_expert_placement(
    const std::vector<ExpertPlacementCandidate>& candidates,
    int64_t n_layers,
    int64_t per_layer_floor,
    uint64_t budget_bytes) {
    std::vector<std::pair<int32_t, int32_t>> selected;
    if (candidates.empty() || n_layers <= 0 || budget_bytes == 0u) return selected;

    struct ScoredItem {
        int32_t layer;
        int32_t expert;
        double utility;
        double hit_prob;
        uint64_t aligned_bytes;
        uint32_t layer_slot; // compact ordinal among actual candidates
    };

    std::vector<ScoredItem> items;
    items.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (c.layer < 0 || c.layer >= n_layers || c.expert < 0 || c.expert_bytes == 0u ||
            c.expert_bytes > budget_bytes) {
            continue;
        }
        const uint64_t aligned = align_up_cacheline_64(c.expert_bytes);
        if (aligned < c.expert_bytes || aligned > budget_bytes) continue;
        const double p = std::isfinite(c.hit_prob) ? std::clamp(c.hit_prob, 0.0, 1.0) : 0.0;
        const double u = latency_weighted_placement_utility(p, c.miss_latency_us, c.expert_bytes);
        items.push_back(ScoredItem{c.layer, c.expert, u, p, aligned, 0});
    }
    if (items.empty()) return selected;

    auto better = [](const ScoredItem& a, const ScoredItem& b) noexcept {
        if (a.utility != b.utility) return a.utility > b.utility;
        if (a.hit_prob != b.hit_prob) return a.hit_prob > b.hit_prob;
        if (a.aligned_bytes != b.aligned_bytes) return a.aligned_bytes < b.aligned_bytes;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    };

    // Deduplicate (layer, expert) keeping the highest-utility entry.
    std::sort(items.begin(), items.end(), [&](const ScoredItem& a, const ScoredItem& b) noexcept {
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.expert != b.expert) return a.expert < b.expert;
        return better(a, b);
    });
    std::size_t uniq = 0;
    uint32_t distinct_layers = 0;
    uint64_t min_bytes = budget_bytes;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (uniq == 0 || items[i].layer != items[uniq - 1].layer || items[i].expert != items[uniq - 1].expert) {
            if (uniq == 0 || items[i].layer != items[uniq - 1].layer) ++distinct_layers;
            items[i].layer_slot = distinct_layers - 1;
            min_bytes = std::min(min_bytes, items[i].aligned_bytes);
            items[uniq++] = items[i];
        }
    }
    items.resize(uniq);
    // Every chosen expert consumes at least this much RAM. Bound reserve
    // by the actual deduplicated profile, not the declared model geometry.
    selected.reserve(static_cast<size_t>(std::min<uint64_t>(uniq, budget_bytes / min_bytes)));

    std::sort(items.begin(), items.end(), better);
    std::vector<uint8_t> taken(items.size(), 0u);
    uint64_t used_bytes = 0u;

    // Pass 1: round-robin per-layer residency floor (level 0..per_layer_floor-1) so every layer
    // gets its 1st resident expert before any layer claims a 2nd floor slot under tight budgets.
    if (per_layer_floor > 0) {
        std::vector<int64_t> layer_kept(distinct_layers, 0);
        // When a budget cannot fit even the smallest remaining expert
        // no later floor or global fill can add a row.

        for (int64_t level = 0; level < per_layer_floor; ++level) {
            if (budget_bytes - used_bytes < min_bytes) return selected;
            bool placed_in_level = false;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (taken[i] != 0u) continue;
                const auto& it = items[i];
                auto& kept = layer_kept[it.layer_slot];
                if (kept > level) continue;
                if (it.aligned_bytes > budget_bytes - used_bytes) continue;
                taken[i] = 1u;
                used_bytes += it.aligned_bytes;
                ++kept;
                selected.emplace_back(it.layer, it.expert);
                placed_in_level = true;
            }
            if (!placed_in_level) break;
        }
    }

    // Pass 2: global latency-weighted utility fill.
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (budget_bytes - used_bytes < min_bytes) break;
        if (taken[i] != 0u) continue;
        const auto& it = items[i];
        if (it.aligned_bytes > budget_bytes - used_bytes) continue;
        taken[i] = 1u;
        used_bytes += it.aligned_bytes;
        selected.emplace_back(it.layer, it.expert);
    }

    return selected;
}

/// 64B Zen 5 cache-line aligned, zero-allocation fast miss lookup view into pinned DDR5 RAM complement.
struct alignas(kZen5CacheLineBytes) PinnedRamComplementView {
    static constexpr uint64_t kNoOffset = ~uint64_t{0};

    const uint8_t* host_base = nullptr;
    const uint8_t* device_base = nullptr;
    const uint64_t* offsets = nullptr;
    std::size_t offset_count = 0;
    const uint64_t* layer_blob_bytes = nullptr;
    uint64_t complement_bytes = 0;
    uint64_t pin_limit = 0;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    bool partial_pin = false;

    bool valid() const noexcept {
        return host_base != nullptr && offsets != nullptr && layer_blob_bytes != nullptr &&
               n_layers > 0 && n_expert > 0 &&
               static_cast<std::size_t>(n_layers) <= offset_count / static_cast<std::size_t>(n_expert);
    }

    const uint8_t* lookup_host(int64_t layer, int64_t expert) const noexcept {
        if (!valid() || layer < 0 || expert < 0 || layer >= n_layers || expert >= n_expert) {
            return nullptr;
        }
        const std::size_t idx =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert) + static_cast<std::size_t>(expert);
        const uint64_t off = offsets[idx];
        const uint64_t bytes = layer_blob_bytes[static_cast<std::size_t>(layer)];
        if (off == kNoOffset || bytes == 0u || off > complement_bytes || bytes > complement_bytes - off) {
            return nullptr;
        }
        return host_base + static_cast<std::size_t>(off);
    }

    const uint8_t* lookup_device(int64_t layer, int64_t expert) const noexcept {
        if (!valid() || device_base == nullptr || layer < 0 || expert < 0 ||
            layer >= n_layers || expert >= n_expert) {
            return nullptr;
        }
        const std::size_t idx =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert) + static_cast<std::size_t>(expert);
        const uint64_t off = offsets[idx];
        const uint64_t bytes = layer_blob_bytes[static_cast<std::size_t>(layer)];
        if (off == kNoOffset || bytes == 0u || off > complement_bytes || bytes > complement_bytes - off) {
            return nullptr;
        }
        if (partial_pin && (off > pin_limit || bytes > pin_limit - off)) return nullptr;
        return device_base + static_cast<std::size_t>(off);
    }

    /// Zero-allocation batch lookup for `k` experts of `layer` with Zen 5 L1/L2 prefetching.
    /// Returns the number of hits resolved in pinned DDR5 RAM.
    int64_t lookup_host_batch(int64_t layer, const int32_t* experts, int64_t k,
                              const uint8_t** out_ptrs) const noexcept {
        if (out_ptrs == nullptr || experts == nullptr || k <= 0) return 0;
        if (!valid() || layer < 0 || layer >= n_layers) {
            for (int64_t i = 0; i < k; ++i) out_ptrs[i] = nullptr;
            return 0;
        }
        const uint64_t bytes = layer_blob_bytes[static_cast<std::size_t>(layer)];
        if (bytes == 0u || bytes > complement_bytes) {
            for (int64_t i = 0; i < k; ++i) out_ptrs[i] = nullptr;
            return 0;
        }
        const uint64_t max_off = complement_bytes - bytes;
        const uint64_t* row_offsets =
            offsets + static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert);
        int64_t hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= n_expert) {
                out_ptrs[i] = nullptr;
                continue;
            }
            const uint64_t off = row_offsets[static_cast<std::size_t>(e)];
            if (off != kNoOffset && off <= max_off) {
                const uint8_t* ptr = host_base + static_cast<std::size_t>(off);
                out_ptrs[i] = ptr;
                ++hits;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(ptr, 0, 3);
#endif
            } else {
                out_ptrs[i] = nullptr;
            }
        }
        return hits;
    }
};

/// Where a RAM budget came from, for the line printed when it is cut to the available memory.
enum class ResidentBudgetFrom {
    Flag,        ///< --resident-budget-gib N
    WhatFits,    ///< the soft mode's second try (#467): sized from the available memory itself
    Automatic,   ///< the automatic RAM copy: no flag was given
};

/// The line printed when a budget is cut (`budget` > `clamped`).  `limit` is "RAM" or "commit" (Windows commit capacity),
/// `available` the memory read for it, `headroom` what stays free; 0.25 GiB more is kept as the #403 margin.
inline std::string resident_clamp_line(ResidentBudgetFrom from, uint64_t budget, const char* limit, uint64_t available,
                                       uint64_t headroom, uint64_t clamped) {
    const double gib = 1073741824.0;
    const char* lim = limit ? limit : "RAM";
    char line[512];
    switch (from) {
        case ResidentBudgetFrom::WhatFits:
            std::snprintf(line, sizeof line,
                          "FileExpertSource: room for the complement: %.2f GiB (%.2f GiB available %s "
                          "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                          (double) clamped / gib, (double) available / gib, lim, (double) headroom / gib);
            break;
        case ResidentBudgetFrom::Automatic:
            // the owner's wording (11-11).  It must not name --resident-budget-gib: on this path no such flag was given.
            std::snprintf(line, sizeof line,
                          "strata: the automatic RAM copy of %.2f GiB does not fit the available %s "
                          "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin); using %.2f GiB\n",
                          (double) budget / gib, lim, (double) available / gib, (double) headroom / gib,
                          (double) clamped / gib);
            break;
        case ResidentBudgetFrom::Flag:
        default:
            std::snprintf(line, sizeof line,
                          "FileExpertSource: --resident-budget-gib %.2f exceeds available %s "
                          "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                          (double) budget / gib, lim, (double) available / gib, (double) headroom / gib,
                          (double) clamped / gib);
            break;
    }
    return line;
}

} // namespace strata::core

#endif  // STRATA_CORE_RESIDENT_RAM_COPY_HPP
