// engine/include/strata/core/layer_knapsack_cache.hpp
// PR #16 Package H1: Exact Per-Layer Knapsack MoE Expert Cache Allocator.
// Strictly lossless (Delta-KLD = 0.0); opt-in via STRATA_LAYER_KNAPSACK_CACHE=1 (default OFF).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace strata::core {

inline constexpr const char* kLayerKnapsackCacheEnvVar = "STRATA_LAYER_KNAPSACK_CACHE";
inline constexpr std::uint64_t kLayerKnapsackSafeHipCapMiB = 14848ull;
inline constexpr std::uint64_t kLayerKnapsackSafeHipCapBytes =
    kLayerKnapsackSafeHipCapMiB * 1024ull * 1024ull;

inline bool layer_knapsack_cache_enabled() noexcept {
    const char* v = std::getenv(kLayerKnapsackCacheEnvVar);
    if (!v || v[0] == '\0') return false;
    static constexpr const char* kTruthy[] = {"1", "true", "TRUE", "on", "ON"};
    for (const char* t : kTruthy) {
        if (std::strcmp(v, t) == 0) return true;
    }
    return false;
}

inline constexpr std::uint64_t clamp_knapsack_vram_budget(std::uint64_t bytes) noexcept {
    return (bytes > kLayerKnapsackSafeHipCapBytes) ? kLayerKnapsackSafeHipCapBytes : bytes;
}

struct LayerKnapsackConfig {
    std::size_t n_layers = 0;
    std::size_t n_experts = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::size_t min_slots_per_layer = 0;
    std::size_t max_slots_per_layer = 0;  // 0 => defaults to n_experts
    bool use_env_gate = true;
    bool force_enable = false;
};

struct LayerKnapsackPlan {
    bool enabled = false;
    std::size_t n_layers = 0;
    std::size_t n_experts = 0;
    std::uint64_t vram_budget_bytes = 0;

    std::uint64_t uniform_used_bytes = 0;
    std::uint64_t knapsack_used_bytes = 0;
    std::uint64_t active_used_bytes = 0;

    double uniform_hit_rate = 0.0;
    double knapsack_hit_rate = 0.0;
    double active_hit_rate = 0.0;
    double miss_reduction_pct = 0.0;
    double delta_kld = 0.0;

    std::vector<std::size_t> uniform_slots_per_layer;
    std::vector<std::size_t> knapsack_slots_per_layer;
    std::vector<std::size_t> slots_per_layer;
    std::vector<std::vector<std::uint32_t>> resident_experts;
    std::vector<double> layer_hit_rates;
};

namespace detail {

struct RankedExpert {
    std::uint32_t id;
    double prob;
};

struct HeapCandidate {
    double density;
    double marginal_prob;
    std::uint64_t cost;
    std::size_t layer;

    bool operator<(const HeapCandidate& rhs) const noexcept {
        if (density != rhs.density) return density < rhs.density;
        if (marginal_prob != rhs.marginal_prob) return marginal_prob < rhs.marginal_prob;
        if (cost != rhs.cost) return cost > rhs.cost;
        return layer > rhs.layer;
    }
};

inline std::vector<std::vector<RankedExpert>> normalize_and_rank(
    std::size_t n_layers,
    std::size_t n_experts,
    const std::vector<std::vector<double>>& freq) {
    std::vector<std::vector<RankedExpert>> ranked(n_layers);
    const double uniform_p = (n_experts > 0) ? (1.0 / static_cast<double>(n_experts)) : 0.0;

    const std::size_t safe_experts = (std::min)(
        n_experts, static_cast<std::size_t>((std::numeric_limits<std::uint32_t>::max)()));
    const double safe_uniform_p = (safe_experts > 0) ? (1.0 / static_cast<double>(safe_experts)) : 0.0;
    (void)uniform_p;

    for (std::size_t l = 0; l < n_layers; ++l) {
        auto& row = ranked[l];
        row.resize(safe_experts);
        double max_v = 0.0;
        const bool has_row = (l < freq.size());
        for (std::size_t e = 0; e < safe_experts; ++e) {
            double v = (has_row && e < freq[l].size()) ? freq[l][e] : 0.0;
            if (!std::isfinite(v) || v < 0.0) v = 0.0;
            if (v > max_v) max_v = v;
            row[e] = RankedExpert{static_cast<std::uint32_t>(e), v};
        }
        if (max_v > 0.0) {
            double scaled_sum = 0.0;
            for (auto& item : row) {
                item.prob /= max_v;
                scaled_sum += item.prob;
            }
            if (scaled_sum > 0.0 && std::isfinite(scaled_sum)) {
                for (auto& item : row) item.prob /= scaled_sum;
            } else {
                for (auto& item : row) item.prob = safe_uniform_p;
            }
        } else {
            for (auto& item : row) item.prob = safe_uniform_p;
        }
        std::sort(row.begin(), row.end(), [](const RankedExpert& a, const RankedExpert& b) {
            return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
        });
    }
    return ranked;
}

inline double evaluate_hit_rate(
    const std::vector<std::vector<RankedExpert>>& ranked,
    const std::vector<std::size_t>& slots,
    std::vector<double>* out_per_layer = nullptr) {
    const std::size_t n_layers = ranked.size();
    if (n_layers == 0) {
        if (out_per_layer) out_per_layer->clear();
        return 0.0;
    }
    if (out_per_layer) out_per_layer->assign(n_layers, 0.0);
    double total_hit = 0.0;
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t k = (l < slots.size()) ? std::min(slots[l], ranked[l].size()) : 0u;
        double layer_hit = 0.0;
        for (std::size_t j = 0; j < k; ++j) layer_hit += ranked[l][j].prob;
        layer_hit = std::min(1.0, layer_hit);
        if (out_per_layer) (*out_per_layer)[l] = layer_hit;
        total_hit += layer_hit;
    }
    return total_hit / static_cast<double>(n_layers);
}

}  // namespace detail

inline LayerKnapsackPlan plan_layer_knapsack_cache(
    const LayerKnapsackConfig& cfg,
    const std::vector<std::vector<double>>& freq,
    const std::vector<std::uint64_t>& blob_bytes) {
    LayerKnapsackPlan plan;
    plan.enabled = cfg.use_env_gate ? layer_knapsack_cache_enabled() : cfg.force_enable;
    plan.n_layers = cfg.n_layers;
    plan.n_experts = cfg.n_experts;
    plan.vram_budget_bytes = cfg.vram_budget_bytes;
    plan.delta_kld = 0.0;

    if (cfg.n_layers == 0 || cfg.n_experts == 0) return plan;

    const std::size_t n_layers = cfg.n_layers;
    const std::size_t n_experts = cfg.n_experts;
    const std::size_t max_slots =
        (cfg.max_slots_per_layer == 0 || cfg.max_slots_per_layer > n_experts)
            ? n_experts
            : cfg.max_slots_per_layer;
    const std::size_t min_slots = std::min(cfg.min_slots_per_layer, max_slots);
    auto cost_of = [&](std::size_t l) noexcept -> std::uint64_t {
        return (l < blob_bytes.size()) ? blob_bytes[l] : 0ull;
    };

    const auto ranked = detail::normalize_and_rank(n_layers, n_experts, freq);

    // 1. Uniform baseline allocation (strictly within vram_budget_bytes).
    plan.uniform_slots_per_layer.assign(n_layers, 0);
    std::uint64_t total_layer_stride = 0;
    bool stride_overflow = false;
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::uint64_t c = cost_of(l);
        if (c == 0) {
            plan.uniform_slots_per_layer[l] = max_slots;
        } else if (total_layer_stride > (std::numeric_limits<std::uint64_t>::max)() - c) {
            stride_overflow = true;
        } else {
            total_layer_stride += c;
        }
    }

    std::uint64_t uniform_used = 0;
    if (total_layer_stride > 0 && !stride_overflow) {
        const std::size_t base_k = static_cast<std::size_t>(
            std::min<std::uint64_t>(cfg.vram_budget_bytes / total_layer_stride, max_slots));
        for (std::size_t l = 0; l < n_layers; ++l) {
            const std::uint64_t c = cost_of(l);
            if (c > 0) {
                plan.uniform_slots_per_layer[l] = base_k;
                uniform_used += static_cast<std::uint64_t>(base_k) * c;
            }
        }
    }
    if (uniform_used <= cfg.vram_budget_bytes) {
        std::uint64_t rem = cfg.vram_budget_bytes - uniform_used;
        for (std::size_t l = 0; l < n_layers; ++l) {
            const std::uint64_t c = cost_of(l);
            if (c > 0 && plan.uniform_slots_per_layer[l] < max_slots && c <= rem) {
                plan.uniform_slots_per_layer[l] += 1;
                uniform_used += c;
                rem -= c;
            }
        }
    }
    plan.uniform_used_bytes = uniform_used;
    plan.uniform_hit_rate = detail::evaluate_hit_rate(
        ranked, plan.uniform_slots_per_layer, plan.enabled ? nullptr : &plan.layer_hit_rates);

    // 2. Exact concave-knapsack max-heap allocation over (marginal_prob / blob_bytes[L]).
    plan.knapsack_slots_per_layer.assign(n_layers, 0);
    std::uint64_t knapsack_used = 0;
    const std::size_t feasible_floor =
        (min_slots > 0 && total_layer_stride > 0 && !stride_overflow)
            ? static_cast<std::size_t>(
                  std::min<std::uint64_t>(cfg.vram_budget_bytes / total_layer_stride, min_slots))
            : 0u;

    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::uint64_t c = cost_of(l);
        if (c == 0) {
            plan.knapsack_slots_per_layer[l] = max_slots;
        } else if (feasible_floor > 0) {
            plan.knapsack_slots_per_layer[l] = feasible_floor;
            knapsack_used += static_cast<std::uint64_t>(feasible_floor) * c;
        }
    }

    std::uint64_t rem_bytes = cfg.vram_budget_bytes - knapsack_used;
    std::vector<detail::HeapCandidate> heap_buf;
    heap_buf.reserve(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::uint64_t c = cost_of(l);
        const std::size_t next_slot = plan.knapsack_slots_per_layer[l];
        if (c > 0 && next_slot < max_slots && c <= rem_bytes) {
            const double mp = ranked[l][next_slot].prob;
            heap_buf.push_back(detail::HeapCandidate{mp / static_cast<double>(c), mp, c, l});
        }
    }
    std::priority_queue<detail::HeapCandidate, std::vector<detail::HeapCandidate>> heap(
        std::less<detail::HeapCandidate>(), std::move(heap_buf));

    while (!heap.empty()) {
        const detail::HeapCandidate top = heap.top();
        heap.pop();
        if (top.cost > rem_bytes) continue;

        const std::size_t next_slot = ++plan.knapsack_slots_per_layer[top.layer];
        knapsack_used += top.cost;
        rem_bytes -= top.cost;

        if (next_slot < max_slots && top.cost <= rem_bytes) {
            const double mp = ranked[top.layer][next_slot].prob;
            heap.push(detail::HeapCandidate{mp / static_cast<double>(top.cost), mp, top.cost, top.layer});
        }
    }

    plan.knapsack_used_bytes = knapsack_used;
    plan.knapsack_hit_rate = detail::evaluate_hit_rate(
        ranked, plan.knapsack_slots_per_layer, plan.enabled ? &plan.layer_hit_rates : nullptr);

    const double uniform_miss = std::max(0.0, 1.0 - plan.uniform_hit_rate);
    const double knapsack_miss = std::max(0.0, 1.0 - plan.knapsack_hit_rate);
    plan.miss_reduction_pct =
        (uniform_miss > 1e-15) ? (100.0 * (uniform_miss - knapsack_miss) / uniform_miss) : 0.0;

    // 3. Materialize active plan (respecting opt-in gate).
    plan.slots_per_layer = plan.enabled ? plan.knapsack_slots_per_layer : plan.uniform_slots_per_layer;
    plan.active_used_bytes = plan.enabled ? plan.knapsack_used_bytes : plan.uniform_used_bytes;
    plan.active_hit_rate = plan.enabled ? plan.knapsack_hit_rate : plan.uniform_hit_rate;

    plan.resident_experts.resize(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t k = plan.slots_per_layer[l];
        plan.resident_experts[l].resize(k);
        for (std::size_t j = 0; j < k; ++j) plan.resident_experts[l][j] = ranked[l][j].id;
    }
    return plan;
}

}  // namespace strata::core
