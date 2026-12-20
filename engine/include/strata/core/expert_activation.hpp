#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::core {

inline constexpr std::size_t kExpertActivationCacheLineBytes = 64u;

// Call only in a window with at least one CPU job, after peer/remote ownership is final.
// Exactly -1 consumes an activation (including a cold job that lands in a later pass).
// -2 is a zeroed tail, and all nonnegative routes are handled outside the CPU pool.
inline bool expert_activation_needed(const std::int32_t* row, std::int64_t k, bool dump, bool remote_opt) noexcept {
    if (row == nullptr || k <= 0) return false;
    if (!dump) return std::find(row, row + k, -1) != row + k;
    // Research dumps historically recorded every row except fully offloaded rows
    // under --remote-expert-opt. Retain that sample population, including skipped tails.
    return !remote_opt || std::any_of(row, row + k, [](std::int32_t v) { return v < 0; });
}

// Count exact CPU-miss activations (-1) in a single token's top-k routing row (zero-allocation).
inline std::int64_t expert_activation_miss_count(const std::int32_t* row, std::int64_t k) noexcept {
    if (row == nullptr || k <= 0) return 0;
    int64_t misses = 0;
    for (int64_t i = 0; i < k; ++i) {
        if (row[i] == -1) ++misses;
    }
    return misses;
}

// Zen 5 64B cache-line aligned per-layer miss-latency & hit-rate accumulator for learned placement.
struct alignas(kExpertActivationCacheLineBytes) LayerMissLatencyStats {
    std::uint64_t total_routes = 0;
    std::uint64_t miss_routes = 0;
    double ewma_miss_latency_us = 0.0;
    double ewma_alpha = 0.125;

    void record(std::uint64_t routes, std::uint64_t misses, double observed_miss_latency_us) noexcept {
        const std::uint64_t clamped_misses = std::min(misses, routes);
        total_routes += routes;
        miss_routes += clamped_misses;
        if (clamped_misses > 0 && std::isfinite(observed_miss_latency_us) && observed_miss_latency_us > 0.0) {
            if (!std::isfinite(ewma_miss_latency_us) || ewma_miss_latency_us <= 0.0) {
                ewma_miss_latency_us = observed_miss_latency_us;
            } else {
                const double alpha = (std::isfinite(ewma_alpha) && ewma_alpha > 0.0 && ewma_alpha <= 1.0)
                                         ? ewma_alpha
                                         : 0.125;
                ewma_miss_latency_us += alpha * (observed_miss_latency_us - ewma_miss_latency_us);
            }
        }
    }

    double miss_rate() const noexcept {
        return (total_routes > 0) ? (static_cast<double>(miss_routes) / static_cast<double>(total_routes)) : 0.0;
    }

    double effective_miss_latency_us(double fallback_us = 1.0) const noexcept {
        return (std::isfinite(ewma_miss_latency_us) && ewma_miss_latency_us > 0.0)
                   ? ewma_miss_latency_us
                   : ((std::isfinite(fallback_us) && fallback_us > 0.0) ? fallback_us : 1.0);
    }
};

}  // namespace strata::core
