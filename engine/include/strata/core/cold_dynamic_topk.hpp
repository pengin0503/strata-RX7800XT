#pragma once
#ifndef STRATA_CORE_COLD_DYNAMIC_TOPK_HPP
#define STRATA_CORE_COLD_DYNAMIC_TOPK_HPP
// engine/include/strata/core/cold_dynamic_topk.hpp
//
// PR #18 Package K1: Fixed-Baseline KLD-Gated Cold-Miss-Only Dynamic Top-K Pruning
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Qwen4-35B-A3B
// Opt-in default OFF via STRATA_COLD_DYNAMIC_TOPK=1 (Delta-KLD = 0.0 when disabled).
// Never prunes VRAM-resident hot experts; prunes at most max_cold_drops tail cold
// experts below weight_threshold while keeping >= min_active_experts, then renormalizes.

#include "strata/common/moe_hotset_and_trustkl.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace strata::core {

inline bool cold_dynamic_topk_enabled() noexcept {
    return strata::common::trustkl_enabled_from_env();
}

inline bool is_qwen4_cold_topk_weight_quant_allowed(std::string_view weight_quant) noexcept {
    return strata::common::is_weight_quant_allowed(
        strata::common::ModelFamilyPolicy::Qwen4_35B_A3B, weight_quant);
}

struct ColdDynamicTopKConfig {
    bool enabled = false;
    int base_top_k = 8;
    int max_cold_drops = 2;
    int min_active_experts = 6;
    double weight_threshold = 0.025;
    double delta_kld_when_disabled = strata::common::kDefaultOptInDeltaKld;

    static ColdDynamicTopKConfig from_env() noexcept {
        const auto qwen_cfg =
            strata::common::TrustKlDynamicPruner::Config::qwen4(cold_dynamic_topk_enabled());
        ColdDynamicTopKConfig cfg;
        cfg.enabled = qwen_cfg.enabled;
        cfg.base_top_k = static_cast<int>(qwen_cfg.top_k);
        cfg.max_cold_drops = static_cast<int>(qwen_cfg.max_drops);
        cfg.min_active_experts = static_cast<int>(qwen_cfg.min_active_experts);
        if (const char* v = strata::common::default_env_lookup("STRATA_COLD_TOPK_MAX_DROPS"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            errno = 0;
            const long long parsed = std::strtoll(v, &end, 10);
            if (errno == 0 && end != v && *end == '\0' && parsed >= 0 && parsed <= 8) {
                cfg.max_cold_drops = static_cast<int>(parsed);
            }
        }
        if (const char* v = strata::common::default_env_lookup("STRATA_COLD_TOPK_MIN_ACTIVE"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            errno = 0;
            const long long parsed = std::strtoll(v, &end, 10);
            if (errno == 0 && end != v && *end == '\0' && parsed >= 1 && parsed <= 32) {
                cfg.min_active_experts = static_cast<int>(parsed);
            }
        }
        if (const char* v = strata::common::default_env_lookup("STRATA_COLD_TOPK_MIN_WEIGHT"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            const double parsed = std::strtod(v, &end);
            if (end != v && *end == '\0' && std::isfinite(parsed) && parsed > 0.0 && parsed < 1.0) cfg.weight_threshold = parsed;
        }
        return cfg;
    }

    strata::common::TrustKlDynamicPruner::Config to_trustkl_config() const noexcept {
        auto cfg = strata::common::TrustKlDynamicPruner::Config::qwen4(enabled);
        cfg.top_k = static_cast<std::uint32_t>(base_top_k > 0 ? base_top_k : 8);
        cfg.min_active_experts = static_cast<std::uint32_t>(
            min_active_experts > 0 ? min_active_experts : 1);
        cfg.max_drops = static_cast<std::uint32_t>(
            max_cold_drops >= 0 ? max_cold_drops : 0);
        return cfg;
    }

    static bool is_weight_quant_allowed(std::string_view weight_quant) noexcept {
        return strata::common::is_weight_quant_allowed(
            strata::common::ModelFamilyPolicy::Qwen4_35B_A3B, weight_quant);
    }
};

struct RoutedExpertCandidate {
    int expert_id = 0;
    double weight = 0.0;
    bool is_vram_hot = false;
};

struct ColdDynamicTopKResult {
    std::vector<RoutedExpertCandidate> kept_experts;
    std::vector<int> dropped_cold_expert_ids;
    int input_hot_count = 0;
    int kept_hot_count = 0;
    int input_cold_count = 0;
    int kept_cold_count = 0;
    int dropped_cold_count = 0;
    double dropped_weight_mass = 0.0;
    double renormalized_weight_sum = 0.0;
    double routing_kld_estimate = 0.0;
    bool pruning_applied = false;
};

/// Host reference matching `kernels::route_cold_dynamic_topk` on a verify window of `n_tok` rows (`k` routed experts/row).
/// VRAM-resident hot experts (`res_layer[e] >= 0`) are NEVER pruned. Up to `cfg.max_cold_drops` CPU-offloaded cold
/// experts (`res_layer[e] < 0`) with normalized weight `< cfg.weight_threshold` are pruned per token (keeping at least
/// `cfg.min_active_experts` active), marked `ids[i] = -1` / `weights[i] = 0.0f`, and remaining weights are rescaled to
/// preserve each token's original router weight sum. Returns total pruned entries across the window.
inline int prune_cold_tail_window_host(int32_t* ids, float* weights, const int32_t* res_layer,
                                       int n_tok, int k, int n_expert,
                                       const ColdDynamicTopKConfig& cfg) noexcept {
    if (!cfg.enabled || ids == nullptr || weights == nullptr || res_layer == nullptr ||
        n_tok <= 0 || k <= 0 || k > 32 || n_expert <= 0 || cfg.max_cold_drops <= 0) {
        return 0;
    }
    int total_dropped = 0;
    for (int t = 0; t < n_tok; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(k);
        int32_t* row_ids = ids + row_off;
        float* row_w = weights + row_off;
        if (!std::isfinite(cfg.weight_threshold) || cfg.weight_threshold <= 0.0 || cfg.weight_threshold >= 1.0) return 0;
        const int min_active = std::max(0, cfg.min_active_experts);
        const int max_drops = std::max(0, cfg.max_cold_drops);
        float orig_sum = 0.0f;
        int active = 0;
        for (int r = 0; r < k; ++r) {
            if (row_ids[r] >= 0 && row_ids[r] < n_expert && std::isfinite(row_w[r]) && row_w[r] > 0.0f) {
                orig_sum += row_w[r];
                ++active;
            }
        }
        if (!std::isfinite(orig_sum) || orig_sum <= 0.0f || active <= min_active) continue;
        const int allowed = std::min(max_drops, active - min_active);
        const float thresh_abs = static_cast<float>(cfg.weight_threshold) * orig_sum;
        if (!std::isfinite(thresh_abs) || thresh_abs <= 0.0f) continue;
        bool dropped[32] = {};
        int drops = 0;
        for (int step = 0; step < allowed; ++step) {
            int best_r = -1;
            float best_w = 0.0f;
            int32_t best_id = 0;
            for (int r = 0; r < k; ++r) {
                if (dropped[r]) continue;
                const int32_t eid = row_ids[r];
                if (eid < 0 || eid >= n_expert) continue;
                if (res_layer[eid] >= 0) continue;  // VRAM-resident hot expert: NEVER prune
                const float wr = row_w[r];
                if (!std::isfinite(wr) || wr <= 0.0f || !(wr < thresh_abs)) continue;
                if (best_r < 0 || wr < best_w || (wr == best_w && eid < best_id)) {
                    best_r = r;
                    best_w = wr;
                    best_id = eid;
                }
            }
            if (best_r < 0) break;
            dropped[best_r] = true;
            ++drops;
        }
        if (drops == 0) continue;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            if (dropped[r]) {
                row_ids[r] = -1;
                row_w[r] = 0.0f;
            } else if (row_ids[r] >= 0 && row_ids[r] < n_expert && std::isfinite(row_w[r]) && row_w[r] > 0.0f) {
                kept_sum += row_w[r];
            }
        }
        if (std::isfinite(kept_sum) && kept_sum > 0.0f) {
            const float scale = orig_sum / kept_sum;
            if (std::isfinite(scale)) {
                for (int r = 0; r < k; ++r) {
                    if (!dropped[r] && row_ids[r] >= 0 && row_ids[r] < n_expert && std::isfinite(row_w[r]) && row_w[r] > 0.0f) {
                        row_w[r] *= scale;
                    }
                }
            }
        }
        total_dropped += drops;
    }
    return total_dropped;
}

inline ColdDynamicTopKResult prune_cold_tail_experts(
    const std::vector<RoutedExpertCandidate>& candidates,
    const ColdDynamicTopKConfig& cfg) {
    ColdDynamicTopKResult res;
    if (candidates.empty()) return res;

    // Normalize input weights to form the exact top-K baseline distribution.
    std::vector<RoutedExpertCandidate> normalized = candidates;
    double total_weight = 0.0;
    for (const auto& c : normalized) {
        if (std::isfinite(c.weight) && c.weight > 0.0) total_weight += c.weight;
    }
    const bool valid_total = std::isfinite(total_weight) && total_weight > 0.0;
    const double uniform = 1.0 / static_cast<double>(normalized.size());
    for (auto& c : normalized) {
        c.weight = valid_total
                       ? ((std::isfinite(c.weight) && c.weight > 0.0) ? (c.weight / total_weight) : 0.0)
                       : uniform;
        if (c.is_vram_hot) {
            ++res.input_hot_count;
        } else {
            ++res.input_cold_count;
        }
    }

    // Opt-in OFF fast path: exact baseline, zero pruning, Delta-KLD = 0.0.
    if (!cfg.enabled) {
        res.kept_experts = std::move(normalized);
        res.kept_hot_count = res.input_hot_count;
        res.kept_cold_count = res.input_cold_count;
        res.renormalized_weight_sum = 1.0;
        return res;
    }

    // Collect indices of eligible CPU-offloaded cold experts strictly below threshold.
    // VRAM-resident hot experts are NEVER added to eligible_cold_indices.
    std::vector<std::size_t> eligible_cold_indices;
    eligible_cold_indices.reserve(normalized.size());
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        if (!normalized[i].is_vram_hot && normalized[i].weight < cfg.weight_threshold) {
            eligible_cold_indices.push_back(i);
        }
    }

    // Sort tail-first (smallest router weight first; deterministic tie-break by expert_id).
    std::sort(eligible_cold_indices.begin(), eligible_cold_indices.end(),
              [&normalized](std::size_t a, std::size_t b) {
                  if (normalized[a].weight != normalized[b].weight) {
                      return normalized[a].weight < normalized[b].weight;
                  }
                  return normalized[a].expert_id < normalized[b].expert_id;
              });

    const std::size_t min_active_sz = static_cast<std::size_t>(std::max(0, cfg.min_active_experts));
    const std::size_t floor_drops_sz =
        (normalized.size() > min_active_sz) ? (normalized.size() - min_active_sz) : 0U;
    const std::size_t max_drops_sz = static_cast<std::size_t>(std::max(0, cfg.max_cold_drops));
    const int allowed_drops = static_cast<int>(std::min(max_drops_sz, floor_drops_sz));

    std::vector<bool> drop_mask(normalized.size(), false);
    int drops = 0;
    for (std::size_t idx : eligible_cold_indices) {
        if (drops >= allowed_drops) break;
        drop_mask[idx] = true;
        res.dropped_cold_expert_ids.push_back(normalized[idx].expert_id);
        res.dropped_weight_mass += normalized[idx].weight;
        ++drops;
    }

    double kept_weight_sum = 0.0;
    res.kept_experts.reserve(normalized.size() - static_cast<std::size_t>(drops));
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        if (drop_mask[i]) continue;
        res.kept_experts.push_back(normalized[i]);
        kept_weight_sum += normalized[i].weight;
        if (normalized[i].is_vram_hot) {
            ++res.kept_hot_count;
        } else {
            ++res.kept_cold_count;
        }
    }

    // Renormalize remaining weights to sum to 1.0.
    if (kept_weight_sum > 0.0) {
        double verify_sum = 0.0;
        for (auto& c : res.kept_experts) {
            c.weight /= kept_weight_sum;
            verify_sum += c.weight;
        }
        res.renormalized_weight_sum = verify_sum;
    }

    res.dropped_cold_count = drops;
    res.pruning_applied = (drops > 0);
    if (drops > 0 && kept_weight_sum > 0.0) {
        res.routing_kld_estimate = 0.5 * res.dropped_weight_mass * res.dropped_weight_mass;
    }
    return res;
}

struct Qwen4ColdPruningSimConfig {
    int num_layers = 40;
    int num_tokens = 64;
    int top_k = 8;
    int vocab_channels = 64;
    // Per-cold-expert CPU DDR5 GEMV cost on RX 7800 XT host (3.50 MiB @ 53.75 GB/s ≈ 0.0683 ms).
    double ms_per_cold_expert_miss = 0.0683;
    ColdDynamicTopKConfig pruning_cfg{};
};

struct Qwen4ColdPruningSimReport {
    int layers_simulated = 0;
    int tokens_simulated = 0;
    int total_hot_experts_seen = 0;
    int total_hot_experts_preserved = 0;
    int baseline_cold_misses = 0;
    int pruned_cold_misses = 0;
    int cold_misses_eliminated = 0;
    double cold_miss_reduction_pct = 0.0;
    double estimated_ms_per_tok_saved = 0.0;
    double delta_kld_vs_fixed_baseline = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

namespace detail {

inline std::uint64_t splitmix64_hash(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double hash_unit_01(std::uint64_t seed) noexcept {
    return static_cast<double>(splitmix64_hash(seed) & 0xFFFFFFFFULL) / 4294967295.0;  // [0.0, 1.0]
}

inline double hash_unit_signed(std::uint64_t seed) noexcept {
    return 2.0 * hash_unit_01(seed) - 1.0;  // [-1.0, +1.0]
}

inline std::vector<double> softmax_stable(const std::vector<double>& logits) {
    std::vector<double> probs(logits.size(), 0.0);
    if (logits.empty()) return probs;
    double max_v = -std::numeric_limits<double>::infinity();
    for (double x : logits) {
        if (!std::isfinite(x)) return probs;
        if (x > max_v) max_v = x;
    }
    if (!std::isfinite(max_v)) return probs;
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_v);
        sum += probs[i];
    }
    if (std::isfinite(sum) && sum > 0.0) {
        for (double& p : probs) p /= sum;
    }
    return probs;
}

inline double kl_divergence(const std::vector<double>& p_base,
                            const std::vector<double>& p_test) noexcept {
    if (p_base.size() != p_test.size()) return 0.0;
    double kl = 0.0;
    constexpr double kEps = 1e-15;
    for (std::size_t i = 0; i < p_base.size(); ++i) {
        const double p = p_base[i];
        const double q = p_test[i];
        if (std::isfinite(p) && std::isfinite(q) && p > kEps) {
            kl += p * std::log(p / std::max(kEps, q));
        }
    }
    return (kl < 0.0) ? 0.0 : kl;
}

}  // namespace detail

inline Qwen4ColdPruningSimReport simulate_qwen4_40layer_cold_pruning(
    const Qwen4ColdPruningSimConfig& sim_cfg) {
    Qwen4ColdPruningSimReport report;
    report.layers_simulated = sim_cfg.num_layers;
    report.tokens_simulated = sim_cfg.num_tokens;

    constexpr std::array<double, 8> kBaseTop8Profile = {
        0.310, 0.220, 0.165, 0.115, 0.085, 0.068, 0.021, 0.016};

    if (sim_cfg.num_layers <= 0 || sim_cfg.num_tokens <= 0 || sim_cfg.top_k <= 0) {
        return report;
    }
    const int V = std::max(8, sim_cfg.vocab_channels);
    const double layer_residual_scale = 1.0 / std::sqrt(static_cast<double>(sim_cfg.num_layers));
    ColdDynamicTopKConfig exact_cfg = sim_cfg.pruning_cfg;
    exact_cfg.enabled = false;
    double total_token_kld = 0.0;

    for (int tok = 0; tok < sim_cfg.num_tokens; ++tok) {
        std::vector<double> base_logits(static_cast<std::size_t>(V), 0.0);
        for (int v = 0; v < V; ++v) {
            base_logits[static_cast<std::size_t>(v)] =
                1.40 * detail::hash_unit_signed(static_cast<std::uint64_t>(tok) * 1009ULL +
                                                static_cast<std::uint64_t>(v) * 17ULL);
        }
        std::vector<double> pruned_logits = base_logits;

        for (int layer = 0; layer < sim_cfg.num_layers; ++layer) {
            std::vector<RoutedExpertCandidate> layer_candidates;
            layer_candidates.reserve(static_cast<std::size_t>(sim_cfg.top_k));

            for (int r = 0; r < sim_cfg.top_k; ++r) {
                const std::uint64_t seed =
                    static_cast<std::uint64_t>(tok) * 131071ULL +
                    static_cast<std::uint64_t>(layer) * 1031ULL +
                    static_cast<std::uint64_t>(r) * 37ULL;
                const int expert_id = static_cast<int>(detail::splitmix64_hash(seed) % 128ULL);
                const double jitter = 0.85 + 0.30 * detail::hash_unit_01(seed + 7ULL);
                const double w = kBaseTop8Profile[static_cast<std::size_t>(r % 8)] * jitter;
                const double hot_prob = (r < 4) ? 0.72 : ((r < 6) ? 0.45 : 0.28);
                layer_candidates.push_back(RoutedExpertCandidate{
                    expert_id, w, detail::hash_unit_01(seed + 13ULL) < hot_prob});
            }

            const ColdDynamicTopKResult base_res = prune_cold_tail_experts(layer_candidates, exact_cfg);
            const ColdDynamicTopKResult pruned_res =
                prune_cold_tail_experts(layer_candidates, sim_cfg.pruning_cfg);

            report.total_hot_experts_seen += pruned_res.input_hot_count;
            report.total_hot_experts_preserved += pruned_res.kept_hot_count;
            report.baseline_cold_misses += base_res.input_cold_count;
            report.pruned_cold_misses += pruned_res.kept_cold_count;

            auto accumulate_experts = [&](const std::vector<RoutedExpertCandidate>& experts,
                                          std::vector<double>& logits) {
                for (const auto& e : experts) {
                    const double scale = 0.35 * layer_residual_scale * e.weight;
                    const std::uint64_t base_seed =
                        static_cast<std::uint64_t>(layer) * 65537ULL +
                        static_cast<std::uint64_t>(e.expert_id) * 257ULL;
                    for (int v = 0; v < V; ++v) {
                        logits[static_cast<std::size_t>(v)] +=
                            scale * detail::hash_unit_signed(base_seed + static_cast<std::uint64_t>(v) * 13ULL);
                    }
                }
            };
            accumulate_experts(base_res.kept_experts, base_logits);
            accumulate_experts(pruned_res.kept_experts, pruned_logits);
        }

        total_token_kld += detail::kl_divergence(
            detail::softmax_stable(base_logits), detail::softmax_stable(pruned_logits));
    }

    report.cold_misses_eliminated = report.baseline_cold_misses - report.pruned_cold_misses;
    if (sim_cfg.pruning_cfg.enabled) {
        if (report.baseline_cold_misses > 0) {
            report.cold_miss_reduction_pct =
                100.0 * static_cast<double>(report.cold_misses_eliminated) /
                static_cast<double>(report.baseline_cold_misses);
        }
        if (sim_cfg.num_tokens > 0) {
            const double inv_tokens = 1.0 / static_cast<double>(sim_cfg.num_tokens);
            report.estimated_ms_per_tok_saved =
                static_cast<double>(report.cold_misses_eliminated) * inv_tokens *
                sim_cfg.ms_per_cold_expert_miss;
            report.delta_kld_vs_fixed_baseline = total_token_kld * inv_tokens;
        }
    }

    report.kld_tier = classify_fixed_baseline_kld(report.delta_kld_vs_fixed_baseline);
    return report;
}

}  // namespace strata::core

#endif  // STRATA_CORE_COLD_DYNAMIC_TOPK_HPP
