#ifndef STRATA_COMMON_MOE_HOTSET_AND_TRUSTKL_HPP
#define STRATA_COMMON_MOE_HOTSET_AND_TRUSTKL_HPP
// engine/include/strata/common/moe_hotset_and_trustkl.hpp
//
// Unified pure C++17 header-only MoE expert hotset caching & Trust-KL dynamic pruning
// across Qwen4 (256E, top-8), Gemma4 (128E, top-8), and MiniCPM5 (160E, top-16).
//
// Components:
//   1. Opt-in default-OFF environment guards:
//        - Hotset : STRATA_RX7800XT_HOTSET (alias: STRATA_MINICPM5_HOTSET_REBALANCE)
//        - TrustKL: STRATA_RX7800XT_TRUSTKL (aliases: STRATA_MINICPM5_TRUSTKL_TOPK,
//                                                     STRATA_COLD_DYNAMIC_TOPK)
//   2. MiraHotStageCache: 85% HOT / 15% STAGE probationary cache with configurable
//      promote_threshold (default 2) eliminating thrashing across Qwen4/Gemma4/MiniCPM5.
//   3. ZipfEmaHotsetTracker: O(1) per-access lazy-decay EMA frequency tracker and
//      layer-level hot-expert count solver respecting VRAM caps (15.50 GiB Linux /
//      14.50 GiB Win11).
//   4. TrustKlDynamicPruner: Generic top-K tail pruner supporting (E=256, K=8),
//      (E=128, K=8), and (E=160, K=16). Never prunes VRAM-resident hot experts or
//      high-entropy tokens (H(p)/ln(K) > 0.98), enforces 0.5 * dropped_mass^2 <= 0.005,
//      renormalizes surviving weights to preserve exact original sum (e.g. 1.0 or 3.66),
//      and automatically backs off unmodified if any bound is violated.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <numeric>
#include <utility>
#include <vector>

#include "strata/common/rx7800xt_env_guard.hpp"

namespace strata::common {

// ---------------------------------------------------------------------------
// 1. Opt-in Default-OFF Environment Guards
// ---------------------------------------------------------------------------

inline constexpr const char* kEnvMoeRx7800XtHotset = "STRATA_RX7800XT_HOTSET";
inline constexpr const char* kEnvMinicpm5HotsetRebalance = "STRATA_MINICPM5_HOTSET_REBALANCE";

inline constexpr const char* kEnvRx7800XtTrustKl = "STRATA_RX7800XT_TRUSTKL";
inline constexpr const char* kEnvMinicpm5TrustKlTopK = "STRATA_MINICPM5_TRUSTKL_TOPK";
inline constexpr const char* kEnvColdDynamicTopK = "STRATA_COLD_DYNAMIC_TOPK";

namespace moe_detail {

inline bool is_exact_zero(const char* val) noexcept {
    return val != nullptr && val[0] == '0' && val[1] == '\0';
}

}  // namespace moe_detail

inline bool moe_env_flag_enabled(const char* name) noexcept {
    return is_exact_one(default_env_lookup(name));
}

inline bool hotset_enabled_from_env() noexcept {
    const char* primary = default_env_lookup(kEnvMoeRx7800XtHotset);
    if (is_exact_one(primary)) return true;
    if (moe_detail::is_exact_zero(primary)) return false;
    return is_exact_one(default_env_lookup(kEnvMinicpm5HotsetRebalance));
}

inline bool trustkl_enabled_from_env() noexcept {
    const char* primary = default_env_lookup(kEnvRx7800XtTrustKl);
    if (is_exact_one(primary)) return true;
    if (moe_detail::is_exact_zero(primary)) return false;
    return is_exact_one(default_env_lookup(kEnvMinicpm5TrustKlTopK)) ||
           is_exact_one(default_env_lookup(kEnvColdDynamicTopK));
}

// ---------------------------------------------------------------------------
// Unified Model Geometry Presets (Qwen4 / Gemma4 / MiniCPM5)
// ---------------------------------------------------------------------------

enum class MoeArchPreset : std::uint8_t {
    Custom = 0,
    Qwen4_256E_Top8 = 1,
    Gemma4_128E_Top8 = 2,
    MiniCPM5_160E_Top16 = 3,
};

struct MoeArchSpec {
    MoeArchPreset preset = MoeArchPreset::Custom;
    std::uint32_t n_layers = 40;
    std::uint32_t n_experts = 256;
    std::uint32_t top_k = 8;
    double routed_scaling_factor = 1.0;

    static constexpr MoeArchSpec qwen4(std::uint32_t layers = 40) noexcept {
        return MoeArchSpec{MoeArchPreset::Qwen4_256E_Top8, layers, 256, 8, 1.0};
    }

    static constexpr MoeArchSpec gemma4(std::uint32_t layers = 40) noexcept {
        return MoeArchSpec{MoeArchPreset::Gemma4_128E_Top8, layers, 128, 8, 1.0};
    }

    static constexpr MoeArchSpec minicpm5(std::uint32_t layers = 40) noexcept {
        return MoeArchSpec{MoeArchPreset::MiniCPM5_160E_Top16, layers, 160, 16, 3.66};
    }
};

// ---------------------------------------------------------------------------
// 2. MiraHotStageCache (85% HOT / 15% STAGE Probationary Cache)
// ---------------------------------------------------------------------------

class MiraHotStageCache {
public:
    enum class SlotTier : std::uint8_t {
        Cold = 0,
        Stage = 1,
        Hot = 2,
    };

    enum class AccessOutcome : std::uint8_t {
        Invalid = 0,
        HitHot = 1,
        HitStage = 2,
        PromotedToHot = 3,
        MissCold = 4,
    };

    struct LayerSplit {
        std::uint32_t total_capacity = 0;
        std::uint32_t hot_capacity = 0;
        std::uint32_t stage_capacity = 0;
    };

    struct CacheStats {
        std::uint64_t hot_hits = 0;
        std::uint64_t stage_hits = 0;
        std::uint64_t cold_misses = 0;
        std::uint64_t promotions = 0;
        std::uint64_t stage_evictions = 0;
        std::uint64_t hot_evictions = 0;

        double hit_rate() const noexcept {
            const std::uint64_t total = hot_hits + stage_hits + cold_misses;
            if (total == 0) return 0.0;
            return static_cast<double>(hot_hits + stage_hits) / static_cast<double>(total);
        }
    };

    MiraHotStageCache(std::uint32_t n_layers,
                      std::uint32_t n_experts,
                      double hot_ratio = 0.85,
                      std::uint32_t promote_threshold = 2,
                      std::uint32_t default_layer_capacity = 0)
        : n_layers_(n_layers),
          n_experts_(n_experts),
          hot_ratio_(clamp_hot_ratio(hot_ratio)),
          promote_threshold_(std::max<std::uint32_t>(1u, promote_threshold)),
          total_slots_(static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts)),
          tiers_(total_slots_, SlotTier::Cold),
          stage_hits_(total_slots_, 0),
          last_touch_(total_slots_, 0),
          splits_(n_layers, compute_split(default_layer_capacity)),
          hot_members_(n_layers),
          stage_members_(n_layers) {}

    std::uint32_t n_layers() const noexcept { return n_layers_; }
    std::uint32_t n_experts() const noexcept { return n_experts_; }
    double hot_ratio() const noexcept { return hot_ratio_; }
    std::uint32_t promote_threshold() const noexcept { return promote_threshold_; }
    const CacheStats& stats() const noexcept { return stats_; }

    LayerSplit layer_split(std::uint32_t layer) const noexcept {
        return (layer < n_layers_) ? splits_[layer] : LayerSplit{};
    }

    void set_layer_capacity(std::uint32_t layer, std::uint32_t total_capacity) {
        if (layer >= n_layers_) return;
        const LayerSplit target = compute_split(total_capacity);
        splits_[layer] = target;

        while (hot_members_[layer].size() > target.hot_capacity) {
            evict_lru_from(layer, hot_members_[layer], SlotTier::Hot);
            ++stats_.hot_evictions;
        }
        while (stage_members_[layer].size() > target.stage_capacity) {
            evict_lru_from(layer, stage_members_[layer], SlotTier::Stage);
            ++stats_.stage_evictions;
        }
    }

    void set_layer_capacities(const std::vector<std::uint32_t>& capacities) {
        const std::uint32_t limit = std::min<std::uint32_t>(
            n_layers_, static_cast<std::uint32_t>(capacities.size()));
        for (std::uint32_t l = 0; l < limit; ++l) {
            set_layer_capacity(l, capacities[l]);
        }
    }

    SlotTier tier_of(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return valid_index(layer, expert) ? tiers_[flat_index(layer, expert)] : SlotTier::Cold;
    }

    bool is_hot(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return tier_of(layer, expert) == SlotTier::Hot;
    }

    bool is_stage(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return tier_of(layer, expert) == SlotTier::Stage;
    }

    bool is_resident(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return tier_of(layer, expert) != SlotTier::Cold;
    }

    std::size_t hot_count(std::uint32_t layer) const noexcept {
        return (layer < n_layers_) ? hot_members_[layer].size() : 0u;
    }

    std::size_t stage_count(std::uint32_t layer) const noexcept {
        return (layer < n_layers_) ? stage_members_[layer].size() : 0u;
    }

    // Seed/pin an expert directly into HOT (e.g. startup Zipf warm-up).
    bool seed_hot(std::uint32_t layer, std::uint32_t expert) {
        if (!valid_index(layer, expert)) return false;
        const LayerSplit split = splits_[layer];
        if (split.hot_capacity == 0) return false;

        const std::size_t idx = flat_index(layer, expert);
        last_touch_[idx] = ++clock_;

        if (tiers_[idx] == SlotTier::Hot) return true;
        if (tiers_[idx] == SlotTier::Stage) {
            remove_member(stage_members_[layer], expert);
            stage_hits_[idx] = 0;
        }
        admit_to_hot(layer, expert, idx, split.hot_capacity);
        return true;
    }

    AccessOutcome access(std::uint32_t layer, std::uint32_t expert) {
        if (!valid_index(layer, expert)) return AccessOutcome::Invalid;

        const std::size_t idx = flat_index(layer, expert);
        last_touch_[idx] = ++clock_;
        const LayerSplit split = splits_[layer];

        if (tiers_[idx] == SlotTier::Hot) {
            ++stats_.hot_hits;
            return AccessOutcome::HitHot;
        }

        if (tiers_[idx] == SlotTier::Stage) {
            ++stats_.stage_hits;
            if (++stage_hits_[idx] >= promote_threshold_ && split.hot_capacity > 0) {
                remove_member(stage_members_[layer], expert);
                stage_hits_[idx] = 0;
                admit_to_hot(layer, expert, idx, split.hot_capacity);
                ++stats_.promotions;
                return AccessOutcome::PromotedToHot;
            }
            return AccessOutcome::HitStage;
        }

        // Cold miss: admit into probationary STAGE (or HOT only if stage_capacity == 0).
        ++stats_.cold_misses;
        if (split.stage_capacity > 0) {
            if (promote_threshold_ <= 1 && split.hot_capacity > 0) {
                admit_to_hot(layer, expert, idx, split.hot_capacity);
                ++stats_.promotions;
                return AccessOutcome::PromotedToHot;
            }
            if (stage_members_[layer].size() >= split.stage_capacity) {
                evict_lru_from(layer, stage_members_[layer], SlotTier::Stage);
                ++stats_.stage_evictions;
            }
            tiers_[idx] = SlotTier::Stage;
            stage_hits_[idx] = 1;
            stage_members_[layer].push_back(expert);
        } else if (split.hot_capacity > 0) {
            admit_to_hot(layer, expert, idx, split.hot_capacity);
        }
        return AccessOutcome::MissCold;
    }

    void reset() {
        std::fill(tiers_.begin(), tiers_.end(), SlotTier::Cold);
        std::fill(stage_hits_.begin(), stage_hits_.end(), 0);
        std::fill(last_touch_.begin(), last_touch_.end(), 0);
        for (auto& v : hot_members_) v.clear();
        for (auto& v : stage_members_) v.clear();
        clock_ = 0;
        stats_ = CacheStats{};
    }

    void clear_stats() noexcept {
        stats_ = CacheStats{};
    }

private:
    static double clamp_hot_ratio(double r) noexcept {
        return std::isfinite(r) ? std::clamp(r, 0.0, 1.0) : 0.85;
    }

    bool valid_index(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return layer < n_layers_ && expert < n_experts_;
    }

    std::size_t flat_index(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_) +
               static_cast<std::size_t>(expert);
    }

    void admit_to_hot(std::uint32_t layer, std::uint32_t expert,
                      std::size_t idx, std::uint32_t hot_capacity) {
        if (hot_members_[layer].size() >= hot_capacity) {
            evict_lru_from(layer, hot_members_[layer], SlotTier::Hot);
            ++stats_.hot_evictions;
        }
        tiers_[idx] = SlotTier::Hot;
        hot_members_[layer].push_back(expert);
    }

    LayerSplit compute_split(std::uint32_t cap) const noexcept {
        cap = std::min(cap, n_experts_);
        if (cap == 0) return LayerSplit{0, 0, 0};
        if (cap == 1) {
            const std::uint32_t hot = (hot_ratio_ > 0.0) ? 1u : 0u;
            return LayerSplit{1u, hot, 1u - hot};
        }
        std::uint32_t hot = static_cast<std::uint32_t>(
            std::floor(static_cast<double>(cap) * hot_ratio_ + 1e-9));
        if (hot_ratio_ > 0.0 && hot_ratio_ < 1.0) {
            hot = std::clamp<std::uint32_t>(hot, 1u, cap - 1u);
        } else {
            hot = std::min<std::uint32_t>(hot, cap);
        }
        return LayerSplit{cap, hot, cap - hot};
    }

    static void remove_member(std::vector<std::uint32_t>& members, std::uint32_t expert) noexcept {
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (members[i] == expert) {
                members[i] = members.back();
                members.pop_back();
                return;
            }
        }
    }

    void evict_lru_from(std::uint32_t layer,
                        std::vector<std::uint32_t>& members,
                        SlotTier expected_tier) noexcept {
        if (members.empty()) return;
        std::size_t victim_pos = 0;
        std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
        const std::size_t base = static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_);
        for (std::size_t i = 0; i < members.size(); ++i) {
            const std::uint64_t t = last_touch_[base + members[i]];
            if (t < oldest_tick) {
                oldest_tick = t;
                victim_pos = i;
            }
        }
        const std::size_t victim_idx = base + members[victim_pos];
        if (tiers_[victim_idx] == expected_tier) {
            tiers_[victim_idx] = SlotTier::Cold;
            stage_hits_[victim_idx] = 0;
        }
        members[victim_pos] = members.back();
        members.pop_back();
    }

    std::uint32_t n_layers_ = 0;
    std::uint32_t n_experts_ = 0;
    double hot_ratio_ = 0.85;
    std::uint32_t promote_threshold_ = 2;
    std::size_t total_slots_ = 0;
    std::uint64_t clock_ = 0;
    std::vector<SlotTier> tiers_;
    std::vector<std::uint32_t> stage_hits_;
    std::vector<std::uint64_t> last_touch_;
    std::vector<LayerSplit> splits_;
    std::vector<std::vector<std::uint32_t>> hot_members_;
    std::vector<std::vector<std::uint32_t>> stage_members_;
    CacheStats stats_{};
};

// ---------------------------------------------------------------------------
// 3. ZipfEmaHotsetTracker (O(1) EMA + Layer-Level VRAM-Capped Hotset Solver)
// ---------------------------------------------------------------------------

class ZipfEmaHotsetTracker {
public:
    enum class OsPlatform : std::uint8_t {
        Linux = 0,
        Win11 = 1,
    };

    static constexpr double kLinuxVramCapGiB = kLinuxRocmVramCapGiB;       // 15.50 GiB
    static constexpr double kWin11VramCapGiB = kWin11WddmVramCapGiB;       // 14.50 GiB
    static constexpr double kGiBToMiB = 1024.0;
    static constexpr double kLinuxVramCapMiB = static_cast<double>(kLinuxRocmVramCapMiB);  // 15872.0 MiB
    static constexpr double kWin11VramCapMiB = static_cast<double>(kWin11WddmVramCapMiB);  // 14848.0 MiB

    static constexpr OsPlatform default_platform() noexcept {
#if defined(_WIN32)
        return OsPlatform::Win11;
#else
        return OsPlatform::Linux;
#endif
    }

    static constexpr double vram_cap_gib(OsPlatform platform) noexcept {
        return (platform == OsPlatform::Win11) ? kWin11VramCapGiB : kLinuxVramCapGiB;
    }

    static constexpr double vram_cap_mib(OsPlatform platform) noexcept {
        return (platform == OsPlatform::Win11) ? kWin11VramCapMiB : kLinuxVramCapMiB;
    }

    struct HotsetPlan {
        std::vector<std::uint32_t> layer_hot_counts;
        std::uint32_t total_hot_experts = 0;
        double estimated_expert_vram_mib = 0.0;
        double total_estimated_vram_mib = 0.0;
        double vram_cap_mib = 0.0;
        bool within_vram_cap = true;
    };

    ZipfEmaHotsetTracker(std::uint32_t n_layers,
                         std::uint32_t n_experts,
                         double ema_alpha = 0.05)
        : n_layers_(n_layers),
          n_experts_(n_experts),
          ema_alpha_(clamp_alpha(ema_alpha)),
          decay_base_(1.0 - ema_alpha_),
          total_slots_(checked_total_slots(n_layers, n_experts)),
          ema_scores_(total_slots_, 0.0),
          last_step_(total_slots_, 0),
          layer_steps_(n_layers, 0) {}

    std::uint32_t n_layers() const noexcept { return n_layers_; }
    std::uint32_t n_experts() const noexcept { return n_experts_; }
    double ema_alpha() const noexcept { return ema_alpha_; }

    // Advance logical step for a single layer in O(1).
    void advance_layer_step(std::uint32_t layer, std::uint64_t delta = 1) noexcept {
        if (layer < n_layers_) {
            const std::uint64_t cur = layer_steps_[layer];
            layer_steps_[layer] = (delta > std::numeric_limits<std::uint64_t>::max() - cur)
                                      ? std::numeric_limits<std::uint64_t>::max()
                                      : (cur + delta);
        }
    }

    // Advance logical step across all layers.
    void advance_all_steps(std::uint64_t delta = 1) noexcept {
        for (std::uint64_t& s : layer_steps_) {
            s = (delta > std::numeric_limits<std::uint64_t>::max() - s)
                    ? std::numeric_limits<std::uint64_t>::max()
                    : (s + delta);
        }
    }

    // O(1) per-access lazy-decay EMA update.
    void record_access(std::uint32_t layer,
                       std::uint32_t expert,
                       double weight = 1.0) noexcept {
        if (layer >= n_layers_ || expert >= n_experts_) return;
        const std::size_t idx = flat_index(layer, expert);
        const std::uint64_t cur = layer_steps_[layer];
        const double w = (std::isfinite(weight) && weight > 0.0) ? weight : 0.0;
        ema_scores_[idx] = decayed_value(idx, cur) + ema_alpha_ * w;
        last_step_[idx] = cur;
    }

    // O(1) lazy-decay EMA query.
    double frequency(std::uint32_t layer, std::uint32_t expert) const noexcept {
        if (layer >= n_layers_ || expert >= n_experts_) return 0.0;
        return decayed_value(flat_index(layer, expert), layer_steps_[layer]);
    }

    // Returns top-`count` expert IDs for `layer` ranked by decayed EMA descending.
    std::vector<std::uint32_t> top_experts(std::uint32_t layer,
                                           std::uint32_t count) const {
        std::vector<std::uint32_t> ids;
        if (layer >= n_layers_ || count == 0 || n_experts_ == 0) return ids;

        const std::uint32_t k = std::min(count, n_experts_);
        const std::size_t base = static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_);
        const std::uint64_t cur_step = layer_steps_[layer];
        std::vector<std::pair<double, std::uint32_t>> scored;
        scored.reserve(n_experts_);
        for (std::uint32_t e = 0; e < n_experts_; ++e) {
            scored.emplace_back(decayed_value(base + e, cur_step), e);
        }
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<std::ptrdiff_t>(k),
            scored.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        ids.reserve(k);
        for (std::uint32_t i = 0; i < k; ++i) {
            ids.push_back(scored[i].second);
        }
        return ids;
    }

    // Solve layer-level hot-expert counts respecting Linux (15.50 GiB) / Win11 (14.50 GiB) VRAM cap.
    HotsetPlan solve_hotset_counts(double expert_size_mib,
                                   double fixed_vram_mib,
                                   OsPlatform platform = default_platform(),
                                   std::uint32_t min_per_layer = 0) const {
        HotsetPlan plan{};
        plan.vram_cap_mib = vram_cap_mib(platform);
        plan.layer_hot_counts.assign(n_layers_, 0);
        const double safe_fixed = (std::isfinite(fixed_vram_mib) && fixed_vram_mib > 0.0)
                                      ? fixed_vram_mib
                                      : 0.0;
        const double budget_mib = std::max(0.0, plan.vram_cap_mib - safe_fixed);
        if (n_layers_ == 0 || n_experts_ == 0 ||
            !std::isfinite(expert_size_mib) || expert_size_mib <= 0.0 || budget_mib <= 0.0) {
            plan.total_estimated_vram_mib = safe_fixed;
            plan.within_vram_cap = (plan.total_estimated_vram_mib <= plan.vram_cap_mib);
            return plan;
        }

        const std::uint64_t max_possible = std::min<std::uint64_t>(
            static_cast<std::uint64_t>(n_layers_) * static_cast<std::uint64_t>(n_experts_),
            std::numeric_limits<std::uint32_t>::max());
        const double raw_slots_d = std::floor(budget_mib / expert_size_mib);
        const std::uint32_t total_slots =
            (!std::isfinite(raw_slots_d) || raw_slots_d >= static_cast<double>(max_possible))
                ? static_cast<std::uint32_t>(max_possible)
                : static_cast<std::uint32_t>(std::max(0.0, raw_slots_d));

        if (total_slots == 0) {
            plan.total_estimated_vram_mib = safe_fixed;
            plan.within_vram_cap = (plan.total_estimated_vram_mib <= plan.vram_cap_mib);
            return plan;
        }

        // Compute per-layer Zipf concentration/demand weights (inverse Simpson index).
        std::vector<double> layer_demand(n_layers_, 0.0);
        double total_demand = 0.0;
        for (std::uint32_t l = 0; l < n_layers_; ++l) {
            const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts_);
            const std::uint64_t cur_step = layer_steps_[l];
            double max_f = 0.0;
            for (std::uint32_t e = 0; e < n_experts_; ++e) {
                const double f = decayed_value(base + e, cur_step);
                if (std::isfinite(f) && f > max_f) max_f = f;
            }
            double sum_f = 0.0;
            double sum_f2 = 0.0;
            if (max_f > 0.0) {
                const double inv_max = 1.0 / max_f;
                for (std::uint32_t e = 0; e < n_experts_; ++e) {
                    const double f = decayed_value(base + e, cur_step);
                    if (!std::isfinite(f) || f <= 0.0) continue;
                    const double r = f * inv_max;
                    sum_f += r;
                    sum_f2 += r * r;
                }
            }
            double eff_n = 1.0;
            if (sum_f > 0.0 && sum_f2 > 0.0 && std::isfinite(sum_f) && std::isfinite(sum_f2)) {
                eff_n = std::clamp((sum_f * sum_f) / sum_f2, 1.0, static_cast<double>(n_experts_));
            }
            layer_demand[l] = (max_f > 0.0) ? eff_n : 1.0;
            total_demand += layer_demand[l];
        }

        const std::uint32_t floor_per_layer = std::min<std::uint32_t>(
            std::min(min_per_layer, n_experts_),
            total_slots / n_layers_);
        std::uint32_t remaining = total_slots - floor_per_layer * n_layers_;
        std::fill(plan.layer_hot_counts.begin(), plan.layer_hot_counts.end(), floor_per_layer);

        // Proportional water-filling of remaining slots respecting [0, n_experts_].
        if (remaining > 0 && total_demand > 0.0) {
            std::vector<double> remainders(n_layers_, -1.0);
            std::vector<std::uint32_t> eligible;
            eligible.reserve(n_layers_);
            std::uint32_t assigned = 0;
            for (std::uint32_t l = 0; l < n_layers_; ++l) {
                const std::uint32_t room = n_experts_ - plan.layer_hot_counts[l];
                const double exact = static_cast<double>(remaining) * (layer_demand[l] / total_demand);
                const std::uint32_t add = std::min<std::uint32_t>(
                    room, static_cast<std::uint32_t>(std::floor(exact)));
                plan.layer_hot_counts[l] += add;
                assigned += add;
                if (plan.layer_hot_counts[l] < n_experts_) {
                    remainders[l] = exact - static_cast<double>(add);
                    eligible.push_back(l);
                }
            }

            std::uint32_t leftover = (remaining > assigned) ? (remaining - assigned) : 0u;
            if (leftover > 0 && !eligible.empty()) {
                auto cmp = [&](std::uint32_t a, std::uint32_t b) {
                    if (remainders[a] != remainders[b]) return remainders[a] > remainders[b];
                    return a < b;
                };
                if (leftover < eligible.size()) {
                    std::partial_sort(eligible.begin(),
                                      eligible.begin() + static_cast<std::ptrdiff_t>(leftover),
                                      eligible.end(), cmp);
                    for (std::uint32_t i = 0; i < leftover; ++i) {
                        ++plan.layer_hot_counts[eligible[i]];
                    }
                } else {
                    std::sort(eligible.begin(), eligible.end(), cmp);
                    while (leftover > 0) {
                        bool progressed = false;
                        for (std::uint32_t l : eligible) {
                            if (leftover == 0) break;
                            if (plan.layer_hot_counts[l] < n_experts_) {
                                ++plan.layer_hot_counts[l];
                                --leftover;
                                progressed = true;
                            }
                        }
                        if (!progressed) break;
                    }
                }
            }
        }

        std::uint32_t sum_hot = 0;
        for (std::uint32_t c : plan.layer_hot_counts) {
            sum_hot += c;
        }
        plan.total_hot_experts = sum_hot;
        plan.estimated_expert_vram_mib = static_cast<double>(sum_hot) * expert_size_mib;
        plan.total_estimated_vram_mib = safe_fixed + plan.estimated_expert_vram_mib;
        plan.within_vram_cap = (plan.total_estimated_vram_mib <= plan.vram_cap_mib + 1e-6);
        return plan;
    }

    void reset() {
        std::fill(ema_scores_.begin(), ema_scores_.end(), 0.0);
        std::fill(last_step_.begin(), last_step_.end(), 0);
        std::fill(layer_steps_.begin(), layer_steps_.end(), 0);
    }

private:
    static std::size_t checked_total_slots(std::uint32_t n_layers, std::uint32_t n_experts) {
        if (n_layers == 0 || n_experts == 0) return 0;
        const std::size_t l = static_cast<std::size_t>(n_layers);
        const std::size_t e = static_cast<std::size_t>(n_experts);
        if (l > std::numeric_limits<std::size_t>::max() / e) {
            throw std::overflow_error("ZipfEmaHotsetTracker: n_layers * n_experts overflows size_t");
        }
        return l * e;
    }

    static double clamp_alpha(double alpha) noexcept {
        return std::isfinite(alpha) ? std::clamp(alpha, 1e-6, 1.0) : 0.05;
    }

    std::size_t flat_index(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_) +
               static_cast<std::size_t>(expert);
    }

    double decayed_value(std::size_t idx, std::uint64_t cur_step) const noexcept {
        const double val = ema_scores_[idx];
        if (!std::isfinite(val) || val == 0.0) return 0.0;
        const std::uint64_t prev = last_step_[idx];
        if (cur_step <= prev) return val;
        const double factor = std::pow(decay_base_, static_cast<double>(cur_step - prev));
        if (!std::isfinite(factor) || factor <= 0.0) return 0.0;
        const double out = val * factor;
        return std::isfinite(out) ? out : 0.0;
    }

    std::uint32_t n_layers_ = 0;
    std::uint32_t n_experts_ = 0;
    double ema_alpha_ = 0.05;
    double decay_base_ = 0.95;
    std::size_t total_slots_ = 0;
    std::vector<double> ema_scores_;
    std::vector<std::uint64_t> last_step_;
    std::vector<std::uint64_t> layer_steps_;
};

// ---------------------------------------------------------------------------
// 4. TrustKlDynamicPruner (Generic Top-K Tail Pruner for Qwen4/Gemma4/MiniCPM5)
// ---------------------------------------------------------------------------

class TrustKlDynamicPruner {
public:
    static constexpr double kDefaultKldCap = 0.005;
    static constexpr double kDefaultMaxEntropyRatio = 0.98;

    struct Config {
        bool enabled = false;
        std::uint32_t n_experts = 256;
        std::uint32_t top_k = 8;
        std::uint32_t min_active_experts = 4;
        std::uint32_t max_drops = 0;  // 0 = bounded only by min_active_experts and kld_cap
        double kld_cap = kDefaultKldCap;
        double max_entropy_ratio = kDefaultMaxEntropyRatio;

        static Config from_env(const MoeArchSpec& spec = MoeArchSpec::qwen4()) noexcept {
            Config cfg;
            cfg.enabled = trustkl_enabled_from_env();
            cfg.n_experts = spec.n_experts;
            cfg.top_k = spec.top_k;
            cfg.min_active_experts = std::max<std::uint32_t>(1u, spec.top_k / 2u);
            return cfg;
        }

        static Config qwen4(bool enable = false) noexcept {
            return Config{enable, 256, 8, 6, 2, kDefaultKldCap, kDefaultMaxEntropyRatio};
        }

        static Config gemma4(bool enable = false) noexcept {
            return Config{enable, 128, 8, 6, 2, kDefaultKldCap, kDefaultMaxEntropyRatio};
        }

        static Config minicpm5(bool enable = false) noexcept {
            return Config{enable, 160, 16, 10, 6, kDefaultKldCap, kDefaultMaxEntropyRatio};
        }
    };

    struct ExpertSlot {
        std::uint32_t expert_id = 0;
        double weight = 0.0;
        bool is_vram_hot = false;
    };

    struct PruneResult {
        std::vector<ExpertSlot> kept;
        std::vector<std::uint32_t> dropped_expert_ids;
        double original_weight_sum = 0.0;
        double renormalized_weight_sum = 0.0;
        double dropped_mass = 0.0;
        double estimated_kld = 0.0;
        double normalized_entropy = 0.0;
        bool pruning_applied = false;
        bool backed_off = false;
    };

    explicit TrustKlDynamicPruner(Config cfg = Config::from_env()) noexcept
        : cfg_(cfg) {}

    const Config& config() const noexcept { return cfg_; }
    void set_config(const Config& cfg) noexcept { cfg_ = cfg; }

    PruneResult prune(const std::vector<ExpertSlot>& topk_experts) const {
        PruneResult res;
        res.kept = topk_experts;
        if (topk_experts.empty()) {
            res.backed_off = true;
            return res;
        }

        // Compute original weight sum (e.g. 1.0 for Qwen4/Gemma4, 3.66 for MiniCPM5).
        double orig_sum = 0.0;
        for (const auto& s : topk_experts) {
            if (!std::isfinite(s.weight) || s.weight < 0.0) {
                res.backed_off = true;
                return res;
            }
            orig_sum += s.weight;
        }
        res.original_weight_sum = orig_sum;
        res.renormalized_weight_sum = orig_sum;

        if (orig_sum <= 0.0 || !std::isfinite(orig_sum)) {
            res.backed_off = true;
            return res;
        }

        const std::size_t k = topk_experts.size();
        if (k <= 1) return res;

        // Normalized probability distribution p_i = w_i / orig_sum and Shannon entropy H(p)/ln(K).
        std::vector<double> probs(k, 0.0);
        double entropy = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double p = topk_experts[i].weight / orig_sum;
            probs[i] = p;
            if (p > 0.0) {
                entropy -= p * std::log(p);
            }
        }
        const double max_entropy = std::log(static_cast<double>(k));
        res.normalized_entropy = (max_entropy > 0.0) ? (entropy / max_entropy) : 0.0;

        // Opt-in default-OFF fast path: exact baseline, zero pruning.
        if (!cfg_.enabled) return res;

        // Bound check on config parameters.
        if (!std::isfinite(cfg_.kld_cap) || cfg_.kld_cap <= 0.0 ||
            !std::isfinite(cfg_.max_entropy_ratio) || cfg_.max_entropy_ratio <= 0.0) {
            res.backed_off = true;
            return res;
        }

        // High-entropy token guard: H(p) / ln(K) > 0.98 -> back off unmodified.
        if (res.normalized_entropy > cfg_.max_entropy_ratio) {
            res.backed_off = true;
            return res;
        }

        // Collect eligible CPU-cold tail candidates (never prune VRAM-resident hot experts).
        std::vector<std::size_t> cold_indices;
        cold_indices.reserve(k);
        for (std::size_t i = 0; i < k; ++i) {
            if (!topk_experts[i].is_vram_hot) {
                cold_indices.push_back(i);
            }
        }
        if (cold_indices.empty()) return res;

        const std::size_t min_keep = std::max<std::size_t>(
            1u, std::min<std::size_t>(cfg_.min_active_experts, k));
        const std::size_t max_drops_by_floor = k - min_keep;
        const std::size_t max_drops_allowed = (cfg_.max_drops > 0)
            ? std::min<std::size_t>(cfg_.max_drops, max_drops_by_floor)
            : max_drops_by_floor;
        if (max_drops_allowed == 0) return res;

        const std::size_t sort_limit = std::min(max_drops_allowed, cold_indices.size());
        std::partial_sort(cold_indices.begin(),
                          cold_indices.begin() + static_cast<std::ptrdiff_t>(sort_limit),
                          cold_indices.end(),
                          [&](std::size_t a, std::size_t b) {
                              if (probs[a] != probs[b]) return probs[a] < probs[b];
                              return topk_experts[a].expert_id < topk_experts[b].expert_id;
                          });

        std::vector<std::uint8_t> drop_mask(k, 0u);
        std::size_t drops = 0;
        double dropped_mass = 0.0;
        for (std::size_t i = 0; i < sort_limit; ++i) {
            const std::size_t idx = cold_indices[i];
            const double next_dropped = dropped_mass + probs[idx];
            if (next_dropped >= 1.0 || -std::log1p(-next_dropped) > cfg_.kld_cap) break;
            drop_mask[idx] = 1u;
            dropped_mass = next_dropped;
            ++drops;
        }

        if (drops == 0) return res;

        const double kld_est = (dropped_mass < 1.0) ? -std::log1p(-dropped_mass) : std::numeric_limits<double>::infinity();
        const double surviving_prob_sum = 1.0 - dropped_mass;
        if (!std::isfinite(kld_est) || kld_est > cfg_.kld_cap ||
            !std::isfinite(surviving_prob_sum) || surviving_prob_sum <= 0.0) {
            res.backed_off = true;
            return res;
        }

        std::vector<ExpertSlot> candidate_kept;
        candidate_kept.reserve(k - drops);
        double kept_raw_sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            if (!drop_mask[i]) {
                candidate_kept.push_back(topk_experts[i]);
                kept_raw_sum += topk_experts[i].weight;
            }
        }

        if (candidate_kept.size() < min_keep || !std::isfinite(kept_raw_sum) || kept_raw_sum <= 0.0) {
            res.backed_off = true;
            return res;
        }

        // Renormalize surviving weights to preserve exact original sum (e.g. 1.0 or 3.66).
        const double scale = orig_sum / kept_raw_sum;
        double verify_sum = 0.0;
        for (auto& s : candidate_kept) {
            s.weight *= scale;
            if (!std::isfinite(s.weight) || s.weight < 0.0) {
                res.backed_off = true;
                return res;
            }
            verify_sum += s.weight;
        }

        const double sum_tol = 1e-6 * std::max(1.0, orig_sum);
        if (!std::isfinite(verify_sum) || std::abs(verify_sum - orig_sum) > sum_tol) {
            res.backed_off = true;
            return res;
        }

        res.kept = std::move(candidate_kept);
        res.dropped_expert_ids.reserve(drops);
        for (std::size_t i = 0; i < k; ++i) {
            if (drop_mask[i]) {
                res.dropped_expert_ids.push_back(topk_experts[i].expert_id);
            }
        }
        res.dropped_mass = dropped_mass;
        res.estimated_kld = kld_est;
        res.renormalized_weight_sum = verify_sum;
        res.pruning_applied = true;
        return res;
    }

private:
    Config cfg_{};
};

}  // namespace strata::common

#endif  // STRATA_COMMON_MOE_HOTSET_AND_TRUSTKL_HPP
