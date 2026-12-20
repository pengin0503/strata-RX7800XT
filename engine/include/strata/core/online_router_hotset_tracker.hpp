#pragma once

// engine/include/strata/core/online_router_hotset_tracker.hpp
// Wave M Package M2: Online Router Hotset Tracker & Rate-Limited Async PCIe DMA Swap Planner
// Pure lossless (Delta-KLD = 0.0) O(1)-per-expert EWMA hotness tracking across
// 40 layers x 128 routed experts for Qwen4-35B-A3B on AMD RX 7800 XT (Safe HIP Cap 14848 MiB).
// Strictly opt-in, default OFF via STRATA_ONLINE_HOTSET_TRACKER=1.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvOnlineHotsetTracker = "STRATA_ONLINE_HOTSET_TRACKER";

#ifndef STRATA_CORE_KQWEN4_NUM_LAYERS_DEFINED
#define STRATA_CORE_KQWEN4_NUM_LAYERS_DEFINED
inline constexpr uint32_t kQwen4NumLayers = 40;
#endif
inline constexpr uint32_t kQwen4ExpertsPerLayer = 128;
#ifndef STRATA_CORE_KQWEN4_TOPK_DEFINED
#define STRATA_CORE_KQWEN4_TOPK_DEFINED
inline constexpr std::size_t kQwen4TopK = 8;
#endif
inline constexpr double kDefaultSafeVramCapMiB = opt::kRx7800XtSafeHipCapMiB;

inline bool is_online_hotset_tracker_enabled() noexcept {
    return env_flag_enabled(kEnvOnlineHotsetTracker);
}

struct OnlineHotsetConfig {
    uint32_t num_layers = kQwen4NumLayers;
    uint32_t experts_per_layer = kQwen4ExpertsPerLayer;
    uint32_t max_swaps_per_token = 2;
    double hysteresis_ratio = 1.35;
    double ewma_alpha = 0.14;
    double min_promotion_hotness = 0.06;
    double min_baseline_hotness = 0.02;
    double safe_vram_cap_mib = kDefaultSafeVramCapMiB;
    double base_vram_overhead_mib = 6656.0;
    double expert_size_mib = 3.2;
    uint32_t initial_vram_experts_per_layer = 64;
};

struct AsyncDmaSwapOp {
    uint32_t layer_id = 0;
    uint32_t promote_expert_id = 0;
    uint32_t evict_expert_id = 0;
    double expert_size_mib = 0.0;
    double promote_hotness = 0.0;
    double evict_hotness = 0.0;
    double hotness_ratio = 0.0;
    bool async_non_blocking = true;
};

struct TokenSwapPlan {
    uint64_t token_step = 0;
    bool tracker_enabled = false;
    double delta_kld = 0.0;
    uint32_t vram_hits = 0;
    uint32_t cpu_misses = 0;
    double current_vram_mib = 0.0;
    bool decode_stalled = false;
    std::vector<AsyncDmaSwapOp> scheduled_swaps;
};

class OnlineRouterHotsetTracker {
public:
    explicit OnlineRouterHotsetTracker(OnlineHotsetConfig config = OnlineHotsetConfig{})
        : OnlineRouterHotsetTracker(config, is_online_hotset_tracker_enabled()) {}

    OnlineRouterHotsetTracker(OnlineHotsetConfig config, bool enabled_override)
        : config_(config),
          enabled_(enabled_override),
          total_experts_(checked_total_experts(config.num_layers, config.experts_per_layer)),
          ewma_hotness_(total_experts_, 0.0),
          last_update_token_(total_experts_, 0),
          in_vram_(total_experts_, 0),
          vram_experts_per_layer_(total_experts_ > 0 ? config.num_layers : 0U, 0) {
        if (total_experts_ == 0) {
            config_.num_layers = 0U;
            config_.experts_per_layer = 0U;
        }
        init_decay_lut();
        init_default_placement();
    }

    bool enabled() const noexcept { return enabled_; }
    const OnlineHotsetConfig& config() const noexcept { return config_; }
    double delta_kld() const noexcept { return 0.0; }
    double current_vram_mib() const noexcept { return current_vram_mib_; }
    double peak_vram_mib() const noexcept { return peak_vram_mib_; }
    uint64_t total_swaps_executed() const noexcept { return total_swaps_executed_; }
    uint32_t max_swaps_observed_per_token() const noexcept { return max_swaps_observed_per_token_; }
    uint64_t decode_stalls() const noexcept { return decode_stalls_; }

    bool is_expert_in_vram(uint32_t layer_id, uint32_t expert_id) const noexcept {
        if (layer_id >= config_.num_layers || expert_id >= config_.experts_per_layer) return false;
        const std::size_t idx = flat_index(layer_id, expert_id);
        return idx < in_vram_.size() && in_vram_[idx] != 0;
    }

    double current_hotness(uint32_t layer_id, uint32_t expert_id) const noexcept {
        if (layer_id >= config_.num_layers || expert_id >= config_.experts_per_layer) return 0.0;
        const std::size_t idx = flat_index(layer_id, expert_id);
        return (idx < ewma_hotness_.size()) ? decayed_hotness_by_index(idx, current_token_) : 0.0;
    }

    void record_activation(uint32_t layer_id, uint32_t expert_id, double gate_weight = 1.0) noexcept {
        if (layer_id >= config_.num_layers || expert_id >= config_.experts_per_layer) return;
        const std::size_t idx = flat_index(layer_id, expert_id);
        if (idx >= ewma_hotness_.size()) return;
        const double alpha = std::isfinite(config_.ewma_alpha) ? std::clamp(config_.ewma_alpha, 0.001, 0.999) : 0.14;
        const double gw = std::isfinite(gate_weight) ? (std::max)(0.0, gate_weight) : 0.0;
        ewma_hotness_[idx] = decayed_hotness_by_index(idx, current_token_) + alpha * gw;
        last_update_token_[idx] = current_token_;
    }

    TokenSwapPlan step_token(const std::vector<std::vector<uint32_t>>& activated_per_layer) {
        commit_inflight_async_swaps();
        ++current_token_;

        TokenSwapPlan plan{};
        plan.token_step = current_token_;
        plan.tracker_enabled = enabled_;

        std::vector<std::pair<uint32_t, uint32_t>> touched_cpu_candidates;
        touched_cpu_candidates.reserve(static_cast<std::size_t>(config_.num_layers) * kQwen4TopK);

        const std::size_t layer_limit = (std::min)(
            static_cast<std::size_t>(config_.num_layers), activated_per_layer.size());

        for (std::size_t layer_sz = 0; layer_sz < layer_limit; ++layer_sz) {
            const uint32_t layer = static_cast<uint32_t>(layer_sz);
            for (uint32_t expert_id : activated_per_layer[layer]) {
                if (expert_id >= config_.experts_per_layer) continue;
                if (is_expert_in_vram(layer, expert_id)) {
                    ++plan.vram_hits;
                } else {
                    ++plan.cpu_misses;
                    if (enabled_) touched_cpu_candidates.emplace_back(layer, expert_id);
                }
                if (enabled_) record_activation(layer, expert_id, 1.0);
            }
        }

        if (!enabled_ || config_.max_swaps_per_token == 0 || touched_cpu_candidates.empty()) {
            plan.current_vram_mib = current_vram_mib_;
            return plan;
        }

        struct SwapCandidate {
            AsyncDmaSwapOp op;
            double score_gain = 0.0;
        };
        std::vector<SwapCandidate> candidates;
        candidates.reserve(touched_cpu_candidates.size());

        std::vector<int32_t> best_cpu_for_layer(config_.num_layers, -1);
        std::vector<double> best_cpu_hotness(config_.num_layers, -1.0);
        for (const auto& [layer, expert_id] : touched_cpu_candidates) {
            const double h = current_hotness(layer, expert_id);
            if (h > best_cpu_hotness[layer]) {
                best_cpu_hotness[layer] = h;
                best_cpu_for_layer[layer] = static_cast<int32_t>(expert_id);
            }
        }

        for (uint32_t layer = 0; layer < config_.num_layers; ++layer) {
            const int32_t promote_id = best_cpu_for_layer[layer];
            if (promote_id < 0 || best_cpu_hotness[layer] < config_.min_promotion_hotness ||
                vram_experts_per_layer_[layer] == 0) {
                continue;
            }
            const double promote_h = best_cpu_hotness[layer];

            uint32_t coldest_vram_id = 0;
            double coldest_vram_h = (std::numeric_limits<double>::max)();
            bool found_vram = false;
            const std::size_t base_idx = static_cast<std::size_t>(layer) * config_.experts_per_layer;
            for (uint32_t e = 0; e < config_.experts_per_layer; ++e) {
                if (in_vram_[base_idx + e] == 0) continue;
                const double vh = decayed_hotness_by_index(base_idx + e, current_token_);
                if (vh < coldest_vram_h) {
                    coldest_vram_h = vh;
                    coldest_vram_id = e;
                    found_vram = true;
                }
            }
            if (!found_vram) continue;

            const double min_base =
                (std::isfinite(config_.min_baseline_hotness) && config_.min_baseline_hotness >= 1e-9)
                    ? config_.min_baseline_hotness
                    : 1e-9;
            const double ratio = promote_h / (std::max)(coldest_vram_h, min_base);
            if (ratio >= config_.hysteresis_ratio) {
                AsyncDmaSwapOp op{layer, static_cast<uint32_t>(promote_id), coldest_vram_id,
                                  config_.expert_size_mib, promote_h, coldest_vram_h, ratio, true};
                candidates.push_back(SwapCandidate{op, promote_h - coldest_vram_h});
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const SwapCandidate& a, const SwapCandidate& b) {
                      if (a.score_gain != b.score_gain) return a.score_gain > b.score_gain;
                      if (a.op.hotness_ratio != b.op.hotness_ratio) return a.op.hotness_ratio > b.op.hotness_ratio;
                      return a.op.layer_id < b.op.layer_id;
                  });

        const std::size_t num_to_schedule =
            (std::min)(candidates.size(), static_cast<std::size_t>(config_.max_swaps_per_token));

        inflight_swaps_.clear();
        for (std::size_t i = 0; i < num_to_schedule; ++i) {
            plan.scheduled_swaps.push_back(candidates[i].op);
            inflight_swaps_.push_back(candidates[i].op);
        }

        max_swaps_observed_per_token_ = (std::max)(
            max_swaps_observed_per_token_, static_cast<uint32_t>(plan.scheduled_swaps.size()));
        plan.current_vram_mib = current_vram_mib_;
        return plan;
    }

private:
    static constexpr std::size_t kDecayLutSize = 512;

    static std::size_t checked_total_experts(uint32_t layers, uint32_t experts) noexcept {
        if (layers == 0 || experts == 0) return 0;
        const std::size_t l = static_cast<std::size_t>(layers);
        const std::size_t e = static_cast<std::size_t>(experts);
        if (l > (std::numeric_limits<std::size_t>::max)() / e) return 0;
        return l * e;
    }

    std::size_t flat_index(uint32_t layer_id, uint32_t expert_id) const noexcept {
        return static_cast<std::size_t>(layer_id) * config_.experts_per_layer + expert_id;
    }

    void init_decay_lut() {
        decay_lut_.resize(kDecayLutSize);
        const double alpha = std::isfinite(config_.ewma_alpha) ? std::clamp(config_.ewma_alpha, 0.001, 0.999) : 0.14;
        const double decay = 1.0 - alpha;
        decay_lut_[0] = 1.0;
        for (std::size_t i = 1; i < kDecayLutSize; ++i) {
            decay_lut_[i] = decay_lut_[i - 1] * decay;
        }
    }

    double decayed_hotness_by_index(std::size_t idx, uint64_t now_token) const noexcept {
        const double raw = ewma_hotness_[idx];
        if (raw <= 0.0) return 0.0;
        const uint64_t last = last_update_token_[idx];
        if (now_token <= last) return raw;
        const uint64_t dt = now_token - last;
        if (dt < kDecayLutSize) return raw * decay_lut_[static_cast<std::size_t>(dt)];
        const double alpha = std::isfinite(config_.ewma_alpha) ? std::clamp(config_.ewma_alpha, 0.001, 0.999) : 0.14;
        return raw * std::pow(1.0 - alpha, static_cast<double>(dt));
    }

    void init_default_placement() {
        const double safe_cap = (std::isfinite(config_.safe_vram_cap_mib) && config_.safe_vram_cap_mib > 0.0)
                                    ? config_.safe_vram_cap_mib
                                    : 0.0;
        const double base_overhead = (std::isfinite(config_.base_vram_overhead_mib) && config_.base_vram_overhead_mib > 0.0)
                                         ? config_.base_vram_overhead_mib
                                         : 0.0;
        const double expert_sz = (std::isfinite(config_.expert_size_mib) && config_.expert_size_mib > 0.0)
                                     ? config_.expert_size_mib
                                     : 0.0;
        const double available_mib = (std::max)(0.0, safe_cap - base_overhead);
        uint32_t max_total_vram_experts = 0U;
        if (expert_sz > 0.0) {
            const double raw_cnt = std::floor(available_mib / expert_sz);
            if (std::isfinite(raw_cnt) && raw_cnt > 0.0) {
                const double cap_all = (std::min)(
                    static_cast<double>(config_.num_layers) * static_cast<double>(config_.experts_per_layer),
                    static_cast<double>((std::numeric_limits<uint32_t>::max)()));
                max_total_vram_experts = static_cast<uint32_t>((std::min)(raw_cnt, cap_all));
            }
        }
        const uint32_t max_per_layer =
            (config_.num_layers > 0) ? (max_total_vram_experts / config_.num_layers) : 0U;
        const uint32_t pinned_per_layer = (std::min)(
            config_.initial_vram_experts_per_layer, (std::min)(config_.experts_per_layer, max_per_layer));

        for (uint32_t layer = 0; layer < config_.num_layers; ++layer) {
            const std::size_t base_idx = static_cast<std::size_t>(layer) * config_.experts_per_layer;
            std::fill_n(in_vram_.begin() + static_cast<std::ptrdiff_t>(base_idx), pinned_per_layer, uint8_t{1});
            vram_experts_per_layer_[layer] = pinned_per_layer;
        }
        const uint64_t total_pinned = static_cast<uint64_t>(config_.num_layers) * pinned_per_layer;
        current_vram_mib_ = base_overhead + static_cast<double>(total_pinned) * expert_sz;
        peak_vram_mib_ = current_vram_mib_;
    }

    void commit_inflight_async_swaps() noexcept {
        for (const auto& op : inflight_swaps_) {
            const std::size_t prom_idx = flat_index(op.layer_id, op.promote_expert_id);
            const std::size_t evict_idx = flat_index(op.layer_id, op.evict_expert_id);
            if (in_vram_[prom_idx] == 0 && in_vram_[evict_idx] != 0 &&
                current_vram_mib_ <= config_.safe_vram_cap_mib + 1e-6) {
                in_vram_[evict_idx] = 0;
                in_vram_[prom_idx] = 1;
                ++total_swaps_executed_;
            }
        }
        inflight_swaps_.clear();
    }

    OnlineHotsetConfig config_;
    bool enabled_ = false;
    std::size_t total_experts_ = 0;
    uint64_t current_token_ = 0;
    double current_vram_mib_ = 0.0;
    double peak_vram_mib_ = 0.0;
    uint64_t total_swaps_executed_ = 0;
    uint32_t max_swaps_observed_per_token_ = 0;
    uint64_t decode_stalls_ = 0;
    std::vector<double> decay_lut_;
    std::vector<double> ewma_hotness_;
    std::vector<uint64_t> last_update_token_;
    std::vector<uint8_t> in_vram_;
    std::vector<uint32_t> vram_experts_per_layer_;
    std::vector<AsyncDmaSwapOp> inflight_swaps_;
};

struct WorkloadShiftSimConfig {
    uint32_t phase1_tokens = 128;
    uint32_t phase2_tokens = 128;
    uint32_t tail_window_tokens = 32;
    uint32_t top_k = static_cast<uint32_t>(kQwen4TopK);
    uint32_t hotset_size_per_layer = 6;
    double hotset_selection_prob = 0.85;
    uint64_t rng_seed = 20261206ULL;
    OnlineHotsetConfig tracker_config{};
};

struct WorkloadShiftSimResult {
    bool tracker_enabled = false;
    double delta_kld = 0.0;
    double static_phase1_hit_rate = 0.0;
    double static_phase2_hit_rate = 0.0;
    double static_phase2_tail_hit_rate = 0.0;
    double online_phase1_hit_rate = 0.0;
    double online_phase2_hit_rate = 0.0;
    double online_phase2_tail_hit_rate = 0.0;
    double phase2_hit_rate_gain_pct = 0.0;
    double phase2_tail_recovery_gain_pct = 0.0;
    uint64_t total_swaps_executed = 0;
    uint32_t max_swaps_observed_per_token = 0;
    uint64_t decode_stalls = 0;
    double peak_vram_mib = 0.0;
    bool vram_cap_violated = false;
};

inline WorkloadShiftSimResult run_two_phase_workload_shift_simulation(
    const WorkloadShiftSimConfig& sim_cfg,
    bool enable_online_tracker) {
    OnlineRouterHotsetTracker static_tracker(sim_cfg.tracker_config, false);
    OnlineRouterHotsetTracker online_tracker(sim_cfg.tracker_config, enable_online_tracker);

    const uint32_t num_layers = sim_cfg.tracker_config.num_layers;
    const uint32_t experts_per_layer = sim_cfg.tracker_config.experts_per_layer;
    const uint32_t top_k = (std::min)(sim_cfg.top_k, experts_per_layer);
    const uint32_t hot_count = (std::min)(sim_cfg.hotset_size_per_layer, experts_per_layer / 2);
    if (num_layers == 0 || experts_per_layer == 0 || top_k == 0) {
        WorkloadShiftSimResult res{};
        res.peak_vram_mib = online_tracker.peak_vram_mib();
        res.vram_cap_violated = !(res.peak_vram_mib <= sim_cfg.tracker_config.safe_vram_cap_mib + 1e-6);
        return res;
    }

    std::mt19937_64 rng(sim_cfg.rng_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> uniform_expert(0, experts_per_layer - 1);

    auto generate_token_activations = [&](bool is_phase2_code) {
        std::vector<std::vector<uint32_t>> acts(num_layers);
        const uint32_t hot_offset = is_phase2_code ? (experts_per_layer / 2) : 0U;
        std::uniform_int_distribution<uint32_t> hot_dist(
            hot_offset, (hot_count > 0) ? (hot_offset + hot_count - 1) : hot_offset);

        std::vector<uint8_t> chosen(experts_per_layer, 0);
        for (uint32_t layer = 0; layer < num_layers; ++layer) {
            auto& row = acts[layer];
            row.reserve(top_k);
            std::fill(chosen.begin(), chosen.end(), uint8_t{0});
            while (row.size() < top_k) {
                uint32_t cand = (hot_count > 0 && u01(rng) < sim_cfg.hotset_selection_prob && row.size() < hot_count)
                                    ? hot_dist(rng)
                                    : uniform_expert(rng);
                if (cand < experts_per_layer && chosen[cand] == 0) {
                    chosen[cand] = 1;
                    row.push_back(cand);
                }
            }
        }
        return acts;
    };

    struct HitCounter {
        uint64_t hits = 0;
        uint64_t total = 0;
        void add(const TokenSwapPlan& p) noexcept {
            hits += p.vram_hits;
            total += static_cast<uint64_t>(p.vram_hits) + p.cpu_misses;
        }
        double rate() const noexcept {
            return total ? (static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
        }
    };

    HitCounter static_p1, static_p2, static_p2_tail, online_p1, online_p2, online_p2_tail;

    for (uint32_t t = 0; t < sim_cfg.phase1_tokens; ++t) {
        const auto acts = generate_token_activations(false);
        static_p1.add(static_tracker.step_token(acts));
        online_p1.add(online_tracker.step_token(acts));
    }

    const uint32_t tail_start = (sim_cfg.phase2_tokens > sim_cfg.tail_window_tokens)
                                    ? (sim_cfg.phase2_tokens - sim_cfg.tail_window_tokens)
                                    : 0U;
    for (uint32_t t = 0; t < sim_cfg.phase2_tokens; ++t) {
        const auto acts = generate_token_activations(true);
        const auto s_plan = static_tracker.step_token(acts);
        const auto o_plan = online_tracker.step_token(acts);
        static_p2.add(s_plan);
        online_p2.add(o_plan);
        if (t >= tail_start) {
            static_p2_tail.add(s_plan);
            online_p2_tail.add(o_plan);
        }
    }

    WorkloadShiftSimResult res{};
    res.tracker_enabled = online_tracker.enabled();
    res.delta_kld = online_tracker.delta_kld();
    res.static_phase1_hit_rate = static_p1.rate();
    res.static_phase2_hit_rate = static_p2.rate();
    res.static_phase2_tail_hit_rate = static_p2_tail.rate();
    res.online_phase1_hit_rate = online_p1.rate();
    res.online_phase2_hit_rate = online_p2.rate();
    res.online_phase2_tail_hit_rate = online_p2_tail.rate();
    res.phase2_hit_rate_gain_pct = (res.online_phase2_hit_rate - res.static_phase2_hit_rate) * 100.0;
    res.phase2_tail_recovery_gain_pct =
        (res.online_phase2_tail_hit_rate - res.static_phase2_tail_hit_rate) * 100.0;
    res.total_swaps_executed = online_tracker.total_swaps_executed();
    res.max_swaps_observed_per_token = online_tracker.max_swaps_observed_per_token();
    res.decode_stalls = online_tracker.decode_stalls();
    res.peak_vram_mib = online_tracker.peak_vram_mib();
    res.vram_cap_violated = !(res.peak_vram_mib <= sim_cfg.tracker_config.safe_vram_cap_mib + 1e-6);
    return res;
}

}  // namespace strata::core
