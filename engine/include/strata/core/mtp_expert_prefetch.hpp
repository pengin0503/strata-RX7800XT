// engine/include/strata/core/mtp_expert_prefetch.hpp
// PR #16 Wave 2 Package I1: MTP-Guided Speculative Expert Prefetcher & Cutoff-Layer Governor.
// Opt-in via STRATA_MTP_EXPERT_PREFETCH=1 (default OFF -> Delta-KLD = 0.0, 0 hot evictions).
// Round-6 Lane 7: traffic-bounded speculative next-layer prefetch (hard cap on wasted PCIe/DDR5
// prefetch bytes per round) and latency-weighted utility ordering behind dynamic std::getenv
// (STRATA_MTP_PREFETCH_TRAFFIC_CAP, STRATA_LEARNED_EXPERT_PLACEMENT).
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

namespace strata::core {

inline constexpr const char* kMtpExpertPrefetchEnvVar = "STRATA_MTP_EXPERT_PREFETCH";
inline constexpr const char* kMtpPrefetchTrafficCapEnvVar = "STRATA_MTP_PREFETCH_TRAFFIC_CAP";
inline constexpr const char* kMtpLearnedPlacementEnvVar = "STRATA_LEARNED_EXPERT_PLACEMENT";
inline constexpr std::size_t kMtpSafeHipCapMiB = 14848u;
inline constexpr std::size_t kMtpUbuntuDisplayCapMiB = 15360u;

inline bool is_mtp_expert_prefetch_enabled() noexcept {
    const char* val = std::getenv(kMtpExpertPrefetchEnvVar);
    return (val != nullptr) && (std::strcmp(val, "1") == 0);
}

inline bool is_mtp_learned_placement_enabled() noexcept {
    const char* val = std::getenv(kMtpLearnedPlacementEnvVar);
    return (val != nullptr) && (std::strcmp(val, "1") == 0);
}

// Dynamic std::getenv parser for STRATA_MTP_PREFETCH_TRAFFIC_CAP (never static-cached, never presence-only).
// Accepts positive base-10 byte counts with optional K/M/G binary suffix (e.g. "12M", "8388608").
// Unset, empty, "0", negative, or malformed strings return 0 (traffic cap disabled).
inline std::size_t mtp_prefetch_traffic_cap_bytes_from_env() noexcept {
    const char* val = std::getenv(kMtpPrefetchTrafficCapEnvVar);
    if (val == nullptr || val[0] == '\0') return 0u;
    if (val[0] == '-' || val[0] == '+' || std::isspace(static_cast<unsigned char>(val[0]))) {
        return 0u;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long base = std::strtoull(val, &end, 10);
    if (errno == ERANGE || end == val || base == 0ULL) return 0u;

    unsigned long long mult = 1ULL;
    if (*end != '\0') {
        const unsigned char c0 = static_cast<unsigned char>(*end);
        const char upper = static_cast<char>(std::toupper(c0));
        if (end[1] == '\0') {
            if (upper == 'K') mult = 1024ULL;
            else if (upper == 'M') mult = 1024ULL * 1024ULL;
            else if (upper == 'G') mult = 1024ULL * 1024ULL * 1024ULL;
            else return 0u;
        } else {
            return 0u;
        }
    }

    const unsigned long long max_sz = static_cast<unsigned long long>((std::numeric_limits<std::size_t>::max)());
    if (base > max_sz / mult) return (std::numeric_limits<std::size_t>::max)();
    return static_cast<std::size_t>(base * mult);
}

struct MtpPrefetchConfig {
    int n_layers = 40;
    int n_experts = 256;
    int top_k = 8;
    int lookahead_horizon = 2;
    int max_queue_depth = 16;
    int cutoff_layer = 36;
    double min_confidence = 0.35;
    double pcie_bw_gbps = 24.0;
    std::size_t expert_blob_bytes = 1572864;  // 1.5 MiB per expert blob
    bool enabled = false;
    std::size_t safe_vram_cap_mib = kMtpSafeHipCapMiB;
    double layer_compute_ms = 0.30;
    double pcie_dispatch_overhead_ms = 0.008;
    std::size_t max_wasted_bytes_per_round = 0;   // 0 = uncapped; hard cap on wasted PCIe/DDR5 prefetch bytes/round
    std::size_t max_round_prefetch_bytes = 0;     // 0 = uncapped; optional hard cap on total prefetch bytes/round
    bool learned_placement_enabled = false;       // STRATA_LEARNED_EXPERT_PLACEMENT=1

    static MtpPrefetchConfig from_env() noexcept {
        MtpPrefetchConfig cfg;
        cfg.enabled = is_mtp_expert_prefetch_enabled();
        cfg.max_wasted_bytes_per_round = mtp_prefetch_traffic_cap_bytes_from_env();
        cfg.learned_placement_enabled = is_mtp_learned_placement_enabled();
        return cfg;
    }

    bool is_valid() const noexcept {
        return n_layers > 0 && n_experts > 0 && top_k > 0 && top_k <= n_experts &&
               lookahead_horizon >= 1 && max_queue_depth >= 0 &&
               cutoff_layer >= 0 && cutoff_layer <= n_layers &&
               std::isfinite(min_confidence) && min_confidence >= 0.0 && min_confidence <= 1.0 &&
               std::isfinite(pcie_bw_gbps) && pcie_bw_gbps > 0.0 &&
               std::isfinite(pcie_bw_gbps * 1.0e9) && std::isfinite(single_expert_transfer_ms()) &&
               expert_blob_bytes > 0 &&
               safe_vram_cap_mib > 0 && safe_vram_cap_mib <= kMtpUbuntuDisplayCapMiB &&
               std::isfinite(layer_compute_ms) && layer_compute_ms >= 0.0 &&
               std::isfinite(pcie_dispatch_overhead_ms) && pcie_dispatch_overhead_ms >= 0.0;
    }

    double single_expert_transfer_ms() const noexcept {
        return (pcie_bw_gbps > 0.0)
                   ? (static_cast<double>(expert_blob_bytes) / (pcie_bw_gbps * 1.0e9)) * 1000.0
                   : 0.0;
    }

    double single_expert_on_demand_ms() const noexcept {
        return single_expert_transfer_ms() + pcie_dispatch_overhead_ms;
    }
};

struct ExpertPrediction {
    int layer_id = 0;
    int expert_id = 0;
    double confidence = 0.0;
    int horizon_step = 1;
    double miss_latency_us = 0.0;
    std::size_t expert_bytes = 0;
};

struct PrefetchIntent {
    int layer_id = 0;
    int expert_id = 0;
    double confidence = 0.0;
    int horizon_step = 1;
    std::size_t bytes = 0;
    std::uint64_t sequence_id = 0;
};

struct MtpGovernorStats {
    std::uint64_t predictions_received = 0;
    std::uint64_t filtered_disabled = 0;
    std::uint64_t filtered_invalid = 0;
    std::uint64_t filtered_resident_hot = 0;
    std::uint64_t filtered_cutoff_layer = 0;
    std::uint64_t filtered_low_confidence = 0;
    std::uint64_t filtered_duplicate = 0;
    std::uint64_t filtered_queue_full = 0;
    std::uint64_t intents_scheduled = 0;
    std::uint64_t intents_completed = 0;
    std::uint64_t peak_queue_depth = 0;
    std::uint64_t hot_evictions = 0;  // Strictly 0 invariant
    std::uint64_t filtered_traffic_cap = 0;
    std::uint64_t round_prefetch_bytes = 0;
    std::uint64_t round_wasted_bytes = 0;
    std::uint64_t total_prefetch_bytes = 0;
    std::uint64_t total_wasted_bytes = 0;
};

class MtpPrefetchGovernor {
public:
    static constexpr std::size_t kFlatBitsetMaxEntries = 1u << 20;  // 1M (layer, expert) pairs = 128 KiB/bitset

    explicit MtpPrefetchGovernor(const MtpPrefetchConfig& cfg = MtpPrefetchConfig::from_env())
        : cfg_(cfg) {
        if (cfg_.max_queue_depth > 0) queue_.reserve(static_cast<std::size_t>(cfg_.max_queue_depth));
        if (cfg_.n_layers > 0 && cfg_.n_experts > 0) {
            const std::size_t nl = static_cast<std::size_t>(cfg_.n_layers);
            const std::size_t ne = static_cast<std::size_t>(cfg_.n_experts);
            if (nl <= kFlatBitsetMaxEntries / ne) {
                flat_total_ = nl * ne;
                const std::size_t words = (flat_total_ + 63u) >> 6;
                hot_bits_.assign(words, 0ULL);
                inflight_bits_.assign(words, 0ULL);
                batch_gen_marks_.assign(flat_total_, 0u);
                use_flat_ = true;
            }
        }
    }

    const MtpPrefetchConfig& config() const noexcept { return cfg_; }
    const MtpGovernorStats& stats() const noexcept { return stats_; }
    bool enabled() const noexcept { return cfg_.enabled; }
    void set_enabled(bool enabled) noexcept { cfg_.enabled = enabled; }

    void set_hot_resident(int layer_id, int expert_id, bool is_hot = true) {
        if (!is_valid_expert(layer_id, expert_id)) return;
        if (use_flat_) {
            const std::size_t idx = flat_index(layer_id, expert_id);
            const std::uint64_t mask = 1ULL << (idx & 63u);
            if (is_hot) hot_bits_[idx >> 6] |= mask;
            else hot_bits_[idx >> 6] &= ~mask;
            return;
        }
        const std::uint64_t key = make_key(layer_id, expert_id);
        if (is_hot) {
            hot_resident_.insert(key);
        } else {
            hot_resident_.erase(key);
        }
    }

    void set_layer_hot_experts(int layer_id, const std::vector<int>& expert_ids) {
        for (int expert_id : expert_ids) set_hot_resident(layer_id, expert_id, true);
    }

    bool is_hot_resident(int layer_id, int expert_id) const noexcept {
        if (!is_valid_expert(layer_id, expert_id)) return false;
        if (use_flat_) {
            const std::size_t idx = flat_index(layer_id, expert_id);
            return ((hot_bits_[idx >> 6] >> (idx & 63u)) & 1ULL) != 0ULL;
        }
        return hot_resident_.find(make_key(layer_id, expert_id)) != hot_resident_.end();
    }

    bool is_prefetched(int layer_id, int expert_id) const noexcept {
        if (!is_valid_expert(layer_id, expert_id)) return false;
        if (use_flat_) {
            const std::size_t idx = flat_index(layer_id, expert_id);
            return ((inflight_bits_[idx >> 6] >> (idx & 63u)) & 1ULL) != 0ULL;
        }
        return inflight_keys_.find(make_key(layer_id, expert_id)) != inflight_keys_.end();
    }

    std::size_t queue_depth() const noexcept { return queue_.size(); }
    const std::vector<PrefetchIntent>& inflight_queue() const noexcept { return queue_; }

    void begin_round() noexcept {
        stats_.round_prefetch_bytes = 0;
        stats_.round_wasted_bytes = 0;
        round_pending_expected_waste_ = 0;
    }

    void record_prefetch_outcome(int layer_id, int expert_id, bool used, std::size_t bytes = 0) noexcept {
        if (used) return;
        std::size_t actual_bytes = bytes;
        if (actual_bytes == 0u) {
            for (const auto& intent : queue_) {
                if (intent.layer_id == layer_id && intent.expert_id == expert_id) {
                    actual_bytes = intent.bytes;
                    break;
                }
            }
            if (actual_bytes == 0u) actual_bytes = cfg_.expert_blob_bytes;
        }
        const std::uint64_t b = static_cast<std::uint64_t>(actual_bytes);
        auto sat_add = [](std::uint64_t a, std::uint64_t x) noexcept -> std::uint64_t {
            constexpr std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();
            return (x > kMax - a) ? kMax : (a + x);
        };
        stats_.round_wasted_bytes = sat_add(stats_.round_wasted_bytes, b);
        stats_.total_wasted_bytes = sat_add(stats_.total_wasted_bytes, b);
    }

    std::vector<PrefetchIntent> schedule(const std::vector<ExpertPrediction>& predictions) {
        std::vector<PrefetchIntent> scheduled;
        stats_.predictions_received += static_cast<std::uint64_t>(predictions.size());

        if (!cfg_.enabled || !cfg_.is_valid()) {
            stats_.filtered_disabled += static_cast<std::uint64_t>(predictions.size());
            return scheduled;
        }

        const bool use_learned = cfg_.learned_placement_enabled || is_mtp_learned_placement_enabled();
        const std::size_t env_cap = mtp_prefetch_traffic_cap_bytes_from_env();
        const std::size_t wasted_cap =
            (cfg_.max_wasted_bytes_per_round > 0) ? cfg_.max_wasted_bytes_per_round : env_cap;

        scratch_scored_.clear();
        scratch_scored_.reserve(predictions.size());
        for (std::size_t i = 0; i < predictions.size(); ++i) {
            const auto& p = predictions[i];
            const bool fin_conf = std::isfinite(p.confidence);
            const double clamped_conf = fin_conf ? std::clamp(p.confidence, 0.0, 1.0) : -1.0;
            double util = fin_conf ? clamped_conf : -1.0;
            if (use_learned && fin_conf && std::isfinite(p.miss_latency_us) && p.miss_latency_us > 0.0) {
                const std::size_t b = (p.expert_bytes > 0) ? p.expert_bytes : cfg_.expert_blob_bytes;
                if (b > 0u) {
                    const double u = (clamped_conf * p.miss_latency_us) / static_cast<double>(b);
                    if (std::isfinite(u)) util = u;
                }
            }
            scratch_scored_.push_back(ScoredPred{i, util, clamped_conf});
        }

        std::stable_sort(scratch_scored_.begin(), scratch_scored_.end(),
                         [&](const ScoredPred& sa, const ScoredPred& sb) noexcept {
                             const auto& a = predictions[sa.idx];
                             const auto& b = predictions[sb.idx];
                             if (a.horizon_step != b.horizon_step) return a.horizon_step < b.horizon_step;
                             if (use_learned && sa.utility != sb.utility) return sa.utility > sb.utility;
                             if (sa.clamped_conf != sb.clamped_conf) return sa.clamped_conf > sb.clamped_conf;
                             if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
                             return a.expert_id < b.expert_id;
                         });

        if (use_flat_) {
            if (++batch_gen_ == 0u) {
                std::fill(batch_gen_marks_.begin(), batch_gen_marks_.end(), 0u);
                batch_gen_ = 1u;
            }
        } else {
            batch_seen_.clear();
        }
        const std::size_t max_depth = static_cast<std::size_t>(cfg_.max_queue_depth);
        scheduled.reserve(std::min(scratch_scored_.size(), max_depth));

        for (const auto& sp : scratch_scored_) {
            const auto& pred = predictions[sp.idx];
            if (!is_valid_expert(pred.layer_id, pred.expert_id) ||
                pred.horizon_step < 1 || pred.horizon_step > cfg_.lookahead_horizon ||
                !std::isfinite(pred.confidence)) {
                ++stats_.filtered_invalid;
                continue;
            }
            if (pred.layer_id >= cfg_.cutoff_layer) {
                ++stats_.filtered_cutoff_layer;
                continue;
            }
            if (pred.confidence < cfg_.min_confidence) {
                ++stats_.filtered_low_confidence;
                continue;
            }

            if (use_flat_) {
                const std::size_t idx = flat_index(pred.layer_id, pred.expert_id);
                const std::size_t word = idx >> 6;
                const std::uint64_t mask = 1ULL << (idx & 63u);
                if ((hot_bits_[word] & mask) != 0ULL) {
                    ++stats_.filtered_resident_hot;
                    continue;
                }
                if ((inflight_bits_[word] & mask) != 0ULL || batch_gen_marks_[idx] == batch_gen_) {
                    ++stats_.filtered_duplicate;
                    continue;
                }
            } else {
                const std::uint64_t key = make_key(pred.layer_id, pred.expert_id);
                if (hot_resident_.find(key) != hot_resident_.end()) {
                    ++stats_.filtered_resident_hot;
                    continue;
                }
                if (inflight_keys_.find(key) != inflight_keys_.end() ||
                    batch_seen_.find(key) != batch_seen_.end()) {
                    ++stats_.filtered_duplicate;
                    continue;
                }
            }

            if (queue_.size() >= max_depth) {
                ++stats_.filtered_queue_full;
                continue;
            }

            const std::size_t blob_bytes =
                (pred.expert_bytes > 0) ? pred.expert_bytes : cfg_.expert_blob_bytes;
            const double clamped_conf = std::clamp(pred.confidence, 0.0, 1.0);
            auto expected_waste_u64 = [](std::size_t bytes, double conf) noexcept -> std::uint64_t {
                if (conf <= 0.0) return static_cast<std::uint64_t>(bytes);
                if (conf >= 1.0) return 0ULL;
                const double w = std::ceil(static_cast<double>(bytes) * (1.0 - conf));
                if (!std::isfinite(w) || w >= static_cast<double>(bytes)) {
                    return static_cast<std::uint64_t>(bytes);
                }
                return (w <= 0.0) ? 0ULL : static_cast<std::uint64_t>(w);
            };
            const std::uint64_t expected_waste = expected_waste_u64(blob_bytes, clamped_conf);

            if (wasted_cap > 0u) {
                const std::uint64_t cap_u64 = static_cast<std::uint64_t>(wasted_cap);
                const std::uint64_t rem_waste =
                    (stats_.round_wasted_bytes < cap_u64) ? (cap_u64 - stats_.round_wasted_bytes) : 0ULL;
                if (rem_waste == 0ULL ||
                    static_cast<std::uint64_t>(blob_bytes) > rem_waste ||
                    round_pending_expected_waste_ > rem_waste ||
                    expected_waste > rem_waste - round_pending_expected_waste_) {
                    ++stats_.filtered_traffic_cap;
                    continue;
                }
            }
            if (cfg_.max_round_prefetch_bytes > 0u) {
                const std::uint64_t round_cap = static_cast<std::uint64_t>(cfg_.max_round_prefetch_bytes);
                if (stats_.round_prefetch_bytes >= round_cap ||
                    static_cast<std::uint64_t>(blob_bytes) > round_cap - stats_.round_prefetch_bytes) {
                    ++stats_.filtered_traffic_cap;
                    continue;
                }
            }

            const PrefetchIntent intent{
                pred.layer_id, pred.expert_id, pred.confidence,
                pred.horizon_step, blob_bytes, next_seq_id_++};
            const std::size_t prev_q_size = queue_.size();
            const std::uint64_t key = use_flat_ ? 0ULL : make_key(pred.layer_id, pred.expert_id);
            bool inserted_inflight = false;
            try {
                if (!use_flat_) {
                    inserted_inflight = inflight_keys_.insert(key).second;
                    batch_seen_.insert(key);
                }
                queue_.push_back(intent);
                scheduled.push_back(intent);
            } catch (...) {
                if (queue_.size() > prev_q_size) queue_.pop_back();
                if (inserted_inflight) inflight_keys_.erase(key);
                throw;
            }
            if (use_flat_) {
                const std::size_t idx = flat_index(pred.layer_id, pred.expert_id);
                inflight_bits_[idx >> 6] |= (1ULL << (idx & 63u));
                batch_gen_marks_[idx] = batch_gen_;
            }
            auto sat_add = [](std::uint64_t a, std::uint64_t x) noexcept -> std::uint64_t {
                constexpr std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();
                return (x > kMax - a) ? kMax : (a + x);
            };
            ++stats_.intents_scheduled;
            stats_.round_prefetch_bytes = sat_add(stats_.round_prefetch_bytes, static_cast<std::uint64_t>(blob_bytes));
            stats_.total_prefetch_bytes = sat_add(stats_.total_prefetch_bytes, static_cast<std::uint64_t>(blob_bytes));
            round_pending_expected_waste_ = sat_add(round_pending_expected_waste_, expected_waste);
            if (queue_.size() > stats_.peak_queue_depth) {
                stats_.peak_queue_depth = static_cast<std::uint64_t>(queue_.size());
            }
        }

        stats_.hot_evictions = 0;
        return scheduled;
    }

    // In-place compaction with zero heap allocation per layer retirement.
    std::size_t complete_layer(int layer_id) {
        std::size_t write_idx = 0;
        std::size_t retired = 0;
        for (std::size_t i = 0; i < queue_.size(); ++i) {
            if (queue_[i].layer_id == layer_id) {
                const double clamped_conf = std::clamp(queue_[i].confidence, 0.0, 1.0);
                const std::uint64_t exp_waste = [&]() noexcept -> std::uint64_t {
                    if (clamped_conf <= 0.0) return static_cast<std::uint64_t>(queue_[i].bytes);
                    if (clamped_conf >= 1.0) return 0ULL;
                    const double w = std::ceil(static_cast<double>(queue_[i].bytes) * (1.0 - clamped_conf));
                    if (!std::isfinite(w) || w >= static_cast<double>(queue_[i].bytes)) {
                        return static_cast<std::uint64_t>(queue_[i].bytes);
                    }
                    return (w <= 0.0) ? 0ULL : static_cast<std::uint64_t>(w);
                }();
                if (round_pending_expected_waste_ >= exp_waste) {
                    round_pending_expected_waste_ -= exp_waste;
                } else {
                    round_pending_expected_waste_ = 0;
                }
                if (use_flat_) {
                    const std::size_t idx = flat_index(queue_[i].layer_id, queue_[i].expert_id);
                    inflight_bits_[idx >> 6] &= ~(1ULL << (idx & 63u));
                } else {
                    inflight_keys_.erase(make_key(queue_[i].layer_id, queue_[i].expert_id));
                }
                ++retired;
            } else {
                if (write_idx != i) queue_[write_idx] = queue_[i];
                ++write_idx;
            }
        }
        queue_.resize(write_idx);
        stats_.intents_completed += static_cast<std::uint64_t>(retired);
        return retired;
    }

    void clear_queue() noexcept {
        if (use_flat_) {
            for (const auto& intent : queue_) {
                const std::size_t idx = flat_index(intent.layer_id, intent.expert_id);
                inflight_bits_[idx >> 6] &= ~(1ULL << (idx & 63u));
            }
        } else {
            inflight_keys_.clear();
        }
        queue_.clear();
        round_pending_expected_waste_ = 0;
    }

    void reset_stats() noexcept {
        stats_ = MtpGovernorStats{};
        round_pending_expected_waste_ = 0;
    }

private:
    struct ScoredPred {
        std::size_t idx;
        double utility;
        double clamped_conf;
    };

    static std::uint64_t make_key(int layer_id, int expert_id) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_id)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(expert_id));
    }

    std::size_t flat_index(int layer_id, int expert_id) const noexcept {
        return static_cast<std::size_t>(layer_id) * static_cast<std::size_t>(cfg_.n_experts) +
               static_cast<std::size_t>(expert_id);
    }

    bool is_valid_expert(int layer_id, int expert_id) const noexcept {
        return layer_id >= 0 && layer_id < cfg_.n_layers &&
               expert_id >= 0 && expert_id < cfg_.n_experts;
    }

    MtpPrefetchConfig cfg_;
    bool use_flat_ = false;
    std::size_t flat_total_ = 0;
    std::vector<std::uint64_t> hot_bits_;
    std::vector<std::uint64_t> inflight_bits_;
    std::vector<std::uint32_t> batch_gen_marks_;
    std::uint32_t batch_gen_ = 0;
    std::unordered_set<std::uint64_t> hot_resident_;
    std::unordered_set<std::uint64_t> inflight_keys_;
    std::unordered_set<std::uint64_t> batch_seen_;
    std::vector<ScoredPred> scratch_scored_;
    std::vector<PrefetchIntent> queue_;
    MtpGovernorStats stats_;
    std::uint64_t round_pending_expected_waste_ = 0;
    std::uint64_t next_seq_id_ = 1;
};

struct MtpPrefetchSimResult {
    bool enabled = false;
    int n_layers = 40;
    int cutoff_layer = 36;
    int top_k = 8;
    int prediction_width = 8;
    double target_hit_rate = 0.0;
    double achieved_cold_hit_rate = 0.0;
    double hot_resident_fraction = 0.0;

    int total_active_experts = 0;
    int hot_resident_hits = 0;
    int cold_experts_total = 0;
    int cutoff_cold_experts = 0;
    int prefetch_scheduled = 0;
    int prefetch_hits = 0;
    int prefetch_misses = 0;

    double on_demand_stall_ms_per_tok = 0.0;
    double prefetched_exposed_stall_ms_per_tok = 0.0;
    double hidden_overlap_ms_per_tok = 0.0;
    double stall_saved_ms_per_tok = 0.0;
    double stall_reduction_pct = 0.0;

    std::uint64_t peak_queue_depth = 0;
    std::uint64_t hot_evictions = 0;
    bool bit_exact = true;
    double delta_kld = 0.0;
    double wasted_bytes_per_tok = 0.0;
    std::uint64_t filtered_traffic_cap = 0;
};

namespace detail {

class MtpPrefetchSplitMix64 {
public:
    explicit MtpPrefetchSplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    std::uint64_t state_;
};

}  // namespace detail

inline MtpPrefetchSimResult simulate_mtp_prefetch_40l(
    const MtpPrefetchConfig& cfg,
    double mtp_hit_rate,
    double hot_resident_fraction = 0.50,
    int prediction_width = 8,
    int n_tokens = 256,
    std::uint64_t seed = 0x535452415441ULL) {
    MtpPrefetchSimResult res;
    res.enabled = cfg.enabled;
    res.n_layers = cfg.n_layers;
    res.cutoff_layer = cfg.cutoff_layer;
    res.top_k = cfg.top_k;
    res.prediction_width = prediction_width;
    res.target_hit_rate = std::max(0.0, std::min(1.0, mtp_hit_rate));
    res.hot_resident_fraction = std::max(0.0, std::min(1.0, hot_resident_fraction));
    res.bit_exact = true;
    res.delta_kld = 0.0;
    res.hot_evictions = 0;

    if (!cfg.is_valid() || n_tokens <= 0) return res;

    const int n_hot_pool = std::max(1, std::min(cfg.n_experts - cfg.top_k, cfg.n_experts / 4));
    const int cold_pool_size = cfg.n_experts - n_hot_pool;
    if (cold_pool_size <= 0) return res;

    const double expert_on_demand_ms = cfg.single_expert_on_demand_ms();
    const double overlap_budget_ms =
        cfg.layer_compute_ms * (1.0 + 0.15 * static_cast<double>(cfg.lookahead_horizon - 1));

    MtpPrefetchGovernor governor(cfg);
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int e = 0; e < n_hot_pool; ++e) governor.set_hot_resident(layer, e, true);
    }

    detail::MtpPrefetchSplitMix64 rng(seed);
    std::uint64_t sum_active = 0, sum_hot_hits = 0, sum_cold_total = 0;
    std::uint64_t sum_cutoff_cold = 0, sum_prefetch_hits = 0;
    std::uint64_t sum_prefetch_misses = 0, sum_prefetch_scheduled = 0;
    double total_on_demand_ms = 0.0, total_exposed_ms = 0.0, total_hidden_ms = 0.0;

    std::vector<std::vector<int>> exact_active(static_cast<std::size_t>(cfg.n_layers));
    std::vector<std::vector<int>> exact_cold(static_cast<std::size_t>(cfg.n_layers));
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        exact_active[static_cast<std::size_t>(layer)].reserve(static_cast<std::size_t>(cfg.top_k));
        exact_cold[static_cast<std::size_t>(layer)].reserve(static_cast<std::size_t>(cfg.top_k));
    }
    std::vector<ExpertPrediction> preds;
    preds.reserve(static_cast<std::size_t>(std::max(prediction_width, cfg.top_k)));

    auto issue_predictions_for_layer = [&](int target_layer, int horizon_step) {
        if (target_layer < 0 || target_layer >= cfg.n_layers) return;
        const auto& active = exact_active[static_cast<std::size_t>(target_layer)];
        const auto& cold = exact_cold[static_cast<std::size_t>(target_layer)];
        preds.clear();

        int proposed = 0;
        for (int e : active) {
            if (governor.is_hot_resident(target_layer, e) && proposed < prediction_width) {
                preds.push_back(ExpertPrediction{target_layer, e, 0.85, horizon_step});
                ++proposed;
            }
        }
        for (int e : cold) {
            if (rng.next_unit() < res.target_hit_rate) {
                preds.push_back(ExpertPrediction{
                    target_layer, e, std::max(cfg.min_confidence + 0.05, 0.72), horizon_step});
                ++proposed;
            }
        }
        int decoy_offset = 0;
        int decoy_rank = 0;
        while (proposed < prediction_width && decoy_offset < cold_pool_size) {
            const int decoy_id = n_hot_pool +
                                 ((static_cast<int>(rng.next_u64() %
                                  static_cast<std::uint64_t>(cold_pool_size)) + decoy_offset) %
                                  cold_pool_size);
            ++decoy_offset;
            if (std::find(cold.begin(), cold.end(), decoy_id) == cold.end()) {
                const double conf = std::max(0.05, 0.42 - 0.05 * static_cast<double>(decoy_rank++));
                preds.push_back(ExpertPrediction{target_layer, decoy_id, conf, horizon_step});
                ++proposed;
            }
        }
        sum_prefetch_scheduled += static_cast<std::uint64_t>(governor.schedule(preds).size());
    };

    for (int tok = 0; tok < n_tokens; ++tok) {
        governor.clear_queue();
        governor.begin_round();
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            auto& active = exact_active[static_cast<std::size_t>(layer)];
            auto& cold = exact_cold[static_cast<std::size_t>(layer)];
            active.clear();
            cold.clear();
            int hot_count = 0, cold_count = 0;
            for (int k = 0; k < cfg.top_k; ++k) {
                if (rng.next_unit() < res.hot_resident_fraction && hot_count < n_hot_pool) {
                    active.push_back((static_cast<int>(rng.next_u64() %
                                     static_cast<std::uint64_t>(n_hot_pool)) + hot_count++) % n_hot_pool);
                } else {
                    const int cold_id = n_hot_pool +
                                        ((static_cast<int>(rng.next_u64() %
                                         static_cast<std::uint64_t>(cold_pool_size)) + cold_count++) %
                                         cold_pool_size);
                    active.push_back(cold_id);
                    cold.push_back(cold_id);
                }
            }
        }

        for (int h = 1; h <= cfg.lookahead_horizon; ++h) issue_predictions_for_layer(h - 1, h);

        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            if (layer + cfg.lookahead_horizon < cfg.n_layers) {
                issue_predictions_for_layer(layer + cfg.lookahead_horizon, cfg.lookahead_horizon);
            }
            const auto& cold = exact_cold[static_cast<std::size_t>(layer)];
            const int n_cold = static_cast<int>(cold.size());
            sum_active += static_cast<std::uint64_t>(cfg.top_k);
            sum_hot_hits += static_cast<std::uint64_t>(cfg.top_k - n_cold);
            sum_cold_total += static_cast<std::uint64_t>(n_cold);
            if (layer >= cfg.cutoff_layer) sum_cutoff_cold += static_cast<std::uint64_t>(n_cold);

            const double layer_on_demand_ms = static_cast<double>(n_cold) * expert_on_demand_ms;
            total_on_demand_ms += layer_on_demand_ms;
            if (!cfg.enabled) {
                total_exposed_ms += layer_on_demand_ms;
                continue;
            }

            int layer_hits = 0;
            for (int cold_id : cold) {
                if (governor.is_prefetched(layer, cold_id)) ++layer_hits;
            }
            for (const auto& intent : governor.inflight_queue()) {
                if (intent.layer_id == layer &&
                    std::find(cold.begin(), cold.end(), intent.expert_id) == cold.end()) {
                    governor.record_prefetch_outcome(layer, intent.expert_id, false, intent.bytes);
                }
            }
            const int layer_misses = n_cold - layer_hits;
            sum_prefetch_hits += static_cast<std::uint64_t>(layer_hits);
            sum_prefetch_misses += static_cast<std::uint64_t>(layer_misses);

            const double hit_transfer_ms = static_cast<double>(layer_hits) * expert_on_demand_ms;
            const double hidden_ms = std::min(hit_transfer_ms, overlap_budget_ms);
            total_hidden_ms += hidden_ms;
            total_exposed_ms += std::max(0.0, hit_transfer_ms - hidden_ms) +
                                static_cast<double>(layer_misses) * expert_on_demand_ms;
            governor.complete_layer(layer);
        }
    }

    const double inv_tok = 1.0 / static_cast<double>(n_tokens);
    auto avg_i = [inv_tok](std::uint64_t v) noexcept {
        return static_cast<int>(std::llround(static_cast<double>(v) * inv_tok));
    };
    res.total_active_experts = avg_i(sum_active);
    res.hot_resident_hits = avg_i(sum_hot_hits);
    res.cold_experts_total = avg_i(sum_cold_total);
    res.cutoff_cold_experts = avg_i(sum_cutoff_cold);
    res.prefetch_scheduled = avg_i(sum_prefetch_scheduled);
    res.prefetch_hits = avg_i(sum_prefetch_hits);
    res.prefetch_misses = avg_i(sum_prefetch_misses);

    const std::uint64_t eligible_cold = sum_cold_total - sum_cutoff_cold;
    res.achieved_cold_hit_rate =
        (eligible_cold > 0) ? (static_cast<double>(sum_prefetch_hits) / static_cast<double>(eligible_cold)) : 0.0;
    res.on_demand_stall_ms_per_tok = total_on_demand_ms * inv_tok;
    res.prefetched_exposed_stall_ms_per_tok = total_exposed_ms * inv_tok;
    res.hidden_overlap_ms_per_tok = total_hidden_ms * inv_tok;
    res.stall_saved_ms_per_tok = res.on_demand_stall_ms_per_tok - res.prefetched_exposed_stall_ms_per_tok;
    res.stall_reduction_pct = (res.on_demand_stall_ms_per_tok > 0.0)
                                  ? (100.0 * res.stall_saved_ms_per_tok / res.on_demand_stall_ms_per_tok)
                                  : 0.0;
    res.peak_queue_depth = governor.stats().peak_queue_depth;
    res.hot_evictions = governor.stats().hot_evictions;
    res.bit_exact = true;
    res.delta_kld = 0.0;
    res.wasted_bytes_per_tok = static_cast<double>(governor.stats().total_wasted_bytes) * inv_tok;
    res.filtered_traffic_cap = governor.stats().filtered_traffic_cap;
    return res;
}

}  // namespace strata::core
