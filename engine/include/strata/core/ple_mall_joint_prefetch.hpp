#pragma once
// PLE-MALL-Prefetch: Per-Layer Embedding (PLE Q5_1/Q8_0) + MoE Expert Joint Infinity Cache (MALL)
// Pinning & Asynchronous Overlap Prefetch Planner (RX 7800 XT gfx1101 / RTX 3060 sm_86).
// Hard invariants: strictly 0-SSD PASS, <= 52 MiB MALL cap, dynamic default-OFF STRATA_PLE_MALL_PREFETCH
// & STRATA_PLE_PREDICTIVE_PREFETCH.

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPleMallPrefetch = "STRATA_PLE_MALL_PREFETCH";
inline constexpr const char* kEnvPleMallPredictivePrefetch = "STRATA_PLE_PREDICTIVE_PREFETCH";
inline constexpr const char* kEnvPleMallQueueDepth = "STRATA_PLE_QUEUE_DEPTH";
inline constexpr const char* kEnvPleMallRamCacheMib = "STRATA_PLE_RAM_CACHE_MIB";

inline constexpr std::uint64_t kPleMallRx7800XtTotalBytes = sota_common::kRx7800XtMallBytes;
inline constexpr std::uint64_t kPleMallRx7800XtSafePinBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr std::uint64_t kPleMallRtx3060L2TotalBytes = sota_common::kRtx3060L2Bytes;
inline constexpr std::uint64_t kPleMallRtx3060L2SafePinBytes = 2516582ULL;  // 2.4 MiB exact
inline constexpr std::uint64_t kPleMallDefaultHostDdr5Bytes = sota_common::kHostDdr5Bytes;

inline constexpr double kPleMallRx7800XtDefaultPcieGbps = 24.0;
inline constexpr double kPleMallRtx3060DefaultPcieGbps = 18.0;
inline constexpr double kPleMallDefaultAsyncLaunchUs = 2.5;

inline constexpr std::uint32_t kPleQ51BlockElems = 32u;
inline constexpr std::uint32_t kPleQ51BlockBytes = 24u;
inline constexpr std::uint32_t kPleMallDefaultQueueDepth = 32u;
inline constexpr std::uint32_t kPleMallMaxQueueDepth = 256u;
inline constexpr std::uint64_t kPleMallDefaultRamCacheMib = 512ULL;
inline constexpr std::uint64_t kPleMallMaxRamCacheMib = 8192ULL;

inline bool ple_mall_prefetch_enabled() noexcept {
    return env_flag_enabled(kEnvPleMallPrefetch);
}

inline bool ple_mall_predictive_prefetch_enabled() noexcept {
    return env_flag_enabled(kEnvPleMallPredictivePrefetch);
}

inline std::uint32_t ple_mall_queue_depth(std::uint32_t default_depth = kPleMallDefaultQueueDepth,
                                          std::uint32_t max_depth = kPleMallMaxQueueDepth) noexcept {
    const std::uint32_t cap = max_depth == 0u ? 1u : max_depth;
    const std::uint32_t fallback = std::clamp(default_depth == 0u ? 1u : default_depth, 1u, cap);
    const int parsed = env_int(kEnvPleMallQueueDepth, -1);
    if (parsed <= 0) return fallback;
    const std::uint32_t u = static_cast<std::uint32_t>(parsed);
    return (std::min)(u, cap);
}

inline std::uint64_t ple_mall_ram_cache_mib(std::uint64_t default_mib = kPleMallDefaultRamCacheMib,
                                            std::uint64_t max_mib = kPleMallMaxRamCacheMib) noexcept {
    const std::uint64_t fallback = (std::min)(default_mib, max_mib);
    const char* raw = std::getenv(kEnvPleMallRamCacheMib);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    while (*raw == ' ' || *raw == '\t') ++raw;
    if (*raw == '\0' || *raw == '-') return fallback;
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (end == raw || errno == ERANGE) return fallback;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return fallback;
    return (std::min)(static_cast<std::uint64_t>(parsed), max_mib);
}

enum class PleMallTargetArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    Custom = 2
};

enum class PleQuantFormat : std::uint8_t {
    Q5_1 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    Fp16 = 3
};

enum class PleMallStorageTier : std::uint8_t {
    GpuMallOrL2 = 0,
    GpuVram = 1,
    HostDdr5Pinned = 2,
    ForbiddenSsd = 3
};

enum class PleMallPlanStatus : std::uint8_t {
    Ok = 0,
    ZeroDimOrEmpty = 1,
    CachePressureSpillToRam = 2,
    SsdOffloadBlocked = 3,
    SanitizedInvalidInputs = 4
};

inline constexpr std::uint64_t ple_mall_sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > (std::numeric_limits<std::uint64_t>::max)() - b)
               ? (std::numeric_limits<std::uint64_t>::max)()
               : (a + b);
}

inline constexpr std::uint64_t ple_mall_sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    if (a > (std::numeric_limits<std::uint64_t>::max)() / b)
        return (std::numeric_limits<std::uint64_t>::max)();
    return a * b;
}

inline double ple_mall_sanitize_nonneg(double v, bool& sanitized) noexcept {
    if (!std::isfinite(v) || v < 0.0) { sanitized = true; return 0.0; }
    return v;
}

inline double ple_mall_clamp01(double v) noexcept {
    const double f = sota_common::sanitize_finite_f64(v, 0.0);
    return std::clamp(f, 0.0, 1.0);
}

inline constexpr std::uint64_t ple_row_bytes_for_dim(std::uint64_t ple_hidden_dim,
                                                     PleQuantFormat fmt = PleQuantFormat::Q5_1) noexcept {
    if (ple_hidden_dim == 0u) return 0u;
    if (fmt == PleQuantFormat::Fp16) return ple_mall_sat_mul(ple_hidden_dim, 2ULL);
    std::uint64_t block_bytes = static_cast<std::uint64_t>(kPleQ51BlockBytes);
    if (fmt == PleQuantFormat::Q8_0) block_bytes = 34ULL;
    else if (fmt == PleQuantFormat::Q4_0) block_bytes = 18ULL;
    const std::uint64_t blocks = (ple_hidden_dim - 1ULL) / static_cast<std::uint64_t>(kPleQ51BlockElems) + 1ULL;
    return ple_mall_sat_mul(blocks, block_bytes);
}

struct PleTokenDedupResult {
    std::uint64_t raw_token_count = 0u;
    std::uint64_t unique_token_count = 0u;
    std::uint64_t duplicate_token_count = 0u;
    std::uint64_t raw_ple_bytes = 0u;
    std::uint64_t dedup_ple_bytes = 0u;
    std::uint64_t saved_ple_bytes = 0u;
    double dedup_savings_ratio = 0.0;
    std::vector<std::uint32_t> unique_token_ids;
};

struct PredictedMoeExpert {
    std::uint32_t expert_id = 0u;
    std::uint64_t weight_bytes = 0u;
    double predicted_score = 0.0;
    bool is_shared_expert = false;
};

struct PleMallPlannerConfig {
    PleMallTargetArch arch = PleMallTargetArch::Rx7800XtGfx1101;
    std::uint64_t safe_pin_budget_bytes = kPleMallRx7800XtSafePinBytes;
    std::uint64_t host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
    double pcie_effective_gbps = kPleMallRx7800XtDefaultPcieGbps;
    double async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
    bool stage_next_layer_ple_in_cache = true;
    bool enforce_zero_ssd_pass = true;
    PleMallStorageTier spill_tier = PleMallStorageTier::HostDdr5Pinned;

    static PleMallPlannerConfig for_rx7800xt() noexcept {
        return PleMallPlannerConfig{};
    }

    static PleMallPlannerConfig for_rtx3060() noexcept {
        PleMallPlannerConfig cfg;
        cfg.arch = PleMallTargetArch::Rtx3060Sm86;
        cfg.safe_pin_budget_bytes = kPleMallRtx3060L2SafePinBytes;
        cfg.pcie_effective_gbps = kPleMallRtx3060DefaultPcieGbps;
        return cfg;
    }
};

struct PleMallLayerRequest {
    std::uint32_t layer_index = 0u;
    std::uint64_t ple_row_bytes = 0u;
    std::vector<std::uint32_t> layer_l_tokens;
    std::vector<std::uint32_t> layer_l1_prefetch_tokens;
    std::vector<PredictedMoeExpert> layer_l1_experts;
    double layer_l_compute_us = 0.0;
    bool request_ssd_offload = false;
    // Roadmap #13: optional MTP draft tokens & RAM-first cache hit accounting (default-empty/zero).
    std::vector<std::uint32_t> mtp_draft_tokens;
    std::uint64_t ram_cache_hit_tokens = 0u;
    std::uint32_t direct_io_queue_depth = 0u;
};

struct PleMallJointPlan {
    bool env_enabled = false;
    bool zero_ssd_pass_verified = true;
    bool ssd_offload_blocked = false;
    bool inputs_sanitized = false;
    bool fits_cache_budget = true;
    PleMallTargetArch arch = PleMallTargetArch::Rx7800XtGfx1101;
    PleMallPlanStatus status = PleMallPlanStatus::Ok;
    PleMallStorageTier effective_spill_tier = PleMallStorageTier::HostDdr5Pinned;

    std::uint32_t layer_index = 0u;
    std::uint64_t safe_pin_budget_bytes = 0u;

    PleTokenDedupResult layer_l_dedup;
    PleTokenDedupResult layer_l1_dedup;

    std::uint64_t pinned_layer_l_ple_bytes = 0u;
    std::uint64_t spilled_layer_l_ple_bytes = 0u;
    std::uint64_t pinned_layer_l1_ple_bytes = 0u;
    std::uint64_t spilled_layer_l1_ple_bytes = 0u;
    std::uint64_t pinned_layer_l1_moe_bytes = 0u;
    std::uint64_t spilled_layer_l1_moe_bytes = 0u;
    std::uint64_t total_pinned_bytes = 0u;
    std::uint64_t remaining_cache_bytes = 0u;
    std::uint64_t total_ram_spill_bytes = 0u;
    std::uint64_t ssd_io_bytes = 0u;
    double cache_utilization_ratio = 0.0;

    std::vector<std::uint32_t> pinned_expert_ids;
    std::vector<std::uint32_t> spilled_expert_ids;

    bool async_ple_prefetch_scheduled = false;
    double ple_prefetch_transfer_us = 0.0;
    double compute_overlap_window_us = 0.0;
    double hidden_ple_transfer_us = 0.0;
    double exposed_ple_stall_us = 0.0;
    double prefetch_hidden_ratio = 1.0;
    double prefetch_issue_offset_us = 0.0;

    // Roadmap #13: MTP draft predictive prefetch & RAM-first cache coordination.
    bool predictive_prefetch_env_enabled = false;
    std::uint32_t effective_queue_depth = 0u;
    std::uint64_t effective_ram_cache_mib = 0u;
    PleTokenDedupResult mtp_draft_dedup;
    std::uint64_t pinned_mtp_draft_ple_bytes = 0u;
    std::uint64_t spilled_mtp_draft_ple_bytes = 0u;
    std::uint64_t ram_cache_ple_hit_tokens = 0u;
    std::uint64_t direct_io_ple_miss_tokens = 0u;
};

class PleMallJointPrefetchPlanner {
public:
    explicit PleMallJointPrefetchPlanner(PleMallPlannerConfig config = PleMallPlannerConfig::for_rx7800xt()) noexcept
        : config_(config) {
        sanitize_config_();
    }

    const PleMallPlannerConfig& config() const noexcept { return config_; }

    static PleTokenDedupResult deduplicate_tree_tokens(const std::vector<std::uint32_t>& tokens,
                                                       std::uint64_t ple_row_bytes) {
        PleTokenDedupResult out;
        out.raw_token_count = static_cast<std::uint64_t>(tokens.size());
        if (tokens.empty()) return out;

        out.unique_token_ids.reserve(tokens.size());
        if (tokens.size() <= 32u) {
            // Fast L1-resident zero-hash path for small decode / MTP draft trees.
            for (std::uint32_t tok : tokens) {
                if (std::find(out.unique_token_ids.begin(), out.unique_token_ids.end(), tok) ==
                    out.unique_token_ids.end()) {
                    out.unique_token_ids.push_back(tok);
                }
            }
        } else {
            std::unordered_set<std::uint32_t> seen;
            seen.reserve(tokens.size());
            for (std::uint32_t tok : tokens) {
                if (seen.insert(tok).second) out.unique_token_ids.push_back(tok);
            }
        }

        finalize_dedup_result_(out, ple_row_bytes);
        return out;
    }

    PleMallJointPlan plan(const PleMallLayerRequest& req) const {
        PleMallJointPlan out;
        out.env_enabled = ple_mall_prefetch_enabled();
        out.predictive_prefetch_env_enabled = ple_mall_predictive_prefetch_enabled();
        out.effective_queue_depth = (req.direct_io_queue_depth > 0u)
                                        ? std::min<std::uint32_t>(req.direct_io_queue_depth, kPleMallMaxQueueDepth)
                                        : ple_mall_queue_depth();
        out.effective_ram_cache_mib = ple_mall_ram_cache_mib();
        out.arch = config_.arch;
        out.layer_index = req.layer_index;
        out.safe_pin_budget_bytes = config_.safe_pin_budget_bytes;
        out.zero_ssd_pass_verified = true;
        out.ssd_io_bytes = 0u;
        out.effective_spill_tier = (config_.spill_tier == PleMallStorageTier::ForbiddenSsd)
                                       ? PleMallStorageTier::HostDdr5Pinned
                                       : config_.spill_tier;

        bool sanitized = config_sanitized_;
        if (req.request_ssd_offload || !config_.enforce_zero_ssd_pass ||
            config_.spill_tier == PleMallStorageTier::ForbiddenSsd) {
            out.ssd_offload_blocked = true;
        }

        const double compute_us = ple_mall_sanitize_nonneg(req.layer_l_compute_us, sanitized);
        out.compute_overlap_window_us = compute_us;

        out.layer_l_dedup = deduplicate_tree_tokens(req.layer_l_tokens, req.ple_row_bytes);
        out.layer_l1_dedup = req.layer_l1_prefetch_tokens.empty()
                                 ? out.layer_l_dedup
                                 : deduplicate_tree_tokens(req.layer_l1_prefetch_tokens, req.ple_row_bytes);

        // Deduplicate MTP draft tokens against already-covered layer_l / layer_l1 tokens and bound by queue depth.
        if (!req.mtp_draft_tokens.empty()) {
            std::unordered_set<std::uint32_t> covered;
            covered.reserve(out.layer_l_dedup.unique_token_ids.size() + out.layer_l1_dedup.unique_token_ids.size() +
                            req.mtp_draft_tokens.size());
            for (std::uint32_t tok : out.layer_l_dedup.unique_token_ids) covered.insert(tok);
            for (std::uint32_t tok : out.layer_l1_dedup.unique_token_ids) covered.insert(tok);

            std::uint64_t inspected = 0ULL;
            out.mtp_draft_dedup.unique_token_ids.reserve(
                (std::min)(req.mtp_draft_tokens.size(), static_cast<std::size_t>(out.effective_queue_depth)));
            for (std::uint32_t tok : req.mtp_draft_tokens) {
                if (out.mtp_draft_dedup.unique_token_ids.size() >= static_cast<std::size_t>(out.effective_queue_depth)) {
                    break;
                }
                ++inspected;
                if (covered.insert(tok).second) {
                    out.mtp_draft_dedup.unique_token_ids.push_back(tok);
                }
            }
            out.mtp_draft_dedup.raw_token_count = inspected;
            finalize_dedup_result_(out.mtp_draft_dedup, req.ple_row_bytes);
        }

        const std::uint64_t total_unique_ple_tokens = ple_mall_sat_add(
            out.layer_l1_dedup.unique_token_count, out.mtp_draft_dedup.unique_token_count);
        out.ram_cache_ple_hit_tokens = (std::min)(req.ram_cache_hit_tokens, total_unique_ple_tokens);
        out.direct_io_ple_miss_tokens = total_unique_ple_tokens - out.ram_cache_ple_hit_tokens;

        if (req.ple_row_bytes == 0u && req.layer_l1_experts.empty()) {
            out.inputs_sanitized = sanitized;
            out.remaining_cache_bytes = out.safe_pin_budget_bytes;
            out.prefetch_hidden_ratio = 1.0;
            out.exposed_ple_stall_us = 0.0;
            out.status = out.ssd_offload_blocked
                             ? PleMallPlanStatus::SsdOffloadBlocked
                             : (sanitized ? PleMallPlanStatus::SanitizedInvalidInputs
                                          : PleMallPlanStatus::ZeroDimOrEmpty);
            return out;
        }

        std::uint64_t budget_left = out.safe_pin_budget_bytes;
        auto allocate_ple_slice = [&](std::uint64_t demand_bytes, std::uint64_t row_bytes,
                                      std::uint64_t& pinned_out, std::uint64_t& spilled_out) {
            if (demand_bytes == 0u || row_bytes == 0u) {
                pinned_out = 0u; spilled_out = 0u; return;
            }
            if (demand_bytes <= budget_left) {
                pinned_out = demand_bytes;
                spilled_out = 0u;
                budget_left -= demand_bytes;
            } else {
                const std::uint64_t fit_rows = budget_left / row_bytes;
                pinned_out = std::min<std::uint64_t>(ple_mall_sat_mul(fit_rows, row_bytes), budget_left);
                spilled_out = (demand_bytes >= pinned_out) ? (demand_bytes - pinned_out) : 0u;
                budget_left -= pinned_out;
            }
        };

        allocate_ple_slice(out.layer_l_dedup.dedup_ple_bytes, req.ple_row_bytes,
                           out.pinned_layer_l_ple_bytes, out.spilled_layer_l_ple_bytes);
        if (config_.stage_next_layer_ple_in_cache) {
            allocate_ple_slice(out.layer_l1_dedup.dedup_ple_bytes, req.ple_row_bytes,
                               out.pinned_layer_l1_ple_bytes, out.spilled_layer_l1_ple_bytes);
            if (out.mtp_draft_dedup.dedup_ple_bytes > 0u) {
                allocate_ple_slice(out.mtp_draft_dedup.dedup_ple_bytes, req.ple_row_bytes,
                                   out.pinned_mtp_draft_ple_bytes, out.spilled_mtp_draft_ple_bytes);
            }
        } else {
            out.pinned_layer_l1_ple_bytes = 0u;
            out.spilled_layer_l1_ple_bytes = out.layer_l1_dedup.dedup_ple_bytes;
            out.pinned_mtp_draft_ple_bytes = 0u;
            out.spilled_mtp_draft_ple_bytes = out.mtp_draft_dedup.dedup_ple_bytes;
        }

        struct RankedExpert {
            std::uint32_t expert_id = 0u;
            std::uint64_t weight_bytes = 0u;
            double score = 0.0;
            bool is_shared = false;
            std::size_t order = 0u;
        };
        std::vector<RankedExpert> unique_experts;
        unique_experts.reserve(req.layer_l1_experts.size());
        if (req.layer_l1_experts.size() <= 32u) {
            for (std::size_t i = 0; i < req.layer_l1_experts.size(); ++i) {
                const auto& e = req.layer_l1_experts[i];
                const double clean_score = ple_mall_sanitize_nonneg(e.predicted_score, sanitized);
                if (e.weight_bytes == 0u) continue;
                bool dup = false;
                for (const auto& prev : unique_experts) {
                    if (prev.expert_id == e.expert_id) { dup = true; break; }
                }
                if (!dup) unique_experts.push_back(RankedExpert{e.expert_id, e.weight_bytes, clean_score, e.is_shared_expert, i});
            }
        } else {
            std::unordered_set<std::uint32_t> seen_experts;
            seen_experts.reserve(req.layer_l1_experts.size());
            for (std::size_t i = 0; i < req.layer_l1_experts.size(); ++i) {
                const auto& e = req.layer_l1_experts[i];
                const double clean_score = ple_mall_sanitize_nonneg(e.predicted_score, sanitized);
                if (e.weight_bytes == 0u) continue;
                if (!seen_experts.insert(e.expert_id).second) continue;
                unique_experts.push_back(RankedExpert{e.expert_id, e.weight_bytes, clean_score, e.is_shared_expert, i});
            }
        }

        std::sort(unique_experts.begin(), unique_experts.end(), [](const RankedExpert& a, const RankedExpert& b) {
            if (a.is_shared != b.is_shared) return a.is_shared > b.is_shared;
            if (a.score != b.score) return a.score > b.score;
            if (a.weight_bytes != b.weight_bytes) return a.weight_bytes < b.weight_bytes;
            return a.order < b.order;
        });

        for (const auto& e : unique_experts) {
            if (e.weight_bytes <= budget_left) {
                budget_left -= e.weight_bytes;
                out.pinned_layer_l1_moe_bytes = ple_mall_sat_add(out.pinned_layer_l1_moe_bytes, e.weight_bytes);
                out.pinned_expert_ids.push_back(e.expert_id);
            } else {
                out.spilled_layer_l1_moe_bytes = ple_mall_sat_add(out.spilled_layer_l1_moe_bytes, e.weight_bytes);
                out.spilled_expert_ids.push_back(e.expert_id);
            }
        }

        out.total_pinned_bytes = ple_mall_sat_add(
            ple_mall_sat_add(
                ple_mall_sat_add(out.pinned_layer_l_ple_bytes, out.pinned_layer_l1_ple_bytes),
                out.pinned_mtp_draft_ple_bytes),
            out.pinned_layer_l1_moe_bytes);
        out.remaining_cache_bytes = budget_left;
        out.total_ram_spill_bytes = ple_mall_sat_add(
            ple_mall_sat_add(
                ple_mall_sat_add(out.spilled_layer_l_ple_bytes, out.spilled_layer_l1_ple_bytes),
                out.spilled_mtp_draft_ple_bytes),
            out.spilled_layer_l1_moe_bytes);
        out.fits_cache_budget = (out.total_pinned_bytes <= out.safe_pin_budget_bytes);

        if (out.safe_pin_budget_bytes > 0u) {
            out.cache_utilization_ratio = ple_mall_clamp01(
                static_cast<double>(out.total_pinned_bytes) / static_cast<double>(out.safe_pin_budget_bytes));
        }

        const std::uint64_t prefetch_bytes = ple_mall_sat_add(
            out.layer_l1_dedup.dedup_ple_bytes, out.mtp_draft_dedup.dedup_ple_bytes);
        if (prefetch_bytes > 0u) {
            out.async_ple_prefetch_scheduled = true;
            const double bytes_per_us = config_.pcie_effective_gbps * 1000.0;
            if (bytes_per_us > 0.0 && std::isfinite(bytes_per_us)) {
                const double raw_transfer_us =
                    (static_cast<double>(prefetch_bytes) / bytes_per_us) + config_.async_launch_overhead_us;
                if (std::isfinite(raw_transfer_us)) {
                    out.ple_prefetch_transfer_us = raw_transfer_us;
                } else {
                    sanitized = true;
                    out.ple_prefetch_transfer_us = (std::numeric_limits<double>::max)();
                }
            } else {
                sanitized = true;
                out.ple_prefetch_transfer_us = config_.async_launch_overhead_us;
            }
            out.hidden_ple_transfer_us = (std::min)(out.ple_prefetch_transfer_us, compute_us);
            out.exposed_ple_stall_us = (std::max)(0.0, out.ple_prefetch_transfer_us - compute_us);
            out.prefetch_hidden_ratio = (out.ple_prefetch_transfer_us > 0.0)
                                            ? ple_mall_clamp01(out.hidden_ple_transfer_us / out.ple_prefetch_transfer_us)
                                            : 1.0;
            out.prefetch_issue_offset_us =
                (compute_us > out.ple_prefetch_transfer_us) ? (compute_us - out.ple_prefetch_transfer_us) : 0.0;
        } else {
            out.async_ple_prefetch_scheduled = false;
            out.ple_prefetch_transfer_us = 0.0;
            out.hidden_ple_transfer_us = 0.0;
            out.exposed_ple_stall_us = 0.0;
            out.prefetch_hidden_ratio = 1.0;
            out.prefetch_issue_offset_us = 0.0;
        }

        out.inputs_sanitized = sanitized;
        if (out.ssd_offload_blocked) out.status = PleMallPlanStatus::SsdOffloadBlocked;
        else if (sanitized) out.status = PleMallPlanStatus::SanitizedInvalidInputs;
        else if (out.total_ram_spill_bytes > 0u) out.status = PleMallPlanStatus::CachePressureSpillToRam;
        else out.status = PleMallPlanStatus::Ok;
        return out;
    }

private:
    static void finalize_dedup_result_(PleTokenDedupResult& out, std::uint64_t ple_row_bytes) noexcept {
        out.unique_token_count = static_cast<std::uint64_t>(out.unique_token_ids.size());
        out.duplicate_token_count = out.raw_token_count - out.unique_token_count;
        out.raw_ple_bytes = ple_mall_sat_mul(out.raw_token_count, ple_row_bytes);
        out.dedup_ple_bytes = ple_mall_sat_mul(out.unique_token_count, ple_row_bytes);
        out.saved_ple_bytes = ple_mall_sat_mul(out.duplicate_token_count, ple_row_bytes);
        out.dedup_savings_ratio = (out.raw_token_count > 0u)
                                      ? ple_mall_clamp01(static_cast<double>(out.duplicate_token_count) /
                                                         static_cast<double>(out.raw_token_count))
                                      : 0.0;
    }

    PleMallPlannerConfig config_;
    bool config_sanitized_ = false;

    void sanitize_config_() noexcept {
        if (config_.arch == PleMallTargetArch::Rx7800XtGfx1101 &&
            config_.safe_pin_budget_bytes > kPleMallRx7800XtSafePinBytes) {
            config_.safe_pin_budget_bytes = kPleMallRx7800XtSafePinBytes;
            config_sanitized_ = true;
        } else if (config_.arch == PleMallTargetArch::Rtx3060Sm86 &&
                   config_.safe_pin_budget_bytes > kPleMallRtx3060L2SafePinBytes) {
            config_.safe_pin_budget_bytes = kPleMallRtx3060L2SafePinBytes;
            config_sanitized_ = true;
        }
        if (!std::isfinite(config_.pcie_effective_gbps) || config_.pcie_effective_gbps <= 0.0 ||
            !std::isfinite(config_.pcie_effective_gbps * 1000.0)) {
            config_.pcie_effective_gbps = (config_.arch == PleMallTargetArch::Rtx3060Sm86)
                                              ? kPleMallRtx3060DefaultPcieGbps
                                              : kPleMallRx7800XtDefaultPcieGbps;
            config_sanitized_ = true;
        }
        if (!std::isfinite(config_.async_launch_overhead_us) || config_.async_launch_overhead_us < 0.0) {
            config_.async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
            config_sanitized_ = true;
        }
        if (config_.host_ddr5_budget_bytes == 0u) {
            config_.host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
            config_sanitized_ = true;
        }
    }
};

}  // namespace strata::core
