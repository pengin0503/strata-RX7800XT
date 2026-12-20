#pragma once
// engine/include/strata/core/snapkv_heavy_hitter_planner.hpp
//
// SnapKV / H2O Heavy-Hitter & Observation-Window KV Eviction Planner
// for ultra-long context (128K-1M) decode.
// Header-only C++20 in namespace strata::core.
//
// Invariants:
//   - Dynamic runtime env toggle STRATA_SNAPKV_HEAVY_HITTER (default OFF; exact "1").
//   - GDN Linear-Only Guard (linear-recurrence layers strictly bypassed).
//   - STRATA_KV_FP8 == 0, STRATA_HC_Q8 == 0, 0-SSD PASS.
//   - Full NaN / +/-Inf sanitization and overflow-safe uint64_t byte accounting.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvSnapKvHeavyHitter = "STRATA_SNAPKV_HEAVY_HITTER";
inline constexpr const char* kEnvSnapKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSnapKvHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSnapKvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

inline constexpr std::uint64_t kSnapKvMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSnapKvGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSnapKvRx7800XtSafeCapBytes = 14848ULL * kSnapKvMiB;
inline constexpr std::uint64_t kSnapKvRtx3060SafeCapBytes = 11264ULL * kSnapKvMiB;
inline constexpr std::uint64_t kSnapKvDualGpuSafeCapBytes =
    kSnapKvRx7800XtSafeCapBytes + kSnapKvRtx3060SafeCapBytes;

inline constexpr std::size_t kSnapKvContext128K = 131072u;
inline constexpr std::size_t kSnapKvContext256K = 262144u;
inline constexpr std::size_t kSnapKvContext1M = 1048576u;

inline constexpr std::size_t kSnapKvDefaultSinkTokens = 4u;
inline constexpr std::size_t kSnapKvDefaultRecentWindow = 512u;
inline constexpr std::size_t kSnapKvDefaultPoolKernel = 7u;

namespace snapkv_detail {

inline bool is_env_disabled_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    return (den == 0ULL || num == 0ULL) ? 0ULL : (1ULL + ((num - 1ULL) / den));
}

inline float sanitize_score(float v, std::size_t& non_finite_counter) noexcept {
    if (!std::isfinite(v)) {
        ++non_finite_counter;
        return 0.0f;
    }
    return (v < 0.0f) ? 0.0f : v;
}

inline float clamp_nonneg_double_to_float(double v) noexcept {
    if (!std::isfinite(v) || v <= 0.0) return 0.0f;
    constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
    if (v >= kFltMax) return std::numeric_limits<float>::max();
    const float f = static_cast<float>(v);
    return std::isfinite(f) ? f : std::numeric_limits<float>::max();
}

inline void split_gpu_kv_bytes(std::uint64_t total_kv,
                               std::uint64_t primary_cap,
                               std::uint64_t& out_primary,
                               std::uint64_t& out_secondary) noexcept {
    if (total_kv <= primary_cap) {
        out_primary = total_kv;
        out_secondary = 0ULL;
    } else {
        out_primary = primary_cap;
        out_secondary = total_kv - primary_cap;
    }
}

}  // namespace snapkv_detail

inline bool snapkv_kv_fp8_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvFp8Guard);
}

inline bool snapkv_hc_q8_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvHcQ8Guard);
}

inline bool snapkv_zero_ssd_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvAllowSsdSpill);
}

inline bool snapkv_heavy_hitter_enabled() noexcept {
    if (!snapkv_kv_fp8_invariant_ok() ||
        !snapkv_hc_q8_invariant_ok() ||
        !snapkv_zero_ssd_invariant_ok()) {
        return false;
    }
    return env_flag_enabled(kEnvSnapKvHeavyHitter);
}

enum class SnapKvLayerKind : std::uint8_t {
    FullSoftmaxAttention = 0,
    GdnLinearRecurrence = 1
};

enum class SnapKvPrecision : std::uint8_t {
    BF16 = 0,
    FP16 = 1,
    Q8_0 = 2,
    K8V4 = 3,
    Q4_0 = 4,
    FP8_Forbidden = 5
};

enum class SnapKvPoolingMode : std::uint8_t {
    MaxPool1D = 0,
    AvgPool1D = 1,
    HybridMaxAvg = 2
};

enum class SnapKvHardwareTarget : std::uint8_t {
    Rx7800Xt16GiB = 0,
    DualGpu28GiB = 1,
    Custom = 2
};

enum class SnapKvStatus : std::uint8_t {
    Ok = 0,
    BypassGdnLinearOnly = 1,
    Fp8Forbidden = 2,
    HcQ8Forbidden = 3,
    SsdSpillForbidden = 4,
    InvalidConfig = 5,
    OverflowDetected = 6,
    InsufficientVramBudget = 7
};

inline constexpr bool snapkv_layer_kind_valid(SnapKvLayerKind kind) noexcept {
    return static_cast<std::uint8_t>(kind) <= static_cast<std::uint8_t>(SnapKvLayerKind::GdnLinearRecurrence);
}

inline constexpr bool snapkv_precision_valid(SnapKvPrecision prec) noexcept {
    return static_cast<std::uint8_t>(prec) <= static_cast<std::uint8_t>(SnapKvPrecision::FP8_Forbidden);
}

inline constexpr bool snapkv_pooling_mode_valid(SnapKvPoolingMode mode) noexcept {
    return static_cast<std::uint8_t>(mode) <= static_cast<std::uint8_t>(SnapKvPoolingMode::HybridMaxAvg);
}

inline constexpr bool snapkv_hardware_target_valid(SnapKvHardwareTarget hw) noexcept {
    return static_cast<std::uint8_t>(hw) <= static_cast<std::uint8_t>(SnapKvHardwareTarget::Custom);
}

inline constexpr bool snapkv_precision_is_fp8(SnapKvPrecision prec) noexcept {
    return prec == SnapKvPrecision::FP8_Forbidden;
}

inline bool snapkv_bytes_per_head_token(std::uint32_t head_dim,
                                        SnapKvPrecision prec,
                                        std::uint64_t& out_bytes) noexcept {
    out_bytes = 0ULL;
    if (head_dim == 0u || snapkv_precision_is_fp8(prec)) return false;
    const std::uint64_t dim = static_cast<std::uint64_t>(head_dim);
    switch (prec) {
        case SnapKvPrecision::BF16:
        case SnapKvPrecision::FP16:
            return sota_common::checked_mul_u64(dim, 4ULL, out_bytes);
        case SnapKvPrecision::Q8_0:
            return sota_common::checked_mul_u64(snapkv_detail::ceil_div_u64(dim, 32ULL), 68ULL, out_bytes);
        case SnapKvPrecision::K8V4:
            return sota_common::checked_mul_u64(snapkv_detail::ceil_div_u64(dim, 32ULL), 52ULL, out_bytes);
        case SnapKvPrecision::Q4_0:
            return sota_common::checked_mul_u64(snapkv_detail::ceil_div_u64(dim, 32ULL), 36ULL, out_bytes);
        case SnapKvPrecision::FP8_Forbidden:
            return false;
    }
    return false;
}

struct SnapKvPlannerConfig {
    SnapKvLayerKind layer_kind = SnapKvLayerKind::FullSoftmaxAttention;
    SnapKvHardwareTarget hardware = SnapKvHardwareTarget::Rx7800Xt16GiB;
    SnapKvPrecision kv_precision = SnapKvPrecision::K8V4;
    SnapKvPoolingMode pooling_mode = SnapKvPoolingMode::MaxPool1D;

    std::uint32_t num_softmax_layers = 12u;
    std::uint32_t num_kv_heads = 4u;
    std::uint32_t head_dim = 128u;

    std::uint64_t custom_vram_cap_bytes = 0ULL;
    std::uint64_t reserved_non_kv_bytes = 10ULL * kSnapKvGiB;

    std::size_t sink_tokens = kSnapKvDefaultSinkTokens;
    std::size_t recent_window_tokens = kSnapKvDefaultRecentWindow;
    std::size_t target_token_budget = 0u;
    std::size_t pool_kernel_size = kSnapKvDefaultPoolKernel;

    bool hc_q8_enabled = false;
    bool allow_ssd_spill = false;

    static SnapKvPlannerConfig make_preset(SnapKvHardwareTarget hw,
                                           std::uint64_t reserved_bytes,
                                           std::uint32_t softmax_layers,
                                           std::uint32_t kv_heads,
                                           std::uint32_t dim,
                                           SnapKvPrecision prec) noexcept {
        SnapKvPlannerConfig cfg{};
        cfg.hardware = hw;
        cfg.reserved_non_kv_bytes = reserved_bytes;
        cfg.num_softmax_layers = softmax_layers;
        cfg.num_kv_heads = kv_heads;
        cfg.head_dim = dim;
        cfg.kv_precision = prec;
        return cfg;
    }

    static SnapKvPlannerConfig rx7800xt_16gib(std::uint64_t reserved_bytes,
                                              std::uint32_t softmax_layers,
                                              std::uint32_t kv_heads,
                                              std::uint32_t dim,
                                              SnapKvPrecision prec = SnapKvPrecision::K8V4) noexcept {
        return make_preset(SnapKvHardwareTarget::Rx7800Xt16GiB, reserved_bytes, softmax_layers, kv_heads, dim, prec);
    }

    static SnapKvPlannerConfig dual_gpu_28gib(std::uint64_t reserved_bytes,
                                              std::uint32_t softmax_layers,
                                              std::uint32_t kv_heads,
                                              std::uint32_t dim,
                                              SnapKvPrecision prec = SnapKvPrecision::K8V4) noexcept {
        return make_preset(SnapKvHardwareTarget::DualGpu28GiB, reserved_bytes, softmax_layers, kv_heads, dim, prec);
    }
};

struct SnapKvVramBudget {
    SnapKvStatus status = SnapKvStatus::Ok;
    std::uint64_t total_vram_cap_bytes = 0ULL;
    std::uint64_t usable_kv_vram_bytes = 0ULL;
    std::uint64_t primary_gpu_kv_cap_bytes = 0ULL;
    std::uint64_t secondary_gpu_kv_cap_bytes = 0ULL;
    std::uint64_t bytes_per_token_per_layer = 0ULL;
    std::uint64_t bytes_per_token_all_softmax_layers = 0ULL;
    std::size_t max_tokens_by_vram = 0u;
    std::size_t effective_token_budget = 0u;
    bool zero_ssd_pass = true;
};

struct SnapKvEvictionPlan {
    SnapKvStatus status = SnapKvStatus::Ok;
    bool env_enabled = false;
    bool bypassed = false;
    bool gdn_state_untouched = false;
    bool eviction_applied = false;
    bool zero_ssd_pass = true;

    std::size_t input_seq_len = 0u;
    std::size_t effective_token_budget = 0u;
    std::size_t retained_sink_tokens = 0u;
    std::size_t retained_heavy_hitter_tokens = 0u;
    std::size_t retained_recent_tokens = 0u;
    std::size_t retained_total_tokens = 0u;
    std::size_t evicted_tokens = 0u;
    std::size_t sanitized_non_finite_scores = 0u;

    std::uint64_t total_kv_bytes_all_softmax_layers = 0ULL;
    std::uint64_t primary_gpu_kv_bytes = 0ULL;
    std::uint64_t secondary_gpu_kv_bytes = 0ULL;
    std::uint64_t usable_kv_vram_bytes = 0ULL;
    std::uint64_t ssd_spill_bytes = 0ULL;
    double compression_ratio = 1.0;

    std::vector<std::size_t> retained_indices;
};

struct SnapKvHybridModelPlan {
    SnapKvStatus status = SnapKvStatus::Ok;
    bool env_enabled = false;
    bool zero_ssd_pass = true;
    std::uint32_t total_layers = 0u;
    std::uint32_t gdn_bypassed_layers = 0u;
    std::uint32_t softmax_planned_layers = 0u;
    std::size_t effective_token_budget = 0u;
    std::uint64_t total_kv_bytes = 0ULL;
    std::uint64_t primary_gpu_kv_bytes = 0ULL;
    std::uint64_t secondary_gpu_kv_bytes = 0ULL;
    std::uint64_t usable_kv_vram_bytes = 0ULL;
    std::vector<SnapKvStatus> per_layer_status;
    std::vector<bool> per_layer_bypassed;
};

inline SnapKvStatus check_snapkv_invariants(const SnapKvPlannerConfig& cfg) noexcept {
    if (snapkv_precision_is_fp8(cfg.kv_precision) || !snapkv_kv_fp8_invariant_ok()) {
        return SnapKvStatus::Fp8Forbidden;
    }
    if (cfg.hc_q8_enabled || !snapkv_hc_q8_invariant_ok()) {
        return SnapKvStatus::HcQ8Forbidden;
    }
    if (cfg.allow_ssd_spill || !snapkv_zero_ssd_invariant_ok()) {
        return SnapKvStatus::SsdSpillForbidden;
    }
    return SnapKvStatus::Ok;
}

inline SnapKvVramBudget compute_snapkv_vram_budget(const SnapKvPlannerConfig& cfg) noexcept {
    SnapKvVramBudget out{};
    const SnapKvStatus inv = check_snapkv_invariants(cfg);
    if (inv != SnapKvStatus::Ok) {
        out.status = inv;
        out.zero_ssd_pass = (inv != SnapKvStatus::SsdSpillForbidden);
        return out;
    }
    if (!snapkv_hardware_target_valid(cfg.hardware) ||
        !snapkv_precision_valid(cfg.kv_precision) ||
        !snapkv_pooling_mode_valid(cfg.pooling_mode) ||
        cfg.num_softmax_layers == 0u || cfg.num_kv_heads == 0u || cfg.head_dim == 0u) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }

    std::uint64_t cap = 0ULL;
    std::uint64_t primary_cap = 0ULL;
    std::uint64_t secondary_cap = 0ULL;
    if (cfg.hardware == SnapKvHardwareTarget::Rx7800Xt16GiB) {
        cap = primary_cap = kSnapKvRx7800XtSafeCapBytes;
    } else if (cfg.hardware == SnapKvHardwareTarget::DualGpu28GiB) {
        cap = kSnapKvDualGpuSafeCapBytes;
        primary_cap = kSnapKvRx7800XtSafeCapBytes;
        secondary_cap = kSnapKvRtx3060SafeCapBytes;
    } else {
        cap = primary_cap = cfg.custom_vram_cap_bytes;
    }

    if (cap == 0ULL) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }
    if (cfg.reserved_non_kv_bytes >= cap) {
        out.status = SnapKvStatus::InsufficientVramBudget;
        out.total_vram_cap_bytes = cap;
        return out;
    }

    const std::uint64_t usable = cap - cfg.reserved_non_kv_bytes;
    std::uint64_t primary_kv_cap = 0ULL;
    std::uint64_t secondary_kv_cap = 0ULL;
    if (cfg.reserved_non_kv_bytes < primary_cap) {
        primary_kv_cap = primary_cap - cfg.reserved_non_kv_bytes;
        secondary_kv_cap = secondary_cap;
    } else {
        const std::uint64_t spill = cfg.reserved_non_kv_bytes - primary_cap;
        secondary_kv_cap = (spill < secondary_cap) ? (secondary_cap - spill) : 0ULL;
    }

    std::uint64_t per_head_tok = 0ULL;
    std::uint64_t per_layer_tok = 0ULL;
    std::uint64_t all_layers_tok = 0ULL;
    if (!snapkv_bytes_per_head_token(cfg.head_dim, cfg.kv_precision, per_head_tok) ||
        !sota_common::checked_mul_u64(per_head_tok, static_cast<std::uint64_t>(cfg.num_kv_heads), per_layer_tok) ||
        !sota_common::checked_mul_u64(per_layer_tok, static_cast<std::uint64_t>(cfg.num_softmax_layers), all_layers_tok)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }
    if (all_layers_tok == 0ULL) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }

    const std::uint64_t max_tok_u64 = usable / all_layers_tok;
    out.total_vram_cap_bytes = cap;
    out.usable_kv_vram_bytes = usable;
    out.bytes_per_token_per_layer = per_layer_tok;
    out.bytes_per_token_all_softmax_layers = all_layers_tok;
    if (max_tok_u64 == 0ULL) {
        out.status = SnapKvStatus::InsufficientVramBudget;
        return out;
    }

    const std::size_t max_tok =
        (max_tok_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            ? std::numeric_limits<std::size_t>::max()
            : static_cast<std::size_t>(max_tok_u64);
    const std::size_t eff_budget =
        (cfg.target_token_budget > 0u && cfg.target_token_budget < max_tok) ? cfg.target_token_budget : max_tok;

    out.status = SnapKvStatus::Ok;
    out.primary_gpu_kv_cap_bytes = primary_kv_cap;
    out.secondary_gpu_kv_cap_bytes = secondary_kv_cap;
    out.max_tokens_by_vram = max_tok;
    out.effective_token_budget = eff_budget;
    out.zero_ssd_pass = true;
    return out;
}

inline std::vector<float> aggregate_observation_window_scores(
    const float* attn_matrix,
    std::size_t obs_queries,
    std::size_t prefix_len,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    std::vector<float> agg(prefix_len, 0.0f);
    if (attn_matrix == nullptr || obs_queries == 0u || prefix_len == 0u) {
        if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = 0u;
        return agg;
    }

    std::vector<double> accum(prefix_len, 0.0);
    for (std::size_t q = 0u; q < obs_queries; ++q) {
        const float* row = attn_matrix + (q * prefix_len);
        for (std::size_t k = 0u; k < prefix_len; ++k) {
            accum[k] += static_cast<double>(snapkv_detail::sanitize_score(row[k], non_finite));
        }
    }
    const double inv_q = 1.0 / static_cast<double>(obs_queries);
    for (std::size_t k = 0u; k < prefix_len; ++k) {
        agg[k] = snapkv_detail::clamp_nonneg_double_to_float(accum[k] * inv_q);
    }
    if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = non_finite;
    return agg;
}

inline std::vector<float> blend_snapkv_h2o_scores(
    const std::vector<float>& obs_scores,
    const std::vector<float>& h2o_cumulative_scores,
    float alpha = 0.5f,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    const double a = std::isfinite(alpha) ? static_cast<double>(std::clamp(alpha, 0.0f, 1.0f)) : 0.5;
    const double b = 1.0 - a;
    const std::size_t n = (std::max)(obs_scores.size(), h2o_cumulative_scores.size());
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0u; i < n; ++i) {
        const float o = (i < obs_scores.size()) ? snapkv_detail::sanitize_score(obs_scores[i], non_finite) : 0.0f;
        const float h = (i < h2o_cumulative_scores.size())
                            ? snapkv_detail::sanitize_score(h2o_cumulative_scores[i], non_finite)
                            : 0.0f;
        out[i] = snapkv_detail::clamp_nonneg_double_to_float(a * static_cast<double>(o) + b * static_cast<double>(h));
    }
    if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = non_finite;
    return out;
}

// O(N) 1D MaxPool / AvgPool / HybridMaxAvg using a single flat monotonic queue (no std::deque).
inline std::vector<float> pool_importance_scores_1d(
    const float* raw_scores,
    std::size_t n,
    std::size_t kernel_size,
    SnapKvPoolingMode mode,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    if (raw_scores == nullptr || n == 0u) {
        if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = 0u;
        return std::vector<float>(n, 0.0f);
    }

    std::vector<float> clean(n);
    for (std::size_t i = 0u; i < n; ++i) {
        clean[i] = snapkv_detail::sanitize_score(raw_scores[i], non_finite);
    }

    std::size_t k = (kernel_size == 0u) ? 1u : kernel_size;
    if ((k & 1u) == 0u) ++k;
    if (k <= 1u || n == 1u) {
        if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = non_finite;
        return clean;
    }

    const std::size_t half = k / 2u;
    std::vector<float> result(n, 0.0f);

    auto fill_max_pool = [&](std::vector<float>& dst) {
        std::vector<std::size_t> mq;
        mq.reserve(n);
        std::size_t head = 0u;
        std::size_t right_added = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t win_lo = (i > half) ? (i - half) : 0u;
            const std::size_t win_hi = (half < (n - 1u - i)) ? (i + half) : (n - 1u);
            while (right_added <= win_hi) {
                const float v = clean[right_added];
                while (mq.size() > head && clean[mq.back()] <= v) mq.pop_back();
                mq.push_back(right_added++);
            }
            while (head < mq.size() && mq[head] < win_lo) ++head;
            dst[i] = (head < mq.size()) ? clean[mq[head]] : 0.0f;
        }
    };

    auto fill_avg_pool = [&](std::vector<float>& dst, bool blend_with_existing) {
        double max_clean = 0.0;
        for (std::size_t i = 0u; i < n; ++i) {
            const double v = static_cast<double>(clean[i]);
            if (v > max_clean) max_clean = v;
        }
        const bool use_direct_sum = (k <= 64u) || (max_clean > 1e12);
        std::vector<double> prefix;
        if (!use_direct_sum) {
            prefix.assign(n + 1u, 0.0);
            for (std::size_t i = 0u; i < n; ++i) {
                prefix[i + 1u] = prefix[i] + static_cast<double>(clean[i]);
            }
        }
        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t win_lo = (i > half) ? (i - half) : 0u;
            const std::size_t win_hi = (half < (n - 1u - i)) ? (i + half) : (n - 1u);
            double sum = 0.0;
            if (use_direct_sum) {
                for (std::size_t j = win_lo; j <= win_hi; ++j) sum += static_cast<double>(clean[j]);
            } else {
                sum = prefix[win_hi + 1u] - prefix[win_lo];
            }
            const double avg = sum / static_cast<double>((win_hi - win_lo) + 1u);
            const float av = snapkv_detail::clamp_nonneg_double_to_float(avg);
            dst[i] = blend_with_existing
                         ? snapkv_detail::clamp_nonneg_double_to_float(
                               0.5 * static_cast<double>(dst[i]) + 0.5 * static_cast<double>(av))
                         : av;
        }
    };

    if (mode == SnapKvPoolingMode::MaxPool1D) {
        fill_max_pool(result);
    } else if (mode == SnapKvPoolingMode::AvgPool1D) {
        fill_avg_pool(result, false);
    } else {
        fill_max_pool(result);
        fill_avg_pool(result, true);
    }

    if (out_sanitized_non_finite != nullptr) *out_sanitized_non_finite = non_finite;
    return result;
}

inline SnapKvEvictionPlan plan_snapkv_eviction(const SnapKvPlannerConfig& cfg,
                                               const float* raw_importance_scores,
                                               std::size_t seq_len) {
    SnapKvEvictionPlan plan{};
    plan.env_enabled = snapkv_heavy_hitter_enabled();
    plan.input_seq_len = seq_len;

    const SnapKvStatus inv = check_snapkv_invariants(cfg);
    if (inv != SnapKvStatus::Ok) {
        plan.status = inv;
        plan.zero_ssd_pass = (inv != SnapKvStatus::SsdSpillForbidden);
        return plan;
    }
    if (!snapkv_layer_kind_valid(cfg.layer_kind)) {
        plan.status = SnapKvStatus::InvalidConfig;
        return plan;
    }
    if (cfg.layer_kind == SnapKvLayerKind::GdnLinearRecurrence) {
        plan.status = SnapKvStatus::BypassGdnLinearOnly;
        plan.bypassed = true;
        plan.gdn_state_untouched = true;
        return plan;
    }

    const SnapKvVramBudget budget = compute_snapkv_vram_budget(cfg);
    if (budget.status != SnapKvStatus::Ok) {
        plan.status = budget.status;
        plan.zero_ssd_pass = budget.zero_ssd_pass;
        plan.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;
        return plan;
    }

    plan.effective_token_budget = budget.effective_token_budget;
    plan.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;

    auto assign_vram_bytes = [&](std::size_t retained_count) -> bool {
        std::uint64_t total_kv = 0ULL;
        if (!sota_common::checked_mul_u64(static_cast<std::uint64_t>(retained_count),
                                          budget.bytes_per_token_all_softmax_layers,
                                          total_kv)) {
            plan.status = SnapKvStatus::OverflowDetected;
            return false;
        }
        plan.total_kv_bytes_all_softmax_layers = total_kv;
        snapkv_detail::split_gpu_kv_bytes(
            total_kv, budget.primary_gpu_kv_cap_bytes, plan.primary_gpu_kv_bytes, plan.secondary_gpu_kv_bytes);
        return true;
    };

    if (seq_len == 0u) {
        assign_vram_bytes(0u);
        return plan;
    }

    if (seq_len <= budget.effective_token_budget) {
        plan.retained_indices.resize(seq_len);
        for (std::size_t i = 0u; i < seq_len; ++i) plan.retained_indices[i] = i;
        const std::size_t sinks = (std::min)(cfg.sink_tokens, seq_len);
        const std::size_t recent = (std::min)(cfg.recent_window_tokens, seq_len - sinks);
        plan.retained_sink_tokens = sinks;
        plan.retained_heavy_hitter_tokens = seq_len - sinks - recent;
        plan.retained_recent_tokens = recent;
        plan.retained_total_tokens = seq_len;
        if (!assign_vram_bytes(seq_len)) plan.retained_indices.clear();
        return plan;
    }

    const std::size_t B = budget.effective_token_budget;
    const std::size_t sink_count = (std::min)(cfg.sink_tokens, B);
    const std::size_t budget_after_sinks = B - sink_count;
    const std::size_t recent_count =
        (std::min)(cfg.recent_window_tokens, (std::min)(budget_after_sinks, seq_len - sink_count));
    const std::size_t hh_budget = budget_after_sinks - recent_count;
    const std::size_t middle_begin = sink_count;
    const std::size_t middle_end = seq_len - recent_count;
    const std::size_t middle_len = (middle_begin < middle_end) ? (middle_end - middle_begin) : 0u;
    const std::size_t take_k = (std::min)(hh_budget, middle_len);

    std::size_t sanitized_count = 0u;
    std::vector<std::size_t> selected_hh;
    if (take_k > 0u) {
        if (raw_importance_scores == nullptr) {
            // All scores tie at 0.0f; tie-breaker selects highest (most recent) middle indices.
            selected_hh.resize(take_k);
            const std::size_t start = middle_end - take_k;
            for (std::size_t i = 0u; i < take_k; ++i) selected_hh[i] = start + i;
        } else if (take_k == middle_len) {
            for (std::size_t i = 0u; i < seq_len; ++i) {
                (void)snapkv_detail::sanitize_score(raw_importance_scores[i], sanitized_count);
            }
            selected_hh.resize(middle_len);
            for (std::size_t i = 0u; i < middle_len; ++i) selected_hh[i] = middle_begin + i;
        } else {
            const std::vector<float> pooled = pool_importance_scores_1d(
                raw_importance_scores, seq_len, cfg.pool_kernel_size, cfg.pooling_mode, &sanitized_count);
            selected_hh.resize(middle_len);
            for (std::size_t i = 0u; i < middle_len; ++i) selected_hh[i] = middle_begin + i;

            auto cmp_desc = [&pooled](std::size_t lhs, std::size_t rhs) noexcept {
                return (pooled[lhs] != pooled[rhs]) ? (pooled[lhs] > pooled[rhs]) : (lhs > rhs);
            };
            std::nth_element(selected_hh.begin(),
                             selected_hh.begin() + static_cast<std::ptrdiff_t>(take_k),
                             selected_hh.end(),
                             cmp_desc);
            selected_hh.resize(take_k);
            std::sort(selected_hh.begin(), selected_hh.end());
        }
    } else if (raw_importance_scores != nullptr) {
        for (std::size_t i = 0u; i < seq_len; ++i) {
            (void)snapkv_detail::sanitize_score(raw_importance_scores[i], sanitized_count);
        }
    }
    plan.sanitized_non_finite_scores = sanitized_count;

    plan.retained_indices.reserve(sink_count + selected_hh.size() + recent_count);
    for (std::size_t i = 0u; i < sink_count; ++i) plan.retained_indices.push_back(i);
    plan.retained_indices.insert(plan.retained_indices.end(), selected_hh.begin(), selected_hh.end());
    for (std::size_t i = middle_end; i < seq_len; ++i) plan.retained_indices.push_back(i);

    const std::size_t retained = plan.retained_indices.size();
    plan.eviction_applied = true;
    plan.retained_sink_tokens = sink_count;
    plan.retained_heavy_hitter_tokens = selected_hh.size();
    plan.retained_recent_tokens = recent_count;
    plan.retained_total_tokens = retained;
    plan.evicted_tokens = seq_len - retained;
    plan.compression_ratio =
        (retained > 0u) ? (static_cast<double>(seq_len) / static_cast<double>(retained)) : 1.0;

    if (!assign_vram_bytes(retained)) plan.retained_indices.clear();
    return plan;
}

inline SnapKvEvictionPlan plan_snapkv_from_observation_window(
    const SnapKvPlannerConfig& cfg,
    const float* attn_matrix,
    std::size_t obs_queries,
    std::size_t seq_len) {
    if (check_snapkv_invariants(cfg) != SnapKvStatus::Ok ||
        !snapkv_layer_kind_valid(cfg.layer_kind) ||
        cfg.layer_kind == SnapKvLayerKind::GdnLinearRecurrence) {
        return plan_snapkv_eviction(cfg, nullptr, seq_len);
    }
    std::size_t obs_non_finite = 0u;
    const std::vector<float> agg =
        aggregate_observation_window_scores(attn_matrix, obs_queries, seq_len, &obs_non_finite);
    SnapKvEvictionPlan plan = plan_snapkv_eviction(cfg, agg.empty() ? nullptr : agg.data(), seq_len);
    if (plan.status == SnapKvStatus::Ok) plan.sanitized_non_finite_scores += obs_non_finite;
    return plan;
}

inline SnapKvHybridModelPlan plan_hybrid_model_snapkv(
    const SnapKvPlannerConfig& base_cfg,
    const std::vector<SnapKvLayerKind>& layer_kinds,
    std::size_t seq_len) {
    SnapKvHybridModelPlan out{};
    out.env_enabled = snapkv_heavy_hitter_enabled();
    if (layer_kinds.size() > (std::numeric_limits<std::uint32_t>::max)()) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }
    out.total_layers = static_cast<std::uint32_t>(layer_kinds.size());
    out.per_layer_status.resize(layer_kinds.size(), SnapKvStatus::Ok);
    out.per_layer_bypassed.resize(layer_kinds.size(), false);

    const SnapKvStatus inv = check_snapkv_invariants(base_cfg);
    if (inv != SnapKvStatus::Ok) {
        out.status = inv;
        out.zero_ssd_pass = (inv != SnapKvStatus::SsdSpillForbidden);
        std::fill(out.per_layer_status.begin(), out.per_layer_status.end(), inv);
        return out;
    }
    if (layer_kinds.empty()) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }

    std::uint32_t softmax_count = 0u;
    std::uint32_t gdn_count = 0u;
    for (std::size_t i = 0u; i < layer_kinds.size(); ++i) {
        if (!snapkv_layer_kind_valid(layer_kinds[i])) {
            out.status = SnapKvStatus::InvalidConfig;
            std::fill(out.per_layer_status.begin(), out.per_layer_status.end(), SnapKvStatus::InvalidConfig);
            return out;
        }
        if (layer_kinds[i] == SnapKvLayerKind::GdnLinearRecurrence) {
            ++gdn_count;
            out.per_layer_status[i] = SnapKvStatus::BypassGdnLinearOnly;
            out.per_layer_bypassed[i] = true;
        } else {
            ++softmax_count;
        }
    }

    out.gdn_bypassed_layers = gdn_count;
    out.softmax_planned_layers = softmax_count;
    if (softmax_count == 0u) {
        out.status = SnapKvStatus::BypassGdnLinearOnly;
        return out;
    }

    SnapKvPlannerConfig softmax_cfg = base_cfg;
    softmax_cfg.layer_kind = SnapKvLayerKind::FullSoftmaxAttention;
    softmax_cfg.num_softmax_layers = softmax_count;

    const SnapKvVramBudget budget = compute_snapkv_vram_budget(softmax_cfg);
    if (budget.status != SnapKvStatus::Ok) {
        out.status = budget.status;
        out.zero_ssd_pass = budget.zero_ssd_pass;
        for (std::size_t i = 0u; i < layer_kinds.size(); ++i) {
            if (layer_kinds[i] == SnapKvLayerKind::FullSoftmaxAttention) out.per_layer_status[i] = budget.status;
        }
        return out;
    }

    const std::size_t retained = (std::min)(seq_len, budget.effective_token_budget);
    std::uint64_t total_kv = 0ULL;
    if (!sota_common::checked_mul_u64(static_cast<std::uint64_t>(retained),
                                      budget.bytes_per_token_all_softmax_layers,
                                      total_kv)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }

    out.status = SnapKvStatus::Ok;
    out.effective_token_budget = budget.effective_token_budget;
    out.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;
    out.total_kv_bytes = total_kv;
    snapkv_detail::split_gpu_kv_bytes(
        total_kv, budget.primary_gpu_kv_cap_bytes, out.primary_gpu_kv_bytes, out.secondary_gpu_kv_bytes);
    return out;
}

}  // namespace strata::core
