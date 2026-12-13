#pragma once
// engine/include/strata/core/snapkv_heavy_hitter_planner.hpp
//
// Pack 24 Lane 4 (Track B: SOTA Inference Import — Wave 6-2):
// SnapKV / H2O Heavy-Hitter & Observation-Window KV Eviction Planner
// for ultra-long context (128K-1M) decode.
//
// Cherry-picked SOTA techniques:
//   - SnapKV (Li et al., 2024): Observation-window attention voting followed by
//     1D MaxPool / AvgPool clustering to retain contiguous high-importance KV
//     spans rather than isolated noisy tokens.
//   - H2O (Zhang et al., 2023): Heavy-Hitter Oracle cumulative attention score
//     retention balanced with a recent local sliding window.
//   - StreamingLLM Attention Sinks (Xiao et al., 2023): Immutable pinning of
//     the initial S sink tokens to preserve softmax stability across eviction.
//
// Hardware targets & invariants:
//   - 16 GiB RX 7800 XT (gfx1101, 14.5 GiB safe HIP cap).
//   - 28 GiB Dual-GPU (gfx1101 16 GiB + RTX 3060 sm_86 12 GiB, 25.5 GiB safe cap).
//   - Strict GDN Linear-Only Guard: Gated DeltaNet linear-recurrence layers are
//     NEVER evicted or modified (returns explicit bypass plan).
//   - Strict FP8 KV ban: STRATA_KV_FP8 == 0 (compile-time & runtime guard).
//   - Strict HC Q8 ban: STRATA_HC_Q8 == 0 (compile-time & runtime guard).
//   - Strict 0-SSD PASS: zero SSD spill; exact VRAM budget enforcement.
//   - Dynamic runtime env toggle: STRATA_SNAPKV_HEAVY_HITTER via
//     snapkv_heavy_hitter_enabled() (default OFF, NEVER static-const cached).
//   - Full NaN / +/-Inf score sanitization, zero-length / short-context no-op
//     retention, and overflow-safe uint64_t byte accounting.
//
// Header-only C++20 in namespace strata::core (zero external dependencies).

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

namespace strata::core {

// Environment variable names (read dynamically on every call; NEVER static-cached).
inline constexpr const char* kEnvSnapKvHeavyHitter = "STRATA_SNAPKV_HEAVY_HITTER";
inline constexpr const char* kEnvSnapKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSnapKvHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSnapKvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

// Hardware VRAM reference constants.
inline constexpr std::uint64_t kSnapKvMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSnapKvGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSnapKvRx7800XtTotalVramBytes = 16ULL * kSnapKvGiB;   // 16 GiB (gfx1101)
inline constexpr std::uint64_t kSnapKvRx7800XtSafeCapBytes = 14848ULL * kSnapKvMiB; // 14.5 GiB safe cap
inline constexpr std::uint64_t kSnapKvRtx3060TotalVramBytes = 12ULL * kSnapKvGiB;   // 12 GiB (sm_86)
inline constexpr std::uint64_t kSnapKvRtx3060SafeCapBytes = 11264ULL * kSnapKvMiB;  // 11.0 GiB safe cap
inline constexpr std::uint64_t kSnapKvDualGpuTotalVramBytes =
    kSnapKvRx7800XtTotalVramBytes + kSnapKvRtx3060TotalVramBytes;                   // 28 GiB
inline constexpr std::uint64_t kSnapKvDualGpuSafeCapBytes =
    kSnapKvRx7800XtSafeCapBytes + kSnapKvRtx3060SafeCapBytes;                       // 25.5 GiB safe cap

// Ultra-long context reference spans.
inline constexpr std::size_t kSnapKvContext128K = 131072u;
inline constexpr std::size_t kSnapKvContext256K = 262144u;
inline constexpr std::size_t kSnapKvContext512K = 524288u;
inline constexpr std::size_t kSnapKvContext1M = 1048576u;

// Default SnapKV / H2O parameters.
inline constexpr std::size_t kSnapKvDefaultSinkTokens = 4u;
inline constexpr std::size_t kSnapKvDefaultRecentWindow = 512u;
inline constexpr std::size_t kSnapKvDefaultObsWindow = 32u;
inline constexpr std::size_t kSnapKvDefaultPoolKernel = 7u;

namespace snapkv_detail {

inline bool is_env_disabled_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) {
        return 0ULL;
    }
    return 1ULL + ((num - 1ULL) / den);
}

inline float sanitize_score(float v, std::size_t& non_finite_counter) noexcept {
    if (!std::isfinite(v)) {
        ++non_finite_counter;
        return 0.0f;
    }
    return (v < 0.0f) ? 0.0f : v;
}

inline float clamp_nonneg_double_to_float(double v) noexcept {
    if (!std::isfinite(v) || v <= 0.0) {
        return 0.0f;
    }
    constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
    if (v >= kFltMax) {
        return std::numeric_limits<float>::max();
    }
    const float f = static_cast<float>(v);
    return std::isfinite(f) ? f : std::numeric_limits<float>::max();
}

}  // namespace snapkv_detail

// Runtime invariant guards (read dynamically on every call).
inline bool snapkv_kv_fp8_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvFp8Guard);
}

inline bool snapkv_hc_q8_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvHcQ8Guard);
}

inline bool snapkv_zero_ssd_invariant_ok() noexcept {
    return snapkv_detail::is_env_disabled_or_unset(kEnvSnapKvAllowSsdSpill);
}

// Dynamic runtime env toggle: reads STRATA_SNAPKV_HEAVY_HITTER on every call.
// Default OFF; ONLY exact "1" enables, and strictly requires STRATA_KV_FP8=0,
// STRATA_HC_Q8=0, and 0-SSD PASS (STRATA_ALLOW_SSD_KV_SPILL=0).
inline bool snapkv_heavy_hitter_enabled() noexcept {
    if (!snapkv_kv_fp8_invariant_ok() ||
        !snapkv_hc_q8_invariant_ok() ||
        !snapkv_zero_ssd_invariant_ok()) {
        return false;
    }
    return env_flag_enabled(kEnvSnapKvHeavyHitter);
}

enum class SnapKvLayerKind : std::uint8_t {
    FullSoftmaxAttention = 0,  // O(N) Softmax KV-cache layer (eligible for SnapKV/H2O)
    GdnLinearRecurrence = 1    // O(1) Gated DeltaNet linear recurrence (STRICTLY BYPASSED)
};

enum class SnapKvPrecision : std::uint8_t {
    BF16 = 0,           // 2 B/elem K + 2 B/elem V
    FP16 = 1,           // 2 B/elem K + 2 B/elem V
    Q8_0 = 2,           // 34 B per 32-elem group (32 B int8 + 2 B FP16 scale) for K & V
    K8V4 = 3,           // K=Q8_0 (34 B/32) + V=Q4_0 (18 B/32)
    Q4_0 = 4,           // 18 B per 32-elem group (16 B nibble + 2 B FP16 scale) for K & V
    FP8_Forbidden = 5   // Strictly forbidden under STRATA_KV_FP8 == 0
};

enum class SnapKvPoolingMode : std::uint8_t {
    MaxPool1D = 0,      // SnapKV 1D max pooling (preserves contiguous key clusters)
    AvgPool1D = 1,      // 1D average pooling (smooths single-token attention spikes)
    HybridMaxAvg = 2    // 50/50 blend of 1D max pooling and 1D average pooling
};

enum class SnapKvHardwareTarget : std::uint8_t {
    Rx7800Xt16GiB = 0,  // Single RX 7800 XT (gfx1101, 16 GiB total / 14.5 GiB safe cap)
    DualGpu28GiB = 1,   // Dual-GPU RX 7800 XT (gfx1101) + RTX 3060 (sm_86, 28 GiB / 25.5 GiB safe cap)
    Custom = 2          // Custom VRAM cap supplied in config
};

enum class SnapKvStatus : std::uint8_t {
    Ok = 0,
    BypassGdnLinearOnly = 1,      // Explicit bypass for GDN Linear-Only recurrence layers
    Fp8Forbidden = 2,             // Rejected: FP8 KV requested or STRATA_KV_FP8 != 0
    HcQ8Forbidden = 3,            // Rejected: HC Q8 requested or STRATA_HC_Q8 != 0
    SsdSpillForbidden = 4,        // Rejected: SSD spill requested or STRATA_ALLOW_SSD_KV_SPILL != 0
    InvalidConfig = 5,            // Invalid geometry or parameters
    OverflowDetected = 6,         // Overflow-safe byte accounting caught uint64 overflow
    InsufficientVramBudget = 7    // Usable VRAM cannot hold even 1 KV token across softmax layers
};

inline constexpr bool snapkv_layer_kind_valid(SnapKvLayerKind kind) noexcept {
    return kind == SnapKvLayerKind::FullSoftmaxAttention ||
           kind == SnapKvLayerKind::GdnLinearRecurrence;
}

inline constexpr bool snapkv_precision_valid(SnapKvPrecision prec) noexcept {
    switch (prec) {
        case SnapKvPrecision::BF16:
        case SnapKvPrecision::FP16:
        case SnapKvPrecision::Q8_0:
        case SnapKvPrecision::K8V4:
        case SnapKvPrecision::Q4_0:
        case SnapKvPrecision::FP8_Forbidden:
            return true;
    }
    return false;
}

inline constexpr bool snapkv_pooling_mode_valid(SnapKvPoolingMode mode) noexcept {
    return mode == SnapKvPoolingMode::MaxPool1D ||
           mode == SnapKvPoolingMode::AvgPool1D ||
           mode == SnapKvPoolingMode::HybridMaxAvg;
}

inline constexpr bool snapkv_hardware_target_valid(SnapKvHardwareTarget hw) noexcept {
    return hw == SnapKvHardwareTarget::Rx7800Xt16GiB ||
           hw == SnapKvHardwareTarget::DualGpu28GiB ||
           hw == SnapKvHardwareTarget::Custom;
}

inline constexpr bool snapkv_precision_is_fp8(SnapKvPrecision prec) noexcept {
    return prec == SnapKvPrecision::FP8_Forbidden;
}

// Exact KV bytes per token for a single KV head at the given head_dim and precision.
// Returns false on FP8 or uint64 overflow.
inline bool snapkv_bytes_per_head_token(std::uint32_t head_dim,
                                        SnapKvPrecision prec,
                                        std::uint64_t& out_bytes) noexcept {
    out_bytes = 0ULL;
    if (head_dim == 0u || snapkv_precision_is_fp8(prec)) {
        return false;
    }
    constexpr std::uint64_t kGroupSize = 32ULL;
    const std::uint64_t dim = static_cast<std::uint64_t>(head_dim);
    switch (prec) {
        case SnapKvPrecision::BF16:
        case SnapKvPrecision::FP16:
            return sota_common::checked_mul_u64(dim, 4ULL, out_bytes);
        case SnapKvPrecision::Q8_0: {
            const std::uint64_t groups = snapkv_detail::ceil_div_u64(dim, kGroupSize);
            return sota_common::checked_mul_u64(groups, 68ULL, out_bytes);  // 34 K + 34 V
        }
        case SnapKvPrecision::K8V4: {
            const std::uint64_t groups = snapkv_detail::ceil_div_u64(dim, kGroupSize);
            return sota_common::checked_mul_u64(groups, 52ULL, out_bytes);  // 34 K + 18 V
        }
        case SnapKvPrecision::Q4_0: {
            const std::uint64_t groups = snapkv_detail::ceil_div_u64(dim, kGroupSize);
            return sota_common::checked_mul_u64(groups, 36ULL, out_bytes);  // 18 K + 18 V
        }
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

    // Model KV geometry across Softmax layers.
    std::uint32_t num_softmax_layers = 12u;
    std::uint32_t num_kv_heads = 4u;
    std::uint32_t head_dim = 128u;

    // VRAM budget configuration (bytes).
    std::uint64_t custom_vram_cap_bytes = 0ULL;        // Used only when hardware == Custom
    std::uint64_t reserved_non_kv_bytes = 10ULL * kSnapKvGiB;  // Model weights + GDN states + workspace

    // SnapKV / H2O retention parameters.
    std::size_t sink_tokens = kSnapKvDefaultSinkTokens;           // Immutable attention sinks S
    std::size_t recent_window_tokens = kSnapKvDefaultRecentWindow; // Local sliding window W
    std::size_t target_token_budget = 0u;  // 0 => derive max tokens directly from exact VRAM budget
    std::size_t pool_kernel_size = kSnapKvDefaultPoolKernel;      // 1D pooling window (odd >= 1)

    // Invariant flags (MUST remain false).
    bool hc_q8_enabled = false;            // MUST be false (STRATA_HC_Q8=0)
    bool allow_ssd_spill = false;          // MUST be false (0-SSD PASS)

    static SnapKvPlannerConfig rx7800xt_16gib(std::uint64_t reserved_bytes,
                                              std::uint32_t softmax_layers,
                                              std::uint32_t kv_heads,
                                              std::uint32_t dim,
                                              SnapKvPrecision prec = SnapKvPrecision::K8V4) noexcept {
        SnapKvPlannerConfig cfg{};
        cfg.hardware = SnapKvHardwareTarget::Rx7800Xt16GiB;
        cfg.reserved_non_kv_bytes = reserved_bytes;
        cfg.num_softmax_layers = softmax_layers;
        cfg.num_kv_heads = kv_heads;
        cfg.head_dim = dim;
        cfg.kv_precision = prec;
        return cfg;
    }

    static SnapKvPlannerConfig dual_gpu_28gib(std::uint64_t reserved_bytes,
                                              std::uint32_t softmax_layers,
                                              std::uint32_t kv_heads,
                                              std::uint32_t dim,
                                              SnapKvPrecision prec = SnapKvPrecision::K8V4) noexcept {
        SnapKvPlannerConfig cfg{};
        cfg.hardware = SnapKvHardwareTarget::DualGpu28GiB;
        cfg.reserved_non_kv_bytes = reserved_bytes;
        cfg.num_softmax_layers = softmax_layers;
        cfg.num_kv_heads = kv_heads;
        cfg.head_dim = dim;
        cfg.kv_precision = prec;
        return cfg;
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

    // Strictly ascending, unique token indices in [0, input_seq_len).
    // Empty when bypassed (GDN Linear-Only) or input_seq_len == 0.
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

// Validates hard invariants (FP8 ban, HC_Q8 ban, 0-SSD PASS) for a config.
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

// Computes exact overflow-safe VRAM budget and maximum VRAM-resident token capacity
// for 16 GiB RX 7800 XT (gfx1101), 28 GiB Dual-GPU (gfx1101 + sm_86), or Custom target.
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
    switch (cfg.hardware) {
        case SnapKvHardwareTarget::Rx7800Xt16GiB:
            cap = kSnapKvRx7800XtSafeCapBytes;
            primary_cap = kSnapKvRx7800XtSafeCapBytes;
            secondary_cap = 0ULL;
            break;
        case SnapKvHardwareTarget::DualGpu28GiB:
            cap = kSnapKvDualGpuSafeCapBytes;
            primary_cap = kSnapKvRx7800XtSafeCapBytes;
            secondary_cap = kSnapKvRtx3060SafeCapBytes;
            break;
        case SnapKvHardwareTarget::Custom:
            cap = cfg.custom_vram_cap_bytes;
            primary_cap = cfg.custom_vram_cap_bytes;
            secondary_cap = 0ULL;
            break;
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

    // Allocate primary/secondary KV headroom: non-KV weights sit on primary first,
    // overflowing onto secondary if needed (never exceeding either GPU's safe cap).
    std::uint64_t primary_kv_cap = 0ULL;
    std::uint64_t secondary_kv_cap = 0ULL;
    if (cfg.reserved_non_kv_bytes < primary_cap) {
        primary_kv_cap = primary_cap - cfg.reserved_non_kv_bytes;
        secondary_kv_cap = secondary_cap;
    } else {
        const std::uint64_t spillover_reserved = cfg.reserved_non_kv_bytes - primary_cap;
        primary_kv_cap = 0ULL;
        secondary_kv_cap = (spillover_reserved < secondary_cap)
                               ? (secondary_cap - spillover_reserved)
                               : 0ULL;
    }

    std::uint64_t per_head_tok = 0ULL;
    if (!snapkv_bytes_per_head_token(cfg.head_dim, cfg.kv_precision, per_head_tok)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }

    std::uint64_t per_layer_tok = 0ULL;
    if (!sota_common::checked_mul_u64(per_head_tok,
                                        static_cast<std::uint64_t>(cfg.num_kv_heads),
                                        per_layer_tok)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }

    std::uint64_t all_layers_tok = 0ULL;
    if (!sota_common::checked_mul_u64(per_layer_tok,
                                        static_cast<std::uint64_t>(cfg.num_softmax_layers),
                                        all_layers_tok)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }

    if (all_layers_tok == 0ULL) {
        out.status = SnapKvStatus::InvalidConfig;
        return out;
    }

    const std::uint64_t max_tok_u64 = usable / all_layers_tok;
    if (max_tok_u64 == 0ULL) {
        out.status = SnapKvStatus::InsufficientVramBudget;
        out.total_vram_cap_bytes = cap;
        out.usable_kv_vram_bytes = usable;
        out.bytes_per_token_per_layer = per_layer_tok;
        out.bytes_per_token_all_softmax_layers = all_layers_tok;
        return out;
    }

    const std::size_t max_tok =
        (max_tok_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            ? std::numeric_limits<std::size_t>::max()
            : static_cast<std::size_t>(max_tok_u64);

    std::size_t eff_budget = max_tok;
    if (cfg.target_token_budget > 0u && cfg.target_token_budget < eff_budget) {
        eff_budget = cfg.target_token_budget;
    }

    out.status = SnapKvStatus::Ok;
    out.total_vram_cap_bytes = cap;
    out.usable_kv_vram_bytes = usable;
    out.primary_gpu_kv_cap_bytes = primary_kv_cap;
    out.secondary_gpu_kv_cap_bytes = secondary_kv_cap;
    out.bytes_per_token_per_layer = per_layer_tok;
    out.bytes_per_token_all_softmax_layers = all_layers_tok;
    out.max_tokens_by_vram = max_tok;
    out.effective_token_budget = eff_budget;
    out.zero_ssd_pass = true;
    return out;
}

// Aggregates a row-major observation-window attention matrix [obs_queries, prefix_len]
// into a 1D per-key importance vector of length prefix_len (mean attention received from
// observation queries). All NaN / +/-Inf / negative scores are sanitized to 0.0f.
inline std::vector<float> aggregate_observation_window_scores(
    const float* attn_matrix,
    std::size_t obs_queries,
    std::size_t prefix_len,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    std::vector<float> agg(prefix_len, 0.0f);
    if (attn_matrix == nullptr || obs_queries == 0u || prefix_len == 0u) {
        if (out_sanitized_non_finite != nullptr) {
            *out_sanitized_non_finite = 0u;
        }
        return agg;
    }

    std::vector<double> accum(prefix_len, 0.0);
    for (std::size_t q = 0u; q < obs_queries; ++q) {
        const float* row = attn_matrix + (q * prefix_len);
        for (std::size_t k = 0u; k < prefix_len; ++k) {
            const float s = snapkv_detail::sanitize_score(row[k], non_finite);
            accum[k] += static_cast<double>(s);
        }
    }

    const double denom = static_cast<double>(obs_queries);
    for (std::size_t k = 0u; k < prefix_len; ++k) {
        const double mean_val = accum[k] / denom;
        agg[k] = snapkv_detail::clamp_nonneg_double_to_float(mean_val);
    }

    if (out_sanitized_non_finite != nullptr) {
        *out_sanitized_non_finite = non_finite;
    }
    return agg;
}

// Blends SnapKV observation-window scores with H2O cumulative attention scores:
//   blended[i] = alpha * obs[i] + (1 - alpha) * h2o[i]
// Sanitizes NaN / +/-Inf / negative inputs and clamps alpha to [0, 1].
inline std::vector<float> blend_snapkv_h2o_scores(
    const std::vector<float>& obs_scores,
    const std::vector<float>& h2o_cumulative_scores,
    float alpha = 0.5f,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    const double a = std::isfinite(alpha)
                         ? static_cast<double>(std::clamp(alpha, 0.0f, 1.0f))
                         : 0.5;
    const double b = 1.0 - a;
    const std::size_t n = std::max(obs_scores.size(), h2o_cumulative_scores.size());
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0u; i < n; ++i) {
        const float o = (i < obs_scores.size())
                            ? snapkv_detail::sanitize_score(obs_scores[i], non_finite)
                            : 0.0f;
        const float h = (i < h2o_cumulative_scores.size())
                            ? snapkv_detail::sanitize_score(h2o_cumulative_scores[i], non_finite)
                            : 0.0f;
        const double sum = a * static_cast<double>(o) + b * static_cast<double>(h);
        out[i] = snapkv_detail::clamp_nonneg_double_to_float(sum);
    }
    if (out_sanitized_non_finite != nullptr) {
        *out_sanitized_non_finite = non_finite;
    }
    return out;
}

// O(N) 1D MaxPool / AvgPool / HybridMaxAvg over a 1D importance score vector.
// Kernel size is normalized to an odd integer >= 1 (symmetric window [i - half, i + half]
// clamped to [0, n - 1]). All NaN / +/-Inf / negative inputs are sanitized to 0.0f.
inline std::vector<float> pool_importance_scores_1d(
    const float* raw_scores,
    std::size_t n,
    std::size_t kernel_size,
    SnapKvPoolingMode mode,
    std::size_t* out_sanitized_non_finite = nullptr) {
    std::size_t non_finite = 0u;
    std::vector<float> result(n, 0.0f);
    if (raw_scores == nullptr || n == 0u) {
        if (out_sanitized_non_finite != nullptr) {
            *out_sanitized_non_finite = 0u;
        }
        return result;
    }

    std::vector<float> clean(n, 0.0f);
    for (std::size_t i = 0u; i < n; ++i) {
        clean[i] = snapkv_detail::sanitize_score(raw_scores[i], non_finite);
    }

    // Normalize kernel_size to odd >= 1.
    std::size_t k = (kernel_size == 0u) ? 1u : kernel_size;
    if ((k & 1u) == 0u) {
        ++k;
    }
    if (k <= 1u || n == 1u) {
        if (out_sanitized_non_finite != nullptr) {
            *out_sanitized_non_finite = non_finite;
        }
        return clean;
    }

    const std::size_t half = k / 2u;

    auto compute_max_pool = [&]() -> std::vector<float> {
        std::vector<float> max_out(n, 0.0f);
        std::deque<std::size_t> dq;
        std::size_t right_added = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t win_lo = (i > half) ? (i - half) : 0u;
            const std::size_t win_hi = (half < (n - 1u - i)) ? (i + half) : (n - 1u);
            while (right_added <= win_hi) {
                const float v = clean[right_added];
                while (!dq.empty() && clean[dq.back()] <= v) {
                    dq.pop_back();
                }
                dq.push_back(right_added);
                ++right_added;
            }
            while (!dq.empty() && dq.front() < win_lo) {
                dq.pop_front();
            }
            max_out[i] = dq.empty() ? 0.0f : clean[dq.front()];
        }
        return max_out;
    };

    auto compute_avg_pool = [&]() -> std::vector<float> {
        std::vector<float> avg_out(n, 0.0f);
        std::vector<double> prefix(n + 1u, 0.0);
        for (std::size_t i = 0u; i < n; ++i) {
            prefix[i + 1u] = prefix[i] + static_cast<double>(clean[i]);
        }
        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t win_lo = (i > half) ? (i - half) : 0u;
            const std::size_t win_hi = (half < (n - 1u - i)) ? (i + half) : (n - 1u);
            const std::size_t count = (win_hi - win_lo) + 1u;
            const double sum = prefix[win_hi + 1u] - prefix[win_lo];
            const double avg = sum / static_cast<double>(count);
            avg_out[i] = snapkv_detail::clamp_nonneg_double_to_float(avg);
        }
        return avg_out;
    };

    if (mode == SnapKvPoolingMode::MaxPool1D) {
        result = compute_max_pool();
    } else if (mode == SnapKvPoolingMode::AvgPool1D) {
        result = compute_avg_pool();
    } else {
        const std::vector<float> mx = compute_max_pool();
        const std::vector<float> av = compute_avg_pool();
        for (std::size_t i = 0u; i < n; ++i) {
            const double blend = 0.5 * static_cast<double>(mx[i]) + 0.5 * static_cast<double>(av[i]);
            result[i] = snapkv_detail::clamp_nonneg_double_to_float(blend);
        }
    }

    if (out_sanitized_non_finite != nullptr) {
        *out_sanitized_non_finite = non_finite;
    }
    return result;
}

// Plans SnapKV / H2O KV eviction for a single layer given 1D token importance scores
// of length seq_len.
//
// Guarantees:
//   - GDN Linear-Only layers strictly return SnapKvStatus::BypassGdnLinearOnly untouched.
//   - FP8 KV, HC_Q8, and SSD spill are strictly rejected.
//   - Zero-length or under-budget contexts retain all tokens with zero eviction.
//   - Over-budget contexts pin first S sinks + last W recent tokens + top-K Heavy-Hitters
//     ranked by 1D-pooled importance score, sorted strictly ascending by token position.
//   - Exact VRAM budget enforcement with overflow-safe uint64_t byte accounting and 0-SSD PASS.
inline SnapKvEvictionPlan plan_snapkv_eviction(const SnapKvPlannerConfig& cfg,
                                               const float* raw_importance_scores,
                                               std::size_t seq_len) {
    SnapKvEvictionPlan plan{};
    plan.env_enabled = snapkv_heavy_hitter_enabled();
    plan.input_seq_len = seq_len;

    // 1. Check hard invariants first (even before GDN bypass so FP8/HC_Q8/SSD violations
    //    never slip past silently).
    const SnapKvStatus inv = check_snapkv_invariants(cfg);
    if (inv != SnapKvStatus::Ok) {
        plan.status = inv;
        plan.zero_ssd_pass = (inv != SnapKvStatus::SsdSpillForbidden);
        return plan;
    }

    // 1b. Fail-closed enum validation for layer_kind.
    if (!snapkv_layer_kind_valid(cfg.layer_kind)) {
        plan.status = SnapKvStatus::InvalidConfig;
        return plan;
    }

    // 2. GDN Linear-Only Guard: strictly preserve linear-recurrence layers untouched.
    if (cfg.layer_kind == SnapKvLayerKind::GdnLinearRecurrence) {
        plan.status = SnapKvStatus::BypassGdnLinearOnly;
        plan.bypassed = true;
        plan.gdn_state_untouched = true;
        plan.eviction_applied = false;
        plan.zero_ssd_pass = true;
        plan.ssd_spill_bytes = 0ULL;
        return plan;
    }

    // 3. Compute exact VRAM budget.
    const SnapKvVramBudget budget = compute_snapkv_vram_budget(cfg);
    if (budget.status != SnapKvStatus::Ok) {
        plan.status = budget.status;
        plan.zero_ssd_pass = budget.zero_ssd_pass;
        plan.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;
        return plan;
    }

    plan.effective_token_budget = budget.effective_token_budget;
    plan.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;
    plan.zero_ssd_pass = true;
    plan.ssd_spill_bytes = 0ULL;

    // Helper to populate exact VRAM byte totals and primary/secondary GPU split.
    auto assign_vram_bytes = [&](std::size_t retained_count) -> bool {
        std::uint64_t total_kv = 0ULL;
        if (!sota_common::checked_mul_u64(static_cast<std::uint64_t>(retained_count),
                                            budget.bytes_per_token_all_softmax_layers,
                                            total_kv)) {
            plan.status = SnapKvStatus::OverflowDetected;
            return false;
        }
        plan.total_kv_bytes_all_softmax_layers = total_kv;
        if (total_kv <= budget.primary_gpu_kv_cap_bytes) {
            plan.primary_gpu_kv_bytes = total_kv;
            plan.secondary_gpu_kv_bytes = 0ULL;
        } else {
            plan.primary_gpu_kv_bytes = budget.primary_gpu_kv_cap_bytes;
            plan.secondary_gpu_kv_bytes = total_kv - budget.primary_gpu_kv_cap_bytes;
        }
        return true;
    };

    // 4. Zero-length context: clean no-op.
    if (seq_len == 0u) {
        plan.status = SnapKvStatus::Ok;
        plan.eviction_applied = false;
        plan.retained_total_tokens = 0u;
        plan.evicted_tokens = 0u;
        plan.compression_ratio = 1.0;
        assign_vram_bytes(0u);
        return plan;
    }

    // 5. Short / under-budget context: retain all tokens verbatim with zero eviction.
    if (seq_len <= budget.effective_token_budget) {
        plan.retained_indices.resize(seq_len);
        for (std::size_t i = 0u; i < seq_len; ++i) {
            plan.retained_indices[i] = i;
        }
        const std::size_t sinks = std::min(cfg.sink_tokens, seq_len);
        const std::size_t rem_after_sinks = seq_len - sinks;
        const std::size_t recent = std::min(cfg.recent_window_tokens, rem_after_sinks);
        const std::size_t middle = rem_after_sinks - recent;

        plan.status = SnapKvStatus::Ok;
        plan.eviction_applied = false;
        plan.retained_sink_tokens = sinks;
        plan.retained_heavy_hitter_tokens = middle;
        plan.retained_recent_tokens = recent;
        plan.retained_total_tokens = seq_len;
        plan.evicted_tokens = 0u;
        plan.compression_ratio = 1.0;
        if (!assign_vram_bytes(seq_len)) {
            plan.retained_indices.clear();
        }
        return plan;
    }

    // 6. Over-budget context: SnapKV 1D pooling + S sinks + K Heavy-Hitters + W recent window.
    const std::size_t B = budget.effective_token_budget;
    const std::size_t sink_count = std::min(cfg.sink_tokens, B);
    const std::size_t budget_after_sinks = B - sink_count;
    const std::size_t recent_count =
        std::min(cfg.recent_window_tokens, std::min(budget_after_sinks, seq_len - sink_count));
    const std::size_t hh_budget = budget_after_sinks - recent_count;

    const std::size_t middle_begin = sink_count;
    const std::size_t middle_end = seq_len - recent_count;

    std::size_t sanitized_count = 0u;
    std::vector<float> pooled;
    if (raw_importance_scores != nullptr) {
        pooled = pool_importance_scores_1d(raw_importance_scores,
                                           seq_len,
                                           cfg.pool_kernel_size,
                                           cfg.pooling_mode,
                                           &sanitized_count);
    } else {
        pooled.assign(seq_len, 0.0f);
    }

    plan.sanitized_non_finite_scores = sanitized_count;

    std::vector<std::size_t> selected_hh;
    if (hh_budget > 0u && middle_begin < middle_end) {
        const std::size_t middle_len = middle_end - middle_begin;
        const std::size_t take_k = std::min(hh_budget, middle_len);

        std::vector<std::size_t> candidates(middle_len);
        for (std::size_t i = 0u; i < middle_len; ++i) {
            candidates[i] = middle_begin + i;
        }

        // Deterministic ranking: higher pooled importance first; exact ties break by
        // higher (more recent) token index.
        auto cmp_desc = [&pooled](std::size_t lhs, std::size_t rhs) noexcept {
            const float sl = pooled[lhs];
            const float sr = pooled[rhs];
            if (sl != sr) {
                return sl > sr;
            }
            return lhs > rhs;
        };

        if (take_k < middle_len) {
            std::nth_element(candidates.begin(),
                             candidates.begin() + static_cast<std::ptrdiff_t>(take_k),
                             candidates.end(),
                             cmp_desc);
            candidates.resize(take_k);
        }
        std::sort(candidates.begin(), candidates.end());
        selected_hh = std::move(candidates);
    }

    plan.retained_indices.reserve(sink_count + selected_hh.size() + recent_count);
    for (std::size_t i = 0u; i < sink_count; ++i) {
        plan.retained_indices.push_back(i);
    }
    for (std::size_t idx : selected_hh) {
        plan.retained_indices.push_back(idx);
    }
    for (std::size_t i = middle_end; i < seq_len; ++i) {
        plan.retained_indices.push_back(i);
    }

    const std::size_t retained = plan.retained_indices.size();
    plan.status = SnapKvStatus::Ok;
    plan.eviction_applied = true;
    plan.retained_sink_tokens = sink_count;
    plan.retained_heavy_hitter_tokens = selected_hh.size();
    plan.retained_recent_tokens = recent_count;
    plan.retained_total_tokens = retained;
    plan.evicted_tokens = seq_len - retained;
    plan.compression_ratio =
        (retained > 0u) ? (static_cast<double>(seq_len) / static_cast<double>(retained)) : 1.0;

    if (!assign_vram_bytes(retained)) {
        plan.retained_indices.clear();
    }
    return plan;
}

// Convenience overload: computes observation-window scores from a row-major
// [obs_queries, seq_len] attention matrix and plans SnapKV eviction in one step.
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
    SnapKvEvictionPlan plan =
        plan_snapkv_eviction(cfg, agg.empty() ? nullptr : agg.data(), seq_len);
    if (plan.status == SnapKvStatus::Ok) {
        plan.sanitized_non_finite_scores += obs_non_finite;
    }
    return plan;
}

// Plans SnapKV / H2O across a full hybrid model layer topology (e.g., 3:1 GDN + Softmax).
// Every GDN Linear-Only layer receives an explicit BypassGdnLinearOnly entry untouched;
// only Full Softmax Attention layers share the exact VRAM KV budget.
inline SnapKvHybridModelPlan plan_hybrid_model_snapkv(
    const SnapKvPlannerConfig& base_cfg,
    const std::vector<SnapKvLayerKind>& layer_kinds,
    std::size_t seq_len) {
    SnapKvHybridModelPlan out{};
    out.env_enabled = snapkv_heavy_hitter_enabled();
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
            std::fill(out.per_layer_status.begin(), out.per_layer_status.end(),
                      SnapKvStatus::InvalidConfig);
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

    // All-GDN model: every layer cleanly bypassed with 0 Softmax KV bytes.
    if (softmax_count == 0u) {
        out.status = SnapKvStatus::BypassGdnLinearOnly;
        out.zero_ssd_pass = true;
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
            if (layer_kinds[i] == SnapKvLayerKind::FullSoftmaxAttention) {
                out.per_layer_status[i] = budget.status;
            }
        }
        return out;
    }

    const std::size_t retained = std::min(seq_len, budget.effective_token_budget);
    std::uint64_t total_kv = 0ULL;
    if (!sota_common::checked_mul_u64(static_cast<std::uint64_t>(retained),
                                        budget.bytes_per_token_all_softmax_layers,
                                        total_kv)) {
        out.status = SnapKvStatus::OverflowDetected;
        return out;
    }

    out.status = SnapKvStatus::Ok;
    out.zero_ssd_pass = true;
    out.effective_token_budget = budget.effective_token_budget;
    out.usable_kv_vram_bytes = budget.usable_kv_vram_bytes;
    out.total_kv_bytes = total_kv;
    if (total_kv <= budget.primary_gpu_kv_cap_bytes) {
        out.primary_gpu_kv_bytes = total_kv;
        out.secondary_gpu_kv_bytes = 0ULL;
    } else {
        out.primary_gpu_kv_bytes = budget.primary_gpu_kv_cap_bytes;
        out.secondary_gpu_kv_bytes = total_kv - budget.primary_gpu_kv_cap_bytes;
    }
    return out;
}

}  // namespace strata::core
