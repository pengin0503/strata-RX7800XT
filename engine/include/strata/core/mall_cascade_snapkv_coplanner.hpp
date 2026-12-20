#pragma once
// engine/include/strata/core/mall_cascade_snapkv_coplanner.hpp
//
// MALL-Cascade-SnapKV Co-Planner:
// 3-Level Shared-Prefix MALL/L2 Pinning (L0+L1 immutable, <= 52 MiB MALL cap)
// + Suffix-Only (L2) SnapKV Observation-Window Eviction.
// Header-only C++20 in namespace strata::core.
//
// Invariants:
//   - Dynamic runtime env toggle STRATA_MALL_CASCADE_SNAPKV (default OFF; exact "1").
//   - Unique MallCascadeSnap* / kMallCascadeSnap* public symbols.
//   - GDN Linear-Only bypass, STRATA_KV_FP8 == 0, STRATA_HC_Q8 == 0, 0-SSD PASS.

#include "strata/core/sota_common_primitives.hpp"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kMallCascadeSnapEnvToggle = "STRATA_MALL_CASCADE_SNAPKV";
inline constexpr const char* kMallCascadeSnapEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kMallCascadeSnapEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kMallCascadeSnapEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kMallCascadeSnapEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kMallCascadeSnapEnvGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";
inline constexpr const char* kMallCascadeSnapEnvGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

inline constexpr std::uint64_t kMallCascadeSnapMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kMallCascadeSnapGiB = 1024ULL * 1024ULL * 1024ULL;

inline constexpr std::uint64_t kMallCascadeSnapRx7800XtMallSafeBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr std::uint64_t kMallCascadeSnapRx7800XtVramSafeBytes = 14848ULL * kMallCascadeSnapMiB;
inline constexpr std::uint64_t kMallCascadeSnapRtx3060L2SafeBytes = sota_common::kRtx3060L2SafePinBytes;
inline constexpr std::uint64_t kMallCascadeSnapRtx3060VramSafeBytes = 11264ULL * kMallCascadeSnapMiB;

inline constexpr std::uint64_t kMallCascadeSnapDualGpuCacheSafeBytes =
    kMallCascadeSnapRx7800XtMallSafeBytes + kMallCascadeSnapRtx3060L2SafeBytes;
inline constexpr std::uint64_t kMallCascadeSnapDualGpuVramSafeBytes =
    kMallCascadeSnapRx7800XtVramSafeBytes + kMallCascadeSnapRtx3060VramSafeBytes;

inline constexpr std::size_t kMallCascadeSnapContext128K = 131072u;
inline constexpr std::size_t kMallCascadeSnapContext1M = 1048576u;

inline constexpr std::size_t kMallCascadeSnapDefaultObsWindow = 32u;
inline constexpr std::size_t kMallCascadeSnapDefaultLocalWindow = 512u;
inline constexpr std::size_t kMallCascadeSnapDefaultPoolKernel = 7u;

namespace mall_cascade_snap_detail {

inline bool is_forbidden_env_active(const char* env_name) noexcept {
    const char* raw = opt::detail::read_env_cstr(env_name);
    if (raw == nullptr) return false;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    return *raw != '\0' && !sota_common::env_flag_explicitly_disabled(env_name);
}

inline bool is_required_one_env_violated(const char* env_name) noexcept {
    const char* raw = opt::detail::read_env_cstr(env_name);
    if (raw == nullptr) return false;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return false;
    if (*raw != '1') return true;
    ++raw;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    return *raw != '\0';
}

inline bool checked_add_size(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline float sanitize_score(float v) noexcept {
    const float s = sota_common::sanitize_finite_f32(v, 0.0f);
    return s > 0.0f ? s : 0.0f;
}

}  // namespace mall_cascade_snap_detail

inline bool mall_cascade_snapkv_enabled() noexcept {
    return env_flag_enabled(kMallCascadeSnapEnvToggle);
}

inline bool mall_cascade_snap_fp8_env_violated() noexcept {
    return mall_cascade_snap_detail::is_forbidden_env_active(kMallCascadeSnapEnvKvFp8);
}

inline bool mall_cascade_snap_hc_q8_env_violated() noexcept {
    return mall_cascade_snap_detail::is_forbidden_env_active(kMallCascadeSnapEnvHcQ8);
}

inline bool mall_cascade_snap_ssd_spill_env_violated() noexcept {
    return mall_cascade_snap_detail::is_forbidden_env_active(kMallCascadeSnapEnvAllowSsdSpill) ||
           mall_cascade_snap_detail::is_required_one_env_violated(kMallCascadeSnapEnvZeroSsdPass);
}

inline bool mall_cascade_snap_gdn_env_violated() noexcept {
    return mall_cascade_snap_detail::is_forbidden_env_active(kMallCascadeSnapEnvGdnQuantUnsafe) ||
           mall_cascade_snap_detail::is_required_one_env_violated(kMallCascadeSnapEnvGdnLinearOnly);
}

enum class MallCascadeSnapHardwareTarget : std::uint8_t {
    Rx7800Xt = 0,
    Rtx3060 = 1,
    DualGpu28G = 2,
};

enum class MallCascadeSnapLayerKind : std::uint8_t {
    SoftmaxAttention = 0,
    GdnLinearRecurrence = 1,
};

enum class MallCascadeSnapKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Fp32 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Fp8E4M3 = 5,
    Fp8E5M2 = 6,
    HcQ8 = 7,
};

enum class MallCascadeSnapPrefixLevel : std::uint8_t {
    L0SystemPrompt = 0,
    L1SharedRagCodebase = 1,
    L2UniqueSuffix = 2,
};

enum class MallCascadeSnapPoolMode : std::uint8_t {
    MaxPool1D = 0,
    AvgPool1D = 1,
};

enum class MallCascadeSnapResidency : std::uint8_t {
    MallPinnedImmutable = 0,
    MallPartialVramImmutable = 1,
    VramPinnedImmutable = 2,
    VramEvictableSuffix = 3,
};

enum class MallCascadeSnapStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    GdnLinearBypass = 2,
    Fp8Rejected = 3,
    HcQ8Rejected = 4,
    SsdSpillRejected = 5,
    InvalidConfig = 6,
    PrefixExceedsVramBudget = 7,
    ArithmeticOverflow = 8,
};

struct MallCascadeSnapHardwareSpec {
    MallCascadeSnapHardwareTarget target = MallCascadeSnapHardwareTarget::Rx7800Xt;
    const char* name = "RX 7800 XT";
    const char* arch_tag = "gfx1101";
    std::uint32_t wave_or_warp_size = 32u;
    std::uint32_t primary_compute_units = 60u;
    std::uint32_t secondary_compute_units = 0u;
    std::uint64_t primary_cache_safe_bytes = kMallCascadeSnapRx7800XtMallSafeBytes;
    std::uint64_t secondary_cache_safe_bytes = 0ULL;
    std::uint64_t total_cache_safe_bytes = kMallCascadeSnapRx7800XtMallSafeBytes;
    std::uint64_t primary_vram_total_bytes = sota_common::kRx7800XtVramBytes;
    std::uint64_t primary_vram_safe_bytes = kMallCascadeSnapRx7800XtVramSafeBytes;
    std::uint64_t secondary_vram_total_bytes = 0ULL;
    std::uint64_t secondary_vram_safe_bytes = 0ULL;
    std::uint64_t total_vram_bytes = sota_common::kRx7800XtVramBytes;
    std::uint64_t total_vram_safe_bytes = kMallCascadeSnapRx7800XtVramSafeBytes;
    double primary_bandwidth_gbps = 624.0;
    double secondary_bandwidth_gbps = 0.0;
};

inline constexpr MallCascadeSnapHardwareSpec mall_cascade_snap_hardware_spec(
    MallCascadeSnapHardwareTarget target) noexcept {
    switch (target) {
        case MallCascadeSnapHardwareTarget::Rx7800Xt:
            return MallCascadeSnapHardwareSpec{};
        case MallCascadeSnapHardwareTarget::Rtx3060:
            return {MallCascadeSnapHardwareTarget::Rtx3060, "RTX 3060", "sm_86", 32u, 28u, 0u,
                    kMallCascadeSnapRtx3060L2SafeBytes, 0ULL, kMallCascadeSnapRtx3060L2SafeBytes,
                    sota_common::kRtx3060VramBytes, kMallCascadeSnapRtx3060VramSafeBytes, 0ULL, 0ULL,
                    sota_common::kRtx3060VramBytes, kMallCascadeSnapRtx3060VramSafeBytes, 360.0, 0.0};
        case MallCascadeSnapHardwareTarget::DualGpu28G:
            return {MallCascadeSnapHardwareTarget::DualGpu28G, "Dual-GPU RX 7800 XT + RTX 3060",
                    "gfx1101+sm_86", 32u, 60u, 28u,
                    kMallCascadeSnapRx7800XtMallSafeBytes, kMallCascadeSnapRtx3060L2SafeBytes,
                    kMallCascadeSnapDualGpuCacheSafeBytes,
                    sota_common::kRx7800XtVramBytes, kMallCascadeSnapRx7800XtVramSafeBytes,
                    sota_common::kRtx3060VramBytes, kMallCascadeSnapRtx3060VramSafeBytes,
                    sota_common::kRx7800XtVramBytes + sota_common::kRtx3060VramBytes,
                    kMallCascadeSnapDualGpuVramSafeBytes, 624.0, 360.0};
    }
    return MallCascadeSnapHardwareSpec{};
}

struct MallCascadeSnapModelSpec {
    std::uint32_t num_softmax_layers = 32u;
    std::uint32_t num_gdn_linear_layers = 0u;
    std::uint32_t num_kv_heads = 8u;
    std::uint32_t head_dim = 128u;
    MallCascadeSnapKvDtype kv_dtype = MallCascadeSnapKvDtype::Fp16;
};

struct MallCascadeSnapConfig {
    MallCascadeSnapHardwareTarget hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    MallCascadeSnapModelSpec model{};
    MallCascadeSnapLayerKind layer_kind = MallCascadeSnapLayerKind::SoftmaxAttention;

    std::uint64_t reserved_non_kv_vram_bytes = 0ULL;
    std::uint64_t custom_kv_vram_budget_bytes = 0ULL;
    std::uint64_t custom_cache_pin_budget_bytes = 0ULL;
    double dual_gpu_primary_kv_fraction = 0.0;

    std::size_t observation_window_tokens = kMallCascadeSnapDefaultObsWindow;
    std::size_t local_window_tokens = kMallCascadeSnapDefaultLocalWindow;
    std::size_t pool_kernel_size = kMallCascadeSnapDefaultPoolKernel;
    MallCascadeSnapPoolMode pool_mode = MallCascadeSnapPoolMode::MaxPool1D;

    bool request_fp8_kv = false;
    bool request_hc_q8 = false;
    bool allow_ssd_spill = false;
};

struct MallCascadeSnapPrefixSliceInput {
    std::uint64_t slice_id = 0ULL;
    MallCascadeSnapPrefixLevel level = MallCascadeSnapPrefixLevel::L0SystemPrompt;
    std::size_t token_count = 0u;
    std::uint32_t sharing_factor = 1u;
};

struct MallCascadeSnapPinnedSlicePlan {
    std::uint64_t slice_id = 0ULL;
    MallCascadeSnapPrefixLevel level = MallCascadeSnapPrefixLevel::L0SystemPrompt;
    std::size_t token_count = 0u;
    std::uint32_t sharing_factor = 1u;
    std::uint64_t total_bytes = 0ULL;
    std::uint64_t cache_pinned_bytes = 0ULL;
    std::uint64_t vram_pinned_overflow_bytes = 0ULL;
    MallCascadeSnapResidency residency = MallCascadeSnapResidency::MallPinnedImmutable;
    bool immutable = true;
    std::size_t evicted_tokens = 0u;
};

struct MallCascadeSnapRequestInput {
    std::uint64_t request_id = 0ULL;
    std::uint64_t l0_slice_id = 0ULL;
    std::uint64_t l1_slice_id = 0ULL;
    std::size_t l0_tokens = 0u;
    std::size_t l1_tokens = 0u;
    std::size_t l2_tokens = 0u;
    std::vector<float> l2_observation_scores{};
};

struct MallCascadeSnapSuffixPlan {
    std::uint64_t request_id = 0ULL;
    std::size_t l0_immutable_tokens = 0u;
    std::size_t l1_immutable_tokens = 0u;
    std::size_t l2_input_tokens = 0u;
    std::size_t l2_retained_tokens = 0u;
    std::size_t l2_evicted_tokens = 0u;
    std::size_t l2_heavy_hitter_tokens = 0u;
    std::size_t l2_local_window_tokens = 0u;
    std::size_t total_input_tokens = 0u;
    std::size_t total_retained_tokens = 0u;
    bool eviction_triggered = false;

    std::vector<std::size_t> retained_l2_local_indices{};
    std::vector<std::size_t> retained_l2_global_indices{};

    std::uint64_t l2_pre_eviction_bytes = 0ULL;
    std::uint64_t l2_post_eviction_bytes = 0ULL;
    std::uint64_t l2_reclaimed_bytes = 0ULL;
};

struct MallCascadeSnapByteAccounting {
    std::uint64_t bytes_per_token_kv = 0ULL;
    std::uint64_t hardware_vram_safe_cap_bytes = 0ULL;
    std::uint64_t available_kv_vram_budget_bytes = 0ULL;
    std::uint64_t cache_pin_budget_bytes = 0ULL;

    std::uint64_t l0_total_bytes = 0ULL;
    std::uint64_t l1_total_bytes = 0ULL;
    std::uint64_t immutable_prefix_total_bytes = 0ULL;
    std::uint64_t cache_pinned_bytes = 0ULL;
    std::uint64_t vram_pinned_overflow_bytes = 0ULL;

    std::uint64_t l2_pre_eviction_total_bytes = 0ULL;
    std::uint64_t l2_post_eviction_total_bytes = 0ULL;
    std::uint64_t l2_reclaimed_total_bytes = 0ULL;

    std::uint64_t total_pre_eviction_kv_bytes = 0ULL;
    std::uint64_t total_post_eviction_kv_bytes = 0ULL;

    std::uint64_t primary_gpu_kv_bytes = 0ULL;
    std::uint64_t secondary_gpu_kv_bytes = 0ULL;

    std::uint64_t ssd_spill_bytes = 0ULL;
    bool zero_ssd_pass = true;
    bool within_vram_budget = true;
    double estimated_cache_hit_ratio = 0.0;
};

struct MallCascadeSnapCoPlanResult {
    MallCascadeSnapStatus status = MallCascadeSnapStatus::Ok;
    MallCascadeSnapHardwareTarget hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    MallCascadeSnapLayerKind layer_kind = MallCascadeSnapLayerKind::SoftmaxAttention;
    bool gdn_linear_bypassed = false;
    bool prefix_immutability_verified = true;

    std::vector<MallCascadeSnapPinnedSlicePlan> pinned_slices{};
    std::vector<MallCascadeSnapSuffixPlan> suffix_plans{};
    MallCascadeSnapByteAccounting accounting{};
};

inline bool mall_cascade_snap_compute_bytes_per_token(
    const MallCascadeSnapModelSpec& model,
    std::uint64_t& out_bytes_per_token) noexcept {
    out_bytes_per_token = 0ULL;
    if (model.num_softmax_layers == 0u || model.num_kv_heads == 0u || model.head_dim == 0u) return false;

    std::uint64_t kv_elems = 0ULL;
    if (!sota_common::checked_mul_u64(2ULL, static_cast<std::uint64_t>(model.num_kv_heads), kv_elems) ||
        !sota_common::checked_mul_u64(kv_elems, static_cast<std::uint64_t>(model.head_dim), kv_elems)) {
        return false;
    }

    std::uint64_t bytes_per_layer = 0ULL;
    switch (model.kv_dtype) {
        case MallCascadeSnapKvDtype::Fp16:
        case MallCascadeSnapKvDtype::Bf16:
            if (!sota_common::checked_mul_u64(kv_elems, 2ULL, bytes_per_layer)) return false;
            break;
        case MallCascadeSnapKvDtype::Fp32:
            if (!sota_common::checked_mul_u64(kv_elems, 4ULL, bytes_per_layer)) return false;
            break;
        case MallCascadeSnapKvDtype::Q8_0:
        case MallCascadeSnapKvDtype::Q4_0: {
            const std::uint64_t blocks = (kv_elems / 32ULL) + ((kv_elems % 32ULL) != 0ULL ? 1ULL : 0ULL);
            const std::uint64_t bpb = (model.kv_dtype == MallCascadeSnapKvDtype::Q8_0) ? 34ULL : 18ULL;
            if (!sota_common::checked_mul_u64(blocks, bpb, bytes_per_layer)) return false;
            break;
        }
        default:
            return false;
    }
    return sota_common::checked_mul_u64(
        bytes_per_layer, static_cast<std::uint64_t>(model.num_softmax_layers), out_bytes_per_token);
}

inline MallCascadeSnapStatus mall_cascade_snap_validate_guards(const MallCascadeSnapConfig& cfg) noexcept {
    if (cfg.request_fp8_kv ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::Fp8E4M3 ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::Fp8E5M2 ||
        mall_cascade_snap_fp8_env_violated()) {
        return MallCascadeSnapStatus::Fp8Rejected;
    }
    if (cfg.request_hc_q8 ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::HcQ8 ||
        mall_cascade_snap_hc_q8_env_violated()) {
        return MallCascadeSnapStatus::HcQ8Rejected;
    }
    if (cfg.allow_ssd_spill || mall_cascade_snap_ssd_spill_env_violated()) {
        return MallCascadeSnapStatus::SsdSpillRejected;
    }
    if (mall_cascade_snap_gdn_env_violated()) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    if (static_cast<std::uint8_t>(cfg.hardware) > static_cast<std::uint8_t>(MallCascadeSnapHardwareTarget::DualGpu28G) ||
        static_cast<std::uint8_t>(cfg.layer_kind) > static_cast<std::uint8_t>(MallCascadeSnapLayerKind::GdnLinearRecurrence) ||
        static_cast<std::uint8_t>(cfg.pool_mode) > static_cast<std::uint8_t>(MallCascadeSnapPoolMode::AvgPool1D)) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    if (cfg.layer_kind == MallCascadeSnapLayerKind::GdnLinearRecurrence) {
        return MallCascadeSnapStatus::GdnLinearBypass;
    }
    std::uint64_t bpt = 0ULL;
    if (!mall_cascade_snap_compute_bytes_per_token(cfg.model, bpt) || bpt == 0ULL ||
        cfg.pool_kernel_size == 0u ||
        !std::isfinite(cfg.dual_gpu_primary_kv_fraction) ||
        cfg.dual_gpu_primary_kv_fraction < 0.0 || cfg.dual_gpu_primary_kv_fraction > 1.0) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    return MallCascadeSnapStatus::Ok;
}

// O(N) 1D MaxPool (flat monotonic queue) / AvgPool (prefix sums) over suffix scores.
inline std::vector<float> mall_cascade_snap_pool_scores_1d(
    const std::vector<float>& raw_scores,
    std::size_t length,
    std::size_t kernel_size,
    MallCascadeSnapPoolMode mode) {
    std::vector<float> pooled(length, 0.0f);
    if (length == 0u) return pooled;

    const std::size_t k = std::max<std::size_t>(1u, kernel_size);
    auto read_sanitized = [&](std::size_t idx) noexcept -> float {
        return (idx < raw_scores.size()) ? mall_cascade_snap_detail::sanitize_score(raw_scores[idx]) : 0.0f;
    };

    if (k == 1u) {
        for (std::size_t i = 0u; i < length; ++i) pooled[i] = read_sanitized(i);
        return pooled;
    }

    const std::size_t half_left = k / 2u;
    const std::size_t half_right = k - 1u - half_left;

    if (mode == MallCascadeSnapPoolMode::MaxPool1D) {
        std::vector<float> clean(length);
        for (std::size_t i = 0u; i < length; ++i) clean[i] = read_sanitized(i);

        std::vector<std::size_t> mq;
        mq.reserve(length);
        std::size_t head = 0u;
        std::size_t right_added = 0u;
        for (std::size_t i = 0u; i < length; ++i) {
            const std::size_t lo = (i > half_left) ? (i - half_left) : 0u;
            const std::size_t hi = (half_right >= (length - 1u - i)) ? (length - 1u) : (i + half_right);
            while (right_added <= hi) {
                const float v = clean[right_added];
                while (mq.size() > head && clean[mq.back()] <= v) mq.pop_back();
                mq.push_back(right_added++);
            }
            while (head < mq.size() && mq[head] < lo) ++head;
            pooled[i] = (head < mq.size()) ? clean[mq[head]] : 0.0f;
        }
    } else if (kernel_size <= 32u) {
        for (std::size_t i = 0u; i < length; ++i) {
            const std::size_t lo = (i > half_left) ? (i - half_left) : 0u;
            const std::size_t hi = (half_right >= (length - 1u - i)) ? (length - 1u) : (i + half_right);
            double acc = 0.0;
            for (std::size_t j = lo; j <= hi; ++j) acc += static_cast<double>(read_sanitized(j));
            pooled[i] = static_cast<float>(acc / static_cast<double>((hi - lo) + 1u));
        }
    } else {
        std::vector<double> prefix(length + 1u, 0.0);
        for (std::size_t i = 0u; i < length; ++i) {
            prefix[i + 1u] = prefix[i] + static_cast<double>(read_sanitized(i));
        }
        for (std::size_t i = 0u; i < length; ++i) {
            const std::size_t lo = (i > half_left) ? (i - half_left) : 0u;
            const std::size_t hi = (half_right >= (length - 1u - i)) ? (length - 1u) : (i + half_right);
            pooled[i] = static_cast<float>((prefix[hi + 1u] - prefix[lo]) / static_cast<double>((hi - lo) + 1u));
        }
    }
    return pooled;
}

class MallCascadeSnapCoPlanner {
public:
    explicit MallCascadeSnapCoPlanner(MallCascadeSnapConfig cfg = {}) noexcept : cfg_(cfg) {}

    const MallCascadeSnapConfig& config() const noexcept { return cfg_; }
    void set_config(const MallCascadeSnapConfig& cfg) noexcept { cfg_ = cfg; }

    MallCascadeSnapCoPlanResult plan_single(
        const MallCascadeSnapRequestInput& req,
        std::uint32_t l0_sharing_factor = 1u,
        std::uint32_t l1_sharing_factor = 1u) const {
        std::vector<MallCascadeSnapPrefixSliceInput> slices;
        slices.reserve(2u);
        if (req.l0_tokens > 0u) {
            slices.push_back({req.l0_slice_id, MallCascadeSnapPrefixLevel::L0SystemPrompt,
                              req.l0_tokens, std::max<std::uint32_t>(1u, l0_sharing_factor)});
        }
        if (req.l1_tokens > 0u) {
            slices.push_back({req.l1_slice_id, MallCascadeSnapPrefixLevel::L1SharedRagCodebase,
                              req.l1_tokens, std::max<std::uint32_t>(1u, l1_sharing_factor)});
        }
        return plan_batch(slices, {req});
    }

    MallCascadeSnapCoPlanResult plan_single_if_enabled(
        const MallCascadeSnapRequestInput& req,
        std::uint32_t l0_sharing_factor = 1u,
        std::uint32_t l1_sharing_factor = 1u) const {
        if (!mall_cascade_snapkv_enabled()) return make_disabled_result();
        return plan_single(req, l0_sharing_factor, l1_sharing_factor);
    }

    MallCascadeSnapCoPlanResult plan_batch(
        const std::vector<MallCascadeSnapPrefixSliceInput>& shared_prefixes,
        const std::vector<MallCascadeSnapRequestInput>& requests) const {
        MallCascadeSnapCoPlanResult result{};
        result.hardware = cfg_.hardware;
        result.layer_kind = cfg_.layer_kind;

        const MallCascadeSnapStatus guard = mall_cascade_snap_validate_guards(cfg_);
        if (guard == MallCascadeSnapStatus::GdnLinearBypass) {
            result.status = guard;
            result.gdn_linear_bypassed = true;
            return result;
        }
        if (guard != MallCascadeSnapStatus::Ok) {
            result.status = guard;
            result.accounting.zero_ssd_pass = (guard != MallCascadeSnapStatus::SsdSpillRejected);
            return result;
        }

        const MallCascadeSnapHardwareSpec hw = mall_cascade_snap_hardware_spec(cfg_.hardware);
        std::uint64_t bytes_per_token = 0ULL;
        if (!mall_cascade_snap_compute_bytes_per_token(cfg_.model, bytes_per_token) || bytes_per_token == 0ULL ||
            cfg_.reserved_non_kv_vram_bytes > hw.total_vram_safe_bytes) {
            result.status = MallCascadeSnapStatus::InvalidConfig;
            return result;
        }

        const std::uint64_t remaining_hw_vram = hw.total_vram_safe_bytes - cfg_.reserved_non_kv_vram_bytes;
        const std::uint64_t kv_vram_budget =
            (cfg_.custom_kv_vram_budget_bytes > 0ULL)
                ? std::min<std::uint64_t>(cfg_.custom_kv_vram_budget_bytes, remaining_hw_vram)
                : remaining_hw_vram;
        const std::uint64_t cache_pin_budget =
            (cfg_.custom_cache_pin_budget_bytes > 0ULL)
                ? std::min<std::uint64_t>(cfg_.custom_cache_pin_budget_bytes, hw.total_cache_safe_bytes)
                : hw.total_cache_safe_bytes;

        result.accounting.bytes_per_token_kv = bytes_per_token;
        result.accounting.hardware_vram_safe_cap_bytes = hw.total_vram_safe_bytes;
        result.accounting.available_kv_vram_budget_bytes = kv_vram_budget;
        result.accounting.cache_pin_budget_bytes = cache_pin_budget;

        std::vector<MallCascadeSnapPrefixSliceInput> ordered_slices;
        ordered_slices.reserve(shared_prefixes.size());
        for (const auto& s : shared_prefixes) {
            if (s.level == MallCascadeSnapPrefixLevel::L2UniqueSuffix) {
                result.status = MallCascadeSnapStatus::InvalidConfig;
                return result;
            }
            ordered_slices.push_back(s);
        }
        std::sort(ordered_slices.begin(), ordered_slices.end(),
                  [](const MallCascadeSnapPrefixSliceInput& a,
                     const MallCascadeSnapPrefixSliceInput& b) noexcept {
                      if (a.level != b.level) return static_cast<std::uint8_t>(a.level) < static_cast<std::uint8_t>(b.level);
                      if (a.sharing_factor != b.sharing_factor) return a.sharing_factor > b.sharing_factor;
                      if (a.token_count != b.token_count) return a.token_count < b.token_count;
                      return a.slice_id < b.slice_id;
                  });

        std::uint64_t remaining_cache_bytes = cache_pin_budget;
        std::uint64_t l0_bytes_total = 0ULL;
        std::uint64_t l1_bytes_total = 0ULL;
        std::uint64_t cache_pinned_total = 0ULL;
        std::uint64_t vram_overflow_total = 0ULL;
        double weighted_cache_hits = 0.0;
        double weighted_prefix_reads = 0.0;

        result.pinned_slices.reserve(ordered_slices.size());
        for (const auto& s : ordered_slices) {
            std::uint64_t slice_bytes = 0ULL;
            if (!sota_common::checked_mul_u64(
                    static_cast<std::uint64_t>(s.token_count), bytes_per_token, slice_bytes)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
            const std::uint64_t pinned_in_cache = std::min<std::uint64_t>(slice_bytes, remaining_cache_bytes);
            const std::uint64_t vram_overflow = slice_bytes - pinned_in_cache;
            remaining_cache_bytes -= pinned_in_cache;

            const MallCascadeSnapResidency residency =
                (slice_bytes == 0ULL || pinned_in_cache == slice_bytes)
                    ? MallCascadeSnapResidency::MallPinnedImmutable
                    : ((pinned_in_cache > 0ULL) ? MallCascadeSnapResidency::MallPartialVramImmutable
                                                : MallCascadeSnapResidency::VramPinnedImmutable);

            const std::uint32_t sf = std::max<std::uint32_t>(1u, s.sharing_factor);
            result.pinned_slices.push_back({s.slice_id, s.level, s.token_count, sf,
                                            slice_bytes, pinned_in_cache, vram_overflow,
                                            residency, true, 0u});

            std::uint64_t& level_acc =
                (s.level == MallCascadeSnapPrefixLevel::L0SystemPrompt) ? l0_bytes_total : l1_bytes_total;
            if (!sota_common::checked_add_u64(level_acc, slice_bytes, level_acc) ||
                !sota_common::checked_add_u64(cache_pinned_total, pinned_in_cache, cache_pinned_total) ||
                !sota_common::checked_add_u64(vram_overflow_total, vram_overflow, vram_overflow_total)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
            weighted_cache_hits += static_cast<double>(pinned_in_cache) * static_cast<double>(sf);
            weighted_prefix_reads += static_cast<double>(slice_bytes) * static_cast<double>(sf);
        }

        std::uint64_t immutable_prefix_bytes = 0ULL;
        if (!sota_common::checked_add_u64(l0_bytes_total, l1_bytes_total, immutable_prefix_bytes)) {
            result.status = MallCascadeSnapStatus::ArithmeticOverflow;
            return result;
        }

        result.accounting.l0_total_bytes = l0_bytes_total;
        result.accounting.l1_total_bytes = l1_bytes_total;
        result.accounting.immutable_prefix_total_bytes = immutable_prefix_bytes;
        result.accounting.cache_pinned_bytes = cache_pinned_total;
        result.accounting.vram_pinned_overflow_bytes = vram_overflow_total;
        result.accounting.estimated_cache_hit_ratio =
            (weighted_prefix_reads > 0.0) ? (weighted_cache_hits / weighted_prefix_reads) : 0.0;

        if (immutable_prefix_bytes > kv_vram_budget) {
            result.status = MallCascadeSnapStatus::PrefixExceedsVramBudget;
            result.accounting.within_vram_budget = false;
            return result;
        }

        const std::uint64_t total_l2_token_cap_u64 = (kv_vram_budget - immutable_prefix_bytes) / bytes_per_token;
        std::uint64_t total_l2_requested_tokens = 0ULL;
        for (const auto& req : requests) {
            if (!sota_common::checked_add_u64(
                    total_l2_requested_tokens, static_cast<std::uint64_t>(req.l2_tokens), total_l2_requested_tokens)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
        }

        std::vector<std::size_t> per_req_l2_cap(requests.size(), 0u);
        if (total_l2_requested_tokens <= total_l2_token_cap_u64) {
            for (std::size_t i = 0u; i < requests.size(); ++i) per_req_l2_cap[i] = requests[i].l2_tokens;
        } else if (!requests.empty() && total_l2_token_cap_u64 > 0ULL) {
            std::uint64_t allocated = 0ULL;
            for (std::size_t i = 0u; i < requests.size(); ++i) {
                const std::uint64_t budget_left = total_l2_token_cap_u64 - allocated;
                if (budget_left == 0ULL) break;
                const double raw_share = std::floor(
                    (static_cast<double>(requests[i].l2_tokens) / static_cast<double>(total_l2_requested_tokens)) *
                    static_cast<double>(total_l2_token_cap_u64));
                const std::uint64_t scaled =
                    (!std::isfinite(raw_share) || raw_share <= 0.0)
                        ? 0ULL
                        : ((raw_share >= static_cast<double>(budget_left))
                               ? budget_left
                               : static_cast<std::uint64_t>(raw_share));
                const std::uint64_t share = std::min<std::uint64_t>(
                    static_cast<std::uint64_t>(requests[i].l2_tokens), std::min<std::uint64_t>(scaled, budget_left));
                per_req_l2_cap[i] = static_cast<std::size_t>(
                    (std::min)(share, static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())));
                allocated += share;
            }
            std::uint64_t rem = (total_l2_token_cap_u64 > allocated) ? (total_l2_token_cap_u64 - allocated) : 0ULL;
            for (std::size_t i = 0u; i < requests.size() && rem > 0ULL; ++i) {
                if (per_req_l2_cap[i] < requests[i].l2_tokens) {
                    ++per_req_l2_cap[i];
                    --rem;
                }
            }
        }

        std::uint64_t l2_pre_bytes_sum = 0ULL;
        std::uint64_t l2_post_bytes_sum = 0ULL;
        result.suffix_plans.reserve(requests.size());
        for (std::size_t i = 0u; i < requests.size(); ++i) {
            MallCascadeSnapSuffixPlan sp{};
            if (!plan_suffix_snapkv(requests[i], per_req_l2_cap[i], bytes_per_token, sp) ||
                !sota_common::checked_add_u64(l2_pre_bytes_sum, sp.l2_pre_eviction_bytes, l2_pre_bytes_sum) ||
                !sota_common::checked_add_u64(l2_post_bytes_sum, sp.l2_post_eviction_bytes, l2_post_bytes_sum)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
            result.suffix_plans.push_back(std::move(sp));
        }

        std::uint64_t total_pre_kv = 0ULL;
        std::uint64_t total_post_kv = 0ULL;
        if (!sota_common::checked_add_u64(immutable_prefix_bytes, l2_pre_bytes_sum, total_pre_kv) ||
            !sota_common::checked_add_u64(immutable_prefix_bytes, l2_post_bytes_sum, total_post_kv)) {
            result.status = MallCascadeSnapStatus::ArithmeticOverflow;
            return result;
        }

        result.accounting.l2_pre_eviction_total_bytes = l2_pre_bytes_sum;
        result.accounting.l2_post_eviction_total_bytes = l2_post_bytes_sum;
        result.accounting.l2_reclaimed_total_bytes = l2_pre_bytes_sum - l2_post_bytes_sum;
        result.accounting.total_pre_eviction_kv_bytes = total_pre_kv;
        result.accounting.total_post_eviction_kv_bytes = total_post_kv;
        result.accounting.within_vram_budget = (total_post_kv <= kv_vram_budget);

        if (cfg_.hardware == MallCascadeSnapHardwareTarget::DualGpu28G) {
            const double primary_frac =
                (cfg_.dual_gpu_primary_kv_fraction > 0.0)
                    ? cfg_.dual_gpu_primary_kv_fraction
                    : (static_cast<double>(hw.primary_vram_safe_bytes) /
                       static_cast<double>(hw.total_vram_safe_bytes));
            std::uint64_t primary_bytes = static_cast<std::uint64_t>(
                std::llround(static_cast<double>(total_post_kv) * primary_frac));
            primary_bytes = std::max<std::uint64_t>(
                primary_bytes, std::min<std::uint64_t>(cache_pinned_total, total_post_kv));
            primary_bytes = std::min<std::uint64_t>(
                primary_bytes, std::min<std::uint64_t>(hw.primary_vram_safe_bytes, total_post_kv));

            std::uint64_t secondary_bytes = total_post_kv - primary_bytes;
            if (secondary_bytes > hw.secondary_vram_safe_bytes) {
                primary_bytes += (secondary_bytes - hw.secondary_vram_safe_bytes);
                secondary_bytes = hw.secondary_vram_safe_bytes;
            }
            result.accounting.primary_gpu_kv_bytes = primary_bytes;
            result.accounting.secondary_gpu_kv_bytes = secondary_bytes;
        } else {
            result.accounting.primary_gpu_kv_bytes = total_post_kv;
            result.accounting.secondary_gpu_kv_bytes = 0ULL;
        }

        result.prefix_immutability_verified = true;
        for (const auto& ps : result.pinned_slices) {
            if (!ps.immutable || ps.evicted_tokens != 0u) {
                result.prefix_immutability_verified = false;
                break;
            }
        }
        result.status = MallCascadeSnapStatus::Ok;
        return result;
    }

    MallCascadeSnapCoPlanResult plan_batch_if_enabled(
        const std::vector<MallCascadeSnapPrefixSliceInput>& shared_prefixes,
        const std::vector<MallCascadeSnapRequestInput>& requests) const {
        if (!mall_cascade_snapkv_enabled()) return make_disabled_result();
        return plan_batch(shared_prefixes, requests);
    }

private:
    MallCascadeSnapCoPlanResult make_disabled_result() const noexcept {
        MallCascadeSnapCoPlanResult disabled{};
        disabled.status = MallCascadeSnapStatus::FeatureDisabled;
        disabled.hardware = cfg_.hardware;
        disabled.layer_kind = cfg_.layer_kind;
        return disabled;
    }

    bool plan_suffix_snapkv(
        const MallCascadeSnapRequestInput& req,
        std::size_t max_l2_tokens,
        std::uint64_t bytes_per_token,
        MallCascadeSnapSuffixPlan& sp) const {
        sp = MallCascadeSnapSuffixPlan{};
        sp.request_id = req.request_id;
        sp.l0_immutable_tokens = req.l0_tokens;
        sp.l1_immutable_tokens = req.l1_tokens;
        sp.l2_input_tokens = req.l2_tokens;

        std::size_t prefix_offset = 0u;
        if (!mall_cascade_snap_detail::checked_add_size(req.l0_tokens, req.l1_tokens, prefix_offset) ||
            !mall_cascade_snap_detail::checked_add_size(prefix_offset, req.l2_tokens, sp.total_input_tokens) ||
            !sota_common::checked_mul_u64(
                static_cast<std::uint64_t>(req.l2_tokens), bytes_per_token, sp.l2_pre_eviction_bytes)) {
            return false;
        }

        if (req.l2_tokens <= max_l2_tokens) {
            sp.l2_retained_tokens = req.l2_tokens;
            sp.l2_local_window_tokens = std::min<std::size_t>(req.l2_tokens, cfg_.local_window_tokens);
            sp.l2_heavy_hitter_tokens = req.l2_tokens - sp.l2_local_window_tokens;
            sp.total_retained_tokens = sp.total_input_tokens;
            sp.l2_post_eviction_bytes = sp.l2_pre_eviction_bytes;

            if (req.l2_tokens <= 65536u || !req.l2_observation_scores.empty()) {
                sp.retained_l2_local_indices.resize(req.l2_tokens);
                sp.retained_l2_global_indices.resize(req.l2_tokens);
                for (std::size_t idx = 0u; idx < req.l2_tokens; ++idx) {
                    sp.retained_l2_local_indices[idx] = idx;
                    sp.retained_l2_global_indices[idx] = prefix_offset + idx;
                }
            }
            return true;
        }

        sp.eviction_triggered = true;
        if (max_l2_tokens == 0u) {
            sp.l2_evicted_tokens = req.l2_tokens;
            sp.total_retained_tokens = prefix_offset;
            sp.l2_reclaimed_bytes = sp.l2_pre_eviction_bytes;
            return true;
        }

        const std::size_t effective_local_window = std::min<std::size_t>(
            std::max<std::size_t>(cfg_.local_window_tokens, cfg_.observation_window_tokens), max_l2_tokens);
        const std::size_t local_start = req.l2_tokens - effective_local_window;
        const std::size_t hh_budget = max_l2_tokens - effective_local_window;

        std::vector<std::size_t> selected_hh;
        if (hh_budget > 0u && local_start > 0u) {
            const std::size_t k_pick = std::min<std::size_t>(hh_budget, local_start);
            if (req.l2_observation_scores.empty() || k_pick == local_start) {
                // Fast path: uniform zero scores tie-break by lowest index, or full retention.
                selected_hh.resize(k_pick);
                for (std::size_t idx = 0u; idx < k_pick; ++idx) selected_hh[idx] = idx;
            } else {
                const std::vector<float> pooled = mall_cascade_snap_pool_scores_1d(
                    req.l2_observation_scores, local_start, cfg_.pool_kernel_size, cfg_.pool_mode);
                selected_hh.resize(local_start);
                for (std::size_t idx = 0u; idx < local_start; ++idx) selected_hh[idx] = idx;

                const auto& raw_scores = req.l2_observation_scores;
                auto cmp = [&pooled, &raw_scores](std::size_t a, std::size_t b) noexcept {
                    if (pooled[a] != pooled[b]) return pooled[a] > pooled[b];
                    const float ra = (a < raw_scores.size()) ? mall_cascade_snap_detail::sanitize_score(raw_scores[a]) : 0.0f;
                    const float rb = (b < raw_scores.size()) ? mall_cascade_snap_detail::sanitize_score(raw_scores[b]) : 0.0f;
                    if (ra != rb) return ra > rb;
                    return a < b;
                };
                std::nth_element(selected_hh.begin(),
                                 selected_hh.begin() + static_cast<std::ptrdiff_t>(k_pick),
                                 selected_hh.end(),
                                 cmp);
                selected_hh.resize(k_pick);
                std::sort(selected_hh.begin(), selected_hh.end());
            }
        }

        sp.l2_heavy_hitter_tokens = selected_hh.size();
        sp.l2_local_window_tokens = effective_local_window;
        sp.l2_retained_tokens = sp.l2_heavy_hitter_tokens + sp.l2_local_window_tokens;
        sp.l2_evicted_tokens = req.l2_tokens - sp.l2_retained_tokens;
        sp.total_retained_tokens = prefix_offset + sp.l2_retained_tokens;

        sp.retained_l2_local_indices.reserve(sp.l2_retained_tokens);
        sp.retained_l2_global_indices.reserve(sp.l2_retained_tokens);
        for (const std::size_t idx : selected_hh) {
            sp.retained_l2_local_indices.push_back(idx);
            sp.retained_l2_global_indices.push_back(prefix_offset + idx);
        }
        for (std::size_t idx = local_start; idx < req.l2_tokens; ++idx) {
            sp.retained_l2_local_indices.push_back(idx);
            sp.retained_l2_global_indices.push_back(prefix_offset + idx);
        }

        if (!sota_common::checked_mul_u64(
                static_cast<std::uint64_t>(sp.l2_retained_tokens), bytes_per_token, sp.l2_post_eviction_bytes)) {
            return false;
        }
        sp.l2_reclaimed_bytes = (sp.l2_pre_eviction_bytes >= sp.l2_post_eviction_bytes)
                                    ? (sp.l2_pre_eviction_bytes - sp.l2_post_eviction_bytes)
                                    : 0ULL;
        return true;
    }

    MallCascadeSnapConfig cfg_{};
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
