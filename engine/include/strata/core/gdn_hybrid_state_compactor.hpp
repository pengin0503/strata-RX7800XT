#pragma once
// engine/include/strata/core/gdn_hybrid_state_compactor.hpp
// GDN-Hybrid-State-Compactor: O(1) GDN Linear-State + Softmax-KV asymmetric VRAM budget optimizer.
// Invariants: GDN Linear-Only Guard, STRATA_KV_FP8 == 0, 0-SSD PASS, default-OFF env toggle.

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvGdnHybridCompactor = "STRATA_GDN_HYBRID_COMPACTOR";
inline constexpr const char* kEnvGdnHybridKvFp8 = "STRATA_KV_FP8";

inline constexpr std::uint64_t kGdnCompactorRx7800XtTotalVramBytes =
    sota_common::kRx7800XtVramBytes;
inline constexpr std::uint64_t kGdnCompactorRx7800XtSafeCapBytes = 14848ULL << 20;
inline constexpr std::uint64_t kGdnCompactorRtx3060TotalVramBytes =
    sota_common::kRtx3060VramBytes;
inline constexpr std::uint64_t kGdnCompactorRtx3060SafeCapBytes = 11264ULL << 20;

namespace gdn_compactor_detail {

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    return (den == 0 || num == 0) ? 0ULL : (1ULL + ((num - 1ULL) / den));
}

}  // namespace gdn_compactor_detail

inline bool gdn_hybrid_fp8_invariant_ok() noexcept {
    const char* v = opt::detail::read_env_cstr(kEnvGdnHybridKvFp8);
    if (v == nullptr || v[0] == '\0') return true;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    if (*v == '\0') return true;
    std::string_view sv(v);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sota_common::ascii_iequals(sv, "0") ||
           sota_common::ascii_iequals(sv, "false") ||
           sota_common::ascii_iequals(sv, "off") ||
           sota_common::ascii_iequals(sv, "no");
}

// Dynamic env toggle: exact "1" enables and requires STRATA_KV_FP8 == 0.
inline bool gdn_hybrid_compactor_enabled() noexcept {
    return gdn_hybrid_fp8_invariant_ok() && env_flag_enabled(kEnvGdnHybridCompactor);
}

enum class LayerAttentionKind : std::uint8_t {
    GdnLinearRecurrence = 0,
    FullSoftmaxAttention = 1
};

enum class GdnStatePrecision : std::uint8_t {
    FP32 = 0,
    BF16 = 1,
    FP16_Rejected = 2,
    FP8_Rejected = 3,
    Q8_0_Rejected = 4,
    Q4_Rejected = 5
};

enum class SoftmaxKvPrecision : std::uint8_t {
    K8V4 = 0,
    Q8_0 = 1,
    FP16 = 2,
    FP8_Forbidden = 3
};

enum class GdnCompactorStatus : std::uint8_t {
    Ok = 0,
    InvalidConfig = 1,
    NonFiniteInput = 2,
    OverflowDetected = 3,
    Fp8Forbidden = 4,
    GdnLinearGuardViolation = 5,
    InsufficientVramForGdnStates = 6,
    InsufficientVramForTargetContext = 7
};

enum class GdnPlacementTier : std::uint8_t {
    Rx7800XtMallPinned = 0,
    Rx7800XtVramPinned = 1,
    DualGpuVramSplit = 2,
    Unplaced = 3
};

inline constexpr bool gdn_state_precision_is_valid(GdnStatePrecision prec) noexcept {
    return prec == GdnStatePrecision::FP32 || prec == GdnStatePrecision::BF16;
}

inline constexpr bool gdn_state_precision_is_fp8(GdnStatePrecision prec) noexcept {
    return prec == GdnStatePrecision::FP8_Rejected;
}

inline constexpr std::uint64_t gdn_state_element_bytes(GdnStatePrecision prec) noexcept {
    if (prec == GdnStatePrecision::FP32) return 4ULL;
    if (prec == GdnStatePrecision::BF16) return 2ULL;
    return 0ULL;
}

inline constexpr bool softmax_kv_precision_is_valid(SoftmaxKvPrecision prec) noexcept {
    return prec == SoftmaxKvPrecision::K8V4 ||
           prec == SoftmaxKvPrecision::Q8_0 ||
           prec == SoftmaxKvPrecision::FP16;
}

inline constexpr bool softmax_kv_precision_is_fp8(SoftmaxKvPrecision prec) noexcept {
    return prec == SoftmaxKvPrecision::FP8_Forbidden;
}

struct GdnLayerDescriptor {
    std::uint32_t layer_index = 0;
    LayerAttentionKind kind = LayerAttentionKind::GdnLinearRecurrence;
    bool eviction_requested = false;
};

struct GdnHybridModelConfig {
    std::vector<GdnLayerDescriptor> layers{};
    std::uint32_t gdn_num_heads = 32;
    std::uint32_t gdn_head_dim_k = 128;
    std::uint32_t gdn_head_dim_v = 128;
    std::uint32_t gdn_conv_channels = 8192;
    std::uint32_t gdn_conv_kernel = 4;
    GdnStatePrecision gdn_state_precision = GdnStatePrecision::FP32;

    std::uint32_t softmax_num_kv_heads = 2;
    std::uint32_t softmax_head_dim = 256;
    SoftmaxKvPrecision softmax_kv_precision = SoftmaxKvPrecision::K8V4;
    std::uint32_t kv_quant_group_size = 32;

    std::uint32_t batch_size = 1;
    std::uint64_t target_context_tokens = 196608ULL;
    bool allow_softmax_kv_eviction = false;
    bool allow_gdn_eviction = false;
};

struct GdnHardwareVramBudget {
    std::uint64_t primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    std::uint64_t primary_vram_reserved_bytes = 0ULL;
    std::uint64_t primary_mall_bytes = sota_common::kRx7800XtMallBytes;
    bool enable_secondary_gpu = false;
    std::uint64_t secondary_vram_total_bytes = 0ULL;
    std::uint64_t secondary_vram_reserved_bytes = 0ULL;
    double safety_headroom_ratio = 0.0;
};

struct GdnLayerAllocation {
    std::uint32_t layer_index = 0;
    LayerAttentionKind kind = LayerAttentionKind::GdnLinearRecurrence;
    GdnPlacementTier placement = GdnPlacementTier::Unplaced;
    std::uint64_t pinned_state_bytes = 0ULL;
    std::uint64_t kv_budget_bytes = 0ULL;
    std::uint64_t primary_gpu_bytes = 0ULL;
    std::uint64_t secondary_gpu_bytes = 0ULL;
    bool eviction_allowed = false;
};

struct GdnCompactionPlan {
    GdnCompactorStatus status = GdnCompactorStatus::InvalidConfig;
    bool gdn_linear_guard_ok = false;
    bool fp8_invariant_ok = false;
    bool zero_ssd_pass = false;
    bool gdn_fits_in_mall = false;

    std::uint32_t total_layers = 0;
    std::uint32_t gdn_layer_count = 0;
    std::uint32_t softmax_layer_count = 0;

    std::uint64_t gdn_state_bytes_per_layer = 0ULL;
    std::uint64_t total_gdn_state_bytes = 0ULL;

    std::uint64_t primary_available_kv_vram_bytes = 0ULL;
    std::uint64_t secondary_available_kv_vram_bytes = 0ULL;
    std::uint64_t total_available_kv_vram_bytes = 0ULL;

    std::uint64_t donated_softmax_vram_bytes = 0ULL;
    std::uint64_t per_softmax_layer_vram_bytes = 0ULL;
    std::uint64_t uniform_per_layer_vram_bytes = 0ULL;

    std::uint64_t softmax_kv_bytes_per_token_per_layer = 0ULL;
    std::uint64_t softmax_kv_bytes_per_token_total = 0ULL;

    std::uint64_t uniform_max_context_tokens = 0ULL;
    std::uint64_t compacted_max_context_tokens = 0ULL;
    double context_capacity_multiplier = 0.0;

    std::uint64_t target_context_required_bytes = 0ULL;
    std::uint64_t ssd_spill_bytes = 0ULL;

    GdnPlacementTier gdn_placement = GdnPlacementTier::Unplaced;
    GdnPlacementTier softmax_placement = GdnPlacementTier::Unplaced;
    std::vector<GdnLayerAllocation> layer_allocations{};
};

class GdnHybridStateCompactor {
public:
    static std::vector<GdnLayerDescriptor> make_periodic_hybrid_layers(
        std::uint32_t total_layers, std::uint32_t softmax_period) {
        std::vector<GdnLayerDescriptor> out;
        out.reserve(total_layers);
        for (std::uint32_t i = 0; i < total_layers; ++i) {
            const auto kind = (softmax_period > 0 && ((i + 1u) % softmax_period == 0u))
                                  ? LayerAttentionKind::FullSoftmaxAttention
                                  : LayerAttentionKind::GdnLinearRecurrence;
            out.push_back(GdnLayerDescriptor{i, kind, false});
        }
        return out;
    }

    static std::vector<GdnLayerDescriptor> make_all_gdn_layers(std::uint32_t total_layers) {
        return make_periodic_hybrid_layers(total_layers, 0u);
    }

    static std::vector<GdnLayerDescriptor> make_all_softmax_layers(std::uint32_t total_layers) {
        return make_periodic_hybrid_layers(total_layers, 1u);
    }

    static bool compute_gdn_state_bytes_per_layer(
        const GdnHybridModelConfig& cfg, std::uint64_t& out_bytes) noexcept {
        out_bytes = 0ULL;
        if (!gdn_state_precision_is_valid(cfg.gdn_state_precision) ||
            cfg.batch_size == 0u || cfg.gdn_num_heads == 0u ||
            cfg.gdn_head_dim_k == 0u || cfg.gdn_head_dim_v == 0u) {
            return false;
        }

        const std::uint64_t elem_bytes = gdn_state_element_bytes(cfg.gdn_state_precision);
        std::uint64_t hk = 0ULL, rec_elems = 0ULL, conv_elems = 0ULL;
        if (!sota_common::checked_mul_u64(cfg.gdn_num_heads, cfg.gdn_head_dim_k, hk) ||
            !sota_common::checked_mul_u64(hk, cfg.gdn_head_dim_v, rec_elems)) {
            return false;
        }
        if (cfg.gdn_conv_channels > 0u && cfg.gdn_conv_kernel == 0u) return false;
        if (cfg.gdn_conv_channels > 0u && cfg.gdn_conv_kernel > 1u &&
            !sota_common::checked_mul_u64(
                cfg.gdn_conv_channels, static_cast<std::uint64_t>(cfg.gdn_conv_kernel - 1u),
                conv_elems)) {
            return false;
        }

        std::uint64_t total_elems = 0ULL, per_seq_bytes = 0ULL, batch_bytes = 0ULL;
        if (!sota_common::checked_add_u64(rec_elems, conv_elems, total_elems) ||
            !sota_common::checked_mul_u64(total_elems, elem_bytes, per_seq_bytes) ||
            !sota_common::checked_mul_u64(per_seq_bytes, cfg.batch_size, batch_bytes)) {
            return false;
        }
        out_bytes = batch_bytes;
        return true;
    }

    static bool compute_softmax_kv_bytes_per_token_per_layer(
        const GdnHybridModelConfig& cfg, std::uint64_t& out_bytes) noexcept {
        out_bytes = 0ULL;
        if (!softmax_kv_precision_is_valid(cfg.softmax_kv_precision) ||
            cfg.batch_size == 0u || cfg.softmax_num_kv_heads == 0u || cfg.softmax_head_dim == 0u) {
            return false;
        }

        std::uint64_t elems = 0ULL, per_seq_bytes = 0ULL;
        if (!sota_common::checked_mul_u64(cfg.softmax_num_kv_heads, cfg.softmax_head_dim, elems)) {
            return false;
        }

        switch (cfg.softmax_kv_precision) {
            case SoftmaxKvPrecision::FP16:
                if (!sota_common::checked_mul_u64(elems, 4ULL, per_seq_bytes)) return false;
                break;
            case SoftmaxKvPrecision::Q8_0: {
                if (cfg.kv_quant_group_size == 0u) return false;
                const std::uint64_t groups =
                    gdn_compactor_detail::ceil_div_u64(elems, cfg.kv_quant_group_size);
                std::uint64_t scale_bytes = 0ULL, one_tensor = 0ULL;
                if (!sota_common::checked_mul_u64(groups, 2ULL, scale_bytes) ||
                    !sota_common::checked_add_u64(elems, scale_bytes, one_tensor) ||
                    !sota_common::checked_mul_u64(one_tensor, 2ULL, per_seq_bytes)) {
                    return false;
                }
                break;
            }
            case SoftmaxKvPrecision::K8V4: {
                if (cfg.kv_quant_group_size == 0u) return false;
                const std::uint64_t groups =
                    gdn_compactor_detail::ceil_div_u64(elems, cfg.kv_quant_group_size);
                const std::uint64_t v_packed = gdn_compactor_detail::ceil_div_u64(elems, 2ULL);
                std::uint64_t scale_bytes = 0ULL, k_bytes = 0ULL, v_bytes = 0ULL;
                if (!sota_common::checked_mul_u64(groups, 2ULL, scale_bytes) ||
                    !sota_common::checked_add_u64(elems, scale_bytes, k_bytes) ||
                    !sota_common::checked_add_u64(v_packed, scale_bytes, v_bytes) ||
                    !sota_common::checked_add_u64(k_bytes, v_bytes, per_seq_bytes)) {
                    return false;
                }
                break;
            }
            default:
                return false;
        }

        std::uint64_t batch_bytes = 0ULL;
        if (!sota_common::checked_mul_u64(per_seq_bytes, cfg.batch_size, batch_bytes)) return false;
        out_bytes = batch_bytes;
        return true;
    }

    static GdnCompactionPlan plan(const GdnHybridModelConfig& cfg,
                                  const GdnHardwareVramBudget& hw) {
        GdnCompactionPlan result{};
        result.fp8_invariant_ok = gdn_hybrid_fp8_invariant_ok() &&
                                  !softmax_kv_precision_is_fp8(cfg.softmax_kv_precision) &&
                                  !gdn_state_precision_is_fp8(cfg.gdn_state_precision);
        if (!result.fp8_invariant_ok) {
            result.status = GdnCompactorStatus::Fp8Forbidden;
            return result;
        }
        if (!std::isfinite(hw.safety_headroom_ratio)) {
            result.status = GdnCompactorStatus::NonFiniteInput;
            return result;
        }
        if (hw.safety_headroom_ratio < 0.0 || hw.safety_headroom_ratio >= 0.5 ||
            cfg.layers.empty() || cfg.batch_size == 0u) {
            result.status = GdnCompactorStatus::InvalidConfig;
            return result;
        }

        std::uint32_t gdn_count = 0u, softmax_count = 0u;
        bool gdn_eviction_requested = cfg.allow_gdn_eviction;
        for (const auto& layer : cfg.layers) {
            if (layer.kind == LayerAttentionKind::GdnLinearRecurrence) {
                ++gdn_count;
                if (layer.eviction_requested) gdn_eviction_requested = true;
            } else if (layer.kind == LayerAttentionKind::FullSoftmaxAttention) {
                ++softmax_count;
                if (layer.eviction_requested && !cfg.allow_softmax_kv_eviction) {
                    result.status = GdnCompactorStatus::InvalidConfig;
                    return result;
                }
            } else {
                result.status = GdnCompactorStatus::InvalidConfig;
                return result;
            }
        }
        if (cfg.layers.size() > std::numeric_limits<std::uint32_t>::max()) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.total_layers = static_cast<std::uint32_t>(cfg.layers.size());
        result.gdn_layer_count = gdn_count;
        result.softmax_layer_count = softmax_count;

        if (gdn_eviction_requested ||
            (gdn_count > 0u && !gdn_state_precision_is_valid(cfg.gdn_state_precision))) {
            result.status = GdnCompactorStatus::GdnLinearGuardViolation;
            return result;
        }
        result.gdn_linear_guard_ok = true;

        if (gdn_count > 0u) {
            std::uint64_t per_layer_gdn = 0ULL, total_gdn = 0ULL;
            if (!compute_gdn_state_bytes_per_layer(cfg, per_layer_gdn)) {
                result.status = (cfg.gdn_num_heads == 0u || cfg.gdn_head_dim_k == 0u ||
                                 cfg.gdn_head_dim_v == 0u)
                                    ? GdnCompactorStatus::InvalidConfig
                                    : GdnCompactorStatus::OverflowDetected;
                return result;
            }
            if (!sota_common::checked_mul_u64(per_layer_gdn, gdn_count, total_gdn)) {
                result.status = GdnCompactorStatus::OverflowDetected;
                return result;
            }
            result.gdn_state_bytes_per_layer = per_layer_gdn;
            result.total_gdn_state_bytes = total_gdn;
        }

        if (softmax_count > 0u) {
            if (!softmax_kv_precision_is_valid(cfg.softmax_kv_precision)) {
                result.status = GdnCompactorStatus::InvalidConfig;
                return result;
            }
            std::uint64_t per_tok_layer = 0ULL, per_tok_total = 0ULL;
            if (!compute_softmax_kv_bytes_per_token_per_layer(cfg, per_tok_layer)) {
                result.status = (cfg.softmax_num_kv_heads == 0u || cfg.softmax_head_dim == 0u ||
                                 ((cfg.softmax_kv_precision == SoftmaxKvPrecision::K8V4 ||
                                   cfg.softmax_kv_precision == SoftmaxKvPrecision::Q8_0) &&
                                  cfg.kv_quant_group_size == 0u))
                                    ? GdnCompactorStatus::InvalidConfig
                                    : GdnCompactorStatus::OverflowDetected;
                return result;
            }
            if (!sota_common::checked_mul_u64(per_tok_layer, softmax_count, per_tok_total)) {
                result.status = GdnCompactorStatus::OverflowDetected;
                return result;
            }
            result.softmax_kv_bytes_per_token_per_layer = per_tok_layer;
            result.softmax_kv_bytes_per_token_total = per_tok_total;
        }

        auto apply_headroom = [ratio = hw.safety_headroom_ratio](std::uint64_t raw) noexcept -> std::uint64_t {
            if (raw == 0ULL || ratio <= 0.0) return raw;
            constexpr double kTwoPow64 = 18446744073709551616.0;
            const double scaled = std::floor(static_cast<double>(raw) * (1.0 - ratio));
            if (!std::isfinite(scaled) || scaled <= 0.0) return 0ULL;
            if (scaled >= kTwoPow64) return raw;
            return std::min(static_cast<std::uint64_t>(scaled), raw);
        };

        const std::uint64_t primary_raw =
            (hw.primary_vram_total_bytes > hw.primary_vram_reserved_bytes)
                ? (hw.primary_vram_total_bytes - hw.primary_vram_reserved_bytes)
                : 0ULL;
        const std::uint64_t secondary_raw =
            (hw.enable_secondary_gpu &&
             hw.secondary_vram_total_bytes > hw.secondary_vram_reserved_bytes)
                ? (hw.secondary_vram_total_bytes - hw.secondary_vram_reserved_bytes)
                : 0ULL;

        result.primary_available_kv_vram_bytes = apply_headroom(primary_raw);
        result.secondary_available_kv_vram_bytes = apply_headroom(secondary_raw);

        if (!sota_common::checked_add_u64(result.primary_available_kv_vram_bytes,
                                          result.secondary_available_kv_vram_bytes,
                                          result.total_available_kv_vram_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.uniform_per_layer_vram_bytes =
            result.total_available_kv_vram_bytes / result.total_layers;

        if (result.total_gdn_state_bytes > result.primary_available_kv_vram_bytes) {
            result.status = GdnCompactorStatus::InsufficientVramForGdnStates;
            result.gdn_fits_in_mall = (result.total_gdn_state_bytes <= hw.primary_mall_bytes);
            result.gdn_placement = GdnPlacementTier::Unplaced;
            result.ssd_spill_bytes =
                result.total_gdn_state_bytes - result.primary_available_kv_vram_bytes;
            return result;
        }

        result.gdn_fits_in_mall = (result.total_gdn_state_bytes <= hw.primary_mall_bytes);
        result.gdn_placement = (gdn_count == 0u)
                                   ? GdnPlacementTier::Unplaced
                                   : (result.gdn_fits_in_mall
                                          ? GdnPlacementTier::Rx7800XtMallPinned
                                          : GdnPlacementTier::Rx7800XtVramPinned);

        const std::uint64_t primary_rem_for_softmax =
            result.primary_available_kv_vram_bytes - result.total_gdn_state_bytes;

        if (softmax_count == 0u) {
            result.uniform_max_context_tokens = std::numeric_limits<std::uint64_t>::max();
            result.compacted_max_context_tokens = std::numeric_limits<std::uint64_t>::max();
            result.context_capacity_multiplier = 1.0;
            result.target_context_required_bytes = result.total_gdn_state_bytes;
            result.zero_ssd_pass = true;
            result.layer_allocations.reserve(cfg.layers.size());
            for (const auto& layer : cfg.layers) {
                result.layer_allocations.push_back(GdnLayerAllocation{
                    layer.layer_index, LayerAttentionKind::GdnLinearRecurrence,
                    result.gdn_placement, result.gdn_state_bytes_per_layer, 0ULL,
                    result.gdn_state_bytes_per_layer, 0ULL, false});
            }
            result.status = GdnCompactorStatus::Ok;
            return result;
        }

        if (!sota_common::checked_add_u64(primary_rem_for_softmax,
                                          result.secondary_available_kv_vram_bytes,
                                          result.donated_softmax_vram_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.per_softmax_layer_vram_bytes = result.donated_softmax_vram_bytes / softmax_count;
        result.uniform_max_context_tokens =
            result.uniform_per_layer_vram_bytes / result.softmax_kv_bytes_per_token_per_layer;
        result.compacted_max_context_tokens =
            result.per_softmax_layer_vram_bytes / result.softmax_kv_bytes_per_token_per_layer;

        if (result.uniform_max_context_tokens > 0ULL) {
            result.context_capacity_multiplier =
                static_cast<double>(result.compacted_max_context_tokens) /
                static_cast<double>(result.uniform_max_context_tokens);
        } else if (result.compacted_max_context_tokens > 0ULL &&
                   result.total_available_kv_vram_bytes > 0ULL) {
            const double softmax_share =
                static_cast<double>(result.donated_softmax_vram_bytes) /
                static_cast<double>(result.total_available_kv_vram_bytes);
            result.context_capacity_multiplier =
                softmax_share * (static_cast<double>(result.total_layers) /
                                 static_cast<double>(softmax_count));
        } else {
            result.context_capacity_multiplier = 1.0;
        }

        std::uint64_t target_softmax_bytes = 0ULL;
        if (!sota_common::checked_mul_u64(cfg.target_context_tokens,
                                          result.softmax_kv_bytes_per_token_total,
                                          target_softmax_bytes) ||
            !sota_common::checked_add_u64(result.total_gdn_state_bytes, target_softmax_bytes,
                                          result.target_context_required_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.softmax_placement = (result.secondary_available_kv_vram_bytes > 0ULL)
                                       ? GdnPlacementTier::DualGpuVramSplit
                                       : GdnPlacementTier::Rx7800XtVramPinned;

        const std::uint64_t primary_per_sm = primary_rem_for_softmax / softmax_count;
        const std::uint64_t primary_rem = primary_rem_for_softmax % softmax_count;
        const std::uint64_t secondary_per_sm =
            result.secondary_available_kv_vram_bytes / softmax_count;
        const bool need_carry =
            (primary_per_sm + secondary_per_sm < result.per_softmax_layer_vram_bytes);

        result.layer_allocations.reserve(cfg.layers.size());
        std::uint32_t softmax_seen = 0u;
        for (const auto& layer : cfg.layers) {
            GdnLayerAllocation alloc{};
            alloc.layer_index = layer.layer_index;
            alloc.kind = layer.kind;
            if (layer.kind == LayerAttentionKind::GdnLinearRecurrence) {
                alloc.placement = result.gdn_placement;
                alloc.pinned_state_bytes = result.gdn_state_bytes_per_layer;
                alloc.primary_gpu_bytes = result.gdn_state_bytes_per_layer;
            } else {
                alloc.placement = result.softmax_placement;
                alloc.kv_budget_bytes = result.per_softmax_layer_vram_bytes;
                alloc.primary_gpu_bytes = primary_per_sm + (need_carry && softmax_seen < primary_rem ? 1ULL : 0ULL);
                alloc.secondary_gpu_bytes = secondary_per_sm + (need_carry && softmax_seen >= primary_rem ? 1ULL : 0ULL);
                alloc.eviction_allowed = cfg.allow_softmax_kv_eviction;
                ++softmax_seen;
            }
            result.layer_allocations.push_back(alloc);
        }

        if (cfg.target_context_tokens <= result.compacted_max_context_tokens &&
            target_softmax_bytes <= result.donated_softmax_vram_bytes) {
            result.zero_ssd_pass = true;
            result.status = GdnCompactorStatus::Ok;
        } else {
            result.ssd_spill_bytes = (target_softmax_bytes > result.donated_softmax_vram_bytes)
                                         ? (target_softmax_bytes - result.donated_softmax_vram_bytes)
                                         : 1ULL;
            result.status = GdnCompactorStatus::InsufficientVramForTargetContext;
        }
        return result;
    }
};


// Wave s11p76: GDN compactor Wave 5 chunk-budget & exp2 decay wiring (FP32/BF16 only).
static_assert(gdn_state_precision_is_valid(GdnStatePrecision::FP32) &&
                  gdn_state_precision_is_valid(GdnStatePrecision::BF16),
              "GDN state precision invariant: FP32 and BF16 must remain valid");

[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::LinearAttnChunkConfig
default_gdn_wave5_chunk_config(GdnStatePrecision state_prec = GdnStatePrecision::BF16) noexcept {
    const int elem_bytes = (state_prec == GdnStatePrecision::FP32) ? 4 : 2;
    return ::strata::gfx1101::ext_wave5::LinearAttnChunkConfig{64, 16, 32, 32, 1, 2, elem_bytes};
}

[[nodiscard]] constexpr bool gdn_wave5_chunk_fits_gfx1101(
    GdnStatePrecision state_prec = GdnStatePrecision::BF16) noexcept {
    if (!gdn_state_precision_is_valid(state_prec)) return false;
    return default_gdn_wave5_chunk_config(state_prec).fits_gfx1101();
}

[[nodiscard]] inline float gdn_compactor_safe_exp2_decay_ln(
    float g_last_ln,
    float g_tok_ln,
    bool token_valid) noexcept {
    constexpr float kRcpLn2 = ::strata::gfx1101::ext_wave5::kRcpLn2;
    return ::strata::gfx1101::ext_wave5::safe_exp2_decay(
        g_last_ln * kRcpLn2, g_tok_ln * kRcpLn2, token_valid);
}

}  // namespace strata::core
