// SPDX-License-Identifier: MIT
// engine/include/strata/core/unified_max_flatgemm_planner.hpp
//
// Unified Max-Shift Softmax & FlatGEMM Small-M Dispatcher (FlashDecoding++ style).
// Header-only C++20 in namespace strata::core.
//
// Invariants:
//   - Dynamic runtime env toggle STRATA_UNIFIED_MAX_FLATGEMM (default OFF; exact "1").
//   - STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, GDN Linear-Only bypass.
//   - Unique kUnifiedMaxFlat* / UnifiedMaxFlat* public symbols.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kUnifiedMaxFlatEnvVar = "STRATA_UNIFIED_MAX_FLATGEMM";
inline constexpr const char* kUnifiedMaxFlatHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kUnifiedMaxFlatKvFp8EnvVar = "STRATA_KV_FP8";

inline constexpr std::uint32_t kUnifiedMaxFlatSmallMMax = 8u;
inline constexpr float kUnifiedMaxFlatDefaultScale = 16.0f;
inline constexpr float kUnifiedMaxFlatSoftmaxTolerance = 1e-5f;

namespace unified_max_flat_detail {

inline bool env_exact_one(const char* name) noexcept {
    const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool env_is_zero_or_unset(const char* name) noexcept {
    const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
    if (raw == nullptr || raw[0] == '\0') return true;
    return sota_common::ascii_iequals(raw, "0") ||
           sota_common::ascii_iequals(raw, "false") ||
           sota_common::ascii_iequals(raw, "off") ||
           sota_common::ascii_iequals(raw, "no");
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
    return (b == 0u || a == 0u) ? 0u : (1u + ((a - 1u) / b));
}

inline constexpr std::uint32_t align_up_u32(std::uint32_t v, std::uint32_t align) noexcept {
    if (align == 0u) return v;
    const std::uint64_t a64 = static_cast<std::uint64_t>(align);
    const std::uint64_t aligned = ((static_cast<std::uint64_t>(v) + a64 - 1ULL) / a64) * a64;
    const std::uint64_t hi = static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)());
    return static_cast<std::uint32_t>(aligned > hi ? hi : aligned);
}

inline constexpr std::uint32_t round_up_small_m(std::uint32_t m) noexcept {
    if (m <= 1u) return 1u;
    if (m <= 2u) return 2u;
    if (m <= 4u) return 4u;
    return 8u;
}

}  // namespace unified_max_flat_detail

inline bool unified_max_flatgemm_enabled() noexcept {
    return unified_max_flat_detail::env_exact_one(kUnifiedMaxFlatEnvVar);
}

inline bool unified_max_flat_hc_q8_zero_ok() noexcept {
    return unified_max_flat_detail::env_is_zero_or_unset(kUnifiedMaxFlatHcQ8EnvVar);
}

inline bool unified_max_flat_kv_fp8_zero_ok() noexcept {
    return unified_max_flat_detail::env_is_zero_or_unset(kUnifiedMaxFlatKvFp8EnvVar);
}

enum class UnifiedMaxFlatGpuArch : std::uint8_t {
    Gfx1101Rx7800Xt = 0,
    Sm86Rtx3060 = 1
};

enum class UnifiedMaxFlatLayerKind : std::uint8_t {
    StandardAttention = 0,
    GqaDecodeAttention = 1,
    DenseMlpProjection = 2,
    GdnLinearOnly = 3
};

enum class UnifiedMaxFlatDType : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Fp32 = 2,
    Int8WeightOnly = 3,
    Int4WeightOnly = 4,
    Fp8E4M3Forbidden = 5,
    Fp8E5M2Forbidden = 6
};

enum class UnifiedMaxFlatSoftmaxStatus : std::uint8_t {
    OkSyncFree = 0,
    MaxExceededRescaled = 1,
    UnderflowRescaled = 2,
    PosInfTieHandled = 3,
    AllNegInfUniformFallback = 4,
    NaNDetected = 5,
    EmptyOrNullInput = 6,
    BypassedGdnLinearOnly = 7,
    InvalidLayerKind = 8
};

enum class UnifiedMaxFlatDispatchPath : std::uint8_t {
    FlatGemmDoubleBuffered = 0,
    WmmaRdna3Fallback = 1,
    TensorCoreSm86Fallback = 2,
    BypassEnvDisabled = 3,
    BypassGdnLinearOnly = 4,
    BlockedHcQ8Policy = 5,
    BlockedKvFp8Policy = 6,
    BlockedSsdSpillPolicy = 7,
    InvalidDimensions = 8,
    InvalidConfig = 9
};

inline constexpr bool unified_max_flat_arch_is_valid(UnifiedMaxFlatGpuArch arch) noexcept {
    return static_cast<std::uint8_t>(arch) <= static_cast<std::uint8_t>(UnifiedMaxFlatGpuArch::Sm86Rtx3060);
}

inline constexpr bool unified_max_flat_layer_kind_is_valid(UnifiedMaxFlatLayerKind kind) noexcept {
    return static_cast<std::uint8_t>(kind) <= static_cast<std::uint8_t>(UnifiedMaxFlatLayerKind::GdnLinearOnly);
}

inline constexpr bool unified_max_flat_dtype_is_valid(UnifiedMaxFlatDType dtype) noexcept {
    return static_cast<std::uint8_t>(dtype) <= static_cast<std::uint8_t>(UnifiedMaxFlatDType::Fp8E5M2Forbidden);
}

inline const char* unified_max_flat_softmax_status_name(UnifiedMaxFlatSoftmaxStatus status) noexcept {
    switch (status) {
        case UnifiedMaxFlatSoftmaxStatus::OkSyncFree:               return "OkSyncFree";
        case UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled:      return "MaxExceededRescaled";
        case UnifiedMaxFlatSoftmaxStatus::UnderflowRescaled:        return "UnderflowRescaled";
        case UnifiedMaxFlatSoftmaxStatus::PosInfTieHandled:         return "PosInfTieHandled";
        case UnifiedMaxFlatSoftmaxStatus::AllNegInfUniformFallback: return "AllNegInfUniformFallback";
        case UnifiedMaxFlatSoftmaxStatus::NaNDetected:              return "NaNDetected";
        case UnifiedMaxFlatSoftmaxStatus::EmptyOrNullInput:         return "EmptyOrNullInput";
        case UnifiedMaxFlatSoftmaxStatus::BypassedGdnLinearOnly:    return "BypassedGdnLinearOnly";
        case UnifiedMaxFlatSoftmaxStatus::InvalidLayerKind:         return "InvalidLayerKind";
    }
    return "Unknown";
}

inline const char* unified_max_flat_dispatch_path_name(UnifiedMaxFlatDispatchPath path) noexcept {
    switch (path) {
        case UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered: return "FlatGemmDoubleBuffered";
        case UnifiedMaxFlatDispatchPath::WmmaRdna3Fallback:      return "WmmaRdna3Fallback";
        case UnifiedMaxFlatDispatchPath::TensorCoreSm86Fallback: return "TensorCoreSm86Fallback";
        case UnifiedMaxFlatDispatchPath::BypassEnvDisabled:      return "BypassEnvDisabled";
        case UnifiedMaxFlatDispatchPath::BypassGdnLinearOnly:    return "BypassGdnLinearOnly";
        case UnifiedMaxFlatDispatchPath::BlockedHcQ8Policy:      return "BlockedHcQ8Policy";
        case UnifiedMaxFlatDispatchPath::BlockedKvFp8Policy:     return "BlockedKvFp8Policy";
        case UnifiedMaxFlatDispatchPath::BlockedSsdSpillPolicy:  return "BlockedSsdSpillPolicy";
        case UnifiedMaxFlatDispatchPath::InvalidDimensions:      return "InvalidDimensions";
        case UnifiedMaxFlatDispatchPath::InvalidConfig:          return "InvalidConfig";
    }
    return "Unknown";
}

inline constexpr bool unified_max_flat_dtype_is_fp8(UnifiedMaxFlatDType dtype) noexcept {
    return dtype == UnifiedMaxFlatDType::Fp8E4M3Forbidden ||
           dtype == UnifiedMaxFlatDType::Fp8E5M2Forbidden;
}

inline constexpr std::uint32_t unified_max_flat_dtype_bytes(UnifiedMaxFlatDType dtype) noexcept {
    switch (dtype) {
        case UnifiedMaxFlatDType::Fp16:
        case UnifiedMaxFlatDType::Bf16:             return 2u;
        case UnifiedMaxFlatDType::Fp32:             return 4u;
        case UnifiedMaxFlatDType::Int8WeightOnly:
        case UnifiedMaxFlatDType::Int4WeightOnly:
        case UnifiedMaxFlatDType::Fp8E4M3Forbidden:
        case UnifiedMaxFlatDType::Fp8E5M2Forbidden: return 1u;
    }
    return 2u;
}

struct UnifiedMaxFlatGpuSpec {
    UnifiedMaxFlatGpuArch arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    const char* arch_name = "gfx1101";
    const char* device_name = "AMD Radeon RX 7800 XT";
    std::uint32_t wave_or_warp_size = sota_common::kRx7800XtWaveSize;
    std::uint32_t compute_units_or_sms = sota_common::kRx7800XtComputeUnits;
    std::uint32_t shared_mem_cap_bytes = sota_common::kRx7800XtLdsBytes;
    std::uint64_t vram_bytes = sota_common::kRx7800XtVramBytes;
};

inline constexpr UnifiedMaxFlatGpuSpec unified_max_flat_gpu_spec(UnifiedMaxFlatGpuArch arch) noexcept {
    if (arch == UnifiedMaxFlatGpuArch::Sm86Rtx3060) {
        return {UnifiedMaxFlatGpuArch::Sm86Rtx3060, "sm_86", "NVIDIA GeForce RTX 3060",
                sota_common::kRtx3060WarpSize, sota_common::kRtx3060SmCount,
                sota_common::kRtx3060SmemBytes, sota_common::kRtx3060VramBytes};
    }
    return {UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt, "gfx1101", "AMD Radeon RX 7800 XT",
            sota_common::kRx7800XtWaveSize, sota_common::kRx7800XtComputeUnits,
            sota_common::kRx7800XtLdsBytes, sota_common::kRx7800XtVramBytes};
}

struct UnifiedMaxFlatGuardrailStatus {
    bool hc_q8_zero_ok = true;
    bool kv_fp8_zero_ok = true;
    bool zero_ssd_pass = true;
    bool gdn_linear_only_bypass = false;

    bool all_safety_invariants_ok() const noexcept {
        return hc_q8_zero_ok && kv_fp8_zero_ok && zero_ssd_pass;
    }
};

inline UnifiedMaxFlatGuardrailStatus unified_max_flat_evaluate_guardrails(
    UnifiedMaxFlatLayerKind layer_kind,
    UnifiedMaxFlatDType input_dtype,
    std::uint64_t ssd_spill_bytes,
    bool hc_q8_requested = false,
    bool kv_fp8_requested = false) noexcept {
    return {
        unified_max_flat_hc_q8_zero_ok() && !hc_q8_requested,
        unified_max_flat_kv_fp8_zero_ok() && !kv_fp8_requested && !unified_max_flat_dtype_is_fp8(input_dtype),
        ssd_spill_bytes == 0u,
        layer_kind == UnifiedMaxFlatLayerKind::GdnLinearOnly,
    };
}

// ---------------------------------------------------------------------------
// Part 1: Synchronized-Free Unified Max-Shift Softmax (FlashDecoding++ style)
// ---------------------------------------------------------------------------

struct UnifiedMaxFlatSoftmaxResult {
    UnifiedMaxFlatSoftmaxStatus status = UnifiedMaxFlatSoftmaxStatus::OkSyncFree;
    bool valid = true;
    bool sync_free_fast_path = false;
    bool used_fallback_rescale = false;
    float unified_max_scale = kUnifiedMaxFlatDefaultScale;
    float actual_max = 0.0f;
    float effective_shift = 0.0f;
    float sum_exp = 0.0f;
    std::size_t subnormal_inputs = 0u;
    std::size_t pos_inf_count = 0u;
};

inline UnifiedMaxFlatSoftmaxResult unified_max_softmax_f32(
    const float* logits,
    float* probs_out,
    std::size_t n,
    float unified_max_scale = kUnifiedMaxFlatDefaultScale) noexcept {
    constexpr float kMaxUnderflowGap = 60.0f;
    constexpr float kMaxExpNegArg = -87.0f;
    constexpr float kMinNormalSum = 1e-30f;

    UnifiedMaxFlatSoftmaxResult res{};
    res.unified_max_scale = unified_max_scale;
    if (logits == nullptr || probs_out == nullptr || n == 0u) {
        res.status = UnifiedMaxFlatSoftmaxStatus::EmptyOrNullInput;
        res.valid = false;
        return res;
    }

    const bool in_place = (logits == probs_out);
    const bool scale_finite = std::isfinite(unified_max_scale);
    bool has_nan = false;
    std::size_t pos_inf_count = 0u;
    std::size_t finite_count = 0u;
    std::size_t subnormal_count = 0u;
    float actual_max = -std::numeric_limits<float>::infinity();
    double sum_fast = 0.0;

    for (std::size_t i = 0u; i < n; ++i) {
        const float x = logits[i];
        if (std::isnan(x)) {
            has_nan = true;
            if (!in_place) probs_out[i] = 0.0f;
            continue;
        }
        if (std::isinf(x)) {
            if (x > 0.0f) {
                ++pos_inf_count;
                actual_max = x;
            }
            if (!in_place) probs_out[i] = 0.0f;
            continue;
        }
        ++finite_count;
        if (std::fpclassify(x) == FP_SUBNORMAL) ++subnormal_count;
        if (x > actual_max) actual_max = x;

        if (scale_finite && !has_nan && pos_inf_count == 0u) {
            const float shifted = x - unified_max_scale;
            if (shifted <= 0.0f) {
                const float w = (shifted >= kMaxExpNegArg) ? std::exp(shifted) : 0.0f;
                if (!in_place) probs_out[i] = w;
                sum_fast += static_cast<double>(w);
            } else if (!in_place) {
                probs_out[i] = 0.0f;
            }
        } else if (!in_place) {
            probs_out[i] = 0.0f;
        }
    }

    res.subnormal_inputs = subnormal_count;
    res.pos_inf_count = pos_inf_count;
    res.actual_max = actual_max;

    if (has_nan) {
        std::fill_n(probs_out, n, 0.0f);
        res.status = UnifiedMaxFlatSoftmaxStatus::NaNDetected;
        res.valid = false;
        return res;
    }
    if (pos_inf_count > 0u) {
        const float tie_prob = 1.0f / static_cast<float>(pos_inf_count);
        for (std::size_t i = 0u; i < n; ++i) {
            probs_out[i] = (std::isinf(logits[i]) && logits[i] > 0.0f) ? tie_prob : 0.0f;
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::PosInfTieHandled;
        res.used_fallback_rescale = true;
        res.effective_shift = std::numeric_limits<float>::infinity();
        res.sum_exp = static_cast<float>(pos_inf_count);
        return res;
    }
    if (finite_count == 0u) {
        std::fill_n(probs_out, n, 1.0f / static_cast<float>(n));
        res.status = UnifiedMaxFlatSoftmaxStatus::AllNegInfUniformFallback;
        res.used_fallback_rescale = true;
        res.effective_shift = -std::numeric_limits<float>::infinity();
        return res;
    }

    const bool exceeded_scale = !scale_finite || (actual_max > unified_max_scale);
    const double scale_gap =
        scale_finite ? (static_cast<double>(unified_max_scale) - static_cast<double>(actual_max)) : 0.0;
    const bool underflow_risk =
        !exceeded_scale &&
        ((scale_gap > static_cast<double>(kMaxUnderflowGap)) ||
         !std::isfinite(sum_fast) || (sum_fast <= static_cast<double>(kMinNormalSum)));

    if (!exceeded_scale && !underflow_risk) {
        const double inv_sum = 1.0 / sum_fast;
        if (in_place) {
            for (std::size_t i = 0u; i < n; ++i) {
                const float x = logits[i];
                if (std::isinf(x) && x < 0.0f) {
                    probs_out[i] = 0.0f;
                } else {
                    const float shifted = x - unified_max_scale;
                    const float w = (shifted >= kMaxExpNegArg) ? std::exp(shifted) : 0.0f;
                    probs_out[i] = static_cast<float>(static_cast<double>(w) * inv_sum);
                }
            }
        } else {
            for (std::size_t i = 0u; i < n; ++i) {
                probs_out[i] = static_cast<float>(static_cast<double>(probs_out[i]) * inv_sum);
            }
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::OkSyncFree;
        res.sync_free_fast_path = true;
        res.effective_shift = unified_max_scale;
        res.sum_exp = static_cast<float>(sum_fast);
        return res;
    }

    double sum_exact = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const float x = logits[i];
        if (std::isinf(x) && x < 0.0f) {
            probs_out[i] = 0.0f;
        } else {
            const double d = static_cast<double>(x) - static_cast<double>(actual_max);
            const double w = (d < -700.0) ? 0.0 : std::exp(d);
            probs_out[i] = static_cast<float>(w);
            sum_exact += w;
        }
    }
    const double inv_sum = (sum_exact > 0.0 && std::isfinite(sum_exact)) ? (1.0 / sum_exact) : 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        probs_out[i] = static_cast<float>(static_cast<double>(probs_out[i]) * inv_sum);
    }
    res.status = exceeded_scale ? UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled
                                : UnifiedMaxFlatSoftmaxStatus::UnderflowRescaled;
    res.used_fallback_rescale = true;
    res.effective_shift = actual_max;
    res.sum_exp = static_cast<float>(sum_exact);
    return res;
}

inline UnifiedMaxFlatSoftmaxResult unified_max_flat_softmax_for_layer_f32(
    UnifiedMaxFlatLayerKind layer_kind,
    const float* logits,
    float* probs_out,
    std::size_t n,
    float unified_max_scale = kUnifiedMaxFlatDefaultScale) noexcept {
    if (!unified_max_flat_layer_kind_is_valid(layer_kind)) {
        if (probs_out != nullptr) std::fill_n(probs_out, n, 0.0f);
        UnifiedMaxFlatSoftmaxResult res{};
        res.status = UnifiedMaxFlatSoftmaxStatus::InvalidLayerKind;
        res.valid = false;
        res.unified_max_scale = unified_max_scale;
        return res;
    }
    if (layer_kind == UnifiedMaxFlatLayerKind::GdnLinearOnly) {
        UnifiedMaxFlatSoftmaxResult res{};
        res.status = UnifiedMaxFlatSoftmaxStatus::BypassedGdnLinearOnly;
        res.unified_max_scale = unified_max_scale;
        return res;
    }
    return unified_max_softmax_f32(logits, probs_out, n, unified_max_scale);
}

// ---------------------------------------------------------------------------
// FlashDecoding++ Split-K Asynchronous Partial Tile Merge
// ---------------------------------------------------------------------------

struct UnifiedMaxFlatPartialTile {
    float used_scale = kUnifiedMaxFlatDefaultScale;
    float tile_max = -std::numeric_limits<float>::infinity();
    float sum_exp = 0.0f;
    std::vector<float> weighted_v{};
};

struct UnifiedMaxFlatPartialMergeResult {
    bool valid = false;
    bool sync_free_merge = false;
    std::size_t rescaled_tiles = 0u;
    float global_scale = kUnifiedMaxFlatDefaultScale;
    float total_sum_exp = 0.0f;
};

inline UnifiedMaxFlatPartialMergeResult unified_max_flat_merge_partials_f32(
    const UnifiedMaxFlatPartialTile* tiles,
    std::size_t num_tiles,
    float* out_v,
    std::size_t head_dim) noexcept {
    UnifiedMaxFlatPartialMergeResult res{};
    if (tiles == nullptr || out_v == nullptr || num_tiles == 0u || head_dim == 0u) return res;

    auto fail_zero = [&]() noexcept {
        std::fill_n(out_v, head_dim, 0.0f);
        res.valid = false;
        return res;
    };

    float global_scale = -std::numeric_limits<float>::infinity();
    bool all_same_scale = true;
    const float first_scale = tiles[0].used_scale;

    for (std::size_t t = 0u; t < num_tiles; ++t) {
        if (tiles[t].weighted_v.size() < head_dim ||
            !std::isfinite(tiles[t].used_scale) ||
            !std::isfinite(tiles[t].sum_exp) || tiles[t].sum_exp < 0.0f) {
            return fail_zero();
        }
        for (std::size_t d = 0u; d < head_dim; ++d) {
            if (!std::isfinite(tiles[t].weighted_v[d])) return fail_zero();
        }
        if (tiles[t].used_scale != first_scale) all_same_scale = false;
        if (tiles[t].used_scale > global_scale) global_scale = tiles[t].used_scale;
    }

    // Precompute per-tile rescale factors once (stack buffer avoids O(head_dim * num_tiles) exp calls).
    constexpr std::size_t kStackCap = 32u;
    double stack_factors[kStackCap];
    auto tile_factor = [&](std::size_t t) noexcept -> double {
        if (all_same_scale || tiles[t].used_scale == global_scale) return 1.0;
        const double diff = static_cast<double>(tiles[t].used_scale) - static_cast<double>(global_scale);
        return (diff < -700.0) ? 0.0 : std::exp(diff);
    };

    double total_sum = 0.0;
    std::size_t rescaled = 0u;
    for (std::size_t t = 0u; t < num_tiles; ++t) {
        const double f = tile_factor(t);
        if (!all_same_scale && tiles[t].used_scale != global_scale) ++rescaled;
        if (t < kStackCap) stack_factors[t] = f;
        total_sum += static_cast<double>(tiles[t].sum_exp) * f;
    }

    const float total_sum_f32 = static_cast<float>(total_sum);
    if (!(total_sum > 0.0) || !std::isfinite(total_sum) || !std::isfinite(total_sum_f32) || !(total_sum_f32 > 0.0f)) {
        return fail_zero();
    }

    const double inv_total = 1.0 / total_sum;
    for (std::size_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        if (all_same_scale) {
            for (std::size_t t = 0u; t < num_tiles; ++t) {
                acc += static_cast<double>(tiles[t].weighted_v[d]);
            }
        } else {
            for (std::size_t t = 0u; t < num_tiles; ++t) {
                const double f = (t < kStackCap) ? stack_factors[t] : tile_factor(t);
                acc += static_cast<double>(tiles[t].weighted_v[d]) * f;
            }
        }
        const float out_val = static_cast<float>(acc * inv_total);
        if (!std::isfinite(out_val)) return fail_zero();
        out_v[d] = out_val;
    }

    res.valid = true;
    res.sync_free_merge = all_same_scale;
    res.rescaled_tiles = rescaled;
    res.global_scale = global_scale;
    res.total_sum_exp = total_sum_f32;
    return res;
}

// ---------------------------------------------------------------------------
// Part 2: Double-Buffered FlatGEMM Small-M (M <= 8) Tile & Workgroup Planner
// ---------------------------------------------------------------------------

struct UnifiedMaxFlatGemmRequest {
    UnifiedMaxFlatGpuArch arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    UnifiedMaxFlatLayerKind layer_kind = UnifiedMaxFlatLayerKind::GqaDecodeAttention;
    UnifiedMaxFlatDType input_dtype = UnifiedMaxFlatDType::Fp16;
    std::uint32_t m = 1u;
    std::uint32_t n = 4096u;
    std::uint32_t k = 4096u;
    std::uint64_t ssd_spill_bytes = 0u;
    bool hc_q8_requested = false;
    bool kv_fp8_requested = false;
    bool respect_env_toggle = true;
};

struct UnifiedMaxFlatGemmPlan {
    UnifiedMaxFlatGpuArch arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    UnifiedMaxFlatLayerKind layer_kind = UnifiedMaxFlatLayerKind::GqaDecodeAttention;
    UnifiedMaxFlatDispatchPath dispatch_path = UnifiedMaxFlatDispatchPath::BypassEnvDisabled;
    UnifiedMaxFlatGuardrailStatus guardrails{};
    UnifiedMaxFlatGpuSpec gpu_spec{};

    bool valid = false;
    bool env_enabled = false;
    bool use_flatgemm = false;
    bool use_unified_max_softmax = false;
    bool gdn_bypassed = false;
    bool double_buffered = false;

    std::uint32_t m = 0u;
    std::uint32_t n = 0u;
    std::uint32_t k = 0u;

    std::uint32_t tile_m = 0u;
    std::uint32_t tile_n = 0u;
    std::uint32_t tile_k = 0u;
    std::uint32_t buffer_stages = 1u;

    std::uint32_t threads_per_block = 0u;
    std::uint32_t waves_or_warps_per_block = 0u;
    std::uint32_t grid_x = 0u;
    std::uint32_t grid_y = 0u;
    std::uint32_t grid_z = 0u;

    // Wave s11p76: gfx1101 TensileLite/Origami LDS padding, WGP occupancy & Navi 32 WGM hints.
    std::uint32_t w5_lds_pad_elems = 0u;
    std::uint32_t w5_tile_lds_bytes = 0u;
    std::uint32_t w5_max_wgs_per_wgp = 0u;
    std::uint32_t w5_wgm = 0u;
    std::uint32_t split_k = 1u;

    std::uint32_t shared_mem_bytes = 0u;
    std::uint32_t shared_mem_cap_bytes = 0u;
    std::uint32_t max_blocks_per_cu_by_smem = 0u;
    float cu_or_sm_occupancy_ratio = 0.0f;

    const char* kernel_variant = "";
};

inline UnifiedMaxFlatGemmPlan unified_max_flat_plan_gemm(
    const UnifiedMaxFlatGemmRequest& req) noexcept {
    constexpr std::uint32_t kDoubleBufferStages = 2u;
    constexpr std::uint32_t kMaxSplitK = 16u;

    UnifiedMaxFlatGemmPlan plan{};
    plan.arch = req.arch;
    plan.layer_kind = req.layer_kind;
    plan.gpu_spec = unified_max_flat_gpu_spec(req.arch);
    plan.shared_mem_cap_bytes = plan.gpu_spec.shared_mem_cap_bytes;
    plan.m = req.m;
    plan.n = req.n;
    plan.k = req.k;
    plan.env_enabled = unified_max_flatgemm_enabled();
    plan.guardrails = unified_max_flat_evaluate_guardrails(
        req.layer_kind, req.input_dtype, req.ssd_spill_bytes,
        req.hc_q8_requested, req.kv_fp8_requested);

    auto reject = [&](UnifiedMaxFlatDispatchPath path, const char* variant, bool valid = false) noexcept {
        plan.dispatch_path = path;
        plan.valid = valid;
        plan.kernel_variant = variant;
        return plan;
    };

    if (!unified_max_flat_arch_is_valid(req.arch) ||
        !unified_max_flat_layer_kind_is_valid(req.layer_kind) ||
        !unified_max_flat_dtype_is_valid(req.input_dtype)) {
        return reject(UnifiedMaxFlatDispatchPath::InvalidConfig, "invalid_config_enum");
    }
    if (req.m == 0u || req.n == 0u || req.k == 0u) {
        return reject(UnifiedMaxFlatDispatchPath::InvalidDimensions, "invalid_dimensions");
    }
    if (!plan.guardrails.hc_q8_zero_ok) {
        return reject(UnifiedMaxFlatDispatchPath::BlockedHcQ8Policy, "blocked_hc_q8_policy");
    }
    if (!plan.guardrails.kv_fp8_zero_ok) {
        return reject(UnifiedMaxFlatDispatchPath::BlockedKvFp8Policy, "blocked_kv_fp8_policy");
    }
    if (!plan.guardrails.zero_ssd_pass) {
        return reject(UnifiedMaxFlatDispatchPath::BlockedSsdSpillPolicy, "blocked_ssd_spill_policy");
    }
    if (plan.guardrails.gdn_linear_only_bypass) {
        plan.gdn_bypassed = true;
        return reject(UnifiedMaxFlatDispatchPath::BypassGdnLinearOnly, "gdn_linear_only_bypass", true);
    }
    if (req.respect_env_toggle && !plan.env_enabled) {
        return reject(UnifiedMaxFlatDispatchPath::BypassEnvDisabled, "env_disabled_default_off", true);
    }

    const std::uint32_t elem_bytes = unified_max_flat_dtype_bytes(req.input_dtype);
    const std::uint32_t wave_size = plan.gpu_spec.wave_or_warp_size;
    const std::uint32_t smem_cap = plan.gpu_spec.shared_mem_cap_bytes;
    const bool is_attention =
        req.layer_kind == UnifiedMaxFlatLayerKind::StandardAttention ||
        req.layer_kind == UnifiedMaxFlatLayerKind::GqaDecodeAttention;

    auto compute_dbuf_smem = [elem_bytes](std::uint32_t tm, std::uint32_t tn, std::uint32_t tk,
                                          std::uint32_t stages) noexcept -> std::uint32_t {
        const std::uint32_t a_stage = unified_max_flat_detail::align_up_u32(tm * (tk + 8u) * elem_bytes, 128u);
        const std::uint32_t b_stage = unified_max_flat_detail::align_up_u32(tk * (tn + 8u) * elem_bytes, 128u);
        return stages * (a_stage + b_stage);
    };

    plan.use_unified_max_softmax = is_attention;
    plan.double_buffered = true;
    plan.buffer_stages = kDoubleBufferStages;

    if (req.m <= kUnifiedMaxFlatSmallMMax) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered;
        plan.use_flatgemm = true;
        plan.tile_m = unified_max_flat_detail::round_up_small_m(req.m);
        if (req.arch == UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt) {
            plan.tile_n = (req.n >= 128u) ? 128u : ((req.n >= 64u) ? 64u : 32u);
            plan.tile_k = (req.k >= 64u) ? 64u : 32u;
            plan.threads_per_block = (req.n >= 128u) ? 256u : 128u;
            plan.kernel_variant = "hip_gfx1101_wave32_flatgemm_dbuf";
        } else {
            plan.tile_n = (req.n >= 64u) ? 64u : 32u;
            plan.tile_k = (req.k >= 64u) ? 64u : 32u;
            plan.threads_per_block = (req.n >= 64u) ? 128u : 64u;
            plan.kernel_variant = "cuda_sm86_warp32_flatgemm_dbuf";
        }

        std::uint32_t smem = compute_dbuf_smem(plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        while (smem > smem_cap && (plan.tile_n > 32u || plan.tile_k > 16u)) {
            if (plan.tile_n > 32u) plan.tile_n /= 2u;
            else plan.tile_k /= 2u;
            smem = compute_dbuf_smem(plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        }
        plan.shared_mem_bytes = smem;
        plan.grid_x = unified_max_flat_detail::ceil_div_u32(req.n, plan.tile_n);
        plan.grid_y = unified_max_flat_detail::ceil_div_u32(req.m, plan.tile_m);

        const std::uint64_t base_blocks =
            static_cast<std::uint64_t>(plan.grid_x) * static_cast<std::uint64_t>(plan.grid_y);
        const std::uint32_t target_blocks = plan.gpu_spec.compute_units_or_sms * 2u;
        const std::uint32_t min_k_per_split = plan.tile_k * plan.buffer_stages;
        if (base_blocks > 0u && base_blocks < static_cast<std::uint64_t>(target_blocks) &&
            req.k >= min_k_per_split * 2u) {
            const std::uint32_t max_k_splits = (std::min)(kMaxSplitK, req.k / min_k_per_split);
            const std::uint32_t desired = unified_max_flat_detail::ceil_div_u32(
                target_blocks, static_cast<std::uint32_t>(base_blocks));
            plan.split_k = (std::max)(1u, (std::min)(desired, (std::max)(1u, max_k_splits)));
        } else {
            plan.split_k = 1u;
        }
    } else {
        plan.use_flatgemm = false;
        plan.tile_m = (req.m >= 32u) ? 32u : 16u;
        plan.tile_n = (req.n >= 64u) ? 64u : 16u;
        plan.tile_k = 16u;
        plan.threads_per_block = 128u;
        if (req.arch == UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt) {
            plan.dispatch_path = UnifiedMaxFlatDispatchPath::WmmaRdna3Fallback;
            plan.kernel_variant = "hip_gfx1101_wmma_16x16x16_fallback";
        } else {
            plan.dispatch_path = UnifiedMaxFlatDispatchPath::TensorCoreSm86Fallback;
            plan.kernel_variant = "cuda_sm86_tensorcore_m16n8k16_fallback";
        }

        std::uint32_t smem = compute_dbuf_smem(plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        while (smem > smem_cap && plan.tile_n > 16u) {
            plan.tile_n /= 2u;
            smem = compute_dbuf_smem(plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        }
        plan.shared_mem_bytes = smem;
        plan.grid_x = unified_max_flat_detail::ceil_div_u32(req.n, plan.tile_n);
        plan.grid_y = unified_max_flat_detail::ceil_div_u32(req.m, plan.tile_m);
        plan.split_k = 1u;
    }

    plan.waves_or_warps_per_block = plan.threads_per_block / wave_size;
    plan.grid_z = plan.split_k;
    plan.max_blocks_per_cu_by_smem = (plan.shared_mem_bytes > 0u) ? (smem_cap / plan.shared_mem_bytes) : 0u;
    const std::uint64_t total_blocks =
        static_cast<std::uint64_t>(plan.grid_x) *
        static_cast<std::uint64_t>(plan.grid_y) *
        static_cast<std::uint64_t>(plan.grid_z);
    plan.cu_or_sm_occupancy_ratio = (std::min)(
        1.0f, static_cast<float>(total_blocks) / static_cast<float>(plan.gpu_spec.compute_units_or_sms));
    plan.valid = (plan.shared_mem_bytes <= smem_cap) &&
                 (plan.threads_per_block % wave_size == 0u) &&
                 (plan.grid_x > 0u && plan.grid_y > 0u && plan.grid_z > 0u);
    if (plan.arch == UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt && plan.tile_m > 0u && plan.tile_n > 0u && plan.tile_k > 0u) {
        namespace w5 = ::strata::gfx1101::ext_wave5;
        const std::uint32_t elem_bytes = (req.input_dtype == UnifiedMaxFlatDType::Fp32) ? 4u : 2u;
        plan.w5_lds_pad_elems = w5::recommended_lds_pad_elems(elem_bytes);
        plan.w5_tile_lds_bytes = w5::align_lds_tensile_gfx11(w5::gemm_tile_lds_bytes(
            plan.tile_m, plan.tile_n, plan.tile_k, elem_bytes, plan.w5_lds_pad_elems));
        const std::uint32_t wg_threads = (plan.threads_per_block > 0u) ? plan.threads_per_block : 128u;
        plan.w5_max_wgs_per_wgp = w5::max_wgs_per_wgp_gfx1101(
            wg_threads, plan.w5_tile_lds_bytes, w5::kTargetMaxVgpr);
        plan.w5_wgm = w5::select_wgm_navi32(plan.grid_x, plan.grid_y);
    }
    return plan;
}

}  // namespace strata::core
