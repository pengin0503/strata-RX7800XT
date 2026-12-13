// SPDX-License-Identifier: MIT
// engine/include/strata/core/unified_max_flatgemm_planner.hpp
//
// Pack 25 Lane 5 — SOTA Inference Import (Wave 7-3):
// Unified Max-Shift Softmax & FlatGEMM Small-M Dispatcher (FlashDecoding++ style)
//
// Header-only C++20 implementation in namespace strata::core.
//
// Key Capabilities:
//   1. Dynamic runtime env toggle STRATA_UNIFIED_MAX_FLATGEMM via
//      unified_max_flatgemm_enabled() (default OFF; NEVER static-const cached).
//   2. Synchronized-free Unified Max-Shift Softmax reference math
//      (unified_max_softmax_f32) with dynamic fallback rescaling whenever the
//      actual maximum exceeds unified_max_scale (or underflow/overflow occurs),
//      matching exact softmax within <1e-5 with full NaN/Inf/subnormal guards,
//      plus asynchronous split-K partial tile merge (unified_max_flat_merge_partials_f32).
//   3. Double-buffered FlatGEMM small-M (M <= 8) tile & workgroup planner for:
//        - AMD RX 7800 XT (gfx1101: Wave32, 60 CUs, 64 KiB LDS)
//        - NVIDIA RTX 3060 (sm_86: Warp32, 28 SMs, 48 KiB default shared mem)
//      with clean fallback to WMMA (gfx1101) / TensorCore MMA (sm_86) when M > 8.
//   4. Hard Safety & Policy Invariants:
//        - STRATA_HC_Q8=0 enforcement
//        - STRATA_KV_FP8=0 enforcement (env + dtype rejection)
//        - 0-SSD PASS enforcement (zero SSD spill bytes)
//        - GDN Linear-Only bypass (skips softmax & FlatGEMM attention cleanly)
//   5. ODR Hygiene:
//        - Every public constant, enum, and struct uses unique
//          kUnifiedMaxFlat* / UnifiedMaxFlat* naming.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Public Constants (ODR-safe kUnifiedMaxFlat* prefix)
// ---------------------------------------------------------------------------

inline constexpr const char* kUnifiedMaxFlatEnvVar = "STRATA_UNIFIED_MAX_FLATGEMM";
inline constexpr const char* kUnifiedMaxFlatHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kUnifiedMaxFlatKvFp8EnvVar = "STRATA_KV_FP8";

inline constexpr std::uint32_t kUnifiedMaxFlatSmallMMax = 8u;
inline constexpr std::uint32_t kUnifiedMaxFlatDoubleBufferStages = 2u;
inline constexpr std::uint32_t kUnifiedMaxFlatMaxSplitK = 16u;

inline constexpr float kUnifiedMaxFlatDefaultScale = 16.0f;
inline constexpr float kUnifiedMaxFlatMaxUnderflowGap = 60.0f;
inline constexpr float kUnifiedMaxFlatMaxExpNegArg = -87.0f;
inline constexpr float kUnifiedMaxFlatMinNormalSum = 1e-30f;
inline constexpr float kUnifiedMaxFlatSoftmaxTolerance = 1e-5f;

// RX 7800 XT (gfx1101) hardware constants
inline constexpr std::uint32_t kUnifiedMaxFlatRx7800XtWaveSize = 32u;
inline constexpr std::uint32_t kUnifiedMaxFlatRx7800XtCUs = 60u;
inline constexpr std::uint32_t kUnifiedMaxFlatRx7800XtLdsBytes = 65536u;       // 64 KiB LDS
inline constexpr std::uint64_t kUnifiedMaxFlatRx7800XtVramBytes = 16ULL << 30; // 16 GiB

// RTX 3060 (sm_86) hardware constants
inline constexpr std::uint32_t kUnifiedMaxFlatRtx3060WarpSize = 32u;
inline constexpr std::uint32_t kUnifiedMaxFlatRtx3060SMs = 28u;
inline constexpr std::uint32_t kUnifiedMaxFlatRtx3060SharedMemBytes = 49152u;  // 48 KiB default
inline constexpr std::uint64_t kUnifiedMaxFlatRtx3060VramBytes = 12ULL << 30;  // 12 GiB

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

namespace unified_max_flat_detail {

// Strict opt-in: ONLY exact "1" enables.
inline bool env_exact_one(const char* name) noexcept {
    const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

// Strict zero-invariant: unset, empty, "0", "false", "off", or "no" are safe (disabled).
inline bool env_is_zero_or_unset(const char* name) noexcept {
    const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
    return raw == nullptr || raw[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (b == 0u || a == 0u) {
        return 0u;
    }
    return 1u + ((a - 1u) / b);
}

inline constexpr std::uint32_t align_up_u32(std::uint32_t v, std::uint32_t align) noexcept {
    if (align == 0u) {
        return v;
    }
    const std::uint64_t v64 = static_cast<std::uint64_t>(v);
    const std::uint64_t a64 = static_cast<std::uint64_t>(align);
    const std::uint64_t aligned = ((v64 + a64 - 1ULL) / a64) * a64;
    const std::uint64_t hi = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(aligned > hi ? hi : aligned);
}

inline constexpr std::uint32_t round_up_small_m(std::uint32_t m) noexcept {
    if (m <= 1u) return 1u;
    if (m <= 2u) return 2u;
    if (m <= 4u) return 4u;
    return 8u;
}

}  // namespace unified_max_flat_detail

// ---------------------------------------------------------------------------
// Dynamic Runtime Env Toggles (NEVER static-const cached)
// ---------------------------------------------------------------------------

// Primary dynamic runtime toggle: reads STRATA_UNIFIED_MAX_FLATGEMM on every call.
// Default OFF; ONLY exact "1" enables.
inline bool unified_max_flatgemm_enabled() noexcept {
    return unified_max_flat_detail::env_exact_one(kUnifiedMaxFlatEnvVar);
}

// Returns true iff STRATA_HC_Q8 is unset or explicitly 0/off/false/no.
inline bool unified_max_flat_hc_q8_zero_ok() noexcept {
    return unified_max_flat_detail::env_is_zero_or_unset(kUnifiedMaxFlatHcQ8EnvVar);
}

// Returns true iff STRATA_KV_FP8 is unset or explicitly 0/off/false/no.
inline bool unified_max_flat_kv_fp8_zero_ok() noexcept {
    return unified_max_flat_detail::env_is_zero_or_unset(kUnifiedMaxFlatKvFp8EnvVar);
}

// ---------------------------------------------------------------------------
// Public Enums (ODR-safe UnifiedMaxFlat* prefix)
// ---------------------------------------------------------------------------

enum class UnifiedMaxFlatGpuArch : std::uint8_t {
    Gfx1101Rx7800Xt = 0, // AMD RX 7800 XT (RDNA 3, Wave32, 60 CUs, 64 KiB LDS)
    Sm86Rtx3060 = 1      // NVIDIA RTX 3060 (Ampere, Warp32, 28 SMs, 48 KiB default shared mem)
};

enum class UnifiedMaxFlatLayerKind : std::uint8_t {
    StandardAttention = 0,
    GqaDecodeAttention = 1,
    DenseMlpProjection = 2,
    GdnLinearOnly = 3    // Gated DeltaNet Linear-Only layer -> MUST bypass softmax & FlatGEMM
};

enum class UnifiedMaxFlatDType : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Fp32 = 2,
    Int8WeightOnly = 3,
    Int4WeightOnly = 4,
    Fp8E4M3Forbidden = 5, // Strictly rejected by STRATA_KV_FP8=0 invariant
    Fp8E5M2Forbidden = 6  // Strictly rejected by STRATA_KV_FP8=0 invariant
};

enum class UnifiedMaxFlatSoftmaxStatus : std::uint8_t {
    OkSyncFree = 0,               // Fast path: actual_max <= unified_max_scale, no rescaling needed
    MaxExceededRescaled = 1,      // actual_max > unified_max_scale (or invalid scale); dynamic rescale applied
    UnderflowRescaled = 2,        // unified_max_scale - actual_max > gap; dynamic rescale prevented underflow
    PosInfTieHandled = 3,         // One or more +Inf logits -> uniform 1/k across +Inf lanes
    AllNegInfUniformFallback = 4, // All logits -Inf -> safe uniform 1/n fallback
    NaNDetected = 5,              // NaN logit detected -> output zeroed, valid=false
    EmptyOrNullInput = 6,         // Null pointer or n == 0
    BypassedGdnLinearOnly = 7,    // GDN Linear-Only layer bypass (softmax not applicable)
    InvalidLayerKind = 8          // Unrecognized layer_kind enum (fail-closed)
};

enum class UnifiedMaxFlatDispatchPath : std::uint8_t {
    FlatGemmDoubleBuffered = 0,   // Active small-M (1 <= M <= 8) double-buffered FlatGEMM
    WmmaRdna3Fallback = 1,        // M > 8 fallback on RX 7800 XT (gfx1101 WMMA 16x16x16)
    TensorCoreSm86Fallback = 2,   // M > 8 fallback on RTX 3060 (sm_86 TensorCore mma.m16n8k16)
    BypassEnvDisabled = 3,        // STRATA_UNIFIED_MAX_FLATGEMM != "1"
    BypassGdnLinearOnly = 4,      // GDN Linear-Only bypass
    BlockedHcQ8Policy = 5,        // Violated STRATA_HC_Q8=0 invariant
    BlockedKvFp8Policy = 6,       // Violated STRATA_KV_FP8=0 invariant
    BlockedSsdSpillPolicy = 7,    // Violated 0-SSD PASS invariant
    InvalidDimensions = 8,        // M == 0 || N == 0 || K == 0
    InvalidConfig = 9             // Unrecognized arch / layer_kind / dtype enum (fail-closed)
};

inline constexpr bool unified_max_flat_arch_is_valid(UnifiedMaxFlatGpuArch arch) noexcept {
    return arch == UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt ||
           arch == UnifiedMaxFlatGpuArch::Sm86Rtx3060;
}

inline constexpr bool unified_max_flat_layer_kind_is_valid(
    UnifiedMaxFlatLayerKind kind) noexcept {
    return kind == UnifiedMaxFlatLayerKind::StandardAttention ||
           kind == UnifiedMaxFlatLayerKind::GqaDecodeAttention ||
           kind == UnifiedMaxFlatLayerKind::DenseMlpProjection ||
           kind == UnifiedMaxFlatLayerKind::GdnLinearOnly;
}

inline constexpr bool unified_max_flat_dtype_is_valid(UnifiedMaxFlatDType dtype) noexcept {
    return dtype == UnifiedMaxFlatDType::Fp16 ||
           dtype == UnifiedMaxFlatDType::Bf16 ||
           dtype == UnifiedMaxFlatDType::Fp32 ||
           dtype == UnifiedMaxFlatDType::Int8WeightOnly ||
           dtype == UnifiedMaxFlatDType::Int4WeightOnly ||
           dtype == UnifiedMaxFlatDType::Fp8E4M3Forbidden ||
           dtype == UnifiedMaxFlatDType::Fp8E5M2Forbidden;
}

inline const char* unified_max_flat_softmax_status_name(
    UnifiedMaxFlatSoftmaxStatus status) noexcept {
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

inline const char* unified_max_flat_dispatch_path_name(
    UnifiedMaxFlatDispatchPath path) noexcept {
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
        case UnifiedMaxFlatDType::Bf16:
            return 2u;
        case UnifiedMaxFlatDType::Fp32:
            return 4u;
        case UnifiedMaxFlatDType::Int8WeightOnly:
        case UnifiedMaxFlatDType::Int4WeightOnly:
            return 1u; // Dequantized / packed staging byte granularity
        case UnifiedMaxFlatDType::Fp8E4M3Forbidden:
        case UnifiedMaxFlatDType::Fp8E5M2Forbidden:
            return 1u;
    }
    return 2u;
}

// ---------------------------------------------------------------------------
// Hardware Spec & Guardrails
// ---------------------------------------------------------------------------

struct UnifiedMaxFlatGpuSpec {
    UnifiedMaxFlatGpuArch arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    const char* arch_name = "gfx1101";
    const char* device_name = "AMD Radeon RX 7800 XT";
    std::uint32_t wave_or_warp_size = kUnifiedMaxFlatRx7800XtWaveSize;
    std::uint32_t compute_units_or_sms = kUnifiedMaxFlatRx7800XtCUs;
    std::uint32_t shared_mem_cap_bytes = kUnifiedMaxFlatRx7800XtLdsBytes;
    std::uint64_t vram_bytes = kUnifiedMaxFlatRx7800XtVramBytes;
};

inline constexpr UnifiedMaxFlatGpuSpec unified_max_flat_gpu_spec(
    UnifiedMaxFlatGpuArch arch) noexcept {
    if (arch == UnifiedMaxFlatGpuArch::Sm86Rtx3060) {
        return UnifiedMaxFlatGpuSpec{
            UnifiedMaxFlatGpuArch::Sm86Rtx3060,
            "sm_86",
            "NVIDIA GeForce RTX 3060",
            kUnifiedMaxFlatRtx3060WarpSize,
            kUnifiedMaxFlatRtx3060SMs,
            kUnifiedMaxFlatRtx3060SharedMemBytes,
            kUnifiedMaxFlatRtx3060VramBytes,
        };
    }
    return UnifiedMaxFlatGpuSpec{
        UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt,
        "gfx1101",
        "AMD Radeon RX 7800 XT",
        kUnifiedMaxFlatRx7800XtWaveSize,
        kUnifiedMaxFlatRx7800XtCUs,
        kUnifiedMaxFlatRx7800XtLdsBytes,
        kUnifiedMaxFlatRx7800XtVramBytes,
    };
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
    UnifiedMaxFlatGuardrailStatus status{};
    status.hc_q8_zero_ok = unified_max_flat_hc_q8_zero_ok() && !hc_q8_requested;
    status.kv_fp8_zero_ok = unified_max_flat_kv_fp8_zero_ok() &&
                            !kv_fp8_requested &&
                            !unified_max_flat_dtype_is_fp8(input_dtype);
    status.zero_ssd_pass = (ssd_spill_bytes == 0u);
    status.gdn_linear_only_bypass = (layer_kind == UnifiedMaxFlatLayerKind::GdnLinearOnly);
    return status;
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

// Synchronized-free Unified Max-Shift Softmax reference implementation.
//
// Fast path:
//   Uses unified_max_scale directly without waiting for a global max reduction
//   pass, computing w_i = exp(x_i - unified_max_scale) in one pass while tracking
//   actual_max.
//
// Dynamic fallback rescaling:
//   If actual_max > unified_max_scale, or if unified_max_scale is non-finite,
//   or if (unified_max_scale - actual_max) > kUnifiedMaxFlatMaxUnderflowGap
//   (risking subnormal/zero underflow), dynamically rescales using actual_max so
//   probs_out matches exact softmax within < 1e-5.
inline UnifiedMaxFlatSoftmaxResult unified_max_softmax_f32(
    const float* logits,
    float* probs_out,
    std::size_t n,
    float unified_max_scale = kUnifiedMaxFlatDefaultScale) noexcept {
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

    // Single-pass scan + speculative sync-free exp(x_i - unified_max_scale).
    // When in_place (logits == probs_out), defer writes until the path is confirmed
    // so +Inf tie handling and fallback rescaling never read overwritten logits.
    for (std::size_t i = 0u; i < n; ++i) {
        const float x = logits[i];
        if (std::isnan(x)) {
            has_nan = true;
            if (!in_place) {
                probs_out[i] = 0.0f;
            }
            continue;
        }
        if (std::isinf(x)) {
            if (x > 0.0f) {
                ++pos_inf_count;
                actual_max = x;
            }
            if (!in_place) {
                probs_out[i] = 0.0f;
            }
            continue;
        }

        ++finite_count;
        if (std::fpclassify(x) == FP_SUBNORMAL) {
            ++subnormal_count;
        }
        if (x > actual_max) {
            actual_max = x;
        }

        if (scale_finite && !has_nan && pos_inf_count == 0u) {
            const float shifted = x - unified_max_scale;
            if (shifted <= 0.0f) {
                const float w = (shifted >= kUnifiedMaxFlatMaxExpNegArg)
                                    ? std::exp(shifted)
                                    : 0.0f;
                if (!in_place) {
                    probs_out[i] = w;
                }
                sum_fast += static_cast<double>(w);
            } else if (!in_place) {
                // actual_max > unified_max_scale will trigger dynamic fallback rescale below.
                probs_out[i] = 0.0f;
            }
        } else if (!in_place) {
            probs_out[i] = 0.0f;
        }
    }

    res.subnormal_inputs = subnormal_count;
    res.pos_inf_count = pos_inf_count;
    res.actual_max = actual_max;

    // Guard 1: NaN input -> zero output and mark invalid.
    if (has_nan) {
        for (std::size_t i = 0u; i < n; ++i) {
            probs_out[i] = 0.0f;
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::NaNDetected;
        res.valid = false;
        res.sync_free_fast_path = false;
        res.used_fallback_rescale = false;
        return res;
    }

    // Guard 2: +Inf tie handling -> exact limit 1/k on +Inf lanes, 0 elsewhere.
    if (pos_inf_count > 0u) {
        const float tie_prob = 1.0f / static_cast<float>(pos_inf_count);
        for (std::size_t i = 0u; i < n; ++i) {
            probs_out[i] = (std::isinf(logits[i]) && logits[i] > 0.0f) ? tie_prob : 0.0f;
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::PosInfTieHandled;
        res.valid = true;
        res.sync_free_fast_path = false;
        res.used_fallback_rescale = true;
        res.effective_shift = std::numeric_limits<float>::infinity();
        res.sum_exp = static_cast<float>(pos_inf_count);
        return res;
    }

    // Guard 3: All -Inf inputs -> safe uniform fallback 1/n.
    if (finite_count == 0u) {
        const float uniform_prob = 1.0f / static_cast<float>(n);
        for (std::size_t i = 0u; i < n; ++i) {
            probs_out[i] = uniform_prob;
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::AllNegInfUniformFallback;
        res.valid = true;
        res.sync_free_fast_path = false;
        res.used_fallback_rescale = true;
        res.effective_shift = -std::numeric_limits<float>::infinity();
        res.sum_exp = 0.0f;
        return res;
    }

    // Check if sync-free fast path succeeded without overflow or underflow risk.
    const bool exceeded_scale = (!scale_finite) || (actual_max > unified_max_scale);
    const double scale_gap =
        scale_finite ? (static_cast<double>(unified_max_scale) - static_cast<double>(actual_max))
                     : 0.0;
    const bool underflow_risk =
        (!exceeded_scale) &&
        ((scale_gap > static_cast<double>(kUnifiedMaxFlatMaxUnderflowGap)) ||
         !std::isfinite(sum_fast) ||
         (sum_fast <= static_cast<double>(kUnifiedMaxFlatMinNormalSum)));

    if (!exceeded_scale && !underflow_risk) {
        const double inv_sum = 1.0 / sum_fast;
        if (in_place) {
            for (std::size_t i = 0u; i < n; ++i) {
                const float x = logits[i];
                if (std::isinf(x) && x < 0.0f) {
                    probs_out[i] = 0.0f;
                } else {
                    const float shifted = x - unified_max_scale;
                    const float w = (shifted >= kUnifiedMaxFlatMaxExpNegArg)
                                        ? std::exp(shifted)
                                        : 0.0f;
                    probs_out[i] = static_cast<float>(static_cast<double>(w) * inv_sum);
                }
            }
        } else {
            for (std::size_t i = 0u; i < n; ++i) {
                probs_out[i] = static_cast<float>(static_cast<double>(probs_out[i]) * inv_sum);
            }
        }
        res.status = UnifiedMaxFlatSoftmaxStatus::OkSyncFree;
        res.valid = true;
        res.sync_free_fast_path = true;
        res.used_fallback_rescale = false;
        res.effective_shift = unified_max_scale;
        res.sum_exp = static_cast<float>(sum_fast);
        return res;
    }

    // Dynamic fallback rescaling using actual_max (guarantees < 1e-5 vs exact softmax).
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

    res.status = exceeded_scale
                     ? UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled
                     : UnifiedMaxFlatSoftmaxStatus::UnderflowRescaled;
    res.valid = true;
    res.sync_free_fast_path = false;
    res.used_fallback_rescale = true;
    res.effective_shift = actual_max;
    res.sum_exp = static_cast<float>(sum_exact);
    return res;
}

// Layer-aware wrapper enforcing GDN Linear-Only bypass.
inline UnifiedMaxFlatSoftmaxResult unified_max_flat_softmax_for_layer_f32(
    UnifiedMaxFlatLayerKind layer_kind,
    const float* logits,
    float* probs_out,
    std::size_t n,
    float unified_max_scale = kUnifiedMaxFlatDefaultScale) noexcept {
    if (!unified_max_flat_layer_kind_is_valid(layer_kind)) {
        if (probs_out != nullptr) {
            for (std::size_t i = 0u; i < n; ++i) {
                probs_out[i] = 0.0f;
            }
        }
        UnifiedMaxFlatSoftmaxResult res{};
        res.status = UnifiedMaxFlatSoftmaxStatus::InvalidLayerKind;
        res.valid = false;
        res.unified_max_scale = unified_max_scale;
        return res;
    }
    if (layer_kind == UnifiedMaxFlatLayerKind::GdnLinearOnly) {
        UnifiedMaxFlatSoftmaxResult res{};
        res.status = UnifiedMaxFlatSoftmaxStatus::BypassedGdnLinearOnly;
        res.valid = true;
        res.sync_free_fast_path = false;
        res.used_fallback_rescale = false;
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

// Merges split-K partial tiles asynchronously.
// When all tiles share the same used_scale and sum_exp is finite/normal, performs
// zero-rescale summation (sync_free_merge = true). Otherwise dynamically rescales
// each tile by exp(tile.used_scale - global_scale).
inline UnifiedMaxFlatPartialMergeResult unified_max_flat_merge_partials_f32(
    const UnifiedMaxFlatPartialTile* tiles,
    std::size_t num_tiles,
    float* out_v,
    std::size_t head_dim) noexcept {
    UnifiedMaxFlatPartialMergeResult res{};
    if (tiles == nullptr || out_v == nullptr || num_tiles == 0u || head_dim == 0u) {
        return res;
    }

    auto zero_out = [out_v, head_dim]() noexcept {
        for (std::size_t d = 0u; d < head_dim; ++d) {
            out_v[d] = 0.0f;
        }
    };

    float global_scale = -std::numeric_limits<float>::infinity();
    bool all_same_scale = true;
    const float first_scale = tiles[0].used_scale;

    for (std::size_t t = 0u; t < num_tiles; ++t) {
        if (tiles[t].weighted_v.size() < head_dim ||
            !std::isfinite(tiles[t].used_scale) ||
            !std::isfinite(tiles[t].sum_exp) ||
            tiles[t].sum_exp < 0.0f) {
            zero_out();
            return res;
        }
        for (std::size_t d = 0u; d < head_dim; ++d) {
            if (!std::isfinite(tiles[t].weighted_v[d])) {
                zero_out();
                return res;
            }
        }
        if (tiles[t].used_scale != first_scale) {
            all_same_scale = false;
        }
        if (tiles[t].used_scale > global_scale) {
            global_scale = tiles[t].used_scale;
        }
    }

    double total_sum = 0.0;
    std::size_t rescaled = 0u;
    for (std::size_t t = 0u; t < num_tiles; ++t) {
        double factor = 1.0;
        if (!all_same_scale && tiles[t].used_scale != global_scale) {
            const double diff =
                static_cast<double>(tiles[t].used_scale) - static_cast<double>(global_scale);
            factor = (diff < -700.0) ? 0.0 : std::exp(diff);
            ++rescaled;
        }
        total_sum += static_cast<double>(tiles[t].sum_exp) * factor;
    }

    const float total_sum_f32 = static_cast<float>(total_sum);
    if (!(total_sum > 0.0) || !std::isfinite(total_sum) || !std::isfinite(total_sum_f32)) {
        zero_out();
        res.valid = false;
        return res;
    }

    // Zero-allocation per-dimension accumulation (strictly noexcept).
    const double inv_total = 1.0 / total_sum;
    for (std::size_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        for (std::size_t t = 0u; t < num_tiles; ++t) {
            double factor = 1.0;
            if (!all_same_scale && tiles[t].used_scale != global_scale) {
                const double diff =
                    static_cast<double>(tiles[t].used_scale) - static_cast<double>(global_scale);
                factor = (diff < -700.0) ? 0.0 : std::exp(diff);
            }
            acc += static_cast<double>(tiles[t].weighted_v[d]) * factor;
        }
        const float out_val = static_cast<float>(acc * inv_total);
        if (!std::isfinite(out_val)) {
            zero_out();
            res.valid = false;
            return res;
        }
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
    std::uint64_t ssd_spill_bytes = 0u; // Must be 0 for 0-SSD PASS
    bool hc_q8_requested = false;       // Must be false for STRATA_HC_Q8=0
    bool kv_fp8_requested = false;      // Must be false for STRATA_KV_FP8=0
    bool respect_env_toggle = true;     // Checks STRATA_UNIFIED_MAX_FLATGEMM dynamically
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
    std::uint32_t grid_z = 0u; // split-K factor
    std::uint32_t split_k = 1u;

    std::uint32_t shared_mem_bytes = 0u;
    std::uint32_t shared_mem_cap_bytes = 0u;
    std::uint32_t max_blocks_per_cu_by_smem = 0u;
    float cu_or_sm_occupancy_ratio = 0.0f;

    const char* kernel_variant = "";
};

inline UnifiedMaxFlatGemmPlan unified_max_flat_plan_gemm(
    const UnifiedMaxFlatGemmRequest& req) noexcept {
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

    // 0. Fail-closed validation of enum fields.
    if (!unified_max_flat_arch_is_valid(req.arch) ||
        !unified_max_flat_layer_kind_is_valid(req.layer_kind) ||
        !unified_max_flat_dtype_is_valid(req.input_dtype)) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::InvalidConfig;
        plan.valid = false;
        plan.kernel_variant = "invalid_config_enum";
        return plan;
    }

    // 1. Validate dimensions.
    if (req.m == 0u || req.n == 0u || req.k == 0u) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::InvalidDimensions;
        plan.valid = false;
        plan.kernel_variant = "invalid_dimensions";
        return plan;
    }

    // 2. Enforce hard safety invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS.
    if (!plan.guardrails.hc_q8_zero_ok) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::BlockedHcQ8Policy;
        plan.valid = false;
        plan.kernel_variant = "blocked_hc_q8_policy";
        return plan;
    }
    if (!plan.guardrails.kv_fp8_zero_ok) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::BlockedKvFp8Policy;
        plan.valid = false;
        plan.kernel_variant = "blocked_kv_fp8_policy";
        return plan;
    }
    if (!plan.guardrails.zero_ssd_pass) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::BlockedSsdSpillPolicy;
        plan.valid = false;
        plan.kernel_variant = "blocked_ssd_spill_policy";
        return plan;
    }

    // 3. Enforce GDN Linear-Only bypass.
    if (plan.guardrails.gdn_linear_only_bypass) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::BypassGdnLinearOnly;
        plan.valid = true;
        plan.gdn_bypassed = true;
        plan.use_flatgemm = false;
        plan.use_unified_max_softmax = false;
        plan.double_buffered = false;
        plan.kernel_variant = "gdn_linear_only_bypass";
        return plan;
    }

    // 4. Respect dynamic runtime toggle STRATA_UNIFIED_MAX_FLATGEMM (default OFF).
    if (req.respect_env_toggle && !plan.env_enabled) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::BypassEnvDisabled;
        plan.valid = true;
        plan.use_flatgemm = false;
        plan.use_unified_max_softmax = false;
        plan.double_buffered = false;
        plan.kernel_variant = "env_disabled_default_off";
        return plan;
    }

    const std::uint32_t elem_bytes = unified_max_flat_dtype_bytes(req.input_dtype);
    const std::uint32_t wave_size = plan.gpu_spec.wave_or_warp_size;
    const std::uint32_t smem_cap = plan.gpu_spec.shared_mem_cap_bytes;
    const bool is_attention =
        (req.layer_kind == UnifiedMaxFlatLayerKind::StandardAttention) ||
        (req.layer_kind == UnifiedMaxFlatLayerKind::GqaDecodeAttention);

    auto compute_double_buffered_smem =
        [elem_bytes](std::uint32_t tm, std::uint32_t tn, std::uint32_t tk,
                     std::uint32_t stages) noexcept -> std::uint32_t {
        // Bank-conflict padding (+8 elements per inner stride), 128-byte aligned per stage.
        const std::uint32_t a_stage =
            unified_max_flat_detail::align_up_u32(tm * (tk + 8u) * elem_bytes, 128u);
        const std::uint32_t b_stage =
            unified_max_flat_detail::align_up_u32(tk * (tn + 8u) * elem_bytes, 128u);
        return stages * (a_stage + b_stage);
    };

    // 5. Small-M (1 <= M <= 8) Double-Buffered FlatGEMM vs M > 8 WMMA/TensorCore fallback.
    if (req.m <= kUnifiedMaxFlatSmallMMax) {
        plan.dispatch_path = UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered;
        plan.use_flatgemm = true;
        plan.use_unified_max_softmax = is_attention;
        plan.double_buffered = true;
        plan.buffer_stages = kUnifiedMaxFlatDoubleBufferStages;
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

        // Enforce strict LDS / shared memory budget (target <= cap/2 for >=2 blocks/CU when possible).
        std::uint32_t smem = compute_double_buffered_smem(
            plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        while (smem > smem_cap && (plan.tile_n > 32u || plan.tile_k > 16u)) {
            if (plan.tile_n > 32u) {
                plan.tile_n /= 2u;
            } else if (plan.tile_k > 16u) {
                plan.tile_k /= 2u;
            }
            smem = compute_double_buffered_smem(
                plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        }
        plan.shared_mem_bytes = smem;

        plan.waves_or_warps_per_block = plan.threads_per_block / wave_size;
        plan.grid_x = unified_max_flat_detail::ceil_div_u32(req.n, plan.tile_n);
        plan.grid_y = unified_max_flat_detail::ceil_div_u32(req.m, plan.tile_m);

        // Split-K to saturate all 60 CUs (RX 7800 XT) or 28 SMs (RTX 3060).
        const std::uint64_t base_blocks =
            static_cast<std::uint64_t>(plan.grid_x) * static_cast<std::uint64_t>(plan.grid_y);
        const std::uint32_t target_blocks = plan.gpu_spec.compute_units_or_sms * 2u;
        const std::uint32_t min_k_per_split = plan.tile_k * plan.buffer_stages;
        if (base_blocks > 0u && base_blocks < static_cast<std::uint64_t>(target_blocks) &&
            req.k >= min_k_per_split * 2u) {
            const std::uint32_t max_k_splits =
                std::min(kUnifiedMaxFlatMaxSplitK, req.k / min_k_per_split);
            const std::uint32_t desired = unified_max_flat_detail::ceil_div_u32(
                target_blocks, static_cast<std::uint32_t>(base_blocks));
            plan.split_k = std::max(1u, std::min(desired, std::max(1u, max_k_splits)));
        } else {
            plan.split_k = 1u;
        }
        plan.grid_z = plan.split_k;
    } else {
        // Clean fallback to WMMA (gfx1101) / TensorCore MMA (sm_86) when M > 8.
        plan.use_flatgemm = false;
        plan.use_unified_max_softmax = is_attention;
        plan.double_buffered = true;
        plan.buffer_stages = kUnifiedMaxFlatDoubleBufferStages;
        plan.tile_m = (req.m >= 32u) ? 32u : 16u;
        plan.tile_n = (req.n >= 64u) ? 64u : 16u;
        plan.tile_k = 16u; // Native WMMA (16x16x16) / Ampere MMA (m16n8k16) K-step
        plan.threads_per_block = 128u; // 4 Wave32s / 4 Warp32s

        if (req.arch == UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt) {
            plan.dispatch_path = UnifiedMaxFlatDispatchPath::WmmaRdna3Fallback;
            plan.kernel_variant = "hip_gfx1101_wmma_16x16x16_fallback";
        } else {
            plan.dispatch_path = UnifiedMaxFlatDispatchPath::TensorCoreSm86Fallback;
            plan.kernel_variant = "cuda_sm86_tensorcore_m16n8k16_fallback";
        }

        std::uint32_t smem = compute_double_buffered_smem(
            plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        while (smem > smem_cap && plan.tile_n > 16u) {
            plan.tile_n /= 2u;
            smem = compute_double_buffered_smem(
                plan.tile_m, plan.tile_n, plan.tile_k, plan.buffer_stages);
        }
        plan.shared_mem_bytes = smem;
        plan.waves_or_warps_per_block = plan.threads_per_block / wave_size;
        plan.grid_x = unified_max_flat_detail::ceil_div_u32(req.n, plan.tile_n);
        plan.grid_y = unified_max_flat_detail::ceil_div_u32(req.m, plan.tile_m);
        plan.split_k = 1u;
        plan.grid_z = 1u;
    }

    plan.max_blocks_per_cu_by_smem =
        (plan.shared_mem_bytes > 0u) ? (smem_cap / plan.shared_mem_bytes) : 0u;
    const std::uint64_t total_blocks =
        static_cast<std::uint64_t>(plan.grid_x) *
        static_cast<std::uint64_t>(plan.grid_y) *
        static_cast<std::uint64_t>(plan.grid_z);
    const float raw_occ =
        static_cast<float>(total_blocks) /
        static_cast<float>(plan.gpu_spec.compute_units_or_sms);
    plan.cu_or_sm_occupancy_ratio = std::min(1.0f, raw_occ);
    plan.valid = (plan.shared_mem_bytes <= smem_cap) &&
                 (plan.threads_per_block % wave_size == 0u) &&
                 (plan.grid_x > 0u && plan.grid_y > 0u && plan.grid_z > 0u);
    return plan;
}

}  // namespace strata::core
