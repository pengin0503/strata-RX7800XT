#pragma once
// engine/include/strata/core/mall_cascade_snapkv_coplanner.hpp
//
// Pack 25 Lane 6 — Original Novel Hybrid #15:
// MALL-Cascade-SnapKV Co-Planner
// (3-Level Shared-Prefix MALL Pinning + Suffix-Only SnapKV Eviction)
//
// Co-plans two synergistic mechanisms for ultra-long context (128K-1M) decode:
//   1. 3-Level Cascade Prefix Pinning in GPU Last-Level Cache:
//      - L0 (System Prompt) + L1 (Shared RAG / Codebase) KV slices are pinned
//        inside AMD RX 7800 XT's 52 MiB safe MALL budget (or NVIDIA RTX 3060's
//        2.4 MiB safe L2 budget; 54.4 MiB combined in Dual-GPU 28 GiB mode).
//      - L0 and L1 slices are strictly IMMUTABLE and NEVER evicted. Any L0/L1
//        bytes exceeding the cache pin cap remain pinned in VRAM (never evicted,
//        never spilled to SSD).
//   2. Suffix-Only SnapKV Observation-Window Eviction:
//      - SnapKV 1D MaxPool/AvgPool observation-window Heavy-Hitter + local-window
//        eviction is applied EXCLUSIVELY to L2 (unique request suffix) tokens
//        when total sequence length (128K-1M+) exceeds the safe VRAM KV budget.
//      - Exact overflow-safe uint64_t byte accounting across 16 GiB RX 7800 XT
//        (gfx1101, 14.5 GiB safe cap) and 28 GiB Dual-GPU (gfx1101 16 GiB +
//        RTX 3060 sm_86 12 GiB, 25.5 GiB safe cap).
//
// Non-negotiable safety invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic runtime env toggle STRATA_MALL_CASCADE_SNAPKV via
//     mall_cascade_snapkv_enabled() (default OFF, NEVER static-const cached).
//   - Unique MallCascadeSnap* / kMallCascadeSnap* public symbols (zero ODR collisions).
//   - Strict GDN Linear-Only bypass (skip Gated DeltaNet linear recurrence layers).
//   - Strict STRATA_KV_FP8 == 0 (compile-time & runtime fail-closed guard).
//   - Strict STRATA_HC_Q8 == 0 (compile-time & runtime fail-closed guard).
//   - Strict 0-SSD PASS (zero SSD spill/swap on hot path).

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

// ---------------------------------------------------------------------------
// Environment variable names (read dynamically on every call; NEVER cached)
// ---------------------------------------------------------------------------
inline constexpr const char* kMallCascadeSnapEnvToggle = "STRATA_MALL_CASCADE_SNAPKV";
inline constexpr const char* kMallCascadeSnapEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kMallCascadeSnapEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kMallCascadeSnapEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kMallCascadeSnapEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kMallCascadeSnapEnvGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";
inline constexpr const char* kMallCascadeSnapEnvGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

// ---------------------------------------------------------------------------
// Hardware & context reference constants
// ---------------------------------------------------------------------------
inline constexpr std::uint64_t kMallCascadeSnapKiB = 1024ULL;
inline constexpr std::uint64_t kMallCascadeSnapMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kMallCascadeSnapGiB = 1024ULL * 1024ULL * 1024ULL;

// RX 7800 XT (gfx1101): 64 MiB MALL (52 MiB safe pin budget), 16 GiB VRAM (14.5 GiB safe cap)
inline constexpr std::uint64_t kMallCascadeSnapRx7800XtMallRawBytes = 64ULL * kMallCascadeSnapMiB;
inline constexpr std::uint64_t kMallCascadeSnapRx7800XtMallSafeBytes = 52ULL * kMallCascadeSnapMiB;
inline constexpr std::uint64_t kMallCascadeSnapRx7800XtVramTotalBytes = 16ULL * kMallCascadeSnapGiB;
inline constexpr std::uint64_t kMallCascadeSnapRx7800XtVramSafeBytes = 14848ULL * kMallCascadeSnapMiB;

// RTX 3060 (sm_86): 3 MiB L2 (2.4 MiB safe pin budget), 12 GiB VRAM (11.0 GiB safe cap)
inline constexpr std::uint64_t kMallCascadeSnapRtx3060L2RawBytes = 3ULL * kMallCascadeSnapMiB;
inline constexpr std::uint64_t kMallCascadeSnapRtx3060L2SafeBytes =
    (24ULL * kMallCascadeSnapMiB) / 10ULL;  // 2.4 MiB = 2,516,582 bytes
inline constexpr std::uint64_t kMallCascadeSnapRtx3060VramTotalBytes = 12ULL * kMallCascadeSnapGiB;
inline constexpr std::uint64_t kMallCascadeSnapRtx3060VramSafeBytes = 11264ULL * kMallCascadeSnapMiB;

// Dual-GPU 28 GiB (gfx1101 16 GiB + sm_86 12 GiB): 54.4 MiB safe cache, 25.5 GiB safe VRAM
inline constexpr std::uint64_t kMallCascadeSnapDualGpuCacheSafeBytes =
    kMallCascadeSnapRx7800XtMallSafeBytes + kMallCascadeSnapRtx3060L2SafeBytes;
inline constexpr std::uint64_t kMallCascadeSnapDualGpuVramTotalBytes =
    kMallCascadeSnapRx7800XtVramTotalBytes + kMallCascadeSnapRtx3060VramTotalBytes;
inline constexpr std::uint64_t kMallCascadeSnapDualGpuVramSafeBytes =
    kMallCascadeSnapRx7800XtVramSafeBytes + kMallCascadeSnapRtx3060VramSafeBytes;

// Context length milestones (128K - 1M)
inline constexpr std::size_t kMallCascadeSnapContext128K = 131072u;
inline constexpr std::size_t kMallCascadeSnapContext256K = 262144u;
inline constexpr std::size_t kMallCascadeSnapContext512K = 524288u;
inline constexpr std::size_t kMallCascadeSnapContext1M = 1048576u;

// Default SnapKV suffix parameters
inline constexpr std::size_t kMallCascadeSnapDefaultObsWindow = 32u;
inline constexpr std::size_t kMallCascadeSnapDefaultLocalWindow = 512u;
inline constexpr std::size_t kMallCascadeSnapDefaultPoolKernel = 7u;
inline constexpr std::uint64_t kMallCascadeSnapCacheLineBytes = 128ULL;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------
namespace mall_cascade_snap_detail {

// Fail-closed check: returns true if an env var is set to anything other than
// unset, empty/whitespace, "0", "false", "off", or "no".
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

// ---------------------------------------------------------------------------
// Dynamic runtime env toggles & safety guards (NEVER static-const cached)
// ---------------------------------------------------------------------------

// Dynamic runtime env toggle for STRATA_MALL_CASCADE_SNAPKV.
// Default OFF; ONLY exact "1" enables. Re-evaluated on every call.
inline bool mall_cascade_snapkv_enabled() noexcept {
    return env_flag_enabled(kMallCascadeSnapEnvToggle);
}

// Fail-closed runtime guards for forbidden modes.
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

// ---------------------------------------------------------------------------
// Public Enums & Hardware Specifications (unique MallCascadeSnap* names)
// ---------------------------------------------------------------------------

enum class MallCascadeSnapHardwareTarget : std::uint8_t {
    Rx7800Xt = 0,    // 16 GiB VRAM (14.5 GiB safe), 52 MiB safe MALL (gfx1101)
    Rtx3060 = 1,     // 12 GiB VRAM (11.0 GiB safe), 2.4 MiB safe L2 (sm_86)
    DualGpu28G = 2,  // 28 GiB VRAM (25.5 GiB safe), 52 MiB MALL + 2.4 MiB L2 (gfx1101 + sm_86)
};

enum class MallCascadeSnapLayerKind : std::uint8_t {
    SoftmaxAttention = 0,     // Eligible for MALL prefix pinning + L2 SnapKV eviction
    GdnLinearRecurrence = 1,  // GDN Linear-Only: STRICTLY BYPASSED (never evicted)
};

enum class MallCascadeSnapKvDtype : std::uint8_t {
    Fp16 = 0,     // 2 bytes / element
    Bf16 = 1,     // 2 bytes / element
    Fp32 = 2,     // 4 bytes / element
    Q8_0 = 3,     // 34 bytes / 32 elements (standard GGUF Q8_0, NOT HC Q8)
    Q4_0 = 4,     // 18 bytes / 32 elements
    Fp8E4M3 = 5,  // FORBIDDEN (STRATA_KV_FP8=0)
    Fp8E5M2 = 6,  // FORBIDDEN (STRATA_KV_FP8=0)
    HcQ8 = 7,     // FORBIDDEN (STRATA_HC_Q8=0)
};

enum class MallCascadeSnapPrefixLevel : std::uint8_t {
    L0SystemPrompt = 0,       // Immutable system prompt prefix (highest MALL pin priority)
    L1SharedRagCodebase = 1,  // Immutable shared RAG/codebase prefix (second MALL pin priority)
    L2UniqueSuffix = 2,       // Mutable per-request suffix (exclusive SnapKV eviction target)
};

enum class MallCascadeSnapPoolMode : std::uint8_t {
    MaxPool1D = 0,  // SnapKV 1D MaxPool clustering (default)
    AvgPool1D = 1,  // SnapKV 1D AvgPool smoothing
};

enum class MallCascadeSnapResidency : std::uint8_t {
    MallPinnedImmutable = 0,      // Pinned in RX 7800 XT MALL or RTX 3060 L2; never evicted
    MallPartialVramImmutable = 1, // Partially pinned in MALL/L2, remainder pinned in VRAM; never evicted
    VramPinnedImmutable = 2,      // Cache budget full; pinned in VRAM; still strictly immutable
    VramEvictableSuffix = 3,      // L2 unique suffix in VRAM; eligible for SnapKV eviction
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
    std::uint64_t primary_vram_total_bytes = kMallCascadeSnapRx7800XtVramTotalBytes;
    std::uint64_t primary_vram_safe_bytes = kMallCascadeSnapRx7800XtVramSafeBytes;
    std::uint64_t secondary_vram_total_bytes = 0ULL;
    std::uint64_t secondary_vram_safe_bytes = 0ULL;
    std::uint64_t total_vram_bytes = kMallCascadeSnapRx7800XtVramTotalBytes;
    std::uint64_t total_vram_safe_bytes = kMallCascadeSnapRx7800XtVramSafeBytes;
    double primary_bandwidth_gbps = 624.0;
    double secondary_bandwidth_gbps = 0.0;
};

inline constexpr MallCascadeSnapHardwareSpec mall_cascade_snap_hardware_spec(
    MallCascadeSnapHardwareTarget target) noexcept {
    switch (target) {
        case MallCascadeSnapHardwareTarget::Rx7800Xt:
            return MallCascadeSnapHardwareSpec{
                MallCascadeSnapHardwareTarget::Rx7800Xt,
                "RX 7800 XT",
                "gfx1101",
                32u,
                60u,
                0u,
                kMallCascadeSnapRx7800XtMallSafeBytes,
                0ULL,
                kMallCascadeSnapRx7800XtMallSafeBytes,
                kMallCascadeSnapRx7800XtVramTotalBytes,
                kMallCascadeSnapRx7800XtVramSafeBytes,
                0ULL,
                0ULL,
                kMallCascadeSnapRx7800XtVramTotalBytes,
                kMallCascadeSnapRx7800XtVramSafeBytes,
                624.0,
                0.0,
            };
        case MallCascadeSnapHardwareTarget::Rtx3060:
            return MallCascadeSnapHardwareSpec{
                MallCascadeSnapHardwareTarget::Rtx3060,
                "RTX 3060",
                "sm_86",
                32u,
                28u,
                0u,
                kMallCascadeSnapRtx3060L2SafeBytes,
                0ULL,
                kMallCascadeSnapRtx3060L2SafeBytes,
                kMallCascadeSnapRtx3060VramTotalBytes,
                kMallCascadeSnapRtx3060VramSafeBytes,
                0ULL,
                0ULL,
                kMallCascadeSnapRtx3060VramTotalBytes,
                kMallCascadeSnapRtx3060VramSafeBytes,
                360.0,
                0.0,
            };
        case MallCascadeSnapHardwareTarget::DualGpu28G:
            return MallCascadeSnapHardwareSpec{
                MallCascadeSnapHardwareTarget::DualGpu28G,
                "Dual-GPU RX 7800 XT + RTX 3060",
                "gfx1101+sm_86",
                32u,
                60u,
                28u,
                kMallCascadeSnapRx7800XtMallSafeBytes,
                kMallCascadeSnapRtx3060L2SafeBytes,
                kMallCascadeSnapDualGpuCacheSafeBytes,
                kMallCascadeSnapRx7800XtVramTotalBytes,
                kMallCascadeSnapRx7800XtVramSafeBytes,
                kMallCascadeSnapRtx3060VramTotalBytes,
                kMallCascadeSnapRtx3060VramSafeBytes,
                kMallCascadeSnapDualGpuVramTotalBytes,
                kMallCascadeSnapDualGpuVramSafeBytes,
                624.0,
                360.0,
            };
    }
    return MallCascadeSnapHardwareSpec{};
}

// ---------------------------------------------------------------------------
// Model & Co-Planner Configuration Structures
// ---------------------------------------------------------------------------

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

    // Non-KV VRAM already occupied by weights, activations, and workspace.
    std::uint64_t reserved_non_kv_vram_bytes = 0ULL;

    // Optional explicit KV VRAM cap (0 = use full remaining safe hardware VRAM).
    std::uint64_t custom_kv_vram_budget_bytes = 0ULL;

    // Optional explicit MALL/L2 pin budget override (0 = hardware safe cache cap;
    // clamped so it never exceeds hardware safe cache cap).
    std::uint64_t custom_cache_pin_budget_bytes = 0ULL;

    // Dual-GPU split ratio for Softmax KV layers on primary gfx1101 (0.0 = auto by safe VRAM).
    double dual_gpu_primary_kv_fraction = 0.0;

    // SnapKV suffix-only eviction parameters.
    std::size_t observation_window_tokens = kMallCascadeSnapDefaultObsWindow;
    std::size_t local_window_tokens = kMallCascadeSnapDefaultLocalWindow;
    std::size_t pool_kernel_size = kMallCascadeSnapDefaultPoolKernel;
    MallCascadeSnapPoolMode pool_mode = MallCascadeSnapPoolMode::MaxPool1D;

    // Explicit forbidden-feature flags (must remain false; tested for fail-closed rejection).
    bool request_fp8_kv = false;
    bool request_hc_q8 = false;
    bool allow_ssd_spill = false;
};

struct MallCascadeSnapPrefixSliceInput {
    std::uint64_t slice_id = 0ULL;
    MallCascadeSnapPrefixLevel level = MallCascadeSnapPrefixLevel::L0SystemPrompt;
    std::size_t token_count = 0u;
    std::uint32_t sharing_factor = 1u;  // Number of concurrent requests sharing this slice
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
    std::size_t evicted_tokens = 0u;  // Always 0 for L0 and L1
};

struct MallCascadeSnapRequestInput {
    std::uint64_t request_id = 0ULL;
    std::uint64_t l0_slice_id = 0ULL;
    std::uint64_t l1_slice_id = 0ULL;
    std::size_t l0_tokens = 0u;
    std::size_t l1_tokens = 0u;
    std::size_t l2_tokens = 0u;
    // Optional observation-window attention scores for L2 tokens.
    // If shorter than l2_tokens, missing positions default to 0.0f.
    // Non-finite (NaN / +/-Inf) and negative values are sanitized to 0.0f.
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

    // Retained L2 local indices in [0, l2_input_tokens), strictly ascending.
    std::vector<std::size_t> retained_l2_local_indices{};
    // Retained L2 global token positions in [l0 + l1, l0 + l1 + l2_input_tokens), strictly ascending.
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

    // Exact per-device KV byte split (gfx1101 primary + sm_86 secondary in Dual-GPU 28G mode)
    std::uint64_t primary_gpu_kv_bytes = 0ULL;
    std::uint64_t secondary_gpu_kv_bytes = 0ULL;

    // 0-SSD PASS invariant: always 0 on every valid plan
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

// ---------------------------------------------------------------------------
// Exact KV Byte-Per-Token Calculation (Overflow-Safe)
// ---------------------------------------------------------------------------

inline bool mall_cascade_snap_compute_bytes_per_token(
    const MallCascadeSnapModelSpec& model,
    std::uint64_t& out_bytes_per_token) noexcept {
    out_bytes_per_token = 0ULL;
    if (model.num_softmax_layers == 0u || model.num_kv_heads == 0u || model.head_dim == 0u) {
        return false;
    }
    if (model.kv_dtype == MallCascadeSnapKvDtype::Fp8E4M3 ||
        model.kv_dtype == MallCascadeSnapKvDtype::Fp8E5M2 ||
        model.kv_dtype == MallCascadeSnapKvDtype::HcQ8) {
        return false;
    }

    // Elements per token per layer for K + V = 2 * num_kv_heads * head_dim.
    std::uint64_t kv_elems_per_layer = 0ULL;
    if (!sota_common::checked_mul_u64(
            2ULL, static_cast<std::uint64_t>(model.num_kv_heads), kv_elems_per_layer)) {
        return false;
    }
    if (!sota_common::checked_mul_u64(
            kv_elems_per_layer, static_cast<std::uint64_t>(model.head_dim), kv_elems_per_layer)) {
        return false;
    }

    std::uint64_t bytes_per_layer = 0ULL;
    switch (model.kv_dtype) {
        case MallCascadeSnapKvDtype::Fp16:
        case MallCascadeSnapKvDtype::Bf16:
            if (!sota_common::checked_mul_u64(kv_elems_per_layer, 2ULL, bytes_per_layer)) {
                return false;
            }
            break;
        case MallCascadeSnapKvDtype::Fp32:
            if (!sota_common::checked_mul_u64(kv_elems_per_layer, 4ULL, bytes_per_layer)) {
                return false;
            }
            break;
        case MallCascadeSnapKvDtype::Q8_0: {
            // 34 bytes per 32-element block (overflow-safe ceil division).
            const std::uint64_t blocks =
                (kv_elems_per_layer / 32ULL) + ((kv_elems_per_layer % 32ULL) != 0ULL ? 1ULL : 0ULL);
            if (!sota_common::checked_mul_u64(blocks, 34ULL, bytes_per_layer)) {
                return false;
            }
            break;
        }
        case MallCascadeSnapKvDtype::Q4_0: {
            // 18 bytes per 32-element block (overflow-safe ceil division).
            const std::uint64_t blocks =
                (kv_elems_per_layer / 32ULL) + ((kv_elems_per_layer % 32ULL) != 0ULL ? 1ULL : 0ULL);
            if (!sota_common::checked_mul_u64(blocks, 18ULL, bytes_per_layer)) {
                return false;
            }
            break;
        }
        case MallCascadeSnapKvDtype::Fp8E4M3:
        case MallCascadeSnapKvDtype::Fp8E5M2:
        case MallCascadeSnapKvDtype::HcQ8:
            return false;
    }

    return sota_common::checked_mul_u64(
        bytes_per_layer, static_cast<std::uint64_t>(model.num_softmax_layers), out_bytes_per_token);
}

// ---------------------------------------------------------------------------
// Guard Validation
// ---------------------------------------------------------------------------

inline MallCascadeSnapStatus mall_cascade_snap_validate_guards(
    const MallCascadeSnapConfig& cfg) noexcept {
    // 1. Strict FP8 KV ban (STRATA_KV_FP8 == 0)
    if (cfg.request_fp8_kv ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::Fp8E4M3 ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::Fp8E5M2 ||
        mall_cascade_snap_fp8_env_violated()) {
        return MallCascadeSnapStatus::Fp8Rejected;
    }

    // 2. Strict HC Q8 ban (STRATA_HC_Q8 == 0)
    if (cfg.request_hc_q8 ||
        cfg.model.kv_dtype == MallCascadeSnapKvDtype::HcQ8 ||
        mall_cascade_snap_hc_q8_env_violated()) {
        return MallCascadeSnapStatus::HcQ8Rejected;
    }

    // 3. Strict 0-SSD PASS
    if (cfg.allow_ssd_spill || mall_cascade_snap_ssd_spill_env_violated()) {
        return MallCascadeSnapStatus::SsdSpillRejected;
    }

    // 4. Strict GDN Linear-Only guard & bypass
    if (mall_cascade_snap_gdn_env_violated()) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    if (cfg.layer_kind == MallCascadeSnapLayerKind::GdnLinearRecurrence) {
        return MallCascadeSnapStatus::GdnLinearBypass;
    }

    // 5. Model geometry & parameter sanity
    std::uint64_t bpt = 0ULL;
    if (!mall_cascade_snap_compute_bytes_per_token(cfg.model, bpt) || bpt == 0ULL) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    if (cfg.pool_kernel_size == 0u) {
        return MallCascadeSnapStatus::InvalidConfig;
    }
    if (!std::isfinite(cfg.dual_gpu_primary_kv_fraction) ||
        cfg.dual_gpu_primary_kv_fraction < 0.0 ||
        cfg.dual_gpu_primary_kv_fraction > 1.0) {
        return MallCascadeSnapStatus::InvalidConfig;
    }

    return MallCascadeSnapStatus::Ok;
}

// ---------------------------------------------------------------------------
// SnapKV 1D Observation-Window Pooling (Suffix-Only Helper)
// ---------------------------------------------------------------------------

inline std::vector<float> mall_cascade_snap_pool_scores_1d(
    const std::vector<float>& raw_scores,
    std::size_t length,
    std::size_t kernel_size,
    MallCascadeSnapPoolMode mode) {
    std::vector<float> pooled(length, 0.0f);
    if (length == 0u) {
        return pooled;
    }
    const std::size_t k = std::max<std::size_t>(1u, kernel_size);
    const std::size_t half_left = k / 2u;
    const std::size_t half_right = k - 1u - half_left;

    auto read_sanitized = [&](std::size_t idx) noexcept -> float {
        if (idx >= raw_scores.size()) {
            return 0.0f;
        }
        return mall_cascade_snap_detail::sanitize_score(raw_scores[idx]);
    };

    if (mode == MallCascadeSnapPoolMode::MaxPool1D) {
        for (std::size_t i = 0u; i < length; ++i) {
            const std::size_t lo = (i > half_left) ? (i - half_left) : 0u;
            const std::size_t hi =
                (half_right >= (length - 1u - i)) ? (length - 1u) : (i + half_right);
            float best = 0.0f;
            for (std::size_t j = lo; j <= hi; ++j) {
                const float s = read_sanitized(j);
                if (s > best) {
                    best = s;
                }
            }
            pooled[i] = best;
        }
    } else {
        // AvgPool1D via prefix sums for O(N) performance on 128K-1M suffixes.
        std::vector<double> prefix(length + 1u, 0.0);
        for (std::size_t i = 0u; i < length; ++i) {
            prefix[i + 1u] = prefix[i] + static_cast<double>(read_sanitized(i));
        }
        for (std::size_t i = 0u; i < length; ++i) {
            const std::size_t lo = (i > half_left) ? (i - half_left) : 0u;
            const std::size_t hi =
                (half_right >= (length - 1u - i)) ? (length - 1u) : (i + half_right);
            const std::size_t count = (hi - lo) + 1u;
            pooled[i] = static_cast<float>((prefix[hi + 1u] - prefix[lo]) / static_cast<double>(count));
        }
    }
    return pooled;
}

// ---------------------------------------------------------------------------
// MALL-Cascade-SnapKV Co-Planner Class
// ---------------------------------------------------------------------------

class MallCascadeSnapCoPlanner {
public:
    explicit MallCascadeSnapCoPlanner(MallCascadeSnapConfig cfg = {}) noexcept
        : cfg_(cfg) {}

    const MallCascadeSnapConfig& config() const noexcept { return cfg_; }

    void set_config(const MallCascadeSnapConfig& cfg) noexcept { cfg_ = cfg; }

    // Co-plan a single request with L0 (system prompt), L1 (shared RAG/codebase),
    // and L2 (unique request suffix).
    MallCascadeSnapCoPlanResult plan_single(
        const MallCascadeSnapRequestInput& req,
        std::uint32_t l0_sharing_factor = 1u,
        std::uint32_t l1_sharing_factor = 1u) const {
        std::vector<MallCascadeSnapPrefixSliceInput> slices;
        if (req.l0_tokens > 0u) {
            slices.push_back(MallCascadeSnapPrefixSliceInput{
                req.l0_slice_id,
                MallCascadeSnapPrefixLevel::L0SystemPrompt,
                req.l0_tokens,
                std::max<std::uint32_t>(1u, l0_sharing_factor),
            });
        }
        if (req.l1_tokens > 0u) {
            slices.push_back(MallCascadeSnapPrefixSliceInput{
                req.l1_slice_id,
                MallCascadeSnapPrefixLevel::L1SharedRagCodebase,
                req.l1_tokens,
                std::max<std::uint32_t>(1u, l1_sharing_factor),
            });
        }
        std::vector<MallCascadeSnapRequestInput> batch{req};
        return plan_batch(slices, batch);
    }

    // Dynamic env-gated single-request entry point.
    MallCascadeSnapCoPlanResult plan_single_if_enabled(
        const MallCascadeSnapRequestInput& req,
        std::uint32_t l0_sharing_factor = 1u,
        std::uint32_t l1_sharing_factor = 1u) const {
        if (!mall_cascade_snapkv_enabled()) {
            MallCascadeSnapCoPlanResult disabled{};
            disabled.status = MallCascadeSnapStatus::FeatureDisabled;
            disabled.hardware = cfg_.hardware;
            disabled.layer_kind = cfg_.layer_kind;
            return disabled;
        }
        return plan_single(req, l0_sharing_factor, l1_sharing_factor);
    }

    // Co-plan a batch of requests sharing L0/L1 prefix slices while applying
    // SnapKV observation-window eviction exclusively to each request's L2 suffix.
    MallCascadeSnapCoPlanResult plan_batch(
        const std::vector<MallCascadeSnapPrefixSliceInput>& shared_prefixes,
        const std::vector<MallCascadeSnapRequestInput>& requests) const {
        MallCascadeSnapCoPlanResult result{};
        result.hardware = cfg_.hardware;
        result.layer_kind = cfg_.layer_kind;

        // 1. Validate all non-negotiable guards (FP8, HC_Q8, 0-SSD, GDN bypass, config).
        const MallCascadeSnapStatus guard = mall_cascade_snap_validate_guards(cfg_);
        if (guard == MallCascadeSnapStatus::GdnLinearBypass) {
            result.status = MallCascadeSnapStatus::GdnLinearBypass;
            result.gdn_linear_bypassed = true;
            result.accounting.ssd_spill_bytes = 0ULL;
            result.accounting.zero_ssd_pass = true;
            return result;
        }
        if (guard != MallCascadeSnapStatus::Ok) {
            result.status = guard;
            result.accounting.ssd_spill_bytes = 0ULL;
            result.accounting.zero_ssd_pass = (guard != MallCascadeSnapStatus::SsdSpillRejected);
            return result;
        }

        const MallCascadeSnapHardwareSpec hw = mall_cascade_snap_hardware_spec(cfg_.hardware);

        std::uint64_t bytes_per_token = 0ULL;
        if (!mall_cascade_snap_compute_bytes_per_token(cfg_.model, bytes_per_token) ||
            bytes_per_token == 0ULL) {
            result.status = MallCascadeSnapStatus::InvalidConfig;
            return result;
        }

        // 2. Compute safe KV VRAM budget and safe MALL/L2 cache pin budget.
        if (cfg_.reserved_non_kv_vram_bytes > hw.total_vram_safe_bytes) {
            result.status = MallCascadeSnapStatus::InvalidConfig;
            return result;
        }
        const std::uint64_t remaining_hw_vram =
            hw.total_vram_safe_bytes - cfg_.reserved_non_kv_vram_bytes;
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

        // 3. Sort shared prefix slices: L0 first, then L1; within same level, higher
        //    sharing_factor first, then smaller token_count, then slice_id.
        std::vector<MallCascadeSnapPrefixSliceInput> ordered_slices;
        ordered_slices.reserve(shared_prefixes.size());
        for (const auto& s : shared_prefixes) {
            if (s.level == MallCascadeSnapPrefixLevel::L2UniqueSuffix) {
                // L2 slices are never registered as immutable shared prefixes.
                result.status = MallCascadeSnapStatus::InvalidConfig;
                return result;
            }
            ordered_slices.push_back(s);
        }

        std::sort(ordered_slices.begin(), ordered_slices.end(),
                  [](const MallCascadeSnapPrefixSliceInput& a,
                     const MallCascadeSnapPrefixSliceInput& b) noexcept {
                      if (a.level != b.level) {
                          return static_cast<std::uint8_t>(a.level) <
                                 static_cast<std::uint8_t>(b.level);
                      }
                      if (a.sharing_factor != b.sharing_factor) {
                          return a.sharing_factor > b.sharing_factor;
                      }
                      if (a.token_count != b.token_count) {
                          return a.token_count < b.token_count;
                      }
                      return a.slice_id < b.slice_id;
                  });

        // 4. Pin L0 + L1 slices inside safe MALL/L2 budget (strictly immutable).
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

            MallCascadeSnapResidency residency = MallCascadeSnapResidency::VramPinnedImmutable;
            if (slice_bytes == 0ULL || pinned_in_cache == slice_bytes) {
                residency = MallCascadeSnapResidency::MallPinnedImmutable;
            } else if (pinned_in_cache > 0ULL) {
                residency = MallCascadeSnapResidency::MallPartialVramImmutable;
            }

            MallCascadeSnapPinnedSlicePlan plan{};
            plan.slice_id = s.slice_id;
            plan.level = s.level;
            plan.token_count = s.token_count;
            plan.sharing_factor = std::max<std::uint32_t>(1u, s.sharing_factor);
            plan.total_bytes = slice_bytes;
            plan.cache_pinned_bytes = pinned_in_cache;
            plan.vram_pinned_overflow_bytes = vram_overflow;
            plan.residency = residency;
            plan.immutable = true;
            plan.evicted_tokens = 0u;  // Strictly NEVER evicted
            result.pinned_slices.push_back(plan);

            if (s.level == MallCascadeSnapPrefixLevel::L0SystemPrompt) {
                if (!sota_common::checked_add_u64(l0_bytes_total, slice_bytes, l0_bytes_total)) {
                    result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                    return result;
                }
            } else {
                if (!sota_common::checked_add_u64(l1_bytes_total, slice_bytes, l1_bytes_total)) {
                    result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                    return result;
                }
            }
            if (!sota_common::checked_add_u64(cache_pinned_total, pinned_in_cache, cache_pinned_total) ||
                !sota_common::checked_add_u64(vram_overflow_total, vram_overflow, vram_overflow_total)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }

            const double sf = static_cast<double>(plan.sharing_factor);
            weighted_cache_hits += static_cast<double>(pinned_in_cache) * sf;
            weighted_prefix_reads += static_cast<double>(slice_bytes) * sf;
        }

        std::uint64_t immutable_prefix_bytes = 0ULL;
        if (!sota_common::checked_add_u64(
                l0_bytes_total, l1_bytes_total, immutable_prefix_bytes)) {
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

        // Immutable prefix must fit in KV VRAM budget; never evict L0/L1 and never spill to SSD.
        if (immutable_prefix_bytes > kv_vram_budget) {
            result.status = MallCascadeSnapStatus::PrefixExceedsVramBudget;
            result.accounting.within_vram_budget = false;
            result.accounting.ssd_spill_bytes = 0ULL;
            result.accounting.zero_ssd_pass = true;
            return result;
        }

        // 5. Compute total L2 suffix VRAM budget remaining after immutable L0+L1 prefixes.
        const std::uint64_t total_l2_vram_budget = kv_vram_budget - immutable_prefix_bytes;
        const std::uint64_t total_l2_token_cap_u64 = total_l2_vram_budget / bytes_per_token;

        // Gather total requested L2 tokens across batch.
        std::uint64_t total_l2_requested_tokens = 0ULL;
        for (const auto& req : requests) {
            if (!sota_common::checked_add_u64(
                    total_l2_requested_tokens,
                    static_cast<std::uint64_t>(req.l2_tokens),
                    total_l2_requested_tokens)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
        }

        // Allocate per-request L2 token budgets (water-filling proportional to request L2 size
        // when total L2 exceeds budget; exact full retention when total L2 fits).
        std::vector<std::size_t> per_req_l2_cap(requests.size(), 0u);
        if (total_l2_requested_tokens <= total_l2_token_cap_u64) {
            for (std::size_t i = 0u; i < requests.size(); ++i) {
                per_req_l2_cap[i] = requests[i].l2_tokens;
            }
        } else if (!requests.empty() && total_l2_token_cap_u64 > 0ULL) {
            // Water-filling / proportional allocation ensuring sum(per_req_l2_cap) <= total_l2_token_cap_u64.
            std::uint64_t allocated = 0ULL;
            for (std::size_t i = 0u; i < requests.size(); ++i) {
                const std::uint64_t budget_left = total_l2_token_cap_u64 - allocated;
                if (budget_left == 0ULL) {
                    break;
                }
                const double frac =
                    static_cast<double>(requests[i].l2_tokens) /
                    static_cast<double>(total_l2_requested_tokens);
                const double raw_share = std::floor(frac * static_cast<double>(total_l2_token_cap_u64));
                const std::uint64_t scaled =
                    (!std::isfinite(raw_share) || raw_share <= 0.0)
                        ? 0ULL
                        : ((raw_share >= static_cast<double>(budget_left))
                               ? budget_left
                               : static_cast<std::uint64_t>(raw_share));
                const std::uint64_t share = std::min<std::uint64_t>(
                    static_cast<std::uint64_t>(requests[i].l2_tokens),
                    std::min<std::uint64_t>(scaled, budget_left));
                per_req_l2_cap[i] = static_cast<std::size_t>(share);
                allocated += share;
            }
            // Distribute rounding remainder 1 token at a time to requests with unfulfilled demand.
            std::uint64_t rem = (total_l2_token_cap_u64 > allocated)
                                    ? (total_l2_token_cap_u64 - allocated)
                                    : 0ULL;
            for (std::size_t i = 0u; i < requests.size() && rem > 0ULL; ++i) {
                if (per_req_l2_cap[i] < requests[i].l2_tokens) {
                    ++per_req_l2_cap[i];
                    --rem;
                }
            }
        }

        // 6. Apply SnapKV observation-window Heavy-Hitter + local-window eviction
        //    EXCLUSIVELY on each request's L2 suffix.
        std::uint64_t l2_pre_bytes_sum = 0ULL;
        std::uint64_t l2_post_bytes_sum = 0ULL;
        result.suffix_plans.reserve(requests.size());

        for (std::size_t i = 0u; i < requests.size(); ++i) {
            const auto& req = requests[i];
            MallCascadeSnapSuffixPlan sp{};
            if (!plan_suffix_snapkv(req, per_req_l2_cap[i], bytes_per_token, sp)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }

            if (!sota_common::checked_add_u64(
                    l2_pre_bytes_sum, sp.l2_pre_eviction_bytes, l2_pre_bytes_sum) ||
                !sota_common::checked_add_u64(
                    l2_post_bytes_sum, sp.l2_post_eviction_bytes, l2_post_bytes_sum)) {
                result.status = MallCascadeSnapStatus::ArithmeticOverflow;
                return result;
            }
            result.suffix_plans.push_back(std::move(sp));
        }

        // 7. Final exact byte accounting across 16 GiB RX 7800 XT and 28 GiB Dual-GPU.
        std::uint64_t total_pre_kv = 0ULL;
        std::uint64_t total_post_kv = 0ULL;
        if (!sota_common::checked_add_u64(
                immutable_prefix_bytes, l2_pre_bytes_sum, total_pre_kv) ||
            !sota_common::checked_add_u64(
                immutable_prefix_bytes, l2_post_bytes_sum, total_post_kv)) {
            result.status = MallCascadeSnapStatus::ArithmeticOverflow;
            return result;
        }

        result.accounting.l2_pre_eviction_total_bytes = l2_pre_bytes_sum;
        result.accounting.l2_post_eviction_total_bytes = l2_post_bytes_sum;
        result.accounting.l2_reclaimed_total_bytes = l2_pre_bytes_sum - l2_post_bytes_sum;
        result.accounting.total_pre_eviction_kv_bytes = total_pre_kv;
        result.accounting.total_post_eviction_kv_bytes = total_post_kv;
        result.accounting.ssd_spill_bytes = 0ULL;
        result.accounting.zero_ssd_pass = true;
        result.accounting.within_vram_budget = (total_post_kv <= kv_vram_budget);

        // Compute exact per-device KV byte split.
        if (cfg_.hardware == MallCascadeSnapHardwareTarget::DualGpu28G) {
            const double primary_frac =
                (cfg_.dual_gpu_primary_kv_fraction > 0.0)
                    ? cfg_.dual_gpu_primary_kv_fraction
                    : (static_cast<double>(hw.primary_vram_safe_bytes) /
                       static_cast<double>(hw.total_vram_safe_bytes));

            std::uint64_t primary_bytes = static_cast<std::uint64_t>(
                std::llround(static_cast<double>(total_post_kv) * primary_frac));
            // Primary gfx1101 holds at least the MALL-pinned prefix bytes (capped at primary safe VRAM).
            const std::uint64_t primary_cap = hw.primary_vram_safe_bytes;
            const std::uint64_t secondary_cap = hw.secondary_vram_safe_bytes;
            primary_bytes = std::max<std::uint64_t>(
                primary_bytes, std::min<std::uint64_t>(cache_pinned_total, total_post_kv));
            primary_bytes = std::min<std::uint64_t>(primary_bytes, std::min<std::uint64_t>(primary_cap, total_post_kv));

            std::uint64_t secondary_bytes = total_post_kv - primary_bytes;
            if (secondary_bytes > secondary_cap) {
                const std::uint64_t shift = secondary_bytes - secondary_cap;
                secondary_bytes = secondary_cap;
                primary_bytes += shift;
            }
            result.accounting.primary_gpu_kv_bytes = primary_bytes;
            result.accounting.secondary_gpu_kv_bytes = secondary_bytes;
        } else {
            result.accounting.primary_gpu_kv_bytes = total_post_kv;
            result.accounting.secondary_gpu_kv_bytes = 0ULL;
        }

        // Verify prefix immutability across all pinned slices.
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

    // Dynamic env-gated batch entry point.
    MallCascadeSnapCoPlanResult plan_batch_if_enabled(
        const std::vector<MallCascadeSnapPrefixSliceInput>& shared_prefixes,
        const std::vector<MallCascadeSnapRequestInput>& requests) const {
        if (!mall_cascade_snapkv_enabled()) {
            MallCascadeSnapCoPlanResult disabled{};
            disabled.status = MallCascadeSnapStatus::FeatureDisabled;
            disabled.hardware = cfg_.hardware;
            disabled.layer_kind = cfg_.layer_kind;
            return disabled;
        }
        return plan_batch(shared_prefixes, requests);
    }

private:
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
            !mall_cascade_snap_detail::checked_add_size(prefix_offset, req.l2_tokens, sp.total_input_tokens)) {
            return false;
        }
        if (!sota_common::checked_mul_u64(
                static_cast<std::uint64_t>(req.l2_tokens), bytes_per_token, sp.l2_pre_eviction_bytes)) {
            return false;
        }

        // No eviction needed when L2 fits in budget (or L2 is empty).
        if (req.l2_tokens <= max_l2_tokens) {
            sp.eviction_triggered = false;
            sp.l2_retained_tokens = req.l2_tokens;
            sp.l2_evicted_tokens = 0u;
            sp.l2_local_window_tokens = std::min<std::size_t>(req.l2_tokens, cfg_.local_window_tokens);
            sp.l2_heavy_hitter_tokens = req.l2_tokens - sp.l2_local_window_tokens;
            sp.total_retained_tokens = sp.total_input_tokens;
            sp.l2_post_eviction_bytes = sp.l2_pre_eviction_bytes;
            sp.l2_reclaimed_bytes = 0ULL;

            // Populate explicit indices for small/moderate suffixes; for ultra-long
            // non-evicted suffixes (> 262144), still populate if needed or keep exact counts.
            // To guarantee full inspectability in unit tests up to 1M, populate only when
            // eviction occurs or size <= 65536 to keep O(1) memory on giant no-op spans,
            // UNLESS scores were explicitly provided.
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

        // Eviction triggered strictly on L2 suffix [0, req.l2_tokens).
        sp.eviction_triggered = true;
        if (max_l2_tokens == 0u) {
            sp.l2_retained_tokens = 0u;
            sp.l2_evicted_tokens = req.l2_tokens;
            sp.l2_local_window_tokens = 0u;
            sp.l2_heavy_hitter_tokens = 0u;
            sp.total_retained_tokens = req.l0_tokens + req.l1_tokens;
            sp.l2_post_eviction_bytes = 0ULL;
            sp.l2_reclaimed_bytes = sp.l2_pre_eviction_bytes;
            return true;
        }

        // 1. Reserve local recent window at the tail of L2 (including observation window).
        const std::size_t effective_local_window =
            std::min<std::size_t>(std::max<std::size_t>(cfg_.local_window_tokens, cfg_.observation_window_tokens),
                                  max_l2_tokens);
        const std::size_t local_start = req.l2_tokens - effective_local_window;
        const std::size_t hh_budget = max_l2_tokens - effective_local_window;

        // 2. Compute SnapKV 1D pooled scores over the evictable L2 prefix [0, local_start).
        std::vector<std::size_t> selected_hh;
        if (hh_budget > 0u && local_start > 0u) {
            const std::vector<float> pooled = mall_cascade_snap_pool_scores_1d(
                req.l2_observation_scores, local_start, cfg_.pool_kernel_size, cfg_.pool_mode);

            struct Candidate {
                std::size_t idx;
                float pooled_score;
                float raw_score;
            };
            std::vector<Candidate> candidates;
            candidates.reserve(local_start);
            for (std::size_t idx = 0u; idx < local_start; ++idx) {
                const float raw = (idx < req.l2_observation_scores.size())
                                      ? mall_cascade_snap_detail::sanitize_score(req.l2_observation_scores[idx])
                                      : 0.0f;
                candidates.push_back(Candidate{idx, pooled[idx], raw});
            }

            const std::size_t k_pick = std::min<std::size_t>(hh_budget, candidates.size());
            auto cmp = [](const Candidate& a, const Candidate& b) noexcept {
                if (a.pooled_score != b.pooled_score) {
                    return a.pooled_score > b.pooled_score;
                }
                if (a.raw_score != b.raw_score) {
                    return a.raw_score > b.raw_score;
                }
                return a.idx < b.idx;
            };
            std::nth_element(candidates.begin(),
                             candidates.begin() + static_cast<std::ptrdiff_t>(k_pick),
                             candidates.end(),
                             cmp);

            selected_hh.reserve(k_pick);
            for (std::size_t j = 0u; j < k_pick; ++j) {
                selected_hh.push_back(candidates[j].idx);
            }
            std::sort(selected_hh.begin(), selected_hh.end());
        }

        // 3. Merge Heavy-Hitter indices + Local Window indices in ascending order.
        sp.l2_heavy_hitter_tokens = selected_hh.size();
        sp.l2_local_window_tokens = effective_local_window;
        sp.l2_retained_tokens = sp.l2_heavy_hitter_tokens + sp.l2_local_window_tokens;
        sp.l2_evicted_tokens = req.l2_tokens - sp.l2_retained_tokens;
        sp.total_retained_tokens = req.l0_tokens + req.l1_tokens + sp.l2_retained_tokens;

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
