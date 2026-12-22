// SPDX-License-Identifier: MIT
// engine/include/strata/core/hip_graph_bucket_planner.hpp
//
// Pack 26 Lane 3 — 100% Model-Agnostic SOTA Import (Wave 8-1):
// HIP/CUDA Graph Bucket Capture & Replay Planner
//
// Header-only C++20 implementation in namespace strata::core.
//
// Key Capabilities:
//   1. 100% Model-Agnostic design: operates on generic workload shapes
//      (batch_size, kv_seq_len, kernel count, topology signature, op flags)
//      across Dense, MoE, GQA, MLA, Hybrid (SSM/GDN + Attention), or any
//      future model architecture.
//   2. Dynamic runtime env toggle STRATA_HIP_GRAPH_BUCKET via
//      hip_graph_bucket_enabled() (default OFF; NEVER static-const cached).
//   3. Batch-size buckets ({1, 2, 4, 8, 16, 32, 64}) x quantized KV-length
//      buckets with exact padding-waste guard (max_pad_ratio).
//   4. Bounded LRU captured-graph cache with configurable VRAM metadata budget
//      to prevent graph bloat on 16 GiB RX 7800 XT (hipGraph / gfx1101) and
//      12 GiB RTX 3060 (cudaGraph / sm_86).
//   5. Dynamic eager-launch fallback when capture-unsafe operations are
//      present (dynamic host sync, host allocation, unsupported op, dynamic
//      shape readback, external callback) + CPU launch-overhead savings
//      estimator with break-even replay calculation.
//   6. Hard Safety & Policy Invariants:
//        - STRATA_HC_Q8=0 enforcement (env + request guard)
//        - STRATA_KV_FP8=0 enforcement (env + KV dtype guard)
//        - 0-SSD PASS enforcement (zero SSD spill bytes)
//   7. ODR Hygiene:
//        - All public constants, enums, and structs use unique
//          kHipGraphBucket* / HipGraphBucket* naming.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

// ---------------------------------------------------------------------------
// Public Constants (ODR-safe kHipGraphBucket* prefix)
// ---------------------------------------------------------------------------

inline constexpr const char* kHipGraphBucketEnvVar = "STRATA_HIP_GRAPH_BUCKET";
inline constexpr const char* kHipGraphBucketShapeCacheEnvVar = "STRATA_HIP_GRAPH_SHAPE_CACHE";
inline constexpr const char* kHipGraphBucketMaxShapesEnvVar = "STRATA_HIP_GRAPH_MAX_SHAPES";
inline constexpr const char* kHipGraphBucketHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kHipGraphBucketKvFp8EnvVar = "STRATA_KV_FP8";
inline constexpr const char* kHipGraphBucketZeroSsdPassEnvVar = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kHipGraphBucketAllowSsdSpillEnvVar = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kHipGraphBucketGdnLinearOnlyEnvVar = "STRATA_GDN_LINEAR_ONLY";

inline constexpr std::array<std::uint32_t, 7> kHipGraphBucketBatchSizes = {
    1u, 2u, 4u, 8u, 16u, 32u, 64u
};

inline constexpr std::array<std::uint32_t, 12> kHipGraphBucketDefaultKvLengths = {
    64u, 128u, 256u, 512u, 1024u, 2048u,
    4096u, 8192u, 16384u, 32768u, 65536u, 131072u
};

inline constexpr std::uint32_t kHipGraphBucketMinBatch = 1u;
inline constexpr std::uint32_t kHipGraphBucketMaxBatch = 64u;
inline constexpr double kHipGraphBucketDefaultMaxPadRatio = 0.50;

// Hardware VRAM & conservative default graph-metadata budgets
inline constexpr std::uint64_t kHipGraphBucketRx7800XtVramBytes = 16ULL << 30;       // 16 GiB
inline constexpr std::uint64_t kHipGraphBucketRx7800XtDisplayCapBytes = 15360ULL << 20; // 15360 MiB dGPU display cap
inline constexpr std::size_t kHipGraphBucketHardMaxShapes = 64u;
inline constexpr std::uint64_t kHipGraphBucketRx7800XtDefaultBudgetBytes = 128ULL << 20; // 128 MiB
inline constexpr std::uint64_t kHipGraphBucketRtx3060VramBytes = 12ULL << 30;        // 12 GiB
inline constexpr std::uint64_t kHipGraphBucketRtx3060DefaultBudgetBytes = 96ULL << 20;   // 96 MiB
inline constexpr std::size_t kHipGraphBucketDefaultMaxCachedGraphs = 32u;

// Default per-graph metadata footprint model (bytes)
inline constexpr std::uint64_t kHipGraphBucketHipBaseMetaBytes = 256ULL * 1024ULL;   // 256 KiB
inline constexpr std::uint64_t kHipGraphBucketHipPerNodeMetaBytes = 4ULL * 1024ULL;  // 4 KiB/node
inline constexpr std::uint64_t kHipGraphBucketCudaBaseMetaBytes = 192ULL * 1024ULL;  // 192 KiB
inline constexpr std::uint64_t kHipGraphBucketCudaPerNodeMetaBytes = 3ULL * 1024ULL; // 3 KiB/node

// Default CPU launch-overhead calibration (microseconds)
inline constexpr double kHipGraphBucketHipEagerLaunchUsPerKernel = 6.5;
inline constexpr double kHipGraphBucketHipGraphReplayBaseUs = 18.0;
inline constexpr double kHipGraphBucketHipGraphReplayPerNodeUs = 0.18;
inline constexpr double kHipGraphBucketHipCaptureBaseUs = 650.0;
inline constexpr double kHipGraphBucketHipCapturePerNodeUs = 12.0;

inline constexpr double kHipGraphBucketCudaEagerLaunchUsPerKernel = 4.5;
inline constexpr double kHipGraphBucketCudaGraphReplayBaseUs = 12.0;
inline constexpr double kHipGraphBucketCudaGraphReplayPerNodeUs = 0.12;
inline constexpr double kHipGraphBucketCudaCaptureBaseUs = 480.0;
inline constexpr double kHipGraphBucketCudaCapturePerNodeUs = 9.0;

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

namespace hip_graph_bucket_detail {

inline const char* read_env_raw(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return nullptr;
#else
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw;
#endif
}

// Strict opt-in: ONLY exact "1" enables.
inline bool env_exact_one(const char* name) noexcept {
    const char* raw = read_env_raw(name);
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

// Strict zero-invariant: unset, empty, "0", "false", "off", or "no" are safe.
inline bool env_is_zero_or_unset(const char* name) noexcept {
    const char* raw = read_env_raw(name);
    if (raw == nullptr || raw[0] == '\0') {
        return true;
    }
    return std::strcmp(raw, "0") == 0 ||
           sota_common::ascii_iequals(raw, "false") ||
           sota_common::ascii_iequals(raw, "off") ||
           sota_common::ascii_iequals(raw, "no");
}

inline double positive_normal_or(double v, double fallback) noexcept {
    if (!std::isfinite(v) || v < (std::numeric_limits<double>::min)()) {
        return fallback;
    }
    return v;
}

inline std::uint64_t hash_combine_u64(std::uint64_t seed, std::uint64_t v) noexcept {
    seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u);
    return seed;
}

} // namespace hip_graph_bucket_detail

// ---------------------------------------------------------------------------
// Dynamic Runtime Env Toggles & Policy Invariants (NEVER static-const cached)
// ---------------------------------------------------------------------------

inline bool hip_graph_bucket_enabled() noexcept {
    return hip_graph_bucket_detail::env_exact_one(kHipGraphBucketEnvVar);
}

// Dynamic std::getenv toggle for multi-shape HIP graph caching (NEVER static-const cached).
// Accepts 1/true/on/yes; 0/false/off/no/unset cleanly disables.
inline bool hip_graph_bucket_shape_cache_enabled() noexcept {
    return sota_common::env_flag_enabled(kHipGraphBucketShapeCacheEnvVar);
}

// Dynamic std::getenv check for the global STRATA_HIP_GRAPH kill switch (0/false/off/no).
inline bool hip_graph_bucket_global_disabled() noexcept {
    return sota_common::env_flag_explicitly_disabled("STRATA_HIP_GRAPH");
}

// Dynamic std::getenv max-shapes cap (NEVER static-const cached).
// Returns 0 when explicitly disabled via 0/false/off/no; otherwise clamps to [1, 64]
// and caps config_max when set.
inline std::size_t hip_graph_bucket_effective_max_shapes(std::size_t config_max) noexcept {
    const char* raw = hip_graph_bucket_detail::read_env_raw(kHipGraphBucketMaxShapesEnvVar);
    if (raw == nullptr || raw[0] == '\0') {
        return config_max;
    }
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) {
        return config_max;
    }
    if (sv == "0" || sota_common::ascii_iequals(sv, "false") ||
        sota_common::ascii_iequals(sv, "off") || sota_common::ascii_iequals(sv, "no")) {
        return 0u;
    }
    std::uint64_t parsed = 0u;
    for (char c : sv) {
        if (c < '0' || c > '9') {
            return config_max;
        }
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (parsed > ((std::numeric_limits<std::uint64_t>::max)() - d) / 10u) {
            parsed = kHipGraphBucketHardMaxShapes;
            break;
        }
        parsed = parsed * 10u + d;
    }
    if (parsed == 0u) {
        return 0u;
    }
    const std::size_t env_cap = static_cast<std::size_t>(
        parsed > kHipGraphBucketHardMaxShapes ? kHipGraphBucketHardMaxShapes : parsed);
    return (config_max == 0u) ? 0u : std::min<std::size_t>(config_max, env_cap);
}

inline bool hip_graph_bucket_hc_q8_invariant_ok() noexcept {
    return hip_graph_bucket_detail::env_is_zero_or_unset(kHipGraphBucketHcQ8EnvVar);
}

inline bool hip_graph_bucket_kv_fp8_invariant_ok() noexcept {
    return hip_graph_bucket_detail::env_is_zero_or_unset(kHipGraphBucketKvFp8EnvVar);
}

inline bool hip_graph_bucket_zero_ssd_invariant_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kHipGraphBucketZeroSsdPassEnvVar) &&
           hip_graph_bucket_detail::env_is_zero_or_unset(kHipGraphBucketAllowSsdSpillEnvVar);
}

inline bool hip_graph_bucket_gdn_linear_only_invariant_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kHipGraphBucketGdnLinearOnlyEnvVar);
}

// ---------------------------------------------------------------------------
// Public Enums (ODR-safe HipGraphBucket* prefix)
// ---------------------------------------------------------------------------

enum class HipGraphBucketBackend : std::uint8_t {
    HipRx7800XtGfx1101 = 0, // AMD RX 7800 XT (16 GiB, ROCm hipGraph)
    CudaRtx3060Sm86    = 1, // NVIDIA RTX 3060 (12 GiB, CUDA cudaGraph)
    HipGeneric         = 2, // Generic ROCm/HIP device
    CudaGeneric        = 3  // Generic NVIDIA CUDA device
};

// Model-agnostic architecture family tag (purely informational; no branching on model names).
enum class HipGraphBucketArchFamily : std::uint8_t {
    GenericUnknown = 0,
    Dense          = 1,
    MoE            = 2,
    GQA            = 3,
    MLA            = 4,
    Hybrid         = 5
};

enum class HipGraphBucketKvDtype : std::uint8_t {
    Fp16    = 0,
    Bf16    = 1,
    Fp32    = 2,
    Int8Q8  = 3,
    Int4Q4  = 4,
    Fp8E4M3 = 5, // Forbidden by STRATA_KV_FP8=0 invariant
    Fp8E5M2 = 6  // Forbidden by STRATA_KV_FP8=0 invariant
};

inline constexpr bool hip_graph_bucket_is_valid_non_fp8_kv_dtype(
    HipGraphBucketKvDtype dtype) noexcept {
    switch (dtype) {
        case HipGraphBucketKvDtype::Fp16:
        case HipGraphBucketKvDtype::Bf16:
        case HipGraphBucketKvDtype::Fp32:
        case HipGraphBucketKvDtype::Int8Q8:
        case HipGraphBucketKvDtype::Int4Q4:
            return true;
        case HipGraphBucketKvDtype::Fp8E4M3:
        case HipGraphBucketKvDtype::Fp8E5M2:
        default:
            return false;
    }
}

enum class HipGraphBucketUnsafeOpFlags : std::uint32_t {
    None                 = 0u,
    DynamicHostSync      = 1u << 0u, // hipStreamSynchronize / cudaStreamSynchronize mid-step
    HostAllocation       = 1u << 1u, // dynamic host/pinned malloc during step
    UnsupportedOp        = 1u << 2u, // capture-incompatible kernel or CPU fallback op
    DynamicShapeDispatch = 1u << 3u, // data-dependent D2H shape readback (e.g. unpadded dynamic routing)
    ExternalCallback     = 1u << 4u  // host callback or IPC barrier during capture
};

inline constexpr HipGraphBucketUnsafeOpFlags operator|(
    HipGraphBucketUnsafeOpFlags a,
    HipGraphBucketUnsafeOpFlags b) noexcept {
    return static_cast<HipGraphBucketUnsafeOpFlags>(
        static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}

inline constexpr HipGraphBucketUnsafeOpFlags operator&(
    HipGraphBucketUnsafeOpFlags a,
    HipGraphBucketUnsafeOpFlags b) noexcept {
    return static_cast<HipGraphBucketUnsafeOpFlags>(
        static_cast<std::uint32_t>(a) & static_cast<std::uint32_t>(b));
}

inline constexpr bool hip_graph_bucket_has_unsafe_flag(
    HipGraphBucketUnsafeOpFlags mask,
    HipGraphBucketUnsafeOpFlags flag) noexcept {
    return (static_cast<std::uint32_t>(mask) & static_cast<std::uint32_t>(flag)) != 0u;
}

enum class HipGraphBucketAction : std::uint8_t {
    BypassEnvDisabled    = 0,
    ReplayCachedGraph    = 1,
    CaptureAndCacheGraph = 2,
    FallbackEager        = 3,
    RejectedInvariant    = 4
};

enum class HipGraphBucketFallbackReason : std::uint8_t {
    None                        = 0,
    EnvDisabled                 = 1,
    InvalidRequest              = 2,
    HcQ8InvariantViolation      = 3,
    KvFp8InvariantViolation     = 4,
    SsdSpillInvariantViolation  = 5,
    UnsafeDynamicHostSync       = 6,
    UnsafeHostAllocation        = 7,
    UnsafeUnsupportedOp         = 8,
    UnsafeDynamicShapeDispatch  = 9,
    UnsafeExternalCallback      = 10,
    UnsafeMultipleOps           = 11,
    BatchExceedsMaxBucket       = 12,
    KvExceedsMaxBucket          = 13,
    PaddingWasteExceeded        = 14,
    GraphExceedsVramBudget      = 15,
    InsufficientLaunchSavings   = 16,
    GdnLinearOnlyInvariantViolation = 17
};

// ---------------------------------------------------------------------------
// Public Data Structures (ODR-safe HipGraphBucket* prefix)
// ---------------------------------------------------------------------------

struct HipGraphBucketKey {
    std::uint32_t batch_bucket = 0u;
    std::uint32_t kv_bucket = 0u;
    std::uint64_t topology_signature = 0u; // Model-agnostic graph structure hash
    std::uint32_t stream_mask = 1u;        // Active stream topology bitmask
    std::uint16_t kv_dtype_tag = 0u;       // Encoded KV dtype tag
    std::uint16_t flags_tag = 0u;          // Extra execution mode tag (e.g. decode vs chunked)
    std::uint64_t residency_gen = 0u;      // Expert/weight residency generation
    std::uint8_t  spec_mode = 0u;          // 0=decode, 1=mtp_verify, 2=spec_verify, 3=prefill
    std::uint64_t active_lora_hash = 0u;   // Active LoRA adapter hash (0 = none)
    std::uint64_t pointer_signature = 0u;  // Device pointer / KV-base fingerprint

    bool operator==(const HipGraphBucketKey& rhs) const noexcept {
        return batch_bucket == rhs.batch_bucket &&
               kv_bucket == rhs.kv_bucket &&
               topology_signature == rhs.topology_signature &&
               stream_mask == rhs.stream_mask &&
               kv_dtype_tag == rhs.kv_dtype_tag &&
               flags_tag == rhs.flags_tag &&
               residency_gen == rhs.residency_gen &&
               spec_mode == rhs.spec_mode &&
               active_lora_hash == rhs.active_lora_hash &&
               pointer_signature == rhs.pointer_signature;
    }
};

struct HipGraphBucketKeyHash {
    std::size_t operator()(const HipGraphBucketKey& k) const noexcept {
        std::uint64_t h = 0x517cc1b727220a95ULL;
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.batch_bucket);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.kv_bucket);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.topology_signature);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.stream_mask);
        h = hip_graph_bucket_detail::hash_combine_u64(
            h, (static_cast<std::uint64_t>(k.kv_dtype_tag) << 16u) | k.flags_tag);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.residency_gen);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.spec_mode);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.active_lora_hash);
        h = hip_graph_bucket_detail::hash_combine_u64(h, k.pointer_signature);
        return static_cast<std::size_t>(h);
    }
};

struct HipGraphBucketConfig {
    HipGraphBucketBackend backend = HipGraphBucketBackend::HipRx7800XtGfx1101;
    std::uint64_t vram_metadata_budget_bytes = kHipGraphBucketRx7800XtDefaultBudgetBytes;
    std::uint64_t vram_cap_bytes = kHipGraphBucketRx7800XtDisplayCapBytes; // 15360 MiB display-active safe cap
    std::size_t max_cached_graphs = kHipGraphBucketDefaultMaxCachedGraphs;

    // Exact padding-waste guard: combined padded work ratio (B'*K' - B*K) / (B*K)
    // must be <= max_pad_ratio.
    double max_pad_ratio = kHipGraphBucketDefaultMaxPadRatio;

    // Optional sorted custom KV-length buckets. If empty, uses kHipGraphBucketDefaultKvLengths.
    std::vector<std::uint32_t> custom_kv_buckets{};

    // Optional linear KV quantization step (when > 0 and custom_kv_buckets is empty,
    // quantizes kv_seq_len up to multiples of kv_quantum_step up to max_kv_length).
    std::uint32_t kv_quantum_step = 0u;
    std::uint32_t kv_quantum_max = 131072u;

    // Per-graph VRAM metadata estimation parameters (0 = use backend defaults).
    std::uint64_t base_graph_meta_bytes = 0u;
    std::uint64_t per_node_meta_bytes = 0u;

    // CPU launch-overhead calibration overrides (<= 0.0 = use backend defaults).
    double eager_launch_us_per_kernel = 0.0;
    double graph_replay_base_us = 0.0;
    double graph_replay_per_node_us = 0.0;
    double graph_capture_base_us = 0.0;
    double graph_capture_per_node_us = 0.0;

    // Profitability guard: if > 0.0, requires net_cpu_savings_us >= min_net_savings_us.
    double min_net_savings_us = 0.0;
};

struct HipGraphBucketRequest {
    HipGraphBucketArchFamily arch_family = HipGraphBucketArchFamily::GenericUnknown;
    std::uint32_t batch_size = 1u;
    std::uint32_t kv_seq_len = 0u;
    std::uint32_t num_kernels = 0u;          // Total kernel launches in the captured region
    std::uint64_t topology_signature = 0u;   // Generic hash of active op/layer topology
    std::uint32_t stream_mask = 1u;
    std::uint16_t flags_tag = 0u;

    // Optional explicit metadata size override (0 = estimate from num_kernels + backend).
    std::uint64_t explicit_graph_meta_bytes = 0u;

    // Capture-safety flags for current step.
    HipGraphBucketUnsafeOpFlags unsafe_op_flags = HipGraphBucketUnsafeOpFlags::None;

    // Shape-specific cache key & live VRAM headroom fields (Roadmap #18).
    std::uint64_t residency_gen = 0u;
    std::uint8_t  spec_mode = 0u;          // 0=decode, 1=mtp_verify, 2=spec_verify, 3=prefill
    std::uint64_t active_lora_hash = 0u;
    std::uint64_t pointer_signature = 0u;
    std::uint64_t live_vram_used_bytes = 0u; // Optional live VRAM footprint for 15360 MiB cap check

    // Policy & invariant fields.
    HipGraphBucketKvDtype kv_dtype = HipGraphBucketKvDtype::Fp16;
    bool hc_q8_requested = false;
    std::uint64_t ssd_spill_bytes = 0u;
    bool allow_ssd_spill = false;
};

struct HipGraphBucketSelection {
    bool valid = false;
    std::uint32_t actual_batch = 0u;
    std::uint32_t bucket_batch = 0u;
    std::uint32_t actual_kv_len = 0u;
    std::uint32_t bucket_kv_len = 0u;
    double batch_pad_ratio = 0.0;
    double kv_pad_ratio = 0.0;
    double combined_pad_ratio = 0.0;
    bool pad_ratio_ok = false;
    HipGraphBucketFallbackReason reject_reason = HipGraphBucketFallbackReason::None;
};

struct HipGraphBucketOverheadEstimate {
    std::uint32_t num_kernels = 0u;
    double eager_cpu_launch_us = 0.0;
    double graph_replay_cpu_us = 0.0;
    double net_cpu_savings_us = 0.0;
    double reduction_percent = 0.0;
    double estimated_capture_us = 0.0;
    std::uint32_t breakeven_replays = 0u;
    bool profitable = false;
};

struct HipGraphBucketCacheEntry {
    HipGraphBucketKey key{};
    std::uint64_t graph_handle_id = 0u;
    std::uint64_t vram_metadata_bytes = 0u;
    std::uint64_t capture_tick = 0u;
    std::uint64_t last_used_tick = 0u;
    std::uint64_t replay_count = 0u;
};

struct HipGraphBucketCacheStats {
    std::size_t entry_count = 0u;
    std::size_t max_entries = 0u;
    std::uint64_t current_vram_bytes = 0u;
    std::uint64_t peak_vram_bytes = 0u;
    std::uint64_t vram_budget_bytes = 0u;
    std::uint64_t hits = 0u;
    std::uint64_t misses = 0u;
    std::uint64_t captures = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t invalidations = 0u;
    std::uint64_t eager_fallbacks = 0u;
    std::uint64_t invariant_rejections = 0u;
    std::uint64_t ssd_spill_bytes = 0u; // Strictly 0 (0-SSD PASS)
    double cumulative_cpu_savings_us = 0.0;
};

struct HipGraphBucketDecision {
    HipGraphBucketAction action = HipGraphBucketAction::BypassEnvDisabled;
    HipGraphBucketFallbackReason reason = HipGraphBucketFallbackReason::None;
    bool env_enabled = false;
    bool invariants_ok = false;
    bool cache_hit = false;
    std::uint64_t graph_handle_id = 0u;
    std::uint64_t estimated_vram_meta_bytes = 0u;
    std::uint64_t evicted_count_this_step = 0u;
    std::uint64_t ssd_spill_bytes = 0u; // Strictly 0 (0-SSD PASS)
    HipGraphBucketUnsafeOpFlags unsafe_op_flags = HipGraphBucketUnsafeOpFlags::None;
    HipGraphBucketKey key{};
    HipGraphBucketSelection bucket{};
    HipGraphBucketOverheadEstimate overhead{};
};

// ---------------------------------------------------------------------------
// Preset Config Builders
// ---------------------------------------------------------------------------

inline HipGraphBucketConfig hip_graph_bucket_make_preset_config(
    HipGraphBucketBackend backend) noexcept {
    HipGraphBucketConfig cfg{};
    cfg.backend = backend;
    cfg.max_pad_ratio = kHipGraphBucketDefaultMaxPadRatio;
    cfg.max_cached_graphs = kHipGraphBucketDefaultMaxCachedGraphs;
    switch (backend) {
        case HipGraphBucketBackend::HipRx7800XtGfx1101:
        case HipGraphBucketBackend::HipGeneric:
            cfg.vram_metadata_budget_bytes = kHipGraphBucketRx7800XtDefaultBudgetBytes;
            cfg.vram_cap_bytes = kHipGraphBucketRx7800XtDisplayCapBytes;
            break;
        case HipGraphBucketBackend::CudaRtx3060Sm86:
        case HipGraphBucketBackend::CudaGeneric:
            cfg.vram_metadata_budget_bytes = kHipGraphBucketRtx3060DefaultBudgetBytes;
            cfg.vram_cap_bytes = kHipGraphBucketRtx3060VramBytes;
            break;
        default:
            cfg.backend = HipGraphBucketBackend::HipRx7800XtGfx1101;
            cfg.vram_metadata_budget_bytes = kHipGraphBucketRx7800XtDefaultBudgetBytes;
            break;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Stateless Helpers: Bucket Selection, Metadata Cost, Overhead Estimator
// ---------------------------------------------------------------------------

inline bool hip_graph_bucket_is_hip_backend(HipGraphBucketBackend backend) noexcept {
    return backend == HipGraphBucketBackend::HipRx7800XtGfx1101 ||
           backend == HipGraphBucketBackend::HipGeneric;
}

inline std::uint64_t hip_graph_bucket_estimate_meta_bytes(
    const HipGraphBucketConfig& cfg,
    std::uint32_t num_kernels,
    std::uint64_t explicit_override_bytes = 0u) noexcept {
    if (explicit_override_bytes > 0u) {
        return explicit_override_bytes;
    }
    const bool is_hip = hip_graph_bucket_is_hip_backend(cfg.backend);
    const std::uint64_t base_bytes = (cfg.base_graph_meta_bytes > 0u)
        ? cfg.base_graph_meta_bytes
        : (is_hip ? kHipGraphBucketHipBaseMetaBytes : kHipGraphBucketCudaBaseMetaBytes);
    const std::uint64_t per_node = (cfg.per_node_meta_bytes > 0u)
        ? cfg.per_node_meta_bytes
        : (is_hip ? kHipGraphBucketHipPerNodeMetaBytes : kHipGraphBucketCudaPerNodeMetaBytes);
    return sota_common::saturating_add_u64(
        base_bytes,
        sota_common::saturating_mul_u64(static_cast<std::uint64_t>(num_kernels), per_node));
}

inline HipGraphBucketOverheadEstimate hip_graph_bucket_estimate_cpu_overhead(
    const HipGraphBucketConfig& cfg,
    std::uint32_t num_kernels) noexcept {
    HipGraphBucketOverheadEstimate est{};
    est.num_kernels = num_kernels;
    if (num_kernels == 0u) {
        return est;
    }
    const bool is_hip = hip_graph_bucket_is_hip_backend(cfg.backend);
    const double eager_per_k = hip_graph_bucket_detail::positive_normal_or(
        cfg.eager_launch_us_per_kernel,
        is_hip ? kHipGraphBucketHipEagerLaunchUsPerKernel
               : kHipGraphBucketCudaEagerLaunchUsPerKernel);
    const double replay_base = hip_graph_bucket_detail::positive_normal_or(
        cfg.graph_replay_base_us,
        is_hip ? kHipGraphBucketHipGraphReplayBaseUs
               : kHipGraphBucketCudaGraphReplayBaseUs);
    const double replay_per_n = hip_graph_bucket_detail::positive_normal_or(
        cfg.graph_replay_per_node_us,
        is_hip ? kHipGraphBucketHipGraphReplayPerNodeUs
               : kHipGraphBucketCudaGraphReplayPerNodeUs);
    const double capture_base = hip_graph_bucket_detail::positive_normal_or(
        cfg.graph_capture_base_us,
        is_hip ? kHipGraphBucketHipCaptureBaseUs
               : kHipGraphBucketCudaCaptureBaseUs);
    const double capture_per_n = hip_graph_bucket_detail::positive_normal_or(
        cfg.graph_capture_per_node_us,
        is_hip ? kHipGraphBucketHipCapturePerNodeUs
               : kHipGraphBucketCudaCapturePerNodeUs);

    const double k_f = static_cast<double>(num_kernels);
    est.eager_cpu_launch_us = sota_common::sanitize_finite_f64(k_f * eager_per_k, 0.0);
    est.graph_replay_cpu_us = sota_common::sanitize_finite_f64(replay_base + k_f * replay_per_n, 0.0);
    est.net_cpu_savings_us = sota_common::sanitize_finite_f64(
        est.eager_cpu_launch_us - est.graph_replay_cpu_us, 0.0);
    if (est.eager_cpu_launch_us > 0.0) {
        est.reduction_percent = sota_common::sanitize_finite_f64(
            (est.net_cpu_savings_us / est.eager_cpu_launch_us) * 100.0, 0.0);
    }
    est.estimated_capture_us = sota_common::sanitize_finite_f64(capture_base + k_f * capture_per_n, 0.0);
    if (est.net_cpu_savings_us > 0.0) {
        est.profitable = std::isfinite(cfg.min_net_savings_us) &&
                         (est.net_cpu_savings_us >= cfg.min_net_savings_us);
        const double raw_replays = std::ceil(est.estimated_capture_us / est.net_cpu_savings_us);
        constexpr double kMaxU32 = static_cast<double>((std::numeric_limits<std::uint32_t>::max)());
        if (!std::isfinite(raw_replays) || raw_replays >= kMaxU32) {
            est.breakeven_replays = (std::numeric_limits<std::uint32_t>::max)();
        } else if (raw_replays >= 1.0) {
            est.breakeven_replays = static_cast<std::uint32_t>(raw_replays);
        } else {
            est.breakeven_replays = 1u;
        }
    } else {
        est.profitable = false;
        est.breakeven_replays = 0u;
    }
    return est;
}

inline HipGraphBucketSelection hip_graph_bucket_select_bucket(
    const HipGraphBucketConfig& cfg,
    std::uint32_t batch_size,
    std::uint32_t kv_seq_len) noexcept {
    HipGraphBucketSelection sel{};
    sel.actual_batch = batch_size;
    sel.actual_kv_len = kv_seq_len;

    if (batch_size == 0u) {
        sel.reject_reason = HipGraphBucketFallbackReason::InvalidRequest;
        return sel;
    }

    // 1. Select batch bucket: exact {1, 2, 3, 4} when shape-specific cache is active
    //    (prevents MTP spec-verify n_tok=3 from padding to 4 or thrashing), else {1, 2, 4, 8, 16, 32, 64}.
    std::uint32_t chosen_batch = 0u;
    if (hip_graph_bucket_shape_cache_enabled() && batch_size <= 4u) {
        chosen_batch = batch_size;
    } else {
        for (std::uint32_t b : kHipGraphBucketBatchSizes) {
            if (batch_size <= b) {
                chosen_batch = b;
                break;
            }
        }
    }
    if (chosen_batch == 0u) {
        sel.reject_reason = HipGraphBucketFallbackReason::BatchExceedsMaxBucket;
        return sel;
    }
    sel.bucket_batch = chosen_batch;

    // 2. Select quantized KV-length bucket.
    std::uint32_t chosen_kv = 0u;
    if (kv_seq_len == 0u) {
        chosen_kv = 0u;
    } else if (!cfg.custom_kv_buckets.empty()) {
        for (std::uint32_t kv_b : cfg.custom_kv_buckets) {
            if (kv_b >= kv_seq_len && (chosen_kv == 0u || kv_b < chosen_kv)) {
                chosen_kv = kv_b;
            }
        }
        if (chosen_kv == 0u) {
            sel.reject_reason = HipGraphBucketFallbackReason::KvExceedsMaxBucket;
            return sel;
        }
    } else if (cfg.kv_quantum_step > 0u) {
        if (kv_seq_len > cfg.kv_quantum_max) {
            sel.reject_reason = HipGraphBucketFallbackReason::KvExceedsMaxBucket;
            return sel;
        }
        const std::uint64_t step = cfg.kv_quantum_step;
        const std::uint64_t q = ((static_cast<std::uint64_t>(kv_seq_len) + step - 1ULL) / step) * step;
        if (q > cfg.kv_quantum_max) {
            chosen_kv = cfg.kv_quantum_max;
        } else {
            chosen_kv = static_cast<std::uint32_t>(q);
        }
    } else {
        for (std::uint32_t kv_b : kHipGraphBucketDefaultKvLengths) {
            if (kv_seq_len <= kv_b) {
                chosen_kv = kv_b;
                break;
            }
        }
        if (chosen_kv == 0u) {
            sel.reject_reason = HipGraphBucketFallbackReason::KvExceedsMaxBucket;
            return sel;
        }
    }
    sel.bucket_kv_len = chosen_kv;

    // 3. Exact padding-waste computation.
    sel.batch_pad_ratio =
        static_cast<double>(chosen_batch - batch_size) / static_cast<double>(batch_size);
    if (kv_seq_len > 0u) {
        sel.kv_pad_ratio =
            static_cast<double>(chosen_kv - kv_seq_len) / static_cast<double>(kv_seq_len);
        const double actual_work =
            static_cast<double>(batch_size) * static_cast<double>(kv_seq_len);
        const double bucket_work =
            static_cast<double>(chosen_batch) * static_cast<double>(chosen_kv);
        sel.combined_pad_ratio = (bucket_work - actual_work) / actual_work;
    } else {
        sel.kv_pad_ratio = 0.0;
        sel.combined_pad_ratio = sel.batch_pad_ratio;
    }

    const double limit = (cfg.max_pad_ratio >= 0.0 && std::isfinite(cfg.max_pad_ratio))
        ? cfg.max_pad_ratio
        : 0.0;
    // Allow tiny floating-point rounding tolerance (1e-12) for exact boundary equality.
    sel.pad_ratio_ok = (sel.combined_pad_ratio <= limit + 1e-12);
    if (!sel.pad_ratio_ok) {
        sel.valid = false;
        sel.reject_reason = HipGraphBucketFallbackReason::PaddingWasteExceeded;
        return sel;
    }

    sel.valid = true;
    sel.reject_reason = HipGraphBucketFallbackReason::None;
    return sel;
}

inline HipGraphBucketFallbackReason hip_graph_bucket_classify_unsafe_ops(
    HipGraphBucketUnsafeOpFlags flags) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(flags);
    if (bits == 0u) {
        return HipGraphBucketFallbackReason::None;
    }
    // Check if more than one unsafe bit is set.
    if ((bits & (bits - 1u)) != 0u) {
        return HipGraphBucketFallbackReason::UnsafeMultipleOps;
    }
    if (hip_graph_bucket_has_unsafe_flag(flags, HipGraphBucketUnsafeOpFlags::DynamicHostSync)) {
        return HipGraphBucketFallbackReason::UnsafeDynamicHostSync;
    }
    if (hip_graph_bucket_has_unsafe_flag(flags, HipGraphBucketUnsafeOpFlags::HostAllocation)) {
        return HipGraphBucketFallbackReason::UnsafeHostAllocation;
    }
    if (hip_graph_bucket_has_unsafe_flag(flags, HipGraphBucketUnsafeOpFlags::UnsupportedOp)) {
        return HipGraphBucketFallbackReason::UnsafeUnsupportedOp;
    }
    if (hip_graph_bucket_has_unsafe_flag(flags, HipGraphBucketUnsafeOpFlags::DynamicShapeDispatch)) {
        return HipGraphBucketFallbackReason::UnsafeDynamicShapeDispatch;
    }
    if (hip_graph_bucket_has_unsafe_flag(flags, HipGraphBucketUnsafeOpFlags::ExternalCallback)) {
        return HipGraphBucketFallbackReason::UnsafeExternalCallback;
    }
    return HipGraphBucketFallbackReason::UnsafeUnsupportedOp;
}

// ---------------------------------------------------------------------------
// Bounded LRU Captured-Graph Cache & Bucket Planner
// ---------------------------------------------------------------------------

class HipGraphBucketPlanner {
public:
    explicit HipGraphBucketPlanner(
        HipGraphBucketConfig config = hip_graph_bucket_make_preset_config(
            HipGraphBucketBackend::HipRx7800XtGfx1101))
        : config_(std::move(config)) {}

    const HipGraphBucketConfig& config() const noexcept { return config_; }

    HipGraphBucketCacheStats stats() const noexcept {
        HipGraphBucketCacheStats s = stats_;
        s.entry_count = lru_list_.size();
        s.max_entries = config_.max_cached_graphs;
        s.current_vram_bytes = current_vram_bytes_;
        s.peak_vram_bytes = peak_vram_bytes_;
        s.vram_budget_bytes = config_.vram_metadata_budget_bytes;
        s.ssd_spill_bytes = 0u;
        return s;
    }

    bool contains(const HipGraphBucketKey& key) const noexcept {
        return index_.find(key) != index_.end();
    }

    const HipGraphBucketCacheEntry* peek(const HipGraphBucketKey& key) const noexcept {
        const auto it = index_.find(key);
        if (it == index_.end()) {
            return nullptr;
        }
        return &(*it->second);
    }

    void invalidate_all() noexcept {
        stats_.invalidations += lru_list_.size();
        lru_list_.clear();
        index_.clear();
        current_vram_bytes_ = 0u;
    }

    std::size_t invalidate_stale_residency(std::uint64_t current_residency_gen) noexcept {
        return invalidate_matching([current_residency_gen](const HipGraphBucketKey& k) noexcept {
            return k.residency_gen != current_residency_gen;
        });
    }

    std::size_t invalidate_on_kv_grow(std::uint32_t min_valid_kv_bucket) noexcept {
        return invalidate_matching([min_valid_kv_bucket](const HipGraphBucketKey& k) noexcept {
            return k.kv_bucket < min_valid_kv_bucket;
        });
    }

    std::size_t invalidate_on_pointer_change(std::uint64_t current_pointer_signature) noexcept {
        return invalidate_matching([current_pointer_signature](const HipGraphBucketKey& k) noexcept {
            return k.pointer_signature != current_pointer_signature;
        });
    }

    std::size_t invalidate_on_lora_change(std::uint64_t active_lora_hash) noexcept {
        return invalidate_matching([active_lora_hash](const HipGraphBucketKey& k) noexcept {
            return k.active_lora_hash != active_lora_hash;
        });
    }

    std::size_t invalidate_on_kv_grow_or_pointer(std::uint32_t min_valid_kv_bucket,
                                                 std::uint64_t current_pointer_signature) noexcept {
        return invalidate_matching([min_valid_kv_bucket, current_pointer_signature](const HipGraphBucketKey& k) noexcept {
            return k.kv_bucket < min_valid_kv_bucket || k.pointer_signature != current_pointer_signature;
        });
    }

    std::size_t invalidate_by_topology(std::uint64_t topology_signature) noexcept {
        return invalidate_matching([topology_signature](const HipGraphBucketKey& k) noexcept {
            return k.topology_signature == topology_signature;
        });
    }

    // Main planning & cache update entrypoint.
    HipGraphBucketDecision plan_step(const HipGraphBucketRequest& req) {
        HipGraphBucketDecision dec{};
        dec.ssd_spill_bytes = 0u;
        dec.unsafe_op_flags = req.unsafe_op_flags;
        dec.overhead = hip_graph_bucket_estimate_cpu_overhead(config_, req.num_kernels);

        // 1. Dynamic runtime env toggle (NEVER static-const cached; respects global STRATA_HIP_GRAPH=0).
        dec.env_enabled = !hip_graph_bucket_global_disabled() &&
                          (hip_graph_bucket_enabled() || hip_graph_bucket_shape_cache_enabled());
        if (!dec.env_enabled) {
            dec.action = HipGraphBucketAction::BypassEnvDisabled;
            dec.reason = HipGraphBucketFallbackReason::EnvDisabled;
            dec.invariants_ok =
                hip_graph_bucket_hc_q8_invariant_ok() &&
                hip_graph_bucket_kv_fp8_invariant_ok() &&
                hip_graph_bucket_zero_ssd_invariant_ok() &&
                hip_graph_bucket_gdn_linear_only_invariant_ok() &&
                !req.hc_q8_requested &&
                hip_graph_bucket_is_valid_non_fp8_kv_dtype(req.kv_dtype) &&
                req.ssd_spill_bytes == 0u &&
                !req.allow_ssd_spill;
            return dec;
        }

        // 2. Hard Safety & Policy Invariants:
        //    STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, STRATA_GDN_LINEAR_ONLY!=0.
        if (!hip_graph_bucket_hc_q8_invariant_ok() || req.hc_q8_requested) {
            dec.action = HipGraphBucketAction::RejectedInvariant;
            dec.reason = HipGraphBucketFallbackReason::HcQ8InvariantViolation;
            dec.invariants_ok = false;
            ++stats_.invariant_rejections;
            return dec;
        }
        if (!hip_graph_bucket_kv_fp8_invariant_ok() ||
            req.kv_dtype == HipGraphBucketKvDtype::Fp8E4M3 ||
            req.kv_dtype == HipGraphBucketKvDtype::Fp8E5M2) {
            dec.action = HipGraphBucketAction::RejectedInvariant;
            dec.reason = HipGraphBucketFallbackReason::KvFp8InvariantViolation;
            dec.invariants_ok = false;
            ++stats_.invariant_rejections;
            return dec;
        }
        if (!hip_graph_bucket_zero_ssd_invariant_ok() ||
            req.ssd_spill_bytes > 0u || req.allow_ssd_spill) {
            dec.action = HipGraphBucketAction::RejectedInvariant;
            dec.reason = HipGraphBucketFallbackReason::SsdSpillInvariantViolation;
            dec.invariants_ok = false;
            ++stats_.invariant_rejections;
            return dec;
        }
        if (!hip_graph_bucket_gdn_linear_only_invariant_ok()) {
            dec.action = HipGraphBucketAction::RejectedInvariant;
            dec.reason = HipGraphBucketFallbackReason::GdnLinearOnlyInvariantViolation;
            dec.invariants_ok = false;
            ++stats_.invariant_rejections;
            return dec;
        }
        dec.invariants_ok = true;

        // 3. Basic request sanity (including strict KV dtype enum validation).
        if (req.batch_size == 0u || req.num_kernels == 0u ||
            !hip_graph_bucket_is_valid_non_fp8_kv_dtype(req.kv_dtype)) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = HipGraphBucketFallbackReason::InvalidRequest;
            ++stats_.eager_fallbacks;
            return dec;
        }

        // 4. Dynamic eager-launch fallback for capture-unsafe operations.
        const HipGraphBucketFallbackReason unsafe_reason =
            hip_graph_bucket_classify_unsafe_ops(req.unsafe_op_flags);
        if (unsafe_reason != HipGraphBucketFallbackReason::None) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = unsafe_reason;
            ++stats_.eager_fallbacks;
            return dec;
        }

        // 5. Bucket selection + exact padding-waste guard (max_pad_ratio).
        dec.bucket = hip_graph_bucket_select_bucket(config_, req.batch_size, req.kv_seq_len);
        if (!dec.bucket.valid) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = dec.bucket.reject_reason;
            ++stats_.eager_fallbacks;
            return dec;
        }

        // 6. CPU launch-overhead profitability guard (fail-closed on non-finite threshold).
        if (!std::isfinite(config_.min_net_savings_us) ||
            (config_.min_net_savings_us > 0.0 && !dec.overhead.profitable)) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = HipGraphBucketFallbackReason::InsufficientLaunchSavings;
            ++stats_.eager_fallbacks;
            return dec;
        }

        // 7. Build shape-specific cache key: (n_tok/batch, kv_bucket, residency_gen, spec_mode, active_lora_hash, ptr_sig).
        HipGraphBucketKey key{};
        key.batch_bucket = dec.bucket.bucket_batch;
        key.kv_bucket = dec.bucket.bucket_kv_len;
        key.topology_signature = req.topology_signature;
        key.stream_mask = req.stream_mask;
        key.kv_dtype_tag = static_cast<std::uint16_t>(req.kv_dtype);
        key.flags_tag = req.flags_tag;
        key.residency_gen = req.residency_gen;
        key.spec_mode = req.spec_mode;
        key.active_lora_hash = req.active_lora_hash;
        key.pointer_signature = req.pointer_signature;
        dec.key = key;

        ++tick_;

        // 8. Enforce dynamic STRATA_HIP_GRAPH_MAX_SHAPES cap before cache hit or capture.
        const std::size_t effective_max_graphs =
            hip_graph_bucket_effective_max_shapes(config_.max_cached_graphs);
        if (effective_max_graphs == 0u) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = HipGraphBucketFallbackReason::GraphExceedsVramBudget;
            ++stats_.eager_fallbacks;
            return dec;
        }
        std::uint64_t evicted_now = 0u;
        while (lru_list_.size() > effective_max_graphs) {
            evict_lru_tail();
            ++evicted_now;
        }

        // Check bounded LRU captured-graph cache.
        const auto found = index_.find(key);
        if (found != index_.end()) {
            // Promote to MRU (front of list).
            lru_list_.splice(lru_list_.begin(), lru_list_, found->second);
            HipGraphBucketCacheEntry& entry = *found->second;
            entry.last_used_tick = tick_;
            ++entry.replay_count;

            ++stats_.hits;
            if (std::isfinite(dec.overhead.net_cpu_savings_us) &&
                dec.overhead.net_cpu_savings_us > 0.0) {
                stats_.cumulative_cpu_savings_us += dec.overhead.net_cpu_savings_us;
            }

            dec.action = HipGraphBucketAction::ReplayCachedGraph;
            dec.reason = HipGraphBucketFallbackReason::None;
            dec.cache_hit = true;
            dec.graph_handle_id = entry.graph_handle_id;
            dec.estimated_vram_meta_bytes = entry.vram_metadata_bytes;
            dec.evicted_count_this_step = evicted_now;
            return dec;
        }

        // Cache miss: estimate VRAM metadata footprint.
        ++stats_.misses;
        const std::uint64_t meta_bytes = hip_graph_bucket_estimate_meta_bytes(
            config_, req.num_kernels, req.explicit_graph_meta_bytes);
        dec.estimated_vram_meta_bytes = meta_bytes;

        const bool live_vram_exceeds_cap =
            req.live_vram_used_bytes > 0u &&
            (req.live_vram_used_bytes > config_.vram_cap_bytes ||
             meta_bytes > config_.vram_cap_bytes - req.live_vram_used_bytes);
        if (meta_bytes > config_.vram_metadata_budget_bytes ||
            live_vram_exceeds_cap) {
            dec.action = HipGraphBucketAction::FallbackEager;
            dec.reason = HipGraphBucketFallbackReason::GraphExceedsVramBudget;
            dec.evicted_count_this_step = evicted_now;
            ++stats_.eager_fallbacks;
            return dec;
        }

        // Evict LRU entries until both VRAM metadata budget and effective_max_graphs are satisfied.
        while (!lru_list_.empty() &&
               (lru_list_.size() >= effective_max_graphs ||
                current_vram_bytes_ > config_.vram_metadata_budget_bytes - meta_bytes)) {
            evict_lru_tail();
            ++evicted_now;
        }

        // Insert newly captured graph at MRU front.
        HipGraphBucketCacheEntry new_entry{};
        new_entry.key = key;
        new_entry.graph_handle_id = next_handle_id_++;
        new_entry.vram_metadata_bytes = meta_bytes;
        new_entry.capture_tick = tick_;
        new_entry.last_used_tick = tick_;
        new_entry.replay_count = 0u;

        lru_list_.push_front(new_entry);
        try {
            index_.emplace(key, lru_list_.begin());
        } catch (...) {
            lru_list_.pop_front();
            throw;
        }

        current_vram_bytes_ += meta_bytes;
        if (current_vram_bytes_ > peak_vram_bytes_) {
            peak_vram_bytes_ = current_vram_bytes_;
        }
        ++stats_.captures;

        dec.action = HipGraphBucketAction::CaptureAndCacheGraph;
        dec.reason = HipGraphBucketFallbackReason::None;
        dec.cache_hit = false;
        dec.graph_handle_id = new_entry.graph_handle_id;
        dec.evicted_count_this_step = evicted_now;
        return dec;
    }

private:
    void evict_lru_tail() {
        const HipGraphBucketCacheEntry& victim = lru_list_.back();
        current_vram_bytes_ = (current_vram_bytes_ >= victim.vram_metadata_bytes)
            ? (current_vram_bytes_ - victim.vram_metadata_bytes)
            : 0u;
        index_.erase(victim.key);
        lru_list_.pop_back();
        ++stats_.evictions;
    }

    template <typename Pred>
    std::size_t invalidate_matching(Pred&& pred) noexcept {
        std::size_t removed = 0u;
        for (auto it = lru_list_.begin(); it != lru_list_.end();) {
            if (pred(it->key)) {
                current_vram_bytes_ = (current_vram_bytes_ >= it->vram_metadata_bytes)
                    ? (current_vram_bytes_ - it->vram_metadata_bytes)
                    : 0u;
                index_.erase(it->key);
                it = lru_list_.erase(it);
                ++removed;
                ++stats_.invalidations;
            } else {
                ++it;
            }
        }
        return removed;
    }

    HipGraphBucketConfig config_;
    std::list<HipGraphBucketCacheEntry> lru_list_{};
    std::unordered_map<
        HipGraphBucketKey,
        std::list<HipGraphBucketCacheEntry>::iterator,
        HipGraphBucketKeyHash> index_{};
    std::uint64_t current_vram_bytes_ = 0u;
    std::uint64_t peak_vram_bytes_ = 0u;
    std::uint64_t tick_ = 0u;
    std::uint64_t next_handle_id_ = 1u;
    HipGraphBucketCacheStats stats_{};
};


// Wave s11p76: 16 GiB tight-VRAM HIP Graph capture buckets & skippable node filter.
inline constexpr ::strata::gfx1101::ext_wave5::CaptureBucketList
    kHipGraphBucketWave5DefaultBuckets16GiB =
        ::strata::gfx1101::ext_wave5::compute_capture_buckets(16u, true, 1u);

[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::CaptureBucketList
hip_graph_bucket_compute_wave5_capture_buckets(
    std::uint32_t max_num_seqs,
    bool tight_16gb_vram = true,
    std::uint32_t spec_align = 1u) noexcept {
    return ::strata::gfx1101::ext_wave5::compute_capture_buckets(
        max_num_seqs, tight_16gb_vram, spec_align);
}

[[nodiscard]] constexpr std::uint32_t hip_graph_bucket_select_wave5_batch_bucket(
    std::uint32_t actual_batch,
    std::uint32_t max_num_seqs = 16u,
    bool tight_16gb_vram = true,
    std::uint32_t spec_align = 1u) noexcept {
    const auto list = ::strata::gfx1101::ext_wave5::compute_capture_buckets(
        max_num_seqs, tight_16gb_vram, spec_align);
    const std::uint32_t want = (actual_batch == 0u) ? 1u : actual_batch;
    for (std::size_t i = 0u; i < list.count; ++i) {
        if (list.values[i] >= want) {
            return list.values[i];
        }
    }
    return (list.count > 0u) ? list.values[list.count - 1u] : want;
}

[[nodiscard]] constexpr bool hip_graph_bucket_is_skippable_node(
    ::strata::gfx1101::ext_wave5::GraphNodeKind kind) noexcept {
    return ::strata::gfx1101::ext_wave5::is_skippable_graph_node_kind(kind);
}

} // namespace strata::core
