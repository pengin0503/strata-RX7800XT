#pragma once
// engine/include/strata/core/adaptive_attention_autotuner.hpp
//
// Pack 26 Lane 6 — 100% Model-Agnostic Original Novel Hybrid #17:
// Adaptive-Attention-AutoTuner (Universal Split-KV & Wave32/Warp32 Tile Auto-Tuner
// for Any Future Attention Geometry).
//
// Key capabilities:
//   1. 100% model-agnostic geometry support: automatically classifies and tunes
//      for ANY (n_q_heads, n_kv_heads, head_dim, seq_len, batch_size, q_len) —
//      MHA, GQA, MQA, SingleHead, and arbitrary/odd head dims (64, 80, 96, 128,
//      192, 256, 320, 512, etc.) with zero hardcoded model names.
//   2. Analytical occupancy & LDS/Shared-Memory tile scorer selecting
//      (tile_q, tile_kv, split_k, num_stages) for:
//        - AMD RX 7800 XT (gfx1101): 60 CUs, Wave32, 64 KiB LDS, 52 MiB MALL budget
//        - NVIDIA RTX 3060 (sm_86):  28 SMs, Warp32, 48 KiB Shared Mem, 3 MiB L2
//        - Arbitrary future GPU architectures via AdaptiveAttnTuneArchSpec
//   3. Online EMA latency feedback cache keyed by quantized shape signature
//      with bounded LRU capacity and strict NaN/Inf/<=0/feasibility guards so
//      real-hardware measurements refine tile selection over time.
//   4. Dynamic runtime env toggle STRATA_ADAPTIVE_ATTN_AUTOTUNE via
//      adaptive_attn_autotune_enabled() (default OFF; NEVER static-cached).
//   5. Strict invariants:
//        - STRATA_KV_FP8=0 (compile-time & runtime guard; FP8 KV strictly rejected)
//        - STRATA_HC_Q8=0  (compile-time & runtime guard)
//        - 0-SSD PASS      (zero disk/NVMe spill; any SSD spill strictly rejected)
//
// Header-only C++20 in namespace strata::core with unique AdaptiveAttnTune* /
// kAdaptiveAttnTune* symbols (zero ODR collisions).

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "Adaptive-Attention-AutoTuner invariant violated: STRATA_KV_FP8 must be 0.");

#ifndef STRATA_HC_Q8
#define STRATA_HC_Q8 0
#endif
static_assert(STRATA_HC_Q8 == 0,
              "Adaptive-Attention-AutoTuner invariant violated: STRATA_HC_Q8 must be 0.");

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Environment variable names & architectural constants (unique kAdaptiveAttnTune*)
// ---------------------------------------------------------------------------
inline constexpr const char* kAdaptiveAttnTuneEnvToggle = "STRATA_ADAPTIVE_ATTN_AUTOTUNE";
inline constexpr const char* kAdaptiveAttnTuneEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kAdaptiveAttnTuneEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kAdaptiveAttnTuneEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kAdaptiveAttnTuneEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";

inline constexpr std::uint32_t kAdaptiveAttnTuneWaveWidth = 32u;

// AMD RX 7800 XT (gfx1101 / RDNA 3) hardware constants.
inline constexpr std::uint32_t kAdaptiveAttnTuneRx7800XtCus = 60u;
inline constexpr std::uint32_t kAdaptiveAttnTuneRx7800XtLdsBytes = 65536u;          // 64 KiB LDS
inline constexpr std::uint32_t kAdaptiveAttnTuneRx7800XtMaxWavesPerCu = 32u;        // Wave32
inline constexpr std::uint32_t kAdaptiveAttnTuneRx7800XtMaxBlocksPerCu = 16u;
inline constexpr std::uint64_t kAdaptiveAttnTuneRx7800XtMallBudgetBytes = 52ULL << 20;    // 52 MiB MALL budget
inline constexpr std::uint64_t kAdaptiveAttnTuneRx7800XtMallPhysicalBytes = 64ULL << 20;  // 64 MiB physical MALL
inline constexpr double kAdaptiveAttnTuneRx7800XtBwGbps = 624.0;
inline constexpr double kAdaptiveAttnTuneRx7800XtFp16Tflops = 37.3;

// NVIDIA RTX 3060 (sm_86 / Ampere) hardware constants.
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060Sms = 28u;
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060SharedMemBytes = 49152u;     // 48 KiB Shared Mem
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060SharedMemPerSmBytes = 102400u;
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060MaxWarpsPerSm = 48u;         // Warp32
inline constexpr std::uint32_t kAdaptiveAttnTuneRtx3060MaxBlocksPerSm = 16u;
inline constexpr std::uint64_t kAdaptiveAttnTuneRtx3060L2Bytes = 3ULL << 20;        // 3 MiB L2
inline constexpr double kAdaptiveAttnTuneRtx3060BwGbps = 360.0;
inline constexpr double kAdaptiveAttnTuneRtx3060Fp16Tflops = 51.0;

// Geometry, search space, and cache bounds.
inline constexpr std::uint32_t kAdaptiveAttnTuneMaxHeadDim = 1024u;
inline constexpr std::uint32_t kAdaptiveAttnTuneMaxSplitK = 64u;
inline constexpr std::uint32_t kAdaptiveAttnTuneMaxStages = 3u;
inline constexpr double kAdaptiveAttnTuneDefaultEmaAlpha = 0.30;
inline constexpr std::size_t kAdaptiveAttnTuneDefaultMaxCacheEntries = 256u;
inline constexpr std::size_t kAdaptiveAttnTuneMaxCacheEntries = 4096u;
inline constexpr std::size_t kAdaptiveAttnTuneMaxTilesPerShape = 16u;

namespace adaptive_attn_tune_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline bool env_one_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '1' && v[1] == '\0';
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t num, std::uint32_t den) noexcept {
    if (den == 0u || num == 0u) {
        return 0u;
    }
    return 1u + ((num - 1u) / den);
}

inline constexpr std::uint32_t align_up_u32(std::uint32_t val, std::uint32_t align) noexcept {
    if (align <= 1u) {
        return val;
    }
    const std::uint32_t rem = val % align;
    if (rem == 0u) {
        return val;
    }
    const std::uint32_t add = align - rem;
    return (val > std::numeric_limits<std::uint32_t>::max() - add)
               ? std::numeric_limits<std::uint32_t>::max()
               : (val + add);
}

inline constexpr std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

// Quantize a positive integer into power-of-2 / fine buckets for shape signature caching.
inline constexpr std::uint32_t quantize_seq_bucket(std::uint32_t seq_len) noexcept {
    if (seq_len == 0u) {
        return 0u;
    }
    if (seq_len <= 128u) {
        return align_up_u32(seq_len, 32u);
    }
    if (seq_len <= 1024u) {
        return align_up_u32(seq_len, 128u);
    }
    // Power-of-2 ceiling for longer sequences (2048, 4096, 8192, ...).
    std::uint32_t b = 1024u;
    while (b < seq_len && b < (1u << 30)) {
        b <<= 1u;
    }
    return b;
}

inline constexpr std::uint32_t quantize_batch_bucket(std::uint32_t batch) noexcept {
    if (batch <= 4u) {
        return batch;
    }
    std::uint32_t b = 4u;
    while (b < batch && b < (1u << 20)) {
        b <<= 1u;
    }
    return b;
}

inline constexpr std::uint32_t quantize_head_dim_bucket(std::uint32_t head_dim) noexcept {
    // Preserve exact multiples of 16 (64, 80, 96, 112, 128, 192, 256, ...).
    return align_up_u32(head_dim, 16u);
}

// Compute bank-conflict-free padded head_dim for 32-bank (128-byte cycle) LDS / Shared Mem.
inline constexpr std::uint32_t compute_padded_head_dim(std::uint32_t head_dim) noexcept {
    const std::uint32_t aligned = align_up_u32(head_dim, 8u);
    // For FP16/BF16 (2 bytes/elem), rows whose byte stride is a multiple of 128 bytes
    // hit bank conflicts on transposed accesses; +8 elements (+16 bytes) breaks the cycle.
    const std::uint32_t row_bytes = aligned * 2u;
    return ((row_bytes % 128u) == 0u) ? (aligned + 8u) : aligned;
}

inline constexpr std::uint64_t fnv1a_mix_u64(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

}  // namespace adaptive_attn_tune_detail

// ---------------------------------------------------------------------------
// Dynamic runtime env toggle & invariant checks (NEVER static-cached)
// ---------------------------------------------------------------------------

// Dynamic env toggle: reads STRATA_ADAPTIVE_ATTN_AUTOTUNE on every call.
// Default OFF; ONLY exact "1" enables.
inline bool adaptive_attn_autotune_enabled() noexcept {
    return env_flag_enabled(kAdaptiveAttnTuneEnvToggle);
}

// Runtime policy guards: strictly enforce STRATA_KV_FP8=0, STRATA_HC_Q8=0, 0-SSD PASS.
inline bool adaptive_attn_tune_kv_fp8_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_zero_or_unset(kAdaptiveAttnTuneEnvKvFp8);
}

inline bool adaptive_attn_tune_hc_q8_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_zero_or_unset(kAdaptiveAttnTuneEnvHcQ8);
}

inline bool adaptive_attn_tune_zero_ssd_policy_ok() noexcept {
    return adaptive_attn_tune_detail::env_zero_or_unset(kAdaptiveAttnTuneEnvAllowSsdSpill) &&
           adaptive_attn_tune_detail::env_one_or_unset(kAdaptiveAttnTuneEnvZeroSsdPass);
}

// ---------------------------------------------------------------------------
// Public Enums (unique AdaptiveAttnTune* prefix)
// ---------------------------------------------------------------------------

enum class AdaptiveAttnTuneArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,  // AMD RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 KiB LDS, 52 MiB MALL)
    Rtx3060Sm86 = 1,      // NVIDIA RTX 3060 (sm_86, 28 SMs, Warp32, 48 KiB Shared Mem)
    Custom = 2            // Future / user-specified GPU architecture
};

enum class AdaptiveAttnTuneLayout : std::uint8_t {
    Invalid = 0,
    Mha = 1,         // n_q_heads == n_kv_heads (> 1)
    Gqa = 2,         // n_q_heads > n_kv_heads && n_kv_heads > 1
    Mqa = 3,         // n_kv_heads == 1 && n_q_heads > 1
    SingleHead = 4   // n_q_heads == 1 && n_kv_heads == 1
};

enum class AdaptiveAttnTuneKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Fp32 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Fp8E4M3 = 5,  // Strictly forbidden under STRATA_KV_FP8=0
    Fp8E5M2 = 6   // Strictly forbidden under STRATA_KV_FP8=0
};

enum class AdaptiveAttnTuneStatus : std::uint8_t {
    Ok = 0,
    DisabledFallback = 1,
    InvalidGeometry = 2,
    InvalidArch = 3,
    RejectedFp8Kv = 4,
    RejectedHcQ8 = 5,
    RejectedSsdSpill = 6,
    NoFeasibleTile = 7,
    InvalidMeasurement = 8
};

enum class AdaptiveAttnTuneSelectionSource : std::uint8_t {
    Analytical = 0,
    EmaFeedbackCache = 1,
    DisabledBaseline = 2
};

inline constexpr bool adaptive_attn_tune_is_fp8_dtype(AdaptiveAttnTuneKvDtype dtype) noexcept {
    return dtype == AdaptiveAttnTuneKvDtype::Fp8E4M3 ||
           dtype == AdaptiveAttnTuneKvDtype::Fp8E5M2;
}

inline constexpr double adaptive_attn_tune_kv_bytes_per_elem(AdaptiveAttnTuneKvDtype dtype) noexcept {
    switch (dtype) {
        case AdaptiveAttnTuneKvDtype::Fp16:
        case AdaptiveAttnTuneKvDtype::Bf16:
            return 2.0;
        case AdaptiveAttnTuneKvDtype::Fp32:
            return 4.0;
        case AdaptiveAttnTuneKvDtype::Q8_0:
            return 1.0625;  // 34 bytes / 32 elements
        case AdaptiveAttnTuneKvDtype::Q4_0:
            return 0.5625;  // 18 bytes / 32 elements
        case AdaptiveAttnTuneKvDtype::Fp8E4M3:
        case AdaptiveAttnTuneKvDtype::Fp8E5M2:
            return 0.0;  // Rejected
    }
    return 0.0;
}

inline constexpr const char* adaptive_attn_tune_layout_name(AdaptiveAttnTuneLayout layout) noexcept {
    switch (layout) {
        case AdaptiveAttnTuneLayout::Invalid:
            return "Invalid";
        case AdaptiveAttnTuneLayout::Mha:
            return "MHA";
        case AdaptiveAttnTuneLayout::Gqa:
            return "GQA";
        case AdaptiveAttnTuneLayout::Mqa:
            return "MQA";
        case AdaptiveAttnTuneLayout::SingleHead:
            return "SingleHead";
    }
    return "Invalid";
}

inline constexpr const char* adaptive_attn_tune_status_name(AdaptiveAttnTuneStatus status) noexcept {
    switch (status) {
        case AdaptiveAttnTuneStatus::Ok:
            return "Ok";
        case AdaptiveAttnTuneStatus::DisabledFallback:
            return "DisabledFallback";
        case AdaptiveAttnTuneStatus::InvalidGeometry:
            return "InvalidGeometry";
        case AdaptiveAttnTuneStatus::InvalidArch:
            return "InvalidArch";
        case AdaptiveAttnTuneStatus::RejectedFp8Kv:
            return "RejectedFp8Kv";
        case AdaptiveAttnTuneStatus::RejectedHcQ8:
            return "RejectedHcQ8";
        case AdaptiveAttnTuneStatus::RejectedSsdSpill:
            return "RejectedSsdSpill";
        case AdaptiveAttnTuneStatus::NoFeasibleTile:
            return "NoFeasibleTile";
        case AdaptiveAttnTuneStatus::InvalidMeasurement:
            return "InvalidMeasurement";
    }
    return "InvalidGeometry";
}

// ---------------------------------------------------------------------------
// Hardware Architecture Specification
// ---------------------------------------------------------------------------

struct AdaptiveAttnTuneArchSpec {
    AdaptiveAttnTuneArch arch = AdaptiveAttnTuneArch::Rx7800XtGfx1101;
    const char* arch_name = "gfx1101";
    std::uint32_t compute_units = kAdaptiveAttnTuneRx7800XtCus;
    std::uint32_t wave_width = kAdaptiveAttnTuneWaveWidth;
    std::uint32_t lds_bytes_per_block = kAdaptiveAttnTuneRx7800XtLdsBytes;
    std::uint32_t lds_bytes_per_cu = kAdaptiveAttnTuneRx7800XtLdsBytes;
    std::uint32_t max_waves_per_cu = kAdaptiveAttnTuneRx7800XtMaxWavesPerCu;
    std::uint32_t max_blocks_per_cu = kAdaptiveAttnTuneRx7800XtMaxBlocksPerCu;
    std::uint64_t cache_budget_bytes = kAdaptiveAttnTuneRx7800XtMallBudgetBytes;
    double mem_bandwidth_gbps = kAdaptiveAttnTuneRx7800XtBwGbps;
    double compute_tflops_fp16 = kAdaptiveAttnTuneRx7800XtFp16Tflops;
    double cache_bw_multiplier = 2.20;          // Effective BW boost for MALL/L2 resident KV
    double split_k_reduce_overhead_us = 1.80;   // Reduction kernel launch + sync cost

    static constexpr AdaptiveAttnTuneArchSpec rx7800xt_gfx1101() noexcept {
        AdaptiveAttnTuneArchSpec spec{};
        spec.arch = AdaptiveAttnTuneArch::Rx7800XtGfx1101;
        spec.arch_name = "gfx1101";
        spec.compute_units = kAdaptiveAttnTuneRx7800XtCus;
        spec.wave_width = kAdaptiveAttnTuneWaveWidth;
        spec.lds_bytes_per_block = kAdaptiveAttnTuneRx7800XtLdsBytes;
        spec.lds_bytes_per_cu = kAdaptiveAttnTuneRx7800XtLdsBytes;
        spec.max_waves_per_cu = kAdaptiveAttnTuneRx7800XtMaxWavesPerCu;
        spec.max_blocks_per_cu = kAdaptiveAttnTuneRx7800XtMaxBlocksPerCu;
        spec.cache_budget_bytes = kAdaptiveAttnTuneRx7800XtMallBudgetBytes;
        spec.mem_bandwidth_gbps = kAdaptiveAttnTuneRx7800XtBwGbps;
        spec.compute_tflops_fp16 = kAdaptiveAttnTuneRx7800XtFp16Tflops;
        spec.cache_bw_multiplier = 2.20;
        spec.split_k_reduce_overhead_us = 1.80;
        return spec;
    }

    static constexpr AdaptiveAttnTuneArchSpec rtx3060_sm86() noexcept {
        AdaptiveAttnTuneArchSpec spec{};
        spec.arch = AdaptiveAttnTuneArch::Rtx3060Sm86;
        spec.arch_name = "sm_86";
        spec.compute_units = kAdaptiveAttnTuneRtx3060Sms;
        spec.wave_width = kAdaptiveAttnTuneWaveWidth;
        spec.lds_bytes_per_block = kAdaptiveAttnTuneRtx3060SharedMemBytes;
        spec.lds_bytes_per_cu = kAdaptiveAttnTuneRtx3060SharedMemPerSmBytes;
        spec.max_waves_per_cu = kAdaptiveAttnTuneRtx3060MaxWarpsPerSm;
        spec.max_blocks_per_cu = kAdaptiveAttnTuneRtx3060MaxBlocksPerSm;
        spec.cache_budget_bytes = kAdaptiveAttnTuneRtx3060L2Bytes;
        spec.mem_bandwidth_gbps = kAdaptiveAttnTuneRtx3060BwGbps;
        spec.compute_tflops_fp16 = kAdaptiveAttnTuneRtx3060Fp16Tflops;
        spec.cache_bw_multiplier = 1.75;
        spec.split_k_reduce_overhead_us = 2.20;
        return spec;
    }

    static constexpr AdaptiveAttnTuneArchSpec from_arch(AdaptiveAttnTuneArch target) noexcept {
        if (target == AdaptiveAttnTuneArch::Rtx3060Sm86) {
            return rtx3060_sm86();
        }
        return rx7800xt_gfx1101();
    }

    bool is_valid() const noexcept {
        const bool arch_ok =
            arch == AdaptiveAttnTuneArch::Rx7800XtGfx1101 ||
            arch == AdaptiveAttnTuneArch::Rtx3060Sm86 ||
            arch == AdaptiveAttnTuneArch::Custom;
        return arch_ok &&
               compute_units > 0u &&
               wave_width == kAdaptiveAttnTuneWaveWidth &&
               lds_bytes_per_block >= 16384u &&
               lds_bytes_per_cu >= lds_bytes_per_block &&
               max_waves_per_cu > 0u &&
               max_blocks_per_cu > 0u &&
               std::isnormal(mem_bandwidth_gbps) && mem_bandwidth_gbps > 0.0 &&
               std::isnormal(compute_tflops_fp16) && compute_tflops_fp16 > 0.0 &&
               std::isfinite(cache_bw_multiplier) && cache_bw_multiplier >= 1.0 &&
               std::isfinite(split_k_reduce_overhead_us) && split_k_reduce_overhead_us >= 0.0;
    }
};

// ---------------------------------------------------------------------------
// Model-Agnostic Attention Geometry
// ---------------------------------------------------------------------------

struct AdaptiveAttnTuneGeometry {
    std::uint32_t n_q_heads = 0u;
    std::uint32_t n_kv_heads = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t batch_size = 1u;
    std::uint32_t q_len = 1u;  // 1 for autoregressive decode, >1 for prefill
    AdaptiveAttnTuneKvDtype kv_dtype = AdaptiveAttnTuneKvDtype::Fp16;
    bool allow_ssd_spill = false;  // Must remain false (0-SSD PASS)
    bool enable_hc_q8 = false;     // Must remain false (STRATA_HC_Q8=0)

    constexpr AdaptiveAttnTuneLayout classify_layout() const noexcept {
        if (n_q_heads == 0u || n_kv_heads == 0u || n_q_heads < n_kv_heads ||
            (n_q_heads % n_kv_heads) != 0u) {
            return AdaptiveAttnTuneLayout::Invalid;
        }
        if (n_q_heads == 1u && n_kv_heads == 1u) {
            return AdaptiveAttnTuneLayout::SingleHead;
        }
        if (n_q_heads == n_kv_heads) {
            return AdaptiveAttnTuneLayout::Mha;
        }
        if (n_kv_heads == 1u) {
            return AdaptiveAttnTuneLayout::Mqa;
        }
        return AdaptiveAttnTuneLayout::Gqa;
    }

    constexpr std::uint32_t gqa_group_size() const noexcept {
        return (n_kv_heads == 0u || n_q_heads < n_kv_heads || (n_q_heads % n_kv_heads) != 0u)
                   ? 0u
                   : (n_q_heads / n_kv_heads);
    }

    constexpr bool is_decode() const noexcept {
        return q_len == 1u;
    }
};

// ---------------------------------------------------------------------------
// Tile Configuration & Analytical Score
// ---------------------------------------------------------------------------

struct AdaptiveAttnTuneTileConfig {
    std::uint32_t tile_q = 0u;
    std::uint32_t tile_kv = 0u;
    std::uint32_t split_k = 1u;
    std::uint32_t num_stages = 1u;

    constexpr bool operator==(const AdaptiveAttnTuneTileConfig& other) const noexcept = default;
};

struct AdaptiveAttnTuneCandidateScore {
    AdaptiveAttnTuneTileConfig tile{};
    std::uint32_t padded_head_dim = 0u;
    std::uint32_t lds_bytes = 0u;
    std::uint32_t waves_per_block = 0u;
    std::uint32_t blocks_per_cu = 0u;
    std::uint32_t total_grid_ctas = 0u;
    double occupancy = 0.0;
    double cu_saturation = 0.0;
    double wave_tail_efficiency = 0.0;
    double mall_residency_ratio = 0.0;
    double estimated_latency_us = 0.0;
    double analytical_score = 0.0;
    bool feasible = false;
};

// ---------------------------------------------------------------------------
// Quantized Shape Signature Key for Online EMA Latency Cache
// ---------------------------------------------------------------------------

struct AdaptiveAttnTuneShapeKey {
    AdaptiveAttnTuneArch arch = AdaptiveAttnTuneArch::Rx7800XtGfx1101;
    AdaptiveAttnTuneLayout layout = AdaptiveAttnTuneLayout::Invalid;
    AdaptiveAttnTuneKvDtype kv_dtype = AdaptiveAttnTuneKvDtype::Fp16;
    std::uint32_t n_q_heads = 0u;
    std::uint32_t n_kv_heads = 0u;
    std::uint32_t head_dim_bucket = 0u;
    std::uint32_t seq_len_bucket = 0u;
    std::uint32_t batch_bucket = 0u;
    std::uint32_t q_len_bucket = 0u;

    constexpr bool operator==(const AdaptiveAttnTuneShapeKey& other) const noexcept = default;

    constexpr std::uint64_t hash64() const noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(arch));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(layout));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, static_cast<std::uint64_t>(kv_dtype));
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, n_q_heads);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, n_kv_heads);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, head_dim_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, seq_len_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, batch_bucket);
        h = adaptive_attn_tune_detail::fnv1a_mix_u64(h, q_len_bucket);
        return h;
    }

    static constexpr AdaptiveAttnTuneShapeKey from_geometry(
        const AdaptiveAttnTuneArchSpec& arch_spec,
        const AdaptiveAttnTuneGeometry& geom) noexcept {
        AdaptiveAttnTuneShapeKey key{};
        key.arch = arch_spec.arch;
        key.layout = geom.classify_layout();
        key.kv_dtype = geom.kv_dtype;
        key.n_q_heads = geom.n_q_heads;
        key.n_kv_heads = geom.n_kv_heads;
        key.head_dim_bucket = adaptive_attn_tune_detail::quantize_head_dim_bucket(geom.head_dim);
        key.seq_len_bucket = adaptive_attn_tune_detail::quantize_seq_bucket(geom.seq_len);
        key.batch_bucket = adaptive_attn_tune_detail::quantize_batch_bucket(geom.batch_size);
        key.q_len_bucket = adaptive_attn_tune_detail::quantize_seq_bucket(geom.q_len);
        return key;
    }
};

// ---------------------------------------------------------------------------
// EMA Feedback Record, Cache Options/Stats, and Final Plan
// ---------------------------------------------------------------------------

struct AdaptiveAttnTuneFeedbackRecord {
    AdaptiveAttnTuneTileConfig tile{};
    double ema_latency_us = 0.0;
    double min_latency_us = 0.0;
    double max_latency_us = 0.0;
    std::uint64_t sample_count = 0u;
    std::uint64_t last_update_tick = 0u;
};

struct AdaptiveAttnTuneCacheOptions {
    std::size_t max_shape_entries = kAdaptiveAttnTuneDefaultMaxCacheEntries;
    std::size_t max_tiles_per_shape = kAdaptiveAttnTuneMaxTilesPerShape;
    double ema_alpha = kAdaptiveAttnTuneDefaultEmaAlpha;
    std::uint64_t min_samples_to_override = 1u;
};

struct AdaptiveAttnTuneCacheStats {
    std::size_t shape_entries = 0u;
    std::size_t total_tile_records = 0u;
    std::uint64_t total_updates = 0u;
    std::uint64_t rejected_updates = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t cache_hits = 0u;
    std::uint64_t cache_misses = 0u;
};

struct AdaptiveAttnTunePlan {
    AdaptiveAttnTuneStatus status = AdaptiveAttnTuneStatus::Ok;
    AdaptiveAttnTuneSelectionSource source = AdaptiveAttnTuneSelectionSource::Analytical;
    AdaptiveAttnTuneLayout layout = AdaptiveAttnTuneLayout::Invalid;
    AdaptiveAttnTuneShapeKey shape_key{};
    AdaptiveAttnTuneTileConfig chosen_tile{};
    AdaptiveAttnTuneCandidateScore chosen_score{};
    double effective_latency_us = 0.0;
    std::uint64_t feedback_samples = 0u;
    std::uint32_t evaluated_candidates = 0u;
    std::uint32_t feasible_candidates = 0u;
    bool env_enabled = false;
    bool used_autotuner = false;
    bool zero_ssd_pass = true;
    bool kv_fp8_disabled = true;
    bool hc_q8_disabled = true;
};

// ---------------------------------------------------------------------------
// AdaptiveAttnTuneAutoTuner: Analytical Scorer + Bounded Online EMA Cache
// ---------------------------------------------------------------------------

class AdaptiveAttnTuneAutoTuner {
public:
    explicit AdaptiveAttnTuneAutoTuner(
        AdaptiveAttnTuneCacheOptions options = AdaptiveAttnTuneCacheOptions{}) noexcept
        : options_(sanitize_options(options)) {}

    const AdaptiveAttnTuneCacheOptions& options() const noexcept {
        return options_;
    }

    // Validate hardware spec, attention geometry, and strict Strata invariants.
    AdaptiveAttnTuneStatus validate_request(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) const noexcept {
        if (!adaptive_attn_tune_kv_fp8_policy_ok() ||
            adaptive_attn_tune_is_fp8_dtype(geom.kv_dtype)) {
            return AdaptiveAttnTuneStatus::RejectedFp8Kv;
        }
        if (!adaptive_attn_tune_hc_q8_policy_ok() || geom.enable_hc_q8) {
            return AdaptiveAttnTuneStatus::RejectedHcQ8;
        }
        if (!adaptive_attn_tune_zero_ssd_policy_ok() || geom.allow_ssd_spill) {
            return AdaptiveAttnTuneStatus::RejectedSsdSpill;
        }
        if (!arch.is_valid()) {
            return AdaptiveAttnTuneStatus::InvalidArch;
        }
        if (geom.classify_layout() == AdaptiveAttnTuneLayout::Invalid ||
            geom.head_dim == 0u || geom.head_dim > kAdaptiveAttnTuneMaxHeadDim ||
            geom.seq_len == 0u || geom.batch_size == 0u || geom.q_len == 0u ||
            adaptive_attn_tune_kv_bytes_per_elem(geom.kv_dtype) <= 0.0) {
            return AdaptiveAttnTuneStatus::InvalidGeometry;
        }
        return AdaptiveAttnTuneStatus::Ok;
    }

    // Score a single (tile_q, tile_kv, split_k, num_stages) candidate analytically.
    AdaptiveAttnTuneCandidateScore score_candidate(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom,
        const AdaptiveAttnTuneTileConfig& tile) const noexcept {
        AdaptiveAttnTuneCandidateScore out{};
        out.tile = tile;

        if (validate_request(arch, geom) != AdaptiveAttnTuneStatus::Ok) {
            return out;
        }
        if (tile.tile_q == 0u || tile.tile_kv == 0u ||
            tile.split_k == 0u || tile.split_k > kAdaptiveAttnTuneMaxSplitK ||
            tile.num_stages == 0u || tile.num_stages > kAdaptiveAttnTuneMaxStages) {
            return out;
        }
        // Require non-empty splits when split_k > 1 (64-bit product prevents uint32 wrap).
        if (tile.split_k > 1u &&
            static_cast<std::uint64_t>(geom.seq_len) <
                static_cast<std::uint64_t>(tile.split_k) * static_cast<std::uint64_t>(tile.tile_kv)) {
            return out;
        }

        const std::uint32_t padded_hd =
            adaptive_attn_tune_detail::compute_padded_head_dim(geom.head_dim);
        out.padded_head_dim = padded_hd;

        // Wave32 / Warp32 block sizing.
        const std::uint32_t waves_q =
            std::max<std::uint32_t>(1u, adaptive_attn_tune_detail::ceil_div_u32(tile.tile_q, 16u));
        const std::uint32_t waves_kv =
            std::max<std::uint32_t>(1u, std::min<std::uint32_t>(4u, tile.tile_kv / 32u));
        const std::uint32_t waves_per_block =
            std::min<std::uint32_t>(8u, std::max<std::uint32_t>(1u, waves_q * waves_kv));
        out.waves_per_block = waves_per_block;

        // Exact LDS / Shared-Memory footprint model (FP16 working tiles + online softmax scratch).
        // For very large head_dim (>256) with num_stages == 1, FlashAttention reuses a single
        // KV staging buffer sequentially (K for QK^T, then V for PV) to fit in 48/64 KiB.
        const std::uint32_t kv_stage_buffers =
            (tile.num_stages == 1u && geom.head_dim > 256u) ? 1u : (2u * tile.num_stages);

        // In decode mode with small tile_q (<= 16), Q fits in registers; otherwise stage Q in LDS.
        // Compute in uint64_t so huge caller-supplied tile_q/tile_kv cannot wrap uint32_t below cap.
        const std::uint64_t q_lds_bytes64 =
            (geom.is_decode() && tile.tile_q <= 16u)
                ? 0ULL
                : (static_cast<std::uint64_t>(tile.tile_q) *
                   static_cast<std::uint64_t>(padded_hd) * 2ULL);
        const std::uint64_t kv_lds_bytes64 =
            static_cast<std::uint64_t>(kv_stage_buffers) *
            static_cast<std::uint64_t>(tile.tile_kv) *
            static_cast<std::uint64_t>(padded_hd) * 2ULL;
        const std::uint64_t softmax_scratch_bytes64 =
            (static_cast<std::uint64_t>(tile.tile_q) * 2ULL * sizeof(float)) +
            (static_cast<std::uint64_t>(waves_per_block) * kAdaptiveAttnTuneWaveWidth * sizeof(float));

        const std::uint64_t raw_lds_bytes64 =
            q_lds_bytes64 + kv_lds_bytes64 + softmax_scratch_bytes64;
        const std::uint64_t rem256 = raw_lds_bytes64 % 256ULL;
        const std::uint64_t total_lds_bytes64 =
            (rem256 == 0ULL) ? raw_lds_bytes64 : (raw_lds_bytes64 + (256ULL - rem256));
        if (total_lds_bytes64 == 0ULL ||
            total_lds_bytes64 > static_cast<std::uint64_t>(arch.lds_bytes_per_block)) {
            out.lds_bytes = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(total_lds_bytes64, std::numeric_limits<std::uint32_t>::max()));
            return out;  // Exceeds per-block LDS / Shared-Memory hard cap.
        }
        const std::uint32_t total_lds_bytes = static_cast<std::uint32_t>(total_lds_bytes64);
        out.lds_bytes = total_lds_bytes;

        // Occupancy limits: LDS/SMEM per CU/SM, max waves per CU/SM, and register pressure.
        const std::uint32_t lds_limited = arch.lds_bytes_per_cu / total_lds_bytes;
        const std::uint32_t wave_limited = arch.max_waves_per_cu / waves_per_block;

        // Register pressure scales with output accumulators (tile_q_per_wave * head_dim) + scores.
        const std::uint64_t tile_area64 =
            static_cast<std::uint64_t>(tile.tile_q) * static_cast<std::uint64_t>(tile.tile_kv);
        const std::uint64_t regs_per_lane64 =
            32ULL + static_cast<std::uint64_t>(padded_hd / 4u) +
            (tile_area64 / (static_cast<std::uint64_t>(waves_per_block) * 32ULL + 1ULL));
        const std::uint32_t reg_file_waves =
            (regs_per_lane64 > 0ULL && regs_per_lane64 <= 2048ULL)
                ? std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(2048ULL / regs_per_lane64))
                : 1u;
        const std::uint32_t reg_limited =
            std::max<std::uint32_t>(1u, reg_file_waves / waves_per_block);

        const std::uint32_t blocks_per_cu = std::min<std::uint32_t>(
            arch.max_blocks_per_cu,
            std::min<std::uint32_t>(lds_limited, std::min<std::uint32_t>(wave_limited, reg_limited)));
        if (blocks_per_cu == 0u) {
            return out;
        }
        out.blocks_per_cu = blocks_per_cu;

        const double occupancy = std::min(
            1.0,
            (static_cast<double>(blocks_per_cu) * static_cast<double>(waves_per_block)) /
                static_cast<double>(arch.max_waves_per_cu));
        out.occupancy = occupancy;

        // Grid CTAs and CU/SM saturation (saturating 64-bit products prevent wrap to 0).
        const std::uint32_t gqa_group = geom.gqa_group_size();
        const std::uint64_t effective_q_rows =
            static_cast<std::uint64_t>(geom.q_len) * static_cast<std::uint64_t>(gqa_group);
        const std::uint64_t q_tiles =
            1ULL + ((effective_q_rows - 1ULL) / static_cast<std::uint64_t>(tile.tile_q));
        std::uint64_t raw_ctas = adaptive_attn_tune_detail::sat_mul_u64(
            static_cast<std::uint64_t>(geom.batch_size),
            static_cast<std::uint64_t>(geom.n_kv_heads));
        raw_ctas = adaptive_attn_tune_detail::sat_mul_u64(raw_ctas, q_tiles);
        raw_ctas = adaptive_attn_tune_detail::sat_mul_u64(raw_ctas, static_cast<std::uint64_t>(tile.split_k));
        const std::uint32_t total_ctas = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(raw_ctas, std::numeric_limits<std::uint32_t>::max()));
        out.total_grid_ctas = total_ctas;

        const double cu_sat = std::min(
            1.0,
            static_cast<double>(total_ctas) / static_cast<double>(arch.compute_units));
        out.cu_saturation = cu_sat;

        const std::uint64_t total_cu_slots64 = std::max<std::uint64_t>(
            1ULL,
            static_cast<std::uint64_t>(arch.compute_units) * static_cast<std::uint64_t>(blocks_per_cu));
        const std::uint64_t cta_waves64 =
            (total_ctas == 0u) ? 1ULL : (1ULL + ((static_cast<std::uint64_t>(total_ctas) - 1ULL) / total_cu_slots64));
        const double tail_eff =
            static_cast<double>(total_ctas) /
            (static_cast<double>(cta_waves64) * static_cast<double>(total_cu_slots64));
        out.wave_tail_efficiency = std::clamp(tail_eff, 0.05, 1.0);

        // MALL (RX 7800 XT 52 MiB) / L2 (RTX 3060 3 MiB) residency model.
        const double bytes_per_elem = adaptive_attn_tune_kv_bytes_per_elem(geom.kv_dtype);
        const double kv_working_set_bytes =
            static_cast<double>(geom.batch_size) *
            static_cast<double>(geom.n_kv_heads) *
            2.0 *
            static_cast<double>(geom.seq_len) *
            static_cast<double>(geom.head_dim) *
            bytes_per_elem;
        const double mall_ratio =
            (kv_working_set_bytes > 0.0)
                ? std::min(1.0, static_cast<double>(arch.cache_budget_bytes) / kv_working_set_bytes)
                : 1.0;
        out.mall_residency_ratio = mall_ratio;

        // Effective memory bandwidth: cache residency boost + pipeline hiding + occupancy/saturation.
        const double stage_hiding = 1.0 + 0.14 * static_cast<double>(tile.num_stages - 1u);
        const double kv_coalesce_eff =
            (tile.tile_kv >= 64u) ? 1.0 : ((tile.tile_kv >= 32u) ? 0.92 : 0.78);
        const double cache_boost =
            1.0 + (arch.cache_bw_multiplier - 1.0) * mall_ratio;
        const double eff_bw_gbps =
            arch.mem_bandwidth_gbps *
            cache_boost *
            std::max(0.08, cu_sat) *
            (0.42 + 0.58 * occupancy) *
            kv_coalesce_eff *
            stage_hiding;

        // KV bytes read across all q_tiles (note: grouping GQA heads into tile_q reduces redundant KV reads!).
        const double kv_bytes_read = kv_working_set_bytes * static_cast<double>(q_tiles);
        const double mem_time_us = (kv_bytes_read / (eff_bw_gbps * 1e9)) * 1e6;

        // Compute roofline: QK^T + PV FLOPs.
        const double total_flops =
            4.0 *
            static_cast<double>(geom.batch_size) *
            static_cast<double>(geom.n_q_heads) *
            static_cast<double>(geom.q_len) *
            static_cast<double>(geom.seq_len) *
            static_cast<double>(geom.head_dim);
        // Penalize wasted Q-tile padding if tile_q >> effective_q_rows.
        const double q_fill_ratio =
            std::min(1.0, static_cast<double>(effective_q_rows) / static_cast<double>(tile.tile_q));
        const double tile_mma_eff =
            (0.45 + 0.55 * std::min(1.0, static_cast<double>(tile_area64) / 2048.0)) *
            (0.65 + 0.35 * q_fill_ratio);
        const double eff_tflops =
            arch.compute_tflops_fp16 *
            std::max(0.08, cu_sat) *
            (0.45 + 0.55 * occupancy) *
            tile_mma_eff;
        const double compute_time_us = (total_flops / (eff_tflops * 1e12)) * 1e6;

        // Combine memory & compute roofline with wave-tail efficiency and Split-KV reduction cost.
        const double kernel_time_us =
            std::max(mem_time_us, compute_time_us) / (0.65 + 0.35 * out.wave_tail_efficiency);

        double split_overhead_us = 0.0;
        if (tile.split_k > 1u) {
            const double log_splits = std::log2(static_cast<double>(tile.split_k));
            const double partial_bytes =
                static_cast<double>(geom.batch_size) *
                static_cast<double>(geom.n_q_heads) *
                static_cast<double>(geom.q_len) *
                static_cast<double>(geom.head_dim + 2u) *
                static_cast<double>(tile.split_k) *
                4.0;  // FP32 partial O + (m, l)
            const double partial_io_us =
                (partial_bytes / (arch.mem_bandwidth_gbps * 1e9)) * 1e6;
            split_overhead_us = arch.split_k_reduce_overhead_us * log_splits + partial_io_us;
        }

        const double total_est_us = std::max(0.1, kernel_time_us + split_overhead_us);
        if (!std::isfinite(total_est_us) || total_est_us <= 0.0) {
            return out;
        }

        out.estimated_latency_us = total_est_us;
        out.analytical_score = 1000.0 / (1.0 + total_est_us);
        out.feasible = true;
        return out;
    }

    // Enumerate and score all feasible Wave32/Warp32 tile candidates for a given geometry.
    std::vector<AdaptiveAttnTuneCandidateScore> evaluate_candidates(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) const {
        std::vector<AdaptiveAttnTuneCandidateScore> results;
        if (validate_request(arch, geom) != AdaptiveAttnTuneStatus::Ok) {
            return results;
        }

        static constexpr std::array<std::uint32_t, 6> kTileQCandidates = {
            1u, 8u, 16u, 32u, 64u, 128u
        };
        static constexpr std::array<std::uint32_t, 5> kTileKvCandidates = {
            16u, 32u, 64u, 128u, 256u
        };
        static constexpr std::array<std::uint32_t, 7> kSplitKCandidates = {
            1u, 2u, 4u, 8u, 16u, 32u, 64u
        };
        static constexpr std::array<std::uint32_t, 3> kStageCandidates = {
            1u, 2u, 3u
        };

        const std::uint32_t gqa_group = geom.gqa_group_size();
        const std::uint64_t effective_q_rows =
            static_cast<std::uint64_t>(geom.q_len) * static_cast<std::uint64_t>(gqa_group);

        results.reserve(128u);
        for (const std::uint32_t tq : kTileQCandidates) {
            // Skip excessively oversized tile_q compared to effective_q_rows.
            if (tq > 16u && static_cast<std::uint64_t>(tq) > effective_q_rows * 2u) {
                continue;
            }
            if (!geom.is_decode() && tq < 16u && effective_q_rows >= 16u) {
                continue;
            }
            for (const std::uint32_t tkv : kTileKvCandidates) {
                for (const std::uint32_t sk : kSplitKCandidates) {
                    if (sk > 1u && geom.seq_len < sk * tkv) {
                        continue;
                    }
                    for (const std::uint32_t st : kStageCandidates) {
                        const AdaptiveAttnTuneTileConfig cfg{tq, tkv, sk, st};
                        const AdaptiveAttnTuneCandidateScore scored =
                            score_candidate(arch, geom, cfg);
                        if (scored.feasible) {
                            results.push_back(scored);
                        }
                    }
                }
            }
        }

        std::sort(results.begin(), results.end(),
                  [](const AdaptiveAttnTuneCandidateScore& a,
                     const AdaptiveAttnTuneCandidateScore& b) noexcept {
                      if (a.estimated_latency_us != b.estimated_latency_us) {
                          return a.estimated_latency_us < b.estimated_latency_us;
                      }
                      if (a.lds_bytes != b.lds_bytes) {
                          return a.lds_bytes < b.lds_bytes;
                      }
                      if (a.tile.split_k != b.tile.split_k) {
                          return a.tile.split_k < b.tile.split_k;
                      }
                      if (a.tile.tile_kv != b.tile.tile_kv) {
                          return a.tile.tile_kv < b.tile.tile_kv;
                      }
                      if (a.tile.tile_q != b.tile.tile_q) {
                          return a.tile.tile_q < b.tile.tile_q;
                      }
                      return a.tile.num_stages < b.tile.num_stages;
                  });
        return results;
    }

    // Select the optimal tile using analytical scoring refined by online EMA latency feedback.
    AdaptiveAttnTunePlan select_tile(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) {
        AdaptiveAttnTunePlan plan{};
        plan.env_enabled = adaptive_attn_autotune_enabled();
        plan.kv_fp8_disabled = adaptive_attn_tune_kv_fp8_policy_ok() &&
                               !adaptive_attn_tune_is_fp8_dtype(geom.kv_dtype);
        plan.hc_q8_disabled = adaptive_attn_tune_hc_q8_policy_ok() && !geom.enable_hc_q8;
        plan.zero_ssd_pass = adaptive_attn_tune_zero_ssd_policy_ok() && !geom.allow_ssd_spill;

        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            plan.status = vstatus;
            return plan;
        }

        plan.layout = geom.classify_layout();
        plan.shape_key = AdaptiveAttnTuneShapeKey::from_geometry(arch, geom);

        const std::vector<AdaptiveAttnTuneCandidateScore> candidates =
            evaluate_candidates(arch, geom);
        plan.evaluated_candidates = static_cast<std::uint32_t>(candidates.size());
        plan.feasible_candidates = static_cast<std::uint32_t>(candidates.size());

        if (candidates.empty()) {
            plan.status = AdaptiveAttnTuneStatus::NoFeasibleTile;
            return plan;
        }

        // Start with the analytical winner.
        plan.status = AdaptiveAttnTuneStatus::Ok;
        plan.source = AdaptiveAttnTuneSelectionSource::Analytical;
        plan.chosen_score = candidates.front();
        plan.chosen_tile = candidates.front().tile;
        plan.effective_latency_us = candidates.front().estimated_latency_us;
        plan.used_autotuner = true;

        // Check online EMA latency feedback cache for this quantized shape signature.
        ShapeCacheEntry* entry = find_entry_mutable(plan.shape_key);
        if (entry == nullptr || entry->records.empty()) {
            ++stats_.cache_misses;
            return plan;
        }

        entry->last_access_tick = ++tick_;
        const AdaptiveAttnTuneFeedbackRecord* best_rec = nullptr;
        AdaptiveAttnTuneCandidateScore best_score{};
        for (const auto& rec : entry->records) {
            if (rec.sample_count < options_.min_samples_to_override) {
                continue;
            }
            if (!std::isfinite(rec.ema_latency_us) || rec.ema_latency_us <= 0.0) {
                continue;
            }
            // Verify the cached tile is still feasible on this exact (arch, geom).
            const AdaptiveAttnTuneCandidateScore recheck = score_candidate(arch, geom, rec.tile);
            if (!recheck.feasible) {
                continue;
            }
            if (best_rec == nullptr || rec.ema_latency_us < best_rec->ema_latency_us) {
                best_rec = &rec;
                best_score = recheck;
            }
        }

        if (best_rec != nullptr) {
            ++stats_.cache_hits;
            plan.source = AdaptiveAttnTuneSelectionSource::EmaFeedbackCache;
            plan.chosen_tile = best_rec->tile;
            plan.chosen_score = best_score;
            plan.effective_latency_us = best_rec->ema_latency_us;
            plan.feedback_samples = best_rec->sample_count;
        } else {
            ++stats_.cache_misses;
        }
        return plan;
    }

    // Runtime env-gated entry point: when STRATA_ADAPTIVE_ATTN_AUTOTUNE != "1",
    // returns DisabledFallback with a safe baseline Wave32/Warp32 tile while still
    // strictly enforcing STRATA_KV_FP8=0, STRATA_HC_Q8=0, and 0-SSD PASS.
    AdaptiveAttnTunePlan select_tile_if_enabled(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom) {
        if (adaptive_attn_autotune_enabled()) {
            return select_tile(arch, geom);
        }

        AdaptiveAttnTunePlan plan{};
        plan.env_enabled = false;
        plan.used_autotuner = false;
        plan.kv_fp8_disabled = adaptive_attn_tune_kv_fp8_policy_ok() &&
                               !adaptive_attn_tune_is_fp8_dtype(geom.kv_dtype);
        plan.hc_q8_disabled = adaptive_attn_tune_hc_q8_policy_ok() && !geom.enable_hc_q8;
        plan.zero_ssd_pass = adaptive_attn_tune_zero_ssd_policy_ok() && !geom.allow_ssd_spill;

        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            plan.status = vstatus;
            return plan;
        }

        plan.status = AdaptiveAttnTuneStatus::DisabledFallback;
        plan.source = AdaptiveAttnTuneSelectionSource::DisabledBaseline;
        plan.layout = geom.classify_layout();
        plan.shape_key = AdaptiveAttnTuneShapeKey::from_geometry(arch, geom);

        // Conservative baseline tile (split_k = 1, num_stages = 1) guaranteed to fit in LDS/SMEM.
        const std::uint32_t base_tq = geom.is_decode() ? 1u : 16u;
        for (const std::uint32_t tkv : std::array<std::uint32_t, 3>{64u, 32u, 16u}) {
            const AdaptiveAttnTuneTileConfig base_cfg{base_tq, tkv, 1u, 1u};
            const AdaptiveAttnTuneCandidateScore scored = score_candidate(arch, geom, base_cfg);
            if (scored.feasible) {
                plan.chosen_tile = base_cfg;
                plan.chosen_score = scored;
                plan.effective_latency_us = scored.estimated_latency_us;
                plan.evaluated_candidates = 1u;
                plan.feasible_candidates = 1u;
                return plan;
            }
        }
        plan.status = AdaptiveAttnTuneStatus::NoFeasibleTile;
        return plan;
    }

    // Record a real-hardware latency measurement (microseconds) into the bounded EMA cache.
    // Strictly rejects NaN, +/-Inf, <= 0.0, policy violations, and infeasible tiles.
    AdaptiveAttnTuneStatus record_latency(
        const AdaptiveAttnTuneArchSpec& arch,
        const AdaptiveAttnTuneGeometry& geom,
        const AdaptiveAttnTuneTileConfig& tile,
        double measured_latency_us) {
        if (!std::isnormal(measured_latency_us) || measured_latency_us <= 0.0) {
            ++stats_.rejected_updates;
            return AdaptiveAttnTuneStatus::InvalidMeasurement;
        }

        const AdaptiveAttnTuneStatus vstatus = validate_request(arch, geom);
        if (vstatus != AdaptiveAttnTuneStatus::Ok) {
            ++stats_.rejected_updates;
            return vstatus;
        }

        const AdaptiveAttnTuneCandidateScore check = score_candidate(arch, geom, tile);
        if (!check.feasible) {
            ++stats_.rejected_updates;
            return AdaptiveAttnTuneStatus::NoFeasibleTile;
        }

        const AdaptiveAttnTuneShapeKey key = AdaptiveAttnTuneShapeKey::from_geometry(arch, geom);
        ShapeCacheEntry* entry = find_or_insert_entry(key);
        entry->last_access_tick = ++tick_;

        for (auto& rec : entry->records) {
            if (rec.tile == tile) {
                const double alpha = options_.ema_alpha;
                const double next_ema =
                    alpha * measured_latency_us + (1.0 - alpha) * rec.ema_latency_us;
                if (!std::isnormal(next_ema) || next_ema <= 0.0) {
                    ++stats_.rejected_updates;
                    return AdaptiveAttnTuneStatus::InvalidMeasurement;
                }
                rec.ema_latency_us = next_ema;
                rec.min_latency_us = std::min(rec.min_latency_us, measured_latency_us);
                rec.max_latency_us = std::max(rec.max_latency_us, measured_latency_us);
                ++rec.sample_count;
                rec.last_update_tick = tick_;
                ++stats_.total_updates;
                return AdaptiveAttnTuneStatus::Ok;
            }
        }

        // Evict slowest tile within this shape if per-shape tile capacity is reached.
        if (entry->records.size() >= options_.max_tiles_per_shape) {
            auto worst_it = std::max_element(
                entry->records.begin(), entry->records.end(),
                [](const AdaptiveAttnTuneFeedbackRecord& a,
                   const AdaptiveAttnTuneFeedbackRecord& b) noexcept {
                    return a.ema_latency_us < b.ema_latency_us;
                });
            if (worst_it != entry->records.end()) {
                entry->records.erase(worst_it);
            }
        }

        AdaptiveAttnTuneFeedbackRecord fresh{};
        fresh.tile = tile;
        fresh.ema_latency_us = measured_latency_us;
        fresh.min_latency_us = measured_latency_us;
        fresh.max_latency_us = measured_latency_us;
        fresh.sample_count = 1u;
        fresh.last_update_tick = tick_;
        entry->records.push_back(fresh);
        ++stats_.total_updates;
        return AdaptiveAttnTuneStatus::Ok;
    }

    // Lookup the lowest-EMA-latency feedback record for a quantized shape signature.
    bool lookup_best_feedback(
        const AdaptiveAttnTuneShapeKey& key,
        AdaptiveAttnTuneFeedbackRecord& out) const noexcept {
        for (const auto& entry : cache_) {
            if (entry.key == key) {
                const AdaptiveAttnTuneFeedbackRecord* best = nullptr;
                for (const auto& rec : entry.records) {
                    if (best == nullptr || rec.ema_latency_us < best->ema_latency_us) {
                        best = &rec;
                    }
                }
                if (best != nullptr) {
                    out = *best;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    AdaptiveAttnTuneCacheStats cache_stats() const noexcept {
        AdaptiveAttnTuneCacheStats s = stats_;
        s.shape_entries = cache_.size();
        std::size_t tiles = 0u;
        for (const auto& entry : cache_) {
            tiles += entry.records.size();
        }
        s.total_tile_records = tiles;
        return s;
    }

    void clear_cache() noexcept {
        cache_.clear();
        stats_ = AdaptiveAttnTuneCacheStats{};
        tick_ = 0u;
    }

private:
    struct ShapeCacheEntry {
        AdaptiveAttnTuneShapeKey key{};
        std::vector<AdaptiveAttnTuneFeedbackRecord> records;
        std::uint64_t last_access_tick = 0u;
    };

    static AdaptiveAttnTuneCacheOptions sanitize_options(
        AdaptiveAttnTuneCacheOptions opt) noexcept {
        if (opt.max_shape_entries == 0u) {
            opt.max_shape_entries = 1u;
        }
        if (opt.max_shape_entries > kAdaptiveAttnTuneMaxCacheEntries) {
            opt.max_shape_entries = kAdaptiveAttnTuneMaxCacheEntries;
        }
        if (opt.max_tiles_per_shape == 0u) {
            opt.max_tiles_per_shape = 1u;
        }
        if (opt.max_tiles_per_shape > kAdaptiveAttnTuneMaxTilesPerShape) {
            opt.max_tiles_per_shape = kAdaptiveAttnTuneMaxTilesPerShape;
        }
        if (!std::isfinite(opt.ema_alpha) || opt.ema_alpha <= 0.0 || opt.ema_alpha > 1.0) {
            opt.ema_alpha = kAdaptiveAttnTuneDefaultEmaAlpha;
        }
        if (opt.min_samples_to_override == 0u) {
            opt.min_samples_to_override = 1u;
        }
        return opt;
    }

    ShapeCacheEntry* find_entry_mutable(const AdaptiveAttnTuneShapeKey& key) noexcept {
        for (auto& entry : cache_) {
            if (entry.key == key) {
                return &entry;
            }
        }
        return nullptr;
    }

    ShapeCacheEntry* find_or_insert_entry(const AdaptiveAttnTuneShapeKey& key) {
        if (ShapeCacheEntry* existing = find_entry_mutable(key); existing != nullptr) {
            return existing;
        }
        if (cache_.size() >= options_.max_shape_entries) {
            // Bounded LRU eviction.
            auto lru_it = std::min_element(
                cache_.begin(), cache_.end(),
                [](const ShapeCacheEntry& a, const ShapeCacheEntry& b) noexcept {
                    return a.last_access_tick < b.last_access_tick;
                });
            if (lru_it != cache_.end()) {
                cache_.erase(lru_it);
                ++stats_.evictions;
            }
        }
        ShapeCacheEntry fresh{};
        fresh.key = key;
        fresh.last_access_tick = tick_;
        cache_.push_back(std::move(fresh));
        return &cache_.back();
    }

    AdaptiveAttnTuneCacheOptions options_{};
    std::vector<ShapeCacheEntry> cache_;
    AdaptiveAttnTuneCacheStats stats_{};
    std::uint64_t tick_ = 0u;
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
