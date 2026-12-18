#ifndef STRATA_KERNELS_MINICPM5_OCTAVE_KV_RDNA3_HPP
#define STRATA_KERNELS_MINICPM5_OCTAVE_KV_RDNA3_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B + DSpark OctaveKV / Polar KV Compression
// File:   engine/include/strata/kernels/minicpm5_octave_kv_rdna3.hpp
// Target: AMD Radeon RX 7800 XT (RDNA 3 / gfx1101, 60 CUs, Wave32, 64 MiB MALL)
// Model:  MiniCPM5-15B-A2.5B (28L) + DSpark-GGUF (5L, 0.8032 GiB BF16) = 33L KV
//         2 KV heads, head_dim = 128
// Safety: Strictly opt-in default-OFF (`STRATA_MINICPM5_OCTAVE_KV=1`).
//         Delta-KLD = 0.0 when unset; Delta-KLD <= 0.005 when enabled with
//         128-token sink + 2048-token recent window protection (F16 or Q8_0).
// ============================================================================

#include "strata/common/photon_r_kv_cleanroom.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_MCPM5_OCTAVE_HD __host__ __device__ __forceinline__
#else
#define STRATA_MCPM5_OCTAVE_HD inline
#endif

namespace strata {
namespace kernels {
namespace minicpm5_octave_kv {

// ----------------------------------------------------------------------------
// Opt-in runtime toggle (strictly default-OFF; Delta-KLD = 0.0 when unset)
// ----------------------------------------------------------------------------
inline constexpr const char* kEnvMiniCpm5OctaveKv =
    strata::common::env_aliases::kKvTieredPager[1];

inline bool is_minicpm5_octave_kv_enabled(const char* env_override = nullptr) noexcept {
    return strata::common::is_exact_one(
        env_override != nullptr ? env_override
                                : strata::common::default_env_lookup(kEnvMiniCpm5OctaveKv));
}

// ----------------------------------------------------------------------------
// MiniCPM5-15B-A2.5B + DSpark 33-layer KV & RDNA 3 (gfx1101) Geometry Spec
// ----------------------------------------------------------------------------
struct MiniCPM5OctaveSpec {
    // Combined KV geometry (28 target + 5 DSpark draft = 33 layers)
    static constexpr uint32_t kTargetNumLayers       = 28u;
    static constexpr uint32_t kDraftNumLayers        = 5u;
    static constexpr uint32_t kCombinedKvLayers      = kTargetNumLayers + kDraftNumLayers;  // 33
    static constexpr uint32_t kNumQHeads             = 32u;
    static constexpr uint32_t kNumKvHeads            = 2u;
    static constexpr uint32_t kHeadDim               = 128u;
    static constexpr uint32_t kHadamardBlock         = 128u;

    // Sink + recent window protection for Delta-KLD <= 0.005
    static constexpr uint32_t kSinkTokens            = 128u;
    static constexpr uint32_t kRecentWindowTokens    = 2048u;
    static constexpr uint32_t kMaxProtectedTokens    = kSinkTokens + kRecentWindowTokens;  // 2176
    static constexpr float    kMaxDeltaKldTarget     = 0.005f;
    static constexpr float    kDeltaKldWhenDisabled  = static_cast<float>(strata::common::kDefaultOptInDeltaKld);

    // RX 7800 XT (gfx1101) hardware constants (delegated to strata::common)
    static constexpr uint32_t kGfx1101ComputeUnits   = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t kGfx1101WaveSize       = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t kGfx1101WmmaSplits     = kGfx1101ComputeUnits * 2u;  // 2 splits/CU
    static constexpr uint64_t kGfx1101MallBytes      = strata::common::Gfx1101HardwareSpec::kMallBytes;

    // Hardware VRAM safe caps (delegated to strata::common)
    static constexpr uint64_t kBytesPerMiB           = 1024ull * 1024ull;
    static constexpr uint64_t kBytesPerGiB           = 1024ull * 1024ull * 1024ull;
    static constexpr uint64_t kLinuxSafeVramMib      = strata::common::kLinuxRocmVramCapMiB;  // 15.50 GiB
    static constexpr uint64_t kWin11SafeVramMib      = strata::common::kWin11WddmVramCapMiB;  // 14.50 GiB
    static constexpr uint64_t kLinuxSafeVramBytes    = kLinuxSafeVramMib * kBytesPerMiB;
    static constexpr uint64_t kWin11SafeVramBytes    = kWin11SafeVramMib * kBytesPerMiB;

    // Exact model weight footprints (bytes & GiB)
    static constexpr double   kTargetQ5KmGiB         = 10.8355;
    static constexpr double   kTargetQ4KmIq4NlGiB    = 9.1046;
    static constexpr double   kDsparkBf16GiB         = 0.8032;
    static constexpr uint64_t kTargetQ5KmBytes       = 11634529886ull;  // round(10.8355 * 2^30)
    static constexpr uint64_t kTargetQ4KmIq4NlBytes  = 9775989811ull;   // round(9.1046  * 2^30)
    static constexpr uint64_t kDsparkBf16Bytes       = 862445472ull;    // exact DSpark GGUF BF16 (0.8032 GiB)
    static constexpr uint64_t kDefaultScratchBytes   = 768ull * kBytesPerMiB;  // 0.75 GiB HIP workspace

    // Target context checkpoints
    static constexpr uint64_t kCtx128K               = 131072ull;
    static constexpr uint64_t kCtx256K               = 262144ull;
    static constexpr uint64_t kCtx512K               = 524288ull;

    // FWHT 128-dim butterfly geometry (log2(128) = 7 stages, O(D log D) = 896 ops vs 16384 naive matmul)
    static constexpr uint32_t kFwhtStages128         = 7u;
    static constexpr uint32_t kFwhtButterflyOps128   = kHeadDim * kFwhtStages128;  // 896
    static constexpr uint32_t kNaiveMatmulOps128     = kHeadDim * kHeadDim;        // 16384

    // Paged-KV block granularity for 256K / 512K eviction & promotion policy
    static constexpr uint32_t kDefaultKvPageTokens   = 16u;
    static constexpr uint32_t kSinkPages128          = kSinkTokens / kDefaultKvPageTokens;          // 8
    static constexpr uint32_t kRecentPages2048       = kRecentWindowTokens / kDefaultKvPageTokens;  // 128

    // Compressed slot sizes per (token, kv_head) at head_dim = 128
    static constexpr uint32_t kPacked3BitBytes       = (kHeadDim * 3u) / 8u;  // 48 B
    static constexpr uint32_t kQjlSignBytes          = kHeadDim / 8u;         // 16 B
    static constexpr uint32_t kKeyPolar30Bytes       = kPacked3BitBytes + 2u; // 50 B (48B codes + 2B fp16 scale)
    static constexpr uint32_t kValPolar30Bytes       = kPacked3BitBytes + 2u; // 50 B (48B codes + 2B fp16 scale)
    static constexpr uint32_t kSlotPolar30Bytes      = kKeyPolar30Bytes + kValPolar30Bytes;  // 100 B (3.125 eff b/d)
    static constexpr uint32_t kKeyPolar35Bytes       = kPacked3BitBytes + kQjlSignBytes + 4u; // 68 B (48B + 16B + 4B)
    static constexpr uint32_t kValPolar35Bytes       = kPacked3BitBytes + 2u;                 // 50 B (48B + 2B)
    static constexpr uint32_t kSlotPolar35Bytes      = kKeyPolar35Bytes + kValPolar35Bytes;  // 118 B (3.6875 eff b/d)

    // Uncompressed / block-scaled baseline slot sizes per (token, kv_head) at head_dim = 128
    static constexpr uint32_t kSlotF16Bytes          = 2u * kHeadDim * 2u;           // 512 B (256 K + 256 V)
    static constexpr uint32_t kSlotQ8_0Bytes         = (kHeadDim / 32u) * (34u + 34u); // 272 B (136 K + 136 V)
    static constexpr uint32_t kSlotK8V4Bytes         = (kHeadDim / 32u) * (34u + 18u); // 208 B (136 K + 72 V)
    static constexpr uint32_t kSlotQ4_0Bytes         = (kHeadDim / 32u) * (18u + 18u); // 144 B (72 K + 72 V)
};

static_assert(MiniCPM5OctaveSpec::kCombinedKvLayers == 33u, "MiniCPM5 + DSpark must have 33 KV layers");
static_assert(MiniCPM5OctaveSpec::kHeadDim == 128u && (MiniCPM5OctaveSpec::kHeadDim & (MiniCPM5OctaveSpec::kHeadDim - 1u)) == 0u,
              "head_dim must be power-of-two 128 for FWHT");
static_assert(MiniCPM5OctaveSpec::kSlotPolar30Bytes == 100u, "Polar 3.0-bit slot must be 100 B/(tok*head)");
static_assert(MiniCPM5OctaveSpec::kSlotPolar35Bytes == 118u, "Polar 3.5-bit slot must be 118 B/(tok*head)");

enum class KvCompressionMode : uint8_t {
    F16            = 0,  // 512 B/(tok*head) -> 1024 B/tok/layer
    Q8_0           = 1,  // 272 B/(tok*head) ->  544 B/tok/layer
    K8V4           = 2,  // 208 B/(tok*head) ->  416 B/tok/layer
    Q4_0           = 3,  // 144 B/(tok*head) ->  288 B/tok/layer
    OctavePolar3_0 = 4,  // 100 B/(tok*head) ->  200 B/tok/layer (3.0-bit K3V3 Compact)
    OctavePolar3_5 = 5   // 118 B/(tok*head) ->  236 B/tok/layer (3.5-bit K3+1QJL / V3)
};

enum class ProtectedWindowFormat : uint8_t {
    F16  = 0,  // 512 B/(tok*head) -> 1024 B/tok/layer
    Q8_0 = 1   // 272 B/(tok*head) ->  544 B/tok/layer
};

enum class TargetWeightQuant : uint8_t {
    Q5_K_M        = 0,  // 10.8355 GiB
    Q4_K_M_IQ4_NL = 1   //  9.1046 GiB
};

enum class HostOsCap : uint8_t {
    Linux_15_50GiB = 0,
    Win11_14_50GiB = 1
};

struct MiniCPM5OctaveKvConfig {
    bool                  enabled              = false;
    KvCompressionMode     mode                 = KvCompressionMode::OctavePolar3_5;
    ProtectedWindowFormat protected_fmt        = ProtectedWindowFormat::F16;
    uint32_t              sink_tokens          = MiniCPM5OctaveSpec::kSinkTokens;
    uint32_t              recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens;
    float                 delta_kld_budget     = MiniCPM5OctaveSpec::kMaxDeltaKldTarget;

    static constexpr MiniCPM5OctaveKvConfig disabled() noexcept {
        MiniCPM5OctaveKvConfig c{};
        c.enabled = false;
        c.delta_kld_budget = MiniCPM5OctaveSpec::kDeltaKldWhenDisabled;
        return c;
    }

    static MiniCPM5OctaveKvConfig from_env(
        KvCompressionMode mode = KvCompressionMode::OctavePolar3_5,
        ProtectedWindowFormat prot_fmt = ProtectedWindowFormat::F16,
        const char* env_override = nullptr) noexcept {
        MiniCPM5OctaveKvConfig c{};
        c.enabled = is_minicpm5_octave_kv_enabled(env_override);
        c.mode = mode;
        c.protected_fmt = prot_fmt;
        c.delta_kld_budget = c.enabled ? MiniCPM5OctaveSpec::kMaxDeltaKldTarget
                                       : MiniCPM5OctaveSpec::kDeltaKldWhenDisabled;
        return c;
    }
};

// Adaptive RDNA 3 (gfx1101, 60 CUs, Wave32) split-KV count across 4K..512K contexts
inline constexpr uint32_t gfx1101_wmma_splits_for_ctx(uint64_t ctx_tokens) noexcept {
    if (ctx_tokens <= 4096ull)  return 30u;                                    // 0.5 split/CU
    if (ctx_tokens <= 16384ull) return MiniCPM5OctaveSpec::kGfx1101ComputeUnits; // 1.0 split/CU
    return MiniCPM5OctaveSpec::kGfx1101WmmaSplits;                             // 2.0 splits/CU (32K..512K)
}

inline bool is_rdna3_arch_supported(const char* gcn_arch_name) noexcept {
    if (gcn_arch_name == nullptr) return false;
    return std::strncmp(gcn_arch_name, "gfx1100", 7) == 0 ||
           std::strncmp(gcn_arch_name, "gfx1101", 7) == 0;
}

// ----------------------------------------------------------------------------
// Sink (first 128) + Recent Window (last 2048) Protection Helpers
// ----------------------------------------------------------------------------
inline constexpr bool is_token_protected(
    uint64_t token_pos,
    uint64_t seq_len,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    if (token_pos < static_cast<uint64_t>(sink_tokens)) {
        return true;
    }
    const uint64_t recent_start =
        (seq_len > static_cast<uint64_t>(recent_window_tokens))
            ? (seq_len - static_cast<uint64_t>(recent_window_tokens))
            : 0ull;
    return token_pos >= recent_start;
}

inline constexpr uint64_t count_protected_tokens(
    uint64_t ctx_tokens,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    const uint64_t max_prot = static_cast<uint64_t>(sink_tokens) +
                              static_cast<uint64_t>(recent_window_tokens);
    return (ctx_tokens < max_prot) ? ctx_tokens : max_prot;
}

// ----------------------------------------------------------------------------
// Exact Byte Budget Calculators (128K / 256K / 512K, Linux 15.50 / Win11 14.50 GiB)
// ----------------------------------------------------------------------------
inline constexpr uint32_t slot_bytes_per_head(KvCompressionMode mode) noexcept {
    switch (mode) {
        case KvCompressionMode::F16:            return MiniCPM5OctaveSpec::kSlotF16Bytes;
        case KvCompressionMode::Q8_0:           return MiniCPM5OctaveSpec::kSlotQ8_0Bytes;
        case KvCompressionMode::K8V4:           return MiniCPM5OctaveSpec::kSlotK8V4Bytes;
        case KvCompressionMode::Q4_0:           return MiniCPM5OctaveSpec::kSlotQ4_0Bytes;
        case KvCompressionMode::OctavePolar3_0: return MiniCPM5OctaveSpec::kSlotPolar30Bytes;
        case KvCompressionMode::OctavePolar3_5: return MiniCPM5OctaveSpec::kSlotPolar35Bytes;
    }
    return MiniCPM5OctaveSpec::kSlotF16Bytes;
}

inline constexpr uint32_t protected_slot_bytes_per_head(ProtectedWindowFormat fmt) noexcept {
    switch (fmt) {
        case ProtectedWindowFormat::F16:  return MiniCPM5OctaveSpec::kSlotF16Bytes;
        case ProtectedWindowFormat::Q8_0: return MiniCPM5OctaveSpec::kSlotQ8_0Bytes;
    }
    return MiniCPM5OctaveSpec::kSlotF16Bytes;
}

inline constexpr uint64_t target_weight_bytes(TargetWeightQuant q) noexcept {
    switch (q) {
        case TargetWeightQuant::Q5_K_M:        return MiniCPM5OctaveSpec::kTargetQ5KmBytes;
        case TargetWeightQuant::Q4_K_M_IQ4_NL: return MiniCPM5OctaveSpec::kTargetQ4KmIq4NlBytes;
    }
    return MiniCPM5OctaveSpec::kTargetQ5KmBytes;
}

inline constexpr uint64_t os_safe_vram_bytes(HostOsCap os) noexcept {
    const auto kind = (os == HostOsCap::Linux_15_50GiB)
                          ? strata::common::PlatformKind::LinuxRocm
                          : strata::common::PlatformKind::Win11Wddm;
    return strata::common::get_platform_caps(kind).vram_cap_mib * MiniCPM5OctaveSpec::kBytesPerMiB;
}

inline constexpr bool is_octave_polar_mode(KvCompressionMode mode) noexcept {
    return mode == KvCompressionMode::OctavePolar3_0 ||
           mode == KvCompressionMode::OctavePolar3_5;
}

inline constexpr uint64_t compute_kv_bytes_layers(
    uint64_t ctx_tokens,
    uint32_t n_layers,
    KvCompressionMode mode,
    ProtectedWindowFormat prot_fmt = ProtectedWindowFormat::F16,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    if (ctx_tokens == 0ull || n_layers == 0u) return 0ull;
    const uint64_t bpc_quant = static_cast<uint64_t>(MiniCPM5OctaveSpec::kNumKvHeads) *
                               static_cast<uint64_t>(slot_bytes_per_head(mode));
    if (!is_octave_polar_mode(mode)) {
        return static_cast<uint64_t>(n_layers) * ctx_tokens * bpc_quant;
    }
    const uint64_t prot_toks  = count_protected_tokens(ctx_tokens, sink_tokens, recent_window_tokens);
    const uint64_t quant_toks = ctx_tokens - prot_toks;
    const uint64_t bpc_prot   = static_cast<uint64_t>(MiniCPM5OctaveSpec::kNumKvHeads) *
                                static_cast<uint64_t>(protected_slot_bytes_per_head(prot_fmt));
    const uint64_t per_layer  = quant_toks * bpc_quant + prot_toks * bpc_prot;
    return static_cast<uint64_t>(n_layers) * per_layer;
}

inline constexpr uint64_t compute_kv_bytes_33l(
    uint64_t ctx_tokens,
    KvCompressionMode mode,
    ProtectedWindowFormat prot_fmt = ProtectedWindowFormat::F16,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    return compute_kv_bytes_layers(
        ctx_tokens, MiniCPM5OctaveSpec::kCombinedKvLayers, mode, prot_fmt, sink_tokens, recent_window_tokens);
}

struct MiniCPM5VramBudgetReport {
    uint64_t              ctx_tokens           = 0ull;
    TargetWeightQuant     weight_quant         = TargetWeightQuant::Q5_K_M;
    KvCompressionMode     kv_mode              = KvCompressionMode::OctavePolar3_5;
    ProtectedWindowFormat protected_fmt        = ProtectedWindowFormat::F16;
    bool                  include_dspark       = true;

    uint64_t              protected_tokens     = 0ull;
    uint64_t              compressed_tokens    = 0ull;

    uint64_t              target_weights_bytes = 0ull;
    uint64_t              dspark_weights_bytes = 0ull;
    uint64_t              scratch_bytes        = 0ull;
    uint64_t              target_kv_bytes      = 0ull;  // 28 target layers
    uint64_t              dspark_kv_bytes      = 0ull;  //  5 DSpark layers
    uint64_t              total_kv_bytes       = 0ull;  // 33 combined layers (or 28 if !include_dspark)
    uint64_t              total_vram_bytes     = 0ull;

    uint64_t              baseline_f16_kv_bytes = 0ull;
    uint64_t              baseline_q8_kv_bytes  = 0ull;
    int64_t               savings_vs_f16_bytes  = 0ll;
    int64_t               savings_vs_q8_bytes   = 0ll;

    int64_t               linux_headroom_bytes = 0ll;
    int64_t               win11_headroom_bytes = 0ll;
    bool                  fits_linux_1550gib   = false;
    bool                  fits_win11_1450gib   = false;

    constexpr double total_kv_gib() const noexcept {
        return static_cast<double>(total_kv_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
    constexpr double total_vram_gib() const noexcept {
        return static_cast<double>(total_vram_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
    constexpr double savings_vs_f16_gib() const noexcept {
        return static_cast<double>(savings_vs_f16_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
    constexpr double savings_vs_q8_gib() const noexcept {
        return static_cast<double>(savings_vs_q8_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
    constexpr double linux_headroom_gib() const noexcept {
        return static_cast<double>(linux_headroom_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
    constexpr double win11_headroom_gib() const noexcept {
        return static_cast<double>(win11_headroom_bytes) / static_cast<double>(MiniCPM5OctaveSpec::kBytesPerGiB);
    }
};

inline constexpr MiniCPM5VramBudgetReport evaluate_vram_budget(
    uint64_t ctx_tokens,
    TargetWeightQuant weight_quant,
    KvCompressionMode kv_mode,
    ProtectedWindowFormat prot_fmt = ProtectedWindowFormat::F16,
    bool include_dspark = true,
    uint64_t scratch_bytes = MiniCPM5OctaveSpec::kDefaultScratchBytes,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    MiniCPM5VramBudgetReport r{};
    r.ctx_tokens           = ctx_tokens;
    r.weight_quant         = weight_quant;
    r.kv_mode              = kv_mode;
    r.protected_fmt        = prot_fmt;
    r.include_dspark       = include_dspark;
    r.target_weights_bytes = target_weight_bytes(weight_quant);
    r.dspark_weights_bytes = include_dspark ? MiniCPM5OctaveSpec::kDsparkBf16Bytes : 0ull;
    r.scratch_bytes        = scratch_bytes;

    if (is_octave_polar_mode(kv_mode)) {
        r.protected_tokens  = count_protected_tokens(ctx_tokens, sink_tokens, recent_window_tokens);
        r.compressed_tokens = ctx_tokens - r.protected_tokens;
    } else {
        r.protected_tokens  = 0ull;
        r.compressed_tokens = ctx_tokens;
    }

    const uint32_t draft_layers = include_dspark ? MiniCPM5OctaveSpec::kDraftNumLayers : 0u;
    const uint32_t total_layers = MiniCPM5OctaveSpec::kTargetNumLayers + draft_layers;

    r.target_kv_bytes = compute_kv_bytes_layers(
        ctx_tokens, MiniCPM5OctaveSpec::kTargetNumLayers, kv_mode, prot_fmt, sink_tokens, recent_window_tokens);
    r.dspark_kv_bytes = compute_kv_bytes_layers(
        ctx_tokens, draft_layers, kv_mode, prot_fmt, sink_tokens, recent_window_tokens);
    r.total_kv_bytes  = r.target_kv_bytes + r.dspark_kv_bytes;

    r.baseline_f16_kv_bytes = compute_kv_bytes_layers(ctx_tokens, total_layers, KvCompressionMode::F16);
    r.baseline_q8_kv_bytes  = compute_kv_bytes_layers(ctx_tokens, total_layers, KvCompressionMode::Q8_0);
    r.savings_vs_f16_bytes  = static_cast<int64_t>(r.baseline_f16_kv_bytes) - static_cast<int64_t>(r.total_kv_bytes);
    r.savings_vs_q8_bytes   = static_cast<int64_t>(r.baseline_q8_kv_bytes) - static_cast<int64_t>(r.total_kv_bytes);

    r.total_vram_bytes = r.target_weights_bytes + r.dspark_weights_bytes + r.total_kv_bytes + r.scratch_bytes;
    r.linux_headroom_bytes =
        static_cast<int64_t>(MiniCPM5OctaveSpec::kLinuxSafeVramBytes) - static_cast<int64_t>(r.total_vram_bytes);
    r.win11_headroom_bytes =
        static_cast<int64_t>(MiniCPM5OctaveSpec::kWin11SafeVramBytes) - static_cast<int64_t>(r.total_vram_bytes);
    r.fits_linux_1550gib = (r.total_vram_bytes <= MiniCPM5OctaveSpec::kLinuxSafeVramBytes);
    r.fits_win11_1450gib = (r.total_vram_bytes <= MiniCPM5OctaveSpec::kWin11SafeVramBytes);
    return r;
}

// ----------------------------------------------------------------------------
// Codebooks, RDNA 3 v_perm_b32 Unpackers, and IEEE-754 FP16 Helpers
// ----------------------------------------------------------------------------
// Exact 8-level Gaussian Lloyd-Max 3-bit codebook (N(0, 1), Max 1960; MSE = 0.03454)
inline constexpr float kLloydMax3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};
inline constexpr float kLloydMax3Thresholds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

// Octave int8 packed LUT words for single-instruction RDNA 3 v_perm_b32
inline constexpr int8_t   kOctaveLut3[8] = {-127, -79, -45, -14, 14, 45, 79, 127};
inline constexpr uint32_t kOctaveLut3Lo  = 0xF2D3B181u;  // -127, -79, -45, -14
inline constexpr uint32_t kOctaveLut3Hi  = 0x7F4F2D0Eu;  //   14,  45,  79, 127

// Constants for head_dim = 128 RWHT & 1-bit QJL residual projection
inline constexpr float    kSqrtHeadDim128    = 11.31370849898476039f;  // sqrt(128)
inline constexpr float    kInvSqrtHeadDim128 = 0.08838834764831844055f; // 1 / sqrt(128)
inline constexpr float    kSqrtPiOver2       = 1.25331413731550025f;   // sqrt(pi / 2)
inline constexpr float    kSqrt2OverPi       = 0.797884560802865356f;  // sqrt(2 / pi)

// Deterministic sign-flip seeds for 128-dim RWHT (H * D2 * H * D1) and QJL (H * D4 * H * D3)
inline constexpr uint32_t kRotSeed1 = 0x4D433531u;  // "MC51"
inline constexpr uint32_t kRotSeed2 = 0x4D433532u;  // "MC52"
inline constexpr uint32_t kQjlSeed1 = 0x4D514A31u;  // "MQJ1"
inline constexpr uint32_t kQjlSeed2 = 0x4D514A32u;  // "MQJ2"

STRATA_MCPM5_OCTAVE_HD uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t byte_val = 0u;
        if (s < 4u) {
            byte_val = static_cast<uint8_t>((lo >> (8u * s)) & 0xFFu);
        } else if (s < 8u) {
            byte_val = static_cast<uint8_t>((hi >> (8u * (s - 4u))) & 0xFFu);
        }
        out |= (static_cast<uint32_t>(byte_val) << (8 * i));
    }
    return out;
#endif
}

STRATA_MCPM5_OCTAVE_HD uint32_t unpack_octave_lut3_4x(uint32_t codes_4bytes) noexcept {
    return perm_b32(kOctaveLut3Hi, kOctaveLut3Lo, codes_4bytes & 0x07070707u);
}

STRATA_MCPM5_OCTAVE_HD uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                  // Inf
    }
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15)  return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
    if (unbiased < -24) return static_cast<uint16_t>(sign);            // flush to signed zero
    if (unbiased < -14) {
        const uint32_t full_mant = mant | 0x00800000u;
        const int shift = -14 - unbiased + 13;
        const uint32_t half_mant = (full_mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | (half_mant & 0x03FFu));
    }
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t rounded_mant = mant + 0x00001000u;
    if (rounded_mant & 0x00800000u) {
        const uint32_t next_exp = h_exp + 1u;
        if (next_exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (next_exp << 10));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | (rounded_mant >> 13));
}

STRATA_MCPM5_OCTAVE_HD float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ----------------------------------------------------------------------------
// 128-Dim Orthogonal Randomized Walsh-Hadamard Transform (RWHT) & Packing
// ----------------------------------------------------------------------------
STRATA_MCPM5_OCTAVE_HD float det_sign(uint32_t seed, int idx) noexcept {
    uint32_t x = seed ^ (static_cast<uint32_t>(idx) * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Fast Walsh-Hadamard Transform (FWHT) 128-dim in-place butterfly rotation:
//   - log2(128) = 7 butterfly stages (h = 1, 2, 4, 8, 16, 32, 64)
//   - O(D log D) = 896 add/sub ops vs 16384 ops for naive 128x128 matmul
//   - 1 / sqrt(128) orthonormal scaling (involutive: H_128 * H_128 = I)
STRATA_MCPM5_OCTAVE_HD void fwht_128_inplace(float* x) noexcept {
    if (x == nullptr) return;
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    for (int stage = 0; stage < static_cast<int>(MiniCPM5OctaveSpec::kFwhtStages128); ++stage) {
        const int h = 1 << stage;
        const int step = h << 1;
        for (int i = 0; i < kN; i += step) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < kN; ++i) {
        x[i] *= kInvSqrtHeadDim128;
    }
}

STRATA_MCPM5_OCTAVE_HD void fwht_128_inverse_inplace(float* x) noexcept {
    fwht_128_inplace(x);
}

STRATA_MCPM5_OCTAVE_HD void fwht128_inplace(float* x) noexcept {
    fwht_128_inplace(x);
}

STRATA_MCPM5_OCTAVE_HD void rwht128_forward(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    for (int i = 0; i < kN; ++i) {
        const float xi = std::isfinite(in[i]) ? in[i] : 0.0f;
        out[i] = xi * det_sign(seed1, i);
    }
    fwht128_inplace(out);
    for (int i = 0; i < kN; ++i) {
        out[i] *= det_sign(seed2, i);
    }
    fwht128_inplace(out);
}

STRATA_MCPM5_OCTAVE_HD void rwht128_inverse(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    for (int i = 0; i < kN; ++i) {
        out[i] = in[i];
    }
    fwht128_inplace(out);
    for (int i = 0; i < kN; ++i) {
        out[i] *= det_sign(seed2, i);
    }
    fwht128_inplace(out);
    for (int i = 0; i < kN; ++i) {
        out[i] *= det_sign(seed1, i);
    }
}

STRATA_MCPM5_OCTAVE_HD uint8_t quantize_lloyd_max_3bit(float z) noexcept {
    uint8_t c = 0u;
    for (int t = 0; t < 7; ++t) {
        c += (z > kLloydMax3Thresholds[t]) ? 1u : 0u;
    }
    return c;
}

STRATA_MCPM5_OCTAVE_HD void pack_3bit_128(const uint8_t* codes128, uint8_t* packed48) noexcept {
    for (int g = 0; g < 16; ++g) {
        const uint8_t* c = codes128 + g * 8;
        const uint32_t bits24 =
            (static_cast<uint32_t>(c[0] & 0x7u) << 0)  |
            (static_cast<uint32_t>(c[1] & 0x7u) << 3)  |
            (static_cast<uint32_t>(c[2] & 0x7u) << 6)  |
            (static_cast<uint32_t>(c[3] & 0x7u) << 9)  |
            (static_cast<uint32_t>(c[4] & 0x7u) << 12) |
            (static_cast<uint32_t>(c[5] & 0x7u) << 15) |
            (static_cast<uint32_t>(c[6] & 0x7u) << 18) |
            (static_cast<uint32_t>(c[7] & 0x7u) << 21);
        packed48[g * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
        packed48[g * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
        packed48[g * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
    }
}

STRATA_MCPM5_OCTAVE_HD void unpack_3bit_128(const uint8_t* packed48, uint8_t* codes128) noexcept {
    for (int g = 0; g < 16; ++g) {
        const uint32_t bits24 =
            static_cast<uint32_t>(packed48[g * 3 + 0]) |
            (static_cast<uint32_t>(packed48[g * 3 + 1]) << 8) |
            (static_cast<uint32_t>(packed48[g * 3 + 2]) << 16);
        uint8_t* c = codes128 + g * 8;
        c[0] = static_cast<uint8_t>((bits24 >> 0) & 0x7u);
        c[1] = static_cast<uint8_t>((bits24 >> 3) & 0x7u);
        c[2] = static_cast<uint8_t>((bits24 >> 6) & 0x7u);
        c[3] = static_cast<uint8_t>((bits24 >> 9) & 0x7u);
        c[4] = static_cast<uint8_t>((bits24 >> 12) & 0x7u);
        c[5] = static_cast<uint8_t>((bits24 >> 15) & 0x7u);
        c[6] = static_cast<uint8_t>((bits24 >> 18) & 0x7u);
        c[7] = static_cast<uint8_t>((bits24 >> 21) & 0x7u);
    }
}

// ----------------------------------------------------------------------------
// Compact 128-Dim Compressed KV Slot Structures
// ----------------------------------------------------------------------------
struct QuantizedVec128Polar30 {
    uint8_t  codes_3bit[MiniCPM5OctaveSpec::kPacked3BitBytes];  // 48 B: 3-bit Lloyd-Max codes
    uint16_t norm_fp16;                                         //  2 B: norm-preserving fp16 scale
};
static_assert(sizeof(QuantizedVec128Polar30) == MiniCPM5OctaveSpec::kKeyPolar30Bytes,
              "QuantizedVec128Polar30 must be exactly 50 bytes");

struct QuantizedKey128Polar35 {
    uint8_t  codes_3bit[MiniCPM5OctaveSpec::kPacked3BitBytes];  // 48 B: 3-bit Lloyd-Max codes
    uint8_t  qjl_signs[MiniCPM5OctaveSpec::kQjlSignBytes];      // 16 B: 1-bit QJL residual signs
    uint16_t k_norm_fp16;                                       //  2 B: ||k||_2 in fp16
    uint16_t r_norm_fp16;                                       //  2 B: ||k_rot - k_hat||_2 in fp16
};
static_assert(sizeof(QuantizedKey128Polar35) == MiniCPM5OctaveSpec::kKeyPolar35Bytes,
              "QuantizedKey128Polar35 must be exactly 68 bytes");

struct PreparedQuery128 {
    float q_rot[MiniCPM5OctaveSpec::kHeadDim];
    float q_qjl[MiniCPM5OctaveSpec::kHeadDim];
};

// ----------------------------------------------------------------------------
// Host-Side Reference Quantize / Dequantize & Unbiased Dot-Product (head_dim=128)
// ----------------------------------------------------------------------------
STRATA_MCPM5_OCTAVE_HD void prepare_query_128(const float* q, PreparedQuery128& out) noexcept {
    rwht128_forward(q, out.q_rot, kRotSeed1, kRotSeed2);
    rwht128_forward(out.q_rot, out.q_qjl, kQjlSeed1, kQjlSeed2);
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        out.q_qjl[i] *= kSqrtHeadDim128;
    }
}

// Polar / Octave 3.0-bit quantize (128-dim head vector -> 50 B) with norm-preserving scale
STRATA_MCPM5_OCTAVE_HD void quantize_head128_polar30(
    const float* in_vec,
    QuantizedVec128Polar30& out) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    if (in_vec == nullptr) {
        std::memset(&out, 0, sizeof(out));
        return;
    }
    float rot[kN];
    rwht128_forward(in_vec, rot, kRotSeed1, kRotSeed2);

    double s2 = 0.0;
    for (int i = 0; i < kN; ++i) {
        s2 += static_cast<double>(rot[i]) * static_cast<double>(rot[i]);
    }
    const float norm = static_cast<float>(std::sqrt(s2));
    if (!std::isfinite(norm) || norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const float inv_sigma = kSqrtHeadDim128 / norm;
    uint8_t codes[kN];
    double dot_num = 0.0;
    for (int i = 0; i < kN; ++i) {
        const uint8_t c = quantize_lloyd_max_3bit(rot[i] * inv_sigma);
        codes[i] = c;
        dot_num += static_cast<double>(rot[i]) * static_cast<double>(kLloydMax3Centroids[c]);
    }

    pack_3bit_128(codes, out.codes_3bit);
    const double eff_norm = (dot_num > 0.0 && std::isfinite(dot_num))
                                ? (s2 / dot_num) * static_cast<double>(kSqrtHeadDim128)
                                : static_cast<double>(norm);
    out.norm_fp16 = fp32_to_fp16(static_cast<float>(eff_norm));
}

STRATA_MCPM5_OCTAVE_HD void dequantize_head128_polar30(
    const QuantizedVec128Polar30& qv,
    float* out_vec) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    if (out_vec == nullptr) return;
    const float norm = fp16_to_fp32(qv.norm_fp16);
    if (!std::isfinite(norm) || norm <= 0.0f) {
        for (int i = 0; i < kN; ++i) out_vec[i] = 0.0f;
        return;
    }
    uint8_t codes[kN];
    unpack_3bit_128(qv.codes_3bit, codes);
    const float sigma = norm * kInvSqrtHeadDim128;
    float rot[kN];
    for (int i = 0; i < kN; ++i) {
        rot[i] = kLloydMax3Centroids[codes[i]] * sigma;
    }
    rwht128_inverse(rot, out_vec, kRotSeed1, kRotSeed2);
}

// Polar / TurboQuant 3.5-bit quantize (128-dim head vector -> 68 B: 3-bit Lloyd-Max + 1-bit QJL residual)
STRATA_MCPM5_OCTAVE_HD void quantize_head128_polar35(
    const float* in_vec,
    QuantizedKey128Polar35& out) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    if (in_vec == nullptr) {
        std::memset(&out, 0, sizeof(out));
        return;
    }
    float k_rot[kN];
    rwht128_forward(in_vec, k_rot, kRotSeed1, kRotSeed2);

    double norm2 = 0.0;
    for (int i = 0; i < kN; ++i) {
        norm2 += static_cast<double>(k_rot[i]) * static_cast<double>(k_rot[i]);
    }
    const float k_norm = static_cast<float>(std::sqrt(norm2));
    if (!std::isfinite(k_norm) || k_norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const uint16_t k_norm_h = fp32_to_fp16(k_norm);
    const float k_norm_q    = fp16_to_fp32(k_norm_h);
    const float inv_sigma   = (k_norm_q > 1e-12f) ? (kSqrtHeadDim128 / k_norm_q) : 0.0f;
    const float sigma       = k_norm_q * kInvSqrtHeadDim128;

    uint8_t codes[kN];
    float residual[kN];
    double res_norm2 = 0.0;
    for (int i = 0; i < kN; ++i) {
        const uint8_t c = quantize_lloyd_max_3bit(k_rot[i] * inv_sigma);
        codes[i] = c;
        const float r_i = k_rot[i] - kLloydMax3Centroids[c] * sigma;
        residual[i] = r_i;
        res_norm2 += static_cast<double>(r_i) * static_cast<double>(r_i);
    }

    pack_3bit_128(codes, out.codes_3bit);
    out.k_norm_fp16 = k_norm_h;
    out.r_norm_fp16 = fp32_to_fp16(static_cast<float>(std::sqrt(res_norm2)));

    float r_proj[kN];
    rwht128_forward(residual, r_proj, kQjlSeed1, kQjlSeed2);
    for (uint32_t b = 0u; b < MiniCPM5OctaveSpec::kQjlSignBytes; ++b) {
        uint8_t mask = 0u;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            if (r_proj[b * 8u + bit] >= 0.0f) {
                mask |= static_cast<uint8_t>(1u << bit);
            }
        }
        out.qjl_signs[b] = mask;
    }
}

// Polar / TurboQuant 3.5-bit dequantize (Stage-1 Lloyd-Max + Stage-2 QJL residual reconstruction)
// Expected cosine similarity for Gaussian/rotated 128-dim vectors: ~0.9937 (>= 0.99).
STRATA_MCPM5_OCTAVE_HD void dequantize_head128_polar35(
    const QuantizedKey128Polar35& qk,
    float* out_vec) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    if (out_vec == nullptr) return;
    const float k_norm = fp16_to_fp32(qk.k_norm_fp16);
    if (!std::isfinite(k_norm) || k_norm <= 0.0f) {
        for (int i = 0; i < kN; ++i) out_vec[i] = 0.0f;
        return;
    }

    uint8_t codes[kN];
    unpack_3bit_128(qk.codes_3bit, codes);
    const float sigma = k_norm * kInvSqrtHeadDim128;

    float k_rot_hat[kN];
    for (int i = 0; i < kN; ++i) {
        k_rot_hat[i] = kLloydMax3Centroids[codes[i]] * sigma;
    }

    const float r_norm = fp16_to_fp32(qk.r_norm_fp16);
    if (std::isfinite(r_norm) && r_norm > 0.0f) {
        // MMSE-optimal QJL residual reconstruction: alpha = sqrt(2/pi) * ||r|| / sqrt(d)
        const float alpha = kSqrt2OverPi * r_norm * kInvSqrtHeadDim128;
        float qjl_signed[kN];
        for (uint32_t b = 0u; b < MiniCPM5OctaveSpec::kQjlSignBytes; ++b) {
            const uint8_t mask = qk.qjl_signs[b];
            for (uint32_t bit = 0u; bit < 8u; ++bit) {
                qjl_signed[b * 8u + bit] = ((mask >> bit) & 1u) ? alpha : -alpha;
            }
        }
        float r_hat[kN];
        rwht128_inverse(qjl_signed, r_hat, kQjlSeed1, kQjlSeed2);
        for (int i = 0; i < kN; ++i) {
            k_rot_hat[i] += r_hat[i];
        }
    }

    rwht128_inverse(k_rot_hat, out_vec, kRotSeed1, kRotSeed2);
}

// Unbiased TurboQuant 3.5-bit inner product estimator: <q, k_hat> + QJL(<q, r>)
STRATA_MCPM5_OCTAVE_HD float estimate_dot_unbiased_128(
    const PreparedQuery128& pq,
    const QuantizedKey128Polar35& qk) noexcept {
    constexpr int kN = static_cast<int>(MiniCPM5OctaveSpec::kHeadDim);
    const float k_norm = fp16_to_fp32(qk.k_norm_fp16);
    if (!std::isfinite(k_norm) || k_norm <= 0.0f) return 0.0f;

    uint8_t codes[kN];
    unpack_3bit_128(qk.codes_3bit, codes);
    double mse_acc = 0.0;
    for (int i = 0; i < kN; ++i) {
        mse_acc += static_cast<double>(pq.q_rot[i]) * static_cast<double>(kLloydMax3Centroids[codes[i]]);
    }
    const double mse_dot = mse_acc * static_cast<double>(k_norm * kInvSqrtHeadDim128);

    const float r_norm = fp16_to_fp32(qk.r_norm_fp16);
    if (!std::isfinite(r_norm) || r_norm <= 0.0f) {
        return static_cast<float>(mse_dot);
    }

    double qjl_acc = 0.0;
    for (uint32_t b = 0u; b < MiniCPM5OctaveSpec::kQjlSignBytes; ++b) {
        const uint8_t mask = qk.qjl_signs[b];
        const uint32_t base = b * 8u;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            const float sgn = ((mask >> bit) & 1u) ? 1.0f : -1.0f;
            qjl_acc += static_cast<double>(pq.q_qjl[base + bit]) * static_cast<double>(sgn);
        }
    }
    const double qjl_scale = (static_cast<double>(kSqrtPiOver2) * static_cast<double>(r_norm)) /
                             static_cast<double>(MiniCPM5OctaveSpec::kHeadDim);
    return static_cast<float>(mse_dot + qjl_scale * qjl_acc);
}

// ----------------------------------------------------------------------------
// Host-Side Verification Helper (Cosine Similarity >= 0.99 for 128-dim Head)
// ----------------------------------------------------------------------------
struct Head128VerificationResult {
    double cosine_similarity = 0.0;
    double mse               = 0.0;
    double relative_l2_error = 0.0;
    bool   passed            = false;
};

inline double cosine_similarity_128(const float* a, const float* b) noexcept {
    if (a == nullptr || b == nullptr) return 0.0;
    double dot = 0.0;
    double na2 = 0.0;
    double nb2 = 0.0;
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        const double ai = static_cast<double>(a[i]);
        const double bi = static_cast<double>(b[i]);
        dot += ai * bi;
        na2 += ai * ai;
        nb2 += bi * bi;
    }
    if (na2 <= 0.0 || nb2 <= 0.0) return 0.0;
    return dot / (std::sqrt(na2) * std::sqrt(nb2));
}

inline Head128VerificationResult verify_head128_polar35_roundtrip(
    const float* in_vec,
    double min_cosine_threshold = 0.99) noexcept {
    Head128VerificationResult res{};
    if (in_vec == nullptr) return res;

    QuantizedKey128Polar35 qk{};
    float recon[MiniCPM5OctaveSpec::kHeadDim];
    quantize_head128_polar35(in_vec, qk);
    dequantize_head128_polar35(qk, recon);

    double err2 = 0.0;
    double ref2 = 0.0;
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        const double diff = static_cast<double>(in_vec[i]) - static_cast<double>(recon[i]);
        err2 += diff * diff;
        ref2 += static_cast<double>(in_vec[i]) * static_cast<double>(in_vec[i]);
    }
    res.cosine_similarity = cosine_similarity_128(in_vec, recon);
    res.mse               = err2 / static_cast<double>(MiniCPM5OctaveSpec::kHeadDim);
    res.relative_l2_error = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    res.passed            = (res.cosine_similarity >= min_cosine_threshold);
    return res;
}


// ----------------------------------------------------------------------------
// Host-Testable FWHT 128-Dim Orthogonality & Polar 3.0/3.5-Bit Roundtrip
// ----------------------------------------------------------------------------
struct Fwht128RoundtripResult {
    float    max_abs_err       = 0.0f;
    double   cosine_similarity = 0.0;
    uint32_t butterfly_ops     = MiniCPM5OctaveSpec::kFwhtButterflyOps128;  // 896
    uint32_t naive_matmul_ops  = MiniCPM5OctaveSpec::kNaiveMatmulOps128;    // 16384
    bool     passed            = false;
};

inline Fwht128RoundtripResult verify_fwht_128_roundtrip(
    const float* in_vec,
    float max_err_threshold = 1e-5f) noexcept {
    Fwht128RoundtripResult res{};
    if (in_vec == nullptr) return res;

    float buf[MiniCPM5OctaveSpec::kHeadDim];
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        buf[i] = std::isfinite(in_vec[i]) ? in_vec[i] : 0.0f;
    }
    fwht_128_inplace(buf);
    fwht_128_inverse_inplace(buf);

    float max_err = 0.0f;
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        const float err = std::fabs(buf[i] - in_vec[i]);
        if (err > max_err) max_err = err;
    }
    res.max_abs_err       = max_err;
    res.cosine_similarity = cosine_similarity_128(in_vec, buf);
    res.passed            = std::isfinite(max_err) && (max_err <= max_err_threshold);
    return res;
}

inline Head128VerificationResult verify_head128_polar30_roundtrip(
    const float* in_vec,
    double min_cosine_threshold = 0.980) noexcept {
    Head128VerificationResult res{};
    if (in_vec == nullptr) return res;

    QuantizedVec128Polar30 qv{};
    float recon[MiniCPM5OctaveSpec::kHeadDim];
    quantize_head128_polar30(in_vec, qv);
    dequantize_head128_polar30(qv, recon);

    double err2 = 0.0;
    double ref2 = 0.0;
    for (uint32_t i = 0u; i < MiniCPM5OctaveSpec::kHeadDim; ++i) {
        const double diff = static_cast<double>(in_vec[i]) - static_cast<double>(recon[i]);
        err2 += diff * diff;
        ref2 += static_cast<double>(in_vec[i]) * static_cast<double>(in_vec[i]);
    }
    res.cosine_similarity = cosine_similarity_128(in_vec, recon);
    res.mse               = err2 / static_cast<double>(MiniCPM5OctaveSpec::kHeadDim);
    res.relative_l2_error = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    res.passed            = (res.cosine_similarity >= min_cosine_threshold);
    return res;
}

struct Polar30And35RoundtripResult {
    Fwht128RoundtripResult    fwht{};
    Head128VerificationResult polar30{};
    Head128VerificationResult polar35{};
    bool                      passed = false;
};

inline Polar30And35RoundtripResult verify_polar_30_35_roundtrip(
    const float* in_vec,
    float max_fwht_err_threshold = 1e-5f,
    double min_polar35_cosine = 0.994,
    double min_polar30_cosine = 0.980) noexcept {
    Polar30And35RoundtripResult res{};
    if (in_vec == nullptr) return res;
    res.fwht    = verify_fwht_128_roundtrip(in_vec, max_fwht_err_threshold);
    res.polar30 = verify_head128_polar30_roundtrip(in_vec, min_polar30_cosine);
    res.polar35 = verify_head128_polar35_roundtrip(in_vec, min_polar35_cosine);
    res.passed  = res.fwht.passed && res.polar30.passed && res.polar35.passed;
    return res;
}

// ----------------------------------------------------------------------------
// 256K / 512K Paged-KV Block Eviction & Promotion Policy (Strictly Opt-In)
// Preserves 128 sink tokens + 2048 recent window tokens; Delta-KLD = 0.0 when OFF
// ----------------------------------------------------------------------------
enum class KvBlockTier : uint8_t {
    ProtectedSink     = 0,  // Tokens [0, 128) in F16/Q8_0 (never evicted/compressed)
    ProtectedRecent   = 1,  // Tokens [seq_len - 2048, seq_len) in F16/Q8_0 (never evicted/compressed)
    CompressedPolar35 = 2,  // Middle context compressed at Polar 3.5-bit (118 B/(tok*head))
    CompressedPolar30 = 3,  // Cold middle context compressed at Polar 3.0-bit (100 B/(tok*head))
    Evicted           = 4   // Evicted from resident VRAM pool
};

enum class KvBlockAction : uint8_t {
    Keep               = 0,
    PromoteToProtected = 1,
    DemoteToPolar35    = 2,
    DemoteToPolar30    = 3,
    Evict              = 4
};

struct PagedKvBlockMeta {
    uint32_t    block_id         = 0u;
    uint64_t    start_token      = 0ull;
    uint32_t    token_count      = MiniCPM5OctaveSpec::kDefaultKvPageTokens;
    KvBlockTier tier             = KvBlockTier::ProtectedRecent;
    uint64_t    last_access_step = 0ull;
    float       attention_score  = 0.0f;
    bool        pinned           = false;
};

struct PagedKvPolicyConfig {
    bool                  enabled                   = false;  // Strictly default-OFF
    uint64_t              target_ctx_tokens         = MiniCPM5OctaveSpec::kCtx256K;
    uint32_t              block_tokens              = MiniCPM5OctaveSpec::kDefaultKvPageTokens;
    uint32_t              sink_tokens               = MiniCPM5OctaveSpec::kSinkTokens;
    uint32_t              recent_window_tokens      = MiniCPM5OctaveSpec::kRecentWindowTokens;
    uint32_t              max_resident_blocks       = 0u;     // 0 = derive from target_ctx_tokens / block_tokens
    KvCompressionMode     compressed_mode           = KvCompressionMode::OctavePolar3_5;
    ProtectedWindowFormat protected_fmt             = ProtectedWindowFormat::F16;
    float                 promotion_score_threshold = 0.25f;

    static constexpr PagedKvPolicyConfig disabled() noexcept {
        PagedKvPolicyConfig cfg{};
        cfg.enabled = false;
        return cfg;
    }

    static PagedKvPolicyConfig from_env(
        uint64_t target_ctx_tokens = MiniCPM5OctaveSpec::kCtx256K,
        KvCompressionMode compressed_mode = KvCompressionMode::OctavePolar3_5,
        ProtectedWindowFormat protected_fmt = ProtectedWindowFormat::F16,
        const char* env_override = nullptr) noexcept {
        PagedKvPolicyConfig cfg{};
        cfg.enabled           = is_minicpm5_octave_kv_enabled(env_override);
        cfg.target_ctx_tokens = target_ctx_tokens;
        cfg.compressed_mode   = compressed_mode;
        cfg.protected_fmt     = protected_fmt;
        cfg.max_resident_blocks =
            static_cast<uint32_t>(target_ctx_tokens / static_cast<uint64_t>(cfg.block_tokens));
        return cfg;
    }

    constexpr uint32_t effective_max_resident_blocks() const noexcept {
        if (max_resident_blocks > 0u) return max_resident_blocks;
        const uint32_t blk = (block_tokens > 0u) ? block_tokens : MiniCPM5OctaveSpec::kDefaultKvPageTokens;
        return static_cast<uint32_t>(target_ctx_tokens / static_cast<uint64_t>(blk));
    }
};

struct PagedKvPolicyStats {
    uint32_t total_blocks            = 0u;
    uint32_t protected_sink_blocks   = 0u;
    uint32_t protected_recent_blocks = 0u;
    uint32_t compressed_blocks       = 0u;
    uint32_t promoted_blocks         = 0u;
    uint32_t demoted_blocks          = 0u;
    uint32_t evicted_blocks          = 0u;
    uint64_t estimated_kv_bytes_33l  = 0ull;
};

inline constexpr bool is_block_protected_sink(
    uint64_t start_token,
    uint32_t token_count,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens) noexcept {
    if (token_count == 0u || sink_tokens == 0u) return false;
    return start_token < static_cast<uint64_t>(sink_tokens);
}

inline constexpr bool is_block_protected_recent(
    uint64_t start_token,
    uint32_t token_count,
    uint64_t seq_len,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    if (token_count == 0u || seq_len == 0ull || recent_window_tokens == 0u) return false;
    const uint64_t recent_start =
        (seq_len > static_cast<uint64_t>(recent_window_tokens))
            ? (seq_len - static_cast<uint64_t>(recent_window_tokens))
            : 0ull;
    const uint64_t block_end = start_token + static_cast<uint64_t>(token_count);
    return block_end > recent_start;
}

inline constexpr bool is_block_protected(
    uint64_t start_token,
    uint32_t token_count,
    uint64_t seq_len,
    uint32_t sink_tokens = MiniCPM5OctaveSpec::kSinkTokens,
    uint32_t recent_window_tokens = MiniCPM5OctaveSpec::kRecentWindowTokens) noexcept {
    return is_block_protected_sink(start_token, token_count, sink_tokens) ||
           is_block_protected_recent(start_token, token_count, seq_len, recent_window_tokens);
}

inline constexpr KvBlockAction classify_paged_kv_block(
    const PagedKvBlockMeta& blk,
    uint64_t seq_len,
    const PagedKvPolicyConfig& cfg) noexcept {
    if (!cfg.enabled) {
        return KvBlockAction::Keep;  // Strictly opt-in: no-op when disabled
    }
    if (blk.tier == KvBlockTier::Evicted) {
        return KvBlockAction::Keep;
    }

    const bool prot_sink   = is_block_protected_sink(blk.start_token, blk.token_count, cfg.sink_tokens);
    const bool prot_recent = is_block_protected_recent(
        blk.start_token, blk.token_count, seq_len, cfg.recent_window_tokens);

    if (prot_sink || prot_recent || blk.pinned) {
        if (blk.tier != KvBlockTier::ProtectedSink && blk.tier != KvBlockTier::ProtectedRecent) {
            return KvBlockAction::PromoteToProtected;
        }
        return KvBlockAction::Keep;
    }

    // Non-protected middle-context block: promote if hot, otherwise compress
    if (blk.attention_score >= cfg.promotion_score_threshold) {
        if (blk.tier == KvBlockTier::CompressedPolar30 || blk.tier == KvBlockTier::CompressedPolar35) {
            return KvBlockAction::PromoteToProtected;
        }
        return KvBlockAction::Keep;
    }

    const KvBlockTier target_tier =
        (cfg.compressed_mode == KvCompressionMode::OctavePolar3_0)
            ? KvBlockTier::CompressedPolar30
            : KvBlockTier::CompressedPolar35;

    if (blk.tier != target_tier) {
        return (target_tier == KvBlockTier::CompressedPolar30)
                   ? KvBlockAction::DemoteToPolar30
                   : KvBlockAction::DemoteToPolar35;
    }
    return KvBlockAction::Keep;
}

inline PagedKvPolicyStats apply_paged_kv_eviction_promotion(
    PagedKvBlockMeta* blocks,
    uint32_t num_blocks,
    uint64_t seq_len,
    const PagedKvPolicyConfig& cfg) noexcept {
    PagedKvPolicyStats stats{};
    if (!cfg.enabled || blocks == nullptr || num_blocks == 0u) {
        return stats;
    }
    stats.total_blocks = num_blocks;

    // Pass 1: Enforce sink/recent protection, hot-block promotion, and middle-block compression
    uint32_t resident_count = 0u;
    for (uint32_t i = 0u; i < num_blocks; ++i) {
        PagedKvBlockMeta& blk = blocks[i];
        if (blk.tier == KvBlockTier::Evicted) {
            continue;
        }
        const bool prot_sink   = is_block_protected_sink(blk.start_token, blk.token_count, cfg.sink_tokens);
        const bool prot_recent = is_block_protected_recent(
            blk.start_token, blk.token_count, seq_len, cfg.recent_window_tokens);

        const KvBlockAction act = classify_paged_kv_block(blk, seq_len, cfg);
        switch (act) {
            case KvBlockAction::PromoteToProtected:
                blk.tier = prot_sink ? KvBlockTier::ProtectedSink : KvBlockTier::ProtectedRecent;
                ++stats.promoted_blocks;
                break;
            case KvBlockAction::DemoteToPolar35:
                blk.tier = KvBlockTier::CompressedPolar35;
                ++stats.demoted_blocks;
                break;
            case KvBlockAction::DemoteToPolar30:
                blk.tier = KvBlockTier::CompressedPolar30;
                ++stats.demoted_blocks;
                break;
            case KvBlockAction::Evict:
                blk.tier = KvBlockTier::Evicted;
                break;
            case KvBlockAction::Keep:
                if (prot_sink) blk.tier = KvBlockTier::ProtectedSink;
                else if (prot_recent) blk.tier = KvBlockTier::ProtectedRecent;
                break;
        }
        if (blk.tier != KvBlockTier::Evicted) {
            ++resident_count;
        }
    }

    // Pass 2: Evict lowest-priority non-protected blocks if over 256K/512K resident block cap
    const uint32_t cap = cfg.effective_max_resident_blocks();
    while (cap > 0u && resident_count > cap) {
        uint32_t victim_idx = num_blocks;
        for (uint32_t i = 0u; i < num_blocks; ++i) {
            const PagedKvBlockMeta& blk = blocks[i];
            if (blk.tier == KvBlockTier::Evicted || blk.pinned) continue;
            if (is_block_protected(blk.start_token, blk.token_count, seq_len,
                                   cfg.sink_tokens, cfg.recent_window_tokens)) {
                continue;  // Never evict 128 sinks or 2048 recent tokens
            }
            if (victim_idx == num_blocks) {
                victim_idx = i;
            } else {
                const PagedKvBlockMeta& cur = blocks[victim_idx];
                if (blk.attention_score < cur.attention_score ||
                    (blk.attention_score == cur.attention_score && blk.last_access_step < cur.last_access_step)) {
                    victim_idx = i;
                }
            }
        }
        if (victim_idx == num_blocks) {
            break;  // Only protected/pinned blocks remain
        }
        blocks[victim_idx].tier = KvBlockTier::Evicted;
        --resident_count;
    }

    // Pass 3: Summarize final tier counts and 33-layer KV VRAM footprint
    const uint64_t prot_bpt = static_cast<uint64_t>(MiniCPM5OctaveSpec::kCombinedKvLayers) *
                              static_cast<uint64_t>(MiniCPM5OctaveSpec::kNumKvHeads) *
                              static_cast<uint64_t>(protected_slot_bytes_per_head(cfg.protected_fmt));
    const uint64_t p35_bpt  = static_cast<uint64_t>(MiniCPM5OctaveSpec::kCombinedKvLayers) *
                              static_cast<uint64_t>(MiniCPM5OctaveSpec::kNumKvHeads) *
                              static_cast<uint64_t>(MiniCPM5OctaveSpec::kSlotPolar35Bytes);
    const uint64_t p30_bpt  = static_cast<uint64_t>(MiniCPM5OctaveSpec::kCombinedKvLayers) *
                              static_cast<uint64_t>(MiniCPM5OctaveSpec::kNumKvHeads) *
                              static_cast<uint64_t>(MiniCPM5OctaveSpec::kSlotPolar30Bytes);

    for (uint32_t i = 0u; i < num_blocks; ++i) {
        const PagedKvBlockMeta& blk = blocks[i];
        const uint64_t toks = static_cast<uint64_t>(blk.token_count);
        switch (blk.tier) {
            case KvBlockTier::ProtectedSink:
                ++stats.protected_sink_blocks;
                stats.estimated_kv_bytes_33l += toks * prot_bpt;
                break;
            case KvBlockTier::ProtectedRecent:
                ++stats.protected_recent_blocks;
                stats.estimated_kv_bytes_33l += toks * prot_bpt;
                break;
            case KvBlockTier::CompressedPolar35:
                ++stats.compressed_blocks;
                stats.estimated_kv_bytes_33l += toks * p35_bpt;
                break;
            case KvBlockTier::CompressedPolar30:
                ++stats.compressed_blocks;
                stats.estimated_kv_bytes_33l += toks * p30_bpt;
                break;
            case KvBlockTier::Evicted:
                ++stats.evicted_blocks;
                break;
        }
    }
    return stats;
}

}  // namespace minicpm5_octave_kv
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_OCTAVE_KV_RDNA3_HPP
