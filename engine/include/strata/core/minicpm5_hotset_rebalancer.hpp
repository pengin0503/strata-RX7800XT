#ifndef STRATA_CORE_MINICPM5_HOTSET_REBALANCER_HPP
#define STRATA_CORE_MINICPM5_HOTSET_REBALANCER_HPP

// engine/include/strata/core/minicpm5_hotset_rebalancer.hpp
//
// MiniCPM5-15B-A2.5B + 5L DSpark Unified MIRA Hot-Stage Cache, EMA Zipf Online
// Router Hotset Tracker, RDNA3 MALL Pinning Policy, and Elastic VRAM-RAM Rebalancer.
//
// Delegates shared env-guard parsing, platform caps, MIRA 85/15 hot-stage caching,
// and O(1) lazy-decay Zipf EMA tracking to strata::common.
//
// Safety & Quality Contract:
//   - Strictly opt-in, default-OFF env guard: STRATA_MINICPM5_HOTSET_REBALANCE=1
//     (alias: STRATA_RX7800XT_HOTSET=1; and STRATA_MINICPM5_PREFETCH_ROUTE=1 for LES 1.0).
//     Only exact "1" enables; unset, "", "0", or any other value -> disabled (Delta-KLD = 0.0).
//   - Always pins 100% in VRAM: all 28 attention layers, Layer 0 dense FFN, all 27 shared
//     experts (+ routers/norms), token_embd + lm_head, 5L DSpark draft, and 33L KV cache.
//   - Strict 0-SSD invariant: ram_spill <= 25.50 GiB (Win11) / 27.50 GiB (Linux), SwapUsed == 0.
//   - Pure C++17 header-only, warning-clean under -Wall -Wextra -Werror, host-testable.

#include "strata/common/moe_hotset_and_trustkl.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// =============================================================================
// 1. Strict Opt-In Env Guard & MiniCPM5-15B-A2.5B Architecture Constants
// =============================================================================

inline constexpr const char* kEnvMiniCpm5HotsetRebalance = strata::common::kEnvMinicpm5HotsetRebalance;

inline bool is_minicpm5_hotset_rebalance_enabled() noexcept {
    return strata::common::eval_opt_in_alias_chain(strata::common::env_aliases::kHotsetRebalance);
}

enum class MiniCpm5Platform : uint8_t {
    LinuxRocm102 = 0,  // 15.50 GiB VRAM cap, 27.50 GiB RAM spill cap (0-SSD)
    Win11Wddm    = 1,  // 14.50 GiB VRAM cap, 25.50 GiB RAM spill cap (0-SSD)
};

enum class MiniCpm5KvPrecision : uint8_t {
    F16  = 0,  // 1024 B / layer / token
    Q8_0 = 1,  //  544 B / layer / token
    K8V4 = 2,  //  416 B / layer / token (Q8_0 K, Q4_0 V)
    Q4_0 = 3,  //  288 B / layer / token
};

struct MiniCpm5ArchSpec {
    // Model topology
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kDenseLeadLayers    = 1u;   // Layer 0 dense FFN
    static constexpr uint32_t kNumMoeLayers       = 27u;  // Layers 1..27 MoE
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kTotalRoutedExperts = kNumMoeLayers * kNumRoutedExperts;  // 4,320

    static constexpr uint32_t kHiddenSize         = 2048u;
    static constexpr uint32_t kVocabSize          = 130560u;
    static constexpr uint32_t kDenseIntermediate  = 8192u;
    static constexpr uint32_t kExpertIntermediate = 512u;
    static constexpr uint32_t kNumQHeads          = 32u;
    static constexpr uint32_t kNumKvHeads         = 2u;
    static constexpr uint32_t kHeadDim            = 128u;
    static constexpr uint32_t kDraftLayers        = 5u;
    static constexpr uint32_t kCombinedKvLayers   = kNumLayers + kDraftLayers;  // 33L
    static constexpr uint32_t kMaxContextTokens   = 524288u;

    // Unit helpers
    static constexpr uint64_t kMiB = 1024ull * 1024ull;
    static constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

    // Platform VRAM & 0-SSD DDR5-5600 RAM spill caps (delegated to strata::common)
    static constexpr double   kLinuxVramCapGiB     = strata::common::kLinuxRocmVramCapGiB;
    static constexpr double   kWin11VramCapGiB     = strata::common::kWin11WddmVramCapGiB;
    static constexpr uint64_t kLinuxVramCapBytes   = strata::common::kLinuxRocmVramCapMiB * kMiB;
    static constexpr uint64_t kWin11VramCapBytes   = strata::common::kWin11WddmVramCapMiB * kMiB;
    static constexpr double   kLinuxRamSpillCapGiB = strata::common::kLinuxRocmRamCapGiB;
    static constexpr double   kWin11RamSpillCapGiB = strata::common::kWin11WddmRamCapGiB;
    static constexpr uint64_t kLinuxRamSpillCapB   = strata::common::kLinuxRocmRamCapMiB * kMiB;
    static constexpr uint64_t kWin11RamSpillCapB   = strata::common::kWin11WddmRamCapMiB * kMiB;

    // RDNA3 (gfx1101) Infinity Cache (MALL) & memory bandwidth
    static constexpr uint64_t kRdna3MallTotalBytes     = opt::kRdna3MallBytes;  // 64 MiB
    static constexpr uint64_t kRdna3MallPinBudgetBytes = 48ull * kMiB;          // 48 MiB pin cap
    static constexpr double   kGddr6BandwidthGBps      = 624.0;
    static constexpr double   kMallBandwidthGBps       = 2100.0;
    static constexpr double   kDdr5EffBandwidthGBps    = 53.75;

    // Exact bartowski/MiniCPM5-15B-A2.5B-GGUF Q5_K_M + DSpark BF16 byte sizes
    static constexpr uint64_t kQ5KMTotalFileBytes     = 11634537760ull;  // 10.8355 GiB
    static constexpr uint64_t kDSparkBf16Bytes        = 862445472ull;    //  0.8032 GiB
    static constexpr uint64_t kDefaultScratchBytes    = 768ull * kMiB;   //  0.7500 GiB

    static constexpr uint64_t kTokEmbdAndLmHeadBytes  = 568197120ull;
    static constexpr uint64_t kAttn28LBytes           = 779878400ull;
    static constexpr uint64_t kLayer0DenseFfnBytes    = 53477376ull;
    static constexpr uint64_t kShared27LBytes         = 90243072ull;
    static constexpr uint64_t kRouterAndNormsBytes    = 35873664ull;
    static constexpr uint64_t kPinnedTargetBytes      =
        kTokEmbdAndLmHeadBytes + kAttn28LBytes + kLayer0DenseFfnBytes +
        kShared27LBytes + kRouterAndNormsBytes;                          // 1,527,669,632 B (1.4228 GiB)
    static constexpr uint64_t kQ5KMRoutedTotalBytes   =
        kQ5KMTotalFileBytes - kPinnedTargetBytes;                        // 10,106,868,128 B (9.4128 GiB)
    static constexpr uint64_t kQ5KMPerExpertBytes     =
        (kQ5KMRoutedTotalBytes + kTotalRoutedExperts - 1ull) / kTotalRoutedExperts;  // 2,339,553 B (~2.2312 MiB)
};

namespace detail {

inline constexpr strata::common::PlatformKind to_common_platform(MiniCpm5Platform platform) noexcept {
    return (platform == MiniCpm5Platform::LinuxRocm102)
               ? strata::common::PlatformKind::LinuxRocm
               : strata::common::PlatformKind::Win11Wddm;
}

}  // namespace detail

inline constexpr uint64_t minicpm5_vram_cap_bytes(MiniCpm5Platform platform) noexcept {
    return strata::common::get_platform_caps(detail::to_common_platform(platform)).vram_cap_mib *
           MiniCpm5ArchSpec::kMiB;
}

inline constexpr uint64_t minicpm5_ram_spill_cap_bytes(MiniCpm5Platform platform) noexcept {
    return strata::common::get_platform_caps(detail::to_common_platform(platform)).ram_cap_mib *
           MiniCpm5ArchSpec::kMiB;
}

inline constexpr uint64_t minicpm5_kv_bytes_per_token(uint32_t n_layers, MiniCpm5KvPrecision prec) noexcept {
    constexpr uint64_t kBlocksPerKv =
        (static_cast<uint64_t>(MiniCpm5ArchSpec::kNumKvHeads) * MiniCpm5ArchSpec::kHeadDim) / 32ull;  // 8
    uint64_t per_layer = 0ull;
    switch (prec) {
        case MiniCpm5KvPrecision::F16:  per_layer = 2ull * 256ull * 2ull; break;       // 1024 B
        case MiniCpm5KvPrecision::Q8_0: per_layer = kBlocksPerKv * (34ull + 34ull); break;  // 544 B
        case MiniCpm5KvPrecision::K8V4: per_layer = kBlocksPerKv * (34ull + 18ull); break;  // 416 B
        case MiniCpm5KvPrecision::Q4_0: per_layer = kBlocksPerKv * (18ull + 18ull); break;  // 288 B
    }
    return static_cast<uint64_t>(n_layers) * per_layer;
}

inline constexpr uint64_t minicpm5_33l_kv_bytes(uint32_t context_tokens, MiniCpm5KvPrecision prec) noexcept {
    return minicpm5_kv_bytes_per_token(MiniCpm5ArchSpec::kCombinedKvLayers, prec) *
           static_cast<uint64_t>(context_tokens);
}

inline double minicpm5_zipf_hit_rate(uint32_t h_vram, uint32_t total_experts, double zipf_s = 0.72) noexcept {
    if (total_experts == 0u || h_vram == 0u) return 0.0;
    if (h_vram >= total_experts) return 1.0;
    const double s = std::clamp(zipf_s, 0.05, 0.99);
    const double num = std::pow(static_cast<double>(h_vram), 1.0 - s);
    const double den = std::pow(static_cast<double>(total_experts), 1.0 - s);
    return std::clamp(num / den, 0.0, 1.0);
}

// =============================================================================
// 2. Always-Pinned VRAM Breakdown & Elastic VRAM-RAM Rebalancer
// =============================================================================

struct MiniCpm5PinnedVramBreakdown {
    uint64_t attn_28l_bytes             = MiniCpm5ArchSpec::kAttn28LBytes;
    uint64_t l0_dense_ffn_bytes         = MiniCpm5ArchSpec::kLayer0DenseFfnBytes;
    uint64_t shared_27l_bytes           = MiniCpm5ArchSpec::kShared27LBytes;
    uint64_t router_and_norms_bytes     = MiniCpm5ArchSpec::kRouterAndNormsBytes;
    uint64_t tok_embd_and_lm_head_bytes = MiniCpm5ArchSpec::kTokEmbdAndLmHeadBytes;
    uint64_t dspark_5l_bytes            = MiniCpm5ArchSpec::kDSparkBf16Bytes;
    uint64_t kv_33l_bytes               = 0ull;
    uint64_t runtime_scratch_bytes      = MiniCpm5ArchSpec::kDefaultScratchBytes;

    constexpr uint64_t target_pinned_weights_bytes() const noexcept {
        return attn_28l_bytes + l0_dense_ffn_bytes + shared_27l_bytes +
               router_and_norms_bytes + tok_embd_and_lm_head_bytes;
    }

    constexpr uint64_t total_pinned_vram_bytes() const noexcept {
        return target_pinned_weights_bytes() + dspark_5l_bytes + kv_33l_bytes + runtime_scratch_bytes;
    }

    double total_pinned_vram_gib() const noexcept {
        return static_cast<double>(total_pinned_vram_bytes()) / static_cast<double>(MiniCpm5ArchSpec::kGiB);
    }
};

struct MiniCpm5RebalanceConfig {
    bool                enabled               = false;
    MiniCpm5Platform    platform              = MiniCpm5Platform::LinuxRocm102;
    uint64_t            vram_cap_bytes        = MiniCpm5ArchSpec::kLinuxVramCapBytes;
    uint64_t            ram_spill_cap_bytes   = MiniCpm5ArchSpec::kLinuxRamSpillCapB;
    uint64_t            per_expert_bytes      = MiniCpm5ArchSpec::kQ5KMPerExpertBytes;
    uint64_t            runtime_scratch_bytes = MiniCpm5ArchSpec::kDefaultScratchBytes;
    bool                use_dspark_5l         = true;
    double              zipf_exponent         = 0.72;

    static MiniCpm5RebalanceConfig for_platform(
        MiniCpm5Platform platform,
        bool enabled_override = is_minicpm5_hotset_rebalance_enabled()) noexcept {
        MiniCpm5RebalanceConfig cfg{};
        cfg.enabled             = enabled_override;
        cfg.platform            = platform;
        cfg.vram_cap_bytes      = minicpm5_vram_cap_bytes(platform);
        cfg.ram_spill_cap_bytes = minicpm5_ram_spill_cap_bytes(platform);
        return cfg;
    }

    uint64_t effective_vram_cap_bytes() const noexcept {
        const uint64_t hard_cap = minicpm5_vram_cap_bytes(platform);
        if (vram_cap_bytes == 0ull) return 0ull;
        return (vram_cap_bytes > hard_cap) ? hard_cap : vram_cap_bytes;
    }

    uint64_t effective_ram_spill_cap_bytes() const noexcept {
        const uint64_t hard_cap = minicpm5_ram_spill_cap_bytes(platform);
        if (ram_spill_cap_bytes == 0ull) return 0ull;
        return (ram_spill_cap_bytes > hard_cap) ? hard_cap : ram_spill_cap_bytes;
    }
};

struct MiniCpm5RebalancePlan {
    bool                enabled                    = false;
    bool                valid                      = false;
    bool                all_mandatory_pinned_in_vram = false;
    bool                vram_cap_ok                = false;
    bool                zero_ssd_ok                = false;
    MiniCpm5Platform    platform                   = MiniCpm5Platform::LinuxRocm102;
    MiniCpm5KvPrecision kv_precision               = MiniCpm5KvPrecision::Q4_0;
    uint32_t            context_tokens             = 0u;

    MiniCpm5PinnedVramBreakdown pinned{};

    uint32_t h_vram_per_layer      = 0u;    // [0..160] routed experts pinned in VRAM per MoE layer
    uint32_t ram_spill_per_layer   = 160u;  // 160 - h_vram_per_layer spilled to 32 GB DDR5-5600
    uint32_t total_vram_experts    = 0u;    // 27 * h_vram_per_layer
    uint32_t total_ram_experts     = MiniCpm5ArchSpec::kTotalRoutedExperts;

    uint64_t vram_routed_bytes     = 0ull;
    uint64_t total_vram_used_bytes = 0ull;
    uint64_t vram_headroom_bytes   = 0ull;
    uint64_t ram_spill_bytes       = 0ull;
    uint64_t swap_used_bytes       = 0ull;  // Strict 0-SSD invariant: always 0

    double   vram_cap_gib          = 0.0;
    double   vram_used_gib         = 0.0;
    double   vram_headroom_gib     = 0.0;
    double   ram_spill_gib         = 0.0;
    double   ram_spill_cap_gib     = 0.0;
    double   vram_expert_coverage  = 0.0;
    double   zipf_hit_rate_est     = 0.0;

    uint32_t dspark_block_size     = 7u;    // 7 (100% VRAM), 5 (<=25% spill), 4 (>25% spill)
    double   delta_kld             = 0.0;   // Lossless rebalancing invariant
    FixedBaselineKldTier kld_tier  = FixedBaselineKldTier::GoldAutoAccept;
};

struct MiniCpm5RebalanceTransition {
    uint32_t from_context_tokens         = 0u;
    uint32_t to_context_tokens           = 0u;
    int32_t  delta_h_vram_per_layer      = 0;
    int64_t  delta_kv_bytes              = 0;
    int64_t  delta_ram_spill_bytes       = 0;
    uint64_t peak_vram_bytes             = 0ull;
    bool     host_weight_reload_required = false;
    double   delta_kld                   = 0.0;
};

class MiniCpm5ElasticRebalancer {
public:
    explicit MiniCpm5ElasticRebalancer(
        MiniCpm5RebalanceConfig cfg = MiniCpm5RebalanceConfig::for_platform(MiniCpm5Platform::LinuxRocm102)) noexcept
        : cfg_(cfg) {}

    const MiniCpm5RebalanceConfig& config() const noexcept { return cfg_; }

    MiniCpm5RebalancePlan plan_for_context(
        uint32_t context_tokens,
        MiniCpm5KvPrecision kv_prec) const noexcept {
        MiniCpm5RebalancePlan p{};
        p.enabled         = cfg_.enabled;
        p.platform        = cfg_.platform;
        p.kv_precision    = kv_prec;
        p.context_tokens  = context_tokens;
        p.delta_kld       = 0.0;
        p.kld_tier        = FixedBaselineKldTier::GoldAutoAccept;
        p.swap_used_bytes = 0ull;

        const uint64_t vram_cap = cfg_.effective_vram_cap_bytes();
        const uint64_t ram_cap  = cfg_.effective_ram_spill_cap_bytes();
        p.vram_cap_gib      = static_cast<double>(vram_cap) / static_cast<double>(MiniCpm5ArchSpec::kGiB);
        p.ram_spill_cap_gib = static_cast<double>(ram_cap) / static_cast<double>(MiniCpm5ArchSpec::kGiB);

        p.pinned.dspark_5l_bytes = cfg_.use_dspark_5l ? MiniCpm5ArchSpec::kDSparkBf16Bytes : 0ull;
        p.pinned.kv_33l_bytes    = minicpm5_kv_bytes_per_token(
            cfg_.use_dspark_5l ? MiniCpm5ArchSpec::kCombinedKvLayers : MiniCpm5ArchSpec::kNumLayers,
            kv_prec) * static_cast<uint64_t>(context_tokens);
        p.pinned.runtime_scratch_bytes = cfg_.runtime_scratch_bytes;

        const uint64_t mandatory_vram = p.pinned.total_pinned_vram_bytes();
        p.all_mandatory_pinned_in_vram = (mandatory_vram <= vram_cap);

        const uint64_t layer_stride =
            static_cast<uint64_t>(MiniCpm5ArchSpec::kNumMoeLayers) * cfg_.per_expert_bytes;

        if (p.all_mandatory_pinned_in_vram && layer_stride > 0ull) {
            const uint64_t avail_for_routed = vram_cap - mandatory_vram;
            const uint64_t max_h = avail_for_routed / layer_stride;
            p.h_vram_per_layer = static_cast<uint32_t>(
                std::min<uint64_t>(max_h, MiniCpm5ArchSpec::kNumRoutedExperts));
        } else {
            p.h_vram_per_layer = 0u;
        }

        p.ram_spill_per_layer = MiniCpm5ArchSpec::kNumRoutedExperts - p.h_vram_per_layer;
        p.total_vram_experts  = MiniCpm5ArchSpec::kNumMoeLayers * p.h_vram_per_layer;
        p.total_ram_experts   = MiniCpm5ArchSpec::kNumMoeLayers * p.ram_spill_per_layer;

        p.vram_routed_bytes     = static_cast<uint64_t>(p.total_vram_experts) * cfg_.per_expert_bytes;
        p.ram_spill_bytes       = static_cast<uint64_t>(p.total_ram_experts) * cfg_.per_expert_bytes;
        p.total_vram_used_bytes = mandatory_vram + p.vram_routed_bytes;
        p.vram_headroom_bytes   = (vram_cap >= p.total_vram_used_bytes)
                                      ? (vram_cap - p.total_vram_used_bytes)
                                      : 0ull;

        p.vram_used_gib     = static_cast<double>(p.total_vram_used_bytes) / static_cast<double>(MiniCpm5ArchSpec::kGiB);
        p.vram_headroom_gib = static_cast<double>(p.vram_headroom_bytes) / static_cast<double>(MiniCpm5ArchSpec::kGiB);
        p.ram_spill_gib     = static_cast<double>(p.ram_spill_bytes) / static_cast<double>(MiniCpm5ArchSpec::kGiB);

        p.vram_expert_coverage = static_cast<double>(p.h_vram_per_layer) /
                                 static_cast<double>(MiniCpm5ArchSpec::kNumRoutedExperts);
        p.zipf_hit_rate_est    = minicpm5_zipf_hit_rate(
            p.h_vram_per_layer, MiniCpm5ArchSpec::kNumRoutedExperts, cfg_.zipf_exponent);

        const double spill_frac = 1.0 - p.vram_expert_coverage;
        if (!cfg_.use_dspark_5l) {
            p.dspark_block_size = 0u;
        } else if (spill_frac <= 0.0) {
            p.dspark_block_size = 7u;
        } else if (spill_frac <= 0.25) {
            p.dspark_block_size = 5u;
        } else {
            p.dspark_block_size = 4u;
        }

        p.vram_cap_ok = p.all_mandatory_pinned_in_vram && (p.total_vram_used_bytes <= vram_cap);
        p.zero_ssd_ok = (p.ram_spill_bytes <= ram_cap) && (p.swap_used_bytes == 0ull);
        p.valid       = p.vram_cap_ok && p.zero_ssd_ok;
        return p;
    }

    MiniCpm5RebalanceTransition compute_transition(
        uint32_t from_ctx,
        uint32_t to_ctx,
        MiniCpm5KvPrecision kv_prec) const noexcept {
        const MiniCpm5RebalancePlan before = plan_for_context(from_ctx, kv_prec);
        const MiniCpm5RebalancePlan after  = plan_for_context(to_ctx, kv_prec);

        MiniCpm5RebalanceTransition tr{};
        tr.from_context_tokens         = from_ctx;
        tr.to_context_tokens           = to_ctx;
        tr.delta_h_vram_per_layer      =
            static_cast<int32_t>(after.h_vram_per_layer) - static_cast<int32_t>(before.h_vram_per_layer);
        tr.delta_kv_bytes              =
            static_cast<int64_t>(after.pinned.kv_33l_bytes) - static_cast<int64_t>(before.pinned.kv_33l_bytes);
        tr.delta_ram_spill_bytes       =
            static_cast<int64_t>(after.ram_spill_bytes) - static_cast<int64_t>(before.ram_spill_bytes);
        tr.peak_vram_bytes             = std::max(before.total_vram_used_bytes, after.total_vram_used_bytes);
        tr.host_weight_reload_required = false;
        tr.delta_kld                   = 0.0;
        return tr;
    }

private:
    MiniCpm5RebalanceConfig cfg_;
};

// =============================================================================
// 3. MIRA HOT + STAGE Probationary Expert Cache (delegated to strata::common::MiraHotStageCache)
//    + Linux amdgpu Sysfs VRAM Reader
// =============================================================================

enum class MiniCpm5MiraPartition : uint8_t {
    None  = 0,
    Stage = 1,
    Hot   = 2,
};

struct MiniCpm5MiraConfig {
    bool     enabled            = false;
    double   hot_ratio          = 0.85;  // 85% protected HOT, 15% probationary STAGE
    uint32_t promote_threshold  = 2u;    // Persistent STAGE hits before promotion to HOT
    double   decay_factor       = 0.90;
    uint64_t decay_window_steps = 64ull;
};

struct MiniCpm5MiraAccessOutcome {
    MiniCpm5MiraPartition partition         = MiniCpm5MiraPartition::None;
    int32_t               slot              = -1;
    int32_t               evicted_layer     = -1;
    int32_t               evicted_expert    = -1;
    bool                  hit               = false;
    bool                  promoted          = false;
    bool                  admitted_to_stage = false;
};

struct MiniCpm5MiraStats {
    uint64_t accesses         = 0ull;
    uint64_t hot_hits         = 0ull;
    uint64_t stage_hits       = 0ull;
    uint64_t misses           = 0ull;
    uint64_t stage_admissions = 0ull;
    uint64_t promotions       = 0ull;
    uint64_t stage_evictions  = 0ull;
    uint64_t hot_evictions    = 0ull;
    uint64_t decay_epochs     = 0ull;
};

class MiniCpm5MiraHotStageCache {
public:
    bool init(uint32_t h_vram_per_layer,
              const MiniCpm5MiraConfig& cfg = {},
              uint32_t n_moe_layers = MiniCpm5ArchSpec::kNumMoeLayers,
              uint32_t n_experts_per_layer = MiniCpm5ArchSpec::kNumRoutedExperts) {
        reset();
        if (n_moe_layers == 0u || n_experts_per_layer == 0u || h_vram_per_layer == 0u) {
            return false;
        }
        const uint32_t capped_h = std::min(h_vram_per_layer, n_experts_per_layer);
        const uint64_t total_slots_u64 = static_cast<uint64_t>(n_moe_layers) * capped_h;
        if (total_slots_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }

        double hot_ratio = cfg.hot_ratio;
        if (!std::isfinite(hot_ratio) || hot_ratio < 0.50 || hot_ratio > 0.98) {
            hot_ratio = 0.85;
        }
        const uint32_t promote_thresh = std::max<uint32_t>(2u, cfg.promote_threshold);

        cache_.emplace(n_moe_layers, n_experts_per_layer, hot_ratio, promote_thresh, capped_h);
        const auto split = cache_->layer_split(0u);
        n_layers_   = n_moe_layers;
        n_experts_  = n_experts_per_layer;
        total_cap_  = static_cast<int32_t>(total_slots_u64);
        hot_cap_    = static_cast<int32_t>(static_cast<uint64_t>(n_moe_layers) * split.hot_capacity);
        stage_cap_  = static_cast<int32_t>(static_cast<uint64_t>(n_moe_layers) * split.stage_capacity);
        return true;
    }

    void reset() {
        cache_.reset();
        n_layers_   = 0u;
        n_experts_  = 0u;
        total_cap_  = 0;
        hot_cap_    = 0;
        stage_cap_  = 0;
        stats_      = MiniCpm5MiraStats{};
    }

    int32_t total_capacity() const noexcept { return total_cap_; }
    int32_t hot_capacity() const noexcept { return hot_cap_; }
    int32_t stage_capacity() const noexcept { return stage_cap_; }

    int32_t hot_used() const noexcept {
        if (!cache_) return 0;
        std::size_t sum = 0u;
        for (uint32_t l = 0u; l < n_layers_; ++l) sum += cache_->hot_count(l);
        return static_cast<int32_t>(sum);
    }

    int32_t stage_used() const noexcept {
        if (!cache_) return 0;
        std::size_t sum = 0u;
        for (uint32_t l = 0u; l < n_layers_; ++l) sum += cache_->stage_count(l);
        return static_cast<int32_t>(sum);
    }

    const MiniCpm5MiraStats& stats() const noexcept { return stats_; }

    MiniCpm5MiraAccessOutcome access(uint32_t moe_layer, uint32_t expert_id) noexcept {
        MiniCpm5MiraAccessOutcome out{};
        if (!cache_ || moe_layer >= n_layers_ || expert_id >= n_experts_ || total_cap_ <= 0) {
            return out;
        }

        const auto res = cache_->access(moe_layer, expert_id);
        const int32_t flat_slot = static_cast<int32_t>(
            static_cast<std::size_t>(moe_layer) * n_experts_ + expert_id);

        switch (res) {
            case strata::common::MiraHotStageCache::AccessOutcome::HitHot:
                out.hit = true;
                out.partition = MiniCpm5MiraPartition::Hot;
                out.slot = flat_slot;
                break;
            case strata::common::MiraHotStageCache::AccessOutcome::HitStage:
                out.hit = true;
                out.partition = MiniCpm5MiraPartition::Stage;
                out.slot = flat_slot;
                break;
            case strata::common::MiraHotStageCache::AccessOutcome::PromotedToHot:
                out.hit = true;
                out.promoted = true;
                out.partition = MiniCpm5MiraPartition::Hot;
                out.slot = flat_slot;
                break;
            case strata::common::MiraHotStageCache::AccessOutcome::MissCold:
                out.hit = false;
                out.admitted_to_stage = (stage_cap_ > 0);
                out.partition = out.admitted_to_stage
                                    ? MiniCpm5MiraPartition::Stage
                                    : MiniCpm5MiraPartition::Hot;
                out.slot = flat_slot;
                if (out.admitted_to_stage) ++stats_.stage_admissions;
                break;
            case strata::common::MiraHotStageCache::AccessOutcome::Invalid:
                break;
        }

        const auto& cs = cache_->stats();
        stats_.accesses        = cs.hot_hits + cs.stage_hits + cs.cold_misses;
        stats_.hot_hits        = cs.hot_hits;
        stats_.stage_hits      = cs.stage_hits;
        stats_.misses          = cs.cold_misses;
        stats_.promotions      = cs.promotions;
        stats_.stage_evictions = cs.stage_evictions;
        stats_.hot_evictions   = cs.hot_evictions;
        return out;
    }

private:
    std::optional<strata::common::MiraHotStageCache> cache_;
    uint32_t          n_layers_   = 0u;
    uint32_t          n_experts_  = 0u;
    int32_t           total_cap_  = 0;
    int32_t           hot_cap_    = 0;
    int32_t           stage_cap_  = 0;
    MiniCpm5MiraStats stats_{};
};

struct MiniCpm5SysfsVramInfo {
    bool     ok          = false;
    uint64_t used_bytes  = 0ull;
    uint64_t total_bytes = 0ull;
    int      card_index  = -1;

    uint64_t free_bytes() const noexcept {
        return (ok && total_bytes >= used_bytes) ? (total_bytes - used_bytes) : 0ull;
    }
};

namespace detail {

inline bool minicpm5_read_sysfs_u64(const std::string& path, uint64_t& out) noexcept {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return false;
    char buf[64] = {};
    const bool got = (std::fgets(buf, static_cast<int>(sizeof(buf)), f) != nullptr);
    std::fclose(f);
    if (!got) return false;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(buf, &end, 10);
    if (end == buf) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

}  // namespace detail

inline MiniCpm5SysfsVramInfo query_minicpm5_sysfs_vram(
    const char* drm_root = "/sys/class/drm",
    uint64_t min_dgpu_total_bytes = 8ull * MiniCpm5ArchSpec::kGiB) noexcept {
    MiniCpm5SysfsVramInfo best{};
    if (drm_root == nullptr || drm_root[0] == '\0') return best;
    const std::string root(drm_root);
    for (int card = 0; card < 16; ++card) {
        const std::string base = root + "/card" + std::to_string(card) + "/device/";
        uint64_t total = 0ull;
        uint64_t used  = 0ull;
        if (!detail::minicpm5_read_sysfs_u64(base + "mem_info_vram_total", total)) continue;
        if (total < min_dgpu_total_bytes) continue;  // Skip Ryzen iGPU carveout
        if (!detail::minicpm5_read_sysfs_u64(base + "mem_info_vram_used", used)) continue;
        if (used > total) used = total;
        if (!best.ok || total > best.total_bytes) {
            best.ok          = true;
            best.used_bytes  = used;
            best.total_bytes = total;
            best.card_index  = card;
        }
    }
    return best;
}

// =============================================================================
// 4. EMA Zipf Online Router Hotset Tracker (delegated to strata::common::ZipfEmaHotsetTracker)
//    with Hysteresis Swap Prevention & Rate-Limited Async PCIe DMA Swap Planner
// =============================================================================

struct MiniCpm5HotsetTrackerConfig {
    uint32_t num_moe_layers          = MiniCpm5ArchSpec::kNumMoeLayers;      // 27
    uint32_t experts_per_layer       = MiniCpm5ArchSpec::kNumRoutedExperts;  // 160
    uint32_t top_k                   = MiniCpm5ArchSpec::kTopKExperts;       // 16
    uint32_t h_vram_per_layer        = MiniCpm5ArchSpec::kNumRoutedExperts;  // Clamped to budget
    uint32_t max_swaps_per_token     = 2u;                                   // Rate-limited async DMA
    uint32_t swap_cooldown_tokens    = 8u;                                   // Hysteresis anti-thrash cooldown
    double   hysteresis_ratio        = 1.35;                                 // promote_h / evict_h >= 1.35
    double   hysteresis_min_margin   = 0.04;                                 // promote_h - evict_h >= 0.04
    double   ewma_alpha              = 0.14;                                 // O(1) lazy-decay EMA alpha
    double   min_promotion_hotness   = 0.06;
    double   min_baseline_hotness    = 0.02;
    uint64_t per_expert_bytes        = MiniCpm5ArchSpec::kQ5KMPerExpertBytes;
    uint64_t vram_cap_bytes          = MiniCpm5ArchSpec::kLinuxVramCapBytes;
    uint64_t mandatory_pinned_bytes  = MiniCpm5ArchSpec::kPinnedTargetBytes +
                                       MiniCpm5ArchSpec::kDSparkBf16Bytes +
                                       MiniCpm5ArchSpec::kDefaultScratchBytes;

    static MiniCpm5HotsetTrackerConfig from_plan(const MiniCpm5RebalancePlan& plan) noexcept {
        MiniCpm5HotsetTrackerConfig cfg{};
        cfg.h_vram_per_layer       = plan.h_vram_per_layer;
        cfg.vram_cap_bytes         = minicpm5_vram_cap_bytes(plan.platform);
        cfg.mandatory_pinned_bytes = plan.pinned.total_pinned_vram_bytes();
        return cfg;
    }
};

struct MiniCpm5AsyncSwapOp {
    uint32_t moe_layer_id       = 0u;    // [0..26] (maps to model layer moe_layer_id + 1)
    uint32_t promote_expert_id  = 0u;    // RAM -> VRAM
    uint32_t evict_expert_id    = 0u;    // VRAM -> RAM
    uint64_t expert_bytes       = 0ull;
    double   promote_hotness    = 0.0;
    double   evict_hotness      = 0.0;
    double   hotness_ratio      = 0.0;
    bool     async_non_blocking = true;
};

struct MiniCpm5TokenStepPlan {
    uint64_t token_step            = 0ull;
    bool     enabled               = false;
    double   delta_kld             = 0.0;
    uint32_t vram_hits             = 0u;
    uint32_t ram_misses            = 0u;
    uint64_t current_vram_bytes    = 0ull;
    bool     decode_stalled        = false;
    std::vector<MiniCpm5AsyncSwapOp> scheduled_swaps;
};

class MiniCpm5OnlineHotsetTracker {
public:
    explicit MiniCpm5OnlineHotsetTracker(
        MiniCpm5HotsetTrackerConfig cfg = MiniCpm5HotsetTrackerConfig{},
        bool enabled_override = is_minicpm5_hotset_rebalance_enabled())
        : cfg_(cfg),
          enabled_(enabled_override),
          total_experts_(static_cast<std::size_t>(cfg.num_moe_layers) * cfg.experts_per_layer),
          ema_tracker_(cfg.num_moe_layers, cfg.experts_per_layer, std::clamp(cfg.ewma_alpha, 0.001, 0.999)),
          last_swap_token_(total_experts_, 0ull),
          in_vram_(total_experts_, uint8_t{0}),
          vram_count_per_layer_(cfg.num_moe_layers, 0u) {
        init_placement();
    }

    bool enabled() const noexcept { return enabled_; }
    const MiniCpm5HotsetTrackerConfig& config() const noexcept { return cfg_; }
    double   delta_kld() const noexcept { return 0.0; }
    uint64_t current_vram_bytes() const noexcept { return current_vram_bytes_; }
    uint64_t peak_vram_bytes() const noexcept { return peak_vram_bytes_; }
    uint64_t total_swaps_executed() const noexcept { return total_swaps_executed_; }
    uint64_t swaps_blocked_by_hysteresis() const noexcept { return swaps_blocked_by_hysteresis_; }
    uint32_t h_vram_per_layer() const noexcept { return active_h_vram_per_layer_; }
    uint32_t ram_spill_per_layer() const noexcept {
        return (cfg_.experts_per_layer >= active_h_vram_per_layer_)
                   ? (cfg_.experts_per_layer - active_h_vram_per_layer_)
                   : 0u;
    }

    bool is_expert_in_vram(uint32_t moe_layer, uint32_t expert_id) const noexcept {
        if (moe_layer >= cfg_.num_moe_layers || expert_id >= cfg_.experts_per_layer) return false;
        return in_vram_[flat_idx(moe_layer, expert_id)] != 0u;
    }

    double current_hotness(uint32_t moe_layer, uint32_t expert_id) const noexcept {
        return ema_tracker_.frequency(moe_layer, expert_id);
    }

    void record_activation(uint32_t moe_layer, uint32_t expert_id, double gate_weight = 1.0) noexcept {
        ema_tracker_.record_access(moe_layer, expert_id, gate_weight);
    }

    MiniCpm5TokenStepPlan step_token(const std::vector<std::vector<uint32_t>>& activated_per_moe_layer) {
        commit_inflight_swaps();
        ++current_token_;
        ema_tracker_.advance_all_steps(1ull);

        MiniCpm5TokenStepPlan plan{};
        plan.token_step         = current_token_;
        plan.enabled            = enabled_;
        plan.delta_kld          = 0.0;
        plan.current_vram_bytes = current_vram_bytes_;

        std::vector<std::pair<uint32_t, uint32_t>> touched_ram_experts;
        touched_ram_experts.reserve(static_cast<std::size_t>(cfg_.num_moe_layers) * cfg_.top_k);

        const uint32_t layer_limit = std::min<uint32_t>(
            cfg_.num_moe_layers, static_cast<uint32_t>(activated_per_moe_layer.size()));

        for (uint32_t l = 0u; l < layer_limit; ++l) {
            for (uint32_t e : activated_per_moe_layer[l]) {
                if (e >= cfg_.experts_per_layer) continue;
                if (is_expert_in_vram(l, e)) {
                    ++plan.vram_hits;
                } else {
                    ++plan.ram_misses;
                    if (enabled_) touched_ram_experts.emplace_back(l, e);
                }
                if (enabled_) record_activation(l, e, 1.0);
            }
        }

        if (!enabled_ || cfg_.max_swaps_per_token == 0u || touched_ram_experts.empty() ||
            active_h_vram_per_layer_ == 0u || active_h_vram_per_layer_ >= cfg_.experts_per_layer) {
            return plan;
        }

        std::vector<int32_t> best_ram_id(cfg_.num_moe_layers, -1);
        std::vector<double>  best_ram_h(cfg_.num_moe_layers, -1.0);
        for (const auto& [l, e] : touched_ram_experts) {
            const double h = current_hotness(l, e);
            if (h > best_ram_h[l]) {
                best_ram_h[l]  = h;
                best_ram_id[l] = static_cast<int32_t>(e);
            }
        }

        struct Candidate {
            MiniCpm5AsyncSwapOp op;
            double gain = 0.0;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(cfg_.num_moe_layers);

        for (uint32_t l = 0u; l < cfg_.num_moe_layers; ++l) {
            const int32_t prom_id = best_ram_id[l];
            if (prom_id < 0 || best_ram_h[l] < cfg_.min_promotion_hotness ||
                vram_count_per_layer_[l] == 0u) {
                continue;
            }
            const std::size_t prom_idx = flat_idx(l, static_cast<uint32_t>(prom_id));
            if (in_cooldown(prom_idx)) {
                ++swaps_blocked_by_hysteresis_;
                continue;
            }

            uint32_t coldest_id = 0u;
            double   coldest_h  = std::numeric_limits<double>::max();
            bool     found      = false;
            const std::size_t base = static_cast<std::size_t>(l) * cfg_.experts_per_layer;
            for (uint32_t e = 0u; e < cfg_.experts_per_layer; ++e) {
                if (in_vram_[base + e] == 0u) continue;
                if (in_cooldown(base + e)) continue;
                const double vh = current_hotness(l, e);
                if (vh < coldest_h) {
                    coldest_h  = vh;
                    coldest_id = e;
                    found      = true;
                }
            }
            if (!found) {
                ++swaps_blocked_by_hysteresis_;
                continue;
            }

            const double prom_h = best_ram_h[l];
            const double margin = prom_h - coldest_h;
            const double ratio  = prom_h / std::max(coldest_h, cfg_.min_baseline_hotness);
            if (ratio >= cfg_.hysteresis_ratio && margin >= cfg_.hysteresis_min_margin) {
                MiniCpm5AsyncSwapOp op{
                    l, static_cast<uint32_t>(prom_id), coldest_id,
                    cfg_.per_expert_bytes, prom_h, coldest_h, ratio, true};
                candidates.push_back(Candidate{op, margin});
            } else {
                ++swaps_blocked_by_hysteresis_;
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) {
                      if (a.gain != b.gain) return a.gain > b.gain;
                      if (a.op.hotness_ratio != b.op.hotness_ratio) return a.op.hotness_ratio > b.op.hotness_ratio;
                      return a.op.moe_layer_id < b.op.moe_layer_id;
                  });

        const std::size_t n_sched = std::min<std::size_t>(candidates.size(), cfg_.max_swaps_per_token);
        inflight_swaps_.clear();
        for (std::size_t i = 0; i < n_sched; ++i) {
            plan.scheduled_swaps.push_back(candidates[i].op);
            inflight_swaps_.push_back(candidates[i].op);
        }
        return plan;
    }

private:
    std::size_t flat_idx(uint32_t moe_layer, uint32_t expert_id) const noexcept {
        return static_cast<std::size_t>(moe_layer) * cfg_.experts_per_layer + expert_id;
    }

    bool in_cooldown(std::size_t idx) const noexcept {
        const uint64_t last = last_swap_token_[idx];
        return last > 0ull && (current_token_ - last) < cfg_.swap_cooldown_tokens;
    }

    void init_placement() {
        const uint64_t avail = (cfg_.vram_cap_bytes > cfg_.mandatory_pinned_bytes)
                                   ? (cfg_.vram_cap_bytes - cfg_.mandatory_pinned_bytes)
                                   : 0ull;
        const uint64_t layer_stride =
            static_cast<uint64_t>(cfg_.num_moe_layers) * cfg_.per_expert_bytes;
        const uint32_t max_by_vram = (layer_stride > 0ull)
                                         ? static_cast<uint32_t>(avail / layer_stride)
                                         : 0u;
        active_h_vram_per_layer_ = std::min({cfg_.h_vram_per_layer, cfg_.experts_per_layer, max_by_vram});

        for (uint32_t l = 0u; l < cfg_.num_moe_layers; ++l) {
            const std::size_t base = static_cast<std::size_t>(l) * cfg_.experts_per_layer;
            std::fill_n(in_vram_.begin() + static_cast<std::ptrdiff_t>(base),
                        active_h_vram_per_layer_, uint8_t{1});
            vram_count_per_layer_[l] = active_h_vram_per_layer_;
        }
        current_vram_bytes_ = cfg_.mandatory_pinned_bytes +
                              static_cast<uint64_t>(cfg_.num_moe_layers) *
                                  active_h_vram_per_layer_ * cfg_.per_expert_bytes;
        peak_vram_bytes_ = current_vram_bytes_;
    }

    void commit_inflight_swaps() noexcept {
        for (const auto& op : inflight_swaps_) {
            const std::size_t prom_idx  = flat_idx(op.moe_layer_id, op.promote_expert_id);
            const std::size_t evict_idx = flat_idx(op.moe_layer_id, op.evict_expert_id);
            if (in_vram_[prom_idx] == 0u && in_vram_[evict_idx] != 0u &&
                current_vram_bytes_ <= cfg_.vram_cap_bytes) {
                in_vram_[evict_idx]         = 0u;
                in_vram_[prom_idx]          = 1u;
                last_swap_token_[evict_idx] = current_token_;
                last_swap_token_[prom_idx]  = current_token_;
                ++total_swaps_executed_;
            }
        }
        inflight_swaps_.clear();
    }

    MiniCpm5HotsetTrackerConfig cfg_;
    bool        enabled_                     = false;
    std::size_t total_experts_               = 0u;
    uint32_t    active_h_vram_per_layer_     = 0u;
    uint64_t    current_token_               = 0ull;
    uint64_t    current_vram_bytes_          = 0ull;
    uint64_t    peak_vram_bytes_             = 0ull;
    uint64_t    total_swaps_executed_        = 0ull;
    uint64_t    swaps_blocked_by_hysteresis_ = 0ull;
    strata::common::ZipfEmaHotsetTracker ema_tracker_;
    std::vector<uint64_t> last_swap_token_;
    std::vector<uint8_t>  in_vram_;
    std::vector<uint32_t> vram_count_per_layer_;
    std::vector<MiniCpm5AsyncSwapOp> inflight_swaps_;
};

// =============================================================================
// 5. RDNA3 64 MiB Infinity Cache (MALL) Pinning Policy for MiniCPM5
// =============================================================================

enum class MiniCpm5MallPolicy : uint8_t {
    DefaultUnhinted   = 0,
    TemporalMallPin   = 1,  // Shared experts, routers, L0 dense, attn, 5L DSpark
    NonTemporalBypass = 2,  // Cold routed experts (SLC=1 bypass)
};

enum class MiniCpm5TensorRole : uint8_t {
    SharedExpert      = 0,
    RouterWeights     = 1,
    DSparkDraft       = 2,
    Layer0DenseFfn    = 3,
    AttentionQkvGateO = 4,
    HotRoutedExpert   = 5,
    ColdRoutedExpert  = 6,
};

struct MiniCpm5MallTensorDesc {
    uint32_t           tensor_id          = 0u;
    uint32_t           layer_id           = 0u;
    MiniCpm5TensorRole role               = MiniCpm5TensorRole::ColdRoutedExpert;
    uint64_t           size_bytes         = 0ull;
    double             access_probability = 0.0;
};

struct MiniCpm5MallPlanSummary {
    bool        enabled                  = false;
    double      delta_kld                = 0.0;
    uint64_t    mall_pin_budget_bytes    = MiniCpm5ArchSpec::kRdna3MallPinBudgetBytes;
    uint64_t    pinned_working_set_bytes = 0ull;
    uint64_t    bypassed_bytes           = 0ull;
    std::size_t pinned_count             = 0u;
    std::size_t bypassed_count           = 0u;
    std::vector<MiniCpm5MallPolicy> policies;
};

inline MiniCpm5MallPlanSummary plan_minicpm5_rdna3_mall(
    const std::vector<MiniCpm5MallTensorDesc>& tensors,
    bool enabled_override = is_minicpm5_hotset_rebalance_enabled(),
    uint64_t pin_budget_bytes = MiniCpm5ArchSpec::kRdna3MallPinBudgetBytes) {
    MiniCpm5MallPlanSummary out{};
    out.enabled               = enabled_override;
    out.delta_kld             = 0.0;
    out.mall_pin_budget_bytes = std::min(pin_budget_bytes, MiniCpm5ArchSpec::kRdna3MallTotalBytes);
    out.policies.assign(tensors.size(), MiniCpm5MallPolicy::DefaultUnhinted);

    if (!enabled_override) {
        return out;
    }

    std::vector<std::size_t> order(tensors.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto& ta = tensors[a];
        const auto& tb = tensors[b];
        if (ta.role != tb.role) return static_cast<uint8_t>(ta.role) < static_cast<uint8_t>(tb.role);
        if (ta.access_probability != tb.access_probability) return ta.access_probability > tb.access_probability;
        return ta.size_bytes < tb.size_bytes;
    });

    uint64_t used = 0ull;
    for (std::size_t idx : order) {
        const auto& t = tensors[idx];
        const bool eligible =
            (t.role != MiniCpm5TensorRole::ColdRoutedExpert) &&
            (t.size_bytes > 0ull) &&
            (used + t.size_bytes <= out.mall_pin_budget_bytes);
        if (eligible) {
            used += t.size_bytes;
            ++out.pinned_count;
            out.policies[idx] = MiniCpm5MallPolicy::TemporalMallPin;
        } else {
            out.bypassed_bytes += t.size_bytes;
            ++out.bypassed_count;
            out.policies[idx] = MiniCpm5MallPolicy::NonTemporalBypass;
        }
    }
    out.pinned_working_set_bytes = used;
    return out;
}

// =============================================================================
// 6. LES 1.0 Layer-Lookahead Predictive Prefetch Staging (L -> L+1 Overlap)
// =============================================================================

inline constexpr const char* kEnvMiniCpm5PrefetchRoute = "STRATA_MINICPM5_PREFETCH_ROUTE";

inline bool is_minicpm5_prefetch_route_enabled() noexcept {
    return strata::common::moe_env_flag_enabled(kEnvMiniCpm5PrefetchRoute);
}

inline bool is_minicpm5_les_prefetch_enabled() noexcept {
    return is_minicpm5_hotset_rebalance_enabled() && is_minicpm5_prefetch_route_enabled();
}

struct MiniCpm5LesPrefetchConfig {
    bool             enabled                  = is_minicpm5_les_prefetch_enabled();
    MiniCpm5Platform platform                 = MiniCpm5Platform::LinuxRocm102;
    uint64_t         staging_slot_bytes       = MiniCpm5ArchSpec::kRdna3MallTotalBytes;  // 64 MiB MALL/VRAM cap
    uint64_t         vram_headroom_bytes      = MiniCpm5ArchSpec::kRdna3MallTotalBytes;
    uint64_t         per_expert_bytes         = MiniCpm5ArchSpec::kQ5KMPerExpertBytes;
    uint64_t         ram_spill_bytes          = 0ull;
    uint64_t         swap_used_bytes          = 0ull;  // Strict 0-SSD invariant: must be 0
    uint32_t         max_prefetch_experts     = MiniCpm5ArchSpec::kTopKExperts;  // Up to top-16
    double           pcie_bw_gbps             = 25.0;   // PCIe 4.0 x16 effective H2D DMA GB/s
    double           default_layer_compute_us = 180.0;  // Layer L attn + shared-expert overlap window
    double           min_predicted_score      = 0.0;

    static MiniCpm5LesPrefetchConfig from_plan(
        const MiniCpm5RebalancePlan& plan,
        bool enabled_override = is_minicpm5_les_prefetch_enabled()) noexcept {
        MiniCpm5LesPrefetchConfig cfg{};
        cfg.enabled             = enabled_override && plan.enabled;
        cfg.platform            = plan.platform;
        cfg.vram_headroom_bytes = plan.vram_headroom_bytes;
        cfg.ram_spill_bytes     = plan.ram_spill_bytes;
        cfg.swap_used_bytes     = plan.swap_used_bytes;
        return cfg;
    }
};

struct MiniCpm5LesPrefetchCandidate {
    uint32_t expert_id       = 0u;
    double   predicted_score = 0.0;
    uint64_t expert_bytes    = MiniCpm5ArchSpec::kQ5KMPerExpertBytes;
};

struct MiniCpm5LesPrefetchOp {
    uint32_t target_moe_layer     = 0u;    // Layer L+1 in [0..26] (model layer L+2)
    uint32_t expert_id            = 0u;
    uint64_t expert_bytes         = 0ull;
    uint64_t staging_offset_bytes = 0ull;
    double   predicted_score      = 0.0;
    bool     non_temporal_bypass  = true;  // Cold expert SLC=1 bypass preserves MALL temporal pins
    bool     async_pcie_dma       = true;
};

struct MiniCpm5LesPrefetchPlan {
    bool                 enabled                        = false;
    bool                 valid                          = false;
    bool                 zero_ssd_ok                    = false;
    bool                 staging_bounded_ok             = false;
    bool                 fully_hidden                   = false;
    uint32_t             current_layer_l                = 0u;
    uint32_t             lookahead_layer_l_plus_1       = 0u;
    uint64_t             effective_staging_budget_bytes = 0ull;
    uint64_t             staged_bytes                   = 0ull;
    uint64_t             swap_used_bytes                = 0ull;  // Always 0
    double               dma_transfer_us                = 0.0;
    double               layer_l_compute_us             = 0.0;
    double               overlapped_us                  = 0.0;
    double               exposed_stall_us               = 0.0;
    double               delta_kld                      = 0.0;   // Lossless prefetch invariant
    FixedBaselineKldTier kld_tier                       = FixedBaselineKldTier::GoldAutoAccept;
    std::vector<MiniCpm5LesPrefetchOp> ops;
};

inline MiniCpm5LesPrefetchPlan prefetch_layer_l_plus_1(
    uint32_t current_moe_layer_l,
    const std::vector<MiniCpm5LesPrefetchCandidate>& lookahead_cold_candidates,
    const MiniCpm5LesPrefetchConfig& cfg = MiniCpm5LesPrefetchConfig{},
    double layer_l_compute_us_override = -1.0) {
    MiniCpm5LesPrefetchPlan plan{};
    plan.enabled                  = cfg.enabled;
    plan.current_layer_l          = current_moe_layer_l;
    plan.lookahead_layer_l_plus_1 = current_moe_layer_l + 1u;
    plan.delta_kld                = 0.0;
    plan.kld_tier                 = FixedBaselineKldTier::GoldAutoAccept;
    plan.swap_used_bytes          = 0ull;

    const double compute_us = (layer_l_compute_us_override >= 0.0 && std::isfinite(layer_l_compute_us_override))
                                  ? layer_l_compute_us_override
                                  : ((cfg.default_layer_compute_us > 0.0 && std::isfinite(cfg.default_layer_compute_us))
                                         ? cfg.default_layer_compute_us
                                         : 0.0);
    plan.layer_l_compute_us = compute_us;

    const uint64_t ram_cap = minicpm5_ram_spill_cap_bytes(cfg.platform);
    plan.zero_ssd_ok = (cfg.swap_used_bytes == 0ull) && (cfg.ram_spill_bytes <= ram_cap);

    const uint64_t mall_cap   = MiniCpm5ArchSpec::kRdna3MallTotalBytes;
    const uint64_t slot_cap   = std::min(cfg.staging_slot_bytes, mall_cap);
    const uint64_t eff_budget = std::min(slot_cap, cfg.vram_headroom_bytes);
    plan.effective_staging_budget_bytes = eff_budget;
    plan.staging_bounded_ok             = (eff_budget <= mall_cap);

    if (!cfg.enabled || !plan.zero_ssd_ok) {
        return plan;
    }

    if (plan.lookahead_layer_l_plus_1 >= MiniCpm5ArchSpec::kNumMoeLayers) {
        plan.valid        = true;
        plan.fully_hidden = true;
        return plan;
    }

    std::vector<MiniCpm5LesPrefetchCandidate> filtered;
    filtered.reserve(lookahead_cold_candidates.size());
    for (const auto& c : lookahead_cold_candidates) {
        if (c.expert_id >= MiniCpm5ArchSpec::kNumRoutedExperts) continue;
        const double score = std::isfinite(c.predicted_score) ? c.predicted_score : 0.0;
        if (score < cfg.min_predicted_score) continue;
        const uint64_t bytes = (c.expert_bytes > 0ull) ? c.expert_bytes : cfg.per_expert_bytes;
        if (bytes == 0ull) continue;
        filtered.push_back(MiniCpm5LesPrefetchCandidate{c.expert_id, score, bytes});
    }

    std::sort(filtered.begin(), filtered.end(),
              [](const MiniCpm5LesPrefetchCandidate& a, const MiniCpm5LesPrefetchCandidate& b) {
                  if (a.predicted_score != b.predicted_score) {
                      return a.predicted_score > b.predicted_score;
                  }
                  return a.expert_id < b.expert_id;
              });

    std::array<bool, MiniCpm5ArchSpec::kNumRoutedExperts> seen{};
    uint64_t offset = 0ull;
    for (const auto& c : filtered) {
        if (plan.ops.size() >= cfg.max_prefetch_experts) break;
        if (seen[c.expert_id]) continue;
        if (offset + c.expert_bytes > eff_budget) continue;
        seen[c.expert_id] = true;

        MiniCpm5LesPrefetchOp op{};
        op.target_moe_layer     = plan.lookahead_layer_l_plus_1;
        op.expert_id            = c.expert_id;
        op.expert_bytes         = c.expert_bytes;
        op.staging_offset_bytes = offset;
        op.predicted_score      = c.predicted_score;
        op.non_temporal_bypass  = true;
        op.async_pcie_dma       = true;
        plan.ops.push_back(op);
        offset += c.expert_bytes;
    }

    plan.staged_bytes       = offset;
    plan.staging_bounded_ok = (plan.staged_bytes <= eff_budget) && (eff_budget <= mall_cap);
    plan.valid              = plan.zero_ssd_ok && plan.staging_bounded_ok;

    const double bw_gbps = (cfg.pcie_bw_gbps > 0.0 && std::isfinite(cfg.pcie_bw_gbps))
                               ? cfg.pcie_bw_gbps
                               : 25.0;
    plan.dma_transfer_us  = static_cast<double>(plan.staged_bytes) / (bw_gbps * 1000.0);
    plan.overlapped_us    = std::min(plan.dma_transfer_us, plan.layer_l_compute_us);
    plan.exposed_stall_us = std::max(0.0, plan.dma_transfer_us - plan.layer_l_compute_us);
    plan.fully_hidden     = (plan.dma_transfer_us <= plan.layer_l_compute_us);
    return plan;
}

inline MiniCpm5LesPrefetchPlan prefetch_layer_l_plus_1(
    uint32_t current_moe_layer_l,
    const std::vector<uint32_t>& predicted_l_plus_1_experts,
    const MiniCpm5OnlineHotsetTracker& tracker,
    const MiniCpm5LesPrefetchConfig& cfg = MiniCpm5LesPrefetchConfig{},
    double layer_l_compute_us_override = -1.0) {
    const uint32_t next_layer = current_moe_layer_l + 1u;
    std::vector<MiniCpm5LesPrefetchCandidate> cold;
    if (cfg.enabled && next_layer < tracker.config().num_moe_layers) {
        cold.reserve(predicted_l_plus_1_experts.size());
        for (std::size_t i = 0; i < predicted_l_plus_1_experts.size(); ++i) {
            const uint32_t e = predicted_l_plus_1_experts[i];
            if (e >= tracker.config().experts_per_layer) continue;
            if (tracker.is_expert_in_vram(next_layer, e)) continue;
            const double h = tracker.current_hotness(next_layer, e);
            const double tie_rank = 1e-6 * static_cast<double>(predicted_l_plus_1_experts.size() - i);
            cold.push_back(MiniCpm5LesPrefetchCandidate{e, h + tie_rank, cfg.per_expert_bytes});
        }
    }
    return prefetch_layer_l_plus_1(current_moe_layer_l, cold, cfg, layer_l_compute_us_override);
}

}  // namespace strata::core

#endif  // STRATA_CORE_MINICPM5_HOTSET_REBALANCER_HPP
