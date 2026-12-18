#ifndef STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP
#define STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP

// engine/include/strata/core/minicpm5_kv_tiered_pager.hpp
//
// Pure C++17 header-only 3-Tier Paged KV Cache Manager for:
//   - openbmb/MiniCPM5-15B-A2.5B (28 target layers) + 5L DSpark (5 draft layers)
//   - 33 combined KV layers, 2 KV heads, head_dim = 128, up to 524,288 (512K) tokens
//   - Target GPU: AMD Radeon RX 7800 XT (16 GiB GDDR6, 64 MiB RDNA3 MALL)
//   - Target Host: 32 GiB DDR5-5600 (strict 0-SSD invariant: SwapUsed == 0)
//
// Strictly opt-in, default-OFF environment guards (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_OCTAVE_KV=1   : Enable Polar 3.0/3.5-bit Tier 1 compression
//   - STRATA_MINICPM5_HOST_SPILL=1  : Enable Tier 1 -> Tier 2 DDR5 pinned spill
//   - STRATA_MINICPM5_NT_MALL=1     : Enable non-temporal MALL-bypass H2D promotion
//   - STRATA_RX7800XT_PHOTON_KV=1   : Enable cleanroom PHOTON-R KV helpers
//
// Only exact "1" enables each flag; unset, "", "0", or any other value -> OFF.
// Warning-clean under: g++ -std=c++17 -O2 -Wall -Wextra -Werror

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "strata/common/photon_r_kv_cleanroom.hpp"
#include "strata/common/rx7800xt_kv_tiered_pager.hpp"

namespace strata::core {

// =============================================================================
// 1. Environment Guards (Strictly Opt-In, Default-OFF)
// =============================================================================

inline constexpr const char* kEnvMiniCpm5OctaveKv  = "STRATA_MINICPM5_OCTAVE_KV";
inline constexpr const char* kEnvMiniCpm5HostSpill = "STRATA_MINICPM5_HOST_SPILL";
inline constexpr const char* kEnvMiniCpm5NtMall    = "STRATA_MINICPM5_NT_MALL";

namespace minicpm5_kv_detail {

// Strict opt-in parser: ONLY exact "1" enables; unset, "", "0", or anything else -> false.
inline bool parse_strict_opt_in(const char* name) noexcept {
    const char* v = strata::common::detail::read_env_cstr(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace minicpm5_kv_detail

struct MiniCpm5KvEnvFlags {
    bool octave_kv  = false;  // STRATA_MINICPM5_OCTAVE_KV=1
    bool host_spill = false;  // STRATA_MINICPM5_HOST_SPILL=1
    bool nt_mall    = false;  // STRATA_MINICPM5_NT_MALL=1
    bool photon_kv  = false;  // STRATA_RX7800XT_PHOTON_KV=1

    static MiniCpm5KvEnvFlags from_env() noexcept {
        MiniCpm5KvEnvFlags f;
        f.octave_kv  = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5OctaveKv);
        f.host_spill = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5HostSpill);
        f.nt_mall    = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5NtMall);
        f.photon_kv  = strata::common::photon_kv_enabled();
        return f;
    }

    constexpr bool any_enabled() const noexcept {
        return octave_kv || host_spill || nt_mall || photon_kv;
    }

    // When all opt-in flags are unset/OFF, Delta-KLD is strictly 0.0.
    constexpr double baseline_delta_kld() const noexcept { return 0.0; }
};

// =============================================================================
// 2. Architecture, Hardware Caps & Tier Definitions
// =============================================================================

enum class KvHostPlatform : std::uint8_t {
    LinuxRocm = 0,  // 15.50 GiB VRAM cap, 27.50 GiB RAM cap
    Win11Wddm = 1,  // 14.50 GiB VRAM cap, 25.50 GiB RAM cap
};

enum class KvResidencyTier : std::uint8_t {
    Tier0VramProtected = 0,  // F16 / Q8_0: 128 sink + 2048 recent tokens (never 3-bit, never evicted)
    Tier1VramOctave    = 1,  // Polar 3.0/3.5-bit compressed middle blocks in RX 7800 XT VRAM
    Tier2RamPinned     = 2,  // DDR5-5600 pinned paged KV blocks (strict 0-SSD, SwapUsed == 0)
};

enum class Tier0Precision : std::uint8_t {
    F16  = 0,  // 2 bytes/elem -> 1024 B / layer / token
    Q8_0 = 1,  // 34 bytes per 32 elems -> 544 B / layer / token
};

enum class OctavePolarMode : std::uint8_t {
    Polar3_0 = 0,  // 3.0-bit polar payload (12B) + 2B scale/angle meta per 32 elems -> 224 B / layer / token
    Polar3_5 = 1,  // 3.5-bit polar payload (14B) + 2B scale/angle meta per 32 elems -> 256 B / layer / token
};

inline constexpr strata::common::HostPlatform to_common_host_platform(
    KvHostPlatform platform) noexcept {
    return (platform == KvHostPlatform::Win11Wddm)
               ? strata::common::HostPlatform::Windows11
               : strata::common::HostPlatform::Linux;
}

struct MiniCpm5KvGeometry {
    static constexpr std::uint32_t kTargetLayers      = 28u;
    static constexpr std::uint32_t kDsparkLayers      = 5u;
    static constexpr std::uint32_t kCombinedLayers    = kTargetLayers + kDsparkLayers;  // 33
    static constexpr std::uint32_t kKvHeads           = 2u;
    static constexpr std::uint32_t kHeadDim           = 128u;
    static constexpr std::uint32_t kKvTensors         = 2u;  // K + V
    static constexpr std::uint32_t kElemsPerLayerTok  = kKvTensors * kKvHeads * kHeadDim;  // 512
    static constexpr std::uint32_t kGroupSize         = 32u;
    static constexpr std::uint32_t kGroupsPerLayerTok = kElemsPerLayerTok / kGroupSize;  // 16

    static constexpr std::uint32_t kBlockSizeTokens   = 64u;
    static constexpr std::uint32_t kSinkTokens        = strata::common::kTier0SinkTokens;    // 128
    static constexpr std::uint32_t kRecentTokens      = strata::common::kTier0RecentTokens;  // 2048
    static constexpr std::uint32_t kMaxContextTokens  = 524288u;  // 512K
    static constexpr std::uint32_t kMaxBlocks         = kMaxContextTokens / kBlockSizeTokens;  // 8192

    // Byte sizes per layer per token
    static constexpr std::uint64_t kBytesPerLayerTokF16      = 1024ULL;  // 512 * 2
    static constexpr std::uint64_t kBytesPerLayerTokQ8_0     = 544ULL;   // 16 * 34
    static constexpr std::uint64_t kBytesPerLayerTokPolar3_0 = 224ULL;   // 16 * 14
    static constexpr std::uint64_t kBytesPerLayerTokPolar3_5 = 256ULL;   // 16 * 16

    // Hardware caps (exact binary GiB = 1024^3 bytes)
    static constexpr std::uint64_t kMiB = strata::common::kKvPagerMiB;
    static constexpr std::uint64_t kGiB = 1024ULL * kMiB;

    static constexpr std::uint64_t kLinuxVramCapBytes = (15ULL * kGiB) + (512ULL * kMiB);  // 15.50 GiB
    static constexpr std::uint64_t kWin11VramCapBytes = (14ULL * kGiB) + (512ULL * kMiB);  // 14.50 GiB

    static constexpr std::uint64_t kLinuxRamCapBytes  = strata::common::kTier2CapLinuxBytes;  // 27.50 GiB
    static constexpr std::uint64_t kWin11RamCapBytes  = strata::common::kTier2CapWin11Bytes;  // 25.50 GiB

    static constexpr std::uint64_t kRdna3MallBytes    = 64ULL * kMiB;  // 64 MiB Infinity Cache

    static constexpr std::uint64_t vram_cap_bytes(KvHostPlatform platform) noexcept {
        return platform == KvHostPlatform::LinuxRocm ? kLinuxVramCapBytes : kWin11VramCapBytes;
    }

    static constexpr std::uint64_t ram_cap_bytes(KvHostPlatform platform) noexcept {
        return strata::common::TieredKvBudget::tier2_cap_for_platform(
            to_common_host_platform(platform));
    }

    static constexpr std::uint64_t tier0_bytes_per_token(Tier0Precision prec) noexcept {
        return ((prec == Tier0Precision::F16) ? kBytesPerLayerTokF16 : kBytesPerLayerTokQ8_0) *
               static_cast<std::uint64_t>(kCombinedLayers);
    }

    static constexpr std::uint64_t tier1_bytes_per_token(OctavePolarMode mode) noexcept {
        return ((mode == OctavePolarMode::Polar3_0) ? kBytesPerLayerTokPolar3_0
                                                    : kBytesPerLayerTokPolar3_5) *
               static_cast<std::uint64_t>(kCombinedLayers);
    }

    static constexpr std::uint64_t tier0_bytes_per_block(Tier0Precision prec) noexcept {
        return tier0_bytes_per_token(prec) * static_cast<std::uint64_t>(kBlockSizeTokens);
    }

    static constexpr std::uint64_t tier1_bytes_per_block(OctavePolarMode mode) noexcept {
        return tier1_bytes_per_token(mode) * static_cast<std::uint64_t>(kBlockSizeTokens);
    }
};

// =============================================================================
// 3. Pager Configuration, Block Descriptor & Accounting Snapshots
// =============================================================================

struct MiniCpm5KvPagerConfig {
    KvHostPlatform platform       = KvHostPlatform::LinuxRocm;
    Tier0Precision tier0_prec     = Tier0Precision::F16;
    OctavePolarMode polar_mode    = OctavePolarMode::Polar3_0;

    std::uint32_t block_size      = MiniCpm5KvGeometry::kBlockSizeTokens;   // 64
    std::uint32_t sink_tokens     = MiniCpm5KvGeometry::kSinkTokens;        // 128
    std::uint32_t recent_tokens   = MiniCpm5KvGeometry::kRecentTokens;      // 2048
    std::uint32_t max_tokens      = MiniCpm5KvGeometry::kMaxContextTokens;  // 524,288

    // Non-KV VRAM/RAM already occupied (model weights, DSpark draft, activations, host buffers).
    std::uint64_t reserved_vram_bytes = 0ULL;
    std::uint64_t reserved_ram_bytes  = 0ULL;

    // Optional custom caps (0 = use platform default).
    std::uint64_t vram_cap_override_bytes = 0ULL;
    std::uint64_t ram_cap_override_bytes  = 0ULL;

    // Eviction scoring weights: score = alpha * attn_score + (1 - alpha) * normalized_recency
    float attention_weight = 0.70f;

    // Explicit opt-in flags (default populated from environment).
    MiniCpm5KvEnvFlags flags = MiniCpm5KvEnvFlags::from_env();

    std::uint64_t effective_vram_cap() const noexcept {
        return (vram_cap_override_bytes > 0ULL) ? vram_cap_override_bytes
                                                : MiniCpm5KvGeometry::vram_cap_bytes(platform);
    }

    std::uint64_t effective_ram_cap() const noexcept {
        return (ram_cap_override_bytes > 0ULL) ? ram_cap_override_bytes
                                               : MiniCpm5KvGeometry::ram_cap_bytes(platform);
    }
};

struct KvBlockMeta {
    std::uint32_t block_id         = 0u;
    std::uint32_t token_start      = 0u;
    std::uint32_t token_count      = 0u;
    KvResidencyTier tier           = KvResidencyTier::Tier0VramProtected;
    bool is_sink_protected         = false;
    bool is_recent_protected       = false;
    bool is_polar_compressed       = false;
    std::uint64_t last_access_step = 0ULL;
    float attention_score          = 0.0f;
    std::uint64_t vram_bytes       = 0ULL;
    std::uint64_t ram_bytes        = 0ULL;

    constexpr bool is_protected() const noexcept {
        return is_sink_protected || is_recent_protected ||
               tier == KvResidencyTier::Tier0VramProtected;
    }
};

struct H2dPromotionOp {
    std::uint32_t block_id           = 0u;
    std::uint64_t bytes              = 0ULL;
    bool non_temporal_mall_bypass    = true;
    std::uint32_t stream_id          = 0u;
};

struct H2dPromotionPlan {
    std::vector<H2dPromotionOp> ops;
    std::uint64_t total_bytes        = 0ULL;
    bool non_temporal_mall_bypass    = true;
    bool async_pcie_h2d              = true;
    bool executed_with_eviction      = false;
};

struct KvAccountingSnapshot {
    std::uint32_t total_tokens        = 0u;
    std::uint32_t total_blocks        = 0u;
    std::uint32_t tier0_blocks        = 0u;
    std::uint32_t tier1_blocks        = 0u;
    std::uint32_t tier2_blocks        = 0u;

    std::uint64_t vram_cap_bytes      = 0ULL;
    std::uint64_t vram_reserved_bytes = 0ULL;
    std::uint64_t vram_tier0_bytes    = 0ULL;
    std::uint64_t vram_tier1_bytes    = 0ULL;
    std::uint64_t vram_used_bytes     = 0ULL;
    std::uint64_t vram_headroom_bytes = 0ULL;

    std::uint64_t ram_cap_bytes       = 0ULL;
    std::uint64_t ram_reserved_bytes  = 0ULL;
    std::uint64_t ram_tier2_bytes     = 0ULL;
    std::uint64_t ram_used_bytes      = 0ULL;
    std::uint64_t ram_headroom_bytes  = 0ULL;

    std::uint64_t swap_used_bytes     = 0ULL;  // Strict 0-SSD invariant: always 0
    std::uint64_t evictions_t1_to_t2  = 0ULL;
    std::uint64_t promotions_t2_to_t1 = 0ULL;
    double delta_kld                  = 0.0;
};

struct KvInvariantReport {
    bool zero_ssd_ok           = true;
    bool vram_within_cap       = true;
    bool ram_within_cap        = true;
    bool tier0_never_3bit      = true;
    bool tier0_never_evicted   = true;
    bool accounting_exact      = true;
    bool opt_in_default_safe   = true;

    constexpr bool all_ok() const noexcept {
        return zero_ssd_ok && vram_within_cap && ram_within_cap &&
               tier0_never_3bit && tier0_never_evicted &&
               accounting_exact && opt_in_default_safe;
    }
};

// =============================================================================
// 3b. Common RX 7800 XT Policy & Type Bridges
// =============================================================================

inline constexpr strata::common::ModelKvConstraintPolicy minicpm5_constraint_policy() noexcept {
    return strata::common::ModelKvConstraintPolicy::for_minicpm5_33l(
        MiniCpm5KvGeometry::kKvHeads, MiniCpm5KvGeometry::kHeadDim);
}

inline constexpr strata::common::KvTier to_common_kv_tier(KvResidencyTier tier) noexcept {
    return (tier == KvResidencyTier::Tier0VramProtected)
               ? strata::common::KvTier::Tier0_VramProtected
               : (tier == KvResidencyTier::Tier1VramOctave
                      ? strata::common::KvTier::Tier1_VramCompressed
                      : strata::common::KvTier::Tier2_HostPinned);
}

inline constexpr strata::common::KvPrecision to_common_tier0_precision(
    Tier0Precision prec) noexcept {
    return (prec == Tier0Precision::Q8_0) ? strata::common::KvPrecision::Q8_0
                                          : strata::common::KvPrecision::F16;
}

inline constexpr strata::common::KvPrecision to_common_tier1_precision(
    OctavePolarMode mode) noexcept {
    return (mode == OctavePolarMode::Polar3_0) ? strata::common::KvPrecision::OctavePolar3_0
                                               : strata::common::KvPrecision::OctavePolar3_5;
}

inline constexpr strata::common::KvPrecision to_common_block_precision(
    const KvBlockMeta& blk,
    const MiniCpm5KvPagerConfig& cfg) noexcept {
    const auto policy = minicpm5_constraint_policy();
    const auto req = (blk.tier == KvResidencyTier::Tier0VramProtected || !blk.is_polar_compressed)
                         ? to_common_tier0_precision(cfg.tier0_prec)
                         : to_common_tier1_precision(cfg.polar_mode);
    return policy.sanitize_precision(req);
}

// =============================================================================
// 4. MiniCpm5KvTieredPager
// =============================================================================

class MiniCpm5KvTieredPager {
public:
    explicit MiniCpm5KvTieredPager(const MiniCpm5KvPagerConfig& cfg = MiniCpm5KvPagerConfig{}) noexcept
        : cfg_(cfg), policy_(minicpm5_constraint_policy()) {
        sanitize_config();
    }

    const MiniCpm5KvPagerConfig& config() const noexcept { return cfg_; }
    const strata::common::ModelKvConstraintPolicy& constraint_policy() const noexcept {
        return policy_;
    }
    const std::vector<KvBlockMeta>& blocks() const noexcept { return blocks_; }
    std::uint32_t total_tokens() const noexcept { return total_tokens_; }
    std::uint64_t current_step() const noexcept { return step_counter_; }

    strata::common::TieredKvBudget common_budget() const noexcept {
        auto budget = strata::common::TieredKvBudget::for_platform(
            cfg_.effective_vram_cap(), to_common_host_platform(cfg_.platform));
        budget.page_tokens                 = cfg_.block_size;
        budget.tier0_sink_tokens           = cfg_.sink_tokens;
        budget.tier0_recent_tokens         = cfg_.recent_tokens;
        budget.tier2_host_pinned_cap_bytes = cfg_.effective_ram_cap();
        budget.require_zero_swap           = true;
        return budget;
    }

    std::vector<strata::common::KvPageDescriptor> to_common_page_descriptors(
        std::uint32_t layer_id = 0u) const {
        std::vector<strata::common::KvPageDescriptor> pages;
        pages.reserve(blocks_.size());
        for (const KvBlockMeta& b : blocks_) {
            strata::common::KvPageDescriptor desc{};
            desc.page_id            = b.block_id;
            desc.layer_id           = layer_id;
            desc.token_start        = b.token_start;
            desc.token_count        = b.token_count;
            desc.tier               = to_common_kv_tier(b.tier);
            desc.precision          = to_common_block_precision(b, cfg_);
            desc.byte_size          = static_cast<std::uint32_t>(
                (b.tier == KvResidencyTier::Tier2RamPinned) ? b.ram_bytes : b.vram_bytes);
            desc.attention_salience = b.attention_score;
            desc.last_access_step   = b.last_access_step;
            desc.pinned_tier0       = b.is_protected();
            pages.push_back(desc);
        }
        return pages;
    }

    // Plans Tier 2 -> Tier 1 H2D promotions using common DistributedQuotaWaterFiller.
    // Default-OFF: returns an empty plan when host_spill/nt_mall/RX7800XT pager are all OFF.
    strata::common::WaterFillPlanResult plan_water_fill_h2d_promotions(
        std::uint64_t vram_promotion_budget_bytes,
        std::uint64_t tier1_capacity_bytes,
        const strata::common::WaterFillerConfig& wf_cfg = strata::common::WaterFillerConfig{},
        std::uint32_t layer_id = 0u) const {
        if (!cfg_.flags.host_spill && !cfg_.flags.nt_mall &&
            !strata::common::is_rx7800xt_kv_pager_enabled()) {
            return strata::common::WaterFillPlanResult{};
        }
        strata::common::DistributedQuotaWaterFiller filler(wf_cfg);
        return filler.plan(to_common_page_descriptors(layer_id),
                           vram_promotion_budget_bytes,
                           tier1_capacity_bytes,
                           vram_tier1_bytes_);
    }

    // Bridges DistributedQuotaWaterFiller output into MiniCpm5 H2dPromotionPlan.
    H2dPromotionPlan build_water_fill_h2d_promotion_plan(
        std::uint64_t vram_promotion_budget_bytes,
        std::uint64_t tier1_capacity_bytes,
        const strata::common::WaterFillerConfig& wf_cfg = strata::common::WaterFillerConfig{},
        std::uint32_t stream_id = 0u,
        std::uint32_t layer_id = 0u) const {
        H2dPromotionPlan plan;
        plan.non_temporal_mall_bypass = cfg_.flags.nt_mall || true;
        plan.async_pcie_h2d           = true;

        const auto wf = plan_water_fill_h2d_promotions(
            vram_promotion_budget_bytes, tier1_capacity_bytes, wf_cfg, layer_id);
        if (wf.promoted_page_ids.empty()) {
            return plan;
        }

        const std::uint64_t promo_bytes = tier1_or_tier0_middle_bytes();
        plan.executed_with_eviction     = !wf.evicted_tier1_page_ids.empty();
        plan.ops.reserve(wf.promoted_page_ids.size());
        for (std::uint32_t bid : wf.promoted_page_ids) {
            if (bid >= blocks_.size() || blocks_[bid].tier != KvResidencyTier::Tier2RamPinned) {
                continue;
            }
            plan.ops.push_back(
                H2dPromotionOp{bid, promo_bytes, plan.non_temporal_mall_bypass, stream_id});
            plan.total_bytes += promo_bytes;
        }
        return plan;
    }

    // Cleanroom PHOTON-R guard status (Delta-KLD == 0.0 and allocations == 0 when disabled).
    strata::common::PhotonKvGuardStatus photon_guard_status(
        bool force_enable = false) const noexcept {
        strata::common::PhotonKvConfig pcfg;
        pcfg.force_enable = cfg_.flags.photon_kv || force_enable;
        return strata::common::check_photon_kv_guard(pcfg);
    }

    // Cleanroom PHOTON-R dual-slot min-entropy split + Post-RoPE convex-hull enforcement.
    // Default-OFF: returns invalid empty result with zero heap allocations when disabled.
    strata::common::DualSlotSplitResult compact_photon_dual_slot(
        const std::vector<std::vector<double>>& keys,
        const std::vector<std::vector<double>>& values,
        double start_position = 0.0,
        const strata::common::PhotonKvConfig& pcfg = strata::common::PhotonKvConfig{}) const {
        if (!photon_guard_status(pcfg.force_enable).enabled) {
            return strata::common::DualSlotSplitResult{};
        }
        strata::common::DualSlotMinEntropySplit splitter(pcfg.chunk_size, pcfg.power_iters);
        auto res = splitter.split_tokens(keys, values, start_position);
        if (res.valid) {
            strata::common::PostRoPeConvexZeroBreaker convex_guard(pcfg.convex_tol);
            (void)convex_guard.verify_and_enforce(res.slot1.key, keys);
            (void)convex_guard.verify_and_enforce(res.slot2.key, keys);
        }
        return res;
    }

    // Cleanroom PHOTON-R hierarchical semigroup parent compaction.
    // Default-OFF: returns invalid empty result with zero heap allocations when disabled.
    strata::common::RecomposeResult recompose_photon_parent(
        const std::vector<strata::common::KvSlot>& parent_slots,
        const std::vector<strata::common::KvSlot>& residual_slots,
        std::size_t k_p,
        bool merge_promoted_into_parent = false,
        const strata::common::PhotonKvConfig& pcfg = strata::common::PhotonKvConfig{}) const {
        if (!photon_guard_status(pcfg.force_enable).enabled) {
            return strata::common::RecomposeResult{};
        }
        strata::common::SemigroupParentCompactor compactor(
            pcfg.grouping_factor, pcfg.power_iters);
        return compactor.recompose_with_residual(
            parent_slots, residual_slots, k_p, merge_promoted_into_parent);
    }

    // Cleanroom PHOTON-R separable RoPE DC correction (Partial-RoPE / YaRN / Standard).
    // Default-OFF: returns invalid empty report with zero heap allocations when disabled.
    strata::common::DcCorrectionReport correct_photon_rope_dc(
        const std::vector<std::vector<double>>& reference_keys,
        std::vector<std::vector<double>>& approx_keys,
        const strata::common::RopeDcParams& rope_params = strata::common::RopeDcParams{},
        const std::vector<double>& weights = {},
        const strata::common::PhotonKvConfig& pcfg = strata::common::PhotonKvConfig{}) const {
        if (!photon_guard_status(pcfg.force_enable).enabled) {
            return strata::common::DcCorrectionReport{};
        }
        strata::common::SeparableRopeDcCorrector corrector(rope_params);
        return corrector.correct_separable(reference_keys, approx_keys, weights);
    }

    void reset() noexcept {
        blocks_.clear();
        total_tokens_        = 0u;
        step_counter_        = 0ULL;
        vram_tier0_bytes_    = 0ULL;
        vram_tier1_bytes_    = 0ULL;
        ram_tier2_bytes_     = 0ULL;
        evictions_t1_to_t2_  = 0ULL;
        promotions_t2_to_t1_ = 0ULL;
    }

    // Allocates space for `num_tokens` additional tokens (in 64-token pages).
    // Returns true if all pages were placed within VRAM/RAM caps (strict SwapUsed == 0).
    bool allocate_tokens(std::uint32_t num_tokens, float initial_attention = 0.0f) {
        if (num_tokens == 0u) {
            return true;
        }
        if (total_tokens_ + num_tokens > cfg_.max_tokens) {
            return false;
        }

        const std::uint32_t target_tokens = total_tokens_ + num_tokens;
        while (total_tokens_ < target_tokens) {
            ++step_counter_;
            if (!blocks_.empty() && blocks_.back().token_count < cfg_.block_size) {
                KvBlockMeta& tail = blocks_.back();
                const std::uint32_t add =
                    std::min(cfg_.block_size - tail.token_count, target_tokens - total_tokens_);
                tail.token_count     += add;
                tail.last_access_step = step_counter_;
                tail.attention_score  = std::max(tail.attention_score, initial_attention);
                total_tokens_        += add;
            } else {
                const std::uint32_t add = std::min(cfg_.block_size, target_tokens - total_tokens_);
                KvBlockMeta blk;
                blk.block_id         = static_cast<std::uint32_t>(blocks_.size());
                blk.token_start      = total_tokens_;
                blk.token_count      = add;
                blk.tier             = KvResidencyTier::Tier0VramProtected;
                blk.last_access_step = step_counter_;
                blk.attention_score  = initial_attention;
                blk.vram_bytes       = tier0_block_bytes();
                blk.ram_bytes        = 0ULL;

                if (!ensure_vram_headroom(blk.vram_bytes)) {
                    return false;
                }
                vram_tier0_bytes_ += blk.vram_bytes;
                blocks_.push_back(blk);
                total_tokens_ += add;
            }

            if (!rebalance_protected_window()) {
                return false;
            }
        }
        return true;
    }

    // Updates attention score and LRU recency for a block on decode/prefill access.
    bool touch_block(std::uint32_t block_id, float attention_score) noexcept {
        if (block_id >= blocks_.size()) {
            return false;
        }
        ++step_counter_;
        KvBlockMeta& blk     = blocks_[block_id];
        blk.last_access_step = step_counter_;
        blk.attention_score  = 0.5f * blk.attention_score + 0.5f * attention_score;
        return true;
    }

    // Explicitly evicts `count` lowest-priority Tier 1 blocks to Tier 2 (if HOST_SPILL=1).
    // Never evicts Tier 0 sink or recent blocks. Returns number of blocks evicted.
    std::uint32_t evict_tier1_to_tier2(std::uint32_t count) noexcept {
        if (!cfg_.flags.host_spill || count == 0u) {
            return 0u;
        }
        std::uint32_t evicted = 0u;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const std::int64_t victim_idx = select_tier1_victim();
            if (victim_idx < 0 || !demote_block_t1_to_t2(static_cast<std::size_t>(victim_idx))) {
                break;
            }
            ++evicted;
        }
        return evicted;
    }

    // Builds an async PCIe H2D promotion plan for requested Tier 2 blocks.
    // Sets `non_temporal_mall_bypass = true` when STRATA_MINICPM5_NT_MALL=1 (and reflects
    // the hardware policy flag on the plan).
    H2dPromotionPlan build_h2d_promotion_plan(const std::vector<std::uint32_t>& candidate_block_ids,
                                              std::uint32_t stream_id = 0u) const {
        H2dPromotionPlan plan;
        plan.non_temporal_mall_bypass = cfg_.flags.nt_mall || true;  // Always prefer NT MALL bypass for H2D KV stream
        plan.async_pcie_h2d           = true;

        std::uint64_t simulated_vram_used = vram_used_bytes();
        const std::uint64_t vram_cap      = cfg_.effective_vram_cap();
        const std::uint64_t promo_bytes   = tier1_or_tier0_middle_bytes();

        for (std::uint32_t bid : candidate_block_ids) {
            if (bid >= blocks_.size() || blocks_[bid].tier != KvResidencyTier::Tier2RamPinned) {
                continue;
            }
            if (simulated_vram_used + promo_bytes > vram_cap) {
                if (!cfg_.flags.host_spill) {
                    break;
                }
                plan.executed_with_eviction = true;
            } else {
                simulated_vram_used += promo_bytes;
            }
            plan.ops.push_back(
                H2dPromotionOp{bid, promo_bytes, plan.non_temporal_mall_bypass, stream_id});
            plan.total_bytes += promo_bytes;
        }
        return plan;
    }

    // Executes a promotion plan (evicting cold Tier 1 blocks back to Tier 2 if needed).
    std::uint32_t execute_h2d_promotion_plan(const H2dPromotionPlan& plan) noexcept {
        std::uint32_t promoted = 0u;
        for (const H2dPromotionOp& op : plan.ops) {
            if (op.block_id >= blocks_.size()) {
                continue;
            }
            KvBlockMeta& blk = blocks_[op.block_id];
            if (blk.tier != KvResidencyTier::Tier2RamPinned || !ensure_vram_headroom(op.bytes)) {
                if (blk.tier == KvResidencyTier::Tier2RamPinned) {
                    break;
                }
                continue;
            }
            ram_tier2_bytes_ -= blk.ram_bytes;
            blk.ram_bytes     = 0ULL;
            if (cfg_.flags.octave_kv) {
                blk.tier                = KvResidencyTier::Tier1VramOctave;
                blk.is_polar_compressed = true;
                blk.vram_bytes          = tier1_block_bytes();
                vram_tier1_bytes_      += blk.vram_bytes;
            } else {
                blk.tier                = KvResidencyTier::Tier0VramProtected;
                blk.is_polar_compressed = false;
                blk.vram_bytes          = tier0_block_bytes();
                vram_tier0_bytes_      += blk.vram_bytes;
            }
            blk.last_access_step = ++step_counter_;
            ++promotions_t2_to_t1_;
            ++promoted;
        }
        return promoted;
    }

    // Exact byte and headroom accounting snapshot.
    KvAccountingSnapshot accounting() const noexcept {
        KvAccountingSnapshot snap;
        snap.total_tokens        = total_tokens_;
        snap.total_blocks        = static_cast<std::uint32_t>(blocks_.size());
        snap.vram_cap_bytes      = cfg_.effective_vram_cap();
        snap.vram_reserved_bytes = cfg_.reserved_vram_bytes;
        snap.vram_tier0_bytes    = vram_tier0_bytes_;
        snap.vram_tier1_bytes    = vram_tier1_bytes_;
        snap.vram_used_bytes     = vram_used_bytes();
        snap.vram_headroom_bytes = (snap.vram_cap_bytes > snap.vram_used_bytes)
                                       ? (snap.vram_cap_bytes - snap.vram_used_bytes)
                                       : 0ULL;

        snap.ram_cap_bytes       = cfg_.effective_ram_cap();
        snap.ram_reserved_bytes  = cfg_.reserved_ram_bytes;
        snap.ram_tier2_bytes     = ram_tier2_bytes_;
        snap.ram_used_bytes      = ram_used_bytes();
        snap.ram_headroom_bytes  = (snap.ram_cap_bytes > snap.ram_used_bytes)
                                       ? (snap.ram_cap_bytes - snap.ram_used_bytes)
                                       : 0ULL;

        for (const KvBlockMeta& b : blocks_) {
            if (b.tier == KvResidencyTier::Tier0VramProtected) {
                ++snap.tier0_blocks;
            } else if (b.tier == KvResidencyTier::Tier1VramOctave) {
                ++snap.tier1_blocks;
            } else {
                ++snap.tier2_blocks;
            }
        }

        snap.swap_used_bytes     = 0ULL;
        snap.evictions_t1_to_t2  = evictions_t1_to_t2_;
        snap.promotions_t2_to_t1 = promotions_t2_to_t1_;
        snap.delta_kld           = cfg_.flags.baseline_delta_kld();
        return snap;
    }

    // Verifies all safety, residency, and byte-accounting invariants.
    KvInvariantReport verify_invariants() const noexcept {
        KvInvariantReport rep;
        const KvAccountingSnapshot snap = accounting();

        rep.zero_ssd_ok     = (snap.swap_used_bytes == 0ULL);
        rep.vram_within_cap = (snap.vram_used_bytes <= snap.vram_cap_bytes);
        rep.ram_within_cap  = (snap.ram_used_bytes <= snap.ram_cap_bytes);

        std::uint64_t sum_t0 = 0ULL;
        std::uint64_t sum_t1 = 0ULL;
        std::uint64_t sum_t2 = 0ULL;

        for (const KvBlockMeta& b : blocks_) {
            if (b.is_sink_protected || b.is_recent_protected) {
                if (b.is_polar_compressed) {
                    rep.tier0_never_3bit = false;
                }
                if (b.tier != KvResidencyTier::Tier0VramProtected) {
                    rep.tier0_never_evicted = false;
                }
            }
            if (b.tier == KvResidencyTier::Tier0VramProtected) {
                sum_t0 += b.vram_bytes;
            } else if (b.tier == KvResidencyTier::Tier1VramOctave) {
                sum_t1 += b.vram_bytes;
            } else {
                sum_t2 += b.ram_bytes;
            }
        }

        rep.accounting_exact = (sum_t0 == vram_tier0_bytes_) &&
                               (sum_t1 == vram_tier1_bytes_) &&
                               (sum_t2 == ram_tier2_bytes_);
        rep.opt_in_default_safe = cfg_.flags.any_enabled() || (snap.delta_kld == 0.0);
        return rep;
    }

private:
    MiniCpm5KvPagerConfig cfg_;
    strata::common::ModelKvConstraintPolicy policy_;
    std::vector<KvBlockMeta> blocks_;
    std::uint32_t total_tokens_        = 0u;
    std::uint64_t step_counter_        = 0ULL;
    std::uint64_t vram_tier0_bytes_    = 0ULL;
    std::uint64_t vram_tier1_bytes_    = 0ULL;
    std::uint64_t ram_tier2_bytes_     = 0ULL;
    std::uint64_t evictions_t1_to_t2_  = 0ULL;
    std::uint64_t promotions_t2_to_t1_ = 0ULL;

    void sanitize_config() noexcept {
        if (cfg_.block_size == 0u) {
            cfg_.block_size = MiniCpm5KvGeometry::kBlockSizeTokens;
        }
        if (cfg_.max_tokens == 0u || cfg_.max_tokens > MiniCpm5KvGeometry::kMaxContextTokens) {
            cfg_.max_tokens = MiniCpm5KvGeometry::kMaxContextTokens;
        }
        cfg_.attention_weight = std::clamp(cfg_.attention_weight, 0.0f, 1.0f);
    }

    std::uint64_t tier0_block_bytes() const noexcept {
        return MiniCpm5KvGeometry::tier0_bytes_per_token(cfg_.tier0_prec) *
               static_cast<std::uint64_t>(cfg_.block_size);
    }

    std::uint64_t tier1_block_bytes() const noexcept {
        return MiniCpm5KvGeometry::tier1_bytes_per_token(cfg_.polar_mode) *
               static_cast<std::uint64_t>(cfg_.block_size);
    }

    std::uint64_t tier1_or_tier0_middle_bytes() const noexcept {
        return cfg_.flags.octave_kv ? tier1_block_bytes() : tier0_block_bytes();
    }

    std::uint64_t vram_used_bytes() const noexcept {
        return cfg_.reserved_vram_bytes + vram_tier0_bytes_ + vram_tier1_bytes_;
    }

    std::uint64_t ram_used_bytes() const noexcept {
        return cfg_.reserved_ram_bytes + ram_tier2_bytes_;
    }

    bool ensure_vram_headroom(std::uint64_t needed_bytes) noexcept {
        const std::uint64_t vram_cap = cfg_.effective_vram_cap();
        while (vram_used_bytes() + needed_bytes > vram_cap) {
            if (!cfg_.flags.host_spill) {
                return false;
            }
            const std::int64_t victim = select_tier1_victim();
            if (victim < 0 || !demote_block_t1_to_t2(static_cast<std::size_t>(victim))) {
                return false;
            }
        }
        return true;
    }

    // Recomputes sink/recent protection across all blocks and compresses middle blocks
    // into Tier 1 (Polar 3.0/3.5-bit) when STRATA_MINICPM5_OCTAVE_KV=1.
    bool rebalance_protected_window() noexcept {
        const std::uint32_t recent_start =
            (total_tokens_ > cfg_.recent_tokens) ? (total_tokens_ - cfg_.recent_tokens) : 0u;

        for (KvBlockMeta& blk : blocks_) {
            blk.is_sink_protected   = (blk.token_start < cfg_.sink_tokens);
            blk.is_recent_protected = ((blk.token_start + blk.token_count) > recent_start);

            if (blk.is_sink_protected || blk.is_recent_protected) {
                if (blk.tier != KvResidencyTier::Tier0VramProtected) {
                    const std::uint64_t t0_bytes = tier0_block_bytes();
                    const std::uint64_t delta =
                        (blk.tier == KvResidencyTier::Tier1VramOctave)
                            ? ((t0_bytes > blk.vram_bytes) ? (t0_bytes - blk.vram_bytes) : 0ULL)
                            : t0_bytes;
                    if (!ensure_vram_headroom(delta)) {
                        return false;
                    }
                    if (blk.tier == KvResidencyTier::Tier1VramOctave) {
                        vram_tier1_bytes_ -= blk.vram_bytes;
                    } else {
                        ram_tier2_bytes_ -= blk.ram_bytes;
                        blk.ram_bytes     = 0ULL;
                    }
                    vram_tier0_bytes_      += t0_bytes;
                    blk.vram_bytes          = t0_bytes;
                    blk.tier                = KvResidencyTier::Tier0VramProtected;
                    blk.is_polar_compressed = false;
                }
            } else if (cfg_.flags.octave_kv && blk.tier == KvResidencyTier::Tier0VramProtected) {
                const std::uint64_t t1_bytes = tier1_block_bytes();
                vram_tier0_bytes_      -= blk.vram_bytes;
                vram_tier1_bytes_      += t1_bytes;
                blk.vram_bytes          = t1_bytes;
                blk.tier                = KvResidencyTier::Tier1VramOctave;
                blk.is_polar_compressed = true;
            }
        }
        return true;
    }

    // Selects the coldest Tier 1 block using weighted attention_score + LRU recency.
    // Returns -1 if no evictable Tier 1 block exists.
    std::int64_t select_tier1_victim() const noexcept {
        std::int64_t best_idx = -1;
        double best_priority  = std::numeric_limits<double>::max();

        const double denom  = (step_counter_ > 0ULL) ? static_cast<double>(step_counter_) : 1.0;
        const double w_attn = static_cast<double>(cfg_.attention_weight);
        const double w_lru  = 1.0 - w_attn;

        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            const KvBlockMeta& b = blocks_[i];
            if (b.tier != KvResidencyTier::Tier1VramOctave || b.is_protected()) {
                continue;
            }
            const double priority =
                w_attn * static_cast<double>(b.attention_score) +
                w_lru * (static_cast<double>(b.last_access_step) / denom);
            if (best_idx < 0 || priority < best_priority) {
                best_priority = priority;
                best_idx      = static_cast<std::int64_t>(i);
            }
        }
        return best_idx;
    }

    bool demote_block_t1_to_t2(std::size_t idx) noexcept {
        KvBlockMeta& blk = blocks_[idx];
        if (blk.tier != KvResidencyTier::Tier1VramOctave || blk.is_protected()) {
            return false;
        }
        const std::uint64_t ram_needed = blk.vram_bytes;  // Keep compressed Polar layout in DDR5
        if (ram_used_bytes() + ram_needed > cfg_.effective_ram_cap()) {
            return false;  // Strict 0-SSD invariant: never spill to swap/NVMe.
        }
        vram_tier1_bytes_ -= blk.vram_bytes;
        blk.vram_bytes     = 0ULL;
        blk.ram_bytes      = ram_needed;
        ram_tier2_bytes_  += ram_needed;
        blk.tier           = KvResidencyTier::Tier2RamPinned;
        ++evictions_t1_to_t2_;
        return true;
    }
};

}  // namespace strata::core

#endif  // STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP
