#ifndef STRATA_KERNELS_MINICPM5_MONOMOE_GFX1101_HPP
#define STRATA_KERNELS_MINICPM5_MONOMOE_GFX1101_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B RDNA 3 (gfx1101 / RX 7800 XT)
// MonoMoE Fused Dispatch, Format-Agnostic Dequant Tile Selector & Waste-Cut
//
// Standard: C++17 (GCC / Clang / MSVC warning-clean)
// Strictly opt-in default-OFF env guard:
//   STRATA_MINICPM5_MONOMOE=1  (Delta-KLD = 0.0 when unset or enabled)
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_MINICPM5_MONOMOE_HD __host__ __device__
#else
#define STRATA_MINICPM5_MONOMOE_HD
#endif

namespace strata {
namespace kernels {
namespace minicpm5_monomoe {

// ============================================================================
// 1. Hardware (RX 7800 XT / gfx1101) & MiniCPM5-15B-A2.5B Specifications
// ============================================================================

struct Gfx1101HardwareSpec {
    static constexpr const char* kArchName               = strata::common::kTargetGpuArch;
    static constexpr uint32_t    kComputeUnits           = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t    kWorkgroupProcessors    = strata::common::Gfx1101HardwareSpec::kNumWgps;
    static constexpr uint32_t    kWaveSize               = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t    kMaxWavesPerWgp         = strata::common::Gfx1101HardwareSpec::kMaxWavesPerCu;
    static constexpr uint32_t    kLdsBytesPerCu          = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
    static constexpr uint32_t    kLdsBanks               = strata::common::Gfx1101HardwareSpec::kLdsBanks;
    static constexpr uint32_t    kLdsBankWidthBytes      = strata::common::Gfx1101HardwareSpec::kLdsBankWidthBytes;
    static constexpr uint32_t    kLdsFullBankStripeBytes = kLdsBanks * kLdsBankWidthBytes;  // 128 B
    static constexpr uint32_t    kMaxVgprsTarget         = strata::common::Gfx1101HardwareSpec::kMaxVgprsPerThreadGuardrail;
    static constexpr uint32_t    kGddr6BusWidthBits      = strata::common::Gfx1101HardwareSpec::kGddr6BusWidthBits;
    static constexpr uint32_t    kGddr6Channels          = 8u;
    static constexpr uint32_t    kGddr6ChannelStrideBytes = 256u;
    static constexpr uint32_t    kDwordx4Bytes           = 16u;
    static constexpr uint32_t    kWave32Dwordx4Bytes     = kWaveSize * kDwordx4Bytes;       // 512 B
    static constexpr uint64_t    kMallBytes              = strata::common::Gfx1101HardwareSpec::kMallBytes;
    static constexpr double      kGddr6PeakBandwidthGBs  = strata::common::Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;
    static constexpr int32_t     kWin11SafeVramCapMib    = static_cast<int32_t>(strata::common::kWin11WddmVramCapMiB);
};

struct MiniCpm5MoeSpec {
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kDenseLayerIndex    = 0u;
    static constexpr uint32_t kMoeFirstLayer      = 1u;
    static constexpr uint32_t kMoeLastLayer       = 27u;
    static constexpr uint32_t kNumMoeLayers       = 27u;
    static constexpr uint32_t kHiddenSize         = 2048u;
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kExpertIntermediate = 512u;  // n_ff_exp = 512
    static constexpr double   kActiveParamsB      = 2.5;
    static constexpr double   kTotalParamsB       = 15.0;
    static constexpr float    kRoutedScaleFactor  = 3.66f;

    STRATA_MINICPM5_MONOMOE_HD static constexpr bool is_moe_layer(uint32_t layer_idx) noexcept {
        return layer_idx >= kMoeFirstLayer && layer_idx <= kMoeLastLayer;
    }
};

static_assert(MiniCpm5MoeSpec::kExpertIntermediate % Gfx1101HardwareSpec::kWaveSize == 0u,
              "MiniCPM5 n_ff_exp=512 must be a clean multiple of Wave32.");
static_assert(MiniCpm5MoeSpec::kHiddenSize % Gfx1101HardwareSpec::kWaveSize == 0u,
              "MiniCPM5 hidden_size=2048 must be a clean multiple of Wave32.");
static_assert(MiniCpm5MoeSpec::kNumRoutedExperts % Gfx1101HardwareSpec::kWaveSize == 0u,
              "MiniCPM5 160 routed experts must divide evenly into Wave32 passes.");

// ============================================================================
// 2. Strictly Opt-In Default-OFF Environment Guard (delegated to strata::common)
// ============================================================================

struct EnvGuardNames {
    static constexpr const char* kMonoMoeEnable  = "STRATA_MINICPM5_MONOMOE";
    static constexpr const char* kGpuMaxHwQueues = strata::common::kForbiddenEnvGpuMaxHwQueues;
    static constexpr const char* kHipGraph       = strata::common::kWin11HipGraphEnv;
    static constexpr const char* kHipSafeCapMib  = "STRATA_HIP_SAFE_CAP_MIB";
};

namespace detail {

STRATA_MINICPM5_MONOMOE_HD inline constexpr uint32_t align_up_u32(
    uint32_t value, uint32_t alignment) noexcept {
    return (alignment == 0u) ? value : (((value + alignment - 1u) / alignment) * alignment);
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

}  // namespace detail

/// Strictly opt-in default-OFF guard: true ONLY when STRATA_MINICPM5_MONOMOE=1.
inline bool minicpm5_monomoe_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup(EnvGuardNames::kMonoMoeEnable));
}

/// True for gfx1101 (RX 7800 XT), tolerating target feature suffixes such as "gfx1101:xnack-".
inline bool is_gfx1101_arch(std::string_view arch) noexcept {
    return arch.size() >= 7u &&
           detail::iequals_ascii(arch.substr(0u, 7u), strata::common::kTargetGpuArch) &&
           (arch.size() == 7u || arch[7u] == ':');
}

/// True only when opt-in env guard is explicitly set AND arch is gfx1101.
inline bool is_minicpm5_monomoe_active(std::string_view arch) noexcept {
    return minicpm5_monomoe_enabled() && is_gfx1101_arch(arch);
}

struct Rx7800XtSafetyAudit {
    bool    gpu_max_hw_queues_unset = true;
    bool    hip_graph_disabled      = true;
    bool    safe_cap_within_limit   = true;
    int32_t safe_cap_mib            = Gfx1101HardwareSpec::kWin11SafeVramCapMib;

    constexpr bool all_ok() const noexcept {
        return gpu_max_hw_queues_unset && hip_graph_disabled && safe_cap_within_limit;
    }
};

inline Rx7800XtSafetyAudit audit_rx7800xt_safety() noexcept {
    Rx7800XtSafetyAudit st{};
    const char* hwq = strata::common::default_env_lookup(EnvGuardNames::kGpuMaxHwQueues);
    st.gpu_max_hw_queues_unset = (hwq == nullptr || hwq[0] == '\0');
    const char* hg = strata::common::default_env_lookup(EnvGuardNames::kHipGraph);
    st.hip_graph_disabled = (hg == nullptr || hg[0] == '\0' || std::strcmp(hg, "0") == 0);
    if (const char* cap = strata::common::default_env_lookup(EnvGuardNames::kHipSafeCapMib);
        cap != nullptr && cap[0] != '\0') {
        st.safe_cap_mib = std::atoi(cap);
        st.safe_cap_within_limit =
            (st.safe_cap_mib > 0 && st.safe_cap_mib <= Gfx1101HardwareSpec::kWin11SafeVramCapMib);
    }
    return st;
}

// ============================================================================
// 3. Wave32 MonoMoE Fused Dispatch Contract (160E top-16, n_ff_exp=512)
// ============================================================================

struct Gfx1101BankStride {
    STRATA_MINICPM5_MONOMOE_HD static constexpr uint32_t lds_conflict_free_stride_bytes(
        uint32_t raw_row_bytes) noexcept {
        const uint32_t aligned = detail::align_up_u32(raw_row_bytes, Gfx1101HardwareSpec::kDwordx4Bytes);
        if (aligned == 0u) return 0u;
        return (aligned % Gfx1101HardwareSpec::kLdsFullBankStripeBytes == 0u)
                   ? (aligned + Gfx1101HardwareSpec::kDwordx4Bytes)
                   : aligned;
    }

    STRATA_MINICPM5_MONOMOE_HD static constexpr uint32_t lds_xor_swizzle_col(
        uint32_t row, uint32_t vec16_col, uint32_t vec16_cols_per_row) noexcept {
        return (vec16_cols_per_row > 0u) ? (vec16_col ^ (row % vec16_cols_per_row)) : vec16_col;
    }

    STRATA_MINICPM5_MONOMOE_HD static constexpr uint32_t gddr6_conflict_free_stride_bytes(
        uint32_t raw_row_bytes) noexcept {
        const uint32_t aligned = detail::align_up_u32(raw_row_bytes, Gfx1101HardwareSpec::kDwordx4Bytes);
        if (aligned == 0u) return 0u;
        constexpr uint32_t kGddr6CampPeriod =
            Gfx1101HardwareSpec::kGddr6Channels * Gfx1101HardwareSpec::kGddr6ChannelStrideBytes;
        return (aligned % kGddr6CampPeriod == 0u)
                   ? (aligned + Gfx1101HardwareSpec::kDwordx4Bytes)
                   : aligned;
    }
};

struct SelfResetParityCounter {
    STRATA_MINICPM5_MONOMOE_HD static constexpr size_t storage_elements(size_t num_tiles) noexcept {
        return num_tiles * 2u;
    }

    STRATA_MINICPM5_MONOMOE_HD static constexpr size_t slot_index(
        size_t tile, uint32_t parity) noexcept {
        return (tile << 1u) | static_cast<size_t>(parity & 1u);
    }

    STRATA_MINICPM5_MONOMOE_HD static constexpr size_t opposite_slot_index(
        size_t tile, uint32_t parity) noexcept {
        return (tile << 1u) | static_cast<size_t>((parity ^ 1u) & 1u);
    }

    static inline void init_zero(uint32_t* done, size_t num_tiles) noexcept {
        if (done == nullptr) return;
        const size_t n = storage_elements(num_tiles);
        for (size_t i = 0u; i < n; ++i) done[i] = 0u;
    }

    STRATA_MINICPM5_MONOMOE_HD static inline bool arrive(
        uint32_t* done, size_t tile, uint32_t expected_producers, uint32_t parity) noexcept {
        if (done == nullptr || expected_producers == 0u) return false;
        const size_t cur = slot_index(tile, parity);
        const size_t opp = opposite_slot_index(tile, parity);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        __threadfence();
        const uint32_t prev = atomicAdd(&done[cur], 1u);
        const bool is_last = (prev + 1u == expected_producers);
        if (is_last) {
            done[opp] = 0u;
            __threadfence();
        }
        return is_last;
#else
        const uint32_t prev = done[cur];
        done[cur] = prev + 1u;
        const bool is_last = (prev + 1u == expected_producers);
        if (is_last) done[opp] = 0u;
        return is_last;
#endif
    }

    STRATA_MINICPM5_MONOMOE_HD static inline bool is_ready(
        const uint32_t* done, size_t tile, uint32_t expected_producers, uint32_t parity) noexcept {
        return (done != nullptr) && (done[slot_index(tile, parity)] >= expected_producers);
    }
};

struct MiniCpm5MonoMoeDispatchPlan {
    static constexpr uint32_t kWaveSize           = Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t kTileN              = 32u;
    static constexpr uint32_t kWavesPerWg         = 4u;
    static constexpr uint32_t kThreadsPerWg       = kWavesPerWg * kWaveSize;
    static constexpr uint32_t kDefaultWgPerCu     = 2u;
    static constexpr uint32_t kMaxVgprsBudget     = Gfx1101HardwareSpec::kMaxVgprsTarget;
    static constexpr uint32_t kEstimatedVgprs     = 56u;
    static constexpr uint32_t kGateUpNTilesPerExp = MiniCpm5MoeSpec::kExpertIntermediate / kTileN;
    static constexpr uint32_t kDownNTilesPerExp   = MiniCpm5MoeSpec::kHiddenSize / kTileN;

    static constexpr uint32_t kLdsActStrideBytes =
        Gfx1101BankStride::lds_conflict_free_stride_bytes(MiniCpm5MoeSpec::kHiddenSize * 4u);
    static constexpr uint32_t kLdsIntermStrideBytes =
        Gfx1101BankStride::lds_conflict_free_stride_bytes(MiniCpm5MoeSpec::kExpertIntermediate * 4u);
    static constexpr uint32_t kLdsReduceBytes =
        Gfx1101BankStride::lds_conflict_free_stride_bytes(kThreadsPerWg * 4u);
    static constexpr uint32_t kLdsBytesPerWg =
        detail::align_up_u32(kLdsActStrideBytes + kLdsIntermStrideBytes + kLdsReduceBytes, 256u);

    static_assert(strata::common::Gfx1101HardwareSpec::vgpr_within_guardrail(kEstimatedVgprs),
                  "MonoMoE Wave32 kernel must stay <= 64 VGPRs.");
    static_assert(strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(kLdsBytesPerWg * kDefaultWgPerCu),
                  "2 WGs/CU MonoMoE LDS working set must fit within 64 KiB LDS/CU.");

    bool     env_enabled        = false;
    bool     arch_supported     = false;
    bool     active             = false;
    uint32_t layer_index        = 0u;
    uint32_t num_tokens         = 0u;
    uint32_t active_experts     = 0u;
    uint32_t cu_count           = Gfx1101HardwareSpec::kComputeUnits;
    uint32_t wg_per_cu          = kDefaultWgPerCu;
    uint32_t max_ctas           = Gfx1101HardwareSpec::kComputeUnits * kDefaultWgPerCu;
    uint32_t total_fused_tiles  = 0u;
    uint32_t launched_ctas      = 0u;
    uint32_t tiles_per_cta_ceil = 0u;
    uint32_t lds_bytes_per_wg   = kLdsBytesPerWg;
    uint32_t lds_bytes_per_cu   = kLdsBytesPerWg * kDefaultWgPerCu;
    uint32_t vgprs_per_thread   = kEstimatedVgprs;
    double   delta_kld          = strata::common::kDefaultOptInDeltaKld;

    STRATA_MINICPM5_MONOMOE_HD constexpr bool is_deadlock_safe() const noexcept {
        return cu_count > 0u &&
               cu_count <= Gfx1101HardwareSpec::kComputeUnits &&
               wg_per_cu > 0u &&
               max_ctas <= cu_count * wg_per_cu &&
               launched_ctas <= max_ctas &&
               strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(lds_bytes_per_cu) &&
               strata::common::Gfx1101HardwareSpec::vgpr_within_guardrail(vgprs_per_thread) &&
               (total_fused_tiles == 0u || launched_ctas > 0u);
    }

    STRATA_MINICPM5_MONOMOE_HD constexpr uint32_t next_tile(
        uint32_t cta_id, uint32_t iter) const noexcept {
        return cta_id + iter * launched_ctas;
    }

    STRATA_MINICPM5_MONOMOE_HD constexpr bool valid_tile(uint32_t tile) const noexcept {
        return tile < total_fused_tiles;
    }
};

inline MiniCpm5MonoMoeDispatchPlan build_monomoe_dispatch_plan(
    std::string_view arch,
    uint32_t layer_index,
    uint32_t num_tokens,
    uint32_t active_expert_assignments,
    uint32_t cu_count_in = Gfx1101HardwareSpec::kComputeUnits,
    uint32_t wg_per_cu_in = MiniCpm5MonoMoeDispatchPlan::kDefaultWgPerCu) noexcept {
    MiniCpm5MonoMoeDispatchPlan plan{};
    plan.env_enabled    = minicpm5_monomoe_enabled();
    plan.arch_supported = is_gfx1101_arch(arch);
    plan.layer_index    = layer_index;
    plan.num_tokens     = num_tokens;
    plan.delta_kld      = strata::common::kDefaultOptInDeltaKld;

    const uint32_t safe_cu = (cu_count_in > 0u && cu_count_in <= Gfx1101HardwareSpec::kComputeUnits)
                                 ? cu_count_in
                                 : Gfx1101HardwareSpec::kComputeUnits;
    const uint32_t max_wg_by_lds = strata::common::Gfx1101HardwareSpec::max_ctas_per_cu_by_lds(
        MiniCpm5MonoMoeDispatchPlan::kLdsBytesPerWg);
    const uint32_t safe_wg = std::min(std::max(1u, wg_per_cu_in), std::max(1u, max_wg_by_lds));

    plan.cu_count         = safe_cu;
    plan.wg_per_cu        = safe_wg;
    plan.max_ctas         = safe_cu * safe_wg;
    plan.lds_bytes_per_wg = MiniCpm5MonoMoeDispatchPlan::kLdsBytesPerWg;
    plan.lds_bytes_per_cu = plan.lds_bytes_per_wg * safe_wg;
    plan.vgprs_per_thread = MiniCpm5MonoMoeDispatchPlan::kEstimatedVgprs;

    if (!MiniCpm5MoeSpec::is_moe_layer(layer_index) || num_tokens == 0u ||
        active_expert_assignments == 0u) {
        return plan;
    }

    const uint32_t max_assignments = num_tokens * MiniCpm5MoeSpec::kTopKExperts;
    plan.active_experts    = std::min(active_expert_assignments, max_assignments);
    plan.total_fused_tiles = plan.active_experts * MiniCpm5MonoMoeDispatchPlan::kGateUpNTilesPerExp;
    plan.launched_ctas     = std::min(plan.total_fused_tiles, plan.max_ctas);
    plan.tiles_per_cta_ceil =
        (plan.total_fused_tiles + plan.launched_ctas - 1u) / plan.launched_ctas;
    plan.active = plan.env_enabled && plan.arch_supported && plan.is_deadlock_safe();
    return plan;
}

// ============================================================================
// 4. Format-Agnostic Dequant Tile Selector (bartowski Q5_K_M / Q4_K_L / Q4_K_M
//    / IQ4_NL / Q4_K_S / IQ4_XS + arbitrary block-quantized layouts)
// ============================================================================

enum class QuantFormatKind : uint8_t {
    kGenericBlock = 0,
    kQ5_K_M       = 1,
    kQ4_K_L       = 2,
    kQ4_K_M       = 3,
    kIQ4_NL       = 4,
    kQ4_K_S       = 5,
    kIQ4_XS       = 6,
};

struct FormatAgnosticQuantDescriptor {
    QuantFormatKind kind                = QuantFormatKind::kGenericBlock;
    const char*     name                = "GENERIC";
    uint32_t        block_elems         = 32u;
    uint32_t        block_bytes         = 18u;
    double          avg_bits_per_weight = 4.50;
    bool            uses_lookup_table   = false;
    uint32_t        lut_bytes           = 0u;

    STRATA_MINICPM5_MONOMOE_HD constexpr bool valid() const noexcept {
        return block_elems > 0u && (block_elems % Gfx1101HardwareSpec::kWaveSize == 0u) &&
               block_bytes > 0u && avg_bits_per_weight > 0.0;
    }

    STRATA_MINICPM5_MONOMOE_HD constexpr uint32_t row_bytes(uint32_t n_in) const noexcept {
        return valid() ? (((n_in + block_elems - 1u) / block_elems) * block_bytes) : 0u;
    }
};

STRATA_MINICPM5_MONOMOE_HD inline constexpr FormatAgnosticQuantDescriptor
describe_bartowski_quant(QuantFormatKind kind) noexcept {
    switch (kind) {
        case QuantFormatKind::kQ5_K_M:  return {kind, "Q5_K_M",  256u, 176u, 5.68, false, 0u};
        case QuantFormatKind::kQ4_K_L:  return {kind, "Q4_K_L",  256u, 144u, 5.52, false, 0u};
        case QuantFormatKind::kQ4_K_M:  return {kind, "Q4_K_M",  256u, 144u, 5.07, false, 0u};
        case QuantFormatKind::kIQ4_NL:  return {kind, "IQ4_NL",   32u,  18u, 5.07, true,  16u};
        case QuantFormatKind::kQ4_K_S:  return {kind, "Q4_K_S",  256u, 144u, 4.80, false, 0u};
        case QuantFormatKind::kIQ4_XS:  return {kind, "IQ4_XS",  256u, 136u, 4.50, true,  16u};
        case QuantFormatKind::kGenericBlock: break;
    }
    return {QuantFormatKind::kGenericBlock, "GENERIC", 32u, 18u, 4.50, false, 0u};
}

inline QuantFormatKind parse_bartowski_quant(std::string_view tag) noexcept {
    if (detail::iequals_ascii(tag, "Q5_K_M")) return QuantFormatKind::kQ5_K_M;
    if (detail::iequals_ascii(tag, "Q4_K_L")) return QuantFormatKind::kQ4_K_L;
    if (detail::iequals_ascii(tag, "Q4_K_M")) return QuantFormatKind::kQ4_K_M;
    if (detail::iequals_ascii(tag, "IQ4_NL")) return QuantFormatKind::kIQ4_NL;
    if (detail::iequals_ascii(tag, "Q4_K_S")) return QuantFormatKind::kQ4_K_S;
    if (detail::iequals_ascii(tag, "IQ4_XS")) return QuantFormatKind::kIQ4_XS;
    return QuantFormatKind::kGenericBlock;
}

inline constexpr std::array<QuantFormatKind, 6> kSupportedBartowskiQuants = {
    QuantFormatKind::kQ5_K_M,
    QuantFormatKind::kQ4_K_L,
    QuantFormatKind::kQ4_K_M,
    QuantFormatKind::kIQ4_NL,
    QuantFormatKind::kQ4_K_S,
    QuantFormatKind::kIQ4_XS,
};

struct FormatAgnosticDequantTilePlan {
    bool     valid                        = false;
    bool     active                       = false;
    QuantFormatKind format_kind           = QuantFormatKind::kGenericBlock;
    uint32_t n_in                         = 0u;
    uint32_t n_out                        = 0u;
    uint32_t block_elems                  = 0u;
    uint32_t block_bytes                  = 0u;
    uint32_t raw_bytes_per_row            = 0u;
    uint32_t aligned_bytes_per_row        = 0u;
    uint32_t gddr6_stride_bytes           = 0u;
    uint32_t dwordx4_loads_per_row        = 0u;
    uint32_t dwordx4_tx_per_wave32        = 0u;
    uint32_t k_tile_elems                 = 0u;
    uint32_t rows_per_wg                  = 0u;
    uint32_t waves_per_wg                 = 0u;
    uint32_t grid_wgs                     = 0u;
    uint32_t lds_bytes_per_wg             = 0u;
    uint32_t active_wgs_per_cu            = 0u;
    uint32_t lds_bytes_per_cu             = 0u;
    uint32_t vgprs_per_thread             = 0u;
    uint32_t dual_issue_interleave        = 0u;
    uint64_t matrix_footprint_bytes       = 0ull;
    bool     fits_mall_64mib              = false;
    double   delta_kld                    = strata::common::kDefaultOptInDeltaKld;
};

inline FormatAgnosticDequantTilePlan select_format_agnostic_dequant_tile(
    std::string_view arch,
    uint32_t n_in,
    uint32_t n_out,
    const FormatAgnosticQuantDescriptor& desc) noexcept {
    FormatAgnosticDequantTilePlan plan{};
    plan.format_kind = desc.kind;
    plan.delta_kld   = strata::common::kDefaultOptInDeltaKld;

    if (!is_gfx1101_arch(arch) || n_in == 0u || n_out == 0u || !desc.valid()) {
        return plan;
    }

    plan.n_in                  = n_in;
    plan.n_out                 = n_out;
    plan.block_elems           = desc.block_elems;
    plan.block_bytes           = desc.block_bytes;
    plan.raw_bytes_per_row     = desc.row_bytes(n_in);
    plan.aligned_bytes_per_row =
        detail::align_up_u32(plan.raw_bytes_per_row, Gfx1101HardwareSpec::kDwordx4Bytes);
    plan.gddr6_stride_bytes =
        Gfx1101BankStride::gddr6_conflict_free_stride_bytes(plan.raw_bytes_per_row);
    plan.dwordx4_loads_per_row = plan.aligned_bytes_per_row / Gfx1101HardwareSpec::kDwordx4Bytes;
    plan.dwordx4_tx_per_wave32 =
        (plan.aligned_bytes_per_row + Gfx1101HardwareSpec::kWave32Dwordx4Bytes - 1u) /
        Gfx1101HardwareSpec::kWave32Dwordx4Bytes;

    const uint32_t rounded_k = detail::align_up_u32(std::min(n_in, 2048u), desc.block_elems);
    plan.k_tile_elems = (rounded_k <= n_in) ? rounded_k : desc.block_elems;

    plan.waves_per_wg = 4u;
    uint32_t rows_wg = 4u;
    if (n_out < Gfx1101HardwareSpec::kComputeUnits * rows_wg) {
        rows_wg = std::max(1u, n_out / Gfx1101HardwareSpec::kComputeUnits);
    }
    plan.rows_per_wg = rows_wg;
    plan.grid_wgs    = (n_out + rows_wg - 1u) / rows_wg;

    const uint32_t act_lds =
        Gfx1101BankStride::lds_conflict_free_stride_bytes(plan.k_tile_elems * 4u);
    const uint32_t lut_lds =
        desc.uses_lookup_table ? detail::align_up_u32(desc.lut_bytes, 16u) : 0u;
    const uint32_t red_lds = Gfx1101BankStride::lds_conflict_free_stride_bytes(
        plan.waves_per_wg * Gfx1101HardwareSpec::kWaveSize * 4u);
    plan.lds_bytes_per_wg = detail::align_up_u32(act_lds + lut_lds + red_lds, 256u);

    const uint32_t max_wgs_lds =
        strata::common::Gfx1101HardwareSpec::max_ctas_per_cu_by_lds(plan.lds_bytes_per_wg);
    const uint32_t wgs_needed_per_cu =
        (plan.grid_wgs + Gfx1101HardwareSpec::kComputeUnits - 1u) /
        Gfx1101HardwareSpec::kComputeUnits;
    plan.active_wgs_per_cu = std::max(1u, std::min({2u, max_wgs_lds, wgs_needed_per_cu}));
    plan.lds_bytes_per_cu  = plan.active_wgs_per_cu * plan.lds_bytes_per_wg;

    plan.vgprs_per_thread      = desc.uses_lookup_table ? 56u : 48u;
    plan.dual_issue_interleave = (plan.dwordx4_tx_per_wave32 >= 2u) ? 4u : 2u;

    plan.matrix_footprint_bytes =
        static_cast<uint64_t>(n_out) * static_cast<uint64_t>(plan.gddr6_stride_bytes);
    plan.fits_mall_64mib = (plan.matrix_footprint_bytes <= Gfx1101HardwareSpec::kMallBytes);

    plan.valid = strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(plan.lds_bytes_per_cu) &&
                 strata::common::Gfx1101HardwareSpec::vgpr_within_guardrail(plan.vgprs_per_thread) &&
                 ((plan.aligned_bytes_per_row % Gfx1101HardwareSpec::kDwordx4Bytes) == 0u) &&
                 ((plan.gddr6_stride_bytes % Gfx1101HardwareSpec::kDwordx4Bytes) == 0u);
    plan.active = plan.valid && minicpm5_monomoe_enabled();
    return plan;
}

inline FormatAgnosticDequantTilePlan select_bartowski_dequant_tile(
    std::string_view arch, uint32_t n_in, uint32_t n_out, QuantFormatKind kind) noexcept {
    return select_format_agnostic_dequant_tile(arch, n_in, n_out, describe_bartowski_quant(kind));
}

struct MiniCpm5RooflineEstimate {
    double active_weight_gb_per_tok = 0.0;
    double baseline_tok_per_s       = 0.0;
    double monomoe_tok_per_s        = 0.0;
    double speedup_ratio            = 1.0;
    double delta_kld                = strata::common::kDefaultOptInDeltaKld;
};

inline MiniCpm5RooflineEstimate estimate_minicpm5_gddr6_roofline(
    const FormatAgnosticQuantDescriptor& desc,
    double baseline_bw_util = 0.78,
    double monomoe_bw_util = 0.92,
    double kv_gb_per_tok = 0.0) noexcept {
    MiniCpm5RooflineEstimate out{};
    if (!desc.valid()) return out;
    out.active_weight_gb_per_tok =
        (MiniCpm5MoeSpec::kActiveParamsB * desc.avg_bits_per_weight / 8.0) + kv_gb_per_tok;
    if (out.active_weight_gb_per_tok <= 0.0) return out;
    out.baseline_tok_per_s =
        (Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs * baseline_bw_util) /
        out.active_weight_gb_per_tok;
    out.monomoe_tok_per_s =
        (Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs * monomoe_bw_util) /
        out.active_weight_gb_per_tok;
    if (out.baseline_tok_per_s > 0.0) {
        out.speedup_ratio = out.monomoe_tok_per_s / out.baseline_tok_per_s;
    }
    return out;
}

// ============================================================================
// 5. RX 7800 XT Waste-Cut Guard (Redundant Sync & Zero-Work Wave Elimination)
// ============================================================================

struct WasteCutInput {
    uint32_t layer_index             = 1u;
    uint32_t num_tokens              = 1u;
    uint32_t active_routed_experts   = MiniCpm5MoeSpec::kTopKExperts;
    uint32_t offloaded_pcie_experts  = 0u;
    bool     uses_self_reset_parity  = true;
    bool     fused_monomoe_dispatch  = true;
    bool     host_readback_requested = false;
};

struct WasteCutDecision {
    bool     active                    = false;
    bool     skip_zero_work_experts    = false;
    bool     skip_empty_pcie_launches  = false;
    bool     skip_per_launch_memset    = false;
    bool     skip_redundant_stage_sync = false;
    bool     skip_redundant_host_sync  = false;
    bool     trim_zero_work_waves      = false;
    uint32_t zero_work_experts_skipped = 0u;
    uint32_t saved_launches_per_layer  = 0u;
    uint32_t saved_syncs_per_layer     = 0u;
    Rx7800XtSafetyAudit safety_audit{};
    double   delta_kld                 = strata::common::kDefaultOptInDeltaKld;
};

inline WasteCutDecision evaluate_waste_cut_guard(
    std::string_view arch, const WasteCutInput& in) noexcept {
    WasteCutDecision d{};
    d.safety_audit = audit_rx7800xt_safety();

    if (!is_minicpm5_monomoe_active(arch) || !MiniCpm5MoeSpec::is_moe_layer(in.layer_index)) {
        return d;
    }

    d.active = true;
    const uint32_t clamped_active =
        std::min(in.active_routed_experts, MiniCpm5MoeSpec::kNumRoutedExperts);
    const uint32_t inactive_experts = MiniCpm5MoeSpec::kNumRoutedExperts - clamped_active;

    if (in.num_tokens == 0u || inactive_experts > 0u) {
        d.skip_zero_work_experts    = true;
        d.trim_zero_work_waves      = true;
        d.zero_work_experts_skipped = (in.num_tokens == 0u)
                                          ? MiniCpm5MoeSpec::kNumRoutedExperts
                                          : inactive_experts;
        d.saved_launches_per_layer += d.zero_work_experts_skipped;
    }
    if (in.offloaded_pcie_experts == 0u) {
        d.skip_empty_pcie_launches = true;
        d.saved_launches_per_layer += 5u;
    }
    if (in.uses_self_reset_parity) {
        d.skip_per_launch_memset = true;
        d.saved_launches_per_layer += 1u;
        d.saved_syncs_per_layer += 1u;
    }
    if (in.fused_monomoe_dispatch && clamped_active > 0u && in.num_tokens > 0u) {
        d.skip_redundant_stage_sync = true;
        d.saved_syncs_per_layer += 2u;
    }
    if (!in.host_readback_requested) {
        d.skip_redundant_host_sync = true;
        d.saved_syncs_per_layer += 1u;
    }
    return d;
}

STRATA_MINICPM5_MONOMOE_HD inline constexpr bool should_launch_wave(
    uint32_t work_items, uint32_t wave_idx) noexcept {
    return work_items > 0u && (wave_idx * Gfx1101HardwareSpec::kWaveSize) < work_items;
}

}  // namespace minicpm5_monomoe
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_MONOMOE_GFX1101_HPP
