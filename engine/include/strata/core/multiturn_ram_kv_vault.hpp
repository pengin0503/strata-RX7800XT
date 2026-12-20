#pragma once
// Multi-Turn RAM KV Vault (Content-Addressed Prefix Persistence in Pinned DDR5 RAM)
// 100% Model-Agnostic, LRU-2 eviction, H2D restore latency/TTFT planner.
// Safety invariants: dynamic STRATA_MULTITURN_RAM_KV_VAULT (default OFF),
// 0-SSD PASS, STRATA_KV_FP8=0, STRATA_HC_Q8=0.

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kMultiTurnRamVaultEnvToggle = "STRATA_MULTITURN_RAM_KV_VAULT";
inline constexpr const char* kMultiTurnRamVaultEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kMultiTurnRamVaultEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kMultiTurnRamVaultEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kMultiTurnRamVaultEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kMultiTurnRamVaultEnvGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

inline constexpr std::uint64_t kMultiTurnRamVaultRecommendedMinCapBytes = 8ULL << 30;
inline constexpr std::uint64_t kMultiTurnRamVaultDefaultCapBytes = 12ULL << 30;
inline constexpr std::uint64_t kMultiTurnRamVaultRecommendedMaxCapBytes = 16ULL << 30;
inline constexpr std::uint64_t kMultiTurnRamVaultHardMaxDdr5CapBytes = 24ULL << 30;
inline constexpr std::uint64_t kMultiTurnRamVaultPageAlignBytes = 4096ULL;
inline constexpr std::uint64_t kMultiTurnRamVaultCacheLineBytes = sota_common::kZen5CacheLineBytes;
inline constexpr std::uint32_t kMultiTurnRamVaultLruK = 2U;
inline constexpr std::uint32_t kMultiTurnRamVaultDefaultBlockTokens = 16U;
inline constexpr std::uint64_t kMultiTurnRamVaultDefaultCorrelatedWindowTicks = 2ULL;
inline constexpr std::uint64_t kMultiTurnRamVaultHashSeed = 0x9E3779B97F4A7C15ULL;
inline constexpr bool kMultiTurnRamVaultZeroSsdPassRequired = true;

inline constexpr std::uint64_t kMultiTurnRamVaultRx7800XtVramTotalBytes = sota_common::kRx7800XtVramBytes;
inline constexpr std::uint64_t kMultiTurnRamVaultRx7800XtVramSafeBytes = 14848ULL << 20;
inline constexpr std::uint64_t kMultiTurnRamVaultRx7800XtMallBytes = sota_common::kRx7800XtMallBytes;
inline constexpr double kMultiTurnRamVaultRx7800XtH2dGBps = 24.5;
inline constexpr double kMultiTurnRamVaultRx7800XtDmaSetupUs = 18.0;
inline constexpr double kMultiTurnRamVaultRx7800XtDefaultPrefillTokPerSec = 2400.0;

inline constexpr std::uint64_t kMultiTurnRamVaultRtx3060VramTotalBytes = sota_common::kRtx3060VramBytes;
inline constexpr std::uint64_t kMultiTurnRamVaultRtx3060VramSafeBytes = 11264ULL << 20;
inline constexpr std::uint64_t kMultiTurnRamVaultRtx3060L2Bytes = sota_common::kRtx3060L2Bytes;
inline constexpr double kMultiTurnRamVaultRtx3060H2dGBps = 22.0;
inline constexpr double kMultiTurnRamVaultRtx3060DmaSetupUs = 14.0;
inline constexpr double kMultiTurnRamVaultRtx3060DefaultPrefillTokPerSec = 1400.0;

namespace multiturn_ram_vault_detail {

inline constexpr std::uint64_t splitmix64_mix(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    constexpr std::uint64_t max_v = (std::numeric_limits<std::uint64_t>::max)();
    return (a > max_v - b) ? max_v : (a + b);
}

inline constexpr std::uint64_t saturating_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    constexpr std::uint64_t max_v = (std::numeric_limits<std::uint64_t>::max)();
    return (a > max_v / b) ? max_v : (a * b);
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (value == 0ULL || alignment <= 1ULL) return value;
    const std::uint64_t rem = value % alignment;
    return (rem == 0ULL) ? value : saturating_add_u64(value, alignment - rem);
}

inline constexpr bool is_finite_positive_double(double v) noexcept {
    return (v == v) && v >= (std::numeric_limits<double>::min)() &&
           v < std::numeric_limits<double>::infinity();
}

inline constexpr bool is_finite_nonneg_double(double v) noexcept {
    return (v == v) && v >= 0.0 && v < std::numeric_limits<double>::infinity();
}

inline const char* read_env_raw(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return nullptr;
#else
    if (!name || name[0] == '\0') return nullptr;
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

inline bool env_exact_one(const char* name) noexcept {
    const char* v = read_env_raw(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = read_env_raw(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

}  // namespace multiturn_ram_vault_detail

inline bool multiturn_ram_kv_vault_enabled() noexcept {
    return multiturn_ram_vault_detail::env_exact_one(kMultiTurnRamVaultEnvToggle);
}
inline bool multiturn_ram_vault_kv_fp8_policy_ok() noexcept {
    return multiturn_ram_vault_detail::env_zero_or_unset(kMultiTurnRamVaultEnvKvFp8);
}
inline bool multiturn_ram_vault_hc_q8_policy_ok() noexcept {
    return multiturn_ram_vault_detail::env_zero_or_unset(kMultiTurnRamVaultEnvHcQ8);
}
inline bool multiturn_ram_vault_zero_ssd_policy_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kMultiTurnRamVaultEnvZeroSsdPass) &&
           multiturn_ram_vault_detail::env_zero_or_unset(kMultiTurnRamVaultEnvAllowSsdSpill);
}
inline bool multiturn_ram_vault_gdn_linear_only_policy_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kMultiTurnRamVaultEnvGdnLinearOnly);
}
inline bool multiturn_ram_vault_runtime_policies_ok() noexcept {
    return multiturn_ram_vault_kv_fp8_policy_ok() &&
           multiturn_ram_vault_hc_q8_policy_ok() &&
           multiturn_ram_vault_zero_ssd_policy_ok() &&
           multiturn_ram_vault_gdn_linear_only_policy_ok();
}

enum class MultiTurnRamVaultStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    PolicyViolation = 2,
    SsdSpillForbidden = 3,
    InvalidConfig = 4,
    InvalidBlock = 5,
    BlockExceedsRamCap = 6,
    NotFound = 7,
};

inline constexpr const char* multiturn_ram_vault_status_name(MultiTurnRamVaultStatus s) noexcept {
    switch (s) {
        case MultiTurnRamVaultStatus::Ok:                 return "Ok";
        case MultiTurnRamVaultStatus::FeatureDisabled:    return "FeatureDisabled";
        case MultiTurnRamVaultStatus::PolicyViolation:    return "PolicyViolation";
        case MultiTurnRamVaultStatus::SsdSpillForbidden:  return "SsdSpillForbidden";
        case MultiTurnRamVaultStatus::InvalidConfig:      return "InvalidConfig";
        case MultiTurnRamVaultStatus::InvalidBlock:       return "InvalidBlock";
        case MultiTurnRamVaultStatus::BlockExceedsRamCap: return "BlockExceedsRamCap";
        case MultiTurnRamVaultStatus::NotFound:           return "NotFound";
    }
    return "InvalidConfig";
}

enum class MultiTurnRamVaultStorageTier : std::uint8_t {
    PinnedDdr5Ram = 0,
    SsdDiskForbidden = 1,
};

enum class MultiTurnRamVaultKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
    Fp8Forbidden = 4,
};

inline constexpr std::uint32_t multiturn_ram_vault_kv_dtype_bits(MultiTurnRamVaultKvDtype dtype) noexcept {
    switch (dtype) {
        case MultiTurnRamVaultKvDtype::Fp16:
        case MultiTurnRamVaultKvDtype::Bf16: return 16U;
        case MultiTurnRamVaultKvDtype::Q8_0: return 8U;
        case MultiTurnRamVaultKvDtype::Q4_0: return 4U;
        case MultiTurnRamVaultKvDtype::Fp8Forbidden: return 0U;
    }
    return 0U;
}

enum class MultiTurnRamVaultBlockRole : std::uint8_t {
    SystemPrompt = 0,
    ToolSchema = 1,
    ToolCallHistory = 2,
    ConversationTurn = 3,
    Generic = 4,
};

inline constexpr bool multiturn_ram_vault_block_role_valid(MultiTurnRamVaultBlockRole r) noexcept {
    return static_cast<std::uint8_t>(r) <= static_cast<std::uint8_t>(MultiTurnRamVaultBlockRole::Generic);
}

enum class MultiTurnRamVaultGpuTarget : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    DualGpuRx7800XtPlusRtx3060 = 2,
};

inline constexpr bool multiturn_ram_vault_gpu_target_valid(MultiTurnRamVaultGpuTarget t) noexcept {
    return static_cast<std::uint8_t>(t) <=
           static_cast<std::uint8_t>(MultiTurnRamVaultGpuTarget::DualGpuRx7800XtPlusRtx3060);
}

inline constexpr const char* multiturn_ram_vault_gpu_target_name(MultiTurnRamVaultGpuTarget t) noexcept {
    switch (t) {
        case MultiTurnRamVaultGpuTarget::Rx7800XtGfx1101:            return "RX_7800_XT_gfx1101";
        case MultiTurnRamVaultGpuTarget::Rtx3060Sm86:                return "RTX_3060_sm_86";
        case MultiTurnRamVaultGpuTarget::DualGpuRx7800XtPlusRtx3060: return "DualGPU_RX7800XT_RTX3060";
    }
    return "Unknown";
}

struct MultiTurnRamVaultModelGeometry {
    std::uint64_t model_fingerprint = 0x1ULL;
    std::uint32_t num_kv_layers = 32U;
    std::uint32_t num_kv_heads = 8U;
    std::uint32_t head_dim = 128U;
    std::uint32_t block_tokens = kMultiTurnRamVaultDefaultBlockTokens;
    MultiTurnRamVaultKvDtype kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
    bool hc_q8_requested = false;

    constexpr bool is_policy_compliant() const noexcept {
        return kv_dtype != MultiTurnRamVaultKvDtype::Fp8Forbidden && !hc_q8_requested;
    }

    constexpr bool is_valid() const noexcept {
        return model_fingerprint != 0ULL && num_kv_layers > 0U && num_kv_heads > 0U &&
               head_dim > 0U && block_tokens > 0U &&
               multiturn_ram_vault_kv_dtype_bits(kv_dtype) > 0U && is_policy_compliant();
    }

    constexpr std::uint64_t bytes_per_block() const noexcept {
        if (!is_valid()) return 0ULL;
        const std::uint64_t bits_per_elem = multiturn_ram_vault_kv_dtype_bits(kv_dtype);
        std::uint64_t elems = 2ULL;
        elems = multiturn_ram_vault_detail::saturating_mul_u64(elems, num_kv_layers);
        elems = multiturn_ram_vault_detail::saturating_mul_u64(elems, num_kv_heads);
        elems = multiturn_ram_vault_detail::saturating_mul_u64(elems, head_dim);
        elems = multiturn_ram_vault_detail::saturating_mul_u64(elems, block_tokens);
        const std::uint64_t bits = multiturn_ram_vault_detail::saturating_mul_u64(elems, bits_per_elem);
        if (bits == (std::numeric_limits<std::uint64_t>::max)()) return bits;
        const std::uint64_t raw_bytes = (bits / 8ULL) + ((bits % 8ULL) != 0ULL ? 1ULL : 0ULL);
        return multiturn_ram_vault_detail::align_up_u64(raw_bytes, kMultiTurnRamVaultPageAlignBytes);
    }
};

struct MultiTurnRamVaultBlockKey {
    std::uint64_t block_hash = 0ULL;
    std::uint64_t parent_hash = 0ULL;
    std::uint32_t block_index = 0U;
    std::uint32_t token_offset = 0U;
    std::uint32_t token_count = 0U;
    std::uint32_t layer_group_id = 0U;
};

inline std::uint64_t multiturn_ram_vault_chain_block_hash(
    std::uint64_t parent_hash,
    const std::uint32_t* tokens,
    std::size_t token_count,
    std::uint64_t model_fingerprint,
    std::uint32_t layer_group_id = 0U,
    std::uint32_t extra_salt = 0U) noexcept {
    std::uint64_t h = multiturn_ram_vault_detail::splitmix64_mix(
        kMultiTurnRamVaultHashSeed ^ parent_hash ^ model_fingerprint);
    h = multiturn_ram_vault_detail::splitmix64_mix(
        h ^ (static_cast<std::uint64_t>(layer_group_id) << 32) ^ static_cast<std::uint64_t>(extra_salt));
    h = multiturn_ram_vault_detail::splitmix64_mix(h ^ static_cast<std::uint64_t>(token_count));

    if (tokens != nullptr) {
        for (std::size_t i = 0; i < token_count; ++i) {
            const std::uint64_t lane =
                (static_cast<std::uint64_t>(tokens[i]) << 32) ^ static_cast<std::uint64_t>(i + 1ULL);
            h = multiturn_ram_vault_detail::splitmix64_mix(h ^ lane);
        }
    }
    return h == 0ULL ? 0xD1B54A32D192ED03ULL : h;
}

inline std::vector<MultiTurnRamVaultBlockKey> multiturn_ram_vault_compute_prefix_keys(
    const std::vector<std::uint32_t>& tokens,
    std::uint32_t block_tokens,
    std::uint64_t model_fingerprint,
    std::uint32_t layer_group_id = 0U,
    bool include_partial_tail = false) {
    std::vector<MultiTurnRamVaultBlockKey> keys;
    if (block_tokens == 0U || tokens.empty() || model_fingerprint == 0ULL) return keys;

    const std::size_t bt = static_cast<std::size_t>(block_tokens);
    const std::size_t full_blocks = tokens.size() / bt;
    const std::size_t remainder = tokens.size() % bt;
    const std::size_t num_blocks = full_blocks + ((include_partial_tail && remainder > 0U) ? 1U : 0U);
    keys.reserve(num_blocks);

    std::uint64_t parent_hash = 0ULL;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t offset = b * bt;
        const std::size_t count = (b < full_blocks) ? bt : remainder;
        const std::uint64_t h = multiturn_ram_vault_chain_block_hash(
            parent_hash, tokens.data() + offset, count, model_fingerprint, layer_group_id, 0U);
        keys.push_back({h, parent_hash, static_cast<std::uint32_t>(b),
                        static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(count),
                        layer_group_id});
        parent_hash = h;
    }
    return keys;
}

struct MultiTurnRamVaultGpuProfile {
    MultiTurnRamVaultGpuTarget target = MultiTurnRamVaultGpuTarget::Rx7800XtGfx1101;
    std::uint64_t vram_total_bytes = kMultiTurnRamVaultRx7800XtVramTotalBytes;
    std::uint64_t vram_safe_cap_bytes = kMultiTurnRamVaultRx7800XtVramSafeBytes;
    std::uint64_t l2_or_mall_bytes = kMultiTurnRamVaultRx7800XtMallBytes;
    double pcie_h2d_effective_gbps = kMultiTurnRamVaultRx7800XtH2dGBps;
    double dma_setup_overhead_us = kMultiTurnRamVaultRx7800XtDmaSetupUs;
    double default_prefill_tokens_per_sec = kMultiTurnRamVaultRx7800XtDefaultPrefillTokPerSec;
    double async_overlap_efficiency = 0.15;

    static constexpr MultiTurnRamVaultGpuProfile rx7800xt_gfx1101() noexcept { return {}; }

    static constexpr MultiTurnRamVaultGpuProfile rtx3060_sm86() noexcept {
        MultiTurnRamVaultGpuProfile p{};
        p.target = MultiTurnRamVaultGpuTarget::Rtx3060Sm86;
        p.vram_total_bytes = kMultiTurnRamVaultRtx3060VramTotalBytes;
        p.vram_safe_cap_bytes = kMultiTurnRamVaultRtx3060VramSafeBytes;
        p.l2_or_mall_bytes = kMultiTurnRamVaultRtx3060L2Bytes;
        p.pcie_h2d_effective_gbps = kMultiTurnRamVaultRtx3060H2dGBps;
        p.dma_setup_overhead_us = kMultiTurnRamVaultRtx3060DmaSetupUs;
        p.default_prefill_tokens_per_sec = kMultiTurnRamVaultRtx3060DefaultPrefillTokPerSec;
        p.async_overlap_efficiency = 0.12;
        return p;
    }

    static constexpr MultiTurnRamVaultGpuProfile dual_gpu_rx7800xt_rtx3060() noexcept {
        MultiTurnRamVaultGpuProfile p{};
        p.target = MultiTurnRamVaultGpuTarget::DualGpuRx7800XtPlusRtx3060;
        p.vram_total_bytes = kMultiTurnRamVaultRx7800XtVramTotalBytes + kMultiTurnRamVaultRtx3060VramTotalBytes;
        p.vram_safe_cap_bytes = kMultiTurnRamVaultRx7800XtVramSafeBytes + kMultiTurnRamVaultRtx3060VramSafeBytes;
        p.l2_or_mall_bytes = kMultiTurnRamVaultRx7800XtMallBytes + kMultiTurnRamVaultRtx3060L2Bytes;
        p.pcie_h2d_effective_gbps = kMultiTurnRamVaultRtx3060H2dGBps;
        p.dma_setup_overhead_us = kMultiTurnRamVaultRx7800XtDmaSetupUs + kMultiTurnRamVaultRtx3060DmaSetupUs;
        p.default_prefill_tokens_per_sec = 3200.0;
        p.async_overlap_efficiency = 0.18;
        return p;
    }

    constexpr bool is_valid() const noexcept {
        return multiturn_ram_vault_gpu_target_valid(target) &&
               vram_total_bytes > 0ULL && vram_safe_cap_bytes > 0ULL &&
               vram_safe_cap_bytes <= vram_total_bytes &&
               multiturn_ram_vault_detail::is_finite_positive_double(pcie_h2d_effective_gbps) &&
               multiturn_ram_vault_detail::is_finite_nonneg_double(dma_setup_overhead_us) &&
               dma_setup_overhead_us <= 1e15 &&
               multiturn_ram_vault_detail::is_finite_positive_double(default_prefill_tokens_per_sec) &&
               multiturn_ram_vault_detail::is_finite_nonneg_double(async_overlap_efficiency) &&
               async_overlap_efficiency <= 0.5;
    }
};

struct MultiTurnRamVaultConfig {
    std::uint64_t pinned_ram_cap_bytes = kMultiTurnRamVaultDefaultCapBytes;
    std::uint64_t correlated_reference_window_ticks = kMultiTurnRamVaultDefaultCorrelatedWindowTicks;
    std::uint64_t prefix_role_recency_bonus_ticks = 64ULL;
    bool protect_system_and_tool_prefixes = true;
    bool allow_ssd_spill = false;
    bool store_payload_bytes = false;
    double min_ttft_savings_ms = 0.5;

    constexpr bool is_valid() const noexcept {
        return !allow_ssd_spill &&
               pinned_ram_cap_bytes >= kMultiTurnRamVaultPageAlignBytes &&
               pinned_ram_cap_bytes <= kMultiTurnRamVaultHardMaxDdr5CapBytes &&
               multiturn_ram_vault_detail::is_finite_nonneg_double(min_ttft_savings_ms);
    }

    constexpr bool is_within_recommended_ram_band() const noexcept {
        return pinned_ram_cap_bytes >= kMultiTurnRamVaultRecommendedMinCapBytes &&
               pinned_ram_cap_bytes <= kMultiTurnRamVaultRecommendedMaxCapBytes;
    }
};

struct MultiTurnRamVaultBlockDesc {
    std::uint64_t block_hash = 0ULL;
    std::uint64_t parent_hash = 0ULL;
    std::uint64_t model_fingerprint = 0ULL;
    std::uint64_t size_bytes = 0ULL;
    std::uint32_t block_index = 0U;
    std::uint32_t token_count = 0U;
    std::uint32_t layer_group_id = 0U;
    MultiTurnRamVaultKvDtype kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
    MultiTurnRamVaultBlockRole role = MultiTurnRamVaultBlockRole::ConversationTurn;
    MultiTurnRamVaultStorageTier requested_tier = MultiTurnRamVaultStorageTier::PinnedDdr5Ram;
    bool hc_q8_requested = false;
};

struct MultiTurnRamVaultEntry {
    std::uint64_t block_hash = 0ULL;
    std::uint64_t parent_hash = 0ULL;
    std::uint64_t model_fingerprint = 0ULL;
    std::uint64_t size_bytes = 0ULL;
    std::uint64_t aligned_bytes = 0ULL;
    std::uint32_t block_index = 0U;
    std::uint32_t token_count = 0U;
    std::uint32_t layer_group_id = 0U;
    MultiTurnRamVaultKvDtype kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
    MultiTurnRamVaultBlockRole role = MultiTurnRamVaultBlockRole::ConversationTurn;

    std::uint64_t insert_tick = 0ULL;
    std::uint64_t last_access_tick = 0ULL;
    std::uint64_t second_last_access_tick = 0ULL;
    std::uint64_t access_count = 0ULL;
    std::uint64_t distinct_turn_hits = 0ULL;

    std::vector<std::uint8_t> payload;

    constexpr bool is_recurrent_k2() const noexcept {
        return distinct_turn_hits >= kMultiTurnRamVaultLruK && second_last_access_tick > 0ULL;
    }

    constexpr bool is_protected_prefix_role() const noexcept {
        return role == MultiTurnRamVaultBlockRole::SystemPrompt ||
               role == MultiTurnRamVaultBlockRole::ToolSchema;
    }
};

struct MultiTurnRamVaultPrefixMatch {
    MultiTurnRamVaultStatus status = MultiTurnRamVaultStatus::Ok;
    std::size_t total_blocks = 0U;
    std::size_t matched_blocks = 0U;
    std::size_t total_tokens = 0U;
    std::size_t matched_tokens = 0U;
    std::size_t remaining_prefill_tokens = 0U;
    std::uint64_t matched_bytes = 0ULL;
    double prefix_hit_ratio = 0.0;
    std::vector<std::uint64_t> matched_block_hashes;
    bool zero_ssd_pass = true;
};

struct MultiTurnRamVaultRestorePlan {
    MultiTurnRamVaultStatus status = MultiTurnRamVaultStatus::Ok;
    MultiTurnRamVaultGpuTarget gpu_target = MultiTurnRamVaultGpuTarget::Rx7800XtGfx1101;
    std::size_t matched_blocks = 0U;
    std::size_t matched_tokens = 0U;
    std::size_t remaining_prefill_tokens = 0U;
    std::uint64_t h2d_transfer_bytes = 0ULL;
    std::uint64_t vram_kv_budget_bytes = 0ULL;
    double h2d_restore_latency_ms = 0.0;
    double baseline_prefill_ttft_ms = 0.0;
    double restored_ttft_ms = 0.0;
    double ttft_savings_ms = 0.0;
    double ttft_speedup_ratio = 1.0;
    bool fits_vram_budget = false;
    bool recommend_restore = false;
    bool zero_ssd_pass = true;
    bool policy_ok = true;
};

struct MultiTurnRamVaultStats {
    std::uint64_t pinned_ram_cap_bytes = 0ULL;
    std::uint64_t pinned_ram_used_bytes = 0ULL;
    std::uint64_t ssd_bytes_written = 0ULL;
    std::uint64_t ssd_spill_rejections = 0ULL;
    std::uint64_t policy_rejections = 0ULL;
    std::size_t block_count = 0U;
    std::uint64_t logical_tick = 0ULL;
    std::uint64_t total_inserts = 0ULL;
    std::uint64_t total_dedup_hits = 0ULL;
    std::uint64_t total_prefix_lookups = 0ULL;
    std::uint64_t total_blocks_matched = 0ULL;
    std::uint64_t total_evictions = 0ULL;
    std::uint64_t evictions_one_off = 0ULL;
    std::uint64_t evictions_recurrent_k2 = 0ULL;
    bool zero_ssd_pass = true;

    constexpr double ram_utilization() const noexcept {
        if (pinned_ram_cap_bytes == 0ULL) return 0.0;
        return static_cast<double>(pinned_ram_used_bytes) / static_cast<double>(pinned_ram_cap_bytes);
    }
};

class MultiTurnRamKvVault {
public:
    explicit MultiTurnRamKvVault(MultiTurnRamVaultConfig config = MultiTurnRamVaultConfig{})
        : config_(config.is_valid() ? config : MultiTurnRamVaultConfig{}) {}

    const MultiTurnRamVaultConfig& config() const noexcept { return config_; }

    MultiTurnRamVaultStatus reconfigure(const MultiTurnRamVaultConfig& new_config) noexcept {
        if (new_config.allow_ssd_spill) {
            ++ssd_spill_rejections_;
            return MultiTurnRamVaultStatus::SsdSpillForbidden;
        }
        if (!new_config.is_valid()) return MultiTurnRamVaultStatus::InvalidConfig;
        config_ = new_config;
        while (pinned_ram_used_bytes_ > config_.pinned_ram_cap_bytes && !entries_.empty()) {
            if (!evict_one_lru_k2_victim()) break;
        }
        return MultiTurnRamVaultStatus::Ok;
    }

    void clear() noexcept {
        entries_.clear();
        pinned_ram_used_bytes_ = 0ULL;
    }

    std::uint64_t advance_tick(std::uint64_t delta = 1ULL) noexcept {
        logical_tick_ = multiturn_ram_vault_detail::saturating_add_u64(
            logical_tick_, delta == 0ULL ? 1ULL : delta);
        return logical_tick_;
    }

    std::uint64_t current_tick() const noexcept { return logical_tick_; }

    bool contains(std::uint64_t block_hash) const noexcept {
        return entries_.find(block_hash) != entries_.end();
    }

    const MultiTurnRamVaultEntry* peek(std::uint64_t block_hash) const noexcept {
        const auto it = entries_.find(block_hash);
        return (it == entries_.end()) ? nullptr : &it->second;
    }

    MultiTurnRamVaultStatus put_block(
        const MultiTurnRamVaultBlockDesc& desc,
        const std::uint8_t* payload_data = nullptr,
        std::size_t payload_size = 0U) {
        const auto pol = check_policies(
            desc.requested_tier != MultiTurnRamVaultStorageTier::PinnedDdr5Ram,
            desc.kv_dtype == MultiTurnRamVaultKvDtype::Fp8Forbidden || desc.hc_q8_requested);
        if (pol != MultiTurnRamVaultStatus::Ok) return pol;
        return put_block_validated(desc, payload_data, payload_size);
    }

    MultiTurnRamVaultStatus put_block_if_enabled(
        const MultiTurnRamVaultBlockDesc& desc,
        const std::uint8_t* payload_data = nullptr,
        std::size_t payload_size = 0U) {
        if (!multiturn_ram_kv_vault_enabled()) return MultiTurnRamVaultStatus::FeatureDisabled;
        return put_block(desc, payload_data, payload_size);
    }

    MultiTurnRamVaultStatus store_prefix_sequence(
        const std::vector<std::uint32_t>& tokens,
        const MultiTurnRamVaultModelGeometry& geometry,
        MultiTurnRamVaultBlockRole role = MultiTurnRamVaultBlockRole::ConversationTurn,
        std::uint32_t layer_group_id = 0U,
        std::size_t* out_blocks_stored = nullptr) {
        if (out_blocks_stored != nullptr) *out_blocks_stored = 0U;
        const auto pol = check_policies(false, !geometry.is_policy_compliant());
        if (pol != MultiTurnRamVaultStatus::Ok) return pol;
        if (!geometry.is_valid() || !multiturn_ram_vault_block_role_valid(role)) {
            return MultiTurnRamVaultStatus::InvalidBlock;
        }

        const std::uint64_t block_bytes = geometry.bytes_per_block();
        const std::size_t bt = static_cast<std::size_t>(geometry.block_tokens);
        const std::size_t full_blocks = tokens.size() / bt;
        std::size_t stored = 0U;
        std::uint64_t parent_hash = 0ULL;
        for (std::size_t b = 0; b < full_blocks; ++b) {
            const std::uint64_t h = multiturn_ram_vault_chain_block_hash(
                parent_hash, tokens.data() + (b * bt), bt, geometry.model_fingerprint, layer_group_id, 0U);
            MultiTurnRamVaultBlockDesc desc{};
            desc.block_hash = h;
            desc.parent_hash = parent_hash;
            desc.model_fingerprint = geometry.model_fingerprint;
            desc.size_bytes = block_bytes;
            desc.block_index = static_cast<std::uint32_t>(b);
            desc.token_count = geometry.block_tokens;
            desc.layer_group_id = layer_group_id;
            desc.kv_dtype = geometry.kv_dtype;
            desc.role = role;
            desc.requested_tier = MultiTurnRamVaultStorageTier::PinnedDdr5Ram;
            desc.hc_q8_requested = geometry.hc_q8_requested;

            const auto st = put_block_validated(desc, nullptr, 0U);
            if (st != MultiTurnRamVaultStatus::Ok) {
                if (out_blocks_stored != nullptr) *out_blocks_stored = stored;
                return st;
            }
            parent_hash = h;
            ++stored;
        }
        if (out_blocks_stored != nullptr) *out_blocks_stored = stored;
        return MultiTurnRamVaultStatus::Ok;
    }

    MultiTurnRamVaultStatus store_prefix_sequence_if_enabled(
        const std::vector<std::uint32_t>& tokens,
        const MultiTurnRamVaultModelGeometry& geometry,
        MultiTurnRamVaultBlockRole role = MultiTurnRamVaultBlockRole::ConversationTurn,
        std::uint32_t layer_group_id = 0U,
        std::size_t* out_blocks_stored = nullptr) {
        if (!multiturn_ram_kv_vault_enabled()) {
            if (out_blocks_stored != nullptr) *out_blocks_stored = 0U;
            return MultiTurnRamVaultStatus::FeatureDisabled;
        }
        return store_prefix_sequence(tokens, geometry, role, layer_group_id, out_blocks_stored);
    }

    MultiTurnRamVaultPrefixMatch match_prefix(
        const std::vector<std::uint32_t>& tokens,
        const MultiTurnRamVaultModelGeometry& geometry,
        std::uint32_t layer_group_id = 0U,
        bool touch_on_match = true) {
        MultiTurnRamVaultPrefixMatch res{};
        res.total_tokens = tokens.size();
        res.remaining_prefill_tokens = tokens.size();
        res.zero_ssd_pass = true;

        const auto pol = check_policies(false, !geometry.is_policy_compliant());
        if (pol != MultiTurnRamVaultStatus::Ok) {
            res.status = pol;
            return res;
        }
        if (!geometry.is_valid()) {
            res.status = MultiTurnRamVaultStatus::InvalidBlock;
            return res;
        }

        const std::size_t bt = static_cast<std::size_t>(geometry.block_tokens);
        const std::size_t full_blocks = tokens.size() / bt;
        res.total_blocks = full_blocks;
        ++total_prefix_lookups_;

        const std::uint64_t lookup_tick = touch_on_match ? advance_tick(1ULL) : logical_tick_;
        std::uint64_t parent_hash = 0ULL;
        for (std::size_t b = 0; b < full_blocks; ++b) {
            const std::uint64_t h = multiturn_ram_vault_chain_block_hash(
                parent_hash, tokens.data() + (b * bt), bt, geometry.model_fingerprint, layer_group_id, 0U);
            auto it = entries_.find(h);
            if (it == entries_.end() ||
                it->second.model_fingerprint != geometry.model_fingerprint ||
                it->second.kv_dtype != geometry.kv_dtype ||
                it->second.layer_group_id != layer_group_id ||
                it->second.parent_hash != parent_hash ||
                it->second.block_index != b ||
                static_cast<std::size_t>(it->second.token_count) != bt) {
                break;
            }
            if (touch_on_match) touch_entry(it->second, lookup_tick);
            ++res.matched_blocks;
            res.matched_tokens += static_cast<std::size_t>(it->second.token_count);
            res.matched_bytes =
                multiturn_ram_vault_detail::saturating_add_u64(res.matched_bytes, it->second.aligned_bytes);
            res.matched_block_hashes.push_back(h);
            parent_hash = h;
        }

        total_blocks_matched_ += static_cast<std::uint64_t>(res.matched_blocks);
        res.remaining_prefill_tokens =
            (res.total_tokens >= res.matched_tokens) ? (res.total_tokens - res.matched_tokens) : 0U;
        res.prefix_hit_ratio =
            (res.total_tokens > 0U)
                ? (static_cast<double>(res.matched_tokens) / static_cast<double>(res.total_tokens))
                : 0.0;
        res.status = MultiTurnRamVaultStatus::Ok;
        return res;
    }

    MultiTurnRamVaultPrefixMatch match_prefix_if_enabled(
        const std::vector<std::uint32_t>& tokens,
        const MultiTurnRamVaultModelGeometry& geometry,
        std::uint32_t layer_group_id = 0U,
        bool touch_on_match = true) {
        if (!multiturn_ram_kv_vault_enabled()) {
            MultiTurnRamVaultPrefixMatch res{};
            res.status = MultiTurnRamVaultStatus::FeatureDisabled;
            res.total_tokens = tokens.size();
            res.remaining_prefill_tokens = tokens.size();
            res.zero_ssd_pass = true;
            return res;
        }
        return match_prefix(tokens, geometry, layer_group_id, touch_on_match);
    }

    MultiTurnRamVaultRestorePlan plan_h2d_restore(
        const MultiTurnRamVaultPrefixMatch& match,
        const MultiTurnRamVaultGpuProfile& gpu,
        std::uint64_t available_vram_kv_budget_bytes = 0ULL,
        double prefill_tokens_per_sec_override = 0.0) const noexcept {
        MultiTurnRamVaultRestorePlan plan{};
        plan.gpu_target = gpu.target;
        plan.matched_blocks = match.matched_blocks;
        plan.matched_tokens = match.matched_tokens;
        plan.remaining_prefill_tokens = match.remaining_prefill_tokens;
        plan.zero_ssd_pass = true;

        if (!multiturn_ram_vault_zero_ssd_policy_ok()) {
            plan.status = MultiTurnRamVaultStatus::SsdSpillForbidden;
            plan.policy_ok = false;
            return plan;
        }
        plan.policy_ok = multiturn_ram_vault_kv_fp8_policy_ok() &&
                         multiturn_ram_vault_hc_q8_policy_ok() &&
                         multiturn_ram_vault_gdn_linear_only_policy_ok();
        if (!plan.policy_ok) {
            plan.status = MultiTurnRamVaultStatus::PolicyViolation;
            return plan;
        }
        if (!gpu.is_valid()) {
            plan.status = MultiTurnRamVaultStatus::InvalidConfig;
            return plan;
        }
        if (match.status != MultiTurnRamVaultStatus::Ok) {
            plan.status = match.status;
            return plan;
        }

        const double prefill_tps =
            multiturn_ram_vault_detail::is_finite_positive_double(prefill_tokens_per_sec_override)
                ? prefill_tokens_per_sec_override
                : gpu.default_prefill_tokens_per_sec;

        const std::uint64_t effective_vram_budget =
            (available_vram_kv_budget_bytes > 0ULL)
                ? std::min(available_vram_kv_budget_bytes, gpu.vram_safe_cap_bytes)
                : gpu.vram_safe_cap_bytes;

        plan.vram_kv_budget_bytes = effective_vram_budget;
        plan.h2d_transfer_bytes =
            multiturn_ram_vault_detail::align_up_u64(match.matched_bytes, kMultiTurnRamVaultPageAlignBytes);
        plan.fits_vram_budget = (plan.h2d_transfer_bytes <= effective_vram_budget);

        const double raw_baseline_ms = (static_cast<double>(match.total_tokens) / prefill_tps) * 1000.0;
        plan.baseline_prefill_ttft_ms = sota_common::sanitize_finite_f64(raw_baseline_ms, 0.0);

        auto return_no_restore = [&]() noexcept {
            plan.h2d_restore_latency_ms = 0.0;
            plan.restored_ttft_ms = plan.baseline_prefill_ttft_ms;
            plan.ttft_savings_ms = 0.0;
            plan.ttft_speedup_ratio = 1.0;
            plan.recommend_restore = false;
            plan.status = MultiTurnRamVaultStatus::Ok;
            return plan;
        };

        if (match.matched_blocks == 0U || plan.h2d_transfer_bytes == 0ULL) return return_no_restore();

        const double bytes_per_sec = gpu.pcie_h2d_effective_gbps * 1e9;
        const double transfer_ms = (static_cast<double>(plan.h2d_transfer_bytes) / bytes_per_sec) * 1000.0;
        const double raw_h2d_ms = (gpu.dma_setup_overhead_us / 1000.0) + transfer_ms;
        const double suffix_prefill_ms =
            (static_cast<double>(match.remaining_prefill_tokens) / prefill_tps) * 1000.0;

        if (!std::isfinite(raw_baseline_ms) || !std::isfinite(bytes_per_sec) ||
            bytes_per_sec <= 0.0 || !std::isfinite(raw_h2d_ms) || !std::isfinite(suffix_prefill_ms)) {
            return return_no_restore();
        }

        plan.h2d_restore_latency_ms = sota_common::sanitize_finite_f64(raw_h2d_ms, 0.0);
        const double overlapped_ms =
            std::min(plan.h2d_restore_latency_ms, suffix_prefill_ms) * gpu.async_overlap_efficiency;
        plan.restored_ttft_ms = sota_common::sanitize_finite_f64(
            std::max(0.0, plan.h2d_restore_latency_ms + suffix_prefill_ms - overlapped_ms), 0.0);
        plan.ttft_savings_ms = sota_common::sanitize_finite_f64(
            plan.baseline_prefill_ttft_ms - plan.restored_ttft_ms, 0.0);
        plan.ttft_speedup_ratio = sota_common::sanitize_finite_f64(
            (plan.restored_ttft_ms > 1e-9) ? (plan.baseline_prefill_ttft_ms / plan.restored_ttft_ms) : 1.0, 1.0);
        plan.recommend_restore =
            plan.fits_vram_budget && plan.policy_ok && plan.zero_ssd_pass &&
            std::isfinite(plan.ttft_savings_ms) && (plan.ttft_savings_ms >= config_.min_ttft_savings_ms);
        plan.status = MultiTurnRamVaultStatus::Ok;
        return plan;
    }

    MultiTurnRamVaultRestorePlan plan_h2d_restore_if_enabled(
        const MultiTurnRamVaultPrefixMatch& match,
        const MultiTurnRamVaultGpuProfile& gpu,
        std::uint64_t available_vram_kv_budget_bytes = 0ULL,
        double prefill_tokens_per_sec_override = 0.0) const noexcept {
        if (!multiturn_ram_kv_vault_enabled()) {
            MultiTurnRamVaultRestorePlan plan{};
            plan.gpu_target = gpu.target;
            plan.zero_ssd_pass = true;
            plan.policy_ok = multiturn_ram_vault_runtime_policies_ok();
            plan.status = MultiTurnRamVaultStatus::FeatureDisabled;
            return plan;
        }
        return plan_h2d_restore(match, gpu, available_vram_kv_budget_bytes, prefill_tokens_per_sec_override);
    }

    MultiTurnRamVaultStatus remove_block(std::uint64_t block_hash) noexcept {
        const auto it = entries_.find(block_hash);
        if (it == entries_.end()) return MultiTurnRamVaultStatus::NotFound;
        sub_clamped(pinned_ram_used_bytes_, it->second.aligned_bytes);
        entries_.erase(it);
        return MultiTurnRamVaultStatus::Ok;
    }

    MultiTurnRamVaultStats stats() const noexcept {
        return {config_.pinned_ram_cap_bytes, pinned_ram_used_bytes_, 0ULL,
                ssd_spill_rejections_, policy_rejections_, entries_.size(), logical_tick_,
                total_inserts_, total_dedup_hits_, total_prefix_lookups_, total_blocks_matched_,
                total_evictions_, evictions_one_off_, evictions_recurrent_k2_, true};
    }

private:
    static void sub_clamped(std::uint64_t& val, std::uint64_t sub) noexcept {
        val = (val >= sub) ? (val - sub) : 0ULL;
    }

    MultiTurnRamVaultStatus check_policies(bool ssd_requested, bool desc_policy_violated) noexcept {
        if (ssd_requested || !multiturn_ram_vault_zero_ssd_policy_ok()) {
            ++ssd_spill_rejections_;
            return MultiTurnRamVaultStatus::SsdSpillForbidden;
        }
        if (desc_policy_violated ||
            !multiturn_ram_vault_kv_fp8_policy_ok() ||
            !multiturn_ram_vault_hc_q8_policy_ok() ||
            !multiturn_ram_vault_gdn_linear_only_policy_ok()) {
            ++policy_rejections_;
            return MultiTurnRamVaultStatus::PolicyViolation;
        }
        return MultiTurnRamVaultStatus::Ok;
    }

    MultiTurnRamVaultStatus put_block_validated(
        const MultiTurnRamVaultBlockDesc& desc,
        const std::uint8_t* payload_data,
        std::size_t payload_size) {
        if (desc.block_hash == 0ULL || desc.model_fingerprint == 0ULL ||
            desc.size_bytes == 0ULL || desc.token_count == 0U ||
            multiturn_ram_vault_kv_dtype_bits(desc.kv_dtype) == 0U ||
            !multiturn_ram_vault_block_role_valid(desc.role)) {
            return MultiTurnRamVaultStatus::InvalidBlock;
        }

        const std::uint64_t aligned_bytes =
            multiturn_ram_vault_detail::align_up_u64(desc.size_bytes, kMultiTurnRamVaultPageAlignBytes);
        if (aligned_bytes > config_.pinned_ram_cap_bytes) {
            return MultiTurnRamVaultStatus::BlockExceedsRamCap;
        }

        const std::uint64_t tick = advance_tick(1ULL);
        auto existing = entries_.find(desc.block_hash);
        if (existing != entries_.end()) {
            const auto& cur = existing->second;
            if (cur.model_fingerprint != desc.model_fingerprint ||
                cur.kv_dtype != desc.kv_dtype ||
                cur.layer_group_id != desc.layer_group_id ||
                cur.parent_hash != desc.parent_hash ||
                cur.block_index != desc.block_index ||
                cur.token_count != desc.token_count ||
                cur.size_bytes != desc.size_bytes) {
                return MultiTurnRamVaultStatus::InvalidBlock;
            }
            touch_entry(existing->second, tick);
            if (static_cast<std::uint8_t>(desc.role) < static_cast<std::uint8_t>(existing->second.role)) {
                existing->second.role = desc.role;
            }
            ++total_dedup_hits_;
            return MultiTurnRamVaultStatus::Ok;
        }

        const std::uint64_t max_used_allowed = config_.pinned_ram_cap_bytes - aligned_bytes;
        while (pinned_ram_used_bytes_ > max_used_allowed && !entries_.empty()) {
            if (!evict_one_lru_k2_victim()) return MultiTurnRamVaultStatus::BlockExceedsRamCap;
        }
        if (pinned_ram_used_bytes_ > max_used_allowed) {
            return MultiTurnRamVaultStatus::BlockExceedsRamCap;
        }

        MultiTurnRamVaultEntry entry{};
        entry.block_hash = desc.block_hash;
        entry.parent_hash = desc.parent_hash;
        entry.model_fingerprint = desc.model_fingerprint;
        entry.size_bytes = desc.size_bytes;
        entry.aligned_bytes = aligned_bytes;
        entry.block_index = desc.block_index;
        entry.token_count = desc.token_count;
        entry.layer_group_id = desc.layer_group_id;
        entry.kv_dtype = desc.kv_dtype;
        entry.role = desc.role;
        entry.insert_tick = tick;
        entry.last_access_tick = tick;
        entry.access_count = 1ULL;
        entry.distinct_turn_hits = 1ULL;

        if (config_.store_payload_bytes && payload_data != nullptr && payload_size > 0U) {
            const std::size_t copy_len = static_cast<std::size_t>(
                std::min<std::uint64_t>(static_cast<std::uint64_t>(payload_size), desc.size_bytes));
            entry.payload.assign(payload_data, payload_data + copy_len);
        }

        entries_.emplace(desc.block_hash, std::move(entry));
        pinned_ram_used_bytes_ += aligned_bytes;
        ++total_inserts_;
        return MultiTurnRamVaultStatus::Ok;
    }

    void touch_entry(MultiTurnRamVaultEntry& entry, std::uint64_t tick) noexcept {
        ++entry.access_count;
        const std::uint64_t gap = (tick >= entry.last_access_tick) ? (tick - entry.last_access_tick) : 0ULL;
        if (gap > config_.correlated_reference_window_ticks) {
            entry.second_last_access_tick = entry.last_access_tick;
            ++entry.distinct_turn_hits;
        }
        entry.last_access_tick = tick;
    }

    bool should_evict_before(const MultiTurnRamVaultEntry& a,
                             const MultiTurnRamVaultEntry& b) const noexcept {
        const bool a_k2 = a.is_recurrent_k2();
        const bool b_k2 = b.is_recurrent_k2();
        if (a_k2 != b_k2) return !a_k2;

        if (!a_k2) {
            if (config_.protect_system_and_tool_prefixes) {
                const bool a_prot = a.is_protected_prefix_role();
                const bool b_prot = b.is_protected_prefix_role();
                if (a_prot != b_prot) return !a_prot;
            }
            if (a.last_access_tick != b.last_access_tick) return a.last_access_tick < b.last_access_tick;
        } else {
            auto eff_tick = [this](const MultiTurnRamVaultEntry& e) noexcept {
                return (config_.protect_system_and_tool_prefixes && e.is_protected_prefix_role())
                           ? multiturn_ram_vault_detail::saturating_add_u64(
                                 e.second_last_access_tick, config_.prefix_role_recency_bonus_ticks)
                           : e.second_last_access_tick;
            };
            const std::uint64_t a_eff = eff_tick(a);
            const std::uint64_t b_eff = eff_tick(b);
            if (a_eff != b_eff) return a_eff < b_eff;
            if (a.last_access_tick != b.last_access_tick) return a.last_access_tick < b.last_access_tick;
        }
        if (a.access_count != b.access_count) return a.access_count < b.access_count;
        return a.block_hash < b.block_hash;
    }

    bool evict_one_lru_k2_victim() noexcept {
        if (entries_.empty()) return false;
        auto victim_it = entries_.begin();
        for (auto it = std::next(entries_.begin()); it != entries_.end(); ++it) {
            if (should_evict_before(it->second, victim_it->second)) victim_it = it;
        }
        if (victim_it->second.is_recurrent_k2()) {
            ++evictions_recurrent_k2_;
        } else {
            ++evictions_one_off_;
        }
        ++total_evictions_;
        sub_clamped(pinned_ram_used_bytes_, victim_it->second.aligned_bytes);
        entries_.erase(victim_it);
        return true;
    }

    MultiTurnRamVaultConfig config_{};
    std::unordered_map<std::uint64_t, MultiTurnRamVaultEntry> entries_{};
    std::uint64_t pinned_ram_used_bytes_ = 0ULL;
    std::uint64_t logical_tick_ = 0ULL;
    std::uint64_t ssd_spill_rejections_ = 0ULL;
    std::uint64_t policy_rejections_ = 0ULL;
    std::uint64_t total_inserts_ = 0ULL;
    std::uint64_t total_dedup_hits_ = 0ULL;
    std::uint64_t total_prefix_lookups_ = 0ULL;
    std::uint64_t total_blocks_matched_ = 0ULL;
    std::uint64_t total_evictions_ = 0ULL;
    std::uint64_t evictions_one_off_ = 0ULL;
    std::uint64_t evictions_recurrent_k2_ = 0ULL;
};

}  // namespace strata::core
