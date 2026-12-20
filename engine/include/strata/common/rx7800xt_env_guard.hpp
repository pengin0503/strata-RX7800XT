#ifndef STRATA_COMMON_RX7800XT_ENV_GUARD_HPP
#define STRATA_COMMON_RX7800XT_ENV_GUARD_HPP

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace strata::common {

// ============================================================================
// 1. Unified RX 7800 XT (gfx1101) + Ryzen 7 9700X Platform Constants
// ============================================================================

inline constexpr const char* kTargetGpuName = "RX 7800 XT";
inline constexpr const char* kTargetGpuArch = "gfx1101";
inline constexpr const char* kTargetCpuName = "Ryzen 7 9700X";
inline constexpr const char* kLinuxRocmVersion = "10.2.0";

// Linux ROCm 10.2.0 memory caps
inline constexpr std::uint64_t kLinuxRocmVramCapMiB = 15872;  // 15.50 GiB
inline constexpr double kLinuxRocmVramCapGiB = 15.50;
inline constexpr std::uint64_t kLinuxRocmRamCapMiB = 28160;   // 27.50 GiB
inline constexpr double kLinuxRocmRamCapGiB = 27.50;

// Windows 11 WDDM memory caps
inline constexpr std::uint64_t kWin11WddmVramCapMiB = 14848;  // 14.50 GiB
inline constexpr double kWin11WddmVramCapGiB = 14.50;
inline constexpr std::uint64_t kWin11WddmRamCapMiB = 26112;   // 25.50 GiB
inline constexpr double kWin11WddmRamCapGiB = 25.50;

// Strict safety invariants
inline constexpr std::uint64_t kStrictZeroSwapMiB = 0;  // SwapUsed == 0 (0-SSD)
inline constexpr bool kStrictZeroSsdSwap = true;
inline constexpr bool kForbidIq2Quant = true;
inline constexpr double kDefaultOptInDeltaKld = 0.0;

inline constexpr const char* kForbiddenEnvGpuMaxHwQueues = "GPU_MAX_HW_QUEUES";
inline constexpr const char* kForbiddenEnvHsaOverrideGfxVersion = "HSA_OVERRIDE_GFX_VERSION";
inline constexpr const char* kWin11HipGraphEnv = "STRATA_HIP_GRAPH";

enum class PlatformKind : std::uint8_t {
    LinuxRocm = 0,
    Win11Wddm = 1,
};

struct PlatformCaps {
    PlatformKind kind;
    const char* name;
    std::uint64_t vram_cap_mib;
    double vram_cap_gib;
    std::uint64_t ram_cap_mib;
    double ram_cap_gib;
    std::uint64_t max_swap_used_mib;
    bool require_hip_graph_zero;
};

inline constexpr PlatformCaps kLinuxRocmCaps{
    PlatformKind::LinuxRocm,
    "Linux ROCm 10.2.0",
    kLinuxRocmVramCapMiB,
    kLinuxRocmVramCapGiB,
    kLinuxRocmRamCapMiB,
    kLinuxRocmRamCapGiB,
    kStrictZeroSwapMiB,
    false,
};

inline constexpr PlatformCaps kWin11WddmCaps{
    PlatformKind::Win11Wddm,
    "Win11 WDDM",
    kWin11WddmVramCapMiB,
    kWin11WddmVramCapGiB,
    kWin11WddmRamCapMiB,
    kWin11WddmRamCapGiB,
    kStrictZeroSwapMiB,
    true,
};

inline constexpr PlatformKind detect_host_platform() noexcept {
#if defined(_WIN32) || defined(_WIN64)
    return PlatformKind::Win11Wddm;
#else
    return PlatformKind::LinuxRocm;
#endif
}

inline constexpr const PlatformCaps& get_platform_caps(PlatformKind kind) noexcept {
    return (kind == PlatformKind::LinuxRocm) ? kLinuxRocmCaps : kWin11WddmCaps;
}

inline constexpr const PlatformCaps& host_platform_caps() noexcept {
    return get_platform_caps(detect_host_platform());
}

// ============================================================================
// 2. Strict Opt-In Default-OFF Environment Parser & Alias Chains
// ============================================================================
// Only exact "1" enables a feature. Unset, "", "0", "true", "yes", "on", etc.
// all evaluate to false, preserving Delta-KLD = 0.0 by default.

using EnvLookupFn = const char* (*)(const char* name);

inline const char* default_env_lookup(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void) name;
    return nullptr;
#else
    if (name == nullptr) {
        return nullptr;
    }
    return std::getenv(name);
#endif
}

inline bool is_exact_one(const char* value) noexcept {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

template <std::size_t N>
inline bool eval_opt_in_alias_chain(
    const std::array<const char*, N>& aliases,
    EnvLookupFn lookup = default_env_lookup) noexcept {
    if (lookup == nullptr) {
        return false;
    }
    for (const char* env_name : aliases) {
        if (env_name == nullptr) {
            continue;
        }
        const char* val = lookup(env_name);
        if (val != nullptr && val[0] != '\0') {
            return is_exact_one(val);
        }
    }
    return false;
}

namespace env_aliases {

inline constexpr std::array<const char*, 3> kOsTune = {
    "STRATA_RX7800XT_OS_TUNE",
    "STRATA_MINICPM5_OS_TUNE",
    "STRATA_STRICT_ZERO_SSD",
};

inline constexpr std::array<const char*, 3> kNtMall = {
    "STRATA_RX7800XT_NT_MALL",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_GEMMA4_MOE_NT_MALL",
};

inline constexpr std::array<const char*, 3> kRdna3Fa = {
    "STRATA_RX7800XT_RDNA3_FA",
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_GEMMA4_RDNA3_FA",
};

inline constexpr std::array<const char*, 3> kDualStream = {
    "STRATA_RX7800XT_DUAL_STREAM",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_GEMMA4_MOE_DUAL_STREAM",
};

inline constexpr std::array<const char*, 3> kZen5ColdExpert = {
    "STRATA_RX7800XT_ZEN5_COLD",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_ZEN5_FAST_POOL",
};

inline constexpr std::array<const char*, 2> kHotsetRebalance = {
    "STRATA_RX7800XT_HOTSET",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
};

inline constexpr std::array<const char*, 3> kTrustKlTopk = {
    "STRATA_RX7800XT_TRUSTKL",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_COLD_DYNAMIC_TOPK",
};

inline constexpr std::array<const char*, 4> kKvTieredPager = {
    "STRATA_RX7800XT_KV_PAGER",
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_GEMMA4_KV_RING",
    "STRATA_QSA_HOST_KV_OFFLOAD",
};

inline constexpr std::array<const char*, 1> kPhotonKvCleanroom = {
    "STRATA_RX7800XT_PHOTON_KV",
};

inline constexpr std::array<const char*, 4> kAdaptiveSpec = {
    "STRATA_RX7800XT_ADAPTIVE_SPEC",
    "STRATA_MINICPM5_DSPARK",
    "STRATA_GEMMA4_MTP_OPT",
    "STRATA_ADAPTIVE_DRAFT_WIDTH",
};

}  // namespace env_aliases

struct Rx7800XtEnvFlags {
    bool os_tune = false;
    bool nt_mall = false;
    bool rdna3_fa = false;
    bool dual_stream = false;
    bool zen5_cold_expert = false;
    bool hotset_rebalance = false;
    bool trustkl_topk = false;
    bool kv_tiered_pager = false;
    bool photon_kv_cleanroom = false;
    bool adaptive_spec = false;

    constexpr bool any_enabled() const noexcept {
        return os_tune || nt_mall || rdna3_fa || dual_stream ||
               zen5_cold_expert || hotset_rebalance || trustkl_topk ||
               kv_tiered_pager || photon_kv_cleanroom || adaptive_spec;
    }

    constexpr double baseline_delta_kld() const noexcept {
        return kDefaultOptInDeltaKld;
    }
};

inline Rx7800XtEnvFlags parse_rx7800xt_env_flags(
    EnvLookupFn lookup = default_env_lookup) noexcept {
    Rx7800XtEnvFlags flags;
    flags.os_tune = eval_opt_in_alias_chain(env_aliases::kOsTune, lookup);
    flags.nt_mall = eval_opt_in_alias_chain(env_aliases::kNtMall, lookup);
    flags.rdna3_fa = eval_opt_in_alias_chain(env_aliases::kRdna3Fa, lookup);
    flags.dual_stream = eval_opt_in_alias_chain(env_aliases::kDualStream, lookup);
    flags.zen5_cold_expert = eval_opt_in_alias_chain(env_aliases::kZen5ColdExpert, lookup);
    flags.hotset_rebalance = eval_opt_in_alias_chain(env_aliases::kHotsetRebalance, lookup);
    flags.trustkl_topk = eval_opt_in_alias_chain(env_aliases::kTrustKlTopk, lookup);
    flags.kv_tiered_pager = eval_opt_in_alias_chain(env_aliases::kKvTieredPager, lookup);
    flags.photon_kv_cleanroom = eval_opt_in_alias_chain(env_aliases::kPhotonKvCleanroom, lookup);
    flags.adaptive_spec = eval_opt_in_alias_chain(env_aliases::kAdaptiveSpec, lookup);
    return flags;
}

// ============================================================================
// 3. Explicit Safety Audit: audit_rx7800xt_safety()
// ============================================================================

namespace detail {

inline bool contains_ascii_icase(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty() || haystack.size() < needle.size()) {
        return false;
    }
    for (std::size_t i = 0; i <= haystack.size() - needle.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            const auto a = static_cast<unsigned char>(haystack[i + j]);
            const auto b = static_cast<unsigned char>(needle[j]);
            const auto la = (a >= 'A' && a <= 'Z') ? static_cast<unsigned char>(a + ('a' - 'A')) : a;
            const auto lb = (b >= 'A' && b <= 'Z') ? static_cast<unsigned char>(b + ('a' - 'A')) : b;
            if (la != lb) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

}  // namespace detail

inline bool is_iq2_quant(std::string_view quant_name) noexcept {
    return detail::contains_ascii_icase(quant_name, "IQ2");
}

struct SafetyAuditInput {
    PlatformKind platform = detect_host_platform();
    std::uint64_t vram_mib = 0;
    std::uint64_t ram_mib = 0;
    std::uint64_t swap_used_mib = 0;
    std::string_view weight_quant = {};
    EnvLookupFn env_lookup = default_env_lookup;
};

struct SafetyAuditResult {
    bool ok = true;
    PlatformKind platform = detect_host_platform();
    std::vector<std::string> violations;

    explicit operator bool() const noexcept {
        return ok;
    }
};

inline SafetyAuditResult audit_rx7800xt_safety(const SafetyAuditInput& input) {
    SafetyAuditResult result;
    result.platform = input.platform;
    const PlatformCaps& caps = get_platform_caps(input.platform);
    const EnvLookupFn lookup = (input.env_lookup != nullptr) ? input.env_lookup : default_env_lookup;

    if (lookup(kForbiddenEnvGpuMaxHwQueues) != nullptr) {
        result.violations.emplace_back("GPU_MAX_HW_QUEUES must be strictly unset");
    }

    if (lookup(kForbiddenEnvHsaOverrideGfxVersion) != nullptr) {
        result.violations.emplace_back("HSA_OVERRIDE_GFX_VERSION must be strictly unset");
    }

    if (caps.require_hip_graph_zero) {
        const char* hip_graph = lookup(kWin11HipGraphEnv);
        if (hip_graph == nullptr || std::strcmp(hip_graph, "0") != 0) {
            result.violations.emplace_back("Win11 WDDM requires STRATA_HIP_GRAPH=0");
        }
    }

    if (input.swap_used_mib > caps.max_swap_used_mib) {
        result.violations.emplace_back(
            "SwapUsed must be 0 MiB (0-SSD policy violated; observed " +
            std::to_string(input.swap_used_mib) + " MiB)");
    }

    if (input.vram_mib > caps.vram_cap_mib) {
        result.violations.emplace_back(
            std::string("VRAM usage ") + std::to_string(input.vram_mib) +
            " MiB exceeds " + caps.name + " cap of " +
            std::to_string(caps.vram_cap_mib) + " MiB");
    }

    if (input.ram_mib > caps.ram_cap_mib) {
        result.violations.emplace_back(
            std::string("DDR5 RAM usage ") + std::to_string(input.ram_mib) +
            " MiB exceeds " + caps.name + " cap of " +
            std::to_string(caps.ram_cap_mib) + " MiB");
    }

    if (!input.weight_quant.empty() && is_iq2_quant(input.weight_quant)) {
        result.violations.emplace_back(
            std::string("IQ2 quantization is forbidden on RX 7800 XT (got ") +
            std::string(input.weight_quant) + ")");
    }

    result.ok = result.violations.empty();
    return result;
}

inline SafetyAuditResult audit_rx7800xt_safety() {
    return audit_rx7800xt_safety(SafetyAuditInput{});
}

// ============================================================================
// 4. ModelFamilyPolicy Enum & Per-Model Constraints
// ============================================================================

enum class ModelFamilyPolicy : std::uint8_t {
    Qwen4_35B_A3B = 0,
    Gemma4_26B_A4B = 1,
    Gemma4_12B = 2,
    Gemma4_E4B = 3,
    Gemma4_E2B = 4,
    MiniCPM5_15B_A25B = 5,
};

struct ModelFamilyConstraints {
    ModelFamilyPolicy policy;
    const char* name;
    bool is_moe;
    bool forbid_iq2;
    bool forbid_kv_q4_0;
    bool forbid_kv_k8v4;
    bool supports_cold_expert_offload;
    bool supports_dual_stream;
    const char* default_kv_format;
};

inline constexpr std::array<ModelFamilyConstraints, 6> kModelFamilyPolicies = {{
    {
        ModelFamilyPolicy::Qwen4_35B_A3B,
        "Qwen4_35B_A3B",
        true,   // is_moe
        true,   // forbid_iq2
        false,  // forbid_kv_q4_0
        false,  // forbid_kv_k8v4
        true,   // supports_cold_expert_offload
        true,   // supports_dual_stream
        "Q8_0",
    },
    {
        ModelFamilyPolicy::Gemma4_26B_A4B,
        "Gemma4_26B_A4B",
        true,   // is_moe
        true,   // forbid_iq2
        true,   // forbid_kv_q4_0 (prohibited for Gemma4)
        true,   // forbid_kv_k8v4 (prohibited for Gemma4)
        true,   // supports_cold_expert_offload
        true,   // supports_dual_stream
        "F16",
    },
    {
        ModelFamilyPolicy::Gemma4_12B,
        "Gemma4_12B",
        false,  // is_moe (dense)
        true,   // forbid_iq2
        true,   // forbid_kv_q4_0 (prohibited for Gemma4)
        true,   // forbid_kv_k8v4 (prohibited for Gemma4)
        false,  // supports_cold_expert_offload
        false,  // supports_dual_stream
        "F16",
    },
    {
        ModelFamilyPolicy::Gemma4_E4B,
        "Gemma4_E4B",
        false,  // is_moe (dense)
        true,   // forbid_iq2
        true,   // forbid_kv_q4_0 (prohibited for Gemma4)
        true,   // forbid_kv_k8v4 (prohibited for Gemma4)
        false,  // supports_cold_expert_offload
        false,  // supports_dual_stream
        "F16",
    },
    {
        ModelFamilyPolicy::Gemma4_E2B,
        "Gemma4_E2B",
        false,  // is_moe (dense)
        true,   // forbid_iq2
        true,   // forbid_kv_q4_0 (prohibited for Gemma4)
        true,   // forbid_kv_k8v4 (prohibited for Gemma4)
        false,  // supports_cold_expert_offload
        false,  // supports_dual_stream
        "F16",
    },
    {
        ModelFamilyPolicy::MiniCPM5_15B_A25B,
        "MiniCPM5_15B_A25B",
        true,   // is_moe
        true,   // forbid_iq2
        false,  // forbid_kv_q4_0
        false,  // forbid_kv_k8v4
        true,   // supports_cold_expert_offload
        true,   // supports_dual_stream
        "Q8_0",
    },
}};

inline constexpr const ModelFamilyConstraints& get_model_family_policy(
    ModelFamilyPolicy policy) noexcept {
    const auto idx = static_cast<std::size_t>(policy);
    return (idx < kModelFamilyPolicies.size())
               ? kModelFamilyPolicies[idx]
               : kModelFamilyPolicies[0];
}

inline bool is_weight_quant_allowed(
    ModelFamilyPolicy policy,
    std::string_view weight_quant) noexcept {
    const auto idx = static_cast<std::size_t>(policy);
    if (idx >= kModelFamilyPolicies.size()) {
        return false;
    }
    const auto& spec = kModelFamilyPolicies[idx];
    if (spec.forbid_iq2 && is_iq2_quant(weight_quant)) {
        return false;
    }
    return true;
}

inline bool is_kv_quant_allowed(
    ModelFamilyPolicy policy,
    std::string_view kv_quant) noexcept {
    const auto idx = static_cast<std::size_t>(policy);
    if (idx >= kModelFamilyPolicies.size()) {
        return false;
    }
    const auto& spec = kModelFamilyPolicies[idx];
    if (spec.forbid_iq2 && is_iq2_quant(kv_quant)) {
        return false;
    }
    if (spec.forbid_kv_q4_0 && detail::contains_ascii_icase(kv_quant, "Q4_0")) {
        return false;
    }
    if (spec.forbid_kv_k8v4 && detail::contains_ascii_icase(kv_quant, "K8V4")) {
        return false;
    }
    return true;
}

}  // namespace strata::common

#endif  // STRATA_COMMON_RX7800XT_ENV_GUARD_HPP
