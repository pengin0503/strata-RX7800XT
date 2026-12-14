// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_universal_profile_bridge.hpp
//
// 100% Model-Agnostic Universal Profile Bridge (Pack 26 Lane 9).
//   STRATA_SOTA_UNIVERSAL_PROFILE=<baseline_off|universal_fast|universal_long_ctx>
// Enforces zero model-specific flags (compile-time static_assert) and dynamic
// fail-closed safety invariants (STRATA_HC_Q8=0, STRATA_KV_FP8=0,
// STRATA_ZERO_SSD_PASS=1, STRATA_GDN_LINEAR_ONLY=1, STRATA_ALLOW_SSD_KV_SPILL=0).
#pragma once

#include "sota_common_primitives.hpp"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr std::size_t kUniversalProfileCount = 3u;
inline constexpr std::size_t kUniversalProfileTotalModules = 17u;
inline constexpr std::size_t kUniversalProfileFastModuleCount = 14u;
inline constexpr std::size_t kUniversalProfileLongCtxModuleCount = 8u;

inline constexpr std::string_view kUniversalProfileEnvVar = "STRATA_SOTA_UNIVERSAL_PROFILE";
inline constexpr std::string_view kUniversalProfileEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr std::string_view kUniversalProfileEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr std::string_view kUniversalProfileEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr std::string_view kUniversalProfileEnvGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";
inline constexpr std::string_view kUniversalProfileEnvAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";

enum class UniversalProfileId : std::uint8_t {
    BaselineOff = 0,
    UniversalFast = 1,
    UniversalLongCtx = 2,
};

enum class UniversalProfileModuleCategory : std::uint8_t {
    PrefixCacheAndKv = 0,
    SchedulingAndBatching = 1,
    AttentionAndGemm = 2,
    RuntimeAndTransport = 3,
    ModelAgnosticSpeculation = 4,
    LongContextMemory = 5,
    ThermalGovernance = 6,
};

enum class UniversalProfileViolationCode : std::uint8_t {
    None = 0,
    InvalidProfileId = 1,
    InvalidCanonicalName = 2,
    HcQ8Forbidden = 3,
    KvFp8Forbidden = 4,
    ZeroSsdPassDisabled = 5,
    GdnLinearOnlyDisabled = 6,
    SsdKvSpillForbidden = 7,
    BaselineMustHaveZeroModules = 8,
    ActiveProfileMustHaveModules = 9,
    ModelSpecificFlagDetected = 10,
};

struct UniversalProfileModuleMeta {
    std::string_view env_var;
    std::uint8_t wave_introduced = 1u;
    UniversalProfileModuleCategory category = UniversalProfileModuleCategory::PrefixCacheAndKv;
    bool model_agnostic = true;
    bool requires_moe = false;
    bool requires_gdn = false;
    bool requires_mla = false;
    bool requires_softcap = false;
    bool in_universal_fast = false;
    bool in_universal_long_ctx = false;
};

// Complete static catalog of the 17 100% model-agnostic modules across Waves 1-8.
inline constexpr std::array<UniversalProfileModuleMeta, kUniversalProfileTotalModules>
    kUniversalProfileModuleCatalog = {{
        {"STRATA_RADIX_PREFIX_CACHE",       1u, UniversalProfileModuleCategory::PrefixCacheAndKv,         true, false, false, false, false, true,  false},
        {"STRATA_PAGED_KV_MANAGER",         2u, UniversalProfileModuleCategory::PrefixCacheAndKv,         true, false, false, false, false, true,  true},
        {"STRATA_CHUNKED_PREFILL_SCHED",    1u, UniversalProfileModuleCategory::SchedulingAndBatching,    true, false, false, false, false, true,  false},
        {"STRATA_OVERLAP_SCHEDULER",        2u, UniversalProfileModuleCategory::SchedulingAndBatching,    true, false, false, false, false, true,  false},
        {"STRATA_ITER_BATCH_SCHED",         7u, UniversalProfileModuleCategory::SchedulingAndBatching,    true, false, false, false, false, true,  false},
        {"STRATA_CASCADE_PREFIX_ATTN",      6u, UniversalProfileModuleCategory::AttentionAndGemm,         true, false, false, false, false, true,  true},
        {"STRATA_UNIFIED_MAX_FLATGEMM",     7u, UniversalProfileModuleCategory::AttentionAndGemm,         true, false, false, false, false, true,  false},
        {"STRATA_HIP_GRAPH_BUCKET",         7u, UniversalProfileModuleCategory::RuntimeAndTransport,      true, false, false, false, false, true,  false},
        {"STRATA_ZERO_COPY_PINNED_STREAM",  7u, UniversalProfileModuleCategory::RuntimeAndTransport,      true, false, false, false, false, true,  true},
        {"STRATA_ADAPTIVE_ATTN_AUTOTUNE",   8u, UniversalProfileModuleCategory::AttentionAndGemm,         true, false, false, false, false, true,  true},
        {"STRATA_DRAFTLESS_UNIVERSAL_SPEC", 8u, UniversalProfileModuleCategory::ModelAgnosticSpeculation, true, false, false, false, false, true,  false},
        {"STRATA_RETRIEVAL_SUFFIX_DRAFT",   8u, UniversalProfileModuleCategory::ModelAgnosticSpeculation, true, false, false, false, false, true,  false},
        {"STRATA_SPEC_KV_COW_ROLLBACK",     5u, UniversalProfileModuleCategory::ModelAgnosticSpeculation, true, false, false, false, false, true,  false},
        {"STRATA_THERMAL_SUSTAIN_GOV",      4u, UniversalProfileModuleCategory::ThermalGovernance,        true, false, false, false, false, true,  true},
        {"STRATA_SNAPKV_HEAVY_HITTER",      6u, UniversalProfileModuleCategory::LongContextMemory,        true, false, false, false, false, false, true},
        {"STRATA_MULTITURN_RAM_KV_VAULT",   8u, UniversalProfileModuleCategory::LongContextMemory,        true, false, false, false, false, false, true},
        {"STRATA_FLASH_SPLITKV_PLANNER",    1u, UniversalProfileModuleCategory::LongContextMemory,        true, false, false, false, false, false, true},
    }};

inline constexpr std::array<std::string_view, 12u> kUniversalProfileForbiddenSubstrings = {
    "MOE", "GDN", "MLA", "SOFTCAP", "EAGLE", "MTP",
    "PLE", "DEEPSEEK", "GEMMA", "QWEN", "LORA", "ROPE",
};

inline constexpr std::array<UniversalProfileId, kUniversalProfileCount>
universal_profile_all_ids() noexcept {
    return {
        UniversalProfileId::BaselineOff,
        UniversalProfileId::UniversalFast,
        UniversalProfileId::UniversalLongCtx,
    };
}

struct UniversalProfileSafetyInvariants {
    bool hc_q8_enabled = false;
    bool kv_fp8_enabled = false;
    bool zero_ssd_pass_enforced = true;
    bool gdn_linear_only_enforced = true;
    bool ssd_kv_spill_allowed = false;

    constexpr bool operator==(const UniversalProfileSafetyInvariants&) const noexcept = default;

    constexpr bool is_safe() const noexcept {
        return !hc_q8_enabled && !kv_fp8_enabled && zero_ssd_pass_enforced &&
               gdn_linear_only_enforced && !ssd_kv_spill_allowed;
    }
};

struct UniversalProfileModuleFlags {
    bool radix_prefix_cache = false;
    bool paged_kv_manager = false;
    bool chunked_prefill_sched = false;
    bool overlap_scheduler = false;
    bool iter_batch_sched = false;
    bool cascade_prefix_attn = false;
    bool unified_max_flatgemm = false;
    bool hip_graph_bucket = false;
    bool zero_copy_pinned_stream = false;
    bool adaptive_attn_autotune = false;
    bool draftless_universal_spec = false;
    bool retrieval_suffix_draft = false;
    bool spec_kv_cow_rollback = false;
    bool thermal_sustain_gov = false;
    bool snapkv_heavy_hitter = false;
    bool multiturn_ram_kv_vault = false;
    bool flash_splitkv_planner = false;

    constexpr bool operator==(const UniversalProfileModuleFlags&) const noexcept = default;

    constexpr std::uint32_t enabled_count() const noexcept {
        return static_cast<std::uint32_t>(radix_prefix_cache) +
               static_cast<std::uint32_t>(paged_kv_manager) +
               static_cast<std::uint32_t>(chunked_prefill_sched) +
               static_cast<std::uint32_t>(overlap_scheduler) +
               static_cast<std::uint32_t>(iter_batch_sched) +
               static_cast<std::uint32_t>(cascade_prefix_attn) +
               static_cast<std::uint32_t>(unified_max_flatgemm) +
               static_cast<std::uint32_t>(hip_graph_bucket) +
               static_cast<std::uint32_t>(zero_copy_pinned_stream) +
               static_cast<std::uint32_t>(adaptive_attn_autotune) +
               static_cast<std::uint32_t>(draftless_universal_spec) +
               static_cast<std::uint32_t>(retrieval_suffix_draft) +
               static_cast<std::uint32_t>(spec_kv_cow_rollback) +
               static_cast<std::uint32_t>(thermal_sustain_gov) +
               static_cast<std::uint32_t>(snapkv_heavy_hitter) +
               static_cast<std::uint32_t>(multiturn_ram_kv_vault) +
               static_cast<std::uint32_t>(flash_splitkv_planner);
    }

    constexpr bool is_enabled_by_env(std::string_view env_var) const noexcept {
        if (env_var == "STRATA_RADIX_PREFIX_CACHE") return radix_prefix_cache;
        if (env_var == "STRATA_PAGED_KV_MANAGER") return paged_kv_manager;
        if (env_var == "STRATA_CHUNKED_PREFILL_SCHED") return chunked_prefill_sched;
        if (env_var == "STRATA_OVERLAP_SCHEDULER") return overlap_scheduler;
        if (env_var == "STRATA_ITER_BATCH_SCHED") return iter_batch_sched;
        if (env_var == "STRATA_CASCADE_PREFIX_ATTN") return cascade_prefix_attn;
        if (env_var == "STRATA_UNIFIED_MAX_FLATGEMM") return unified_max_flatgemm;
        if (env_var == "STRATA_HIP_GRAPH_BUCKET") return hip_graph_bucket;
        if (env_var == "STRATA_ZERO_COPY_PINNED_STREAM") return zero_copy_pinned_stream;
        if (env_var == "STRATA_ADAPTIVE_ATTN_AUTOTUNE") return adaptive_attn_autotune;
        if (env_var == "STRATA_DRAFTLESS_UNIVERSAL_SPEC") return draftless_universal_spec;
        if (env_var == "STRATA_RETRIEVAL_SUFFIX_DRAFT") return retrieval_suffix_draft;
        if (env_var == "STRATA_SPEC_KV_COW_ROLLBACK") return spec_kv_cow_rollback;
        if (env_var == "STRATA_THERMAL_SUSTAIN_GOV") return thermal_sustain_gov;
        if (env_var == "STRATA_SNAPKV_HEAVY_HITTER") return snapkv_heavy_hitter;
        if (env_var == "STRATA_MULTITURN_RAM_KV_VAULT") return multiturn_ram_kv_vault;
        if (env_var == "STRATA_FLASH_SPLITKV_PLANNER") return flash_splitkv_planner;
        return false;
    }
};

struct UniversalProfileSpec {
    UniversalProfileId id = UniversalProfileId::BaselineOff;
    std::string_view canonical_name = "baseline_off";
    std::string_view display_name = "BaselineOff";
    std::string_view summary =
        "All universal optimization modules disabled (0 env vars enabled) for bit-exact baseline.";
    bool strictly_model_agnostic = true;
    UniversalProfileSafetyInvariants invariants{};
    UniversalProfileModuleFlags modules{};
};

struct UniversalProfileValidationResult {
    bool ok = true;
    std::vector<UniversalProfileViolationCode> codes;
    std::vector<std::string> violations;

    explicit operator bool() const noexcept { return ok; }
};

struct UniversalProfileEnvResolution {
    UniversalProfileId requested_id = UniversalProfileId::BaselineOff;
    UniversalProfileId effective_id = UniversalProfileId::BaselineOff;
    UniversalProfileSpec spec{};
    bool recognized_profile_name = true;
    bool fail_closed_triggered = false;
    UniversalProfileValidationResult validation{};

    explicit operator bool() const noexcept { return validation.ok && !fail_closed_triggered; }
};

namespace detail_universal_profile_bridge {

inline constexpr char ascii_upper(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - ('a' - 'A')) : ch;
}

inline constexpr char ascii_lower(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
}

inline constexpr bool contains_sv_icase(std::string_view haystack,
                                        std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > haystack.size()) return false;
    const std::size_t limit = haystack.size() - needle.size();
    for (std::size_t i = 0u; i <= limit; ++i) {
        bool match = true;
        for (std::size_t j = 0u; j < needle.size(); ++j) {
            if (ascii_upper(haystack[i + j]) != ascii_upper(needle[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline constexpr bool is_valid_id(UniversalProfileId id) noexcept {
    return static_cast<std::uint8_t>(id) < static_cast<std::uint8_t>(kUniversalProfileCount);
}

inline std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

// Zero-allocation comparison ignoring '_', '-', and ASCII whitespace.
inline bool normalized_iequals(std::string_view raw, std::string_view canonical_lower) noexcept {
    std::size_t j = 0u;
    for (const char ch : raw) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (ch == '_' || ch == '-' || std::isspace(uch)) continue;
        if (j >= canonical_lower.size() || ascii_lower(ch) != canonical_lower[j]) return false;
        ++j;
    }
    return j == canonical_lower.size();
}

// Dynamic non-cached environment variable reader.
inline std::optional<std::string_view> read_env_dynamic(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return std::nullopt;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return (raw == nullptr) ? std::nullopt : std::optional<std::string_view>(raw);
}

inline bool is_explicit_falsy(std::string_view sv) noexcept {
    const std::string_view t = trim_ascii(sv);
    return t == "0" || sota_common::ascii_iequals(t, "false") ||
           sota_common::ascii_iequals(t, "off") || sota_common::ascii_iequals(t, "no");
}

inline bool is_truthy_or_nonzero(std::string_view sv) noexcept {
    const std::string_view t = trim_ascii(sv);
    return !t.empty() && !is_explicit_falsy(t);
}

inline bool is_required_one_violated(std::string_view sv) noexcept {
    const std::string_view t = trim_ascii(sv);
    if (t.empty()) return false;
    return !(t == "1" || sota_common::ascii_iequals(t, "true") ||
             sota_common::ascii_iequals(t, "on") || sota_common::ascii_iequals(t, "yes"));
}

struct LiveEnvInvariantRule {
    const char* env_name;
    bool require_one;
    UniversalProfileViolationCode code;
    const char* message;
};

inline constexpr std::array<LiveEnvInvariantRule, 5u> kLiveEnvInvariantRules = {{
    {"STRATA_HC_Q8", false, UniversalProfileViolationCode::HcQ8Forbidden,
     "Fail-closed: STRATA_HC_Q8 must be 0 (or unset)."},
    {"STRATA_KV_FP8", false, UniversalProfileViolationCode::KvFp8Forbidden,
     "Fail-closed: STRATA_KV_FP8 must be 0 (or unset)."},
    {"STRATA_ZERO_SSD_PASS", true, UniversalProfileViolationCode::ZeroSsdPassDisabled,
     "Fail-closed: STRATA_ZERO_SSD_PASS must be 1 (or unset)."},
    {"STRATA_GDN_LINEAR_ONLY", true, UniversalProfileViolationCode::GdnLinearOnlyDisabled,
     "Fail-closed: STRATA_GDN_LINEAR_ONLY must be 1 (or unset)."},
    {"STRATA_ALLOW_SSD_KV_SPILL", false, UniversalProfileViolationCode::SsdKvSpillForbidden,
     "Fail-closed: STRATA_ALLOW_SSD_KV_SPILL=1 is strictly forbidden (0-SSD PASS)."},
}};

inline bool live_env_invariants_ok() noexcept {
    for (const auto& r : kLiveEnvInvariantRules) {
        const auto v = read_env_dynamic(r.env_name);
        if (!v.has_value()) continue;
        const bool bad = r.require_one ? is_required_one_violated(*v) : is_truthy_or_nonzero(*v);
        if (bad) return false;
    }
    return true;
}

template <typename Fn>
inline void for_each_env_pair(const UniversalProfileSpec& spec, Fn&& fn) {
    const bool allow_active = is_valid_id(spec.id) &&
                              spec.id != UniversalProfileId::BaselineOff &&
                              spec.invariants.is_safe() &&
                              spec.strictly_model_agnostic;
    const UniversalProfileId safe_id = allow_active ? spec.id : UniversalProfileId::BaselineOff;
    const std::string_view safe_name =
        (safe_id == UniversalProfileId::UniversalFast)
            ? "universal_fast"
            : (safe_id == UniversalProfileId::UniversalLongCtx ? "universal_long_ctx"
                                                               : "baseline_off");

    fn(kUniversalProfileEnvVar, safe_name);
    fn(kUniversalProfileEnvHcQ8, std::string_view{"0"});
    fn(kUniversalProfileEnvKvFp8, std::string_view{"0"});
    fn(kUniversalProfileEnvZeroSsdPass, std::string_view{"1"});
    fn(kUniversalProfileEnvGdnLinearOnly, std::string_view{"1"});
    fn(kUniversalProfileEnvAllowSsdKvSpill, std::string_view{"0"});

    for (const auto& entry : kUniversalProfileModuleCatalog) {
        const bool enabled = allow_active && spec.modules.is_enabled_by_env(entry.env_var);
        fn(entry.env_var, enabled ? std::string_view{"1"} : std::string_view{"0"});
    }
}

}  // namespace detail_universal_profile_bridge

inline constexpr std::string_view universal_profile_name(UniversalProfileId id) noexcept {
    switch (id) {
        case UniversalProfileId::BaselineOff:      return "baseline_off";
        case UniversalProfileId::UniversalFast:    return "universal_fast";
        case UniversalProfileId::UniversalLongCtx: return "universal_long_ctx";
    }
    return "baseline_off";
}

inline constexpr std::string_view universal_profile_display_name(UniversalProfileId id) noexcept {
    switch (id) {
        case UniversalProfileId::BaselineOff:      return "BaselineOff";
        case UniversalProfileId::UniversalFast:    return "UniversalFast";
        case UniversalProfileId::UniversalLongCtx: return "UniversalLongCtx";
    }
    return "BaselineOff";
}

inline std::optional<UniversalProfileId> universal_profile_try_parse_name(std::string_view raw) noexcept {
    using detail_universal_profile_bridge::normalized_iequals;
    if (detail_universal_profile_bridge::trim_ascii(raw).empty()) return std::nullopt;
    if (normalized_iequals(raw, "baselineoff") || normalized_iequals(raw, "baseline") ||
        normalized_iequals(raw, "off") || normalized_iequals(raw, "0")) {
        return UniversalProfileId::BaselineOff;
    }
    if (normalized_iequals(raw, "universalfast") || normalized_iequals(raw, "fast")) {
        return UniversalProfileId::UniversalFast;
    }
    if (normalized_iequals(raw, "universallongctx") || normalized_iequals(raw, "longctx")) {
        return UniversalProfileId::UniversalLongCtx;
    }
    return std::nullopt;
}

inline constexpr UniversalProfileSpec universal_profile_get_spec(UniversalProfileId id) noexcept {
    UniversalProfileSpec spec{};
    switch (id) {
        case UniversalProfileId::BaselineOff:
            return spec;
        case UniversalProfileId::UniversalFast:
            spec.id = UniversalProfileId::UniversalFast;
            spec.canonical_name = "universal_fast";
            spec.display_name = "UniversalFast";
            spec.summary =
                "100% model-agnostic latency & throughput stack across Waves 1-8 (14 modules, "
                "zero MoE/GDN/MLA/Softcap flags).";
            spec.modules.radix_prefix_cache = true;
            spec.modules.paged_kv_manager = true;
            spec.modules.chunked_prefill_sched = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.iter_batch_sched = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.unified_max_flatgemm = true;
            spec.modules.hip_graph_bucket = true;
            spec.modules.zero_copy_pinned_stream = true;
            spec.modules.adaptive_attn_autotune = true;
            spec.modules.draftless_universal_spec = true;
            spec.modules.retrieval_suffix_draft = true;
            spec.modules.spec_kv_cow_rollback = true;
            spec.modules.thermal_sustain_gov = true;
            return spec;
        case UniversalProfileId::UniversalLongCtx:
            spec.id = UniversalProfileId::UniversalLongCtx;
            spec.canonical_name = "universal_long_ctx";
            spec.display_name = "UniversalLongCtx";
            spec.summary =
                "100% model-agnostic long-context stack across Waves 1-8 (8 modules, zero "
                "MoE/GDN/MLA/Softcap flags).";
            spec.modules.snapkv_heavy_hitter = true;
            spec.modules.multiturn_ram_kv_vault = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.paged_kv_manager = true;
            spec.modules.flash_splitkv_planner = true;
            spec.modules.adaptive_attn_autotune = true;
            spec.modules.zero_copy_pinned_stream = true;
            spec.modules.thermal_sustain_gov = true;
            return spec;
    }
    return spec;
}

inline constexpr bool universal_profile_verify_static_metadata() noexcept {
    std::size_t fast_count = 0u;
    std::size_t long_ctx_count = 0u;

    const UniversalProfileSpec baseline = universal_profile_get_spec(UniversalProfileId::BaselineOff);
    const UniversalProfileSpec fast = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    const UniversalProfileSpec long_ctx = universal_profile_get_spec(UniversalProfileId::UniversalLongCtx);

    if (!baseline.invariants.is_safe() || !fast.invariants.is_safe() || !long_ctx.invariants.is_safe()) {
        return false;
    }
    if (!baseline.strictly_model_agnostic || !fast.strictly_model_agnostic || !long_ctx.strictly_model_agnostic) {
        return false;
    }
    if (baseline.modules.enabled_count() != 0u) return false;

    for (std::size_t i = 0u; i < kUniversalProfileModuleCatalog.size(); ++i) {
        const auto& entry = kUniversalProfileModuleCatalog[i];
        if (entry.env_var.empty() || !entry.model_agnostic || entry.requires_moe ||
            entry.requires_gdn || entry.requires_mla || entry.requires_softcap) {
            return false;
        }
        for (const std::string_view forbidden : kUniversalProfileForbiddenSubstrings) {
            if (detail_universal_profile_bridge::contains_sv_icase(entry.env_var, forbidden)) return false;
        }
        for (std::size_t j = i + 1u; j < kUniversalProfileModuleCatalog.size(); ++j) {
            if (entry.env_var == kUniversalProfileModuleCatalog[j].env_var) return false;
        }
        if (baseline.modules.is_enabled_by_env(entry.env_var) ||
            fast.modules.is_enabled_by_env(entry.env_var) != entry.in_universal_fast ||
            long_ctx.modules.is_enabled_by_env(entry.env_var) != entry.in_universal_long_ctx) {
            return false;
        }
        fast_count += entry.in_universal_fast ? 1u : 0u;
        long_ctx_count += entry.in_universal_long_ctx ? 1u : 0u;
    }

    return fast_count == kUniversalProfileFastModuleCount &&
           long_ctx_count == kUniversalProfileLongCtxModuleCount &&
           fast.modules.enabled_count() == kUniversalProfileFastModuleCount &&
           long_ctx.modules.enabled_count() == kUniversalProfileLongCtxModuleCount;
}

static_assert(universal_profile_verify_static_metadata(),
              "UniversalProfile static metadata invariant failed: catalog must be 100% "
              "model-agnostic with zero MoE/GDN/MLA/Softcap flags and exact profile counts.");

inline constexpr bool universal_profile_is_known_agnostic_env(std::string_view env_var) noexcept {
    for (const auto& entry : kUniversalProfileModuleCatalog) {
        if (entry.env_var == env_var) return true;
    }
    return false;
}

inline constexpr bool universal_profile_contains_forbidden_model_tag(std::string_view env_var) noexcept {
    for (const std::string_view forbidden : kUniversalProfileForbiddenSubstrings) {
        if (detail_universal_profile_bridge::contains_sv_icase(env_var, forbidden)) return true;
    }
    return false;
}

inline UniversalProfileValidationResult universal_profile_validate_spec(const UniversalProfileSpec& spec) {
    UniversalProfileValidationResult result{};
    auto fail = [&](UniversalProfileViolationCode code, const char* msg) {
        result.ok = false;
        result.codes.push_back(code);
        result.violations.emplace_back(msg);
    };

    const bool valid_id = detail_universal_profile_bridge::is_valid_id(spec.id);
    if (!valid_id) {
        fail(UniversalProfileViolationCode::InvalidProfileId, "UniversalProfileId is out of valid range.");
    }
    if (spec.canonical_name.empty() || (valid_id && spec.canonical_name != universal_profile_name(spec.id))) {
        fail(UniversalProfileViolationCode::InvalidCanonicalName,
             "UniversalProfileSpec canonical_name does not match universal_profile_name(id).");
    } else if (universal_profile_try_parse_name(spec.canonical_name) != spec.id) {
        fail(UniversalProfileViolationCode::InvalidCanonicalName,
             "UniversalProfileSpec canonical_name does not round-trip to spec.id.");
    }

    if (!spec.strictly_model_agnostic) {
        fail(UniversalProfileViolationCode::ModelSpecificFlagDetected,
             "UniversalProfileSpec must be strictly_model_agnostic == true.");
    }
    if (spec.invariants.hc_q8_enabled) {
        fail(UniversalProfileViolationCode::HcQ8Forbidden, "Invariant violation: STRATA_HC_Q8 must be 0.");
    }
    if (spec.invariants.kv_fp8_enabled) {
        fail(UniversalProfileViolationCode::KvFp8Forbidden, "Invariant violation: STRATA_KV_FP8 must be 0.");
    }
    if (!spec.invariants.zero_ssd_pass_enforced) {
        fail(UniversalProfileViolationCode::ZeroSsdPassDisabled, "Invariant violation: STRATA_ZERO_SSD_PASS must be 1.");
    }
    if (!spec.invariants.gdn_linear_only_enforced) {
        fail(UniversalProfileViolationCode::GdnLinearOnlyDisabled, "Invariant violation: STRATA_GDN_LINEAR_ONLY must be 1.");
    }
    if (spec.invariants.ssd_kv_spill_allowed) {
        fail(UniversalProfileViolationCode::SsdKvSpillForbidden, "Invariant violation: STRATA_ALLOW_SSD_KV_SPILL must be 0.");
    }

    const std::uint32_t enabled = spec.modules.enabled_count();
    if (spec.id == UniversalProfileId::BaselineOff && enabled != 0u) {
        fail(UniversalProfileViolationCode::BaselineMustHaveZeroModules,
             "Invariant violation: BaselineOff must enable 0 modules.");
    }
    if (spec.id != UniversalProfileId::BaselineOff && valid_id && enabled == 0u) {
        fail(UniversalProfileViolationCode::ActiveProfileMustHaveModules,
             "Invariant violation: Active universal profile must enable at least 1 module.");
    }
    return result;
}

inline UniversalProfileValidationResult universal_profile_validate_live_env() {
    UniversalProfileValidationResult result{};
    for (const auto& r : detail_universal_profile_bridge::kLiveEnvInvariantRules) {
        const auto v = detail_universal_profile_bridge::read_env_dynamic(r.env_name);
        if (!v.has_value()) continue;
        const bool bad = r.require_one
                             ? detail_universal_profile_bridge::is_required_one_violated(*v)
                             : detail_universal_profile_bridge::is_truthy_or_nonzero(*v);
        if (bad) {
            result.ok = false;
            result.codes.push_back(r.code);
            result.violations.emplace_back(r.message);
        }
    }
    return result;
}

inline UniversalProfileEnvResolution universal_profile_resolve_from_env() {
    UniversalProfileEnvResolution res{};
    const auto raw = detail_universal_profile_bridge::read_env_dynamic("STRATA_SOTA_UNIVERSAL_PROFILE");
    if (raw.has_value() && !detail_universal_profile_bridge::trim_ascii(*raw).empty()) {
        if (const auto parsed = universal_profile_try_parse_name(*raw); parsed.has_value()) {
            res.requested_id = *parsed;
        } else {
            res.recognized_profile_name = false;
        }
    }

    res.validation = universal_profile_validate_live_env();
    res.fail_closed_triggered = !res.validation.ok;
    res.effective_id = res.fail_closed_triggered ? UniversalProfileId::BaselineOff : res.requested_id;
    res.spec = universal_profile_get_spec(res.effective_id);
    return res;
}

inline UniversalProfileId universal_profile_active_from_env() noexcept {
    const auto raw = detail_universal_profile_bridge::read_env_dynamic("STRATA_SOTA_UNIVERSAL_PROFILE");
    if (!raw.has_value()) return UniversalProfileId::BaselineOff;
    const auto parsed = universal_profile_try_parse_name(*raw);
    if (!parsed.has_value() || *parsed == UniversalProfileId::BaselineOff) {
        return UniversalProfileId::BaselineOff;
    }
    return detail_universal_profile_bridge::live_env_invariants_ok()
               ? *parsed
               : UniversalProfileId::BaselineOff;
}

inline UniversalProfileSpec universal_profile_active_spec_from_env() noexcept {
    return universal_profile_get_spec(universal_profile_active_from_env());
}

inline bool universal_profile_is_module_enabled_from_env(std::string_view env_var) noexcept {
    const auto raw = detail_universal_profile_bridge::read_env_dynamic("STRATA_SOTA_UNIVERSAL_PROFILE");
    if (!raw.has_value()) return false;
    const auto parsed = universal_profile_try_parse_name(*raw);
    if (!parsed.has_value() || *parsed == UniversalProfileId::BaselineOff) return false;
    const UniversalProfileSpec spec = universal_profile_get_spec(*parsed);
    if (!spec.modules.is_enabled_by_env(env_var)) return false;
    return detail_universal_profile_bridge::live_env_invariants_ok();
}

inline std::vector<std::pair<std::string_view, std::string_view>>
universal_profile_to_enabled_env_pairs(const UniversalProfileSpec& spec) {
    std::vector<std::pair<std::string_view, std::string_view>> pairs;
    if (!detail_universal_profile_bridge::is_valid_id(spec.id) ||
        spec.id == UniversalProfileId::BaselineOff ||
        !spec.invariants.is_safe() || !spec.strictly_model_agnostic) {
        return pairs;
    }
    pairs.reserve(spec.modules.enabled_count());
    for (const auto& entry : kUniversalProfileModuleCatalog) {
        if (spec.modules.is_enabled_by_env(entry.env_var)) {
            pairs.emplace_back(entry.env_var, "1");
        }
    }
    return pairs;
}

inline std::vector<std::pair<std::string_view, std::string_view>>
universal_profile_to_env_pairs(const UniversalProfileSpec& spec) {
    std::vector<std::pair<std::string_view, std::string_view>> pairs;
    pairs.reserve(6u + kUniversalProfileTotalModules);
    detail_universal_profile_bridge::for_each_env_pair(
        spec, [&](std::string_view k, std::string_view v) { pairs.emplace_back(k, v); });
    return pairs;
}

inline std::vector<std::string> universal_profile_to_env_assignments(const UniversalProfileSpec& spec) {
    std::vector<std::string> out;
    out.reserve(6u + kUniversalProfileTotalModules);
    detail_universal_profile_bridge::for_each_env_pair(
        spec, [&](std::string_view key, std::string_view val) {
            std::string line;
            line.reserve(key.size() + 1u + val.size());
            line.append(key);
            line.push_back('=');
            line.append(val);
            out.push_back(std::move(line));
        });
    return out;
}

inline std::string universal_profile_format_shell_exports(const UniversalProfileSpec& spec) {
    std::string script;
    script.reserve((6u + kUniversalProfileTotalModules) * 44u);
    detail_universal_profile_bridge::for_each_env_pair(
        spec, [&](std::string_view key, std::string_view val) {
            script.append("export ");
            script.append(key);
            script.push_back('=');
            script.append(val);
            script.push_back('\n');
        });
    return script;
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
