// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_profile_presets.hpp
// Hardware-tuned SOTA profile presets (Waves 1-6, 39 modules) & env generator.
// Hard invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, GDN Linear-Only,
// dynamic env reads (never static-cached), host-only C++20.
#pragma once

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/sota_common_primitives.hpp"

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

inline constexpr std::size_t kSotaProfileCount = 8u;
inline constexpr std::uint32_t kSotaProfileTotalModules = 39u;
inline constexpr std::string_view kSotaProfileEnvVar = "STRATA_SOTA_PROFILE";

enum class SotaProfileId : std::uint8_t {
    BaselineOff = 0,
    Rx7800XtLowLatency = 1,
    Rx7800Xt1MContext = 2,
    Rx7800XtLoraBoost = 3,
    DualGpuDreamTeam28G = 4,
    AgenticToolCallJson = 5,
    Rx7800XtWave6Max = 6,
    Rx7800Xt1MWave6Ultra = 7,
};

using SotaProfilePreset = SotaProfileId;

inline constexpr std::array<SotaProfileId, kSotaProfileCount> all_sota_profile_ids() noexcept {
    return {
        SotaProfileId::BaselineOff,          SotaProfileId::Rx7800XtLowLatency,
        SotaProfileId::Rx7800Xt1MContext,    SotaProfileId::Rx7800XtLoraBoost,
        SotaProfileId::DualGpuDreamTeam28G,  SotaProfileId::AgenticToolCallJson,
        SotaProfileId::Rx7800XtWave6Max,     SotaProfileId::Rx7800Xt1MWave6Ultra,
    };
}

struct SotaProfileSafetyInvariants {
    bool hc_q8_enabled = false;            // MUST be false (STRATA_HC_Q8=0)
    bool kv_fp8_enabled = false;           // MUST be false (STRATA_KV_FP8=0)
    bool zero_ssd_pass_enforced = true;    // MUST be true  (STRATA_ZERO_SSD_PASS=1)
    bool gdn_linear_only_enforced = true;  // MUST be true  (STRATA_GDN_LINEAR_ONLY=1)
    constexpr bool operator==(const SotaProfileSafetyInvariants&) const noexcept = default;
};

struct SotaProfileModuleFlags {
    // Wave 1 (7)
    bool radix_prefix_cache = false;
    bool eagle3_dynamic_tree = false;
    bool turboquant_kv = false;
    bool pregated_moe_sched = false;
    bool chunked_prefill_sched = false;
    bool advanced_sampler = false;
    bool flash_splitkv_planner = false;
    // Wave 2 (8)
    bool shadowkv_quest = false;
    bool duo_attention = false;
    bool cacheblend_rag = false;
    bool xgrammar_bitmask = false;
    bool overlap_scheduler = false;
    bool paged_kv_manager = false;
    bool rope_aware_kv_quant = false;
    bool lookahead_decoding = false;
    // Wave 3 (8)
    bool rdna3_wmma_planner = false;
    bool infinity_cache_tiler = false;
    bool wave32_dpp_reduce = false;
    bool deepseek_nsa = false;
    bool mallpin_spec_moe = false;
    bool duo_turbo_quest = false;
    bool grammar_spec_tree = false;
    bool hetero_zerobubble = false;
    // Wave 4 (6)
    bool entropy_spec_depth = false;
    bool gdn_hybrid_compactor = false;
    bool mall_kv_lora_fuser = false;
    bool zen5_dualstream_iq = false;
    bool thermal_sustain_gov = false;
    bool causal_radix_cacheblend = false;
    // Wave 5 (5)
    bool sink_softcap_attn = false;
    bool spec_cascade_router = false;
    bool incoherence_dequant = false;
    bool ple_mall_prefetch = false;
    bool spec_kv_cow_rollback = false;
    // Wave 6 (5)
    bool cascade_prefix_attn = false;
    bool snapkv_heavy_hitter = false;
    bool parallel_tree_verify = false;
    bool zen5_mall_shadow_cache = false;
    bool adaptive_softcap_kv = false;

    constexpr bool operator==(const SotaProfileModuleFlags&) const noexcept = default;

    constexpr std::uint32_t enabled_count() const noexcept {
        auto sum = [](auto... b) constexpr noexcept -> std::uint32_t {
            return (static_cast<std::uint32_t>(b) + ...);
        };
        return sum(radix_prefix_cache, eagle3_dynamic_tree, turboquant_kv, pregated_moe_sched,
                   chunked_prefill_sched, advanced_sampler, flash_splitkv_planner, shadowkv_quest,
                   duo_attention, cacheblend_rag, xgrammar_bitmask, overlap_scheduler,
                   paged_kv_manager, rope_aware_kv_quant, lookahead_decoding, rdna3_wmma_planner,
                   infinity_cache_tiler, wave32_dpp_reduce, deepseek_nsa, mallpin_spec_moe,
                   duo_turbo_quest, grammar_spec_tree, hetero_zerobubble, entropy_spec_depth,
                   gdn_hybrid_compactor, mall_kv_lora_fuser, zen5_dualstream_iq,
                   thermal_sustain_gov, causal_radix_cacheblend, sink_softcap_attn,
                   spec_cascade_router, incoherence_dequant, ple_mall_prefetch,
                   spec_kv_cow_rollback, cascade_prefix_attn, snapkv_heavy_hitter,
                   parallel_tree_verify, zen5_mall_shadow_cache, adaptive_softcap_kv);
    }

    constexpr bool any_dual_gpu_module_enabled() const noexcept { return hetero_zerobubble; }
};

struct SotaProfileSpec {
    SotaProfileId id = SotaProfileId::BaselineOff;
    std::string_view canonical_name = "baseline_off";
    std::string_view display_name = "BaselineOff";
    std::string_view target_hardware = "Any (Bit-Exact Baseline)";
    std::string_view summary = "All 39 SOTA/Novel modules disabled for bit-exact baseline.";
    bool requires_dual_gpu = false;
    std::uint64_t min_vram_mib = 0u;
    std::uint64_t min_ram_mib = 0u;
    SotaProfileSafetyInvariants invariants{};
    SotaProfileModuleFlags modules{};
};

struct SotaProfileValidationResult {
    bool ok = true;
    std::vector<std::string> violations;
    explicit operator bool() const noexcept { return ok; }
};

namespace detail_sota_profile_presets {

struct ModuleEnvBinding {
    std::string_view env_name;
    bool SotaProfileModuleFlags::* member;
};

inline constexpr std::array<ModuleEnvBinding, kSotaProfileTotalModules> kModuleEnvBindings = {{
    {"STRATA_RADIX_PREFIX_CACHE", &SotaProfileModuleFlags::radix_prefix_cache},
    {"STRATA_EAGLE3_DYNAMIC_TREE", &SotaProfileModuleFlags::eagle3_dynamic_tree},
    {"STRATA_TURBOQUANT_KV", &SotaProfileModuleFlags::turboquant_kv},
    {"STRATA_PREGATED_MOE_SCHED", &SotaProfileModuleFlags::pregated_moe_sched},
    {"STRATA_CHUNKED_PREFILL_SCHED", &SotaProfileModuleFlags::chunked_prefill_sched},
    {"STRATA_ADV_SAMPLER", &SotaProfileModuleFlags::advanced_sampler},
    {"STRATA_FLASH_SPLITKV_PLANNER", &SotaProfileModuleFlags::flash_splitkv_planner},
    {"STRATA_SHADOWKV_QUEST", &SotaProfileModuleFlags::shadowkv_quest},
    {"STRATA_DUO_ATTENTION", &SotaProfileModuleFlags::duo_attention},
    {"STRATA_CACHEBLEND_RAG", &SotaProfileModuleFlags::cacheblend_rag},
    {"STRATA_XGRAMMAR_BITMASK", &SotaProfileModuleFlags::xgrammar_bitmask},
    {"STRATA_OVERLAP_SCHEDULER", &SotaProfileModuleFlags::overlap_scheduler},
    {"STRATA_PAGED_KV_MANAGER", &SotaProfileModuleFlags::paged_kv_manager},
    {"STRATA_ROPE_AWARE_KV_QUANT", &SotaProfileModuleFlags::rope_aware_kv_quant},
    {"STRATA_LOOKAHEAD_DECODING", &SotaProfileModuleFlags::lookahead_decoding},
    {"STRATA_RDNA3_WMMA_PLANNER", &SotaProfileModuleFlags::rdna3_wmma_planner},
    {"STRATA_INFINITY_CACHE_TILER", &SotaProfileModuleFlags::infinity_cache_tiler},
    {"STRATA_WAVE32_DPP_REDUCE", &SotaProfileModuleFlags::wave32_dpp_reduce},
    {"STRATA_DEEPSEEK_NSA", &SotaProfileModuleFlags::deepseek_nsa},
    {"STRATA_MALLPIN_SPEC_MOE", &SotaProfileModuleFlags::mallpin_spec_moe},
    {"STRATA_DUO_TURBO_QUEST", &SotaProfileModuleFlags::duo_turbo_quest},
    {"STRATA_GRAMMAR_SPEC_TREE", &SotaProfileModuleFlags::grammar_spec_tree},
    {"STRATA_HETERO_ZEROBUBBLE", &SotaProfileModuleFlags::hetero_zerobubble},
    {"STRATA_ENTROPY_SPEC_DEPTH", &SotaProfileModuleFlags::entropy_spec_depth},
    {"STRATA_GDN_HYBRID_COMPACTOR", &SotaProfileModuleFlags::gdn_hybrid_compactor},
    {"STRATA_MALL_KV_LORA_FUSER", &SotaProfileModuleFlags::mall_kv_lora_fuser},
    {"STRATA_ZEN5_DUALSTREAM_IQ", &SotaProfileModuleFlags::zen5_dualstream_iq},
    {"STRATA_THERMAL_SUSTAIN_GOV", &SotaProfileModuleFlags::thermal_sustain_gov},
    {"STRATA_CAUSAL_RADIX_CACHEBLEND", &SotaProfileModuleFlags::causal_radix_cacheblend},
    {"STRATA_SINK_SOFTCAP_ATTN", &SotaProfileModuleFlags::sink_softcap_attn},
    {"STRATA_SPEC_CASCADE_ROUTER", &SotaProfileModuleFlags::spec_cascade_router},
    {"STRATA_INCOHERENCE_DEQUANT", &SotaProfileModuleFlags::incoherence_dequant},
    {"STRATA_PLE_MALL_PREFETCH", &SotaProfileModuleFlags::ple_mall_prefetch},
    {"STRATA_SPEC_KV_COW_ROLLBACK", &SotaProfileModuleFlags::spec_kv_cow_rollback},
    {"STRATA_CASCADE_PREFIX_ATTN", &SotaProfileModuleFlags::cascade_prefix_attn},
    {"STRATA_SNAPKV_HEAVY_HITTER", &SotaProfileModuleFlags::snapkv_heavy_hitter},
    {"STRATA_PARALLEL_TREE_VERIFY", &SotaProfileModuleFlags::parallel_tree_verify},
    {"STRATA_ZEN5_MALL_SHADOW_CACHE", &SotaProfileModuleFlags::zen5_mall_shadow_cache},
    {"STRATA_ADAPTIVE_SOFTCAP_KV", &SotaProfileModuleFlags::adaptive_softcap_kv},
}};

inline std::string normalize_profile_key(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (const char ch : sv) {
        const auto uch = static_cast<unsigned char>(ch);
        if (ch != '_' && ch != '-' && !std::isspace(uch)) {
            out.push_back(static_cast<char>(std::tolower(uch)));
        }
    }
    return out;
}

inline constexpr bool is_valid_profile_id(SotaProfileId id) noexcept {
    return static_cast<std::uint8_t>(id) < static_cast<std::uint8_t>(kSotaProfileCount);
}

inline const char* read_env_cstr(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return nullptr;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw;
}

inline bool is_env_char_or_unset(const char* name, char expected) noexcept {
    const char* v = read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == expected && v[1] == '\0');
}

inline bool hard_safety_envs_ok() noexcept {
    return !sota_common::runtime_invariants_violated() &&
           is_env_char_or_unset("STRATA_HC_Q8", '0') &&
           is_env_char_or_unset("STRATA_KV_FP8", '0') &&
           is_env_char_or_unset("STRATA_ALLOW_SSD_KV_SPILL", '0') &&
           is_env_char_or_unset("STRATA_GDN_QUANT_UNSAFE", '0') &&
           is_env_char_or_unset("STRATA_ZERO_SSD_PASS", '1') &&
           is_env_char_or_unset("STRATA_GDN_LINEAR_ONLY", '1');
}

}  // namespace detail_sota_profile_presets

inline constexpr std::string_view sota_profile_name(SotaProfileId id) noexcept {
    switch (id) {
        case SotaProfileId::BaselineOff: return "baseline_off";
        case SotaProfileId::Rx7800XtLowLatency: return "rx7800xt_low_latency";
        case SotaProfileId::Rx7800Xt1MContext: return "rx7800xt_1m_context";
        case SotaProfileId::Rx7800XtLoraBoost: return "rx7800xt_lora_boost";
        case SotaProfileId::DualGpuDreamTeam28G: return "dual_gpu_dream_team_28g";
        case SotaProfileId::AgenticToolCallJson: return "agentic_tool_call_json";
        case SotaProfileId::Rx7800XtWave6Max: return "rx7800xt_wave6_max";
        case SotaProfileId::Rx7800Xt1MWave6Ultra: return "rx7800xt_1m_wave6_ultra";
    }
    return "baseline_off";
}

inline std::optional<SotaProfileId> try_parse_sota_profile_name(std::string_view raw) {
    const std::string key = detail_sota_profile_presets::normalize_profile_key(raw);
    if (key.empty()) return std::nullopt;
    static constexpr std::pair<std::string_view, SotaProfileId> kAliases[] = {
        {"baselineoff", SotaProfileId::BaselineOff},
        {"baseline", SotaProfileId::BaselineOff},
        {"off", SotaProfileId::BaselineOff},
        {"none", SotaProfileId::BaselineOff},
        {"0", SotaProfileId::BaselineOff},
        {"rx7800xtlowlatency", SotaProfileId::Rx7800XtLowLatency},
        {"lowlatency", SotaProfileId::Rx7800XtLowLatency},
        {"7800xtlowlatency", SotaProfileId::Rx7800XtLowLatency},
        {"rx7800xt1mcontext", SotaProfileId::Rx7800Xt1MContext},
        {"1mcontext", SotaProfileId::Rx7800Xt1MContext},
        {"7800xt1mcontext", SotaProfileId::Rx7800Xt1MContext},
        {"longcontext", SotaProfileId::Rx7800Xt1MContext},
        {"rx7800xtloraboost", SotaProfileId::Rx7800XtLoraBoost},
        {"loraboost", SotaProfileId::Rx7800XtLoraBoost},
        {"7800xtloraboost", SotaProfileId::Rx7800XtLoraBoost},
        {"dualgpudreamteam28g", SotaProfileId::DualGpuDreamTeam28G},
        {"dualgpu", SotaProfileId::DualGpuDreamTeam28G},
        {"dreamteam28g", SotaProfileId::DualGpuDreamTeam28G},
        {"dreamteam", SotaProfileId::DualGpuDreamTeam28G},
        {"agentictoolcalljson", SotaProfileId::AgenticToolCallJson},
        {"agentic", SotaProfileId::AgenticToolCallJson},
        {"toolcalljson", SotaProfileId::AgenticToolCallJson},
        {"agenticjson", SotaProfileId::AgenticToolCallJson},
        {"rx7800xtwave6max", SotaProfileId::Rx7800XtWave6Max},
        {"wave6max", SotaProfileId::Rx7800XtWave6Max},
        {"7800xtwave6max", SotaProfileId::Rx7800XtWave6Max},
        {"rx7800xt1mwave6ultra", SotaProfileId::Rx7800Xt1MWave6Ultra},
        {"1mwave6ultra", SotaProfileId::Rx7800Xt1MWave6Ultra},
        {"7800xt1mwave6ultra", SotaProfileId::Rx7800Xt1MWave6Ultra},
        {"wave6ultra", SotaProfileId::Rx7800Xt1MWave6Ultra},
    };
    for (const auto& [alias, id] : kAliases) {
        if (key == alias) return id;
    }
    return std::nullopt;
}

inline SotaProfileId parse_sota_profile_name(std::string_view raw) {
    return try_parse_sota_profile_name(raw).value_or(SotaProfileId::BaselineOff);
}

inline SotaProfileId active_sota_profile_from_env() {
    if (!detail_sota_profile_presets::hard_safety_envs_ok()) {
        return SotaProfileId::BaselineOff;
    }
    const char* raw = detail_sota_profile_presets::read_env_cstr("STRATA_SOTA_PROFILE");
    return (raw == nullptr || raw[0] == '\0') ? SotaProfileId::BaselineOff
                                              : parse_sota_profile_name(std::string_view(raw));
}

inline SotaProfileSpec get_sota_profile_spec(SotaProfileId id) noexcept {
    SotaProfileSpec spec{};
    switch (id) {
        case SotaProfileId::BaselineOff:
            spec.summary = "All 39 SOTA/Novel modules OFF for bit-exact baseline verification.";
            return spec;
        case SotaProfileId::Rx7800XtLowLatency:
            spec.id = id;
            spec.canonical_name = "rx7800xt_low_latency";
            spec.display_name = "Rx7800XtLowLatency";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) single-GPU";
            spec.summary =
                "Max single-GPU decode tok/s: RDNA3 WMMA + Infinity Cache Tiler + Wave32 DPP + "
                "MallPin-MoE + Overlap Scheduler + Entropy-Spec + Pre-Gated MoE.";
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.rdna3_wmma_planner = true;
            spec.modules.infinity_cache_tiler = true;
            spec.modules.wave32_dpp_reduce = true;
            spec.modules.mallpin_spec_moe = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.entropy_spec_depth = true;
            spec.modules.pregated_moe_sched = true;
            return spec;
        case SotaProfileId::Rx7800Xt1MContext:
            spec.id = id;
            spec.canonical_name = "rx7800xt_1m_context";
            spec.display_name = "Rx7800Xt1MContext";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) + 32 GiB DDR5 (0-SSD PASS)";
            spec.summary =
                "192K-1M long context without SSD spill: Duo-Turbo-Quest + GDN-Hybrid-Compactor + "
                "DeepSeek NSA + ShadowKV/QUEST + Flash-SplitKV + Chunked Prefill.";
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 32768u;
            spec.modules.duo_turbo_quest = true;
            spec.modules.gdn_hybrid_compactor = true;
            spec.modules.deepseek_nsa = true;
            spec.modules.shadowkv_quest = true;
            spec.modules.flash_splitkv_planner = true;
            spec.modules.chunked_prefill_sched = true;
            return spec;
        case SotaProfileId::Rx7800XtLoraBoost:
            spec.id = id;
            spec.canonical_name = "rx7800xt_lora_boost";
            spec.display_name = "Rx7800XtLoraBoost";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) with active LoRA adapters";
            spec.summary =
                "Recovers measured -20% LoRA penalty: MALL-KV-LoRA-Fuser + RDNA3 WMMA + "
                "Infinity Cache Tiler + Overlap Scheduler + MallPin-MoE.";
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.mall_kv_lora_fuser = true;
            spec.modules.rdna3_wmma_planner = true;
            spec.modules.infinity_cache_tiler = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.mallpin_spec_moe = true;
            return spec;
        case SotaProfileId::DualGpuDreamTeam28G:
            spec.id = id;
            spec.canonical_name = "dual_gpu_dream_team_28g";
            spec.display_name = "DualGpuDreamTeam28G";
            spec.target_hardware =
                "RX 7800 XT (16 GiB, gfx1101) + RTX 3060 (12 GiB, sm_86) + Ryzen 7 9700X (Zen 5)";
            spec.summary =
                "28 GiB heterogeneous dual-GPU + Zen 5 stack: Hetero-ZeroBubble + PagedKV 3-Tier + "
                "Zen5-DualStream-IQ + Duo-Turbo-Quest + MallPin-MoE + Thermal-Sustain.";
            spec.requires_dual_gpu = true;
            spec.min_vram_mib = 28672u;
            spec.min_ram_mib = 32768u;
            spec.modules.hetero_zerobubble = true;
            spec.modules.paged_kv_manager = true;
            spec.modules.zen5_dualstream_iq = true;
            spec.modules.duo_turbo_quest = true;
            spec.modules.mallpin_spec_moe = true;
            spec.modules.thermal_sustain_gov = true;
            return spec;
        case SotaProfileId::AgenticToolCallJson:
            spec.id = id;
            spec.canonical_name = "agentic_tool_call_json";
            spec.display_name = "AgenticToolCallJson";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) / Host Agentic Coding";
            spec.summary =
                "Multi-turn agentic coding & JSON tool calls: Causal-Radix-CacheBlend + "
                "Grammar-Guided SpecTree + XGrammar Bitmask + Lookahead + Advanced Sampler + "
                "Overlap Scheduler.";
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.causal_radix_cacheblend = true;
            spec.modules.grammar_spec_tree = true;
            spec.modules.xgrammar_bitmask = true;
            spec.modules.lookahead_decoding = true;
            spec.modules.advanced_sampler = true;
            spec.modules.overlap_scheduler = true;
            return spec;
        case SotaProfileId::Rx7800XtWave6Max:
            spec = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
            spec.id = id;
            spec.canonical_name = "rx7800xt_wave6_max";
            spec.display_name = "Rx7800XtWave6Max";
            spec.target_hardware =
                "AMD RX 7800 XT (16 GiB, gfx1101) + Ryzen 7 9700X (Zen 5) single-GPU";
            spec.summary =
                "Full Wave 5-6 RX 7800 XT low-latency stack: Sink-Softcap Attn + Spec-Cascade + "
                "PLE-MALL Prefetch + Spec-KV-CoW Rollback + Cascade-Prefix Attn + Parallel-Tree "
                "Verify + Zen5-MALL Shadow Cache + core Wave 1-4 latency toggles.";
            spec.min_ram_mib = 32768u;
            spec.modules.sink_softcap_attn = true;
            spec.modules.spec_cascade_router = true;
            spec.modules.ple_mall_prefetch = true;
            spec.modules.spec_kv_cow_rollback = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.parallel_tree_verify = true;
            spec.modules.zen5_mall_shadow_cache = true;
            return spec;
        case SotaProfileId::Rx7800Xt1MWave6Ultra:
            spec = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MContext);
            spec.id = id;
            spec.canonical_name = "rx7800xt_1m_wave6_ultra";
            spec.display_name = "Rx7800Xt1MWave6Ultra";
            spec.target_hardware =
                "AMD RX 7800 XT (16 GiB, gfx1101) + Ryzen 7 9700X (Zen 5) + 32 GiB DDR5 "
                "(0-SSD PASS)";
            spec.summary =
                "192K-1M ultra-long-context Wave 5-6 stack: SnapKV Heavy-Hitter + "
                "Adaptive-Softcap KV + Cascade-Prefix Attn + Zen5-MALL Shadow Cache + "
                "Sink-Softcap Attn + core 1M KV toggles.";
            spec.modules.snapkv_heavy_hitter = true;
            spec.modules.adaptive_softcap_kv = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.zen5_mall_shadow_cache = true;
            spec.modules.sink_softcap_attn = true;
            return spec;
    }
    return get_sota_profile_spec(SotaProfileId::BaselineOff);
}

inline SotaProfileSpec active_sota_profile_spec_from_env() {
    return get_sota_profile_spec(active_sota_profile_from_env());
}

inline SotaProfileValidationResult validate_profile_invariants(const SotaProfileSpec& spec) {
    SotaProfileValidationResult result{};
    auto fail = [&](std::string msg) {
        result.ok = false;
        result.violations.push_back(std::move(msg));
    };

    const bool valid_id = detail_sota_profile_presets::is_valid_profile_id(spec.id);
    if (!valid_id) {
        fail("Profile id is out of valid SotaProfileId range.");
    }
    if (spec.canonical_name.empty()) {
        fail("Profile canonical_name must not be empty.");
    } else if (valid_id && spec.canonical_name != sota_profile_name(spec.id)) {
        fail("Profile canonical_name must equal the exact canonical sota_profile_name(spec.id).");
    } else if (valid_id && try_parse_sota_profile_name(spec.canonical_name) != spec.id) {
        fail("Profile canonical_name does not round-trip to spec.id.");
    }

    if (spec.invariants.hc_q8_enabled) {
        fail("Invariant violation: STRATA_HC_Q8 must be 0 (hc_q8_enabled == false).");
    }
    if (spec.invariants.kv_fp8_enabled) {
        fail("Invariant violation: STRATA_KV_FP8 must be 0 (kv_fp8_enabled == false).");
    }
    if (!spec.invariants.zero_ssd_pass_enforced) {
        fail("Invariant violation: 0-SSD PASS must be enforced (zero_ssd_pass_enforced == true).");
    }
    if (!spec.invariants.gdn_linear_only_enforced) {
        fail("Invariant violation: GDN Linear-Only must be enforced "
             "(gdn_linear_only_enforced == true).");
    }

    const std::uint32_t enabled = spec.modules.enabled_count();
    if (spec.id == SotaProfileId::BaselineOff && enabled != 0u) {
        fail("Invariant violation: BaselineOff must enable 0 SOTA modules.");
    }
    if (spec.id != SotaProfileId::BaselineOff && valid_id && enabled == 0u) {
        fail("Invariant violation: Non-baseline profile must enable at least 1 SOTA module.");
    }

    if (spec.modules.any_dual_gpu_module_enabled() && !spec.requires_dual_gpu) {
        fail("Invariant violation: Dual-GPU module enabled on a single-GPU profile.");
    }
    if (spec.requires_dual_gpu) {
        if (!spec.modules.any_dual_gpu_module_enabled()) {
            fail("Invariant violation: Dual-GPU profile must enable at least one dual-GPU module.");
        }
        if (spec.min_vram_mib < 28672u) {
            fail("Invariant violation: Dual-GPU 28G profile requires min_vram_mib >= 28672.");
        }
    }
    return result;
}

inline std::vector<std::pair<std::string_view, std::string_view>> to_env_pairs(
    const SotaProfileSpec& spec) {
    std::vector<std::pair<std::string_view, std::string_view>> pairs;
    pairs.reserve(5u + kSotaProfileTotalModules);
    pairs.emplace_back(kSotaProfileEnvVar, sota_profile_name(spec.id));
    pairs.emplace_back("STRATA_HC_Q8", "0");
    pairs.emplace_back("STRATA_KV_FP8", "0");
    pairs.emplace_back("STRATA_ZERO_SSD_PASS", "1");
    pairs.emplace_back("STRATA_GDN_LINEAR_ONLY", "1");
    for (const auto& b : detail_sota_profile_presets::kModuleEnvBindings) {
        pairs.emplace_back(b.env_name, (spec.modules.*(b.member)) ? "1" : "0");
    }
    return pairs;
}

inline std::vector<std::string> to_env_assignments(const SotaProfileSpec& spec) {
    const auto pairs = to_env_pairs(spec);
    std::vector<std::string> out;
    out.reserve(pairs.size());
    for (const auto& [key, val] : pairs) {
        std::string line;
        line.reserve(key.size() + 1u + val.size());
        line.append(key).append("=").append(val);
        out.push_back(std::move(line));
    }
    return out;
}

inline std::string format_env_shell_exports(const SotaProfileSpec& spec) {
    const auto assignments = to_env_assignments(spec);
    std::string script;
    script.reserve(assignments.size() * 40u);
    for (const auto& kv : assignments) {
        script.append("export ").append(kv).push_back('\n');
    }
    return script;
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
