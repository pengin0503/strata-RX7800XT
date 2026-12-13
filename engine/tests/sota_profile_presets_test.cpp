// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_profile_presets_test.cpp
//
// Standalone C++20 unit tests for strata::core::sota_profile_presets.hpp.

#include "strata/core/sota_profile_presets.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_tests_failed;                                                      \
            return;                                                                \
        }                                                                          \
    } while (0)

void run_test(const char* name, void (*fn)()) {
    const int before_fail = g_tests_failed;
    fn();
    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool has_assignment(const std::vector<std::string>& env, std::string_view expected) {
    return std::find(env.begin(), env.end(), expected) != env.end();
}

void test_all_eight_profiles_parse_and_roundtrip() {
    const auto ids = all_sota_profile_ids();
    CHECK(ids.size() == 8u);
    CHECK(kSotaProfileCount == 8u);
    CHECK(kSotaProfileTotalModules == 39u);

    // Verify SotaProfilePreset alias matches SotaProfileId
    static_assert(std::is_same_v<SotaProfilePreset, SotaProfileId>);

    for (const SotaProfileId id : ids) {
        const SotaProfileSpec spec = get_sota_profile_spec(id);
        CHECK(spec.id == id);
        CHECK(spec.canonical_name == sota_profile_name(id));

        // Canonical name round-trip
        CHECK(parse_sota_profile_name(spec.canonical_name) == id);
        CHECK(try_parse_sota_profile_name(spec.canonical_name) == id);

        // Display name (PascalCase) round-trip
        CHECK(parse_sota_profile_name(spec.display_name) == id);
        CHECK(try_parse_sota_profile_name(spec.display_name) == id);

        // Whitespace-padded uppercase round-trip
        std::string padded_upper = "  \t";
        for (const char ch : spec.canonical_name) {
            padded_upper.push_back(
                static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        }
        padded_upper += " \n ";
        CHECK(parse_sota_profile_name(padded_upper) == id);
    }

    // Kebab-case and friendly aliases
    CHECK(parse_sota_profile_name("rx7800xt-low-latency") == SotaProfileId::Rx7800XtLowLatency);
    CHECK(parse_sota_profile_name("  rx7800xt-1m-context  ") == SotaProfileId::Rx7800Xt1MContext);
    CHECK(parse_sota_profile_name("RX7800XT-LORA-BOOST") == SotaProfileId::Rx7800XtLoraBoost);
    CHECK(parse_sota_profile_name("dual-gpu-dream-team-28g") == SotaProfileId::DualGpuDreamTeam28G);
    CHECK(parse_sota_profile_name("agentic-tool-call-json") == SotaProfileId::AgenticToolCallJson);
    CHECK(parse_sota_profile_name("rx7800xt-wave6-max") == SotaProfileId::Rx7800XtWave6Max);
    CHECK(parse_sota_profile_name("  wave6_max  ") == SotaProfileId::Rx7800XtWave6Max);
    CHECK(parse_sota_profile_name("7800xt-wave6-max") == SotaProfileId::Rx7800XtWave6Max);
    CHECK(parse_sota_profile_name("rx7800xt-1m-wave6-ultra") ==
          SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(parse_sota_profile_name("  1m-wave6-ultra  ") == SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(parse_sota_profile_name("WAVE6_ULTRA") == SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(parse_sota_profile_name("7800xt_1m_wave6_ultra") == SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(parse_sota_profile_name("off") == SotaProfileId::BaselineOff);
    CHECK(parse_sota_profile_name("baseline") == SotaProfileId::BaselineOff);
    CHECK(parse_sota_profile_name("0") == SotaProfileId::BaselineOff);
}

void test_unknown_and_empty_profile_names_fallback() {
    const std::vector<std::string_view> invalid_names = {
        "",
        "   ",
        "\t\r\n",
        "unknown_profile",
        "rx7900xtx_ultra",
        "fp8_fast",
        "hc_q8_enable",
        "DualGpuDreamTeam99G",
        "rx7800xt_wave7_max",
        "12345",
    };

    for (const std::string_view name : invalid_names) {
        CHECK(!try_parse_sota_profile_name(name).has_value());
        CHECK(parse_sota_profile_name(name) == SotaProfileId::BaselineOff);
    }
}

void test_dynamic_env_reading_no_caching() {
    set_env_var("STRATA_SOTA_PROFILE", nullptr);
    CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);
    CHECK(active_sota_profile_spec_from_env().id == SotaProfileId::BaselineOff);

    set_env_var("STRATA_SOTA_PROFILE", "Rx7800XtLowLatency");
    CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtLowLatency);
    CHECK(active_sota_profile_spec_from_env().modules.rdna3_wmma_planner);

    set_env_var("STRATA_SOTA_PROFILE", "  rx7800xt_1m_context  ");
    CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800Xt1MContext);
    CHECK(active_sota_profile_spec_from_env().modules.gdn_hybrid_compactor);

    set_env_var("STRATA_SOTA_PROFILE", "RX7800XT-LORA-BOOST");
    CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtLoraBoost);
    CHECK(active_sota_profile_spec_from_env().modules.mall_kv_lora_fuser);

    set_env_var("STRATA_SOTA_PROFILE", "dual_gpu_dream_team_28g");
    CHECK(active_sota_profile_from_env() == SotaProfileId::DualGpuDreamTeam28G);
    CHECK(active_sota_profile_spec_from_env().requires_dual_gpu);

    set_env_var("STRATA_SOTA_PROFILE", "AgenticToolCallJson");
    CHECK(active_sota_profile_from_env() == SotaProfileId::AgenticToolCallJson);
    CHECK(active_sota_profile_spec_from_env().modules.causal_radix_cacheblend);

    set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_wave6_max");
    CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtWave6Max);
    CHECK(active_sota_profile_spec_from_env().modules.parallel_tree_verify);
    CHECK(active_sota_profile_spec_from_env().modules.zen5_mall_shadow_cache);

    set_env_var("STRATA_SOTA_PROFILE", "Rx7800Xt1MWave6Ultra");
    CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(active_sota_profile_spec_from_env().modules.snapkv_heavy_hitter);
    CHECK(active_sota_profile_spec_from_env().modules.adaptive_softcap_kv);

    set_env_var("STRATA_SOTA_PROFILE", "totally_bogus_name");
    CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);

    set_env_var("STRATA_SOTA_PROFILE", "---___   ");
    CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);

    set_env_var("STRATA_SOTA_PROFILE", "");
    CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);

    set_env_var("STRATA_SOTA_PROFILE", nullptr);
    CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);
}

void test_every_profile_upholds_hard_invariants() {
    for (const SotaProfileId id : all_sota_profile_ids()) {
        const SotaProfileSpec spec = get_sota_profile_spec(id);
        const SotaProfileValidationResult val = validate_profile_invariants(spec);
        CHECK(val.ok);
        CHECK(val.violations.empty());

        CHECK(!spec.invariants.hc_q8_enabled);
        CHECK(!spec.invariants.kv_fp8_enabled);
        CHECK(spec.invariants.zero_ssd_pass_enforced);
        CHECK(spec.invariants.gdn_linear_only_enforced);

        const auto env = to_env_assignments(spec);
        CHECK(env.size() == 5u + kSotaProfileTotalModules);

        // Mandatory invariant env assignments
        CHECK(has_assignment(env, "STRATA_HC_Q8=0"));
        CHECK(has_assignment(env, "STRATA_KV_FP8=0"));
        CHECK(has_assignment(env, "STRATA_ZERO_SSD_PASS=1"));
        CHECK(has_assignment(env, "STRATA_GDN_LINEAR_ONLY=1"));
        CHECK(!has_assignment(env, "STRATA_HC_Q8=1"));
        CHECK(!has_assignment(env, "STRATA_KV_FP8=1"));
        CHECK(!has_assignment(env, "STRATA_ZERO_SSD_PASS=0"));
        CHECK(!has_assignment(env, "STRATA_GDN_LINEAR_ONLY=0"));

        const std::string expected_profile_kv =
            std::string("STRATA_SOTA_PROFILE=") + std::string(spec.canonical_name);
        CHECK(has_assignment(env, expected_profile_kv));

        // Verify all keys are unique and well-formed KEY=VALUE pairs
        std::unordered_set<std::string> keys;
        std::uint32_t module_ones = 0u;
        for (const auto& entry : env) {
            const std::size_t eq = entry.find('=');
            CHECK(eq != std::string::npos);
            CHECK(eq > 0u);
            CHECK(eq + 1u < entry.size());
            const std::string key = entry.substr(0u, eq);
            const std::string val_str = entry.substr(eq + 1u);
            CHECK(keys.insert(key).second);
            if (key != "STRATA_SOTA_PROFILE" && key != "STRATA_HC_Q8" &&
                key != "STRATA_KV_FP8" && key != "STRATA_ZERO_SSD_PASS" &&
                key != "STRATA_GDN_LINEAR_ONLY") {
                CHECK(val_str == "0" || val_str == "1");
                if (val_str == "1") {
                    ++module_ones;
                }
            }
        }
        CHECK(module_ones == spec.modules.enabled_count());
    }
}

void test_baseline_off_enables_zero_modules() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::BaselineOff);
    CHECK(spec.modules.enabled_count() == 0u);
    CHECK(!spec.requires_dual_gpu);
    CHECK(!spec.modules.any_dual_gpu_module_enabled());

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_SOTA_PROFILE=baseline_off"));
    CHECK(has_assignment(env, "STRATA_HC_Q8=0"));
    CHECK(has_assignment(env, "STRATA_KV_FP8=0"));
    CHECK(has_assignment(env, "STRATA_RDNA3_WMMA_PLANNER=0"));
    CHECK(has_assignment(env, "STRATA_HETERO_ZEROBUBBLE=0"));
    CHECK(has_assignment(env, "STRATA_CAUSAL_RADIX_CACHEBLEND=0"));
    CHECK(has_assignment(env, "STRATA_SINK_SOFTCAP_ATTN=0"));
    CHECK(has_assignment(env, "STRATA_SPEC_CASCADE_ROUTER=0"));
    CHECK(has_assignment(env, "STRATA_INCOHERENCE_DEQUANT=0"));
    CHECK(has_assignment(env, "STRATA_PLE_MALL_PREFETCH=0"));
    CHECK(has_assignment(env, "STRATA_SPEC_KV_COW_ROLLBACK=0"));
    CHECK(has_assignment(env, "STRATA_CASCADE_PREFIX_ATTN=0"));
    CHECK(has_assignment(env, "STRATA_SNAPKV_HEAVY_HITTER=0"));
    CHECK(has_assignment(env, "STRATA_PARALLEL_TREE_VERIFY=0"));
    CHECK(has_assignment(env, "STRATA_ZEN5_MALL_SHADOW_CACHE=0"));
    CHECK(has_assignment(env, "STRATA_ADAPTIVE_SOFTCAP_KV=0"));
}

void test_rx7800xt_low_latency_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
    CHECK(!spec.requires_dual_gpu);
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.modules.enabled_count() == 7u);
    CHECK(spec.modules.rdna3_wmma_planner);
    CHECK(spec.modules.infinity_cache_tiler);
    CHECK(spec.modules.wave32_dpp_reduce);
    CHECK(spec.modules.mallpin_spec_moe);
    CHECK(spec.modules.overlap_scheduler);
    CHECK(spec.modules.entropy_spec_depth);
    CHECK(spec.modules.pregated_moe_sched);
    CHECK(!spec.modules.hetero_zerobubble);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_RDNA3_WMMA_PLANNER=1"));
    CHECK(has_assignment(env, "STRATA_INFINITY_CACHE_TILER=1"));
    CHECK(has_assignment(env, "STRATA_WAVE32_DPP_REDUCE=1"));
    CHECK(has_assignment(env, "STRATA_MALLPIN_SPEC_MOE=1"));
    CHECK(has_assignment(env, "STRATA_OVERLAP_SCHEDULER=1"));
    CHECK(has_assignment(env, "STRATA_ENTROPY_SPEC_DEPTH=1"));
    CHECK(has_assignment(env, "STRATA_PREGATED_MOE_SCHED=1"));
    CHECK(has_assignment(env, "STRATA_HETERO_ZEROBUBBLE=0"));
}

void test_rx7800xt_1m_context_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MContext);
    CHECK(!spec.requires_dual_gpu);
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.min_ram_mib == 32768u);
    CHECK(spec.modules.enabled_count() == 6u);
    CHECK(spec.modules.duo_turbo_quest);
    CHECK(spec.modules.gdn_hybrid_compactor);
    CHECK(spec.modules.deepseek_nsa);
    CHECK(spec.modules.shadowkv_quest);
    CHECK(spec.modules.flash_splitkv_planner);
    CHECK(spec.modules.chunked_prefill_sched);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_DUO_TURBO_QUEST=1"));
    CHECK(has_assignment(env, "STRATA_GDN_HYBRID_COMPACTOR=1"));
    CHECK(has_assignment(env, "STRATA_DEEPSEEK_NSA=1"));
    CHECK(has_assignment(env, "STRATA_SHADOWKV_QUEST=1"));
    CHECK(has_assignment(env, "STRATA_FLASH_SPLITKV_PLANNER=1"));
    CHECK(has_assignment(env, "STRATA_CHUNKED_PREFILL_SCHED=1"));
}

void test_rx7800xt_lora_boost_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::Rx7800XtLoraBoost);
    CHECK(!spec.requires_dual_gpu);
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.modules.enabled_count() == 5u);
    CHECK(spec.modules.mall_kv_lora_fuser);
    CHECK(spec.modules.rdna3_wmma_planner);
    CHECK(spec.modules.infinity_cache_tiler);
    CHECK(spec.modules.overlap_scheduler);
    CHECK(spec.modules.mallpin_spec_moe);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_MALL_KV_LORA_FUSER=1"));
    CHECK(has_assignment(env, "STRATA_RDNA3_WMMA_PLANNER=1"));
    CHECK(has_assignment(env, "STRATA_INFINITY_CACHE_TILER=1"));
    CHECK(has_assignment(env, "STRATA_OVERLAP_SCHEDULER=1"));
    CHECK(has_assignment(env, "STRATA_MALLPIN_SPEC_MOE=1"));
}

void test_dual_gpu_dream_team_28g_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::DualGpuDreamTeam28G);
    CHECK(spec.requires_dual_gpu);
    CHECK(spec.modules.any_dual_gpu_module_enabled());
    CHECK(spec.min_vram_mib == 28672u);
    CHECK(spec.min_ram_mib == 32768u);
    CHECK(spec.modules.enabled_count() == 6u);
    CHECK(spec.modules.hetero_zerobubble);
    CHECK(spec.modules.paged_kv_manager);
    CHECK(spec.modules.zen5_dualstream_iq);
    CHECK(spec.modules.duo_turbo_quest);
    CHECK(spec.modules.mallpin_spec_moe);
    CHECK(spec.modules.thermal_sustain_gov);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_HETERO_ZEROBUBBLE=1"));
    CHECK(has_assignment(env, "STRATA_PAGED_KV_MANAGER=1"));
    CHECK(has_assignment(env, "STRATA_ZEN5_DUALSTREAM_IQ=1"));
    CHECK(has_assignment(env, "STRATA_DUO_TURBO_QUEST=1"));
    CHECK(has_assignment(env, "STRATA_MALLPIN_SPEC_MOE=1"));
    CHECK(has_assignment(env, "STRATA_THERMAL_SUSTAIN_GOV=1"));
}

void test_agentic_tool_call_json_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::AgenticToolCallJson);
    CHECK(!spec.requires_dual_gpu);
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.modules.enabled_count() == 6u);
    CHECK(spec.modules.causal_radix_cacheblend);
    CHECK(spec.modules.grammar_spec_tree);
    CHECK(spec.modules.xgrammar_bitmask);
    CHECK(spec.modules.lookahead_decoding);
    CHECK(spec.modules.advanced_sampler);
    CHECK(spec.modules.overlap_scheduler);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_CAUSAL_RADIX_CACHEBLEND=1"));
    CHECK(has_assignment(env, "STRATA_GRAMMAR_SPEC_TREE=1"));
    CHECK(has_assignment(env, "STRATA_XGRAMMAR_BITMASK=1"));
    CHECK(has_assignment(env, "STRATA_LOOKAHEAD_DECODING=1"));
    CHECK(has_assignment(env, "STRATA_ADV_SAMPLER=1"));
    CHECK(has_assignment(env, "STRATA_OVERLAP_SCHEDULER=1"));
}

void test_rx7800xt_wave6_max_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::Rx7800XtWave6Max);
    CHECK(spec.id == SotaProfileId::Rx7800XtWave6Max);
    CHECK(spec.canonical_name == "rx7800xt_wave6_max");
    CHECK(spec.display_name == "Rx7800XtWave6Max");
    CHECK(!spec.requires_dual_gpu);
    CHECK(!spec.modules.any_dual_gpu_module_enabled());
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.min_ram_mib == 32768u);
    CHECK(spec.modules.enabled_count() == 14u);

    // Core Wave 1-4 latency toggles
    CHECK(spec.modules.rdna3_wmma_planner);
    CHECK(spec.modules.infinity_cache_tiler);
    CHECK(spec.modules.wave32_dpp_reduce);
    CHECK(spec.modules.mallpin_spec_moe);
    CHECK(spec.modules.overlap_scheduler);
    CHECK(spec.modules.entropy_spec_depth);
    CHECK(spec.modules.pregated_moe_sched);

    // Wave 5-6 low-latency stack
    CHECK(spec.modules.sink_softcap_attn);
    CHECK(spec.modules.spec_cascade_router);
    CHECK(spec.modules.ple_mall_prefetch);
    CHECK(spec.modules.spec_kv_cow_rollback);
    CHECK(spec.modules.cascade_prefix_attn);
    CHECK(spec.modules.parallel_tree_verify);
    CHECK(spec.modules.zen5_mall_shadow_cache);

    // Non-enabled modules stay OFF
    CHECK(!spec.modules.hetero_zerobubble);
    CHECK(!spec.modules.snapkv_heavy_hitter);
    CHECK(!spec.modules.adaptive_softcap_kv);
    CHECK(!spec.modules.incoherence_dequant);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_SOTA_PROFILE=rx7800xt_wave6_max"));
    CHECK(has_assignment(env, "STRATA_HC_Q8=0"));
    CHECK(has_assignment(env, "STRATA_KV_FP8=0"));
    CHECK(has_assignment(env, "STRATA_ZERO_SSD_PASS=1"));
    CHECK(has_assignment(env, "STRATA_GDN_LINEAR_ONLY=1"));

    // Core Wave 1-4 latency env flags
    CHECK(has_assignment(env, "STRATA_RDNA3_WMMA_PLANNER=1"));
    CHECK(has_assignment(env, "STRATA_INFINITY_CACHE_TILER=1"));
    CHECK(has_assignment(env, "STRATA_WAVE32_DPP_REDUCE=1"));
    CHECK(has_assignment(env, "STRATA_MALLPIN_SPEC_MOE=1"));
    CHECK(has_assignment(env, "STRATA_OVERLAP_SCHEDULER=1"));
    CHECK(has_assignment(env, "STRATA_ENTROPY_SPEC_DEPTH=1"));
    CHECK(has_assignment(env, "STRATA_PREGATED_MOE_SCHED=1"));

    // Wave 5-6 low-latency env flags
    CHECK(has_assignment(env, "STRATA_SINK_SOFTCAP_ATTN=1"));
    CHECK(has_assignment(env, "STRATA_SPEC_CASCADE_ROUTER=1"));
    CHECK(has_assignment(env, "STRATA_PLE_MALL_PREFETCH=1"));
    CHECK(has_assignment(env, "STRATA_SPEC_KV_COW_ROLLBACK=1"));
    CHECK(has_assignment(env, "STRATA_CASCADE_PREFIX_ATTN=1"));
    CHECK(has_assignment(env, "STRATA_PARALLEL_TREE_VERIFY=1"));
    CHECK(has_assignment(env, "STRATA_ZEN5_MALL_SHADOW_CACHE=1"));
    CHECK(has_assignment(env, "STRATA_HETERO_ZEROBUBBLE=0"));
    CHECK(has_assignment(env, "STRATA_SNAPKV_HEAVY_HITTER=0"));
    CHECK(has_assignment(env, "STRATA_ADAPTIVE_SOFTCAP_KV=0"));

    const std::string script = format_env_shell_exports(spec);
    CHECK(script.find("export STRATA_SOTA_PROFILE=rx7800xt_wave6_max\n") != std::string::npos);
    CHECK(script.find("export STRATA_SINK_SOFTCAP_ATTN=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_SPEC_CASCADE_ROUTER=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_PLE_MALL_PREFETCH=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_SPEC_KV_COW_ROLLBACK=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_CASCADE_PREFIX_ATTN=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_PARALLEL_TREE_VERIFY=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_ZEN5_MALL_SHADOW_CACHE=1\n") != std::string::npos);
}

void test_rx7800xt_1m_wave6_ultra_profile() {
    const SotaProfileSpec spec = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(spec.id == SotaProfileId::Rx7800Xt1MWave6Ultra);
    CHECK(spec.canonical_name == "rx7800xt_1m_wave6_ultra");
    CHECK(spec.display_name == "Rx7800Xt1MWave6Ultra");
    CHECK(!spec.requires_dual_gpu);
    CHECK(!spec.modules.any_dual_gpu_module_enabled());
    CHECK(spec.min_vram_mib == 16384u);
    CHECK(spec.min_ram_mib == 32768u);
    CHECK(spec.modules.enabled_count() == 11u);

    // Core 1M KV toggles
    CHECK(spec.modules.duo_turbo_quest);
    CHECK(spec.modules.gdn_hybrid_compactor);
    CHECK(spec.modules.deepseek_nsa);
    CHECK(spec.modules.shadowkv_quest);
    CHECK(spec.modules.flash_splitkv_planner);
    CHECK(spec.modules.chunked_prefill_sched);

    // Wave 5-6 ultra-long-context stack
    CHECK(spec.modules.snapkv_heavy_hitter);
    CHECK(spec.modules.adaptive_softcap_kv);
    CHECK(spec.modules.cascade_prefix_attn);
    CHECK(spec.modules.zen5_mall_shadow_cache);
    CHECK(spec.modules.sink_softcap_attn);

    // Non-enabled modules stay OFF
    CHECK(!spec.modules.hetero_zerobubble);
    CHECK(!spec.modules.parallel_tree_verify);
    CHECK(!spec.modules.spec_cascade_router);

    const auto env = to_env_assignments(spec);
    CHECK(has_assignment(env, "STRATA_SOTA_PROFILE=rx7800xt_1m_wave6_ultra"));
    CHECK(has_assignment(env, "STRATA_HC_Q8=0"));
    CHECK(has_assignment(env, "STRATA_KV_FP8=0"));
    CHECK(has_assignment(env, "STRATA_ZERO_SSD_PASS=1"));
    CHECK(has_assignment(env, "STRATA_GDN_LINEAR_ONLY=1"));

    // Core 1M KV env flags
    CHECK(has_assignment(env, "STRATA_DUO_TURBO_QUEST=1"));
    CHECK(has_assignment(env, "STRATA_GDN_HYBRID_COMPACTOR=1"));
    CHECK(has_assignment(env, "STRATA_DEEPSEEK_NSA=1"));
    CHECK(has_assignment(env, "STRATA_SHADOWKV_QUEST=1"));
    CHECK(has_assignment(env, "STRATA_FLASH_SPLITKV_PLANNER=1"));
    CHECK(has_assignment(env, "STRATA_CHUNKED_PREFILL_SCHED=1"));

    // Wave 5-6 ultra-long-context env flags
    CHECK(has_assignment(env, "STRATA_SNAPKV_HEAVY_HITTER=1"));
    CHECK(has_assignment(env, "STRATA_ADAPTIVE_SOFTCAP_KV=1"));
    CHECK(has_assignment(env, "STRATA_CASCADE_PREFIX_ATTN=1"));
    CHECK(has_assignment(env, "STRATA_ZEN5_MALL_SHADOW_CACHE=1"));
    CHECK(has_assignment(env, "STRATA_SINK_SOFTCAP_ATTN=1"));
    CHECK(has_assignment(env, "STRATA_HETERO_ZEROBUBBLE=0"));
    CHECK(has_assignment(env, "STRATA_PARALLEL_TREE_VERIFY=0"));

    const std::string script = format_env_shell_exports(spec);
    CHECK(script.find("export STRATA_SOTA_PROFILE=rx7800xt_1m_wave6_ultra\n") !=
          std::string::npos);
    CHECK(script.find("export STRATA_SNAPKV_HEAVY_HITTER=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_ADAPTIVE_SOFTCAP_KV=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_CASCADE_PREFIX_ATTN=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_ZEN5_MALL_SHADOW_CACHE=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_SINK_SOFTCAP_ATTN=1\n") != std::string::npos);
}

void test_validate_profile_invariants_rejects_violations() {
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
        bad.invariants.hc_q8_enabled = true;
        const auto res = validate_profile_invariants(bad);
        CHECK(!res.ok);
        CHECK(!res.violations.empty());
        // Defensive env generator still clamps STRATA_HC_Q8=0
        CHECK(has_assignment(to_env_assignments(bad), "STRATA_HC_Q8=0"));
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
        bad.invariants.kv_fp8_enabled = true;
        CHECK(!validate_profile_invariants(bad).ok);
        CHECK(has_assignment(to_env_assignments(bad), "STRATA_KV_FP8=0"));
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MContext);
        bad.invariants.zero_ssd_pass_enforced = false;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MContext);
        bad.invariants.gdn_linear_only_enforced = false;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::BaselineOff);
        bad.modules.overlap_scheduler = true;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
        bad.modules = SotaProfileModuleFlags{};
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
        bad.modules.hetero_zerobubble = true;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::DualGpuDreamTeam28G);
        bad.min_vram_mib = 16384u;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLoraBoost);
        bad.canonical_name = "baseline_off";
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        // Non-canonical alias in canonical_name must be rejected even if it parses to spec.id.
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency);
        bad.canonical_name = "rx7800xt-low-latency";
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::BaselineOff);
        bad.canonical_name = "off";
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtWave6Max);
        bad.invariants.hc_q8_enabled = true;
        CHECK(!validate_profile_invariants(bad).ok);
        CHECK(has_assignment(to_env_assignments(bad), "STRATA_HC_Q8=0"));
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800XtWave6Max);
        bad.modules.hetero_zerobubble = true;
        CHECK(!validate_profile_invariants(bad).ok);
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MWave6Ultra);
        bad.invariants.kv_fp8_enabled = true;
        CHECK(!validate_profile_invariants(bad).ok);
        CHECK(has_assignment(to_env_assignments(bad), "STRATA_KV_FP8=0"));
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MWave6Ultra);
        bad.invariants.zero_ssd_pass_enforced = false;
        CHECK(!validate_profile_invariants(bad).ok);
        CHECK(has_assignment(to_env_assignments(bad), "STRATA_ZERO_SSD_PASS=1"));
    }
    {
        SotaProfileSpec bad = get_sota_profile_spec(SotaProfileId::Rx7800Xt1MWave6Ultra);
        bad.canonical_name = "rx7800xt-1m-wave6-ultra";
        CHECK(!validate_profile_invariants(bad).ok);
    }
}

void test_shell_export_and_out_of_range_enum_fallback() {
    const auto spec = get_sota_profile_spec(SotaProfileId::DualGpuDreamTeam28G);
    const std::string script = format_env_shell_exports(spec);
    CHECK(script.find("export STRATA_SOTA_PROFILE=dual_gpu_dream_team_28g\n") != std::string::npos);
    CHECK(script.find("export STRATA_HC_Q8=0\n") != std::string::npos);
    CHECK(script.find("export STRATA_KV_FP8=0\n") != std::string::npos);
    CHECK(script.find("export STRATA_HETERO_ZEROBUBBLE=1\n") != std::string::npos);
    CHECK(script.find("export STRATA_THERMAL_SUSTAIN_GOV=1\n") != std::string::npos);

    const auto invalid_id = static_cast<SotaProfileId>(99u);
    CHECK(sota_profile_name(invalid_id) == "baseline_off");
    const auto fallback = get_sota_profile_spec(invalid_id);
    CHECK(fallback.id == SotaProfileId::BaselineOff);
    CHECK(fallback.modules.enabled_count() == 0u);
    CHECK(validate_profile_invariants(fallback).ok);
}

}  // namespace

int main() {
    run_test("all_eight_profiles_parse_and_roundtrip", test_all_eight_profiles_parse_and_roundtrip);
    run_test("unknown_and_empty_profile_names_fallback",
             test_unknown_and_empty_profile_names_fallback);
    run_test("dynamic_env_reading_no_caching", test_dynamic_env_reading_no_caching);
    run_test("every_profile_upholds_hard_invariants", test_every_profile_upholds_hard_invariants);
    run_test("baseline_off_enables_zero_modules", test_baseline_off_enables_zero_modules);
    run_test("rx7800xt_low_latency_profile", test_rx7800xt_low_latency_profile);
    run_test("rx7800xt_1m_context_profile", test_rx7800xt_1m_context_profile);
    run_test("rx7800xt_lora_boost_profile", test_rx7800xt_lora_boost_profile);
    run_test("dual_gpu_dream_team_28g_profile", test_dual_gpu_dream_team_28g_profile);
    run_test("agentic_tool_call_json_profile", test_agentic_tool_call_json_profile);
    run_test("rx7800xt_wave6_max_profile", test_rx7800xt_wave6_max_profile);
    run_test("rx7800xt_1m_wave6_ultra_profile", test_rx7800xt_1m_wave6_ultra_profile);
    run_test("validate_profile_invariants_rejects_violations",
             test_validate_profile_invariants_rejects_violations);
    run_test("shell_export_and_out_of_range_enum_fallback",
             test_shell_export_and_out_of_range_enum_fallback);
    run_test("pack26_fail_closed_safety_env_guards", []() {
        set_env_var("STRATA_SOTA_PROFILE", "Rx7800XtWave6Max");
        CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtWave6Max);

        const char* zero_vars[] = {"STRATA_KV_FP8", "STRATA_HC_Q8",
                                   "STRATA_ALLOW_SSD_KV_SPILL", "STRATA_GDN_QUANT_UNSAFE"};
        for (const char* v : zero_vars) {
            set_env_var(v, "1");
            CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);
            set_env_var(v, "0");
            CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtWave6Max);
            set_env_var(v, nullptr);
        }
        const char* one_vars[] = {"STRATA_ZERO_SSD_PASS", "STRATA_GDN_LINEAR_ONLY"};
        for (const char* v : one_vars) {
            set_env_var(v, "0");
            CHECK(active_sota_profile_from_env() == SotaProfileId::BaselineOff);
            set_env_var(v, "1");
            CHECK(active_sota_profile_from_env() == SotaProfileId::Rx7800XtWave6Max);
            set_env_var(v, nullptr);
        }
        set_env_var("STRATA_SOTA_PROFILE", nullptr);
    });

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
