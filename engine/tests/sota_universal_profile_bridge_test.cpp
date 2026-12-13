// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_universal_profile_bridge_test.cpp
//
// Unit tests for the 100% Model-Agnostic Universal Profile Bridge (Pack 26 Lane 9).

// Include sota_profile_presets.hpp alongside sota_universal_profile_bridge.hpp
// to verify zero ODR collisions in namespace strata::core.
#include "strata/core/sota_profile_presets.hpp"
#include "strata/core/sota_universal_profile_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_run = 0;
int g_tests_failed = 0;

void check(bool cond, const char* expr, int line) {
    ++g_tests_run;
    if (!cond) {
        ++g_tests_failed;
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    if (value == nullptr) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, value);
    }
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedCleanEnv {
    static constexpr std::array<const char*, 6> kKeys = {
        "STRATA_SOTA_UNIVERSAL_PROFILE",
        "STRATA_HC_Q8",
        "STRATA_KV_FP8",
        "STRATA_ZERO_SSD_PASS",
        "STRATA_GDN_LINEAR_ONLY",
        "STRATA_ALLOW_SSD_KV_SPILL",
    };

    ScopedCleanEnv() { clear_all(); }
    ~ScopedCleanEnv() { clear_all(); }

    static void clear_all() {
        for (const char* k : kKeys) {
            set_env(k, nullptr);
        }
    }
};

bool has_violation_code(const UniversalProfileValidationResult& res,
                        UniversalProfileViolationCode code) {
    return std::find(res.codes.begin(), res.codes.end(), code) != res.codes.end();
}

void test_static_metadata_and_zero_model_specific_flags() {
    static_assert(universal_profile_verify_static_metadata());
    CHECK(universal_profile_verify_static_metadata());
    CHECK(kUniversalProfileCount == 3u);
    CHECK(kUniversalProfileTotalModules == 17u);
    CHECK(kUniversalProfileFastModuleCount == 14u);
    CHECK(kUniversalProfileLongCtxModuleCount == 8u);

    // Every catalog item must be 100% model-agnostic and free of forbidden tags.
    for (const auto& entry : kUniversalProfileModuleCatalog) {
        CHECK(entry.model_agnostic);
        CHECK(!entry.requires_moe);
        CHECK(!entry.requires_gdn);
        CHECK(!entry.requires_mla);
        CHECK(!entry.requires_softcap);
        CHECK(!universal_profile_contains_forbidden_model_tag(entry.env_var));
        CHECK(universal_profile_is_known_agnostic_env(entry.env_var));
    }

    // Verify forbidden model-specific flags are recognized as forbidden and NOT in catalog.
    constexpr std::array<std::string_view, 10> kModelSpecificFlags = {
        "STRATA_PREGATED_MOE_SCHED",
        "STRATA_MALLPIN_SPEC_MOE",
        "STRATA_GDN_HYBRID_COMPACTOR",
        "STRATA_DEEPSEEK_NSA",
        "STRATA_SINK_SOFTCAP_ATTN",
        "STRATA_ADAPTIVE_SOFTCAP_KV",
        "STRATA_EAGLE3_DYNAMIC_TREE",
        "STRATA_PLE_MALL_PREFETCH",
        "STRATA_MALL_KV_LORA_FUSER",
        "STRATA_ROPE_AWARE_KV_QUANT",
    };
    for (const std::string_view flag : kModelSpecificFlags) {
        CHECK(universal_profile_contains_forbidden_model_tag(flag));
        CHECK(!universal_profile_is_known_agnostic_env(flag));
    }
}

void test_baseline_off_spec() {
    const auto spec = universal_profile_get_spec(UniversalProfileId::BaselineOff);
    CHECK(spec.id == UniversalProfileId::BaselineOff);
    CHECK(spec.canonical_name == "baseline_off");
    CHECK(spec.display_name == "BaselineOff");
    CHECK(spec.strictly_model_agnostic);
    CHECK(spec.invariants.is_safe());
    CHECK(spec.modules.enabled_count() == 0u);

    const auto enabled_pairs = universal_profile_to_enabled_env_pairs(spec);
    CHECK(enabled_pairs.empty());

    const auto val = universal_profile_validate_spec(spec);
    CHECK(val.ok);
    CHECK(val.violations.empty());
}

void test_universal_fast_exact_modules() {
    const auto spec = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    CHECK(spec.id == UniversalProfileId::UniversalFast);
    CHECK(spec.canonical_name == "universal_fast");
    CHECK(spec.display_name == "UniversalFast");
    CHECK(spec.strictly_model_agnostic);
    CHECK(spec.invariants.is_safe());
    CHECK(spec.modules.enabled_count() == 14u);

    const std::set<std::string_view> expected_fast = {
        "STRATA_RADIX_PREFIX_CACHE",
        "STRATA_PAGED_KV_MANAGER",
        "STRATA_CHUNKED_PREFILL_SCHED",
        "STRATA_OVERLAP_SCHEDULER",
        "STRATA_ITER_BATCH_SCHED",
        "STRATA_CASCADE_PREFIX_ATTN",
        "STRATA_UNIFIED_MAX_FLATGEMM",
        "STRATA_HIP_GRAPH_BUCKET",
        "STRATA_ZERO_COPY_PINNED_STREAM",
        "STRATA_ADAPTIVE_ATTN_AUTOTUNE",
        "STRATA_DRAFTLESS_UNIVERSAL_SPEC",
        "STRATA_RETRIEVAL_SUFFIX_DRAFT",
        "STRATA_SPEC_KV_COW_ROLLBACK",
        "STRATA_THERMAL_SUSTAIN_GOV",
    };

    const auto enabled_pairs = universal_profile_to_enabled_env_pairs(spec);
    CHECK(enabled_pairs.size() == expected_fast.size());

    std::set<std::string_view> actual_fast;
    for (const auto& [k, v] : enabled_pairs) {
        CHECK(v == "1");
        CHECK(!universal_profile_contains_forbidden_model_tag(k));
        actual_fast.insert(k);
    }
    CHECK(actual_fast == expected_fast);

    // LongCtx-only modules must remain OFF in UniversalFast.
    CHECK(!spec.modules.snapkv_heavy_hitter);
    CHECK(!spec.modules.multiturn_ram_kv_vault);
    CHECK(!spec.modules.flash_splitkv_planner);

    const auto val = universal_profile_validate_spec(spec);
    CHECK(val.ok);
}

void test_universal_long_ctx_exact_modules() {
    const auto spec = universal_profile_get_spec(UniversalProfileId::UniversalLongCtx);
    CHECK(spec.id == UniversalProfileId::UniversalLongCtx);
    CHECK(spec.canonical_name == "universal_long_ctx");
    CHECK(spec.display_name == "UniversalLongCtx");
    CHECK(spec.strictly_model_agnostic);
    CHECK(spec.invariants.is_safe());
    CHECK(spec.modules.enabled_count() == 8u);

    const std::set<std::string_view> expected_long_ctx = {
        "STRATA_SNAPKV_HEAVY_HITTER",
        "STRATA_MULTITURN_RAM_KV_VAULT",
        "STRATA_CASCADE_PREFIX_ATTN",
        "STRATA_PAGED_KV_MANAGER",
        "STRATA_FLASH_SPLITKV_PLANNER",
        "STRATA_ADAPTIVE_ATTN_AUTOTUNE",
        "STRATA_ZERO_COPY_PINNED_STREAM",
        "STRATA_THERMAL_SUSTAIN_GOV",
    };

    const auto enabled_pairs = universal_profile_to_enabled_env_pairs(spec);
    CHECK(enabled_pairs.size() == expected_long_ctx.size());

    std::set<std::string_view> actual_long_ctx;
    for (const auto& [k, v] : enabled_pairs) {
        CHECK(v == "1");
        CHECK(!universal_profile_contains_forbidden_model_tag(k));
        actual_long_ctx.insert(k);
    }
    CHECK(actual_long_ctx == expected_long_ctx);

    // Fast-only modules must remain OFF in UniversalLongCtx.
    CHECK(!spec.modules.radix_prefix_cache);
    CHECK(!spec.modules.chunked_prefill_sched);
    CHECK(!spec.modules.overlap_scheduler);
    CHECK(!spec.modules.iter_batch_sched);
    CHECK(!spec.modules.unified_max_flatgemm);
    CHECK(!spec.modules.hip_graph_bucket);
    CHECK(!spec.modules.draftless_universal_spec);
    CHECK(!spec.modules.retrieval_suffix_draft);
    CHECK(!spec.modules.spec_kv_cow_rollback);

    const auto val = universal_profile_validate_spec(spec);
    CHECK(val.ok);
}

void test_name_parsing_and_round_trip() {
    for (const UniversalProfileId id : universal_profile_all_ids()) {
        const auto name = universal_profile_name(id);
        const auto display = universal_profile_display_name(id);
        CHECK(universal_profile_try_parse_name(name) == id);
        CHECK(universal_profile_try_parse_name(display) == id);
    }

    CHECK(universal_profile_try_parse_name("  universal-fast  ") ==
          UniversalProfileId::UniversalFast);
    CHECK(universal_profile_try_parse_name("UNIVERSAL_LONG_CTX") ==
          UniversalProfileId::UniversalLongCtx);
    CHECK(universal_profile_try_parse_name("baseline-off") == UniversalProfileId::BaselineOff);
    CHECK(!universal_profile_try_parse_name("").has_value());
    CHECK(!universal_profile_try_parse_name("   ").has_value());
    CHECK(!universal_profile_try_parse_name("rx7800xt_wave6_max").has_value());
    CHECK(!universal_profile_try_parse_name("unknown_profile").has_value());
}

void test_dynamic_env_reading_never_cached() {
    ScopedCleanEnv guard;

    // 1. Unset -> BaselineOff
    CHECK(universal_profile_active_from_env() == UniversalProfileId::BaselineOff);
    CHECK(universal_profile_active_spec_from_env().modules.enabled_count() == 0u);
    CHECK(!universal_profile_is_module_enabled_from_env("STRATA_RADIX_PREFIX_CACHE"));

    // 2. Switch dynamically to universal_fast
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");
    CHECK(universal_profile_active_from_env() == UniversalProfileId::UniversalFast);
    CHECK(universal_profile_active_spec_from_env().modules.enabled_count() == 14u);
    CHECK(universal_profile_is_module_enabled_from_env("STRATA_RADIX_PREFIX_CACHE"));
    CHECK(universal_profile_is_module_enabled_from_env("STRATA_DRAFTLESS_UNIVERSAL_SPEC"));
    CHECK(!universal_profile_is_module_enabled_from_env("STRATA_SNAPKV_HEAVY_HITTER"));

    // 3. Switch dynamically to universal_long_ctx
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_long_ctx");
    CHECK(universal_profile_active_from_env() == UniversalProfileId::UniversalLongCtx);
    CHECK(universal_profile_active_spec_from_env().modules.enabled_count() == 8u);
    CHECK(universal_profile_is_module_enabled_from_env("STRATA_SNAPKV_HEAVY_HITTER"));
    CHECK(universal_profile_is_module_enabled_from_env("STRATA_MULTITURN_RAM_KV_VAULT"));
    CHECK(!universal_profile_is_module_enabled_from_env("STRATA_RADIX_PREFIX_CACHE"));

    // 4. Unknown value falls back to BaselineOff
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "not_a_real_profile");
    const auto unknown_res = universal_profile_resolve_from_env();
    CHECK(!unknown_res.recognized_profile_name);
    CHECK(!unknown_res.fail_closed_triggered);
    CHECK(unknown_res.effective_id == UniversalProfileId::BaselineOff);
    CHECK(unknown_res.spec.modules.enabled_count() == 0u);

    // 5. Switch back to universal_fast to prove no sticky caching
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "UniversalFast");
    CHECK(universal_profile_active_from_env() == UniversalProfileId::UniversalFast);
}

void test_fail_closed_invariants() {
    ScopedCleanEnv guard;

    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");
    CHECK(universal_profile_active_from_env() == UniversalProfileId::UniversalFast);

    // Explicit safe invariant env values must pass.
    set_env("STRATA_HC_Q8", "0");
    set_env("STRATA_KV_FP8", "0");
    set_env("STRATA_ZERO_SSD_PASS", "1");
    set_env("STRATA_GDN_LINEAR_ONLY", "1");
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "0");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(res.validation.ok);
        CHECK(!res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::UniversalFast);
        CHECK(res.spec.modules.enabled_count() == 14u);
    }

    // 1. STRATA_HC_Q8=1 -> fail closed
    set_env("STRATA_HC_Q8", "1");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(res.spec.modules.enabled_count() == 0u);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::HcQ8Forbidden));
        CHECK(!universal_profile_is_module_enabled_from_env("STRATA_RADIX_PREFIX_CACHE"));
    }
    set_env("STRATA_HC_Q8", "0");

    // 2. STRATA_KV_FP8=1 -> fail closed
    set_env("STRATA_KV_FP8", "1");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::KvFp8Forbidden));
    }
    set_env("STRATA_KV_FP8", "0");

    // 3. STRATA_ZERO_SSD_PASS=0 -> fail closed
    set_env("STRATA_ZERO_SSD_PASS", "0");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(
            has_violation_code(res.validation, UniversalProfileViolationCode::ZeroSsdPassDisabled));
    }
    set_env("STRATA_ZERO_SSD_PASS", "1");

    // 4. STRATA_GDN_LINEAR_ONLY=0 -> fail closed
    set_env("STRATA_GDN_LINEAR_ONLY", "0");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(has_violation_code(res.validation,
                                 UniversalProfileViolationCode::GdnLinearOnlyDisabled));
    }
    set_env("STRATA_GDN_LINEAR_ONLY", "1");

    // 5. STRATA_ALLOW_SSD_KV_SPILL=1 -> fail closed (also test on UniversalLongCtx)
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_long_ctx");
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "1");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.requested_id == UniversalProfileId::UniversalLongCtx);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(res.spec.modules.enabled_count() == 0u);
        CHECK(
            has_violation_code(res.validation, UniversalProfileViolationCode::SsdKvSpillForbidden));
        CHECK(!universal_profile_is_module_enabled_from_env("STRATA_SNAPKV_HEAVY_HITTER"));
    }

    // 6. Clearing STRATA_ALLOW_SSD_KV_SPILL recovers UniversalLongCtx immediately
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "0");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(res.validation.ok);
        CHECK(!res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::UniversalLongCtx);
        CHECK(res.spec.modules.enabled_count() == 8u);
        CHECK(universal_profile_is_module_enabled_from_env("STRATA_SNAPKV_HEAVY_HITTER"));
    }
}

void test_spec_validation_catches_corrupted_specs() {
    auto bad_hc = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    bad_hc.invariants.hc_q8_enabled = true;
    const auto r1 = universal_profile_validate_spec(bad_hc);
    CHECK(!r1.ok);
    CHECK(has_violation_code(r1, UniversalProfileViolationCode::HcQ8Forbidden));

    auto bad_ssd = universal_profile_get_spec(UniversalProfileId::UniversalLongCtx);
    bad_ssd.invariants.ssd_kv_spill_allowed = true;
    const auto r2 = universal_profile_validate_spec(bad_ssd);
    CHECK(!r2.ok);
    CHECK(has_violation_code(r2, UniversalProfileViolationCode::SsdKvSpillForbidden));

    auto bad_baseline = universal_profile_get_spec(UniversalProfileId::BaselineOff);
    bad_baseline.modules.paged_kv_manager = true;
    const auto r3 = universal_profile_validate_spec(bad_baseline);
    CHECK(!r3.ok);
    CHECK(has_violation_code(r3, UniversalProfileViolationCode::BaselineMustHaveZeroModules));

    auto bad_agnostic = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    bad_agnostic.strictly_model_agnostic = false;
    const auto r4 = universal_profile_validate_spec(bad_agnostic);
    CHECK(!r4.ok);
    CHECK(has_violation_code(r4, UniversalProfileViolationCode::ModelSpecificFlagDetected));
}

void test_env_export_and_shell_formatting() {
    const auto fast_spec = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    const auto pairs = universal_profile_to_env_pairs(fast_spec);
    CHECK(pairs.size() == 6u + kUniversalProfileTotalModules);

    // First 6 entries are always profile selector + 5 hard safety invariants.
    CHECK(pairs[0].first == "STRATA_SOTA_UNIVERSAL_PROFILE" && pairs[0].second == "universal_fast");
    CHECK(pairs[1].first == "STRATA_HC_Q8" && pairs[1].second == "0");
    CHECK(pairs[2].first == "STRATA_KV_FP8" && pairs[2].second == "0");
    CHECK(pairs[3].first == "STRATA_ZERO_SSD_PASS" && pairs[3].second == "1");
    CHECK(pairs[4].first == "STRATA_GDN_LINEAR_ONLY" && pairs[4].second == "1");
    CHECK(pairs[5].first == "STRATA_ALLOW_SSD_KV_SPILL" && pairs[5].second == "0");

    // Verify all 17 module pairs contain zero forbidden model-specific tags.
    std::size_t ones = 0u;
    for (std::size_t i = 6u; i < pairs.size(); ++i) {
        CHECK(!universal_profile_contains_forbidden_model_tag(pairs[i].first));
        if (pairs[i].second == "1") {
            ++ones;
        }
    }
    CHECK(ones == 14u);

    const std::string shell = universal_profile_format_shell_exports(fast_spec);
    CHECK(shell.find("export STRATA_SOTA_UNIVERSAL_PROFILE=universal_fast\n") != std::string::npos);
    CHECK(shell.find("export STRATA_HC_Q8=0\n") != std::string::npos);
    CHECK(shell.find("export STRATA_KV_FP8=0\n") != std::string::npos);
    CHECK(shell.find("export STRATA_ZERO_SSD_PASS=1\n") != std::string::npos);
    CHECK(shell.find("export STRATA_GDN_LINEAR_ONLY=1\n") != std::string::npos);
    CHECK(shell.find("export STRATA_ALLOW_SSD_KV_SPILL=0\n") != std::string::npos);
    CHECK(shell.find("export STRATA_UNIFIED_MAX_FLATGEMM=1\n") != std::string::npos);
    CHECK(shell.find("export STRATA_SNAPKV_HEAVY_HITTER=0\n") != std::string::npos);
}

void test_odr_coexistence_with_sota_profile_presets() {
    // Both SotaProfileSpec and UniversalProfileSpec live cleanly in strata::core.
    const SotaProfileSpec preset = get_sota_profile_spec(SotaProfileId::BaselineOff);
    const UniversalProfileSpec univ = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    CHECK(preset.id == SotaProfileId::BaselineOff);
    CHECK(univ.id == UniversalProfileId::UniversalFast);
    CHECK(kSotaProfileEnvVar == "STRATA_SOTA_PROFILE");
    CHECK(kUniversalProfileEnvVar == "STRATA_SOTA_UNIVERSAL_PROFILE");
}

void test_adversarial_env_bypass_icase_and_corrupted_export_regressions() {
    ScopedCleanEnv guard;
    set_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");

    // 1. Punctuation-only / malformed invariant values must fail closed (never treated as empty/0).
    set_env("STRATA_ZERO_SSD_PASS", "---");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(res.effective_id == UniversalProfileId::BaselineOff);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::ZeroSsdPassDisabled));
    }
    set_env("STRATA_ZERO_SSD_PASS", "1");

    set_env("STRATA_GDN_LINEAR_ONLY", "___");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::GdnLinearOnlyDisabled));
    }
    set_env("STRATA_GDN_LINEAR_ONLY", "1");

    set_env("STRATA_HC_Q8", "0-");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::HcQ8Forbidden));
    }
    set_env("STRATA_HC_Q8", "0");

    set_env("STRATA_KV_FP8", "_0_");
    {
        const auto res = universal_profile_resolve_from_env();
        CHECK(!res.validation.ok);
        CHECK(res.fail_closed_triggered);
        CHECK(has_violation_code(res.validation, UniversalProfileViolationCode::KvFp8Forbidden));
    }
    set_env("STRATA_KV_FP8", "0");

    // 2. Case-insensitive forbidden model-specific tag detection.
    CHECK(universal_profile_contains_forbidden_model_tag("strata_pregated_moe_sched"));
    CHECK(universal_profile_contains_forbidden_model_tag("Strata_Gdn_Hybrid_Compactor"));
    CHECK(universal_profile_contains_forbidden_model_tag("strata_deepseek_nsa"));

    // 3. Corrupted / out-of-range spec fails closed during env export.
    auto bad_enum = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    bad_enum.id = static_cast<UniversalProfileId>(99u);
    CHECK(universal_profile_to_enabled_env_pairs(bad_enum).empty());
    const auto bad_pairs = universal_profile_to_env_pairs(bad_enum);
    CHECK(bad_pairs[0].second == "baseline_off");
    for (std::size_t i = 6u; i < bad_pairs.size(); ++i) {
        CHECK(bad_pairs[i].second == "0");
    }

    auto bad_inv = universal_profile_get_spec(UniversalProfileId::UniversalFast);
    bad_inv.invariants.kv_fp8_enabled = true;
    CHECK(universal_profile_to_enabled_env_pairs(bad_inv).empty());
    const auto bad_inv_pairs = universal_profile_to_env_pairs(bad_inv);
    CHECK(bad_inv_pairs[0].second == "baseline_off");
    for (std::size_t i = 6u; i < bad_inv_pairs.size(); ++i) {
        CHECK(bad_inv_pairs[i].second == "0");
    }
}

}  // namespace

int main() {
    test_static_metadata_and_zero_model_specific_flags();
    test_baseline_off_spec();
    test_universal_fast_exact_modules();
    test_universal_long_ctx_exact_modules();
    test_name_parsing_and_round_trip();
    test_dynamic_env_reading_never_cached();
    test_fail_closed_invariants();
    test_spec_validation_catches_corrupted_specs();
    test_env_export_and_shell_formatting();
    test_odr_coexistence_with_sota_profile_presets();
    test_adversarial_env_bypass_icase_and_corrupted_export_regressions();

    if (g_tests_failed != 0) {
        std::cerr << "sota_universal_profile_bridge_test FAILED: " << g_tests_failed << " / "
                  << g_tests_run << " checks failed.\n";
        return 1;
    }
    std::cout << "sota_universal_profile_bridge_test PASSED (" << g_tests_run
              << " checks passed, 0 failed).\n";
    return 0;
}
