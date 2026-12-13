// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/arch_defaults_universal_profile_test.cpp
//
// Standalone unit test for Pack 27 Lane 6:
// Wiring strata::core::sota_universal_profile_bridge.hpp (STRATA_SOTA_UNIVERSAL_PROFILE)
// directly into engine/src/core/arch_defaults.cpp.

#include "strata/core/arch_defaults.hpp"
#include "strata/core/sota_profile_presets.hpp"
#include "strata/core/sota_universal_profile_bridge.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

bool env_eq(const char* k, const char* want) {
    const char* v = std::getenv(k);
    return v != nullptr && std::strcmp(v, want) == 0;
}

bool env_unset(const char* k) {
    const char* v = std::getenv(k);
    return v == nullptr;
}

void clear_all_profile_env() {
    using namespace strata::core;
    const auto sota_pairs = to_env_pairs(get_sota_profile_spec(SotaProfileId::BaselineOff));
    for (const auto& kv : sota_pairs) {
        unset_env(std::string(kv.first).c_str());
    }
    const auto univ_pairs =
        universal_profile_to_env_pairs(universal_profile_get_spec(UniversalProfileId::BaselineOff));
    for (const auto& kv : univ_pairs) {
        unset_env(std::string(kv.first).c_str());
    }
    unset_env("STRATA_SOTA_PROFILE");
    unset_env("STRATA_SOTA_UNIVERSAL_PROFILE");
    unset_env("STRATA_ALLOW_SSD_KV_SPILL");
    unset_env("STRATA_GDN_QUANT_UNSAFE");
    unset_env("STRATA_DRIVE_TEMP");
    unset_env("STRATA_GFX11_DEFAULTS");
    unset_env("STRATA_GFX11_WMMA_DEFAULTS");
    unset_env("STRATA_AMD_COMMUNITY_TUNING");
}

void test_default_off_noop() {
    using namespace strata::core;
    const auto all_univ_pairs =
        universal_profile_to_env_pairs(universal_profile_get_spec(UniversalProfileId::BaselineOff));

    const char* noop_inputs[] = {
        nullptr, "", "   ", "baseline_off", "BaselineOff", "off", "0", "unknown_universal_profile",
    };

    for (const char* raw : noop_inputs) {
        clear_all_profile_env();
        put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
        if (raw != nullptr) {
            put_env("STRATA_SOTA_UNIVERSAL_PROFILE", raw);
        }
        const auto set = apply_arch_defaults("gfx1030", false);
        CHECK(set.empty());
        for (const auto& kv : all_univ_pairs) {
            if (kv.first == kUniversalProfileEnvVar) continue;
            CHECK(env_unset(std::string(kv.first).c_str()));
        }
    }
}

void test_universal_fast_activation() {
    using namespace strata::core;
    clear_all_profile_env();
    put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");

    const UniversalProfileSpec fast_spec =
        universal_profile_get_spec(UniversalProfileId::UniversalFast);
    const auto expected_pairs = universal_profile_to_env_pairs(fast_spec);

    const auto set = apply_arch_defaults("gfx1030", false);
    // Excludes STRATA_SOTA_UNIVERSAL_PROFILE itself (already set by caller).
    CHECK(set.size() == expected_pairs.size() - 1u);

    // 5 hard safety invariants locked cleanly
    CHECK(env_eq("STRATA_HC_Q8", "0"));
    CHECK(env_eq("STRATA_KV_FP8", "0"));
    CHECK(env_eq("STRATA_ZERO_SSD_PASS", "1"));
    CHECK(env_eq("STRATA_GDN_LINEAR_ONLY", "1"));
    CHECK(env_eq("STRATA_ALLOW_SSD_KV_SPILL", "0"));

    // All 14 UniversalFast modules enabled, 3 LongCtx-only modules explicitly "0"
    for (const auto& entry : kUniversalProfileModuleCatalog) {
        const std::string key(entry.env_var);
        CHECK(env_eq(key.c_str(), entry.in_universal_fast ? "1" : "0"));
    }

    // Zero model-specific flags touched
    CHECK(env_unset("STRATA_PREGATED_MOE_SCHED"));
    CHECK(env_unset("STRATA_EAGLE3_DYNAMIC_TREE"));
    CHECK(env_unset("STRATA_DEEPSEEK_NSA"));
    CHECK(env_unset("STRATA_GDN_HYBRID_COMPACTOR"));
    CHECK(env_unset("STRATA_SINK_SOFTCAP_ATTN"));

    // Idempotent on second call
    CHECK(apply_arch_defaults("gfx1030", false).empty());
}

void test_universal_long_ctx_activation() {
    using namespace strata::core;
    clear_all_profile_env();
    put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_long_ctx");

    const UniversalProfileSpec long_spec =
        universal_profile_get_spec(UniversalProfileId::UniversalLongCtx);
    const auto expected_pairs = universal_profile_to_env_pairs(long_spec);

    const auto set = apply_arch_defaults("gfx1030", false);
    CHECK(set.size() == expected_pairs.size() - 1u);

    // 5 hard safety invariants locked cleanly
    CHECK(env_eq("STRATA_HC_Q8", "0"));
    CHECK(env_eq("STRATA_KV_FP8", "0"));
    CHECK(env_eq("STRATA_ZERO_SSD_PASS", "1"));
    CHECK(env_eq("STRATA_GDN_LINEAR_ONLY", "1"));
    CHECK(env_eq("STRATA_ALLOW_SSD_KV_SPILL", "0"));

    // Exact 8 UniversalLongCtx modules enabled, other 9 disabled
    for (const auto& entry : kUniversalProfileModuleCatalog) {
        const std::string key(entry.env_var);
        CHECK(env_eq(key.c_str(), entry.in_universal_long_ctx ? "1" : "0"));
    }
    CHECK(env_eq("STRATA_SNAPKV_HEAVY_HITTER", "1"));
    CHECK(env_eq("STRATA_MULTITURN_RAM_KV_VAULT", "1"));
    CHECK(env_eq("STRATA_FLASH_SPLITKV_PLANNER", "1"));
    CHECK(env_eq("STRATA_RADIX_PREFIX_CACHE", "0"));

    // Idempotent on second call
    CHECK(apply_arch_defaults("gfx1030", false).empty());
}

void test_explicit_user_override_preservation() {
    using namespace strata::core;
    clear_all_profile_env();
    put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");
    put_env("STRATA_RADIX_PREFIX_CACHE", "0");    // override an enabled flag to 0
    put_env("STRATA_THERMAL_SUSTAIN_GOV", "0");   // override an enabled flag to 0
    put_env("STRATA_SNAPKV_HEAVY_HITTER", "1");   // override a disabled flag to 1

    const auto expected_pairs = universal_profile_to_env_pairs(
        universal_profile_get_spec(UniversalProfileId::UniversalFast));
    const auto set = apply_arch_defaults("gfx1030", false);

    // Excludes STRATA_SOTA_UNIVERSAL_PROFILE + 3 explicit user overrides
    CHECK(set.size() == expected_pairs.size() - 4u);
    CHECK(env_eq("STRATA_RADIX_PREFIX_CACHE", "0"));
    CHECK(env_eq("STRATA_THERMAL_SUSTAIN_GOV", "0"));
    CHECK(env_eq("STRATA_SNAPKV_HEAVY_HITTER", "1"));
    CHECK(env_eq("STRATA_PAGED_KV_MANAGER", "1"));
    CHECK(env_eq("STRATA_UNIFIED_MAX_FLATGEMM", "1"));

    for (const auto& k : set) {
        CHECK(k != "STRATA_SOTA_UNIVERSAL_PROFILE");
        CHECK(k != "STRATA_RADIX_PREFIX_CACHE");
        CHECK(k != "STRATA_THERMAL_SUSTAIN_GOV");
        CHECK(k != "STRATA_SNAPKV_HEAVY_HITTER");
    }
}

void test_sota_profile_precedence() {
    using namespace strata::core;

    // 1. Active STRATA_SOTA_PROFILE wins over STRATA_SOTA_UNIVERSAL_PROFILE
    clear_all_profile_env();
    put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
    put_env("STRATA_SOTA_PROFILE", "Rx7800XtLowLatency");
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_long_ctx");

    const auto sota_pairs =
        to_env_pairs(get_sota_profile_spec(SotaProfileId::Rx7800XtLowLatency));
    const auto set = apply_arch_defaults("gfx1030", false);
    CHECK(set.size() == sota_pairs.size() - 1u);
    CHECK(env_eq("STRATA_MALLPIN_SPEC_MOE", "1"));
    CHECK(env_eq("STRATA_RDNA3_WMMA_PLANNER", "1"));
    // Universal-only modules not present in SOTA profile must remain unset
    CHECK(env_unset("STRATA_MULTITURN_RAM_KV_VAULT"));
    CHECK(env_unset("STRATA_DRAFTLESS_UNIVERSAL_SPEC"));
    CHECK(env_unset("STRATA_UNIFIED_MAX_FLATGEMM"));

    // 2. When STRATA_SOTA_PROFILE is explicitly off/baseline/empty, universal profile activates
    for (const char* inactive : {"", "off", "baseline", "baseline_off", "BaselineOff"}) {
        clear_all_profile_env();
        put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
        put_env("STRATA_SOTA_PROFILE", inactive);
        put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");

        const auto fast_pairs = universal_profile_to_env_pairs(
            universal_profile_get_spec(UniversalProfileId::UniversalFast));
        const auto univ_set = apply_arch_defaults("gfx1030", false);
        CHECK(univ_set.size() == fast_pairs.size() - 1u);
        CHECK(env_eq("STRATA_UNIFIED_MAX_FLATGEMM", "1"));
        CHECK(env_eq("STRATA_DRAFTLESS_UNIVERSAL_SPEC", "1"));
        CHECK(env_unset("STRATA_MALLPIN_SPEC_MOE"));
    }
}

void test_fail_closed_invariants() {
    using namespace strata::core;

    const std::pair<const char*, const char*> forbidden_cases[] = {
        {"STRATA_HC_Q8", "1"},
        {"STRATA_KV_FP8", "1"},
        {"STRATA_ZERO_SSD_PASS", "0"},
        {"STRATA_GDN_LINEAR_ONLY", "0"},
        {"STRATA_ALLOW_SSD_KV_SPILL", "1"},
        {"STRATA_DRIVE_TEMP", "/tmp/strata_swap"},
        {"STRATA_GDN_QUANT_UNSAFE", "1"},
    };

    for (const char* profile_name : {"universal_fast", "universal_long_ctx"}) {
        for (const auto& fc : forbidden_cases) {
            clear_all_profile_env();
            put_env("STRATA_AMD_COMMUNITY_TUNING", "0");
            put_env("STRATA_SOTA_UNIVERSAL_PROFILE", profile_name);
            put_env(fc.first, fc.second);

            const auto blocked = apply_arch_defaults("gfx1030", false);
            CHECK(blocked.empty());
            for (const auto& entry : kUniversalProfileModuleCatalog) {
                CHECK(env_unset(std::string(entry.env_var).c_str()));
            }
        }
    }
}

void test_cuda_and_gfx1101_paths() {
    using namespace strata::core;

    // CUDA path (gcn_arch == nullptr): universal profile activates cleanly without touching AMD-only paths
    clear_all_profile_env();
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_fast");
    const auto cuda_set = apply_arch_defaults(nullptr, false);
    const auto fast_pairs = universal_profile_to_env_pairs(
        universal_profile_get_spec(UniversalProfileId::UniversalFast));
    CHECK(cuda_set.size() == fast_pairs.size() - 1u);
    CHECK(env_eq("STRATA_PAGED_KV_MANAGER", "1"));
    CHECK(env_eq("STRATA_HC_Q8", "0"));

    // ROCm gfx1101 (RX 7800 XT) path: universal profile activates cleanly alongside gfx11 defaults
    clear_all_profile_env();
    put_env("STRATA_GFX11_DEFAULTS", "0");
    put_env("STRATA_SOTA_UNIVERSAL_PROFILE", "universal_long_ctx");
    const auto rx_set = apply_arch_defaults("gfx1101", false);
    const auto long_pairs = universal_profile_to_env_pairs(
        universal_profile_get_spec(UniversalProfileId::UniversalLongCtx));
    CHECK(rx_set.size() == long_pairs.size() - 1u);
    CHECK(env_eq("STRATA_SNAPKV_HEAVY_HITTER", "1"));
    CHECK(env_eq("STRATA_ALLOW_SSD_KV_SPILL", "0"));
}

}  // namespace

int main() {
    test_default_off_noop();
    test_universal_fast_activation();
    test_universal_long_ctx_activation();
    test_explicit_user_override_preservation();
    test_sota_profile_precedence();
    test_fail_closed_invariants();
    test_cuda_and_gfx1101_paths();

    clear_all_profile_env();
    if (g_fails != 0) {
        std::fprintf(stderr, "arch_defaults_universal_profile_test: %d FAIL(s)\n", g_fails);
        return 1;
    }
    std::printf("arch_defaults_universal_profile_test: PASS\n");
    return 0;
}
