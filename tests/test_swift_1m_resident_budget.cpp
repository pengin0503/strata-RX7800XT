// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_1m_resident_budget.cpp
// Standalone C++20 host unit test for engine/src/core/swift_1m_resident_planner.hpp.
// Build & run: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/core tests/test_swift_1m_resident_budget.cpp -o /tmp/test_swift_1m_resident_budget && /tmp/test_swift_1m_resident_budget

#include "swift_1m_resident_planner.hpp"

#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {

int g_fails = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);         \
            ++g_fails;                                                           \
        }                                                                        \
    } while (0)

bool has_env(const strata::core::swift1m::PlanResult& p,
             std::string_view key,
             std::string_view val) {
    for (const auto& kv : p.recommended_env) {
        if (kv.first == key && kv.second == val) return true;
    }
    return false;
}

}  // namespace

int main() {
    using namespace strata::core::swift1m;

    // 1. Compile-time constant sanity checks (Session 8 & 9 measured figures)
    static_assert(kDisplaySafeCapMiB == 15360);
    static_assert(kHeadlessSafeCapMiB == 15872);
    static_assert(kHeadlessBonusMiB == 512);
    static_assert(kTotalExpertSlots == 10240);
    static_assert(df2_head_tenths_mib(Df2HeadMode::M0_Q6K) == 1556);
    static_assert(df2_head_tenths_mib(Df2HeadMode::M1_K256) == 525);
    static_assert(df2_head_tenths_mib(Df2HeadMode::M2_248K) == 2);
    static_assert(df2_reclaimed_mib(Df2HeadMode::M0_Q6K) == 0);
    static_assert(df2_reclaimed_mib(Df2HeadMode::M1_K256) == 104);
    static_assert(df2_reclaimed_mib(Df2HeadMode::M2_248K) == 158);
    static_assert(!df2_head_fits_mall(Df2HeadMode::M0_Q6K));
    static_assert(df2_head_fits_mall(Df2HeadMode::M1_K256));
    static_assert(df2_head_fits_mall(Df2HeadMode::M2_248K));

    // 2. 1M all-resident (10,240/10,240) shortfall/surplus matrix
    {
        const auto d_m0 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx1M);
        const auto d_m1 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M1_K256, kCtx1M);
        const auto d_m2 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M2_248K, kCtx1M);
        const auto h_m0 = estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M0_Q6K, kCtx1M);
        const auto h_m1 = estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M1_K256, kCtx1M);
        const auto h_m2 = estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M2_248K, kCtx1M);

        CHECK(d_m0.all_resident_headroom_mib == -542);
        CHECK(!d_m0.all_resident_10240_fits);
        CHECK(d_m0.gtt_cliff_risk);

        CHECK(d_m1.all_resident_headroom_mib == -438);  // -542 + 104
        CHECK(!d_m1.all_resident_10240_fits);

        CHECK(d_m2.all_resident_headroom_mib == -384);  // -542 + 158
        CHECK(!d_m2.all_resident_10240_fits);

        CHECK(h_m0.all_resident_headroom_mib == -30);   // -542 + 512
        CHECK(!h_m0.all_resident_10240_fits);

        CHECK(h_m1.all_resident_headroom_mib == 74);    // -542 + 512 + 104
        CHECK(h_m1.all_resident_10240_fits);

        CHECK(h_m2.net_gain_vs_display_m0_mib == 670);  // 158 + 512
        CHECK(h_m2.all_resident_headroom_mib == 128);   // 670 - 542
        CHECK(h_m2.all_resident_10240_fits);
        CHECK(h_m2.fits_rdna3_mall);
    }

    // 3. 32K Display GTT eviction cliff guard (1,318 MiB cliff measured in Session 9)
    {
        const auto d32_m0 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx32K);
        const auto d32_m1 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M1_K256, kCtx32K);
        const auto d32_m2 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M2_248K, kCtx32K);

        CHECK(d32_m0.estimated_free_vram_mib == 1224);
        CHECK(d32_m0.gtt_cliff_risk);  // 1,224 < 1,318

        CHECK(d32_m1.estimated_free_vram_mib == 1328);  // exact Session 9 Agent Q4+BF16sel 32K Needle free VRAM
        CHECK(!d32_m1.gtt_cliff_risk);                  // 1,328 >= 1,318

        CHECK(d32_m2.estimated_free_vram_mib == 1382);  // 1,224 + 158
        CHECK(!d32_m2.gtt_cliff_risk);
    }

    // 4. Automatic mode selection across 32K / 256K / 512K / 1M
    {
        const auto p32d = build_plan(DisplayMode::Display15360, kCtx32K, WorkloadKind::DFlash2Spec);
        CHECK(p32d.selected_head_mode == Df2HeadMode::M1_K256);
        CHECK(!p32d.auto_selected_m2_for_long_ctx);
        CHECK(p32d.recommended_m1_for_display_cliff);
        CHECK(has_env(p32d, "STRATA_VRAM_CAP_MIB", "15360"));
        CHECK(has_env(p32d, "STRATA_DF2_HEAD_SCREEN_2BIT", "1"));
        CHECK(has_env(p32d, "STRATA_DF2_HEAD_SCREEN_K", "256"));
        CHECK(has_env(p32d, "STRATA_RDNA_KQ_FUSED", "1"));
        CHECK(has_env(p32d, "STRATA_GU_FUSED_N64", "1"));
        CHECK(has_env(p32d, "STRATA_ONE_TOKEN_COMMIT", "1"));
        CHECK(has_env(p32d, "STRATA_KV_FP8", "0"));
        CHECK(has_env(p32d, "STRATA_HC_Q8", "0"));
        CHECK(has_env(p32d, "STRATA_GDN_COMMIT_FACTORS", "0"));

        const auto p256d = build_plan(DisplayMode::Display15360, kCtx256K, WorkloadKind::DFlash2Spec);
        CHECK(p256d.selected_head_mode == Df2HeadMode::M1_K256);
        CHECK(!p256d.auto_selected_m2_for_long_ctx);

        const auto p512h = build_plan(DisplayMode::Headless15872, kCtx512K, WorkloadKind::DFlash2Spec);
        CHECK(p512h.selected_head_mode == Df2HeadMode::M2_248K);
        CHECK(p512h.auto_selected_m2_for_long_ctx);
        CHECK(has_env(p512h, "STRATA_VRAM_CAP_MIB", "15872"));
        CHECK(has_env(p512h, "STRATA_DF2_HEAD_SCREEN_2BIT", "2"));

        const auto p1mh = build_plan(DisplayMode::Headless15872, kCtx1M, WorkloadKind::DFlash2Spec);
        CHECK(p1mh.selected_head_mode == Df2HeadMode::M2_248K);
        CHECK(p1mh.auto_selected_m2_for_long_ctx);
        CHECK(p1mh.estimate.all_resident_10240_fits);
        CHECK(p1mh.estimate.all_resident_headroom_mib == 128);

        const auto p_t1 = build_plan(DisplayMode::Display15360, kCtx32K, WorkloadKind::PlainT1);
        CHECK(has_env(p_t1, "STRATA_PLE_FUSED_WAIT_COPY", "0"));
        CHECK(has_env(p_t1, "STRATA_GDN_COMMIT_FACTORS", "0"));
        CHECK(!has_env(p_t1, "STRATA_DF2_HEAD_SCREEN_2BIT", "1"));
    }

    // 5. Monotonic context headroom check across 32K -> 256K -> 512K -> 1M
    {
        const auto h32 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx32K).all_resident_headroom_mib;
        const auto h256 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx256K).all_resident_headroom_mib;
        const auto h512 = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx512K).all_resident_headroom_mib;
        const auto h1m = estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx1M).all_resident_headroom_mib;
        CHECK(h32 > h256 && h256 > h512 && h512 > h1m);
    }

    // 6. Hard invariant & Session 9 regression guards
    {
        EnvFlagsInput good{};
        CHECK(validate_runtime_flags(good, WorkloadKind::DFlash2Spec).ok);
        CHECK(validate_runtime_flags(good, WorkloadKind::PlainT1).ok);

        auto bad_kv = good; bad_kv.kv_fp8 = 1;
        CHECK(!validate_runtime_flags(bad_kv, WorkloadKind::DFlash2Spec).ok);

        auto bad_hc = good; bad_hc.hc_q8 = 1;
        CHECK(!validate_runtime_flags(bad_hc, WorkloadKind::DFlash2Spec).ok);

        auto bad_ssd = good; bad_ssd.allow_ssd_kv_spill = true;
        CHECK(!validate_runtime_flags(bad_ssd, WorkloadKind::DFlash2Spec).ok);

        auto bad_dt = good; bad_dt.drive_temp_set = true;
        CHECK(!validate_runtime_flags(bad_dt, WorkloadKind::DFlash2Spec).ok);

        auto bad_zssd = good; bad_zssd.zero_ssd_pass = 0;
        CHECK(!validate_runtime_flags(bad_zssd, WorkloadKind::DFlash2Spec).ok);

        auto bad_scr = good; bad_scr.max_scratch_bytes = 16;
        CHECK(!validate_runtime_flags(bad_scr, WorkloadKind::DFlash2Spec).ok);

        auto bad_gdn = good; bad_gdn.gdn_commit_factors = 1;
        CHECK(!validate_runtime_flags(bad_gdn, WorkloadKind::DFlash2Spec).ok);
        CHECK(!validate_runtime_flags(bad_gdn, WorkloadKind::PlainT1).ok);

        auto bad_ple = good; bad_ple.ple_fused_wait_copy = 1;
        CHECK(!validate_runtime_flags(bad_ple, WorkloadKind::PlainT1).ok);
        CHECK(validate_runtime_flags(bad_ple, WorkloadKind::DFlash2Spec).ok);
    }

    if (g_fails != 0) {
        std::fprintf(stderr, "test_swift_1m_resident_budget: %d FAILURES\n", g_fails);
        return 1;
    }

    std::printf("test_swift_1m_resident_budget: PASS (all checks green)\n");
    std::printf("  32K Display:  M0=%lld MiB (cliff=%d), M1_K256=%lld MiB (cliff=%d), M2_248K=%lld MiB\n",
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx32K).estimated_free_vram_mib),
                estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx32K).gtt_cliff_risk ? 1 : 0,
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M1_K256, kCtx32K).estimated_free_vram_mib),
                estimate_residency(DisplayMode::Display15360, Df2HeadMode::M1_K256, kCtx32K).gtt_cliff_risk ? 1 : 0,
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M2_248K, kCtx32K).estimated_free_vram_mib));
    std::printf("  1M  Display:  M0=%lld MiB, M1_K256=%lld MiB, M2_248K=%lld MiB\n",
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M0_Q6K, kCtx1M).all_resident_headroom_mib),
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M1_K256, kCtx1M).all_resident_headroom_mib),
                static_cast<long long>(estimate_residency(DisplayMode::Display15360, Df2HeadMode::M2_248K, kCtx1M).all_resident_headroom_mib));
    std::printf("  1M  Headless: M0=%lld MiB, M1_K256=%lld MiB, M2_248K=%lld MiB (+%lld MiB gain)\n",
                static_cast<long long>(estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M0_Q6K, kCtx1M).all_resident_headroom_mib),
                static_cast<long long>(estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M1_K256, kCtx1M).all_resident_headroom_mib),
                static_cast<long long>(estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M2_248K, kCtx1M).all_resident_headroom_mib),
                static_cast<long long>(estimate_residency(DisplayMode::Headless15872, Df2HeadMode::M2_248K, kCtx1M).net_gain_vs_display_m0_mib));
    return 0;
}
