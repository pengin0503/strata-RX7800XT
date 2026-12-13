// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/duo_turbo_quest_cascade_test.cpp
//
// Standalone C++20 unit tests for strata::core::duo_turbo_quest_cascade.hpp
// (Pack 21 Lane 8 — Duo-Turbo-Quest: Tri-Hybrid 1M-Context Adaptive KV Cascade).

#include "strata/core/duo_turbo_quest_cascade.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

void clear_test_envs() {
    unsetenv(kDuoTurboQuestEnvVar);
    unsetenv(kDuoTurboQuestFp8EnvVar);
}

void test_dynamic_env_toggle_and_fp8_override() {
    clear_test_envs();

    // Default OFF when unset.
    CHECK(!duo_turbo_quest_enabled());
    CHECK(duo_turbo_quest_fp8_env_clean());

    // Dynamic toggling without static-const caching.
    setenv(kDuoTurboQuestEnvVar, "1", 1);
    CHECK(duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "0", 1);
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "true", 1);
    CHECK(duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "FALSE", 1);
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "  On  ", 1);
    CHECK(duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "off", 1);
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "YeS", 1);
    CHECK(duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "no", 1);
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "   ", 1);
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestEnvVar, "maybe", 1);
    CHECK(!duo_turbo_quest_enabled());

    // Strict STRATA_KV_FP8 == 0 enforcement overrides STRATA_DUO_TURBO_QUEST=1.
    setenv(kDuoTurboQuestEnvVar, "1", 1);
    CHECK(duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestFp8EnvVar, "1", 1);
    CHECK(!duo_turbo_quest_fp8_env_clean());
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestFp8EnvVar, "e4m3", 1);
    CHECK(!duo_turbo_quest_fp8_env_clean());
    CHECK(!duo_turbo_quest_enabled());

    setenv(kDuoTurboQuestFp8EnvVar, "0", 1);
    CHECK(duo_turbo_quest_fp8_env_clean());
    CHECK(duo_turbo_quest_enabled());

    clear_test_envs();
    CHECK(!duo_turbo_quest_enabled());
}

void test_strict_fp8_rejection_in_solver_and_cascade() {
    clear_test_envs();

    // Explicit FP8 precision enums must be rejected.
    {
        CascadeBudgetRequest req{};
        req.requested_precision = CascadeKvPrecision::Fp8E4M3_Forbidden;
        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        CHECK(!plan.valid);
        CHECK(plan.fp8_rejected);
        CHECK(!plan.fits_without_ssd);

        DuoTurboQuestCascade cascade(req);
        CHECK(!cascade.valid());
        CHECK(cascade.fp8_rejected());
    }
    {
        CascadeBudgetRequest req{};
        req.requested_precision = CascadeKvPrecision::Fp8E5M2_Forbidden;
        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        CHECK(!plan.valid);
        CHECK(plan.fp8_rejected);
        CHECK(!plan.fits_without_ssd);
    }

    // STRATA_KV_FP8=1 env var must reject solver, configure, and cold promotion.
    {
        CascadeBudgetRequest req{};
        DuoTurboQuestCascade cascade(req);
        CHECK(cascade.valid());
        CHECK(!cascade.fp8_rejected());

        setenv(kDuoTurboQuestFp8EnvVar, "1", 1);
        const CascadeBudgetPlan blocked_plan = solve_cascade_budget(req);
        CHECK(!blocked_plan.valid);
        CHECK(blocked_plan.fp8_rejected);

        std::vector<float> q(req.geometry.head_dim, 0.5f);
        const QuestPromotionResult promo =
            cascade.select_and_promote_cold_pages(0U, 0U, q, 1.0, 8U);
        CHECK(!promo.valid);
        CHECK(promo.fp8_rejected);

        DuoTurboQuestCascade blocked_cascade(req);
        CHECK(!blocked_cascade.valid());
        CHECK(blocked_cascade.fp8_rejected());
    }

    clear_test_envs();
}

void test_1m_context_fits_rx7800xt_single_gpu_without_ssd() {
    clear_test_envs();

    CascadeBudgetRequest req{};
    req.context_len                      = 1048576ULL;  // 1M tokens
    req.geometry.num_layers              = 32U;
    req.geometry.num_kv_heads            = 8U;
    req.geometry.head_dim                = 128U;
    req.geometry.rope_dim                = 32U;
    req.geometry.page_size               = 64U;
    req.geometry.retrieval_head_ratio    = 0.25;  // 64 retrieval, 192 streaming
    req.primary_vram_bytes               = kDtqRx7800XtVramBytes;      // 16 GiB
    req.reserved_primary_vram_bytes      = 10ULL * kDtqGiB;            // 10 GiB weights/workspace
    req.secondary_vram_bytes             = 0ULL;                       // Single-GPU
    req.pinned_ram_bytes                 = kDtqDefaultPinnedRamBytes;  // 20 GiB Pinned DDR5

    const CascadeBudgetPlan plan = solve_cascade_budget(req);
    CHECK(plan.valid);
    CHECK(!plan.fp8_rejected);
    CHECK(plan.fits_without_ssd);
    CHECK(!plan.dual_gpu_active);
    CHECK(plan.ssd_spill_bytes == 0ULL);
    CHECK(plan.unplaced_overflow_pages_per_head == 0ULL);

    // Head split check.
    CHECK(plan.total_heads == 256U);
    CHECK(plan.retrieval_heads == 64U);
    CHECK(plan.streaming_heads == 192U);

    // Page conservation for retrieval heads: Tier1 + Tier2 + Tier3 == total_pages_per_head.
    CHECK(plan.total_pages_per_head == 16384ULL);
    CHECK(plan.tier0_streaming_pages_per_head == 18ULL);  // 2 sink + 16 recent
    CHECK(plan.tier1_hot_pages_per_head == 50ULL);        // 2 sink + 16 recent + 32 hot
    CHECK(plan.tier2_warm_primary_pages_per_head > 0ULL);
    CHECK(plan.tier2_warm_secondary_pages_per_head == 0ULL);
    CHECK(plan.tier3_cold_ram_pages_per_head > 0ULL);
    CHECK(plan.tier1_hot_pages_per_head + plan.tier2_warm_total_pages_per_head +
              plan.tier3_cold_ram_pages_per_head ==
          plan.total_pages_per_head);

    // Memory bounds strictly honored.
    CHECK(plan.primary_vram_total_bytes <= req.primary_vram_bytes);
    CHECK(plan.secondary_vram_total_bytes == 0ULL);
    CHECK(plan.pinned_ram_kv_bytes <= req.pinned_ram_bytes);
    CHECK(plan.quest_index_bytes > 0ULL);

    // Huge compression over dense FP16 (128 GiB -> ~12.5 GiB total across VRAM+RAM).
    CHECK(plan.baseline_fp16_kv_bytes == 128ULL * kDtqGiB);
    CHECK(plan.kv_memory_compression_ratio > 8.0);
}

void test_dual_gpu_28gib_expands_warm_tier2_in_vram() {
    clear_test_envs();

    CascadeBudgetRequest single_req{};
    single_req.context_len                 = 1048576ULL;  // 1M tokens
    single_req.geometry.num_layers         = 32U;
    single_req.geometry.num_kv_heads       = 8U;
    single_req.geometry.head_dim           = 128U;
    single_req.geometry.rope_dim           = 32U;
    single_req.geometry.page_size          = 64U;
    single_req.geometry.retrieval_head_ratio = 0.25;
    single_req.primary_vram_bytes          = kDtqRx7800XtVramBytes;      // 16 GiB RX 7800 XT
    single_req.reserved_primary_vram_bytes = 11ULL * kDtqGiB;
    single_req.secondary_vram_bytes        = 0ULL;
    single_req.pinned_ram_bytes            = kDtqDefaultPinnedRamBytes;  // 20 GiB DDR5

    CascadeBudgetRequest dual_req = single_req;
    dual_req.secondary_vram_bytes          = kDtqRtx3060VramBytes;  // +12 GiB RTX 3060 sm_86 (28 GiB total)
    dual_req.reserved_secondary_vram_bytes = 1ULL * kDtqGiB;        // 11 GiB usable on RTX 3060

    const CascadeBudgetPlan single_plan = solve_cascade_budget(single_req);
    const CascadeBudgetPlan dual_plan   = solve_cascade_budget(dual_req);

    CHECK(single_plan.valid && single_plan.fits_without_ssd);
    CHECK(dual_plan.valid && dual_plan.fits_without_ssd);
    CHECK(!single_plan.dual_gpu_active);
    CHECK(dual_plan.dual_gpu_active);

    // Dual-GPU expands Warm Tier 2 in VRAM using RTX 3060 sm_86 secondary VRAM.
    CHECK(dual_plan.tier2_warm_secondary_pages_per_head > 0ULL);
    CHECK(dual_plan.tier2_warm_total_pages_per_head > single_plan.tier2_warm_total_pages_per_head);
    CHECK(dual_plan.secondary_vram_kv_bytes > 0ULL);
    CHECK(dual_plan.secondary_vram_total_bytes <= dual_req.secondary_vram_bytes);

    // Cold RAM pages drop substantially when Warm Tier 2 expands into secondary VRAM.
    CHECK(dual_plan.tier3_cold_ram_pages_per_head < single_plan.tier3_cold_ram_pages_per_head);
    CHECK(dual_plan.pinned_ram_kv_bytes < single_plan.pinned_ram_kv_bytes);
}

void test_decode_bandwidth_reduction_over_80_pct_at_512k_and_1m() {
    clear_test_envs();

    const uint64_t contexts[2] = {524288ULL, 1048576ULL};  // 512K and 1M
    for (uint64_t ctx : contexts) {
        CascadeBudgetRequest req{};
        req.context_len                   = ctx;
        req.geometry.num_layers           = 32U;
        req.geometry.num_kv_heads         = 8U;
        req.geometry.head_dim             = 128U;
        req.geometry.rope_dim             = 32U;
        req.geometry.page_size            = 64U;
        req.geometry.retrieval_head_ratio = 0.25;
        req.primary_vram_bytes            = kDtqRx7800XtVramBytes;
        req.reserved_primary_vram_bytes   = 10ULL * kDtqGiB;
        req.pinned_ram_bytes              = kDtqDefaultPinnedRamBytes;

        const CascadeBudgetPlan single_plan = solve_cascade_budget(req);
        CHECK(single_plan.valid);
        CHECK(single_plan.fits_without_ssd);
        CHECK(single_plan.decode_bandwidth_reduction_pct > 80.0);
        CHECK(single_plan.cascade_decode_bytes * 5ULL < single_plan.baseline_fp16_decode_bytes);

        req.secondary_vram_bytes = kDtqRtx3060VramBytes;
        const CascadeBudgetPlan dual_plan = solve_cascade_budget(req);
        CHECK(dual_plan.valid);
        CHECK(dual_plan.fits_without_ssd);
        CHECK(dual_plan.decode_bandwidth_reduction_pct > 80.0);
    }
}

void test_four_tier_page_classification_and_dual_gpu_placement() {
    clear_test_envs();

    // Small custom budget designed to hit all 4 tiers cleanly on 12 pages:
    //   2 layers, 2 kv heads => 4 heads total (2 retrieval, 2 streaming).
    //   page_size = 64, head_dim = 128, rope_dim = 32:
    //     page_hot  = 64 * 296 = 18944 B
    //     page_warm = 64 * 188 = 12032 B
    //   sink_pages = 1, recent_pages = 1, hot_importance_pages = 1.
    //   Tier 0 (2 streaming heads * 2 pages) = 4 * 18944 = 75776 B.
    //   Tier 1 (2 retrieval heads * 3 pages) = 6 * 18944 = 113664 B.
    //   Want 2 warm primary pages per retrieval head (4 * 12032 = 48128 B).
    //   Total primary VRAM needed = 75776 + 113664 + 48128 = 237568 B (with warm_fill=1.0).
    //   Want 2 warm secondary pages per retrieval head on RTX 3060 = 48128 B.
    CascadeBudgetRequest req{};
    req.context_len                      = 12ULL * 64ULL;  // 12 pages
    req.geometry.num_layers              = 2U;
    req.geometry.num_kv_heads            = 2U;
    req.geometry.head_dim                = 128U;
    req.geometry.rope_dim                = 32U;
    req.geometry.page_size               = 64U;
    req.geometry.retrieval_head_ratio    = 0.50;
    req.sink_pages                       = 1U;
    req.recent_pages                     = 1U;
    req.hot_importance_pages             = 1U;
    req.warm_gpu_fill_ratio              = 1.0;
    req.primary_vram_bytes               = 237568ULL;
    req.reserved_primary_vram_bytes      = 0ULL;
    req.secondary_vram_bytes             = 48128ULL;
    req.reserved_secondary_vram_bytes    = 0ULL;
    req.pinned_ram_bytes                 = 10ULL * 1024ULL * 1024ULL;

    DuoTurboQuestCascade cascade(req);
    CHECK(cascade.valid());
    CHECK(cascade.budget_plan().fits_without_ssd);
    CHECK(cascade.budget_plan().tier1_hot_pages_per_head == 3ULL);
    CHECK(cascade.budget_plan().tier2_warm_primary_pages_per_head == 2ULL);
    CHECK(cascade.budget_plan().tier2_warm_secondary_pages_per_head == 2ULL);
    CHECK(cascade.budget_plan().tier3_cold_ram_pages_per_head == 5ULL);

    // Head (0, 0) is Retrieval; Head (0, 1) is Streaming.
    CHECK(cascade.head_role(0U, 0U) == CascadeHeadRole::Retrieval);
    CHECK(cascade.head_role(0U, 1U) == CascadeHeadRole::Streaming);

    // Register 12 pages on Retrieval head (0, 0) with descending importance for middle pages 1..10.
    for (uint32_t p = 0U; p < 12U; ++p) {
        const double imp = 100.0 - static_cast<double>(p) * 5.0;
        CHECK(cascade.upsert_page(0U, 0U, p, imp));
        CHECK(cascade.upsert_page(0U, 1U, p, imp));
    }
    CHECK(cascade.classify_head_pages(0U, 0U));
    CHECK(cascade.classify_head_pages(0U, 1U));

    // Verify Retrieval head (0, 0) placement:
    //   Page 0 (sink) & Page 11 (recent) -> Tier 1 HotQ8Vram (Primary RX 7800 XT)
    //   Page 1 (highest middle importance) -> Tier 1 HotQ8Vram (Primary RX 7800 XT)
    //   Pages 2, 3 -> Tier 2 WarmTurbo3BitGpu (Primary RX 7800 XT)
    //   Pages 4, 5 -> Tier 2 WarmTurbo3BitGpu (Secondary RTX 3060 sm_86)
    //   Pages 6..10 -> Tier 3 ColdQuestPinnedRam (Pinned DDR5 RAM)
    CascadePageDescriptor d{};
    CHECK(cascade.get_page_descriptor(0U, 0U, 0U, d));
    CHECK(d.tier == CascadeTier::HotQ8Vram);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);
    CHECK(d.precision == CascadeKvPrecision::RopeFp16Q8_0);

    CHECK(cascade.get_page_descriptor(0U, 0U, 11U, d));
    CHECK(d.tier == CascadeTier::HotQ8Vram);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);

    CHECK(cascade.get_page_descriptor(0U, 0U, 1U, d));
    CHECK(d.tier == CascadeTier::HotQ8Vram);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);

    CHECK(cascade.get_page_descriptor(0U, 0U, 2U, d));
    CHECK(d.tier == CascadeTier::WarmTurbo3BitGpu);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);
    CHECK(d.precision == CascadeKvPrecision::Turbo3BitVQ8K);

    CHECK(cascade.get_page_descriptor(0U, 0U, 4U, d));
    CHECK(d.tier == CascadeTier::WarmTurbo3BitGpu);
    CHECK(d.device == CascadeDeviceTarget::SecondaryVramRtx3060Sm86);
    CHECK(d.precision == CascadeKvPrecision::Turbo3BitVQ8K);

    CHECK(cascade.get_page_descriptor(0U, 0U, 6U, d));
    CHECK(d.tier == CascadeTier::ColdQuestPinnedRam);
    CHECK(d.device == CascadeDeviceTarget::PinnedDdr5Ram);
    CHECK(d.precision == CascadeKvPrecision::ArchivalTurbo3BitVQ8K);

    // Verify Streaming head (0, 1) placement:
    //   Page 0 (sink) & Page 11 (recent) -> Tier 0 StreamingRingVram on PrimaryVramRx7800Xt
    //   Middle page 5 -> Tier 0 StreamingRingVram with EvictedStreaming
    CHECK(cascade.get_page_descriptor(0U, 1U, 0U, d));
    CHECK(d.tier == CascadeTier::StreamingRingVram);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);

    CHECK(cascade.get_page_descriptor(0U, 1U, 11U, d));
    CHECK(d.tier == CascadeTier::StreamingRingVram);
    CHECK(d.device == CascadeDeviceTarget::PrimaryVramRx7800Xt);

    CHECK(cascade.get_page_descriptor(0U, 1U, 5U, d));
    CHECK(d.tier == CascadeTier::StreamingRingVram);
    CHECK(d.device == CascadeDeviceTarget::EvictedStreaming);
}

void test_quest_upper_bound_and_cold_needle_promotion() {
    clear_test_envs();

    // Configure cascade with small VRAM so middle pages spill into Tier 3 ColdQuestPinnedRam.
    CascadeBudgetRequest req{};
    req.context_len                      = 40ULL * 16ULL;
    req.geometry.num_layers              = 1U;
    req.geometry.num_kv_heads            = 2U;
    req.geometry.head_dim                = 16U;
    req.geometry.rope_dim                = 4U;
    req.geometry.page_size               = 16U;
    req.geometry.retrieval_head_ratio    = 0.50;
    req.sink_pages                       = 1U;
    req.recent_pages                     = 1U;
    req.hot_importance_pages             = 2U;
    req.warm_gpu_fill_ratio              = 0.0;  // Force all remaining middle pages into Tier 3 Cold
    req.primary_vram_bytes               = 1ULL * 1024ULL * 1024ULL;
    req.reserved_primary_vram_bytes      = 0ULL;
    req.secondary_vram_bytes             = 0ULL;
    req.pinned_ram_bytes                 = 10ULL * 1024ULL * 1024ULL;

    DuoTurboQuestCascade cascade(req);
    CHECK(cascade.valid());

    // Query points strongly along dimensions 0..3.
    std::vector<float> query(16U, 0.0f);
    query[0] = 2.0f;
    query[1] = 2.0f;
    query[2] = 2.0f;
    query[3] = 2.0f;

    // Populate 30 pages on Retrieval head (0, 0).
    // Pages 17 and 24 will be Cold Tier 3 "needle" pages matching the query!
    for (uint32_t p = 0U; p < 30U; ++p) {
        const double imp = (p == 1U || p == 2U) ? 100.0 : 1.0;
        CHECK(cascade.upsert_page(0U, 0U, p, imp));

        std::vector<float> k_base(16U, 0.05f);
        if (p == 17U) {
            // Needle #1: exact dot = 4 * (2.0 * 3.0) = 24.0
            k_base[0] = 3.0f;
            k_base[1] = 3.0f;
            k_base[2] = 3.0f;
            k_base[3] = 3.0f;
        } else if (p == 24U) {
            // Needle #2: exact dot = 4 * (2.0 * 1.5) = 12.0
            k_base[0] = 1.5f;
            k_base[1] = 1.5f;
            k_base[2] = 1.5f;
            k_base[3] = 1.5f;
        } else {
            // Haystack: orthogonal / negative on dims 0..3
            k_base[0] = -0.5f;
            k_base[1] = 0.1f;
            k_base[2] = -0.2f;
            k_base[3] = 0.05f;
        }
        CHECK(cascade.append_key_to_page(0U, 0U, p, k_base));

        // Append a second token to verify bounding-box expansion.
        std::vector<float> k_noise(16U, -0.25f);
        CHECK(cascade.append_key_to_page(0U, 0U, p, k_noise));
    }

    CHECK(cascade.classify_head_pages(0U, 0U));

    // Confirm needles are indeed in Tier 3 ColdQuestPinnedRam before promotion.
    CascadePageDescriptor d17{}, d24{};
    CHECK(cascade.get_page_descriptor(0U, 0U, 17U, d17));
    CHECK(cascade.get_page_descriptor(0U, 0U, 24U, d24));
    CHECK(d17.tier == CascadeTier::ColdQuestPinnedRam);
    CHECK(d24.tier == CascadeTier::ColdQuestPinnedRam);

    // Mathematical upper-bound check: score(q, k_min, k_max) >= <q, k>.
    std::vector<float> k_min(16U, -1.0f);
    std::vector<float> k_max(16U, 2.5f);
    const double ub = DuoTurboQuestCascade::compute_quest_upper_bound(query, k_min, k_max);
    CHECK(ub >= 20.0 - 1e-9);  // 4 * (2.0 * 2.5) = 20.0

    // Promote cold pages with adaptive_threshold = 8.0.
    const QuestPromotionResult promo =
        cascade.select_and_promote_cold_pages(0U, 0U, query, 8.0, 8U);
    CHECK(promo.valid);
    CHECK(!promo.fp8_rejected);
    CHECK(promo.cold_pages_scanned == 26U);  // 30 total - 1 sink - 1 recent - 2 hot = 26 cold
    CHECK(promo.promoted_pages.size() == 2U);
    CHECK(promo.promoted_pages[0].page_id == 17U);
    CHECK(promo.promoted_pages[0].quest_score >= 24.0 - 1e-6);
    CHECK(promo.promoted_pages[1].page_id == 24U);
    CHECK(promo.promoted_pages[1].quest_score >= 12.0 - 1e-6);
    CHECK(promo.total_gather_bytes > 0ULL);
}

void test_nan_inf_zero_budget_and_overflow_safety() {
    clear_test_envs();

    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();
    const float nan_f  = std::numeric_limits<float>::quiet_NaN();
    const float inf_f  = std::numeric_limits<float>::infinity();

    // 1. NaN/Inf in budget parameters rejected cleanly.
    {
        CascadeBudgetRequest req{};
        req.geometry.retrieval_head_ratio = nan_d;
        CHECK(!solve_cascade_budget(req).valid);

        req.geometry.retrieval_head_ratio = 0.25;
        req.warm_gpu_fill_ratio           = inf_d;
        CHECK(!solve_cascade_budget(req).valid);

        req.warm_gpu_fill_ratio     = 0.9;
        req.quest_active_cold_ratio = -inf_d;
        CHECK(!solve_cascade_budget(req).valid);
    }

    // 2. Zero-geometry safety.
    {
        CascadeBudgetRequest req{};
        req.geometry.num_layers = 0U;
        CHECK(!solve_cascade_budget(req).valid);

        req.geometry.num_layers = 32U;
        req.geometry.head_dim   = 0U;
        CHECK(!solve_cascade_budget(req).valid);

        req.geometry.head_dim  = 128U;
        req.geometry.page_size = 0U;
        CHECK(!solve_cascade_budget(req).valid);
    }

    // 3. Zero-budget and reserved > total underflow safety.
    {
        CascadeBudgetRequest req{};
        req.context_len                 = 65536ULL;
        req.primary_vram_bytes          = 0ULL;
        req.reserved_primary_vram_bytes = 1ULL * kDtqGiB;  // reserved > total
        req.secondary_vram_bytes        = 0ULL;
        req.pinned_ram_bytes            = 0ULL;
        const CascadeBudgetPlan plan    = solve_cascade_budget(req);
        CHECK(plan.valid);
        CHECK(!plan.fits_without_ssd);
        CHECK(plan.ssd_spill_bytes > 0ULL);
        CHECK(plan.unplaced_overflow_pages_per_head == plan.total_pages_per_head);
    }

    // 4. Empty context_len == 0 fast-path.
    {
        CascadeBudgetRequest req{};
        req.context_len = 0ULL;
        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        CHECK(plan.valid);
        CHECK(plan.fits_without_ssd);
        CHECK(plan.total_kv_bytes == 0ULL);
    }

    // 5. Huge context_len overflow safety (UINT64_MAX).
    {
        CascadeBudgetRequest req{};
        req.context_len = std::numeric_limits<uint64_t>::max();
        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        CHECK(plan.valid);
        CHECK(!plan.fits_without_ssd);
        CHECK(plan.ssd_spill_bytes > 0ULL);
    }

    // 6. NaN/Inf in runtime key/query/threshold/importance rejected safely.
    {
        CascadeBudgetRequest req{};
        req.geometry.num_layers   = 1U;
        req.geometry.num_kv_heads = 2U;
        req.geometry.head_dim     = 8U;
        DuoTurboQuestCascade cascade(req);
        CHECK(cascade.valid());

        CHECK(!cascade.set_head_role(0U, 0U, CascadeHeadRole::Retrieval, nan_d));
        CHECK(!cascade.upsert_page(0U, 0U, 0U, inf_d));

        std::vector<float> bad_key(8U, 1.0f);
        bad_key[3] = nan_f;
        CHECK(!cascade.append_key_to_page(0U, 0U, 0U, bad_key));

        std::vector<float> bad_q(8U, 1.0f);
        bad_q[2] = inf_f;
        CHECK(!cascade.select_and_promote_cold_pages(0U, 0U, bad_q, 1.0, 4U).valid);

        std::vector<float> good_q(8U, 1.0f);
        CHECK(!cascade.select_and_promote_cold_pages(0U, 0U, good_q, nan_d, 4U).valid);
        CHECK(!cascade.select_and_promote_cold_pages(0U, 0U, good_q, inf_d, 4U).valid);
    }
}


void test_adversarial_regressions() {
    clear_test_envs();

    // Regression 4: Huge UINT64_MAX VRAM budgets with ratio=1.0 (no float->u64 UB or underflow).
    {
        CascadeBudgetRequest req{};
        req.context_len                   = 1048576ULL;
        req.primary_vram_bytes            = std::numeric_limits<uint64_t>::max();
        req.secondary_vram_bytes          = std::numeric_limits<uint64_t>::max();
        req.reserved_primary_vram_bytes   = 0ULL;
        req.reserved_secondary_vram_bytes = 0ULL;
        req.warm_gpu_fill_ratio           = 1.0;
        req.quest_active_warm_ratio       = 1.0;
        req.quest_active_cold_ratio       = 1.0;
        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        CHECK(plan.valid);
        CHECK(plan.fits_without_ssd);
        CHECK(std::isfinite(plan.decode_bandwidth_reduction_pct));
        CHECK(std::isfinite(plan.kv_memory_compression_ratio));
    }

    // Regression 5: max_page_id == UINT32_MAX must not wrap recent_start to 0.
    {
        CascadeBudgetRequest req{};
        req.context_len                      = 100ULL * 16ULL;
        req.geometry.num_layers              = 1U;
        req.geometry.num_kv_heads            = 2U;
        req.geometry.head_dim                = 16U;
        req.geometry.rope_dim                = 4U;
        req.geometry.page_size               = 16U;
        req.geometry.retrieval_head_ratio    = 0.50;
        req.sink_pages                       = 1U;
        req.recent_pages                     = 1U;
        req.hot_importance_pages             = 0U;
        req.warm_gpu_fill_ratio              = 0.0;
        req.primary_vram_bytes               = 1ULL * 1024ULL * 1024ULL;
        req.reserved_primary_vram_bytes      = 0ULL;
        req.pinned_ram_bytes                 = 10ULL * 1024ULL * 1024ULL;

        DuoTurboQuestCascade cascade(req);
        CHECK(cascade.valid());
        const uint32_t max_pid = std::numeric_limits<uint32_t>::max();
        CHECK(cascade.upsert_page(0U, 0U, 0U, 10.0));
        CHECK(cascade.upsert_page(0U, 0U, 500U, 5.0));
        CHECK(cascade.upsert_page(0U, 0U, max_pid, 10.0));
        CHECK(cascade.classify_head_pages(0U, 0U));

        CascadePageDescriptor d_sink{}, d_mid{}, d_recent{};
        CHECK(cascade.get_page_descriptor(0U, 0U, 0U, d_sink));
        CHECK(cascade.get_page_descriptor(0U, 0U, 500U, d_mid));
        CHECK(cascade.get_page_descriptor(0U, 0U, max_pid, d_recent));
        CHECK(d_sink.tier == CascadeTier::HotQ8Vram);
        CHECK(d_recent.tier == CascadeTier::HotQ8Vram);
        CHECK(d_mid.tier == CascadeTier::ColdQuestPinnedRam);
    }

    // Regression 6: Retrieval head count in DuoTurboQuestCascade matches plan_.retrieval_heads.
    {
        CascadeBudgetRequest req{};
        req.geometry.num_layers                    = 4U;
        req.geometry.num_kv_heads                  = 3U;
        req.geometry.retrieval_head_ratio          = 0.25;  // ceil(12 * 0.25) == 3
        req.geometry.min_retrieval_heads_per_layer = 0U;

        DuoTurboQuestCascade cascade(req);
        CHECK(cascade.valid());
        CHECK(cascade.budget_plan().retrieval_heads == 3U);

        uint32_t actual_ret = 0U;
        for (uint32_t l = 0U; l < req.geometry.num_layers; ++l) {
            for (uint32_t h = 0U; h < req.geometry.num_kv_heads; ++h) {
                if (cascade.head_role(l, h) == CascadeHeadRole::Retrieval) {
                    ++actual_ret;
                }
            }
        }
        CHECK(actual_ret == cascade.budget_plan().retrieval_heads);
    }

    // Regression 7: classify_head_pages enforces STRATA_KV_FP8 == 0 and honors Tier 1 budget cap.
    {
        CascadeBudgetRequest req{};
        req.context_len                      = 10ULL * 16ULL;
        req.geometry.num_layers              = 1U;
        req.geometry.num_kv_heads            = 2U;
        req.geometry.head_dim                = 16U;
        req.geometry.rope_dim                = 4U;
        req.geometry.page_size               = 16U;
        req.geometry.retrieval_head_ratio    = 0.50;
        req.sink_pages                       = 1U;
        req.recent_pages                     = 1U;
        req.hot_importance_pages             = 4U;
        req.warm_gpu_fill_ratio              = 0.0;
        req.primary_vram_bytes               = 0ULL;  // 0 VRAM -> tier1_hot_pages_per_head == 0
        req.reserved_primary_vram_bytes      = 0ULL;
        req.pinned_ram_bytes                 = 10ULL * 1024ULL * 1024ULL;

        DuoTurboQuestCascade cascade(req);
        CHECK(cascade.valid());
        CHECK(cascade.budget_plan().tier1_hot_pages_per_head == 0ULL);
        for (uint32_t p = 0U; p < 6U; ++p) {
            CHECK(cascade.upsert_page(0U, 0U, p, 10.0 - static_cast<double>(p)));
        }
        CHECK(cascade.classify_head_pages(0U, 0U));
        // Middle pages 1..4 must not be promoted to HotQ8Vram when Tier 1 budget is 0.
        CascadePageDescriptor d_mid{};
        CHECK(cascade.get_page_descriptor(0U, 0U, 2U, d_mid));
        CHECK(d_mid.tier == CascadeTier::ColdQuestPinnedRam);

        // Dynamic STRATA_KV_FP8=1 rejects classify_head_pages too.
        setenv(kDuoTurboQuestFp8EnvVar, "1", 1);
        CHECK(!cascade.classify_head_pages(0U, 0U));
        clear_test_envs();
    }
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle_and_fp8_override", test_dynamic_env_toggle_and_fp8_override);
    run_test("strict_fp8_rejection_in_solver_and_cascade",
             test_strict_fp8_rejection_in_solver_and_cascade);
    run_test("1m_context_fits_rx7800xt_single_gpu_without_ssd",
             test_1m_context_fits_rx7800xt_single_gpu_without_ssd);
    run_test("dual_gpu_28gib_expands_warm_tier2_in_vram",
             test_dual_gpu_28gib_expands_warm_tier2_in_vram);
    run_test("decode_bandwidth_reduction_over_80_pct_at_512k_and_1m",
             test_decode_bandwidth_reduction_over_80_pct_at_512k_and_1m);
    run_test("four_tier_page_classification_and_dual_gpu_placement",
             test_four_tier_page_classification_and_dual_gpu_placement);
    run_test("quest_upper_bound_and_cold_needle_promotion",
             test_quest_upper_bound_and_cold_needle_promotion);
    run_test("nan_inf_zero_budget_and_overflow_safety",
             test_nan_inf_zero_budget_and_overflow_safety);
    run_test("adversarial_regressions", test_adversarial_regressions);

    std::printf("\nSUMMARY: passed=%d failed=%d\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
