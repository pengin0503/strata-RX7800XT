// engine/tests/snapkv_heavy_hitter_planner_test.cpp
//
// Pack 24 Lane 4 (Track B: SOTA Inference Import — Wave 6-2):
// Standalone C++20 unit test suite for SnapKV / H2O Heavy-Hitter &
// Observation-Window KV Eviction Planner.

#include "strata/core/snapkv_heavy_hitter_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)                \
    do {                           \
        if (!(expr)) {             \
            fail(#expr, __LINE__); \
        }                          \
    } while (0)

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

void clear_all_snapkv_envs() {
    set_env_var(strata::core::kEnvSnapKvHeavyHitter, nullptr);
    set_env_var(strata::core::kEnvSnapKvFp8Guard, nullptr);
    set_env_var(strata::core::kEnvSnapKvHcQ8Guard, nullptr);
    set_env_var(strata::core::kEnvSnapKvAllowSsdSpill, nullptr);
}

bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    clear_all_snapkv_envs();

    // Default OFF when unset or non-"1" values.
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "0");
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "");
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "true");
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "2");
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "yes");
    CHECK(!snapkv_heavy_hitter_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kEnvSnapKvHeavyHitter, "1");
    CHECK(snapkv_heavy_hitter_enabled());

    // Toggle OFF -> ON -> OFF to prove zero static-const caching.
    set_env_var(kEnvSnapKvHeavyHitter, "0");
    CHECK(!snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHeavyHitter, "1");
    CHECK(snapkv_heavy_hitter_enabled());

    // Runtime invariants override the toggle to OFF when violated.
    set_env_var(kEnvSnapKvFp8Guard, "1");
    CHECK(!snapkv_kv_fp8_invariant_ok());
    CHECK(!snapkv_heavy_hitter_enabled());
    set_env_var(kEnvSnapKvFp8Guard, "0");
    CHECK(snapkv_kv_fp8_invariant_ok());
    CHECK(snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvHcQ8Guard, "1");
    CHECK(!snapkv_hc_q8_invariant_ok());
    CHECK(!snapkv_heavy_hitter_enabled());
    set_env_var(kEnvSnapKvHcQ8Guard, "0");
    CHECK(snapkv_hc_q8_invariant_ok());
    CHECK(snapkv_heavy_hitter_enabled());

    set_env_var(kEnvSnapKvAllowSsdSpill, "1");
    CHECK(!snapkv_zero_ssd_invariant_ok());
    CHECK(!snapkv_heavy_hitter_enabled());
    set_env_var(kEnvSnapKvAllowSsdSpill, "0");
    CHECK(snapkv_zero_ssd_invariant_ok());
    CHECK(snapkv_heavy_hitter_enabled());

    clear_all_snapkv_envs();
    CHECK(!snapkv_heavy_hitter_enabled());
    ++g_tests_passed;
}

void test_1d_pooling_accuracy_and_modes() {
    using namespace strata::core;
    clear_all_snapkv_envs();

    const std::vector<float> scores = {0.1f, 0.2f, 0.9f, 0.1f, 0.05f, 0.8f, 0.3f, 0.4f, 0.0f};
    const std::size_t n = scores.size();

    // Verify MaxPool1D, AvgPool1D, and HybridMaxAvg against brute-force reference for multiple kernels.
    const std::vector<std::size_t> kernels = {1u, 3u, 4u, 5u, 7u, 15u};
    for (std::size_t raw_k : kernels) {
        const std::size_t eff_k = (raw_k == 0u) ? 1u : ((raw_k & 1u) ? raw_k : raw_k + 1u);
        const std::size_t half = eff_k / 2u;

        std::size_t nf_max = 99u;
        std::size_t nf_avg = 99u;
        std::size_t nf_hyb = 99u;
        const auto got_max =
            pool_importance_scores_1d(scores.data(), n, raw_k, SnapKvPoolingMode::MaxPool1D, &nf_max);
        const auto got_avg =
            pool_importance_scores_1d(scores.data(), n, raw_k, SnapKvPoolingMode::AvgPool1D, &nf_avg);
        const auto got_hyb =
            pool_importance_scores_1d(scores.data(), n, raw_k, SnapKvPoolingMode::HybridMaxAvg, &nf_hyb);

        CHECK(nf_max == 0u && nf_avg == 0u && nf_hyb == 0u);
        CHECK(got_max.size() == n && got_avg.size() == n && got_hyb.size() == n);

        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t lo = (i > half) ? (i - half) : 0u;
            const std::size_t hi = (i + half < n) ? (i + half) : (n - 1u);
            float ref_max = 0.0f;
            double ref_sum = 0.0;
            for (std::size_t j = lo; j <= hi; ++j) {
                if (scores[j] > ref_max) {
                    ref_max = scores[j];
                }
                ref_sum += static_cast<double>(scores[j]);
            }
            const float ref_avg = static_cast<float>(ref_sum / static_cast<double>(hi - lo + 1u));
            const float ref_hyb = 0.5f * ref_max + 0.5f * ref_avg;
            CHECK(approx_eq(got_max[i], ref_max, 1e-5f));
            CHECK(approx_eq(got_avg[i], ref_avg, 1e-5f));
            CHECK(approx_eq(got_hyb[i], ref_hyb, 1e-5f));
        }
    }

    // Observation-window [obs_queries=3, prefix_len=5] aggregation test.
    const std::vector<float> attn = {
        0.1f, 0.2f, 0.3f, 0.4f, 0.5f,
        0.4f, 0.2f, 0.6f, 0.0f, 0.1f,
        0.1f, 0.5f, 0.0f, 0.2f, 0.3f,
    };
    std::size_t nf = 99u;
    const auto agg = aggregate_observation_window_scores(attn.data(), 3u, 5u, &nf);
    CHECK(nf == 0u);
    CHECK(agg.size() == 5u);
    CHECK(approx_eq(agg[0], 0.2f));
    CHECK(approx_eq(agg[1], 0.3f));
    CHECK(approx_eq(agg[2], 0.3f));
    CHECK(approx_eq(agg[3], 0.2f));
    CHECK(approx_eq(agg[4], 0.3f));

    // SnapKV + H2O cumulative blend test.
    const std::vector<float> h2o = {1.0f, 0.0f, 0.5f, 0.2f, 0.9f};
    const auto blended = blend_snapkv_h2o_scores(agg, h2o, 0.25f, &nf);
    CHECK(nf == 0u);
    CHECK(blended.size() == 5u);
    CHECK(approx_eq(blended[0], 0.25f * 0.2f + 0.75f * 1.0f));
    CHECK(approx_eq(blended[4], 0.25f * 0.3f + 0.75f * 0.9f));

    ++g_tests_passed;
}

void test_sinks_heavy_hitters_and_sliding_window() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    SnapKvPlannerConfig cfg =
        SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
    cfg.sink_tokens = 4u;
    cfg.recent_window_tokens = 6u;
    cfg.target_token_budget = 16u;  // 4 sinks + 6 heavy-hitters + 6 recent = 16
    cfg.pool_kernel_size = 3u;
    cfg.pooling_mode = SnapKvPoolingMode::MaxPool1D;

    const std::size_t seq_len = 64u;
    std::vector<float> scores(seq_len, 0.01f);

    // Give sinks [0..3] and recent [58..63] zero score to verify immutable pinning.
    for (std::size_t i = 0u; i < 4u; ++i) {
        scores[i] = 0.0f;
    }
    for (std::size_t i = seq_len - 6u; i < seq_len; ++i) {
        scores[i] = 0.0f;
    }

    // Place two strong Heavy-Hitter spikes at 20 and 40 (with k=3 MaxPool1D,
    // clusters {19,20,21} and {39,40,41} all inherit high scores => 6 exact Heavy-Hitters).
    scores[20] = 10.0f;
    scores[40] = 8.0f;

    const auto plan = plan_snapkv_eviction(cfg, scores.data(), seq_len);
    CHECK(plan.status == SnapKvStatus::Ok);
    CHECK(plan.env_enabled);
    CHECK(!plan.bypassed);
    CHECK(plan.eviction_applied);
    CHECK(plan.zero_ssd_pass);
    CHECK(plan.ssd_spill_bytes == 0ULL);
    CHECK(plan.retained_sink_tokens == 4u);
    CHECK(plan.retained_heavy_hitter_tokens == 6u);
    CHECK(plan.retained_recent_tokens == 6u);
    CHECK(plan.retained_total_tokens == 16u);
    CHECK(plan.evicted_tokens == seq_len - 16u);
    CHECK(plan.retained_indices.size() == 16u);

    // Strictly ascending and unique.
    for (std::size_t i = 1u; i < plan.retained_indices.size(); ++i) {
        CHECK(plan.retained_indices[i - 1u] < plan.retained_indices[i]);
    }

    // Exact expected set: {0,1,2,3} U {19,20,21,39,40,41} U {58,59,60,61,62,63}.
    const std::vector<std::size_t> expected = {
        0u, 1u, 2u, 3u,
        19u, 20u, 21u,
        39u, 40u, 41u,
        58u, 59u, 60u, 61u, 62u, 63u
    };
    CHECK(plan.retained_indices == expected);

    // Edge case: S + W >= B (sinks take priority, remaining budget goes to recent window, K == 0).
    cfg.sink_tokens = 6u;
    cfg.recent_window_tokens = 12u;
    cfg.target_token_budget = 10u;
    const auto tight_plan = plan_snapkv_eviction(cfg, scores.data(), seq_len);
    CHECK(tight_plan.status == SnapKvStatus::Ok);
    CHECK(tight_plan.retained_sink_tokens == 6u);
    CHECK(tight_plan.retained_heavy_hitter_tokens == 0u);
    CHECK(tight_plan.retained_recent_tokens == 4u);
    CHECK(tight_plan.retained_total_tokens == 10u);
    CHECK(tight_plan.retained_indices ==
          (std::vector<std::size_t>{0u, 1u, 2u, 3u, 4u, 5u, 60u, 61u, 62u, 63u}));

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

void test_vram_budget_16gib_and_28gib_ultralong() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    // 32-layer full-softmax or 12-layer hybrid softmax geometry:
    // 24 softmax layers, 8 KV heads, head_dim=128, BF16 (512 B/head/tok -> 4096 B/layer/tok -> 98304 B/tok all layers).
    // 16 GiB RX 7800 XT (14.5 GiB safe cap) with 11.5 GiB reserved => 3.0 GiB usable KV VRAM => ~32768 tokens max.
    const auto cfg_16g = SnapKvPlannerConfig::rx7800xt_16gib(
        11776ULL * kSnapKvMiB, 24u, 8u, 128u, SnapKvPrecision::BF16);
    const auto budget_16g = compute_snapkv_vram_budget(cfg_16g);
    CHECK(budget_16g.status == SnapKvStatus::Ok);
    CHECK(budget_16g.zero_ssd_pass);
    CHECK(budget_16g.total_vram_cap_bytes == kSnapKvRx7800XtSafeCapBytes);
    CHECK(budget_16g.usable_kv_vram_bytes == 3072ULL * kSnapKvMiB);
    CHECK(budget_16g.bytes_per_token_all_softmax_layers == 98304ULL);
    CHECK(budget_16g.max_tokens_by_vram == 32768u);
    CHECK(budget_16g.secondary_gpu_kv_cap_bytes == 0ULL);

    // 28 GiB Dual-GPU (gfx1101 14.5 GiB + sm_86 11.0 GiB = 25.5 GiB safe cap) with same 11.5 GiB reserved
    // => 14.0 GiB usable KV VRAM => 152,917 tokens max (strictly larger than 16 GiB single GPU!).
    const auto cfg_28g = SnapKvPlannerConfig::dual_gpu_28gib(
        11776ULL * kSnapKvMiB, 24u, 8u, 128u, SnapKvPrecision::BF16);
    const auto budget_28g = compute_snapkv_vram_budget(cfg_28g);
    CHECK(budget_28g.status == SnapKvStatus::Ok);
    CHECK(budget_28g.zero_ssd_pass);
    CHECK(budget_28g.total_vram_cap_bytes == kSnapKvDualGpuSafeCapBytes);
    CHECK(budget_28g.usable_kv_vram_bytes == 14336ULL * kSnapKvMiB);
    CHECK(budget_28g.primary_gpu_kv_cap_bytes == 3072ULL * kSnapKvMiB);
    CHECK(budget_28g.secondary_gpu_kv_cap_bytes == kSnapKvRtx3060SafeCapBytes);
    CHECK(budget_28g.max_tokens_by_vram > budget_16g.max_tokens_by_vram);
    CHECK(budget_28g.max_tokens_by_vram * budget_28g.bytes_per_token_all_softmax_layers <=
          budget_28g.usable_kv_vram_bytes);

    // End-to-end 128K (131072) eviction plan on 16 GiB RX 7800 XT (evicts 128K -> 32768 tokens).
    std::vector<float> scores_128k(kSnapKvContext128K, 0.001f);
    scores_128k[10000] = 50.0f;
    scores_128k[50000] = 45.0f;
    scores_128k[90000] = 40.0f;

    const auto plan_16g_128k = plan_snapkv_eviction(cfg_16g, scores_128k.data(), kSnapKvContext128K);
    CHECK(plan_16g_128k.status == SnapKvStatus::Ok);
    CHECK(plan_16g_128k.eviction_applied);
    CHECK(plan_16g_128k.zero_ssd_pass);
    CHECK(plan_16g_128k.ssd_spill_bytes == 0ULL);
    CHECK(plan_16g_128k.retained_total_tokens == 32768u);
    CHECK(plan_16g_128k.evicted_tokens == kSnapKvContext128K - 32768u);
    CHECK(plan_16g_128k.total_kv_bytes_all_softmax_layers <= budget_16g.usable_kv_vram_bytes);
    CHECK(plan_16g_128k.primary_gpu_kv_bytes == plan_16g_128k.total_kv_bytes_all_softmax_layers);
    CHECK(plan_16g_128k.secondary_gpu_kv_bytes == 0ULL);
    CHECK(plan_16g_128k.compression_ratio >= 3.99);

    // Verify all 3 planted ultra-long spikes were retained.
    CHECK(std::binary_search(plan_16g_128k.retained_indices.begin(),
                             plan_16g_128k.retained_indices.end(), 10000u));
    CHECK(std::binary_search(plan_16g_128k.retained_indices.begin(),
                             plan_16g_128k.retained_indices.end(), 50000u));
    CHECK(std::binary_search(plan_16g_128k.retained_indices.begin(),
                             plan_16g_128k.retained_indices.end(), 90000u));

    // Same 128K context on 28 GiB Dual-GPU fits completely in VRAM (131072 <= 152917) with zero eviction!
    const auto plan_28g_128k = plan_snapkv_eviction(cfg_28g, scores_128k.data(), kSnapKvContext128K);
    CHECK(plan_28g_128k.status == SnapKvStatus::Ok);
    CHECK(!plan_28g_128k.eviction_applied);
    CHECK(plan_28g_128k.zero_ssd_pass);
    CHECK(plan_28g_128k.retained_total_tokens == kSnapKvContext128K);
    CHECK(plan_28g_128k.primary_gpu_kv_bytes == budget_28g.primary_gpu_kv_cap_bytes);
    CHECK(plan_28g_128k.secondary_gpu_kv_bytes > 0ULL);
    CHECK(plan_28g_128k.secondary_gpu_kv_bytes <= budget_28g.secondary_gpu_kv_cap_bytes);
    CHECK(plan_28g_128k.primary_gpu_kv_bytes + plan_28g_128k.secondary_gpu_kv_bytes ==
          plan_28g_128k.total_kv_bytes_all_softmax_layers);

    // 1M context budget enforcement on 28 GiB Dual-GPU via hybrid model planner.
    std::vector<SnapKvLayerKind> layers_24_softmax(24u, SnapKvLayerKind::FullSoftmaxAttention);
    const auto model_1m = plan_hybrid_model_snapkv(cfg_28g, layers_24_softmax, kSnapKvContext1M);
    CHECK(model_1m.status == SnapKvStatus::Ok);
    CHECK(model_1m.zero_ssd_pass);
    CHECK(model_1m.effective_token_budget == budget_28g.max_tokens_by_vram);
    CHECK(model_1m.total_kv_bytes <= budget_28g.usable_kv_vram_bytes);
    CHECK(model_1m.primary_gpu_kv_bytes <= budget_28g.primary_gpu_kv_cap_bytes);
    CHECK(model_1m.secondary_gpu_kv_bytes <= budget_28g.secondary_gpu_kv_cap_bytes);

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

void test_gdn_linear_only_bypass_and_hybrid_model() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    // Single GDN Linear-Only layer MUST return explicit bypass plan untouched.
    SnapKvPlannerConfig gdn_cfg =
        SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
    gdn_cfg.layer_kind = SnapKvLayerKind::GdnLinearRecurrence;
    const std::vector<float> dummy_scores(1024u, 1.0f);

    const auto gdn_plan = plan_snapkv_eviction(gdn_cfg, dummy_scores.data(), dummy_scores.size());
    CHECK(gdn_plan.status == SnapKvStatus::BypassGdnLinearOnly);
    CHECK(gdn_plan.bypassed);
    CHECK(gdn_plan.gdn_state_untouched);
    CHECK(!gdn_plan.eviction_applied);
    CHECK(gdn_plan.zero_ssd_pass);
    CHECK(gdn_plan.evicted_tokens == 0u);
    CHECK(gdn_plan.retained_indices.empty());

    // 48-layer 3:1 hybrid topology (36 GDN + 12 Full Softmax, e.g. Qwen3.5 / Strata-Mix).
    std::vector<SnapKvLayerKind> hybrid_48;
    hybrid_48.reserve(48u);
    for (std::uint32_t i = 0u; i < 48u; ++i) {
        hybrid_48.push_back((i % 4u == 3u) ? SnapKvLayerKind::FullSoftmaxAttention
                                           : SnapKvLayerKind::GdnLinearRecurrence);
    }

    const auto base_cfg =
        SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 48u, 4u, 128u, SnapKvPrecision::K8V4);
    const auto model_plan = plan_hybrid_model_snapkv(base_cfg, hybrid_48, kSnapKvContext256K);
    CHECK(model_plan.status == SnapKvStatus::Ok);
    CHECK(model_plan.zero_ssd_pass);
    CHECK(model_plan.total_layers == 48u);
    CHECK(model_plan.gdn_bypassed_layers == 36u);
    CHECK(model_plan.softmax_planned_layers == 12u);
    CHECK(model_plan.total_kv_bytes <= model_plan.usable_kv_vram_bytes);
    for (std::size_t i = 0u; i < 48u; ++i) {
        if (i % 4u == 3u) {
            CHECK(!model_plan.per_layer_bypassed[i]);
            CHECK(model_plan.per_layer_status[i] == SnapKvStatus::Ok);
        } else {
            CHECK(model_plan.per_layer_bypassed[i]);
            CHECK(model_plan.per_layer_status[i] == SnapKvStatus::BypassGdnLinearOnly);
        }
    }

    // All-GDN model returns BypassGdnLinearOnly with 0 Softmax KV bytes.
    std::vector<SnapKvLayerKind> all_gdn(16u, SnapKvLayerKind::GdnLinearRecurrence);
    const auto all_gdn_plan = plan_hybrid_model_snapkv(base_cfg, all_gdn, kSnapKvContext128K);
    CHECK(all_gdn_plan.status == SnapKvStatus::BypassGdnLinearOnly);
    CHECK(all_gdn_plan.gdn_bypassed_layers == 16u);
    CHECK(all_gdn_plan.softmax_planned_layers == 0u);
    CHECK(all_gdn_plan.total_kv_bytes == 0ULL);
    CHECK(all_gdn_plan.zero_ssd_pass);

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

void test_invariants_fp8_hcq8_zero_ssd() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    const std::vector<float> scores(64u, 0.5f);

    // 1. FP8 precision rejected in config.
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::FP8_Forbidden);
        const auto plan = plan_snapkv_eviction(cfg, scores.data(), scores.size());
        CHECK(plan.status == SnapKvStatus::Fp8Forbidden);
        std::uint64_t b = 123ULL;
        CHECK(!snapkv_bytes_per_head_token(128u, SnapKvPrecision::FP8_Forbidden, b));
        CHECK(b == 0ULL);
    }

    // 2. STRATA_KV_FP8=1 rejected at runtime (even on GDN layers).
    {
        set_env_var(kEnvSnapKvFp8Guard, "1");
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
        cfg.layer_kind = SnapKvLayerKind::GdnLinearRecurrence;
        const auto plan = plan_snapkv_eviction(cfg, scores.data(), scores.size());
        CHECK(plan.status == SnapKvStatus::Fp8Forbidden);
        set_env_var(kEnvSnapKvFp8Guard, nullptr);
    }

    // 3. HC Q8 rejected via config flag and via STRATA_HC_Q8=1 env.
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
        cfg.hc_q8_enabled = true;
        CHECK(plan_snapkv_eviction(cfg, scores.data(), scores.size()).status ==
              SnapKvStatus::HcQ8Forbidden);

        cfg.hc_q8_enabled = false;
        set_env_var(kEnvSnapKvHcQ8Guard, "1");
        CHECK(plan_snapkv_eviction(cfg, scores.data(), scores.size()).status ==
              SnapKvStatus::HcQ8Forbidden);
        set_env_var(kEnvSnapKvHcQ8Guard, nullptr);
    }

    // 4. 0-SSD PASS enforced via config flag and via STRATA_ALLOW_SSD_KV_SPILL=1 env.
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
        cfg.allow_ssd_spill = true;
        const auto p1 = plan_snapkv_eviction(cfg, scores.data(), scores.size());
        CHECK(p1.status == SnapKvStatus::SsdSpillForbidden);
        CHECK(!p1.zero_ssd_pass);

        cfg.allow_ssd_spill = false;
        set_env_var(kEnvSnapKvAllowSsdSpill, "1");
        const auto p2 = plan_snapkv_eviction(cfg, scores.data(), scores.size());
        CHECK(p2.status == SnapKvStatus::SsdSpillForbidden);
        CHECK(!p2.zero_ssd_pass);
        set_env_var(kEnvSnapKvAllowSsdSpill, nullptr);
    }

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

void test_nan_inf_negative_score_safety() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    SnapKvPlannerConfig cfg =
        SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
    cfg.sink_tokens = 2u;
    cfg.recent_window_tokens = 2u;
    cfg.target_token_budget = 6u;  // 2 sinks + 2 HH + 2 recent
    cfg.pool_kernel_size = 1u;     // Exact per-token scores to verify NaN/Inf cannot hijack HH

    // 16 tokens: corrupt positions 4,5,6 with NaN/+Inf/-Inf, negative at 7, valid spikes at 10 & 11.
    std::vector<float> scores(16u, 0.01f);
    scores[4] = qnan;
    scores[5] = pinf;
    scores[6] = ninf;
    scores[7] = -999.0f;
    scores[10] = 5.0f;
    scores[11] = 4.0f;

    const auto plan = plan_snapkv_eviction(cfg, scores.data(), scores.size());
    CHECK(plan.status == SnapKvStatus::Ok);
    CHECK(plan.sanitized_non_finite_scores == 3u);
    CHECK(plan.retained_indices == (std::vector<std::size_t>{0u, 1u, 10u, 11u, 14u, 15u}));

    // Also test observation-window wrapper with NaN/Inf entries across 2 queries.
    std::vector<float> obs_mat(32u, 0.01f);
    obs_mat[4] = qnan;
    obs_mat[16 + 5] = pinf;
    obs_mat[10] = 3.0f;
    obs_mat[16 + 10] = 5.0f;
    obs_mat[11] = 2.0f;
    obs_mat[16 + 11] = 4.0f;

    const auto obs_plan = plan_snapkv_from_observation_window(cfg, obs_mat.data(), 2u, 16u);
    CHECK(obs_plan.status == SnapKvStatus::Ok);
    CHECK(obs_plan.sanitized_non_finite_scores == 2u);
    CHECK(obs_plan.retained_indices == (std::vector<std::size_t>{0u, 1u, 10u, 11u, 14u, 15u}));

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

void test_zero_length_and_short_contexts() {
    using namespace strata::core;
    clear_all_snapkv_envs();

    SnapKvPlannerConfig cfg =
        SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u, SnapKvPrecision::K8V4);
    cfg.sink_tokens = 4u;
    cfg.recent_window_tokens = 16u;
    cfg.target_token_budget = 64u;

    // 1. Zero-length context.
    {
        const auto plan = plan_snapkv_eviction(cfg, nullptr, 0u);
        CHECK(plan.status == SnapKvStatus::Ok);
        CHECK(!plan.eviction_applied);
        CHECK(plan.zero_ssd_pass);
        CHECK(plan.retained_total_tokens == 0u);
        CHECK(plan.evicted_tokens == 0u);
        CHECK(plan.total_kv_bytes_all_softmax_layers == 0ULL);
        CHECK(plan.retained_indices.empty());
    }

    // 2. Short context strictly under budget (32 < 64): zero eviction, all tokens kept.
    {
        const std::vector<float> scores(32u, 0.1f);
        const auto plan = plan_snapkv_eviction(cfg, scores.data(), 32u);
        CHECK(plan.status == SnapKvStatus::Ok);
        CHECK(!plan.eviction_applied);
        CHECK(plan.retained_total_tokens == 32u);
        CHECK(plan.evicted_tokens == 0u);
        CHECK(plan.retained_indices.size() == 32u);
        for (std::size_t i = 0u; i < 32u; ++i) {
            CHECK(plan.retained_indices[i] == i);
        }
    }

    // 3. Exact boundary (seq_len == budget == 64): zero eviction.
    {
        const std::vector<float> scores(64u, 0.2f);
        const auto plan = plan_snapkv_eviction(cfg, scores.data(), 64u);
        CHECK(plan.status == SnapKvStatus::Ok);
        CHECK(!plan.eviction_applied);
        CHECK(plan.retained_total_tokens == 64u);
        CHECK(plan.evicted_tokens == 0u);
    }

    // 4. Over-budget with nullptr scores: safe fallback, deterministic indices, zero UB.
    {
        const auto plan = plan_snapkv_eviction(cfg, nullptr, 128u);
        CHECK(plan.status == SnapKvStatus::Ok);
        CHECK(plan.eviction_applied);
        CHECK(plan.retained_total_tokens == 64u);
        CHECK(plan.evicted_tokens == 64u);
    }

    ++g_tests_passed;
}

void test_overflow_safe_byte_accounting_and_invalid_configs() {
    using namespace strata::core;
    clear_all_snapkv_envs();

    // 1. Overflow in num_softmax_layers * num_kv_heads * per_head_bytes.
    {
        SnapKvPlannerConfig cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            1ULL * kSnapKvGiB,
            std::numeric_limits<std::uint32_t>::max(),
            std::numeric_limits<std::uint32_t>::max(),
            std::numeric_limits<std::uint32_t>::max(),
            SnapKvPrecision::BF16);
        const auto budget = compute_snapkv_vram_budget(cfg);
        CHECK(budget.status == SnapKvStatus::OverflowDetected);
    }

    // 2. Invalid zero geometry.
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(1ULL * kSnapKvGiB, 0u, 4u, 128u);
        CHECK(compute_snapkv_vram_budget(cfg).status == SnapKvStatus::InvalidConfig);
        cfg.num_softmax_layers = 12u;
        cfg.num_kv_heads = 0u;
        CHECK(compute_snapkv_vram_budget(cfg).status == SnapKvStatus::InvalidConfig);
        cfg.num_kv_heads = 4u;
        cfg.head_dim = 0u;
        CHECK(compute_snapkv_vram_budget(cfg).status == SnapKvStatus::InvalidConfig);
    }

    // 3. Custom hardware with zero cap -> InvalidConfig.
    {
        SnapKvPlannerConfig cfg{};
        cfg.hardware = SnapKvHardwareTarget::Custom;
        cfg.custom_vram_cap_bytes = 0ULL;
        CHECK(compute_snapkv_vram_budget(cfg).status == SnapKvStatus::InvalidConfig);
    }

    // 4. Reserved VRAM >= total safe cap -> InsufficientVramBudget.
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(
            kSnapKvRx7800XtSafeCapBytes, 12u, 4u, 128u, SnapKvPrecision::K8V4);
        CHECK(compute_snapkv_vram_budget(cfg).status == SnapKvStatus::InsufficientVramBudget);
    }

    ++g_tests_passed;
}


void test_adversarial_regressions() {
    using namespace strata::core;
    clear_all_snapkv_envs();
    set_env_var(kEnvSnapKvHeavyHitter, "1");

    const std::vector<float> scores(32u, 0.5f);

    // Regression 8: Fail-closed invalid enum validation (layer_kind, pooling_mode, kv_precision, hardware).
    {
        auto cfg = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u);
        cfg.layer_kind = static_cast<SnapKvLayerKind>(99);
        CHECK(plan_snapkv_eviction(cfg, scores.data(), scores.size()).status ==
              SnapKvStatus::InvalidConfig);

        auto cfg2 = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u);
        cfg2.pooling_mode = static_cast<SnapKvPoolingMode>(99);
        CHECK(plan_snapkv_eviction(cfg2, scores.data(), scores.size()).status ==
              SnapKvStatus::InvalidConfig);

        auto cfg3 = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u);
        cfg3.kv_precision = static_cast<SnapKvPrecision>(99);
        CHECK(compute_snapkv_vram_budget(cfg3).status == SnapKvStatus::InvalidConfig);

        auto cfg4 = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u);
        cfg4.hardware = static_cast<SnapKvHardwareTarget>(99);
        CHECK(compute_snapkv_vram_budget(cfg4).status == SnapKvStatus::InvalidConfig);

        std::vector<SnapKvLayerKind> bad_layers = {
            SnapKvLayerKind::FullSoftmaxAttention,
            static_cast<SnapKvLayerKind>(77),
        };
        auto base_cfg = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 2u, 4u, 128u);
        CHECK(plan_hybrid_model_snapkv(base_cfg, bad_layers, 1024u).status ==
              SnapKvStatus::InvalidConfig);
    }

    // Regression 9: Float +Inf overflow prevented in blend_snapkv_h2o_scores (a=0.2f, b=0.8f with FLT_MAX)
    // and aggregate_observation_window_scores / pool_importance_scores_1d.
    {
        const float flt_max = std::numeric_limits<float>::max();
        const std::vector<float> v_max(4u, flt_max);
        std::size_t nf = 99u;
        const auto blended = blend_snapkv_h2o_scores(v_max, v_max, 0.2f, &nf);
        CHECK(nf == 0u);
        for (float v : blended) {
            CHECK(std::isfinite(v));
            CHECK(v > 0.0f);
        }

        const std::vector<float> mat(12u, flt_max);
        const auto agg = aggregate_observation_window_scores(mat.data(), 3u, 4u, &nf);
        CHECK(nf == 0u);
        for (float v : agg) {
            CHECK(std::isfinite(v));
        }

        const auto hyb = pool_importance_scores_1d(
            v_max.data(), v_max.size(), 3u, SnapKvPoolingMode::HybridMaxAvg, &nf);
        CHECK(nf == 0u);
        for (float v : hyb) {
            CHECK(std::isfinite(v));
        }
    }

    // Regression 10: pool_importance_scores_1d with SIZE_MAX kernel_size (no i + half overflow).
    {
        const std::vector<float> s = {1.0f, 3.0f, 2.0f, 5.0f};
        std::size_t nf = 99u;
        const auto mx = pool_importance_scores_1d(
            s.data(), s.size(), std::numeric_limits<std::size_t>::max(),
            SnapKvPoolingMode::MaxPool1D, &nf);
        CHECK(nf == 0u);
        CHECK(mx.size() == 4u);
        for (float v : mx) {
            CHECK(approx_eq(v, 5.0f));
        }
        const auto av = pool_importance_scores_1d(
            s.data(), s.size(), std::numeric_limits<std::size_t>::max() - 1u,
            SnapKvPoolingMode::AvgPool1D, &nf);
        CHECK(nf == 0u);
        for (float v : av) {
            CHECK(approx_eq(v, 2.75f));
        }
    }

    // Regression 11: plan_snapkv_from_observation_window skips attn_matrix & keeps
    // sanitized_non_finite_scores == 0 on GDN bypass or invariant violations.
    {
        auto gdn_cfg = SnapKvPlannerConfig::rx7800xt_16gib(10ULL * kSnapKvGiB, 12u, 4u, 128u);
        gdn_cfg.layer_kind = SnapKvLayerKind::GdnLinearRecurrence;
        const std::vector<float> bad_mat = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
        };
        const auto p = plan_snapkv_from_observation_window(gdn_cfg, bad_mat.data(), 1u, 2u);
        CHECK(p.status == SnapKvStatus::BypassGdnLinearOnly);
        CHECK(p.gdn_state_untouched);
        CHECK(p.sanitized_non_finite_scores == 0u);
    }

    clear_all_snapkv_envs();
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_1d_pooling_accuracy_and_modes();
    test_sinks_heavy_hitters_and_sliding_window();
    test_vram_budget_16gib_and_28gib_ultralong();
    test_gdn_linear_only_bypass_and_hybrid_model();
    test_invariants_fp8_hcq8_zero_ssd();
    test_nan_inf_negative_score_safety();
    test_zero_length_and_short_contexts();
    test_overflow_safe_byte_accounting_and_invalid_configs();
    test_adversarial_regressions();

    std::printf("snapkv_heavy_hitter_planner_test: ALL %d TESTS PASSED\n", g_tests_passed);
    return 0;
}
