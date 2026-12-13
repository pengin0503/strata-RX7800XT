// engine/tests/mall_cascade_snapkv_coplanner_test.cpp
//
// Standalone C++20 unit tests for Pack 25 Lane 6 (Original Novel Hybrid #15):
// MALL-Cascade-SnapKV Co-Planner
// (3-Level Shared-Prefix MALL Pinning + Suffix-Only SnapKV Eviction).

// Include sibling headers in the same TU to prove zero ODR / symbol collisions.
#include "strata/core/cascade_shared_prefix_attention.hpp"
#include "strata/core/mall_cascade_snapkv_coplanner.hpp"
#include "strata/core/snapkv_heavy_hitter_planner.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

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

void clear_all_guard_envs() {
    using namespace strata::core;
    set_env_var(kMallCascadeSnapEnvToggle, nullptr);
    set_env_var(kMallCascadeSnapEnvKvFp8, nullptr);
    set_env_var(kMallCascadeSnapEnvHcQ8, nullptr);
    set_env_var(kMallCascadeSnapEnvAllowSsdSpill, nullptr);
    set_env_var(kMallCascadeSnapEnvZeroSsdPass, nullptr);
    set_env_var(kMallCascadeSnapEnvGdnLinearOnly, nullptr);
    set_env_var(kMallCascadeSnapEnvGdnQuantUnsafe, nullptr);
}

// 1. Dynamic runtime env toggle (default OFF, NEVER static const-cached)
void test_dynamic_env_toggle() {
    using namespace strata::core;
    clear_all_guard_envs();

    CHECK(!mall_cascade_snapkv_enabled());

    set_env_var(kMallCascadeSnapEnvToggle, "1");
    CHECK(mall_cascade_snapkv_enabled());

    set_env_var(kMallCascadeSnapEnvToggle, "0");
    CHECK(!mall_cascade_snapkv_enabled());

    set_env_var(kMallCascadeSnapEnvToggle, "true");
    CHECK(!mall_cascade_snapkv_enabled());

    set_env_var(kMallCascadeSnapEnvToggle, "");
    CHECK(!mall_cascade_snapkv_enabled());

    set_env_var(kMallCascadeSnapEnvToggle, "1");
    CHECK(mall_cascade_snapkv_enabled());

    MallCascadeSnapCoPlanner planner;
    MallCascadeSnapRequestInput req{};
    req.request_id = 1ULL;
    req.l0_slice_id = 10ULL;
    req.l1_slice_id = 20ULL;
    req.l0_tokens = 256u;
    req.l1_tokens = 1024u;
    req.l2_tokens = 512u;

    set_env_var(kMallCascadeSnapEnvToggle, "0");
    const auto off_res = planner.plan_single_if_enabled(req);
    CHECK(off_res.status == MallCascadeSnapStatus::FeatureDisabled);

    set_env_var(kMallCascadeSnapEnvToggle, "1");
    const auto on_res = planner.plan_single_if_enabled(req);
    CHECK(on_res.status == MallCascadeSnapStatus::Ok);
    CHECK(on_res.accounting.zero_ssd_pass);
    CHECK(on_res.accounting.ssd_spill_bytes == 0ULL);

    clear_all_guard_envs();
    ++g_tests_passed;
}

// 2. RX 7800 XT 52 MiB MALL pinning & RTX 3060 2.4 MiB L2 pinning + immutability
void test_mall_and_l2_prefix_pinning() {
    using namespace strata::core;
    clear_all_guard_envs();

    // Model: 32 softmax layers, 8 KV heads, head_dim 128, FP16
    // => 2 * 32 * 8 * 128 * 2 = 131,072 bytes (128 KiB) per token.
    MallCascadeSnapConfig cfg{};
    cfg.hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    cfg.model.num_softmax_layers = 32u;
    cfg.model.num_kv_heads = 8u;
    cfg.model.head_dim = 128u;
    cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;

    std::uint64_t bpt = 0ULL;
    CHECK(mall_cascade_snap_compute_bytes_per_token(cfg.model, bpt));
    CHECK(bpt == 131072ULL);

    // 52 MiB = 416 tokens at 128 KiB/token.
    // L0 = 128 tokens (16 MiB), L1_hot = 256 tokens (32 MiB, sharing=8), L1_warm = 128 tokens (16 MiB, sharing=2).
    // Total prefix = 64 MiB -> 52 MiB pinned in MALL (L0 16 MiB + L1_hot 32 MiB + 4 MiB of L1_warm),
    // 12 MiB overflow pinned in VRAM (strictly immutable, 0 evicted).
    std::vector<MallCascadeSnapPrefixSliceInput> prefixes = {
        {202ULL, MallCascadeSnapPrefixLevel::L1SharedRagCodebase, 128u, 2u},
        {100ULL, MallCascadeSnapPrefixLevel::L0SystemPrompt, 128u, 10u},
        {201ULL, MallCascadeSnapPrefixLevel::L1SharedRagCodebase, 256u, 8u},
    };
    std::vector<MallCascadeSnapRequestInput> reqs = {
        {1ULL, 100ULL, 201ULL, 128u, 256u, 1024u, {}},
    };

    MallCascadeSnapCoPlanner rx_planner(cfg);
    const auto rx_res = rx_planner.plan_batch(prefixes, reqs);
    CHECK(rx_res.status == MallCascadeSnapStatus::Ok);
    CHECK(rx_res.prefix_immutability_verified);
    CHECK(rx_res.accounting.cache_pin_budget_bytes == kMallCascadeSnapRx7800XtMallSafeBytes);
    CHECK(rx_res.accounting.cache_pinned_bytes == 52ULL * kMallCascadeSnapMiB);
    CHECK(rx_res.accounting.vram_pinned_overflow_bytes == 12ULL * kMallCascadeSnapMiB);
    CHECK(rx_res.accounting.immutable_prefix_total_bytes == 64ULL * kMallCascadeSnapMiB);
    CHECK(rx_res.pinned_slices.size() == 3u);

    // Verify ordering: L0 first, then L1_hot (sharing=8), then L1_warm (sharing=2).
    CHECK(rx_res.pinned_slices[0].slice_id == 100ULL);
    CHECK(rx_res.pinned_slices[0].residency == MallCascadeSnapResidency::MallPinnedImmutable);
    CHECK(rx_res.pinned_slices[0].evicted_tokens == 0u);

    CHECK(rx_res.pinned_slices[1].slice_id == 201ULL);
    CHECK(rx_res.pinned_slices[1].residency == MallCascadeSnapResidency::MallPinnedImmutable);
    CHECK(rx_res.pinned_slices[1].evicted_tokens == 0u);

    CHECK(rx_res.pinned_slices[2].slice_id == 202ULL);
    CHECK(rx_res.pinned_slices[2].residency == MallCascadeSnapResidency::MallPartialVramImmutable);
    CHECK(rx_res.pinned_slices[2].cache_pinned_bytes == 4ULL * kMallCascadeSnapMiB);
    CHECK(rx_res.pinned_slices[2].vram_pinned_overflow_bytes == 12ULL * kMallCascadeSnapMiB);
    CHECK(rx_res.pinned_slices[2].immutable);
    CHECK(rx_res.pinned_slices[2].evicted_tokens == 0u);

    // Now test RTX 3060 (sm_86) 2.4 MiB safe L2 budget.
    cfg.hardware = MallCascadeSnapHardwareTarget::Rtx3060;
    MallCascadeSnapCoPlanner rtx_planner(cfg);
    const auto rtx_res = rtx_planner.plan_batch(prefixes, reqs);
    CHECK(rtx_res.status == MallCascadeSnapStatus::Ok);
    CHECK(rtx_res.prefix_immutability_verified);
    CHECK(rtx_res.accounting.cache_pin_budget_bytes == kMallCascadeSnapRtx3060L2SafeBytes);
    CHECK(rtx_res.accounting.cache_pinned_bytes == kMallCascadeSnapRtx3060L2SafeBytes);
    CHECK(rtx_res.accounting.cache_pinned_bytes + rtx_res.accounting.vram_pinned_overflow_bytes ==
          rtx_res.accounting.immutable_prefix_total_bytes);
    CHECK(rtx_res.pinned_slices[0].residency == MallCascadeSnapResidency::MallPartialVramImmutable);
    CHECK(rtx_res.pinned_slices[1].residency == MallCascadeSnapResidency::VramPinnedImmutable);
    CHECK(rtx_res.pinned_slices[2].residency == MallCascadeSnapResidency::VramPinnedImmutable);
    for (const auto& ps : rtx_res.pinned_slices) {
        CHECK(ps.immutable);
        CHECK(ps.evicted_tokens == 0u);
    }

    ++g_tests_passed;
}

// 3. Suffix-only SnapKV eviction on 128K-1M sequences exceeding 16 GiB RX 7800 XT VRAM
void test_suffix_only_snapkv_128k_to_1m_rx7800xt() {
    using namespace strata::core;
    clear_all_guard_envs();

    // 16 GiB RX 7800 XT (14.5 GiB safe cap), 8 GiB reserved for weights/activations
    // => 6.5 GiB (6,656 MiB) available for KV cache.
    // Model: 32 softmax layers, 8 KV heads, head_dim 128, FP16 => 128 KiB/token.
    // 6,656 MiB / 128 KiB = 53,248 total KV tokens max in VRAM.
    MallCascadeSnapConfig cfg{};
    cfg.hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    cfg.model.num_softmax_layers = 32u;
    cfg.model.num_kv_heads = 8u;
    cfg.model.head_dim = 128u;
    cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;
    cfg.reserved_non_kv_vram_bytes = 8ULL * kMallCascadeSnapGiB;
    cfg.observation_window_tokens = 32u;
    cfg.local_window_tokens = 512u;
    cfg.pool_kernel_size = 7u;
    cfg.pool_mode = MallCascadeSnapPoolMode::MaxPool1D;

    MallCascadeSnapCoPlanner planner(cfg);

    // Case A: 128K context (L0=256, L1=1024, L2=129792 => total = 131072 = 128K).
    // L0+L1 = 1280 tokens (160 MiB; 52 MiB MALL-pinned + 108 MiB VRAM-pinned, all immutable).
    // Remaining L2 budget = 53248 - 1280 = 51968 tokens.
    MallCascadeSnapRequestInput req_128k{};
    req_128k.request_id = 128ULL;
    req_128k.l0_slice_id = 1ULL;
    req_128k.l1_slice_id = 2ULL;
    req_128k.l0_tokens = 256u;
    req_128k.l1_tokens = 1024u;
    req_128k.l2_tokens = kMallCascadeSnapContext128K - 1280u;
    req_128k.l2_observation_scores.assign(req_128k.l2_tokens, 0.01f);
    // Inject strong Heavy-Hitter cluster around L2 index 10,000 and 75,000.
    req_128k.l2_observation_scores[10000u] = 50.0f;
    req_128k.l2_observation_scores[75000u] = 80.0f;

    const auto res_128k = planner.plan_single(req_128k, 4u, 2u);
    CHECK(res_128k.status == MallCascadeSnapStatus::Ok);
    CHECK(res_128k.prefix_immutability_verified);
    CHECK(res_128k.accounting.zero_ssd_pass);
    CHECK(res_128k.accounting.ssd_spill_bytes == 0ULL);
    CHECK(res_128k.accounting.within_vram_budget);
    CHECK(res_128k.suffix_plans.size() == 1u);

    const auto& sp = res_128k.suffix_plans[0];
    CHECK(sp.eviction_triggered);
    CHECK(sp.l0_immutable_tokens == 256u);
    CHECK(sp.l1_immutable_tokens == 1024u);
    CHECK(sp.l2_retained_tokens == 51968u);
    CHECK(sp.l2_evicted_tokens == req_128k.l2_tokens - 51968u);
    CHECK(sp.l2_local_window_tokens == 512u);
    CHECK(sp.l2_heavy_hitter_tokens == 51968u - 512u);
    CHECK(sp.retained_l2_local_indices.size() == sp.l2_retained_tokens);
    CHECK(sp.retained_l2_global_indices.size() == sp.l2_retained_tokens);

    // Strictly ascending and strictly in L2 global range [1280, 131072).
    for (std::size_t i = 0u; i < sp.retained_l2_local_indices.size(); ++i) {
        CHECK(sp.retained_l2_global_indices[i] == 1280u + sp.retained_l2_local_indices[i]);
        if (i > 0u) {
            CHECK(sp.retained_l2_local_indices[i] > sp.retained_l2_local_indices[i - 1u]);
        }
    }

    // Heavy-hitter peaks and their MaxPool neighbors must be retained.
    CHECK(std::binary_search(sp.retained_l2_local_indices.begin(),
                             sp.retained_l2_local_indices.end(), 10000u));
    CHECK(std::binary_search(sp.retained_l2_local_indices.begin(),
                             sp.retained_l2_local_indices.end(), 10001u));
    CHECK(std::binary_search(sp.retained_l2_local_indices.begin(),
                             sp.retained_l2_local_indices.end(), 75000u));
    // Local window tail must be retained.
    CHECK(sp.retained_l2_local_indices.back() == req_128k.l2_tokens - 1u);
    CHECK(std::binary_search(sp.retained_l2_local_indices.begin(),
                             sp.retained_l2_local_indices.end(),
                             req_128k.l2_tokens - 512u));

    // Exact byte accounting verification.
    CHECK(res_128k.accounting.total_post_eviction_kv_bytes ==
          res_128k.accounting.immutable_prefix_total_bytes +
              res_128k.accounting.l2_post_eviction_total_bytes);
    CHECK(res_128k.accounting.total_post_eviction_kv_bytes == 53248ULL * 131072ULL);
    CHECK(res_128k.accounting.total_post_eviction_kv_bytes <=
          res_128k.accounting.available_kv_vram_budget_bytes);
    CHECK(res_128k.accounting.primary_gpu_kv_bytes ==
          res_128k.accounting.total_post_eviction_kv_bytes);
    CHECK(res_128k.accounting.secondary_gpu_kv_bytes == 0ULL);

    // Case B: 1M context (1,048,576 tokens) with AvgPool1D on RX 7800 XT.
    cfg.pool_mode = MallCascadeSnapPoolMode::AvgPool1D;
    planner.set_config(cfg);

    MallCascadeSnapRequestInput req_1m{};
    req_1m.request_id = 1000ULL;
    req_1m.l0_slice_id = 1ULL;
    req_1m.l1_slice_id = 2ULL;
    req_1m.l0_tokens = 128u;
    req_1m.l1_tokens = 256u;
    req_1m.l2_tokens = kMallCascadeSnapContext1M - 384u;
    req_1m.l2_observation_scores.assign(req_1m.l2_tokens, 0.001f);
    for (std::size_t j = 500000u; j < 500010u; ++j) {
        req_1m.l2_observation_scores[j] = 100.0f;
    }

    const auto res_1m = planner.plan_single(req_1m, 8u, 4u);
    CHECK(res_1m.status == MallCascadeSnapStatus::Ok);
    CHECK(res_1m.prefix_immutability_verified);
    CHECK(res_1m.accounting.within_vram_budget);
    CHECK(res_1m.accounting.zero_ssd_pass);
    CHECK(res_1m.accounting.ssd_spill_bytes == 0ULL);
    // L0+L1 = 384 tokens = 48 MiB -> fits 100% inside 52 MiB MALL!
    CHECK(res_1m.accounting.cache_pinned_bytes == 48ULL * kMallCascadeSnapMiB);
    CHECK(res_1m.accounting.vram_pinned_overflow_bytes == 0ULL);
    CHECK(res_1m.suffix_plans[0].eviction_triggered);
    CHECK(res_1m.suffix_plans[0].l2_retained_tokens == 53248u - 384u);
    CHECK(std::binary_search(res_1m.suffix_plans[0].retained_l2_local_indices.begin(),
                             res_1m.suffix_plans[0].retained_l2_local_indices.end(),
                             500005u));
    CHECK(res_1m.accounting.total_post_eviction_kv_bytes == 53248ULL * 131072ULL);

    ++g_tests_passed;
}

// 4. Dual-GPU 28 GiB (gfx1101 + sm_86) multi-request batch co-planning & exact byte split
void test_dual_gpu_28g_batch_exact_accounting() {
    using namespace strata::core;
    clear_all_guard_envs();

    // 28 GiB Dual-GPU (25.5 GiB safe cap = 26,112 MiB), 10 GiB reserved for weights
    // => 15.5 GiB (15,872 MiB) available for KV cache.
    // Model: Q8_0 KV, 32 layers, 8 KV heads, head_dim 128:
    // kv_elems_per_layer = 2 * 8 * 128 = 2048 -> 64 blocks * 34 bytes = 2176 bytes/layer
    // => 32 * 2176 = 69,632 bytes/token.
    MallCascadeSnapConfig cfg{};
    cfg.hardware = MallCascadeSnapHardwareTarget::DualGpu28G;
    cfg.model.num_softmax_layers = 32u;
    cfg.model.num_kv_heads = 8u;
    cfg.model.head_dim = 128u;
    cfg.model.kv_dtype = MallCascadeSnapKvDtype::Q8_0;
    cfg.reserved_non_kv_vram_bytes = 10ULL * kMallCascadeSnapGiB;
    cfg.local_window_tokens = 256u;

    std::uint64_t bpt = 0ULL;
    CHECK(mall_cascade_snap_compute_bytes_per_token(cfg.model, bpt));
    CHECK(bpt == 69632ULL);

    // Shared L0 (512 tokens) + Shared L1 (2048 tokens) shared by 3 concurrent 128K requests.
    std::vector<MallCascadeSnapPrefixSliceInput> prefixes = {
        {1ULL, MallCascadeSnapPrefixLevel::L0SystemPrompt, 512u, 3u},
        {2ULL, MallCascadeSnapPrefixLevel::L1SharedRagCodebase, 2048u, 3u},
    };
    std::vector<MallCascadeSnapRequestInput> batch(3u);
    for (std::size_t i = 0u; i < 3u; ++i) {
        batch[i].request_id = 100ULL + i;
        batch[i].l0_slice_id = 1ULL;
        batch[i].l1_slice_id = 2ULL;
        batch[i].l0_tokens = 512u;
        batch[i].l1_tokens = 2048u;
        batch[i].l2_tokens = kMallCascadeSnapContext128K;
        batch[i].l2_observation_scores.assign(batch[i].l2_tokens, 0.05f);
        batch[i].l2_observation_scores[4096u + i * 100u] = 25.0f;
    }

    MallCascadeSnapCoPlanner planner(cfg);
    const auto res = planner.plan_batch(prefixes, batch);
    CHECK(res.status == MallCascadeSnapStatus::Ok);
    CHECK(res.prefix_immutability_verified);
    CHECK(res.accounting.zero_ssd_pass);
    CHECK(res.accounting.ssd_spill_bytes == 0ULL);
    CHECK(res.accounting.within_vram_budget);
    CHECK(res.accounting.hardware_vram_safe_cap_bytes == kMallCascadeSnapDualGpuVramSafeBytes);
    CHECK(res.accounting.cache_pin_budget_bytes == kMallCascadeSnapDualGpuCacheSafeBytes);

    // Shared L0+L1 bytes counted ONCE across all 3 requests.
    const std::uint64_t expected_prefix_bytes = (512ULL + 2048ULL) * bpt;
    CHECK(res.accounting.immutable_prefix_total_bytes == expected_prefix_bytes);

    std::uint64_t sum_l2_post_bytes = 0ULL;
    for (std::size_t i = 0u; i < 3u; ++i) {
        const auto& sp = res.suffix_plans[i];
        CHECK(sp.eviction_triggered);
        CHECK(sp.l0_immutable_tokens == 512u);
        CHECK(sp.l1_immutable_tokens == 2048u);
        CHECK(sp.l2_retained_tokens > 0u);
        CHECK(sp.l2_retained_tokens < sp.l2_input_tokens);
        CHECK(std::binary_search(sp.retained_l2_local_indices.begin(),
                                 sp.retained_l2_local_indices.end(),
                                 4096u + i * 100u));
        sum_l2_post_bytes += sp.l2_post_eviction_bytes;
    }

    CHECK(res.accounting.l2_post_eviction_total_bytes == sum_l2_post_bytes);
    CHECK(res.accounting.total_post_eviction_kv_bytes == expected_prefix_bytes + sum_l2_post_bytes);
    CHECK(res.accounting.total_post_eviction_kv_bytes <= res.accounting.available_kv_vram_budget_bytes);

    // Exact Dual-GPU split invariant: gfx1101 + sm_86 == total, each within device safe cap.
    CHECK(res.accounting.primary_gpu_kv_bytes + res.accounting.secondary_gpu_kv_bytes ==
          res.accounting.total_post_eviction_kv_bytes);
    CHECK(res.accounting.primary_gpu_kv_bytes > 0ULL);
    CHECK(res.accounting.secondary_gpu_kv_bytes > 0ULL);
    CHECK(res.accounting.primary_gpu_kv_bytes <= kMallCascadeSnapRx7800XtVramSafeBytes);
    CHECK(res.accounting.secondary_gpu_kv_bytes <= kMallCascadeSnapRtx3060VramSafeBytes);

    ++g_tests_passed;
}

// 5. Strict Guards: GDN Linear-Only bypass, FP8=0, HC_Q8=0, 0-SSD PASS
void test_strict_safety_guards() {
    using namespace strata::core;
    clear_all_guard_envs();

    MallCascadeSnapRequestInput req{};
    req.request_id = 7ULL;
    req.l0_tokens = 128u;
    req.l1_tokens = 256u;
    req.l2_tokens = 4096u;

    // 5a. GDN Linear-Only bypass
    {
        MallCascadeSnapConfig cfg{};
        cfg.layer_kind = MallCascadeSnapLayerKind::GdnLinearRecurrence;
        MallCascadeSnapCoPlanner planner(cfg);
        const auto res = planner.plan_single(req);
        CHECK(res.status == MallCascadeSnapStatus::GdnLinearBypass);
        CHECK(res.gdn_linear_bypassed);
        CHECK(res.suffix_plans.empty());
        CHECK(res.accounting.zero_ssd_pass);
        CHECK(res.accounting.ssd_spill_bytes == 0ULL);
    }

    // 5b. FP8 KV rejection (dtype, flag, and env)
    {
        MallCascadeSnapConfig cfg{};
        cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp8E4M3;
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Fp8Rejected);

        cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp8E5M2;
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Fp8Rejected);

        cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;
        cfg.request_fp8_kv = true;
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Fp8Rejected);

        cfg.request_fp8_kv = false;
        set_env_var(kMallCascadeSnapEnvKvFp8, "1");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Fp8Rejected);

        set_env_var(kMallCascadeSnapEnvKvFp8, "e4m3");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Fp8Rejected);

        set_env_var(kMallCascadeSnapEnvKvFp8, "0");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Ok);
        clear_all_guard_envs();
    }

    // 5c. HC Q8 rejection (dtype, flag, and env)
    {
        MallCascadeSnapConfig cfg{};
        cfg.model.kv_dtype = MallCascadeSnapKvDtype::HcQ8;
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::HcQ8Rejected);

        cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;
        cfg.request_hc_q8 = true;
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::HcQ8Rejected);

        cfg.request_hc_q8 = false;
        set_env_var(kMallCascadeSnapEnvHcQ8, "1");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::HcQ8Rejected);

        set_env_var(kMallCascadeSnapEnvHcQ8, "0");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Ok);
        clear_all_guard_envs();
    }

    // 5d. 0-SSD PASS enforcement (flag and env)
    {
        MallCascadeSnapConfig cfg{};
        cfg.allow_ssd_spill = true;
        const auto res_flag = MallCascadeSnapCoPlanner(cfg).plan_single(req);
        CHECK(res_flag.status == MallCascadeSnapStatus::SsdSpillRejected);
        CHECK(!res_flag.accounting.zero_ssd_pass);

        cfg.allow_ssd_spill = false;
        set_env_var(kMallCascadeSnapEnvAllowSsdSpill, "1");
        const auto res_env = MallCascadeSnapCoPlanner(cfg).plan_single(req);
        CHECK(res_env.status == MallCascadeSnapStatus::SsdSpillRejected);
        clear_all_guard_envs();
    }

    ++g_tests_passed;
}

// 6. Edge cases: NaN/Inf sanitization, no-op short context, prefix exceeds VRAM, invalid config
void test_edge_cases_and_sanitization() {
    using namespace strata::core;
    clear_all_guard_envs();

    MallCascadeSnapConfig cfg{};
    cfg.hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    cfg.model.num_softmax_layers = 32u;
    cfg.model.num_kv_heads = 8u;
    cfg.model.head_dim = 128u;
    cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;  // 128 KiB/token
    cfg.custom_kv_vram_budget_bytes = 64ULL * kMallCascadeSnapMiB;  // 512 tokens max
    cfg.local_window_tokens = 32u;
    cfg.pool_kernel_size = 5u;

    // 6a. NaN / +Inf / -Inf / negative score sanitization
    {
        MallCascadeSnapRequestInput req{};
        req.request_id = 42ULL;
        req.l0_tokens = 64u;
        req.l1_tokens = 64u;
        req.l2_tokens = 1000u;  // Budget allows 512 - 128 = 384 L2 tokens
        req.l2_observation_scores.assign(1000u, 0.1f);
        req.l2_observation_scores[10u] = std::numeric_limits<float>::quiet_NaN();
        req.l2_observation_scores[20u] = std::numeric_limits<float>::infinity();
        req.l2_observation_scores[30u] = -std::numeric_limits<float>::infinity();
        req.l2_observation_scores[40u] = -999.0f;
        req.l2_observation_scores[500u] = 42.0f;  // Valid Heavy-Hitter peak

        const auto res = MallCascadeSnapCoPlanner(cfg).plan_single(req);
        CHECK(res.status == MallCascadeSnapStatus::Ok);
        CHECK(res.suffix_plans[0].eviction_triggered);
        CHECK(res.suffix_plans[0].l2_retained_tokens == 384u);
        CHECK(std::binary_search(res.suffix_plans[0].retained_l2_local_indices.begin(),
                                 res.suffix_plans[0].retained_l2_local_indices.end(),
                                 500u));
    }

    // 6b. Immutable prefix exceeds KV VRAM budget -> fail cleanly without evicting prefix
    {
        MallCascadeSnapRequestInput req{};
        req.request_id = 43ULL;
        req.l0_tokens = 300u;
        req.l1_tokens = 300u;  // 600 tokens = 75 MiB > 64 MiB KV budget
        req.l2_tokens = 100u;

        const auto res = MallCascadeSnapCoPlanner(cfg).plan_single(req);
        CHECK(res.status == MallCascadeSnapStatus::PrefixExceedsVramBudget);
        CHECK(!res.accounting.within_vram_budget);
        CHECK(res.accounting.ssd_spill_bytes == 0ULL);
        CHECK(res.accounting.zero_ssd_pass);
    }

    // 6c. Short context fitting within budget -> zero eviction
    {
        MallCascadeSnapRequestInput req{};
        req.request_id = 44ULL;
        req.l0_tokens = 64u;
        req.l1_tokens = 64u;
        req.l2_tokens = 128u;  // 256 tokens total = 32 MiB <= 64 MiB

        const auto res = MallCascadeSnapCoPlanner(cfg).plan_single(req);
        CHECK(res.status == MallCascadeSnapStatus::Ok);
        CHECK(!res.suffix_plans[0].eviction_triggered);
        CHECK(res.suffix_plans[0].l2_evicted_tokens == 0u);
        CHECK(res.suffix_plans[0].l2_retained_tokens == 128u);
        CHECK(res.accounting.l2_reclaimed_total_bytes == 0ULL);
    }

    // 6d. Invalid configs
    {
        MallCascadeSnapConfig bad = cfg;
        bad.model.num_softmax_layers = 0u;
        CHECK(MallCascadeSnapCoPlanner(bad).plan_single({}).status ==
              MallCascadeSnapStatus::InvalidConfig);

        bad = cfg;
        bad.pool_kernel_size = 0u;
        CHECK(MallCascadeSnapCoPlanner(bad).plan_single({}).status ==
              MallCascadeSnapStatus::InvalidConfig);

        bad = cfg;
        bad.dual_gpu_primary_kv_fraction = std::numeric_limits<double>::quiet_NaN();
        CHECK(MallCascadeSnapCoPlanner(bad).plan_single({}).status ==
              MallCascadeSnapStatus::InvalidConfig);

        // Passing an L2 slice as an immutable shared prefix must be rejected.
        std::vector<MallCascadeSnapPrefixSliceInput> bad_slices = {
            {99ULL, MallCascadeSnapPrefixLevel::L2UniqueSuffix, 128u, 1u},
        };
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_batch(bad_slices, {}).status ==
              MallCascadeSnapStatus::InvalidConfig);
    }

    ++g_tests_passed;
}

}  // namespace

void test_pack26_adversarial_regressions() {
    using namespace strata::core;
    clear_all_guard_envs();

    MallCascadeSnapConfig cfg{};
    cfg.hardware = MallCascadeSnapHardwareTarget::Rx7800Xt;
    cfg.model.num_softmax_layers = 32u;
    cfg.model.num_kv_heads = 8u;
    cfg.model.head_dim = 128u;
    cfg.model.kv_dtype = MallCascadeSnapKvDtype::Fp16;

    // 1. Overflow in l2_tokens * bytes_per_token must return ArithmeticOverflow
    {
        MallCascadeSnapRequestInput req{};
        req.request_id = 1ULL;
        req.l2_tokens = static_cast<std::size_t>(1ULL << 50);
        const auto res = MallCascadeSnapCoPlanner(cfg).plan_batch({}, {req});
        CHECK(res.status == MallCascadeSnapStatus::ArithmeticOverflow);
    }

    // 2. Overflow in l0 + l1 + l2 token sum must return ArithmeticOverflow
    {
        MallCascadeSnapRequestInput req{};
        req.request_id = 2ULL;
        req.l0_tokens = std::numeric_limits<std::size_t>::max();
        req.l1_tokens = 1u;
        req.l2_tokens = 16u;
        const auto res = MallCascadeSnapCoPlanner(cfg).plan_batch({}, {req});
        CHECK(res.status == MallCascadeSnapStatus::ArithmeticOverflow);
    }

    // 3. Large kernel_size (SIZE_MAX) in 1D MaxPool & AvgPool must not overflow i + half_right
    {
        const std::vector<float> scores = {1.0f, 3.0f, 2.0f, 4.0f};
        const auto max_p = mall_cascade_snap_pool_scores_1d(
            scores, scores.size(), std::numeric_limits<std::size_t>::max(),
            MallCascadeSnapPoolMode::MaxPool1D);
        const auto avg_p = mall_cascade_snap_pool_scores_1d(
            scores, scores.size(), std::numeric_limits<std::size_t>::max(),
            MallCascadeSnapPoolMode::AvgPool1D);
        CHECK(max_p.size() == 4u && avg_p.size() == 4u);
        for (std::size_t i = 0u; i < 4u; ++i) {
            CHECK(max_p[i] == 4.0f);
            CHECK(std::fabs(avg_p[i] - 2.5f) < 1e-5f);
        }
    }

    // 4. Subnormal scores must be flushed to 0.0f
    {
        const float denorm = std::numeric_limits<float>::denorm_min();
        CHECK(mall_cascade_snap_detail::sanitize_score(denorm) == 0.0f);
        const std::vector<float> scores = {denorm, denorm, 1.0f};
        const auto pooled = mall_cascade_snap_pool_scores_1d(
            scores, 3u, 1u, MallCascadeSnapPoolMode::MaxPool1D);
        CHECK(pooled[0] == 0.0f && pooled[1] == 0.0f && pooled[2] == 1.0f);
    }

    // 5. Fail-closed STRATA_ZERO_SSD_PASS=0 and STRATA_GDN_LINEAR_ONLY=0 / STRATA_GDN_QUANT_UNSAFE=1
    {
        MallCascadeSnapRequestInput req{};
        req.l2_tokens = 64u;
        set_env_var(kMallCascadeSnapEnvZeroSsdPass, "0");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::SsdSpillRejected);
        set_env_var(kMallCascadeSnapEnvZeroSsdPass, "1");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::Ok);

        set_env_var(kMallCascadeSnapEnvGdnLinearOnly, "0");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::InvalidConfig);
        set_env_var(kMallCascadeSnapEnvGdnLinearOnly, "1");
        set_env_var(kMallCascadeSnapEnvGdnQuantUnsafe, "1");
        CHECK(MallCascadeSnapCoPlanner(cfg).plan_single(req).status ==
              MallCascadeSnapStatus::InvalidConfig);
        clear_all_guard_envs();
    }

    ++g_tests_passed;
}

int main() {
    test_dynamic_env_toggle();
    test_mall_and_l2_prefix_pinning();
    test_suffix_only_snapkv_128k_to_1m_rx7800xt();
    test_dual_gpu_28g_batch_exact_accounting();
    test_strict_safety_guards();
    test_edge_cases_and_sanitization();
    test_pack26_adversarial_regressions();

    std::cout << "ALL MALL-Cascade-SnapKV Co-Planner TESTS PASSED ("
              << g_tests_passed << "/7 suites)\n";
    return 0;
}
