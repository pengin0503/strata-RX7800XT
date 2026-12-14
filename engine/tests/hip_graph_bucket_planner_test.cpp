// SPDX-License-Identifier: MIT
// engine/tests/hip_graph_bucket_planner_test.cpp
//
// Pack 26 Lane 3 — 100% Model-Agnostic SOTA Import (Wave 8-1):
// Standalone C++20 unit test suite for HIP/CUDA Graph Bucket Capture & Replay Planner.

#include "strata/core/batch_graph_key.hpp"
#include "strata/core/hip_graph_bucket_planner.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail_check(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)                        \
    do {                                   \
        if (!(expr)) {                     \
            fail_check(#expr, __LINE__);   \
        }                                  \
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

void reset_all_env() {
    using namespace strata::core;
    set_env_var(kHipGraphBucketEnvVar, nullptr);
    set_env_var(kHipGraphBucketHcQ8EnvVar, nullptr);
    set_env_var(kHipGraphBucketKvFp8EnvVar, nullptr);
    set_env_var(kHipGraphBucketZeroSsdPassEnvVar, nullptr);
    set_env_var(kHipGraphBucketAllowSsdSpillEnvVar, nullptr);
    set_env_var(kHipGraphBucketGdnLinearOnlyEnvVar, nullptr);
    set_env_var(kHipGraphBucketShapeCacheEnvVar, nullptr);
    set_env_var(kHipGraphBucketMaxShapesEnvVar, nullptr);
    set_env_var("STRATA_HIP_GRAPH", nullptr);
}

strata::core::HipGraphBucketRequest make_valid_req(
    std::uint32_t batch = 4u,
    std::uint32_t kv_len = 1024u,
    std::uint32_t num_kernels = 240u,
    std::uint64_t topo_sig = 0xA1B2C3D4ULL) {
    strata::core::HipGraphBucketRequest req{};
    req.arch_family = strata::core::HipGraphBucketArchFamily::GQA;
    req.batch_size = batch;
    req.kv_seq_len = kv_len;
    req.num_kernels = num_kernels;
    req.topology_signature = topo_sig;
    req.stream_mask = 1u;
    req.kv_dtype = strata::core::HipGraphBucketKvDtype::Fp16;
    req.hc_q8_requested = false;
    req.ssd_spill_bytes = 0u;
    req.allow_ssd_spill = false;
    return req;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    reset_all_env();

    // Default OFF
    CHECK(!hip_graph_bucket_enabled());

    set_env_var(kHipGraphBucketEnvVar, "");
    CHECK(!hip_graph_bucket_enabled());
    set_env_var(kHipGraphBucketEnvVar, "0");
    CHECK(!hip_graph_bucket_enabled());
    set_env_var(kHipGraphBucketEnvVar, "false");
    CHECK(!hip_graph_bucket_enabled());
    set_env_var(kHipGraphBucketEnvVar, "true");
    CHECK(!hip_graph_bucket_enabled());
    set_env_var(kHipGraphBucketEnvVar, "2");
    CHECK(!hip_graph_bucket_enabled());

    HipGraphBucketPlanner planner(
        hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101));
    const auto req = make_valid_req();

    {
        const auto dec = planner.plan_step(req);
        CHECK(!dec.env_enabled);
        CHECK(dec.action == HipGraphBucketAction::BypassEnvDisabled);
        CHECK(dec.reason == HipGraphBucketFallbackReason::EnvDisabled);
        CHECK(dec.ssd_spill_bytes == 0u);
    }

    // Flip ON at runtime (proves NO static-const caching)
    set_env_var(kHipGraphBucketEnvVar, "1");
    CHECK(hip_graph_bucket_enabled());
    {
        const auto dec = planner.plan_step(req);
        CHECK(dec.env_enabled);
        CHECK(dec.invariants_ok);
        CHECK(dec.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(dec.graph_handle_id == 1u);
    }

    // Flip OFF again at runtime
    set_env_var(kHipGraphBucketEnvVar, "0");
    CHECK(!hip_graph_bucket_enabled());
    {
        const auto dec = planner.plan_step(req);
        CHECK(!dec.env_enabled);
        CHECK(dec.action == HipGraphBucketAction::BypassEnvDisabled);
    }

    // Flip ON again -> should hit cached graph #1
    set_env_var(kHipGraphBucketEnvVar, "1");
    CHECK(hip_graph_bucket_enabled());
    {
        const auto dec = planner.plan_step(req);
        CHECK(dec.env_enabled);
        CHECK(dec.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(dec.cache_hit);
        CHECK(dec.graph_handle_id == 1u);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_hard_invariants_hc_q8_kv_fp8_zero_ssd() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    HipGraphBucketPlanner planner(
        hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101));

    // 1. STRATA_HC_Q8=1 env violation
    set_env_var(kHipGraphBucketHcQ8EnvVar, "1");
    CHECK(!hip_graph_bucket_hc_q8_invariant_ok());
    {
        const auto dec = planner.plan_step(make_valid_req());
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::HcQ8InvariantViolation);
        CHECK(!dec.invariants_ok);
    }
    set_env_var(kHipGraphBucketHcQ8EnvVar, "0");
    CHECK(hip_graph_bucket_hc_q8_invariant_ok());

    // 1b. Request-level hc_q8_requested violation
    {
        auto req = make_valid_req();
        req.hc_q8_requested = true;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::HcQ8InvariantViolation);
    }

    // 2. STRATA_KV_FP8=1 env violation
    set_env_var(kHipGraphBucketKvFp8EnvVar, "1");
    CHECK(!hip_graph_bucket_kv_fp8_invariant_ok());
    {
        const auto dec = planner.plan_step(make_valid_req());
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::KvFp8InvariantViolation);
        CHECK(!dec.invariants_ok);
    }
    set_env_var(kHipGraphBucketKvFp8EnvVar, "0");
    CHECK(hip_graph_bucket_kv_fp8_invariant_ok());

    // 2b. Request-level FP8 KV dtype violation (E4M3 and E5M2)
    {
        auto req = make_valid_req();
        req.kv_dtype = HipGraphBucketKvDtype::Fp8E4M3;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::KvFp8InvariantViolation);
    }
    {
        auto req = make_valid_req();
        req.kv_dtype = HipGraphBucketKvDtype::Fp8E5M2;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::KvFp8InvariantViolation);
    }

    // 3. 0-SSD PASS enforcement
    {
        auto req = make_valid_req();
        req.ssd_spill_bytes = 4096u;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::SsdSpillInvariantViolation);
        CHECK(dec.ssd_spill_bytes == 0u);
    }
    {
        auto req = make_valid_req();
        req.allow_ssd_spill = true;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::SsdSpillInvariantViolation);
        CHECK(dec.ssd_spill_bytes == 0u);
    }

    const auto st = planner.stats();
    CHECK(st.invariant_rejections == 7u);
    CHECK(st.ssd_spill_bytes == 0u);
    CHECK(st.entry_count == 0u);

    reset_all_env();
    ++g_tests_passed;
}

void test_batch_and_kv_buckets_with_exact_pad_guard() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    // Verify all 7 standard batch buckets: {1, 2, 4, 8, 16, 32, 64}
    auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
    cfg.max_pad_ratio = 0.50;

    for (std::uint32_t b : kHipGraphBucketBatchSizes) {
        const auto sel = hip_graph_bucket_select_bucket(cfg, b, 1024u);
        CHECK(sel.valid);
        CHECK(sel.bucket_batch == b);
        CHECK(sel.bucket_kv_len == 1024u);
        CHECK(std::fabs(sel.batch_pad_ratio) < 1e-12);
        CHECK(std::fabs(sel.kv_pad_ratio) < 1e-12);
        CHECK(std::fabs(sel.combined_pad_ratio) < 1e-12);
    }

    // Batch=3 -> bucket=4 (pad=1/3=0.3333), KV=1000 -> bucket=1024 (pad=24/1000=0.024)
    // Combined = (4*1024 - 3*1000) / 3000 = 1096 / 3000 = 0.365333 <= 0.50 -> PASS
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 3u, 1000u);
        CHECK(sel.valid);
        CHECK(sel.bucket_batch == 4u);
        CHECK(sel.bucket_kv_len == 1024u);
        CHECK(std::fabs(sel.batch_pad_ratio - (1.0 / 3.0)) < 1e-9);
        CHECK(std::fabs(sel.kv_pad_ratio - 0.024) < 1e-9);
        CHECK(std::fabs(sel.combined_pad_ratio - (1096.0 / 3000.0)) < 1e-9);
        CHECK(sel.pad_ratio_ok);
    }

    // Batch=5 -> bucket=8 (pad=3/5=0.60 > 0.50) -> FAIL PaddingWasteExceeded
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 5u, 1024u);
        CHECK(!sel.valid);
        CHECK(!sel.pad_ratio_ok);
        CHECK(sel.reject_reason == HipGraphBucketFallbackReason::PaddingWasteExceeded);
        CHECK(std::fabs(sel.combined_pad_ratio - 0.60) < 1e-9);
    }

    // Batch=4 (exact), KV=513 -> bucket=1024 (pad=511/513=0.996 > 0.50) -> FAIL PaddingWasteExceeded
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 4u, 513u);
        CHECK(!sel.valid);
        CHECK(!sel.pad_ratio_ok);
        CHECK(sel.reject_reason == HipGraphBucketFallbackReason::PaddingWasteExceeded);
    }

    // Exact boundary: Batch=2 (exact), KV=683 -> bucket=1024 (341/683 = 0.49926 <= 0.50) -> PASS
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 2u, 683u);
        CHECK(sel.valid);
        CHECK(sel.pad_ratio_ok);
    }

    // Exceeds max batch bucket (65 > 64)
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 65u, 1024u);
        CHECK(!sel.valid);
        CHECK(sel.reject_reason == HipGraphBucketFallbackReason::BatchExceedsMaxBucket);
    }

    // Exceeds max KV bucket (200000 > 131072)
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 4u, 200000u);
        CHECK(!sel.valid);
        CHECK(sel.reject_reason == HipGraphBucketFallbackReason::KvExceedsMaxBucket);
    }

    // Linear KV quantum step mode (step=256)
    {
        auto qcfg = cfg;
        qcfg.kv_quantum_step = 256u;
        qcfg.kv_quantum_max = 16384u;
        const auto sel = hip_graph_bucket_select_bucket(qcfg, 4u, 520u);
        CHECK(sel.valid);
        CHECK(sel.bucket_batch == 4u);
        CHECK(sel.bucket_kv_len == 768u); // 256 * 3
        CHECK(sel.combined_pad_ratio <= 0.50);
    }

    // Custom KV buckets
    {
        auto ccfg = cfg;
        ccfg.custom_kv_buckets = {128u, 384u, 768u, 1536u};
        const auto sel = hip_graph_bucket_select_bucket(ccfg, 8u, 700u);
        CHECK(sel.valid);
        CHECK(sel.bucket_kv_len == 768u);
    }

    // kv_seq_len == 0 edge case (no division by zero)
    {
        const auto sel = hip_graph_bucket_select_bucket(cfg, 4u, 0u);
        CHECK(sel.valid);
        CHECK(sel.bucket_batch == 4u);
        CHECK(sel.bucket_kv_len == 0u);
        CHECK(std::fabs(sel.combined_pad_ratio) < 1e-12);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_bounded_lru_cache_rx7800xt_and_rtx3060() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    // 1. RX 7800 XT (16 GiB hipGraph) with tight 3 MiB metadata budget, 1 MiB per graph -> holds 3 graphs
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        CHECK(cfg.vram_metadata_budget_bytes == kHipGraphBucketRx7800XtDefaultBudgetBytes);
        cfg.vram_metadata_budget_bytes = 3ULL << 20; // 3 MiB
        cfg.max_cached_graphs = 16u;

        HipGraphBucketPlanner planner(cfg);
        constexpr std::uint64_t kOneMiB = 1ULL << 20;

        auto r1 = make_valid_req(1u, 1024u, 200u, 0x1001ULL);
        r1.explicit_graph_meta_bytes = kOneMiB;
        auto r2 = make_valid_req(2u, 1024u, 200u, 0x1001ULL);
        r2.explicit_graph_meta_bytes = kOneMiB;
        auto r3 = make_valid_req(4u, 1024u, 200u, 0x1001ULL);
        r3.explicit_graph_meta_bytes = kOneMiB;
        auto r4 = make_valid_req(8u, 1024u, 200u, 0x1001ULL);
        r4.explicit_graph_meta_bytes = kOneMiB;

        const auto d1 = planner.plan_step(r1);
        const auto d2 = planner.plan_step(r2);
        const auto d3 = planner.plan_step(r3);
        CHECK(d1.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(d2.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(d3.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.stats().current_vram_bytes == 3ULL * kOneMiB);
        CHECK(planner.stats().evictions == 0u);

        // Touch r1 so r1 becomes MRU; r2 is now LRU!
        const auto d1_hit = planner.plan_step(r1);
        CHECK(d1_hit.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(d1_hit.cache_hit);
        CHECK(d1_hit.graph_handle_id == d1.graph_handle_id);

        // Insert r4 -> must evict r2 (LRU), keeping r1 and r3
        const auto d4 = planner.plan_step(r4);
        CHECK(d4.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(d4.evicted_count_this_step == 1u);
        CHECK(planner.contains(d1.key));
        CHECK(!planner.contains(d2.key));
        CHECK(planner.contains(d3.key));
        CHECK(planner.contains(d4.key));
        CHECK(planner.stats().current_vram_bytes <= cfg.vram_metadata_budget_bytes);
        CHECK(planner.stats().evictions == 1u);

        // Oversized single graph (4 MiB > 3 MiB budget) -> eager fallback, zero cache thrashing
        auto r_huge = make_valid_req(16u, 1024u, 200u, 0x1001ULL);
        r_huge.explicit_graph_meta_bytes = 4ULL << 20;
        const auto d_huge = planner.plan_step(r_huge);
        CHECK(d_huge.action == HipGraphBucketAction::FallbackEager);
        CHECK(d_huge.reason == HipGraphBucketFallbackReason::GraphExceedsVramBudget);
        CHECK(planner.stats().entry_count == 3u);
        CHECK(planner.contains(d1.key));
        CHECK(planner.contains(d3.key));
        CHECK(planner.contains(d4.key));

        // Topology invalidation
        const std::size_t removed = planner.invalidate_by_topology(0x1001ULL);
        CHECK(removed == 3u);
        CHECK(planner.stats().entry_count == 0u);
        CHECK(planner.stats().current_vram_bytes == 0u);
    }

    // 2. RTX 3060 (12 GiB cudaGraph) with max_cached_graphs = 2 cap
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::CudaRtx3060Sm86);
        CHECK(cfg.vram_metadata_budget_bytes == kHipGraphBucketRtx3060DefaultBudgetBytes);
        cfg.max_cached_graphs = 2u;

        HipGraphBucketPlanner planner(cfg);
        const auto a = planner.plan_step(make_valid_req(1u, 2048u, 180u, 0x2001ULL));
        const auto b = planner.plan_step(make_valid_req(2u, 2048u, 180u, 0x2001ULL));
        const auto c = planner.plan_step(make_valid_req(4u, 2048u, 180u, 0x2001ULL));
        CHECK(a.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(b.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(c.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(c.evicted_count_this_step == 1u);
        CHECK(!planner.contains(a.key));
        CHECK(planner.contains(b.key));
        CHECK(planner.contains(c.key));
        CHECK(planner.stats().entry_count == 2u);
        CHECK(planner.stats().ssd_spill_bytes == 0u);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_capture_unsafe_eager_fallback() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    HipGraphBucketPlanner planner(
        hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101));

    struct Case {
        HipGraphBucketUnsafeOpFlags flags;
        HipGraphBucketFallbackReason expected;
    };
    const std::vector<Case> cases = {
        {HipGraphBucketUnsafeOpFlags::DynamicHostSync,
         HipGraphBucketFallbackReason::UnsafeDynamicHostSync},
        {HipGraphBucketUnsafeOpFlags::HostAllocation,
         HipGraphBucketFallbackReason::UnsafeHostAllocation},
        {HipGraphBucketUnsafeOpFlags::UnsupportedOp,
         HipGraphBucketFallbackReason::UnsafeUnsupportedOp},
        {HipGraphBucketUnsafeOpFlags::DynamicShapeDispatch,
         HipGraphBucketFallbackReason::UnsafeDynamicShapeDispatch},
        {HipGraphBucketUnsafeOpFlags::ExternalCallback,
         HipGraphBucketFallbackReason::UnsafeExternalCallback},
        {HipGraphBucketUnsafeOpFlags::DynamicHostSync | HipGraphBucketUnsafeOpFlags::HostAllocation,
         HipGraphBucketFallbackReason::UnsafeMultipleOps},
    };

    for (const auto& tc : cases) {
        auto req = make_valid_req();
        req.unsafe_op_flags = tc.flags;
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::FallbackEager);
        CHECK(dec.reason == tc.expected);
        CHECK(dec.unsafe_op_flags == tc.flags);
    }

    CHECK(planner.stats().eager_fallbacks == cases.size());
    CHECK(planner.stats().entry_count == 0u);

    reset_all_env();
    ++g_tests_passed;
}

void test_cpu_launch_overhead_estimator_and_profitability() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    // RX 7800 XT HIP estimate for 320 kernels (e.g. 32-layer decode step)
    const auto hip_cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
    const auto hip_est = hip_graph_bucket_estimate_cpu_overhead(hip_cfg, 320u);
    CHECK(hip_est.eager_cpu_launch_us > 2000.0);
    CHECK(hip_est.graph_replay_cpu_us < 100.0);
    CHECK(hip_est.net_cpu_savings_us > 1900.0);
    CHECK(hip_est.reduction_percent > 90.0);
    CHECK(hip_est.breakeven_replays >= 1u);
    CHECK(hip_est.profitable);

    // RTX 3060 CUDA estimate for 320 kernels
    const auto cuda_cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::CudaRtx3060Sm86);
    const auto cuda_est = hip_graph_bucket_estimate_cpu_overhead(cuda_cfg, 320u);
    CHECK(cuda_est.net_cpu_savings_us > 1300.0);
    CHECK(cuda_est.reduction_percent > 90.0);
    CHECK(cuda_est.profitable);

    // Profitability guard rejects tiny 2-kernel region when min_net_savings_us = 25.0
    auto strict_cfg = hip_cfg;
    strict_cfg.min_net_savings_us = 25.0;
    HipGraphBucketPlanner planner(strict_cfg);
    {
        auto tiny_req = make_valid_req(1u, 1024u, 2u, 0x3001ULL);
        const auto dec = planner.plan_step(tiny_req);
        CHECK(dec.action == HipGraphBucketAction::FallbackEager);
        CHECK(dec.reason == HipGraphBucketFallbackReason::InsufficientLaunchSavings);
        CHECK(!dec.overhead.profitable);
    }

    // Profitable 320-kernel region captures then replays and accumulates CPU savings
    {
        auto big_req = make_valid_req(1u, 1024u, 320u, 0x3002ULL);
        const auto cap = planner.plan_step(big_req);
        CHECK(cap.action == HipGraphBucketAction::CaptureAndCacheGraph);
        const auto rep1 = planner.plan_step(big_req);
        const auto rep2 = planner.plan_step(big_req);
        CHECK(rep1.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(rep2.action == HipGraphBucketAction::ReplayCachedGraph);
        const auto st = planner.stats();
        CHECK(st.hits == 2u);
        CHECK(std::fabs(st.cumulative_cpu_savings_us - 2.0 * hip_est.net_cpu_savings_us) < 1e-6);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_model_agnostic_all_architectures() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    HipGraphBucketPlanner planner(
        hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101));

    const std::vector<HipGraphBucketArchFamily> families = {
        HipGraphBucketArchFamily::Dense,
        HipGraphBucketArchFamily::MoE,
        HipGraphBucketArchFamily::GQA,
        HipGraphBucketArchFamily::MLA,
        HipGraphBucketArchFamily::Hybrid,
        HipGraphBucketArchFamily::GenericUnknown,
    };

    std::uint64_t sig = 0x5000ULL;
    for (auto fam : families) {
        auto req = make_valid_req(8u, 4096u, 256u, sig++);
        req.arch_family = fam;
        const auto d_cap = planner.plan_step(req);
        CHECK(d_cap.action == HipGraphBucketAction::CaptureAndCacheGraph);
        const auto d_rep = planner.plan_step(req);
        CHECK(d_rep.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(d_rep.graph_handle_id == d_cap.graph_handle_id);
    }

    CHECK(planner.stats().captures == families.size());
    CHECK(planner.stats().hits == families.size());
    CHECK(planner.stats().ssd_spill_bytes == 0u);

    reset_all_env();
    ++g_tests_passed;
}


void test_adversarial_regressions() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kHipGraphBucketEnvVar, "1");

    // 1. Fail-closed env invariants: STRATA_ZERO_SSD_PASS=0, STRATA_ALLOW_SSD_KV_SPILL=1, STRATA_GDN_LINEAR_ONLY=0
    {
        HipGraphBucketPlanner planner(
            hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101));

        set_env_var(kHipGraphBucketZeroSsdPassEnvVar, "0");
        CHECK(!hip_graph_bucket_zero_ssd_invariant_ok());
        auto dec = planner.plan_step(make_valid_req());
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::SsdSpillInvariantViolation);
        set_env_var(kHipGraphBucketZeroSsdPassEnvVar, nullptr);

        set_env_var(kHipGraphBucketAllowSsdSpillEnvVar, "1");
        CHECK(!hip_graph_bucket_zero_ssd_invariant_ok());
        dec = planner.plan_step(make_valid_req());
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::SsdSpillInvariantViolation);
        set_env_var(kHipGraphBucketAllowSsdSpillEnvVar, nullptr);

        set_env_var(kHipGraphBucketGdnLinearOnlyEnvVar, "0");
        CHECK(!hip_graph_bucket_gdn_linear_only_invariant_ok());
        dec = planner.plan_step(make_valid_req());
        CHECK(dec.action == HipGraphBucketAction::RejectedInvariant);
        CHECK(dec.reason == HipGraphBucketFallbackReason::GdnLinearOnlyInvariantViolation);
        set_env_var(kHipGraphBucketGdnLinearOnlyEnvVar, nullptr);
    }

    // 2. Integer overflow in metadata estimation (must saturate, never wrap)
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        cfg.per_node_meta_bytes = (std::numeric_limits<std::uint64_t>::max)() / 2ULL;
        const std::uint64_t meta = hip_graph_bucket_estimate_meta_bytes(cfg, 10u);
        CHECK(meta == (std::numeric_limits<std::uint64_t>::max)());

        HipGraphBucketPlanner planner(cfg);
        const auto dec = planner.plan_step(make_valid_req(1u, 1024u, 10u, 0x9001ULL));
        CHECK(dec.action == HipGraphBucketAction::FallbackEager);
        CHECK(dec.reason == HipGraphBucketFallbackReason::GraphExceedsVramBudget);
    }

    // 3. Integer overflow in LRU eviction condition (budget = UINT64_MAX)
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::CudaRtx3060Sm86);
        cfg.vram_metadata_budget_bytes = (std::numeric_limits<std::uint64_t>::max)();
        cfg.max_cached_graphs = 4u;
        HipGraphBucketPlanner planner(cfg);

        const std::uint64_t big = ((std::numeric_limits<std::uint64_t>::max)() / 2ULL) + 100ULL;
        auto r1 = make_valid_req(1u, 1024u, 200u, 0x9101ULL);
        r1.explicit_graph_meta_bytes = big;
        auto r2 = make_valid_req(2u, 1024u, 200u, 0x9101ULL);
        r2.explicit_graph_meta_bytes = big;

        const auto d1 = planner.plan_step(r1);
        CHECK(d1.action == HipGraphBucketAction::CaptureAndCacheGraph);
        const auto d2 = planner.plan_step(r2);
        CHECK(d2.action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(d2.evicted_count_this_step == 1u);
        CHECK(!planner.contains(d1.key));
        CHECK(planner.contains(d2.key));
        CHECK(planner.stats().current_vram_bytes == big);
    }

    // 4. Float UB (breakeven_replays > UINT32_MAX), NaN/Inf/subnormal config overrides
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        cfg.eager_launch_us_per_kernel = 18.000000000001;
        cfg.graph_replay_base_us = 18.0;
        cfg.graph_replay_per_node_us = 1e-15;
        cfg.graph_capture_base_us = 1e9;
        const auto est = hip_graph_bucket_estimate_cpu_overhead(cfg, 1u);
        CHECK(std::isfinite(est.net_cpu_savings_us));
        CHECK(est.breakeven_replays == (std::numeric_limits<std::uint32_t>::max)());

        auto bad_cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        bad_cfg.eager_launch_us_per_kernel = std::numeric_limits<double>::infinity();
        bad_cfg.graph_replay_base_us = std::numeric_limits<double>::quiet_NaN();
        bad_cfg.graph_replay_per_node_us = std::numeric_limits<double>::denorm_min();
        bad_cfg.min_net_savings_us = std::numeric_limits<double>::quiet_NaN();
        const auto bad_est = hip_graph_bucket_estimate_cpu_overhead(bad_cfg, 200u);
        CHECK(std::isfinite(bad_est.eager_cpu_launch_us));
        CHECK(std::isfinite(bad_est.net_cpu_savings_us));
        CHECK(!bad_est.profitable);

        HipGraphBucketPlanner planner(bad_cfg);
        const auto dec = planner.plan_step(make_valid_req(1u, 1024u, 200u, 0x9201ULL));
        CHECK(dec.action == HipGraphBucketAction::FallbackEager);
        CHECK(dec.reason == HipGraphBucketFallbackReason::InsufficientLaunchSavings);
    }

    // 5. Unvalidated enum casts (kv_dtype and backend)
    {
        HipGraphBucketPlanner planner(
            hip_graph_bucket_make_preset_config(static_cast<HipGraphBucketBackend>(99)));
        CHECK(planner.config().backend == HipGraphBucketBackend::HipRx7800XtGfx1101);

        auto req = make_valid_req();
        req.kv_dtype = static_cast<HipGraphBucketKvDtype>(99);
        const auto dec = planner.plan_step(req);
        CHECK(dec.action == HipGraphBucketAction::FallbackEager);
        CHECK(dec.reason == HipGraphBucketFallbackReason::InvalidRequest);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_shape_specific_multi_shape_decode_mtp_and_invalidation() {
    using namespace strata::core;
    reset_all_env();

    // 1. Dynamic STRATA_HIP_GRAPH_SHAPE_CACHE toggle (=0/false/off disables cleanly)
    CHECK(!hip_graph_bucket_shape_cache_enabled());
    set_env_var(kHipGraphBucketShapeCacheEnvVar, "false");
    CHECK(!hip_graph_bucket_shape_cache_enabled());
    set_env_var(kHipGraphBucketShapeCacheEnvVar, "off");
    CHECK(!hip_graph_bucket_shape_cache_enabled());
    set_env_var(kHipGraphBucketShapeCacheEnvVar, "1");
    CHECK(hip_graph_bucket_shape_cache_enabled());

    auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
    CHECK(cfg.vram_cap_bytes == kHipGraphBucketRx7800XtDisplayCapBytes);
    HipGraphBucketPlanner planner(cfg);

    // 2. Exact n_tok=1 decode and n_tok=2, 3, 4 MTP spec verify shapes coexist with zero thrashing!
    auto make_shape_req = [](std::uint32_t n_tok, std::uint32_t kv_len, std::uint64_t gen,
                             std::uint8_t spec_mode, std::uint64_t lora, std::uint64_t ptr_sig) {
        auto r = make_valid_req(n_tok, kv_len, 240u, 0xCAFE0001ULL);
        r.residency_gen = gen;
        r.spec_mode = spec_mode;
        r.active_lora_hash = lora;
        r.pointer_signature = ptr_sig;
        return r;
    };

    const auto d1 = planner.plan_step(make_shape_req(1u, 1024u, 10u, 0u, 0u, 0xAAA1ULL));
    const auto d2 = planner.plan_step(make_shape_req(2u, 1024u, 10u, 1u, 0u, 0xAAA1ULL));
    const auto d3 = planner.plan_step(make_shape_req(3u, 1024u, 10u, 1u, 0u, 0xAAA1ULL));
    const auto d4 = planner.plan_step(make_shape_req(4u, 1024u, 10u, 1u, 0u, 0xAAA1ULL));
    CHECK(d1.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(d2.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(d3.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(d4.action == HipGraphBucketAction::CaptureAndCacheGraph);
    // Exact n_tok=3 bucket (no padding to 4!)
    CHECK(d3.bucket.bucket_batch == 3u);
    CHECK(std::fabs(d3.bucket.batch_pad_ratio) < 1e-12);
    CHECK(planner.stats().entry_count == 4u);

    // Alternate decode (n_tok=1) <-> MTP verify (n_tok=2..4) -> 100% cache hits, 0 evictions!
    for (int i = 0; i < 30; ++i) {
        const auto h_dec = planner.plan_step(make_shape_req(1u, 1024u, 10u, 0u, 0u, 0xAAA1ULL));
        CHECK(h_dec.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(h_dec.graph_handle_id == d1.graph_handle_id);

        const std::uint32_t nt = static_cast<std::uint32_t>(2 + (i % 3));
        const auto h_mtp = planner.plan_step(make_shape_req(nt, 1024u, 10u, 1u, 0u, 0xAAA1ULL));
        CHECK(h_mtp.action == HipGraphBucketAction::ReplayCachedGraph);
    }
    CHECK(planner.stats().evictions == 0u);
    CHECK(planner.stats().captures == 4u);

    // 3. Safe invalidation on residency_gen, kv_grow, pointer_signature, and LoRA changes.
    const auto d_gen11 = planner.plan_step(make_shape_req(1u, 2048u, 11u, 0u, 0x5555ULL, 0xBBB2ULL));
    CHECK(d_gen11.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(planner.invalidate_stale_residency(11u) == 4u);
    CHECK(planner.stats().entry_count == 1u);
    CHECK(planner.contains(d_gen11.key));

    const auto d_kv1024 = planner.plan_step(make_shape_req(2u, 1024u, 11u, 1u, 0x5555ULL, 0xBBB2ULL));
    CHECK(d_kv1024.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(planner.invalidate_on_kv_grow(2048u) == 1u);
    CHECK(planner.stats().entry_count == 1u);

    CHECK(planner.invalidate_on_pointer_change(0xCCC3ULL) == 1u);
    CHECK(planner.stats().entry_count == 0u);

    const auto d_lora1 = planner.plan_step(make_shape_req(1u, 2048u, 11u, 0u, 0x1111ULL, 0xCCC3ULL));
    const auto d_lora2 = planner.plan_step(make_shape_req(1u, 2048u, 11u, 0u, 0x2222ULL, 0xCCC3ULL));
    CHECK(d_lora1.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(d_lora2.action == HipGraphBucketAction::CaptureAndCacheGraph);
    CHECK(planner.invalidate_on_lora_change(0x2222ULL) == 1u);
    CHECK(planner.stats().entry_count == 1u);
    CHECK(planner.contains(d_lora2.key));

    // 4. Dynamic STRATA_HIP_GRAPH_MAX_SHAPES=0/off disables new captures cleanly (eager fallback).
    set_env_var(kHipGraphBucketMaxShapesEnvVar, "off");
    const auto d_off = planner.plan_step(make_shape_req(2u, 2048u, 11u, 1u, 0x2222ULL, 0xCCC3ULL));
    CHECK(d_off.action == HipGraphBucketAction::FallbackEager);
    CHECK(d_off.reason == HipGraphBucketFallbackReason::GraphExceedsVramBudget);
    set_env_var(kHipGraphBucketMaxShapesEnvVar, nullptr);

    // 5. 15360 MiB display-active live VRAM headroom cap -> clean eager fallback.
    auto r_near_oom = make_shape_req(4u, 2048u, 11u, 1u, 0x2222ULL, 0xCCC3ULL);
    r_near_oom.live_vram_used_bytes = kHipGraphBucketRx7800XtDisplayCapBytes - (64ULL * 1024ULL);
    const auto d_oom = planner.plan_step(r_near_oom);
    CHECK(d_oom.action == HipGraphBucketAction::FallbackEager);
    CHECK(d_oom.reason == HipGraphBucketFallbackReason::GraphExceedsVramBudget);

    reset_all_env();
    ++g_tests_passed;
}


void test_r7_redteam_lru_and_killswitch_regressions() {
    using namespace strata::core;
    reset_all_env();

    // 1. Global STRATA_HIP_GRAPH=0/off must override STRATA_HIP_GRAPH_SHAPE_CACHE=1 on planner.
    set_env_var(kHipGraphBucketShapeCacheEnvVar, "1");
    set_env_var("STRATA_HIP_GRAPH", "0");
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        HipGraphBucketPlanner planner(cfg);
        auto req = make_valid_req(1u, 1024u, 240u, 0xCAFE0002ULL);
        const auto d = planner.plan_step(req);
        CHECK(d.action == HipGraphBucketAction::BypassEnvDisabled);
        CHECK(!d.env_enabled);
    }
    set_env_var("STRATA_HIP_GRAPH", nullptr);

    // 2. Dynamic STRATA_HIP_GRAPH_MAX_SHAPES=0 must block BOTH cache hits AND misses;
    //    lowering STRATA_HIP_GRAPH_MAX_SHAPES dynamically must trim excess cached entries.
    {
        auto cfg = hip_graph_bucket_make_preset_config(HipGraphBucketBackend::HipRx7800XtGfx1101);
        HipGraphBucketPlanner planner(cfg);
        auto r1 = make_valid_req(1u, 1024u, 240u, 0xCAFE0003ULL);
        auto r2 = make_valid_req(2u, 1024u, 240u, 0xCAFE0003ULL);
        auto r3 = make_valid_req(3u, 1024u, 240u, 0xCAFE0003ULL);
        CHECK(planner.plan_step(r1).action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.plan_step(r2).action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.plan_step(r3).action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.stats().entry_count == 3u);

        set_env_var(kHipGraphBucketMaxShapesEnvVar, "0");
        // Even previously cached r1 must NOT replay when MAX_SHAPES=0!
        const auto d_hit_blocked = planner.plan_step(r1);
        CHECK(d_hit_blocked.action == HipGraphBucketAction::FallbackEager);

        // Lower MAX_SHAPES dynamically to 1 -> trims 2 oldest entries immediately on next plan_step.
        set_env_var(kHipGraphBucketMaxShapesEnvVar, "1");
        const auto d_trim = planner.plan_step(r3);
        CHECK(d_trim.action == HipGraphBucketAction::ReplayCachedGraph);
        CHECK(d_trim.evicted_count_this_step == 2u);
        CHECK(planner.stats().entry_count == 1u);
        CHECK(planner.stats().evictions == 2u);

        // Combined KV-grow + pointer-change invalidation and topology invalidation stats parity.
        set_env_var(kHipGraphBucketMaxShapesEnvVar, nullptr);
        r2.pointer_signature = 0x1111ULL;
        r3.pointer_signature = 0x2222ULL;
        CHECK(planner.plan_step(r2).action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.plan_step(r3).action == HipGraphBucketAction::CaptureAndCacheGraph);
        CHECK(planner.invalidate_on_kv_grow_or_pointer(1024u, 0x2222ULL) == 2u);
        CHECK(planner.stats().entry_count == 1u);
        const auto inv_before = planner.stats().invalidations;
        CHECK(planner.invalidate_by_topology(0xCAFE0003ULL) == 1u);
        CHECK(planner.stats().invalidations == inv_before + 1u);
    }

    // 3. ShapeGraphLruCache: zero handle leaks under 15360 MiB live VRAM cap + eviction headroom + kill-switch.
    {
        std::size_t destroyed = 0u;
        ShapeGraphLruCache<int, std::function<void(int&)>> cache(
            [&](int& h) {
                if (h != 0) {
                    ++destroyed;
                    h = 0;
                }
            },
            4u,
            4ULL << 20,  // 4 MiB meta budget
            kShapeGraphDisplayVramCapBytes);

        ShapeGraphKey k1{}; k1.n_tok = 1; k1.kv_bucket = 1024; k1.ptr_signature = 0xA1ULL;
        ShapeGraphKey k2{}; k2.n_tok = 2; k2.kv_bucket = 1024; k2.ptr_signature = 0xA1ULL;
        ShapeGraphKey k3{}; k3.n_tok = 3; k3.kv_bucket = 2048; k3.ptr_signature = 0xA2ULL;

        CHECK(cache.insert(k1, 101, 1ULL << 20, 14000ULL << 20));
        CHECK(cache.insert(k2, 102, 1ULL << 20, 14001ULL << 20));
        CHECK(cache.size() == 2u);
        CHECK(destroyed == 0u);

        // Live VRAM is right at 15360 MiB - 512 KiB (includes 2 MiB cached graphs), so inserting 1 MiB
        // succeeds by evicting 1 MiB LRU victim k1 to stay <= 15360 MiB!
        const std::uint64_t near_cap_with_evictable = kShapeGraphDisplayVramCapBytes - (512ULL << 10);
        CHECK(cache.insert(k3, 103, 1ULL << 20, near_cap_with_evictable));
        CHECK(cache.size() == 2u);
        CHECK(destroyed == 1u);  // k1 cleanly destroyed
        CHECK(!cache.contains(k1));

        // Non-graph VRAM alone exceeds cap headroom -> must reject & destroy incoming handle without evicting!
        ShapeGraphKey k4{}; k4.n_tok = 4; k4.kv_bucket = 2048; k4.ptr_signature = 0xA2ULL;
        CHECK(!cache.insert(k4, 104, 1ULL << 20, kShapeGraphDisplayVramCapBytes + (4ULL << 20)));
        CHECK(destroyed == 2u);  // incoming k4 destroyed
        CHECK(cache.size() == 2u);

        // Global STRATA_HIP_GRAPH=0 blocks find() and insert() cleanly.
        set_env_var("STRATA_HIP_GRAPH", "off");
        CHECK(cache.find(k3) == nullptr);
        CHECK(!cache.insert(k4, 105, 512ULL << 10, 0u));
        CHECK(destroyed == 3u);
        set_env_var("STRATA_HIP_GRAPH", nullptr);

        // Combined KV-grow + ptr invalidation.
        CHECK(cache.invalidate_kv_grow_or_ptr(2048u, 0xA2ULL) == 1u);  // removes k2
        CHECK(destroyed == 4u);
        CHECK(cache.size() == 1u);
        CHECK(cache.contains(k3));
    }

    reset_all_env();
    ++g_tests_passed;
}

} // namespace

int main() {
    test_dynamic_env_toggle();
    test_hard_invariants_hc_q8_kv_fp8_zero_ssd();
    test_batch_and_kv_buckets_with_exact_pad_guard();
    test_bounded_lru_cache_rx7800xt_and_rtx3060();
    test_capture_unsafe_eager_fallback();
    test_cpu_launch_overhead_estimator_and_profitability();
    test_model_agnostic_all_architectures();
    test_adversarial_regressions();
    test_shape_specific_multi_shape_decode_mtp_and_invalidation();
    test_r7_redteam_lru_and_killswitch_regressions();

    std::printf("PASS: hip_graph_bucket_planner_test (%d/10 test groups passed)\n",
                g_tests_passed);
    return 0;
}
