// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_expert_cache_hook_test.cpp
//
// Unit tests for `strata/core/sota_expert_cache_hook.hpp` (Pack 24 Lane 10).

#include "strata/core/sota_expert_cache_hook.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <atomic>
#include <cmath>
#include <new>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STRATA_EC_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define STRATA_EC_TEST_HAS_ASAN 1
#endif

#if !defined(STRATA_EC_TEST_HAS_ASAN)
namespace {
std::atomic<std::uint64_t> g_ec_alloc_count{0};
}  // namespace

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void* operator new(std::size_t sz) {
    g_ec_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* ptr = std::malloc(sz == 0 ? 1 : sz);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* ptr) noexcept { std::free(ptr); }
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
#endif

namespace {

using namespace strata::core;

void set_env_var(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val != nullptr ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

void clear_all_hook_envs() {
    set_env_var("STRATA_SOTA_AUTOPILOT", nullptr);
    set_env_var("STRATA_MALLPIN_SPEC_MOE", nullptr);
    set_env_var("STRATA_PREGATED_MOE_SCHED", nullptr);
    set_env_var("STRATA_PLE_MALL_PREFETCH", nullptr);
    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_EXPERT_FP8", nullptr);
    set_env_var("STRATA_HC_Q8", nullptr);
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    set_env_var("STRATA_GDN_QUANT_UNSAFE", nullptr);
    sota_expert_cache_reset_telemetry_for_test();
}

std::string read_tmpfile(std::FILE* f) {
    assert(f != nullptr);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[256];
    while (std::size_t n = std::fread(buf, 1, sizeof(buf), f)) {
        out.append(buf, n);
    }
    return out;
}

void test_default_off_zero_overhead() {
    clear_all_hook_envs();

    assert(!sota_expert_cache_hook_active());
    const SotaExpertCacheFlags f = sota_expert_cache_read_flags();
    assert(!f.any_active());
    assert(!f.autopilot);
    assert(!f.mallpin_spec_moe);
    assert(!f.pregated_moe_sched);
    assert(!f.ple_mall_prefetch);

    SotaExpertCachePrefetchRequest req{};
    req.draft_nodes.push_back(SpeculativeDraftNode{0u, -1, 0u, {1u, 2u}, {0.6f, 0.4f}});
    req.current_layer_experts = {1u, 2u};
    req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
    req.layer_l_tokens = {10u, 20u, 10u};

    const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
    assert(!plan.active);
    assert(plan.invariants_ok);
    assert(plan.zero_ssd_pass_verified);
    assert(!plan.fp8_rejected);
    assert(plan.status == SotaExpertCacheHookStatus::DisabledOff);
    assert(!plan.mallpin_ran);
    assert(!plan.pregated_ran);
    assert(!plan.ple_mall_ran);
    assert(plan.ssd_io_bytes == 0u);
    assert(plan.ssd_writes_issued == 0u);

    std::FILE* tmp = std::tmpfile();
    assert(tmp != nullptr);
    assert(!sota_expert_cache_emit_telemetry_once("expert_cache.open", 40, 128, 64, 6LL << 20,
                                                  SotaExpertCacheTargetGpu::Rx7800XtGfx1101, tmp));
    assert(read_tmpfile(tmp).empty());
    std::fclose(tmp);
}

void test_dynamic_env_toggles() {
    clear_all_hook_envs();
    assert(!sota_expert_cache_hook_active());

    set_env_var("STRATA_MALLPIN_SPEC_MOE", "1");
    assert(sota_expert_cache_hook_active());
    assert(sota_expert_cache_read_flags().mallpin_spec_moe);
    assert(!sota_expert_cache_read_flags().pregated_moe_sched);
    assert(!sota_expert_cache_read_flags().ple_mall_prefetch);
    set_env_var("STRATA_MALLPIN_SPEC_MOE", "0");
    assert(!sota_expert_cache_hook_active());
    set_env_var("STRATA_MALLPIN_SPEC_MOE", nullptr);

    set_env_var("STRATA_PREGATED_MOE_SCHED", "1");
    assert(sota_expert_cache_hook_active());
    assert(sota_expert_cache_read_flags().pregated_moe_sched);
    set_env_var("STRATA_PREGATED_MOE_SCHED", nullptr);
    assert(!sota_expert_cache_hook_active());

    set_env_var("STRATA_PLE_MALL_PREFETCH", "1");
    assert(sota_expert_cache_hook_active());
    assert(sota_expert_cache_read_flags().ple_mall_prefetch);
    set_env_var("STRATA_PLE_MALL_PREFETCH", nullptr);
    assert(!sota_expert_cache_hook_active());

    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    assert(sota_expert_cache_hook_active());
    {
        const SotaExpertCacheFlags f = sota_expert_cache_read_flags();
        assert(f.autopilot);
        assert(f.mallpin_spec_moe);
        assert(f.pregated_moe_sched);
        assert(f.ple_mall_prefetch);
    }

    // Explicit "0" overrides autopilot for that single module.
    set_env_var("STRATA_MALLPIN_SPEC_MOE", "0");
    {
        const SotaExpertCacheFlags f = sota_expert_cache_read_flags();
        assert(f.autopilot);
        assert(!f.mallpin_spec_moe);
        assert(f.pregated_moe_sched);
        assert(f.ple_mall_prefetch);
    }

    clear_all_hook_envs();
    assert(!sota_expert_cache_hook_active());
}

void test_rx7800xt_unified_plan_and_mall_52mib_cap() {
    clear_all_hook_envs();
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");

    CrossLayerCoactivationPredictor predictor(PredictorConfig{40u, 128u, 8u, 0.5f, 0.15f, 0.15f});
    predictor.observe(3u, {1u, 2u}, {10u, 11u, 12u});
    predictor.observe(3u, {1u, 2u}, {10u, 11u, 12u});

    SotaExpertCachePrefetchRequest req{};
    req.target_gpu = SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
    req.layer_index = 3u;
    req.expert_blob_bytes = 6ULL << 20;                    // 6 MiB per expert
    req.requested_mall_budget_bytes = 128ULL << 20;        // Attempt to exceed 52 MiB cap
    req.batch_tokens = 4u;
    req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
    req.layer_l_compute_us = 120.0;
    req.current_layer_experts = {1u, 2u};
    req.layer_l_tokens = {101u, 102u, 101u, 103u};
    // 12 unique experts * 6 MiB = 72 MiB > 52 MiB MALL cap -> must split micro-batches safely
    for (std::uint32_t i = 0; i < 6u; ++i) {
        req.draft_nodes.push_back(SpeculativeDraftNode{
            i, static_cast<int32_t>(i) - 1, i, {i * 2u, i * 2u + 1u}, {0.5f, 0.5f}});
    }

    const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req, &predictor);
    assert(plan.active);
    assert(plan.invariants_ok);
    assert(plan.zero_ssd_pass_verified);
    assert(!plan.fp8_rejected);
    assert(!plan.ssd_offload_blocked);
    assert(plan.status == SotaExpertCacheHookStatus::Ok);
    assert(plan.effective_cache_pin_cap_bytes == kSotaEcRx7800XtMallCapBytes);
    assert(plan.total_pinned_bytes <= kSotaEcRx7800XtMallCapBytes);
    assert(plan.ssd_io_bytes == 0u);
    assert(plan.ssd_writes_issued == 0u);

    assert(plan.mallpin_ran);
    assert(plan.mallpin_plan.stats.max_microbatch_mall_bytes <= kSotaEcRx7800XtMallCapBytes);
    assert(!plan.mallpin_plan.micro_batches.empty());

    assert(plan.pregated_ran);
    assert(!plan.predicted_next_experts.empty());
    assert(plan.hetero_schedule.total_ssd_writes == 0u);
    assert(plan.hetero_schedule.nvme_readonly_count == 0u);

    assert(plan.ple_mall_ran);
    assert(plan.ple_mall_plan.zero_ssd_pass_verified);
    assert(plan.ple_mall_plan.ssd_io_bytes == 0u);
    assert(plan.ple_mall_plan.total_pinned_bytes <= kSotaEcRx7800XtMallCapBytes);
    assert(plan.ple_mall_plan.layer_l_dedup.unique_token_count == 3u);
    assert(plan.ple_mall_plan.layer_l_dedup.duplicate_token_count == 1u);

    clear_all_hook_envs();
}

void test_rtx3060_and_dual_gpu_support() {
    clear_all_hook_envs();
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");

    // 1. Standalone RTX 3060 (sm_86) enforces 2.4 MiB L2 pin cap.
    {
        SotaExpertCachePrefetchRequest req{};
        req.target_gpu = SotaExpertCacheTargetGpu::Rtx3060Sm86;
        req.expert_blob_bytes = 1ULL << 20;  // 1 MiB
        req.requested_mall_budget_bytes = 52ULL << 20;
        req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
        req.layer_l_tokens = {7u, 8u, 9u, 7u};
        req.current_layer_experts = {1u, 2u, 3u};
        req.draft_nodes.push_back(SpeculativeDraftNode{0u, -1, 0u, {1u, 2u}, {0.5f, 0.5f}});
        req.draft_nodes.push_back(SpeculativeDraftNode{1u, 0, 1u, {2u, 3u, 4u}, {0.4f, 0.3f, 0.3f}});

        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(plan.active);
        assert(plan.invariants_ok);
        assert(plan.effective_cache_pin_cap_bytes == kSotaEcRtx3060L2CapBytes);
        assert(plan.total_pinned_bytes <= kSotaEcRtx3060L2CapBytes);
        assert(plan.mallpin_ran);
        assert(plan.mallpin_plan.stats.max_microbatch_mall_bytes <= kSotaEcRtx3060L2CapBytes);
        assert(plan.ple_mall_ran);
        assert(plan.ple_mall_plan.arch == PleMallTargetArch::Rtx3060Sm86);
        assert(plan.ple_mall_plan.total_pinned_bytes <= kSotaEcRtx3060L2CapBytes);
        assert(plan.ssd_io_bytes == 0u);
    }

    // 2. Dual-GPU (RX 7800 XT + RTX 3060 spillover) spills cold-tail freq==1 experts to RTX 3060.
    {
        SotaExpertCachePrefetchRequest req{};
        req.target_gpu = SotaExpertCacheTargetGpu::DualRx7800XtRtx3060;
        req.expert_blob_bytes = 6ULL << 20;  // 6 MiB
        req.requested_mall_budget_bytes = 52ULL << 20;
        req.enable_zen5_cpu_spillover = false;
        // 10 unique experts (60 MiB > 52 MiB MALL): hot experts 0,1 repeated, cold tail 2..9 freq==1
        req.draft_nodes.push_back(SpeculativeDraftNode{0u, -1, 0u, {0u, 1u, 2u, 3u}, {}});
        req.draft_nodes.push_back(SpeculativeDraftNode{1u, 0, 1u, {0u, 1u, 4u, 5u}, {}});
        req.draft_nodes.push_back(SpeculativeDraftNode{2u, 1, 2u, {0u, 1u, 6u, 7u, 8u, 9u}, {}});

        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(plan.active);
        assert(plan.invariants_ok);
        assert(plan.mallpin_ran);
        assert(plan.mallpin_plan.stats.max_microbatch_mall_bytes <= kSotaEcRx7800XtMallCapBytes);
        assert(plan.mallpin_plan.stats.rtx3060_spilled_experts > 0u);
        assert(plan.ssd_io_bytes == 0u);
    }

    clear_all_hook_envs();
}

void test_fp8_rejected_and_zero_ssd_enforced() {
    clear_all_hook_envs();

    // Request-level FP8 rejected even when hook is OFF.
    {
        SotaExpertCachePrefetchRequest req{};
        req.request_fp8 = true;
        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(!plan.active);
        assert(!plan.invariants_ok);
        assert(plan.fp8_rejected);
        assert(plan.status == SotaExpertCacheHookStatus::Fp8Rejected);
    }

    // Env-level FP8 rejected when hook is ON.
    set_env_var("STRATA_MALLPIN_SPEC_MOE", "1");
    set_env_var("STRATA_KV_FP8", "1");
    {
        SotaExpertCachePrefetchRequest req{};
        req.draft_nodes.push_back(SpeculativeDraftNode{0u, -1, 0u, {1u}, {}});
        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(!plan.active);
        assert(!plan.invariants_ok);
        assert(plan.fp8_rejected);
        assert(plan.status == SotaExpertCacheHookStatus::Fp8Rejected);
    }

    set_env_var("STRATA_KV_FP8", "0");
    set_env_var("STRATA_EXPERT_FP8", "1");
    {
        SotaExpertCachePrefetchRequest req{};
        req.draft_nodes.push_back(SpeculativeDraftNode{0u, -1, 0u, {1u}, {}});
        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(!plan.active);
        assert(!plan.invariants_ok);
        assert(plan.fp8_rejected);
        assert(plan.status == SotaExpertCacheHookStatus::Fp8Rejected);
    }

    // 0-SSD PASS: caller request_ssd_offload and STRATA_ALLOW_SSD_KV_SPILL=1 are blocked.
    set_env_var("STRATA_EXPERT_FP8", nullptr);
    set_env_var("STRATA_PLE_MALL_PREFETCH", "1");
    {
        SotaExpertCachePrefetchRequest req{};
        req.request_ssd_offload = true;
        req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
        req.layer_l_tokens = {1u, 2u};
        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(plan.active);
        assert(plan.zero_ssd_pass_verified);
        assert(plan.ssd_offload_blocked);
        assert(plan.ssd_io_bytes == 0u);
        assert(plan.ssd_writes_issued == 0u);
        assert(plan.status == SotaExpertCacheHookStatus::SsdOffloadBlocked);
    }

    clear_all_hook_envs();
}

void test_telemetry_emits_once() {
    clear_all_hook_envs();
    set_env_var("STRATA_PLE_MALL_PREFETCH", "1");

    std::FILE* tmp = std::tmpfile();
    assert(tmp != nullptr);

    const bool first = sota_expert_cache_emit_telemetry_once(
        "expert_cache.open", 40, 128, 256, 6LL << 20, SotaExpertCacheTargetGpu::Rx7800XtGfx1101, tmp);
    const bool second = sota_expert_cache_emit_telemetry_once(
        "expert_cache.open", 40, 128, 256, 6LL << 20, SotaExpertCacheTargetGpu::Rx7800XtGfx1101, tmp);
    assert(first);
    assert(!second);

    const std::string text = read_tmpfile(tmp);
    assert(text.find("[strata-sota-ec]") != std::string::npos);
    assert(text.find("tag=expert_cache.open") != std::string::npos);
    assert(text.find("RX7800XT(gfx1101)") != std::string::npos);
    assert(text.find("cache_pin_cap=52.00MiB") != std::string::npos);
    assert(text.find("ple_mall=1") != std::string::npos);
    assert(text.find("zero_ssd=PASS") != std::string::npos);
    assert(text.find("fp8=OFF_OK") != std::string::npos);
    std::fclose(tmp);

    // Verify RTX 3060 telemetry formatting after test reset.
    sota_expert_cache_reset_telemetry_for_test();
    std::FILE* tmp2 = std::tmpfile();
    assert(tmp2 != nullptr);
    assert(sota_expert_cache_emit_telemetry_once(
        "expert_cache.open_sized", 32, 64, 128, 4LL << 20, SotaExpertCacheTargetGpu::Rtx3060Sm86, tmp2));
    const std::string text2 = read_tmpfile(tmp2);
    assert(text2.find("RTX3060(sm_86)") != std::string::npos);
    assert(text2.find("cache_pin_cap=2.40MiB") != std::string::npos);
    std::fclose(tmp2);

    clear_all_hook_envs();
}

void test_empty_workload_and_sanitization() {
    clear_all_hook_envs();
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");

    SotaExpertCachePrefetchRequest req{};
    req.layer_l_compute_us = std::numeric_limits<double>::quiet_NaN();
    const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
    assert(plan.active);
    assert(plan.invariants_ok);
    assert(plan.status == SotaExpertCacheHookStatus::EmptyWorkload);
    assert(plan.ssd_io_bytes == 0u);
    assert(plan.ssd_writes_issued == 0u);

    clear_all_hook_envs();
}


void test_adversarial_regressions_pack25() {
    clear_all_hook_envs();

    // Regression 1: Zero heap allocations on OFF path.
    {
        SotaExpertCachePrefetchRequest req{};
#if !defined(STRATA_EC_TEST_HAS_ASAN)
        const std::uint64_t before = g_ec_alloc_count.load(std::memory_order_relaxed);
#endif
        assert(!sota_expert_cache_hook_active());
        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
#if !defined(STRATA_EC_TEST_HAS_ASAN)
        const std::uint64_t after = g_ec_alloc_count.load(std::memory_order_relaxed);
        assert(after == before);
#endif
        assert(!plan.active);
    }

    // Regression 2: Autopilot=1 with all 3 sub-modules explicitly "0" -> hook inactive.
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    set_env_var("STRATA_MALLPIN_SPEC_MOE", "0");
    set_env_var("STRATA_PREGATED_MOE_SCHED", "0");
    set_env_var("STRATA_PLE_MALL_PREFETCH", "0");
    assert(!sota_expert_cache_hook_active());
    assert(!sota_expert_cache_plan_prefetch(SotaExpertCachePrefetchRequest{}).active);
    clear_all_hook_envs();

    // Regression 3: STRATA_HC_Q8=1, STRATA_GDN_QUANT_UNSAFE=1, STRATA_ALLOW_SSD_KV_SPILL=1 fail closed.
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    {
        SotaExpertCachePrefetchRequest req{};
        req.current_layer_experts = {1u, 2u};

        set_env_var("STRATA_HC_Q8", "1");
        auto p_hc = sota_expert_cache_plan_prefetch(req);
        assert(!p_hc.active && !p_hc.invariants_ok && p_hc.ssd_io_bytes == 0u);
        set_env_var("STRATA_HC_Q8", nullptr);

        set_env_var("STRATA_GDN_QUANT_UNSAFE", "1");
        auto p_gdn = sota_expert_cache_plan_prefetch(req);
        assert(!p_gdn.active && !p_gdn.invariants_ok && p_gdn.ssd_io_bytes == 0u);
        set_env_var("STRATA_GDN_QUANT_UNSAFE", nullptr);

        set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
        auto p_ssd = sota_expert_cache_plan_prefetch(req);
        assert(!p_ssd.active && !p_ssd.invariants_ok && p_ssd.ssd_offload_blocked);
        assert(p_ssd.status == SotaExpertCacheHookStatus::SsdOffloadBlocked);
        assert(p_ssd.ssd_io_bytes == 0u && p_ssd.ssd_writes_issued == 0u);
        set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    }

    // Regression 4: layer_index=UINT32_MAX no wraparound & NaN compute/overlap sanitized on non-empty workload.
    {
        SotaExpertCachePrefetchRequest req{};
        req.layer_index = std::numeric_limits<std::uint32_t>::max();
        req.current_layer_experts = {1u, 2u};
        req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
        req.layer_l_tokens = {10u, 20u};
        req.layer_l_compute_us = std::numeric_limits<double>::quiet_NaN();
        req.prefetch_overlap_ratio = std::numeric_limits<double>::quiet_NaN();

        const SotaExpertCachePrefetchPlan plan = sota_expert_cache_plan_prefetch(req);
        assert(plan.active);
        assert(plan.invariants_ok);
        assert(plan.pregated_ran);
        assert(plan.ple_mall_ran);
        assert(std::isfinite(plan.ple_mall_plan.exposed_ple_stall_us));
        assert(std::isfinite(plan.ple_mall_plan.prefetch_hidden_ratio));
        assert(plan.ssd_io_bytes == 0u && plan.ssd_writes_issued == 0u);
    }

    clear_all_hook_envs();
}

}  // namespace

int main() {
    test_default_off_zero_overhead();
    test_dynamic_env_toggles();
    test_rx7800xt_unified_plan_and_mall_52mib_cap();
    test_rtx3060_and_dual_gpu_support();
    test_fp8_rejected_and_zero_ssd_enforced();
    test_telemetry_emits_once();
    test_empty_workload_and_sanitization();
    test_adversarial_regressions_pack25();
    std::printf("sota_expert_cache_hook_test: ALL 8 TESTS PASSED\n");
    return 0;
}
