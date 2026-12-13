// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_prefill_hook_test.cpp
//
// Unit tests for engine/include/strata/core/sota_prefill_hook.hpp (Pack 25 Lane 10).

#include "strata/core/sota_prefill_hook.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STRATA_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define STRATA_TEST_HAS_ASAN 1
#endif

#if !defined(STRATA_TEST_HAS_ASAN)
namespace {
std::atomic<std::uint64_t> g_alloc_count{0};
}  // namespace

void* operator new(std::size_t sz) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

void clear_all_sota_prefill_env() {
    set_env("STRATA_SOTA_AUTOPILOT", nullptr);
    set_env("STRATA_CASCADE_PREFIX_ATTN", nullptr);
    set_env("STRATA_CHUNKED_PREFILL_SCHED", nullptr);
    set_env("STRATA_RDNA3_WMMA_PLANNER", nullptr);
    set_env("STRATA_KV_FP8", nullptr);
    set_env("STRATA_HC_Q8", nullptr);
    set_env("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    set_env("STRATA_ZERO_SSD_PASS", nullptr);
    set_env("STRATA_GDN_QUANT_UNSAFE", nullptr);
    set_env("STRATA_GDN_LINEAR_ONLY", nullptr);
    strata::core::sota_prefill_reset_telemetry_once_for_test();
}

std::string read_tmpfile(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[256];
    while (std::size_t n = std::fread(buf, 1, sizeof(buf), f)) {
        out.append(buf, n);
    }
    return out;
}

std::vector<strata::core::CascadeRequestTokens> make_shared_prefix_batch() {
    // 4 requests sharing a 128-token L0 system prefix, two sub-cohorts sharing 64-token L1 RAG prefix,
    // and unique 32-token L2 suffixes.
    std::vector<strata::core::CascadeRequestTokens> batch;
    batch.reserve(4u);
    for (std::uint32_t r = 0u; r < 4u; ++r) {
        strata::core::CascadeRequestTokens req;
        req.request_id = r + 1u;
        req.tokens.reserve(224u);
        for (std::uint32_t i = 0u; i < 128u; ++i) {
            req.tokens.push_back(1000u + i);  // L0 system prompt
        }
        const std::uint32_t l1_base = (r < 2u) ? 5000u : 6000u;
        for (std::uint32_t i = 0u; i < 64u; ++i) {
            req.tokens.push_back(l1_base + i);  // L1 RAG sub-cohort
        }
        for (std::uint32_t i = 0u; i < 32u; ++i) {
            req.tokens.push_back(9000u + r * 100u + i);  // L2 unique suffix
        }
        batch.push_back(std::move(req));
    }
    return batch;
}

void test_default_off_zero_alloc_and_noop() {
    clear_all_sota_prefill_env();

    std::FILE* sink = std::tmpfile();
    assert(sink != nullptr);

#if !defined(STRATA_TEST_HAS_ASAN)
    const std::uint64_t alloc_before = g_alloc_count.load(std::memory_order_relaxed);
#endif
    assert(!strata::core::sota_prefill_hook_active());
    assert(strata::core::sota_prefill_invariants_ok());

    strata::core::SotaPrefillChunkInput in{};
    in.prompt_tokens = 2048u;
    in.prefill_done_tokens = 512u;
    in.requested_token_budget = 512u;
    in.vram_used_mib = 8192u;
    const auto plan = strata::core::sota_prefill_plan_chunk(in);
    const bool emitted = strata::core::sota_prefill_emit_telemetry_once("prefill", &plan, sink);
#if !defined(STRATA_TEST_HAS_ASAN)
    const std::uint64_t alloc_after = g_alloc_count.load(std::memory_order_relaxed);
    assert(alloc_after == alloc_before);
#endif

    assert(!plan.active);
    assert(plan.invariants_ok);
    assert(plan.zero_ssd_pass_enforced);
    assert(!plan.fp8_rejected);
    assert(!plan.hc_q8_rejected);
    assert(!plan.ssd_spill_rejected);
    assert(!plan.chunked_prefill_active);
    assert(!plan.cascade_attention_active);
    assert(!plan.wmma_planner_active);
    assert(plan.remaining_prompt_tokens == 1536u);
    assert(plan.planned_chunk_tokens == 1536u);
    assert(plan.ssd_spill_bytes == 0u);
    assert(!emitted);
    assert(read_tmpfile(sink).empty());
    std::fclose(sink);
}

void test_chunked_prefill_stateless_and_scheduler_bridge() {
    clear_all_sota_prefill_env();
    set_env("STRATA_CHUNKED_PREFILL_SCHED", "1");
    assert(strata::core::sota_prefill_hook_active());

    // Stateless chunking with decode-first piggybacking and Wave32/WMMA alignment.
    strata::core::SotaPrefillChunkInput in{};
    in.prompt_tokens = 4096u;
    in.prefill_done_tokens = 0u;
    in.active_decode_tokens = 16u;
    in.requested_token_budget = 530u;  // aligns down to 512
    in.vram_used_mib = 6000u;
    in.target_arch = strata::core::SotaPrefillTargetArch::Rx7800XtGfx1101;

    const auto plan = strata::core::sota_prefill_plan_chunk(in);
    assert(plan.active);
    assert(plan.invariants_ok);
    assert(plan.chunked_prefill_active);
    assert(!plan.cascade_attention_active);
    assert(!plan.wmma_planner_active);
    assert(plan.effective_token_budget == 512u);
    assert(plan.planned_chunk_tokens == 496u);  // 512 - 16 decode tokens
    assert(!plan.finishes_prefill);
    assert(!plan.vram_throttled);
    assert(plan.zero_ssd_pass_enforced);
    assert(plan.ssd_spill_bytes == 0u);

    // VRAM safety floor throttling (0-SSD PASS: throttle to 0 rather than spilling to SSD).
    in.vram_used_mib = strata::core::kSotaPrefillRx7800XtSafeVramMiB - 256u;  // headroom 256 <= floor 512
    const auto throttled = strata::core::sota_prefill_plan_chunk(in);
    assert(throttled.active);
    assert(throttled.vram_throttled);
    assert(throttled.planned_chunk_tokens == 0u);
    assert(throttled.zero_ssd_pass_enforced);
    assert(throttled.ssd_spill_bytes == 0u);

    // Bridge with live ChunkedPrefillScheduler instance.
    strata::core::ChunkedPrefillScheduler sched(strata::core::ChunkedPrefillConfig::rx7800xt_default());
    strata::core::RequestSpec rspec{};
    rspec.request_id = 42u;
    rspec.prompt_tokens = 1024u;
    rspec.max_new_tokens = 64u;
    assert(sched.add_request(rspec));

    strata::core::SotaPrefillChunkInput sched_in{};
    sched_in.request_id = 42u;
    sched_in.prompt_tokens = 1024u;
    sched_in.vram_used_mib = 8000u;
    const auto splan = strata::core::sota_prefill_plan_chunk(sched_in, &sched);
    assert(splan.active && splan.chunked_prefill_active);
    assert(splan.planned_chunk_tokens == 512u);
    assert(!splan.finishes_prefill);
    assert(splan.zero_ssd_pass_enforced);
    assert(splan.ssd_spill_bytes == 0u);

    set_env("STRATA_CHUNKED_PREFILL_SCHED", "0");
    assert(!strata::core::sota_prefill_hook_active());
    clear_all_sota_prefill_env();
}

void test_cascade_shared_prefix_and_gdn_linear_bypass() {
    clear_all_sota_prefill_env();
    set_env("STRATA_CASCADE_PREFIX_ATTN", "1");
    assert(strata::core::sota_prefill_hook_active());

    const auto batch = make_shared_prefix_batch();

    // Softmax attention layer -> Cascade active with L0 + L1 + L2 savings.
    strata::core::SotaPrefillChunkInput in{};
    in.prompt_tokens = 224u;
    in.layer_kind = strata::core::CascadeLayerKind::SoftmaxAttention;
    in.target_arch = strata::core::SotaPrefillTargetArch::Rx7800XtGfx1101;
    in.batch_requests = &batch;

    const auto plan = strata::core::sota_prefill_plan_chunk(in);
    assert(plan.active);
    assert(plan.invariants_ok);
    assert(plan.cascade_attention_active);
    assert(plan.cascade_status == strata::core::CascadePlanStatus::Planned);
    assert(plan.cascade_active_levels == 3u);
    assert(plan.cascade_bytes_saved > 0u);
    assert(plan.cascade_savings_ratio > 0.0);
    assert(plan.cascade_total_workgroups > 0u);
    assert(plan.cascade_requires_lse_merge);
    assert(plan.cascade_l0_fits_fast_cache);
    assert(!plan.gdn_linear_bypassed);
    assert(plan.zero_ssd_pass_enforced);

    // GDN linear recurrence layer -> strictly bypassed (GDN Linear-Only invariant).
    in.layer_kind = strata::core::CascadeLayerKind::GdnLinearRecurrence;
    const auto gdn_plan = strata::core::sota_prefill_plan_chunk(in);
    assert(gdn_plan.active);
    assert(gdn_plan.invariants_ok);
    assert(gdn_plan.gdn_linear_bypassed);
    assert(!gdn_plan.cascade_attention_active);
    assert(gdn_plan.cascade_status == strata::core::CascadePlanStatus::BypassedGdnLinearLayer);
    assert(gdn_plan.cascade_bytes_saved == 0u);

    clear_all_sota_prefill_env();
}

void test_wmma_dual_vendor_rx7800xt_and_rtx3060() {
    clear_all_sota_prefill_env();
    set_env("STRATA_RDNA3_WMMA_PLANNER", "1");
    assert(strata::core::sota_prefill_hook_active());

    // RX 7800 XT (gfx1101): Wave32, WMMA 16x16x16, -2^-24 zero-cancel eps.
    strata::core::SotaPrefillChunkInput rx_in{};
    rx_in.prompt_tokens = 512u;
    rx_in.gemm_n = 4096u;
    rx_in.gemm_k = 4096u;
    rx_in.target_arch = strata::core::SotaPrefillTargetArch::Rx7800XtGfx1101;
    rx_in.wmma_dtype = strata::core::WmmaDType::FP16;

    const auto rx_plan = strata::core::sota_prefill_plan_chunk(rx_in);
    assert(rx_plan.active && rx_plan.invariants_ok);
    assert(rx_plan.wmma_planner_active);
    assert(rx_plan.wmma_status == strata::core::WmmaPlanStatus::Ok);
    assert(rx_plan.wmma_path == strata::core::WmmaKernelPath::TiledBlasGemm);
    assert(rx_plan.wmma_tile_m > 0u && rx_plan.wmma_tile_n > 0u && rx_plan.wmma_tile_k > 0u);
    assert(rx_plan.wmma_threads_per_wg > 0u);
    assert(rx_plan.wmma_use_lds_xor_swizzle);
    assert(std::fabs(rx_plan.wmma_zero_cancel_ulp_eps - strata::core::kGfx11WmmaZeroCancelUlpEps) < 1e-12f);

    // RTX 3060 (sm_86): Warp32, mma.sync.m16n8k16, 0.0f zero-cancel eps.
    strata::core::SotaPrefillChunkInput nv_in = rx_in;
    nv_in.target_arch = strata::core::SotaPrefillTargetArch::Rtx3060Sm86;
    nv_in.prompt_tokens = 64u;  // 16 <= M < 128 -> FusedWmmaWave32
    nv_in.wmma_dtype = strata::core::WmmaDType::BF16;

    const auto nv_plan = strata::core::sota_prefill_plan_chunk(nv_in);
    assert(nv_plan.active && nv_plan.invariants_ok);
    assert(nv_plan.wmma_planner_active);
    assert(nv_plan.wmma_status == strata::core::WmmaPlanStatus::Ok);
    assert(nv_plan.wmma_path == strata::core::WmmaKernelPath::FusedWmmaWave32);
    assert(nv_plan.wmma_use_lds_xor_swizzle);
    assert(nv_plan.wmma_zero_cancel_ulp_eps == 0.0f);
    assert(nv_plan.target_arch == strata::core::SotaPrefillTargetArch::Rtx3060Sm86);

    clear_all_sota_prefill_env();
}

void test_hard_invariants_fail_closed() {
    clear_all_sota_prefill_env();
    set_env("STRATA_SOTA_AUTOPILOT", "1");
    assert(strata::core::sota_prefill_hook_active());

    // 1. STRATA_KV_FP8=1 -> fail-closed
    set_env("STRATA_KV_FP8", "1");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok && p.fp8_rejected);
    }
    set_env("STRATA_KV_FP8", "0");

    // 2. FP8 KV dtype or FP8 WMMA dtype -> fail-closed
    {
        strata::core::SotaPrefillChunkInput in{};
        in.kv_dtype = strata::core::CascadeKvDtype::Fp8E4M3;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(!p.active && !p.invariants_ok && p.fp8_rejected);
    }
    {
        strata::core::SotaPrefillChunkInput in{};
        in.wmma_dtype = strata::core::WmmaDType::FP8_E5M2;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(!p.active && !p.invariants_ok && p.fp8_rejected);
    }

    // 3. STRATA_HC_Q8=1 or request_hc_q8 -> fail-closed
    set_env("STRATA_HC_Q8", "1");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok && p.hc_q8_rejected);
    }
    set_env("STRATA_HC_Q8", "0");
    {
        strata::core::SotaPrefillChunkInput in{};
        in.request_hc_q8 = true;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(!p.active && !p.invariants_ok && p.hc_q8_rejected);
    }

    // 4. 0-SSD PASS violations -> fail-closed
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "1");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok && p.ssd_spill_rejected && !p.zero_ssd_pass_enforced);
    }
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "0");
    set_env("STRATA_ZERO_SSD_PASS", "0");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok && p.ssd_spill_rejected && !p.zero_ssd_pass_enforced);
    }
    set_env("STRATA_ZERO_SSD_PASS", "1");
    {
        strata::core::SotaPrefillChunkInput in{};
        in.request_ssd_spill = true;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(!p.active && !p.invariants_ok && p.ssd_spill_rejected);
    }

    // 5. GDN Linear-Only violation -> fail-closed
    set_env("STRATA_GDN_QUANT_UNSAFE", "1");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok);
    }
    set_env("STRATA_GDN_QUANT_UNSAFE", "0");
    set_env("STRATA_GDN_LINEAR_ONLY", "0");
    {
        const auto p = strata::core::sota_prefill_plan_chunk(strata::core::SotaPrefillChunkInput{});
        assert(!p.active && !p.invariants_ok);
    }
    set_env("STRATA_GDN_LINEAR_ONLY", "1");

    // 6. All clean under autopilot -> all 3 bridged modules active!
    const auto batch = make_shared_prefix_batch();
    strata::core::SotaPrefillChunkInput ok_in{};
    ok_in.prompt_tokens = 1024u;
    ok_in.batch_requests = &batch;
    const auto ok_plan = strata::core::sota_prefill_plan_chunk(ok_in);
    assert(ok_plan.active && ok_plan.invariants_ok);
    assert(ok_plan.chunked_prefill_active);
    assert(ok_plan.cascade_attention_active);
    assert(ok_plan.wmma_planner_active);
    assert(ok_plan.zero_ssd_pass_enforced);
    assert(ok_plan.ssd_spill_bytes == 0u);

    // Explicit "0" overrides autopilot for a single module.
    set_env("STRATA_RDNA3_WMMA_PLANNER", "0");
    const auto partial = strata::core::sota_prefill_plan_chunk(ok_in);
    assert(partial.active && partial.chunked_prefill_active && partial.cascade_attention_active);
    assert(!partial.wmma_planner_active);

    clear_all_sota_prefill_env();
}

void test_one_shot_telemetry() {
    clear_all_sota_prefill_env();
    set_env("STRATA_SOTA_AUTOPILOT", "1");

    std::FILE* sink = std::tmpfile();
    assert(sink != nullptr);

    const auto batch = make_shared_prefix_batch();
    strata::core::SotaPrefillChunkInput in{};
    in.prompt_tokens = 1024u;
    in.batch_requests = &batch;
    const auto plan = strata::core::sota_prefill_plan_chunk(in);

    assert(strata::core::sota_prefill_emit_telemetry_once("unit", &plan, sink));
    assert(!strata::core::sota_prefill_emit_telemetry_once("unit", &plan, sink));

    const std::string line = read_tmpfile(sink);
    assert(line.find("[strata-sota-prefill]") != std::string::npos);
    assert(line.find("tag=unit") != std::string::npos);
    assert(line.find("arch=gfx1101") != std::string::npos);
    assert(line.find("0-SSD-PASS=1") != std::string::npos);
    assert(line.find("fp8_rej=0") != std::string::npos);
    assert(line.find("hc_q8_rej=0") != std::string::npos);

    std::fclose(sink);
    clear_all_sota_prefill_env();
}

}  // namespace

void test_pack26_adversarial_regressions() {
    clear_all_sota_prefill_env();
    set_env("STRATA_CHUNKED_PREFILL_SCHED", "1");

    // 1. Non-finite / negative / subnormal kv_mib_per_token must fail-closed (throttle to 0)
    const double bad_rates[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -0.5,
        std::numeric_limits<double>::denorm_min(),
    };
    for (double rate : bad_rates) {
        strata::core::SotaPrefillChunkInput in{};
        in.prompt_tokens = 1024u;
        in.vram_used_mib = 4000u;
        in.kv_mib_per_token = rate;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(p.active && p.vram_throttled && p.planned_chunk_tokens == 0u);
    }

    // 2. When kv_mib_per_token caps chunk below budget, vram_throttled must be true
    {
        strata::core::SotaPrefillChunkInput in{};
        in.prompt_tokens = 1024u;
        in.requested_token_budget = 512u;
        in.vram_used_mib = strata::core::kSotaPrefillRx7800XtSafeVramMiB - 1512u; // above soft_mib (1024)
        in.kv_mib_per_token = 10.0; // above_floor=1000 -> 100 tokens < 512
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(p.active && p.vram_throttled && p.planned_chunk_tokens == 100u);
    }

    // 3. vram_cap_mib exceeding RX 7800 XT safe cap (14848 MiB) must be clamped
    {
        strata::core::SotaPrefillChunkInput in{};
        in.prompt_tokens = 1024u;
        in.vram_cap_mib = 32768u;
        in.vram_used_mib = strata::core::kSotaPrefillRx7800XtSafeVramMiB - 100u;
        in.target_arch = strata::core::SotaPrefillTargetArch::Rx7800XtGfx1101;
        const auto p = strata::core::sota_prefill_plan_chunk(in);
        assert(p.active && p.vram_throttled && p.vram_headroom_mib == 100u);
        assert(p.planned_chunk_tokens == 0u);
    }

    clear_all_sota_prefill_env();
}

int main() {
    test_default_off_zero_alloc_and_noop();
    test_chunked_prefill_stateless_and_scheduler_bridge();
    test_cascade_shared_prefix_and_gdn_linear_bypass();
    test_wmma_dual_vendor_rx7800xt_and_rtx3060();
    test_hard_invariants_fail_closed();
    test_one_shot_telemetry();
    test_pack26_adversarial_regressions();
    std::printf("sota_prefill_hook_test: ALL 7 TEST SUITES PASSED\n");
    return 0;
}
