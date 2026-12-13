// engine/tests/chunked_prefill_scheduler_test.cpp
// Standalone C++20 unit test suite for Pack 19 Lane 8:
// vLLM V1 + Sarathi-Serve + SplitFuse Stall-Free Chunked-Prefill Scheduler.

#include "strata/core/chunked_prefill_scheduler.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {

int g_tests_passed = 0;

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

void test_1_dynamic_env_toggle() {
    set_env_var("STRATA_CHUNKED_PREFILL_SCHED", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_BUDGET", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", nullptr);

    // Default OFF.
    assert(!strata::core::chunked_prefill_sched_enabled());

    // Falsy values remain OFF.
    for (const char* v : {"", "0", "false", "FALSE", "off", "no", "invalid"}) {
        set_env_var("STRATA_CHUNKED_PREFILL_SCHED", v);
        assert(!strata::core::chunked_prefill_sched_enabled());
    }

    // Truthy values dynamically enable (never static-cached).
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", " 1 "}) {
        set_env_var("STRATA_CHUNKED_PREFILL_SCHED", v);
        assert(strata::core::chunked_prefill_sched_enabled());
    }

    // Toggle dynamically back OFF.
    set_env_var("STRATA_CHUNKED_PREFILL_SCHED", "0");
    assert(!strata::core::chunked_prefill_sched_enabled());
    set_env_var("STRATA_CHUNKED_PREFILL_SCHED", nullptr);
    assert(!strata::core::chunked_prefill_sched_enabled());

    // Env config parsing + Wave32/WMMA tile alignment.
    set_env_var("STRATA_CHUNKED_PREFILL_BUDGET", "530");
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", "28672");
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", "1024");
    const auto cfg = strata::core::ChunkedPrefillConfig::from_env();
    assert(cfg.token_budget == 512u);  // 530 aligned down to WMMA 64-tile multiple
    assert(cfg.vram_cap_mib == 28672u);
    assert(cfg.vram_safety_floor_mib == 1024u);

    // Clean up env.
    set_env_var("STRATA_CHUNKED_PREFILL_BUDGET", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", nullptr);

    ++g_tests_passed;
    std::printf("[PASS] 1. Dynamic env toggle (STRATA_CHUNKED_PREFILL_SCHED default OFF, runtime flip, tile-aligned env config)\n");
}

void test_2_decode_first_and_exact_budget_piggybacking() {
    auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
    cfg.token_budget = 512u;
    cfg.kv_mib_per_token = 0.0625;
    strata::core::ChunkedPrefillScheduler sched(cfg);

    // Two active decode requests: req 1 (spec_k=0 -> 1 tok), req 2 (spec_k=3 -> 4 toks).
    assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 32u, .spec_k = 0u}));
    assert(sched.add_request({.request_id = 2u, .prompt_tokens = 0u, .max_new_tokens = 32u, .spec_k = 3u}));
    // One waiting 2048-token prefill.
    assert(sched.add_request({.request_id = 3u, .prompt_tokens = 2048u, .max_new_tokens = 16u, .spec_k = 0u}));

    const auto plan = sched.schedule_step(/*current_vram_used_mib=*/4096u);
    assert(!plan.decode_stalled);
    assert(!plan.vram_throttled);
    assert(plan.decode_slices.size() == 2u);
    assert(plan.decode_slices[0].request_id == 1u && plan.decode_slices[0].num_tokens == 1u);
    assert(plan.decode_slices[1].request_id == 2u && plan.decode_slices[1].num_tokens == 4u && plan.decode_slices[1].spec_k == 3u);
    assert(plan.decode_tokens_scheduled == 5u);

    // Prefill piggybacks exact remaining budget: 512 - 5 = 507 tokens -> total batch = 512 (WMMA aligned).
    assert(plan.prefill_slices.size() == 1u);
    assert(plan.prefill_slices[0].request_id == 3u);
    assert(plan.prefill_slices[0].token_offset == 0u);
    assert(plan.prefill_slices[0].num_tokens == 507u);
    assert(!plan.prefill_slices[0].finishes_prefill);
    assert(plan.prefill_tokens_scheduled == 507u);
    assert(plan.total_tokens_scheduled == 512u);

    // Commit with partial speculative acceptance (2 of 4 accepted for req 2) and EOS for req 1.
    std::unordered_map<std::uint64_t, std::uint32_t> accepted{{2u, 2u}};
    std::vector<std::uint64_t> eos{1u};
    sched.commit_step(plan, &accepted, &eos);

    assert(sched.find_request(1u)->phase == strata::core::RequestPhase::Completed);
    assert(sched.find_request(2u)->decode_done == 2u);
    assert(sched.find_request(2u)->phase == strata::core::RequestPhase::RunningDecode);
    assert(sched.find_request(3u)->prefill_done == 507u);
    assert(sched.find_request(3u)->phase == strata::core::RequestPhase::RunningPrefill);

    ++g_tests_passed;
    std::printf("[PASS] 2. Decode-first scheduling + exact token-budget prefill piggybacking (5 decode + 507 prefill = 512)\n");
}

void test_3_32k_prefill_stall_free_concurrent_decode() {
    auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
    cfg.token_budget = 512u;
    cfg.kv_mib_per_token = 0.03125;  // 32 KiB/tok -> 32K prompt = 1024 MiB KV
    strata::core::ChunkedPrefillScheduler sched(cfg);

    // Interactive decode request with spec_k=2 (3 verify tokens/step).
    assert(sched.add_request({.request_id = 10u, .prompt_tokens = 0u, .max_new_tokens = 300u, .spec_k = 2u}));
    // Concurrent 32K long-context prefill request.
    constexpr std::uint32_t kPrompt32K = 32768u;
    assert(sched.add_request({.request_id = 20u, .prompt_tokens = kPrompt32K, .max_new_tokens = 4u, .spec_k = 0u}));

    std::uint32_t steps_during_32k = 0u;
    std::uint32_t sum_prefill_chunks = 0u;
    std::uint32_t base_vram_mib = 8192u;  // Model weights + runtime overhead on RX 7800 XT

    while (sched.find_request(20u)->phase == strata::core::RequestPhase::WaitingPrefill ||
           sched.find_request(20u)->phase == strata::core::RequestPhase::RunningPrefill) {
        const std::uint32_t cur_vram = base_vram_mib + sched.total_tracked_kv_vram_mib();
        const auto plan = sched.schedule_step(cur_vram);

        // Zero decode ITL stalls across the entire 32K prefill!
        assert(!plan.decode_stalled);
        assert(plan.decode_slices.size() == 1u);
        assert(plan.decode_slices[0].request_id == 10u);
        assert(plan.decode_tokens_scheduled == 3u);
        assert(plan.total_tokens_scheduled <= 512u);
        assert(plan.prefill_slices.size() == 1u);
        assert(plan.prefill_slices[0].request_id == 20u);

        sum_prefill_chunks += plan.prefill_tokens_scheduled;
        ++steps_during_32k;

        // Commit 1 accepted decode token per step so req 10 stays active across all 65 steps.
        std::unordered_map<std::uint64_t, std::uint32_t> accepted{{10u, 1u}};
        sched.commit_step(plan, &accepted, nullptr);
        assert(steps_during_32k <= 100u);  // Guard against infinite loop
    }

    // ceil(32768 / 509) = 65 steps.
    assert(steps_during_32k == 65u);
    assert(sum_prefill_chunks == kPrompt32K);
    assert(sched.find_request(20u)->phase == strata::core::RequestPhase::RunningDecode);
    assert(sched.find_request(20u)->prefill_done == kPrompt32K);
    assert(sched.find_request(10u)->decode_done == 65u);

    // Next step decodes both req 10 and req 20 concurrently.
    const auto post_plan = sched.step_and_commit(base_vram_mib + sched.total_tracked_kv_vram_mib());
    assert(!post_plan.decode_stalled);
    assert(post_plan.decode_slices.size() == 2u);
    assert(post_plan.decode_tokens_scheduled == 4u);  // 3 (req 10) + 1 (req 20)

    ++g_tests_passed;
    std::printf("[PASS] 3. 32K prompt completed in %u stall-free piggybacked steps (0 decode stalls)\n", steps_during_32k);
}

void test_4_anti_starvation_guarantee() {
    auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
    cfg.token_budget = 64u;
    cfg.min_prefill_chunk = 16u;
    cfg.max_prefill_starvation_steps = 3u;
    cfg.kv_mib_per_token = 0.0;
    strata::core::ChunkedPrefillScheduler sched(cfg);

    // 16 decode requests with spec_k=3 -> 64 decode tokens/step (100% of budget).
    for (std::uint64_t id = 1u; id <= 16u; ++id) {
        assert(sched.add_request({.request_id = id, .prompt_tokens = 0u, .max_new_tokens = 100u, .spec_k = 3u}));
    }
    // Waiting prefill request that would otherwise starve indefinitely.
    assert(sched.add_request({.request_id = 100u, .prompt_tokens = 256u, .max_new_tokens = 16u, .spec_k = 0u}));

    // Steps 1..3: decode consumes all 64 tokens; prefill accumulates starvation count.
    for (int s = 1; s <= 3; ++s) {
        const auto plan = sched.step_and_commit(4096u);
        assert(!plan.anti_starvation_triggered);
        assert(plan.decode_tokens_scheduled == 64u);
        assert(plan.prefill_tokens_scheduled == 0u);
        assert(sched.find_request(100u)->starved_steps == static_cast<std::uint32_t>(s));
    }

    // Step 4: anti-starvation triggers and guarantees min_prefill_chunk (16 tokens).
    const auto plan4 = sched.step_and_commit(4096u);
    assert(plan4.anti_starvation_triggered);
    assert(plan4.prefill_tokens_scheduled == 16u);
    assert(plan4.decode_tokens_scheduled == 48u);
    assert(plan4.total_tokens_scheduled == 64u);
    assert(sched.find_request(100u)->prefill_done == 16u);
    assert(sched.find_request(100u)->starved_steps == 0u);
    assert(sched.stats().total_anti_starvation_grants == 1u);

    ++g_tests_passed;
    std::printf("[PASS] 4. Anti-starvation reserves min_prefill_chunk=16 after 3 starved steps\n");
}

void test_5_vram_headroom_throttling_and_swap_preemption() {
    auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
    cfg.token_budget = 512u;
    cfg.min_prefill_chunk = 64u;
    cfg.vram_cap_mib = strata::core::kChunkedPrefillRx7800XtDisplayCapMiB;  // 15360 MiB
    cfg.vram_safety_floor_mib = 512u;
    cfg.vram_throttle_headroom_mib = 1024u;
    cfg.kv_mib_per_token = 0.0625;
    cfg.default_preemption_mode = strata::core::PreemptionMode::SwapToHostRam;
    strata::core::ChunkedPrefillScheduler sched(cfg);

    // Active decode request (req 1, 256 MiB KV) + in-progress prefill (req 2, 400 MiB KV).
    assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 64u, .spec_k = 0u, .priority = 1u, .initial_kv_vram_mib = 256u}));
    assert(sched.add_request({.request_id = 2u, .prompt_tokens = 4096u, .max_new_tokens = 32u, .spec_k = 0u, .priority = 0u, .initial_kv_vram_mib = 400u}));

    // Advance req 2 into RunningPrefill with healthy VRAM.
    const auto p0 = sched.step_and_commit(10000u);
    assert(!p0.vram_throttled);
    assert(p0.prefill_tokens_scheduled == 511u);
    assert(sched.find_request(2u)->phase == strata::core::RequestPhase::RunningPrefill);
    const std::uint32_t prefill_before_swap = sched.find_request(2u)->prefill_done;

    // Soft VRAM throttling zone: 14600 MiB used -> 760 MiB headroom (< 1024 MiB soft threshold, > 512 MiB floor).
    const auto p_soft = sched.schedule_step(14600u);
    assert(p_soft.vram_throttled);
    assert(p_soft.preemptions.empty());
    assert(!p_soft.decode_stalled);
    assert(p_soft.prefill_tokens_scheduled > 0u && p_soft.prefill_tokens_scheduled < 511u);

    // Hard safety floor breach: 15100 MiB used -> 260 MiB headroom (< 512 MiB floor).
    // Should preempt req 2 (lower priority / RunningPrefill) via SwapToHostRam (strictly 0-SSD PASS).
    const auto p_hard = sched.schedule_step(15100u);
    assert(p_hard.vram_throttled);
    assert(p_hard.preemptions.size() == 1u);
    assert(p_hard.preemptions[0].request_id == 2u);
    assert(p_hard.preemptions[0].mode == strata::core::PreemptionMode::SwapToHostRam);
    assert(p_hard.preemptions[0].zero_ssd_pass);
    assert(p_hard.preemptions[0].reclaimed_vram_mib >= 400u);
    assert(sched.find_request(2u)->phase == strata::core::RequestPhase::Preempted);
    assert(sched.find_request(2u)->prefill_done == prefill_before_swap);  // Progress preserved in host RAM!
    assert(sched.find_request(2u)->host_ram_kv_mib >= 400u);
    assert(sched.find_request(1u)->phase == strata::core::RequestPhase::RunningDecode);  // Decode protected!
    assert(!p_hard.decode_stalled);
    assert(sched.stats().total_ssd_spills == 0u);
    sched.commit_step(p_hard);

    // VRAM headroom recovers (12000 MiB used -> 3360 MiB headroom >= 1024 MiB) -> req 2 resumes cleanly.
    const auto p_resume = sched.step_and_commit(12000u);
    assert(!p_resume.vram_throttled);
    assert(sched.preempted_count() == 0u);
    assert(sched.find_request(2u)->phase == strata::core::RequestPhase::RunningPrefill);
    assert(sched.find_request(2u)->prefill_done > prefill_before_swap);
    assert(sched.find_request(2u)->host_ram_kv_mib == 0u);
    assert(sched.stats().total_resumes == 1u);
    assert(sched.stats().total_ssd_spills == 0u);

    ++g_tests_passed;
    std::printf("[PASS] 5. RX 7800 XT 15360 MiB VRAM throttling, SwapToHostRam preemption (0-SSD PASS), and resume\n");
}

void test_6_recompute_preemption_and_dual_gpu_28gib() {
    auto cfg = strata::core::ChunkedPrefillConfig::dual_gpu_28gib_default();
    assert(cfg.vram_cap_mib == 28672u);
    assert(cfg.token_budget == 2048u);
    cfg.default_preemption_mode = strata::core::PreemptionMode::Recompute;
    cfg.kv_mib_per_token = 0.0;
    strata::core::ChunkedPrefillScheduler sched(cfg);

    assert(sched.add_request({.request_id = 50u, .prompt_tokens = 1000u, .max_new_tokens = 20u, .spec_k = 0u, .priority = 0u, .initial_kv_vram_mib = 1200u}));
    // Finish prefill in 1 step and generate 3 decode tokens.
    auto p1 = sched.step_and_commit(16000u);
    assert(p1.prefill_tokens_scheduled == 1000u);
    assert(sched.find_request(50u)->phase == strata::core::RequestPhase::RunningDecode);
    for (int i = 0; i < 3; ++i) {
        sched.step_and_commit(16000u);
    }
    assert(sched.find_request(50u)->decode_done == 3u);

    // Breach dual-GPU safety floor (28672 - 28000 = 672 < 1024 MiB) -> Recompute preemption!
    const auto p_preempt = sched.schedule_step(28000u);
    assert(p_preempt.preemptions.size() == 1u);
    assert(p_preempt.preemptions[0].mode == strata::core::PreemptionMode::Recompute);
    assert(p_preempt.preemptions[0].zero_ssd_pass);
    assert(sched.find_request(50u)->phase == strata::core::RequestPhase::Preempted);
    assert(sched.find_request(50u)->prefill_done == 0u);
    assert(sched.find_request(50u)->effective_prompt_tokens == 1003u);  // 1000 prompt + 3 decoded tokens
    assert(sched.find_request(50u)->host_ram_kv_mib == 0u);
    assert(sched.stats().total_ssd_spills == 0u);
    sched.commit_step(p_preempt);

    // Resume on headroom recovery -> re-prefills 1003 tokens and returns to RunningDecode.
    const auto p_re = sched.step_and_commit(16000u);
    assert(p_re.prefill_tokens_scheduled == 1003u);
    assert(sched.find_request(50u)->phase == strata::core::RequestPhase::RunningDecode);

    ++g_tests_passed;
    std::printf("[PASS] 6. Dual-GPU 28 GiB Recompute preemption (0-SSD PASS) & re-prefill recovery\n");
}

void test_7_request_cancellation() {
    auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
    cfg.token_budget = 256u;
    strata::core::ChunkedPrefillScheduler sched(cfg);

    assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 32u, .initial_kv_vram_mib = 128u}));
    assert(sched.add_request({.request_id = 2u, .prompt_tokens = 1024u, .max_new_tokens = 32u, .initial_kv_vram_mib = 256u}));
    assert(sched.add_request({.request_id = 3u, .prompt_tokens = 1024u, .max_new_tokens = 32u, .initial_kv_vram_mib = 64u}));

    // Step once so req 2 enters RunningPrefill while req 3 stays WaitingPrefill.
    sched.step_and_commit(4096u);
    assert(sched.find_request(2u)->phase == strata::core::RequestPhase::RunningPrefill);
    assert(sched.find_request(3u)->phase == strata::core::RequestPhase::WaitingPrefill);

    // Cancel decode (1), running prefill (2), and waiting prefill (3).
    assert(sched.cancel_request(1u));
    assert(sched.cancel_request(2u));
    assert(sched.cancel_request(3u));

    // Duplicate & unknown cancellations return false safely.
    assert(!sched.cancel_request(1u));
    assert(!sched.cancel_request(9999u));

    assert(sched.total_tracked_kv_vram_mib() == 0u);
    assert(sched.active_decode_count() == 0u);
    assert(sched.pending_prefill_count() == 0u);
    assert(sched.stats().total_cancellations == 3u);

    const auto plan = sched.step_and_commit(4096u);
    assert(plan.empty());
    assert(!plan.decode_stalled);

    ++g_tests_passed;
    std::printf("[PASS] 7. Request cancellation across decode, running-prefill, and waiting-prefill states\n");
}

void test_8_edge_cases_and_overflow_guards() {
    // (a) Empty queues.
    {
        strata::core::ChunkedPrefillScheduler sched;
        const auto plan = sched.step_and_commit(4096u);
        assert(plan.empty());
        assert(!plan.decode_stalled);
        assert(!plan.vram_throttled);
    }

    // (b) Zero token budget.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.token_budget = 0u;
        strata::core::ChunkedPrefillScheduler sched(cfg);
        assert(sched.add_request({.request_id = 1u, .prompt_tokens = 512u, .max_new_tokens = 8u}));
        const auto p_prefill_only = sched.step_and_commit(4096u);
        assert(p_prefill_only.empty());
        assert(!p_prefill_only.decode_stalled);

        assert(sched.add_request({.request_id = 2u, .prompt_tokens = 0u, .max_new_tokens = 8u}));
        const auto p_with_decode = sched.step_and_commit(4096u);
        assert(p_with_decode.empty());
        assert(p_with_decode.decode_stalled);
    }

    // (c) Decode-only & prefill-only + zero prompt / zero max_new_tokens + duplicate/zero ID rejection.
    {
        strata::core::ChunkedPrefillScheduler sched;
        assert(!sched.add_request({.request_id = 0u, .prompt_tokens = 10u, .max_new_tokens = 10u}));
        assert(sched.add_request({.request_id = 7u, .prompt_tokens = 0u, .max_new_tokens = 0u}));
        assert(sched.find_request(7u)->phase == strata::core::RequestPhase::Completed);

        // Prefill-only.
        assert(sched.add_request({.request_id = 8u, .prompt_tokens = 128u, .max_new_tokens = 4u}));
        assert(!sched.add_request({.request_id = 8u, .prompt_tokens = 64u, .max_new_tokens = 4u}));  // Duplicate active ID
        const auto p_po = sched.step_and_commit(4096u);
        assert(p_po.decode_tokens_scheduled == 0u);
        assert(p_po.prefill_tokens_scheduled == 128u);
        assert(!p_po.decode_stalled);

        // Now decode-only.
        const auto p_do = sched.step_and_commit(4096u);
        assert(p_do.decode_tokens_scheduled == 1u);
        assert(p_do.prefill_tokens_scheduled == 0u);
    }

    // (d) Speculative overflow guard (spec_k = UINT32_MAX) & oversubscribed VRAM underflow guard.
    {
        strata::core::ChunkedPrefillScheduler sched;
        assert(sched.add_request({.request_id = 42u, .prompt_tokens = 0u, .max_new_tokens = 10u,
                                  .spec_k = std::numeric_limits<std::uint32_t>::max()}));
        assert(sched.find_request(42u)->decode_step_tokens() == std::numeric_limits<std::uint32_t>::max());

        const auto p_ovf = sched.schedule_step(/*current_vram_used_mib=*/99999u);
        assert(p_ovf.vram_headroom_mib_before == 0u);  // No uint32 underflow
        assert(p_ovf.decode_stalled);                  // Safely stalled, no wraparound
        assert(p_ovf.decode_slices.empty());
    }

    // (e) Optional per-chunk Wave32/WMMA tile alignment with exact final tail.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.token_budget = 256u;
        cfg.tile_alignment = 64u;
        cfg.align_prefill_chunks_to_tile = true;
        cfg.kv_mib_per_token = 0.0;
        strata::core::ChunkedPrefillScheduler sched(cfg);

        assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 10u, .spec_k = 0u}));
        assert(sched.add_request({.request_id = 2u, .prompt_tokens = 300u, .max_new_tokens = 4u, .spec_k = 0u}));

        // Step 1: 1 decode + floor(255 / 64) * 64 = 192 aligned prefill tokens (non-final chunk).
        const auto p1 = sched.step_and_commit(4096u);
        assert(p1.decode_tokens_scheduled == 1u);
        assert(p1.prefill_tokens_scheduled == 192u);
        assert(p1.prefill_tokens_scheduled % 64u == 0u);

        // Step 2: remaining tail = 300 - 192 = 108 tokens finishes prompt cleanly.
        const auto p2 = sched.step_and_commit(4096u);
        assert(p2.prefill_tokens_scheduled == 108u);
        assert(p2.prefill_slices[0].finishes_prefill);
        assert(sched.find_request(2u)->phase == strata::core::RequestPhase::RunningDecode);
    }

    ++g_tests_passed;
    std::printf("[PASS] 8. Edge cases & overflow guards (empty, zero budget, decode/prefill-only, UINT32_MAX spec_k, VRAM oversubscription, tile-aligned chunks)\n");
}

void test_9_adversarial_regressions() {
    // (a) Negative and ERANGE env strings must be rejected (no strtoull wraparound).
    set_env_var("STRATA_CHUNKED_PREFILL_BUDGET", "-18446744073709551615");
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", "-0");
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", "999999999999999999999999999");
    {
        const auto cfg = strata::core::ChunkedPrefillConfig::from_env();
        assert(cfg.token_budget == 512u);
        assert(cfg.vram_cap_mib == strata::core::kChunkedPrefillRx7800XtDisplayCapMiB);
        assert(cfg.vram_safety_floor_mib == 512u);
    }
    // Floor > default throttle headroom must clamp throttle headroom >= floor.
    set_env_var("STRATA_CHUNKED_PREFILL_BUDGET", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", nullptr);
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", "2048");
    {
        const auto cfg = strata::core::ChunkedPrefillConfig::from_env();
        assert(cfg.vram_safety_floor_mib == 2048u);
        assert(cfg.vram_throttle_headroom_mib >= cfg.vram_safety_floor_mib);
    }
    set_env_var("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", nullptr);

    // (b) UINT32_MAX - 1 current_vram_used_mib must NOT wrap around fits_vram in decode scheduling.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.kv_mib_per_token = 1.0;
        strata::core::ChunkedPrefillScheduler sched(cfg);
        assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 8u, .spec_k = 3u}));
        const auto p = sched.schedule_step(std::numeric_limits<std::uint32_t>::max() - 1u);
        assert(p.decode_stalled);
        assert(p.decode_slices.empty());
        assert(p.estimated_vram_after_mib == std::numeric_limits<std::uint32_t>::max() - 1u);
    }

    // (c) Huge kv_mib_per_token must saturate cleanly without double-to-uint32 UB.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.kv_mib_per_token = 1e12;
        strata::core::ChunkedPrefillScheduler sched(cfg);
        assert(sched.add_request({.request_id = 1u, .prompt_tokens = 0u, .max_new_tokens = 8u, .spec_k = 0u}));
        const auto p = sched.schedule_step(1000u);
        assert(p.decode_stalled);
        assert(p.decode_slices.empty());
    }

    // (d) Anti-starvation prioritizes starved prefill over newly arrived higher-priority prefill.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.token_budget = 64u;
        cfg.min_prefill_chunk = 16u;
        cfg.max_prefill_starvation_steps = 2u;
        cfg.kv_mib_per_token = 0.0;
        strata::core::ChunkedPrefillScheduler sched(cfg);

        for (std::uint64_t id = 1u; id <= 16u; ++id) {
            assert(sched.add_request({.request_id = id, .prompt_tokens = 0u, .max_new_tokens = 50u, .spec_k = 3u}));
        }
        // Low-priority prefill starves for 2 steps.
        assert(sched.add_request({.request_id = 100u, .prompt_tokens = 128u, .max_new_tokens = 8u, .priority = 0u}));
        sched.step_and_commit(4096u);
        sched.step_and_commit(4096u);
        assert(sched.find_request(100u)->starved_steps == 2u);

        // A brand-new high-priority prefill arrives; anti-starvation must still serve req 100 first.
        assert(sched.add_request({.request_id = 200u, .prompt_tokens = 128u, .max_new_tokens = 8u, .priority = 10u}));
        const auto p3 = sched.step_and_commit(4096u);
        assert(p3.anti_starvation_triggered);
        assert(p3.prefill_slices.size() == 1u);
        assert(p3.prefill_slices[0].request_id == 100u);
        assert(p3.prefill_slices[0].num_tokens == 16u);
        assert(sched.find_request(100u)->starved_steps == 0u);
    }

    // (e) max_prefill_starvation_steps == 0 disables anti-starvation cleanly instead of firing on step 1.
    {
        auto cfg = strata::core::ChunkedPrefillConfig::rx7800xt_default();
        cfg.token_budget = 64u;
        cfg.max_prefill_starvation_steps = 0u;
        cfg.kv_mib_per_token = 0.0;
        strata::core::ChunkedPrefillScheduler sched(cfg);
        for (std::uint64_t id = 1u; id <= 16u; ++id) {
            assert(sched.add_request({.request_id = id, .prompt_tokens = 0u, .max_new_tokens = 10u, .spec_k = 3u}));
        }
        assert(sched.add_request({.request_id = 100u, .prompt_tokens = 128u, .max_new_tokens = 8u}));
        const auto p = sched.step_and_commit(4096u);
        assert(!p.anti_starvation_triggered);
        assert(p.decode_tokens_scheduled == 64u);
    }

    ++g_tests_passed;
    std::printf("[PASS] 9. Adversarial regressions (env negative/ERANGE, VRAM wrap/UB, anti-starvation priority inversion, zero threshold)\n");
}

}  // namespace

int main() {
    test_1_dynamic_env_toggle();
    test_2_decode_first_and_exact_budget_piggybacking();
    test_3_32k_prefill_stall_free_concurrent_decode();
    test_4_anti_starvation_guarantee();
    test_5_vram_headroom_throttling_and_swap_preemption();
    test_6_recompute_preemption_and_dual_gpu_28gib();
    test_7_request_cancellation();
    test_8_edge_cases_and_overflow_guards();
    test_9_adversarial_regressions();

    std::printf("\nALL %d CHUNKED-PREFILL SCHEDULER TESTS PASSED.\n", g_tests_passed);
    return 0;
}
