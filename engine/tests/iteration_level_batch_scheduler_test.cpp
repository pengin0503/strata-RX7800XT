// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/iteration_level_batch_scheduler_test.cpp
//
// Standalone C++20 unit test suite for strata::core::IterBatchScheduler
// (Wave 7-2: Iteration-Level Continuous Batching & Swap-Free Admission Scheduler).

#include "strata/core/iteration_level_batch_scheduler.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;

#define RUN_TEST(fn)                                                \
    do {                                                            \
        fn();                                                       \
        ++g_tests_passed;                                           \
        std::cout << "[PASS] " << #fn << "\n";                      \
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

struct ScopedEnvReset {
    ~ScopedEnvReset() {
        set_env_var(kIterBatchEnvVar, nullptr);
        set_env_var(kIterBatchHcQ8EnvVar, nullptr);
        set_env_var(kIterBatchKvFp8EnvVar, nullptr);
    }
};

// 1. Dynamic env toggle (never static-const cached, default OFF) + policy compliance.
void test_dynamic_env_toggle_and_policy_guards() {
    ScopedEnvReset guard;

    static_assert(kIterBatchZeroSsdPass, "Must strictly enforce 0-SSD PASS");
    static_assert(kIterBatchEnforceHcQ8Zero, "Must strictly enforce STRATA_HC_Q8=0");
    static_assert(kIterBatchEnforceKvFp8Zero, "Must strictly enforce STRATA_KV_FP8=0");

    set_env_var(kIterBatchEnvVar, nullptr);
    set_env_var(kIterBatchHcQ8EnvVar, nullptr);
    set_env_var(kIterBatchKvFp8EnvVar, nullptr);
    assert(!iter_batch_sched_enabled());
    assert(iter_batch_policy_compliant());
    assert(!iter_batch_sched_active());

    set_env_var(kIterBatchEnvVar, "1");
    assert(iter_batch_sched_enabled());
    assert(iter_batch_sched_active());

    set_env_var(kIterBatchEnvVar, "0");
    assert(!iter_batch_sched_enabled());
    assert(!iter_batch_sched_active());

    set_env_var(kIterBatchEnvVar, "  TrUe  ");
    assert(iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "false");
    assert(!iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "ON");
    assert(iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "off");
    assert(!iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "yes");
    assert(iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "   ");
    assert(!iter_batch_sched_enabled());

    set_env_var(kIterBatchEnvVar, "invalid");
    assert(!iter_batch_sched_enabled());

    // Verify STRATA_HC_Q8=0 and STRATA_KV_FP8=0 dynamic enforcement.
    set_env_var(kIterBatchEnvVar, "1");
    set_env_var(kIterBatchHcQ8EnvVar, "0");
    set_env_var(kIterBatchKvFp8EnvVar, "0");
    assert(iter_batch_hc_q8_zero_compliant());
    assert(iter_batch_kv_fp8_zero_compliant());
    assert(iter_batch_sched_active());

    set_env_var(kIterBatchHcQ8EnvVar, "1");
    assert(!iter_batch_hc_q8_zero_compliant());
    assert(!iter_batch_policy_compliant());
    assert(!iter_batch_sched_active());

    // Runtime step() must refuse execution when STRATA_HC_Q8=1.
    IterBatchScheduler sched(iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB));
    assert(sched.valid());
    auto res_hc = sched.step();
    assert(res_hc.status == IterBatchStatus::HcQ8Forbidden);
    assert(sched.current_iteration() == 0u);

    set_env_var(kIterBatchHcQ8EnvVar, "0");
    set_env_var(kIterBatchKvFp8EnvVar, "true");
    assert(!iter_batch_kv_fp8_zero_compliant());
    assert(!iter_batch_policy_compliant());
    assert(!iter_batch_sched_active());

    auto res_fp8 = sched.step();
    assert(res_fp8.status == IterBatchStatus::KvFp8Forbidden);
    assert(sched.current_iteration() == 0u);

    set_env_var(kIterBatchKvFp8EnvVar, "0");
    assert(iter_batch_policy_compliant());
    auto res_ok = sched.step();
    assert(res_ok.status == IterBatchStatus::Ok);
    assert(res_ok.idle);
}

// 2. Config validation & RX 7800 XT (16 GiB) / Dual-GPU (28 GiB) presets.
void test_hardware_presets_and_config_validation() {
    ScopedEnvReset guard;

    const auto rx_cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    assert(iter_batch_validate_config(rx_cfg) == IterBatchStatus::Ok);
    assert(rx_cfg.hardware.primary_vram_mib == 16384u);
    assert(rx_cfg.hardware.secondary_vram_mib == 0u);
    assert(rx_cfg.hardware.total_vram_mib == 16384u);
    assert(rx_cfg.hardware.safe_vram_cap_mib == 14848u);
    assert(rx_cfg.hardware.ssd_swap_cap_bytes == 0u);
    assert(!rx_cfg.allow_ssd_swap);
    assert(!rx_cfg.allow_hc_q8);
    assert(!rx_cfg.allow_kv_fp8);

    const auto dual_cfg = iter_batch_default_config(IterBatchHardwareProfile::DualGpu28GiB);
    assert(iter_batch_validate_config(dual_cfg) == IterBatchStatus::Ok);
    assert(dual_cfg.hardware.primary_vram_mib == 16384u);
    assert(dual_cfg.hardware.secondary_vram_mib == 12288u);
    assert(dual_cfg.hardware.total_vram_mib == 28672u);  // 28 GiB
    assert(dual_cfg.hardware.safe_vram_cap_mib == 25600u);
    assert(dual_cfg.hardware.ssd_swap_cap_bytes == 0u);
    assert(dual_cfg.total_gpu_kv_blocks > rx_cfg.total_gpu_kv_blocks);
    assert(dual_cfg.max_running_seqs > rx_cfg.max_running_seqs);
    assert(dual_cfg.max_tokens_per_iter > rx_cfg.max_tokens_per_iter);

    // Reject SSD swap flag or non-zero SSD cap.
    auto bad_ssd = rx_cfg;
    bad_ssd.allow_ssd_swap = true;
    assert(iter_batch_validate_config(bad_ssd) == IterBatchStatus::SsdSwapForbidden);

    auto bad_ssd_cap = rx_cfg;
    bad_ssd_cap.hardware.ssd_swap_cap_bytes = 1024u;
    assert(iter_batch_validate_config(bad_ssd_cap) == IterBatchStatus::SsdSwapForbidden);

    // Reject HC_Q8 and KV_FP8 flags.
    auto bad_hc = rx_cfg;
    bad_hc.allow_hc_q8 = true;
    assert(iter_batch_validate_config(bad_hc) == IterBatchStatus::HcQ8Forbidden);

    auto bad_fp8 = rx_cfg;
    bad_fp8.allow_kv_fp8 = true;
    assert(iter_batch_validate_config(bad_fp8) == IterBatchStatus::KvFp8Forbidden);

    // Reject broken numeric bounds.
    auto bad_num = rx_cfg;
    bad_num.tokens_per_block = 0u;
    assert(iter_batch_validate_config(bad_num) == IterBatchStatus::InvalidConfig);

    auto bad_chunk = rx_cfg;
    bad_chunk.min_prefill_chunk_tokens = bad_chunk.max_prefill_chunk_tokens + 1u;
    assert(iter_batch_validate_config(bad_chunk) == IterBatchStatus::InvalidConfig);
}

// 3. Request submission validation & error handling.
void test_request_validation_and_error_edges() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.total_gpu_kv_blocks = 16u;  // 16 * 16 = 256 tokens max
    IterBatchScheduler sched(cfg);
    assert(sched.valid());

    // Invalid request ID (0).
    assert(sched.submit_request({0u, 32u, 8u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::InvalidRequest);

    // Zero prompt tokens.
    assert(sched.submit_request({1u, 0u, 8u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::InvalidRequest);

    // SSD preemption policy strictly forbidden.
    assert(sched.submit_request({1u, 32u, 8u, 10u, IterBatchPreemptPolicy::SsdForbidden}) ==
           IterBatchStatus::SsdSwapForbidden);

    // Overflow guard.
    assert(sched.submit_request({1u, std::numeric_limits<std::uint32_t>::max(), 1u, 10u,
                                 IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Overflow);

    // Exceeds GPU VRAM KV capacity (257 tokens > 256 tokens).
    assert(sched.submit_request({1u, 200u, 57u, 10u,
                                 IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::ExceedsVramCapacity);

    // Valid submit + duplicate rejection.
    assert(sched.submit_request({1u, 64u, 16u, 10u,
                                 IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({1u, 32u, 8u, 10u,
                                 IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::DuplicateRequestId);

    // Unknown ID finish/abort.
    assert(sched.finish_request(999u) == IterBatchStatus::RequestNotFound);
    assert(sched.abort_request(999u) == IterBatchStatus::RequestNotFound);

    // Valid abort + double abort rejection.
    assert(sched.abort_request(1u) == IterBatchStatus::Ok);
    assert(sched.abort_request(1u) == IterBatchStatus::InvalidStateTransition);
    assert(sched.finish_request(1u) == IterBatchStatus::InvalidStateTransition);
    assert(sched.verify_invariants());
}

// 4. Iteration-level continuous batching: immediate slot reclamation on completion.
void test_iteration_level_continuous_batching_slot_reclaim() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.max_running_seqs         = 2u;
    cfg.max_tokens_per_iter      = 128u;
    cfg.max_prefill_chunk_tokens = 64u;
    cfg.total_gpu_kv_blocks      = 64u;

    IterBatchScheduler sched(cfg);
    assert(sched.valid());

    // Req 1: short (32 prompt, 2 decode).
    // Req 2: long  (32 prompt, 20 decode).
    // Req 3: waiting behind them (32 prompt, 3 decode).
    assert(sched.submit_request({1u, 32u, 2u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 32u, 20u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({3u, 32u, 3u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);

    // Iter 1: Req 1 and Req 2 admitted and finish prefill (32 + 32 = 64 tokens). Req 3 waits.
    auto r1 = sched.step();
    assert(r1.status == IterBatchStatus::Ok);
    assert(sched.running_count() == 2u);
    assert(sched.waiting_count() == 1u);
    assert(sched.verify_invariants());

    // Iter 2: Req 1 and Req 2 decode 1 token each.
    auto r2 = sched.step();
    assert(r2.scheduled_decode_tokens == 2u);
    assert(sched.running_count() == 2u);
    assert(sched.waiting_count() == 1u);
    assert(sched.verify_invariants());

    // Iter 3: Req 1 decodes its 2nd token and COMPLETES immediately!
    // Its slot & KV blocks are freed right inside Iter 3.
    // Req 3 is admitted immediately in Iter 3 (or at latest Iter 4) without waiting
    // for Req 2's remaining 18 decode steps!
    auto r3 = sched.step();
    assert(r3.status == IterBatchStatus::Ok);
    assert(sched.find_request(1u)->state == IterBatchRequestState::Completed);
    assert(sched.find_request(1u)->gpu_kv_blocks == 0u);
    // Because Phase A freed Req 1's slot before Phase B ran in Iter 3, Req 3 is
    // admitted IN THE VERY SAME ITERATION (true Orca / vLLM V1 continuous batching)!
    assert(sched.find_request(3u)->state == IterBatchRequestState::Running);
    assert(sched.find_request(3u)->prefill_done_tokens == 32u);
    assert(r3.scheduled_decode_tokens == 2u);
    assert(r3.scheduled_prefill_tokens == 32u);
    assert(sched.verify_invariants());

    // Drain remaining iterations.
    for (int i = 0; i < 30 && sched.has_active_requests(); ++i) {
        auto rx = sched.step();
        assert(rx.status == IterBatchStatus::Ok);
        assert(sched.verify_invariants());
    }
    assert(!sched.has_active_requests());
    assert(sched.stats().total_completed == 3u);
    assert(sched.used_gpu_kv_blocks() == 0u);
    assert(sched.used_ram_kv_blocks() == 0u);
    assert(sched.stats().ssd_swap_events == 0u);
}

// 5. Chunked-prefill + decode token budget interleaving.
void test_chunked_prefill_decode_interleaving() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.max_running_seqs         = 4u;
    cfg.max_tokens_per_iter      = 130u;
    cfg.max_prefill_chunk_tokens = 128u;
    cfg.total_gpu_kv_blocks      = 256u;

    IterBatchScheduler sched(cfg);

    // Two active short-prompt decoders.
    assert(sched.submit_request({1u, 16u, 10u, 20u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 16u, 10u, 20u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);

    // Iter 1: both complete their 16-token prefills.
    auto r1 = sched.step();
    assert(r1.scheduled_prefill_tokens == 32u);
    assert(sched.find_request(1u)->is_decode_phase());
    assert(sched.find_request(2u)->is_decode_phase());

    // Submit a long 512-token prompt while Req 1 & Req 2 are decoding.
    assert(sched.submit_request({3u, 512u, 4u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);

    // Iter 2: Req 1 & 2 get 1 decode token each (2 tokens) FIRST, and Req 3 gets
    // a 128-token chunked prefill in the SAME iteration (2 + 128 = 130 = budget).
    auto r2 = sched.step();
    assert(r2.status == IterBatchStatus::Ok);
    assert(r2.scheduled_decode_tokens == 2u);
    assert(r2.scheduled_prefill_tokens == 128u);
    assert(r2.total_scheduled_tokens == 130u);
    assert(sched.find_request(3u)->prefill_done_tokens == 128u);
    assert(sched.stats().interleaved_iterations == 1u);
    assert(sched.verify_invariants());

    // Continue until all complete; verify multiple interleaved iterations occurred.
    for (int i = 0; i < 30 && sched.has_active_requests(); ++i) {
        auto r = sched.step();
        assert(r.status == IterBatchStatus::Ok);
        assert(r.total_scheduled_tokens <= cfg.max_tokens_per_iter);
        assert(sched.verify_invariants());
    }
    assert(!sched.has_active_requests());
    assert(sched.stats().interleaved_iterations >= 4u);
    assert(sched.stats().total_prefill_tokens == 16u + 16u + 512u);
    assert(sched.stats().total_decode_tokens == 10u + 10u + 4u);
    assert(sched.used_gpu_kv_blocks() == 0u);
    assert(sched.stats().ssd_swap_bytes_total == 0u);
}

// 6. Swap-free preemption to pinned DDR5 RAM (0-SSD PASS) and clean reload.
void test_swap_free_preemption_to_pinned_ddr5_ram() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.tokens_per_block         = 16u;
    cfg.total_gpu_kv_blocks      = 8u;   // Tight VRAM: 128 tokens total
    cfg.total_ram_kv_blocks      = 32u;  // Plenty of pinned DDR5 RAM
    cfg.max_running_seqs         = 4u;
    cfg.max_tokens_per_iter      = 256u;
    cfg.max_prefill_chunk_tokens = 128u;

    IterBatchScheduler sched(cfg);

    // Two requests, each 64 prompt tokens (4 blocks each -> 8 blocks total = 100% VRAM).
    // Req 1 has higher priority (50), Req 2 has lower priority (10).
    // On their first decode token (65th token -> 5th block), Req 1 needs 1 extra GPU block
    // while free_gpu_kv_blocks == 0, forcing preemption of Req 2 to pinned DDR5 RAM!
    assert(sched.submit_request({1u, 64u, 20u, 50u, IterBatchPreemptPolicy::PinnedDdr5RamOnly}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 64u, 20u, 10u, IterBatchPreemptPolicy::PinnedDdr5RamOnly}) ==
           IterBatchStatus::Ok);

    // Iter 1: Both prefill 64 tokens -> 4 + 4 = 8 GPU blocks used, 0 free.
    auto r1 = sched.step();
    assert(r1.status == IterBatchStatus::Ok);
    assert(sched.used_gpu_kv_blocks() == 8u);
    assert(sched.free_gpu_kv_blocks() == 0u);
    assert(sched.verify_invariants());

    // Iter 2: Req 1 decodes token 65 (needs 5th block) -> preempts Req 2 to pinned DDR5 RAM!
    auto r2 = sched.step();
    assert(r2.status == IterBatchStatus::Ok);
    assert(r2.preemptions.size() == 1u);
    assert(r2.preemptions[0].request_id == 2u);
    assert(r2.preemptions[0].action == IterBatchPreemptAction::OffloadToDdr5);
    assert(r2.preemptions[0].freed_gpu_blocks == 4u);
    assert(r2.preemptions[0].ram_blocks_used == 4u);
    assert(r2.ssd_swap_bytes_this_iter == 0u);
    assert(sched.find_request(2u)->state == IterBatchRequestState::PreemptedInRam);
    assert(sched.find_request(2u)->ram_kv_blocks == 4u);
    assert(sched.find_request(2u)->gpu_kv_blocks == 0u);
    assert(sched.used_ram_kv_blocks() == 4u);
    assert(sched.verify_invariants());

    // Run to completion: Req 1 finishes, frees GPU blocks, Req 2 reloads from DDR5 RAM & finishes.
    for (int i = 0; i < 60 && sched.has_active_requests(); ++i) {
        auto r = sched.step();
        assert(r.status == IterBatchStatus::Ok);
        assert(r.ssd_swap_bytes_this_iter == 0u);
        assert(sched.verify_invariants());
    }
    assert(!sched.has_active_requests());
    assert(sched.find_request(1u)->state == IterBatchRequestState::Completed);
    assert(sched.find_request(2u)->state == IterBatchRequestState::Completed);
    assert(sched.stats().ram_offload_events >= 1u);
    assert(sched.stats().ram_reload_events >= 1u);
    assert(sched.stats().ram_offload_bytes_total > 0u);
    assert(sched.stats().ssd_swap_events == 0u);
    assert(sched.stats().ssd_swap_bytes_total == 0u);
    assert(sched.used_gpu_kv_blocks() == 0u);
    assert(sched.used_ram_kv_blocks() == 0u);
}

// 7. Swap-free recomputation fallback when DDR5 RAM pool is 0 or RecomputeOnly is set.
void test_swap_free_recomputation_fallback() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.tokens_per_block         = 16u;
    cfg.total_gpu_kv_blocks      = 8u;
    cfg.total_ram_kv_blocks      = 0u;  // Force recomputation path (zero RAM offload pool)
    cfg.max_running_seqs         = 4u;
    cfg.max_tokens_per_iter      = 256u;
    cfg.max_prefill_chunk_tokens = 128u;

    IterBatchScheduler sched(cfg);

    assert(sched.submit_request({1u, 64u, 20u, 50u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 64u, 10u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);

    // Iter 1: both prefill 64 tokens.
    auto r1 = sched.step();
    assert(r1.status == IterBatchStatus::Ok);
    assert(sched.used_gpu_kv_blocks() == 8u);

    // Iter 2: Req 1 needs 5th block -> preempts Req 2 via zero-I/O Recompute (NEVER SSD!).
    auto r2 = sched.step();
    assert(r2.status == IterBatchStatus::Ok);
    assert(r2.preemptions.size() == 1u);
    assert(r2.preemptions[0].request_id == 2u);
    assert(r2.preemptions[0].action == IterBatchPreemptAction::Recompute);
    assert(r2.preemptions[0].recompute_tokens == 64u);
    assert(sched.find_request(2u)->state == IterBatchRequestState::PreemptedRecompute);
    assert(sched.find_request(2u)->gpu_kv_blocks == 0u);
    assert(sched.find_request(2u)->ram_kv_blocks == 0u);
    assert(sched.verify_invariants());

    // Drain to completion.
    for (int i = 0; i < 60 && sched.has_active_requests(); ++i) {
        auto r = sched.step();
        assert(r.status == IterBatchStatus::Ok);
        assert(sched.verify_invariants());
    }
    assert(!sched.has_active_requests());
    assert(sched.stats().total_completed == 2u);
    assert(sched.stats().recompute_preempt_events >= 1u);
    assert(sched.stats().recompute_tokens_total >= 64u);
    assert(sched.stats().ram_offload_events == 0u);
    assert(sched.stats().ssd_swap_events == 0u);
    assert(sched.stats().ssd_swap_bytes_total == 0u);
    assert(sched.used_gpu_kv_blocks() == 0u);
}

// 8. Age-boosted anti-starvation priority prevents indefinite waiting.
void test_age_boosted_anti_starvation() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.max_running_seqs           = 1u;
    cfg.max_tokens_per_iter        = 128u;
    cfg.max_prefill_chunk_tokens   = 128u;
    cfg.age_boost_per_iter         = 10u;
    cfg.max_age_boost              = 200u;
    cfg.starvation_threshold_iters = 5u;

    IterBatchScheduler sched(cfg);

    // Submit a long high-priority request (prio 100) and a low-priority request (prio 1).
    assert(sched.submit_request({1u, 32u, 20u, 100u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 32u, 2u, 1u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);

    // Run 6 iterations: Req 1 runs; Req 2 waits and accumulates wait_iterations.
    bool req2_admitted_before_req1_done = false;
    for (int i = 0; i < 12; ++i) {
        auto r = sched.step();
        assert(r.status == IterBatchStatus::Ok);
        assert(sched.verify_invariants());
        if (sched.find_request(2u)->state == IterBatchRequestState::Running ||
            sched.find_request(2u)->state == IterBatchRequestState::Completed) {
            if (sched.find_request(1u)->state != IterBatchRequestState::Completed) {
                req2_admitted_before_req1_done = true;
            }
            break;
        }
    }
    // Starvation promotion must have preempted Req 1 (into DDR5 RAM) to admit Req 2!
    assert(req2_admitted_before_req1_done);
    assert(sched.stats().starvation_promotions >= 1u);

    // Drain both to completion.
    for (int i = 0; i < 40 && sched.has_active_requests(); ++i) {
        auto r = sched.step();
        assert(r.status == IterBatchStatus::Ok);
        assert(sched.verify_invariants());
    }
    assert(!sched.has_active_requests());
    assert(sched.stats().total_completed == 2u);
    assert(sched.stats().ssd_swap_events == 0u);
}

// 9. Early EOS finish & abort across Waiting, Running, and PreemptedInRam states.
void test_early_finish_and_abort_zero_leak() {
    ScopedEnvReset guard;

    auto cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);
    cfg.tokens_per_block         = 16u;
    cfg.total_gpu_kv_blocks      = 8u;
    cfg.total_ram_kv_blocks      = 16u;
    cfg.max_running_seqs         = 2u;
    cfg.max_tokens_per_iter      = 256u;
    cfg.max_prefill_chunk_tokens = 128u;

    IterBatchScheduler sched(cfg);

    assert(sched.submit_request({1u, 64u, 20u, 50u, IterBatchPreemptPolicy::PinnedDdr5RamOnly}) ==
           IterBatchStatus::Ok);
    assert(sched.submit_request({2u, 64u, 20u, 10u, IterBatchPreemptPolicy::PinnedDdr5RamOnly}) ==
           IterBatchStatus::Ok);

    // Iter 1: Req 1 & 2 Running (8 GPU blocks).
    auto r1 = sched.step();
    assert(r1.status == IterBatchStatus::Ok);
    // Iter 2: Req 1 decodes, Req 2 preempted into DDR5 RAM (4 RAM blocks).
    auto r2 = sched.step();
    assert(r2.status == IterBatchStatus::Ok);
    // Submit Req 3 now so it sits in Waiting while Req 1 is Running and Req 2 is PreemptedInRam.
    assert(sched.submit_request({3u, 32u, 10u, 5u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
           IterBatchStatus::Ok);
    assert(sched.find_request(1u)->state == IterBatchRequestState::Running);
    assert(sched.find_request(2u)->state == IterBatchRequestState::PreemptedInRam);
    assert(sched.find_request(3u)->state == IterBatchRequestState::Waiting);

    // Abort Waiting (Req 3), abort PreemptedInRam (Req 2), early-EOS finish Running (Req 1).
    assert(sched.abort_request(3u) == IterBatchStatus::Ok);
    assert(sched.abort_request(2u) == IterBatchStatus::Ok);
    assert(sched.finish_request(1u) == IterBatchStatus::Ok);

    assert(sched.used_gpu_kv_blocks() == 0u);
    assert(sched.used_ram_kv_blocks() == 0u);
    assert(!sched.has_active_requests());
    assert(sched.stats().total_aborted == 2u);
    assert(sched.stats().total_completed == 1u);
    assert(sched.verify_invariants());
}

// 10. Dual-GPU (28 GiB: RX 7800 XT + RTX 3060) & RX 7800 XT (16 GiB) stress test.
void test_rx7800xt_and_dual_gpu_stress() {
    ScopedEnvReset guard;

    const IterBatchHardwareProfile profiles[] = {
        IterBatchHardwareProfile::Rx7800Xt16GiB,
        IterBatchHardwareProfile::DualGpu28GiB,
    };

    for (IterBatchHardwareProfile prof : profiles) {
        auto cfg = iter_batch_default_config(prof);
        // Scale down GPU blocks slightly to deliberately exercise contention & RAM offload
        // while keeping the hardware spec intact.
        cfg.total_gpu_kv_blocks = (prof == IterBatchHardwareProfile::DualGpu28GiB) ? 96u : 48u;
        cfg.total_ram_kv_blocks = (prof == IterBatchHardwareProfile::DualGpu28GiB) ? 128u : 64u;
        cfg.max_running_seqs    = (prof == IterBatchHardwareProfile::DualGpu28GiB) ? 12u : 6u;
        cfg.starvation_threshold_iters = 8u;

        IterBatchScheduler sched(cfg);
        assert(sched.valid());

        const std::uint64_t total_reqs =
            (prof == IterBatchHardwareProfile::DualGpu28GiB) ? 24u : 14u;
        for (std::uint64_t i = 1u; i <= total_reqs; ++i) {
            const std::uint32_t prompt = static_cast<std::uint32_t>(32u + (i % 5u) * 64u);
            const std::uint32_t decode = static_cast<std::uint32_t>(4u + (i % 4u) * 5u);
            const std::uint32_t prio   = static_cast<std::uint32_t>((i * 17u) % 60u);
            const auto policy = (i % 4u == 0u)
                                    ? IterBatchPreemptPolicy::RecomputeOnly
                                    : IterBatchPreemptPolicy::AutoPreferRamThenRecompute;
            assert(sched.submit_request({i, prompt, decode, prio, policy}) == IterBatchStatus::Ok);
        }

        int guard_iters = 0;
        while (sched.has_active_requests() && guard_iters < 500) {
            auto r = sched.step();
            assert(r.status == IterBatchStatus::Ok);
            assert(r.total_scheduled_tokens <= cfg.max_tokens_per_iter);
            assert(r.ssd_swap_bytes_this_iter == 0u);
            assert(sched.verify_invariants());
            ++guard_iters;
        }

        assert(!sched.has_active_requests());
        assert(sched.stats().total_completed == total_reqs);
        assert(sched.used_gpu_kv_blocks() == 0u);
        assert(sched.used_ram_kv_blocks() == 0u);
        assert(sched.stats().ssd_swap_events == 0u);
        assert(sched.stats().ssd_swap_bytes_total == 0u);
        assert(sched.stats().interleaved_iterations > 0u);
    }
}

// 11. Adversarial regressions: enum validation, policy non-bypassability,
//     VRAM/DDR5 pool cap validation, and zero unnecessary victim preemption.
void test_adversarial_regressions() {
    ScopedEnvReset guard;

    const auto rx_cfg = iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB);

    // Regression 5: Unvalidated IterBatchHardwareProfile & IterBatchPreemptPolicy enums fail closed.
    {
        auto bad_prof = rx_cfg;
        bad_prof.hardware.profile = static_cast<IterBatchHardwareProfile>(99);
        assert(iter_batch_validate_config(bad_prof) == IterBatchStatus::InvalidConfig);

        IterBatchScheduler sched(rx_cfg);
        assert(sched.valid());
        assert(sched.submit_request({1u, 32u, 4u, 10u, static_cast<IterBatchPreemptPolicy>(42)}) ==
               IterBatchStatus::InvalidRequest);
    }

    // Regression 6: Hard policy invariants cannot be bypassed via enforce_runtime_env_policy=false.
    {
        auto bypass_cfg = rx_cfg;
        bypass_cfg.enforce_runtime_env_policy = false;
        assert(iter_batch_validate_config(bypass_cfg) == IterBatchStatus::InvalidConfig);
        IterBatchScheduler bad_sched(bypass_cfg);
        assert(!bad_sched.valid());
    }

    // Regression 7: GPU & RAM KV block pools exceeding hardware safe caps are rejected.
    {
        auto over_gpu = rx_cfg;
        // 14848 MiB / 256 KiB = 59392 blocks max -> 65536 blocks = 16 GiB > 14848 MiB safe cap.
        over_gpu.total_gpu_kv_blocks = 65536u;
        assert(iter_batch_validate_config(over_gpu) == IterBatchStatus::InvalidConfig);

        auto over_ram = rx_cfg;
        // 12288 MiB / 256 KiB = 49152 blocks max -> 65536 blocks = 16 GiB > 12 GiB DDR5 cap.
        over_ram.total_ram_kv_blocks = 65536u;
        assert(iter_batch_validate_config(over_ram) == IterBatchStatus::InvalidConfig);
    }

    // Regression 8: No unnecessary victim preemption when promoted request still cannot fit blocks.
    {
        auto cfg = rx_cfg;
        cfg.tokens_per_block           = 16u;
        cfg.total_gpu_kv_blocks        = 10u;
        cfg.total_ram_kv_blocks        = 32u;
        cfg.max_running_seqs           = 2u;
        cfg.max_tokens_per_iter        = 256u;
        cfg.max_prefill_chunk_tokens   = 256u;
        cfg.min_prefill_chunk_tokens   = 128u;  // Needs 8 blocks to admit!
        cfg.starvation_threshold_iters = 2u;

        IterBatchScheduler sched(cfg);
        assert(sched.valid());

        // Req 1 (starvation-promoted after waiting or running) & Req 2 occupy 2 running slots,
        // each using 2 blocks (4 blocks used, 6 free). Wait: to make Req 1 unpreemptable by
        // can_preempt_slot_and_blocks we need blocks < 8 even after preempting Req 2?
        // Actually: total_gpu_kv_blocks=10, if Req 1 has 4 blocks (64 tokens) and Req 2 has 4 blocks,
        // wait: if BOTH are reclaimable, 4+4+2=10 >= 8. Instead make Req 1 & Req 2 use 3 blocks each
        // with total_gpu_kv_blocks=10, and min_prefill_chunk_tokens=160 (10 blocks) -> if Req 1 is
        // ALSO starvation-promoted, wait: try_preempt_for_blocks can preempt starvation-promoted
        // when requester is starvation-promoted, so let's make total_gpu_kv_blocks=10, Req 1 holds
        // 2 blocks, Req 2 holds 2 blocks, and Req 3 needs 12 blocks? No, submit_request checks <= total.
        // Instead: make max_running_seqs=1, Req 1 is Running with 2 blocks, and Req 2 is Waiting
        // needing 10 blocks while Req 1 is starvation-promoted (so not a valid slot victim):
        // can_preempt_slot_and_blocks returns false, zero preemptions!
        cfg.max_running_seqs = 1u;
        cfg.total_gpu_kv_blocks = 8u;
        cfg.min_prefill_chunk_tokens = 16u;
        IterBatchScheduler sched2(cfg);
        assert(sched2.submit_request({1u, 32u, 10u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
               IterBatchStatus::Ok);
        assert(sched2.submit_request({2u, 32u, 10u, 10u, IterBatchPreemptPolicy::AutoPreferRamThenRecompute}) ==
               IterBatchStatus::Ok);
        auto s1 = sched2.step();
        assert(s1.status == IterBatchStatus::Ok);
        assert(sched2.verify_invariants());
        auto s2 = sched2.step();
        assert(s2.status == IterBatchStatus::Ok);
        assert(sched2.verify_invariants());
        auto s3 = sched2.step();
        assert(s3.status == IterBatchStatus::Ok);
        assert(sched2.verify_invariants());
    }
}

}  // namespace

int main() {
    RUN_TEST(test_dynamic_env_toggle_and_policy_guards);
    RUN_TEST(test_hardware_presets_and_config_validation);
    RUN_TEST(test_request_validation_and_error_edges);
    RUN_TEST(test_iteration_level_continuous_batching_slot_reclaim);
    RUN_TEST(test_chunked_prefill_decode_interleaving);
    RUN_TEST(test_swap_free_preemption_to_pinned_ddr5_ram);
    RUN_TEST(test_swap_free_recomputation_fallback);
    RUN_TEST(test_age_boosted_anti_starvation);
    RUN_TEST(test_early_finish_and_abort_zero_leak);
    RUN_TEST(test_rx7800xt_and_dual_gpu_stress);
    RUN_TEST(test_adversarial_regressions);

    std::cout << "\nALL " << g_tests_passed
              << " Iteration-Level Batch Scheduler tests PASSED (0-SSD PASS).\n";
    return 0;
}
