// engine/tests/overlap_async_scheduler_test.cpp
// Standalone C++20 unit test suite for Pack 20 Lane 7 (SOTA Harvest Wave 2):
// SGLang v0.5+ Zero-Overhead Overlap CPU/GPU Pipeline Scheduler.

#include "strata/core/overlap_async_scheduler.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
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

bool approx_eq(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

strata::core::OverlapBatchEntry make_entry(std::uint64_t req_id,
                                           std::int32_t tok,
                                           std::uint32_t pos,
                                           std::int32_t eos = strata::core::kDefaultOverlapEosTokenId,
                                           std::vector<std::int32_t> stops = {}) {
    strata::core::OverlapBatchEntry e{};
    e.request_id = req_id;
    e.input_token_id = tok;
    e.position = pos;
    e.eos_token_id = eos;
    e.stop_token_ids = std::move(stops);
    return e;
}

void test_1_dynamic_env_toggle() {
    set_env_var("STRATA_OVERLAP_SCHEDULER", nullptr);
    assert(!strata::core::overlap_scheduler_enabled());

    for (const char* v : {"", "0", "false", "FALSE", "off", "no", "invalid", "2", "t r u e", "o n", "1 0"}) {
        set_env_var("STRATA_OVERLAP_SCHEDULER", v);
        assert(!strata::core::overlap_scheduler_enabled());
    }

    // Dynamic re-read (never static-const cached).
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", " 1 ", "\ttrue\n"}) {
        set_env_var("STRATA_OVERLAP_SCHEDULER", v);
        assert(strata::core::overlap_scheduler_enabled());
    }

    set_env_var("STRATA_OVERLAP_SCHEDULER", "0");
    assert(!strata::core::overlap_scheduler_enabled());

    set_env_var("STRATA_OVERLAP_SCHEDULER", nullptr);
    assert(!strata::core::overlap_scheduler_enabled());

    ++g_tests_passed;
    std::printf("[PASS] 1. Dynamic env toggle (STRATA_OVERLAP_SCHEDULER default OFF, live flip)\n");
}

void test_2_double_buffered_20_step_overlap() {
    using namespace strata::core;
    OverlapAsyncScheduler sched;
    static_assert(OverlapAsyncScheduler::kNumSlots == 2u);

    constexpr std::uint64_t kTotalSteps = 20u;
    constexpr std::size_t kBatchSize = 4u;

    assert(sched.free_slot_count() == 2u);
    assert(sched.slot_state(0u) == OverlapSlotState::Empty);
    assert(sched.slot_state(1u) == OverlapSlotState::Empty);

    // Step 0: initial concrete tokens in Slot 0.
    std::vector<OverlapBatchEntry> step0_entries;
    for (std::size_t i = 0u; i < kBatchSize; ++i) {
        step0_entries.push_back(make_entry(100u + i, static_cast<std::int32_t>(1000 + i), 0u));
    }
    assert(sched.begin_cpu_prepare(0u, std::move(step0_entries)) == OverlapStatus::Ok);
    assert(sched.slot_state(0u) == OverlapSlotState::CpuPreparing);
    assert(sched.finish_cpu_prepare(0u, 220.0) == OverlapStatus::Ok);
    assert(sched.slot_state(0u) == OverlapSlotState::ReadyForGpu);
    assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
    assert(sched.slot_state(0u) == OverlapSlotState::GpuRunning);
    assert(sched.has_running_gpu_step());

    // Pipeline steps 0..19: while step t runs on GPU, CPU prepares step t+1 with placeholders.
    for (std::uint64_t step = 0u; step < kTotalSteps; ++step) {
        const std::size_t cur_slot = static_cast<std::size_t>(step % 2u);
        const std::size_t next_slot = static_cast<std::size_t>((step + 1u) % 2u);
        assert(sched.slot_state(cur_slot) == OverlapSlotState::GpuRunning);

        if (step + 1u < kTotalSteps) {
            std::vector<OverlapBatchEntry> next_entries;
            for (std::size_t i = 0u; i < kBatchSize; ++i) {
                next_entries.push_back(make_entry(
                    100u + i,
                    kFutureTokenPlaceholder,
                    static_cast<std::uint32_t>(step + 1u)));
            }
            assert(sched.begin_cpu_prepare(step + 1u, std::move(next_entries), step, true) ==
                   OverlapStatus::Ok);
            assert(sched.slot_state(next_slot) == OverlapSlotState::CpuPreparing);
            assert(sched.finish_cpu_prepare(step + 1u, 250.0) == OverlapStatus::Ok);
            assert(sched.slot_state(next_slot) == OverlapSlotState::ReadyForGpu);

            // Cannot launch next step while GPU is busy with current step.
            assert(sched.launch_gpu_step(step + 1u) == OverlapStatus::GpuBusy);
        }

        // Complete GPU execution for `step`.
        assert(sched.complete_gpu_step(step, 3500.0) == OverlapStatus::Ok);
        assert(sched.slot_state(cur_slot) == OverlapSlotState::AwaitingResolve);

        // Even after GPU finishes, cannot launch next step until placeholders are resolved.
        if (step + 1u < kTotalSteps) {
            assert(sched.launch_gpu_step(step + 1u) == OverlapStatus::UnresolvedPlaceholders);
        }

        // D2H sampled tokens arrive from `step`.
        std::vector<std::int32_t> sampled(kBatchSize);
        for (std::size_t i = 0u; i < kBatchSize; ++i) {
            sampled[i] = static_cast<std::int32_t>(2000 + step * 10u + i);
        }

        const auto res = sched.resolve_future_tokens(step, sampled, 12.5);
        assert(res.status == OverlapStatus::Ok);
        assert(res.completed_step_id == step);
        assert(sched.slot_state(cur_slot) == OverlapSlotState::Empty);

        if (step + 1u < kTotalSteps) {
            assert(res.had_speculative_next_batch);
            assert(res.resolved_next_step_id == step + 1u);
            assert(res.placeholders_patched == kBatchSize);
            assert(res.eos_cancelled_count == 0u);
            assert(!res.next_batch_fully_cancelled);
            assert(res.surviving_next_batch_size == kBatchSize);

            // Verify patched token IDs in next slot before GPU launch.
            OverlapStepSlot snap{};
            assert(sched.get_step_snapshot(step + 1u, snap));
            assert(!snap.has_unresolved_placeholders());
            assert(snap.overlapped_with_gpu);
            assert(snap.entries.size() == kBatchSize);
            for (std::size_t i = 0u; i < kBatchSize; ++i) {
                assert(snap.entries[i].input_token_id == sampled[i]);
                assert(!snap.entries[i].is_speculative_placeholder);
            }

            // Now launch step + 1 on GPU.
            assert(sched.launch_gpu_step(step + 1u) == OverlapStatus::Ok);
            assert(sched.slot_state(next_slot) == OverlapSlotState::GpuRunning);
        } else {
            assert(!res.had_speculative_next_batch);
        }
    }

    assert(sched.free_slot_count() == 2u);
    assert(!sched.has_running_gpu_step());

    const auto tel = sched.telemetry();
    assert(tel.steps_completed == kTotalSteps);
    assert(tel.overlapped_steps == kTotalSteps - 1u);
    assert(tel.placeholders_patched_total == (kTotalSteps - 1u) * kBatchSize);
    assert(approx_eq(tel.exposed_cpu_stall_us, 0.0));
    assert(approx_eq(tel.overlap_efficiency(), 1.0));
    assert(approx_eq(tel.gpu_exec_us, 20.0 * 3500.0));

    ++g_tests_passed;
    std::printf("[PASS] 2. 2-slot double-buffered CPU/GPU overlap across 20 steps (eff=%.2f, patched=%llu)\n",
                tel.overlap_efficiency(),
                static_cast<unsigned long long>(tel.placeholders_patched_total));
}

void test_3_placeholder_patching_mixed_and_keyed() {
    using namespace strata::core;
    OverlapAsyncScheduler sched;

    // Step 10 has requests 1, 2, 3.
    assert(sched.prepare_cpu_step(
               10u,
               {make_entry(1u, 11, 0u), make_entry(2u, 22, 0u), make_entry(3u, 33, 0u)},
               150.0) == OverlapStatus::Ok);
    assert(sched.launch_gpu_step(10u) == OverlapStatus::Ok);

    // Step 11 speculatively prepares reordered requests (3, 1) with placeholders + new arrival req 99 with concrete token.
    assert(sched.prepare_cpu_step(
               11u,
               {make_entry(3u, kFutureTokenPlaceholder, 1u),
                make_entry(99u, 4200, 0u),
                make_entry(1u, kFutureTokenPlaceholder, 1u)},
               180.0,
               10u,
               true) == OverlapStatus::Ok);

    assert(sched.complete_gpu_step(10u, 2000.0) == OverlapStatus::Ok);

    // Resolve using keyed overload.
    const std::vector<OverlapSampledToken> sampled = {
        {1u, 501},
        {2u, 502},
        {3u, 503},
    };
    const auto res = sched.resolve_future_tokens(10u, sampled, 5.0);
    assert(res.status == OverlapStatus::Ok);
    assert(res.placeholders_patched == 2u);
    assert(res.surviving_next_batch_size == 3u);

    OverlapStepSlot snap{};
    assert(sched.get_step_snapshot(11u, snap));
    assert(!snap.has_unresolved_placeholders());
    assert(snap.entries[0].request_id == 3u && snap.entries[0].input_token_id == 503);
    assert(snap.entries[1].request_id == 99u && snap.entries[1].input_token_id == 4200);
    assert(snap.entries[2].request_id == 1u && snap.entries[2].input_token_id == 501);

    assert(sched.launch_gpu_step(11u) == OverlapStatus::Ok);

    ++g_tests_passed;
    std::printf("[PASS] 3. Future-token placeholder patching (mixed concrete/placeholder, reordered keyed resolve)\n");
}

void test_4_eos_cancellation_partial_full_and_mid_prepare() {
    using namespace strata::core;
    OverlapSchedulerConfig cfg{};
    cfg.default_eos_token_id = 2;
    cfg.global_stop_token_ids = {999};
    OverlapAsyncScheduler sched(cfg);

    // --- Subcase A: Partial EOS/stop cancellation ---
    assert(sched.prepare_cpu_step(
               0u,
               {make_entry(10u, 100, 0u, 2),
                make_entry(20u, 200, 0u, 2, {777}),
                make_entry(30u, 300, 0u, 2)},
               100.0) == OverlapStatus::Ok);
    assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);

    // Speculatively prepare step 1 with all 3 requests.
    assert(sched.prepare_cpu_step(
               1u,
               {make_entry(10u, kFutureTokenPlaceholder, 1u, 2),
                make_entry(20u, kFutureTokenPlaceholder, 1u, 2, {777}),
                make_entry(30u, kFutureTokenPlaceholder, 1u, 2)},
               120.0,
               0u,
               true) == OverlapStatus::Ok);

    assert(sched.complete_gpu_step(0u, 1500.0) == OverlapStatus::Ok);

    // req 10 hits EOS (2), req 20 hits custom stop token (777), req 30 continues with 301.
    const auto res1 = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{2, 777, 301});
    assert(res1.status == OverlapStatus::Ok);
    assert(res1.placeholders_patched == 3u);
    assert(res1.eos_cancelled_count == 2u);
    assert(!res1.next_batch_fully_cancelled);
    assert(res1.surviving_next_batch_size == 1u);
    assert(res1.cancelled_request_ids.size() == 2u);
    assert(res1.cancelled_request_ids[0] == 10u && res1.cancelled_request_ids[1] == 20u);

    OverlapStepSlot snap1{};
    assert(sched.get_step_snapshot(1u, snap1));
    assert(snap1.entries.size() == 1u);
    assert(snap1.entries[0].request_id == 30u && snap1.entries[0].input_token_id == 301);

    // --- Subcase B: Full-batch EOS cancellation via global stop token ---
    assert(sched.launch_gpu_step(1u) == OverlapStatus::Ok);
    assert(sched.prepare_cpu_step(
               2u,
               {make_entry(30u, kFutureTokenPlaceholder, 2u, 2)},
               110.0,
               1u,
               true) == OverlapStatus::Ok);
    assert(sched.complete_gpu_step(1u, 1400.0) == OverlapStatus::Ok);

    // req 30 hits global stop token 999 -> entire speculative step 2 cancelled and slot freed.
    const auto res2 = sched.resolve_future_tokens(1u, std::vector<std::int32_t>{999});
    assert(res2.status == OverlapStatus::Ok);
    assert(res2.eos_cancelled_count == 1u);
    assert(res2.next_batch_fully_cancelled);
    assert(res2.surviving_next_batch_size == 0u);
    assert(sched.free_slot_count() == 2u);
    assert(sched.launch_gpu_step(2u) == OverlapStatus::UnknownStep);

    // --- Subcase C: EOS cancellation while next slot is still in CpuPreparing ---
    assert(sched.prepare_cpu_step(3u, {make_entry(40u, 400, 0u, 2)}, 90.0) == OverlapStatus::Ok);
    assert(sched.launch_gpu_step(3u) == OverlapStatus::Ok);
    assert(sched.begin_cpu_prepare(4u, {make_entry(40u, kFutureTokenPlaceholder, 1u, 2)}, 3u, true) ==
           OverlapStatus::Ok);
    assert(sched.complete_gpu_step(3u, 1000.0) == OverlapStatus::Ok);

    const auto res3 = sched.resolve_future_tokens(3u, std::vector<std::int32_t>{2});
    assert(res3.status == OverlapStatus::Ok);
    assert(res3.next_batch_fully_cancelled);
    assert(sched.finish_cpu_prepare(4u, 80.0) == OverlapStatus::BatchCancelledByEos);
    assert(sched.free_slot_count() == 2u);

    const auto tel = sched.telemetry();
    assert(tel.eos_cancelled_entries_total == 4u);
    assert(tel.eos_cancelled_batches_total == 2u);

    ++g_tests_passed;
    std::printf("[PASS] 4. EOS/stop-token cancellation (partial pruning, full-batch cancel, mid-CpuPreparing cancel)\n");
}

void test_5_telemetry_and_timing_guards() {
    using namespace strata::core;

    // Zero-stall full overlap.
    OverlapPipelineTelemetry t1{};
    assert(approx_eq(t1.overlap_efficiency(), 0.0));
    t1.record_step(250.0, 3500.0, true);
    assert(approx_eq(t1.cpu_prep_us, 250.0));
    assert(approx_eq(t1.gpu_exec_us, 3500.0));
    assert(approx_eq(t1.exposed_cpu_stall_us, 0.0));
    assert(approx_eq(t1.overlap_efficiency(), 1.0));

    // Partial stall: cpu > gpu -> exposed_cpu_stall_us = 1000 - 600 = 400, eff = 0.6.
    OverlapPipelineTelemetry t2{};
    t2.record_step(1000.0, 600.0, true);
    assert(approx_eq(t2.exposed_cpu_stall_us, 400.0));
    assert(approx_eq(t2.overlap_efficiency(), 0.6));

    // Zero GPU hiding: cpu = 500, gpu = 0 -> stall = 500, eff = 0.0.
    OverlapPipelineTelemetry t3{};
    t3.record_step(500.0, 0.0, false);
    assert(approx_eq(t3.exposed_cpu_stall_us, 500.0));
    assert(approx_eq(t3.overlap_efficiency(), 0.0));

    // NaN / Inf / negative timing guards.
    OverlapPipelineTelemetry t4{};
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    t4.record_step(nan_v, -12.5, true);
    t4.record_step(inf_v, -inf_v, true);
    assert(t4.invalid_timing_samples_guarded == 4u);
    assert(approx_eq(t4.cpu_prep_us, 0.0));
    assert(approx_eq(t4.gpu_exec_us, 0.0));
    assert(approx_eq(t4.exposed_cpu_stall_us, 0.0));
    assert(std::isfinite(t4.overlap_efficiency()));
    assert(t4.overlap_efficiency() >= 0.0 && t4.overlap_efficiency() <= 1.0);

    // Scheduler-level NaN/negative timing sanitization.
    OverlapAsyncScheduler sched;
    assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, nan_v) == OverlapStatus::Ok);
    assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
    assert(sched.complete_gpu_step(0u, -50.0) == OverlapStatus::Ok);
    const auto st = sched.telemetry();
    assert(st.invalid_timing_samples_guarded >= 2u);
    assert(std::isfinite(st.overlap_efficiency()));
    assert(st.overlap_efficiency() >= 0.0 && st.overlap_efficiency() <= 1.0);

    ++g_tests_passed;
    std::printf("[PASS] 5. OverlapPipelineTelemetry (full/partial/zero overlap + NaN/Inf/negative timing guards)\n");
}

void test_6_edge_case_guards() {
    using namespace strata::core;
    OverlapAsyncScheduler sched;

    // Empty batch rejected.
    assert(sched.begin_cpu_prepare(0u, {}) == OverlapStatus::EmptyBatch);
    assert(sched.free_slot_count() == 2u);

    // Unknown step rejected.
    assert(sched.finish_cpu_prepare(999u, 10.0) == OverlapStatus::UnknownStep);
    assert(sched.launch_gpu_step(999u) == OverlapStatus::UnknownStep);
    assert(sched.complete_gpu_step(999u, 10.0) == OverlapStatus::UnknownStep);
    assert(sched.resolve_future_tokens(999u, std::vector<std::int32_t>{1}).status ==
           OverlapStatus::UnknownStep);

    // Fill both slots -> 3rd prepare rejected with NoFreeSlot.
    assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, 50.0) == OverlapStatus::Ok);
    assert(sched.prepare_cpu_step(1u, {make_entry(2u, 20, 0u)}, 50.0) == OverlapStatus::Ok);
    assert(sched.prepare_cpu_step(2u, {make_entry(3u, 30, 0u)}, 50.0) == OverlapStatus::NoFreeSlot);

    // Duplicate active step ID rejected.
    assert(sched.begin_cpu_prepare(0u, {make_entry(1u, 10, 0u)}) == OverlapStatus::InvalidState);

    // Launch step 0, then reject double-complete both before and after resolve.
    assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
    assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::Ok);
    assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::AlreadyCompleted);

    // Token count mismatch rejected without corrupting AwaitingResolve state.
    const auto bad_res = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{11, 12});
    assert(bad_res.status == OverlapStatus::TokenCountMismatch);
    assert(sched.slot_state(0u) == OverlapSlotState::AwaitingResolve);

    // Valid resolve succeeds, then double-resolve & post-resolve double-complete rejected.
    const auto ok_res = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{11});
    assert(ok_res.status == OverlapStatus::Ok);
    assert(sched.resolve_future_tokens(0u, std::vector<std::int32_t>{11}).status ==
           OverlapStatus::AlreadyCompleted);
    assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::AlreadyCompleted);

    ++g_tests_passed;
    std::printf("[PASS] 6. Edge-case guards (empty batch, ring full, double-complete, token mismatch)\n");
}

void test_7_spsc_concurrent_producer_consumer() {
    using namespace strata::core;
    OverlapAsyncScheduler sched;

    constexpr std::uint64_t kSteps = 100u;
    std::atomic<std::uint64_t> prepared_count{0u};
    std::atomic<bool> producer_done{false};

    // Producer thread: prepares step 0 concrete, steps 1..99 speculative with placeholder.
    std::thread producer([&]() {
        for (std::uint64_t s = 0u; s < kSteps; ++s) {
            for (;;) {
                std::vector<OverlapBatchEntry> batch;
                if (s == 0u) {
                    batch.push_back(make_entry(1u, 42, 0u));
                    batch.push_back(make_entry(2u, 43, 0u));
                } else {
                    batch.push_back(make_entry(1u, kFutureTokenPlaceholder, static_cast<std::uint32_t>(s)));
                    batch.push_back(make_entry(2u, kFutureTokenPlaceholder, static_cast<std::uint32_t>(s)));
                }
                const auto st = sched.prepare_cpu_step(
                    s, std::move(batch), 120.0, s > 0u ? s - 1u : 0u, s > 0u);
                if (st == OverlapStatus::Ok) {
                    prepared_count.store(s + 1u, std::memory_order_release);
                    break;
                }
                assert(st == OverlapStatus::NoFreeSlot);
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    // Consumer thread: launches, completes, and resolves steps 0..99 in order.
    std::thread consumer([&]() {
        for (std::uint64_t s = 0u; s < kSteps; ++s) {
            for (;;) {
                const auto st = sched.launch_gpu_step(s);
                if (st == OverlapStatus::Ok) {
                    break;
                }
                assert(st == OverlapStatus::UnknownStep || st == OverlapStatus::InvalidState ||
                       st == OverlapStatus::UnresolvedPlaceholders);
                std::this_thread::yield();
            }

            // Wait until speculative next step (s + 1) is queued before resolving s.
            if (s + 1u < kSteps) {
                while (prepared_count.load(std::memory_order_acquire) <= s + 1u) {
                    std::this_thread::yield();
                }
            }

            assert(sched.complete_gpu_step(s, 1000.0) == OverlapStatus::Ok);

            const std::vector<std::int32_t> sampled = {
                static_cast<std::int32_t>(500 + s),
                static_cast<std::int32_t>(600 + s),
            };
            const auto res = sched.resolve_future_tokens(s, sampled, 5.0);
            assert(res.status == OverlapStatus::Ok);
            if (s + 1u < kSteps) {
                assert(res.placeholders_patched == 2u);
            }
        }
    });

    producer.join();
    consumer.join();
    assert(producer_done.load(std::memory_order_acquire));

    const auto tel = sched.telemetry();
    assert(tel.steps_completed == kSteps);
    assert(tel.placeholders_patched_total == (kSteps - 1u) * 2u);
    assert(sched.free_slot_count() == 2u);
    assert(approx_eq(tel.exposed_cpu_stall_us, 0.0));
    assert(approx_eq(tel.overlap_efficiency(), 1.0));

    ++g_tests_passed;
    std::printf("[PASS] 7. Thread-safe SPSC producer/consumer concurrency (%llu steps, eff=%.2f)\n",
                static_cast<unsigned long long>(tel.steps_completed),
                tel.overlap_efficiency());
}

void test_8_adversarial_regressions() {
    using namespace strata::core;

    // Regression A: custom OverlapSchedulerConfig::default_eos_token_id is applied to default entries.
    {
        OverlapSchedulerConfig cfg{};
        cfg.default_eos_token_id = 128001;
        OverlapAsyncScheduler sched(cfg);
        assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, 50.0) == OverlapStatus::Ok);
        assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
        assert(sched.prepare_cpu_step(1u, {make_entry(1u, kFutureTokenPlaceholder, 1u)}, 50.0, 0u, true) ==
               OverlapStatus::Ok);
        assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::Ok);
        const auto res = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{128001});
        assert(res.status == OverlapStatus::Ok);
        assert(res.next_batch_fully_cancelled);
        assert(res.eos_cancelled_count == 1u);
    }

    // Regression B: resolve_future_tokens rejects kFutureTokenPlaceholder (-1) in both overloads.
    {
        OverlapAsyncScheduler sched;
        assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, 50.0) == OverlapStatus::Ok);
        assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
        assert(sched.prepare_cpu_step(1u, {make_entry(1u, kFutureTokenPlaceholder, 1u)}, 50.0, 0u, true) ==
               OverlapStatus::Ok);
        assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::Ok);

        const auto bad_pos = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{kFutureTokenPlaceholder});
        assert(bad_pos.status == OverlapStatus::UnresolvedPlaceholders);
        assert(sched.slot_state(0u) == OverlapSlotState::AwaitingResolve);

        const auto bad_key = sched.resolve_future_tokens(
            0u, std::vector<OverlapSampledToken>{{1u, kFutureTokenPlaceholder}});
        assert(bad_key.status == OverlapStatus::UnresolvedPlaceholders);
        assert(sched.slot_state(0u) == OverlapSlotState::AwaitingResolve);

        // Valid resolve still succeeds cleanly afterward.
        const auto ok_res = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{42});
        assert(ok_res.status == OverlapStatus::Ok);
        assert(sched.launch_gpu_step(1u) == OverlapStatus::Ok);
    }

    // Regression C: explicit depends_on_step_id mismatch is not hijacked by another step's resolve.
    {
        OverlapAsyncScheduler sched;
        assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, 50.0) == OverlapStatus::Ok);
        assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
        // Step 1 explicitly depends on step 99 (NOT step 0), yet has unresolved placeholder.
        assert(sched.prepare_cpu_step(1u, {make_entry(1u, kFutureTokenPlaceholder, 1u)}, 50.0, 99u, true) ==
               OverlapStatus::Ok);
        assert(sched.complete_gpu_step(0u, 500.0) == OverlapStatus::Ok);

        const auto res = sched.resolve_future_tokens(0u, std::vector<std::int32_t>{77});
        assert(res.status == OverlapStatus::Ok);
        assert(!res.had_speculative_next_batch);
        assert(res.placeholders_patched == 0u);
        assert(sched.launch_gpu_step(1u) == OverlapStatus::UnresolvedPlaceholders);
    }

    // Regression D: finish_cpu_prepare marks overlapped_with_gpu when GPU launched mid-prepare.
    {
        OverlapAsyncScheduler sched;
        assert(sched.prepare_cpu_step(0u, {make_entry(1u, 10, 0u)}, 50.0) == OverlapStatus::Ok);
        assert(sched.begin_cpu_prepare(1u, {make_entry(2u, 20, 0u)}) == OverlapStatus::Ok);
        assert(sched.launch_gpu_step(0u) == OverlapStatus::Ok);
        assert(sched.finish_cpu_prepare(1u, 60.0) == OverlapStatus::Ok);

        OverlapStepSlot snap{};
        assert(sched.get_step_snapshot(1u, snap));
        assert(snap.overlapped_with_gpu);
    }

    ++g_tests_passed;
    std::printf("[PASS] 8. Adversarial regressions (default_eos, -1 sampled reject, dep mismatch, mid-prep overlap)\n");
}

}  // namespace

int main() {
    test_1_dynamic_env_toggle();
    test_2_double_buffered_20_step_overlap();
    test_3_placeholder_patching_mixed_and_keyed();
    test_4_eos_cancellation_partial_full_and_mid_prepare();
    test_5_telemetry_and_timing_guards();
    test_6_edge_case_guards();
    test_7_spsc_concurrent_producer_consumer();
    test_8_adversarial_regressions();

    std::printf("\nAll %d overlap_async_scheduler tests PASSED!\n", g_tests_passed);
    return 0;
}
