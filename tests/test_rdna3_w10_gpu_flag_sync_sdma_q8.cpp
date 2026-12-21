// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w10_gpu_flag_sync_sdma_q8.cpp
// Unit tests for Track 6 (Wave 10 / Session 11 Part 24):
//   rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <thread>

namespace w10 = strata::kernels::w10_gpu_flag_sync_sdma_q8;

static int g_passed = 0;
static int g_failed = 0;

// Track dynamic allocations to prove 0 B allocation during HIP-Graph capture.
static std::atomic<uint64_t> g_new_calls{0u};
static std::atomic<uint64_t> g_new_bytes{0u};

void* operator new(std::size_t sz) {
    g_new_calls.fetch_add(1u, std::memory_order_relaxed);
    g_new_bytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    if (void* p = std::malloc(sz == 0u ? 1u : sz)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static bool approx_eq(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

static void test_budgets_and_cacheline_isolation() {
    check(w10::kWaveSize == 32, "budget: Wave32");
    check(w10::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w10::kCachelineBytes == 64u, "budget: 64 B cacheline");
    check(w10::kMaxSlots == 16u, "budget: kMaxSlots == 16");
    check(w10::kExtraLdsBytes == 0u, "budget: 0 B extra LDS");
    check(w10::kScratchBytes == 0u, "budget: 0 B scratch");
    check(w10::kCaptureAllocBytes == 0u, "budget: 0 B capture alloc");
    check(w10::kHostPollSyncs == 0u, "budget: host_poll_syncs == 0");

    check(sizeof(w10::CachelineFlagSlot) == 64u, "slot: sizeof == 64 B");
    check(alignof(w10::CachelineFlagSlot) == 64u, "slot: alignof == 64 B");
    check(w10::GpuAtomicFlagRing::total_flag_bytes() == 1024u,
          "ring: total_flag_bytes == 1024 B (16 x 64 B)");
    check(w10::GpuAtomicFlagRing::is_capture_safe(), "ring: is_capture_safe == true");

    w10::GpuAtomicFlagRing ring{};
    ring.reset();
    bool stride_ok = true;
    bool align_ok = true;
    for (uint32_t i = 0u; i < w10::kMaxSlots; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(ring.slot_ptr(i));
        if ((addr % 64u) != 0u) {
            align_ok = false;
        }
        if (i > 0u) {
            const auto prev = reinterpret_cast<std::uintptr_t>(ring.slot_ptr(i - 1u));
            if ((addr - prev) != 64u) {
                stride_ok = false;
            }
        }
    }
    check(align_ok, "ring: all 16 flag slots are 64-byte aligned");
    check(stride_ok, "ring: adjacent flag slots are separated by exactly 64 bytes");
    check(ring.slot_ptr(0u) == ring.slot_ptr(16u), "ring: power-of-2 wraparound (0 == 16)");
    check(ring.slot_ptr(3u) == ring.slot_ptr(19u), "ring: power-of-2 wraparound (3 == 19)");
}

static void test_env_kill_switch() {
    unsetenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8");
    check(w10::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8", "", 1);
    check(w10::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8", "1", 1);
    check(w10::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8", "0", 1);
    check(w10::env_enabled() == false, "env: '0' disables (kill-switch)");

    w10::GpuAtomicFlagRing ring{};
    ring.reset();
    const bool sig_disabled = w10::gpu_flag_signal_release_w10(ring, 0u, 1u);
    check(!sig_disabled && ring.load_epoch_relaxed(0u) == 0u,
          "kill-switch: STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8=0 suppresses signal");

    const w10::FlagWaitResult wait_disabled =
        w10::gpu_flag_wait_acquire_w10(ring, 0u, 1u, 16u, false);
    check(!wait_disabled.acquired && wait_disabled.host_poll_syncs == 1u,
          "kill-switch: disabled wait reports host_poll_syncs == 1");

    const w10::SdmaQ8OverlapPlan p_off =
        w10::SdmaQ8OverlapPlan::make(16u, 80.0, 50.0, 6.0);
    const w10::SdmaQ8OverlapMetrics m_off = p_off.evaluate();
    check(!m_off.overlap_enabled && approx_eq(m_off.hidden_transfer_us, 0.0) &&
              m_off.host_poll_syncs == 16u && m_off.num_queues == 1u,
          "kill-switch: SdmaQ8OverlapPlan falls back to serial host-polled path");

    unsetenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8");
    const w10::SdmaQ8OverlapPlan p_on =
        w10::SdmaQ8OverlapPlan::make(16u, 80.0, 50.0, 6.0);
    const w10::SdmaQ8OverlapMetrics m_on = p_on.evaluate();
    check(m_on.overlap_enabled && m_on.host_poll_syncs == 0u &&
              m_on.hidden_transfer_us > 0.0,
          "kill-switch: default ON enables 2-queue async overlap");
}

static void test_backoff_and_monotonic_guard() {
    check(w10::next_backoff_ticks_w10(0u) == 1u, "backoff: 0 -> 1");
    check(w10::next_backoff_ticks_w10(1u) == 2u, "backoff: 1 -> 2");
    check(w10::next_backoff_ticks_w10(2u) == 4u, "backoff: 2 -> 4");
    check(w10::next_backoff_ticks_w10(4u) == 8u, "backoff: 4 -> 8");
    check(w10::next_backoff_ticks_w10(8u) == 8u, "backoff: 8 -> 8 (capped)");
    check(w10::next_backoff_ticks_w10(16u) == 8u, "backoff: 16 -> 8 (capped)");

    w10::GpuAtomicFlagRing ring{};
    ring.reset();
    check(w10::gpu_flag_signal_release_w10(ring, 5u, 10u, true),
          "monotonic: 0 -> 10 succeeds");
    check(!w10::gpu_flag_signal_release_w10(ring, 5u, 10u, true),
          "monotonic: 10 -> 10 rejected");
    check(!w10::gpu_flag_signal_release_w10(ring, 5u, 7u, true),
          "monotonic: 10 -> 7 regression rejected");
    check(ring.load_epoch_relaxed(5u) == 10u,
          "monotonic: slot epoch stays at 10");

    // Verify timeout path accumulates bounded backoff 1 + 2 + 4 + 8 + 8 = 23 ticks over 5 spins.
    const w10::FlagWaitResult timeout_res =
        w10::gpu_flag_wait_acquire_w10(ring, 5u, 99u, 5u, true);
    check(!timeout_res.acquired, "wait: returns acquired=false on timeout");
    check(timeout_res.iterations == 5u, "wait: exact spin count == 5");
    check(timeout_res.gl0_inv_count == 5u, "wait: gl0_inv invoked on each spin");
    check(timeout_res.sleep_ticks_total == 23u,
          "wait: bounded backoff sum 1+2+4+8+8 == 23 ticks");
    check(timeout_res.final_backoff_ticks == 8u, "wait: final backoff capped at 8");
    check(timeout_res.host_poll_syncs == 0u, "wait: host_poll_syncs == 0");
}

static void test_zero_capture_allocation() {
    const uint64_t calls_before = g_new_calls.load(std::memory_order_relaxed);
    const uint64_t bytes_before = g_new_bytes.load(std::memory_order_relaxed);

    w10::GpuAtomicFlagRing ring{};
    ring.reset();
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t slot = static_cast<uint32_t>(i % w10::kMaxSlots);
        const uint64_t epoch = static_cast<uint64_t>(i + 1u);
        (void)w10::gpu_flag_signal_release_w10(ring, slot, epoch, true);
        (void)w10::gpu_flag_wait_acquire_w10(ring, slot, epoch, 8u, true);
    }
    const w10::SdmaQ8OverlapPlan plan =
        w10::SdmaQ8OverlapPlan::make(64u, 90.0, 45.0, 5.0, true);
    const w10::SdmaQ8OverlapMetrics metrics = plan.evaluate();

    const uint64_t calls_delta = g_new_calls.load(std::memory_order_relaxed) - calls_before;
    const uint64_t bytes_delta = g_new_bytes.load(std::memory_order_relaxed) - bytes_before;

    check(calls_delta == 0u && bytes_delta == 0u,
          "capture-safety: 0 dynamic heap allocations during signal/wait/plan");
    check(metrics.capture_alloc_bytes == 0u && metrics.scratch_bytes == 0u &&
              metrics.extra_lds_bytes == 0u,
          "capture-safety: contract SCR=0 B, extra_LDS=0 B, capture_alloc=0 B");

    std::printf("[METRIC] capture_alloc_calls=%llu capture_alloc_bytes=%llu\n",
                static_cast<unsigned long long>(calls_delta),
                static_cast<unsigned long long>(bytes_delta));
}

static void test_two_thread_producer_consumer_sync() {
    static constexpr uint32_t kNumEpochs = 256u;
    w10::GpuAtomicFlagRing ring{};
    ring.reset();

    // Double-buffered payload arrays (ping/pong) matching sdma_q8_overlap.
    uint64_t payload[w10::kDoubleBufferDepth] = {0u, 0u};
    bool consumer_payload_ok = true;
    uint32_t consumer_acquired_count = 0u;
    uint32_t consumer_total_spins = 0u;
    uint32_t consumer_host_polls = 0u;

    // Separate acknowledgement slot bank or dedicated epoch ring offset.
    w10::GpuAtomicFlagRing ack_ring{};
    ack_ring.reset();

    auto wait_with_host_yield = [](const w10::GpuAtomicFlagRing& r,
                                   uint32_t slot,
                                   uint64_t expected_epoch) -> w10::FlagWaitResult {
        w10::FlagWaitResult total{};
        for (int attempt = 0; attempt < 1000; ++attempt) {
            const w10::FlagWaitResult slice =
                w10::gpu_flag_wait_acquire_w10(r, slot, expected_epoch, 256u, true);
            total.iterations += slice.iterations;
            total.sleep_ticks_total += slice.sleep_ticks_total;
            total.gl0_inv_count += slice.gl0_inv_count;
            total.final_backoff_ticks = slice.final_backoff_ticks;
            total.observed_epoch = slice.observed_epoch;
            total.host_poll_syncs += slice.host_poll_syncs;
            if (slice.acquired) {
                total.acquired = true;
                return total;
            }
            std::this_thread::yield();
        }
        return total;
    };

    std::thread producer([&]() {
        for (uint32_t e = 1u; e <= kNumEpochs; ++e) {
            const uint32_t buf = w10::SdmaQ8OverlapPlan::buffer_idx_for_chunk(e);
            const uint32_t slot = w10::SdmaQ8OverlapPlan::ring_slot_for_chunk(e);
            // Wait for consumer to finish previous reuse of this double-buffer slot.
            if (e > w10::kDoubleBufferDepth) {
                const uint32_t prev_e = e - w10::kDoubleBufferDepth;
                const uint32_t prev_slot = w10::SdmaQ8OverlapPlan::ring_slot_for_chunk(prev_e);
                (void)wait_with_host_yield(ack_ring, prev_slot, static_cast<uint64_t>(prev_e));
            }
            payload[buf] = static_cast<uint64_t>(e) * 0x9E3779B97F4A7C15ULL;
            (void)w10::gpu_flag_signal_release_w10(
                ring, slot, static_cast<uint64_t>(e), true);
        }
    });

    std::thread consumer([&]() {
        for (uint32_t e = 1u; e <= kNumEpochs; ++e) {
            const uint32_t buf = w10::SdmaQ8OverlapPlan::buffer_idx_for_chunk(e);
            const uint32_t slot = w10::SdmaQ8OverlapPlan::ring_slot_for_chunk(e);
            const w10::FlagWaitResult r =
                wait_with_host_yield(ring, slot, static_cast<uint64_t>(e));
            if (r.acquired) {
                ++consumer_acquired_count;
            }
            consumer_total_spins += r.iterations;
            consumer_host_polls += r.host_poll_syncs;
            const uint64_t expected = static_cast<uint64_t>(e) * 0x9E3779B97F4A7C15ULL;
            if (payload[buf] != expected) {
                consumer_payload_ok = false;
            }
            (void)w10::gpu_flag_signal_release_w10(
                ack_ring, slot, static_cast<uint64_t>(e), true);
        }
    });

    producer.join();
    consumer.join();

    check(consumer_acquired_count == kNumEpochs,
          "2-thread sync: consumer acquired all 256 monotonic epochs");
    check(consumer_payload_ok,
          "2-thread sync: release/acquire payload integrity 100%");
    check(consumer_host_polls == 0u,
          "2-thread sync: host_poll_syncs == 0 across all 256 epochs");

    std::printf("[METRIC] sync_epochs=%u consumer_acquired=%u total_spins=%u host_poll_syncs=%u\n",
                kNumEpochs, consumer_acquired_count, consumer_total_spins, consumer_host_polls);
}

static void test_sdma_q8_overlap_schedule() {
    // 1. Compute-bound: 16 chunks, compute=80 us, SDMA Q8=50 us, host bubble=6 us
    const w10::SdmaQ8OverlapPlan p_cb =
        w10::SdmaQ8OverlapPlan::make(16u, 80.0, 50.0, 6.0, true);
    const w10::SdmaQ8OverlapMetrics m_cb = p_cb.evaluate();
    // serial = 16 * (80 + 50 + 6) = 2176 us
    // overlap = 50 + 15 * 80 + 80 = 1330 us
    // hidden = 15 * 50 = 750 us (93.75% of 800 us SDMA Q8 total)
    // host bubble saved = 16 * 6 = 96 us
    check(approx_eq(m_cb.serial_total_us, 2176.0), "overlap(cb): serial == 2176 us");
    check(approx_eq(m_cb.overlap_total_us, 1330.0), "overlap(cb): overlap == 1330 us");
    check(approx_eq(m_cb.hidden_transfer_us, 750.0), "overlap(cb): hidden == 750 us");
    check(approx_eq(m_cb.host_bubble_saved_us, 96.0), "overlap(cb): bubble_saved == 96 us");
    check(approx_eq(m_cb.total_saved_us, 846.0), "overlap(cb): total_saved == 846 us");
    check(approx_eq(m_cb.hidden_transfer_ratio, 0.9375), "overlap(cb): hidden_ratio == 0.9375");
    check(m_cb.host_poll_syncs == 0u, "overlap(cb): host_poll_syncs == 0");
    check(m_cb.scratch_bytes == 0u, "overlap(cb): SCR == 0 B");

    // 2. Transfer-bound: 8 chunks, compute=30 us, SDMA Q8=60 us, bubble=4 us
    const w10::SdmaQ8OverlapPlan p_tb =
        w10::SdmaQ8OverlapPlan::make(8u, 30.0, 60.0, 4.0, true);
    const w10::SdmaQ8OverlapMetrics m_tb = p_tb.evaluate();
    // serial = 8 * 94 = 752 us, overlap = 60 + 7*60 + 30 = 510 us, hidden = 7*30 = 210 us
    check(approx_eq(m_tb.serial_total_us, 752.0), "overlap(tb): serial == 752 us");
    check(approx_eq(m_tb.overlap_total_us, 510.0), "overlap(tb): overlap == 510 us");
    check(approx_eq(m_tb.hidden_transfer_us, 210.0), "overlap(tb): hidden == 210 us");

    // 3. Edge cases: 0 chunks, 1 chunk
    const w10::SdmaQ8OverlapMetrics m_zero =
        w10::SdmaQ8OverlapPlan::make(0u, 80.0, 50.0, 6.0, true).evaluate();
    check(approx_eq(m_zero.overlap_total_us, 0.0) &&
              approx_eq(m_zero.hidden_transfer_us, 0.0),
          "overlap(0): zero chunks produce zero latency");

    const w10::SdmaQ8OverlapMetrics m_one =
        w10::SdmaQ8OverlapPlan::make(1u, 80.0, 50.0, 6.0, true).evaluate();
    check(approx_eq(m_one.overlap_total_us, 130.0) &&
              approx_eq(m_one.hidden_transfer_us, 0.0) &&
              approx_eq(m_one.host_bubble_saved_us, 6.0),
          "overlap(1): single chunk saves host bubble only");

    std::printf("[METRIC] cb_serial_us=%.2f cb_overlap_us=%.2f cb_hidden_us=%.2f "
                "cb_hidden_ratio=%.4f cb_bubble_saved_us=%.2f cb_speedup=%.3fx\n",
                m_cb.serial_total_us, m_cb.overlap_total_us, m_cb.hidden_transfer_us,
                m_cb.hidden_transfer_ratio, m_cb.host_bubble_saved_us,
                m_cb.speedup_vs_serial);
}

int main() {
    test_budgets_and_cacheline_isolation();
    test_env_kill_switch();
    test_backoff_and_monotonic_guard();
    test_zero_capture_allocation();
    test_two_thread_producer_consumer_sync();
    test_sdma_q8_overlap_schedule();

    std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
