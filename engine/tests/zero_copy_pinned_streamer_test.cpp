// engine/tests/zero_copy_pinned_streamer_test.cpp
//
// Standalone C++20 unit tests for Pack 26 Lane 4 (Wave 8-2):
// Zero-Copy Pinned DDR5 DMA Streamer & Double-Buffer Planner.

#include "strata/core/zero_copy_pinned_streamer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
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

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void reset_policy_envs() {
    using namespace strata::core;
    set_env_var(kZeroCopyPinnedEnvToggle, nullptr);
    set_env_var(kZeroCopyPinnedEnvKvFp8, nullptr);
    set_env_var(kZeroCopyPinnedEnvHcQ8, nullptr);
    set_env_var(kZeroCopyPinnedEnvAllowSsdSpill, nullptr);
    set_env_var(kZeroCopyPinnedEnvZeroSsdPass, nullptr);
    set_env_var(kZeroCopyPinnedEnvGdnLinearOnly, nullptr);
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    reset_policy_envs();

    // Default OFF when unset.
    CHECK(!zero_copy_pinned_stream_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kZeroCopyPinnedEnvToggle, "1");
    CHECK(zero_copy_pinned_stream_enabled());

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kZeroCopyPinnedEnvToggle, "0");
    CHECK(!zero_copy_pinned_stream_enabled());

    set_env_var(kZeroCopyPinnedEnvToggle, "true");
    CHECK(!zero_copy_pinned_stream_enabled());

    set_env_var(kZeroCopyPinnedEnvToggle, "yes");
    CHECK(!zero_copy_pinned_stream_enabled());

    set_env_var(kZeroCopyPinnedEnvToggle, "");
    CHECK(!zero_copy_pinned_stream_enabled());

    // Re-enable dynamically.
    set_env_var(kZeroCopyPinnedEnvToggle, "1");
    CHECK(zero_copy_pinned_stream_enabled());

    // Verify *_if_enabled gates respect live toggle.
    ZeroCopyPinnedStreamer streamer;
    set_env_var(kZeroCopyPinnedEnvToggle, "0");
    CHECK(streamer.allocator().create_channel_if_enabled(
              1ULL,
              ZeroCopyPinnedDirection::HostToDevice,
              ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
              4ULL << 20) == ZeroCopyPinnedStatus::FeatureDisabled);

    std::vector<ZeroCopyPinnedTransferRequest> reqs{
        ZeroCopyPinnedTransferRequest{
            10ULL,
            4ULL << 20,
            250.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::WeightBlock,
            ZeroCopyPinnedPriority::Normal,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
    };
    const auto off_plan = streamer.scheduler().schedule_if_enabled(reqs);
    CHECK(off_plan.status == ZeroCopyPinnedStatus::FeatureDisabled);
    CHECK(off_plan.zero_ssd_pass);

    const auto off_stage = streamer.plan_and_stage_if_enabled(1ULL, reqs);
    CHECK(off_stage.status == ZeroCopyPinnedStatus::FeatureDisabled);

    set_env_var(kZeroCopyPinnedEnvToggle, "1");
    CHECK(streamer.allocator().create_channel_if_enabled(
              1ULL,
              ZeroCopyPinnedDirection::HostToDevice,
              ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
              4ULL << 20) == ZeroCopyPinnedStatus::Ok);
    const auto on_stage = streamer.plan_and_stage_if_enabled(1ULL, reqs);
    CHECK(on_stage.status == ZeroCopyPinnedStatus::Ok);
    CHECK(on_stage.leases.size() == 1U);
    CHECK(streamer.complete_and_release(1ULL, on_stage.leases[0].fence_id) == ZeroCopyPinnedStatus::Ok);

    reset_policy_envs();
    ++g_tests_passed;
}

void test_policy_invariants_zero_ssd_kv_fp8_hc_q8() {
    using namespace strata::core;
    reset_policy_envs();

    CHECK(zero_copy_pinned_policy_ok());
    CHECK(zero_copy_pinned_kv_fp8_policy_ok());
    CHECK(zero_copy_pinned_hc_q8_policy_ok());
    CHECK(zero_copy_pinned_zero_ssd_env_ok());

    ZeroCopyPinnedRingAllocator alloc;
    CHECK(alloc.is_valid());

    // Strict 0-SSD PASS: reject NVMe, swap, and mmap file-backed requests unconditionally.
    CHECK(alloc.create_channel(1ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20,
                               ZeroCopyPinnedBackingKind::NvmeDisk) ==
          ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
    CHECK(alloc.create_channel(2ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20,
                               ZeroCopyPinnedBackingKind::SwapFile) ==
          ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
    CHECK(alloc.create_channel(3ULL,
                               ZeroCopyPinnedDirection::DeviceToHost,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20,
                               ZeroCopyPinnedBackingKind::MmapFileBacked) ==
          ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
    CHECK(alloc.stats().rejected_ssd_count == 3ULL);

    // Reject STRATA_ALLOW_SSD_KV_SPILL=1.
    set_env_var(kZeroCopyPinnedEnvAllowSsdSpill, "1");
    CHECK(!zero_copy_pinned_zero_ssd_env_ok());
    CHECK(!zero_copy_pinned_policy_ok());
    CHECK(alloc.create_channel(4ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20) == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
    set_env_var(kZeroCopyPinnedEnvAllowSsdSpill, "0");
    CHECK(zero_copy_pinned_zero_ssd_env_ok());

    // Reject STRATA_KV_FP8 != 0.
    set_env_var(kZeroCopyPinnedEnvKvFp8, "1");
    CHECK(!zero_copy_pinned_kv_fp8_policy_ok());
    CHECK(alloc.create_channel(5ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20) == ZeroCopyPinnedStatus::PolicyViolationKvFp8);
    set_env_var(kZeroCopyPinnedEnvKvFp8, "0");
    CHECK(zero_copy_pinned_kv_fp8_policy_ok());

    // Reject STRATA_HC_Q8 != 0.
    set_env_var(kZeroCopyPinnedEnvHcQ8, "1");
    CHECK(!zero_copy_pinned_hc_q8_policy_ok());
    CHECK(alloc.create_channel(6ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               1ULL << 20) == ZeroCopyPinnedStatus::PolicyViolationHcQ8);
    set_env_var(kZeroCopyPinnedEnvHcQ8, "0");
    CHECK(zero_copy_pinned_hc_q8_policy_ok());

    // Reject config disabling zero_ssd_pass.
    ZeroCopyPinnedRingConfig bad_ring{};
    bad_ring.enforce_zero_ssd_pass = false;
    CHECK(!bad_ring.is_valid());
    ZeroCopyPinnedRingAllocator bad_alloc(bad_ring);
    CHECK(!bad_alloc.is_valid());

    // Scheduler also enforces 0-SSD PASS per transfer request.
    ZeroCopyPinnedOverlapScheduler sched;
    std::vector<ZeroCopyPinnedTransferRequest> ssd_reqs{
        ZeroCopyPinnedTransferRequest{
            99ULL,
            2ULL << 20,
            100.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::KvPage,
            ZeroCopyPinnedPriority::Critical,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::NvmeDisk,
            true,
        },
    };
    const auto bad_plan = sched.schedule(ssd_reqs);
    CHECK(bad_plan.status == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
    CHECK(!bad_plan.zero_ssd_pass);

    reset_policy_envs();
    ++g_tests_passed;
}

void test_hardware_profiles_and_validation() {
    using namespace strata::core;

    constexpr auto rx = ZeroCopyPinnedHardwareProfile::rx7800xt_single();
    CHECK(rx.is_valid());
    CHECK(!rx.is_dual_gpu());
    CHECK(rx.total_vram_bytes() == (16ULL << 30));
    CHECK(rx.usable_vram_bytes() == (14848ULL << 20));
    CHECK(rx.ddr5_total_bytes == (32ULL << 30));
    CHECK(rx.ddr5_pinned_budget_cap_bytes == (20ULL << 30));
    CHECK(rx.supports_target(ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101));
    CHECK(!rx.supports_target(ZeroCopyPinnedGpuTarget::Rtx3060Sm86));
    CHECK(!rx.supports_target(ZeroCopyPinnedGpuTarget::DualGpu28GiB));

    constexpr auto rtx = ZeroCopyPinnedHardwareProfile::rtx3060_single();
    CHECK(rtx.is_valid());
    CHECK(!rtx.is_dual_gpu());
    CHECK(rtx.total_vram_bytes() == (12ULL << 30));
    CHECK(rtx.usable_vram_bytes() == (11264ULL << 20));
    CHECK(!rtx.supports_target(ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101));
    CHECK(rtx.supports_target(ZeroCopyPinnedGpuTarget::Rtx3060Sm86));
    CHECK(!rtx.supports_target(ZeroCopyPinnedGpuTarget::DualGpu28GiB));

    constexpr auto dual = ZeroCopyPinnedHardwareProfile::dual_gpu_28gib();
    CHECK(dual.is_valid());
    CHECK(dual.is_dual_gpu());
    CHECK(dual.total_vram_bytes() == (28ULL << 30));
    CHECK(dual.usable_vram_bytes() == ((14848ULL + 11264ULL) << 20));
    CHECK(dual.supports_target(ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101));
    CHECK(dual.supports_target(ZeroCopyPinnedGpuTarget::Rtx3060Sm86));
    CHECK(dual.supports_target(ZeroCopyPinnedGpuTarget::DualGpu28GiB));

    // Reject DDR5 pinned cap exceeding 24 GiB hard ceiling.
    ZeroCopyPinnedHardwareProfile bad_cap = dual;
    bad_cap.ddr5_pinned_budget_cap_bytes = 28ULL << 30;
    CHECK(!bad_cap.is_valid());

    // Reject unaligned ring base address.
    ZeroCopyPinnedRingConfig bad_base{};
    bad_base.base_pinned_address = 0x100000000100ULL;  // Not 4 KiB aligned
    CHECK(!bad_base.is_valid());

    ++g_tests_passed;
}

void test_ring_allocator_alignment_budget_and_ping_pong() {
    using namespace strata::core;
    reset_policy_envs();

    ZeroCopyPinnedRingConfig cfg{};
    cfg.ddr5_budget_cap_bytes = kZeroCopyPinnedDdr5SafeCapBytes;  // 20 GiB
    ZeroCopyPinnedRingAllocator alloc(cfg);
    CHECK(alloc.is_valid());

    // Create H2D channel with unaligned request (4097 B -> rounds up to 8192 B per bank, 16384 B total).
    CHECK(alloc.create_channel(101ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               4097ULL) == ZeroCopyPinnedStatus::Ok);

    const auto* ch = alloc.find_channel(101ULL);
    CHECK(ch != nullptr);
    CHECK(ch->bank_capacity_bytes == 8192ULL);
    CHECK(ch->total_reserved_bytes == 16384ULL);
    CHECK((ch->banks[0].ring_offset_bytes % kZeroCopyPinnedPageBytes) == 0ULL);
    CHECK((ch->banks[1].ring_offset_bytes % kZeroCopyPinnedPageBytes) == 0ULL);
    CHECK((ch->banks[0].pinned_address % kZeroCopyPinnedCacheLineBytes) == 0ULL);
    CHECK((ch->banks[1].pinned_address % kZeroCopyPinnedCacheLineBytes) == 0ULL);
    CHECK(ch->banks[1].pinned_address - ch->banks[0].pinned_address == 8192ULL);

    // Ping-pong bank acquisition: Bank 0 -> Bank 1 -> Busy -> release Bank 0 -> Bank 0 reused.
    const auto lease0 = alloc.acquire_next_bank(101ULL, 65ULL, ZeroCopyPinnedPayloadKind::KvPage);
    CHECK(lease0.status == ZeroCopyPinnedStatus::Ok);
    CHECK(lease0.bank_index == 0U);
    CHECK(lease0.aligned_payload_bytes == 128ULL);  // 65 B rounded to Zen 5 64B cacheline
    CHECK(alloc.submit_dma(101ULL, lease0.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().active_inflight_bytes == 128ULL);

    const auto lease1 = alloc.acquire_next_bank(101ULL, 1000ULL, ZeroCopyPinnedPayloadKind::Adapter);
    CHECK(lease1.status == ZeroCopyPinnedStatus::Ok);
    CHECK(lease1.bank_index == 1U);
    CHECK(lease1.aligned_payload_bytes == 1024ULL);  // 1000 B -> 1024 B (64B multiple)
    CHECK(alloc.submit_dma(101ULL, lease1.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().active_inflight_bytes == 1152ULL);

    // Both banks busy -> BankBusyInFlight (protects in-flight DMA from overwrite!).
    const auto lease2 = alloc.acquire_next_bank(101ULL, 64ULL, ZeroCopyPinnedPayloadKind::Tensor);
    CHECK(lease2.status == ZeroCopyPinnedStatus::BankBusyInFlight);
    CHECK(alloc.stats().rejected_busy_count == 1ULL);

    // Cannot destroy channel while banks are active.
    CHECK(alloc.destroy_channel(101ULL) == ZeroCopyPinnedStatus::BankBusyInFlight);

    // Complete and release Bank 0, then acquire again -> should reuse Bank 0.
    CHECK(alloc.mark_dma_ready(101ULL, lease0.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().active_inflight_bytes == 1024ULL);
    CHECK(alloc.release_bank(101ULL, lease0.fence_id) == ZeroCopyPinnedStatus::Ok);

    const auto lease3 = alloc.acquire_next_bank(101ULL, 512ULL, ZeroCopyPinnedPayloadKind::WeightBlock);
    CHECK(lease3.status == ZeroCopyPinnedStatus::Ok);
    CHECK(lease3.bank_index == 0U);
    CHECK(alloc.release_bank(101ULL, lease3.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.mark_dma_ready(101ULL, lease1.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.release_bank(101ULL, lease1.fence_id) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().active_inflight_bytes == 0ULL);

    // Strict 20 GiB DDR5 safe budget cap test:
    // Create a 10 GiB per-bank D2H channel -> needs 20 GiB total, exceeds 20 GiB because 16 KiB already used.
    CHECK(alloc.create_channel(202ULL,
                               ZeroCopyPinnedDirection::DeviceToHost,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               10ULL << 30) == ZeroCopyPinnedStatus::Ddr5BudgetExceeded);
    CHECK(alloc.stats().rejected_budget_count == 1ULL);

    // Destroy channel 101 -> now full 20 GiB available, so 10 GiB x 2 banks fits exactly!
    CHECK(alloc.destroy_channel(101ULL) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().reserved_pinned_bytes == 0ULL);
    CHECK(alloc.create_channel(202ULL,
                               ZeroCopyPinnedDirection::DeviceToHost,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               10ULL << 30) == ZeroCopyPinnedStatus::Ok);
    CHECK(alloc.stats().reserved_pinned_bytes == (20ULL << 30));
    CHECK(alloc.stats().d2h_reserved_bytes == (20ULL << 30));
    CHECK(alloc.stats().h2d_reserved_bytes == 0ULL);

    // Any further allocation must fail budget cap.
    CHECK(alloc.create_channel(203ULL,
                               ZeroCopyPinnedDirection::HostToDevice,
                               ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                               4096ULL) == ZeroCopyPinnedStatus::Ddr5BudgetExceeded);

    ++g_tests_passed;
}

void test_pcie4_overlap_scheduler_double_vs_single_buffer() {
    using namespace strata::core;
    reset_policy_envs();

    // 4 consecutive 4 MiB H2D chunks, each paired with 220 us of GPU compute.
    // On RX 7800 XT PCIe 4.0 x16 (25 GB/s, 4.5 us launch), 4 MiB takes ~172.27 us.
    // With double buffering: chunks 1, 2, 3 H2D overlap almost completely with chunks 0, 1, 2 compute!
    // With single buffering: bank 0 cannot start next H2D until compute finishes -> 0% overlap!
    std::vector<ZeroCopyPinnedTransferRequest> reqs;
    for (std::uint64_t i = 1; i <= 4; ++i) {
        reqs.push_back(ZeroCopyPinnedTransferRequest{
            i,
            4ULL << 20,
            220.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::WeightBlock,
            ZeroCopyPinnedPriority::Normal,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        });
    }

    ZeroCopyPinnedSchedulerConfig db_cfg{};
    db_cfg.hardware = ZeroCopyPinnedHardwareProfile::rx7800xt_single();
    db_cfg.enable_double_buffering = true;
    ZeroCopyPinnedOverlapScheduler db_sched(db_cfg);
    const auto db_plan = db_sched.schedule(reqs);

    ZeroCopyPinnedSchedulerConfig sb_cfg = db_cfg;
    sb_cfg.enable_double_buffering = false;
    ZeroCopyPinnedOverlapScheduler sb_sched(sb_cfg);
    const auto sb_plan = sb_sched.schedule(reqs);

    CHECK(db_plan.status == ZeroCopyPinnedStatus::Ok);
    CHECK(sb_plan.status == ZeroCopyPinnedStatus::Ok);
    CHECK(db_plan.total_chunk_count == 4U);
    CHECK(db_plan.chunks[0].bank_index == 0U);
    CHECK(db_plan.chunks[1].bank_index == 1U);
    CHECK(db_plan.chunks[2].bank_index == 0U);
    CHECK(db_plan.chunks[3].bank_index == 1U);

    // Single-buffered has zero overlap because compute & DMA serialize on Bank 0.
    CHECK(approx_eq(sb_plan.overlapped_us, 0.0, 1e-6));
    CHECK(approx_eq(sb_plan.overlap_ratio, 0.0, 1e-6));

    // Double-buffered hides 3 out of 4 DMA transfers behind compute -> exact overlap ratio == 0.75!
    CHECK(approx_eq(db_plan.overlap_ratio, 0.75, 1e-6));
    CHECK(db_plan.makespan_us < sb_plan.makespan_us);
    CHECK(approx_eq(db_plan.overlapped_us + db_plan.exposed_dma_us, db_plan.total_dma_us, 1e-6));
    CHECK(db_plan.effective_pcie_gbps > 20.0 && db_plan.effective_pcie_gbps <= 25.0);

    ++g_tests_passed;
}

void test_anti_hol_chunking_and_priority() {
    using namespace strata::core;
    reset_policy_envs();

    ZeroCopyPinnedSchedulerConfig cfg{};
    cfg.hardware = ZeroCopyPinnedHardwareProfile::rx7800xt_single();
    cfg.max_chunk_bytes = 4ULL << 20;  // 4 MiB chunk cap
    ZeroCopyPinnedOverlapScheduler sched(cfg);

    // Large 32 MiB Normal weight block submitted alongside a small 256 KiB Critical KV page.
    std::vector<ZeroCopyPinnedTransferRequest> reqs{
        ZeroCopyPinnedTransferRequest{
            100ULL,
            32ULL << 20,
            1500.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::WeightBlock,
            ZeroCopyPinnedPriority::Normal,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
        ZeroCopyPinnedTransferRequest{
            200ULL,
            256ULL << 10,
            80.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::KvPage,
            ZeroCopyPinnedPriority::Critical,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
    };

    const auto plan = sched.schedule(reqs);
    CHECK(plan.status == ZeroCopyPinnedStatus::Ok);
    // 1 chunk for Critical KV page + 8 chunks (32 MiB / 4 MiB) for Normal WeightBlock = 9 chunks.
    CHECK(plan.total_chunk_count == 9U);
    // Critical KV page must be scheduled first.
    CHECK(plan.chunks[0].transfer_id == 200ULL);
    CHECK(plan.chunks[0].payload_kind == ZeroCopyPinnedPayloadKind::KvPage);
    CHECK(plan.chunks[0].priority == ZeroCopyPinnedPriority::Critical);
    // Chunked HoL worst wait must be ~8x smaller than unchunked 32 MiB wait.
    CHECK(plan.chunked_hol_worst_wait_us * 7.0 < plan.unchunked_hol_worst_wait_us);
    CHECK(plan.overlap_ratio > 0.70);

    ++g_tests_passed;
}

void test_rtx3060_and_dual_gpu_28gib_full_duplex() {
    using namespace strata::core;
    reset_policy_envs();

    // 1. Standalone RTX 3060 (sm_86) profile.
    ZeroCopyPinnedSchedulerConfig rtx_cfg{};
    rtx_cfg.hardware = ZeroCopyPinnedHardwareProfile::rtx3060_single();
    ZeroCopyPinnedOverlapScheduler rtx_sched(rtx_cfg);

    std::vector<ZeroCopyPinnedTransferRequest> rtx_reqs{
        ZeroCopyPinnedTransferRequest{
            1ULL,
            8ULL << 20,
            400.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::Tensor,
            ZeroCopyPinnedPriority::High,
            ZeroCopyPinnedGpuTarget::Rtx3060Sm86,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
    };
    const auto rtx_plan = rtx_sched.schedule(rtx_reqs);
    CHECK(rtx_plan.status == ZeroCopyPinnedStatus::Ok);
    CHECK(rtx_plan.rtx3060_bytes == (8ULL << 20));
    CHECK(rtx_plan.rx7800xt_bytes == 0ULL);

    // Requesting RX 7800 XT on RTX-3060-only profile must fail cleanly.
    rtx_reqs[0].target_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    CHECK(rtx_sched.schedule(rtx_reqs).status == ZeroCopyPinnedStatus::TargetDeviceUnavailable);

    // 2. Dual-GPU 28 GiB mode with mixed H2D + D2H full-duplex streaming across all payload kinds.
    ZeroCopyPinnedSchedulerConfig dual_cfg{};
    dual_cfg.hardware = ZeroCopyPinnedHardwareProfile::dual_gpu_28gib();
    dual_cfg.max_chunk_bytes = 4ULL << 20;
    ZeroCopyPinnedOverlapScheduler dual_sched(dual_cfg);

    std::vector<ZeroCopyPinnedTransferRequest> dual_reqs{
        ZeroCopyPinnedTransferRequest{
            10ULL,
            28ULL << 20,  // Splits cleanly 16 MiB RX 7800 XT + 12 MiB RTX 3060
            1400.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::WeightBlock,
            ZeroCopyPinnedPriority::High,
            ZeroCopyPinnedGpuTarget::DualGpu28GiB,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
        ZeroCopyPinnedTransferRequest{
            11ULL,
            4ULL << 20,
            200.0,
            ZeroCopyPinnedDirection::DeviceToHost,
            ZeroCopyPinnedPayloadKind::Activation,
            ZeroCopyPinnedPriority::Normal,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
        ZeroCopyPinnedTransferRequest{
            12ULL,
            2ULL << 20,
            150.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::Adapter,
            ZeroCopyPinnedPriority::Critical,
            ZeroCopyPinnedGpuTarget::Rtx3060Sm86,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
    };

    const auto dual_plan = dual_sched.schedule(dual_reqs);
    CHECK(dual_plan.status == ZeroCopyPinnedStatus::Ok);
    CHECK(dual_plan.full_duplex_active);
    CHECK(dual_plan.total_transfer_bytes == (34ULL << 20));
    CHECK(dual_plan.total_h2d_bytes == (30ULL << 20));
    CHECK(dual_plan.total_d2h_bytes == (4ULL << 20));
    CHECK(dual_plan.rx7800xt_bytes == (20ULL << 20));  // 16 MiB split + 4 MiB D2H
    CHECK(dual_plan.rtx3060_bytes == (14ULL << 20));   // 12 MiB split + 2 MiB adapter
    CHECK(dual_plan.overlap_ratio > 0.50);
    CHECK(dual_plan.zero_ssd_pass);

    ++g_tests_passed;
}

void test_integrated_streamer_and_telemetry() {
    using namespace strata::core;
    reset_policy_envs();

    ZeroCopyPinnedSchedulerConfig scfg{};
    scfg.hardware = ZeroCopyPinnedHardwareProfile::dual_gpu_28gib();
    scfg.max_chunk_bytes = 4ULL << 20;
    ZeroCopyPinnedStreamer streamer(scfg);
    CHECK(streamer.is_valid());

    CHECK(streamer.allocator().create_channel(
              77ULL,
              ZeroCopyPinnedDirection::HostToDevice,
              ZeroCopyPinnedGpuTarget::DualGpu28GiB,
              4ULL << 20) == ZeroCopyPinnedStatus::Ok);

    std::vector<ZeroCopyPinnedTransferRequest> reqs{
        ZeroCopyPinnedTransferRequest{
            501ULL,
            12ULL << 20,
            700.0,
            ZeroCopyPinnedDirection::HostToDevice,
            ZeroCopyPinnedPayloadKind::GenericBuffer,
            ZeroCopyPinnedPriority::Normal,
            ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
            ZeroCopyPinnedBackingKind::PinnedDdr5,
            true,
        },
    };

    const auto stage = streamer.plan_and_stage(77ULL, reqs);
    CHECK(stage.status == ZeroCopyPinnedStatus::Ok);
    CHECK(stage.plan.total_chunk_count == 3U);
    CHECK(stage.leases.size() == 2U);  // Initial ping-pong window fills both banks
    CHECK(stage.leases[0].bank_index == 0U);
    CHECK(stage.leases[1].bank_index == 1U);

    // Calling plan_and_stage again while both banks are busy must fail and leave state clean.
    const auto busy_stage = streamer.plan_and_stage(77ULL, reqs);
    CHECK(busy_stage.status == ZeroCopyPinnedStatus::BankBusyInFlight);
    CHECK(busy_stage.leases.empty());

    // Retire both fences and check telemetry.
    for (const auto& l : stage.leases) {
        CHECK(streamer.complete_and_release(l.channel_id, l.fence_id) == ZeroCopyPinnedStatus::Ok);
    }

    const auto tel = streamer.telemetry();
    CHECK(tel.total_plans_built == 1ULL);
    CHECK(tel.total_chunks_scheduled == 3ULL);
    CHECK(tel.total_bytes_streamed == (12ULL << 20));
    CHECK(tel.ring_stats.total_fences_retired == 2ULL);
    CHECK(tel.ring_stats.active_inflight_bytes == 0ULL);
    CHECK(tel.aggregate_overlap_ratio > 0.50);
    CHECK(tel.zero_ssd_pass);

    // Verify string helpers return non-null labels.
    CHECK(std::string(zero_copy_pinned_status_name(ZeroCopyPinnedStatus::Ok)) == "Ok");
    CHECK(std::string(zero_copy_pinned_direction_name(ZeroCopyPinnedDirection::HostToDevice)) == "H2D");
    CHECK(std::string(zero_copy_pinned_payload_kind_name(ZeroCopyPinnedPayloadKind::KvPage)) == "KvPage");
    CHECK(std::string(zero_copy_pinned_gpu_target_name(ZeroCopyPinnedGpuTarget::DualGpu28GiB)) ==
          "DualGPU_28GiB_RX7800XT_RTX3060");
    CHECK(std::string(zero_copy_pinned_backing_kind_name(ZeroCopyPinnedBackingKind::PinnedDdr5)) ==
          "PinnedDDR5");
    CHECK(std::string(zero_copy_pinned_bank_state_name(ZeroCopyPinnedBankState::InFlightDma)) ==
          "InFlightDma");

    ++g_tests_passed;
}


void test_adversarial_regressions() {
    using namespace strata::core;
    reset_policy_envs();

    // 1. Fail-closed STRATA_ZERO_SSD_PASS=0 and STRATA_GDN_LINEAR_ONLY=0
    {
        ZeroCopyPinnedRingAllocator alloc;
        ZeroCopyPinnedOverlapScheduler sched;

        set_env_var(kZeroCopyPinnedEnvZeroSsdPass, "0");
        CHECK(!zero_copy_pinned_zero_ssd_env_ok());
        CHECK(!zero_copy_pinned_policy_ok());
        CHECK(alloc.create_channel(1ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                                   4096ULL) == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
        CHECK(sched.schedule({}).status == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden);
        set_env_var(kZeroCopyPinnedEnvZeroSsdPass, nullptr);

        set_env_var(kZeroCopyPinnedEnvGdnLinearOnly, "0");
        CHECK(!zero_copy_pinned_gdn_linear_only_policy_ok());
        CHECK(!zero_copy_pinned_policy_ok());
        CHECK(alloc.create_channel(2ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                                   4096ULL) == ZeroCopyPinnedStatus::PolicyViolationGdnLinearOnly);
        CHECK(sched.schedule({}).status == ZeroCopyPinnedStatus::PolicyViolationGdnLinearOnly);
        set_env_var(kZeroCopyPinnedEnvGdnLinearOnly, nullptr);
    }

    // 2. base_pinned_address near UINT64_MAX rejected (prevents silent bank aliasing)
    {
        ZeroCopyPinnedRingConfig cfg{};
        cfg.base_pinned_address = 0xFFFFFFFFFFFFF000ULL;
        CHECK(!cfg.is_valid());
    }

    // 3. bump_offset_bytes_ resets when all channels destroyed
    {
        ZeroCopyPinnedRingAllocator alloc;
        CHECK(alloc.create_channel(10ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   ZeroCopyPinnedGpuTarget::Rtx3060Sm86,
                                   1ULL << 20) == ZeroCopyPinnedStatus::Ok);
        const std::uint64_t addr_first = alloc.find_channel(10ULL)->banks[0].pinned_address;
        CHECK(alloc.destroy_channel(10ULL) == ZeroCopyPinnedStatus::Ok);
        CHECK(alloc.create_channel(11ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   ZeroCopyPinnedGpuTarget::Rtx3060Sm86,
                                   1ULL << 20) == ZeroCopyPinnedStatus::Ok);
        CHECK(alloc.find_channel(11ULL)->banks[0].pinned_address == addr_first);
        CHECK(alloc.destroy_channel(11ULL) == ZeroCopyPinnedStatus::Ok);
    }

    // 4. Overflow & OOM DoS protection in schedule()
    {
        ZeroCopyPinnedOverlapScheduler sched;
        std::vector<ZeroCopyPinnedTransferRequest> overflow_reqs{
            ZeroCopyPinnedTransferRequest{
                1ULL,
                (std::numeric_limits<std::uint64_t>::max)() - 10ULL,
                100.0,
                ZeroCopyPinnedDirection::HostToDevice,
                ZeroCopyPinnedPayloadKind::Tensor,
                ZeroCopyPinnedPriority::Normal,
                ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                ZeroCopyPinnedBackingKind::PinnedDdr5,
                true,
            },
        };
        CHECK(sched.schedule(overflow_reqs).status == ZeroCopyPinnedStatus::InvalidRequest);

        overflow_reqs[0].total_bytes = 1ULL << 40;  // 1 TiB -> > 65536 chunks at 4 MiB
        CHECK(sched.schedule(overflow_reqs).status == ZeroCopyPinnedStatus::Ddr5BudgetExceeded);
    }

    // 5. NaN / Inf / huge / subnormal floats
    {
        ZeroCopyPinnedGpuSpec bad_spec{};
        bad_spec.present = true;
        bad_spec.vram_total_bytes = 16ULL << 30;
        bad_spec.vram_usable_bytes = 14ULL << 30;
        bad_spec.pcie_uni_gbps = std::numeric_limits<double>::denorm_min();
        bad_spec.pcie_bidir_gbps = 44.0;
        CHECK(!bad_spec.is_valid());

        ZeroCopyPinnedOverlapScheduler sched;
        ZeroCopyPinnedTransferRequest req{};
        req.transfer_id = 55ULL;
        req.total_bytes = 4ULL << 20;
        req.compute_window_us = 1e308;
        CHECK(sched.schedule({req}).status == ZeroCopyPinnedStatus::InvalidRequest);

        req.compute_window_us = std::numeric_limits<double>::quiet_NaN();
        CHECK(sched.schedule({req}).status == ZeroCopyPinnedStatus::InvalidRequest);

        req.compute_window_us = std::numeric_limits<double>::denorm_min();
        const auto sub_plan = sched.schedule({req});
        CHECK(sub_plan.status == ZeroCopyPinnedStatus::Ok);
        CHECK(std::isfinite(sub_plan.total_compute_us));
        CHECK(std::isfinite(sub_plan.overlap_ratio));
    }

    // 6. Unvalidated enum casts rejected fail-closed
    {
        ZeroCopyPinnedRingAllocator alloc;
        CHECK(alloc.create_channel(30ULL,
                                   static_cast<ZeroCopyPinnedDirection>(99),
                                   ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                                   4096ULL) == ZeroCopyPinnedStatus::InvalidRequest);
        CHECK(alloc.create_channel(31ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   static_cast<ZeroCopyPinnedGpuTarget>(99),
                                   4096ULL) == ZeroCopyPinnedStatus::InvalidRequest);
        CHECK(alloc.create_channel(32ULL,
                                   ZeroCopyPinnedDirection::HostToDevice,
                                   ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                                   4096ULL) == ZeroCopyPinnedStatus::Ok);
        CHECK(alloc.acquire_next_bank(32ULL,
                                      64ULL,
                                      static_cast<ZeroCopyPinnedPayloadKind>(99)).status ==
              ZeroCopyPinnedStatus::InvalidRequest);

        ZeroCopyPinnedOverlapScheduler sched;
        ZeroCopyPinnedTransferRequest bad_req{};
        bad_req.transfer_id = 70ULL;
        bad_req.total_bytes = 4096ULL;
        bad_req.compute_window_us = 10.0;
        bad_req.direction = static_cast<ZeroCopyPinnedDirection>(99);
        CHECK(sched.schedule({bad_req}).status == ZeroCopyPinnedStatus::InvalidRequest);

        bad_req.direction = ZeroCopyPinnedDirection::HostToDevice;
        bad_req.priority = static_cast<ZeroCopyPinnedPriority>(99);
        CHECK(sched.schedule({bad_req}).status == ZeroCopyPinnedStatus::InvalidRequest);
    }

    reset_policy_envs();
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_policy_invariants_zero_ssd_kv_fp8_hc_q8();
    test_hardware_profiles_and_validation();
    test_ring_allocator_alignment_budget_and_ping_pong();
    test_pcie4_overlap_scheduler_double_vs_single_buffer();
    test_anti_hol_chunking_and_priority();
    test_rtx3060_and_dual_gpu_28gib_full_duplex();
    test_integrated_streamer_and_telemetry();
    test_adversarial_regressions();

    std::cout << "ALL " << g_tests_passed
              << " ZeroCopyPinnedStreamer tests PASSED (0-SSD PASS, KV_FP8=0, HC_Q8=0).\n";
    return 0;
}
