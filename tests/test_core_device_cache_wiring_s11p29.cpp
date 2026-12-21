// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_core_device_cache_wiring_s11p29.cpp
//
// Track 8 (s11p29) verification test:
//   1) Compiles & executes host logic from all 5 wired headers under
//      -std=c++20 -O2 -Wall -Wextra -Werror.
//   2) Verifies source-level #include, guard, active callsite tag, stderr-only
//      logging, and RX 7800 XT invariants across all 5 owned core files:
//        - engine/src/core/device.cu
//        - engine/src/core/pinned.cu
//        - engine/src/core/expert_cache.cpp
//        - engine/src/core/weights.cpp
//        - engine/src/core/arch_defaults.cpp

#include "engine/src/glimmer/glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"
#include "engine/src/kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"
#include "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#include "engine/src/kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
#include "engine/src/prefill/swift_longctx_sdma_trim_w4_gfx1101.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void check_source_wiring(const char* path,
                         const char* expected_include,
                         const char* expected_tag,
                         bool require_hip_guard) {
    const std::string src = read_file(path);
    if (require_hip_guard) {
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
    }
    const std::size_t inc_pos = src.find(expected_include);
    assert(inc_pos != std::string::npos);

    const std::size_t tag_pos = src.find(expected_tag);
    assert(tag_pos != std::string::npos);

    // Verify RX 7800 XT invariants in the file
    assert(src.find("v_dot4_i32_i8") == std::string::npos);
    assert(src.find("static float* s_scratch") == std::string::npos);

    // Verify telemetry around the wired tag logs to stderr only with zero hipMalloc
    const std::size_t ctx_start = (tag_pos > 320u) ? (tag_pos - 320u) : 0u;
    const std::string ctx = src.substr(ctx_start, 560u);
    assert(ctx.find("std::fprintf(stderr,") != std::string::npos);
    assert(ctx.find("hipMalloc") == std::string::npos);
}

void verify_w10_gpu_flag_sync() {
    namespace gfs = strata::kernels::w10_gpu_flag_sync_sdma_q8;
    static_assert(gfs::kScratchBytes == 0u);
    static_assert(gfs::kExtraLdsBytes == 0u);
    static_assert(gfs::kCaptureAllocBytes == 0u);
    static_assert(gfs::kHostPollSyncs == 0u);
    static_assert(gfs::GpuAtomicFlagRing::total_flag_bytes() == 1024u);
    static_assert(gfs::GpuAtomicFlagRing::is_capture_safe());

    ::unsetenv("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8");
    assert(gfs::env_enabled());

    gfs::GpuAtomicFlagRing ring{};
    ring.reset();
    assert(gfs::gpu_flag_signal_release_w10(ring, 3u, 5u, true));
    assert(!gfs::gpu_flag_signal_release_w10(ring, 3u, 4u, true));  // monotonic guard
    const gfs::FlagWaitResult wr = gfs::gpu_flag_wait_acquire_w10(ring, 3u, 5u, 8u, true);
    assert(wr.acquired);
    assert(wr.observed_epoch == 5u);
    assert(wr.host_poll_syncs == 0u);

    const gfs::SdmaQ8OverlapPlan plan = gfs::SdmaQ8OverlapPlan::make(8u, 20.0, 15.0, 2.0, true);
    const gfs::SdmaQ8OverlapMetrics m = plan.evaluate();
    assert(m.host_poll_syncs == 0u);
    assert(m.scratch_bytes == 0u);
    assert(m.capture_alloc_bytes == 0u);
    assert(m.speedup_vs_serial > 1.0);
}

void verify_w4_sdma_trim() {
    namespace w4 = strata::prefill::swift_longctx_w4;
    static_assert(w4::kDisplaySafeCapMiB == 15360);
    static_assert(w4::kHeadlessSafeCapMiB == 15872);
    static_assert(w4::kMinFreeHeadroomMiB == 1536);
    static_assert(w4::kSdmaRingSlots == 2u);

    w4::TrimRingConfig cfg{};
    cfg.profile = w4::VramProfile::Display;
    cfg.base_resident_mib = 9000;
    cfg.active_kv_mib = 4000;
    cfg.transient_peak_mib = 1500;
    cfg.kvg_page_bytes = 2LL * 1024LL * 1024LL;
    const w4::TrimRingDecision d = w4::evaluate_kvg_trim_budget(cfg);
    assert(d.effective_budget_mib == 15360 - 1536);
    assert(d.trigger_trim);
    assert(d.swap_zero_safe);
    assert(d.trim_mib > 0);
    assert(d.post_peak_refill_mib > 0);

    const std::vector<uint32_t> pages = {10u, 11u, 12u, 13u, 12u, 30u, 31u};
    const w4::CoalesceResult cr = w4::coalesce_sdma_page_spans(pages, 64u, 1u);
    assert(cr.unique_page_count == 6u);
    assert(cr.coalesced_descriptors == 2u);
    assert(cr.descriptor_reduction_ratio() > 0.5);
}

void verify_w8_to_w11_bridge() {
    namespace sb = strata::swift_bridge;
    static_assert(sb::kW8ToW11ArmCount == 18u);
    static_assert(sb::kW8ToW11AllActiveMask == 0x3FFFFu);

    const sb::W8ToW11ArmDesc* table = sb::w8_to_w11_arm_table();
    for (uint32_t i = 0u; i < sb::kW8ToW11ArmCount; ++i) {
        ::unsetenv(table[i].env_var);
    }
    const uint32_t mask = sb::w8_to_w11_active_mask();
    assert(mask == sb::kW8ToW11AllActiveMask);
    assert(sb::w8_to_w11_active_count(mask) == 18u);
    assert((mask & (1u << sb::kW11DeferredMoeHcQsa)) != 0u);
    const std::string summary = sb::w8_to_w11_summary();
    assert(summary.find("active=18/18") != std::string::npos);
}

void verify_glimmer_w10_vram_pinload() {
    namespace vp = strata::glimmer::w10_vram_pinload;
    static_assert(vp::compute_vram_safety_reserve_mib_w10(15000ULL) == 512ULL);
    static_assert(vp::compute_vram_safety_reserve_mib_w10(4096ULL) == 256ULL);
    static_assert(vp::compute_vram_safety_reserve_mib_w10(512ULL) == 128ULL);

    ::unsetenv(vp::kEnvVramCurvePinLoad);
    assert(vp::env_w10_vram_curve_pinload_enabled());

    const vp::VramBudgetReport r = vp::evaluate_vram_budget_w10(15000ULL, 14000ULL, true);
    assert(r.curve_reserve_mib == 512ULL);
    assert(r.recovered_mib == 768ULL);
    assert(r.full_resident_hip_graph);
    assert(!r.legacy_full_resident_hip_graph);

    const std::vector<vp::GgufShardDesc> shards = {
        {0u, 256ULL * vp::kMiB, 0ULL},
        {1u, 128ULL * vp::kMiB, 0ULL},
    };
    const auto plan = vp::PinnedParallelWeightLoaderPlan::build(
        shards, 4u, 32ULL * vp::kGiB, vp::kPinnedChunkBytes, true);
    assert(plan.approved);
    assert(plan.effective_threads == 4u);
    assert(plan.sum_chunk_bytes() == 384ULL * vp::kMiB);
}

void verify_w3_to_w11_master() {
    namespace sm = strata::swift_master;
    static_assert(sm::kW3W4ArmCount == 5u);
    static_assert(sm::kW8W11ArmCount == 18u);
    static_assert(sm::kTotalMasterArmCount == 23u);

    const sm::MasterArmDesc* w34 = sm::w3_w4_arm_table();
    for (uint32_t i = 0u; i < sm::kW3W4ArmCount; ++i) {
        ::unsetenv(w34[i].env_var);
    }
    sm::w4_kq_h2b::reset_swift_kq_t26_head2bit_w4_env_cache_for_test();
    assert(sm::w3_w4_active_mask() == 0u);
    assert(sm::master_default_on_w8_w11_all_active());
    assert(sm::master_active_count(sm::master_active_mask()) == 18u);
    const std::string summary = sm::master_summary();
    assert(summary.find("swift_w3_to_w11_master active=18/23") != std::string::npos);
}

}  // namespace

int main() {
    // 1. Source-level wiring & RX 7800 XT invariant checks across all 5 owned files
    check_source_wiring("engine/src/core/device.cu",
                        "../kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp",
                        "[w10_gpu_flag_sync_sdma_q8][device]",
                        /*require_hip_guard=*/true);
    check_source_wiring("engine/src/core/pinned.cu",
                        "../prefill/swift_longctx_sdma_trim_w4_gfx1101.hpp",
                        "[swift_longctx_w4][pinned]",
                        /*require_hip_guard=*/true);
    check_source_wiring("engine/src/core/expert_cache.cpp",
                        "../kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp",
                        "[swift_bridge][expert_cache]",
                        /*require_hip_guard=*/false);
    check_source_wiring("engine/src/core/weights.cpp",
                        "../glimmer/glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp",
                        "[glimmer_w10_vram_pinload][weights]",
                        /*require_hip_guard=*/false);
    check_source_wiring("engine/src/core/arch_defaults.cpp",
                        "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp",
                        "[swift_master][arch_defaults]",
                        /*require_hip_guard=*/false);

    // 2. Host execution checks for all 5 wired headers
    verify_w10_gpu_flag_sync();
    verify_w4_sdma_trim();
    verify_w8_to_w11_bridge();
    verify_glimmer_w10_vram_pinload();
    verify_w3_to_w11_master();

    std::printf(
        "PASS: test_core_device_cache_wiring_s11p29 "
        "(5/5 core files wired, SCR=0B, 18/23 master default-ON, zero invariant violations)\n");
    return 0;
}
