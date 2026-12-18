// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// Standalone C++20 verification tests for Phase 10:
// Shared RDNA3 (gfx1101) HIP Graph Capture/Replay + HSA 1.2 AQL Doorbell
// Direct Dispatch (`engine/src/kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh`).

#include "gfx1101_hip_graph_aql_dispatch.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::gfx1101::dispatch;

int g_tests_run = 0;
int g_tests_passed = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void run_test(const char* name, void (*fn)()) {
    const int before = g_failures;
    ++g_tests_run;
    fn();
    if (g_failures == before) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

// 1. Verify exact 64-byte HSA 1.2 AQL packet size, alignment, and field offsets.
void test_aql_packet_layout_and_alignment() {
    check(sizeof(AqlKernelDispatchPacket) == 64u, "sizeof(AqlKernelDispatchPacket) must be 64");
    check(alignof(AqlKernelDispatchPacket) == 64u, "alignof(AqlKernelDispatchPacket) must be 64");
    check(offsetof(AqlKernelDispatchPacket, header) == 0u, "header offset must be 0");
    check(offsetof(AqlKernelDispatchPacket, setup) == 2u, "setup offset must be 2");
    check(offsetof(AqlKernelDispatchPacket, workgroup_size_x) == 4u, "workgroup_size_x offset must be 4");
    check(offsetof(AqlKernelDispatchPacket, workgroup_size_y) == 6u, "workgroup_size_y offset must be 6");
    check(offsetof(AqlKernelDispatchPacket, workgroup_size_z) == 8u, "workgroup_size_z offset must be 8");
    check(offsetof(AqlKernelDispatchPacket, reserved0) == 10u, "reserved0 offset must be 10");
    check(offsetof(AqlKernelDispatchPacket, grid_size_x) == 12u, "grid_size_x offset must be 12");
    check(offsetof(AqlKernelDispatchPacket, grid_size_y) == 16u, "grid_size_y offset must be 16");
    check(offsetof(AqlKernelDispatchPacket, grid_size_z) == 20u, "grid_size_z offset must be 20");
    check(offsetof(AqlKernelDispatchPacket, private_segment_size) == 24u, "private_segment_size offset must be 24");
    check(offsetof(AqlKernelDispatchPacket, group_segment_size) == 28u, "group_segment_size offset must be 28");
    check(offsetof(AqlKernelDispatchPacket, kernel_object) == 32u, "kernel_object offset must be 32");
    check(offsetof(AqlKernelDispatchPacket, kernarg_address) == 40u, "kernarg_address offset must be 40");
    check(offsetof(AqlKernelDispatchPacket, reserved2) == 48u, "reserved2 offset must be 48");
    check(offsetof(AqlKernelDispatchPacket, completion_signal) == 56u, "completion_signal offset must be 56");

    const uint16_t hdr = make_aql_header(
        kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeSystem, kAqlFenceScopeAgent);
    check(aql_header_packet_type(hdr) == kAqlPacketTypeKernelDispatch, "packet type decode mismatch");
    check(((hdr >> kAqlHeaderShiftBarrier) & 0x1u) == 1u, "barrier bit decode mismatch");
    check(((hdr >> kAqlHeaderShiftAcquireScope) & 0x3u) == kAqlFenceScopeSystem, "acquire scope mismatch");
    check(((hdr >> kAqlHeaderShiftReleaseScope) & 0x3u) == kAqlFenceScopeAgent, "release scope mismatch");
    check(aql_setup_dimensions(make_aql_setup(3u)) == 3u, "setup dimensions decode mismatch");
}

// 2. Verify Wave32 (workgroup_size_x % 32 == 0) & 32 KiB LDS cap enforcement.
void test_wave32_and_lds_validation() {
    // Valid Wave32 & 32 KiB boundary packets.
    const AqlKernelDispatchPacket p_min = make_wave32_aql_packet(0x1000u, 0x2000u, 32u, 32u, 0u);
    check(validate_aql_packet(p_min) == AqlValidationStatus::kOk, "wg_x=32, lds=0 must pass");

    const AqlKernelDispatchPacket p_max_lds =
        make_wave32_aql_packet(0x1000u, 0x2000u, 60u * 256u, 256u, kRdna3LdsCapBytes);
    check(validate_aql_packet(p_max_lds) == AqlValidationStatus::kOk, "wg_x=256, lds=32768 must pass");

    const AqlKernelDispatchPacket p_max_wg =
        make_wave32_aql_packet(0x1000u, 0x2000u, 1024u, 1024u, 16384u);
    check(validate_aql_packet(p_max_wg) == AqlValidationStatus::kOk, "wg_x=1024, lds=16384 must pass");

    // Non-Wave32 workgroup_size_x must be rejected.
    for (uint16_t bad_wg : {uint16_t{1u}, uint16_t{16u}, uint16_t{31u}, uint16_t{33u}, uint16_t{63u}}) {
        const AqlKernelDispatchPacket p_bad_wave =
            make_wave32_aql_packet(0x1000u, 0x2000u, 256u, bad_wg, 4096u);
        check(validate_aql_packet(p_bad_wave) == AqlValidationStatus::kNotWave32Aligned,
              "non-Wave32 workgroup_size_x must fail with kNotWave32Aligned");
    }

    // Exceeding 1024 threads per workgroup must be rejected.
    const AqlKernelDispatchPacket p_over_threads =
        make_wave32_aql_packet(0x1000u, 0x2000u, 2048u, 512u, 0u, 1u, 1u, 4u, 1u);
    check(validate_aql_packet(p_over_threads) == AqlValidationStatus::kWorkgroupExceedsMaxThreads,
          "workgroup > 1024 threads must fail");

    // Exceeding 32 KiB LDS cap must be rejected.
    const AqlKernelDispatchPacket p_over_lds1 =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 256u, kRdna3LdsCapBytes + 1u);
    check(validate_aql_packet(p_over_lds1) == AqlValidationStatus::kLdsExceeds32KiBCap,
          "lds=32769 must fail with kLdsExceeds32KiBCap");

    const AqlKernelDispatchPacket p_over_lds2 =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 256u, 65536u);
    check(validate_aql_packet(p_over_lds2) == AqlValidationStatus::kLdsExceeds32KiBCap,
          "lds=65536 must fail with kLdsExceeds32KiBCap");

    // Null kernel object, zero grid, zero workgroup, invalid dimensions.
    const AqlKernelDispatchPacket p_null_kern = make_wave32_aql_packet(0u, 0x2000u, 256u, 64u, 0u);
    check(validate_aql_packet(p_null_kern) == AqlValidationStatus::kNullKernelObject,
          "null kernel_object must fail");

    const AqlKernelDispatchPacket p_zero_grid = make_wave32_aql_packet(0x1000u, 0x2000u, 0u, 64u, 0u);
    check(validate_aql_packet(p_zero_grid) == AqlValidationStatus::kZeroGridSize,
          "zero grid_size_x must fail");

    const AqlKernelDispatchPacket p_zero_wg = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 0u, 0u);
    check(validate_aql_packet(p_zero_wg) == AqlValidationStatus::kZeroWorkgroupSize,
          "zero workgroup_size_x must fail");

    AqlKernelDispatchPacket p_bad_dims = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    p_bad_dims.setup = 0u;
    check(validate_aql_packet(p_bad_dims) == AqlValidationStatus::kInvalidDimensions,
          "setup dims=0 must fail");

    // P1: Invalid packet type header decodes cleanly; zero grid_y/z, wg_y/z, and dims > 3 must fail.
    AqlKernelDispatchPacket p_bad_hdr = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    p_bad_hdr.header = make_aql_header(kAqlPacketTypeInvalid, false, 0u, 0u);
    check(aql_header_packet_type(p_bad_hdr.header) == kAqlPacketTypeInvalid,
          "invalid packet type header must decode as kAqlPacketTypeInvalid");

    const AqlKernelDispatchPacket p_zero_gz =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u, 1u, 0u, 1u, 1u);
    check(validate_aql_packet(p_zero_gz) == AqlValidationStatus::kZeroGridSize,
          "zero grid_size_z must fail");

    const AqlKernelDispatchPacket p_zero_wgz =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u, 1u, 1u, 1u, 0u);
    check(validate_aql_packet(p_zero_wgz) == AqlValidationStatus::kZeroWorkgroupSize,
          "zero workgroup_size_z must fail");

    AqlKernelDispatchPacket p_bad_dims4 = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    p_bad_dims4.setup = make_aql_setup(4u);
    check(validate_aql_packet(p_bad_dims4) == AqlValidationStatus::kInvalidDimensions,
          "setup dims=4 must fail");

    const AqlKernelDispatchPacket p_zero_gy =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u, 0u, 1u, 1u, 1u);
    check(validate_aql_packet(p_zero_gy) == AqlValidationStatus::kZeroGridSize,
          "zero grid_size_y must fail");

    const AqlKernelDispatchPacket p_zero_wgy =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u, 1u, 1u, 0u, 1u);
    check(validate_aql_packet(p_zero_wgy) == AqlValidationStatus::kZeroWorkgroupSize,
          "zero workgroup_size_y must fail");
}

// 3. Lock-free AqlRingQueue wraparound, atomic release header publication, and doorbell counter.
void test_aql_ring_wraparound_and_doorbell() {
    uint64_t simulated_mmio_doorbell = 0u;
    AqlRingQueue<8u> ring(&simulated_mmio_doorbell);

    // Reject invalid packet without advancing indices or ringing doorbell.
    const AqlKernelDispatchPacket bad_pkt =
        make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 48u, 0u);
    const AqlEnqueueResult bad_res = ring.enqueue(bad_pkt);
    check(!bad_res.ok() && bad_res.status == AqlValidationStatus::kNotWave32Aligned,
          "ring must reject non-Wave32 packet");
    check(ring.write_index() == 0u && ring.doorbell_ring_count() == 0u,
          "rejected packet must not advance write_index or ring doorbell");

    // Fill ring to full capacity (8 slots) and verify backpressure on 9th enqueue.
    for (uint64_t i = 0; i < 8u; ++i) {
        const AqlKernelDispatchPacket pkt =
            make_wave32_aql_packet(0x10000u + i * 64u, 0x20000u + i * 16u, 256u, 64u, 8192u);
        const AqlEnqueueResult res = ring.enqueue(pkt);
        check(res.ok(), "initial fill enqueue must succeed");
        check(res.packet_index == i, "packet_index must match monotonic write index");
        check(res.ring_slot == static_cast<std::size_t>(i), "ring_slot must match index mod 8");
        check(simulated_mmio_doorbell == i, "MMIO doorbell must reflect latest write_idx");
    }
    check(ring.pending_count() == 8u, "ring pending_count must be 8 when full");
    check(ring.doorbell_ring_count() == 8u, "doorbell_ring_count must be 8");

    const AqlKernelDispatchPacket overflow_pkt =
        make_wave32_aql_packet(0x99999u, 0x100u, 256u, 64u, 0u);
    const AqlEnqueueResult full_res = ring.enqueue(overflow_pkt);
    check(!full_res.ok() && full_res.status == AqlValidationStatus::kQueueFull,
          "enqueue on full ring must return kQueueFull");
    check(ring.doorbell_ring_count() == 8u, "full ring must not increment doorbell counter");

    // Exercise 5 full wraparounds (40 additional packets through an 8-slot ring).
    uint64_t expected_idx = 0u;
    for (uint64_t round = 0u; round < 5u; ++round) {
        // Consume 4 packets, verify FIFO order and header invalidation.
        for (uint64_t k = 0u; k < 4u; ++k) {
            AqlKernelDispatchPacket out{};
            check(ring.consume_next(&out), "consume_next must succeed");
            check(aql_header_packet_type(out.header) == kAqlPacketTypeKernelDispatch,
                  "consumed packet must have live KernelDispatch header");
            check(out.kernel_object == 0x10000u + expected_idx * 64u,
                  "consumed kernel_object order mismatch across wraparound");
            const std::size_t consumed_slot = static_cast<std::size_t>(expected_idx & 7u);
            check(aql_header_packet_type(ring.slot_at(consumed_slot).header) == kAqlPacketTypeInvalid,
                  "consumed ring slot header must be reset to Invalid");
            ++expected_idx;
        }
        // Enqueue 4 new packets in a single batch with 1 doorbell ring.
        std::array<AqlKernelDispatchPacket, 4u> batch{};
        for (std::size_t k = 0u; k < 4u; ++k) {
            const uint64_t seq = 8u + round * 4u + static_cast<uint64_t>(k);
            batch[k] = make_wave32_aql_packet(0x10000u + seq * 64u, 0x20000u + seq * 16u,
                                              256u, 64u, 16384u);
        }
        const AqlEnqueueResult batch_res =
            ring.enqueue_batch_single_doorbell(batch.data(), batch.size());
        check(batch_res.ok(), "batch enqueue across wraparound must succeed");
        check(batch_res.packet_index == 8u + round * 4u + 3u, "batch final packet_index mismatch");
        check(simulated_mmio_doorbell == batch_res.packet_index,
              "MMIO doorbell must match batch final packet_index");
    }

    // Drain remaining 8 packets.
    const std::size_t drained = ring.drain_all();
    check(drained == 8u, "final drain must consume remaining 8 packets");
    check(ring.pending_count() == 0u, "ring must be empty after drain");
    check(ring.write_index() == 28u && ring.read_index() == 28u,
          "write_index and read_index must both be 28 after wraparound test");
    check(ring.doorbell_ring_count() == 8u + 5u,
          "doorbell_ring_count must be 13 (8 single + 5 batched)");

    // Verify 40-layer dispatch overhead reduction: ~600+ us -> <30 us.
    const double legacy_us = estimate_legacy_dispatch_us(kNemoChonkDecodeLayers, 6u);
    const double aql_us = estimate_aql_doorbell_dispatch_us(kNemoChonkDecodeLayers, 6u, 1u);
    check(legacy_us >= 600.0, "40-layer x 6-kernel legacy dispatch should be >= 600 us");
    check(aql_us < 30.0, "40-layer x 6-kernel AQL doorbell dispatch must be < 30 us");
}

struct ReplayObserver {
    uint64_t invocations = 0u;
    uint32_t last_token_pos = 0u;
    uint32_t last_kv_slot = 0u;
    int32_t expert_checksum = 0;
    uint32_t max_layer_seen = 0u;
};

void observe_decode_node(const DecodeStepParams& params,
                         uint32_t layer_idx,
                         uint32_t op_idx,
                         void* user_ctx) {
    auto* obs = static_cast<ReplayObserver*>(user_ctx);
    obs->invocations += 1u;
    obs->last_token_pos = params.token_pos;
    obs->last_kv_slot = params.kv_write_slot;
    if (layer_idx > obs->max_layer_seen) {
        obs->max_layer_seen = layer_idx;
    }
    if (op_idx == 0u && params.active_experts_ptr != nullptr && params.active_expert_count > 0u) {
        const uint32_t idx = layer_idx % params.active_expert_count;
        obs->expert_checksum += params.active_experts_ptr[idx];
    }
}

// 4. 40-layer NemoChonk steady-state graph capture/replay + zero-recapture dynamic param updates.
void test_nemochonk_40_layer_graph_and_dynamic_params() {
    DecodeGraphConfig cfg{};
    cfg.preset = DecodeModelPreset::kNemoChonk40L;
    cfg.num_layers = kNemoChonkDecodeLayers;
    cfg.kernels_per_layer = 6u;  // 40 * 6 = 240 kernel nodes

    DecodeGraphExecutor exec(cfg);
    ReplayObserver obs{};

    const AqlValidationStatus cap_st = exec.capture_decode_pipeline(
        kNemoChonkDecodeLayers, 6u, 0x400000u, 60u * 256u, 256u, 24576u,
        &observe_decode_node, &obs);
    check(cap_st == AqlValidationStatus::kOk, "40-layer NemoChonk capture must succeed");
    check(exec.is_captured(), "executor must be marked captured");
    check(exec.stats().capture_count == 1u, "capture_count must be 1");
    check(exec.stats().total_kernel_nodes == 240u, "40 layers x 6 kernels = 240 nodes");
    check(exec.stats().launches_per_step == 1u, "launches_per_step must be 1");

    AqlRingQueue<512u> aql_ring{};
    const std::array<int32_t, 4u> experts_step0 = {3, 11, 27, 42};
    const std::array<int32_t, 4u> experts_step1 = {5, 19, 31, 63};
    const std::array<int32_t, 4u> experts_step2 = {1, 2, 4, 8};

    // Step 0 replay
    exec.update_dynamic_params(128u, 128u, experts_step0.data(), 4u);
    check(exec.replay(&aql_ring), "NemoChonk step 0 replay must succeed");
    check(obs.invocations == 240u, "step 0 must execute all 240 nodes");
    check(obs.last_token_pos == 128u && obs.last_kv_slot == 128u, "step 0 dynamic params mismatch");
    check(obs.max_layer_seen == 39u, "NemoChonk max_layer_seen must be 39");
    check(obs.expert_checksum == 10 * (3 + 11 + 27 + 42), "step 0 expert_checksum mismatch");
    check(aql_ring.pending_count() == 240u, "AQL ring must hold 240 packets");
    check(aql_ring.doorbell_ring_count() == 1u, "single doorbell ring per graph replay");
    check(aql_ring.drain_all() == 240u, "drain step 0 AQL packets");

    // Step 1 replay with updated token_pos, kv_write_slot, and active_experts_ptr — ZERO recapture.
    obs.expert_checksum = 0;
    exec.update_dynamic_params(129u, 129u, experts_step1.data(), 4u);
    check(exec.replay(&aql_ring), "NemoChonk step 1 replay must succeed");
    check(obs.invocations == 480u, "step 1 total invocations must be 480");
    check(obs.last_token_pos == 129u && obs.last_kv_slot == 129u, "step 1 dynamic params mismatch");
    check(obs.expert_checksum == 10 * (5 + 19 + 31 + 63), "step 1 expert_checksum mismatch");
    check(aql_ring.drain_all() == 240u, "drain step 1 AQL packets");

    // Step 2 replay
    obs.expert_checksum = 0;
    exec.update_dynamic_params(130u, 2u, experts_step2.data(), 4u);
    check(exec.replay(&aql_ring), "NemoChonk step 2 replay must succeed");
    check(obs.last_token_pos == 130u && obs.last_kv_slot == 2u, "step 2 dynamic params mismatch");
    check(obs.expert_checksum == 10 * (1 + 2 + 4 + 8), "step 2 expert_checksum mismatch");
    check(aql_ring.drain_all() == 240u, "drain step 2 AQL packets");

    // Verify zero recapture across all 3 decode steps.
    check(exec.stats().capture_count == 1u, "capture_count must remain 1 across dynamic param updates");
    check(exec.stats().replay_count == 3u, "replay_count must be 3");
    check(exec.stats().launches_per_step == 1u, "launches_per_step must remain 1");
    check(exec.stats().dynamic_param_updates == 3u, "dynamic_param_updates must be 3");
    check(exec.stats().aql_doorbell_rings == 3u, "aql_doorbell_rings must be 3");
}

// 5. 32-layer & 64-layer Qwen4 steady-state graph capture/replay launch reduction.
void test_qwen4_32_and_64_layer_graph_replay() {
    // 32-layer Qwen4
    {
        DecodeGraphConfig cfg{};
        cfg.preset = DecodeModelPreset::kQwen4_32L;
        cfg.num_layers = preset_layer_count(cfg.preset);
        cfg.kernels_per_layer = 5u;

        DecodeGraphExecutor exec(cfg);
        const AqlValidationStatus st =
            exec.capture_decode_pipeline(cfg.num_layers, 5u, 0x800000u, 60u * 128u, 128u, 16384u);
        check(st == AqlValidationStatus::kOk, "32-layer Qwen4 capture must succeed");
        check(exec.stats().total_kernel_nodes == 160u, "32 layers x 5 kernels = 160 nodes");
        check(exec.stats().launches_per_step == 1u, "32-layer Qwen4 launches_per_step must be 1");
        exec.update_dynamic_params(4096u, 512u, nullptr, 0u);
        check(exec.replay(), "32-layer Qwen4 replay must succeed");
        check(exec.stats().capture_count == 1u && exec.stats().replay_count == 1u,
              "32-layer Qwen4 capture/replay counters mismatch");
    }

    // 64-layer Qwen4
    {
        DecodeGraphConfig cfg{};
        cfg.preset = DecodeModelPreset::kQwen4_64L;
        cfg.num_layers = preset_layer_count(cfg.preset);
        cfg.kernels_per_layer = 6u;  // 64 * 6 = 384 kernel nodes -> 1 launch/step

        DecodeGraphExecutor exec(cfg);
        ReplayObserver obs{};
        const AqlValidationStatus st = exec.capture_decode_pipeline(
            cfg.num_layers, 6u, 0x900000u, 60u * 256u, 256u, 32768u, &observe_decode_node, &obs);
        check(st == AqlValidationStatus::kOk, "64-layer Qwen4 capture must succeed");
        check(exec.stats().total_kernel_nodes == 384u, "64 layers x 6 kernels = 384 nodes");
        check(exec.stats().launches_per_step == 1u, "64-layer Qwen4 launches_per_step must be 1");

        AqlRingQueue<512u> aql_ring{};
        const std::array<int32_t, 8u> experts = {0, 7, 14, 21, 28, 35, 42, 49};
        for (uint32_t step = 0u; step < 5u; ++step) {
            exec.update_dynamic_params(1000u + step, step, experts.data(), 8u);
            check(exec.replay(&aql_ring), "64-layer Qwen4 replay must succeed");
            check(aql_ring.drain_all() == 384u, "64-layer Qwen4 AQL drain must be 384 packets");
        }
        check(obs.max_layer_seen == 63u, "64-layer Qwen4 max_layer_seen must be 63");
        check(obs.invocations == 5u * 384u, "64-layer Qwen4 must execute 5 * 384 nodes");
        check(exec.stats().capture_count == 1u, "64-layer Qwen4 must not recapture across 5 steps");
        check(exec.stats().replay_count == 5u, "64-layer Qwen4 replay_count must be 5");
        check(exec.stats().launches_per_step == 1u, "64-layer Qwen4 launches_per_step must stay 1");
        check(aql_ring.doorbell_ring_count() == 5u, "5 replays -> 5 doorbell rings");
    }
}

// 6. Verify capture rejects invalid LDS or non-Wave32 node cleanly.
void test_capture_rejects_invalid_hardware_config() {
    DecodeGraphExecutor exec{};
    const AqlValidationStatus bad_lds =
        exec.capture_decode_pipeline(40u, 4u, 0x1000u, 256u, 256u, 49152u);
    check(bad_lds == AqlValidationStatus::kLdsExceeds32KiBCap,
          "capture must reject LDS > 32 KiB");
    check(!exec.is_captured(), "failed capture must leave executor uncaptured");
    check(!exec.replay(), "replay on uncaptured executor must fail");

    const AqlValidationStatus bad_wave =
        exec.capture_decode_pipeline(40u, 4u, 0x1000u, 256u, 48u, 8192u);
    check(bad_wave == AqlValidationStatus::kNotWave32Aligned,
          "capture must reject non-Wave32 workgroup_size_x");
    check(!exec.is_captured(), "failed Wave32 capture must leave executor uncaptured");
}


// 7. P1: enqueue_batch_single_doorbell negative & atomicity checks.
void test_aql_batch_atomicity_and_negative_inputs() {
    uint64_t mmio = 0xDEADBEEFULL;
    AqlRingQueue<8u> ring(&mmio);

    // Null pointer / zero count is a safe no-op: must not advance queue or ring doorbell.
    const AqlEnqueueResult r_zero = ring.enqueue_batch_single_doorbell(nullptr, 0u);
    check(r_zero.ok() && ring.pending_count() == 0u &&
              ring.doorbell_ring_count() == 0u && mmio == 0xDEADBEEFULL,
          "zero-count batch must be a safe no-op without touching ring or doorbell");

    const AqlEnqueueResult r_null = ring.enqueue_batch_single_doorbell(nullptr, 2u);
    check(r_null.ok() && ring.pending_count() == 0u &&
              ring.doorbell_ring_count() == 0u && mmio == 0xDEADBEEFULL,
          "null batch must be a safe no-op without touching ring or doorbell");

    // Batch with packet[2] invalid (non-Wave32) must commit 0 packets and not ring doorbell.
    std::array<AqlKernelDispatchPacket, 4u> mixed{};
    mixed[0] = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    mixed[1] = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    mixed[2] = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 33u, 0u);  // invalid
    mixed[3] = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    const AqlEnqueueResult r_bad = ring.enqueue_batch_single_doorbell(mixed.data(), mixed.size());
    check(!r_bad.ok() && r_bad.status == AqlValidationStatus::kNotWave32Aligned,
          "batch containing invalid packet[2] must fail with kNotWave32Aligned");
    check(ring.pending_count() == 0u && ring.write_index() == 0u &&
              ring.doorbell_ring_count() == 0u && mmio == 0xDEADBEEFULL,
          "failed batch must be atomic: 0 committed and doorbell untouched");

    // Oversized batch (> ring capacity 8) must fail atomically with kQueueFull.
    std::array<AqlKernelDispatchPacket, 9u> too_big{};
    for (auto& pkt : too_big) {
        pkt = make_wave32_aql_packet(0x1000u, 0x2000u, 256u, 64u, 0u);
    }
    const AqlEnqueueResult r_ovf = ring.enqueue_batch_single_doorbell(too_big.data(), too_big.size());
    check(!r_ovf.ok() && r_ovf.status == AqlValidationStatus::kQueueFull,
          "batch larger than ring capacity must return kQueueFull");
    check(ring.pending_count() == 0u && ring.doorbell_ring_count() == 0u,
          "overflowed batch must commit 0 packets");
}

}  // namespace

int main() {
    run_test("aql_packet_layout_and_alignment", &test_aql_packet_layout_and_alignment);
    run_test("wave32_and_lds_validation", &test_wave32_and_lds_validation);
    run_test("aql_ring_wraparound_and_doorbell", &test_aql_ring_wraparound_and_doorbell);
    run_test("nemochonk_40_layer_graph_and_dynamic_params",
             &test_nemochonk_40_layer_graph_and_dynamic_params);
    run_test("qwen4_32_and_64_layer_graph_replay", &test_qwen4_32_and_64_layer_graph_replay);
    run_test("capture_rejects_invalid_hardware_config",
             &test_capture_rejects_invalid_hardware_config);
    run_test("aql_batch_atomicity_and_negative_inputs",
             &test_aql_batch_atomicity_and_negative_inputs);

    std::printf("\nSummary: %d/%d tests passed (failures=%d)\n",
                g_tests_passed, g_tests_run, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
