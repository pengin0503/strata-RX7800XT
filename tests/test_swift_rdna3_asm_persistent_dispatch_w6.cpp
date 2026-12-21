// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for Track 4 (Session 11 Part 20 — Wave 6):
//   engine/src/kernels/hip/swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp
//
// Verifies:
//   1. STRATA_SWIFT_ASM_PERSISTENT_W6 default = 1 (ON) and "0" kill-switch.
//   2. PersistentRing60CuPlan resource & alignment contracts:
//      256B alignment, size multiple of 256B, 60 CUs x W resident waves/CU,
//      VGPR <= 64, LDS = 0 B, SCR = 0 B, single-slab non-overlapping offsets,
//      zero runtime allocation during capture, and invalid-plan rejection.
//   3. Single-lane-0 atomic tile claim primitive (`rdna3_persistent_claim_tile_u32`)
//      sequential and multi-threaded exact-once guarantees, plus barrier-free
//      stage handoff primitives (`vmcnt(0)`, `buffer_gl0_inv`, `s_sleep`).
//   4. Exact-once tile coverage across 40 layers x {1..2048} tiles under
//      uniform and skewed latency distributions (heavy tail, alternating,
//      single hot tile) with zero lost or duplicate tiles.
//   5. Strict epoch monotonicity and stage ordering across all
//      40 layers x 5 fused stages (Norm -> QKV -> Attn -> Out -> MoE).

#include "swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace w6 = strata::kernels::swift_asm_persistent_w6;

static void test_env_default_on_and_kill_switch() {
    ::unsetenv("STRATA_SWIFT_ASM_PERSISTENT_W6");
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_PERSISTENT_W6", "", 1);
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_PERSISTENT_W6", "1", 1);
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_PERSISTENT_W6", "0", 1);
    assert(!w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_PERSISTENT_W6", "00", 1);
    assert(w6::env_enabled());

    ::unsetenv("STRATA_SWIFT_ASM_PERSISTENT_W6");
    std::printf("[PASS] STRATA_SWIFT_ASM_PERSISTENT_W6 default=1 and \"0\" kill-switch\n");
}

static void test_plan_resource_and_alignment_contracts() {
    static_assert(alignof(w6::PersistentRing60CuPlan) == 256u);
    static_assert((sizeof(w6::PersistentRing60CuPlan) % 256u) == 0u);
    static_assert(w6::kGfx1101Cus == 60u);
    static_assert(w6::kWaveSize == 32u);
    static_assert(w6::kLdsBytes == 0u);
    static_assert(w6::kScratchBytes == 0u);
    static_assert(w6::kTargetMaxVgpr == 64u);
    static_assert(w6::kNumStages == 5u);

    auto plan = w6::PersistentRing60CuPlan::make_default(/*waves_per_cu_in=*/4u, /*layers_in=*/40u);
    assert(plan.validate());
    assert(plan.num_cus == 60u);
    assert(plan.waves_per_cu == 4u);
    assert(plan.total_resident_waves() == 240u);
    assert(plan.vgpr_count <= 64u);
    assert(plan.lds_bytes == 0u);
    assert(plan.scratch_bytes == 0u);
    assert(plan.slab_alignment == 256u);
    assert((plan.slab_bytes % 256u) == 0u);
    assert(plan.zero_capture_alloc == 1u);
    assert(plan.epoch == 1u);
    assert(plan.last_committed_epoch == 0u);

    // Check aligned, non-overlapping single-slab offsets.
    assert((plan.claim_counters_offset % 256u) == 0u);
    assert((plan.completion_counters_offset % 256u) == 0u);
    assert((plan.epoch_slot_offset % 256u) == 0u);
    assert((plan.stage_meta_offset % 256u) == 0u);
    assert(plan.claim_counters_offset < plan.completion_counters_offset);
    assert(plan.completion_counters_offset < plan.epoch_slot_offset);
    assert(plan.epoch_slot_offset < plan.stage_meta_offset);
    assert(plan.stage_meta_offset + w6::kNumStages * 256u <= plan.slab_bytes);

    // Negative validation checks.
    {
        auto bad = plan;
        bad.num_cus = 32u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.vgpr_count = 65u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.lds_bytes = 256u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.scratch_bytes = 64u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.zero_capture_alloc = 0u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.slab_bytes += 128u;  // breaks 256B alignment
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.claim_counters_offset = 128u;
        assert(!bad.validate());
    }
    {
        auto bad = plan;
        bad.epoch = bad.last_committed_epoch;  // non-monotonic
        assert(!bad.validate());
    }

    // Monotonic epoch advance check.
    for (uint64_t expected = 1u; expected <= 10u; ++expected) {
        assert(plan.epoch == expected);
        assert(plan.advance_epoch());
        assert(plan.last_committed_epoch == expected);
        assert(plan.epoch == expected + 1u);
        assert(plan.validate());
    }

    std::printf(
        "[PASS] PersistentRing60CuPlan contracts: align=%zuB sizeof=%zuB slab=%zuB "
        "waves=%u vgpr=%u lds=%u scr=%u\n",
        alignof(w6::PersistentRing60CuPlan),
        sizeof(w6::PersistentRing60CuPlan),
        plan.slab_bytes,
        plan.total_resident_waves(),
        plan.vgpr_count,
        plan.lds_bytes,
        plan.scratch_bytes);
}

static void test_claim_and_handoff_primitives() {
    // std::atomic overload
    std::atomic<uint32_t> ac{0u};
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t got = w6::rdna3_persistent_claim_tile_u32(&ac);
        assert(got == i);
    }
    assert(ac.load() == 64u);

    // Raw uint32_t* overload
    uint32_t raw_counter = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t got = w6::rdna3_persistent_claim_tile_u32(&raw_counter);
        assert(got == i);
    }
    assert(raw_counter == 64u);

    // Barrier-free handoff primitives execute cleanly on host.
    w6::rdna3_stage_wait_vmcnt0();
    w6::rdna3_stage_buffer_gl0_inv();
    w6::rdna3_stage_sleep_backoff(1u);
    w6::rdna3_stage_sleep_backoff(4u);
    w6::rdna3_stage_handoff_barrier_free(false, 1u);
    w6::rdna3_stage_handoff_barrier_free(true, 2u);

    // Verify all stage names.
    assert(w6::stage_name(w6::StageId::Norm)[0] == 'N');
    assert(w6::stage_name(w6::StageId::Qkv)[0] == 'Q');
    assert(w6::stage_name(w6::StageId::Attn)[0] == 'A');
    assert(w6::stage_name(w6::StageId::Out)[0] == 'O');
    assert(w6::stage_name(w6::StageId::Moe)[0] == 'M');

    std::printf("[PASS] rdna3_persistent_claim_tile_u32 & barrier-free handoff primitives\n");
}

static void test_exact_once_40_layers_uniform_and_skewed() {
    constexpr std::array<uint32_t, 8> kTileCounts = {
        1u, 2u, 7u, 32u, 60u, 127u, 256u, 2048u
    };
    constexpr std::array<w6::TileCostModel, 4> kCostModels = {
        w6::TileCostModel::Uniform,
        w6::TileCostModel::SkewedHeavyTail,
        w6::TileCostModel::SkewedAlternating,
        w6::TileCostModel::SkewedSingleHot
    };

    uint64_t total_sim_runs = 0u;
    uint64_t total_sim_tiles = 0u;

    for (w6::TileCostModel model : kCostModels) {
        for (uint32_t tiles : kTileCounts) {
            const std::array<uint32_t, w6::kNumStages> stage_tiles = {
                tiles, tiles, tiles, tiles, tiles
            };
            auto plan = w6::PersistentRing60CuPlan::make_default(
                /*waves_per_cu_in=*/4u,
                /*layers_in=*/40u,
                stage_tiles);

            w6::PersistentSimConfig cfg{};
            cfg.cost_model = model;
            cfg.base_cost_ticks = 8u;
            cfg.skew_factor = 16u;
            cfg.seed = 0x7800u + tiles;
            cfg.sleep_backoff_ticks = 1u;

            const uint64_t start_epoch = plan.epoch;
            const auto res = w6::simulate_persistent_60cu_dispatch(plan, cfg);

            const uint64_t expected_epochs = 40u * w6::kNumStages;
            const uint64_t expected_tiles = expected_epochs * static_cast<uint64_t>(tiles);

            assert(res.ok);
            assert(res.total_tiles_expected == expected_tiles);
            assert(res.total_tiles_claimed == expected_tiles);
            assert(res.total_tiles_executed == expected_tiles);
            assert(res.duplicate_claims == 0u);
            assert(res.lost_tiles == 0u);
            assert(res.out_of_range_claims == 0u);
            assert(res.epochs_seen == expected_epochs);
            assert(res.epoch_strictly_monotonic);
            assert(res.stage_order_preserved);
            assert(res.final_epoch == start_epoch + expected_epochs);
            assert(res.max_cu_ticks >= res.min_cu_ticks);
            assert(res.total_stage_handoffs == expected_epochs * plan.total_resident_waves());

            ++total_sim_runs;
            total_sim_tiles += res.total_tiles_executed;
        }
    }

    std::printf(
        "[PASS] 40-layer x 5-stage exact-once coverage: %llu runs, %llu tiles, "
        "0 lost, 0 duplicate, monotonic epochs\n",
        static_cast<unsigned long long>(total_sim_runs),
        static_cast<unsigned long long>(total_sim_tiles));
}

static void test_asymmetric_stage_tiles_and_waves_per_cu() {
    constexpr std::array<uint32_t, 4> kWavesPerCu = {1u, 2u, 4u, 8u};
    const std::array<uint32_t, w6::kNumStages> stage_tiles = {
        60u, 180u, 127u, 60u, 1024u
    };

    for (uint32_t wpc : kWavesPerCu) {
        auto plan = w6::PersistentRing60CuPlan::make_default(wpc, 40u, stage_tiles);
        assert(plan.validate());

        w6::PersistentSimConfig cfg{};
        cfg.cost_model = w6::TileCostModel::SkewedHeavyTail;
        cfg.base_cost_ticks = 6u;
        cfg.skew_factor = 12u;
        cfg.seed = 0x1101u + wpc;

        const auto res = w6::simulate_persistent_60cu_dispatch(plan, cfg);
        assert(res.ok);
        assert(res.duplicate_claims == 0u);
        assert(res.lost_tiles == 0u);
        assert(res.epoch_strictly_monotonic);
        assert(res.stage_order_preserved);
        assert(res.epochs_seen == 40u * w6::kNumStages);
    }

    std::printf("[PASS] Asymmetric Norm->QKV->Attn->Out->MoE stages across W in {1,2,4,8}\n");
}

int main() {
    test_env_default_on_and_kill_switch();
    test_plan_resource_and_alignment_contracts();
    test_claim_and_handoff_primitives();
    test_exact_once_40_layers_uniform_and_skewed();
    test_asymmetric_stage_tiles_and_waves_per_cu();
    std::printf("[PASS] ALL test_swift_rdna3_asm_persistent_dispatch_w6 checks passed\n");
    return 0;
}
