// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/paged_kv_defrag_compactor_test.cpp
//
// Standalone C++20 unit test suite for strata::core::PagedKvDefragCompactor
// (Wave 9 SOTA Import #1: Online Paged-KV Block Defragmentation & Compaction).

#include "strata/core/paged_kv_defrag_compactor.hpp"

#include <cassert>
#include <cmath>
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

void clear_all_test_envs() {
    set_env_var("STRATA_PAGED_KV_DEFRAG", nullptr);
    set_env_var("STRATA_HC_Q8", nullptr);
    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    set_env_var("STRATA_ZERO_SSD_PASS", nullptr);
    set_env_var("STRATA_GDN_LINEAR_ONLY", nullptr);
}

PagedKvDefragBlockDesc make_free_block(
    std::uint32_t id, PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu) {
    PagedKvDefragBlockDesc b{};
    b.physical_block_id = id;
    b.sequence_id = kPagedKvDefragInvalidSeqId;
    b.logical_block_idx = 0u;
    b.ref_count = 0u;
    b.tier = tier;
    return b;
}

PagedKvDefragBlockDesc make_live_block(
    std::uint32_t id,
    std::uint64_t seq_id,
    std::uint32_t logical_idx,
    std::uint32_t ref_count = 1u,
    PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu,
    bool pinned_in_mall = false,
    bool locked = false) {
    PagedKvDefragBlockDesc b{};
    b.physical_block_id = id;
    b.sequence_id = seq_id;
    b.logical_block_idx = logical_idx;
    b.ref_count = ref_count;
    b.tier = tier;
    b.pinned_in_mall = pinned_in_mall;
    b.locked = locked;
    b.last_access_step = 100u + id;
    return b;
}

// 1. Dynamic env toggle (default OFF, NEVER static-const cached).
void test_dynamic_env_toggle() {
    static_assert(kPagedKvDefragZeroSsdPass, "Must enforce 0-SSD PASS");
    clear_all_test_envs();

    assert(!paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");
    assert(paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "0");
    assert(!paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "  TrUe \t");
    assert(paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "false");
    assert(!paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "ON");
    assert(paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "yes");
    assert(paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "   ");
    assert(!paged_kv_defrag_enabled());

    set_env_var("STRATA_PAGED_KV_DEFRAG", "garbage");
    assert(!paged_kv_defrag_enabled());

    clear_all_test_envs();
    assert(!paged_kv_defrag_enabled());
}

// 2. Fail-closed runtime invariants (STRATA_HC_Q8, STRATA_KV_FP8, 0-SSD PASS, GDN).
void test_runtime_invariants_fail_closed() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");
    assert(paged_kv_defrag_enabled());

    PagedKvDefragConfig cfg{};
    cfg.block_bytes_override = 1024ULL * 1024ULL;
    std::vector<PagedKvDefragBlockDesc> blocks = {
        make_free_block(0),
        make_live_block(1, 10, 0),
    };

    // STRATA_HC_Q8=1 -> fail-closed
    set_env_var("STRATA_HC_Q8", "1");
    assert(!paged_kv_defrag_enabled());
    auto plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::InvariantViolated);
    set_env_var("STRATA_HC_Q8", nullptr);

    // STRATA_KV_FP8=1 -> fail-closed
    set_env_var("STRATA_KV_FP8", "true");
    assert(!paged_kv_defrag_enabled());
    plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::InvariantViolated);
    set_env_var("STRATA_KV_FP8", nullptr);

    // STRATA_ALLOW_SSD_KV_SPILL=1 -> fail-closed
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
    assert(!paged_kv_defrag_enabled());
    plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::InvariantViolated);
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);

    // STRATA_ZERO_SSD_PASS=0 -> fail-closed
    set_env_var("STRATA_ZERO_SSD_PASS", "0");
    assert(!paged_kv_defrag_enabled());
    plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::InvariantViolated);
    set_env_var("STRATA_ZERO_SSD_PASS", nullptr);

    // STRATA_GDN_LINEAR_ONLY=0 -> fail-closed
    set_env_var("STRATA_GDN_LINEAR_ONLY", "false");
    assert(!paged_kv_defrag_enabled());
    plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::InvariantViolated);
    clear_all_test_envs();
}

// 3. Reject FP8 KV dtypes and disk spill config.
void test_fp8_and_disk_spill_rejected() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    PagedKvDefragConfig cfg{};
    cfg.kv_dtype = PagedKvDefragKvDtype::Fp8E4M3;
    assert(PagedKvDefragCompactor::validate_config(cfg) ==
           PagedKvDefragStatus::UnsupportedKvDtype);

    cfg.kv_dtype = PagedKvDefragKvDtype::Fp8E5M2;
    assert(PagedKvDefragCompactor::validate_config(cfg) ==
           PagedKvDefragStatus::UnsupportedKvDtype);

    cfg.kv_dtype = PagedKvDefragKvDtype::Bf16;
    cfg.allow_disk_spill = true;
    assert(PagedKvDefragCompactor::validate_config(cfg) ==
           PagedKvDefragStatus::DiskSpillForbidden);

    clear_all_test_envs();
}

// 4. Model-agnostic block byte math (MHA/GQA/MQA/MLA/Hybrid) + overflow safety.
void test_model_agnostic_geometry_and_overflow() {
    clear_all_test_envs();

    // GQA BF16: 32 layers * 8 kv_heads * 128 head_dim * 16 tokens * 2 (K+V) * 2 bytes = 2 MiB
    PagedKvDefragConfig gqa{};
    gqa.attention_kind = PagedKvDefragAttentionKind::Gqa;
    gqa.kv_dtype = PagedKvDefragKvDtype::Bf16;
    gqa.num_layers = 32u;
    gqa.num_kv_heads = 8u;
    gqa.head_dim = 128u;
    gqa.tokens_per_block = 16u;
    std::uint64_t gqa_bytes = 0u;
    assert(PagedKvDefragCompactor::compute_block_bytes(gqa, gqa_bytes));
    assert(gqa_bytes == 2ULL * 1024ULL * 1024ULL);

    // MLA BF16: single compressed latent cache (kv_factor=1) -> exactly half of K+V
    PagedKvDefragConfig mla = gqa;
    mla.attention_kind = PagedKvDefragAttentionKind::Mla;
    std::uint64_t mla_bytes = 0u;
    assert(PagedKvDefragCompactor::compute_block_bytes(mla, mla_bytes));
    assert(mla_bytes == 1ULL * 1024ULL * 1024ULL);

    // MQA Q4_0 and Hybrid Q8_0
    PagedKvDefragConfig mqa = gqa;
    mqa.attention_kind = PagedKvDefragAttentionKind::Mqa;
    mqa.num_kv_heads = 1u;
    mqa.kv_dtype = PagedKvDefragKvDtype::Q4_0;
    std::uint64_t mqa_bytes = 0u;
    assert(PagedKvDefragCompactor::compute_block_bytes(mqa, mqa_bytes));
    assert(mqa_bytes > 0u && mqa_bytes < gqa_bytes);

    PagedKvDefragConfig hybrid = gqa;
    hybrid.attention_kind = PagedKvDefragAttentionKind::Hybrid;
    hybrid.kv_dtype = PagedKvDefragKvDtype::Q8_0;
    std::uint64_t hybrid_bytes = 0u;
    assert(PagedKvDefragCompactor::compute_block_bytes(hybrid, hybrid_bytes));
    assert(hybrid_bytes > 0u && hybrid_bytes < gqa_bytes);

    // Overflow protection
    PagedKvDefragConfig overflow_cfg{};
    overflow_cfg.num_layers = (std::numeric_limits<std::uint32_t>::max)();
    overflow_cfg.num_kv_heads = (std::numeric_limits<std::uint32_t>::max)();
    overflow_cfg.head_dim = (std::numeric_limits<std::uint32_t>::max)();
    overflow_cfg.tokens_per_block = (std::numeric_limits<std::uint32_t>::max)();
    std::uint64_t ov_bytes = 123u;
    assert(!PagedKvDefragCompactor::compute_block_bytes(overflow_cfg, ov_bytes));
}

// 5. Fragmentation analysis, hole detection, planning, and apply_plan round-trip.
void test_compaction_plan_and_apply_roundtrip() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    // Physical layout: [L0, F1, F2, L3, F4, L5, F6, L7]
    // high_water_mark = 8, internal_holes = 4 (1,2,4,6), external_frag = 4/8 = 0.5
    std::vector<PagedKvDefragBlockDesc> blocks = {
        make_live_block(0, 100, 0),
        make_free_block(1),
        make_free_block(2),
        make_live_block(3, 100, 1),
        make_free_block(4),
        make_live_block(5, 200, 0, /*ref_count=*/2u),  // Shared prefix block
        make_free_block(6),
        make_live_block(7, 200, 1),
    };

    PagedKvDefragConfig cfg{};
    cfg.gpu_target = PagedKvDefragGpuTarget::Rx7800XtGfx1101;
    cfg.block_bytes_override = 2ULL * 1024ULL * 1024ULL;  // 2 MiB per block
    cfg.max_moves_per_step = 8u;
    cfg.trigger_fragmentation_ratio = 0.20f;

    auto plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::Ok);
    assert(plan.before.live_blocks == 4u);
    assert(plan.before.free_blocks == 4u);
    assert(plan.before.shared_blocks == 1u);
    assert(plan.before.high_water_mark == 8u);
    assert(plan.before.internal_hole_blocks == 4u);
    assert(plan.holes.size() == 3u);  // [1..2], [4..4], [6..6]
    assert(plan.before.largest_free_span == 2u);
    assert(std::fabs(plan.before.external_fragmentation_ratio - 0.5f) < 1e-5f);

    // Expect 2 moves: 7 -> 1, 5 -> 2 (then next free=4 >= next live=3, done!)
    assert(plan.moves.size() == 2u);
    assert(plan.moves[0].src_block_id == 7u && plan.moves[0].dst_block_id == 1u);
    assert(!plan.moves[0].updates_shared_refs);
    assert(plan.moves[1].src_block_id == 5u && plan.moves[1].dst_block_id == 2u);
    assert(plan.moves[1].updates_shared_refs);
    assert(plan.moves[1].ref_count == 2u);
    assert(plan.total_copy_bytes == 4ULL * 1024ULL * 1024ULL);
    assert(plan.projected_after.high_water_mark == 4u);
    assert(plan.projected_after.internal_hole_blocks == 0u);
    assert(plan.projected_after.external_fragmentation_ratio == 0.0f);
    assert(plan.tail_blocks_reclaimed == 4u);

    // Apply plan and verify actual state matches projected_after
    assert(PagedKvDefragCompactor::apply_plan(plan, blocks) == PagedKvDefragStatus::Ok);

    PagedKvDefragMetrics actual{};
    std::vector<PagedKvDefragHoleSpan> actual_holes;
    assert(PagedKvDefragCompactor::analyze_tier(
               cfg, blocks, PagedKvDefragTier::PrimaryGpu, actual, actual_holes) ==
           PagedKvDefragStatus::Ok);
    assert(actual.live_blocks == 4u);
    assert(actual.high_water_mark == 4u);
    assert(actual.internal_hole_blocks == 0u);
    assert(actual.external_fragmentation_ratio == 0.0f);
    assert(actual.shared_blocks == 1u);
    assert(blocks[2].sequence_id == 200u && blocks[2].ref_count == 2u);
    assert(blocks[5].is_free() && blocks[7].is_free());

    // Subsequent compaction call should report NoCompactionNeeded
    auto next_plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(next_plan.status == PagedKvDefragStatus::NoCompactionNeeded);

    clear_all_test_envs();
}

// 6. Bounded max_moves_per_step (incremental decode-safe compaction).
void test_bounded_moves_per_step() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    // 10 blocks: even indices free (0,2,4,6,8), odd indices live (1,3,5,7,9)
    std::vector<PagedKvDefragBlockDesc> blocks;
    for (std::uint32_t i = 0; i < 10u; ++i) {
        if (i % 2u == 0u) {
            blocks.push_back(make_free_block(i));
        } else {
            blocks.push_back(make_live_block(i, 42u, i / 2u));
        }
    }

    PagedKvDefragConfig cfg{};
    cfg.block_bytes_override = 1024ULL * 1024ULL;
    cfg.max_moves_per_step = 2u;
    cfg.trigger_fragmentation_ratio = 0.10f;

    auto step1 = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(step1.status == PagedKvDefragStatus::Ok);
    assert(step1.moves.size() == 2u);
    assert(step1.bounded_by_step_limit);
    assert(PagedKvDefragCompactor::apply_plan(step1, blocks) == PagedKvDefragStatus::Ok);

    // Step 2 finishes the remaining relocation (5 -> 4)
    auto step2 = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(step2.status == PagedKvDefragStatus::Ok);
    assert(step2.moves.size() == 1u);
    assert(!step2.bounded_by_step_limit);
    assert(step2.projected_after.external_fragmentation_ratio == 0.0f);
    assert(PagedKvDefragCompactor::apply_plan(step2, blocks) == PagedKvDefragStatus::Ok);

    clear_all_test_envs();
}

// 7. MALL/L2 safe pin cap (52 MiB RX 7800 XT, 2.4 MiB RTX 3060, Dual-GPU 28 GiB) + locked/pinned skip.
void test_mall_cap_dual_gpu_and_pinned_skip() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    assert(paged_kv_defrag_vram_capacity_bytes(PagedKvDefragGpuTarget::Rx7800XtGfx1101) ==
           16ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(paged_kv_defrag_vram_capacity_bytes(PagedKvDefragGpuTarget::Rtx3060Sm86) ==
           12ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(paged_kv_defrag_vram_capacity_bytes(PagedKvDefragGpuTarget::DualGpu28GiB) ==
           28ULL * 1024ULL * 1024ULL * 1024ULL);

    assert(paged_kv_defrag_mall_safe_pin_cap(PagedKvDefragGpuTarget::DualGpu28GiB,
                                             PagedKvDefragTier::PrimaryGpu) ==
           sota_common::kRx7800XtMallSafePinBytes);
    assert(paged_kv_defrag_mall_safe_pin_cap(PagedKvDefragGpuTarget::DualGpu28GiB,
                                             PagedKvDefragTier::SecondaryGpu) ==
           sota_common::kRtx3060L2SafePinBytes);

    // Dual-GPU block table containing both PrimaryGpu and SecondaryGpu blocks with overlapping IDs.
    std::vector<PagedKvDefragBlockDesc> blocks = {
        // PrimaryGpu (RX 7800 XT)
        make_free_block(0, PagedKvDefragTier::PrimaryGpu),
        make_live_block(1, 1, 0, 1, PagedKvDefragTier::PrimaryGpu, /*pinned=*/true, /*locked=*/false),
        make_live_block(2, 1, 1, 1, PagedKvDefragTier::PrimaryGpu, /*pinned=*/false, /*locked=*/true),
        make_live_block(3, 1, 2, 1, PagedKvDefragTier::PrimaryGpu, /*pinned=*/false, /*locked=*/false),
        // SecondaryGpu (RTX 3060, L2 safe pin cap = 2457 KiB)
        make_free_block(0, PagedKvDefragTier::SecondaryGpu),
        make_free_block(1, PagedKvDefragTier::SecondaryGpu),
        make_live_block(2, 2, 0, 1, PagedKvDefragTier::SecondaryGpu),
        make_live_block(3, 2, 1, 1, PagedKvDefragTier::SecondaryGpu),
    };

    PagedKvDefragConfig cfg{};
    cfg.gpu_target = PagedKvDefragGpuTarget::DualGpu28GiB;
    cfg.block_bytes_override = 1500ULL * 1024ULL;  // 1500 KiB: fits 1 move inside 2457 KiB L2 cap, not 2!
    cfg.max_moves_per_step = 8u;
    cfg.preserve_mall_pinned_blocks = true;

    // On PrimaryGpu: block 2 is locked and block 1 is MALL-pinned, so only block 3 -> 0 moves.
    auto pri_plan = PagedKvDefragCompactor::plan_compaction(
        cfg, blocks, PagedKvDefragTier::PrimaryGpu);
    assert(pri_plan.status == PagedKvDefragStatus::Ok);
    assert(pri_plan.moves.size() == 1u);
    assert(pri_plan.moves[0].src_block_id == 3u && pri_plan.moves[0].dst_block_id == 0u);
    assert(PagedKvDefragCompactor::apply_plan(pri_plan, blocks) == PagedKvDefragStatus::Ok);

    // On SecondaryGpu: 2457 KiB L2 cap bounds copy budget to 1 move (1500 KiB <= 2457 KiB < 3000 KiB).
    auto sec_plan = PagedKvDefragCompactor::plan_compaction(
        cfg, blocks, PagedKvDefragTier::SecondaryGpu);
    assert(sec_plan.status == PagedKvDefragStatus::Ok);
    assert(sec_plan.moves.size() == 1u);
    assert(sec_plan.bounded_by_copy_budget);
    assert(sec_plan.total_copy_bytes <= sota_common::kRtx3060L2SafePinBytes);
    assert(PagedKvDefragCompactor::apply_plan(sec_plan, blocks) == PagedKvDefragStatus::Ok);

    clear_all_test_envs();
}

// 8. Finite float sanitization + invalid block map + transactional apply_plan conflict.
void test_float_sanitization_and_transactional_conflict() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    std::vector<PagedKvDefragBlockDesc> blocks = {
        make_free_block(0),
        make_live_block(1, 77, 0),
    };

    PagedKvDefragConfig cfg{};
    cfg.block_bytes_override = 512ULL * 1024ULL;
    cfg.trigger_fragmentation_ratio = std::numeric_limits<float>::quiet_NaN();
    cfg.mall_pin_budget_fraction = std::numeric_limits<float>::infinity();

    auto plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(plan.status == PagedKvDefragStatus::Ok);
    assert(std::isfinite(plan.before.external_fragmentation_ratio));
    assert(std::isfinite(plan.projected_after.external_fragmentation_ratio));

    // Mutate source block to locked before apply_plan -> must fail atomically with ApplyConflict.
    blocks[1].locked = true;
    assert(PagedKvDefragCompactor::apply_plan(plan, blocks) == PagedKvDefragStatus::ApplyConflict);
    assert(blocks[0].is_free());
    assert(blocks[1].is_live() && blocks[1].sequence_id == 77u);

    // Duplicate physical_block_id in same tier -> InvalidBlockMap.
    blocks.push_back(make_free_block(0));
    auto bad_plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(bad_plan.status == PagedKvDefragStatus::InvalidBlockMap);

    // Disabled env toggle returns Disabled cleanly.
    set_env_var("STRATA_PAGED_KV_DEFRAG", "0");
    auto disabled_plan = PagedKvDefragCompactor::plan_compaction(cfg, blocks);
    assert(disabled_plan.status == PagedKvDefragStatus::Disabled);

    clear_all_test_envs();
}

// 9. Pack 28 adversarial regressions: sota_common fallback/bounds, Q4/Q8 overflow,
//    enum validation, locked free slots, and forged/duplicate apply_plan moves.
void test_adversarial_regressions() {
    clear_all_test_envs();
    set_env_var("STRATA_PAGED_KV_DEFRAG", "1");

    // sota_common: NaN/Inf/subnormal fallback + inverted/NaN clamp bounds
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float denorm = std::numeric_limits<float>::denorm_min();
    assert(sota_common::sanitize_finite_f32(qnan, qnan) == 0.0f);
    assert(sota_common::sanitize_finite_f32(qnan, denorm) == 0.0f);
    assert(sota_common::sanitize_finite_f64(std::numeric_limits<double>::quiet_NaN(),
                                            std::numeric_limits<double>::infinity()) == 0.0);
    assert(sota_common::clamp_finite_f32(0.5f, 1.0f, 0.0f, 0.5f) == 0.5f);
    assert(sota_common::clamp_finite_f32(0.5f, qnan, 1.0f, 0.5f) == 0.0f);

    // Unvalidated enum casts (even with block_bytes_override > 0)
    PagedKvDefragConfig bad_enum{};
    bad_enum.block_bytes_override = 1024u;
    bad_enum.kv_dtype = static_cast<PagedKvDefragKvDtype>(99u);
    assert(PagedKvDefragCompactor::validate_config(bad_enum) == PagedKvDefragStatus::UnsupportedKvDtype);
    std::uint64_t tmp_bytes = 0u;
    assert(!PagedKvDefragCompactor::compute_block_bytes(bad_enum, tmp_bytes));

    bad_enum = PagedKvDefragConfig{};
    bad_enum.block_bytes_override = 1024u;
    bad_enum.attention_kind = static_cast<PagedKvDefragAttentionKind>(99u);
    assert(PagedKvDefragCompactor::validate_config(bad_enum) == PagedKvDefragStatus::InvalidConfig);

    bad_enum = PagedKvDefragConfig{};
    bad_enum.block_bytes_override = 1024u;
    bad_enum.gpu_target = static_cast<PagedKvDefragGpuTarget>(99u);
    assert(PagedKvDefragCompactor::validate_config(bad_enum) == PagedKvDefragStatus::InvalidConfig);

    // Invalid tier enum rejected
    PagedKvDefragConfig good_cfg{};
    good_cfg.block_bytes_override = 1024ULL * 1024ULL;
    std::vector<PagedKvDefragBlockDesc> simple = {make_free_block(0), make_live_block(1, 10, 0)};
    auto bad_tier_plan = PagedKvDefragCompactor::plan_compaction(
        good_cfg, simple, static_cast<PagedKvDefragTier>(99u));
    assert(bad_tier_plan.status == PagedKvDefragStatus::InvalidConfig);

    // Q8_0 / Q4_0 near-UINT64_MAX elems overflow check (MLA kv_factor=1)
    PagedKvDefragConfig huge_q8{};
    huge_q8.attention_kind = PagedKvDefragAttentionKind::Mla;
    huge_q8.kv_dtype = PagedKvDefragKvDtype::Q8_0;
    huge_q8.num_layers = 4294967295u;
    huge_q8.num_kv_heads = 4294967295u;
    huge_q8.head_dim = 1u;
    huge_q8.tokens_per_block = 1u;  // elems = (2^32-1)^2 = UINT64_MAX - 2^33 + 2; +extra overflows
    assert(!PagedKvDefragCompactor::compute_block_bytes(huge_q8, tmp_bytes));

    // Locked free destination slot must be skipped by plan_compaction and rejected by apply_plan
    std::vector<PagedKvDefragBlockDesc> locked_free = {
        make_free_block(0),
        make_live_block(1, 10, 0),
    };
    locked_free[0].locked = true;
    auto skip_locked = PagedKvDefragCompactor::plan_compaction(good_cfg, locked_free);
    assert(skip_locked.status == PagedKvDefragStatus::NoCompactionNeeded);

    // Forged apply_plan with duplicate src or dst must fail atomically with ApplyConflict
    std::vector<PagedKvDefragBlockDesc> forge_blocks = {
        make_free_block(0),
        make_free_block(1),
        make_live_block(2, 50, 0, /*ref_count=*/2u),
        make_live_block(3, 50, 1, /*ref_count=*/1u),
    };
    auto valid_plan = PagedKvDefragCompactor::plan_compaction(good_cfg, forge_blocks);
    assert(valid_plan.status == PagedKvDefragStatus::Ok);
    assert(valid_plan.moves.size() == 2u);

    auto dup_src = valid_plan;
    dup_src.moves[1].src_block_id = dup_src.moves[0].src_block_id;
    dup_src.moves[1].sequence_id = dup_src.moves[0].sequence_id;
    dup_src.moves[1].logical_block_idx = dup_src.moves[0].logical_block_idx;
    dup_src.moves[1].ref_count = dup_src.moves[0].ref_count;
    assert(PagedKvDefragCompactor::apply_plan(dup_src, forge_blocks) == PagedKvDefragStatus::ApplyConflict);
    assert(forge_blocks[0].is_free() && forge_blocks[2].is_live());

    auto dup_dst = valid_plan;
    dup_dst.moves[1].dst_block_id = dup_dst.moves[0].dst_block_id;
    assert(PagedKvDefragCompactor::apply_plan(dup_dst, forge_blocks) == PagedKvDefragStatus::ApplyConflict);
    assert(forge_blocks[0].is_free() && forge_blocks[3].is_live());

    // ref_count mismatch conflict
    auto ref_mismatch = valid_plan;
    ref_mismatch.moves[1].ref_count = 99u;
    assert(PagedKvDefragCompactor::apply_plan(ref_mismatch, forge_blocks) == PagedKvDefragStatus::ApplyConflict);

    // dst locked conflict
    forge_blocks[0].locked = true;
    assert(PagedKvDefragCompactor::apply_plan(valid_plan, forge_blocks) == PagedKvDefragStatus::ApplyConflict);
    forge_blocks[0].locked = false;

    clear_all_test_envs();
}

}  // namespace

int main() {
    RUN_TEST(test_dynamic_env_toggle);
    RUN_TEST(test_runtime_invariants_fail_closed);
    RUN_TEST(test_fp8_and_disk_spill_rejected);
    RUN_TEST(test_model_agnostic_geometry_and_overflow);
    RUN_TEST(test_compaction_plan_and_apply_roundtrip);
    RUN_TEST(test_bounded_moves_per_step);
    RUN_TEST(test_mall_cap_dual_gpu_and_pinned_skip);
    RUN_TEST(test_float_sanitization_and_transactional_conflict);
    RUN_TEST(test_adversarial_regressions);
    std::cout << "ALL " << g_tests_passed << " TESTS PASSED\n";
    return 0;
}
