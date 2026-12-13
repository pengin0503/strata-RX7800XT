// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/zerocopy_tree_shadow_verify_test.cpp
//
// Standalone C++20 unit tests for Pack 25 Lane 7 (Original Novel Hybrid #16):
// ZeroCopy-Tree-ShadowVerify Co-Scheduler
// (Bitmask-Tree Verification + CoW-KV Rollback + Zen 5 Shadow-Expert Prefetch Overlap).

// Include sibling strata::core headers alongside zerocopy_tree_shadow_verify.hpp
// to verify zero ODR or symbol collisions at compile time.
#include "strata/core/parallel_tree_verify_planner.hpp"
#include "strata/core/spec_kv_cow_rollback.hpp"
#include "strata/core/zen5_mall_shadow_cache.hpp"
#include "strata/core/zerocopy_tree_shadow_verify.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace {

int g_tests_passed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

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

void clear_test_envs() {
    using namespace strata::core;
    set_env_var(kZeroCopyTreeShadowEnvVar, nullptr);
    set_env_var(kZeroCopyTreeShadowKvFp8EnvVar, nullptr);
    set_env_var(kZeroCopyTreeShadowHcQ8EnvVar, nullptr);
    set_env_var(kZeroCopyTreeShadowAllowSsdSpillEnvVar, nullptr);
    set_env_var(kZeroCopyTreeShadowZeroSsdPassEnvVar, nullptr);
}

std::vector<strata::core::ZeroCopyTreeShadowDraftNode> make_sample_branching_tree() {
    using namespace strata::core;
    // Tree structure (7 nodes):
    //   0 (root) -> children 1, 2
    //   1 -> children 3, 4 (4 rejected)
    //   2 -> child 5 -> child 6
    // Branch A: 0 -> 1 -> 3 (len 3, accepted, score 0.95+0.80+0.70 = 2.45)
    // Branch B: 0 -> 1 -> 4 (len 3, 4 rejected)
    // Branch C: 0 -> 2 -> 5 -> 6 (len 4, all accepted, score 0.95+0.85+0.90+0.88 = 3.58)
    std::vector<ZeroCopyTreeShadowDraftNode> nodes(7);
    nodes[0] = {-1, 100, 0.95, 0.90, 0.1, true, true};
    nodes[1] = {0, 101, 0.80, 0.80, 0.1, true, true};
    nodes[2] = {0, 102, 0.85, 0.80, 0.1, true, true};
    nodes[3] = {1, 103, 0.70, 0.70, 0.1, true, true};
    nodes[4] = {1, 104, 0.60, 0.70, 0.1, true, false};
    nodes[5] = {2, 105, 0.90, 0.85, 0.1, true, true};
    nodes[6] = {5, 106, 0.88, 0.85, 0.1, true, true};
    return nodes;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    clear_test_envs();

    // Default OFF when unset.
    CHECK(!zerocopy_tree_shadow_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kZeroCopyTreeShadowEnvVar, "1");
    CHECK(zerocopy_tree_shadow_enabled());

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kZeroCopyTreeShadowEnvVar, "0");
    CHECK(!zerocopy_tree_shadow_enabled());
    set_env_var(kZeroCopyTreeShadowEnvVar, "true");
    CHECK(!zerocopy_tree_shadow_enabled());
    set_env_var(kZeroCopyTreeShadowEnvVar, "yes");
    CHECK(!zerocopy_tree_shadow_enabled());
    set_env_var(kZeroCopyTreeShadowEnvVar, "");
    CHECK(!zerocopy_tree_shadow_enabled());

    // Re-enable dynamically.
    set_env_var(kZeroCopyTreeShadowEnvVar, "1");
    CHECK(zerocopy_tree_shadow_enabled());

    // Verify *_if_enabled API respects live toggle with zero side effects when OFF.
    ZeroCopyTreeShadowConfig cfg{};
    cfg.total_kv_slots = 128u;
    cfg.initial_committed_slots = 16u;
    ZeroCopyTreeShadowCoScheduler sched(cfg);
    CHECK(sched.is_initialized());

    ZeroCopyTreeShadowStepInput input{};
    input.draft_nodes = make_sample_branching_tree();

    set_env_var(kZeroCopyTreeShadowEnvVar, "0");
    const auto off_rep = sched.schedule_verification_step_if_enabled(input);
    CHECK(off_rep.status == ZeroCopyTreeShadowStatus::FeatureDisabled);
    CHECK(off_rep.zero_ssd_pass);
    CHECK(off_rep.kv_bytes_copied == 0ULL);
    CHECK(off_rep.ssd_io_bytes == 0ULL);
    CHECK(sched.committed_kv_slot_count() == 16u);
    CHECK(sched.free_kv_slot_count() == 112u);

    set_env_var(kZeroCopyTreeShadowEnvVar, "1");
    const auto on_rep = sched.schedule_verification_step_if_enabled(input);
    CHECK(on_rep.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(on_rep.commit_plan.accepted_len == 4u);
    CHECK(sched.committed_kv_slot_count() == 20u);
    CHECK(sched.free_kv_slot_count() == 108u);

    clear_test_envs();
    ++g_tests_passed;
}

void test_policy_guards_kv_fp8_hc_q8_and_zero_ssd() {
    using namespace strata::core;
    clear_test_envs();

    CHECK(kZeroCopyTreeShadowZeroSsdPass);
    CHECK(zerocopy_tree_shadow_policy_guards_ok());

    ZeroCopyTreeShadowCoScheduler sched{};
    ZeroCopyTreeShadowStepInput input{};
    input.draft_nodes = make_sample_branching_tree();

    // STRATA_KV_FP8=1 must be rejected.
    set_env_var(kZeroCopyTreeShadowKvFp8EnvVar, "1");
    CHECK(!zerocopy_tree_shadow_kv_fp8_forbidden_ok());
    CHECK(!zerocopy_tree_shadow_policy_guards_ok());
    const auto fp8_rep = sched.schedule_verification_step(input);
    CHECK(fp8_rep.status == ZeroCopyTreeShadowStatus::ForbiddenKvFp8);
    CHECK(!fp8_rep.kv_fp8_disabled);
    CHECK(fp8_rep.zero_ssd_pass);
    CHECK(sched.committed_kv_slot_count() == 0u);
    set_env_var(kZeroCopyTreeShadowKvFp8EnvVar, "0");
    CHECK(zerocopy_tree_shadow_kv_fp8_forbidden_ok());

    // STRATA_HC_Q8=1 must be rejected.
    set_env_var(kZeroCopyTreeShadowHcQ8EnvVar, "1");
    CHECK(!zerocopy_tree_shadow_hc_q8_forbidden_ok());
    CHECK(!zerocopy_tree_shadow_policy_guards_ok());
    const auto hc_rep = sched.schedule_verification_step(input);
    CHECK(hc_rep.status == ZeroCopyTreeShadowStatus::ForbiddenHcQ8);
    CHECK(!hc_rep.hc_q8_disabled);
    CHECK(hc_rep.zero_ssd_pass);
    CHECK(sched.committed_kv_slot_count() == 0u);
    set_env_var(kZeroCopyTreeShadowHcQ8EnvVar, "0");
    CHECK(zerocopy_tree_shadow_policy_guards_ok());

    // allow_ssd_spill=true in config must be rejected (0-SSD PASS).
    ZeroCopyTreeShadowConfig bad_ssd_cfg{};
    bad_ssd_cfg.allow_ssd_spill = true;
    ZeroCopyTreeShadowCoScheduler bad_ssd_sched(bad_ssd_cfg);
    CHECK(bad_ssd_sched.init_status() == ZeroCopyTreeShadowStatus::ForbiddenSsdSpill);
    const auto ssd_rep = bad_ssd_sched.schedule_verification_step(input);
    CHECK(ssd_rep.status == ZeroCopyTreeShadowStatus::ForbiddenSsdSpill);
    CHECK(ssd_rep.ssd_io_bytes == 0ULL);

    // Unmirrored (SSD-backed) expert candidates must be rejected with ssd_io_bytes == 0.
    ZeroCopyTreeShadowExpertCandidate ssd_expert{};
    ssd_expert.expert_id = 99u;
    ssd_expert.layer_id = 3u;
    ssd_expert.raw_size_bytes = 2ULL << 20;
    ssd_expert.predicted_routing_prob = 0.99;
    ssd_expert.already_gpu_resident = false;
    ssd_expert.mirrored_in_zen5_ddr5 = false;  // Would require SSD paging!
    input.next_step_experts.push_back(ssd_expert);

    const auto ok_rep = sched.schedule_verification_step(input);
    CHECK(ok_rep.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(ok_rep.zero_ssd_pass);
    CHECK(ok_rep.ssd_io_bytes == 0ULL);
    CHECK(ok_rep.prefetch_plan.ssd_spill_rejected_count == 1u);
    CHECK(ok_rep.prefetch_plan.scheduled_expert_count == 0u);

    clear_test_envs();
    ++g_tests_passed;
}

void test_bitmask_tree_compiler_and_validation() {
    using namespace strata::core;

    ZeroCopyTreeShadowCompiledTree compiled{};

    // Empty tree.
    CHECK(zerocopy_tree_shadow_compile_tree({}, compiled) == ZeroCopyTreeShadowStatus::EmptyTree);

    // >64 nodes.
    std::vector<ZeroCopyTreeShadowDraftNode> too_big(65);
    too_big[0].parent_index = -1;
    for (std::size_t i = 1; i < 65; ++i) {
        too_big[i].parent_index = static_cast<std::int32_t>(i - 1);
    }
    CHECK(zerocopy_tree_shadow_compile_tree(too_big, compiled) ==
          ZeroCopyTreeShadowStatus::TreeExceeds64Nodes);

    // Exact 64-node tree.
    std::vector<ZeroCopyTreeShadowDraftNode> full64(64);
    full64[0].parent_index = -1;
    for (std::size_t i = 1; i < 64; ++i) {
        full64[i].parent_index = static_cast<std::int32_t>((i - 1) / 2);  // binary heap tree
    }
    CHECK(zerocopy_tree_shadow_compile_tree(full64, compiled) == ZeroCopyTreeShadowStatus::Ok);
    CHECK(compiled.node_count == 64u);
    CHECK(compiled.valid_node_mask == ~0ULL);
    CHECK(compiled.root_index == 0u);
    CHECK(compiled.descendant_masks[0] == ~0ULL);
    CHECK(compiled.ancestor_masks[0] == 1ULL);
    CHECK(compiled.bfs_order.size() == 64u);

    // Invalid parent out-of-bounds.
    std::vector<ZeroCopyTreeShadowDraftNode> bad_parent(2);
    bad_parent[0].parent_index = -1;
    bad_parent[1].parent_index = 5;
    CHECK(zerocopy_tree_shadow_compile_tree(bad_parent, compiled) ==
          ZeroCopyTreeShadowStatus::InvalidParent);

    // Multiple roots.
    std::vector<ZeroCopyTreeShadowDraftNode> two_roots(2);
    two_roots[0].parent_index = -1;
    two_roots[1].parent_index = -1;
    CHECK(zerocopy_tree_shadow_compile_tree(two_roots, compiled) ==
          ZeroCopyTreeShadowStatus::InvalidTreeStructure);

    // Self-loop.
    std::vector<ZeroCopyTreeShadowDraftNode> self_loop(2);
    self_loop[0].parent_index = -1;
    self_loop[1].parent_index = 1;
    CHECK(zerocopy_tree_shadow_compile_tree(self_loop, compiled) ==
          ZeroCopyTreeShadowStatus::CycleDetected);

    // Disconnected 2-node cycle + valid root.
    std::vector<ZeroCopyTreeShadowDraftNode> cycle(3);
    cycle[0].parent_index = -1;
    cycle[1].parent_index = 2;
    cycle[2].parent_index = 1;
    CHECK(zerocopy_tree_shadow_compile_tree(cycle, compiled) ==
          ZeroCopyTreeShadowStatus::CycleDetected);

    // Non-topological ordering: root at index 2.
    std::vector<ZeroCopyTreeShadowDraftNode> non_topo(4);
    non_topo[0].parent_index = 2;  // child of root
    non_topo[1].parent_index = 0;  // grandchild
    non_topo[2].parent_index = -1; // root
    non_topo[3].parent_index = 2;  // child of root
    CHECK(zerocopy_tree_shadow_compile_tree(non_topo, compiled) == ZeroCopyTreeShadowStatus::Ok);
    CHECK(compiled.root_index == 2u);
    CHECK(compiled.depths[2] == 0u);
    CHECK(compiled.depths[0] == 1u);
    CHECK(compiled.depths[3] == 1u);
    CHECK(compiled.depths[1] == 2u);
    CHECK(compiled.rope_offsets[1] == 2u);
    CHECK(compiled.ancestor_masks[1] == ((1ULL << 2) | (1ULL << 0) | (1ULL << 1)));
    CHECK(compiled.descendant_masks[2] == 0b1111ULL);

    ++g_tests_passed;
}

void test_commit_plan_greedy_stochastic_and_tie_breaking() {
    using namespace strata::core;
    clear_test_envs();

    ZeroCopyTreeShadowConfig cfg{};
    cfg.total_kv_slots = 256u;
    ZeroCopyTreeShadowCoScheduler sched(cfg);

    // 1. Greedy longest branch with deterministic tie-breaking.
    // Two equal-depth branches: 0->1->3 (score 0.9+0.5+0.5=1.9) vs 0->2->4 (score 0.9+0.8+0.7=2.4)
    ZeroCopyTreeShadowStepInput tie_in{};
    tie_in.draft_nodes = {
        {-1, 10, 0.9, 0.9, 0.0, true, true},
        {0, 11, 0.5, 0.5, 0.0, true, true},
        {0, 12, 0.8, 0.8, 0.0, true, true},
        {1, 13, 0.5, 0.5, 0.0, true, true},
        {2, 14, 0.7, 0.7, 0.0, true, true},
    };
    const auto rep1 = sched.schedule_verification_step(tie_in);
    CHECK(rep1.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(rep1.commit_plan.accepted_len == 3u);
    CHECK(rep1.commit_plan.accepted_branch_mask == ((1ULL << 0) | (1ULL << 2) | (1ULL << 4)));
    CHECK(rep1.commit_plan.rejected_node_mask == ((1ULL << 1) | (1ULL << 3)));
    CHECK((rep1.commit_plan.accepted_branch_mask & rep1.commit_plan.rejected_node_mask) == 0ULL);
    CHECK((rep1.commit_plan.accepted_branch_mask | rep1.commit_plan.rejected_node_mask) ==
          rep1.commit_plan.valid_node_mask);
    CHECK(rep1.commit_plan.accepted_path_nodes.size() == 3u);
    CHECK(rep1.commit_plan.accepted_path_nodes[0] == 0u);
    CHECK(rep1.commit_plan.accepted_path_nodes[1] == 2u);
    CHECK(rep1.commit_plan.accepted_path_nodes[2] == 4u);

    // 2. Stochastic rejection sampling: u < min(1, p/q).
    ZeroCopyTreeShadowStepInput stoch_in{};
    stoch_in.draft_nodes = {
        {-1, 20, 0.8, 0.8, 0.50, false, false},  // p/q = 1.0 -> u=0.5 < 1.0 (accept)
        {0, 21, 0.2, 0.8, 0.30, false, false},   // p/q = 0.25 -> u=0.3 >= 0.25 (reject)
        {1, 22, 0.9, 0.9, 0.01, false, false},   // child of rejected node -> must reject!
        {0, 23, 0.6, 0.8, 0.70, false, false},   // p/q = 0.75 -> u=0.7 < 0.75 (accept)
    };
    const auto rep2 = sched.schedule_verification_step(stoch_in);
    CHECK(rep2.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(rep2.commit_plan.accepted_len == 2u);
    CHECK(rep2.commit_plan.accepted_branch_mask == ((1ULL << 0) | (1ULL << 3)));
    CHECK(rep2.commit_plan.rejected_node_mask == ((1ULL << 1) | (1ULL << 2)));

    // 3. Full-tree rejection (root rejected -> 0 accepted, all reclaimed, 0 leaks).
    ZeroCopyTreeShadowStepInput reject_all{};
    reject_all.draft_nodes = {
        {-1, 30, 0.1, 0.9, 0.5, true, false},
        {0, 31, 0.9, 0.9, 0.1, true, true},
        {1, 32, 0.9, 0.9, 0.1, true, true},
    };
    const std::uint32_t committed_before = sched.committed_kv_slot_count();
    const auto rep3 = sched.schedule_verification_step(reject_all);
    CHECK(rep3.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(rep3.commit_plan.accepted_len == 0u);
    CHECK(rep3.commit_plan.accepted_branch_mask == 0ULL);
    CHECK(rep3.commit_plan.rejected_count == 3u);
    CHECK(rep3.kv_accounting.committed_slots_after == committed_before);
    CHECK(rep3.kv_accounting.rejected_slots_reclaimed == 3u);
    CHECK(rep3.kv_accounting.kv_bytes_copied == 0ULL);
    CHECK(rep3.kv_accounting.leaked_slots == 0u);
    CHECK(rep3.kv_accounting.slot_conservation_ok);

    ++g_tests_passed;
}

void test_cow_kv_slot_conservation_and_oom_safety() {
    using namespace strata::core;
    clear_test_envs();

    ZeroCopyTreeShadowConfig cfg{};
    cfg.total_kv_slots = 32u;
    cfg.initial_committed_slots = 10u;
    ZeroCopyTreeShadowCoScheduler sched(cfg);
    CHECK(sched.is_initialized());
    CHECK(sched.check_slot_conservation());

    // Run 4 verification steps with 7-node tree (accepts 4, reclaims 3 per step).
    ZeroCopyTreeShadowStepInput in{};
    in.draft_nodes = make_sample_branching_tree();

    for (int step = 0; step < 4; ++step) {
        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.kv_bytes_copied == 0ULL);
        CHECK(rep.kv_accounting.kv_bytes_copied == 0ULL);
        CHECK(rep.kv_accounting.accepted_slots_promoted == 4u);
        CHECK(rep.kv_accounting.rejected_slots_reclaimed == 3u);
        CHECK(rep.kv_accounting.leaked_slots == 0u);
        CHECK(rep.kv_accounting.slot_conservation_ok);
        CHECK(sched.check_slot_conservation());
    }

    // After 4 steps: committed = 10 + 16 = 26, free = 6.
    CHECK(sched.committed_kv_slot_count() == 26u);
    CHECK(sched.free_kv_slot_count() == 6u);

    // Next 7-node tree requires 7 free slots -> transactional OutOfKvSlots, 0 leaks!
    const auto oom_rep = sched.schedule_verification_step(in);
    CHECK(oom_rep.status == ZeroCopyTreeShadowStatus::OutOfKvSlots);
    CHECK(sched.committed_kv_slot_count() == 26u);
    CHECK(sched.free_kv_slot_count() == 6u);
    CHECK(sched.check_slot_conservation());

    // Verify all committed slots are strictly unique physical IDs.
    std::unordered_set<std::uint32_t> unique_committed(
        sched.committed_slots().begin(), sched.committed_slots().end());
    CHECK(unique_committed.size() == sched.committed_kv_slot_count());

    // Two-phase begin/abort + double-abort safety.
    CHECK(sched.begin_speculative_tree(6u) == ZeroCopyTreeShadowStatus::Ok);
    CHECK(sched.has_active_tree());
    CHECK(sched.active_speculative_slot_count() == 6u);
    CHECK(sched.free_kv_slot_count() == 0u);
    CHECK(sched.check_slot_conservation());
    // Active tree conflict guard.
    CHECK(sched.begin_speculative_tree(1u) == ZeroCopyTreeShadowStatus::ActiveTreeConflict);
    // Abort restores all 6 slots with 0 leaks.
    CHECK(sched.abort_speculative_tree() == ZeroCopyTreeShadowStatus::Ok);
    CHECK(!sched.has_active_tree());
    CHECK(sched.free_kv_slot_count() == 6u);
    CHECK(sched.check_slot_conservation());
    // Double-abort returns NoActiveTree without corrupting state.
    CHECK(sched.abort_speculative_tree() == ZeroCopyTreeShadowStatus::NoActiveTree);
    CHECK(sched.check_slot_conservation());

    // Lifetime stats verify 0 KV bytes copied across all steps.
    CHECK(sched.lifetime_stats().steps_executed == 4ULL);
    CHECK(sched.lifetime_stats().total_tokens_accepted == 16ULL);
    CHECK(sched.lifetime_stats().total_slots_reclaimed == 12ULL);
    CHECK(sched.lifetime_stats().total_kv_bytes_copied == 0ULL);

    ++g_tests_passed;
}

void test_wave32_warp32_and_pin_caps_52mib_and_2p4mib() {
    using namespace strata::core;
    clear_test_envs();

    // --- 1. RX 7800 XT (gfx1101, Wave32, 52 MiB MALL pin cap) ---
    {
        ZeroCopyTreeShadowConfig cfg{};
        cfg.hw = ZeroCopyTreeShadowHardwareProfile::rx7800xt_gfx1101();
        cfg.allow_vram_unpinned_overflow = true;
        cfg.max_prefetch_bytes_per_step = 128ULL << 20;
        CHECK(cfg.hw.lane_width == 32u);
        CHECK(cfg.hw.fast_cache_pin_cap_bytes == (52ULL << 20));

        ZeroCopyTreeShadowCoScheduler sched(cfg);
        CHECK(sched.is_initialized());

        ZeroCopyTreeShadowStepInput in{};
        // 40-node tree -> 64 padded tokens (2 Wave32 waves, 62.5% lane utilization).
        in.draft_nodes.resize(40u);
        in.draft_nodes[0] = {-1, 0, 0.9, 0.9, 0.0, true, true};
        for (std::size_t i = 1; i < 40u; ++i) {
            in.draft_nodes[i] = {static_cast<std::int32_t>((i - 1) / 2),
                                 static_cast<std::int32_t>(i), 0.9, 0.9, 0.0, true, true};
        }
        in.existing_fast_cache_pinned_bytes = 48ULL << 20;  // 4 MiB MALL headroom left
        in.verify_window_override_us = 2000.0;              // Large verify window

        // Three 3 MiB experts: first fits in 4 MiB MALL headroom (FastCachePinned),
        // second & third exceed remaining 1 MiB MALL cap -> VramUnpinned.
        in.next_step_experts = {
            {1u, 0u, 3ULL << 20, 0.95, false, true, true},
            {2u, 0u, 3ULL << 20, 0.85, false, true, true},
            {3u, 1u, 3ULL << 20, 0.75, false, true, true},
        };

        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.commit_plan.backend == ZeroCopyTreeShadowBackend::Rx7800XtGfx1101);
        CHECK(rep.commit_plan.lane_width == 32u);
        CHECK(rep.commit_plan.padded_tokens == 64u);
        CHECK(rep.commit_plan.active_waves_or_warps == 2u);
        CHECK(approx_eq(rep.commit_plan.lane_utilization, 40.0 / 64.0));

        CHECK(rep.prefetch_plan.pin_cap_respected);
        CHECK(rep.prefetch_plan.fast_cache_pin_cap_bytes == (52ULL << 20));
        CHECK(rep.prefetch_plan.pinned_expert_count == 1u);
        CHECK(rep.prefetch_plan.vram_unpinned_expert_count == 2u);
        CHECK(rep.prefetch_plan.newly_pinned_bytes == (3ULL << 20));
        CHECK(rep.prefetch_plan.total_pinned_bytes_after == (51ULL << 20));
        CHECK(rep.prefetch_plan.total_pinned_bytes_after <=
              kZeroCopyTreeShadowRx7800XtMallPinCapBytes);
    }

    // --- 2. RTX 3060 (sm_86, Warp32, 2.4 MiB L2 pin cap) ---
    {
        ZeroCopyTreeShadowConfig cfg{};
        cfg.hw = ZeroCopyTreeShadowHardwareProfile::rtx3060_sm86();
        cfg.allow_vram_unpinned_overflow = true;
        CHECK(cfg.hw.lane_width == 32u);
        CHECK(cfg.hw.fast_cache_pin_cap_bytes == kZeroCopyTreeShadowRtx3060L2PinCapBytes);
        CHECK(cfg.hw.fast_cache_pin_cap_bytes == 2516582ULL);

        ZeroCopyTreeShadowCoScheduler sched(cfg);
        CHECK(sched.is_initialized());

        ZeroCopyTreeShadowStepInput in{};
        in.draft_nodes = make_sample_branching_tree();  // 7 nodes -> 32 padded (1 Warp32)
        in.existing_fast_cache_pinned_bytes = 1ULL << 20;  // 1.0 MiB already pinned in L2
        in.verify_window_override_us = 2000.0;

        // Remaining L2 pin headroom = 2,516,582 - 1,048,576 = 1,468,006 B (~1.4 MiB).
        // Expert A: 1.0 MiB (1,048,576 B) -> fits in L2 pin cap.
        // Expert B: 1.0 MiB (1,048,576 B) -> exceeds remaining 419,430 B -> VramUnpinned.
        in.next_step_experts = {
            {10u, 2u, 1ULL << 20, 0.90, false, true, true},
            {11u, 2u, 1ULL << 20, 0.80, false, true, true},
        };

        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.commit_plan.backend == ZeroCopyTreeShadowBackend::Rtx3060Sm86);
        CHECK(rep.commit_plan.padded_tokens == 32u);
        CHECK(rep.commit_plan.active_waves_or_warps == 1u);
        CHECK(approx_eq(rep.commit_plan.lane_utilization, 7.0 / 32.0));

        CHECK(rep.prefetch_plan.pin_cap_respected);
        CHECK(rep.prefetch_plan.pinned_expert_count == 1u);
        CHECK(rep.prefetch_plan.vram_unpinned_expert_count == 1u);
        CHECK(rep.prefetch_plan.total_pinned_bytes_after == (2ULL << 20));
        CHECK(rep.prefetch_plan.total_pinned_bytes_after <=
              kZeroCopyTreeShadowRtx3060L2PinCapBytes);
    }

    // --- 3. Reject invalid pin cap exceeding hard architectural limit ---
    {
        ZeroCopyTreeShadowConfig bad_cap{};
        bad_cap.hw = ZeroCopyTreeShadowHardwareProfile::rx7800xt_gfx1101();
        bad_cap.hw.fast_cache_pin_cap_bytes = 60ULL << 20;  // > 52 MiB hard cap!
        ZeroCopyTreeShadowCoScheduler bad_sched(bad_cap);
        CHECK(bad_sched.init_status() == ZeroCopyTreeShadowStatus::InvalidPinCap);

        ZeroCopyTreeShadowConfig bad_l2_cap{};
        bad_l2_cap.hw = ZeroCopyTreeShadowHardwareProfile::rtx3060_sm86();
        bad_l2_cap.hw.fast_cache_pin_cap_bytes = 3ULL << 20;  // > 2.4 MiB hard cap!
        ZeroCopyTreeShadowCoScheduler bad_l2_sched(bad_l2_cap);
        CHECK(bad_l2_sched.init_status() == ZeroCopyTreeShadowStatus::InvalidPinCap);
    }

    ++g_tests_passed;
}

void test_zen5_shadow_prefetch_overlap_and_hidden_pcie_ratio() {
    using namespace strata::core;
    clear_test_envs();

    ZeroCopyTreeShadowConfig cfg{};
    cfg.hw = ZeroCopyTreeShadowHardwareProfile::rx7800xt_gfx1101();
    // Clean numbers for exact latency ratio verification:
    // PCIe H2D = 25.0 GB/s -> 2,500,000 B (or aligned 2,502,656 B).
    // Let's use exact 4 KiB-aligned 2,600,960 B = 635 * 4096 B, with 26.0 GB/s PCIe,
    // 75.0 GB/s DDR5, and 6.0 us DMA setup.
    // Even cleaner: set pcie_h2d_bandwidth_gbps = 20.48, zen5_ddr5_bandwidth_gbps = 81.92,
    // dma_setup_overhead_us = 0.0 -> 2 MiB (2,097,152 B) takes:
    //   pcie_us = 2,097,152 / (20.48 * 1000) = 102.4 us
    //   ddr5_us = 2,097,152 / (81.92 * 1000) = 25.6 us
    //   effective_us = max(25.6, 102.4) + 0.0 = 102.4 us per 2 MiB expert!
    cfg.hw.pcie_h2d_bandwidth_gbps = 20.48;
    cfg.hw.zen5_ddr5_bandwidth_gbps = 81.92;
    cfg.hw.dma_setup_overhead_us = 0.0;
    cfg.allow_tail_spill_into_next_step = false;

    ZeroCopyTreeShadowCoScheduler sched(cfg);
    CHECK(sched.is_initialized());

    // 4 experts: 3 non-resident DDR5-mirrored (unaligned raw size -> aligned to 2 MiB)
    // + 1 already GPU-resident.
    const std::uint64_t raw_almost_2mib = (2ULL << 20) - 123ULL;  // aligns up to exact 2 MiB
    ZeroCopyTreeShadowStepInput in{};
    in.draft_nodes = make_sample_branching_tree();
    in.next_step_experts = {
        {1u, 0u, raw_almost_2mib, 0.95, false, true, true},
        {2u, 0u, raw_almost_2mib, 0.85, false, true, true},
        {3u, 1u, raw_almost_2mib, 0.75, false, true, true},
        {4u, 1u, raw_almost_2mib, 0.99, true, true, true},  // already GPU resident
    };

    // Case A: Strict partial overlap — verify window = 250.0 us fits 2 of 3 experts (204.8 us).
    in.verify_window_override_us = 250.0;
    const auto rep_partial = sched.schedule_verification_step(in);
    CHECK(rep_partial.status == ZeroCopyTreeShadowStatus::Ok);
    const auto& pf = rep_partial.prefetch_plan;
    CHECK(pf.already_resident_count == 1u);
    CHECK(pf.eligible_candidate_count == 3u);
    CHECK(pf.scheduled_expert_count == 2u);
    CHECK(pf.window_deferred_count == 1u);
    CHECK(pf.scheduled_experts.size() == 2u);
    CHECK(pf.scheduled_experts[0].expert_id == 1u);
    CHECK(pf.scheduled_experts[1].expert_id == 2u);
    CHECK(pf.scheduled_experts[0].zen5_l3_aligned_bytes == (2ULL << 20));
    CHECK((pf.scheduled_experts[0].zen5_l3_aligned_bytes %
           kZeroCopyTreeShadowZen5L3PageAlignBytes) == 0ULL);
    CHECK(approx_eq(pf.total_requested_pcie_us, 307.2));
    CHECK(approx_eq(pf.scheduled_pcie_us, 204.8));
    CHECK(approx_eq(pf.hidden_pcie_us, 204.8));
    CHECK(approx_eq(pf.exposed_pcie_us, 0.0));
    CHECK(approx_eq(pf.hidden_pcie_latency_ratio, 204.8 / 307.2));  // exact 2/3
    CHECK(approx_eq(pf.scheduled_overlap_ratio, 1.0));
    CHECK(approx_eq(pf.verify_window_utilization, 204.8 / 250.0));

    // Case B: Full overlap — verify window = 400.0 us fits all 3 experts (307.2 us).
    in.verify_window_override_us = 400.0;
    const auto rep_full = sched.schedule_verification_step(in);
    CHECK(rep_full.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(rep_full.prefetch_plan.scheduled_expert_count == 3u);
    CHECK(rep_full.prefetch_plan.window_deferred_count == 0u);
    CHECK(approx_eq(rep_full.prefetch_plan.hidden_pcie_us, 307.2));
    CHECK(approx_eq(rep_full.prefetch_plan.exposed_pcie_us, 0.0));
    CHECK(approx_eq(rep_full.prefetch_plan.hidden_pcie_latency_ratio, 1.0));

    // Case C: Tail-spill overlap — verify window = 250.0 us with tail spill enabled starts
    // the 3rd expert inside the window (scheduled = 307.2 us, hidden = 250.0 us, exposed = 57.2 us).
    cfg.allow_tail_spill_into_next_step = true;
    ZeroCopyTreeShadowCoScheduler tail_sched(cfg);
    in.verify_window_override_us = 250.0;
    const auto rep_tail = tail_sched.schedule_verification_step(in);
    CHECK(rep_tail.status == ZeroCopyTreeShadowStatus::Ok);
    CHECK(rep_tail.prefetch_plan.scheduled_expert_count == 3u);
    CHECK(approx_eq(rep_tail.prefetch_plan.hidden_pcie_us, 250.0));
    CHECK(approx_eq(rep_tail.prefetch_plan.exposed_pcie_us, 57.2));
    CHECK(approx_eq(rep_tail.prefetch_plan.hidden_pcie_latency_ratio, 250.0 / 307.2));
    CHECK(approx_eq(rep_tail.prefetch_plan.scheduled_overlap_ratio, 250.0 / 307.2));
    CHECK(approx_eq(rep_tail.prefetch_plan.verify_window_utilization, 1.0));

    ++g_tests_passed;
}

void test_status_and_enum_names() {
    using namespace strata::core;
    CHECK(zerocopy_tree_shadow_status_name(ZeroCopyTreeShadowStatus::Ok) != nullptr);
    CHECK(zerocopy_tree_shadow_status_name(ZeroCopyTreeShadowStatus::FeatureDisabled) != nullptr);
    CHECK(zerocopy_tree_shadow_status_name(ZeroCopyTreeShadowStatus::ForbiddenKvFp8) != nullptr);
    CHECK(zerocopy_tree_shadow_status_name(ZeroCopyTreeShadowStatus::ForbiddenHcQ8) != nullptr);
    CHECK(zerocopy_tree_shadow_status_name(ZeroCopyTreeShadowStatus::ForbiddenSsdSpill) != nullptr);
    CHECK(zerocopy_tree_shadow_backend_name(ZeroCopyTreeShadowBackend::Rx7800XtGfx1101) != nullptr);
    CHECK(zerocopy_tree_shadow_backend_name(ZeroCopyTreeShadowBackend::Rtx3060Sm86) != nullptr);
    CHECK(zerocopy_tree_shadow_prefetch_target_name(
              ZeroCopyTreeShadowPrefetchTarget::FastCachePinned) != nullptr);
    CHECK(zerocopy_tree_shadow_prefetch_target_name(
              ZeroCopyTreeShadowPrefetchTarget::VramUnpinned) != nullptr);
    CHECK(zerocopy_tree_shadow_prefetch_target_name(
              ZeroCopyTreeShadowPrefetchTarget::Skipped) != nullptr);
    ++g_tests_passed;
}

}  // namespace

void test_pack26_adversarial_regressions() {
    using namespace strata::core;
    clear_test_envs();

    // 1. Strict weak ordering in prefetch sort (probabilities spaced by 0.8e-12)
    {
        ZeroCopyTreeShadowCoScheduler sched{};
        ZeroCopyTreeShadowStepInput in{};
        in.draft_nodes = make_sample_branching_tree();
        in.verify_window_override_us = 10000.0;
        for (std::uint32_t i = 0u; i < 16u; ++i) {
            ZeroCopyTreeShadowExpertCandidate c{};
            c.expert_id = i;
            c.layer_id = 16u - i;
            c.raw_size_bytes = 65536ULL;
            c.predicted_routing_prob = 0.5 + static_cast<double>(i) * 8e-13;
            c.mirrored_in_zen5_ddr5 = true;
            in.next_step_experts.push_back(c);
        }
        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.prefetch_plan.scheduled_expert_count == 8u);
        CHECK(rep.prefetch_plan.scheduled_experts[0].expert_id == 15u);
    }

    // 2. Stochastic acceptance must fail-closed on NaN/Inf draft_prob or target_prob
    {
        ZeroCopyTreeShadowCoScheduler sched{};
        ZeroCopyTreeShadowStepInput in{};
        ZeroCopyTreeShadowDraftNode root{};
        root.parent_index = -1;
        root.use_greedy_match = false;
        root.target_prob = 0.9;
        root.draft_prob = std::numeric_limits<double>::quiet_NaN();
        root.uniform_draw = 0.0;
        in.draft_nodes = {root};
        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.commit_plan.accepted_len == 0u);
    }

    // 3. Subnormal flush in clamp_unit, safe_nonneg, and verify_window_override_us
    {
        const double denorm = std::numeric_limits<double>::denorm_min();
        CHECK(zerocopy_tree_shadow_detail::clamp_unit(denorm) == 0.0);
        CHECK(zerocopy_tree_shadow_detail::safe_nonneg(denorm) == 0.0);
        CHECK(zerocopy_tree_shadow_detail::round_up_u32(
                  std::numeric_limits<std::uint32_t>::max() - 1u, 32u) ==
              std::numeric_limits<std::uint32_t>::max());
        ZeroCopyTreeShadowCoScheduler sched{};
        ZeroCopyTreeShadowStepInput in{};
        in.draft_nodes = make_sample_branching_tree();
        in.verify_window_override_us = denorm;
        const auto rep = sched.schedule_verification_step(in);
        CHECK(rep.status == ZeroCopyTreeShadowStatus::Ok);
        CHECK(rep.commit_plan.verify_latency_us >= sched.config().hw.base_verify_kernel_us);
    }

    // 4. Fail-closed runtime env guards for STRATA_ALLOW_SSD_KV_SPILL=1 & STRATA_ZERO_SSD_PASS=0
    {
        ZeroCopyTreeShadowCoScheduler sched{};
        ZeroCopyTreeShadowStepInput in{};
        in.draft_nodes = make_sample_branching_tree();

        set_env_var(kZeroCopyTreeShadowAllowSsdSpillEnvVar, "1");
        CHECK(!zerocopy_tree_shadow_policy_guards_ok());
        const auto r1 = sched.schedule_verification_step(in);
        CHECK(r1.status == ZeroCopyTreeShadowStatus::ForbiddenSsdSpill);
        CHECK(!r1.zero_ssd_pass);
        set_env_var(kZeroCopyTreeShadowAllowSsdSpillEnvVar, "0");

        set_env_var(kZeroCopyTreeShadowZeroSsdPassEnvVar, "0");
        CHECK(!zerocopy_tree_shadow_policy_guards_ok());
        const auto r2 = sched.schedule_verification_step(in);
        CHECK(r2.status == ZeroCopyTreeShadowStatus::ForbiddenSsdSpill);
        CHECK(!r2.zero_ssd_pass);
        set_env_var(kZeroCopyTreeShadowZeroSsdPassEnvVar, "1");
        CHECK(zerocopy_tree_shadow_policy_guards_ok());
    }

    clear_test_envs();
    ++g_tests_passed;
}

int main() {
    test_dynamic_env_toggle();
    test_policy_guards_kv_fp8_hc_q8_and_zero_ssd();
    test_bitmask_tree_compiler_and_validation();
    test_commit_plan_greedy_stochastic_and_tie_breaking();
    test_cow_kv_slot_conservation_and_oom_safety();
    test_wave32_warp32_and_pin_caps_52mib_and_2p4mib();
    test_zen5_shadow_prefetch_overlap_and_hidden_pcie_ratio();
    test_status_and_enum_names();
    test_pack26_adversarial_regressions();

    std::cout << "PASS: zerocopy_tree_shadow_verify_test (" << g_tests_passed
              << " test suites passed)\n";
    return 0;
}
