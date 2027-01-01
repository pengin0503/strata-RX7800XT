// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/spec_kv_cow_rollback_test.cpp
//
// Standalone C++20 unit test suite for strata::core::SpecKvCowRollbackManager
// (Novel Technique #12: Spec-KV-Rollback-ZeroCopy).

#include "strata/core/spec_kv_cow_rollback.hpp"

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

// 1. Dynamic env toggle (never static-const cached, default OFF) + 0-SSD PASS.
void test_dynamic_env_toggle() {
    static_assert(kSpecKvCowRollbackZeroSsdPass, "Must strictly enforce 0-SSD PASS");

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", nullptr);
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "1");
    assert(spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "0");
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "  TrUe  ");
    assert(spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "false");
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "ON");
    assert(spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "off");
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "yes");
    assert(spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "   ");
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "invalid_value");
    assert(!spec_kv_cow_rollback_enabled());

    set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", nullptr);
    assert(!spec_kv_cow_rollback_enabled());
}

// 2. 16-node speculative tree commit of a 5-node path recycles all 11 rejected
//    slots with 0 leaks and 0 KV payload bytes copied.
void test_16_node_tree_commit_5_node_path() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 64;
    cfg.slot_bytes = 8192;
    cfg.max_draft_nodes = 32;
    cfg.max_sequence_slots = 64;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.valid());
    assert(mgr.verify_invariants());

    // Seed 12 committed prefix slots.
    assert(mgr.allocate_committed_slots(12) == SpecKvStatus::Ok);
    assert(mgr.committed_slot_count() == 12);
    assert(mgr.free_slot_count() == 52);

    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.tree_active());
    assert(mgr.tree_epoch() == 1);

    // Build a 16-node speculative draft tree rooted at kSpecKvRootNodeId (0):
    //   Accepted 5-node spine: 1 -> 2 -> 3 -> 4 -> 5
    //   11 rejected branch nodes off various depths:
    //     6, 7 off root (0)
    //     8, 9 off 1
    //     10, 11 off 2
    //     12, 13 off 3
    //     14 off 4
    //     15 off 6, 16 off 15
    struct Edge { uint32_t parent; uint32_t node; };
    const std::vector<Edge> tree_edges = {
        {kSpecKvRootNodeId, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5},
        {kSpecKvRootNodeId, 6}, {kSpecKvRootNodeId, 7},
        {1, 8}, {1, 9},
        {2, 10}, {2, 11},
        {3, 12}, {3, 13},
        {4, 14},
        {6, 15}, {15, 16},
    };
    assert(tree_edges.size() == 16);

    for (const Edge& e : tree_edges) {
        uint32_t assigned_slot = kSpecKvInvalidSlot;
        assert(mgr.attach_draft_node(e.parent, e.node, &assigned_slot) == SpecKvStatus::Ok);
        assert(assigned_slot != kSpecKvInvalidSlot);
        assert(mgr.draft_node_slot(e.node) == assigned_slot);
    }

    assert(mgr.active_draft_slot_count() == 16);
    assert(mgr.free_slot_count() == 52 - 16);
    assert(mgr.verify_invariants());

    // Capture exact physical slots of the 5 accepted nodes before commit.
    const std::vector<uint32_t> accepted_path = {1, 2, 3, 4, 5};
    std::vector<uint32_t> expected_promoted_slots;
    for (uint32_t nid : accepted_path) {
        expected_promoted_slots.push_back(mgr.draft_node_slot(nid));
    }

    // Verify CoW branch resolution for both accepted leaf (5) and rejected leaf (16).
    std::vector<uint32_t> resolved;
    assert(mgr.resolve_branch_slots(5, resolved) == SpecKvStatus::Ok);
    assert(resolved.size() == 12 + 5);
    for (size_t i = 0; i < 5; ++i) {
        assert(resolved[12 + i] == expected_promoted_slots[i]);
    }
    assert(mgr.resolve_branch_slots(16, resolved) == SpecKvStatus::Ok);
    assert(resolved.size() == 12 + 3);  // 6 -> 15 -> 16

    // Commit the 5-node accepted path.
    const SpecKvCommitSummary summary = mgr.commit_accepted_path_detailed(accepted_path);
    assert(summary.status == SpecKvStatus::Ok);
    assert(summary.accepted_slots == 5);
    assert(summary.rejected_recycled == 11);
    assert(summary.new_committed_len == 17);
    assert(summary.kv_bytes_copied == 0);
    assert(summary.kv_bytes_copy_avoided == 5ull * 8192ull);

    // Verify zero-copy pointer promotion: exact same physical slots appended.
    assert(!mgr.tree_active());
    assert(mgr.committed_slot_count() == 17);
    assert(mgr.active_draft_slot_count() == 0);
    assert(mgr.free_slot_count() == 64 - 17);  // All 11 rejected slots reclaimed!
    for (size_t i = 0; i < 5; ++i) {
        assert(mgr.committed_slots()[12 + i] == expected_promoted_slots[i]);
    }
    assert(mgr.stats().kv_bytes_copied == 0);
    assert(mgr.stats().total_accepted_slots == 5);
    assert(mgr.stats().total_rejected_slots == 11);
    assert(mgr.stats().pointer_promotions == 5);
    assert(mgr.verify_invariants());
}

// 3. Full abort restores exact pre-speculation baseline + double-abort safety.
void test_full_abort_restores_exact_baseline() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 48;
    cfg.slot_bytes = 4096;
    cfg.max_draft_nodes = 32;
    cfg.max_sequence_slots = 48;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.allocate_committed_slots(10) == SpecKvStatus::Ok);

    const std::vector<uint32_t> baseline_committed = mgr.committed_slots();
    const uint32_t baseline_free = mgr.free_slot_count();
    assert(baseline_free == 38);

    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    for (uint32_t i = 1; i <= 16; ++i) {
        const uint32_t parent = (i <= 4) ? kSpecKvRootNodeId : (i - 4);
        assert(mgr.attach_draft_node(parent, i) == SpecKvStatus::Ok);
    }
    assert(mgr.active_draft_slot_count() == 16);
    assert(mgr.free_slot_count() == 22);
    assert(mgr.verify_invariants());

    // Abort full speculative tree.
    assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
    assert(!mgr.tree_active());
    assert(mgr.active_draft_slot_count() == 0);
    assert(mgr.committed_slots() == baseline_committed);
    assert(mgr.free_slot_count() == baseline_free);
    assert(mgr.stats().aborts == 1);
    assert(mgr.stats().total_rejected_slots == 16);
    assert(mgr.stats().kv_bytes_copied == 0);
    assert(mgr.verify_invariants());

    // Double-abort & triple-abort safety: idempotent no-op, zero corruption.
    assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
    assert(!mgr.tree_active());
    assert(mgr.committed_slots() == baseline_committed);
    assert(mgr.free_slot_count() == baseline_free);
    assert(mgr.stats().aborts == 1);
    assert(mgr.stats().noop_aborts == 2);
    assert(mgr.verify_invariants());
}

// 4. Committing an empty accepted path cleanly rejects all draft nodes.
void test_empty_accepted_path_rejects_full_tree() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 32;
    cfg.slot_bytes = 4096;
    cfg.max_draft_nodes = 16;
    cfg.max_sequence_slots = 32;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.allocate_committed_slots(6) == SpecKvStatus::Ok);
    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);

    for (uint32_t i = 1; i <= 8; ++i) {
        assert(mgr.attach_draft_node(i == 1 ? kSpecKvRootNodeId : i - 1, i) == SpecKvStatus::Ok);
    }
    assert(mgr.free_slot_count() == 32 - 6 - 8);

    const SpecKvCommitSummary s = mgr.commit_accepted_path_detailed({});
    assert(s.status == SpecKvStatus::Ok);
    assert(s.accepted_slots == 0);
    assert(s.rejected_recycled == 8);
    assert(s.new_committed_len == 6);
    assert(s.kv_bytes_copied == 0);
    assert(mgr.free_slot_count() == 26);
    assert(!mgr.tree_active());
    assert(mgr.verify_invariants());
}

// 5. Multi-step 50-round stress test with zero fragmentation and zero leaks.
void test_50_round_stress_zero_fragmentation_zero_leaks() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 128;
    cfg.slot_bytes = 4096;
    cfg.max_draft_nodes = 32;
    cfg.max_sequence_slots = 128;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.allocate_committed_slots(8) == SpecKvStatus::Ok);

    uint64_t expected_accepted_total = 0;

    for (uint32_t round = 0; round < 50; ++round) {
        // Keep headroom for a 24-node draft tree; simulate KV sliding/reset when full.
        if (mgr.free_slot_count() < 24) {
            assert(mgr.truncate_committed(8) == SpecKvStatus::Ok);
            assert(mgr.committed_slot_count() == 8);
            assert(mgr.free_slot_count() == 120);
            assert(mgr.verify_invariants());
        }

        const uint32_t pre_committed = mgr.committed_slot_count();
        const uint32_t pre_free = mgr.free_slot_count();

        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);

        // Build a 16-to-24 node tree depending on round.
        const uint32_t tree_size = 16u + (round % 9u);  // 16..24 nodes
        // Spine of depth 6: nodes 1..6
        for (uint32_t d = 1; d <= 6; ++d) {
            const uint32_t parent = (d == 1) ? kSpecKvRootNodeId : (d - 1);
            assert(mgr.attach_draft_node(parent, d) == SpecKvStatus::Ok);
        }
        // Branching siblings attached to nodes 0..5
        for (uint32_t nid = 7; nid <= tree_size; ++nid) {
            const uint32_t parent = (nid % 6u);  // 0 (root) through 5
            assert(mgr.attach_draft_node(parent, nid) == SpecKvStatus::Ok);
        }
        assert(mgr.active_draft_slot_count() == tree_size);
        assert(mgr.free_slot_count() == pre_free - tree_size);

        if (round % 7 == 0) {
            // Full abort round.
            assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
            assert(mgr.committed_slot_count() == pre_committed);
            assert(mgr.free_slot_count() == pre_free);
        } else {
            // Commit 1..6 nodes along spine.
            const uint32_t accept_len = 1u + (round % 6u);
            std::vector<uint32_t> path;
            path.reserve(accept_len);
            for (uint32_t k = 1; k <= accept_len; ++k) {
                path.push_back(k);
            }
            const SpecKvCommitSummary s = mgr.commit_accepted_path_detailed(path);
            assert(s.status == SpecKvStatus::Ok);
            assert(s.accepted_slots == accept_len);
            assert(s.rejected_recycled == tree_size - accept_len);
            assert(s.kv_bytes_copied == 0);
            assert(mgr.committed_slot_count() == pre_committed + accept_len);
            assert(mgr.free_slot_count() == pre_free - accept_len);
            expected_accepted_total += accept_len;
        }

        assert(mgr.verify_invariants());
    }

    assert(mgr.stats().kv_bytes_copied == 0);
    assert(mgr.stats().total_accepted_slots == expected_accepted_total);

    // Reclaim entire sequence: 100% of slots must return to the free pool.
    assert(mgr.reset_sequence() == SpecKvStatus::Ok);
    assert(mgr.committed_slot_count() == 0);
    assert(mgr.active_draft_slot_count() == 0);
    assert(mgr.free_slot_count() == cfg.total_slots);
    assert(mgr.verify_invariants());

    // Prove zero external fragmentation: allocate 100% of total_slots in one shot.
    assert(mgr.allocate_committed_slots(cfg.total_slots) == SpecKvStatus::Ok);
    assert(mgr.free_slot_count() == 0);
    assert(mgr.verify_invariants());
}

// 6. OOM clean rollback (both automatic and manual modes).
void test_oom_clean_rollback() {
    // Mode A: auto_rollback_on_oom == true (default).
    {
        SpecKvCowConfig cfg{};
        cfg.total_slots = 20;
        cfg.slot_bytes = 4096;
        cfg.max_draft_nodes = 32;
        cfg.max_sequence_slots = 20;
        cfg.auto_rollback_on_oom = true;

        SpecKvCowRollbackManager mgr(cfg);
        assert(mgr.allocate_committed_slots(10) == SpecKvStatus::Ok);
        assert(mgr.free_slot_count() == 10);

        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
        // Attach 10 draft nodes (fills pool completely).
        for (uint32_t i = 1; i <= 10; ++i) {
            assert(mgr.attach_draft_node(kSpecKvRootNodeId, i) == SpecKvStatus::Ok);
        }
        assert(mgr.free_slot_count() == 0);

        // 11th node triggers OOM -> automatic clean rollback of all 10 draft nodes!
        uint32_t slot = 12345;
        assert(mgr.attach_draft_node(1, 11, &slot) == SpecKvStatus::OutOfMemory);
        assert(slot == kSpecKvInvalidSlot);
        assert(!mgr.tree_active());
        assert(mgr.active_draft_slot_count() == 0);
        assert(mgr.committed_slot_count() == 10);
        assert(mgr.free_slot_count() == 10);
        assert(mgr.stats().oom_rollbacks == 1);
        assert(mgr.verify_invariants());

        // Subsequent abort is safe no-op; subsequent smaller tree succeeds.
        assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
        assert(mgr.attach_draft_node(kSpecKvRootNodeId, 100) == SpecKvStatus::Ok);
        assert(mgr.commit_accepted_path({100}) == SpecKvStatus::Ok);
        assert(mgr.committed_slot_count() == 11);
        assert(mgr.free_slot_count() == 9);
        assert(mgr.verify_invariants());
    }

    // Mode B: auto_rollback_on_oom == false (caller retains partial tree).
    {
        SpecKvCowConfig cfg{};
        cfg.total_slots = 12;
        cfg.slot_bytes = 4096;
        cfg.max_draft_nodes = 16;
        cfg.max_sequence_slots = 12;
        cfg.auto_rollback_on_oom = false;

        SpecKvCowRollbackManager mgr(cfg);
        assert(mgr.allocate_committed_slots(8) == SpecKvStatus::Ok);
        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
        for (uint32_t i = 1; i <= 4; ++i) {
            assert(mgr.attach_draft_node(kSpecKvRootNodeId, i) == SpecKvStatus::Ok);
        }
        assert(mgr.attach_draft_node(1, 5) == SpecKvStatus::OutOfMemory);
        assert(mgr.tree_active());
        assert(mgr.active_draft_slot_count() == 4);
        assert(mgr.free_slot_count() == 0);
        assert(mgr.verify_invariants());

        // Manual abort cleanly reclaims all 4 partial draft slots.
        assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
        assert(mgr.free_slot_count() == 4);
        assert(mgr.verify_invariants());
    }
}

// 7. Invalid node IDs, invalid parent IDs, duplicate node IDs, and lifecycle guards.
void test_invalid_ids_and_lifecycle_guards() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 32;
    cfg.slot_bytes = 4096;
    cfg.max_draft_nodes = 16;
    cfg.max_sequence_slots = 32;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.allocate_committed_slots(4) == SpecKvStatus::Ok);

    // Operations requiring an active tree must fail cleanly before begin.
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 1) == SpecKvStatus::NoActiveTree);
    assert(mgr.commit_accepted_path({1}) == SpecKvStatus::NoActiveTree);

    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.begin_speculative_tree() == SpecKvStatus::TreeAlreadyActive);

    // Cannot mutate committed slots while a speculative tree is active.
    assert(mgr.allocate_committed_slots(1) == SpecKvStatus::TreeAlreadyActive);
    assert(mgr.truncate_committed(2) == SpecKvStatus::TreeAlreadyActive);

    // Invalid node IDs.
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, kSpecKvRootNodeId) == SpecKvStatus::InvalidNodeId);
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, kSpecKvInvalidNodeId) == SpecKvStatus::InvalidNodeId);

    // Invalid parent IDs.
    assert(mgr.attach_draft_node(kSpecKvInvalidNodeId, 1) == SpecKvStatus::InvalidParentNode);
    assert(mgr.attach_draft_node(999, 1) == SpecKvStatus::InvalidParentNode);

    // Valid attach then duplicate node ID.
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 10) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 10) == SpecKvStatus::DuplicateNodeId);
    assert(mgr.attach_draft_node(10, 10) == SpecKvStatus::DuplicateNodeId);

    // Zero slots leaked by rejected attach calls.
    assert(mgr.active_draft_slot_count() == 1);
    assert(mgr.free_slot_count() == 32 - 4 - 1);
    assert(mgr.verify_invariants());

    assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.free_slot_count() == 28);
    assert(mgr.verify_invariants());
}

// 8. Atomic validation of malformed accepted paths (never mutates on error).
void test_invalid_accepted_path_atomic_rejection() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 32;
    cfg.slot_bytes = 4096;
    cfg.max_draft_nodes = 16;
    cfg.max_sequence_slots = 32;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 1) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(1, 2) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(2, 3) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 4) == SpecKvStatus::Ok);

    // Must start from root child (2 has parent 1, not root).
    assert(mgr.commit_accepted_path({2, 3}) == SpecKvStatus::InvalidAcceptedPath);
    // Disconnected jump (1 -> 3 skips 2).
    assert(mgr.commit_accepted_path({1, 3}) == SpecKvStatus::InvalidAcceptedPath);
    // Cross-branch jump (1 -> 4, where 4's parent is root).
    assert(mgr.commit_accepted_path({1, 4}) == SpecKvStatus::InvalidAcceptedPath);
    // Duplicate node in accepted path.
    assert(mgr.commit_accepted_path({1, 1}) == SpecKvStatus::DuplicateNodeId);
    // Unknown or sentinel node ID in accepted path.
    assert(mgr.commit_accepted_path({1, 999}) == SpecKvStatus::InvalidNodeId);
    assert(mgr.commit_accepted_path({kSpecKvRootNodeId}) == SpecKvStatus::InvalidNodeId);
    assert(mgr.commit_accepted_path({kSpecKvInvalidNodeId}) == SpecKvStatus::InvalidNodeId);

    // Tree must remain completely intact after all rejected commits.
    assert(mgr.tree_active());
    assert(mgr.active_draft_slot_count() == 4);
    assert(mgr.committed_slot_count() == 0);
    assert(mgr.verify_invariants());

    // Valid commit succeeds cleanly.
    assert(mgr.commit_accepted_path({1, 2}) == SpecKvStatus::Ok);
    assert(mgr.committed_slot_count() == 2);
    assert(mgr.free_slot_count() == 30);
    assert(mgr.verify_invariants());
}

// 9. Config validation, tree limit, and overflow guards.
void test_config_and_overflow_guards() {
    // Invalid configs.
    {
        SpecKvCowConfig bad{};
        bad.total_slots = 0;
        SpecKvCowRollbackManager m(bad);
        assert(!m.valid());
        assert(m.begin_speculative_tree() == SpecKvStatus::InvalidConfig);
    }
    {
        SpecKvCowConfig bad{};
        bad.total_slots = kSpecKvMaxPoolSlots + 1u;
        bad.max_sequence_slots = 16;
        SpecKvCowRollbackManager m(bad);
        assert(!m.valid());
    }
    {
        SpecKvCowConfig bad{};
        bad.total_slots = 16;
        bad.slot_bytes = 0;
        bad.max_sequence_slots = 16;
        SpecKvCowRollbackManager m(bad);
        assert(!m.valid());
    }
    {
        SpecKvCowConfig bad{};
        bad.total_slots = 16;
        bad.max_sequence_slots = 32;  // exceeds total_slots
        SpecKvCowRollbackManager m(bad);
        assert(!m.valid());
    }

    // max_draft_nodes cap -> TreeLimitExceeded.
    {
        SpecKvCowConfig cfg{};
        cfg.total_slots = 32;
        cfg.slot_bytes = 4096;
        cfg.max_draft_nodes = 3;
        cfg.max_sequence_slots = 32;

        SpecKvCowRollbackManager mgr(cfg);
        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
        assert(mgr.attach_draft_node(kSpecKvRootNodeId, 1) == SpecKvStatus::Ok);
        assert(mgr.attach_draft_node(1, 2) == SpecKvStatus::Ok);
        assert(mgr.attach_draft_node(2, 3) == SpecKvStatus::Ok);
        assert(mgr.attach_draft_node(3, 4) == SpecKvStatus::TreeLimitExceeded);
        assert(mgr.active_draft_slot_count() == 3);
        assert(mgr.verify_invariants());
    }

    // max_sequence_slots overflow guard on both committed allocation and draft depth.
    {
        SpecKvCowConfig cfg{};
        cfg.total_slots = 32;
        cfg.slot_bytes = 4096;
        cfg.max_draft_nodes = 16;
        cfg.max_sequence_slots = 6;

        SpecKvCowRollbackManager mgr(cfg);
        assert(mgr.allocate_committed_slots(std::numeric_limits<uint32_t>::max()) ==
               SpecKvStatus::Overflow);
        assert(mgr.allocate_committed_slots(5) == SpecKvStatus::Ok);

        assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
        // Depth 1 -> logical_pos = 5 (< 6): OK
        assert(mgr.attach_draft_node(kSpecKvRootNodeId, 1) == SpecKvStatus::Ok);
        // Depth 2 -> logical_pos = 6 (>= 6): Overflow!
        assert(mgr.attach_draft_node(1, 2) == SpecKvStatus::Overflow);
        // Sibling at depth 1 -> logical_pos = 5 (< 6): still OK!
        assert(mgr.attach_draft_node(kSpecKvRootNodeId, 3) == SpecKvStatus::Ok);
        assert(mgr.verify_invariants());
    }

    // Saturating arithmetic guards.
    constexpr uint64_t kMax64 = std::numeric_limits<uint64_t>::max();
    assert(detail::saturating_add_u64(kMax64, 1) == kMax64);
    assert(detail::saturating_mul_u64(kMax64, 2) == kMax64);
    assert(detail::saturating_mul_u64(kMax64, 0) == 0);
}


// 10. Adversarial regression: failed re-init resets stale config, re-commit /
//     out-of-range node IDs / generation counters, and invariant verification.
void test_adversarial_reinit_recommit_and_out_of_range_ids() {
    SpecKvCowConfig cfg{};
    cfg.total_slots = 16;
    cfg.slot_bytes = 2048;
    cfg.max_draft_nodes = 8;
    cfg.max_sequence_slots = 16;

    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.valid());
    assert(mgr.allocate_committed_slots(4) == SpecKvStatus::Ok);
    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);

    uint32_t s1 = kSpecKvInvalidSlot;
    uint32_t s2 = kSpecKvInvalidSlot;
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 1, &s1) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(1, 2, &s2) == SpecKvStatus::Ok);
    assert(mgr.verify_invariants());

    // Commit node 1 (recycles node 2), then attempt re-commit without active tree.
    const SpecKvCommitSummary first = mgr.commit_accepted_path_detailed({1});
    assert(first.status == SpecKvStatus::Ok);
    assert(first.accepted_slots == 1);
    assert(first.rejected_recycled == 1);
    assert(mgr.slot_meta(s2) != nullptr);
    assert(mgr.slot_meta(s2)->state == SpecKvSlotState::Free);
    assert(mgr.slot_meta(s2)->generation == 1);
    assert(mgr.commit_accepted_path({1}) == SpecKvStatus::NoActiveTree);
    assert(mgr.draft_node_slot(1) == kSpecKvInvalidSlot);
    assert(mgr.draft_node_slot(kSpecKvInvalidNodeId) == kSpecKvInvalidSlot);
    assert(mgr.slot_meta(cfg.total_slots) == nullptr);
    assert(mgr.slot_meta(kSpecKvInvalidSlot) == nullptr);

    // Out-of-range resolve_branch_slots when no active tree and when active tree.
    std::vector<uint32_t> resolved = {99u};
    assert(mgr.resolve_branch_slots(1, resolved) == SpecKvStatus::NoActiveTree);
    assert(resolved.empty());
    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.resolve_branch_slots(kSpecKvInvalidNodeId, resolved) == SpecKvStatus::InvalidNodeId);
    assert(mgr.resolve_branch_slots(999999u, resolved) == SpecKvStatus::InvalidNodeId);
    assert(mgr.abort_speculative_tree() == SpecKvStatus::Ok);
    assert(mgr.verify_invariants());

    // Failed re-init must reset stale cfg_ rather than keeping total_slots=16.
    SpecKvCowConfig bad{};
    bad.total_slots = 0;
    assert(mgr.init(bad) == SpecKvStatus::InvalidConfig);
    assert(!mgr.valid());
    assert(mgr.total_slots() == 0);
    assert(mgr.config().total_slots == SpecKvCowConfig{}.total_slots);
    assert(mgr.config().slot_bytes == SpecKvCowConfig{}.slot_bytes);
    assert(!mgr.verify_invariants());
}

void test_incremental_long_directory_and_resolved_subtrees() {
    SpecKvCowConfig cfg{};
    constexpr uint32_t prefix = 8192;
    constexpr uint32_t steps = 512;
    cfg.total_slots = cfg.max_sequence_slots = prefix + steps + 8;
    SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.allocate_committed_slots(prefix) == SpecKvStatus::Ok);
    unsigned moves = 0;
    for (uint32_t i = 0; i < steps; ++i) {
        auto old_cap = mgr.committed_slots().capacity();
        if (i % 3u == 0) {
            assert(mgr.allocate_committed_slots(1) == SpecKvStatus::Ok);
        } else {
            assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
            assert(mgr.attach_draft_node(kSpecKvRootNodeId, 89) == SpecKvStatus::Ok);
            assert((i % 3u == 1 ? mgr.commit_accepted_path_detailed({89})
                                : mgr.commit_accepted_bitmask_detailed(1)).status == SpecKvStatus::Ok);
        }
        moves += mgr.committed_slots().capacity() != old_cap;
        assert(mgr.committed_slots().back() == prefix + i);
    }
    assert(moves < 10);
    assert(mgr.begin_speculative_tree() == SpecKvStatus::Ok);
    uint32_t a, b, c;
    assert(mgr.attach_draft_node(kSpecKvRootNodeId, 30, &a) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(30, 203, &b) == SpecKvStatus::Ok);
    assert(mgr.attach_draft_node(30, 11, &c) == SpecKvStatus::Ok);
    std::vector<uint32_t> out;
    for (const auto& [leaf, slot] : {std::pair{203u,b}, std::pair{11u,c}}) {
        assert(mgr.resolve_branch_slots(leaf, out) == SpecKvStatus::Ok);
        assert(out.size() == prefix + steps + 2);
        assert(std::equal(mgr.committed_slots().begin(), mgr.committed_slots().end(), out.begin()));
        assert(out[prefix + steps] == a && out.back() == slot);
    }
    assert(mgr.verify_invariants());
}

}  // namespace

int main() {
    RUN_TEST(test_dynamic_env_toggle);
    RUN_TEST(test_incremental_long_directory_and_resolved_subtrees);
    RUN_TEST(test_16_node_tree_commit_5_node_path);
    RUN_TEST(test_full_abort_restores_exact_baseline);
    RUN_TEST(test_empty_accepted_path_rejects_full_tree);
    RUN_TEST(test_50_round_stress_zero_fragmentation_zero_leaks);
    RUN_TEST(test_oom_clean_rollback);
    RUN_TEST(test_invalid_ids_and_lifecycle_guards);
    RUN_TEST(test_invalid_accepted_path_atomic_rejection);
    RUN_TEST(test_config_and_overflow_guards);
    RUN_TEST(test_adversarial_reinit_recommit_and_out_of_range_ids);

    std::cout << "ALL TESTS PASSED (" << g_tests_passed << " tests)\n";
    return 0;
}
