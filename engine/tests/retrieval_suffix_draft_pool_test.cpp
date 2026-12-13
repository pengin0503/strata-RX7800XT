// engine/tests/retrieval_suffix_draft_pool_test.cpp
//
// Standalone C++20 unit tests for Pack 25 Lane 3 — SOTA Inference Import (Wave 7-1):
// Retrieval Suffix Draft Pool (REST / SuffixDecoding-style zero-GPU-overhead
// suffix-match & rolling-hash retrieval drafter on Zen 5 L2/L3).

#include "strata/core/retrieval_suffix_draft_pool.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset.
    set_env_var(kRetrievalSuffixEnvToggle, nullptr);
    set_env_var(kRetrievalSuffixEnvHcQ8, nullptr);
    set_env_var(kRetrievalSuffixEnvKvFp8, nullptr);
    CHECK(!retrieval_suffix_draft_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kRetrievalSuffixEnvToggle, "1");
    CHECK(retrieval_suffix_draft_enabled());

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kRetrievalSuffixEnvToggle, "0");
    CHECK(!retrieval_suffix_draft_enabled());

    set_env_var(kRetrievalSuffixEnvToggle, "true");
    CHECK(!retrieval_suffix_draft_enabled());

    set_env_var(kRetrievalSuffixEnvToggle, "");
    CHECK(!retrieval_suffix_draft_enabled());

    // Repeated re-enable works live.
    set_env_var(kRetrievalSuffixEnvToggle, "1");
    CHECK(retrieval_suffix_draft_enabled());

    // Verify *_if_enabled APIs honor live toggle.
    RetrievalSuffixDraftPool pool;
    const std::vector<std::int32_t> seq = {10, 20, 30, 40, 50};
    const std::vector<std::int32_t> ctx = {10, 20};

    set_env_var(kRetrievalSuffixEnvToggle, "0");
    CHECK(pool.ingest_tokens_if_enabled(seq) == RetrievalSuffixStatus::FeatureDisabled);
    const auto off_chain = pool.propose_draft_chain_if_enabled(ctx);
    CHECK(off_chain.status == RetrievalSuffixStatus::FeatureDisabled);
    CHECK(off_chain.zero_ssd_pass);
    CHECK(off_chain.zero_gpu_overhead);
    const auto off_tree = pool.propose_draft_tree_if_enabled(ctx);
    CHECK(off_tree.status == RetrievalSuffixStatus::FeatureDisabled);

    set_env_var(kRetrievalSuffixEnvToggle, "1");
    CHECK(pool.ingest_tokens_if_enabled(seq) == RetrievalSuffixStatus::Ok);
    const auto on_chain = pool.propose_draft_chain_if_enabled(ctx);
    CHECK(on_chain.status == RetrievalSuffixStatus::Ok);
    CHECK(on_chain.tokens == std::vector<std::int32_t>({30, 40, 50}));
    const auto on_tree = pool.propose_draft_tree_if_enabled(ctx);
    CHECK(on_tree.status == RetrievalSuffixStatus::Ok);
    CHECK(!on_tree.nodes.empty());

    set_env_var(kRetrievalSuffixEnvToggle, nullptr);
    ++g_tests_passed;
}

void test_policy_invariants_and_zero_ssd_pass() {
    using namespace strata::core;

    // Compile-time invariants verified by static_assert, plus runtime env guards.
    set_env_var(kRetrievalSuffixEnvToggle, "1");
    set_env_var(kRetrievalSuffixEnvHcQ8, "0");
    set_env_var(kRetrievalSuffixEnvKvFp8, "0");
    CHECK(retrieval_suffix_hc_q8_policy_ok());
    CHECK(retrieval_suffix_kv_fp8_policy_ok());
    CHECK(retrieval_suffix_runtime_invariants_ok());

    RetrievalSuffixDraftPool pool;
    const std::vector<std::int32_t> seq = {1, 2, 3, 4};

    // STRATA_HC_Q8=1 must be rejected.
    set_env_var(kRetrievalSuffixEnvHcQ8, "1");
    CHECK(!retrieval_suffix_hc_q8_policy_ok());
    CHECK(!retrieval_suffix_runtime_invariants_ok());
    CHECK(pool.ingest_tokens_if_enabled(seq) == RetrievalSuffixStatus::PolicyViolation);
    CHECK(pool.propose_draft_chain_if_enabled(seq).status ==
          RetrievalSuffixStatus::PolicyViolation);
    CHECK(pool.propose_draft_tree_if_enabled(seq).status ==
          RetrievalSuffixStatus::PolicyViolation);
    set_env_var(kRetrievalSuffixEnvHcQ8, "0");

    // STRATA_KV_FP8=1 must be rejected.
    set_env_var(kRetrievalSuffixEnvKvFp8, "1");
    CHECK(!retrieval_suffix_kv_fp8_policy_ok());
    CHECK(!retrieval_suffix_runtime_invariants_ok());
    CHECK(pool.ingest_tokens_if_enabled(seq) == RetrievalSuffixStatus::PolicyViolation);
    set_env_var(kRetrievalSuffixEnvKvFp8, nullptr);
    set_env_var(kRetrievalSuffixEnvHcQ8, nullptr);
    set_env_var(kRetrievalSuffixEnvToggle, nullptr);

    // 0-SSD PASS: disk spill config must be strictly rejected.
    RetrievalSuffixConfig spill_cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
    spill_cfg.allow_disk_spill = true;
    CHECK(retrieval_suffix_validate_config(spill_cfg) ==
          RetrievalSuffixStatus::DiskSpillForbidden);
    RetrievalSuffixDraftPool spill_pool(spill_cfg);
    CHECK(spill_pool.config_status() == RetrievalSuffixStatus::DiskSpillForbidden);
    CHECK(spill_pool.ingest_tokens(seq) == RetrievalSuffixStatus::DiskSpillForbidden);

    RetrievalSuffixConfig tier_cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
    tier_cfg.budget_tier = RetrievalSuffixCacheBudgetTier::DiskSpillForbidden;
    CHECK(retrieval_suffix_validate_config(tier_cfg) ==
          RetrievalSuffixStatus::DiskSpillForbidden);

    ++g_tests_passed;
}

void test_zen5_l2_l3_budget_presets_and_validation() {
    using namespace strata::core;

    constexpr auto l2_cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
    CHECK(retrieval_suffix_validate_config(l2_cfg) == RetrievalSuffixStatus::Ok);
    CHECK(l2_cfg.estimated_memory_bytes() <= kRetrievalSuffixZen5L2PerCoreBytes);
    CHECK(l2_cfg.estimated_memory_bytes() == (16384ULL * 8ULL) + (4096ULL * 128ULL));

    RetrievalSuffixDraftPool l2_pool(l2_cfg);
    CHECK(l2_pool.config_status() == RetrievalSuffixStatus::Ok);
    CHECK(l2_pool.within_l2_budget());
    CHECK(l2_pool.within_l3_budget());

    constexpr auto l3_cfg = RetrievalSuffixConfig::zen5_l3_coding_preset();
    CHECK(retrieval_suffix_validate_config(l3_cfg) == RetrievalSuffixStatus::Ok);
    CHECK(l3_cfg.estimated_memory_bytes() <= kRetrievalSuffixZen5L3Bytes);
    CHECK(l3_cfg.estimated_memory_bytes() > kRetrievalSuffixZen5L2PerCoreBytes);

    RetrievalSuffixDraftPool l3_pool(l3_cfg);
    CHECK(l3_pool.config_status() == RetrievalSuffixStatus::Ok);
    CHECK(!l3_pool.within_l2_budget());
    CHECK(l3_pool.within_l3_budget());

    // Budget exceeded check for L2 tier.
    RetrievalSuffixConfig over_l2 = l2_cfg;
    over_l2.hash_bucket_count = 16384;  // 2 MiB > 1 MiB L2
    CHECK(retrieval_suffix_validate_config(over_l2) == RetrievalSuffixStatus::BudgetExceeded);

    // Non-power-of-two bucket count rejected.
    RetrievalSuffixConfig bad_pow2 = l2_cfg;
    bad_pow2.hash_bucket_count = 3000;
    CHECK(retrieval_suffix_validate_config(bad_pow2) == RetrievalSuffixStatus::InvalidConfig);

    // Invalid match lengths rejected.
    RetrievalSuffixConfig bad_len = l2_cfg;
    bad_len.min_match_len = 8;
    bad_len.max_match_len = 4;
    CHECK(retrieval_suffix_validate_config(bad_len) == RetrievalSuffixStatus::InvalidConfig);

    ++g_tests_passed;
}

void test_longest_suffix_match_priority() {
    using namespace strata::core;

    RetrievalSuffixDraftPool pool(RetrievalSuffixConfig::zen5_l2_hot_preset());

    // Pattern 1: short suffix [100, 101] -> [201, 202, 203] (repeated 3 times)
    for (int i = 0; i < 3; ++i) {
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{9, 100, 101, 201, 202, 203}) ==
              RetrievalSuffixStatus::Ok);
    }

    // Pattern 2: longer 4-token suffix [98, 99, 100, 101] -> [301, 302, 303] (occurs once)
    pool.mark_sequence_boundary();
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{98, 99, 100, 101, 301, 302, 303}) ==
          RetrievalSuffixStatus::Ok);

    // Query with 4-token suffix must prefer longest match (len=4) over more frequent len=2.
    const std::vector<std::int32_t> ctx_long = {77, 98, 99, 100, 101};
    const auto long_res = pool.propose_draft_chain(ctx_long, 4);
    CHECK(long_res.status == RetrievalSuffixStatus::Ok);
    CHECK(long_res.matched_suffix_len == 4);
    CHECK(long_res.tokens == std::vector<std::int32_t>({301, 302, 303}));
    CHECK(long_res.support_frequency == 1);

    // Query with only [55, 100, 101] falls back to len=2 and picks the 3x frequent continuation.
    const std::vector<std::int32_t> ctx_short = {55, 100, 101};
    const auto short_res = pool.propose_draft_chain(ctx_short, 3);
    CHECK(short_res.status == RetrievalSuffixStatus::Ok);
    CHECK(short_res.matched_suffix_len == 2);
    CHECK(short_res.tokens == std::vector<std::int32_t>({201, 202, 203}));
    CHECK(short_res.support_frequency == 3);

    ++g_tests_passed;
}

void test_frequency_and_recency_ranking() {
    using namespace strata::core;

    // 1. Frequency dominance when occurrences are close in recency.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.frequency_weight = 2.0;
        cfg.recency_weight = 0.5;
        RetrievalSuffixDraftPool pool(cfg);

        // Candidate A: [10, 11] -> [501, 502] appears 4 times.
        for (int i = 0; i < 4; ++i) {
            pool.mark_sequence_boundary();
            CHECK(pool.ingest_tokens(std::vector<std::int32_t>{10, 11, 501, 502}) ==
                  RetrievalSuffixStatus::Ok);
        }
        // Candidate B: [10, 11] -> [601, 602] appears 1 time (slightly more recent).
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{10, 11, 601, 602}) ==
              RetrievalSuffixStatus::Ok);

        const auto res = pool.propose_draft_chain(std::vector<std::int32_t>{10, 11}, 2);
        CHECK(res.status == RetrievalSuffixStatus::Ok);
        CHECK(res.tokens == std::vector<std::int32_t>({501, 502}));
        CHECK(res.support_frequency == 4);
        CHECK(res.candidate_count == 2);
    }

    // 2. Recency dominance when frequencies are equal.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.recency_half_life_tokens = 32.0;
        RetrievalSuffixDraftPool pool(cfg);

        // Older occurrence: [20, 21] -> [701, 702].
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{20, 21, 701, 702}) ==
              RetrievalSuffixStatus::Ok);
        // Filler tokens to age the older occurrence.
        pool.mark_sequence_boundary();
        std::vector<std::int32_t> filler(120, 999);
        CHECK(pool.ingest_tokens(filler) == RetrievalSuffixStatus::Ok);

        // Recent occurrence: [20, 21] -> [801, 802].
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{20, 21, 801, 802}) ==
              RetrievalSuffixStatus::Ok);

        const auto res = pool.propose_draft_chain(std::vector<std::int32_t>{20, 21}, 2);
        CHECK(res.status == RetrievalSuffixStatus::Ok);
        CHECK(res.tokens == std::vector<std::int32_t>({801, 802}));
        CHECK(res.support_frequency == 1);
        CHECK(res.candidate_count == 2);
    }

    ++g_tests_passed;
}

void test_multi_branch_draft_tree() {
    using namespace strata::core;

    RetrievalSuffixDraftPool pool(RetrievalSuffixConfig::zen5_l2_hot_preset());

    // Prefix [1, 2, 3] branches into 3 distinct continuations:
    //   Branch A (3x): [10, 20, 30]
    //   Branch B (2x): [10, 21, 31]  (shares depth-1 token 10 with Branch A!)
    //   Branch C (1x): [11, 22, 32]
    for (int i = 0; i < 3; ++i) {
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{1, 2, 3, 10, 20, 30}) ==
              RetrievalSuffixStatus::Ok);
    }
    for (int i = 0; i < 2; ++i) {
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{1, 2, 3, 10, 21, 31}) ==
              RetrievalSuffixStatus::Ok);
    }
    pool.mark_sequence_boundary();
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{1, 2, 3, 11, 22, 32}) ==
          RetrievalSuffixStatus::Ok);

    const auto tree = pool.propose_draft_tree(std::vector<std::int32_t>{1, 2, 3}, 3, 16, 4);
    CHECK(tree.status == RetrievalSuffixStatus::Ok);
    CHECK(tree.longest_matched_suffix_len == 3);
    CHECK(tree.max_depth_reached == 3);
    CHECK(tree.unique_continuation_paths == 3);
    // Total unique trie nodes: depth1={10,11} (2), depth2={20,21,22} (3), depth3={30,31,32} (3) => 8.
    CHECK(tree.nodes.size() == 8);
    CHECK(tree.zero_ssd_pass);
    CHECK(tree.zero_gpu_overhead);

    // Verify prefix-closed topological ordering: every parent_index < node_id.
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        CHECK(n.node_id == static_cast<std::uint32_t>(i));
        if (n.depth == 1) {
            CHECK(n.parent_index == kRetrievalSuffixNoParent);
        } else {
            CHECK(n.parent_index >= 0);
            CHECK(static_cast<std::size_t>(n.parent_index) < i);
            CHECK(tree.nodes[static_cast<std::size_t>(n.parent_index)].depth + 1U == n.depth);
        }
    }

    // Best chain must be Branch A: [10, 20, 30].
    CHECK(tree.extract_best_chain() == std::vector<std::int32_t>({10, 20, 30}));

    // Node limit cap must be strictly respected.
    const auto capped_tree = pool.propose_draft_tree(std::vector<std::int32_t>{1, 2, 3}, 3, 4, 2);
    CHECK(capped_tree.status == RetrievalSuffixStatus::Ok);
    CHECK(capped_tree.nodes.size() == 4);

    ++g_tests_passed;
}

void test_sequence_boundary_isolation() {
    using namespace strata::core;

    RetrievalSuffixDraftPool pool(RetrievalSuffixConfig::zen5_l2_hot_preset());

    // Sequence 1 ends with [40, 41].
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{39, 40, 41}) ==
          RetrievalSuffixStatus::Ok);
    pool.mark_sequence_boundary();
    // Sequence 2 starts with [42, 43, 44].
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{42, 43, 44}) ==
          RetrievalSuffixStatus::Ok);

    // Querying [40, 41] MUST NOT bleed across boundary into [42, 43, 44].
    const auto cross_cont = pool.propose_draft_chain(std::vector<std::int32_t>{40, 41}, 4);
    CHECK(cross_cont.status == RetrievalSuffixStatus::NoMatch);

    // Querying cross-boundary suffix [41, 42] MUST NOT match.
    const auto cross_suffix = pool.propose_draft_chain(std::vector<std::int32_t>{41, 42}, 4);
    CHECK(cross_suffix.status == RetrievalSuffixStatus::NoMatch);

    ++g_tests_passed;
}

void test_ring_eviction_and_stale_reclamation() {
    using namespace strata::core;

    RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
    cfg.token_ring_capacity = 32;  // Small ring to trigger wraparound eviction quickly.
    cfg.hash_bucket_count = 64;
    cfg.min_match_len = 2;
    cfg.max_match_len = 6;
    RetrievalSuffixDraftPool pool(cfg);
    CHECK(pool.config_status() == RetrievalSuffixStatus::Ok);

    // Ingest an early unique pattern at positions 1..6.
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{7001, 7002, 7003, 7004, 7005, 7006}) ==
          RetrievalSuffixStatus::Ok);

    // Verify it matches before eviction.
    const auto pre_evict = pool.propose_draft_chain(std::vector<std::int32_t>{7001, 7002, 7003}, 3);
    CHECK(pre_evict.status == RetrievalSuffixStatus::Ok);
    CHECK(pre_evict.tokens == std::vector<std::int32_t>({7004, 7005, 7006}));

    // Push 64 new tokens to completely overwrite the 32-token ring.
    pool.mark_sequence_boundary();
    std::vector<std::int32_t> stream;
    stream.reserve(64);
    for (std::int32_t i = 0; i < 64; ++i) {
        stream.push_back(10000 + i);
    }
    CHECK(pool.ingest_tokens(stream) == RetrievalSuffixStatus::Ok);

    // Also ingest a fresh recent pattern still inside the ring.
    pool.mark_sequence_boundary();
    CHECK(pool.ingest_tokens(std::vector<std::int32_t>{8001, 8002, 8003, 8004}) ==
          RetrievalSuffixStatus::Ok);

    const auto st = pool.stats();
    CHECK(st.ring_evictions > 0);
    CHECK(st.live_tokens_in_ring == 32);

    // Early pattern MUST be evicted and return NoMatch (never corrupted wrapped tokens).
    const auto post_evict = pool.propose_draft_chain(std::vector<std::int32_t>{7001, 7002, 7003}, 3);
    CHECK(post_evict.status == RetrievalSuffixStatus::NoMatch);

    // Fresh pattern MUST still match.
    const auto fresh_res = pool.propose_draft_chain(std::vector<std::int32_t>{8001, 8002}, 2);
    CHECK(fresh_res.status == RetrievalSuffixStatus::Ok);
    CHECK(fresh_res.tokens == std::vector<std::int32_t>({8003, 8004}));

    // Proactive pruning reclaims stale postings without hurting live matches.
    const std::size_t pruned = pool.prune_evicted_postings();
    CHECK(pruned > 0);
    const auto after_prune = pool.propose_draft_chain(std::vector<std::int32_t>{8001, 8002}, 2);
    CHECK(after_prune.status == RetrievalSuffixStatus::Ok);
    CHECK(after_prune.tokens == std::vector<std::int32_t>({8003, 8004}));

    ++g_tests_passed;
}

void test_bucket_overflow_eviction_and_telemetry() {
    using namespace strata::core;

    RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
    cfg.token_ring_capacity = 256;
    cfg.hash_bucket_count = 16;  // Small bucket count to force bucket evictions
    RetrievalSuffixDraftPool pool(cfg);

    // Repeat the same suffix 20 times (> 2 * kRetrievalSuffixBucketSlots = 16) with distinct continuations.
    for (std::int32_t i = 0; i < 20; ++i) {
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{50, 51, 1000 + i}) ==
              RetrievalSuffixStatus::Ok);
    }

    const auto st_mid = pool.stats();
    CHECK(st_mid.bucket_evictions >= 4);

    // Most recent occurrence (1019) must be retained and ranked #1.
    const auto chain = pool.propose_draft_chain(std::vector<std::int32_t>{50, 51}, 1);
    CHECK(chain.status == RetrievalSuffixStatus::Ok);
    CHECK(chain.tokens == std::vector<std::int32_t>({1019}));

    // Telemetry and reset checks.
    pool.record_verification_outcome(8, 6);
    pool.record_verification_outcome(4, 10);  // Clamped to drafted=4
    const auto st = pool.stats();
    CHECK(st.total_drafted_tokens == 12);
    CHECK(st.total_accepted_tokens == 10);
    CHECK(approx_eq(st.acceptance_rate(), 10.0 / 12.0));
    CHECK(approx_eq(st.hit_rate(), 1.0));
    CHECK(st.zero_ssd_pass);
    CHECK(st.zero_gpu_overhead);

    pool.reset();
    const auto st_reset = pool.stats();
    CHECK(st_reset.total_tokens_ingested == 0);
    CHECK(st_reset.total_proposals == 0);
    CHECK(st_reset.ring_evictions == 0);
    CHECK(pool.propose_draft_chain(std::vector<std::int32_t>{50, 51}, 1).status ==
          RetrievalSuffixStatus::NoMatch);

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;

    // Regression 1: Unvalidated RetrievalSuffixCacheBudgetTier enum rejected fail-closed.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.budget_tier = static_cast<RetrievalSuffixCacheBudgetTier>(99);
        CHECK(retrieval_suffix_validate_config(cfg) == RetrievalSuffixStatus::InvalidConfig);
        RetrievalSuffixDraftPool pool(cfg);
        CHECK(pool.config_status() == RetrievalSuffixStatus::InvalidConfig);
    }

    // Regression 2: 64-bit overflow in estimated_memory_bytes() rejected even with UINT64_MAX budget.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.budget_tier = RetrievalSuffixCacheBudgetTier::CustomRamOnly;
        cfg.memory_budget_bytes = std::numeric_limits<std::uint64_t>::max();
        cfg.hash_bucket_count = static_cast<std::size_t>(1ULL << 57);  // (1<<57)*128 wraps uint64_t!
        std::uint64_t checked_bytes = 0;
        CHECK(!cfg.estimated_memory_bytes_checked(checked_bytes));
        CHECK(cfg.estimated_memory_bytes() == std::numeric_limits<std::uint64_t>::max());
        CHECK(retrieval_suffix_validate_config(cfg) == RetrievalSuffixStatus::BudgetExceeded);
    }

    // Regression 3: Unbounded max_draft_tokens / max_tree_nodes / max_branching_factor rejected,
    // and oversized per-call max_draft_tokens override capped safely without OOM.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.max_draft_tokens = (1ULL << 20) + 1ULL;
        CHECK(retrieval_suffix_validate_config(cfg) == RetrievalSuffixStatus::InvalidConfig);

        cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.max_tree_nodes = (1ULL << 20) + 1ULL;
        CHECK(retrieval_suffix_validate_config(cfg) == RetrievalSuffixStatus::InvalidConfig);

        cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.max_branching_factor = (1ULL << 20) + 1ULL;
        CHECK(retrieval_suffix_validate_config(cfg) == RetrievalSuffixStatus::InvalidConfig);

        // Large max_draft_tokens override on a valid pool is safely bounded.
        RetrievalSuffixConfig small_cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        small_cfg.token_ring_capacity = 32;
        small_cfg.hash_bucket_count = 64;
        RetrievalSuffixDraftPool pool(small_cfg);
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{1, 2, 3, 4, 5}) == RetrievalSuffixStatus::Ok);
        const auto chain = pool.propose_draft_chain(
            std::vector<std::int32_t>{1, 2}, std::numeric_limits<std::size_t>::max());
        CHECK(chain.status == RetrievalSuffixStatus::Ok);
        CHECK(chain.tokens == std::vector<std::int32_t>({3, 4, 5}));
    }

    // Regression 4: Extreme finite weights do not produce +Inf/NaN scores, extract_best_chain
    // handles NaN node scores safely, and record_verification_outcome saturates without wraparound.
    {
        RetrievalSuffixConfig cfg = RetrievalSuffixConfig::zen5_l2_hot_preset();
        cfg.frequency_weight = 1e308;
        cfg.recency_weight = 1e308;
        RetrievalSuffixDraftPool pool(cfg);
        CHECK(pool.config_status() == RetrievalSuffixStatus::Ok);
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{10, 20, 30, 40}) == RetrievalSuffixStatus::Ok);
        pool.mark_sequence_boundary();
        CHECK(pool.ingest_tokens(std::vector<std::int32_t>{10, 20, 31, 41}) == RetrievalSuffixStatus::Ok);

        const auto chain = pool.propose_draft_chain(std::vector<std::int32_t>{10, 20}, 2);
        CHECK(chain.status == RetrievalSuffixStatus::Ok);
        CHECK(std::isfinite(chain.confidence_score));

        const auto tree = pool.propose_draft_tree(std::vector<std::int32_t>{10, 20}, 2, 8, 4);
        CHECK(tree.status == RetrievalSuffixStatus::Ok);
        for (const auto& n : tree.nodes) {
            CHECK(std::isfinite(n.score));
        }

        // Manually inject NaN score into a tree copy and verify extract_best_chain still works.
        RetrievalSuffixDraftTree nan_tree = tree;
        nan_tree.nodes[0].score = std::numeric_limits<double>::quiet_NaN();
        CHECK(!nan_tree.extract_best_chain().empty());

        // Saturating verification counters.
        pool.record_verification_outcome(std::numeric_limits<std::size_t>::max(),
                                         std::numeric_limits<std::size_t>::max());
        pool.record_verification_outcome(100, 50);
        const auto st = pool.stats();
        CHECK(st.total_drafted_tokens == std::numeric_limits<std::uint64_t>::max());
        CHECK(st.total_accepted_tokens == std::numeric_limits<std::uint64_t>::max());
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_policy_invariants_and_zero_ssd_pass();
    test_zen5_l2_l3_budget_presets_and_validation();
    test_longest_suffix_match_priority();
    test_frequency_and_recency_ranking();
    test_multi_branch_draft_tree();
    test_sequence_boundary_isolation();
    test_ring_eviction_and_stale_reclamation();
    test_bucket_overflow_eviction_and_telemetry();
    test_adversarial_regressions();

    std::cout << "ALL " << g_tests_passed
              << " retrieval_suffix_draft_pool tests PASSED.\n";
    return 0;
}
