// engine/tests/radix_prefix_cache_test.cpp
//
// Standalone C++20 unit test suite for Pack 19 Lane 4:
// SGLang RadixAttention + HiCache Two-Tier VRAM / Pinned DDR5 RAM Prefix Cache.

#include "strata/core/radix_prefix_cache.hpp"
#include "../src/glimmer/glimmer_continuous_batch_manager.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <numeric>
#include <vector>

// Fail host allocations at every publication point of a partial-edge split.
static int radix_fault=-1;
void* operator new(std::size_t n) {
    if (!radix_fault) throw std::bad_alloc{};
    if (radix_fault>0) --radix_fault;
    if (void* p=std::malloc(n?n:1)) return p;
    throw std::bad_alloc{};
}
void operator delete(void* p) noexcept {std::free(p);}
void operator delete(void* p,std::size_t) noexcept {std::free(p);}
namespace {

using namespace strata::core;

int g_tests_run = 0;
int g_tests_passed = 0;
int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

std::vector<BlockId> make_blocks(std::size_t count, BlockId start = 100u) {
    std::vector<BlockId> blocks(count);
    for (std::size_t i = 0u; i < count; ++i) {
        blocks[i] = start + static_cast<BlockId>(i);
    }
    return blocks;
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    ++g_tests_run;
    const int before = g_failures;
    fn();
    if (g_failures == before) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s (%d failed check(s))\n", name, g_failures - before);
    }
}

// ---------------------------------------------------------------------------
// 1. Dynamic Environment Toggle (NEVER static-const cached; default OFF)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    static_assert(kRadixPrefixCacheZeroSsdPass, "0-SSD PASS invariant must be true");
    static_assert(kRadixSingleGpuVramGiB == 16u);
    static_assert(kRadixDualGpuVramGiB == 28u);

    set_env_var(kEnvRadixPrefixCache, nullptr);
    CHECK(!radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "");
    CHECK(!radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "0");
    CHECK(!radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "false");
    CHECK(!radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "invalid");
    CHECK(!radix_prefix_cache_enabled());

    // Dynamically flip ON -> OFF -> ON -> OFF at runtime.
    set_env_var(kEnvRadixPrefixCache, "1");
    CHECK(radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "0");
    CHECK(!radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "true");
    CHECK(radix_prefix_cache_enabled());

    set_env_var(kEnvRadixPrefixCache, "on");
    CHECK(radix_prefix_cache_enabled());

    // Verify env-gated cache instance reacts dynamically.
    RadixPrefixCache cache(RadixPrefixCacheConfig::from_env(64u, 128u));
    CHECK(cache.is_active());
    const std::vector<TokenId> seq = {1, 2, 3, 4};
    const auto ins1 = cache.insert(seq, make_blocks(4u, 10u));
    CHECK(ins1.ok);
    CHECK(cache.match_prefix(seq).matched_tokens == 4u);

    set_env_var(kEnvRadixPrefixCache, "0");
    CHECK(!cache.is_active());
    const auto ins_off = cache.insert(std::vector<TokenId>{5, 6}, make_blocks(2u, 20u));
    CHECK(!ins_off.ok);
    CHECK(cache.match_prefix(seq).matched_tokens == 0u);

    set_env_var(kEnvRadixPrefixCache, "1");
    CHECK(cache.is_active());
    CHECK(cache.match_prefix(seq).matched_tokens == 4u);

    // Leave env clean.
    set_env_var(kEnvRadixPrefixCache, nullptr);
    CHECK(!radix_prefix_cache_enabled());
}

// ---------------------------------------------------------------------------
// 2. Exact Match & Duplicate Inserts
// ---------------------------------------------------------------------------
void test_exact_match_and_duplicate_insert() {
    RadixPrefixCache cache(64u, 128u);
    const std::vector<TokenId> seq = {10, 20, 30, 40, 50};
    const std::vector<BlockId> blks = {101, 102, 103, 104, 105};

    const auto ins1 = cache.insert(seq, blks, CacheTier::Vram);
    CHECK(ins1.ok);
    CHECK(ins1.inserted_tokens == 5u);
    CHECK(ins1.already_present_tokens == 0u);
    CHECK(ins1.node_id != kInvalidNodeId);
    CHECK(cache.vram_used_blocks() == 5u);
    CHECK(cache.ram_used_blocks() == 0u);

    // Duplicate insert must not allocate extra blocks or nodes.
    const std::size_t nodes_before = cache.node_count();
    const auto ins2 = cache.insert(seq, make_blocks(5u, 900u), CacheTier::Vram);
    CHECK(ins2.ok);
    CHECK(ins2.inserted_tokens == 0u);
    CHECK(ins2.already_present_tokens == 5u);
    CHECK(ins2.node_id == ins1.node_id);
    CHECK(cache.node_count() == nodes_before);
    CHECK(cache.vram_used_blocks() == 5u);

    // Exact prefix match returns original KV block IDs in VRAM.
    const auto match = cache.match_prefix(seq);
    CHECK(match.matched_tokens == 5u);
    CHECK(match.vram_matched_tokens == 5u);
    CHECK(match.ram_matched_tokens == 0u);
    CHECK(match.kv_blocks == blks);
    CHECK(match.vram_blocks == blks);
    CHECK(match.ram_blocks.empty());
    CHECK(match.last_node_id == ins1.node_id);
}

// ---------------------------------------------------------------------------
// 3. Partial Edge Split (on Insert and on Match) & NodeId Stability
// ---------------------------------------------------------------------------
void test_partial_edge_split() {
    RadixPrefixCache cache(64u, 128u);
    const std::vector<TokenId> seq_a = {1, 2, 3, 4, 5, 6};
    const std::vector<BlockId> blk_a = {11, 12, 13, 14, 15, 16};

    const auto ins_a = cache.insert(seq_a, blk_a);
    CHECK(ins_a.ok);
    CHECK(cache.vram_used_blocks() == 6u);

    // Insert diverging branch sharing [1, 2, 3] -> forces edge split at offset 3.
    const std::vector<TokenId> seq_b = {1, 2, 3, 99, 100};
    const std::vector<BlockId> blk_b = {11, 12, 13, 99, 100};
    const auto ins_b = cache.insert(seq_b, blk_b);
    CHECK(ins_b.ok);
    CHECK(ins_b.already_present_tokens == 3u);
    CHECK(ins_b.inserted_tokens == 2u);
    CHECK(cache.vram_used_blocks() == 8u);  // 3 shared + 3 suffix_a + 2 suffix_b

    // Original seq_a still matches all 6 tokens with original NodeId preserved!
    const auto ma = cache.match_prefix(seq_a);
    CHECK(ma.matched_tokens == 6u);
    CHECK(ma.kv_blocks == blk_a);
    CHECK(ma.last_node_id == ins_a.node_id);

    // seq_b matches all 5 tokens with shared prefix blocks + suffix_b blocks.
    const auto mb = cache.match_prefix(seq_b);
    CHECK(mb.matched_tokens == 5u);
    CHECK(mb.kv_blocks == blk_b);
    CHECK(mb.last_node_id == ins_b.node_id);

    // Partial match inside the shared edge [1, 2] triggers split on match_prefix.
    const auto mp = cache.match_prefix(std::vector<TokenId>{1, 2, 777});
    CHECK(mp.matched_tokens == 2u);
    CHECK((mp.kv_blocks == std::vector<BlockId>{11, 12}));
    CHECK(mp.last_node_id != kRootNodeId);
    CHECK(mp.last_node_id != ins_a.node_id);
    CHECK(cache.vram_used_blocks() == 8u);  // Splitting must not change block count.
}

// ---------------------------------------------------------------------------
// 4. Multi-Branch Prefix Sharing (System Prompt + Multiple User Turns)
// ---------------------------------------------------------------------------
void test_multi_branch_sharing() {
    RadixPrefixCache cache(128u, 256u);
    const std::vector<TokenId> sys_prompt = {100, 101, 102, 103};
    const std::vector<BlockId> sys_blks = {1, 2, 3, 4};

    const auto r_sys = cache.insert(sys_prompt, sys_blks);
    CHECK(r_sys.ok);
    CHECK(cache.vram_used_blocks() == 4u);

    // 4 distinct requests sharing the 4-token system prompt.
    for (int b = 0; b < 4; ++b) {
        std::vector<TokenId> req = sys_prompt;
        std::vector<BlockId> blks = sys_blks;
        req.push_back(200 + b * 10);
        req.push_back(201 + b * 10);
        blks.push_back(static_cast<BlockId>(50 + b * 2));
        blks.push_back(static_cast<BlockId>(51 + b * 2));

        const auto r = cache.insert(req, blks);
        CHECK(r.ok);
        CHECK(r.already_present_tokens == 4u);
        CHECK(r.inserted_tokens == 2u);
    }

    // Total blocks: 4 shared + 4 * 2 unique = 12 (not 4 * 6 = 24).
    CHECK(cache.vram_used_blocks() == 12u);

    // Querying a new request with the same system prompt reuses the 4 shared blocks.
    const auto m = cache.match_prefix(std::vector<TokenId>{100, 101, 102, 103, 999});
    CHECK(m.matched_tokens == 4u);
    CHECK(m.kv_blocks == sys_blks);
}

// ---------------------------------------------------------------------------
// 5. Pinned Node Protection & Double-Unpin Safety
// ---------------------------------------------------------------------------
void test_pinned_node_protection() {
    RadixPrefixCache cache(10u, 20u);

    // Invalid & root pin/unpin must fail safely.
    CHECK(!cache.pin(kInvalidNodeId));
    CHECK(!cache.pin(kRootNodeId));
    CHECK(!cache.pin(999999u));
    CHECK(!cache.unpin(kInvalidNodeId));
    CHECK(!cache.unpin(kRootNodeId));
    CHECK(!cache.unpin(999999u));

    const auto r1 = cache.insert(std::vector<TokenId>{1, 2, 3, 4}, make_blocks(4u, 10u));
    const auto r2 = cache.insert(std::vector<TokenId>{5, 6, 7, 8}, make_blocks(4u, 20u));
    CHECK(r1.ok && r2.ok);
    CHECK(cache.vram_used_blocks() == 8u);

    // Pin r1 twice (ref-counting).
    CHECK(cache.pin(r1.node_id));
    CHECK(cache.pin(r1.node_id));
    CHECK(cache.pin_count(r1.node_id) == 2u);

    // Touch r2 so r2 is newer than r1, then request eviction of 8 blocks:
    // r1 is pinned so ONLY r2 (4 blocks) can be demoted!
    (void)cache.match_prefix(std::vector<TokenId>{5, 6, 7, 8});
    const std::size_t freed = cache.evict_vram_to_ram(8u);
    CHECK(freed == 4u);
    CHECK(cache.node_tier(r1.node_id) == CacheTier::Vram);
    CHECK(cache.node_tier(r2.node_id) == CacheTier::PinnedRam);
    CHECK(cache.vram_used_blocks() == 4u);
    CHECK(cache.ram_used_blocks() == 4u);

    // Splitting a pinned node preserves pin protection on both prefix and suffix.
    const auto r1_branch = cache.insert(std::vector<TokenId>{1, 2, 99}, make_blocks(3u, 30u));
    CHECK(r1_branch.ok);
    CHECK(cache.pin_count(r1.node_id) == 2u);
    CHECK(cache.unpin(r1.node_id));
    CHECK(cache.pin_count(r1.node_id) == 1u);

    // Still pinned (count == 1): r1 cannot be evicted.
    const std::size_t freed_while_pinned = cache.evict_vram_to_ram(10u);
    CHECK(cache.node_tier(r1.node_id) == CacheTier::Vram);
    // r1_branch (1 block: {99}) was unpinned and demoted.
    CHECK(freed_while_pinned == 1u);

    // Final unpin releases r1; third unpin is a safe double-unpin no-op.
    CHECK(cache.unpin(r1.node_id));
    CHECK(cache.pin_count(r1.node_id) == 0u);
    CHECK(!cache.unpin(r1.node_id));  // Double-unpin guard!
    CHECK(cache.pin_count(r1.node_id) == 0u);

    // Now r1 and its split parent can both be demoted to RAM.
    const std::size_t freed_after_unpin = cache.evict_vram_to_ram(10u);
    CHECK(freed_after_unpin == 4u);
    CHECK(cache.vram_used_blocks() == 0u);
    CHECK(cache.ram_used_blocks() == 9u);
}

// ---------------------------------------------------------------------------
// 6. VRAM -> Pinned DDR5 RAM Demotion & RAM -> VRAM Promotion
// ---------------------------------------------------------------------------
void test_vram_ram_demotion_and_promotion() {
    // VRAM holds 8 blocks, Pinned DDR5 RAM holds 16 blocks.
    RadixPrefixCache cache(8u, 16u);

    const std::vector<TokenId> seq_a = {1, 2, 3, 4};
    const std::vector<TokenId> seq_b = {10, 20, 30, 40};
    const std::vector<TokenId> seq_c = {100, 200, 300, 400};

    const auto ra = cache.insert(seq_a, make_blocks(4u, 100u));
    const auto rb = cache.insert(seq_b, make_blocks(4u, 200u));
    CHECK(ra.ok && rb.ok);
    CHECK(cache.vram_used_blocks() == 8u);
    CHECK(cache.ram_used_blocks() == 0u);

    // Touch seq_a so seq_b is the coldest unpinned leaf.
    (void)cache.match_prefix(seq_a);

    // Inserting seq_c (4 blocks) exceeds VRAM cap (8): must demote seq_b to RAM.
    const auto rc = cache.insert(seq_c, make_blocks(4u, 300u));
    CHECK(rc.ok);
    CHECK(rc.inserted_tier == CacheTier::Vram);
    CHECK(cache.vram_used_blocks() == 8u);
    CHECK(cache.ram_used_blocks() == 4u);
    CHECK(cache.node_tier(rb.node_id) == CacheTier::PinnedRam);
    CHECK(cache.node_tier(ra.node_id) == CacheTier::Vram);
    CHECK(cache.node_tier(rc.node_id) == CacheTier::Vram);
    CHECK(cache.telemetry().evictions_to_ram == 4u);

    // Match seq_b -> hits in Pinned DDR5 RAM!
    const auto mb = cache.match_prefix(seq_b);
    CHECK(mb.matched_tokens == 4u);
    CHECK(mb.vram_matched_tokens == 0u);
    CHECK(mb.ram_matched_tokens == 4u);
    CHECK(mb.kv_blocks == make_blocks(4u, 200u));

    // Explicitly promote seq_b from RAM -> VRAM (demotes coldest VRAM leaf seq_c; seq_a was reused).
    const auto prom = cache.promote_to_vram(rb.node_id);
    CHECK(prom.ok);
    CHECK(prom.promoted_blocks == 4u);
    CHECK(prom.promoted_nodes == 1u);
    CHECK(prom.evicted_vram_blocks == 4u);
    CHECK(cache.node_tier(rb.node_id) == CacheTier::Vram);
    CHECK(cache.node_tier(rc.node_id) == CacheTier::PinnedRam);
    CHECK(cache.vram_used_blocks() == 8u);
    CHECK(cache.ram_used_blocks() == 4u);
    CHECK(cache.telemetry().promotions_to_vram == 4u);

    // Auto-promote on match_prefix brings seq_c back to VRAM.
    const auto mc_auto = cache.match_prefix(seq_c, /*auto_promote_to_vram=*/true);
    CHECK(mc_auto.matched_tokens == 4u);
    CHECK(mc_auto.ram_matched_tokens == 4u);  // Served from RAM on this lookup
    CHECK(cache.node_tier(rc.node_id) == CacheTier::Vram);  // Now promoted to VRAM!
    CHECK(cache.match_prefix(seq_c).vram_matched_tokens == 4u);
}

// ---------------------------------------------------------------------------
// 7. RAM Eviction When RAM Capacity Is Exceeded (0-SSD PASS: Discards Coldest)
// ---------------------------------------------------------------------------
void test_ram_eviction() {
    // VRAM = 4 blocks, RAM = 8 blocks.
    RadixPrefixCache cache(4u, 8u);

    const std::vector<TokenId> s1 = {1, 2, 3, 4};
    const std::vector<TokenId> s2 = {5, 6, 7, 8};
    const std::vector<TokenId> s3 = {9, 10, 11, 12};
    const std::vector<TokenId> s4 = {13, 14, 15, 16};

    const auto r1 = cache.insert(s1, make_blocks(4u, 10u));  // VRAM: s1
    const auto r2 = cache.insert(s2, make_blocks(4u, 20u));  // VRAM: s2, RAM: s1
    const auto r3 = cache.insert(s3, make_blocks(4u, 30u));  // VRAM: s3, RAM: s1, s2
    CHECK(r1.ok && r2.ok && r3.ok);
    CHECK(cache.vram_used_blocks() == 4u);
    CHECK(cache.ram_used_blocks() == 8u);
    CHECK(cache.telemetry().evictions_to_ram == 8u);
    CHECK(cache.telemetry().evictions_dropped == 0u);

    // Insert s4 -> demotes s3 to RAM, which exceeds RAM cap (8) -> drops coldest RAM leaf (s1)!
    const auto r4 = cache.insert(s4, make_blocks(4u, 40u));
    CHECK(r4.ok);
    CHECK(cache.vram_used_blocks() == 4u);
    CHECK(cache.ram_used_blocks() == 8u);
    CHECK(!cache.has_node(r1.node_id));
    CHECK(cache.has_node(r2.node_id));
    CHECK(cache.has_node(r3.node_id));
    CHECK(cache.has_node(r4.node_id));
    CHECK(cache.telemetry().evictions_dropped == 4u);

    // s1 is gone; s2 & s3 are in RAM; s4 is in VRAM.
    CHECK(cache.match_prefix(s1).matched_tokens == 0u);
    CHECK(cache.match_prefix(s2).ram_matched_tokens == 4u);
    CHECK(cache.match_prefix(s3).ram_matched_tokens == 4u);
    CHECK(cache.match_prefix(s4).vram_matched_tokens == 4u);

    // Explicit evict_ram discards coldest unpinned RAM leaf (s2 was touched before s3).
    const std::size_t dropped = cache.evict_ram(4u);
    CHECK(dropped == 4u);
    CHECK(!cache.has_node(r2.node_id));
    CHECK(cache.ram_used_blocks() == 4u);
    CHECK(cache.telemetry().evictions_dropped == 8u);
}

// ---------------------------------------------------------------------------
// 8. Telemetry Accuracy
// ---------------------------------------------------------------------------
void test_telemetry_accuracy() {
    RadixPrefixCache cache(8u, 16u);
    CHECK(cache.telemetry().hit_rate() == 0.0);

    const std::vector<TokenId> s1 = {1, 2, 3, 4};
    const std::vector<TokenId> s2 = {5, 6, 7, 8};
    const std::vector<TokenId> miss_seq = {99, 98, 97};

    CHECK(cache.insert(s1, make_blocks(4u, 10u)).ok);
    CHECK(cache.insert(s2, make_blocks(4u, 20u)).ok);

    // Lookup 1: miss
    CHECK(cache.match_prefix(miss_seq).matched_tokens == 0u);
    // Lookup 2: VRAM hit (4 tokens)
    CHECK(cache.match_prefix(s1).vram_matched_tokens == 4u);
    // Demote s2 (coldest) to RAM
    CHECK(cache.evict_vram_to_ram(4u) == 4u);
    // Lookup 3: RAM hit (4 tokens)
    CHECK(cache.match_prefix(s2).ram_matched_tokens == 4u);
    // Lookup 4: VRAM hit (4 tokens)
    CHECK(cache.match_prefix(s1).vram_matched_tokens == 4u);

    const auto& t = cache.telemetry();
    CHECK(t.total_lookups == 4u);
    CHECK(t.total_hits == 3u);
    CHECK(t.total_misses == 1u);
    CHECK(t.vram_hits == 2u);
    CHECK(t.ram_hits == 1u);
    CHECK(t.evictions_to_ram == 4u);
    CHECK(t.evictions_dropped == 0u);
    CHECK(t.prefix_tokens_reused == 12u);
    CHECK(t.vram_tokens_reused == 8u);
    CHECK(t.ram_tokens_reused == 4u);
    CHECK(std::fabs(t.hit_rate() - 0.75) < 1e-9);

    cache.reset_telemetry();
    CHECK(cache.telemetry().total_lookups == 0u);
    CHECK(cache.telemetry().hit_rate() == 0.0);
}

// ---------------------------------------------------------------------------
// 9. Edge Cases: Empty, Mismatch, Capacity=0, Deep Trees, Determinism
// ---------------------------------------------------------------------------
void test_edge_cases_and_deep_tree() {
    // 9a. Empty sequences & mismatched sizes.
    {
        RadixPrefixCache cache(16u, 32u);
        const auto ins_empty = cache.insert(std::vector<TokenId>{}, std::vector<BlockId>{});
        CHECK(ins_empty.ok);
        CHECK(ins_empty.node_id == kRootNodeId);
        CHECK(ins_empty.inserted_tokens == 0u);

        const auto ins_mismatch = cache.insert(std::vector<TokenId>{1, 2}, std::vector<BlockId>{10});
        CHECK(!ins_mismatch.ok);

        const auto match_empty = cache.match_prefix(std::vector<TokenId>{});
        CHECK(match_empty.matched_tokens == 0u);
        CHECK(match_empty.last_node_id == kRootNodeId);
    }

    // 9b. Capacity = 0 (both 0, or RAM=0, or VRAM=0).
    {
        RadixPrefixCache zero_both(0u, 0u);
        CHECK(!zero_both.insert(std::vector<TokenId>{1, 2}, make_blocks(2u)).ok);
        CHECK(zero_both.vram_used_blocks() == 0u);
        CHECK(zero_both.ram_used_blocks() == 0u);
        CHECK(zero_both.evict_vram_to_ram(10u) == 0u);
        CHECK(zero_both.evict_ram(10u) == 0u);

        // VRAM=4, RAM=0: eviction drops directly instead of writing to RAM/SSD.
        RadixPrefixCache zero_ram(4u, 0u);
        CHECK(zero_ram.insert(std::vector<TokenId>{1, 2, 3, 4}, make_blocks(4u, 1u)).ok);
        CHECK(zero_ram.insert(std::vector<TokenId>{5, 6, 7, 8}, make_blocks(4u, 5u)).ok);
        CHECK(zero_ram.vram_used_blocks() == 4u);
        CHECK(zero_ram.ram_used_blocks() == 0u);
        CHECK(zero_ram.telemetry().evictions_to_ram == 0u);
        CHECK(zero_ram.telemetry().evictions_dropped == 4u);

        // VRAM=0, RAM=8: inserts spill cleanly into Pinned DDR5 RAM.
        RadixPrefixCache zero_vram(0u, 8u);
        const auto r = zero_vram.insert(std::vector<TokenId>{1, 2, 3}, make_blocks(3u, 1u), CacheTier::Vram);
        CHECK(r.ok);
        CHECK(r.inserted_tier == CacheTier::PinnedRam);
        CHECK(zero_vram.vram_used_blocks() == 0u);
        CHECK(zero_vram.ram_used_blocks() == 3u);
    }

    // 9c. Deep tree (1,500 chained nodes) - verifies iterative traversal (no stack overflow).
    {
        constexpr std::size_t kDepth = 1500u;
        RadixPrefixCache cache(kDepth * 2u, kDepth * 2u);
        std::vector<TokenId> seq;
        std::vector<BlockId> blks;
        seq.reserve(kDepth);
        blks.reserve(kDepth);
        NodeId deepest_id = kRootNodeId;

        for (std::size_t i = 0u; i < kDepth; ++i) {
            seq.push_back(static_cast<TokenId>(i + 1u));
            blks.push_back(static_cast<BlockId>(1000u + i));
            const auto r = cache.insert(seq, blks);
            CHECK(r.ok);
            deepest_id = r.node_id;
        }
        CHECK(cache.vram_used_blocks() == kDepth);
        CHECK(cache.pin(deepest_id));
        CHECK(cache.evict_vram_to_ram(kDepth) == 0u);  // Entire chain protected by leaf pin!
        CHECK(cache.unpin(deepest_id));

        const auto m = cache.match_prefix(seq);
        CHECK(m.matched_tokens == kDepth);
        CHECK(m.last_node_id == deepest_id);
        CHECK(cache.evict_vram_to_ram(kDepth) == kDepth);
        CHECK(cache.vram_used_blocks() == 0u);
        CHECK(cache.ram_used_blocks() == kDepth);
    }
}

// ---------------------------------------------------------------------------
// 10. Adversarial Regressions: Skipped Non-Demotable VRAM Parent & Split Rollback
// ---------------------------------------------------------------------------
void test_adversarial_regressions() {
    // 10a. Non-demotable VRAM parent (size > ram_cap) with a RAM child must NOT
    //      wedge VRAM eviction when another evictable VRAM leaf exists.
    {
        RadixPrefixCache cache(/*vram_cap=*/10u, /*ram_cap=*/4u);
        const auto ra = cache.insert(std::vector<TokenId>{1, 2, 3, 4, 5}, make_blocks(5u, 10u), CacheTier::Vram);
        const auto rb = cache.insert(std::vector<TokenId>{1, 2, 3, 4, 5, 6, 7, 8, 9},
                                     make_blocks(9u, 10u), CacheTier::PinnedRam);
        const auto rc = cache.insert(std::vector<TokenId>{10, 11, 12, 13}, make_blocks(4u, 30u), CacheTier::Vram);
        CHECK(ra.ok && rb.ok && rc.ok);
        CHECK(cache.vram_used_blocks() == 9u);
        CHECK(cache.ram_used_blocks() == 4u);

        // ra (5 blocks) is older than rc (4 blocks) and has RAM child rb, so ra cannot
        // be demoted (> ram_cap=4) nor dropped (has child). Eviction MUST skip ra and evict rc!
        const std::size_t freed = cache.evict_vram_to_ram(4u);
        CHECK(freed == 4u);
        CHECK(cache.node_tier(ra.node_id) == CacheTier::Vram);
        CHECK(cache.node_tier(rc.node_id) == CacheTier::PinnedRam);
        CHECK(cache.vram_used_blocks() == 5u);
        CHECK(cache.ram_used_blocks() == 4u);
    }

    // 10b. Failed insert after partial edge overlap must roll back spurious split.
    {
        RadixPrefixCache cache(/*vram_cap=*/4u, /*ram_cap=*/0u);
        const auto ra = cache.insert(std::vector<TokenId>{1, 2, 3, 4}, make_blocks(4u, 10u), CacheTier::Vram);
        CHECK(ra.ok);
        CHECK(cache.pin(ra.node_id));
        const std::size_t nodes_before = cache.node_count();

        // VRAM is full of pinned blocks and RAM cap is 0 -> insert must fail without leaving a split node.
        const auto r_fail = cache.insert(std::vector<TokenId>{1, 2, 99}, make_blocks(3u, 50u), CacheTier::Vram);
        CHECK(!r_fail.ok);
        CHECK(cache.node_count() == nodes_before);
        CHECK(cache.vram_used_blocks() == 4u);
        CHECK(cache.pin_count(ra.node_id) == 1u);
        const auto ma = cache.match_prefix(std::vector<TokenId>{1, 2, 3, 4});
        CHECK(ma.matched_tokens == 4u);
        CHECK(ma.last_node_id == ra.node_id);
    }
}

void test_failed_split_remains_queryable() {
    const std::vector<TokenId> base{0,1,2,3,4,5}, branch{0,1,2,3,8,9};
    auto blocks=make_blocks(base.size());
    int faulted=0;
    for(int point=0;point<30;++point) {
        RadixPrefixCache cache(32,32);
        const auto first=cache.insert(base,blocks);
        CHECK(first.ok && cache.pin(first.node_id));
        bool threw=false;
        radix_fault=point;
        try { (void)cache.insert(branch,blocks); } catch(const std::bad_alloc&) {threw=true;}
        radix_fault=-1;
        if(!threw) break;
        ++faulted;
        const auto hit=cache.match_prefix(base);
        CHECK(hit.kv_blocks==blocks && hit.last_node_id==first.node_id);
        CHECK(cache.node_count()==2 && cache.pin_count(first.node_id)==1 && cache.total_used_blocks()==base.size());
        radix_fault=0;cache.clear();radix_fault=-1;
        CHECK(cache.node_count()==1 && cache.total_used_blocks()==0);
    }
    CHECK(faulted>0);
}
void test_handle_lifetime_and_prefetch_clock() {
    RadixPrefixCache cache(32,32);
    std::vector<TokenId> ids{2,3,4,5};
    const auto old=cache.insert(ids,make_blocks(4));
    CHECK(old.ok);
    cache.clear();
    const auto next=cache.insert(ids,make_blocks(4),CacheTier::PinnedRam);
    CHECK(next.ok && next.node_id!=old.node_id && !cache.pin(old.node_id));
    const auto match=cache.match_prefix(ids,true);
    CHECK(match.ram_matched_tokens==4 && cache.node_tier(next.node_id)==CacheTier::Vram);
}
void test_glimmer_publication_faults() {
    namespace gl=strata::glimmer;
    const std::vector<int32_t> a{1,2,3},b{8,9},branch{1,2,4,5};
    const std::vector<gl::kv::BlockId> pa{10,11,12},pb{80,90},pc{10,11,40,50};
    int failures=0, evicted_before_failure=0;
    for(int point=0;point<100;++point) {
        gl::radix::RadixPrefixCache cache({.page_tokens=1,.max_pages=5,.max_nodes=8});
        const auto donor=cache.insert_prefix(a,pa);
        CHECK(donor.ok && cache.pin_prefix(donor.leaf_node_id) && cache.insert_prefix(b,pb).ok);
        radix_fault=point;
        auto res=cache.insert_prefix(branch,pc);
        radix_fault=-1;
        CHECK(cache.match_prefix(a).matched_page_ids==pa);
        CHECK(cache.ref_count(donor.leaf_node_id)==1);
        CHECK(cache.stats().used_pages==5-res.freed_page_ids.size()+res.inserted_pages);
        CHECK(res.freed_page_ids.empty() ? cache.match_prefix(b).matched_page_ids==pb :
              res.freed_page_ids==pb && !cache.match_prefix(b).cache_hit);
        CHECK(cache.unpin_prefix(donor.leaf_node_id));
        while(cache.evict_lru_leaf()) {}
        CHECK(cache.stats().alive_nodes==1 && !cache.stats().used_pages);
        if(res.ok) break;
        ++failures;
        if(!res.freed_page_ids.empty()) ++evicted_before_failure;
    }
    CHECK(failures && evicted_before_failure);
    gl::cont_batch::ContinuousBatchConfig cfg{};
    int submit_faults=0;
    for(int point=0;point<20;++point) {
        gl::cont_batch::ContinuousBatchManager m(cfg);
        radix_fault=point;
        bool published=false;
        try {published=m.submit_request(7,64,0);} catch(const std::bad_alloc&) {}
        radix_fault=-1;
        if(published) break;
        ++submit_faults;
        CHECK(!m.stats().submitted_requests && !m.has_pending_work() && m.submit_request(7,64,0));
        m.run_until_idle(4);
        CHECK(m.stats().completed_requests==1);
    }
    CHECK(submit_faults);
}
void test_full_chunk_summary() {
    RadixPrefixCache cache(10000,0);
    std::vector<TokenId> a(4161,1),b=a; b[4096]=2;
    auto ids=make_blocks(a.size()); CHECK(cache.insert(a,ids).ok);
    CHECK(cache.insert(b,ids).ok);
    auto ma=cache.match_prefix(a),mb=cache.match_prefix(b);
    CHECK(ma.chunk_prefix.full_chunks==65 && mb.chunk_prefix.full_chunks==65);
    CHECK(ma.hit_bitmap.bits==UINT64_MAX && ma.leading_hit_chunks==64);
    CHECK(ma.chunk_prefix.rolling_hash!=mb.chunk_prefix.rolling_hash);
    CHECK(ma.chunk_prefix.tail_hash==mb.chunk_prefix.tail_hash && ma.chunk_prefix.tail_tokens==1);
    CHECK(cache.match_prefix(b).chunk_prefix.rolling_hash==mb.chunk_prefix.rolling_hash);
    a.resize(4096);
    auto exact=cache.match_prefix(a);
    CHECK(exact.hit_bitmap.bits==UINT64_MAX && exact.chunk_prefix.full_chunks==64 && !exact.chunk_prefix.tail_tokens);
}
}  // namespace

int main() {
    run_test("glimmer_publication_faults",test_glimmer_publication_faults);
    run_test("full_chunk_summary",test_full_chunk_summary);
    run_test("failed_split_remains_queryable",test_failed_split_remains_queryable);
    run_test("handle_lifetime_and_prefetch_clock",test_handle_lifetime_and_prefetch_clock);
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("exact_match_and_duplicate_insert", test_exact_match_and_duplicate_insert);
    run_test("partial_edge_split", test_partial_edge_split);
    run_test("multi_branch_sharing", test_multi_branch_sharing);
    run_test("pinned_node_protection", test_pinned_node_protection);
    run_test("vram_ram_demotion_and_promotion", test_vram_ram_demotion_and_promotion);
    run_test("ram_eviction", test_ram_eviction);
    run_test("telemetry_accuracy", test_telemetry_accuracy);
    run_test("edge_cases_and_deep_tree", test_edge_cases_and_deep_tree);
    run_test("adversarial_regressions", test_adversarial_regressions);

    std::printf("\nSummary: %d/%d tests passed (%d checks, %d failures)\n",
                g_tests_passed, g_tests_run, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
