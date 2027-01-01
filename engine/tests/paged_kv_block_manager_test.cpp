// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/paged_kv_block_manager_test.cpp
//
// Standalone C++20 unit test suite for strata::core::PagedKvBlockManager.

#include "strata/core/paged_kv_block_manager.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <cstdio>
#include <numeric>
#include <vector>

// Fault injection and logical heap traffic for CPU metadata, not model inference.
static long page_fail=-1;
static bool page_count=false;
static size_t page_calls=0, page_bytes=0;
void* operator new(size_t n) {
    if(page_count) { ++page_calls; page_bytes+=n; }
    if(!page_fail) throw std::bad_alloc{};
    if(page_fail>0) --page_fail;
    if(void* p=std::malloc(n?n:1)) return p;
    throw std::bad_alloc{};
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p,size_t) noexcept { std::free(p); }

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

// 1. Dynamic env toggle (never static-const cached, default OFF).
void test_dynamic_env_toggle() {
    set_env_var("STRATA_PAGED_KV_MANAGER", nullptr);
    assert(!paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "1");
    assert(paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "0");
    assert(!paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "  TrUe  ");
    assert(paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "false");
    assert(!paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "ON");
    assert(paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "off");
    assert(!paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "yes");
    assert(paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", "invalid_value");
    assert(!paged_kv_manager_enabled());

    set_env_var("STRATA_PAGED_KV_MANAGER", nullptr);
    assert(!paged_kv_manager_enabled());
}

// 2. Zero-fragmentation allocation/free round-trip.
void test_zero_fragmentation_round_trip() {
    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 12;
    cfg.secondary_gpu_blocks = 0;
    cfg.pinned_ram_blocks = 4;
    cfg.watermark_ratio = 0.0;
    cfg.enable_prefix_caching = false;

    PagedKvBlockManager mgr(cfg);
    assert(mgr.valid());
    assert(mgr.total_blocks() == 16);
    assert(mgr.free_blocks() == 16);
    assert(mgr.used_blocks() == 0);

    // Fill 100% of blocks across interleaved sequences (16 blocks = 256 tokens).
    assert(mgr.allocate_sequence(1, 48) == PagedKvStatus::Ok);   // 3 blocks
    assert(mgr.allocate_sequence(2, 65) == PagedKvStatus::Ok);   // 5 blocks (4*16 + 1)
    assert(mgr.allocate_sequence(3, 128) == PagedKvStatus::Ok);  // 8 blocks
    assert(mgr.used_blocks() == 16);
    assert(mgr.free_blocks() == 0);

    // Free middle sequence (non-contiguous blocks) and allocate a single sequence
    // spanning all 5 freed blocks — zero external fragmentation!
    assert(mgr.free_sequence(2) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 11);
    assert(mgr.free_blocks() == 5);

    assert(mgr.allocate_sequence(4, 80) == PagedKvStatus::Ok);  // 5 blocks
    assert(mgr.used_blocks() == 16);
    assert(mgr.free_blocks() == 0);

    // Append within partial block vs crossing block boundary.
    assert(mgr.free_sequence(1) == PagedKvStatus::Ok);     // frees 3 blocks
    assert(mgr.append_slots(4, 17) == PagedKvStatus::Ok);  // +2 blocks
    assert(mgr.get_sequence_tokens(4).value() == 97);
    assert(mgr.get_block_table(4).value().size() == 7);
    assert(mgr.used_blocks() == 15);
    assert(mgr.free_blocks() == 1);

    // Free everything and confirm zero leaks.
    assert(mgr.free_sequence(3) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(4) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 16);
    assert(mgr.active_sequence_count() == 0);
}

// 3. fork_sequence + cow_on_write ref-count transitions.
void test_fork_and_cow_transitions() {
    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 10;
    cfg.secondary_gpu_blocks = 0;
    cfg.pinned_ram_blocks = 0;
    cfg.watermark_ratio = 0.0;

    PagedKvBlockManager mgr(cfg);
    assert(mgr.allocate_sequence(10, 40) == PagedKvStatus::Ok);  // 3 blocks: 16, 16, 8
    assert(mgr.used_blocks() == 3);

    const auto orig_table = mgr.get_block_table(10).value();
    assert(orig_table.size() == 3);
    for (uint32_t bid : orig_table) {
        assert(mgr.get_block_meta(bid).value().ref_count == 1);
    }

    // Fork seq 10 -> 11 and 10 -> 12 (zero physical blocks allocated!).
    assert(mgr.fork_sequence(10, 11) == PagedKvStatus::Ok);
    assert(mgr.fork_sequence(10, 12) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 3);
    assert(mgr.stats().total_forks == 2);
    for (uint32_t bid : orig_table) {
        assert(mgr.get_block_meta(bid).value().ref_count == 3);
    }

    // CoW on logical block 1 of seq 11: ref_count 3 -> 2 on old, new private block ref_count == 1.
    PagedKvCowResult cow_res{};
    assert(mgr.cow_on_write(11, 1, &cow_res) == PagedKvStatus::Ok);
    assert(cow_res.copied);
    assert(cow_res.old_block_id == orig_table[1]);
    assert(cow_res.new_block_id != orig_table[1]);
    assert(mgr.used_blocks() == 4);
    assert(mgr.get_block_meta(orig_table[1]).value().ref_count == 2);
    assert(mgr.get_block_meta(cow_res.new_block_id).value().ref_count == 1);
    assert(mgr.get_block_table(11).value()[1] == cow_res.new_block_id);
    assert(mgr.get_block_table(10).value()[1] == orig_table[1]);
    assert(mgr.get_block_table(12).value()[1] == orig_table[1]);

    // Second cow_on_write on the same privately owned block (ref_count == 1) does NOT copy.
    PagedKvCowResult nocow_res{};
    assert(mgr.cow_on_write(11, 1, &nocow_res) == PagedKvStatus::Ok);
    assert(!nocow_res.copied);
    assert(nocow_res.old_block_id == cow_res.new_block_id);
    assert(nocow_res.new_block_id == cow_res.new_block_id);
    assert(mgr.used_blocks() == 4);

    // append_slots on forked seq 12 with partial tail block (8/16 tokens) triggers automatic CoW!
    assert(mgr.append_slots(12, 4) == PagedKvStatus::Ok);
    const auto table12 = mgr.get_block_table(12).value();
    assert(table12.size() == 3);
    assert(table12[2] != orig_table[2]);
    assert(mgr.get_block_meta(orig_table[2]).value().ref_count == 2);
    assert(mgr.get_block_meta(orig_table[2]).value().num_filled_tokens == 8);
    assert(mgr.get_block_meta(table12[2]).value().ref_count == 1);
    assert(mgr.get_block_meta(table12[2]).value().num_filled_tokens == 12);
    assert(mgr.used_blocks() == 5);

    // Free all 3 sequences -> all ref_counts drop to 0, zero leaks.
    assert(mgr.free_sequence(10) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(11) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(12) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 10);
}

// 4. Dual-GPU (PrimaryGpu RX 7800 XT + SecondaryGpu RTX 3060) + PinnedRam spillover (0-SSD PASS).
void test_dual_gpu_and_pinned_ram_spillover() {
    static_assert(kPagedKvZeroSsdPass, "Strictly 0-SSD PASS");

    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 32;
    cfg.primary_gpu_blocks = 4;    // RX 7800 XT
    cfg.secondary_gpu_blocks = 3;  // Optional RTX 3060
    cfg.pinned_ram_blocks = 5;     // Pinned DDR5 RAM
    cfg.watermark_ratio = 0.0;

    PagedKvBlockManager mgr(cfg);
    assert(mgr.valid());
    assert(mgr.total_blocks() == 12);

    // Allocate 10 blocks (320 tokens): 4 PrimaryGpu + 3 SecondaryGpu + 3 PinnedRam.
    assert(mgr.allocate_sequence(100, 320) == PagedKvStatus::Ok);
    const auto table = mgr.get_block_table(100).value();
    assert(table.size() == 10);

    for (size_t i = 0; i < 4; ++i) {
        assert(mgr.get_block_meta(table[i]).value().tier == PagedKvTier::PrimaryGpu);
    }
    for (size_t i = 4; i < 7; ++i) {
        assert(mgr.get_block_meta(table[i]).value().tier == PagedKvTier::SecondaryGpu);
    }
    for (size_t i = 7; i < 10; ++i) {
        assert(mgr.get_block_meta(table[i]).value().tier == PagedKvTier::PinnedRam);
    }

    const auto st = mgr.stats();
    assert(st.tiers[paged_kv_tier_index(PagedKvTier::PrimaryGpu)].used_blocks == 4);
    assert(st.tiers[paged_kv_tier_index(PagedKvTier::SecondaryGpu)].used_blocks == 3);
    assert(st.tiers[paged_kv_tier_index(PagedKvTier::PinnedRam)].used_blocks == 3);
    assert(st.tiers[paged_kv_tier_index(PagedKvTier::PinnedRam)].free_blocks == 2);

    // Single-GPU mode (secondary_gpu_blocks = 0) spills directly from PrimaryGpu to PinnedRam.
    PagedKvBlockConfig single_cfg{};
    single_cfg.block_tokens = 16;
    single_cfg.primary_gpu_blocks = 2;
    single_cfg.secondary_gpu_blocks = 0;
    single_cfg.pinned_ram_blocks = 3;
    PagedKvBlockManager single_mgr(single_cfg);
    assert(single_mgr.allocate_sequence(1, 64) == PagedKvStatus::Ok);  // 4 blocks
    const auto stbl = single_mgr.get_block_table(1).value();
    assert(single_mgr.get_block_meta(stbl[0]).value().tier == PagedKvTier::PrimaryGpu);
    assert(single_mgr.get_block_meta(stbl[1]).value().tier == PagedKvTier::PrimaryGpu);
    assert(single_mgr.get_block_meta(stbl[2]).value().tier == PagedKvTier::PinnedRam);
    assert(single_mgr.get_block_meta(stbl[3]).value().tier == PagedKvTier::PinnedRam);

    // allow_ram_spillover = false restricts allocation strictly to GPU tiers.
    PagedKvBlockConfig gpu_only_cfg = single_cfg;
    gpu_only_cfg.allow_ram_spillover = false;
    PagedKvBlockManager gpu_only_mgr(gpu_only_cfg);
    assert(gpu_only_mgr.allocate_sequence(1, 48) == PagedKvStatus::OutOfMemory);
    assert(gpu_only_mgr.used_blocks() == 0);
    assert(gpu_only_mgr.allocate_sequence(1, 32) == PagedKvStatus::Ok);
    assert(gpu_only_mgr.used_blocks() == 2);
}

// 5. OOM clean rollback with zero leaked blocks.
void test_oom_clean_rollback() {
    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 4;
    cfg.secondary_gpu_blocks = 0;
    cfg.pinned_ram_blocks = 2;
    cfg.watermark_ratio = 0.0;

    PagedKvBlockManager mgr(cfg);
    assert(mgr.allocate_sequence(1, 40) == PagedKvStatus::Ok);  // 3 blocks (16, 16, 8)
    assert(mgr.used_blocks() == 3);
    assert(mgr.free_blocks() == 3);

    // 5a. allocate_sequence OOM (requests 4 blocks when only 3 free).
    assert(mgr.allocate_sequence(2, 64) == PagedKvStatus::OutOfMemory);
    assert(!mgr.has_sequence(2));
    assert(mgr.used_blocks() == 3);
    assert(mgr.free_blocks() == 3);

    // 5b. append_slots OOM on a forked sequence requiring tail CoW (1 block) + 3 new blocks = 4 > 3 free.
    assert(mgr.fork_sequence(1, 2) == PagedKvStatus::Ok);
    const auto before_tbl2 = mgr.get_block_table(2).value();
    const uint32_t tail_bid = before_tbl2.back();
    assert(mgr.get_block_meta(tail_bid).value().ref_count == 2);

    // 40 tokens + 56 tokens = 96 tokens (6 blocks => +3 new blocks + 1 tail CoW = 4 blocks > 3 free).
    assert(mgr.append_slots(2, 56) == PagedKvStatus::OutOfMemory);
    assert(mgr.get_sequence_tokens(2).value() == 40);
    assert(mgr.get_block_table(2).value() == before_tbl2);
    assert(mgr.get_block_meta(tail_bid).value().ref_count == 2);
    assert(mgr.used_blocks() == 3);
    assert(mgr.free_blocks() == 3);

    // 5c. Fill remaining 3 blocks so 0 free remain, then cow_on_write must fail cleanly.
    assert(mgr.allocate_sequence(3, 48) == PagedKvStatus::Ok);
    assert(mgr.free_blocks() == 0);
    assert(mgr.cow_on_write(2, 0) == PagedKvStatus::OutOfMemory);
    assert(mgr.get_block_meta(before_tbl2[0]).value().ref_count == 2);
    assert(mgr.used_blocks() == 6);

    // Cleanup confirms zero leaks.
    assert(mgr.free_sequence(1) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(2) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(3) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 6);
    assert(mgr.stats().oom_rollbacks >= 3);
}

// 6. Content-hash prefix deduplication + LRU evictable cache reuse & eviction.
void test_content_hash_prefix_dedup_and_lru() {
    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 4;
    cfg.secondary_gpu_blocks = 0;
    cfg.pinned_ram_blocks = 0;
    cfg.watermark_ratio = 0.0;
    cfg.enable_prefix_caching = true;

    PagedKvBlockManager mgr(cfg);

    const std::vector<int32_t> prompt_a(16, 42);
    const std::vector<int32_t> prompt_b(16, 99);
    const uint64_t hash_a = paged_kv_hash_block(prompt_a.data(), prompt_a.size(), 0);
    const uint64_t hash_b = paged_kv_hash_block(prompt_b.data(), prompt_b.size(), hash_a);
    assert(hash_a != hash_b);

    // Sequence 1 allocates 2 full blocks + 1 partial block (40 tokens).
    assert(mgr.allocate_sequence(1, 40) == PagedKvStatus::Ok);
    assert(mgr.register_full_block_hash(1, 0, hash_a) == PagedKvStatus::Ok);
    assert(mgr.register_full_block_hash(1, 1, hash_b) == PagedKvStatus::Ok);
    // Partial block (block 2 has 8/16 tokens) must be rejected.
    assert(mgr.register_full_block_hash(1, 2, 0x1234ULL) == PagedKvStatus::InvalidArgument);

    const uint32_t canon_a = mgr.lookup_cached_block(hash_a).value();
    const uint32_t canon_b = mgr.lookup_cached_block(hash_b).value();
    assert(canon_a == mgr.get_block_table(1).value()[0]);
    assert(canon_b == mgr.get_block_table(1).value()[1]);

    // Live deduplication: Sequence 2 allocates 1 block and registers hash_a -> merges onto canon_a!
    assert(mgr.allocate_sequence(2, 16) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 4);
    assert(mgr.register_full_block_hash(2, 0, hash_a) == PagedKvStatus::Ok);
    assert(mgr.get_block_table(2).value()[0] == canon_a);
    assert(mgr.get_block_meta(canon_a).value().ref_count == 2);
    assert(mgr.used_blocks() == 3);  // Duplicate physical block was freed immediately!

    // Free both sequences: hashed blocks enter evictable LRU cache with ref_count == 0.
    assert(mgr.free_sequence(1) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(2) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 4);
    assert(mgr.tier_stats(PagedKvTier::PrimaryGpu).evictable_cached_blocks == 2);
    assert(mgr.lookup_cached_block(hash_a).value() == canon_a);
    assert(mgr.lookup_cached_block(hash_b).value() == canon_b);

    // Sequence 3 attaches cached prefix block hash_a directly (resurrects from LRU!).
    assert(mgr.allocate_sequence(3, 0) == PagedKvStatus::Ok);
    assert(mgr.attach_cached_block(3, hash_a) == PagedKvStatus::Ok);
    assert(mgr.get_sequence_tokens(3).value() == 16);
    assert(mgr.get_block_table(3).value()[0] == canon_a);
    assert(mgr.get_block_meta(canon_a).value().ref_count == 1);
    assert(mgr.used_blocks() == 1);
    assert(mgr.tier_stats(PagedKvTier::PrimaryGpu).evictable_cached_blocks == 1);

    // Allocate 3 more blocks for seq 4 -> consumes 2 uncached free + evicts LRU cached hash_b!
    assert(mgr.allocate_sequence(4, 48) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 4);
    assert(mgr.free_blocks() == 0);
    assert(!mgr.lookup_cached_block(hash_b).has_value());
    assert(mgr.stats().prefix_cache_evictions == 1);

    assert(mgr.free_sequence(3) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(4) == PagedKvStatus::Ok);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 4);
}

// 7. Watermark check (can_allocate_without_eviction).
void test_watermark_check() {
    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 10;
    cfg.secondary_gpu_blocks = 10;
    cfg.pinned_ram_blocks = 0;
    cfg.watermark_ratio = 0.2;  // 4 watermark blocks out of 20

    PagedKvBlockManager mgr(cfg);
    assert(mgr.watermark_blocks() == 4);
    assert(mgr.can_allocate_without_eviction(16));
    assert(!mgr.can_allocate_without_eviction(17));
    assert(mgr.can_allocate_tokens_without_eviction(16 * 16));
    assert(!mgr.can_allocate_tokens_without_eviction(16 * 16 + 1));

    assert(mgr.allocate_sequence(1, 160) == PagedKvStatus::Ok);  // 10 blocks used, 10 free
    assert(mgr.can_allocate_without_eviction(6));
    assert(!mgr.can_allocate_without_eviction(7));
}

// 8. Edge-case safety: double-free, invalid IDs, overflow guards, invalid configs.
void test_edge_case_safety() {
    // Invalid configs
    {
        PagedKvBlockConfig bad1{};
        bad1.block_tokens = 0;
        bad1.primary_gpu_blocks = 4;
        PagedKvBlockManager m1(bad1);
        assert(!m1.valid());
        assert(m1.allocate_sequence(1, 16) == PagedKvStatus::InvalidConfig);

        PagedKvBlockConfig bad2{};
        bad2.block_tokens = 16;
        bad2.primary_gpu_blocks = 0;
        bad2.secondary_gpu_blocks = 0;
        bad2.pinned_ram_blocks = 0;
        PagedKvBlockManager m2(bad2);
        assert(!m2.valid());

        PagedKvBlockConfig bad3{};
        bad3.block_tokens = 16;
        bad3.primary_gpu_blocks = 4;
        bad3.watermark_ratio = 1.0;
        PagedKvBlockManager m3(bad3);
        assert(!m3.valid());
    }

    PagedKvBlockConfig cfg{};
    cfg.block_tokens = 16;
    cfg.primary_gpu_blocks = 4;
    PagedKvBlockManager mgr(cfg);

    // Invalid seq IDs & duplicate seq IDs
    assert(mgr.allocate_sequence(kPagedKvInvalidSeqId, 16) == PagedKvStatus::InvalidSequenceId);
    assert(mgr.allocate_sequence(1, 16) == PagedKvStatus::Ok);
    assert(mgr.allocate_sequence(1, 16) == PagedKvStatus::SequenceAlreadyExists);

    // Self-fork & missing-src fork
    assert(mgr.fork_sequence(1, 1) == PagedKvStatus::SequenceAlreadyExists);
    assert(mgr.fork_sequence(999, 2) == PagedKvStatus::SequenceNotFound);
    assert(mgr.fork_sequence(1, kPagedKvInvalidSeqId) == PagedKvStatus::InvalidSequenceId);

    // Invalid logical block index & invalid physical block meta
    assert(mgr.cow_on_write(1, 5) == PagedKvStatus::InvalidBlockIndex);
    assert(mgr.cow_on_write(999, 0) == PagedKvStatus::SequenceNotFound);
    assert(!mgr.get_block_meta(9999).has_value());

    // Overflow guards
    assert(mgr.allocate_sequence(2, std::numeric_limits<uint64_t>::max()) ==
           PagedKvStatus::Overflow);
    assert(mgr.append_slots(1, std::numeric_limits<uint64_t>::max()) ==
           PagedKvStatus::Overflow);
    assert(mgr.get_sequence_tokens(1).value() == 16);

    // Double-free protection
    assert(mgr.free_sequence(1) == PagedKvStatus::Ok);
    assert(mgr.free_sequence(1) == PagedKvStatus::SequenceNotFound);
    assert(mgr.free_sequence(999) == PagedKvStatus::SequenceNotFound);
    assert(mgr.used_blocks() == 0);
    assert(mgr.free_blocks() == 4);
}

// 9. Adversarial regressions: null hash input, invalid tier enum, zero-allocatable config, shared re-hash guard.
void test_adversarial_regressions() {
    // Regression A: paged_kv_hash_block(nullptr, count > 0) must not dereference null.
    const uint64_t null_hash = paged_kv_hash_block(nullptr, 16, 0);
    const uint64_t empty_hash = paged_kv_hash_block(nullptr, 0, 0);
    assert(null_hash == empty_hash);

    // Regression B: allow_ram_spillover = false with only pinned_ram_blocks > 0 -> allocatable == 0 -> invalid.
    {
        PagedKvBlockConfig bad_spill{};
        bad_spill.block_tokens = 16;
        bad_spill.primary_gpu_blocks = 0;
        bad_spill.secondary_gpu_blocks = 0;
        bad_spill.pinned_ram_blocks = 8;
        bad_spill.allow_ram_spillover = false;
        PagedKvBlockManager m_bad(bad_spill);
        assert(!m_bad.valid());
        assert(m_bad.allocate_sequence(1, 16) == PagedKvStatus::InvalidConfig);
    }

    // Regression C: out-of-range PagedKvTier enum in tier_stats returns zeroed stats safely.
    {
        PagedKvBlockConfig cfg{};
        cfg.block_tokens = 16;
        cfg.primary_gpu_blocks = 4;
        PagedKvBlockManager mgr(cfg);
        const auto bad_tier_st = mgr.tier_stats(static_cast<PagedKvTier>(99));
        assert(bad_tier_st.capacity_blocks == 0);
        assert(bad_tier_st.used_blocks == 0);
        assert(bad_tier_st.free_blocks == 0);
    }

    // Regression D: re-hashing a shared block (ref_count > 1) to a different hash without CoW is rejected.
    {
        PagedKvBlockConfig cfg{};
        cfg.block_tokens = 16;
        cfg.primary_gpu_blocks = 4;
        cfg.enable_prefix_caching = true;
        PagedKvBlockManager mgr(cfg);

        assert(mgr.allocate_sequence(1, 16) == PagedKvStatus::Ok);
        assert(mgr.register_full_block_hash(1, 0, 0xAAAAULL) == PagedKvStatus::Ok);
        assert(mgr.fork_sequence(1, 2) == PagedKvStatus::Ok);
        // Attempt to overwrite shared block hash on seq 2 with an uncached different hash.
        assert(mgr.register_full_block_hash(2, 0, 0xBBBBULL) == PagedKvStatus::InvalidArgument);
        // Original hash 0xAAAA remains intact for both sequences.
        assert(mgr.lookup_cached_block(0xAAAAULL).has_value());
        assert(!mgr.lookup_cached_block(0xBBBBULL).has_value());
        assert(mgr.free_sequence(1) == PagedKvStatus::Ok);
        assert(mgr.free_sequence(2) == PagedKvStatus::Ok);
    }
}

void test_physical_ownership_under_allocation_failure() {
    PagedKvBlockConfig cfg{};cfg.block_tokens=4;cfg.primary_gpu_blocks=8;cfg.watermark_ratio=0;
    for(int fail=0;fail<6;++fail) {
        PagedKvBlockManager m(cfg);
        page_fail=fail;
        try { (void)m.allocate_sequence(9,12); } catch(std::bad_alloc&) {}
        page_fail=-1;
        assert(m.verify_zero_leak_accounting());
        assert(m.used_blocks()==(m.has_sequence(9)?3u:0u));
    }
    for(int fail=0;fail<5;++fail) {
        PagedKvBlockManager m(cfg);
        assert(m.allocate_sequence(1,3)==PagedKvStatus::Ok);
        assert(m.fork_sequence(1,2)==PagedKvStatus::Ok);
        const auto old=*m.get_block_table(2);
        page_fail=fail;
        bool threw=false;
        try { (void)m.append_slots(2,5); } catch(std::bad_alloc&) { threw=true; }
        page_fail=-1;
        assert(m.verify_zero_leak_accounting());
        if(threw) assert(m.get_sequence_tokens(2)==3 && *m.get_block_table(2)==old &&
                         m.used_blocks()==1 && m.get_block_meta(old[0])->ref_count==2);
    }
    PagedKvBlockManager m(cfg);
    assert(m.allocate_sequence(1,4)==PagedKvStatus::Ok);
    assert(m.register_full_block_hash(1,0,100)==PagedKvStatus::Ok);
    page_fail=0;
    try { (void)m.register_full_block_hash(1,0,101); } catch(std::bad_alloc&) {}
    page_fail=-1;
    assert(m.lookup_cached_block(100).has_value() && !m.lookup_cached_block(101));
    page_fail=0; // reclaim cached and then uncached, with no available host allocations
    assert(m.free_sequence(1)==PagedKvStatus::Ok);
    page_fail=-1;
}

void test_256k_incremental_and_no_move_balance() {
    constexpr size_t tokens=262144, blocks=tokens/16;
    PagedKvBlockConfig cfg{};cfg.primary_gpu_blocks=blocks+1;cfg.watermark_ratio=0;
    PagedKvBlockManager m(cfg);assert(m.allocate_sequence(1)==PagedKvStatus::Ok);
    page_calls=page_bytes=0;page_count=true;
    for(size_t i=0;i<tokens;++i) assert(m.append_slots(1,1)==PagedKvStatus::Ok);
    page_count=false;
    const auto table=*m.get_block_table(1);
    assert(table.size()==blocks && m.get_sequence_tokens(1)==tokens);
    for(size_t i=0;i<blocks;++i) assert(table[i]==i && m.get_block_meta(table[i])->num_filled_tokens==16);
    assert(page_calls<64 && page_bytes<blocks*32);
    std::printf("256K append: %zu heap allocations, %zu cumulative bytes\n",page_calls,page_bytes);
    uint32_t promoted=0,demoted=0;
    page_fail=0;
    assert(m.rebalance_hot_cold_for_sequence(1,blocks,1,16,1.f,promoted,demoted)==PagedKvStatus::Ok);
    page_fail=-1;
    assert(!promoted && !demoted && *m.get_block_table(1)==table);
}
void test_epoch_ownership_and_cached_budget() {
    PagedKvBlockConfig cfg{}; cfg.block_tokens=1; cfg.primary_gpu_blocks=2;
    cfg.secondary_gpu_blocks=1; cfg.pinned_ram_blocks=2; cfg.watermark_ratio=0;
    PagedKvBlockManager mgr(cfg);
    assert(mgr.allocate_sequence(1,2)==PagedKvStatus::Ok);
    assert(mgr.register_full_block_hash(1,0,11)==PagedKvStatus::Ok);
    assert(mgr.register_full_block_hash(1,1,22)==PagedKvStatus::Ok);
    assert(mgr.fork_sequence(1,2)==PagedKvStatus::Ok);
    assert(mgr.register_full_block_hash(2,1,11)==PagedKvStatus::InvalidArgument);
    assert(mgr.free_sequence(2)==PagedKvStatus::Ok);
    const auto generation=mgr.get_block_meta(*mgr.lookup_cached_block(11))->put_fence.generation;
    uint32_t moved=0;
    assert(mgr.demote_block_to_ram(1,0,&moved)==PagedKvStatus::Ok);
    assert(mgr.get_block_meta(moved)->put_fence.generation==generation);
    assert(mgr.free_sequence(1)==PagedKvStatus::Ok);
    assert(mgr.can_allocate_without_eviction(1) && !mgr.can_allocate_without_eviction(2));
    auto copy=mgr;
    assert(copy.allocate_sequence(7)==PagedKvStatus::Ok);
    assert(copy.attach_cached_block(7,22)==PagedKvStatus::Ok);
    assert(copy.verify_zero_leak_accounting() && mgr.verify_zero_leak_accounting());
    assert(mgr.tier_stats(PagedKvTier::PrimaryGpu).evictable_cached_blocks==1);
    assert(copy.tier_stats(PagedKvTier::PrimaryGpu).evictable_cached_blocks==0);
}

}  // namespace

int main() {
    RUN_TEST(test_physical_ownership_under_allocation_failure);
    RUN_TEST(test_256k_incremental_and_no_move_balance);
    RUN_TEST(test_epoch_ownership_and_cached_budget);
    RUN_TEST(test_dynamic_env_toggle);
    RUN_TEST(test_zero_fragmentation_round_trip);
    RUN_TEST(test_fork_and_cow_transitions);
    RUN_TEST(test_dual_gpu_and_pinned_ram_spillover);
    RUN_TEST(test_oom_clean_rollback);
    RUN_TEST(test_content_hash_prefix_dedup_and_lru);
    RUN_TEST(test_watermark_check);
    RUN_TEST(test_edge_case_safety);
    RUN_TEST(test_adversarial_regressions);

    std::cout << "ALL TESTS PASSED: " << g_tests_passed << "\n";
    return 0;
}
