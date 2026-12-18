#include "nemochonk_snapshot_prefix_cache.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;

std::vector<TokenId> make_tokens(uint32_t count, TokenId base, TokenId step = 1) {
  std::vector<TokenId> toks;
  toks.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    toks.push_back(base + i * step);
  }
  return toks;
}

void assert_invariants(const SnapshotPrefixCache& cache) {
  std::string reason;
  const bool ok = cache.check_invariants(&reason);
  if (!ok) {
    std::cerr << "SnapshotPrefixCache invariant failure: " << reason << "\n";
  }
  assert(ok);
}

// Random-access wrapper over PrefixHash128 vector that counts every read and records indices.
struct CountingHashSequence {
  explicit CountingHashSequence(const std::vector<PrefixHash128>& h) : hashes(h) {}
  const std::vector<PrefixHash128>& hashes;
  mutable uint32_t read_count = 0;
  mutable std::vector<size_t> accessed_indices{};

  size_t size() const noexcept { return hashes.size(); }

  PrefixHash128 operator[](size_t idx) const {
    ++read_count;
    accessed_indices.push_back(idx);
    return hashes[idx];
  }
};

// Helper: commit a snapshot for `tokens` at `token_pos` (aligned), allocating only incremental
// KV blocks beyond an optional matched ancestor and 1 GDP state block, then freeing request refs.
NodeId simulate_turn_commit(SnapshotPrefixCache& cache,
                            const std::vector<TokenId>& tokens,
                            uint32_t token_pos,
                            uint64_t gdp_checksum,
                            NodeId expected_parent_hint = kInvalidNodeId) {
  const uint32_t bs = cache.block_size_tokens();
  assert(token_pos > 0 && (token_pos % bs) == 0);
  const uint32_t num_blocks = token_pos / bs;
  const auto hashes = compute_chained_prefix_hashes(tokens, bs);
  assert(hashes.size() >= num_blocks);

  // Match existing resumable prefix before this turn's boundary.
  const SnapshotMatchResult m =
      (token_pos > bs) ? cache.match(hashes, token_pos - bs) : SnapshotMatchResult{};
  NodeId pinned = kInvalidNodeId;
  std::vector<BlockId> full_kv;
  full_kv.reserve(num_blocks);
  std::vector<BlockId> active_kv;

  if (m.hit) {
    assert(cache.pin_hit(m.node_id));
    pinned = m.node_id;
    full_kv = m.kv_blocks;
    for (BlockId bid : m.kv_blocks) {
      assert(cache.pool().inc_ref(bid));
      active_kv.push_back(bid);
    }
  }

  while (full_kv.size() < num_blocks) {
    const BlockId kb = cache.allocate_kv_block();
    assert(kb != kInvalidBlockId);
    full_kv.push_back(kb);
    active_kv.push_back(kb);
  }

  const BlockId sb = cache.allocate_state_block();
  assert(sb != kInvalidBlockId);

  RequestSnapshotState req{};
  req.pinned_hit_node_id = pinned;
  req.prefix_hashes = hashes;
  req.has_prefill_snapshot = true;
  req.prefill_snapshot.prefix_hash = hashes[num_blocks - 1U];
  req.prefill_snapshot.token_pos = token_pos;
  req.prefill_snapshot.full_kv_blocks = full_kv;
  req.prefill_snapshot.gdp_state_block = sb;
  req.prefill_snapshot.gdp_state_checksum = gdp_checksum;
  req.prefill_snapshot.parent_hint_id =
      (expected_parent_hint != kInvalidNodeId) ? expected_parent_hint : pinned;
  req.active_kv_blocks = active_kv;
  req.active_state_blocks = {sb};

  const RequestCommitSummary sum = cache.commit(req);
  assert(sum.prefill_committed);
  assert(sum.prefill_node_id != kInvalidNodeId);
  assert_invariants(cache);
  return sum.prefill_node_id;
}

// ============================================================================
// Test 1: Config validation, 0-SSD invariant, and PrefixCacheConfig interop
// ============================================================================
void test_config_validation_and_interop() {
  PrefixCacheConfig base_cfg{};
  base_cfg.page_size_tokens = 64;
  base_cfg.fp8_dsa_kv = true;
  base_cfg.max_vram_bytes = 32ULL * 1024ULL * 1024ULL;
  base_cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
  base_cfg.gdp_snapshot_tier = StateTier::Ram;
  base_cfg.allow_disk_spill = false;

  const auto snap_cfg =
      SnapshotPrefixCacheConfig::from_prefix_cache_config(base_cfg, PrefixCachingMode::Snapshot);
  assert(snap_cfg.mode == PrefixCachingMode::Snapshot);
  assert(snap_cfg.block_size_tokens == 64);
  assert(snap_cfg.max_kv_blocks == (32ULL * 1024ULL * 1024ULL) / 327680ULL);
  assert(snap_cfg.max_state_blocks == (512ULL * 1024ULL * 1024ULL) / kGdpTotalStateBytes);
  assert(validate_snapshot_cache_config(snap_cfg));

  SnapshotPrefixCache cache(snap_cfg);
  assert(cache.is_valid());
  assert(cache.mode() == PrefixCachingMode::Snapshot);
  assert_invariants(cache);

  // 0-SSD policy violation must be rejected.
  SnapshotPrefixCacheConfig bad_disk = snap_cfg;
  bad_disk.allow_disk_spill = true;
  std::string reason;
  assert(!validate_snapshot_cache_config(bad_disk, &reason));
  assert(!reason.empty());
  SnapshotPrefixCache invalid_cache(bad_disk);
  assert(!invalid_cache.is_valid());
  assert(invalid_cache.allocate_kv_block() == kInvalidBlockId);

  SnapshotPrefixCacheConfig bad_bs = snap_cfg;
  bad_bs.block_size_tokens = 0;
  assert(!validate_snapshot_cache_config(bad_bs));

  SnapshotPrefixCacheConfig bad_kv = snap_cfg;
  bad_kv.max_kv_blocks = 0;
  assert(!validate_snapshot_cache_config(bad_kv));

  SnapshotPrefixCacheConfig bad_st = snap_cfg;
  bad_st.max_state_blocks = 0;
  bad_st.require_gdp_state = true;
  assert(!validate_snapshot_cache_config(bad_st));
}

// ============================================================================
// Test 2: Forking branches B and C sharing A's KV blocks
//         (evicting A releases A's GDP state, keeps A1/A2 KV blocks for B and C)
// ============================================================================
void test_forking_branches_preserve_shared_kv_on_ancestor_state_eviction() {
  SnapshotPrefixCacheConfig cfg{};
  cfg.mode = PrefixCachingMode::Snapshot;
  cfg.block_size_tokens = 16;
  cfg.max_kv_blocks = 16;
  cfg.max_state_blocks = 8;

  SnapshotPrefixCache cache(cfg);
  assert_invariants(cache);

  // Shared prefix A: 32 tokens (2 blocks: A1, A2)
  const auto tokens_a = make_tokens(32, 100);
  const auto hashes_a = compute_chained_prefix_hashes(tokens_a, 16);

  // Branch B: A + 16 tokens (B1)
  auto tokens_b = tokens_a;
  auto b_tail = make_tokens(16, 2000);
  tokens_b.insert(tokens_b.end(), b_tail.begin(), b_tail.end());
  const auto hashes_b = compute_chained_prefix_hashes(tokens_b, 16);

  // Branch C: A + 16 tokens (C1)
  auto tokens_c = tokens_a;
  auto c_tail = make_tokens(16, 3000);
  tokens_c.insert(tokens_c.end(), c_tail.begin(), c_tail.end());
  const auto hashes_c = compute_chained_prefix_hashes(tokens_c, 16);

  const NodeId node_a = simulate_turn_commit(cache, tokens_a, 32, 0xAAAAULL);
  const NodeId node_b = simulate_turn_commit(cache, tokens_b, 48, 0xBBBBULL);
  const NodeId node_c = simulate_turn_commit(cache, tokens_c, 48, 0xCCCCULL);

  const SnapshotNode* na = cache.index().get_node(node_a);
  const SnapshotNode* nb = cache.index().get_node(node_b);
  const SnapshotNode* nc = cache.index().get_node(node_c);
  assert(na != nullptr && nb != nullptr && nc != nullptr);
  assert(na->incremental_kv_blocks.size() == 2);
  assert(nb->parent_id == node_a && nb->incremental_kv_blocks.size() == 1);
  assert(nc->parent_id == node_a && nc->incremental_kv_blocks.size() == 1);

  const BlockId a1 = na->incremental_kv_blocks[0];
  const BlockId a2 = na->incremental_kv_blocks[1];
  const BlockId b1 = nb->incremental_kv_blocks[0];
  const BlockId c1 = nc->incremental_kv_blocks[0];
  const BlockId state_a = na->gdp_state_block;
  const BlockId state_b = nb->gdp_state_block;
  const BlockId state_c = nc->gdp_state_block;

  // Pool accounting: 4 KV blocks (A1, A2, B1, C1), 3 GDP state blocks (S_A, S_B, S_C).
  assert(cache.pool().allocated_count(BlockKind::DsaKv) == 4);
  assert(cache.pool().allocated_count(BlockKind::GdpState) == 3);
  assert_invariants(cache);

  // Touch B so both children B and C are more recently used than ancestor A (Queue 2 = [A, C, B]).
  assert(cache.pin_hit(node_b));
  assert(cache.release(node_b));
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{node_a, node_c, node_b}));

  // Evicting 1 state block evicts A's GDP state ONLY while preserving A1/A2 KV blocks for B and C.
  const SnapshotEvictSummary ev1 = cache.evict(1, BlockKind::GdpState);
  assert(ev1.steps == 1);
  assert(ev1.evicted_from_eligible_lru == 1);
  assert(ev1.freed_state_blocks == 1);
  assert(ev1.freed_kv_blocks == 0);
  assert(ev1.pruned_nodes == 0);
  assert_invariants(cache);

  // Verify A's GDP state is freed, while A1 and A2 KV blocks remain allocated & cache_held!
  assert(!cache.pool().is_allocated(state_a));
  assert(cache.pool().is_allocated(a1) && cache.pool().get_block(a1)->cache_held == 1);
  assert(cache.pool().is_allocated(a2) && cache.pool().get_block(a2)->cache_held == 1);
  assert(cache.pool().allocated_count(BlockKind::DsaKv) == 4);
  assert(cache.pool().allocated_count(BlockKind::GdpState) == 2);

  // Matching A alone now misses because A lost its GDP state.
  const auto match_a = cache.match(hashes_a);
  assert(!match_a.hit);

  // Matching B and C STILL HIT and assemble full KV chains [A1, A2, B1] and [A1, A2, C1]!
  const auto match_b = cache.match(hashes_b);
  assert(match_b.hit);
  assert(match_b.node_id == node_b);
  assert(match_b.matched_tokens == 48);
  assert(match_b.gdp_state_block == state_b);
  assert(match_b.kv_blocks == (std::vector<BlockId>{a1, a2, b1}));

  const auto match_c = cache.match(hashes_c);
  assert(match_c.hit);
  assert(match_c.node_id == node_c);
  assert(match_c.matched_tokens == 48);
  assert(match_c.gdp_state_block == state_c);
  assert(match_c.kv_blocks == (std::vector<BlockId>{a1, a2, c1}));
  assert_invariants(cache);

  // Evict C (LRU of [C, B]) -> frees C1 and S_C, but A1/A2 MUST stay alive for B.
  const SnapshotEvictSummary ev2 = cache.evict(1, BlockKind::GdpState);
  assert(ev2.freed_state_blocks == 1);
  assert(ev2.freed_kv_blocks == 1);
  assert(ev2.pruned_nodes == 1);
  assert(!cache.pool().is_allocated(c1));
  assert(!cache.pool().is_allocated(state_c));
  assert(cache.pool().is_allocated(a1) && cache.pool().is_allocated(a2));
  assert_invariants(cache);

  // Evict B -> frees B1, S_B, AND prunes now-childless KV-only ancestor A (freeing A1 and A2)!
  const SnapshotEvictSummary ev3 = cache.evict(1, BlockKind::GdpState);
  assert(ev3.freed_state_blocks == 1);
  assert(ev3.freed_kv_blocks == 3); // B1 + A1 + A2
  assert(ev3.pruned_nodes == 2);    // C + A
  assert(cache.pool().allocated_count(BlockKind::DsaKv) == 0);
  assert(cache.pool().allocated_count(BlockKind::GdpState) == 0);
  assert(cache.index().live_node_count() == 0);
  assert_invariants(cache);
}

// ============================================================================
// Test 3: 37-token prompt + 32-token decode with 16-token boundaries
//         -> commits snapshot at 64, next turn reuses 64 tokens
//            (recomputes only 5 instead of 37)
// ============================================================================
void test_37_prompt_32_decode_16_token_boundaries_block_vs_snapshot() {
  constexpr uint32_t kBlockSize = 16;
  constexpr uint32_t kPromptLen = 37;
  constexpr uint32_t kDecodeLen = 32;
  constexpr uint32_t kTotalLen = kPromptLen + kDecodeLen; // 69 tokens

  const auto full_tokens = make_tokens(kTotalLen, 500);
  const auto full_hashes = compute_chained_prefix_hashes(full_tokens, kBlockSize);
  assert(full_hashes.size() == 4); // 69 / 16 = 4 complete blocks (16, 32, 48, 64)

  auto run_mode = [&](PrefixCachingMode mode, uint32_t* matched_tokens_out,
                      uint32_t* recomputed_tokens_out) {
    SnapshotPrefixCacheConfig cfg{};
    cfg.mode = mode;
    cfg.block_size_tokens = kBlockSize;
    cfg.max_kv_blocks = 16;
    cfg.max_state_blocks = 8;

    SnapshotPrefixCache cache(cfg);
    assert_invariants(cache);

    // Turn 1: 37-token prompt + 32-token decode = 69 tokens (needs 5 KV blocks: 4 full + 1 partial).
    std::vector<BlockId> kv_blocks;
    for (int i = 0; i < 5; ++i) {
      const BlockId kb = cache.allocate_kv_block();
      assert(kb != kInvalidBlockId);
      kv_blocks.push_back(kb);
    }
    const BlockId prefill_state_32 = cache.allocate_state_block();
    const BlockId decode_state_48 = cache.allocate_state_block();
    const BlockId decode_state_64 = cache.allocate_state_block();
    assert(prefill_state_32 != kInvalidBlockId);
    assert(decode_state_48 != kInvalidBlockId);
    assert(decode_state_64 != kInvalidBlockId);

    // During decode, crossing 64 replaces the 48-token candidate so only the latest completed
    // decode-boundary candidate (at 64) is kept on RequestSnapshotState.
    RequestSnapshotState req1{};
    req1.prefix_hashes = full_hashes;

    // Prefill boundary at 32 tokens (2 blocks).
    req1.has_prefill_snapshot = true;
    req1.prefill_snapshot.prefix_hash = full_hashes[1]; // block 2 -> 32 tokens
    req1.prefill_snapshot.token_pos = 32;
    req1.prefill_snapshot.full_kv_blocks = {kv_blocks[0], kv_blocks[1]};
    req1.prefill_snapshot.gdp_state_block = prefill_state_32;
    req1.prefill_snapshot.gdp_state_checksum = 0x3232ULL;

    // Latest completed decode-boundary candidate at 64 tokens (4 blocks).
    req1.has_decode_candidate = true;
    req1.decode_candidate.prefix_hash = full_hashes[3]; // block 4 -> 64 tokens
    req1.decode_candidate.token_pos = 64;
    req1.decode_candidate.full_kv_blocks = {kv_blocks[0], kv_blocks[1], kv_blocks[2], kv_blocks[3]};
    req1.decode_candidate.gdp_state_block = decode_state_64;
    req1.decode_candidate.gdp_state_checksum = 0x6464ULL;

    req1.active_kv_blocks = kv_blocks;
    req1.active_state_blocks = {prefill_state_32, decode_state_48, decode_state_64};

    const RequestCommitSummary sum = cache.cache_blocks_on_free(req1);
    assert(sum.prefill_committed);
    assert_invariants(cache);

    // Partial 5th KV block (tokens 64..68) and superseded 48-token decode state must be freed!
    assert(!cache.pool().is_allocated(kv_blocks[4]));
    assert(!cache.pool().is_allocated(decode_state_48));

    if (mode == PrefixCachingMode::Snapshot) {
      assert(sum.decode_committed);
      assert(cache.pool().allocated_count(BlockKind::DsaKv) == 4);
      assert(cache.pool().allocated_count(BlockKind::GdpState) == 2); // 32 and 64
    } else {
      assert(!sum.decode_committed);
      assert(cache.pool().allocated_count(BlockKind::DsaKv) == 2); // only 32-token prefill
      assert(cache.pool().allocated_count(BlockKind::GdpState) == 1);
    }

    // Turn 2: next turn starts with the 69 tokens (max_allowed_pos = 68 so at least 1 token runs).
    const SnapshotMatchResult m2 = cache.match(full_hashes, kTotalLen - 1U);
    assert(m2.hit);
    *matched_tokens_out = m2.matched_tokens;
    *recomputed_tokens_out = kTotalLen - m2.matched_tokens;

    if (mode == PrefixCachingMode::Snapshot) {
      assert(m2.matched_tokens == 64);
      assert(m2.kv_blocks == (std::vector<BlockId>{kv_blocks[0], kv_blocks[1], kv_blocks[2], kv_blocks[3]}));
      assert(m2.gdp_state_block == decode_state_64);
      assert(m2.gdp_state_checksum == 0x6464ULL);
    } else {
      assert(m2.matched_tokens == 32);
      assert(m2.kv_blocks == (std::vector<BlockId>{kv_blocks[0], kv_blocks[1]}));
      assert(m2.gdp_state_block == prefill_state_32);
    }
    assert_invariants(cache);
  };

  uint32_t snap_matched = 0, snap_recomputed = 0;
  run_mode(PrefixCachingMode::Snapshot, &snap_matched, &snap_recomputed);
  assert(snap_matched == 64);
  assert(snap_recomputed == 5);

  uint32_t blk_matched = 0, blk_recomputed = 0;
  run_mode(PrefixCachingMode::Block, &blk_matched, &blk_recomputed);
  assert(blk_matched == 32);
  assert(blk_recomputed == 37);
}

// ============================================================================
// Test 4: Exact-hit hash read count test (`test_snapshot_hit_skips_earlier_hashes`)
// ============================================================================
void test_snapshot_hit_skips_earlier_hashes() {
  SnapshotPrefixCacheConfig cfg{};
  cfg.mode = PrefixCachingMode::Snapshot;
  cfg.block_size_tokens = 16;
  cfg.max_kv_blocks = 32;
  cfg.max_state_blocks = 8;

  SnapshotPrefixCache cache(cfg);

  // Build 10-block sequence (160 tokens), commit snapshots at block 6 (96) and block 8 (128).
  const auto tokens_10 = make_tokens(160, 1000);
  const auto hashes_10 = compute_chained_prefix_hashes(tokens_10, 16);
  assert(hashes_10.size() == 10);

  const NodeId n6 = simulate_turn_commit(cache, tokens_10, 96, 0x0606ULL);
  const NodeId n8 = simulate_turn_commit(cache, tokens_10, 128, 0x0808ULL);
  assert(n6 != kInvalidNodeId && n8 != kInvalidNodeId);

  // Case A: Exact hit at block 8 (max_allowed_pos = 128) -> MUST read ONLY 1 hash (index 7)!
  {
    CountingHashSequence counter{hashes_10};
    const SnapshotMatchResult res = cache.match(counter, 128);
    assert(res.hit);
    assert(res.node_id == n8);
    assert(res.matched_blocks == 8);
    assert(res.hashes_read == 1);
    assert(counter.read_count == 1);
    assert(counter.accessed_indices == (std::vector<size_t>{7}));
  }

  // Case B: Query of 10 blocks (max_allowed_pos = 160) -> reads indices 9, 8, 7 (stops at 7).
  {
    CountingHashSequence counter{hashes_10};
    const SnapshotMatchResult res = cache.match(counter, 160);
    assert(res.hit);
    assert(res.node_id == n8);
    assert(res.matched_blocks == 8);
    assert(res.hashes_read == 3);
    assert(counter.read_count == 3);
    assert(counter.accessed_indices == (std::vector<size_t>{9, 8, 7}));
  }

  // Case C: Evict n6's state while n8 is still alive (n6 is LRU in Queue 2).
  // Then query max_allowed_pos = 96 -> reads index 5 (KV-only, skipped), then 4..0 -> miss.
  const SnapshotEvictSummary ev = cache.evict(1, BlockKind::GdpState);
  assert(ev.freed_state_blocks == 1);
  assert(ev.freed_kv_blocks == 0);
  assert_invariants(cache);

  {
    CountingHashSequence counter{hashes_10};
    const SnapshotMatchResult res = cache.match(counter, 96);
    assert(!res.hit);
    assert(counter.read_count == 6);
  }

  // Exact hit at n8 STILL reads only 1 hash (index 7) and assembles all 8 KV blocks via n6!
  {
    CountingHashSequence counter{hashes_10};
    const SnapshotMatchResult res = cache.match(counter, 128);
    assert(res.hit);
    assert(res.node_id == n8);
    assert(res.kv_blocks.size() == 8);
    assert(counter.read_count == 1);
    assert(counter.accessed_indices == (std::vector<size_t>{7}));
  }
}

// ============================================================================
// Test 5: Superseded state FIFO eviction priority before normal LRU
//         (T1 superseded by T3 while T2 remains in normal LRU as fallback)
// ============================================================================
void test_superseded_state_fifo_eviction_before_normal_lru() {
  SnapshotPrefixCacheConfig cfg{};
  cfg.mode = PrefixCachingMode::Snapshot;
  cfg.block_size_tokens = 16;
  cfg.max_kv_blocks = 32;
  cfg.max_state_blocks = 8;

  SnapshotPrefixCache cache(cfg);

  // Unrelated older branch U1 (commits FIRST, so it is the oldest entry in Queue 2 LRU!).
  const auto tokens_u1 = make_tokens(16, 90000);
  const NodeId u1 = simulate_turn_commit(cache, tokens_u1, 16, 0x0001ULL);

  // Multi-turn linear chat: T1 (16) -> T2 (32) -> T3 (48) -> T4 (64).
  const auto chat_tokens = make_tokens(64, 100);
  const auto chat_hashes = compute_chained_prefix_hashes(chat_tokens, 16);

  const NodeId t1 = simulate_turn_commit(cache, chat_tokens, 16, 0x0011ULL);
  assert(cache.index().superseded_queue_size() == 0);
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{u1, t1}));

  const NodeId t2 = simulate_turn_commit(cache, chat_tokens, 32, 0x0022ULL);
  // T1 is immediate parent of T2 -> remains in Queue 2 (LRU) as fallback!
  assert(cache.index().superseded_queue_size() == 0);
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{u1, t1, t2}));

  const NodeId t3 = simulate_turn_commit(cache, chat_tokens, 48, 0x0033ULL);
  // T1 is now grandparent of T3 (superseded!) -> moves to Queue 1 (Superseded FIFO).
  // T2 remains in Queue 2 (LRU) as 1-turn fallback!
  assert(cache.index().superseded_queue_snapshot() == (std::vector<NodeId>{t1}));
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{u1, t2, t3}));

  const NodeId t4 = simulate_turn_commit(cache, chat_tokens, 64, 0x0044ULL);
  // T2 is now grandparent of T4 -> appended to back of Queue 1 (FIFO: [T1, T2]).
  // T3 remains in Queue 2 (LRU) as 1-turn fallback!
  assert(cache.index().superseded_queue_snapshot() == (std::vector<NodeId>{t1, t2}));
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{u1, t3, t4}));
  assert_invariants(cache);

  // Evict 1: MUST evict T1 from Queue 1 (FIFO) BEFORE older U1 in Queue 2!
  const auto ev1 = cache.evict(1, BlockKind::GdpState);
  assert(ev1.evicted_from_superseded_fifo == 1);
  assert(ev1.evicted_from_eligible_lru == 0);
  assert(ev1.freed_state_blocks == 1);
  assert(ev1.freed_kv_blocks == 0); // T1's KV block preserved for T2->T3->T4
  assert(!cache.index().get_node(t1)->has_gdp_state());
  assert(cache.index().superseded_queue_snapshot() == (std::vector<NodeId>{t2}));
  assert_invariants(cache);

  // Evict 2: MUST evict T2 from Queue 1 (FIFO order: T1 before T2, both before U1).
  const auto ev2 = cache.evict(1, BlockKind::GdpState);
  assert(ev2.evicted_from_superseded_fifo == 1);
  assert(ev2.evicted_from_eligible_lru == 0);
  assert(ev2.freed_state_blocks == 1);
  assert(ev2.freed_kv_blocks == 0);
  assert(!cache.index().get_node(t2)->has_gdp_state());
  assert(cache.index().superseded_queue_size() == 0);
  assert_invariants(cache);

  // Evict 3: Queue 1 is now empty -> MUST evict U1 (oldest in Queue 2 LRU).
  const auto ev3 = cache.evict(1, BlockKind::GdpState);
  assert(ev3.evicted_from_superseded_fifo == 0);
  assert(ev3.evicted_from_eligible_lru == 1);
  assert(ev3.freed_state_blocks == 1);
  assert(ev3.freed_kv_blocks == 1); // U1 is a leaf, so its KV block is freed too!
  assert(cache.index().get_node(u1) == nullptr);
  assert_invariants(cache);

  // Both T3 (fallback) and T4 (latest) remain resumable with intact 3-block and 4-block KV chains!
  const auto m_t3 = cache.match(chat_hashes, 48);
  assert(m_t3.hit && m_t3.node_id == t3 && m_t3.kv_blocks.size() == 3);
  const auto m_t4 = cache.match(chat_hashes, 64);
  assert(m_t4.hit && m_t4.node_id == t4 && m_t4.kv_blocks.size() == 4);
  assert_invariants(cache);
}

// ============================================================================
// Test 6: pin_hit / release MRU behavior and KV-only ancestor GDP re-attachment
// ============================================================================
void test_pin_hit_release_mru_and_reattach_gdp_state() {
  SnapshotPrefixCacheConfig cfg{};
  cfg.mode = PrefixCachingMode::Snapshot;
  cfg.block_size_tokens = 16;
  cfg.max_kv_blocks = 16;
  cfg.max_state_blocks = 8;

  SnapshotPrefixCache cache(cfg);

  const auto tok_a = make_tokens(16, 10);
  const auto tok_b = make_tokens(16, 200);
  const NodeId a = simulate_turn_commit(cache, tok_a, 16, 0xA1ULL);
  const NodeId b = simulate_turn_commit(cache, tok_b, 16, 0xB1ULL);

  // Queue 2 = [A, B]. Pin A, then release A -> A moves to MRU end: [B, A].
  assert(cache.pin_hit(a));
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{b}));
  assert_invariants(cache);

  // While A is pinned, evicting 1 evicts B, leaving A protected.
  const auto ev1 = cache.evict(1, BlockKind::GdpState);
  assert(ev1.freed_state_blocks == 1);
  assert(cache.index().get_node(b) == nullptr);
  assert(cache.index().get_node(a) != nullptr);
  assert_invariants(cache);

  // Release A -> returns to Queue 2 MRU.
  assert(cache.release(a));
  assert(cache.index().eligible_lru_snapshot() == (std::vector<NodeId>{a}));
  assert_invariants(cache);

  // Extend A with child A_child, evict A's GDP state (A becomes KV-only), then re-commit A's
  // GDP state -> reattaches cleanly without duplicating A's KV block!
  auto tok_child = tok_a;
  auto tail = make_tokens(16, 300);
  tok_child.insert(tok_child.end(), tail.begin(), tail.end());
  const NodeId a_child = simulate_turn_commit(cache, tok_child, 32, 0xA2ULL);
  assert(cache.index().get_node(a_child)->parent_id == a);

  const BlockId a_kv_orig = cache.index().get_node(a)->incremental_kv_blocks[0];
  const auto ev2 = cache.evict(1, BlockKind::GdpState);
  assert(ev2.freed_state_blocks == 1 && ev2.freed_kv_blocks == 0);
  assert(!cache.index().get_node(a)->has_gdp_state());
  assert_invariants(cache);

  // Re-commit at A's exact hash with a fresh GDP state block.
  const auto hashes_a = compute_chained_prefix_hashes(tok_a, 16);
  const BlockId fresh_state = cache.allocate_state_block();
  assert(fresh_state != kInvalidBlockId);
  SnapshotCandidate reattach{};
  reattach.prefix_hash = hashes_a[0];
  reattach.token_pos = 16;
  reattach.full_kv_blocks = {a_kv_orig};
  reattach.gdp_state_block = fresh_state;
  reattach.gdp_state_checksum = 0xA999ULL;

  const auto cr = cache.commit_snapshot(reattach, &hashes_a);
  assert(cr.ok && cr.reattached_gdp_state && cr.node_id == a);
  assert(cache.pool().dec_ref(fresh_state)); // Release request ref; cache holds it now.
  assert(cache.index().get_node(a)->has_gdp_state());
  assert(cache.index().get_node(a)->incremental_kv_blocks[0] == a_kv_orig);
  assert(cache.pool().get_block(a_kv_orig)->cache_held == 1);
  assert_invariants(cache);
}

// ============================================================================
// Test 7: Pressure/eviction stress test with `check_invariants()` at every step
// ============================================================================
void test_pressure_eviction_stress_and_invariants() {
  SnapshotPrefixCacheConfig cfg{};
  cfg.mode = PrefixCachingMode::Snapshot;
  cfg.block_size_tokens = 16;
  cfg.max_kv_blocks = 12;   // Tight KV budget to force frequent evictions
  cfg.max_state_blocks = 4; // Tight state budget to force 2-queue evictions

  SnapshotPrefixCache cache(cfg);
  assert_invariants(cache);

  // 4 distinct conversation prefixes, each advancing up to 4 turns (16, 32, 48, 64 tokens).
  for (uint32_t round = 0; round < 3; ++round) {
    for (uint32_t conv = 0; conv < 4; ++conv) {
      const auto full_toks = make_tokens(64, 10000U * (conv + 1U) + round * 7U);
      for (uint32_t turn = 1; turn <= 4; ++turn) {
        const uint32_t pos = turn * 16U;
        const NodeId nid =
            simulate_turn_commit(cache, full_toks, pos, (static_cast<uint64_t>(conv) << 8U) | turn);
        assert(nid != kInvalidNodeId);
        assert_invariants(cache);
      }
    }
  }

  // Drain entire cache via eviction and verify 0 leaks.
  cache.evict(1000, BlockKind::Any);
  assert_invariants(cache);
  assert(cache.index().live_node_count() == 0);
  assert(cache.pool().allocated_count(BlockKind::DsaKv) == 0);
  assert(cache.pool().allocated_count(BlockKind::GdpState) == 0);
  assert(cache.pool().free_count(BlockKind::DsaKv) == cfg.max_kv_blocks);
  assert(cache.pool().free_count(BlockKind::GdpState) == cfg.max_state_blocks);
}

} // namespace

int main() {
  test_config_validation_and_interop();
  test_forking_branches_preserve_shared_kv_on_ancestor_state_eviction();
  test_37_prompt_32_decode_16_token_boundaries_block_vs_snapshot();
  test_snapshot_hit_skips_earlier_hashes();
  test_superseded_state_fifo_eviction_before_normal_lru();
  test_pin_hit_release_mru_and_reattach_gdp_state();
  test_pressure_eviction_stress_and_invariants();

  std::cout << "test_snapshot_prefix_cache: ALL 7 TESTS PASSED\n";
  return 0;
}
