#include <array>
#include "nemochonk_prefix_cache.hpp"

#include <cassert>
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

void assert_invariants(const CoupledHybridPrefixCache& cache) {
  std::string reason;
  const bool ok = cache.verify_invariants(&reason);
  if (!ok) {
    std::cerr << "Invariant failure: " << reason << "\n";
  }
  assert(ok);
}

void test_architecture_constants_and_config_validation() {
  DsaKvConfig dsa_cfg{};
  dsa_cfg.max_context_tokens = 4096;
  dsa_cfg.page_size_tokens = 64;
  dsa_cfg.fp8_cache = true;
  const DsaKvLayout layout = compute_dsa_kv_layout(dsa_cfg);
  assert(layout.valid);
  assert(layout.bytes_per_page_all_layers == 327680ULL);
  assert(dsa_kv_bytes_per_page(64, true) == layout.bytes_per_page_all_layers);
  assert(dsa_kv_bytes_per_page(64, false) == 655360ULL);
  assert(kGdpTotalStateBytes == 25952256ULL);

  // 0-SSD invariant: disk spill must be rejected.
  PrefixCacheConfig bad_disk{};
  bad_disk.allow_disk_spill = true;
  std::string reason;
  assert(!validate_prefix_cache_config(bad_disk, &reason));
  assert(!reason.empty());

  CoupledHybridPrefixCache invalid_cache(bad_disk);
  assert(!invalid_cache.is_valid());
  const auto res = invalid_cache.insert_prefix(make_tokens(64, 1));
  assert(!res.ok);
  assert(invalid_cache.stats().rejected_inserts == 1);

  PrefixCacheConfig bad_page{};
  bad_page.page_size_tokens = 0;
  assert(!validate_prefix_cache_config(bad_page));

  PrefixCacheConfig bad_stride{};
  bad_stride.gdp_snapshot_stride_pages = 0;
  assert(!validate_prefix_cache_config(bad_stride));
}

void test_coupled_insert_match_and_branch_sharing() {
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens = 64;
  cfg.fp8_dsa_kv = true;
  cfg.gdp_snapshot_tier = StateTier::Ram;
  cfg.gdp_snapshot_stride_pages = 1;
  cfg.max_vram_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;

  CoupledHybridPrefixCache cache(cfg);
  assert(cache.is_valid());

  // Shorter than 1 page (64 tokens) is rejected cleanly with 0 bytes used.
  const auto short_ins = cache.insert_prefix(make_tokens(63, 10));
  assert(!short_ins.ok);
  assert(cache.stats().total_used_bytes() == 0);
  assert_invariants(cache);

  // Insert 256 + 23 trailing unaligned tokens -> aligns to 4 pages (256 tokens).
  auto prompt_a = make_tokens(279, 100);
  const auto ins_a = cache.insert_prefix(prompt_a, /*terminal_gdp_checksum=*/0xABCD1234ULL);
  assert(ins_a.ok);
  assert(!ins_a.was_duplicate);
  assert(ins_a.aligned_pages == 4);
  assert(ins_a.aligned_tokens == 256);
  assert(ins_a.reused_pages == 0);
  assert(ins_a.inserted_new_pages == 4);
  assert(ins_a.attached_new_gdp_snapshots == 4);
  assert(ins_a.dsa_kv_page_table.size() == 4);
  assert(ins_a.gdp_snapshot_id != kInvalidGdpSnapshotId);
  assert(cache.stats().vram_dsa_kv_bytes == 4ULL * 327680ULL);
  assert(cache.stats().vram_gdp_state_bytes == 0ULL);
  assert(cache.stats().ram_gdp_state_bytes == 4ULL * kGdpTotalStateBytes);
  assert_invariants(cache);

  // Match full prompt_a -> atomically restores 4 DSA pages + terminal GDP snapshot.
  const auto match_a = cache.match_prefix(prompt_a);
  assert(match_a.hit);
  assert(match_a.matched_pages == 4);
  assert(match_a.matched_tokens == 256);
  assert(match_a.dsa_kv_page_table == ins_a.dsa_kv_page_table);
  assert(match_a.gdp_snapshot_id == ins_a.gdp_snapshot_id);
  assert(match_a.gdp_state_checksum == 0xABCD1234ULL);
  assert(match_a.gdp_snapshot_tier == StateTier::Ram);
  assert_invariants(cache);

  // Branch prompt_b shares first 2 pages (128 tokens) with prompt_a, diverges at page 3.
  auto prompt_b = make_tokens(192, 100);
  prompt_b[128] = 999999U; // Diverge on first token of page 3
  const auto ins_b = cache.insert_prefix(prompt_b, 0xBEEF0001ULL);
  assert(ins_b.ok);
  assert(ins_b.reused_pages == 2);
  assert(ins_b.inserted_new_pages == 1);
  assert(ins_b.attached_new_gdp_snapshots == 1);
  assert(ins_b.dsa_kv_page_table.size() == 3);
  assert(ins_b.dsa_kv_page_table[0] == ins_a.dsa_kv_page_table[0]);
  assert(ins_b.dsa_kv_page_table[1] == ins_a.dsa_kv_page_table[1]);
  assert(ins_b.dsa_kv_page_table[2] != ins_a.dsa_kv_page_table[2]);
  // Exact total: 5 DSA pages + 5 GDP snapshots (no double-counting of shared 2 pages).
  assert(cache.stats().live_nodes == 5);
  assert(cache.stats().vram_dsa_kv_bytes == 5ULL * 327680ULL);
  assert(cache.stats().ram_gdp_state_bytes == 5ULL * kGdpTotalStateBytes);
  assert_invariants(cache);

  // Query sharing 2 pages + diverging at token 130 hits exactly 2 pages (128 tokens).
  auto query_c = make_tokens(192, 100);
  query_c[130] = 888888U;
  const auto match_c = cache.match_prefix(query_c);
  assert(match_c.hit);
  assert(match_c.matched_pages == 2);
  assert(match_c.matched_tokens == 128);
  assert(match_c.dsa_kv_page_table.size() == 2);
  assert(match_c.dsa_kv_page_table[0] == ins_a.dsa_kv_page_table[0]);
  assert(match_c.dsa_kv_page_table[1] == ins_a.dsa_kv_page_table[1]);
  assert(match_c.gdp_snapshot_id != kInvalidGdpSnapshotId);
  assert(match_c.gdp_snapshot_id != ins_a.gdp_snapshot_id);
  assert_invariants(cache);
}

void test_strided_gdp_atomic_rollback_and_upgrade() {
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens = 64;
  cfg.gdp_snapshot_stride_pages = 2; // Snapshots at depths 2, 4, ... (plus terminal)
  cfg.gdp_snapshot_tier = StateTier::Ram;
  cfg.max_vram_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;

  CoupledHybridPrefixCache cache(cfg);
  auto p4 = make_tokens(256, 500);
  const auto ins4 = cache.insert_prefix(p4, 0x4444ULL);
  assert(ins4.ok);
  assert(ins4.inserted_new_pages == 4);
  assert(ins4.attached_new_gdp_snapshots == 2); // Only depths 2 and 4
  assert(cache.stats().live_dsa_pages == 4);
  assert(cache.stats().live_gdp_snapshots == 2);
  assert(cache.stats().ram_gdp_state_bytes == 2ULL * kGdpTotalStateBytes);
  assert_invariants(cache);

  // Query of 3 pages (192 tokens): page 3 has DSA KV but NO GDP snapshot yet.
  // Atomic coupled lookup MUST stop at page 2 (128 tokens) where both DSA KV and GDP exist!
  auto p3 = make_tokens(192, 500);
  const auto m3 = cache.match_prefix(p3);
  assert(m3.hit);
  assert(m3.matched_pages == 2);
  assert(m3.matched_tokens == 128);
  assert(m3.dsa_kv_page_table.size() == 2);
  assert(m3.gdp_snapshot_id != kInvalidGdpSnapshotId);

  // Now explicitly insert p3: should attach ONLY 1 GDP snapshot on existing page 3, 0 new DSA pages.
  const auto ins3 = cache.insert_prefix(p3, 0x3333ULL);
  assert(ins3.ok);
  assert(!ins3.was_duplicate);
  assert(ins3.reused_pages == 3);
  assert(ins3.inserted_new_pages == 0);
  assert(ins3.attached_new_gdp_snapshots == 1);
  assert(cache.stats().live_dsa_pages == 4);
  assert(cache.stats().live_gdp_snapshots == 3);
  assert(cache.stats().vram_dsa_kv_bytes == 4ULL * 327680ULL);
  assert(cache.stats().ram_gdp_state_bytes == 3ULL * kGdpTotalStateBytes);
  assert_invariants(cache);

  // Now matching p3 hits all 3 pages atomically!
  const auto m3_after = cache.match_prefix(p3);
  assert(m3_after.hit);
  assert(m3_after.matched_pages == 3);
  assert(m3_after.matched_tokens == 192);
  assert(m3_after.dsa_kv_page_table.size() == 3);
  assert(m3_after.gdp_state_checksum == 0x3333ULL);
  assert_invariants(cache);
}

void test_duplicate_insert_safety() {
  PrefixCacheConfig cfg{};
  cfg.max_vram_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;

  CoupledHybridPrefixCache cache(cfg);
  auto p = make_tokens(128, 42);
  const auto first = cache.insert_prefix(p, 0x1111ULL);
  assert(first.ok && !first.was_duplicate);
  const uint64_t vram_after_first = cache.stats().vram_used_bytes();
  const uint64_t ram_after_first = cache.stats().ram_used_bytes();

  for (int i = 0; i < 5; ++i) {
    const auto dup = cache.insert_prefix(p, 0x9999ULL);
    assert(dup.ok);
    assert(dup.was_duplicate);
    assert(dup.inserted_new_pages == 0);
    assert(dup.attached_new_gdp_snapshots == 0);
    assert(dup.dsa_kv_page_table == first.dsa_kv_page_table);
    assert(dup.gdp_snapshot_id == first.gdp_snapshot_id);
    assert(cache.stats().vram_used_bytes() == vram_after_first);
    assert(cache.stats().ram_used_bytes() == ram_after_first);
    assert_invariants(cache);
  }
  assert(cache.stats().duplicate_inserts == 5);
}

void test_strict_lru_eviction_and_vram_tier() {
  // RAM cap fits exactly 3 GDP snapshots.
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens = 64;
  cfg.gdp_snapshot_tier = StateTier::Ram;
  cfg.max_vram_bytes = 16ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 3ULL * kGdpTotalStateBytes;

  CoupledHybridPrefixCache cache(cfg);
  auto a = make_tokens(64, 1000);
  auto b = make_tokens(64, 2000);
  auto c = make_tokens(64, 3000);
  auto d = make_tokens(64, 4000);

  assert(cache.insert_prefix(a).ok);
  assert(cache.insert_prefix(b).ok);
  assert(cache.insert_prefix(c).ok);
  assert(cache.stats().live_nodes == 3);
  assert_invariants(cache);

  // Touch A -> LRU order is now B (oldest), C, A (newest).
  assert(cache.match_prefix(a).hit);

  // Insert D -> must evict B (strictly LRU), keeping A and C.
  assert(cache.insert_prefix(d).ok);
  assert(cache.stats().evictions == 1);
  assert(cache.stats().live_nodes == 3);
  assert(cache.stats().ram_used_bytes() == 3ULL * kGdpTotalStateBytes);
  assert(!cache.match_prefix(b).hit);
  assert(cache.match_prefix(a).hit);
  assert(cache.match_prefix(c).hit);
  assert(cache.match_prefix(d).hit);
  assert_invariants(cache);

  // Multi-page ancestor LRU ordering test:
  // Insert X1->X2 (oldest), then Y1 (newer). Evicting 2 nodes must evict X2 then X1 (NOT Y1!).
  cache.clear();
  auto x12 = make_tokens(128, 5000);
  auto y1 = make_tokens(64, 6000);
  assert(cache.insert_prefix(x12).ok); // X1, X2 at tick T1
  assert(cache.insert_prefix(y1).ok);  // Y1 at tick T2 > T1
  assert(cache.evict_lru_one());       // Evicts X2 (tick T1)
  assert(cache.evict_lru_one());       // X1 (tick T1) became leaf and is older than Y1 (tick T2)
  assert(!cache.match_prefix(make_tokens(64, 5000)).hit);
  assert(cache.match_prefix(y1).hit);
  assert_invariants(cache);

  // VRAM-only tier test: both DSA KV pages and GDP snapshots share max_vram_bytes; RAM stays 0.
  PrefixCacheConfig vram_cfg{};
  vram_cfg.gdp_snapshot_tier = StateTier::Vram;
  vram_cfg.max_vram_bytes = 2ULL * (327680ULL + kGdpTotalStateBytes);
  vram_cfg.max_ram_bytes = 0;

  CoupledHybridPrefixCache vram_cache(vram_cfg);
  assert(vram_cache.insert_prefix(a).ok);
  assert(vram_cache.insert_prefix(b).ok);
  assert(vram_cache.stats().ram_used_bytes() == 0);
  assert(vram_cache.stats().vram_used_bytes() == vram_cfg.max_vram_bytes);
  // Inserting C evicts A in VRAM tier.
  assert(vram_cache.insert_prefix(c).ok);
  assert(vram_cache.stats().ram_used_bytes() == 0);
  assert(vram_cache.stats().vram_used_bytes() == vram_cfg.max_vram_bytes);
  assert(!vram_cache.match_prefix(a).hit);
  assert(vram_cache.match_prefix(b).hit);
  assert(vram_cache.match_prefix(c).hit);
  assert_invariants(vram_cache);
}

void test_refcount_pinning_raii_lease_and_atomic_rejection() {
  PrefixCacheConfig cfg{};
  cfg.gdp_snapshot_tier = StateTier::Ram;
  cfg.max_vram_bytes = 16ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 2ULL * kGdpTotalStateBytes; // Fits 2 snapshots max

  CoupledHybridPrefixCache cache(cfg);
  auto a = make_tokens(64, 100);
  auto b = make_tokens(64, 200);
  auto c = make_tokens(64, 300);

  assert(cache.insert_prefix(a).ok);
  assert(cache.insert_prefix(b).ok);
  assert_invariants(cache);

  {
    // Pin A via RAII lease (even though A is older than B!).
    auto [match_a, lease_a] = cache.acquire_prefix(a);
    assert(match_a.hit && match_a.pinned && lease_a.active());
    assert(cache.ref_count(match_a.matched_node_id) == 1);
    assert(cache.stats().pinned_nodes == 1);
    assert_invariants(cache);

    // Insert C: A is pinned so B must be evicted instead of A.
    assert(cache.insert_prefix(c).ok);
    assert(!cache.match_prefix(b).hit);
    assert(cache.match_prefix(a).hit);
    assert(cache.match_prefix(c).hit);
    assert_invariants(cache);

    // Pin C as well: now ALL 2 slots are pinned!
    auto [match_c, lease_c] = cache.acquire_prefix(c);
    assert(match_c.hit && lease_c.active());
    assert(cache.stats().pinned_nodes == 2);

    // Insert D must fail atomically without evicting A or C.
    auto d = make_tokens(64, 400);
    const auto ins_d = cache.insert_prefix(d);
    assert(!ins_d.ok);
    assert(cache.stats().rejected_inserts == 1);
    assert(cache.match_prefix(a).hit);
    assert(cache.match_prefix(c).hit);
    assert_invariants(cache);

    // Explicit double-release protection: manually releasing after lease_c.release() returns false.
    const NodeId cid = match_c.matched_node_id;
    lease_c.release();
    assert(!lease_c.active());
    assert(cache.ref_count(cid) == 0);
    assert(!cache.release_pin(cid)); // Safe no-op
    assert_invariants(cache);
  }

  // After lease_a goes out of scope, all nodes are unpinned and evictable.
  assert(cache.stats().pinned_nodes == 0);
  const uint64_t evicted = cache.evict_all_unpinned();
  assert(evicted == 2);
  assert(cache.stats().live_nodes == 0);
  assert(cache.stats().total_used_bytes() == 0);
  assert_invariants(cache);
}

void test_prompt_stability_linter() {
  // Stable system prompt -> 0 warnings.
  const std::string stable_prompt =
      "You are NemoChonk-Nano code reviewer. Analyze memory safety, locking order, "
      "and integer overflow risks in C++20 headers. Follow repo conventions strictly.";
  const auto ok_report = lint_prompt_prefix_stability(stable_prompt);
  assert(ok_report.stable);
  assert(ok_report.warnings.empty());

  // Unstable prompt with ISO timestamp, UUID, Unix epoch, standalone date/time, and request_id.
  const std::string unstable_prompt =
      "System init at 2026-12-18T09:26:34Z | req: 550e8400-e29b-41d4-a716-446655440000 | "
      "epoch=1766017594 | ms=1766017594123 | date=2026-12-19 | clock=14:35:09 | "
      "session_id=\"sess_9f8e7d6c5b4a\"";
  const auto bad_report = lint_prompt_prefix_stability(unstable_prompt);
  assert(!bad_report.stable);
  assert(bad_report.warnings.size() == 7);
  assert(bad_report.warnings[0].kind == StabilityIssueKind::IsoTimestamp);
  assert(bad_report.warnings[0].matched_snippet == "2026-12-18T09:26:34Z");
  assert(bad_report.warnings[1].kind == StabilityIssueKind::Uuid);
  assert(bad_report.warnings[1].matched_snippet == "550e8400-e29b-41d4-a716-446655440000");
  assert(bad_report.warnings[2].kind == StabilityIssueKind::UnixEpochTimestamp);
  assert(bad_report.warnings[2].matched_snippet == "1766017594");
  assert(bad_report.warnings[3].kind == StabilityIssueKind::UnixEpochTimestamp);
  assert(bad_report.warnings[3].matched_snippet == "1766017594123");
  assert(bad_report.warnings[4].kind == StabilityIssueKind::DateLiteral);
  assert(bad_report.warnings[4].matched_snippet == "2026-12-19");
  assert(bad_report.warnings[5].kind == StabilityIssueKind::TimeOfDay);
  assert(bad_report.warnings[5].matched_snippet == "14:35:09");
  assert(bad_report.warnings[6].kind == StabilityIssueKind::RequestOrSessionId);

  // Prefix windowing: UUID in user suffix after cached prefix is NOT flagged when prefix_bytes bounds it.
  const std::string windowed =
      stable_prompt + "\nUser request UUID: 550e8400-e29b-41d4-a716-446655440000";
  const auto prefix_only = lint_prompt_prefix_stability(windowed, stable_prompt.size());
  assert(prefix_only.stable);
  const auto full_scan = lint_prompt_prefix_stability(windowed);
  assert(!full_scan.stable);
  assert(full_scan.warnings.size() == 1);
  assert(full_scan.warnings[0].kind == StabilityIssueKind::Uuid);
}

void test_randomized_stress_invariants() {
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens = 64;
  cfg.gdp_snapshot_tier = StateTier::Ram;
  cfg.gdp_snapshot_stride_pages = 1;
  cfg.max_vram_bytes = 32ULL * 1024ULL * 1024ULL;
  cfg.max_ram_bytes = 12ULL * kGdpTotalStateBytes;

  CoupledHybridPrefixCache cache(cfg);
  std::vector<NodeId> active_pins;

  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_rand = [&rng]() -> uint64_t {
    rng ^= rng << 13U;
    rng ^= rng >> 7U;
    rng ^= rng << 17U;
    return rng;
  };

  for (int step = 0; step < 400; ++step) {
    const uint64_t op = next_rand() % 10ULL;
    // Build a prompt with shared root chunks (from 4 choices) + 1..4 pages.
    const uint32_t pages = static_cast<uint32_t>((next_rand() % 4ULL) + 1ULL);
    std::vector<TokenId> toks;
    toks.reserve(static_cast<size_t>(pages) * 64ULL);
    for (uint32_t p = 0; p < pages; ++p) {
      const TokenId chunk_tag = static_cast<TokenId>((next_rand() % 4ULL) + p * 10U);
      for (uint32_t t = 0; t < 64; ++t) {
        toks.push_back(chunk_tag * 1000U + t);
      }
    }

    if (op < 5) {
      cache.insert_prefix(toks, next_rand());
    } else if (op < 8) {
      const bool pin = (next_rand() % 3ULL) == 0ULL && active_pins.size() < 3;
      const auto m = cache.match_prefix(toks, pin);
      if (m.hit) {
        assert(m.dsa_kv_page_table.size() == m.matched_pages);
        assert(m.gdp_snapshot_id != kInvalidGdpSnapshotId);
        if (pin) {
          active_pins.push_back(m.matched_node_id);
        }
      }
    } else if (!active_pins.empty()) {
      const size_t idx = static_cast<size_t>(next_rand() % active_pins.size());
      const NodeId nid = active_pins[idx];
      active_pins.erase(active_pins.begin() + static_cast<std::ptrdiff_t>(idx));
      assert(cache.release_pin(nid));
    } else {
      cache.evict_lru_one();
    }
    assert_invariants(cache);
  }

  for (NodeId nid : active_pins) {
    assert(cache.release_pin(nid));
  }
  active_pins.clear();
  assert_invariants(cache);

  cache.evict_all_unpinned();
  assert(cache.stats().live_nodes == 0);
  assert(cache.stats().total_used_bytes() == 0);
  assert_invariants(cache);
}

void test_deep_prefix_single_owned_key_and_clear() {
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens=64;
  cfg.gdp_snapshot_stride_pages=kMaxPositionEmbeddings/64U;
  cfg.max_vram_bytes=8ULL<<30U;
  cfg.max_ram_bytes=1ULL<<30U;
  auto tokens=make_tokens(kMaxPositionEmbeddings,123);
  CoupledHybridPrefixCache cache(cfg);
  auto ins=cache.insert_prefix(std::span<const TokenId>(tokens),42);
  assert(ins.ok&&cache.stats().live_nodes==16384U);
  assert_invariants(cache);
  auto hit=cache.match_prefix(std::span<const TokenId>(tokens));
  assert(hit.hit&&hit.matched_tokens==tokens.size()&&hit.gdp_state_checksum==42);
  cache.clear();
  assert(cache.stats().live_nodes==0&&cache.stats().total_used_bytes()==0);
  assert_invariants(cache);
}
} // namespace

void test_real_terminal_snapshots_and_retirement() {
  PrefixCacheConfig cfg{};
  cfg.page_size_tokens=64;cfg.gdp_snapshot_stride_pages=2;
  cfg.gdp_snapshot_tier=StateTier::Ram;
  cfg.max_vram_bytes=64ULL*1024*1024;
  cfg.max_ram_bytes=512ULL*1024*1024;
  struct Released {std::array<GdpSnapshotId,8> ids{};size_t count=0;} released;
  {
    CoupledHybridPrefixCache cache(cfg);
    cache.set_snapshot_release_callback(&released,[](void* ctx,GdpSnapshotId id) noexcept {
      auto& r=*static_cast<Released*>(ctx);
      if(r.count<r.ids.size())r.ids[r.count++]=id;
    });
    auto p=make_tokens(256,700);
    auto p2=make_tokens(128,700);
    const auto terminal=cache.insert_prefix(p,0x44,true,false);
    assert(terminal.ok&&terminal.attached_new_gdp_snapshots==1&&terminal.dsa_kv_page_table.empty());
    assert(cache.stats().live_gdp_snapshots==1&&!cache.match_prefix(p2).hit);
    const auto compact=cache.match_prefix(p,false,false);
    assert(compact.hit&&compact.gdp_snapshot_id==terminal.gdp_snapshot_id&&compact.dsa_kv_page_table.empty());
    const auto normal=cache.match_prefix(p);
    assert(normal.hit&&normal.dsa_kv_page_table.size()==4);
    const auto shorter=cache.insert_prefix(p2,0x22,true,false);
    assert(shorter.ok&&shorter.attached_new_gdp_snapshots==1&&cache.stats().live_gdp_snapshots==2);
    assert(!cache.invalidate_snapshot(terminal.leaf_node_id,shorter.gdp_snapshot_id));
    assert(cache.invalidate_snapshot(terminal.leaf_node_id,terminal.gdp_snapshot_id));
    assert(!cache.invalidate_snapshot(terminal.leaf_node_id,terminal.gdp_snapshot_id));
    assert(released.count==1&&released.ids[0]==terminal.gdp_snapshot_id);
    assert(cache.match_prefix(p).gdp_snapshot_id==shorter.gdp_snapshot_id);
    const auto retried=cache.insert_prefix(p,0x55,true,false);
    assert(retried.ok&&!retried.was_duplicate&&retried.attached_new_gdp_snapshots==1);
    assert(retried.gdp_snapshot_id!=terminal.gdp_snapshot_id&&cache.match_prefix(p).gdp_state_checksum==0x55);
    assert(cache.evict_lru_one()&&released.count==2&&released.ids[1]==retried.gdp_snapshot_id);
    cache.clear();
    assert(released.count==3&&released.ids[2]==shorter.gdp_snapshot_id);
    assert(cache.verify_invariants());
    // Destroying a cache does not invoke borrowed callback context.
    assert(cache.insert_prefix(p,0x66,true,false).ok);
  }
  assert(released.count==3);
  std::puts("[PASS] terminal-only published states, optional page lists and exact retirement");
}

int main() {
  test_real_terminal_snapshots_and_retirement();
  test_architecture_constants_and_config_validation();
  test_coupled_insert_match_and_branch_sharing();
  test_strided_gdp_atomic_rollback_and_upgrade();
  test_duplicate_insert_safety();
  test_strict_lru_eviction_and_vram_tier();
  test_refcount_pinning_raii_lease_and_atomic_rejection();
  test_prompt_stability_linter();
  test_randomized_stress_invariants();
  test_deep_prefix_single_owned_key_and_clear();

  std::cout << "All nemochonk prefix cache tests passed!\n";
  return 0;
}
