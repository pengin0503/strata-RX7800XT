#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"

using namespace strata::glimmer::w9_sse_pcache;

namespace {

int g_tests_passed = 0;

void pass(const char* name) {
  ++g_tests_passed;
  std::cout << "[PASS] " << name << "\n";
}

std::vector<int32_t> make_tokens(size_t count, int32_t base = 100, int32_t edit_at = -1, int32_t edit_val = 99999) {
  std::vector<int32_t> toks(count);
  for (size_t i = 0; i < count; ++i) {
    toks[i] = base + static_cast<int32_t>(i);
  }
  if (edit_at >= 0 && static_cast<size_t>(edit_at) < count) {
    toks[static_cast<size_t>(edit_at)] = edit_val;
  }
  return toks;
}

void test_policy_constants() {
  static_assert(SseKeepalivePolicy::kIntervalMs == 1000ULL);
  static_assert(SseKeepalivePolicy::kMaxSilenceMs == 1300ULL);
  static_assert(SseKeepalivePolicy::kLegacyMaxSilenceMs == 15000ULL);
  static_assert(SseKeepalivePolicy::kPayload == ": keepalive\n\n");
  static_assert(PromptCacheBudget4GiB::kDefaultBudgetBytes == 4ULL * 1024ULL * 1024ULL * 1024ULL);
  static_assert(PromptCacheBudget4GiB::kLegacyBudgetBytes == 1ULL * 1024ULL * 1024ULL * 1024ULL);
  pass("policy_constants");
}

void test_env_kill_switch() {
  unsetenv(kEnvSsePcache4G);
  assert(env_sse_pcache_4g_enabled() == true);

  setenv(kEnvSsePcache4G, "", 1);
  assert(env_sse_pcache_4g_enabled() == true);

  setenv(kEnvSsePcache4G, "1", 1);
  assert(env_sse_pcache_4g_enabled() == true);

  setenv(kEnvSsePcache4G, "0", 1);
  assert(env_sse_pcache_4g_enabled() == false);

  // Restore default
  unsetenv(kEnvSsePcache4G);
  assert(env_sse_pcache_4g_enabled() == true);
  pass("env_kill_switch");
}

void test_sse_15s_prefill_keepalive() {
  SseKeepaliveTracker tracker(/*enabled=*/true, /*start_ms=*/0ULL);
  uint64_t emitted = 0ULL;
  uint64_t unlock_calls = 0ULL;
  std::string stream_out;

  tracker.run_wait_window(
      /*start_ms=*/0ULL,
      /*duration_ms=*/15000ULL,
      /*poll_step_ms=*/100ULL,
      KeepalivePhase::kLongPrefill,
      /*host_lock_held=*/true,
      [&](const KeepaliveEmitResult& r) {
        assert(r.should_emit);
        assert(r.released_host_lock);
        assert(r.payload == ": keepalive\n\n");
        assert(r.silence_ms == 1000ULL);
        stream_out.append(r.payload);
        ++emitted;
      },
      [&](uint64_t /*t_ms*/) { ++unlock_calls; });

  const KeepaliveStats st = tracker.stats();
  assert(emitted == 15ULL);
  assert(st.total_emissions == 15ULL);
  assert(st.prefill_emissions == 15ULL);
  assert(st.model_load_emissions == 0ULL);
  assert(st.host_lock_releases == 15ULL);
  assert(unlock_calls == 150ULL);
  assert(st.max_silence_ms <= 1000ULL);
  assert(st.within_silence_budget(SseKeepalivePolicy::kMaxSilenceMs));
  assert(stream_out.size() == 15U * SseKeepalivePolicy::kPayload.size());

  std::cout << "[METRIC] sse_prefill_15s enabled_max_silence_ms=" << st.max_silence_ms
            << " emissions=" << st.total_emissions
            << " host_lock_releases=" << st.host_lock_releases << "\n";
  pass("sse_15s_prefill_keepalive");
}

void test_sse_model_load_and_data_reset() {
  SseKeepaliveTracker tracker(/*enabled=*/true, /*start_ms=*/1000ULL);
  tracker.set_phase(KeepalivePhase::kModelLoad);

  auto r1 = tracker.tick(1500ULL, true);
  assert(!r1.should_emit);
  assert(r1.silence_ms == 500ULL);

  auto r2 = tracker.tick(2000ULL, true);
  assert(r2.should_emit);
  assert(r2.released_host_lock);
  assert(r2.payload == ": keepalive\n\n");

  // Data frame at 2600 ms resets silence timer.
  tracker.notify_data_frame(2600ULL);
  tracker.set_phase(KeepalivePhase::kStreaming);

  auto r3 = tracker.tick(3500ULL, false);
  assert(!r3.should_emit);
  assert(r3.silence_ms == 900ULL);

  auto r4 = tracker.tick(3600ULL, false);
  assert(r4.should_emit);
  assert(!r4.released_host_lock);

  const KeepaliveStats st = tracker.stats();
  assert(st.model_load_emissions == 1ULL);
  assert(st.streaming_emissions == 1ULL);
  assert(st.total_emissions == 2ULL);
  assert(st.data_frames == 1ULL);
  assert(st.max_silence_ms == 1000ULL);
  pass("sse_model_load_and_data_reset");
}

void test_sse_disabled_kill_switch() {
  SseKeepaliveTracker tracker(/*enabled=*/false, /*start_ms=*/0ULL);
  uint64_t emitted = 0ULL;

  tracker.run_wait_window(
      /*start_ms=*/0ULL,
      /*duration_ms=*/15000ULL,
      /*poll_step_ms=*/100ULL,
      KeepalivePhase::kLongPrefill,
      /*host_lock_held=*/true,
      [&](const KeepaliveEmitResult&) { ++emitted; },
      [&](uint64_t) {});

  const KeepaliveStats st = tracker.stats();
  assert(emitted == 0ULL);
  assert(st.total_emissions == 0ULL);
  assert(st.host_lock_releases == 0ULL);
  assert(st.max_silence_ms == 15000ULL);
  assert(!st.within_silence_budget(SseKeepalivePolicy::kMaxSilenceMs));

  std::cout << "[METRIC] sse_prefill_15s disabled_max_silence_ms=" << st.max_silence_ms
            << " emissions=" << st.total_emissions << "\n";
  pass("sse_disabled_kill_switch");
}

void test_cache_4g_vs_legacy_1g_eviction() {
  constexpr uint64_t kEntryBytes = 768ULL * kMiB;  // 4 * 768 MiB = 3 GiB

  PromptCacheBudget4GiB cache_4g(/*enabled=*/true);
  PromptCacheBudget4GiB cache_1g(/*enabled=*/false);

  assert(cache_4g.effective_budget_bytes() == 4ULL * kGiB);
  assert(cache_1g.effective_budget_bytes() == 1ULL * kGiB);

  const auto tok_a = make_tokens(2048, 1000);
  const auto tok_b = make_tokens(2048, 2000);
  const auto tok_c = make_tokens(2048, 3000);
  const auto tok_d = make_tokens(2048, 4000);

  assert(cache_4g.insert_checkpoint(1, tok_a, kEntryBytes));
  assert(cache_4g.insert_checkpoint(2, tok_b, kEntryBytes));
  assert(cache_4g.park_session(3, tok_c, kEntryBytes));
  assert(cache_4g.park_session(4, tok_d, kEntryBytes));

  assert(cache_1g.insert_checkpoint(1, tok_a, kEntryBytes));
  assert(cache_1g.insert_checkpoint(2, tok_b, kEntryBytes));
  assert(cache_1g.park_session(3, tok_c, kEntryBytes));
  assert(cache_1g.park_session(4, tok_d, kEntryBytes));

  // 4 GiB keeps all 4 entries (3 GiB used, 0 evictions).
  assert(cache_4g.size() == 4U);
  assert(cache_4g.stats().evictions == 0ULL);
  assert(cache_4g.used_bytes() == 3ULL * kGiB);

  // Legacy 1 GiB can only keep 1 entry (768 MiB used, 3 evictions).
  assert(cache_1g.size() == 1U);
  assert(cache_1g.stats().evictions == 3ULL);
  assert(!cache_1g.contains(1));
  assert(!cache_1g.contains(2));
  assert(!cache_1g.contains(3));
  assert(cache_1g.contains(4));

  // Edited turn based on tok_a (diverge at token 1800, total 2200 tokens)
  auto edited_a = make_tokens(2200, 1000);
  edited_a[1800] = 777777;

  const auto hit_4g = cache_4g.lookup_longest_prefix(edited_a);
  const auto miss_1g = cache_1g.lookup_longest_prefix(edited_a);

  assert(hit_4g.hit);
  assert(hit_4g.entry_id == 1ULL);
  assert(hit_4g.matched_prefix_tokens == 1800U);
  assert(hit_4g.tokens_saved == 1800U);
  assert(hit_4g.reprefill_tokens == 400U);

  assert(!miss_1g.hit);
  assert(miss_1g.tokens_saved == 0U);
  assert(miss_1g.reprefill_tokens == 2200U);

  std::cout << "[METRIC] pcache_4g_vs_1g used_4g_mib=" << (cache_4g.used_bytes() / kMiB)
            << " evictions_4g=" << cache_4g.stats().evictions
            << " evictions_1g=" << cache_1g.stats().evictions
            << " edit_tokens_saved_4g=" << hit_4g.tokens_saved
            << " edit_tokens_saved_1g=" << miss_1g.tokens_saved << "\n";
  pass("cache_4g_vs_legacy_1g_eviction");
}

void test_lru_promotion_and_eviction_order() {
  constexpr uint64_t kUnit = 1ULL * kGiB;
  PromptCacheBudget4GiB cache(/*enabled=*/true, 3ULL * kGiB);

  const auto t1 = make_tokens(128, 100);
  const auto t2 = make_tokens(128, 500);
  const auto t3 = make_tokens(128, 900);
  const auto t4 = make_tokens(128, 1300);

  assert(cache.insert_checkpoint(10, t1, kUnit));
  assert(cache.insert_checkpoint(20, t2, kUnit));
  assert(cache.insert_checkpoint(30, t3, kUnit));

  // Hit entry 10 so it becomes MRU; entry 20 is now LRU.
  auto q1 = make_tokens(140, 100);
  const auto r = cache.lookup_longest_prefix(q1);
  assert(r.hit && r.entry_id == 10ULL && r.tokens_saved == 128U);

  // Inserting entry 40 must evict entry 20 (LRU), keeping 10, 30, 40.
  assert(cache.insert_checkpoint(40, t4, kUnit));
  assert(cache.contains(10));
  assert(!cache.contains(20));
  assert(cache.contains(30));
  assert(cache.contains(40));
  assert(cache.stats().evictions == 1ULL);
  assert(cache.stats().evicted_bytes == kUnit);
  pass("lru_promotion_and_eviction_order");
}

void test_longest_prefix_resume_and_lora_fence() {
  PromptCacheBudget4GiB cache(/*enabled=*/true);

  const auto shared_1024 = make_tokens(1024, 10);
  const auto shared_3072 = make_tokens(3072, 10);
  const auto wrong_lora  = make_tokens(4096, 10);

  assert(cache.insert_checkpoint(1, shared_1024, 256ULL * kMiB, /*lora_epoch=*/2));
  assert(cache.insert_checkpoint(2, shared_3072, 512ULL * kMiB, /*lora_epoch=*/2));
  assert(cache.park_session(3, wrong_lora, 512ULL * kMiB, /*lora_epoch=*/99));

  // Edited turn diverges at index 2500 (after 1024, before 3072).
  auto edited = make_tokens(3200, 10);
  edited[2500] = -42;

  const auto res = cache.lookup_longest_prefix(edited, /*current_lora_epoch=*/2);
  assert(res.hit);
  assert(res.entry_id == 2ULL);
  assert(res.kind == CacheEntryKind::kSharedCheckpoint);
  assert(res.matched_prefix_tokens == 2500U);
  assert(res.tokens_saved == 2500U);
  assert(res.reprefill_tokens == 700U);

  // Full exact match reserves 1 token for fresh next-token logits.
  const auto exact = cache.lookup_longest_prefix(shared_1024, /*current_lora_epoch=*/2);
  assert(exact.hit);
  assert(exact.matched_prefix_tokens == 1023U);
  assert(exact.reprefill_tokens == 1U);

  // Accounting check
  const PromptCacheStats st = cache.stats();
  assert(st.lookups == 2ULL);
  assert(st.hits == 2ULL);
  assert(st.misses == 0ULL);
  assert(std::fabs(st.hit_rate() - 1.0) < 1e-9);
  assert(st.total_prompt_tokens == 4224ULL);
  assert(st.total_tokens_saved == 3523ULL);
  assert(st.total_reprefill_tokens == 701ULL);
  assert(std::fabs(st.token_reuse_ratio() - (3523.0 / 4224.0)) < 1e-9);

  // Oversized rejection & dynamic kill-switch shrink
  assert(!cache.insert_checkpoint(99, shared_1024, 5ULL * kGiB, 2));
  assert(cache.stats().rejected_oversized == 1ULL);

  cache.set_enabled(false);
  assert(cache.effective_budget_bytes() == 1ULL * kGiB);
  assert(cache.used_bytes() <= 1ULL * kGiB);

  std::cout << "[METRIC] pcache_longest_prefix hit_rate=" << st.hit_rate()
            << " token_reuse_ratio=" << st.token_reuse_ratio()
            << " saved_tokens=" << st.total_tokens_saved
            << " reprefill_tokens=" << st.total_reprefill_tokens << "\n";
  pass("longest_prefix_resume_and_lora_fence");
}

}  // namespace

int main() {
  test_policy_constants();
  test_env_kill_switch();
  test_sse_15s_prefill_keepalive();
  test_sse_model_load_and_data_reset();
  test_sse_disabled_kill_switch();
  test_cache_4g_vs_legacy_1g_eviction();
  test_lru_promotion_and_eviction_order();
  test_longest_prefix_resume_and_lora_fence();

  std::cout << "ALL " << g_tests_passed << " TESTS PASSED\n";
  return 0;
}
