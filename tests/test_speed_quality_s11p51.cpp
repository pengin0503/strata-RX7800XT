#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glimmer_serve_prefix_reuse.hpp"
#include "glimmer_serve_sse_utils.hpp"
#include "glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"

namespace {

void test_sse_keepalive_frame_and_interval_clamp() {
  using namespace strata::glimmer::serve_sse;
  const std::string_view ka = format_sse_keepalive();
  assert(ka == ": keepalive\n\n");
  assert(clamp_keepalive_interval_ms(0ULL) == 1ULL);
  assert(clamp_keepalive_interval_ms(1000ULL) == 1000ULL);
  assert(clamp_keepalive_interval_ms(15000ULL) == 15000ULL);
}

void test_prefix_reuse_max_cap_and_n_minus_1_checkpoint() {
  using namespace strata::glimmer::serve_prefix;

  PrefixKvCacheState cache;
  cache.max_cached_tokens = 6U;
  cache.lora_epoch = 1ULL;

  const auto d1 = cache.plan_reuse({10, 20, 30, 40}, 1ULL);
  cache.record_turn_completion({10, 20, 30, 40}, {50, 60, 70, 80}, d1, 1ULL);
  // 4 + 4 = 8 tokens exceeds max_cached_tokens = 6; record_turn_completion
  // intentionally clears instead of retaining a truncated live-KV view
  // (glimmer_serve_prefix_reuse.hpp "Never retain a truncated view").
  assert(cache.cached_tokens.empty());

  // N-1 prompt-end checkpoint planner (RedStrata 21ce403b).
  std::vector<int32_t> short_prompt(100U, 7);
  assert(PrefixKvCacheState::plan_n_minus_1_checkpoint(short_prompt, 0U, 256U) == 0U);

  std::vector<int32_t> long_prompt(300U, 9);
  assert(PrefixKvCacheState::plan_n_minus_1_checkpoint(long_prompt, 0U, 256U) == 299U);
  assert(PrefixKvCacheState::plan_n_minus_1_checkpoint(long_prompt, 299U, 256U) == 0U);
  assert(PrefixKvCacheState::plan_n_minus_1_checkpoint(long_prompt, 200U, 256U) == 299U);
}

void test_dual_pin_prompt_cache_retention() {
  using namespace strata::glimmer::w9_sse_pcache;

  // Budget = 300 bytes; each entry = 100 bytes -> holds at most 3 entries.
  PromptCacheBudget4GiB cache(/*enabled=*/true, /*budget_bytes=*/300ULL);

  const uint64_t id_main = 101ULL;
  const uint64_t id_compact = 102ULL;
  const uint64_t id_turn1 = 103ULL;
  const uint64_t id_turn2 = 104ULL;
  assert(cache.insert_checkpoint(id_main, {1, 2, 3, 4}, /*bytes=*/100ULL, /*lora_epoch=*/1ULL));
  assert(cache.insert_checkpoint(id_compact, {5, 6, 7, 8}, /*bytes=*/100ULL, /*lora_epoch=*/1ULL));
  assert(cache.insert_checkpoint(id_turn1, {9, 10, 11, 12}, /*bytes=*/100ULL, /*lora_epoch=*/1ULL));

  // Pin both main system+tools header and tool-less compaction header (max_pinned = 2).
  assert(cache.pin_entry(id_main));
  assert(cache.pin_entry(id_compact));
  assert(cache.pinned_count() == 2U);

  // Inserting a 4th entry must evict unpinned id_turn1, preserving both pinned headers!
  assert(cache.insert_checkpoint(id_turn2, {13, 14, 15, 16}, /*bytes=*/100ULL, /*lora_epoch=*/1ULL));
  assert(cache.pinned_count() == 2U);
  const auto lk_main = cache.lookup_longest_prefix({1, 2, 3, 4, 99}, /*current_lora_epoch=*/1ULL);
  assert(lk_main.hit && lk_main.entry_id == id_main);
  const auto lk_compact = cache.lookup_longest_prefix({5, 6, 7, 8, 99}, /*current_lora_epoch=*/1ULL);
  assert(lk_compact.hit && lk_compact.entry_id == id_compact);

  // Pinning a 3rd entry demotes the oldest pinned entry so pinned_count stays <= 2.
  assert(cache.pin_entry(id_turn2));
  assert(cache.pinned_count() == 2U);
}

void test_ttm_zero_cache_and_vram_reserve_invariants() {
  constexpr uint64_t kTotalVramMib = 16384ULL;
  constexpr uint64_t kMinReserveMib = 1152ULL;
  auto effective_reserve = [](uint64_t raw) -> uint64_t {
    return (raw < kMinReserveMib) ? kMinReserveMib : raw;
  };
  assert(effective_reserve(512ULL) == 1152ULL);
  assert(effective_reserve(1152ULL) == 1152ULL);
  assert(effective_reserve(2048ULL) == 2048ULL);
  assert((kTotalVramMib - effective_reserve(2048ULL)) < (kTotalVramMib - effective_reserve(1152ULL)));

  auto snapshot_moves = [](uint64_t conv_cache_mib, uint64_t pending_rounds) -> uint64_t {
    return (conv_cache_mib == 0ULL) ? 0ULL : pending_rounds;
  };
  assert(snapshot_moves(0ULL, 186ULL) == 0ULL);
  assert(snapshot_moves(8192ULL, 12ULL) == 12ULL);
}

}  // namespace

int main() {
  test_sse_keepalive_frame_and_interval_clamp();
  test_prefix_reuse_max_cap_and_n_minus_1_checkpoint();
  test_dual_pin_prompt_cache_retention();
  test_ttm_zero_cache_and_vram_reserve_invariants();
  return 0;
}
