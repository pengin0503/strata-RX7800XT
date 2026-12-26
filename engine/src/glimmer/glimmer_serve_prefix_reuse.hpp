#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Single-User Serve Prefix KV Cache Reuse Policy
// Pure C++20 header-only state tracker & SWA-ring-safe reuse planner.
//
// Invariants enforced by plan_reuse():
//   1. LoRA epoch fence: any hot LoRA scale mutation (POST /v1/lora) bumps
//      lora_epoch and invalidates prefix reuse so stale adapter KV is never
//      attended to.
//   2. SWA ring safety: target SWA ring buffers overwrite slots
//      < cached_tokens.size() - swa_window once cached_tokens.size() exceeds
//      swa_window. Reuse is therefore permitted ONLY when:
//        (a) cached_tokens.size() <= swa_window  (no SWA wrap yet), OR
//        (b) lcp == cached_tokens.size()         (strict append onto live KV).
//      Diverging prefixes after wrap fall back cleanly to reuse_len = 0.
//   3. Non-empty suffix: reuse_len <= new_prompt.size() - 1 so at least 1
//      token is always evaluated to produce fresh next-token logits.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::glimmer::serve_prefix {

struct PrefixReuseDecision {
  size_t reuse_len = 0U;
  size_t prefill_len = 0U;
  size_t lcp = 0U;
  bool hit = false;
  bool invalidated_by_lora = false;
  bool invalidated_by_swa_wrap = false;
  bool swa_wrapped = false;
  uint64_t expected_lora_epoch = 0U;
  uint64_t cache_generation = 0U;
  const char* reason = "cold_cache";
};

struct PrefixKvCacheState {
  std::vector<int32_t> cached_tokens;
  uint64_t cache_generation = 0U;
  uint64_t lora_epoch = 0U;
  int swa_window = 2048;
  bool has_q8_global_kv = false;
  // Wave s11p51: optional max_ctx cap to prevent unbounded cached_tokens growth.
  size_t max_cached_tokens = 524288U;  // Wave s11p64: 512K cap

  // Cumulative serving telemetry
  uint64_t total_requests = 0U;
  uint64_t prefix_hits = 0U;
  uint64_t total_prompt_tokens = 0U;
  uint64_t total_reused_tokens = 0U;

  [[nodiscard]] PrefixReuseDecision plan_reuse(
      const std::vector<int32_t>& new_prompt,
      uint64_t current_lora_epoch) const noexcept {
    PrefixReuseDecision d{};
    d.expected_lora_epoch = lora_epoch;
    d.cache_generation = cache_generation;

    if (new_prompt.empty()) {
      d.reason = "empty_prompt";
      return d;
    }

    d.prefill_len = new_prompt.size();

    if (current_lora_epoch != lora_epoch) {
      d.invalidated_by_lora = true;
      d.reason = "lora_epoch_mismatch";
      return d;
    }

    if (cached_tokens.empty()) {
      d.reason = "cold_cache";
      return d;
    }

    // Compute longest common prefix (LCP)
    const size_t min_len = std::min(cached_tokens.size(), new_prompt.size());
    size_t lcp = 0U;
    // Compare long matching runs in blocks, then locate the exact divergent token.
    constexpr size_t block = 1024;
    while (min_len - lcp >= block &&
           std::memcmp(cached_tokens.data() + lcp, new_prompt.data() + lcp,
                       block * sizeof(int32_t)) == 0) {
      lcp += block;
    }
    while (lcp < min_len && cached_tokens[lcp] == new_prompt[lcp]) {
      ++lcp;
    }
    d.lcp = lcp;

    // Determine whether SWA ring buffer has wrapped past slot 0.
    // A non-positive swa_window conservatively treats the ring as wrapped.
    const bool swa_wrapped =
        (swa_window <= 0) ||
        (cached_tokens.size() > static_cast<size_t>(swa_window));
    d.swa_wrapped = swa_wrapped;

    // SWA ring safety: if slots < cached_tokens.size() - swa_window have been
    // overwritten, any divergence (lcp < cached_tokens.size()) cannot be served
    // safely from the ring buffer -> force full prefill.
    if (swa_wrapped && lcp < cached_tokens.size()) {
      d.invalidated_by_swa_wrap = true;
      d.reuse_len = 0U;
      d.prefill_len = new_prompt.size();
      d.hit = false;
      d.reason = "swa_wrap_divergence";
      return d;
    }

    // Clamp so at least 1 suffix token is always evaluated for next-token logits.
    const size_t max_reusable = new_prompt.size() - 1U;
    d.reuse_len = std::min(lcp, max_reusable);
    d.prefill_len = new_prompt.size() - d.reuse_len;
    d.hit = (d.reuse_len > 0U);

    if (!d.hit) {
      d.reason = (lcp == 0U) ? "no_overlap" : "single_token_prompt";
    } else if (lcp == cached_tokens.size()) {
      d.reason = "strict_append";
    } else {
      d.reason = "no_wrap_prefix_hit";
    }
    return d;
  }

  void record_turn_completion(
      const std::vector<int32_t>& prompt_tokens,
      const std::vector<int32_t>& generated_tokens,
      size_t reused_tokens,
      uint64_t current_lora_epoch) {
    if (current_lora_epoch < lora_epoch) {
      return;  // Monotonic epoch fence: never roll back past a newer invalidation.
    }
    if (generated_tokens.size() > std::numeric_limits<size_t>::max() - prompt_tokens.size()) {
      return;
    }
    const size_t prompt_size = prompt_tokens.size();
    const size_t total = prompt_size + generated_tokens.size();
    const size_t kept = cached_tokens.size();
    if (max_cached_tokens && total > max_cached_tokens) {
      // Never retain a truncated view of live KV state.
      cached_tokens.clear();
    } else if (kept && reused_tokens == kept && kept <= prompt_size &&
               &prompt_tokens != &cached_tokens && &generated_tokens != &cached_tokens &&
               std::memcmp(cached_tokens.data(), prompt_tokens.data(), kept * sizeof(int32_t)) == 0) {
      // Recheck the public caller's reuse hint. Reserve both tails before mutation.
      if (total > cached_tokens.capacity()) {
        const size_t limit = max_cached_tokens ? max_cached_tokens : cached_tokens.max_size();
        cached_tokens.reserve(std::max(total, std::min(limit, kept + kept / 2)));
      }
      cached_tokens.insert(cached_tokens.end(), prompt_tokens.begin() + kept, prompt_tokens.end());
      cached_tokens.insert(cached_tokens.end(), generated_tokens.begin(), generated_tokens.end());
    } else {
      std::vector<int32_t> next_tokens;
      next_tokens.reserve(total);
      next_tokens.insert(next_tokens.end(), prompt_tokens.begin(), prompt_tokens.end());
      next_tokens.insert(next_tokens.end(), generated_tokens.begin(), generated_tokens.end());
      cached_tokens.swap(next_tokens);
    }

    ++total_requests;
    total_prompt_tokens += static_cast<uint64_t>(prompt_size);
    const size_t clamped_reused = std::min(reused_tokens, prompt_size);
    total_reused_tokens += static_cast<uint64_t>(clamped_reused);
    if (clamped_reused > 0U) {
      ++prefix_hits;
    }

    lora_epoch = current_lora_epoch;
    ++cache_generation;
  }

  void record_turn_completion(
      const std::vector<int32_t>& prompt_tokens,
      const std::vector<int32_t>& generated_tokens,
      const PrefixReuseDecision& decision,
      uint64_t current_lora_epoch) {
    if (decision.cache_generation != cache_generation ||
        current_lora_epoch < lora_epoch ||
        decision.expected_lora_epoch != current_lora_epoch) {
      return;  // Cache was invalidated or mutated concurrently since plan_reuse().
    }
    record_turn_completion(prompt_tokens, generated_tokens, decision.reuse_len, current_lora_epoch);
  }

  // Wave s11p51 (RedStrata 21ce403b): N-1 prompt-end checkpoint planner.
  // Returns prompt_tokens.size() - 1 when a checkpoint before the final prompt token
  // is worthwhile (>= min_tokens and strictly beyond cur_start), else 0.
  [[nodiscard]] static size_t plan_n_minus_1_checkpoint(
      const std::vector<int32_t>& prompt_tokens,
      size_t cur_start,
      size_t min_tokens = 256U) noexcept {
    if (prompt_tokens.size() <= 1U) return 0U;
    const size_t cp_pos = prompt_tokens.size() - 1U;
    if (cp_pos < min_tokens || cp_pos <= cur_start) return 0U;
    return cp_pos;
  }

  void invalidate(uint64_t new_lora_epoch) noexcept {
    cached_tokens.clear();
    lora_epoch = std::max(lora_epoch, new_lora_epoch);
    ++cache_generation;
  }

  [[nodiscard]] double prefix_hit_rate() const noexcept {
    if (total_requests == 0U) return 0.0;
    return static_cast<double>(prefix_hits) / static_cast<double>(total_requests);
  }

  [[nodiscard]] double token_reuse_rate() const noexcept {
    if (total_prompt_tokens == 0U) return 0.0;
    return static_cast<double>(total_reused_tokens) / static_cast<double>(total_prompt_tokens);
  }
};

}  // namespace strata::glimmer::serve_prefix
