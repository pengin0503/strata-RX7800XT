#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 7 (Wave 9 / Session 11 Part 23)
// 1-Second SSE Keepalive Scheduler (Model Load & Long Prefill) +
// 4 GiB LRU Checkpoint & Parked-Session Prompt Cache Budget
// for AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2)
//
// Ported from kazuho/citri-museglimmer15-rx7900xtx commits:
//   - ac5aaf9a (1-second SSE keepalive during model load & long prefill,
//               releasing host lock/GVL during GPU waits; max silence 15s -> 1s)
//   - 303a4ea6 (4 GiB LRU checkpoint & parked-session prompt cache budget vs
//               legacy 1 GiB, preventing full re-prefill on edited turns)
//
// Environment switch (default-ON):
//   STRATA_GLIMMER_W9_SSE_PCACHE_4G=1 (default) -> 1s SSE keepalive + 4 GiB cache
//   STRATA_GLIMMER_W9_SSE_PCACHE_4G=0           -> disabled (legacy 1 GiB, no keepalive)
// ============================================================================

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <list>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::w9_sse_pcache {

inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;

inline constexpr const char* kEnvSsePcache4G = "STRATA_GLIMMER_W9_SSE_PCACHE_4G";
inline constexpr const char* kEnvPcacheBudgetMib = "STRATA_GLIMMER_PCACHE_BUDGET_MIB";
inline constexpr uint64_t kMinPcacheBudgetBytes = 1ULL * kGiB;
inline constexpr uint64_t kDefaultPcacheBudgetBytes = 4ULL * kGiB;
inline constexpr uint64_t kMaxPcacheBudgetBytes = 8ULL * kGiB;  // Wave s11p65: 32 GiB DDR5-safe cap

// Default-ON kill-switch: returns true unless STRATA_GLIMMER_W9_SSE_PCACHE_4G == "0".
[[nodiscard]] inline bool env_sse_pcache_4g_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* val = std::getenv(kEnvSsePcache4G);
    if (val == nullptr || val[0] == '\0') {
      return true;
    }
    return !(val[0] == '0' && val[1] == '\0');
  }();
  return enabled;
}

// Wave s11p65: Configurable DDR5 prompt/radix cache budget clamped to [1 GiB, 8 GiB] for 32 GiB RAM.
[[nodiscard]] inline uint64_t env_pcache_budget_bytes() noexcept {
  static const uint64_t budget = []() noexcept {
    const char* val = std::getenv(kEnvPcacheBudgetMib);
    if (val == nullptr || val[0] == '\0' || val[0] == '-') {
      return env_sse_pcache_4g_enabled() ? kDefaultPcacheBudgetBytes : kMinPcacheBudgetBytes;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(val, &end, 10);
    if (errno == ERANGE) return kMaxPcacheBudgetBytes;
    if (end == val || (end != nullptr && *end != '\0') || mib == 0ULL) {
      return kDefaultPcacheBudgetBytes;
    }
    if (mib > std::numeric_limits<uint64_t>::max() / kMiB) {
      return kMaxPcacheBudgetBytes;
    }
    const uint64_t bytes = static_cast<uint64_t>(mib) * kMiB;
    return std::clamp<uint64_t>(bytes, kMinPcacheBudgetBytes, kMaxPcacheBudgetBytes);
  }();
  return budget;
}

// ============================================================================
// (a) 1-Second SSE Keepalive Policy & Deterministic Tracker
// ============================================================================

struct SseKeepalivePolicy {
  static constexpr uint64_t kIntervalMs = 1000ULL;
  static constexpr uint64_t kMaxSilenceMs = 1300ULL;
  static constexpr uint64_t kLegacyMaxSilenceMs = 15000ULL;
  static constexpr std::string_view kPayload = ": keepalive\n\n";
  static constexpr const char* kPayloadCStr = ": keepalive\n\n";
};

enum class KeepalivePhase : uint8_t {
  kIdle = 0,
  kModelLoad = 1,
  kLongPrefill = 2,
  kStreaming = 3,
};

[[nodiscard]] constexpr std::string_view to_string(KeepalivePhase phase) noexcept {
  switch (phase) {
    case KeepalivePhase::kIdle:        return "kIdle";
    case KeepalivePhase::kModelLoad:   return "kModelLoad";
    case KeepalivePhase::kLongPrefill: return "kLongPrefill";
    case KeepalivePhase::kStreaming:   return "kStreaming";
  }
  return "unknown";
}

struct KeepaliveEmitResult {
  bool should_emit = false;
  bool released_host_lock = false;
  uint64_t silence_ms = 0ULL;
  uint64_t timestamp_ms = 0ULL;
  KeepalivePhase phase = KeepalivePhase::kIdle;
  std::string_view payload{};
};

struct KeepaliveStats {
  uint64_t total_emissions = 0ULL;
  uint64_t model_load_emissions = 0ULL;
  uint64_t prefill_emissions = 0ULL;
  uint64_t streaming_emissions = 0ULL;
  uint64_t max_silence_ms = 0ULL;
  uint64_t host_lock_releases = 0ULL;
  uint64_t data_frames = 0ULL;
  bool enabled = true;

  [[nodiscard]] constexpr bool within_silence_budget(
      uint64_t budget_ms = SseKeepalivePolicy::kMaxSilenceMs) const noexcept {
    return max_silence_ms <= budget_ms;
  }
};

class SseKeepaliveTracker {
 public:
  explicit SseKeepaliveTracker(
      bool enabled = env_sse_pcache_4g_enabled(),
      uint64_t start_ms = 0ULL,
      uint64_t interval_ms = SseKeepalivePolicy::kIntervalMs,
      uint64_t max_silence_ms = SseKeepalivePolicy::kMaxSilenceMs) noexcept
      : enabled_(enabled),
        interval_ms_(interval_ms == 0ULL ? SseKeepalivePolicy::kIntervalMs : interval_ms),
        max_silence_budget_ms_(max_silence_ms),
        last_activity_ms_(start_ms) {}

  void reset(uint64_t start_ms = 0ULL) noexcept {
    last_activity_ms_ = start_ms;
    phase_ = KeepalivePhase::kIdle;
    total_emissions_ = 0ULL;
    model_load_emissions_ = 0ULL;
    prefill_emissions_ = 0ULL;
    streaming_emissions_ = 0ULL;
    max_silence_ms_ = 0ULL;
    host_lock_releases_ = 0ULL;
    data_frames_ = 0ULL;
  }

  void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
  [[nodiscard]] bool enabled() const noexcept { return enabled_; }

  void set_phase(KeepalivePhase phase) noexcept { phase_ = phase; }
  [[nodiscard]] KeepalivePhase phase() const noexcept { return phase_; }

  [[nodiscard]] uint64_t interval_ms() const noexcept { return interval_ms_; }
  [[nodiscard]] uint64_t max_silence_budget_ms() const noexcept { return max_silence_budget_ms_; }
  [[nodiscard]] uint64_t last_activity_ms() const noexcept { return last_activity_ms_; }
  [[nodiscard]] uint64_t max_silence_ms() const noexcept { return max_silence_ms_; }
  [[nodiscard]] uint64_t total_emissions() const noexcept { return total_emissions_; }
  [[nodiscard]] uint64_t host_lock_releases() const noexcept { return host_lock_releases_; }

  // Records an actual SSE data frame emitted at now_ms and resets silence timer.
  void notify_data_frame(uint64_t now_ms) noexcept {
    const uint64_t elapsed = (now_ms >= last_activity_ms_) ? (now_ms - last_activity_ms_) : 0ULL;
    if (elapsed > max_silence_ms_) {
      max_silence_ms_ = elapsed;
    }
    last_activity_ms_ = now_ms;
    ++data_frames_;
  }

  // Deterministic tick called periodically during model load / long prefill / streaming.
  // When enabled and elapsed silence >= interval_ms_, returns an SSE keepalive comment
  // frame and signals host-lock/GVL release when a lock is currently held.
  [[nodiscard]] KeepaliveEmitResult tick(uint64_t now_ms, bool host_lock_held = false) noexcept {
    KeepaliveEmitResult res{};
    res.timestamp_ms = now_ms;
    res.phase = phase_;

    const uint64_t elapsed = (now_ms >= last_activity_ms_) ? (now_ms - last_activity_ms_) : 0ULL;
    res.silence_ms = elapsed;

    if (elapsed > max_silence_ms_) {
      max_silence_ms_ = elapsed;
    }

    if (!enabled_ || phase_ == KeepalivePhase::kIdle) {
      return res;
    }

    if (elapsed >= interval_ms_) {
      res.should_emit = true;
      res.payload = SseKeepalivePolicy::kPayload;
      if (host_lock_held) {
        res.released_host_lock = true;
        ++host_lock_releases_;
      }
      last_activity_ms_ = now_ms;
      ++total_emissions_;
      switch (phase_) {
        case KeepalivePhase::kModelLoad:   ++model_load_emissions_; break;
        case KeepalivePhase::kLongPrefill: ++prefill_emissions_;    break;
        case KeepalivePhase::kStreaming:   ++streaming_emissions_;  break;
        case KeepalivePhase::kIdle:        break;
      }
    }

    return res;
  }

  // Drives a deterministic simulated/polled GPU wait window in poll_step_ms increments,
  // releasing the host lock/GVL during each GPU wait step and emitting SSE keepalives
  // whenever elapsed silence reaches interval_ms_.
  template <typename EmitFn, typename UnlockScopeFn>
  void run_wait_window(uint64_t start_ms,
                       uint64_t duration_ms,
                       uint64_t poll_step_ms,
                       KeepalivePhase phase,
                       bool host_lock_held,
                       EmitFn&& on_emit,
                       UnlockScopeFn&& on_unlock_during_wait) {
    phase_ = phase;
    last_activity_ms_ = start_ms;
    const uint64_t step = (poll_step_ms == 0ULL) ? interval_ms_ : poll_step_ms;
    // Wave s11p39: Overflow-safe deadline/step progression.
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const uint64_t end_ms = (duration_ms > max_u64 - start_ms) ? max_u64 : (start_ms + duration_ms);

    for (uint64_t t = (step > max_u64 - start_ms) ? max_u64 : (start_ms + step);
         t <= end_ms;
         t = (step > max_u64 - t) ? max_u64 : (t + step)) {
      if (host_lock_held) {
        on_unlock_during_wait(t);
      }
      const KeepaliveEmitResult r = tick(t, host_lock_held);
      if (r.should_emit) {
        on_emit(r);
      }
      if (t == end_ms) {
        break;
      }
    }

    // Ensure the final boundary is observed if duration_ms is not a multiple of step.
    if (duration_ms > 0ULL && (duration_ms % step) != 0ULL) {
      if (host_lock_held) {
        on_unlock_during_wait(end_ms);
      }
      const KeepaliveEmitResult r = tick(end_ms, host_lock_held);
      if (r.should_emit) {
        on_emit(r);
      }
    }
  }

  [[nodiscard]] KeepaliveStats stats() const noexcept {
    KeepaliveStats s{};
    s.total_emissions = total_emissions_;
    s.model_load_emissions = model_load_emissions_;
    s.prefill_emissions = prefill_emissions_;
    s.streaming_emissions = streaming_emissions_;
    s.max_silence_ms = max_silence_ms_;
    s.host_lock_releases = host_lock_releases_;
    s.data_frames = data_frames_;
    s.enabled = enabled_;
    return s;
  }

 private:
  bool enabled_ = true;
  uint64_t interval_ms_ = SseKeepalivePolicy::kIntervalMs;
  uint64_t max_silence_budget_ms_ = SseKeepalivePolicy::kMaxSilenceMs;
  uint64_t last_activity_ms_ = 0ULL;
  KeepalivePhase phase_ = KeepalivePhase::kIdle;

  uint64_t total_emissions_ = 0ULL;
  uint64_t model_load_emissions_ = 0ULL;
  uint64_t prefill_emissions_ = 0ULL;
  uint64_t streaming_emissions_ = 0ULL;
  uint64_t max_silence_ms_ = 0ULL;
  uint64_t host_lock_releases_ = 0ULL;
  uint64_t data_frames_ = 0ULL;
};

// ============================================================================
// (b) 4 GiB LRU Checkpoint & Parked-Session Prompt Cache Budget
// ============================================================================

enum class CacheEntryKind : uint8_t {
  kSharedCheckpoint = 0,
  kParkedSession = 1,
};

struct PromptCacheEntry {
  uint64_t entry_id = 0ULL;
  CacheEntryKind kind = CacheEntryKind::kSharedCheckpoint;
  std::vector<int32_t> tokens;
  uint64_t bytes = 0ULL;
  uint64_t lora_epoch = 0ULL;
  uint64_t last_access_seq = 0ULL;
  // Wave s11p51 (RedStrata 21ce403b): dual-pin retention flag (main + compaction headers).
  bool pinned = false;
  uint64_t hit_count = 0ULL;
};

struct PromptCacheLookupResult {
  bool hit = false;
  uint64_t entry_id = 0ULL;
  CacheEntryKind kind = CacheEntryKind::kSharedCheckpoint;
  size_t matched_prefix_tokens = 0U;
  size_t reprefill_tokens = 0U;
  size_t tokens_saved = 0U;
  uint64_t lora_epoch = 0ULL;
};

struct PromptCacheStats {
  uint64_t budget_bytes = 0ULL;
  uint64_t used_bytes = 0ULL;
  uint64_t peak_used_bytes = 0ULL;
  size_t entry_count = 0U;
  size_t checkpoint_count = 0U;
  size_t parked_session_count = 0U;
  uint64_t insertions = 0ULL;
  uint64_t evictions = 0ULL;
  uint64_t evicted_bytes = 0ULL;
  uint64_t rejected_oversized = 0ULL;
  uint64_t lookups = 0ULL;
  uint64_t hits = 0ULL;
  uint64_t misses = 0ULL;
  uint64_t total_prompt_tokens = 0ULL;
  uint64_t total_tokens_saved = 0ULL;
  uint64_t total_reprefill_tokens = 0ULL;

  [[nodiscard]] double hit_rate() const noexcept {
    if (lookups == 0ULL) return 0.0;
    return static_cast<double>(hits) / static_cast<double>(lookups);
  }

  [[nodiscard]] double token_reuse_ratio() const noexcept {
    if (total_prompt_tokens == 0ULL) return 0.0;
    return static_cast<double>(total_tokens_saved) / static_cast<double>(total_prompt_tokens);
  }
};

class PromptCacheBudget4GiB {
 public:
  static constexpr uint64_t kDefaultBudgetBytes = 4ULL * kGiB;
  static constexpr uint64_t kLegacyBudgetBytes  = 1ULL * kGiB;
  static constexpr size_t   kDefaultMaxPinned   = 2U;

  explicit PromptCacheBudget4GiB(
      bool enabled = env_sse_pcache_4g_enabled(),
      uint64_t configured_budget_bytes = kDefaultBudgetBytes) noexcept
      : enabled_(enabled),
        configured_budget_bytes_(configured_budget_bytes) {}

  void set_enabled(bool enabled) noexcept {
    enabled_ = enabled;
    evict_to_budget();
  }

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }

  [[nodiscard]] uint64_t effective_budget_bytes() const noexcept {
    return enabled_ ? configured_budget_bytes_ : kLegacyBudgetBytes;
  }

  [[nodiscard]] uint64_t used_bytes() const noexcept { return used_bytes_; }
  [[nodiscard]] size_t size() const noexcept { return lru_.size(); }

  [[nodiscard]] bool contains(uint64_t entry_id) const noexcept {
    return index_.find(entry_id) != index_.end();
  }

  bool insert_checkpoint(uint64_t entry_id,
                         const std::vector<int32_t>& tokens,
                         uint64_t bytes,
                         uint64_t lora_epoch = 0ULL) {
    return insert_or_update(entry_id, CacheEntryKind::kSharedCheckpoint, tokens, bytes, lora_epoch);
  }

  bool park_session(uint64_t entry_id,
                    const std::vector<int32_t>& tokens,
                    uint64_t bytes,
                    uint64_t lora_epoch = 0ULL) {
    return insert_or_update(entry_id, CacheEntryKind::kParkedSession, tokens, bytes, lora_epoch);
  }

  bool insert_or_update(uint64_t entry_id,
                        CacheEntryKind kind,
                        std::vector<int32_t> tokens,
                        uint64_t bytes,
                        uint64_t lora_epoch = 0ULL) {
    if (bytes == 0ULL || bytes > effective_budget_bytes()) {
      if (bytes > effective_budget_bytes()) {
        ++rejected_oversized_;
      }
      return false;
    }

    // Remove existing entry with the same ID so replacement accounts cleanly.
    auto existing = index_.find(entry_id);
    if (existing != index_.end()) {
      remove_iter(existing->second);
      index_.erase(existing);
    }

    // Evict least-recently-used entries until the new entry fits (overflow-safe).
    const uint64_t budget = effective_budget_bytes();
    while (!lru_.empty() && (bytes > budget || used_bytes_ > budget - bytes)) {
      evict_lru_one();
    }

    PromptCacheEntry entry{};
    entry.entry_id = entry_id;
    entry.kind = kind;
    entry.tokens = std::move(tokens);
    entry.bytes = bytes;
    entry.lora_epoch = lora_epoch;
    entry.last_access_seq = ++access_seq_;
    entry.hit_count = 0ULL;

    lru_.push_front(std::move(entry));
    index_[entry_id] = lru_.begin();
    used_bytes_ += bytes;
    if (kind == CacheEntryKind::kSharedCheckpoint) {
      ++checkpoint_count_;
    } else {
      ++parked_session_count_;
    }
    if (used_bytes_ > peak_used_bytes_) {
      peak_used_bytes_ = used_bytes_;
    }
    ++insertions_;
    return true;
  }

  bool evict_entry(uint64_t entry_id) noexcept {
    auto it = index_.find(entry_id);
    if (it == index_.end()) return false;
    remove_iter(it->second);
    index_.erase(it);
    return true;
  }

  // Wave s11p39: Optional RAM-demotion hook fired before dropping an LRU conversation cache entry.
  using DemoteFn = void (*)(uint64_t entry_id, uint64_t bytes, void* user_ctx) noexcept;
  void set_demote_callback(DemoteFn fn, void* user_ctx) noexcept {
    demote_fn_ = fn;
    demote_ctx_ = user_ctx;
  }

  void clear() noexcept {
    lru_.clear();
    index_.clear();
    used_bytes_ = 0ULL;
    checkpoint_count_ = 0U;
    parked_session_count_ = 0U;
  }

  // Finds the cached checkpoint or parked session sharing the longest common prefix
  // with prompt_tokens (matching lora_epoch). Tie-breaks toward the most recently used entry.
  // When keep_one_token_to_eval is true and prompt_tokens is non-empty, reserves at least
  // 1 suffix token for fresh next-token logit evaluation.
  [[nodiscard]] PromptCacheLookupResult lookup_longest_prefix(
      const std::vector<int32_t>& prompt_tokens,
      uint64_t current_lora_epoch = 0ULL,
      bool keep_one_token_to_eval = true) {
    PromptCacheLookupResult res{};
    res.reprefill_tokens = prompt_tokens.size();
    ++lookups_;
    total_prompt_tokens_ += prompt_tokens.size();

    if (prompt_tokens.empty() || lru_.empty()) {
      ++misses_;
      total_reprefill_tokens_ += prompt_tokens.size();
      return res;
    }

    const size_t max_usable = keep_one_token_to_eval
                                  ? (prompt_tokens.size() - 1U)
                                  : prompt_tokens.size();
    if (max_usable == 0U) {
      ++misses_;
      total_reprefill_tokens_ += prompt_tokens.size();
      return res;
    }

    auto best_it = lru_.end();
    size_t best_lcp = 0U;
    uint64_t best_seq = 0ULL;

    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
      if (it->lora_epoch != current_lora_epoch) continue;
      const size_t limit = std::min({it->tokens.size(), prompt_tokens.size(), max_usable});
      size_t lcp = 0U;
      while (lcp < limit && it->tokens[lcp] == prompt_tokens[lcp]) {
        ++lcp;
      }
      if (lcp > best_lcp || (lcp == best_lcp && lcp > 0U && it->last_access_seq > best_seq)) {
        best_lcp = lcp;
        best_it = it;
        best_seq = it->last_access_seq;
      }
    }

    if (best_it == lru_.end() || best_lcp == 0U) {
      ++misses_;
      total_reprefill_tokens_ += prompt_tokens.size();
      return res;
    }

    // Promote matched entry to MRU.
    best_it->last_access_seq = ++access_seq_;
    ++best_it->hit_count;
    lru_.splice(lru_.begin(), lru_, best_it);

    res.hit = true;
    res.entry_id = best_it->entry_id;
    res.kind = best_it->kind;
    res.matched_prefix_tokens = best_lcp;
    res.tokens_saved = best_lcp;
    res.reprefill_tokens = prompt_tokens.size() - best_lcp;
    res.lora_epoch = best_it->lora_epoch;

    ++hits_;
    total_tokens_saved_ += res.tokens_saved;
    total_reprefill_tokens_ += res.reprefill_tokens;
    return res;
  }

  [[nodiscard]] PromptCacheStats stats() const noexcept {
    PromptCacheStats s{};
    s.budget_bytes = effective_budget_bytes();
    s.used_bytes = used_bytes_;
    s.peak_used_bytes = peak_used_bytes_;
    s.entry_count = lru_.size();
    s.checkpoint_count = checkpoint_count_;
    s.parked_session_count = parked_session_count_;
    s.insertions = insertions_;
    s.evictions = evictions_;
    s.evicted_bytes = evicted_bytes_;
    s.rejected_oversized = rejected_oversized_;
    s.lookups = lookups_;
    s.hits = hits_;
    s.misses = misses_;
    s.total_prompt_tokens = total_prompt_tokens_;
    s.total_tokens_saved = total_tokens_saved_;
    s.total_reprefill_tokens = total_reprefill_tokens_;
    return s;
  }

  // Wave s11p51 (RedStrata 21ce403b): dual-pin retention (main + compaction headers).
  void enforce_pinned_limit(size_t keep_max, uint64_t exclude_id = 0ULL) noexcept {
    size_t count = 0U;
    for (const auto& e : lru_) {
      if (e.pinned && e.entry_id != exclude_id) ++count;
    }
    while (count > keep_max) {
      auto oldest_it = lru_.end();
      uint64_t oldest_seq = UINT64_MAX;
      for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->pinned && it->entry_id != exclude_id && it->last_access_seq <= oldest_seq) {
          oldest_seq = it->last_access_seq;
          oldest_it = it;
        }
      }
      if (oldest_it == lru_.end()) break;
      oldest_it->pinned = false;
      --count;
    }
  }

  bool pin_entry(uint64_t entry_id, size_t max_pinned = kDefaultMaxPinned) noexcept {
    auto it = index_.find(entry_id);
    if (it == index_.end()) return false;
    if (!it->second->pinned && max_pinned > 0U) {
      enforce_pinned_limit(max_pinned - 1U, entry_id);
      it->second->pinned = true;
    }
    it->second->last_access_seq = ++access_seq_;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->pinned;
  }

  [[nodiscard]] size_t pinned_count() const noexcept {
    size_t c = 0U;
    for (const auto& e : lru_) {
      if (e.pinned) ++c;
    }
    return c;
  }

 private:
  using EntryList = std::list<PromptCacheEntry>;

  void remove_iter(EntryList::iterator it) noexcept {
    used_bytes_ -= it->bytes;
    if (it->kind == CacheEntryKind::kSharedCheckpoint) {
      if (checkpoint_count_ > 0U) --checkpoint_count_;
    } else {
      if (parked_session_count_ > 0U) --parked_session_count_;
    }
    lru_.erase(it);
  }

  void evict_lru_one() noexcept {
    if (lru_.empty()) return;
    // Prefer evicting the oldest unpinned entry; fall back to oldest overall only if all are pinned.
    auto back_it = lru_.end();
    for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
      if (!rit->pinned) {
        back_it = std::next(rit).base();
        break;
      }
    }
    if (back_it == lru_.end()) {
      back_it = std::prev(lru_.end());
    }
    const uint64_t id = back_it->entry_id;
    const uint64_t bytes = back_it->bytes;
    if (demote_fn_ != nullptr) {
      demote_fn_(id, bytes, demote_ctx_);
    }
    remove_iter(back_it);
    index_.erase(id);
    ++evictions_;
    evicted_bytes_ += bytes;
  }

  DemoteFn demote_fn_ = nullptr;
  void* demote_ctx_ = nullptr;

  void evict_to_budget() noexcept {
    const uint64_t budget = effective_budget_bytes();
    while (!lru_.empty() && used_bytes_ > budget) {
      evict_lru_one();
    }
  }

  bool enabled_ = true;
  uint64_t configured_budget_bytes_ = kDefaultBudgetBytes;
  uint64_t used_bytes_ = 0ULL;
  uint64_t peak_used_bytes_ = 0ULL;
  uint64_t access_seq_ = 0ULL;

  size_t checkpoint_count_ = 0U;
  size_t parked_session_count_ = 0U;

  uint64_t insertions_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  uint64_t evicted_bytes_ = 0ULL;
  uint64_t rejected_oversized_ = 0ULL;
  uint64_t lookups_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t total_prompt_tokens_ = 0ULL;
  uint64_t total_tokens_saved_ = 0ULL;
  uint64_t total_reprefill_tokens_ = 0ULL;

  EntryList lru_;
  std::unordered_map<uint64_t, EntryList::iterator> index_;
};

}  // namespace strata::glimmer::w9_sse_pcache
