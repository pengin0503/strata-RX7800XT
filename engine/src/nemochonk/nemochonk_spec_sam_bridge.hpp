#pragma once

#include "nemochonk_builtin_mtp.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gdp_replay.hpp"
#include "nemochonk_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Hardware, Memory-Budget & Speculative-Cascade Constants (RX 7800 XT / 95B)
// ============================================================================

// Stage 1: Zero-VRAM SAM host RAM contract (<= 800,096 B)
inline constexpr uint64_t kSamHostRamBudgetBytes = 800096ULL;

// Stage 2: FR-Spec MALL-resident hot lm_head slice contract
// RX 7800 XT Infinity Cache (MALL) = 64 MiB; hot lm_head slice <= 56.62 MiB.
inline constexpr uint64_t kRx7800XtMallBytes = 64ULL * 1024ULL * 1024ULL; // 67,108,864 B
inline constexpr uint64_t kFrSpecMaxHotSliceBytes = 59370373ULL;          // floor(56.62 MiB)
inline constexpr uint64_t kFrSpecDefaultQ4KRowBytes = 1208ULL;            // Q4_K draft row bytes
inline constexpr uint64_t kFrSpecNemoChonkQ4KRowBytes = 1728ULL;          // dim=3072 Q4_K (12 * 144B)

// Stage 2: CurveK adaptive draft depth bounds (K in [1..4])
inline constexpr uint32_t kCurveKMinDepth = 1U;
inline constexpr uint32_t kCurveKMaxDepth = 4U;
inline constexpr uint32_t kCurveKCtxBuckets = 4U;
inline constexpr uint32_t kCurveKLutWidth = 6U; // T in {0..5}, active T = k + 1 in {1..5}

// Execution phase governing CurveK priors and SAM min-match thresholds.
enum class SpecDecodePhase : uint8_t {
  JaThink = 0,
  JaAnswer = 1,
  CodeThink = 2,
  CodeAnswer = 3,
  JsonTool = 4,
};

inline constexpr std::string_view spec_decode_phase_name(SpecDecodePhase phase) noexcept {
  switch (phase) {
    case SpecDecodePhase::JaThink:
      return "JA_THINK";
    case SpecDecodePhase::JaAnswer:
      return "JA_ANSWER";
    case SpecDecodePhase::CodeThink:
      return "CODE_THINK";
    case SpecDecodePhase::CodeAnswer:
      return "CODE_ANSWER";
    case SpecDecodePhase::JsonTool:
      return "JSON_TOOL";
  }
  return "CODE_ANSWER";
}

enum class CascadeStage : uint8_t {
  None = 0,             // Graceful non-speculative fallback
  SamSuffix = 1,        // Stage 1: Zero-VRAM SAM hit (bypassed blk.40 MTP)
  BuiltinMtpFrSpec = 2, // Stage 2: FR-Spec MALL-pruned built-in blk.40 MTP
};

// ============================================================================
// Stage 1: Bounded Zero-VRAM Suffix Automaton (<= 800,096 B host RAM)
// ============================================================================
// Adapts Strata's O(1)-amortized inline-edge Suffix Automaton (`SamDrafter`)
// with strict host RAM accounting and automatic sliding-half compaction so
// memory usage never exceeds `kSamHostRamBudgetBytes` (800,096 B).

struct SamDraftProposal {
  bool hit = false;
  uint32_t match_len = 0U;
  uint32_t min_match_required = 0U;
  std::vector<uint32_t> tokens;
};

class BoundedSamAutomaton {
 public:
  struct State {
    static constexpr uint8_t kInlineCap = 4U;
    static constexpr uint8_t kInitOverflowLog2 = 4U; // 16 slots = 128 B

    struct EdgeEntry {
      uint32_t k;
      int32_t v; // -1 = empty slot
    };

    int32_t link = -1;
    int32_t len = 0;
    int32_t last_pos = -1;
    int32_t prev_pos = -1;
    uint32_t inline_k[kInlineCap] = {0U, 0U, 0U, 0U};
    int32_t inline_v[kInlineCap] = {-1, -1, -1, -1};
    std::unique_ptr<EdgeEntry[]> overflow;
    uint8_t n_inline = 0U;
    uint8_t overflow_log2 = 0U;
    uint16_t overflow_count = 0U;

    State() = default;
    State(int32_t lnk, int32_t l, int32_t lp, int32_t pp) noexcept
        : link(lnk), len(l), last_pos(lp), prev_pos(pp) {}

    uint64_t overflow_bytes() const noexcept {
      if (!overflow || overflow_log2 == 0U) return 0ULL;
      return (uint64_t{1ULL} << overflow_log2) * sizeof(EdgeEntry);
    }

    static inline size_t overflow_slot(uint32_t tok, uint8_t log2_cap) noexcept {
      const uint32_t h = tok * 2654435761U;
      return static_cast<size_t>(h >> (32U - log2_cap));
    }

    static std::unique_ptr<EdgeEntry[]> alloc_overflow(uint8_t log2_cap) {
      const size_t cap = size_t{1U} << log2_cap;
      auto tbl = std::make_unique<EdgeEntry[]>(cap);
      for (size_t i = 0U; i < cap; ++i) {
        tbl[i] = EdgeEntry{0U, -1};
      }
      return tbl;
    }

    State clone_with_len(int32_t new_len, uint64_t& total_overflow_bytes) const {
      State copy(link, new_len, last_pos, prev_pos);
      copy.n_inline = n_inline;
      for (uint8_t i = 0U; i < kInlineCap; ++i) {
        copy.inline_k[i] = inline_k[i];
        copy.inline_v[i] = inline_v[i];
      }
      if (overflow && overflow_log2 > 0U) {
        const size_t cap = size_t{1U} << overflow_log2;
        copy.overflow = std::make_unique<EdgeEntry[]>(cap);
        std::memcpy(copy.overflow.get(), overflow.get(), cap * sizeof(EdgeEntry));
        copy.overflow_log2 = overflow_log2;
        copy.overflow_count = overflow_count;
        total_overflow_bytes += cap * sizeof(EdgeEntry);
      }
      return copy;
    }

    int32_t find_edge(uint32_t tok) const noexcept {
      for (uint8_t i = 0U; i < n_inline; ++i) {
        if (inline_k[i] == tok) return inline_v[i];
      }
      if (overflow && overflow_log2 > 0U) {
        const size_t mask = (size_t{1U} << overflow_log2) - 1U;
        size_t idx = overflow_slot(tok, overflow_log2);
        const EdgeEntry* tbl = overflow.get();
        for (size_t probes = 0U; probes <= mask; ++probes) {
          const int32_t v = tbl[idx].v;
          if (v < 0) return -1;
          if (tbl[idx].k == tok) return v;
          idx = (idx + 1U) & mask;
        }
      }
      return -1;
    }

    void grow_overflow(uint64_t& total_overflow_bytes) {
      const uint8_t old_log2 = overflow_log2;
      const uint8_t new_log2 = static_cast<uint8_t>(old_log2 + 1U);
      auto next = alloc_overflow(new_log2);
      const size_t old_cap = size_t{1U} << old_log2;
      const size_t new_cap = size_t{1U} << new_log2;
      const size_t new_mask = new_cap - 1U;
      const EdgeEntry* old_tbl = overflow.get();
      EdgeEntry* new_tbl = next.get();
      for (size_t i = 0U; i < old_cap; ++i) {
        if (old_tbl[i].v < 0) continue;
        size_t idx = overflow_slot(old_tbl[i].k, new_log2);
        while (new_tbl[idx].v >= 0) idx = (idx + 1U) & new_mask;
        new_tbl[idx] = old_tbl[i];
      }
      overflow = std::move(next);
      overflow_log2 = new_log2;
      total_overflow_bytes += (new_cap - old_cap) * sizeof(EdgeEntry);
    }

    // Returns existing target state >= 0 if `tok` was already present,
    // else inserts `target` and returns -1.
    int32_t emplace_edge(uint32_t tok, int32_t target, uint64_t& total_overflow_bytes) {
      for (uint8_t i = 0U; i < n_inline; ++i) {
        if (inline_k[i] == tok) return inline_v[i];
      }
      if (overflow && overflow_log2 > 0U) {
        size_t cap = size_t{1U} << overflow_log2;
        size_t mask = cap - 1U;
        size_t idx = overflow_slot(tok, overflow_log2);
        EdgeEntry* tbl = overflow.get();
        while (true) {
          const int32_t v = tbl[idx].v;
          if (v < 0) break;
          if (tbl[idx].k == tok) return v;
          idx = (idx + 1U) & mask;
        }
        if (static_cast<size_t>(overflow_count + 1U) * 4U > cap * 3U) {
          grow_overflow(total_overflow_bytes);
          cap = size_t{1U} << overflow_log2;
          mask = cap - 1U;
          idx = overflow_slot(tok, overflow_log2);
          tbl = overflow.get();
          while (tbl[idx].v >= 0) idx = (idx + 1U) & mask;
        }
        tbl[idx] = EdgeEntry{tok, target};
        ++overflow_count;
        return -1;
      }
      if (n_inline < kInlineCap) {
        inline_k[n_inline] = tok;
        inline_v[n_inline] = target;
        ++n_inline;
        return -1;
      }
      overflow = alloc_overflow(kInitOverflowLog2);
      overflow_log2 = kInitOverflowLog2;
      overflow_count = 1U;
      total_overflow_bytes += (size_t{1U} << kInitOverflowLog2) * sizeof(EdgeEntry);
      overflow[overflow_slot(tok, kInitOverflowLog2)] = EdgeEntry{tok, target};
      return -1;
    }

    bool redirect_edge(uint32_t tok, int32_t old_target, int32_t new_target) noexcept {
      for (uint8_t i = 0U; i < n_inline; ++i) {
        if (inline_k[i] == tok) {
          if (inline_v[i] != old_target) return false;
          inline_v[i] = new_target;
          return true;
        }
      }
      if (overflow && overflow_log2 > 0U) {
        const size_t mask = (size_t{1U} << overflow_log2) - 1U;
        size_t idx = overflow_slot(tok, overflow_log2);
        EdgeEntry* tbl = overflow.get();
        for (size_t probes = 0U; probes <= mask; ++probes) {
          const int32_t v = tbl[idx].v;
          if (v < 0) return false;
          if (tbl[idx].k == tok) {
            if (v != old_target) return false;
            tbl[idx].v = new_target;
            return true;
          }
          idx = (idx + 1U) & mask;
        }
      }
      return false;
    }
  };

  explicit BoundedSamAutomaton(uint64_t ram_budget_bytes = kSamHostRamBudgetBytes)
      : ram_budget_bytes_(std::clamp(ram_budget_bytes, uint64_t{4096ULL}, kSamHostRamBudgetBytes)) {
    // Worst-case per token without overflow is 2 * sizeof(State) + sizeof(uint32_t).
    // Reserve headroom for overflow edge tables so active memory stays strictly <= ram_budget_bytes_.
    const uint64_t per_tok_bytes = 2ULL * sizeof(State) + sizeof(uint32_t);
    const uint64_t usable_bytes = (ram_budget_bytes_ > 2048ULL) ? (ram_budget_bytes_ - 2048ULL) : 2048ULL;
    max_tokens_ = std::max<size_t>(16U, static_cast<size_t>(usable_bytes / per_tok_bytes));
    reset();
  }

  void reset() {
    tokens_.clear();
    reset_index();
  }

  void append(std::span<const uint32_t> tokens) {
    for (uint32_t tok : tokens) {
      extend(tok);
    }
  }

  void extend(uint32_t tok) {
    // Pre-compaction guard: ensure room for up to 2 new states + 1 token + potential overflow table.
    const uint64_t step_headroom = 2ULL * sizeof(State) + sizeof(uint32_t) + 1024ULL;
    if (tokens_.size() >= max_tokens_ || memory_bytes() + step_headroom > ram_budget_bytes_) {
      rebuild_sliding_half();
    }
    const int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);
    extend_index(tok, pos);

    // Post-step invariant guard (e.g., if an unusual burst of overflow tables occurred)
    if (memory_bytes() > ram_budget_bytes_) {
      rebuild_sliding_half();
    }
  }

  static uint32_t min_match_for_phase(SpecDecodePhase phase,
                                      uint32_t code_min_match = 4U,
                                      uint32_t ja_min_match = 3U) noexcept {
    if (phase == SpecDecodePhase::JaThink || phase == SpecDecodePhase::JaAnswer) {
      return std::max(1U, ja_min_match);
    }
    return std::max(1U, code_min_match);
  }

  SamDraftProposal propose(uint32_t max_k,
                           SpecDecodePhase phase,
                           uint32_t code_min_match = 4U,
                           uint32_t ja_min_match = 3U,
                           uint32_t min_bypass_drafts = 1U) const {
    SamDraftProposal out{};
    out.min_match_required = min_match_for_phase(phase, code_min_match, ja_min_match);
    if (max_k == 0U || match_len_ <= 0 || match_state_ <= 0 || tokens_.size() < 2U) {
      return out;
    }

    int32_t cand_state = match_state_;
    int32_t cand_len = match_len_;
    while (cand_state > 0 && static_cast<uint32_t>(cand_len) >= out.min_match_required) {
      const int32_t end_pos = resolve_end_pos(cand_state);
      if (end_pos >= 0 && static_cast<size_t>(end_pos + 1) < tokens_.size()) {
        const size_t start = static_cast<size_t>(end_pos + 1);
        const size_t avail = tokens_.size() - start;
        const size_t take = std::min<size_t>(max_k, avail);
        if (take >= std::max(1U, min_bypass_drafts)) {
          out.hit = true;
          out.match_len = static_cast<uint32_t>(cand_len);
          out.tokens.assign(tokens_.begin() + static_cast<std::ptrdiff_t>(start),
                            tokens_.begin() + static_cast<std::ptrdiff_t>(start + take));
          return out;
        }
      }
      cand_state = states_[static_cast<size_t>(cand_state)].link;
      cand_len = (cand_state > 0) ? states_[static_cast<size_t>(cand_state)].len : 0;
    }

    out.match_len = static_cast<uint32_t>(std::max(0, match_len_));
    return out;
  }

  uint32_t match_len() const noexcept { return static_cast<uint32_t>(std::max(0, match_len_)); }
  size_t token_count() const noexcept { return tokens_.size(); }
  size_t state_count() const noexcept { return states_.size(); }
  uint64_t overflow_bytes() const noexcept { return overflow_bytes_; }
  uint64_t memory_bytes() const noexcept {
    return static_cast<uint64_t>(tokens_.size()) * sizeof(uint32_t) +
           static_cast<uint64_t>(states_.size()) * sizeof(State) + overflow_bytes_;
  }
  uint64_t ram_budget_bytes() const noexcept { return ram_budget_bytes_; }
  bool within_ram_budget() const noexcept { return memory_bytes() <= ram_budget_bytes_; }
  uint64_t compact_count() const noexcept { return compact_count_; }

 private:
  void reset_index() {
    states_.clear();
    states_.emplace_back();
    overflow_bytes_ = 0ULL;
    last_state_ = 0;
    match_state_ = 0;
    match_len_ = 0;
  }

  void step_match(uint32_t tok, int32_t& s, int32_t& l) const noexcept {
    while (s >= 0) {
      const int32_t nxt = states_[static_cast<size_t>(s)].find_edge(tok);
      if (nxt >= 0) {
        s = nxt;
        ++l;
        return;
      }
      if (s == 0) break;
      s = states_[static_cast<size_t>(s)].link;
      l = (s >= 0) ? states_[static_cast<size_t>(s)].len : 0;
    }
    s = 0;
    l = 0;
  }

  int32_t resolve_end_pos(int32_t s) const noexcept {
    const State& st = states_[static_cast<size_t>(s)];
    if (st.last_pos >= 0 && static_cast<size_t>(st.last_pos + 1) >= tokens_.size()) {
      return st.prev_pos;
    }
    return st.last_pos;
  }

  void extend_index(uint32_t tok, int32_t pos) {
    // Match against prior history BEFORE inserting `tok` at `pos`
    step_match(tok, match_state_, match_len_);

    const int32_t cur = static_cast<int32_t>(states_.size());
    states_.emplace_back(-1, states_[static_cast<size_t>(last_state_)].len + 1, pos, -1);

    int32_t p = last_state_;
    int32_t q = -1;
    while (p != -1) {
      const int32_t existing =
          states_[static_cast<size_t>(p)].emplace_edge(tok, cur, overflow_bytes_);
      if (existing >= 0) {
        q = existing;
        break;
      }
      p = states_[static_cast<size_t>(p)].link;
    }

    if (p == -1) {
      states_[static_cast<size_t>(cur)].link = 0;
    } else if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
      states_[static_cast<size_t>(cur)].link = q;
    } else {
      const int32_t clone = static_cast<int32_t>(states_.size());
      State cloned = states_[static_cast<size_t>(q)].clone_with_len(
          states_[static_cast<size_t>(p)].len + 1, overflow_bytes_);
      states_.push_back(std::move(cloned));
      while (p != -1 && states_[static_cast<size_t>(p)].redirect_edge(tok, q, clone)) {
        p = states_[static_cast<size_t>(p)].link;
      }
      states_[static_cast<size_t>(q)].link = clone;
      states_[static_cast<size_t>(cur)].link = clone;
    }

    int32_t up = states_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 8 && up > 0; ++hop) {
      State& us = states_[static_cast<size_t>(up)];
      if (us.last_pos != pos) {
        us.prev_pos = us.last_pos;
        us.last_pos = pos;
      }
      up = us.link;
    }
    last_state_ = cur;
  }

  void rebuild_sliding_half() {
    ++compact_count_;
    if (tokens_.size() <= 4U) {
      reset();
      return;
    }
    const size_t keep = std::max<size_t>(2U, std::min(tokens_.size() / 2U, max_tokens_ / 2U));
    const size_t drop = tokens_.size() - keep;
    std::memmove(tokens_.data(), tokens_.data() + drop, keep * sizeof(uint32_t));
    tokens_.resize(keep);
    reset_index();
    for (size_t i = 0U; i < keep; ++i) {
      extend_index(tokens_[i], static_cast<int32_t>(i));
    }
  }

  uint64_t ram_budget_bytes_ = kSamHostRamBudgetBytes;
  size_t max_tokens_ = 4096U;
  std::vector<State> states_;
  std::vector<uint32_t> tokens_;
  uint64_t overflow_bytes_ = 0ULL;
  int32_t last_state_ = 0;
  int32_t match_state_ = 0;
  int32_t match_len_ = 0;
  uint64_t compact_count_ = 0ULL;
};

// ============================================================================
// Stage 2A: FR-Spec MALL-Resident Hot-Vocab Pruner (<= 56.62 MiB <= 64 MiB MALL)
// ============================================================================

struct FrSpecConfig {
  uint32_t vocab_size = kVocabSize;
  uint64_t bytes_per_row = kFrSpecDefaultQ4KRowBytes;
  uint64_t mall_budget_bytes = kRx7800XtMallBytes;
  uint64_t hot_slice_limit_bytes = kFrSpecMaxHotSliceBytes;
};

class FrSpecMallPruner {
 public:
  FrSpecMallPruner() = default;

  bool configure(const FrSpecConfig& cfg, std::string* out_error = nullptr) {
    if (cfg.vocab_size == 0U) {
      if (out_error) *out_error = "FR-Spec vocab_size must be > 0.";
      return false;
    }
    if (cfg.bytes_per_row == 0ULL) {
      if (out_error) *out_error = "FR-Spec bytes_per_row must be > 0.";
      return false;
    }
    if (cfg.mall_budget_bytes == 0ULL || cfg.mall_budget_bytes > kRx7800XtMallBytes) {
      if (out_error) {
        *out_error = "FR-Spec mall_budget_bytes must be in (0, 64 MiB].";
      }
      return false;
    }
    if (cfg.hot_slice_limit_bytes == 0ULL || cfg.hot_slice_limit_bytes > cfg.mall_budget_bytes ||
        cfg.hot_slice_limit_bytes > kFrSpecMaxHotSliceBytes) {
      if (out_error) {
        *out_error = "FR-Spec hot_slice_limit_bytes must be in (0, min(56.62 MiB, mall_budget)].";
      }
      return false;
    }

    cfg_ = cfg;
    hot_vocab_ids_.clear();
    hot_mask_.assign(cfg_.vocab_size, 0U);
    configured_ = true;
    return true;
  }

  uint32_t max_hot_vocab_size() const noexcept {
    if (!configured_ || cfg_.bytes_per_row == 0ULL) return 0U;
    const uint64_t cap_by_bytes = cfg_.hot_slice_limit_bytes / cfg_.bytes_per_row;
    const uint64_t capped = std::min<uint64_t>(cap_by_bytes, cfg_.vocab_size);
    return static_cast<uint32_t>(capped);
  }

  // Strictly validates and sets the hot vocabulary IDs.
  // Fails if the requested hot slice exceeds `hot_slice_limit_bytes` (<= 56.62 MiB) or `mall_budget_bytes` (<= 64 MiB).
  bool set_hot_vocab_strict(std::span<const uint32_t> hot_ids, std::string* out_error = nullptr) {
    if (!configured_) {
      if (out_error) *out_error = "FrSpecMallPruner is not configured.";
      return false;
    }

    std::vector<uint32_t> dedup;
    dedup.reserve(hot_ids.size());
    std::vector<uint8_t> seen(cfg_.vocab_size, 0U);
    for (uint32_t id : hot_ids) {
      if (id >= cfg_.vocab_size) {
        if (out_error) *out_error = "FR-Spec hot token ID out of vocabulary range.";
        return false;
      }
      if (seen[id] == 0U) {
        seen[id] = 1U;
        dedup.push_back(id);
      }
    }

    if (dedup.size() > static_cast<size_t>(max_hot_vocab_size())) {
      if (out_error) {
        *out_error = "FR-Spec hot lm_head slice exceeds RX 7800 XT MALL budget.";
      }
      return false;
    }
    const uint64_t req_bytes = static_cast<uint64_t>(dedup.size()) * cfg_.bytes_per_row;
    if (req_bytes > cfg_.hot_slice_limit_bytes || req_bytes > cfg_.mall_budget_bytes) {
      if (out_error) {
        *out_error = "FR-Spec hot lm_head slice exceeds RX 7800 XT MALL budget.";
      }
      return false;
    }

    std::sort(dedup.begin(), dedup.end());
    hot_vocab_ids_ = std::move(dedup);
    hot_mask_ = std::move(seen);
    return true;
  }

  // Builds a MALL-resident hot vocabulary from token frequency counts + mandatory IDs,
  // strictly bounded by `min(requested_target_size, max_hot_vocab_size())`.
  bool build_from_histogram(std::span<const uint32_t> counts,
                            uint32_t requested_target_size,
                            std::span<const uint32_t> mandatory_ids = {},
                            std::string* out_error = nullptr) {
    if (!configured_) {
      if (out_error) *out_error = "FrSpecMallPruner is not configured.";
      return false;
    }
    if (counts.size() != cfg_.vocab_size) {
      if (out_error) *out_error = "Histogram length must match FR-Spec vocab_size.";
      return false;
    }
    const uint32_t cap = std::min(requested_target_size, max_hot_vocab_size());
    if (cap == 0U) {
      if (out_error) *out_error = "Effective FR-Spec hot vocab capacity is 0.";
      return false;
    }

    std::vector<uint8_t> selected(cfg_.vocab_size, 0U);
    std::vector<uint32_t> chosen;
    chosen.reserve(cap);

    for (uint32_t id : mandatory_ids) {
      if (id < cfg_.vocab_size && selected[id] == 0U && chosen.size() < cap) {
        selected[id] = 1U;
        chosen.push_back(id);
      }
    }

    if (chosen.size() < cap) {
      std::vector<uint32_t> candidates;
      candidates.reserve(cfg_.vocab_size - chosen.size());
      for (uint32_t id = 0U; id < cfg_.vocab_size; ++id) {
        if (selected[id] == 0U) candidates.push_back(id);
      }
      const size_t need = cap - chosen.size();
      if (need < candidates.size()) {
        std::nth_element(candidates.begin(),
                         candidates.begin() + static_cast<std::ptrdiff_t>(need),
                         candidates.end(),
                         [&counts](uint32_t a, uint32_t b) {
                           if (counts[a] != counts[b]) return counts[a] > counts[b];
                           return a < b;
                         });
        candidates.resize(need);
      }
      for (uint32_t id : candidates) {
        selected[id] = 1U;
        chosen.push_back(id);
      }
    }

    std::sort(chosen.begin(), chosen.end());
    hot_vocab_ids_ = std::move(chosen);
    hot_mask_ = std::move(selected);
    return true;
  }

  bool is_configured() const noexcept { return configured_; }
  bool is_active() const noexcept { return configured_ && !hot_vocab_ids_.empty(); }
  const FrSpecConfig& config() const noexcept { return cfg_; }
  const std::vector<uint32_t>& hot_vocab_ids() const noexcept { return hot_vocab_ids_; }
  uint32_t hot_vocab_size() const noexcept { return static_cast<uint32_t>(hot_vocab_ids_.size()); }

  bool is_hot(uint32_t token_id) const noexcept {
    return token_id < hot_mask_.size() && hot_mask_[token_id] != 0U;
  }

  uint64_t hot_slice_bytes() const noexcept {
    if (cfg_.bytes_per_row == 0ULL) return 0ULL;
    const uint64_t n = static_cast<uint64_t>(hot_vocab_ids_.size());
    if (n > std::numeric_limits<uint64_t>::max() / cfg_.bytes_per_row) {
      return std::numeric_limits<uint64_t>::max();
    }
    return n * cfg_.bytes_per_row;
  }

  double hot_slice_mib() const noexcept {
    return static_cast<double>(hot_slice_bytes()) / (1024.0 * 1024.0);
  }

  bool fits_mall_budget() const noexcept {
    if (cfg_.bytes_per_row == 0ULL) return false;
    if (static_cast<uint64_t>(hot_vocab_ids_.size()) > cfg_.hot_slice_limit_bytes / cfg_.bytes_per_row) {
      return false;
    }
    const uint64_t b = hot_slice_bytes();
    return b <= cfg_.hot_slice_limit_bytes && b <= cfg_.mall_budget_bytes;
  }

  // Masks out cold vocabulary logits to -inf while preserving exact logits for hot tokens.
  // Because Stage 3 verifies against full target logits using these exact pruned draft logits,
  // speculative rejection sampling remains mathematically lossless (Delta-KLD = 0.0).
  void prune_logits(std::span<const float> full_logits, std::vector<float>& out_pruned) const {
    if (!is_active() || full_logits.size() != cfg_.vocab_size) {
      out_pruned.assign(full_logits.begin(), full_logits.end());
      return;
    }

    out_pruned.assign(cfg_.vocab_size, -std::numeric_limits<float>::infinity());
    bool any_finite = false;
    for (uint32_t id : hot_vocab_ids_) {
      const float v = full_logits[id];
      out_pruned[id] = v;
      if (std::isfinite(v)) any_finite = true;
    }
    if (!any_finite && !full_logits.empty()) {
      const uint32_t fallback_id = argmax_logits(full_logits);
      out_pruned[fallback_id] = full_logits[fallback_id];
    }
  }

 private:
  FrSpecConfig cfg_{};
  std::vector<uint32_t> hot_vocab_ids_;
  std::vector<uint8_t> hot_mask_;
  bool configured_ = false;
};

// ============================================================================
// Stage 2B: CurveK Adaptive Draft Depth Controller (K in [1..4])
// ============================================================================
// Ports `CurveKEvictController` from `tools/spec_curvek_sam.py` with:
//   - 4 context-length buckets: [0..4K), [4K..16K), [16K..64K), [64K+)
//   - Huber-EMA verify latency LUT with +/-25% clipping and PAV isotonic regression
//   - Phase-aware per-position acceptance probability EMAs
//   - Online throughput-optimal draft depth selection K* in [1..4]

struct CurveKSelection {
  SpecDecodePhase phase = SpecDecodePhase::CodeAnswer;
  uint32_t ctx_bucket = 0U;
  uint32_t k_opt = 2U;
  uint32_t verify_width = 3U;
  double expected_accepted = 1.0;
  double estimated_step_ms = 0.0;
  double tokens_per_ms = 0.0;
};

class CurveKAdaptiveController {
 public:
  struct Config {
    uint32_t min_k = kCurveKMinDepth;
    uint32_t max_k = kCurveKMaxDepth;
    double draft_step_ms = 0.14;
    double lut_ema_alpha = 0.15;
    double clip_fraction = 0.25;
    double huber_delta_fraction = 0.10;
    double accept_ema_alpha = 0.22;
  };

  CurveKAdaptiveController() : CurveKAdaptiveController(Config{}) {}

  explicit CurveKAdaptiveController(const Config& cfg) : cfg_(cfg) {
    cfg_.min_k = std::clamp(cfg_.min_k, kCurveKMinDepth, kCurveKMaxDepth);
    cfg_.max_k = std::clamp(cfg_.max_k, cfg_.min_k, kCurveKMaxDepth);
    cfg_.draft_step_ms = (std::isfinite(cfg_.draft_step_ms) && cfg_.draft_step_ms >= 0.0)
                             ? cfg_.draft_step_ms
                             : 0.14;
    cfg_.lut_ema_alpha = std::clamp(
        std::isfinite(cfg_.lut_ema_alpha) ? cfg_.lut_ema_alpha : 0.15, 0.01, 1.0);
    cfg_.clip_fraction = std::clamp(
        std::isfinite(cfg_.clip_fraction) ? cfg_.clip_fraction : 0.25, 0.01, 1.0);
    cfg_.huber_delta_fraction = std::clamp(
        std::isfinite(cfg_.huber_delta_fraction) ? cfg_.huber_delta_fraction : 0.10, 0.001, 1.0);
    cfg_.accept_ema_alpha = std::clamp(
        std::isfinite(cfg_.accept_ema_alpha) ? cfg_.accept_ema_alpha : 0.22, 0.01, 1.0);
    reset();
  }

  void reset() noexcept {
    // Default RX 7800 XT verify latency LUT [4][6] (T=0 sentinel, T=1..5 for k=0..4)
    verify_lut_ms_ = {{
        {{0.0, 5.10, 5.45, 5.85, 6.40, 7.20}}, // ctx < 4K
        {{0.0, 5.40, 5.78, 6.22, 6.82, 7.68}}, // 4K <= ctx < 16K
        {{0.0, 6.10, 6.55, 7.08, 7.80, 8.80}}, // 16K <= ctx < 64K
        {{0.0, 7.40, 7.98, 8.65, 9.55, 10.80}}, // ctx >= 64K
    }};

    // Calibrated conditional per-position acceptance priors (pos 1..4)
    phase_accept_probs_[static_cast<size_t>(SpecDecodePhase::JaThink)] = {0.76, 0.52, 0.22, 0.14};
    phase_accept_probs_[static_cast<size_t>(SpecDecodePhase::JaAnswer)] = {0.85, 0.80, 0.79, 0.24};
    phase_accept_probs_[static_cast<size_t>(SpecDecodePhase::CodeThink)] = {0.84, 0.79, 0.76, 0.26};
    phase_accept_probs_[static_cast<size_t>(SpecDecodePhase::CodeAnswer)] = {0.91, 0.89, 0.86, 0.80};
    phase_accept_probs_[static_cast<size_t>(SpecDecodePhase::JsonTool)] = {0.96, 0.95, 0.94, 0.93};
  }

  static uint32_t context_to_bucket(uint32_t context_len) noexcept {
    if (context_len < 4096U) return 0U;
    if (context_len < 16384U) return 1U;
    return (context_len < 65536U) ? 2U : 3U;
  }

  double update_verify_lut(uint32_t ctx_bucket, uint32_t verify_width, double measured_ms) noexcept {
    if (ctx_bucket >= kCurveKCtxBuckets || verify_width < 1U || verify_width >= kCurveKLutWidth ||
        !std::isfinite(measured_ms) || measured_ms <= 0.0) {
      return 0.0;
    }

    auto& row = verify_lut_ms_[ctx_bucket];
    const double cur = row[verify_width];
    const double lo = cur * (1.0 - cfg_.clip_fraction);
    const double hi = cur * (1.0 + cfg_.clip_fraction);
    const double clipped = std::clamp(measured_ms, lo, hi);

    const double residual = clipped - cur;
    const double delta = std::max(1.0e-6, cur * cfg_.huber_delta_fraction);
    const double huber_step =
        (std::fabs(residual) <= delta) ? residual : std::copysign(delta, residual);

    row[verify_width] = cur + cfg_.lut_ema_alpha * huber_step;
    enforce_pav_nondecreasing(row);
    return row[verify_width];
  }

  void update_acceptance(SpecDecodePhase phase,
                         uint32_t drafted_k,
                         uint32_t accepted_draft_tokens) noexcept {
    if (drafted_k == 0U) return;
    const size_t p_idx = static_cast<size_t>(phase);
    if (p_idx >= phase_accept_probs_.size()) return;

    const uint32_t clamped_k = std::min(drafted_k, kCurveKMaxDepth);
    const uint32_t accepted = std::min(accepted_draft_tokens, clamped_k);
    auto& probs = phase_accept_probs_[p_idx];
    const double alpha = cfg_.accept_ema_alpha;
    const double one_minus = 1.0 - alpha;

    const uint32_t limit = std::min<uint32_t>(clamped_k, accepted + 1U);
    for (uint32_t pos = 0U; pos < limit; ++pos) {
      const double obs = (pos < accepted) ? 1.0 : 0.0;
      probs[pos] = std::clamp(one_minus * probs[pos] + alpha * obs, 0.01, 0.995);
    }

    // Propagate sustained full acceptance upward so CurveK explores up to K=4,
    // and zero acceptance downward so CurveK contracts promptly to K=1.
    if (accepted == clamped_k) {
      const double tail_alpha = 0.5 * alpha;
      for (uint32_t pos = clamped_k; pos < kCurveKMaxDepth; ++pos) {
        const double target = std::clamp(probs[pos - 1U] * 0.95, 0.01, 0.995);
        probs[pos] = std::clamp((1.0 - tail_alpha) * probs[pos] + tail_alpha * target, 0.01, 0.995);
      }
    } else if (accepted == 0U) {
      const double tail_alpha = 0.5 * alpha;
      for (uint32_t pos = 1U; pos < kCurveKMaxDepth; ++pos) {
        probs[pos] = std::clamp((1.0 - tail_alpha) * probs[pos] + tail_alpha * 0.05, 0.01, 0.995);
      }
    }
  }

  CurveKSelection select_optimal_k(SpecDecodePhase phase, uint32_t context_len) const noexcept {
    CurveKSelection best{};
    best.phase = phase;
    best.ctx_bucket = context_to_bucket(context_len);
    best.k_opt = cfg_.min_k;
    best.verify_width = cfg_.min_k + 1U;
    best.tokens_per_ms = -1.0;

    const size_t p_idx = static_cast<size_t>(phase);
    const auto& probs =
        phase_accept_probs_[p_idx < phase_accept_probs_.size() ? p_idx : 0U];
    const auto& lut_row = verify_lut_ms_[best.ctx_bucket];

    double exp_len = 1.0;
    double surv = 1.0;
    for (uint32_t k = 1U; k <= cfg_.max_k; ++k) {
      const double p = std::clamp(probs[k - 1U], 0.0, 1.0);
      surv *= p;
      exp_len += surv;

      if (k < cfg_.min_k) continue;
      const double step_ms = static_cast<double>(k) * cfg_.draft_step_ms + lut_row[k + 1U];
      const double ratio = (step_ms > 0.0) ? (exp_len / step_ms) : 0.0;
      if (ratio > best.tokens_per_ms + 1.0e-12) {
        best.k_opt = k;
        best.verify_width = k + 1U;
        best.expected_accepted = exp_len;
        best.estimated_step_ms = step_ms;
        best.tokens_per_ms = ratio;
      }
    }
    return best;
  }

  const std::array<double, kCurveKMaxDepth>& phase_probs(SpecDecodePhase phase) const noexcept {
    const size_t idx = static_cast<size_t>(phase);
    return phase_accept_probs_[idx < phase_accept_probs_.size() ? idx : 0U];
  }

  const std::array<double, kCurveKLutWidth>& verify_lut_row(uint32_t ctx_bucket) const noexcept {
    return verify_lut_ms_[ctx_bucket < kCurveKCtxBuckets ? ctx_bucket : 0U];
  }

 private:
  static void enforce_pav_nondecreasing(std::array<double, kCurveKLutWidth>& row) noexcept {
    struct Block {
      double sum = 0.0;
      uint32_t count = 0U;
    };
    Block blocks[kCurveKLutWidth - 1U];
    uint32_t nb = 0U;

    for (uint32_t t = 1U; t < kCurveKLutWidth; ++t) {
      blocks[nb++] = Block{row[t], 1U};
      while (nb >= 2U && (blocks[nb - 2U].sum / static_cast<double>(blocks[nb - 2U].count)) >
                             (blocks[nb - 1U].sum / static_cast<double>(blocks[nb - 1U].count))) {
        blocks[nb - 2U].sum += blocks[nb - 1U].sum;
        blocks[nb - 2U].count += blocks[nb - 1U].count;
        --nb;
      }
    }

    row[0] = 0.0;
    uint32_t pos = 1U;
    for (uint32_t b = 0U; b < nb; ++b) {
      const double avg = blocks[b].sum / static_cast<double>(blocks[b].count);
      for (uint32_t c = 0U; c < blocks[b].count && pos < kCurveKLutWidth; ++c) {
        row[pos++] = avg;
      }
    }
  }

  Config cfg_{};
  std::array<std::array<double, kCurveKLutWidth>, kCurveKCtxBuckets> verify_lut_ms_{};
  std::array<std::array<double, kCurveKMaxDepth>, 5U> phase_accept_probs_{};
};

// ============================================================================
// Unified 3-Stage Cascade Bridge: SAM -> FR-Spec + blk.40 MTP -> GDP Replay
// ============================================================================

struct SpecSamBridgeConfig {
  uint64_t sam_ram_budget_bytes = kSamHostRamBudgetBytes;
  uint32_t sam_code_min_match = 4U;
  uint32_t sam_ja_min_match = 3U;
  uint32_t sam_min_bypass_drafts = 1U;
  CurveKAdaptiveController::Config curve_k{};
};

struct CascadeDraftResult {
  bool ok = false;
  CascadeStage stage = CascadeStage::None;
  bool bypassed_mtp = false;
  bool fr_spec_applied = false;
  uint32_t requested_k = 0U;
  uint32_t drafted_k = 0U;
  uint32_t sam_match_len = 0U;
  std::vector<uint32_t> draft_tokens;
  std::vector<std::vector<float>> draft_logits; // Populated for Stage 2 (MTP); empty for Stage 1 (SAM one-hot)
  std::vector<float> final_hidden;
  std::string error;
};

struct CascadeVerifyOutcome {
  bool ok = false;
  CascadeStage stage = CascadeStage::None;
  SpeculativeVerifyResult verify{};
  uint32_t next_k = kCurveKMinDepth;
  uint32_t committed_mtp_kv_len = 0U;
  uint32_t gdp_replayed_tokens = 0U;
  uint64_t gdp_replayed_updates = 0ULL;
  uint64_t gdp_checkpoint_restores = 0ULL;
  std::string error;
};

struct SpecSamBridgeStats {
  uint64_t sam_hits = 0ULL;
  uint64_t sam_misses = 0ULL;
  uint64_t sam_drafted_tokens = 0ULL;
  uint64_t sam_accepted_tokens = 0ULL;
  uint64_t mtp_forward_calls = 0ULL;
  uint64_t mtp_drafted_tokens = 0ULL;
  uint64_t mtp_accepted_tokens = 0ULL;
  uint64_t verify_steps = 0ULL;
  uint64_t gdp_replay_calls = 0ULL;
  uint64_t gdp_replayed_updates = 0ULL;
};

class NemoChonkSpecSamBridge {
 public:
  NemoChonkSpecSamBridge() : NemoChonkSpecSamBridge(SpecSamBridgeConfig{}) {}

  explicit NemoChonkSpecSamBridge(const SpecSamBridgeConfig& cfg)
      : cfg_(cfg), sam_(cfg.sam_ram_budget_bytes), curve_k_(cfg.curve_k) {}

  void reset() {
    sam_.reset();
    curve_k_.reset();
    stats_ = SpecSamBridgeStats{};
  }

  bool configure_fr_spec(const FrSpecConfig& cfg, std::string* out_error = nullptr) {
    return fr_spec_.configure(cfg, out_error);
  }

  void ingest_prompt(std::span<const uint32_t> prompt_tokens) { sam_.append(prompt_tokens); }

  void observe_committed_tokens(std::span<const uint32_t> committed_tokens) {
    sam_.append(committed_tokens);
  }

  BoundedSamAutomaton& sam() noexcept { return sam_; }
  const BoundedSamAutomaton& sam() const noexcept { return sam_; }

  FrSpecMallPruner& fr_spec() noexcept { return fr_spec_; }
  const FrSpecMallPruner& fr_spec() const noexcept { return fr_spec_; }

  CurveKAdaptiveController& curve_k() noexcept { return curve_k_; }
  const CurveKAdaptiveController& curve_k() const noexcept { return curve_k_; }

  const SpecSamBridgeStats& stats() const noexcept { return stats_; }

  // Stage 1 -> Stage 2 cascade drafting:
  //   1. Query CurveK for target draft depth K in [1..4].
  //   2. Try Stage 1 Zero-VRAM SAM Suffix Automaton. On hit, bypass blk.40 MTP (0 MTP calls).
  //   3. On SAM miss (or below threshold), run Stage 2 built-in blk.40 MTP for K steps with
  //      FR-Spec MALL-resident hot-vocab pruning.
  CascadeDraftResult draft_step(uint32_t last_committed_token,
                                std::span<const float> trunk_hidden,
                                uint32_t start_pos,
                                uint32_t context_len,
                                SpecDecodePhase phase,
                                BuiltinMtpDrafter& mtp_drafter,
                                const SamplingConfig& sampling,
                                Xoshiro256PlusPlus& rng) {
    CascadeDraftResult res{};
    const CurveKSelection ck = curve_k_.select_optimal_k(phase, context_len);
    const uint32_t k_target = std::clamp(ck.k_opt, kCurveKMinDepth, kCurveKMaxDepth);
    res.requested_k = k_target;

    // Stage 1: Zero-VRAM SAM Suffix Automaton
    SamDraftProposal sam_prop = sam_.propose(k_target, phase, cfg_.sam_code_min_match,
                                             cfg_.sam_ja_min_match, cfg_.sam_min_bypass_drafts);
    res.sam_match_len = sam_prop.match_len;
    if (sam_prop.hit && !sam_prop.tokens.empty()) {
      res.ok = true;
      res.stage = CascadeStage::SamSuffix;
      res.bypassed_mtp = true;
      res.fr_spec_applied = false;
      res.draft_tokens = std::move(sam_prop.tokens);
      res.drafted_k = static_cast<uint32_t>(res.draft_tokens.size());
      ++stats_.sam_hits;
      stats_.sam_drafted_tokens += res.drafted_k;
      return res;
    }

    ++stats_.sam_misses;

    // Stage 2: FR-Spec MALL-Resident Vocab Pruning + Built-in blk.40 MTP
    if (!mtp_drafter.is_active()) {
      res.ok = true;
      res.stage = CascadeStage::None;
      res.bypassed_mtp = false;
      res.drafted_k = 0U;
      return res;
    }

    if (fr_spec_.is_active() && !fr_spec_.fits_mall_budget()) {
      res.ok = false;
      res.error = "FR-Spec hot lm_head slice violates RX 7800 XT MALL byte budget.";
      return res;
    }

    res.stage = CascadeStage::BuiltinMtpFrSpec;
    res.bypassed_mtp = false;
    res.fr_spec_applied = false;
    res.draft_tokens.reserve(k_target);
    res.draft_logits.reserve(k_target);

    uint32_t cur_tok = last_committed_token;
    std::vector<float> cur_hidden(trunk_hidden.begin(), trunk_hidden.end());

    for (uint32_t step = 0U; step < k_target; ++step) {
      MtpStepOutput step_out = mtp_drafter.forward_step(cur_tok, cur_hidden, start_pos + step);
      ++stats_.mtp_forward_calls;
      if (!step_out.ok) {
        mtp_drafter.truncate_kv(start_pos);
        res.ok = false;
        res.error = step_out.error;
        return res;
      }

      std::vector<float> draft_row;
      if (fr_spec_.is_active() && step_out.logits.size() == fr_spec_.config().vocab_size) {
        fr_spec_.prune_logits(step_out.logits, draft_row);
        res.fr_spec_applied = true;
      } else {
        draft_row = std::move(step_out.logits);
      }

      const uint32_t next_tok = sample_token(draft_row, sampling, rng);
      res.draft_tokens.push_back(next_tok);
      res.draft_logits.push_back(std::move(draft_row));

      cur_tok = next_tok;
      cur_hidden = std::move(step_out.cur_hidden);
    }

    res.drafted_k = static_cast<uint32_t>(res.draft_tokens.size());
    res.final_hidden = std::move(cur_hidden);
    stats_.mtp_drafted_tokens += res.drafted_k;
    res.ok = true;
    return res;
  }

  // Stage 3: Lossless Rejection Sampling (Delta-KLD = 0.0) + In-Place GDP Replay
  // (0 checkpoint restores) + MTP KV rollback + CurveK & SAM online feedback.
  CascadeVerifyOutcome verify_and_replay(
      const CascadeDraftResult& draft,
      uint32_t base_pos,
      SpecDecodePhase phase,
      uint32_t context_len,
      const std::vector<std::vector<float>>& target_logits,
      const SamplingConfig& sampling,
      Xoshiro256PlusPlus& rng,
      BuiltinMtpDrafter* mtp_drafter = nullptr,
      std::span<GdpRecurrentReplayLayer* const> gdp_layers = {},
      bool gdp_includes_anchor_token = false,
      double measured_verify_ms = 0.0) {
    CascadeVerifyOutcome out{};
    out.stage = draft.stage;

    if (!draft.ok) {
      out.ok = false;
      out.error = draft.error.empty() ? "Invalid cascade draft result." : draft.error;
      return out;
    }

    // Non-speculative fallback (drafted_k == 0)
    if (draft.draft_tokens.empty()) {
      if (target_logits.empty() || target_logits[0].empty()) {
        out.ok = false;
        out.error = "Missing target_logits[0] for non-speculative fallback.";
        return out;
      }
      const uint32_t tok = sample_token(target_logits[0], sampling, rng);
      out.verify.valid = true;
      out.verify.num_drafted = 0U;
      out.verify.num_accepted = 0U;
      out.verify.all_accepted = false;
      out.verify.first_rejected_index = -1;
      out.verify.bonus_or_correction_token = tok;
      out.verify.emitted_tokens = {tok};
      out.committed_mtp_kv_len = base_pos + 1U;

      const uint32_t n_rep = gdp_includes_anchor_token ? 1U : 0U;
      if (!apply_gdp_replay(gdp_layers, n_rep, out)) {
        return out;
      }

      sam_.extend(tok);
      ++stats_.verify_steps;
      out.next_k = curve_k_.select_optimal_k(phase, context_len).k_opt;
      out.ok = true;
      return out;
    }

    const size_t k = draft.draft_tokens.size();
    if (target_logits.size() != k + 1U) {
      out.ok = false;
      out.error = "target_logits size must be drafted_k + 1.";
      return out;
    }

    if (draft.stage == CascadeStage::SamSuffix) {
      // Exact lossless rejection for deterministic SAM proposal: one-hot draft_probs q_i(x_i) = 1.0.
      const size_t vocab = target_logits[0].size();
      if (vocab == 0U) {
        out.ok = false;
        out.error = "Empty vocabulary logits in SAM verification.";
        return out;
      }
      std::vector<std::vector<float>> target_probs(k + 1U);
      std::vector<std::vector<float>> draft_probs(k);
      for (size_t i = 0U; i <= k; ++i) {
        if (!compute_filtered_probs(target_logits[i], sampling, target_probs[i])) {
          out.ok = false;
          out.error = "Failed to compute target probabilities for SAM verification.";
          return out;
        }
      }
      for (size_t i = 0U; i < k; ++i) {
        if (draft.draft_tokens[i] >= vocab) {
          out.ok = false;
          out.error = "SAM draft token ID out of vocabulary range.";
          return out;
        }
        draft_probs[i].assign(vocab, 0.0f);
        draft_probs[i][draft.draft_tokens[i]] = 1.0f;
      }
      out.verify = verify_mtp_draft_step(draft.draft_tokens, target_probs, draft_probs, rng);
    } else {
      // Exact lossless rejection for FR-Spec pruned blk.40 MTP draft logits.
      out.verify = verify_mtp_draft_step_from_logits(
          draft.draft_tokens, target_logits, draft.draft_logits, sampling, rng);
    }

    if (!out.verify.valid) {
      if (draft.stage == CascadeStage::BuiltinMtpFrSpec && mtp_drafter != nullptr) {
        mtp_drafter->truncate_kv(base_pos);
      }
      out.ok = false;
      out.error = out.verify.error;
      return out;
    }

    // Roll back rejected blk.40 MTP KV cache entries (Stage 2 only; Stage 1 never touched MTP KV)
    if (draft.stage == CascadeStage::BuiltinMtpFrSpec && mtp_drafter != nullptr) {
      const uint32_t committed_kv = base_pos + out.verify.num_accepted;
      mtp_drafter->truncate_kv(committed_kv);
      out.committed_mtp_kv_len = committed_kv;
    } else {
      out.committed_mtp_kv_len = (mtp_drafter != nullptr) ? mtp_drafter->kv_length() : base_pos;
    }

    // Stage 3: In-place GDP recurrent replay (0 checkpoint restores, exact n_rep * 3 updates)
    const uint32_t n_rep = out.verify.num_accepted + (gdp_includes_anchor_token ? 1U : 0U);
    if (!apply_gdp_replay(gdp_layers, n_rep, out)) {
      return out;
    }

    // Update CurveK latency LUT & phase acceptance model
    if (std::isfinite(measured_verify_ms) && measured_verify_ms > 0.0) {
      const uint32_t bucket = CurveKAdaptiveController::context_to_bucket(context_len);
      curve_k_.update_verify_lut(bucket, static_cast<uint32_t>(k) + 1U, measured_verify_ms);
    }
    curve_k_.update_acceptance(phase, static_cast<uint32_t>(k), out.verify.num_accepted);
    out.next_k = curve_k_.select_optimal_k(phase, context_len).k_opt;

    // Feed all committed emitted tokens (accepted drafts + bonus/correction token) into SAM
    sam_.append(out.verify.emitted_tokens);

    ++stats_.verify_steps;
    if (draft.stage == CascadeStage::SamSuffix) {
      stats_.sam_accepted_tokens += out.verify.num_accepted;
    } else if (draft.stage == CascadeStage::BuiltinMtpFrSpec) {
      stats_.mtp_accepted_tokens += out.verify.num_accepted;
    }

    out.ok = true;
    return out;
  }

  // Convenience overload for a single GDP recurrent replay layer.
  CascadeVerifyOutcome verify_and_replay(
      const CascadeDraftResult& draft,
      uint32_t base_pos,
      SpecDecodePhase phase,
      uint32_t context_len,
      const std::vector<std::vector<float>>& target_logits,
      const SamplingConfig& sampling,
      Xoshiro256PlusPlus& rng,
      BuiltinMtpDrafter* mtp_drafter,
      GdpRecurrentReplayLayer* gdp_layer,
      bool gdp_includes_anchor_token = false,
      double measured_verify_ms = 0.0) {
    std::array<GdpRecurrentReplayLayer*, 1U> single{gdp_layer};
    std::span<GdpRecurrentReplayLayer* const> span_view =
        (gdp_layer != nullptr) ? std::span<GdpRecurrentReplayLayer* const>(single)
                               : std::span<GdpRecurrentReplayLayer* const>{};
    return verify_and_replay(draft, base_pos, phase, context_len, target_logits, sampling, rng,
                             mtp_drafter, span_view, gdp_includes_anchor_token, measured_verify_ms);
  }

 private:
  bool apply_gdp_replay(std::span<GdpRecurrentReplayLayer* const> gdp_layers,
                        uint32_t n_rep,
                        CascadeVerifyOutcome& out) {
    out.gdp_replayed_tokens = n_rep;
    out.gdp_replayed_updates = 0ULL;
    out.gdp_checkpoint_restores = 0ULL;
    for (GdpRecurrentReplayLayer* layer : gdp_layers) {
      if (layer == nullptr) continue;
      if (!layer->replay_accepted(n_rep)) {
        out.ok = false;
        out.error = "GDP recurrent replay_accepted() failed for pending speculative window.";
        return false;
      }
      const uint64_t upd = static_cast<uint64_t>(n_rep) * static_cast<uint64_t>(layer->config().n_upd);
      out.gdp_replayed_updates += upd;
      out.gdp_checkpoint_restores += layer->checkpoint_restores();
      ++stats_.gdp_replay_calls;
      stats_.gdp_replayed_updates += upd;
    }
    return true;
  }

  SpecSamBridgeConfig cfg_{};
  BoundedSamAutomaton sam_;
  FrSpecMallPruner fr_spec_;
  CurveKAdaptiveController curve_k_;
  SpecSamBridgeStats stats_{};
};

} // namespace strata::nemochonk
