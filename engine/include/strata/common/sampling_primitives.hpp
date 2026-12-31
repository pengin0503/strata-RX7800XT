#pragma once

// engine/include/strata/common/sampling_primitives.hpp
// Shared host-side sampling primitives: finite-logit guard, O(W) penalty window,
// deterministic Xoshiro256++ PRNG, NaN/Inf-guarded argmax, and repetition loop detector.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::common {

// Full-vocab NaN/Inf guard: 4-way unrolled IEEE-754 exponent bitmask check (0x7F800000)
// catches every NaN and +/-Inf without stride blind spots (matches q4_serve.hpp::finite_row).
inline bool finite_logits(const float* lg, size_t n) noexcept {
  if (!lg || n == 0U) return false;
  constexpr uint32_t kExpMask = 0x7F800000u;
  uint32_t b0 = 0U, b1 = 0U, b2 = 0U, b3 = 0U;
  size_t i = 0U;
  const size_t n4 = n & ~size_t{3U};
  for (; i < n4; i += 4U) {
    uint32_t u0 = 0U, u1 = 0U, u2 = 0U, u3 = 0U;
    std::memcpy(&u0, lg + i, sizeof(u0));
    std::memcpy(&u1, lg + i + 1U, sizeof(u1));
    std::memcpy(&u2, lg + i + 2U, sizeof(u2));
    std::memcpy(&u3, lg + i + 3U, sizeof(u3));
    b0 |= static_cast<uint32_t>((u0 & kExpMask) == kExpMask);
    b1 |= static_cast<uint32_t>((u1 & kExpMask) == kExpMask);
    b2 |= static_cast<uint32_t>((u2 & kExpMask) == kExpMask);
    b3 |= static_cast<uint32_t>((u3 & kExpMask) == kExpMask);
  }
  uint32_t bad = b0 | b1 | b2 | b3;
  for (; i < n; ++i) {
    uint32_t u = 0U;
    std::memcpy(&u, lg + i, sizeof(u));
    bad |= static_cast<uint32_t>((u & kExpMask) == kExpMask);
  }
  return bad == 0U;
}

struct PenaltyConfig {
  float repeat = 1.0f;
  float freq = 0.0f;
  float present = 0.0f;
  int last_n = 64;
  int from = -1;

  constexpr bool has_penalty() const noexcept {
    return repeat != 1.0f || freq != 0.0f || present != 0.0f;
  }
};

// Applies repeat, frequency, and presence penalties over the tail of [seq_data | extra_data].
// Preserves q4_sampling.hpp's O(W) 512-slot stack open-addressed hash table fast path (W <= 256)
// with bit-exact (0-ULP) parity against the std::sort fallback for larger windows.
inline void apply_penalty_window(float* lg,
                                 int vocab,
                                 const PenaltyConfig& cfg,
                                 const int* seq_data,
                                 int seq_n,
                                 const int* extra_data,
                                 int extra_n,
                                 std::vector<int>& scratch) {
  if (!lg || vocab <= 0 || cfg.last_n == 0 || !cfg.has_penalty()) return;
  if (seq_n < 0 || extra_n < 0 || (seq_n > 0 && !seq_data) || (extra_n > 0 && !extra_data)) return;

  const bool use_repeat = std::isfinite(cfg.repeat) && cfg.repeat > 0.0f && cfg.repeat != 1.0f;
  const float pen_freq = std::isfinite(cfg.freq) ? cfg.freq : 0.0f;
  const float pen_present = std::isfinite(cfg.present) ? cfg.present : 0.0f;
  if (!use_repeat && pen_freq == 0.0f && pen_present == 0.0f) return;

  const int64_t total_n = static_cast<int64_t>(seq_n) + static_cast<int64_t>(extra_n);
  int64_t lo = cfg.last_n < 0 ? 0 : std::max<int64_t>(0, total_n - static_cast<int64_t>(cfg.last_n));
  if (cfg.from >= 0) {
    lo = std::max<int64_t>(lo, std::min<int64_t>(static_cast<int64_t>(cfg.from), total_n));
  }
  const int64_t total_window = total_n - lo;
  if (total_window <= 0) return;

  auto apply_count = [&](int tok, int64_t count) {
    float& x = lg[static_cast<size_t>(tok)];
    if (use_repeat && std::isfinite(x)) {
      const float scaled = (x > 0.0f) ? (x / cfg.repeat) : (x * cfg.repeat);
      if (std::isfinite(scaled)) x = scaled;
      else x = (x > 0.0f) ? std::numeric_limits<float>::max()
                        : std::numeric_limits<float>::lowest();
    }
    const float sub = pen_freq * static_cast<float>(count) + pen_present;
    if (std::isfinite(x) && std::isfinite(sub)) x -= sub;
  };

  // For full/long-context penalties use a dense histogram when no more
  // scratch is required than the old sort (vocab <= active window).
  // The integer histogram is safe through INT_MAX visits; larger windows
  // retain the old size_t run-length path. Each logit is updated once,
  // exactly as in the sorted run implementation.
  if (total_window >= 2048 && total_window >= vocab && vocab <= (1 << 20) &&
      total_window <= std::numeric_limits<int>::max()) {
    scratch.assign(static_cast<size_t>(vocab), 0);
    auto count_tok = [&](int tok) {
      if (tok >= 0 && tok < vocab) ++scratch[static_cast<size_t>(tok)];
    };
    for (int64_t i = lo; i < seq_n; ++i) count_tok(seq_data[static_cast<size_t>(i)]);
    const int64_t extra_lo = std::max<int64_t>(lo, seq_n) - seq_n;
    for (int64_t i = extra_lo; i < extra_n; ++i) count_tok(extra_data[static_cast<size_t>(i)]);
    for (int tok = 0; tok < vocab; ++tok)
      if (scratch[static_cast<size_t>(tok)] != 0) apply_count(tok, scratch[static_cast<size_t>(tok)]);
    return;
  }

  constexpr int kSmallWindowMax = 256;
  if (total_window <= kSmallWindowMax) {
    constexpr uint32_t kCap = 512U;
    constexpr uint32_t kMask = kCap - 1U;
    int keys[kCap];
    uint16_t counts[kCap]{};
    uint16_t used_slots[kSmallWindowMax];
    int n_used = 0;

    auto insert_tok = [&](int tok) noexcept {
      if (tok < 0 || tok >= vocab) return;
      uint32_t slot = (static_cast<uint32_t>(tok) * 2654435761u) >> 23;
      while (counts[slot] != 0U && keys[slot] != tok) {
        slot = (slot + 1U) & kMask;
      }
      if (counts[slot] == 0U) {
        keys[slot] = tok;
        used_slots[n_used++] = static_cast<uint16_t>(slot);
      }
      ++counts[slot];
    };

    for (int64_t i = lo; i < static_cast<int64_t>(seq_n); ++i) {
      insert_tok(seq_data[static_cast<size_t>(i)]);
    }
    const int64_t extra_lo = std::max<int64_t>(lo, static_cast<int64_t>(seq_n)) - static_cast<int64_t>(seq_n);
    for (int64_t i = extra_lo; i < static_cast<int64_t>(extra_n); ++i) {
      insert_tok(extra_data[static_cast<size_t>(i)]);
    }

    for (int u = 0; u < n_used; ++u) {
      const uint16_t slot = used_slots[u];
      apply_count(keys[slot], counts[slot]);
    }
    return;
  }

  scratch.clear();
  for (int64_t i = lo; i < static_cast<int64_t>(seq_n); ++i) {
    const int tok = seq_data[static_cast<size_t>(i)];
    if (tok >= 0 && tok < vocab) scratch.push_back(tok);
  }
  const int64_t extra_lo = std::max<int64_t>(lo, static_cast<int64_t>(seq_n)) - static_cast<int64_t>(seq_n);
  for (int64_t i = extra_lo; i < static_cast<int64_t>(extra_n); ++i) {
    const int tok = extra_data[static_cast<size_t>(i)];
    if (tok >= 0 && tok < vocab) scratch.push_back(tok);
  }
  std::sort(scratch.begin(), scratch.end());
  for (size_t a = 0U; a < scratch.size();) {
    size_t b = a;
    while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
    apply_count(scratch[a], static_cast<int64_t>(b - a));
    a = b;
  }
}

// Deterministic seeded PRNG (xoshiro256++, Blackman & Vigna) seeded via SplitMix64.
// Reproducible across platforms with exact 53-bit double / 24-bit float uniform draws.
class Xoshiro256PlusPlus {
 public:
  explicit Xoshiro256PlusPlus(uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept { reseed(seed); }

  void reseed(uint64_t seed) noexcept {
    uint64_t x = seed;
    for (size_t i = 0U; i < 4U; ++i) {
      state_[i] = splitmix64(x);
    }
    if ((state_[0] | state_[1] | state_[2] | state_[3]) == 0ULL) {
      state_[0] = 0x9E3779B97F4A7C15ULL;
    }
  }

  uint64_t next_u64() noexcept {
    const uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
    const uint64_t t = state_[1] << 17;

    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];

    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
  }

  double next_uniform_double() noexcept {
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;  // 2^-53
    return static_cast<double>(next_u64() >> 11) * kInv2Pow53;
  }

  float next_uniform_float() noexcept {
    constexpr float kInv2Pow24 = 1.0f / 16777216.0f;  // 2^-24
    return static_cast<float>(next_u64() >> 40) * kInv2Pow24;
  }

  const std::array<uint64_t, 4>& state() const noexcept { return state_; }

 private:
  static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
    return (x << k) | (x >> (64 - k));
  }

  static constexpr uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  std::array<uint64_t, 4> state_{};
};

// NaN/Inf-guarded argmax over raw logits.
// - Ignores NaN entries.
// - Prefers first +Inf if any +Inf exists.
// - Ties break to the smallest token index for determinism.
// - Returns 0 (and sets *out_has_valid = false) if empty or all NaN/-Inf.
inline uint32_t argmax_logits(const float* logits, size_t n, bool* out_has_valid = nullptr) noexcept {
  if (!logits || n == 0U) {
    if (out_has_valid) *out_has_valid = false;
    return 0U;
  }

  uint32_t best_idx = 0U;
  float best_val = -std::numeric_limits<float>::infinity();
  const float positive_inf = std::numeric_limits<float>::infinity();
  const size_t limit = std::min<size_t>(n, static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  // IEEE comparisons ignore NaN, and -Inf cannot beat the sentinel. A
  // finite-ness classification of every vocab entry is therefore redundant.
  // The strict > also preserves the first occurrence of signed-zero ties.
  for (size_t i = 0U; i < limit; ++i) {
    const float v = logits[i];
    if (std::isgreater(v, best_val)) {
      best_idx = static_cast<uint32_t>(i);
      best_val = v;
      if (v == positive_inf) {
        if (out_has_valid) *out_has_valid = true;
        return best_idx;
      }
    }
  }
  if (out_has_valid) *out_has_valid = best_val != -positive_inf;
  return best_idx;
}

// Lightweight rolling n-gram repetition & reasoning-loop detector.
// Detects:
//   1. Exact token n-gram loops (consecutive or frequent in rolling window).
//   2. Digit-normalized structural template loops (e.g. "CWE-204? CWE-205? ...").
struct LoopDetectorConfig {
  size_t token_window_size = 256U;
  size_t min_ngram_len = 1U;
  size_t max_ngram_len = 16U;
  uint32_t min_consecutive_repeats_unigram = 6U;
  uint32_t min_consecutive_repeats_short = 4U;
  uint32_t min_consecutive_repeats_long = 3U;
  uint32_t min_window_occurrences = 5U;
  size_t text_word_window_size = 128U;
  size_t max_template_ngram_len = 12U;
  uint32_t min_template_repeats = 4U;
};

struct LoopDetectionStatus {
  bool loop_detected = false;
  bool token_ngram_loop = false;
  bool text_template_loop = false;
  size_t detected_period = 0U;
  uint32_t repeat_count = 0U;
  std::string reason;
};

class RepetitionLoopDetector {
 public:
  explicit RepetitionLoopDetector(LoopDetectorConfig cfg = {}) : cfg_(cfg) {}

  void reset() {
    token_window_.clear();
    word_window_.clear();
    pending_word_.clear();
    token_matches_.clear();
    text_dirty_ = true;
    text_period_ = 0;
    text_repeats_ = 0;
    last_status_ = {};
  }

  LoopDetectionStatus observe_token(uint32_t token_id) {
    token_window_.push_back(token_id);
    if (token_window_.size() > cfg_.token_window_size) {
      token_window_.pop_front();
    }
    check_token_loops();
    return last_status_;
  }

  LoopDetectionStatus observe_text(std::string_view piece) {
    for (char ch : piece) {
      const unsigned char uc = static_cast<unsigned char>(ch);
      const bool is_ascii_alnum = (uc >= '0' && uc <= '9') ||
                                  (uc >= 'A' && uc <= 'Z') ||
                                  (uc >= 'a' && uc <= 'z');
      if (is_ascii_alnum || ch == '_') {
        constexpr size_t kMaxPendingWordBytes = 65536U;
        if (pending_word_.size() < kMaxPendingWordBytes) {
          pending_word_.push_back(ch);
        }
      } else {
        commit_pending_word();
      }
    }
    check_text_template_loops();
    return last_status_;
  }

  LoopDetectionStatus flush_text() {
    commit_pending_word();
    check_text_template_loops();
    return last_status_;
  }

  LoopDetectionStatus observe(uint32_t token_id, std::string_view piece) {
    observe_token(token_id);
    if (!piece.empty()) {
      observe_text(piece);
    }
    return last_status_;
  }

  const LoopDetectionStatus& last_status() const noexcept { return last_status_; }

 private:
  static std::string normalize_word(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    bool in_digits = false;
    for (char ch : raw) {
      const unsigned char uc = static_cast<unsigned char>(ch);
      if (uc >= '0' && uc <= '9') {
        if (!in_digits) {
          out.push_back('#');
          in_digits = true;
        }
      } else {
        in_digits = false;
        out.push_back((uc >= 'A' && uc <= 'Z') ? static_cast<char>(uc + ('a' - 'A')) : ch);
      }
    }
    return out;
  }

  void commit_pending_word() {
    if (pending_word_.empty()) return;
    word_window_.push_back(normalize_word(pending_word_));
    text_dirty_ = true;
    pending_word_.clear();
    if (word_window_.size() > cfg_.text_word_window_size) {
      word_window_.pop_front();
    }
  }

  uint32_t consecutive_threshold_for(size_t period) const noexcept {
    if (period <= 1U) return cfg_.min_consecutive_repeats_unigram;
    if (period <= 3U) return cfg_.min_consecutive_repeats_short;
    return cfg_.min_consecutive_repeats_long;
  }

  void check_token_loops() {
    const size_t sz = token_window_.size();
    const size_t max_n = std::min(cfg_.max_ngram_len, sz / 2U);

    // 1. Consecutive trailing n-gram repetition check.
    for (size_t n = std::max<size_t>(1U, cfg_.min_ngram_len); n <= max_n; ++n) {
      const uint32_t needed = consecutive_threshold_for(n);
      if (needed < 2U || sz / n < static_cast<size_t>(needed)) continue;

      uint32_t repeats = 1U;
      while (static_cast<size_t>(repeats) + 1U <= sz / n) {
        bool match = true;
        const size_t base_a = sz - n;
        const size_t base_b = sz - n * (static_cast<size_t>(repeats) + 1U);
        for (size_t j = 0U; j < n; ++j) {
          if (token_window_[base_a + j] != token_window_[base_b + j]) {
            match = false;
            break;
          }
        }
        if (!match) break;
        ++repeats;
      }

      if (repeats >= needed) {
        last_status_.loop_detected = true;
        last_status_.token_ngram_loop = true;
        last_status_.detected_period = n;
        last_status_.repeat_count = repeats;
        last_status_.reason = "Consecutive token " + std::to_string(n) + "-gram repeated " +
                              std::to_string(repeats) + " times.";
        return;
      }
    }

    // 2. Non-adjacent rolling-window n-gram frequency check (n >= 3).
    // Every trailing n-gram ends in the same token. Find candidate endings
    // once, extend their exact suffix matches once, and reuse them for every
    // legal period instead of comparing the full window for each period.
    const size_t freq_min_n = std::max<size_t>(3U, cfg_.min_ngram_len);
    const size_t needed = cfg_.min_window_occurrences;
    if (needed < 2U) return;
    const size_t freq_max = std::min(cfg_.max_ngram_len, sz / needed);
    if (freq_max < freq_min_n) return;
    const auto last = token_window_.back();
    token_matches_.clear();
    for (size_t end = freq_min_n - 1; end < sz - freq_min_n; ++end) {
      if (token_window_[end] != last) continue;
      size_t match = 1U;
      const size_t limit = std::min({freq_max, end + 1, sz - end - 1});
      while (match < limit && token_window_[end-match] == token_window_[sz-1-match]) ++match;
      if (match >= freq_min_n) token_matches_.push_back({end,match});
    }
    if (token_matches_.size() < needed - 1U) return;
    for (size_t n = freq_min_n; n <= freq_max; ++n) {
      uint32_t count = 1U;
      size_t next_start = 0;
      const size_t tail_start = sz - n;
      for (const auto& m : token_matches_) {
        if (m.end >= tail_start) break;
        if (m.length < n || m.end + 1 - n < next_start) continue;
        ++count;
        next_start = m.end + 1;
      }
      if (count >= cfg_.min_window_occurrences) {
        last_status_.loop_detected = true;
        last_status_.token_ngram_loop = true;
        last_status_.detected_period = n;
        last_status_.repeat_count = count;
        last_status_.reason = "Token " + std::to_string(n) + "-gram recurred " +
                              std::to_string(count) + " times in rolling window.";
        return;
      }
    }
  }

  void check_text_template_loops() {
    if (text_dirty_) {
      text_dirty_ = false;
      text_period_ = 0;
      text_repeats_ = 0;
      scan_text_template();
    }
    if (!text_period_) return;
    // A token observation can overwrite reason/period while the committed
    // text window is unchanged. Reapply its cached outcome (not merely skip).
    last_status_.loop_detected = true;
    last_status_.text_template_loop = true;
    last_status_.detected_period = text_period_;
    last_status_.repeat_count = text_repeats_;
    last_status_.reason = "Normalized text template (period " + std::to_string(text_period_) +
                          ") repeated " + std::to_string(text_repeats_) + " times.";
  }

  void scan_text_template() {
    const size_t sz = word_window_.size();
    const size_t max_n = std::min(cfg_.max_template_ngram_len, sz / 2U);

    for (size_t n = 1U; n <= max_n; ++n) {
      const uint32_t needed =
          (n == 1U) ? cfg_.min_consecutive_repeats_unigram : cfg_.min_template_repeats;
      if (needed < 2U || sz / n < static_cast<size_t>(needed)) continue;

      uint32_t repeats = 1U;
      while (static_cast<size_t>(repeats) + 1U <= sz / n) {
        bool match = true;
        const size_t base_a = sz - n;
        const size_t base_b = sz - n * (static_cast<size_t>(repeats) + 1U);
        for (size_t j = 0U; j < n; ++j) {
          if (word_window_[base_a + j] != word_window_[base_b + j]) {
            match = false;
            break;
          }
        }
        if (!match) break;
        ++repeats;
      }

      if (repeats >= needed) {
        text_period_ = n;
        text_repeats_ = repeats;
        return;
      }
    }
  }

  LoopDetectorConfig cfg_{};
  std::deque<uint32_t> token_window_;
  struct TokenMatch { size_t end, length; };
  std::vector<TokenMatch> token_matches_;
  bool text_dirty_ = true;
  size_t text_period_ = 0;
  uint32_t text_repeats_ = 0;
  std::deque<std::string> word_window_;
  std::string pending_word_;
  LoopDetectionStatus last_status_{};
};

}  // namespace strata::common
