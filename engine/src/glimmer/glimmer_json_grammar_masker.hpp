#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 10: Zero-Allocation Bitset FSM
// Structured Output / JSON Logit Masker
//
// Target geometry (Meta Muse Glimmer 1.5 30B):
//   - vocab_size = 202,048 (200,000 BPE + 2,048 special)
//   - bitmask    = 3,157 x uint64_t = 25,256 bytes (exact; 3157 * 64 = 202048)
//   - FSM stack  = fixed array of 32 nested container frames (zero heap)
//
// Components:
//   1. VocabBitmask202k       — 25,256 B stack/static bitset with safe logit mask
//   2. IncrementalJsonFsm     — zero-heap RFC 8259 incremental syntax FSM
//   3. build_allowed_token_mask — populates VocabBitmask202k for vocab pieces
// ============================================================================

#include "glimmer_config.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_JSON_MASK_HAS_EXT_WAVE2 1
#else
#define STRATA_JSON_MASK_HAS_EXT_WAVE2 0
#endif
#include <span>
#include <string_view>

namespace strata::glimmer::grammar {

// ============================================================================
// Architecture & Bitmask Constants
// ============================================================================
inline constexpr size_t kVocabSize = GlimmerConfig::kVocabSize; // 202,048
inline constexpr size_t kBitmaskWords = (kVocabSize + 63U) / 64U; // 3,157
inline constexpr size_t kBitmaskBytes = kBitmaskWords * sizeof(uint64_t); // 25,256 B
inline constexpr uint32_t kMaxJsonDepth = 32U;

static_assert(kVocabSize == 202048U, "Glimmer 1.5 30B vocab size must be 202,048");
static_assert(kBitmaskWords == 3157U, "Bitmask must hold exactly 3,157 uint64_t words");
static_assert(kBitmaskBytes == 25256U, "Bitmask storage must be exactly 25,256 bytes");
static_assert((kVocabSize % 64U) == 0U, "kVocabSize is an exact multiple of 64");

// ============================================================================
// 1. VocabBitmask202k — Fixed-Size 25,256 B Token Allow Bitset
// ============================================================================
struct VocabBitmask202k {
  std::array<uint64_t, kBitmaskWords> words{};

  constexpr void clear() noexcept { words.fill(0ULL); }

  constexpr void allow_all() noexcept { words.fill(~0ULL); }

  constexpr void allow(uint32_t tok) noexcept {
    if (static_cast<size_t>(tok) >= kVocabSize) {
      return;
    }
    words[tok >> 6U] |= (1ULL << (tok & 63U));
  }

  constexpr void disallow(uint32_t tok) noexcept {
    if (static_cast<size_t>(tok) >= kVocabSize) {
      return;
    }
    words[tok >> 6U] &= ~(1ULL << (tok & 63U));
  }

  [[nodiscard]] constexpr bool is_allowed(uint32_t tok) const noexcept {
    if (static_cast<size_t>(tok) >= kVocabSize) {
      return false;
    }
    return ((words[tok >> 6U] >> (tok & 63U)) & 1ULL) != 0ULL;
  }

  [[nodiscard]] constexpr uint32_t allowed_count() const noexcept {
    uint32_t total = 0U;
    for (uint64_t w : words) {
      total += static_cast<uint32_t>(std::popcount(w));
    }
    return total;
  }

  [[nodiscard]] static constexpr size_t size_bytes() noexcept {
    return sizeof(words);
  }

  // Applies the bitmask in-place to FP32 logits, setting disallowed entries to
  // -INFINITY. If allowed_count() == 0, leaves logits untouched so downstream
  // sampling never receives an all--INF vector.
  // Returns true if masking was applied, false if the safe fallback triggered.
  bool apply_to_logits(std::span<float> logits) const noexcept {
    const size_t n = std::min(logits.size(), kVocabSize);
    if (n == 0U) {
      return false;
    }
    // Wave s11p39: Verify at least one allowed bit exists inside [0, n) so partial logits
    // can never be masked to all -INF (which produces NaN in softmax).
    bool any_in_range = false;
    const size_t chk_words = n >> 6U;
    for (size_t wi = 0; wi < chk_words; ++wi) {
      if (words[wi] != 0ULL) { any_in_range = true; break; }
    }
    if (!any_in_range && (n & 63U) != 0U) {
      const uint64_t tail_mask = (1ULL << (n & 63U)) - 1ULL;
      any_in_range = (words[chk_words] & tail_mask) != 0ULL;
    }
    if (!any_in_range) {
      return false;
    }
#if STRATA_JSON_MASK_HAS_EXT_WAVE2
    // Strict-aliasing-safe split from 64-bit words to 32-bit words for XGrammar 3-way mask apply.
    std::array<uint32_t, kBitmaskWords * 2U> words32{};
    const size_t n_u64 = std::min<size_t>(kBitmaskWords, (n + 63U) >> 6U);
    for (size_t wi = 0U; wi < n_u64; ++wi) {
      words32[wi * 2U] = static_cast<uint32_t>(words[wi] & 0xFFFFFFFFULL);
      words32[wi * 2U + 1U] = static_cast<uint32_t>(words[wi] >> 32U);
    }
    strata::core::ext_wave2::apply_uint32_bitmask_3way(logits.data(), words32.data(), n);
    return true;
#else
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t full_words = n >> 6U;
    for (size_t wi = 0; wi < full_words; ++wi) {
      const uint64_t w = words[wi];
      if (w == ~0ULL) continue;
      const size_t base = wi << 6U;
      if (w == 0ULL) {
        for (size_t b = 0; b < 64U; ++b) logits[base + b] = neg_inf;
      } else {
        uint64_t disallowed = ~w;
        while (disallowed != 0ULL) {
          const auto bit = static_cast<size_t>(std::countr_zero(disallowed));
          logits[base + bit] = neg_inf;
          disallowed &= (disallowed - 1ULL);
        }
      }
    }
    const size_t rem_start = full_words << 6U;
    if (rem_start < n) {
      const uint64_t w = words[full_words];
      for (size_t i = rem_start; i < n; ++i) {
        if (((w >> (i & 63U)) & 1ULL) == 0ULL) logits[i] = neg_inf;
      }
    }
    return true;
#endif
  }

#if STRATA_JSON_MASK_HAS_EXT_WAVE2
  [[nodiscard]] constexpr strata::core::ext_wave2::AdaptiveMaskStoreType
  recommended_store_type(uint32_t accepted_count, uint32_t rejected_count) const noexcept {
    return strata::core::ext_wave2::select_adaptive_mask_store(accepted_count, rejected_count);
  }
#endif
};

#if STRATA_JSON_MASK_HAS_EXT_WAVE2
inline void heal_forced_json_tokens(std::vector<int32_t>& forced_tokens, bool last_is_prefix) {
  strata::core::ext_wave2::heal_jump_forward_tokens(forced_tokens, last_is_prefix);
}
#endif

static_assert(sizeof(VocabBitmask202k) == kBitmaskBytes,
              "VocabBitmask202k must have zero padding beyond 25,256 bytes");

// ============================================================================
// 2. IncrementalJsonFsm — Zero-Heap Incremental JSON Syntax FSM
// ============================================================================
class IncrementalJsonFsm {
 public:
  enum class State : uint8_t {
    kExpectValue = 0,
    kInObjectKeyOrEnd,
    kExpectColon,
    kInArrayValOrEnd,
    kExpectCommaOrEnd,
    kInString,
    kInStringEscape,
    kInNumber,
    kDone,
    kError
  };

  enum class Container : uint8_t {
    kObject = 0,
    kArray = 1
  };

  constexpr IncrementalJsonFsm() noexcept = default;

  constexpr void reset() noexcept { *this = IncrementalJsonFsm{}; }

  [[nodiscard]] constexpr State state() const noexcept { return state_; }
  [[nodiscard]] constexpr uint32_t depth() const noexcept { return depth_; }
  [[nodiscard]] constexpr bool is_done() const noexcept { return state_ == State::kDone; }
  [[nodiscard]] constexpr bool is_error() const noexcept { return state_ == State::kError; }

  // Returns true if the input consumed so far forms a complete, valid JSON value.
  [[nodiscard]] constexpr bool is_complete() const noexcept {
    if (state_ == State::kDone) {
      return true;
    }
    if (depth_ == 0U && state_ == State::kInNumber && is_num_complete(num_phase_)) {
      return true;
    }
    return false;
  }

  // Non-mutating check: returns true if `bytes` is a syntactically valid
  // continuation from the current FSM state.
  [[nodiscard]] constexpr bool can_accept_bytes(std::string_view bytes) const noexcept {
    IncrementalJsonFsm copy = *this;
    return copy.advance_bytes(bytes);
  }

  // Advances the FSM over `bytes`. On the first invalid byte, transitions to
  // kError and returns false.
  constexpr bool advance_bytes(std::string_view bytes) noexcept {
    if (state_ == State::kError) {
      return false;
    }
    for (char ch : bytes) {
      if (!step(static_cast<unsigned char>(ch))) {
        state_ = State::kError;
        return false;
      }
    }
    return true;
  }

 private:
  enum class NumPhase : uint8_t {
    kNone = 0,
    kAfterMinus,
    kLeadingZero,
    kIntDigits,
    kAfterDot,
    kFracDigits,
    kAfterExp,
    kAfterExpSign,
    kExpDigits
  };

  enum class LiteralKind : uint8_t {
    kNone = 0,
    kTrue,
    kFalse,
    kNull
  };

  State state_ = State::kExpectValue;
  std::array<Container, kMaxJsonDepth> stack_{};
  uint32_t depth_ = 0U;
  bool string_is_key_ = false;
  bool after_comma_ = false;
  uint8_t unicode_hex_remaining_ = 0U;
  uint8_t utf8_rem_ = 0U;
  uint8_t utf8_min_next_ = 0x80U;
  uint8_t utf8_max_next_ = 0xBFU;
  NumPhase num_phase_ = NumPhase::kNone;
  LiteralKind lit_kind_ = LiteralKind::kNone;
  uint8_t lit_pos_ = 0U;

  [[nodiscard]] static constexpr bool is_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

  [[nodiscard]] static constexpr bool is_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
  }

  [[nodiscard]] static constexpr bool is_hex(unsigned char c) noexcept {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  }

  [[nodiscard]] static constexpr bool is_num_complete(NumPhase p) noexcept {
    return p == NumPhase::kLeadingZero || p == NumPhase::kIntDigits ||
           p == NumPhase::kFracDigits || p == NumPhase::kExpDigits;
  }

  [[nodiscard]] static constexpr std::string_view literal_text(LiteralKind k) noexcept {
    switch (k) {
      case LiteralKind::kTrue:
        return "true";
      case LiteralKind::kFalse:
        return "false";
      case LiteralKind::kNull:
        return "null";
      case LiteralKind::kNone:
      default:
        return "";
    }
  }

  [[nodiscard]] constexpr bool finish_value() noexcept {
    num_phase_ = NumPhase::kNone;
    lit_kind_ = LiteralKind::kNone;
    lit_pos_ = 0U;
    after_comma_ = false;
    state_ = (depth_ > 0U) ? State::kExpectCommaOrEnd : State::kDone;
    return true;
  }

  [[nodiscard]] constexpr bool step_expect_value(unsigned char c) noexcept {
    // Continue an in-progress literal (true / false / null).
    if (lit_kind_ != LiteralKind::kNone) {
      const std::string_view target = literal_text(lit_kind_);
      if (lit_pos_ >= target.size() ||
          static_cast<unsigned char>(target[lit_pos_]) != c) {
        return false;
      }
      ++lit_pos_;
      if (lit_pos_ == target.size()) {
        return finish_value();
      }
      return true;
    }

    if (is_ws(c)) {
      return true;
    }

    switch (c) {
      case '{':
        if (depth_ >= kMaxJsonDepth) {
          return false;
        }
        stack_[depth_++] = Container::kObject;
        after_comma_ = false;
        state_ = State::kInObjectKeyOrEnd;
        return true;

      case '[':
        if (depth_ >= kMaxJsonDepth) {
          return false;
        }
        stack_[depth_++] = Container::kArray;
        after_comma_ = false;
        state_ = State::kInArrayValOrEnd;
        return true;

      case '"':
        string_is_key_ = false;
        after_comma_ = false;
        state_ = State::kInString;
        return true;

      case '-':
        after_comma_ = false;
        num_phase_ = NumPhase::kAfterMinus;
        state_ = State::kInNumber;
        return true;

      case '0':
        after_comma_ = false;
        num_phase_ = NumPhase::kLeadingZero;
        state_ = State::kInNumber;
        return true;

      case 't':
        after_comma_ = false;
        lit_kind_ = LiteralKind::kTrue;
        lit_pos_ = 1U;
        return true;

      case 'f':
        after_comma_ = false;
        lit_kind_ = LiteralKind::kFalse;
        lit_pos_ = 1U;
        return true;

      case 'n':
        after_comma_ = false;
        lit_kind_ = LiteralKind::kNull;
        lit_pos_ = 1U;
        return true;

      default:
        if (c >= '1' && c <= '9') {
          after_comma_ = false;
          num_phase_ = NumPhase::kIntDigits;
          state_ = State::kInNumber;
          return true;
        }
        return false;
    }
  }

  [[nodiscard]] constexpr bool step_expect_comma_or_end(unsigned char c) noexcept {
    if (is_ws(c)) {
      return true;
    }
    if (depth_ == 0U) {
      return false;
    }

    const Container top = stack_[depth_ - 1U];
    if (c == ',') {
      after_comma_ = true;
      state_ = (top == Container::kObject) ? State::kInObjectKeyOrEnd
                                           : State::kInArrayValOrEnd;
      return true;
    }
    if ((top == Container::kObject && c == '}') ||
        (top == Container::kArray && c == ']')) {
      --depth_;
      return finish_value();
    }
    return false;
  }

  [[nodiscard]] constexpr bool step_in_number(unsigned char c) noexcept {
    switch (num_phase_) {
      case NumPhase::kAfterMinus:
        if (c == '0') {
          num_phase_ = NumPhase::kLeadingZero;
          return true;
        }
        if (c >= '1' && c <= '9') {
          num_phase_ = NumPhase::kIntDigits;
          return true;
        }
        return false;

      case NumPhase::kLeadingZero:
        if (c == '.') {
          num_phase_ = NumPhase::kAfterDot;
          return true;
        }
        if (c == 'e' || c == 'E') {
          num_phase_ = NumPhase::kAfterExp;
          return true;
        }
        break; // Terminates number; delegate delimiter/ws below.

      case NumPhase::kIntDigits:
        if (is_digit(c)) {
          return true;
        }
        if (c == '.') {
          num_phase_ = NumPhase::kAfterDot;
          return true;
        }
        if (c == 'e' || c == 'E') {
          num_phase_ = NumPhase::kAfterExp;
          return true;
        }
        break;

      case NumPhase::kAfterDot:
        if (is_digit(c)) {
          num_phase_ = NumPhase::kFracDigits;
          return true;
        }
        return false;

      case NumPhase::kFracDigits:
        if (is_digit(c)) {
          return true;
        }
        if (c == 'e' || c == 'E') {
          num_phase_ = NumPhase::kAfterExp;
          return true;
        }
        break;

      case NumPhase::kAfterExp:
        if (c == '+' || c == '-') {
          num_phase_ = NumPhase::kAfterExpSign;
          return true;
        }
        if (is_digit(c)) {
          num_phase_ = NumPhase::kExpDigits;
          return true;
        }
        return false;

      case NumPhase::kAfterExpSign:
        if (is_digit(c)) {
          num_phase_ = NumPhase::kExpDigits;
          return true;
        }
        return false;

      case NumPhase::kExpDigits:
        if (is_digit(c)) {
          return true;
        }
        break;

      case NumPhase::kNone:
      default:
        return false;
    }

    // Complete number followed by whitespace or container delimiter.
    num_phase_ = NumPhase::kNone;
    if (depth_ == 0U) {
      if (is_ws(c)) {
        state_ = State::kDone;
        return true;
      }
      return false;
    }
    state_ = State::kExpectCommaOrEnd;
    return step_expect_comma_or_end(c);
  }

  [[nodiscard]] constexpr bool step(unsigned char c) noexcept {
    switch (state_) {
      case State::kExpectValue:
        return step_expect_value(c);

      case State::kInObjectKeyOrEnd:
        if (is_ws(c)) {
          return true;
        }
        if (c == '"') {
          string_is_key_ = true;
          after_comma_ = false;
          state_ = State::kInString;
          return true;
        }
        if (c == '}' && !after_comma_ && depth_ > 0U &&
            stack_[depth_ - 1U] == Container::kObject) {
          --depth_;
          return finish_value();
        }
        return false;

      case State::kExpectColon:
        if (is_ws(c)) {
          return true;
        }
        if (c == ':') {
          state_ = State::kExpectValue;
          return true;
        }
        return false;

      case State::kInArrayValOrEnd:
        if (is_ws(c)) {
          return true;
        }
        if (c == ']' && !after_comma_ && depth_ > 0U &&
            stack_[depth_ - 1U] == Container::kArray) {
          --depth_;
          return finish_value();
        }
        state_ = State::kExpectValue;
        return step_expect_value(c);

      case State::kExpectCommaOrEnd:
        return step_expect_comma_or_end(c);

      case State::kInString:
        if (utf8_rem_ > 0U) {
          if (c < utf8_min_next_ || c > utf8_max_next_) {
            return false; // Invalid UTF-8 continuation byte.
          }
          --utf8_rem_;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if (c < 0x20U) {
          return false; // Unescaped control characters forbidden by RFC 8259.
        }
        if (c == '"') {
          if (string_is_key_) {
            string_is_key_ = false;
            state_ = State::kExpectColon;
          } else {
            return finish_value();
          }
          return true;
        }
        if (c == '\\') {
          unicode_hex_remaining_ = 0U;
          state_ = State::kInStringEscape;
          return true;
        }
        if (c < 0x80U) {
          return true;
        }
        if (c >= 0xC2U && c <= 0xDFU) {
          utf8_rem_ = 1U;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if (c == 0xE0U) {
          utf8_rem_ = 2U;
          utf8_min_next_ = 0xA0U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if ((c >= 0xE1U && c <= 0xECU) || (c >= 0xEEU && c <= 0xEFU)) {
          utf8_rem_ = 2U;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if (c == 0xEDU) {
          utf8_rem_ = 2U;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0x9FU; // Reject UTF-16 surrogates U+D800..U+DFFF.
          return true;
        }
        if (c == 0xF0U) {
          utf8_rem_ = 3U;
          utf8_min_next_ = 0x90U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if (c >= 0xF1U && c <= 0xF3U) {
          utf8_rem_ = 3U;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0xBFU;
          return true;
        }
        if (c == 0xF4U) {
          utf8_rem_ = 3U;
          utf8_min_next_ = 0x80U;
          utf8_max_next_ = 0x8FU; // Cap at U+10FFFF.
          return true;
        }
        return false;

      case State::kInStringEscape:
        if (unicode_hex_remaining_ > 0U) {
          if (!is_hex(c)) {
            return false;
          }
          --unicode_hex_remaining_;
          if (unicode_hex_remaining_ == 0U) {
            state_ = State::kInString;
          }
          return true;
        }
        switch (c) {
          case '"':
          case '\\':
          case '/':
          case 'b':
          case 'f':
          case 'n':
          case 'r':
          case 't':
            state_ = State::kInString;
            return true;
          case 'u':
            unicode_hex_remaining_ = 4U;
            return true;
          default:
            return false;
        }

      case State::kInNumber:
        return step_in_number(c);

      case State::kDone:
        return is_ws(c);

      case State::kError:
      default:
        return false;
    }
  }
};

// Convenience helper: validates that `text` is a complete, valid JSON document.
[[nodiscard]] constexpr bool is_valid_json(std::string_view text) noexcept {
  IncrementalJsonFsm fsm;
  return fsm.advance_bytes(text) && fsm.is_complete();
}

// ============================================================================
// 3. Token Mask Builder
// ============================================================================
// Populates `out_mask` with every non-empty token piece in `vocab_pieces` that
// is accepted by `fsm`. Returns the number of allowed tokens.
[[nodiscard]] inline uint32_t build_allowed_token_mask(
    const IncrementalJsonFsm& fsm,
    std::span<const std::string_view> vocab_pieces,
    VocabBitmask202k& out_mask,
    std::span<const uint32_t> stop_token_ids = {}) noexcept {
  out_mask.clear();
  if (fsm.is_error()) {
    return 0U;
  }

  const size_t n = std::min(vocab_pieces.size(), kVocabSize);
  uint32_t allowed = 0U;
  for (size_t tok = 0; tok < n; ++tok) {
    const std::string_view piece = vocab_pieces[tok];
    if (!piece.empty() && fsm.can_accept_bytes(piece)) {
      out_mask.allow(static_cast<uint32_t>(tok));
      ++allowed;
    }
  }
  if (fsm.is_complete()) {
    for (uint32_t stop_id : stop_token_ids) {
      if (static_cast<size_t>(stop_id) < kVocabSize && !out_mask.is_allowed(stop_id)) {
        out_mask.allow(stop_id);
        ++allowed;
      }
    }
  }
  return allowed;
}

// ============================================================================
// 4. Wave s11p72: Zero-Heap Fixed-Size Speculative Rollback Stack
//    (Inspired by mlc-ai/xgrammar & guidance-ai/llguidance rollback semantics)
// ============================================================================
struct JsonFsmRollbackStack {
  static constexpr size_t kMaxHistory = 64U;

  IncrementalJsonFsm current{};
  std::array<IncrementalJsonFsm, kMaxHistory> history{};
  size_t depth = 0U;

  constexpr void reset() noexcept {
    current = IncrementalJsonFsm{};
    depth = 0U;
  }

  // Advances FSM by a single token piece, pushing prior state onto the fixed rollback stack.
  [[nodiscard]] constexpr bool accept_token(std::string_view piece) noexcept {
    IncrementalJsonFsm next = current;
    if (!next.advance_bytes(piece)) {
      return false;
    }
    if (depth < kMaxHistory) {
      history[depth++] = current;
    } else {
      for (size_t i = 1U; i < kMaxHistory; ++i) {
        history[i - 1U] = history[i];
      }
      history[kMaxHistory - 1U] = current;
    }
    current = next;
    return true;
  }

  // Speculatively validates a sequence of draft token pieces; returns count accepted.
  [[nodiscard]] constexpr size_t try_accept_tokens(
      std::span<const std::string_view> pieces) noexcept {
    size_t accepted = 0U;
    for (std::string_view p : pieces) {
      if (!accept_token(p)) break;
      ++accepted;
    }
    return accepted;
  }

  // Rolls back up to `k` accepted tokens in O(1) without heap allocation.
  constexpr size_t rollback(size_t k) noexcept {
    if (k == 0U || depth == 0U) return 0U;
    const size_t steps = (k < depth) ? k : depth;
    depth -= steps;
    current = history[depth];
    return steps;
  }
};

} // namespace strata::glimmer::grammar
