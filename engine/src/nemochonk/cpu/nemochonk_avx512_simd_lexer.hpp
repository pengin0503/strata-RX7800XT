#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

#if defined(__AVX512BW__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

// GCC 12's AVX-512 headers internally use `_mm512_undefined_*()` (`__Y = __Y`),
// which can trigger spurious -Wmaybe-uninitialized under -O2 -Wall -Werror.
#ifndef NEMOCHONK_AVX512_DIAG_PUSH
#if defined(__AVX512F__) && defined(__GNUC__) && !defined(__clang__)
#define NEMOCHONK_AVX512_DIAG_PUSH \
  _Pragma("GCC diagnostic push")   \
  _Pragma("GCC diagnostic ignored \"-Wmaybe-uninitialized\"")
#define NEMOCHONK_AVX512_DIAG_POP _Pragma("GCC diagnostic pop")
#else
#define NEMOCHONK_AVX512_DIAG_PUSH
#define NEMOCHONK_AVX512_DIAG_POP
#endif
#endif

namespace strata::nemochonk::cpu {

// ============================================================================
// Zen 5 AVX-512BW 64-Byte SIMD Lexical Scanner
//   - JSON / SSE structural byte indexing ({ } [ ] : , " \ \n \0)
//   - 64-byte/cycle embedded NUL-byte security guard
//   - RFC 3629 UTF-8 validator with 64-byte ASCII sign-bit fast-path
//   - Single-pass Mistral v15 & Qwen4 reasoning / tool-call tag scanner
// Bit-identical portable C++20 scalar fallback when AVX-512BW is unavailable.
// ============================================================================

inline constexpr const char* active_simd_lexer_isa_name() noexcept {
#if defined(__AVX512BW__) && defined(__AVX512F__)
  return "avx512bw";
#else
  return "scalar";
#endif
}

// ----------------------------------------------------------------------------
// 1. JSON / SSE Structural Mask Scanner
// ----------------------------------------------------------------------------

inline constexpr bool is_json_structural_byte(uint8_t b) noexcept {
  switch (b) {
    case static_cast<uint8_t>('{'):
    case static_cast<uint8_t>('}'):
    case static_cast<uint8_t>('['):
    case static_cast<uint8_t>(']'):
    case static_cast<uint8_t>(':'):
    case static_cast<uint8_t>(','):
    case static_cast<uint8_t>('"'):
    case static_cast<uint8_t>('\\'):
    case static_cast<uint8_t>('\n'):
    case static_cast<uint8_t>('\0'):
      return true;
    default:
      return false;
  }
}

inline void scan_json_structural_mask_scalar(const uint8_t* data,
                                             size_t len,
                                             std::vector<uint32_t>& out_positions) {
  out_positions.clear();
  if (!data || len == 0U || len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return;
  }
  for (size_t i = 0U; i < len; ++i) {
    if (is_json_structural_byte(data[i])) {
      out_positions.push_back(static_cast<uint32_t>(i));
    }
  }
}

NEMOCHONK_AVX512_DIAG_PUSH
inline void scan_json_structural_mask(const uint8_t* data,
                                      size_t len,
                                      std::vector<uint32_t>& out_positions) {
  out_positions.clear();
  if (!data || len == 0U || len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return;
  }

  size_t offset = 0U;

#if defined(__AVX512BW__) && defined(__AVX512F__)
  const __m512i v_lbrace = _mm512_set1_epi8(static_cast<char>('{'));
  const __m512i v_rbrace = _mm512_set1_epi8(static_cast<char>('}'));
  const __m512i v_lbrack = _mm512_set1_epi8(static_cast<char>('['));
  const __m512i v_rbrack = _mm512_set1_epi8(static_cast<char>(']'));
  const __m512i v_colon  = _mm512_set1_epi8(static_cast<char>(':'));
  const __m512i v_comma  = _mm512_set1_epi8(static_cast<char>(','));
  const __m512i v_quote  = _mm512_set1_epi8(static_cast<char>('"'));
  const __m512i v_bslash = _mm512_set1_epi8(static_cast<char>('\\'));
  const __m512i v_lf     = _mm512_set1_epi8(static_cast<char>('\n'));
  const __m512i v_nul    = _mm512_setzero_si512();

  while (offset + 64U <= len) {
    const __m512i chunk =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(data + offset));
    uint64_t mask = static_cast<uint64_t>(
        _mm512_cmpeq_epi8_mask(chunk, v_lbrace) |
        _mm512_cmpeq_epi8_mask(chunk, v_rbrace) |
        _mm512_cmpeq_epi8_mask(chunk, v_lbrack) |
        _mm512_cmpeq_epi8_mask(chunk, v_rbrack) |
        _mm512_cmpeq_epi8_mask(chunk, v_colon)  |
        _mm512_cmpeq_epi8_mask(chunk, v_comma)  |
        _mm512_cmpeq_epi8_mask(chunk, v_quote)  |
        _mm512_cmpeq_epi8_mask(chunk, v_bslash) |
        _mm512_cmpeq_epi8_mask(chunk, v_lf)     |
        _mm512_cmpeq_epi8_mask(chunk, v_nul));

    while (mask != 0ULL) {
      const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
      out_positions.push_back(static_cast<uint32_t>(offset) + bit);
      mask &= (mask - 1ULL);
    }
    offset += 64U;
  }
#endif

  for (; offset < len; ++offset) {
    if (is_json_structural_byte(data[offset])) {
      out_positions.push_back(static_cast<uint32_t>(offset));
    }
  }
}
NEMOCHONK_AVX512_DIAG_POP

inline void scan_json_structural_mask(std::string_view text,
                                      std::vector<uint32_t>& out_positions) {
  scan_json_structural_mask(
      reinterpret_cast<const uint8_t*>(text.data()), text.size(), out_positions);
}

// ----------------------------------------------------------------------------
// 2. 64-Byte/Cycle Embedded NUL-Byte Security Guard
// ----------------------------------------------------------------------------

inline bool has_embedded_nul_scalar(const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0U) {
    return false;
  }
  size_t offset = 0U;
  constexpr uint64_t kLoOnes = 0x0101010101010101ULL;
  constexpr uint64_t kHiBits = 0x8080808080808080ULL;
  while (offset + 8U <= len) {
    uint64_t word = 0ULL;
    std::memcpy(&word, data + offset, sizeof(word));
    if (((word - kLoOnes) & ~word & kHiBits) != 0ULL) {
      return true;
    }
    offset += 8U;
  }
  for (; offset < len; ++offset) {
    if (data[offset] == 0U) {
      return true;
    }
  }
  return false;
}

NEMOCHONK_AVX512_DIAG_PUSH
inline bool has_embedded_nul_fast(const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0U) {
    return false;
  }

  size_t offset = 0U;

#if defined(__AVX512BW__) && defined(__AVX512F__)
  const __m512i v_zero = _mm512_setzero_si512();
  while (offset + 64U <= len) {
    const __m512i chunk =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(data + offset));
    if (_mm512_cmpeq_epi8_mask(chunk, v_zero) != 0ULL) {
      return true;
    }
    offset += 64U;
  }
#endif

  return has_embedded_nul_scalar(data + offset, len - offset);
}
NEMOCHONK_AVX512_DIAG_POP

inline bool has_embedded_nul_fast(std::string_view text) noexcept {
  return has_embedded_nul_fast(
      reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

// ----------------------------------------------------------------------------
// 3. RFC 3629 UTF-8 Validator with 64-Byte ASCII Sign-Bit Fast-Path
// ----------------------------------------------------------------------------

namespace detail {

inline bool validate_utf8_multibyte_step(const uint8_t* data,
                                         size_t len,
                                         size_t& offset) noexcept {
  const uint8_t b0 = data[offset];
  if (b0 < 0x80U) {
    ++offset;
    return true;
  }

  // 2-byte sequence: U+0080..U+07FF (0xC0, 0xC1 are overlong and rejected)
  if (b0 >= 0xC2U && b0 <= 0xDFU) {
    if (offset + 2U > len) {
      return false;
    }
    const uint8_t b1 = data[offset + 1U];
    if ((b1 & 0xC0U) != 0x80U) {
      return false;
    }
    offset += 2U;
    return true;
  }

  // 3-byte sequence: U+0800..U+FFFF excluding UTF-16 surrogates U+D800..U+DFFF
  if (b0 >= 0xE0U && b0 <= 0xEFU) {
    if (offset + 3U > len) {
      return false;
    }
    const uint8_t b1 = data[offset + 1U];
    const uint8_t b2 = data[offset + 2U];
    if ((b2 & 0xC0U) != 0x80U) {
      return false;
    }
    if (b0 == 0xE0U) {
      if (b1 < 0xA0U || b1 > 0xBFU) {
        return false;  // Overlong 3-byte sequence
      }
    } else if (b0 == 0xEDU) {
      if (b1 < 0x80U || b1 > 0x9FU) {
        return false;  // UTF-16 surrogate half (U+D800..U+DFFF)
      }
    } else {
      if ((b1 & 0xC0U) != 0x80U) {
        return false;
      }
    }
    offset += 3U;
    return true;
  }

  // 4-byte sequence: U+10000..U+10FFFF
  if (b0 >= 0xF0U && b0 <= 0xF4U) {
    if (offset + 4U > len) {
      return false;
    }
    const uint8_t b1 = data[offset + 1U];
    const uint8_t b2 = data[offset + 2U];
    const uint8_t b3 = data[offset + 3U];
    if ((b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
      return false;
    }
    if (b0 == 0xF0U) {
      if (b1 < 0x90U || b1 > 0xBFU) {
        return false;  // Overlong 4-byte sequence
      }
    } else if (b0 == 0xF4U) {
      if (b1 < 0x80U || b1 > 0x8FU) {
        return false;  // Above U+10FFFF
      }
    } else {
      if ((b1 & 0xC0U) != 0x80U) {
        return false;
      }
    }
    offset += 4U;
    return true;
  }

  // Unexpected continuation byte (0x80..0xBF), overlong lead (0xC0..0xC1), or 0xF5..0xFF
  return false;
}

}  // namespace detail

inline bool validate_utf8_scalar(const uint8_t* data, size_t len) noexcept {
  if (len == 0U) {
    return true;
  }
  if (!data) {
    return false;
  }
  size_t offset = 0U;
  constexpr uint64_t kAsciiSignMask = 0x8080808080808080ULL;
  while (offset < len) {
    while (offset + 8U <= len) {
      uint64_t word = 0ULL;
      std::memcpy(&word, data + offset, sizeof(word));
      if ((word & kAsciiSignMask) == 0ULL) {
        offset += 8U;
      } else {
        break;
      }
    }
    if (offset >= len) {
      break;
    }
    if (!detail::validate_utf8_multibyte_step(data, len, offset)) {
      return false;
    }
  }
  return true;
}

NEMOCHONK_AVX512_DIAG_PUSH
inline bool validate_utf8_fast(const uint8_t* data, size_t len) noexcept {
  if (len == 0U) {
    return true;
  }
  if (!data) {
    return false;
  }

  size_t offset = 0U;

#if defined(__AVX512BW__) && defined(__AVX512F__)
  while (offset + 64U <= len) {
    const __m512i chunk =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(data + offset));
    const uint64_t non_ascii_mask =
        static_cast<uint64_t>(_mm512_movepi8_mask(chunk));
    if (non_ascii_mask == 0ULL) {
      offset += 64U;
      continue;
    }
    // Advance directly to the first non-ASCII byte inside this 64-byte lane
    offset += static_cast<size_t>(std::countr_zero(non_ascii_mask));
    if (!detail::validate_utf8_multibyte_step(data, len, offset)) {
      return false;
    }
  }
#endif

  return validate_utf8_scalar(data + offset, len - offset);
}
NEMOCHONK_AVX512_DIAG_POP

inline bool validate_utf8_fast(std::string_view text) noexcept {
  return validate_utf8_fast(
      reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

// ----------------------------------------------------------------------------
// 4. Single-Pass Mistral v15 & Qwen4 Reasoning / Tool-Call Tag Scanner
// ----------------------------------------------------------------------------

enum class ReasoningToolTagKind : uint8_t {
  kMistralThinkOpen = 0,   // [THINK]
  kMistralThinkClose = 1,  // [/THINK]
  kMistralToolCalls = 2,   // [TOOL_CALLS]
  kMistralArgs = 3,        // [ARGS]
  kQwenThinkOpen = 4,      // <think>
  kQwenThinkClose = 5,     // </think>
  kQwenToolCallOpen = 6,   // <tool_call>
  kQwenToolCallClose = 7,  // </tool_call>
};

struct ReasoningToolTagMatch {
  ReasoningToolTagKind kind = ReasoningToolTagKind::kMistralThinkOpen;
  uint32_t offset = 0U;
  uint32_t length = 0U;

  bool operator==(const ReasoningToolTagMatch&) const = default;
};

inline constexpr std::string_view reasoning_tool_tag_name(
    ReasoningToolTagKind kind) noexcept {
  switch (kind) {
    case ReasoningToolTagKind::kMistralThinkOpen:
      return "[THINK]";
    case ReasoningToolTagKind::kMistralThinkClose:
      return "[/THINK]";
    case ReasoningToolTagKind::kMistralToolCalls:
      return "[TOOL_CALLS]";
    case ReasoningToolTagKind::kMistralArgs:
      return "[ARGS]";
    case ReasoningToolTagKind::kQwenThinkOpen:
      return "<think>";
    case ReasoningToolTagKind::kQwenThinkClose:
      return "</think>";
    case ReasoningToolTagKind::kQwenToolCallOpen:
      return "<tool_call>";
    case ReasoningToolTagKind::kQwenToolCallClose:
      return "</tool_call>";
  }
  return "";
}

namespace detail {

inline bool match_reasoning_tool_tag_at(std::string_view text,
                                        size_t pos,
                                        ReasoningToolTagMatch& out_match) noexcept {
  const size_t rem = text.size() - pos;
  const char* p = text.data() + pos;
  const char lead = p[0];

  if (lead == '[') {
    if (rem >= 6U && std::memcmp(p, "[ARGS]", 6U) == 0) {
      out_match = {ReasoningToolTagKind::kMistralArgs,
                   static_cast<uint32_t>(pos), 6U};
      return true;
    }
    if (rem >= 7U && std::memcmp(p, "[THINK]", 7U) == 0) {
      out_match = {ReasoningToolTagKind::kMistralThinkOpen,
                   static_cast<uint32_t>(pos), 7U};
      return true;
    }
    if (rem >= 8U && std::memcmp(p, "[/THINK]", 8U) == 0) {
      out_match = {ReasoningToolTagKind::kMistralThinkClose,
                   static_cast<uint32_t>(pos), 8U};
      return true;
    }
    if (rem >= 12U && std::memcmp(p, "[TOOL_CALLS]", 12U) == 0) {
      out_match = {ReasoningToolTagKind::kMistralToolCalls,
                   static_cast<uint32_t>(pos), 12U};
      return true;
    }
    return false;
  }

  if (lead == '<') {
    if (rem >= 7U && std::memcmp(p, "<think>", 7U) == 0) {
      out_match = {ReasoningToolTagKind::kQwenThinkOpen,
                   static_cast<uint32_t>(pos), 7U};
      return true;
    }
    if (rem >= 8U && std::memcmp(p, "</think>", 8U) == 0) {
      out_match = {ReasoningToolTagKind::kQwenThinkClose,
                   static_cast<uint32_t>(pos), 8U};
      return true;
    }
    if (rem >= 11U && std::memcmp(p, "<tool_call>", 11U) == 0) {
      out_match = {ReasoningToolTagKind::kQwenToolCallOpen,
                   static_cast<uint32_t>(pos), 11U};
      return true;
    }
    if (rem >= 12U && std::memcmp(p, "</tool_call>", 12U) == 0) {
      out_match = {ReasoningToolTagKind::kQwenToolCallClose,
                   static_cast<uint32_t>(pos), 12U};
      return true;
    }
    return false;
  }

  return false;
}

}  // namespace detail

inline std::vector<ReasoningToolTagMatch> scan_reasoning_tool_tags_scalar(
    std::string_view text) {
  std::vector<ReasoningToolTagMatch> matches;
  const size_t len = text.size();
  const char* data = text.data();
  if (!data || len < 6U || len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return matches;
  }

  size_t pos = 0U;
  while (pos + 6U <= len) {
    const char c = data[pos];
    if (c == '[' || c == '<') {
      ReasoningToolTagMatch m{};
      if (detail::match_reasoning_tool_tag_at(text, pos, m)) {
        matches.push_back(m);
        pos += static_cast<size_t>(m.length);
        continue;
      }
    }
    ++pos;
  }
  return matches;
}

NEMOCHONK_AVX512_DIAG_PUSH
inline std::vector<ReasoningToolTagMatch> scan_reasoning_tool_tags(
    std::string_view text) {
  std::vector<ReasoningToolTagMatch> matches;
  const size_t len = text.size();
  const char* data = text.data();
  if (!data || len < 6U || len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return matches;
  }

  size_t offset = 0U;
  size_t min_next_pos = 0U;

#if defined(__AVX512BW__) && defined(__AVX512F__)
  const __m512i v_lbrack = _mm512_set1_epi8(static_cast<char>('['));
  const __m512i v_lt     = _mm512_set1_epi8(static_cast<char>('<'));

  while (offset + 64U <= len) {
    const __m512i chunk =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(data + offset));
    uint64_t mask = static_cast<uint64_t>(
        _mm512_cmpeq_epi8_mask(chunk, v_lbrack) |
        _mm512_cmpeq_epi8_mask(chunk, v_lt));

    while (mask != 0ULL) {
      const size_t pos = offset + static_cast<size_t>(std::countr_zero(mask));
      mask &= (mask - 1ULL);
      if (pos < min_next_pos) {
        continue;
      }
      ReasoningToolTagMatch m{};
      if (detail::match_reasoning_tool_tag_at(text, pos, m)) {
        matches.push_back(m);
        min_next_pos = pos + static_cast<size_t>(m.length);
      }
    }
    offset += 64U;
  }
#endif

  size_t tail = (offset > min_next_pos) ? offset : min_next_pos;
  while (tail + 6U <= len) {
    const char c = data[tail];
    if (c == '[' || c == '<') {
      ReasoningToolTagMatch m{};
      if (detail::match_reasoning_tool_tag_at(text, tail, m)) {
        matches.push_back(m);
        tail += static_cast<size_t>(m.length);
        continue;
      }
    }
    ++tail;
  }

  return matches;
}
NEMOCHONK_AVX512_DIAG_POP

}  // namespace strata::nemochonk::cpu
