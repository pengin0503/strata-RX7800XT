#pragma once
// Manual pre-tokenizer for the llama4/llama4o piece regex, used only behind
// STRATA_KFD_TOKENIZER_FAST_ENCODE=1. ASCII strings use a self-contained
// state-machine splitter; UTF-8 strings use a compact Unicode-14 property
// table (generated from PCRE2 10.42) with exact fallback to the PCRE2 regex
// for any unsupported codepoint, invalid UTF-8, Unicode version mismatch, or
// apostrophe case-folding edge. Output pieces are identical to split_llama4.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace strata::glimmer::tokenizer::manual_split {

inline constexpr uint8_t kFlagsL = 1u;      // \p{L}
inline constexpr uint8_t kFlagsN = 2u;      // \p{N}
inline constexpr uint8_t kFlagsUOnly = 4u;  // \p{Lu}|\p{Lt}
inline constexpr uint8_t kFlagsLOnly = 8u;  // \p{Ll}
inline constexpr uint8_t kFlagsBoth = 16u;  // \p{Lm}|\p{Lo}|\p{M}
inline constexpr uint8_t kFlagsW = 32u;     // \s (UCP)
inline constexpr uint8_t kFlagsUnknown = 0xFFu;


inline bool is_upper(unsigned char c) noexcept { return c >= 'A' && c <= 'Z'; }
inline bool is_lower(unsigned char c) noexcept { return c >= 'a' && c <= 'z'; }
inline bool is_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }
inline bool is_alpha(unsigned char c) noexcept { return is_upper(c) || is_lower(c); }
inline bool is_ws(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}
inline bool is_p(unsigned char c) noexcept {
  return c != '\r' && c != '\n' && !is_alpha(c) && !is_digit(c);
}
inline bool is_p4(unsigned char c) noexcept {
  return !is_ws(c) && !is_alpha(c) && !is_digit(c);
}
inline bool ascii_ieq(char a, char b) noexcept {
  if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
  if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
  return a == b;
}
inline size_t match_contraction(std::string_view s, size_t k) noexcept {
  if (k >= s.size() || s[k] != '\'') return k;
  const size_t i = k + 1U;
  const char c0 = (i < s.size()) ? s[i] : '\0';
  if (ascii_ieq(c0, 's') || ascii_ieq(c0, 't') || ascii_ieq(c0, 'm') ||
      ascii_ieq(c0, 'd')) {
    return i + 1U;
  }
  if (i + 1U < s.size()) {
    const char c1 = s[i + 1U];
    if ((ascii_ieq(c0, 'r') && ascii_ieq(c1, 'e')) ||
        (ascii_ieq(c0, 'v') && ascii_ieq(c1, 'e')) ||
        (ascii_ieq(c0, 'l') && ascii_ieq(c1, 'l'))) {
      return i + 2U;
    }
  }
  return k;
}

inline size_t next_ascii_piece(std::string_view s, size_t pos) noexcept {
  const size_t n = s.size();
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  // A1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
  {
    size_t p = pos;
    if (is_p(c0)) ++p;
    size_t j = p;
    while (j < n && is_upper(static_cast<unsigned char>(s[j]))) ++j;
    size_t k = j;
    while (k < n && is_lower(static_cast<unsigned char>(s[k]))) ++k;
    if (k > j) return match_contraction(s, k);
    // A2: P? [Lu Lt Lm Lo M]+ [Ll Lm Lo M]* contraction?
    if (j > p) {
      size_t k2 = j;
      while (k2 < n && is_lower(static_cast<unsigned char>(s[k2]))) ++k2;
      return match_contraction(s, k2);
    }
  }
  // A3: \p{N}{1,3}
  if (is_digit(c0)) {
    size_t i = pos + 1U;
    while (i < n && i < pos + 3U && is_digit(static_cast<unsigned char>(s[i]))) ++i;
    return i;
  }
  // A4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
  {
    size_t i = pos;
    if (s[i] == ' ') ++i;
    const size_t start = i;
    while (i < n && is_p4(static_cast<unsigned char>(s[i]))) ++i;
    if (i > start) {
      while (i < n && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) ++i;
      return i;
    }
  }
  // A5..A7 whitespace
  if (is_ws(c0)) {
    size_t w = pos + 1U;
    while (w < n && is_ws(static_cast<unsigned char>(s[w]))) ++w;
    size_t last_nl = n;
    for (size_t k = pos; k < w; ++k) {
      if (s[k] == '\r' || s[k] == '\n') last_nl = k;
    }
    if (last_nl != n) return last_nl + 1U;  // \s*[\r\n]+
    if (w == n) return w;                    // \s+(?!\S) at EOS
    if (w - pos >= 2U) return w - 1U;        // \s+(?!\S) leaves last ws
    return w;                                // \s+
  }
  return 0U;
}

inline bool is_ascii(std::string_view s) noexcept {
  size_t i = 0U;
  uint64_t acc = 0ULL;
  for (; i + 8U <= s.size(); i += 8U) {
    uint64_t w = 0ULL;
    std::memcpy(&w, s.data() + i, sizeof(w));
    acc |= w;
  }
  for (; i < s.size(); ++i) acc |= static_cast<uint64_t>(static_cast<unsigned char>(s[i]));
  return (acc & 0x8080808080808080ULL) == 0ULL;
}

template <typename Emit>
inline bool split_ascii(std::string_view text, Emit&& emit) {
  for (size_t pos = 0; pos < text.size();) {
    const size_t end = next_ascii_piece(text, pos);
    if (end <= pos || end > text.size()) return false;
    emit(text.substr(pos, end - pos));
    pos = end;
  }
  return true;
}

alignas(64) inline constexpr std::array<uint8_t, 464> kFlagsLatin = {
    0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0,
    0, 0, 2, 2, 0, 9, 0, 0, 0, 2, 17, 0, 2, 2, 2, 0,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 0, 5, 5, 5, 5, 5, 5, 5, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 0, 9, 9, 9, 9, 9, 9, 9, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 9, 5, 9, 5, 9, 5, 9, 5,
    9, 5, 9, 5, 9, 5, 9, 5, 9, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 5, 9, 5, 9, 5, 9, 9,
    9, 5, 5, 9, 5, 9, 5, 5, 9, 5, 5, 5, 9, 9, 5, 5,
    5, 5, 9, 5, 5, 9, 5, 5, 5, 9, 9, 9, 5, 5, 9, 5,
    5, 9, 5, 9, 5, 9, 5, 5, 9, 5, 9, 9, 5, 9, 5, 5,
    9, 5, 5, 5, 9, 5, 9, 5, 5, 9, 9, 17, 5, 9, 9, 9,
    17, 17, 17, 17, 5, 5, 9, 5, 5, 9, 5, 5, 9, 5, 9, 5,
    9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    9, 5, 5, 9, 5, 9, 5, 5, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
    5, 9, 5, 9, 9, 9, 9, 9, 9, 9, 5, 5, 9, 5, 5, 9,
    9, 5, 9, 5, 5, 5, 5, 9, 5, 9, 5, 9, 5, 9, 5, 9,
};
alignas(64) inline constexpr std::array<uint8_t, 112> kFlagsPunct = {
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 32, 32, 0, 0, 0, 0, 0, 32,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};
alignas(64) inline constexpr std::array<uint8_t, 256> kFlagsKana = {
    32, 0, 0, 0, 0, 17, 17, 2, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 16, 16, 16, 16, 16, 16,
    0, 17, 17, 17, 17, 17, 0, 0, 2, 2, 2, 17, 17, 0, 0, 0,
    0, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 0, 0, 16, 16, 0, 0, 17, 17, 17,
    0, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 0, 17, 17, 17, 17,
};
alignas(64) inline constexpr std::array<uint8_t, 240> kFlagsFullwidth = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0,
    0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0,
    0, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 0,
    0, 0, 17, 17, 17, 17, 17, 17, 0, 0, 17, 17, 17, 17, 17, 17,
    0, 0, 17, 17, 17, 17, 17, 17, 0, 0, 17, 17, 17, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

inline uint8_t unicode_flags(uint32_t cp) noexcept {
  if (cp < 0x80U) {
    const bool ws = cp == 0x20U || (cp >= 0x09U && cp <= 0x0DU);
    if (ws) return kFlagsW;
    if (cp >= '0' && cp <= '9') return kFlagsN;
    if (cp >= 'A' && cp <= 'Z') return kFlagsL | kFlagsUOnly;
    if (cp >= 'a' && cp <= 'z') return kFlagsL | kFlagsLOnly;
    return 0U;
  }
  if (cp < 0x250U) return kFlagsLatin[cp - 0x80U];
  if (cp >= 0x0300U && cp <= 0x036FU) return kFlagsBoth;
  if (cp >= 0x2000U && cp <= 0x206FU) return kFlagsPunct[cp - 0x2000U];
  if (cp >= 0x2190U && cp <= 0x21FFU) return 0U;
  if (cp >= 0x2500U && cp <= 0x257FU) return 0U;
  if (cp >= 0x2600U && cp <= 0x27BFU) {
    return (cp >= 0x2776U && cp <= 0x2793U) ? kFlagsN : 0U;
  }
  if (cp >= 0x3000U && cp <= 0x30FFU) return kFlagsKana[cp - 0x3000U];
  if (cp >= 0x31F0U && cp <= 0x31FFU) return kFlagsL | kFlagsBoth;
  if (cp >= 0x3400U && cp <= 0x4DBFU) return kFlagsL | kFlagsBoth;
  if (cp >= 0x4E00U && cp <= 0xA48CU) return kFlagsL | kFlagsBoth;
  if (cp >= 0xAC00U && cp <= 0xD7A3U) return kFlagsL | kFlagsBoth;
  if (cp >= 0xF900U && cp <= 0xFA6DU) return kFlagsL | kFlagsBoth;
  if (cp >= 0xFA70U && cp <= 0xFAD9U) return kFlagsL | kFlagsBoth;
  if (cp >= 0xFE00U && cp <= 0xFE0FU) return kFlagsBoth;
  if (cp >= 0xFF00U && cp <= 0xFFEFU) return kFlagsFullwidth[cp - 0xFF00U];
  if (cp >= 0x1F000U && cp <= 0x1FAFFU) {
    return (cp >= 0x1F100U && cp <= 0x1F10CU) ? kFlagsN : 0U;
  }
  return kFlagsUnknown;
}

struct Codepoint {
  uint32_t cp = 0;
  uint8_t flags = kFlagsUnknown;
  uint8_t len = 0;
};

inline bool decode_utf8(std::string_view s, size_t pos, Codepoint& out) noexcept {
  if (pos >= s.size()) return false;
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (c0 < 0x80U) {
    out = {c0, unicode_flags(c0), 1U};
    return out.flags != kFlagsUnknown;
  }
  if (c0 >= 0xC2U && c0 <= 0xDFU) {
    if (pos + 2U > s.size()) return false;
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1U]);
    if ((c1 & 0xC0U) != 0x80U) return false;
    const uint32_t cp = (static_cast<uint32_t>(c0 & 0x1FU) << 6U) |
                        static_cast<uint32_t>(c1 & 0x3FU);
    const uint8_t f = unicode_flags(cp);
    if (f == kFlagsUnknown) return false;
    out = {cp, f, 2U};
    return true;
  }
  if (c0 >= 0xE0U && c0 <= 0xEFU) {
    if (pos + 3U > s.size()) return false;
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1U]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2U]);
    if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U) return false;
    if (c0 == 0xE0U && c1 < 0xA0U) return false;
    if (c0 == 0xEDU && c1 >= 0xA0U) return false;
    const uint32_t cp = (static_cast<uint32_t>(c0 & 0x0FU) << 12U) |
                        (static_cast<uint32_t>(c1 & 0x3FU) << 6U) |
                        static_cast<uint32_t>(c2 & 0x3FU);
    const uint8_t f = unicode_flags(cp);
    if (f == kFlagsUnknown) return false;
    out = {cp, f, 3U};
    return true;
  }
  if (c0 >= 0xF0U && c0 <= 0xF4U) {
    if (pos + 4U > s.size()) return false;
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1U]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2U]);
    const unsigned char c3 = static_cast<unsigned char>(s[pos + 3U]);
    if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U || (c3 & 0xC0U) != 0x80U) {
      return false;
    }
    if (c0 == 0xF0U && c1 < 0x90U) return false;
    if (c0 == 0xF4U && c1 >= 0x90U) return false;
    const uint32_t cp = (static_cast<uint32_t>(c0 & 0x07U) << 18U) |
                        (static_cast<uint32_t>(c1 & 0x3FU) << 12U) |
                        (static_cast<uint32_t>(c2 & 0x3FU) << 6U) |
                        static_cast<uint32_t>(c3 & 0x3FU);
    const uint8_t f = unicode_flags(cp);
    if (f == kFlagsUnknown) return false;
    out = {cp, f, 4U};
    return true;
  }
  return false;
}

inline bool flags_L(uint8_t f) noexcept { return (f & kFlagsL) != 0; }
inline bool flags_N(uint8_t f) noexcept { return (f & kFlagsN) != 0; }
inline bool flags_W(uint8_t f) noexcept { return (f & kFlagsW) != 0; }
inline bool flags_U(uint8_t f) noexcept { return (f & (kFlagsUOnly | kFlagsBoth)) != 0; }
inline bool flags_Lc(uint8_t f) noexcept { return (f & (kFlagsLOnly | kFlagsBoth)) != 0; }
inline bool flags_P(uint8_t f, uint32_t cp) noexcept {
  return cp != 0x0DU && cp != 0x0AU && !flags_L(f) && !flags_N(f);
}
inline bool flags_P4(uint8_t f) noexcept {
  return !flags_W(f) && !flags_L(f) && !flags_N(f);
}

inline size_t next_unicode_piece(std::string_view s, size_t pos, bool& ok) noexcept {
  const size_t n = s.size();
  Codepoint c0;
  if (!decode_utf8(s, pos, c0)) { ok = false; return 0U; }
  // A1 / A2, trying the optional leading P character in regex backtracking order.
  {
    const bool has_p = flags_P(c0.flags, c0.cp);
    const size_t q_with_p = has_p ? (pos + c0.len) : pos;
    auto match_a1 = [&](size_t q, size_t& out_end) -> bool {
      size_t u_end = q;
      size_t last_l_next = std::string_view::npos;
      Codepoint boundary;
      bool has_boundary = false;
      while (u_end < n) {
        Codepoint ci;
        if (!decode_utf8(s, u_end, ci)) { ok = false; return false; }
        if (!flags_U(ci.flags)) { boundary = ci; has_boundary = true; break; }
        if (flags_Lc(ci.flags)) last_l_next = u_end + ci.len;
        u_end += ci.len;
      }
      if (!ok) return false;
      if (has_boundary && flags_Lc(boundary.flags)) {
        size_t end = u_end + boundary.len;
        while (end < n) {
          Codepoint cj;
          if (!decode_utf8(s, end, cj)) { ok = false; return false; }
          if (!flags_Lc(cj.flags)) break;
          end += cj.len;
        }
        out_end = end;
        return true;
      }
      if (last_l_next != std::string_view::npos) {
        out_end = last_l_next;
        return true;
      }
      return false;
    };
    auto match_a2 = [&](size_t q, size_t& out_end) -> bool {
      size_t u_end = q;
      while (u_end < n) {
        Codepoint ci;
        if (!decode_utf8(s, u_end, ci)) { ok = false; return false; }
        if (!flags_U(ci.flags)) break;
        u_end += ci.len;
      }
      if (!ok || u_end <= q) return false;
      size_t end = u_end;
      while (end < n) {
        Codepoint cj;
        if (!decode_utf8(s, end, cj)) { ok = false; return false; }
        if (!flags_Lc(cj.flags)) break;
        end += cj.len;
      }
      out_end = end;
      return true;
    };
    size_t end = 0U;
    if (has_p && match_a1(q_with_p, end)) return end;
    if (match_a1(pos, end)) return end;
    if (!ok) { ok = false; return 0U; }
    if (has_p && match_a2(q_with_p, end)) return end;
    if (match_a2(pos, end)) return end;
    if (!ok) { ok = false; return 0U; }
  }
  // A3: \p{N}{1,3}
  if (flags_N(c0.flags)) {
    size_t i = pos;
    for (int count = 0; count < 3 && i < n; ++count) {
      Codepoint ci;
      if (!decode_utf8(s, i, ci)) { ok = false; return 0U; }
      if (!flags_N(ci.flags)) break;
      i += ci.len;
    }
    return i;
  }
  // A4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
  {
    size_t i = pos;
    if (c0.cp == 0x20U) i = pos + c0.len;
    const size_t start = i;
    while (i < n) {
      Codepoint ci;
      if (!decode_utf8(s, i, ci)) { ok = false; return 0U; }
      if (!flags_P4(ci.flags)) break;
      i += ci.len;
    }
    if (i > start) {
      while (i < n) {
        const char ch = s[i];
        if (ch != '\r' && ch != '\n' && ch != '/') break;
        ++i;
      }
      return i;
    }
  }
  // A5..A7 whitespace
  if (flags_W(c0.flags)) {
    size_t w = pos;
    size_t last_nl_pos = std::string_view::npos;
    size_t last_cp_start = pos;
    size_t run_count = 0U;
    while (w < n) {
      Codepoint ci;
      if (!decode_utf8(s, w, ci)) { ok = false; return 0U; }
      if (!flags_W(ci.flags)) break;
      last_cp_start = w;
      if (ci.cp == 0x0DU || ci.cp == 0x0AU) last_nl_pos = w;
      ++run_count;
      w += ci.len;
    }
    if (last_nl_pos != std::string_view::npos) return last_nl_pos + 1U;  // A5
    if (w == n) return w;
    if (run_count >= 2U) return last_cp_start;  // A6
    return w;                                   // A7
  }
  ok = false;
  return 0U;
}

template <typename Emit>
inline bool split_unicode(std::string_view text, Emit&& emit) {
  // Unicode case folding for the ASCII contractions would need extra tables.
  // Fall back to PCRE2 for the rare non-ASCII text containing an apostrophe.
  if (text.find('\'') != std::string_view::npos) return false;
  for (size_t pos = 0; pos < text.size();) {
    bool ok = true;
    const size_t end = next_unicode_piece(text, pos, ok);
    if (!ok || end <= pos || end > text.size()) return false;
    emit(text.substr(pos, end - pos));
    pos = end;
  }
  return true;
}

}  // namespace strata::glimmer::tokenizer::manual_split
