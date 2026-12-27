#pragma once

// Shared bounded JSON cursor for the Glimmer and KFD request parsers.
#include "../../include/strata/common/http_json_core.hpp"

#include <bit>
#include <emmintrin.h>

namespace strata::glimmer::detail {

inline void skip_json_ws(std::string_view s, size_t& i) noexcept {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
    ++i;
  }
}

[[nodiscard]] inline bool is_json_delim(char c) noexcept {
  return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] inline int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | ((cp >> 6u) & 0x1Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | ((cp >> 12u) & 0x0Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | ((cp >> 18u) & 0x07u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Check the raw request once, before any nested value spans are revisited.
// The JSON parser separately checks escaped UTF-16 surrogate pairs.
[[nodiscard]] inline bool valid_request_utf8(std::string_view s) noexcept {
  size_t i = 0;
  while (i < s.size()) {
    if (s.size() - i >= 16) {
      const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i));
      const auto mask = static_cast<unsigned>(_mm_movemask_epi8(bytes));
      if (!mask) {
        i += 16;
        continue;
      }
      i += std::countr_zero(mask);
    }
    unsigned char c = s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    do {
      if (c < 0xc2 || c > 0xf4) return false;
      const size_t n = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      if (s.size() - i < n) return false;
      const unsigned char second = s[i + 1];
      if ((second & 0xc0) != 0x80 ||
          (c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
          (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90)) return false;
      if (n >= 3 && (s[i + 2] & 0xc0) != 0x80) return false;
      if (n == 4 && (s[i + 3] & 0xc0) != 0x80) return false;
      i += n;
      if (i == s.size()) return true;
      c = s[i];
    } while (c >= 0x80);
  }
  return true;
}

// Find the next quote, escape or unescaped control byte. Only load complete
// blocks so a bounded view can end exactly at a page boundary.
inline void skip_json_string_run(std::string_view s, size_t& i) noexcept {
  while (s.size() - i >= 16) {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i));
    const auto delimiter = _mm_or_si128(_mm_cmpeq_epi8(bytes, _mm_set1_epi8('"')),
                                        _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\')));
    const auto control = _mm_cmpeq_epi8(_mm_subs_epu8(bytes, _mm_set1_epi8(31)), _mm_setzero_si128());
    const auto mask = static_cast<unsigned>(_mm_movemask_epi8(_mm_or_si128(delimiter, control)));
    if (mask) {
      i += std::countr_zero(mask);
      return;
    }
    i += 16;
  }
  while (i < s.size() && s[i] != '"' && s[i] != '\\' && static_cast<unsigned char>(s[i]) >= 0x20u) ++i;
}

// RFC 8259 string literal parser starting at s[i] == '"'. Advances i past closing '"'.
[[nodiscard]] inline bool parse_json_string_token(std::string_view s,
                                                  size_t& i,
                                                  std::string* out) {
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  if (out != nullptr) out->clear();
  while (i < s.size()) {
    // Copy plain text in runs, avoiding a push_back for every prompt byte.
    const size_t start = i;
    skip_json_string_run(s, i);
    if (i == s.size() || static_cast<unsigned char>(s[i]) < 0x20u) return false;
    if (out) out->append(s.data() + start, i - start);
    if (s[i++] == '"') return true;
    if (i >= s.size()) return false;
    const char esc = s[i++];
    switch (esc) {
      case '"':  if (out) out->push_back('"'); break;
      case '\\': if (out) out->push_back('\\'); break;
      case '/':  if (out) out->push_back('/'); break;
      case 'b':  if (out) out->push_back('\b'); break;
      case 'f':  if (out) out->push_back('\f'); break;
      case 'n':  if (out) out->push_back('\n'); break;
      case 'r':  if (out) out->push_back('\r'); break;
      case 't':  if (out) out->push_back('\t'); break;
      case 'u': {
        if (i + 4 > s.size()) return false;
        uint32_t cp = 0u;
        for (int k = 0; k < 4; ++k) {
          const int nib = hex_nibble(s[i + static_cast<size_t>(k)]);
          if (nib < 0) return false;
          cp = (cp << 4u) | static_cast<uint32_t>(nib);
        }
        i += 4;
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
          if (i + 6 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
          uint32_t low = 0u;
          for (int k = 0; k < 4; ++k) {
            const int nib = hex_nibble(s[i + 2u + static_cast<size_t>(k)]);
            if (nib < 0) return false;
            low = (low << 4u) | static_cast<uint32_t>(nib);
          }
          if (low < 0xDC00u || low > 0xDFFFu) return false;
          i += 6;
          cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
          return false;
        }
        if (out) append_utf8_codepoint(*out, cp);
        break;
      }
      default:
        return false;  // invalid escape sequence
    }
  }
  return false;
}

// Skips any valid JSON value (object, array, string, number, true, false, null).
[[nodiscard]] inline bool skip_json_value(std::string_view s, size_t& i, int depth = 0) {
  if (depth > 64) return false;
  skip_json_ws(s, i);
  if (i >= s.size()) return false;
  const char c = s[i];
  if (c == '"') {
    return parse_json_string_token(s, i, nullptr);
  }
  if (c == '{' || c == '[') {
    const char close_ch = (c == '{') ? '}' : ']';
    ++i;
    skip_json_ws(s, i);
    if (i < s.size() && s[i] == close_ch) {
      ++i;
      return true;
    }
    while (i < s.size()) {
      if (c == '{') {
        skip_json_ws(s, i);
        if (!parse_json_string_token(s, i, nullptr)) return false;
        skip_json_ws(s, i);
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
      }
      if (!skip_json_value(s, i, depth + 1)) return false;
      skip_json_ws(s, i);
      if (i >= s.size()) return false;
      if (s[i] == close_ch) {
        ++i;
        return true;
      }
      if (s[i] != ',') return false;
      ++i;
    }
    return false;
  }
  if (s.substr(i).starts_with("true")) {
    i += 4;
    return (i == s.size() || is_json_delim(s[i]));
  }
  if (s.substr(i).starts_with("false")) {
    i += 5;
    return (i == s.size() || is_json_delim(s[i]));
  }
  if (s.substr(i).starts_with("null")) {
    i += 4;
    return (i == s.size() || is_json_delim(s[i]));
  }
  // Number token
  const size_t start = i;
  while (i < s.size() && !is_json_delim(s[i])) ++i;
  if (i == start || (i - start) > 64u) return false;
  double dummy = 0.0;
  return strata::common::parse_f64_strict(s.substr(start, i - start), -1e300, 1e300, dummy);
}

}  // namespace strata::glimmer::detail
