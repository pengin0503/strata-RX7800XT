#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — OpenAI-Compatible SSE & Stop-Sequence Utilities
// Pure C++20 header-only helpers (zero HIP / external dependencies, CPU-testable).
//
// Provides:
//   1. Top-level JSON helpers + OpenAI `stop` parser (string or string[<=4])
//      and `stream_options.include_usage` parser.
//   2. StreamingStopMatcher: incremental stop-string matcher that holds back at
//      most (max_stop_len - 1) trailing bytes on ASCII (plus any incomplete
//      trailing UTF-8 codepoint sequence) so stop tokens never leak into SSE
//      deltas.
//   3. StreamMetrics + OpenAI SSE final-chunk formatter emitting `timings`
//      (always) and `usage` (when `include_usage` is requested).
// ============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if !defined(_WIN32)
#include <cerrno>
#include <sys/socket.h>
#endif

namespace strata::glimmer::serve_sse {

inline double finite_or_zero(double v) noexcept {
  return std::isfinite(v) ? v : 0.0;
}

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0x10FFFFU) {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

// Replaces invalid or truncated UTF-8 byte sequences with U+FFFD (EF BF BD).
inline std::string utf8_sanitize(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0U;
  while (i < s.size()) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      out.push_back(static_cast<char>(c0));
      ++i;
      continue;
    }
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 2U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      if ((c1 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 2U);
        i += 2U;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 3U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2U]);
      const bool valid_lead = (c0 != 0xE0U || c1 >= 0xA0U) && (c0 != 0xEDU || c1 < 0xA0U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 3U);
        i += 3U;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 4U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2U]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3U]);
      const bool valid_lead = (c0 != 0xF0U || c1 >= 0x90U) && (c0 != 0xF4U || c1 < 0x90U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
          (c3 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 4U);
        i += 4U;
        continue;
      }
    }
    out += "\xEF\xBF\xBD";
    ++i;
  }
  return out;
}

// Single-pass JSON string escaping directly into `out`. Valid and malformed
// UTF-8 produce exactly the same bytes as utf8_sanitize() followed by escaping.
// Default-OFF callers opt in via STRATA_KFD_FAST_SSE=1 to skip the temporary
// string that json_escape() returns.
inline void append_json_escaped(std::string& out, std::string_view s) {
  out.reserve(out.size() + s.size() + 16U);
  size_t i = 0U;
  while (i < s.size()) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      switch (c0) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c0 < 0x20U) {
            static constexpr char kHex[] = "0123456789abcdef";
            out += "\\u00";
            out.push_back(kHex[(c0 >> 4U) & 0x0FU]);
            out.push_back(kHex[c0 & 0x0FU]);
          } else {
            out.push_back(static_cast<char>(c0));
          }
          break;
      }
      ++i;
      continue;
    }
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 2U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      if ((c1 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 2U);
        i += 2U;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 3U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2U]);
      const bool valid_lead = (c0 != 0xE0U || c1 >= 0xA0U) && (c0 != 0xEDU || c1 < 0xA0U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 3U);
        i += 3U;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 4U <= s.size()) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2U]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3U]);
      const bool valid_lead = (c0 != 0xF0U || c1 >= 0x90U) && (c0 != 0xF4U || c1 < 0x90U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
          (c3 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 4U);
        i += 4U;
        continue;
      }
    }
    out += "\xEF\xBF\xBD";
    ++i;
  }
}

#if defined(__SSE2__)
// One bit per byte: set for controls (<0x20), high bytes (>=0x80), quote or backslash.
[[nodiscard, gnu::always_inline]] inline unsigned json_unsafe_ascii_mask16(
    const char* p) noexcept {
  const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  const __m128i lt20 = _mm_cmplt_epi8(v, _mm_set1_epi8(0x20));
  const __m128i quote = _mm_cmpeq_epi8(v, _mm_set1_epi8('"'));
  const __m128i slash = _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'));
  return static_cast<unsigned>(_mm_movemask_epi8(_mm_or_si128(lt20, _mm_or_si128(quote, slash))));
}
#endif

// Same bytes as append_json_escaped(), but scans whole safe ASCII runs with
// SIMD and appends them in one call instead of pushing per byte. Selected only
// by the default-OFF STRATA_KFD_FAST_SSE=1 opt-in.
inline void append_json_escaped_fast(std::string& out, std::string_view s) {
  out.reserve(out.size() + s.size() + 16U);
  const char* const data = s.data();
  const size_t n = s.size();
  size_t i = 0U;
  while (i < n) {
    const size_t run = i;
#if defined(__SSE2__)
    while (i + 16U <= n) {
      const unsigned unsafe = json_unsafe_ascii_mask16(data + i);
      if (unsafe == 0U) {
        i += 16U;
        continue;
      }
      i += static_cast<size_t>(std::countr_zero(unsafe));
      break;
    }
#endif
    while (i < n) {
      const unsigned char c = static_cast<unsigned char>(data[i]);
      if (c >= 0x20U && c < 0x80U && c != '"' && c != '\\') {
        ++i;
        continue;
      }
      break;
    }
    if (i > run) out.append(data + run, i - run);
    if (i >= n) break;
    const unsigned char c0 = static_cast<unsigned char>(data[i]);
    if (c0 < 0x80U) {
      switch (c0) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c0 >> 4U) & 0x0FU]);
          out.push_back(kHex[c0 & 0x0FU]);
          break;
        }
      }
      ++i;
      continue;
    }
    const size_t remain = n - i;
    if (c0 >= 0xC2U && c0 <= 0xDFU && remain >= 2U) {
      const unsigned char c1 = static_cast<unsigned char>(data[i + 1U]);
      if ((c1 & 0xC0U) == 0x80U) {
        out.append(data + i, 2U);
        i += 2U;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && remain >= 3U) {
      const unsigned char c1 = static_cast<unsigned char>(data[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(data[i + 2U]);
      const bool valid_lead = (c0 != 0xE0U || c1 >= 0xA0U) && (c0 != 0xEDU || c1 < 0xA0U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U) {
        out.append(data + i, 3U);
        i += 3U;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && remain >= 4U) {
      const unsigned char c1 = static_cast<unsigned char>(data[i + 1U]);
      const unsigned char c2 = static_cast<unsigned char>(data[i + 2U]);
      const unsigned char c3 = static_cast<unsigned char>(data[i + 3U]);
      const bool valid_lead = (c0 != 0xF0U || c1 >= 0x90U) && (c0 != 0xF4U || c1 < 0x90U);
      if (valid_lead && (c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
          (c3 & 0xC0U) == 0x80U) {
        out.append(data + i, 4U);
        i += 4U;
        continue;
      }
    }
    out += "\xEF\xBF\xBD";
    ++i;
  }
}

inline std::string json_escape(std::string_view s) {
  std::string out;
  append_json_escaped(out, s);
  return out;
}

inline bool is_json_ws(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool match_json_literal(
    std::string_view s, size_t pos, std::string_view lit) noexcept {
  if (pos > s.size() || s.size() - pos < lit.size()) return false;
  if (s.compare(pos, lit.size(), lit) != 0) return false;
  const size_t end = pos + lit.size();
  return end == s.size() || is_json_ws(s[end]) ||
         s[end] == ',' || s[end] == '}' || s[end] == ']';
}

inline bool parse_hex4(std::string_view src, size_t& pos, uint32_t& out) noexcept {
  if (pos > src.size() || src.size() - pos < 4U) return false;
  uint32_t val = 0U;
  for (int k = 0; k < 4; ++k) {
    const char h = src[pos++];
    val <<= 4U;
    if (h >= '0' && h <= '9') val |= static_cast<uint32_t>(h - '0');
    else if (h >= 'a' && h <= 'f') val |= static_cast<uint32_t>(10 + h - 'a');
    else if (h >= 'A' && h <= 'F') val |= static_cast<uint32_t>(10 + h - 'A');
    else return false;
  }
  out = val;
  return true;
}

inline bool parse_json_string(std::string_view src, size_t& pos, std::string& out) {
  if (pos >= src.size() || src[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < src.size()) {
    const char c = src[pos++];
    if (c == '"') return true;
    if (c == '\\') {
      if (pos >= src.size()) return false;
      const char e = src[pos++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'u': {
          uint32_t cp = 0U;
          if (!parse_hex4(src, pos, cp)) return false;
          if (cp >= 0xD800U && cp <= 0xDBFFU) {
            // High surrogate must be followed by \uXXXX low surrogate.
            if (pos + 2U > src.size() || src[pos] != '\\' || src[pos + 1U] != 'u') {
              return false;
            }
            pos += 2U;
            uint32_t lo = 0U;
            if (!parse_hex4(src, pos, lo) || lo < 0xDC00U || lo > 0xDFFFU) {
              return false;
            }
            cp = 0x10000U + (((cp - 0xD800U) << 10U) | (lo - 0xDC00U));
          } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
            // Reject lone low surrogate.
            return false;
          }
          append_utf8_codepoint(out, cp);
          break;
        }
        default:
          return false;
      }
    } else {
      if (static_cast<unsigned char>(c) < 0x20U) return false;
      out.push_back(c);
    }
  }
  return false;
}

// Finds the value start offset for a key at depth 1 inside a JSON object.
// Ignores keys nested inside sub-objects, arrays, or string literals.
inline size_t find_top_level_key(std::string_view json, std::string_view key) {
  int obj_depth = 0;
  int arr_depth = 0;
  size_t i = 0;
  std::string parsed_key;
  while (i < json.size()) {
    const char c = json[i];
    if (c == '"') {
      if (obj_depth == 1 && arr_depth == 0) {
        size_t pos = i;
        if (!parse_json_string(json, pos, parsed_key)) return std::string_view::npos;
        while (pos < json.size() && is_json_ws(json[pos])) ++pos;
        if (pos < json.size() && json[pos] == ':') {
          ++pos;
          while (pos < json.size() && is_json_ws(json[pos])) ++pos;
          if (parsed_key == key) return pos;
          i = pos;
          continue;
        }
        i = pos;
        continue;
      }
      // Skip string literal at any other depth
      ++i;
      while (i < json.size()) {
        if (json[i] == '\\') {
          i = (i + 1U < json.size()) ? (i + 2U) : json.size();
          continue;
        }
        if (json[i] == '"') {
          ++i;
          break;
        }
        ++i;
      }
      continue;
    }
    if (c == '{') ++obj_depth;
    else if (c == '}') --obj_depth;
    else if (c == '[') ++arr_depth;
    else if (c == ']') --arr_depth;
    ++i;
  }
  return std::string_view::npos;
}

struct StopSequenceConfig {
  static constexpr size_t kMaxStopStrings = 4U;
  std::vector<std::string> sequences;

  [[nodiscard]] bool empty() const noexcept { return sequences.empty(); }
};

// Parses OpenAI `"stop": "..."` or `"stop": ["...", "..."]` (up to 4 unique strings).
// Absent or `null` leaves `out.sequences` empty and returns true.
inline bool parse_stop_sequences_at(std::string_view json_body, size_t p, StopSequenceConfig& out) {
  out.sequences.clear();
  if (p == std::string_view::npos) return true;
  if (p >= json_body.size()) return false;

  if (match_json_literal(json_body, p, "null")) return true;

  if (json_body[p] == '"') {
    std::string s;
    if (!parse_json_string(json_body, p, s)) return false;
    if (!s.empty()) out.sequences.push_back(std::move(s));
    return true;
  }

  if (json_body[p] == '[') {
    ++p;
    constexpr size_t kMaxStopArrayElements = 64U;
    size_t elem_count = 0U;
    while (p < json_body.size()) {
      while (p < json_body.size() && is_json_ws(json_body[p])) ++p;
      if (p >= json_body.size()) return false;
      if (json_body[p] == ']') return true;
      if (elem_count >= kMaxStopArrayElements) return false;
      if (json_body[p] != '"') return false;
      ++elem_count;
      std::string s;
      if (!parse_json_string(json_body, p, s)) return false;
      if (!s.empty() &&
          std::find(out.sequences.begin(), out.sequences.end(), s) == out.sequences.end()) {
        if (out.sequences.size() >= StopSequenceConfig::kMaxStopStrings) {
          return false;  // Reject >4 unique stop strings (matches OpenAI 400).
        }
        out.sequences.push_back(std::move(s));
      }
      while (p < json_body.size() && is_json_ws(json_body[p])) ++p;
      if (p >= json_body.size()) return false;
      if (json_body[p] == ',') {
        ++p;
        continue;
      }
      if (json_body[p] == ']') return true;
      return false;
    }
    return false;
  }

  return false;
}

inline bool parse_openai_stop_sequences(std::string_view body, StopSequenceConfig& out) {
  return parse_stop_sequences_at(body, find_top_level_key(body, "stop"), out);
}

// Parses OpenAI `"stream_options": {"include_usage": true|false}`.
inline bool parse_include_usage_at(std::string_view json_body, size_t p) {
  if (p == std::string_view::npos || p >= json_body.size() || json_body[p] != '{') {
    return false;
  }
  const size_t obj_start = p;
  int depth = 0;
  bool in_str = false;
  for (; p < json_body.size(); ++p) {
    const char c = json_body[p];
    if (in_str) {
      if (c == '\\') ++p;
      else if (c == '"') in_str = false;
    } else {
      if (c == '"') in_str = true;
      else if (c == '{') ++depth;
      else if (c == '}') {
        --depth;
        if (depth == 0) break;
      }
    }
  }
  if (p >= json_body.size()) return false;
  const std::string_view sub = json_body.substr(obj_start, p - obj_start + 1U);
  const size_t up = find_top_level_key(sub, "include_usage");
  if (up == std::string_view::npos) return false;
  return match_json_literal(sub, up, "true");
}

inline bool parse_openai_include_usage(std::string_view body) {
  return parse_include_usage_at(body, find_top_level_key(body, "stream_options"));
}

// Returns the largest prefix length of `s` that does not end mid-UTF-8 codepoint.
inline size_t utf8_safe_prefix_len(std::string_view s) noexcept {
  size_t safe_end = s.size();
  size_t scan = s.size();
  size_t trail = 0U;
  while (trail < 4U && scan > 0U) {
    const unsigned char c = static_cast<unsigned char>(s[scan - 1U]);
    if ((c & 0x80U) == 0U) break;  // ASCII byte
    if ((c & 0xC0U) == 0xC0U) {    // Potential UTF-8 leading byte
      size_t need = 0U;
      if (c >= 0xC2U && c <= 0xDFU) need = 2U;
      else if (c >= 0xE0U && c <= 0xEFU) need = 3U;
      else if (c >= 0xF0U && c <= 0xF4U) need = 4U;
      else break;  // Invalid lead byte (0xC0, 0xC1, 0xF5-0xFF); do not hold back
      if (trail + 1U < need) safe_end = scan - 1U;
      break;
    }
    ++trail;
    --scan;
  }
  return safe_end;
}

// Incremental stop-string matcher buffering at most (max_stop_len - 1) trailing
// bytes (plus any incomplete UTF-8 lead/continuation tail) so stop strings never
// leak into streamed SSE deltas.
class StreamingStopMatcher {
  // Track each stop's longest prefix at the current stream position. KMP
  // fallback handles overlapping prefixes without rescanning held text.
  struct Pattern {
    std::string text;
    std::vector<size_t> fallback;
    size_t matched = 0;

    explicit Pattern(const std::string& s) : text(s), fallback(s.size()) {
      for (size_t i = 1, j = 0; i < text.size(); ++i) {
        while (j && text[i] != text[j]) j = fallback[j - 1];
        if (text[i] == text[j]) ++j;
        fallback[i] = j;
      }
    }

    size_t advance(std::string_view delta, size_t offset) noexcept {
      for (char ch : delta) {
        ++offset;
        while (matched && text[matched] != ch) matched = fallback[matched - 1];
        if (text[matched] == ch && ++matched == text.size()) return offset - matched;
      }
      return std::string::npos;
    }
  };

 public:
  struct StepResult {
    std::string emit;
    bool stopped = false;
    std::string matched_stop;
  };

  explicit StreamingStopMatcher(const StopSequenceConfig& cfg = {}, bool fast_no_stop = false)
      : fast_no_stop_(fast_no_stop) {
    stops_.reserve(std::min(cfg.sequences.size(), StopSequenceConfig::kMaxStopStrings));
    for (const auto& s : cfg.sequences) {
      if (s.empty()) continue;
      if (std::any_of(stops_.begin(), stops_.end(), [&](const auto& p) { return p.text == s; })) continue;
      if (stops_.size() >= StopSequenceConfig::kMaxStopStrings) break;
      stops_.emplace_back(s);
      max_len_ = std::max(max_len_, s.size());
    }
  }

  [[nodiscard]] size_t max_holdback() const noexcept {
    return (max_len_ > 1U) ? (max_len_ - 1U) : 0U;
  }

  [[nodiscard]] bool stopped() const noexcept { return stopped_; }
  [[nodiscard]] const std::string& matched_stop() const noexcept { return matched_stop_; }
  [[nodiscard]] size_t buffered_bytes() const noexcept { return pending_.size(); }

  // Reuses caller storage in `res` so per-token emission does not reconstruct
  // and reallocate its strings.
  void push_into(std::string_view delta, StepResult& res) {
    res.emit.clear();
    res.stopped = stopped_;
    res.matched_stop.clear();
    if (stopped_) {
      res.matched_stop = matched_stop_;
      return;
    }
    // Default-OFF opt-in: with no configured stop strings and no pending
    // UTF-8 tail, emit the safe prefix straight from `delta` instead of
    // append -> substr -> erase through the holdback buffer.
    if (fast_no_stop_ && stops_.empty() && pending_.empty()) {
      const size_t safe_end = utf8_safe_prefix_len(delta);
      if (safe_end > 0U) res.emit.assign(delta.data(), safe_end);
      if (safe_end < delta.size()) {
        pending_.assign(delta.data() + safe_end, delta.size() - safe_end);
      }
      return;
    }

    const size_t offset = pending_.size();
    pending_.append(delta);
    size_t hold = 0;

    if (!stops_.empty()) {
      size_t best_pos = std::string::npos;
      size_t best_len = 0U;
      const std::string* best_seq = nullptr;

      for (auto& pattern : stops_) {
        const size_t pos = pattern.advance(delta, offset);
        hold = std::max(hold, pattern.matched);
        const auto& seq = pattern.text;
        if (pos == std::string::npos) continue;
        if (pos < best_pos || (pos == best_pos && seq.size() > best_len)) {
          best_pos = pos;
          best_len = seq.size();
          best_seq = &seq;
        }
      }

      if (best_pos != std::string::npos && best_seq != nullptr) {
        res.emit.assign(pending_.data(), best_pos);
        pending_.clear();
        stopped_ = true;
        matched_stop_ = *best_seq;
        res.stopped = true;
        res.matched_stop = matched_stop_;
        return;
      }
    }

    if (pending_.size() <= hold) return;

    const size_t candidate_end = pending_.size() - hold;
    const size_t safe_end = utf8_safe_prefix_len(
        std::string_view(pending_.data(), candidate_end));
    if (safe_end == 0U) return;

    res.emit.assign(pending_.data(), safe_end);
    pending_.erase(0U, safe_end);
  }

  StepResult push(std::string_view delta) {
    StepResult res;
    push_into(delta, res);
    return res;
  }

  std::string flush() {
    if (stopped_) {
      pending_.clear();
      return {};
    }
    std::string tail = utf8_sanitize(pending_);
    pending_.clear();
    for (auto& pattern : stops_) pattern.matched = 0;
    return tail;
  }

 private:
  std::vector<Pattern> stops_;
  size_t max_len_ = 0U;
  bool fast_no_stop_ = false;
  std::string pending_;
  bool stopped_ = false;
  std::string matched_stop_;
};

// Report the actual prefix of generated IDs consumed by a text sink. A
// stop-string may span several IDs or finish inside a verified block.
struct TokenDelivery {
  size_t consumed{};
  bool keep_going{};
};

template<class Decode, class Emit>
TokenDelivery deliver_token_chunk(std::span<const int32_t> ids, bool check_stop,
                                  StreamingStopMatcher& matcher, Decode decode, Emit emit) {
  if (matcher.stopped()) return {};
  StreamingStopMatcher::StepResult step;
  if (!check_stop) {
    matcher.push_into(decode(ids), step);
    return {ids.size(), (step.emit.empty() || emit(step.emit)) && !step.stopped};
  }
  std::string text;
  size_t consumed=0;
  while (consumed < ids.size() && !matcher.stopped()) {
    matcher.push_into(decode(ids.subspan(consumed,1)), step);
    ++consumed;
    text += step.emit;
  }
  return {consumed, (text.empty() || emit(text)) && !matcher.stopped()};
}

inline std::string_view generation_error_json(std::string_view finish) noexcept {
  if (finish == "context_length_exceeded")
    return R"({"error":{"message":"Prompt exceeds context capacity","code":"context_length_exceeded"}})";
  if (finish == "error")
    return R"({"error":{"message":"Native generation failed","code":"generation_failed"}})";
  return {};
}

struct StreamMetrics {
  size_t prompt_tokens = 0U;
  size_t completion_tokens = 0U;
  size_t cached_tokens = 0U;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double df2_avg_accept = 0.0;

  [[nodiscard]] size_t total_tokens() const noexcept {
    const size_t mx = std::numeric_limits<size_t>::max();
    return (completion_tokens > mx - prompt_tokens) ? mx : (prompt_tokens + completion_tokens);
  }

  [[nodiscard]] double tok_per_s() const noexcept {
    // Prefill produces the first token. Usage includes it, decode time doesn't.
    if (completion_tokens <= 1 || !std::isfinite(decode_ms) || decode_ms <= 0.0) return 0.0;
    return finite_or_zero((static_cast<double>(completion_tokens - 1) * 1000.0) / decode_ms);
  }
};

inline std::string format_timings_json(const StreamMetrics& m) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(2)
      << "{\"cached_tokens\":" << m.cached_tokens
      << ",\"prefill_ms\":" << finite_or_zero(m.prefill_ms)
      << ",\"decode_ms\":" << finite_or_zero(m.decode_ms)
      << ",\"tok_per_s\":" << m.tok_per_s()
      << ",\"df2_avg_accept\":" << finite_or_zero(m.df2_avg_accept)
      << "}";
  return oss.str();
}

inline std::string format_usage_json(const StreamMetrics& m) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << "{\"prompt_tokens\":" << m.prompt_tokens
      << ",\"completion_tokens\":" << m.completion_tokens
      << ",\"total_tokens\":" << m.total_tokens()
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << m.cached_tokens << "}}";
  return oss.str();
}

// Wave s11p51 (RedStrata 21ce403b): SSE prefill keepalive comment frame & interval clamp.
[[nodiscard]] inline constexpr std::string_view format_sse_keepalive() noexcept {
  return ": keepalive\n\n";
}

[[nodiscard]] inline constexpr uint64_t clamp_keepalive_interval_ms(uint64_t raw_ms) noexcept {
  return (raw_ms == 0ULL) ? 1ULL : raw_ms;
}

enum class CompletionKind { Chat, Text };

// Reuse the escaped envelope and storage for every token on one connection.
// A returned view is valid until the next call on this formatter.
class SseChunkFormatter {
 public:
  SseChunkFormatter(std::string_view id, std::string_view model, CompletionKind kind,
                    bool fast_escape = false)
      : chat_(kind == CompletionKind::Chat), fast_escape_(fast_escape) {
    frame_.reserve(id.size() + model.size() + 192);
    frame_ = "data: {\"id\":\"";
    append_escaped(id);
    frame_ += chat_ ? "\",\"object\":\"chat.completion.chunk\"" : "\",\"object\":\"text_completion\"";
    frame_ += ",\"model\":\"";
    append_escaped(model);
    frame_ += "\",\"choices\":[{\"index\":0,";
    prefix_size_ = frame_.size();
  }

  [[nodiscard]] std::string_view delta(std::string_view text) & {
    frame_.resize(prefix_size_);
    frame_ += chat_ ? "\"delta\":{\"content\":\"" : "\"text\":\"";
    append_escaped(text);
    frame_ += chat_ ? "\"},\"finish_reason\":null}]}\n\n" : "\",\"finish_reason\":null}]}\n\n";
    return frame_;
  }

  [[nodiscard]] std::string_view finish(std::string_view reason, const StreamMetrics& metrics,
                                        bool include_usage) & {
    frame_.resize(prefix_size_);
    frame_ += chat_ ? "\"delta\":{}" : "\"text\":\"\"";
    frame_ += ",\"finish_reason\":\"";
    append_escaped(reason);
    frame_ += "\"}]";
    if (include_usage) {
      frame_ += ",\"usage\":";
      frame_ += format_usage_json(metrics);
    }
    frame_ += ",\"timings\":";
    frame_ += format_timings_json(metrics);
    frame_ += "}\n\ndata: [DONE]\n\n";
    return frame_;
  }

 private:
  void append_escaped(std::string_view text) {
    if (fast_escape_) append_json_escaped_fast(frame_, text);
    else frame_ += json_escape(text);
  }

  bool chat_;
  bool fast_escape_;
  std::string frame_;
  size_t prefix_size_;
};

inline std::string format_non_stream_completion(
    std::string_view cid,
    std::string_view model,
    std::string_view content,
    std::string_view finish_reason,
    const StreamMetrics& m,
    bool fast_escape = false) {
  if (fast_escape) {
    std::string out;
    out.reserve(cid.size() + model.size() + content.size() + finish_reason.size() + 384U);
    out += "{\"id\":\"";
    append_json_escaped_fast(out, cid);
    out += "\",\"object\":\"chat.completion\",\"model\":\"";
    append_json_escaped_fast(out, model);
    out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
    append_json_escaped_fast(out, content);
    out += "\"},\"finish_reason\":\"";
    append_json_escaped_fast(out, finish_reason);
    out += "\"}]";
    out += ",\"usage\":";
    out += format_usage_json(m);
    out += ",\"timings\":";
    out += format_timings_json(m);
    out += "}";
    return out;
  }
  std::string out;
  out.reserve(cid.size() + model.size() + content.size() + finish_reason.size() + 384U);
  out += "{\"id\":\"";
  out += json_escape(cid);
  out += "\",\"object\":\"chat.completion\",\"model\":\"";
  out += json_escape(model);
  out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
  out += json_escape(content);
  out += "\"},\"finish_reason\":\"";
  out += json_escape(finish_reason);
  out += "\"}]";
  out += ",\"usage\":";
  out += format_usage_json(m);
  out += ",\"timings\":";
  out += format_timings_json(m);
  out += "}";
  return out;
}

#if !defined(_WIN32)
// Wave s11p67: shared EINTR/MSG_NOSIGNAL-safe socket send loop (SSOT for glimmer_e2e_runner).
inline bool send_all(int fd, std::string_view data) noexcept {
  size_t sent = 0U;
  while (sent < data.size()) {
    const int flags =
#ifdef MSG_NOSIGNAL
        MSG_NOSIGNAL
#else
        0
#endif
        ;
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}
#endif

}  // namespace strata::glimmer::serve_sse
