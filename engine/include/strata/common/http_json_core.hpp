#pragma once

// engine/include/strata/common/http_json_core.hpp
// Shared strict numeric/header parsing, JSON escaping, HTTP status text, and SSE framing helpers
// extracted from nemochonk_http_server.hpp and nemochonk_serve.hpp (zero atoi / getenv).

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace strata::common {

inline std::string ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    const unsigned char uc = static_cast<unsigned char>(c);
    out.push_back((uc >= 'A' && uc <= 'Z') ? static_cast<char>(uc + ('a' - 'A')) : c);
  }
  return out;
}

inline std::string_view trim_ows(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1U);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1U);
  return sv;
}

inline bool parse_i64_strict(std::string_view s,
                             int64_t min_val,
                             int64_t max_val,
                             int64_t& out) noexcept {
  if (s.empty()) return false;
  // from_chars(base 10) rejects whitespace and leading '+', and
  // requiring full consumption rejects every non-digit after optional '-'.
  int64_t val = 0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val, 10);
  if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || val < min_val || val > max_val) {
    return false;
  }
  out = val;
  return true;
}

inline bool parse_u64_strict(std::string_view s,
                             uint64_t min_val,
                             uint64_t max_val,
                             uint64_t& out) noexcept {
  if (s.empty()) return false;
  uint64_t val = 0U;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val, 10);
  if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || val < min_val || val > max_val) {
    return false;
  }
  out = val;
  return true;
}

inline bool parse_f64_strict(std::string_view s,
                             double min_val,
                             double max_val,
                             double& out) {
  if (s.empty()) return false;
  // Reject leading/trailing whitespace, '+', hex floats, and NaN/Inf tokens.
  const char first = s.front();
  if (!(first == '-' || (first >= '0' && first <= '9'))) return false;
  for (char c : s) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc <= 0x20U || uc == 0x7FU || c == 'x' || c == 'X') return false;
  }
  // Preserve strtod's underflow, locale and rounding behavior. Most API
  // numeric parameters fit in this reusable stack C string.
  char local[128];
  std::string heap;
  const char* buf;
  if (s.size()<sizeof(local)) {
    std::memcpy(local,s.data(),s.size()); local[s.size()]='\0'; buf=local;
  } else { heap.assign(s); buf=heap.c_str(); }
  const int saved_errno = errno;
  errno = 0;
  char* endptr = nullptr;
  const double v = std::strtod(buf, &endptr);
  const int parse_errno = errno;
  errno = saved_errno;
  const bool overflow = (parse_errno == ERANGE && !std::isfinite(v));
  if (overflow || !endptr || endptr != buf + s.size() ||
      !std::isfinite(v) || !(v >= min_val && v <= max_val)) {
    return false;
  }
  out = v;
  return true;
}

inline void append_json_escaped(std::string& out,std::string_view s) {
  size_t start=0;
  for (size_t i=0;i<s.size();++i) {
    const unsigned char c=static_cast<unsigned char>(s[i]);
    // The overwhelmingly common bytes (text, numbers and Japanese UTF8)
    // stay in one span. Only actual escapes append individually.
    const bool line_sep=c==0xE2U && s.size()-i>=3 &&
        static_cast<unsigned char>(s[i+1])==0x80U &&
        (static_cast<unsigned char>(s[i+2])==0xA8U || static_cast<unsigned char>(s[i+2])==0xA9U);
    if (c>=0x20U && c!='"' && c!='\\' && !line_sep) continue;
    if (i>start) out.append(s.data()+start,i-start);
    switch(c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
    default:
      if(line_sep) {
        out += static_cast<unsigned char>(s[i+2])==0xA8U?"\\u2028":"\\u2029";
        i+=2;
      } else {
        static constexpr char kHex[]="0123456789abcdef";
        char escape[6]={'\\','u','0','0',kHex[c>>4],kHex[c&15]};
        out.append(escape,6);
      }
    }
    start=i+1;
  }
  if(start<s.size()) out.append(s.data()+start,s.size()-start);
}

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size()+(s.size()/4U)+8U);
  append_json_escaped(out,s);
  return out;
}

inline std::string json_string(std::string_view s) {
  std::string out;
  out.reserve(s.size()+2U);
  out.push_back('"');
  append_json_escaped(out,s);
  out.push_back('"');
  return out;
}

inline bool has_valid_header_token(std::string_view sv) noexcept {
  if (sv.empty()) return false;
  // RFC 9110 Section 5.6.2 tchar.
  for (char ch : sv) {
    const unsigned char c = static_cast<unsigned char>(ch);
    const bool is_alpha = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    const bool is_digit = (c >= '0' && c <= '9');
    if (is_alpha || is_digit) continue;
    switch (ch) {
      case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
      case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
        break;
      default:
        return false;
    }
  }
  return true;
}

inline bool has_disallowed_control_chars(std::string_view sv) noexcept {
  for (char ch : sv) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if ((c < 0x20U && c != '\t') || c == 0x7FU) return true;
  }
  return false;
}

inline std::string_view http_status_text(int code) noexcept {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Error";
  }
}

inline std::string format_sse_data_frame(std::string_view json_payload) {
  std::string out;
  out.reserve(json_payload.size() + 8U);
  out += "data: ";
  size_t start=0;
  for(size_t i=0;i<json_payload.size();++i) {
    const char c=json_payload[i];
    if(c!='\r' && c!='\n') continue;
    if(i>start) out.append(json_payload.data()+start,i-start);
    if(c=='\r' && i+1<json_payload.size() && json_payload[i+1]=='\n') ++i;
    out += "\ndata: ";
    start=i+1;
  }
  if(start<json_payload.size()) out.append(json_payload.data()+start,json_payload.size()-start);
  out += "\n\n";
  return out;
}

}  // namespace strata::common
