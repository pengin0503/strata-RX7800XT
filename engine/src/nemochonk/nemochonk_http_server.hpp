#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// Strata Desktop Worker HTTP/1.1 Server Constants & Public Types
inline constexpr std::string_view kHttpDefaultHost = "127.0.0.1";
inline constexpr uint16_t kHttpDefaultPort = 8080;
inline constexpr std::string_view kHttpDefaultArch = "nemochonk_95b";
inline constexpr size_t kHttpMaxRequestBodyBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB hard cap
inline constexpr size_t kHttpMaxHeaderBytes = 64ULL * 1024ULL;               // 64 KiB header cap
inline constexpr size_t kHttpMaxHeaderCount = 128U;

struct HttpToolCall {
  uint32_t index = 0;
  std::string id;
  std::string type = "function";
  std::string name;
  std::string arguments;
};

struct HttpChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::string tool_call_id;
  std::string name;
};

struct HttpCountTokensRequest {
  std::string model;
  std::string system;
  std::vector<HttpChatMessage> messages;
};

struct HttpChatRequest {
  std::string model = std::string(kModelName);
  std::vector<HttpChatMessage> messages;
  SamplingConfig sampling{};
  bool stream = false;
  uint32_t mtp_max = 2;
  bool has_tools = false;
  std::string raw_body;
};

struct HttpChatResult {
  std::string reasoning_content;
  std::string content;
  std::vector<HttpToolCall> tool_calls;
  std::string finish_reason = "stop";
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;
};

struct HttpStreamDelta {
  std::string reasoning_content;
  std::string content;
  std::vector<HttpToolCall> tool_calls;
  std::optional<std::string> finish_reason;
};

using HttpTokenCounterFn = std::function<uint64_t(const HttpCountTokensRequest&)>;
using HttpChatCompletionFn = std::function<HttpChatResult(const HttpChatRequest&)>;
using HttpChatStreamEmitFn = std::function<bool(const HttpStreamDelta&)>;
using HttpChatStreamFn = std::function<void(const HttpChatRequest&, const HttpChatStreamEmitFn&)>;

struct HttpServerConfig {
  std::string host = std::string(kHttpDefaultHost);
  uint16_t port = kHttpDefaultPort; // 0 = ephemeral OS-assigned port
  std::string model = std::string(kModelName);
  std::string arch = std::string(kHttpDefaultArch);
  bool ready = true;
  bool zero_ssd_feasible = true;
  uint64_t vram_mib = 14800ULL;
  uint64_t ram_mib = 28672ULL;
  uint32_t max_context = 131072U;
  uint32_t mtp_max = 2U;
  SamplingConfig default_sampling{};
  size_t max_body_bytes = kHttpMaxRequestBodyBytes;
  int poll_timeout_ms = 50;
  int client_io_timeout_ms = 5000;
  size_t max_concurrent_connections = 32U;
};

struct HttpServerCallbacks {
  HttpTokenCounterFn count_tokens;
  HttpChatCompletionFn chat_completion;
  HttpChatStreamFn chat_stream;
};

// Internal Strict Parsing, Mini-JSON & Formatting Helpers (Zero atoi / getenv)
namespace http_detail {

inline constexpr size_t kMaxJsonDepth = 64U;

inline std::string ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}

inline std::string_view trim_ows(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return sv;
}

inline bool parse_u64_strict(std::string_view s, uint64_t min_val, uint64_t max_val, uint64_t& out) noexcept {
  if (s.empty()) return false;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
  }
  uint64_t val = 0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val, 10);
  if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || val < min_val || val > max_val) return false;
  out = val;
  return true;
}

inline bool parse_f64_strict(std::string_view s, double min_val, double max_val, double& out) {
  if (s.empty()) return false;
  const char first = s.front();
  if (!(first == '-' || (first >= '0' && first <= '9'))) return false;
  for (char c : s) {
    if (std::isspace(static_cast<unsigned char>(c)) || c == 'x' || c == 'X') return false;
  }
  std::string buf(s);
  errno = 0;
  char* endptr = nullptr;
  const double v = std::strtod(buf.c_str(), &endptr);
  if (errno == ERANGE || !endptr || endptr != buf.c_str() + buf.size() || !std::isfinite(v) || v < min_val || v > max_val) {
    return false;
  }
  out = v;
  return true;
}

inline bool parse_reasoning_effort(std::string_view s, ReasoningEffort& out) {
  const std::string low = ascii_lower(s);
  if (low == "low") { out = ReasoningEffort::Low; return true; }
  if (low == "high") { out = ReasoningEffort::High; return true; }
  if (low == "max") { out = ReasoningEffort::Max; return true; }
  return false;
}

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8U);
  for (char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c >> 4U) & 0x0FU]);
          out.push_back(kHex[c & 0x0FU]);
        } else {
          out.push_back(ch);
        }
        break;
    }
  }
  return out;
}

inline std::string json_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2U);
  out.push_back('"');
  out += json_escape(s);
  out.push_back('"');
  return out;
}

inline int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
  if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a') + 10;
  if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A') + 10;
  return -1;
}

inline void append_utf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | ((cp >> 12U) & 0x0FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0x10FFFFU) {
    out.push_back(static_cast<char>(0xF0U | ((cp >> 18U) & 0x07U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.append("\xEF\xBF\xBD", 3);
  }
}

struct JsonValue {
  enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool bool_val = false;
  std::string str_val;
  std::string raw_number;
  std::vector<JsonValue> arr_val;
  std::unordered_map<std::string, JsonValue> obj_val;

  const JsonValue* find(const std::string& key) const {
    if (kind != Kind::Object) return nullptr;
    const auto it = obj_val.find(key);
    return (it == obj_val.end()) ? nullptr : &it->second;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view input) : input_(input) {}

  bool parse(JsonValue& out, std::string* err = nullptr) {
    skip_ws();
    if (!parse_value(out, 0U, err)) return false;
    skip_ws();
    return (pos_ == input_.size()) ? true : fail(err, "trailing characters after JSON value");
  }

 private:
  static bool fail(std::string* err, std::string_view msg) {
    if (err && err->empty()) *err = std::string(msg);
    return false;
  }

  void skip_ws() noexcept {
    while (pos_ < input_.size() &&
           (input_[pos_] == ' ' || input_[pos_] == '\t' || input_[pos_] == '\r' || input_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool parse_value(JsonValue& out, size_t depth, std::string* err) {
    if (depth > kMaxJsonDepth) return fail(err, "JSON nesting depth exceeded");
    skip_ws();
    if (pos_ >= input_.size()) return fail(err, "unexpected end of JSON input");
    const char c = input_[pos_];
    if (c == '{') return parse_object(out, depth + 1U, err);
    if (c == '[') return parse_array(out, depth + 1U, err);
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_string(out.str_val, err);
    }
    if (c == 't') return parse_literal("true", JsonValue::Kind::Bool, true, out, err);
    if (c == 'f') return parse_literal("false", JsonValue::Kind::Bool, false, out, err);
    if (c == 'n') return parse_literal("null", JsonValue::Kind::Null, false, out, err);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
    return fail(err, "unexpected token in JSON");
  }

  bool parse_literal(std::string_view lit, JsonValue::Kind kind, bool bval, JsonValue& out, std::string* err) {
    if (pos_ + lit.size() > input_.size() || input_.substr(pos_, lit.size()) != lit) {
      return fail(err, "invalid JSON literal");
    }
    pos_ += lit.size();
    out = JsonValue{};
    out.kind = kind;
    out.bool_val = bval;
    return true;
  }

  bool parse_number(JsonValue& out, std::string* err) {
    const size_t start = pos_;
    auto eat_digits = [&]() {
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
    };
    if (pos_ < input_.size() && input_[pos_] == '-') ++pos_;
    if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') return fail(err, "invalid JSON number");
    if (input_[pos_] == '0') ++pos_;
    else eat_digits();
    if (pos_ < input_.size() && input_[pos_] == '.') {
      ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') return fail(err, "invalid JSON fractional number");
      eat_digits();
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') return fail(err, "invalid JSON exponent");
      eat_digits();
    }
    out = JsonValue{};
    out.kind = JsonValue::Kind::Number;
    out.raw_number = std::string(input_.substr(start, pos_ - start));
    return true;
  }

  bool parse_hex4(uint32_t& out, std::string* err) {
    if (pos_ + 4U > input_.size()) return fail(err, "truncated unicode escape in JSON string");
    uint32_t val = 0;
    for (size_t i = 0; i < 4U; ++i) {
      const int nib = hex_nibble(input_[pos_ + i]);
      if (nib < 0) return fail(err, "invalid hex digit in JSON unicode escape");
      val = (val << 4U) | static_cast<uint32_t>(nib);
    }
    pos_ += 4U;
    out = val;
    return true;
  }

  bool parse_string(std::string& out, std::string* err) {
    if (pos_ >= input_.size() || input_[pos_] != '"') return fail(err, "expected opening quote for JSON string");
    ++pos_;
    out.clear();
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= input_.size()) return fail(err, "unterminated escape in JSON string");
        switch (input_[pos_++]) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp, err)) return false;
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
              if (pos_ + 2U <= input_.size() && input_[pos_] == '\\' && input_[pos_ + 1U] == 'u') {
                pos_ += 2U;
                uint32_t low = 0;
                if (!parse_hex4(low, err)) return false;
                if (low >= 0xDC00U && low <= 0xDFFFU) {
                  cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                } else {
                  append_utf8(0xFFFDU, out);
                  cp = (low >= 0xD800U && low <= 0xDFFFU) ? 0xFFFDU : low;
                }
              } else {
                cp = 0xFFFDU;
              }
            } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
              cp = 0xFFFDU;
            }
            append_utf8(cp, out);
            break;
          }
          default: return fail(err, "invalid escape sequence in JSON string");
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20U) return fail(err, "unescaped control character in JSON string");
        out.push_back(c);
      }
    }
    return fail(err, "unterminated JSON string");
  }

  bool parse_array(JsonValue& out, size_t depth, std::string* err) {
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < input_.size() && input_[pos_] == ']') { ++pos_; return true; }
    while (pos_ < input_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth, err)) return false;
      out.arr_val.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= input_.size()) return fail(err, "unterminated JSON array");
      if (input_[pos_] == ']') { ++pos_; return true; }
      if (input_[pos_] != ',') return fail(err, "expected ',' or ']' in JSON array");
      ++pos_;
    }
    return fail(err, "unterminated JSON array");
  }

  bool parse_object(JsonValue& out, size_t depth, std::string* err) {
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < input_.size() && input_[pos_] == '}') { ++pos_; return true; }
    while (pos_ < input_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= input_.size() || input_[pos_] != ':') return fail(err, "expected ':' after JSON object key");
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth, err)) return false;
      out.obj_val.insert_or_assign(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= input_.size()) return fail(err, "unterminated JSON object");
      if (input_[pos_] == '}') { ++pos_; return true; }
      if (input_[pos_] != ',') return fail(err, "expected ',' or '}' in JSON object");
      ++pos_;
    }
    return fail(err, "unterminated JSON object");
  }

  std::string_view input_;
  size_t pos_ = 0;
};

inline bool extract_text_content(const JsonValue& v, std::string& out, bool allow_null) {
  if (v.kind == JsonValue::Kind::String) { out = v.str_val; return true; }
  if (v.kind == JsonValue::Kind::Null && allow_null) { out.clear(); return true; }
  if (v.kind == JsonValue::Kind::Array) {
    out.clear();
    for (const auto& block : v.arr_val) {
      if (block.kind == JsonValue::Kind::String) {
        out += block.str_val;
      } else if (block.kind == JsonValue::Kind::Object) {
        if (const auto* txt = block.find("text"); txt && txt->kind == JsonValue::Kind::String) out += txt->str_val;
      }
    }
    return true;
  }
  return false;
}

inline bool has_valid_header_token(std::string_view sv) noexcept {
  if (sv.empty()) return false;
  for (char ch : sv) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c <= 0x20U || c >= 0x7FU || c == ':') return false;
  }
  return true;
}

inline bool has_disallowed_control_chars(std::string_view sv) noexcept {
  for (char ch : sv) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '\0' || (c < 0x20U && c != '\t') || c == 0x7FU) return true;
  }
  return false;
}

inline std::string status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Error";
  }
}

struct ParsedHeaders {
  bool ok = false;
  int status_code = 400;
  std::string error;
  std::string method;
  std::string path;
  std::string query;
  std::string version;
  std::unordered_map<std::string, std::string> headers;
  bool has_content_length = false;
  uint64_t content_length = 0;
};

inline ParsedHeaders parse_headers(std::string_view header_block, size_t max_body_bytes) {
  ParsedHeaders res{};
  auto fail = [&](int code, std::string_view msg) -> ParsedHeaders {
    res.status_code = code;
    res.error = std::string(msg);
    return res;
  };
  if (header_block.empty()) return fail(400, "empty HTTP request");
  if (header_block.find('\0') != std::string_view::npos) return fail(400, "NUL byte rejected in HTTP headers");
  if (header_block.size() > kHttpMaxHeaderBytes) return fail(431, "HTTP header section exceeds 64 KiB limit");

  const size_t first_crlf = header_block.find("\r\n");
  if (first_crlf == std::string_view::npos || first_crlf == 0U) return fail(400, "malformed HTTP request line");

  const std::string_view req_line = header_block.substr(0U, first_crlf);
  if (has_disallowed_control_chars(req_line)) return fail(400, "control character rejected in HTTP request line");

  const size_t sp1 = req_line.find(' ');
  const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1U) : std::string_view::npos;
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
      req_line.find(' ', sp2 + 1U) != std::string_view::npos) {
    return fail(400, "HTTP request line must have METHOD TARGET VERSION");
  }

  const std::string_view method = req_line.substr(0U, sp1);
  const std::string_view target = req_line.substr(sp1 + 1U, sp2 - sp1 - 1U);
  const std::string_view version = req_line.substr(sp2 + 1U);
  if (!has_valid_header_token(method) || target.empty() || target.front() != '/' ||
      (version != "HTTP/1.1" && version != "HTTP/1.0")) {
    return fail(400, "invalid HTTP method, target, or version");
  }

  res.method = std::string(method);
  const size_t qpos = target.find('?');
  res.path = std::string(qpos == std::string_view::npos ? target : target.substr(0U, qpos));
  if (qpos != std::string_view::npos) res.query = std::string(target.substr(qpos + 1U));
  res.version = std::string(version);

  size_t pos = first_crlf + 2U;
  size_t count = 0;
  while (pos < header_block.size()) {
    const size_t next_crlf = header_block.find("\r\n", pos);
    const std::string_view line = (next_crlf == std::string_view::npos)
                                      ? header_block.substr(pos)
                                      : header_block.substr(pos, next_crlf - pos);
    if (line.empty()) break;
    if (++count > kHttpMaxHeaderCount) return fail(431, "HTTP header count exceeds limit");
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos || colon == 0U) return fail(400, "malformed HTTP header line");
    const std::string_view raw_key = line.substr(0U, colon);
    const std::string_view raw_val = trim_ows(line.substr(colon + 1U));
    if (!has_valid_header_token(raw_key) || has_disallowed_control_chars(raw_val)) {
      return fail(400, "invalid characters in HTTP header");
    }
    const std::string key = ascii_lower(raw_key);
    if (key == "transfer-encoding") return fail(400, "transfer-encoding not supported; send explicit Content-Length");
    if (key == "content-length") {
      uint64_t cl = 0;
      if (!parse_u64_strict(raw_val, 0ULL, std::numeric_limits<uint64_t>::max(), cl)) {
        return fail(400, "malformed Content-Length header");
      }
      if (res.has_content_length && res.content_length != cl) {
        return fail(400, "conflicting duplicate Content-Length headers");
      }
      if (cl > static_cast<uint64_t>(max_body_bytes)) return fail(413, "request payload exceeds 4 MiB limit");
      res.has_content_length = true;
      res.content_length = cl;
    }
    res.headers[key] = std::string(raw_val);
    if (next_crlf == std::string_view::npos) break;
    pos = next_crlf + 2U;
  }

  res.ok = true;
  res.status_code = 200;
  return res;
}

inline std::string build_http_response(int code, std::string_view content_type, std::string_view body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "X-Content-Type-Options: nosniff\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  return oss.str();
}

inline std::string build_json_error(int code, std::string_view message) {
  std::ostringstream oss;
  oss << "{\"error\":{\"message\":" << json_string(message)
      << ",\"type\":\"invalid_request_error\",\"code\":" << code << "}}";
  return build_http_response(code, "application/json", oss.str());
}

inline std::string format_tool_calls_json(const std::vector<HttpToolCall>& calls, bool is_delta) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < calls.size(); ++i) {
    if (i > 0U) oss << ",";
    const auto& tc = calls[i];
    oss << "{";
    bool first = true;
    auto comma = [&]() { if (!first) oss << ","; first = false; };
    if (is_delta) { comma(); oss << "\"index\":" << tc.index; }
    if (!tc.id.empty()) { comma(); oss << "\"id\":" << json_string(tc.id); }
    if (!tc.type.empty()) { comma(); oss << "\"type\":" << json_string(tc.type); }
    comma();
    oss << "\"function\":{";
    bool ffirst = true;
    if (!tc.name.empty() || !is_delta) { oss << "\"name\":" << json_string(tc.name); ffirst = false; }
    if (!tc.arguments.empty() || !is_delta) {
      if (!ffirst) oss << ",";
      oss << "\"arguments\":" << json_string(tc.arguments);
    }
    oss << "}}";
  }
  oss << "]";
  return oss.str();
}

inline std::string format_sse_frame(std::string_view json_payload) {
  std::string out;
  out.reserve(json_payload.size() + 8U);
  out += "data: ";
  out.append(json_payload.data(), json_payload.size());
  out += "\n\n";
  return out;
}

inline std::string format_sse_chunk(std::string_view id, int64_t created, std::string_view model,
                                    std::string_view delta_json,
                                    std::optional<std::string_view> finish_reason = std::nullopt) {
  std::ostringstream oss;
  oss << "{\"id\":" << json_string(id)
      << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
      << ",\"model\":" << json_string(model)
      << ",\"choices\":[{\"index\":0,\"delta\":" << delta_json
      << ",\"finish_reason\":" << (finish_reason ? json_string(*finish_reason) : std::string("null"))
      << "}]}";
  return oss.str();
}

} // namespace http_detail

// NemoChonkHttpServer: Real POSIX TCP HTTP/1.1 Server for Strata Desktop
class NemoChonkHttpServer {
 public:
  explicit NemoChonkHttpServer(HttpServerConfig cfg = HttpServerConfig{},
                               HttpServerCallbacks callbacks = HttpServerCallbacks{})
      : cfg_(std::move(cfg)), callbacks_(std::move(callbacks)) {}

  ~NemoChonkHttpServer() {
    stop();
    join_workers();
    close_listen_fd();
  }

  NemoChonkHttpServer(const NemoChonkHttpServer&) = delete;
  NemoChonkHttpServer& operator=(const NemoChonkHttpServer&) = delete;

  const HttpServerConfig& config() const noexcept { return cfg_; }
  uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
  bool is_listening() const noexcept { return listening_.load(std::memory_order_acquire); }
  bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
  uint64_t active_requests() const noexcept { return active_requests_.load(std::memory_order_acquire); }

  void set_ready(bool ready) noexcept { ready_.store(ready, std::memory_order_release); }
  void stop() noexcept { stop_requested_.store(true, std::memory_order_release); }

#if defined(__unix__) || defined(__APPLE__)
  bool bind_and_listen(std::string* err = nullptr) {
    std::lock_guard<std::mutex> lock(listen_mutex_);
    if (listen_fd_ >= 0) return true;

    ready_.store(cfg_.ready, std::memory_order_release);
    stop_requested_.store(false, std::memory_order_release);

    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    auto fail = [&](std::string msg) {
      if (fd >= 0) ::close(fd);
      if (err) *err = std::move(msg);
      return false;
    };
    if (fd < 0) return fail("socket() failed");

    int opt = 1;
    if (::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) return fail("setsockopt(SO_REUSEADDR) failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    const std::string bind_host = (cfg_.host == "localhost") ? std::string("127.0.0.1") : cfg_.host;
    if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) return fail("invalid IPv4 bind host: " + cfg_.host);
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
      return fail("bind() failed on " + bind_host + ":" + std::to_string(cfg_.port));
    }
    if (::listen(fd, 64) < 0) return fail("listen() failed");

    sockaddr_in actual{};
    socklen_t actual_len = sizeof(actual);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) < 0) return fail("getsockname() failed");

    listen_fd_ = fd;
    bound_port_.store(ntohs(actual.sin_port), std::memory_order_release);
    listening_.store(true, std::memory_order_release);
    return true;
  }

  bool serve(std::string* err = nullptr) {
    if (!bind_and_listen(err)) return false;

    running_.store(true, std::memory_order_release);
    const int srv_fd = listen_fd_;
    const int poll_ms = std::clamp(cfg_.poll_timeout_ms, 5, 1000);

    while (!stop_requested_.load(std::memory_order_acquire)) {
      pollfd pfd{srv_fd, POLLIN, 0};
      const int prc = ::poll(&pfd, 1, poll_ms);
      if (prc < 0) {
        if (errno == EINTR) continue;
        if (err) *err = "poll() failed";
        break;
      }
      if (prc == 0 || (pfd.revents & POLLIN) == 0) continue;

      sockaddr_in cli_addr{};
      socklen_t cli_len = sizeof(cli_addr);
      const int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
      if (cli_fd < 0) {
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK &&
            stop_requested_.load(std::memory_order_acquire)) break;
        continue;
      }

      configure_client_socket(cli_fd);
      reap_finished_workers();
      if (active_connections_.load(std::memory_order_acquire) >= cfg_.max_concurrent_connections) {
        (void)write_all(cli_fd, http_detail::build_json_error(503, "server connection limit reached"));
        ::close(cli_fd);
        continue;
      }

      active_connections_.fetch_add(1U, std::memory_order_acq_rel);
      auto done_flag = std::make_shared<std::atomic<bool>>(false);
      try {
        std::lock_guard<std::mutex> wlock(workers_mutex_);
        workers_.push_back(WorkerSlot{
            std::thread([this, cli_fd, done_flag]() {
              ScopedFd fd_guard(cli_fd);
              ConnectionGuard conn_guard(active_connections_, done_flag);
              try {
                handle_client_connection(cli_fd);
              } catch (...) {
                (void)write_all(cli_fd, http_detail::build_json_error(500, "internal server error"));
              }
            }),
            done_flag});
      } catch (...) {
        ::close(cli_fd);
        active_connections_.fetch_sub(1U, std::memory_order_acq_rel);
      }
    }

    running_.store(false, std::memory_order_release);
    join_workers();
    close_listen_fd();
    return true;
  }
#endif

 private:
  struct ActiveRequestGuard {
    std::atomic<uint64_t>& counter;
    explicit ActiveRequestGuard(std::atomic<uint64_t>& c) noexcept : counter(c) {
      counter.fetch_add(1U, std::memory_order_acq_rel);
    }
    ~ActiveRequestGuard() noexcept { counter.fetch_sub(1U, std::memory_order_acq_rel); }
    ActiveRequestGuard(const ActiveRequestGuard&) = delete;
    ActiveRequestGuard& operator=(const ActiveRequestGuard&) = delete;
  };

#if defined(__unix__) || defined(__APPLE__)
  struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept {
      if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
  };
#endif

  struct ConnectionGuard {
    std::atomic<uint64_t>& counter;
    std::shared_ptr<std::atomic<bool>> done;
    ConnectionGuard(std::atomic<uint64_t>& c, std::shared_ptr<std::atomic<bool>> d) noexcept
        : counter(c), done(std::move(d)) {}
    ~ConnectionGuard() noexcept {
      counter.fetch_sub(1U, std::memory_order_acq_rel);
      if (done) done->store(true, std::memory_order_release);
    }
    ConnectionGuard(const ConnectionGuard&) = delete;
    ConnectionGuard& operator=(const ConnectionGuard&) = delete;
  };

  struct WorkerSlot {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };

  void close_listen_fd() noexcept {
    std::lock_guard<std::mutex> lock(listen_mutex_);
#if defined(__unix__) || defined(__APPLE__)
    if (listen_fd_ >= 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
#endif
    listening_.store(false, std::memory_order_release);
  }

  void reap_finished_workers() {
    std::vector<std::thread> finished;
    {
      std::lock_guard<std::mutex> lock(workers_mutex_);
      auto it = workers_.begin();
      while (it != workers_.end()) {
        if (it->done && it->done->load(std::memory_order_acquire)) {
          finished.push_back(std::move(it->thread));
          it = workers_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (auto& t : finished) {
      if (t.joinable()) t.join();
    }
  }

  void join_workers() {
    std::vector<WorkerSlot> to_join;
    {
      std::lock_guard<std::mutex> lock(workers_mutex_);
      to_join.swap(workers_);
    }
    for (auto& slot : to_join) {
      if (slot.thread.joinable()) slot.thread.join();
    }
  }

#if defined(__unix__) || defined(__APPLE__)
  void configure_client_socket(int fd) const noexcept {
    static const bool sigpipe_ignored = []() noexcept {
      std::signal(SIGPIPE, SIG_IGN);
      return true;
    }();
    (void)sigpipe_ignored;
#if defined(SO_NOSIGPIPE)
    const int no_sigpipe = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
    const int timeout_ms = std::clamp(cfg_.client_io_timeout_ms, 100, 60000);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
  static bool write_all(int fd, std::string_view data) noexcept {
    size_t written = 0U;
    while (written < data.size()) {
#if defined(MSG_NOSIGNAL)
      constexpr int kFlags = MSG_NOSIGNAL;
#else
      constexpr int kFlags = 0;
#endif
      const ssize_t n = ::send(fd, data.data() + written, data.size() - written, kFlags);
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) return false;
      written += static_cast<size_t>(n);
    }
    return true;
  }

  void handle_client_connection(int fd) {
    auto send_err = [&](int code, std::string_view msg) {
      (void)write_all(fd, http_detail::build_json_error(code, msg));
      ::shutdown(fd, SHUT_WR);
    };

    std::string buf;
    buf.reserve(4096U);
    bool headers_parsed = false;
    size_t header_end = 0U;
    http_detail::ParsedHeaders parsed_headers{};
    const int io_timeout_ms = std::clamp(cfg_.client_io_timeout_ms, 100, 60000);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(io_timeout_ms);
    constexpr int kPollSliceMs = 50;
    char chunk[4096];

    while (true) {
      if (stop_requested_.load(std::memory_order_acquire)) return;
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return send_err(408, "request read timed out");
      const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      const int slice_ms = static_cast<int>(std::min<int64_t>(kPollSliceMs, std::max<int64_t>(1, rem_ms)));
      pollfd pfd{fd, POLLIN, 0};
      const int prc = ::poll(&pfd, 1, slice_ms);
      if (prc < 0) {
        if (errno == EINTR) continue;
        return;
      }
      if (prc == 0) continue;

      const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        return;
      }
      if (n == 0) break;

      const size_t nbytes = static_cast<size_t>(n);
      if (std::memchr(chunk, '\0', nbytes) != nullptr) return send_err(400, "NUL byte rejected in HTTP request");
      buf.append(chunk, nbytes);

      if (!headers_parsed) {
        const size_t sep = buf.find("\r\n\r\n");
        if (sep == std::string::npos) {
          if (buf.size() > kHttpMaxHeaderBytes) return send_err(431, "HTTP header section exceeds 64 KiB limit");
          continue;
        }
        header_end = sep + 4U;
        parsed_headers = http_detail::parse_headers(std::string_view(buf.data(), sep), cfg_.max_body_bytes);
        if (!parsed_headers.ok) return send_err(parsed_headers.status_code, parsed_headers.error);
        headers_parsed = true;
      }

      const size_t current_body = buf.size() - header_end;
      if (current_body > cfg_.max_body_bytes) return send_err(413, "request payload exceeds 4 MiB limit");
      const uint64_t expected_body = parsed_headers.has_content_length ? parsed_headers.content_length : 0ULL;
      if (static_cast<uint64_t>(current_body) >= expected_body) break;
    }

    if (!headers_parsed) return send_err(400, "incomplete HTTP request");
    const std::string_view body_view(buf.data() + header_end, buf.size() - header_end);
    if (body_view.size() > cfg_.max_body_bytes) return send_err(413, "request payload exceeds 4 MiB limit");
    if (parsed_headers.has_content_length && static_cast<uint64_t>(body_view.size()) != parsed_headers.content_length) {
      return send_err(400, "HTTP body size does not match Content-Length");
    }
    if (!parsed_headers.has_content_length && !body_view.empty()) {
      return send_err(400, "HTTP request body present without Content-Length");
    }

    dispatch_request(fd, parsed_headers, body_view);
    ::shutdown(fd, SHUT_WR);
  }

  void dispatch_request(int fd, const http_detail::ParsedHeaders& req, std::string_view body) {
    auto require_method = [&](std::string_view expected, std::string_view route) -> bool {
      if (req.method == expected) return true;
      (void)write_all(fd, http_detail::build_json_error(
                              405, std::string("Method Not Allowed: use ") + std::string(expected) + " " + std::string(route)));
      return false;
    };

    if (req.path == "/health") {
      if (require_method("GET", "/health")) {
        (void)write_all(fd, http_detail::build_http_response(200, "application/json", "{\"status\":\"ok\"}"));
      }
    } else if (req.path == "/v1/status") {
      if (require_method("GET", "/v1/status")) (void)write_all(fd, build_status_response());
    } else if (req.path == "/v1/models") {
      if (require_method("GET", "/v1/models")) (void)write_all(fd, build_models_response());
    } else if (req.path == "/v1/messages/count_tokens") {
      if (require_method("POST", "/v1/messages/count_tokens")) (void)write_all(fd, handle_count_tokens(body));
    } else if (req.path == "/v1/chat/completions") {
      if (require_method("POST", "/v1/chat/completions")) handle_chat_completions(fd, body);
    } else {
      (void)write_all(fd, http_detail::build_json_error(404, "Not Found"));
    }
  }
#endif

  std::string build_status_response() const {
    const bool is_ready = ready_.load(std::memory_order_acquire);
    std::ostringstream oss;
    oss << "{\"service\":\"strata\",\"loaded\":" << (is_ready ? "true" : "false")
        << ",\"ready\":" << (is_ready ? "true" : "false")
        << ",\"model\":" << http_detail::json_string(cfg_.model)
        << ",\"arch\":" << http_detail::json_string(cfg_.arch)
        << ",\"zero_ssd_feasible\":" << (cfg_.zero_ssd_feasible ? "true" : "false")
        << ",\"vram_mib\":" << cfg_.vram_mib
        << ",\"ram_mib\":" << cfg_.ram_mib
        << ",\"max_context\":" << cfg_.max_context
        << ",\"context\":{\"native\":" << cfg_.max_context << "}"
        << ",\"mtp_max\":" << cfg_.mtp_max
        << ",\"active_requests\":" << active_requests_.load(std::memory_order_acquire) << "}";
    return http_detail::build_http_response(200, "application/json", oss.str());
  }

  std::string build_models_response() const {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":" << http_detail::json_string(cfg_.model)
        << ",\"object\":\"model\",\"created\":1766016000,\"owned_by\":\"mistralai\",\"arch\":"
        << http_detail::json_string(cfg_.arch) << ",\"max_context\":" << cfg_.max_context << "}]}";
    return http_detail::build_http_response(200, "application/json", oss.str());
  }

  static uint64_t default_count_tokens(const HttpCountTokensRequest& req) noexcept {
    uint64_t chars = static_cast<uint64_t>(req.system.size());
    for (const auto& m : req.messages) {
      chars += static_cast<uint64_t>(m.role.size()) + static_cast<uint64_t>(m.content.size()) + 4ULL;
    }
    return (chars == 0ULL) ? 0ULL : std::max<uint64_t>(1ULL, (chars + 3ULL) / 4ULL);
  }

  static bool parse_json_object(std::string_view body, http_detail::JsonValue& root, std::string& err) {
    if (body.empty()) { err = "request body must be a JSON object"; return false; }
    if (body.find('\0') != std::string_view::npos) { err = "NUL byte rejected in JSON body"; return false; }
    http_detail::MiniJsonParser parser(body);
    if (!parser.parse(root, &err) || root.kind != http_detail::JsonValue::Kind::Object) {
      if (err.empty()) err = "request body must be a JSON object";
      return false;
    }
    return true;
  }

  static bool parse_messages_array(const http_detail::JsonValue& root, std::vector<HttpChatMessage>& out,
                                   bool require_non_empty, bool parse_extra_fields, std::string& err) {
    const auto* msgs = root.find("messages");
    if (!msgs || msgs->kind != http_detail::JsonValue::Kind::Array || (require_non_empty && msgs->arr_val.empty())) {
      err = require_non_empty ? "'messages' must be a non-empty array" : "'messages' must be a JSON array";
      return false;
    }
    out.reserve(msgs->arr_val.size());
    for (const auto& item : msgs->arr_val) {
      if (item.kind != http_detail::JsonValue::Kind::Object) {
        err = "each entry in 'messages' must be an object";
        return false;
      }
      const auto* role = item.find("role");
      if (!role || role->kind != http_detail::JsonValue::Kind::String || role->str_val.empty()) {
        err = "message missing non-empty string 'role'";
        return false;
      }
      HttpChatMessage msg{};
      msg.role = role->str_val;
      if (const auto* content = item.find("content")) {
        if (!http_detail::extract_text_content(*content, msg.content, /*allow_null=*/true)) {
          err = "message 'content' must be a string, null, or block array";
          return false;
        }
      }
      if (parse_extra_fields) {
        if (const auto* rc = item.find("reasoning_content"); rc && rc->kind == http_detail::JsonValue::Kind::String) {
          msg.reasoning_content = rc->str_val;
        }
        if (const auto* tcid = item.find("tool_call_id"); tcid && tcid->kind == http_detail::JsonValue::Kind::String) {
          msg.tool_call_id = tcid->str_val;
        }
        if (const auto* nm = item.find("name"); nm && nm->kind == http_detail::JsonValue::Kind::String) {
          msg.name = nm->str_val;
        }
      }
      out.push_back(std::move(msg));
    }
    return true;
  }

  std::string handle_count_tokens(std::string_view body) const {
    http_detail::JsonValue root;
    std::string perr;
    if (!parse_json_object(body, root, perr)) return http_detail::build_json_error(400, perr);

    HttpCountTokensRequest req{};
    req.model = cfg_.model;
    if (const auto* m = root.find("model"); m && m->kind == http_detail::JsonValue::Kind::String && !m->str_val.empty()) {
      req.model = m->str_val;
    }
    if (const auto* sys = root.find("system")) {
      if (!http_detail::extract_text_content(*sys, req.system, /*allow_null=*/true)) {
        return http_detail::build_json_error(400, "'system' must be a string or content block array");
      }
    }
    if (!parse_messages_array(root, req.messages, /*require_non_empty=*/false, /*parse_extra_fields=*/false, perr)) {
      return http_detail::build_json_error(400, perr);
    }

    const uint64_t count = callbacks_.count_tokens ? callbacks_.count_tokens(req) : default_count_tokens(req);
    return http_detail::build_http_response(200, "application/json", "{\"input_tokens\":" + std::to_string(count) + "}");
  }

  bool parse_chat_request(std::string_view body, HttpChatRequest& out, std::string& err) const {
    http_detail::JsonValue root;
    if (!parse_json_object(body, root, err)) return false;

    out = HttpChatRequest{};
    out.model = cfg_.model;
    out.sampling = cfg_.default_sampling;
    out.mtp_max = std::min<uint32_t>(cfg_.mtp_max, 3U);
    out.raw_body.assign(body.data(), body.size());

    if (const auto* m = root.find("model")) {
      if (m->kind != http_detail::JsonValue::Kind::String || m->str_val.empty()) {
        err = "'model' must be a non-empty string";
        return false;
      }
      out.model = m->str_val;
    }
    if (!parse_messages_array(root, out.messages, /*require_non_empty=*/true, /*parse_extra_fields=*/true, err)) {
      return false;
    }
    if (const auto* st = root.find("stream")) {
      if (st->kind != http_detail::JsonValue::Kind::Bool) { err = "'stream' must be a boolean"; return false; }
      out.stream = st->bool_val;
    }
    if (const auto* re = root.find("reasoning_effort")) {
      if (re->kind != http_detail::JsonValue::Kind::String ||
          !http_detail::parse_reasoning_effort(re->str_val, out.sampling.effort)) {
        err = "'reasoning_effort' must be one of: low, high, max";
        return false;
      }
    }

    auto parse_f32_opt = [&](const char* key, double lo, double hi, float& dst, const char* msg) -> bool {
      if (const auto* n = root.find(key)) {
        double v = 0.0;
        if (n->kind != http_detail::JsonValue::Kind::Number || !http_detail::parse_f64_strict(n->raw_number, lo, hi, v)) {
          err = msg;
          return false;
        }
        dst = static_cast<float>(v);
      }
      return true;
    };
    if (!parse_f32_opt("temperature", 0.0, 2.0, out.sampling.temperature, "'temperature' must be a number in [0.0, 2.0]") ||
        !parse_f32_opt("top_p", 1e-6, 1.0, out.sampling.top_p, "'top_p' must be a number in (0.0, 1.0]") ||
        !parse_f32_opt("min_p", 0.0, 1.0, out.sampling.min_p, "'min_p' must be a number in [0.0, 1.0]")) {
      return false;
    }

    auto parse_u32_node = [&](const http_detail::JsonValue* n, uint64_t lo, uint64_t hi, uint32_t& dst, const char* msg) -> bool {
      if (n) {
        uint64_t v = 0;
        if (n->kind != http_detail::JsonValue::Kind::Number || !http_detail::parse_u64_strict(n->raw_number, lo, hi, v)) {
          err = msg;
          return false;
        }
        dst = static_cast<uint32_t>(v);
      }
      return true;
    };
    const auto* mt = root.find("max_tokens");
    if (!mt) mt = root.find("max_completion_tokens");
    if (!parse_u32_node(mt, 1ULL, static_cast<uint64_t>(kMaxPositionEmbeddings), out.sampling.max_tokens,
                        "'max_tokens' must be an integer in [1, 1048576]") ||
        !parse_u32_node(root.find("mtp_max"), 0ULL, 3ULL, out.mtp_max, "'mtp_max' must be an integer in [0, 3]")) {
      return false;
    }

    if (const auto* tools = root.find("tools")) {
      if (tools->kind != http_detail::JsonValue::Kind::Array) { err = "'tools' must be a JSON array"; return false; }
      out.has_tools = !tools->arr_val.empty();
    }
    return true;
  }

  static std::string_view utf8_safe_prefix(std::string_view sv, size_t max_bytes) noexcept {
    if (sv.size() <= max_bytes) return sv;
    size_t len = max_bytes;
    while (len > 0U && (static_cast<unsigned char>(sv[len]) & 0xC0U) == 0x80U) --len;
    return sv.substr(0U, len);
  }

  HttpChatResult default_chat_result(const HttpChatRequest& req) const {
    HttpChatResult res{};
    const std::string& last_msg = req.messages.back().content;
    res.reasoning_content = "Analyzing user request.";
    res.content = "NemoChonk worker ready: " + std::string(utf8_safe_prefix(last_msg, 64U));
    res.finish_reason = "stop";
    HttpCountTokensRequest ctr{req.model, "", req.messages};
    const uint64_t pt = callbacks_.count_tokens ? callbacks_.count_tokens(ctr) : default_count_tokens(ctr);
    res.prompt_tokens = static_cast<uint32_t>(std::min<uint64_t>(pt, std::numeric_limits<uint32_t>::max()));
    res.completion_tokens = 12U;
    return res;
  }

  static std::string build_delta_json(const HttpStreamDelta& delta) {
    std::ostringstream oss;
    oss << "{";
    bool first = true;
    auto comma = [&]() { if (!first) oss << ","; first = false; };
    if (!delta.reasoning_content.empty()) { comma(); oss << "\"reasoning_content\":" << http_detail::json_string(delta.reasoning_content); }
    if (!delta.content.empty()) { comma(); oss << "\"content\":" << http_detail::json_string(delta.content); }
    if (!delta.tool_calls.empty()) { comma(); oss << "\"tool_calls\":" << http_detail::format_tool_calls_json(delta.tool_calls, true); }
    oss << "}";
    return oss.str();
  }

#if defined(__unix__) || defined(__APPLE__)
  void handle_chat_completions(int fd, std::string_view body) {
    ActiveRequestGuard active_guard(active_requests_);

    HttpChatRequest req{};
    std::string perr;
    if (!parse_chat_request(body, req, perr)) {
      (void)write_all(fd, http_detail::build_json_error(400, perr));
      return;
    }

    const uint64_t seq = req_counter_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    const std::string id = "chatcmpl-nemochonk-" + std::to_string(seq);
    const int64_t created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());

    if (req.stream) {
      static constexpr std::string_view kSseHeaders =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream\r\n"
          "Cache-Control: no-cache\r\n"
          "X-Content-Type-Options: nosniff\r\n"
          "Connection: close\r\n\r\n";
      if (!write_all(fd, kSseHeaders)) return;
      if (!write_all(fd, http_detail::format_sse_frame(
                             http_detail::format_sse_chunk(id, created, req.model, "{\"role\":\"assistant\"}")))) return;

      bool saw_finish = false;
      auto emit = [&](const HttpStreamDelta& delta) -> bool {
        if (stop_requested_.load(std::memory_order_acquire)) return false;
        std::optional<std::string_view> fr;
        if (delta.finish_reason.has_value()) { fr = *delta.finish_reason; saw_finish = true; }
        return write_all(fd, http_detail::format_sse_frame(
                                 http_detail::format_sse_chunk(id, created, req.model, build_delta_json(delta), fr)));
      };

      if (callbacks_.chat_stream) {
        callbacks_.chat_stream(req, emit);
      } else {
        const HttpChatResult res = callbacks_.chat_completion ? callbacks_.chat_completion(req) : default_chat_result(req);
        if (!res.reasoning_content.empty()) { HttpStreamDelta d{}; d.reasoning_content = res.reasoning_content; if (!emit(d)) return; }
        if (!res.content.empty()) { HttpStreamDelta d{}; d.content = res.content; if (!emit(d)) return; }
        if (!res.tool_calls.empty()) { HttpStreamDelta d{}; d.tool_calls = res.tool_calls; if (!emit(d)) return; }
        HttpStreamDelta fin{};
        fin.finish_reason = (!res.tool_calls.empty() && res.finish_reason == "stop") ? std::string("tool_calls") : res.finish_reason;
        if (!emit(fin)) return;
      }

      if (!saw_finish && !write_all(fd, http_detail::format_sse_frame(
                                            http_detail::format_sse_chunk(id, created, req.model, "{}", std::string_view("stop"))))) {
        return;
      }
      (void)write_all(fd, "data: [DONE]\n\n");
      return;
    }

    const HttpChatResult res = callbacks_.chat_completion ? callbacks_.chat_completion(req) : default_chat_result(req);
    const std::string finish_reason =
        (!res.tool_calls.empty() && res.finish_reason == "stop") ? std::string("tool_calls") : res.finish_reason;

    std::ostringstream oss;
    oss << "{\"id\":" << http_detail::json_string(id)
        << ",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":" << http_detail::json_string(req.model)
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"reasoning_content\":"
        << http_detail::json_string(res.reasoning_content)
        << ",\"content\":" << http_detail::json_string(res.content);
    if (!res.tool_calls.empty()) oss << ",\"tool_calls\":" << http_detail::format_tool_calls_json(res.tool_calls, false);
    oss << "},\"finish_reason\":" << http_detail::json_string(finish_reason)
        << "}],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
        << ",\"completion_tokens\":" << res.completion_tokens
        << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens) << "}}";
    (void)write_all(fd, http_detail::build_http_response(200, "application/json", oss.str()));
  }
#endif

  HttpServerConfig cfg_;
  HttpServerCallbacks callbacks_;
  mutable std::mutex listen_mutex_;
  int listen_fd_ = -1;
  std::atomic<uint16_t> bound_port_{0U};
  std::atomic<bool> listening_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> ready_{true};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint64_t> active_requests_{0U};
  std::atomic<uint64_t> active_connections_{0U};
  std::atomic<uint64_t> req_counter_{0U};
  std::mutex workers_mutex_;
  std::vector<WorkerSlot> workers_;
};

} // namespace strata::nemochonk
