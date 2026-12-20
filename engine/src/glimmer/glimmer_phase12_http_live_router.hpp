#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 12: HTTP/1.1 + SSE Wire Router
// Drop-in C++20 header (namespace strata::glimmer::http_p12)
//
// Wraps strata::glimmer::serving_p11::OpenAiServingPipeline with:
//   - Zero-dependency safe JSON parser for POST /v1/chat/completions
//   - Payload size guard (kMaxBodyBytes = 4 MiB -> HTTP 413)
//   - HTTP/1.1 routes:
//       GET  /health               -> 200 application/json
//       GET  /v1/models            -> 200 application/json
//       GET  /metrics              -> 200 text/plain (Prometheus format)
//       POST /v1/chat/completions  -> 200 application/json | text/event-stream
//       other methods on known     -> 405 Method Not Allowed
//       unknown paths              -> 404 Not Found
//
// Zero external/GPU dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_serving_pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer::http_p12 {

inline constexpr size_t kMaxBodyBytes = 4U * 1024U * 1024U;
inline constexpr uint32_t kMaxJsonNestingDepth = 32U;
inline constexpr std::string_view kDefaultModelId = "muse-glimmer-1.5-30b";
inline constexpr size_t kDefaultMaxTokens = 16U;

// ============================================================================
// HTTP/1.1 Wire Types
// ============================================================================

struct HttpRequest {
  std::string method;
  std::string path;
  size_t content_length = 0U;
  std::string body;
};

struct HttpResponse {
  int status_code = 200;
  std::string content_type = "application/json";
  bool is_sse = false;
  std::string body;
  std::vector<std::string> sse_frames;
};

// ============================================================================
// Internal JSON Escaping & Error Formatting Helpers
// ============================================================================

namespace detail {

[[nodiscard]] inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8U);
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(ch >> 4U) & 0x0FU]);
          out.push_back(kHex[ch & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

[[nodiscard]] inline std::string make_json_error(std::string_view message,
                                                 std::string_view type) {
  std::string out;
  out.reserve(message.size() + type.size() + 64U);
  out += "{\"error\":{\"message\":\"";
  out += json_escape(message);
  out += "\",\"type\":\"";
  out += json_escape(type);
  out += "\"}}";
  return out;
}

[[nodiscard]] inline std::string_view strip_query_string(std::string_view path) noexcept {
  const size_t q = path.find('?');
  return (q == std::string_view::npos) ? path : path.substr(0U, q);
}

[[nodiscard]] inline bool is_hex_digit(char ch) noexcept {
  return (ch >= '0' && ch <= '9') ||
         (ch >= 'a' && ch <= 'f') ||
         (ch >= 'A' && ch <= 'F');
}

[[nodiscard]] inline uint32_t hex_value(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return static_cast<uint32_t>(ch - '0');
  }
  if (ch >= 'a' && ch <= 'f') {
    return static_cast<uint32_t>(10 + (ch - 'a'));
  }
  return static_cast<uint32_t>(10 + (ch - 'A'));
}

inline void append_utf8(std::string& out, uint32_t cp) {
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

class JsonCursor {
 public:
  explicit JsonCursor(std::string_view src) noexcept : src_(src) {}

  void skip_ws() noexcept {
    while (pos_ < src_.size()) {
      const char ch = src_[pos_];
      if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  [[nodiscard]] bool eof() const noexcept { return pos_ >= src_.size(); }

  [[nodiscard]] char peek() const noexcept {
    return (pos_ < src_.size()) ? src_[pos_] : '\0';
  }

  bool consume(char expected) noexcept {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_string(std::string& out, std::string& err) {
    skip_ws();
    if (pos_ >= src_.size() || src_[pos_] != '"') {
      err = "Expected JSON string";
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < src_.size()) {
      const char ch = src_[pos_++];
      if (ch == '"') {
        return true;
      }
      if (static_cast<unsigned char>(ch) < 0x20U) {
        err = "Unescaped control character in JSON string";
        return false;
      }
      if (ch == '\\') {
        if (pos_ >= src_.size()) {
          err = "Unterminated escape sequence in JSON string";
          return false;
        }
        const char esc = src_[pos_++];
        switch (esc) {
          case '"':
          case '\\':
          case '/':
            out.push_back(esc);
            break;
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          case 'u': {
            if (pos_ + 4U > src_.size()) {
              err = "Truncated \\u escape in JSON string";
              return false;
            }
            uint32_t cp = 0U;
            for (size_t i = 0U; i < 4U; ++i) {
              const char h = src_[pos_++];
              if (!is_hex_digit(h)) {
                err = "Invalid hex digit in \\u escape";
                return false;
              }
              cp = (cp << 4U) | hex_value(h);
            }
            // Handle UTF-16 surrogate pairs minimally.
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
              if (pos_ + 6U <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1U] == 'u') {
                pos_ += 2U;
                uint32_t low = 0U;
                for (size_t i = 0U; i < 4U; ++i) {
                  const char h = src_[pos_++];
                  if (!is_hex_digit(h)) {
                    err = "Invalid hex digit in low surrogate \\u escape";
                    return false;
                  }
                  low = (low << 4U) | hex_value(h);
                }
                if (low >= 0xDC00U && low <= 0xDFFFU) {
                  cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                } else {
                  err = "Invalid low surrogate in \\u escape";
                  return false;
                }
              } else {
                err = "Unpaired high surrogate in \\u escape";
                return false;
              }
            }
            append_utf8(out, cp);
            break;
          }
          default:
            err = "Invalid escape character in JSON string";
            return false;
        }
      } else {
        out.push_back(ch);
      }
    }
    err = "Unterminated JSON string";
    return false;
  }

  bool parse_bool(bool& out, std::string& err) {
    skip_ws();
    if (src_.substr(pos_, 4U) == "true") {
      pos_ += 4U;
      out = true;
      return true;
    }
    if (src_.substr(pos_, 5U) == "false") {
      pos_ += 5U;
      out = false;
      return true;
    }
    err = "Expected JSON boolean";
    return false;
  }

  bool parse_int64(int64_t& out, std::string& err) {
    skip_ws();
    const size_t start = pos_;
    if (pos_ < src_.size() && src_[pos_] == '-') {
      ++pos_;
    }
    const size_t digits_start = pos_;
    while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
      ++pos_;
    }
    if (pos_ == digits_start) {
      err = "Expected JSON integer";
      return false;
    }
    // Disallow leading zeros like 01.
    if (pos_ - digits_start > 1U && src_[digits_start] == '0') {
      err = "Leading zeros not allowed in JSON integer";
      return false;
    }
    // Disallow fractional or exponent suffixes for integer fields.
    if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) {
      err = "Expected integer value, got floating-point JSON number";
      return false;
    }
    const std::string_view token = src_.substr(start, pos_ - start);
    int64_t val = 0;
    const auto res = std::from_chars(token.data(), token.data() + token.size(), val);
    if (res.ec != std::errc{} || res.ptr != token.data() + token.size()) {
      err = "JSON integer out of range";
      return false;
    }
    out = val;
    return true;
  }

  bool skip_number(std::string& err) {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= src_.size()) {
      err = "Expected JSON number";
      return false;
    }
    if (src_[pos_] == '0') {
      ++pos_;
    } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      err = "Invalid JSON number";
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      const size_t frac_start = pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
        ++pos_;
      }
      if (pos_ == frac_start) {
        err = "Invalid fractional part in JSON number";
        return false;
      }
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
        ++pos_;
      }
      const size_t exp_start = pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
        ++pos_;
      }
      if (pos_ == exp_start) {
        err = "Invalid exponent in JSON number";
        return false;
      }
    }
    return true;
  }

  bool skip_value(uint32_t depth, std::string& err) {
    if (depth > kMaxJsonNestingDepth) {
      err = "JSON nesting depth exceeded maximum";
      return false;
    }
    skip_ws();
    if (pos_ >= src_.size()) {
      err = "Unexpected end of JSON input";
      return false;
    }
    const char ch = src_[pos_];
    if (ch == '"') {
      std::string dummy;
      return parse_string(dummy, err);
    }
    if (ch == '{') {
      ++pos_;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return true;
      }
      std::string key;
      for (;;) {
        if (!parse_string(key, err)) {
          return false;
        }
        if (!consume(':')) {
          err = "Expected ':' after JSON object key";
          return false;
        }
        if (!skip_value(depth + 1U, err)) {
          return false;
        }
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        if (peek() == '}') {
          ++pos_;
          return true;
        }
        err = "Expected ',' or '}' in JSON object";
        return false;
      }
    }
    if (ch == '[') {
      ++pos_;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return true;
      }
      for (;;) {
        if (!skip_value(depth + 1U, err)) {
          return false;
        }
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        if (peek() == ']') {
          ++pos_;
          return true;
        }
        err = "Expected ',' or ']' in JSON array";
        return false;
      }
    }
    if (ch == 't' && src_.substr(pos_, 4U) == "true") {
      pos_ += 4U;
      return true;
    }
    if (ch == 'f' && src_.substr(pos_, 5U) == "false") {
      pos_ += 5U;
      return true;
    }
    if (ch == 'n' && src_.substr(pos_, 4U) == "null") {
      pos_ += 4U;
      return true;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
      return skip_number(err);
    }
    err = "Unexpected token in JSON value";
    return false;
  }

  [[nodiscard]] size_t pos() const noexcept { return pos_; }

 private:
  std::string_view src_;
  size_t pos_ = 0U;
};

[[nodiscard]] inline bool parse_response_format(JsonCursor& cur,
                                                bool& out_json_object_mode,
                                                uint32_t depth,
                                                std::string& err) {
  if (!cur.consume('{')) {
    err = "response_format must be a JSON object";
    return false;
  }
  cur.skip_ws();
  if (cur.peek() == '}') {
    (void)cur.consume('}');
    return true;
  }
  std::string key;
  for (;;) {
    if (!cur.parse_string(key, err)) {
      return false;
    }
    if (!cur.consume(':')) {
      err = "Expected ':' in response_format object";
      return false;
    }
    if (key == "type") {
      std::string rf_type;
      if (!cur.parse_string(rf_type, err)) {
        return false;
      }
      if (rf_type == "json_object") {
        out_json_object_mode = true;
      } else if (rf_type == "text") {
        out_json_object_mode = false;
      } else {
        err = "Unsupported response_format.type";
        return false;
      }
    } else {
      if (!cur.skip_value(depth + 1U, err)) {
        return false;
      }
    }
    cur.skip_ws();
    if (cur.peek() == ',') {
      (void)cur.consume(',');
      continue;
    }
    if (cur.peek() == '}') {
      (void)cur.consume('}');
      return true;
    }
    err = "Expected ',' or '}' in response_format object";
    return false;
  }
}

[[nodiscard]] inline bool parse_message_content_len(JsonCursor& cur,
                                                    size_t& out_content_len,
                                                    uint32_t depth,
                                                    std::string& err) {
  cur.skip_ws();
  if (cur.peek() == '"') {
    std::string content;
    if (!cur.parse_string(content, err)) {
      return false;
    }
    out_content_len += content.size();
    return true;
  }
  if (cur.peek() == '[') {
    // OpenAI multimodal content array: sum text field lengths where present.
    (void)cur.consume('[');
    cur.skip_ws();
    if (cur.peek() == ']') {
      (void)cur.consume(']');
      return true;
    }
    for (;;) {
      if (!cur.consume('{')) {
        err = "Message content array items must be JSON objects";
        return false;
      }
      cur.skip_ws();
      if (cur.peek() != '}') {
        std::string part_key;
        for (;;) {
          if (!cur.parse_string(part_key, err)) {
            return false;
          }
          if (!cur.consume(':')) {
            err = "Expected ':' in message content part";
            return false;
          }
          if (part_key == "text") {
            std::string part_text;
            if (!cur.parse_string(part_text, err)) {
              return false;
            }
            out_content_len += part_text.size();
          } else {
            if (!cur.skip_value(depth + 2U, err)) {
              return false;
            }
          }
          cur.skip_ws();
          if (cur.peek() == ',') {
            (void)cur.consume(',');
            continue;
          }
          if (cur.peek() == '}') {
            break;
          }
          err = "Expected ',' or '}' in message content part";
          return false;
        }
      }
      (void)cur.consume('}');
      cur.skip_ws();
      if (cur.peek() == ',') {
        (void)cur.consume(',');
        continue;
      }
      if (cur.peek() == ']') {
        (void)cur.consume(']');
        return true;
      }
      err = "Expected ',' or ']' in message content array";
      return false;
    }
  }
  err = "message.content must be a string or array";
  return false;
}

[[nodiscard]] inline bool parse_messages_array(JsonCursor& cur,
                                               size_t& out_total_content_len,
                                               size_t& out_message_count,
                                               uint32_t depth,
                                               std::string& err) {
  if (!cur.consume('[')) {
    err = "messages must be a JSON array";
    return false;
  }
  cur.skip_ws();
  if (cur.peek() == ']') {
    (void)cur.consume(']');
    return true;
  }
  std::string msg_key;
  for (;;) {
    if (!cur.consume('{')) {
      err = "Each entry in messages must be a JSON object";
      return false;
    }
    ++out_message_count;
    cur.skip_ws();
    if (cur.peek() != '}') {
      for (;;) {
        if (!cur.parse_string(msg_key, err)) {
          return false;
        }
        if (!cur.consume(':')) {
          err = "Expected ':' in message object";
          return false;
        }
        if (msg_key == "content") {
          if (!parse_message_content_len(cur, out_total_content_len, depth + 1U, err)) {
            return false;
          }
        } else {
          if (!cur.skip_value(depth + 1U, err)) {
            return false;
          }
        }
        cur.skip_ws();
        if (cur.peek() == ',') {
          (void)cur.consume(',');
          continue;
        }
        if (cur.peek() == '}') {
          break;
        }
        err = "Expected ',' or '}' in message object";
        return false;
      }
    }
    (void)cur.consume('}');
    cur.skip_ws();
    if (cur.peek() == ',') {
      (void)cur.consume(',');
      continue;
    }
    if (cur.peek() == ']') {
      (void)cur.consume(']');
      return true;
    }
    err = "Expected ',' or ']' in messages array";
    return false;
  }
}

}  // namespace detail

// ============================================================================
// Public Zero-Dependency Chat Completion JSON Parser
// ============================================================================
// Extracts:
//   - model (defaults to "muse-glimmer-1.5-30b")
//   - max_tokens (defaults to 16; must be > 0)
//   - stream (defaults to false)
//   - response_format.type == "json_object" -> out_req.json_object_mode
//   - adapter_id (defaults to -1; must be >= -1)
//   - messages content length -> deterministic non-empty out_req.prompt_tokens
// Enforces kMaxBodyBytes (4 MiB).
inline bool parse_chat_completion_json(std::string_view body,
                                       serving_p11::ServingRequest& out_req,
                                       bool& out_stream,
                                       std::string& out_err) {
  out_err.clear();
  out_stream = false;
  out_req = serving_p11::ServingRequest{};
  out_req.model = std::string(kDefaultModelId);
  out_req.max_tokens = kDefaultMaxTokens;
  out_req.adapter_id = -1;
  out_req.json_object_mode = false;

  if (body.size() > kMaxBodyBytes) {
    out_err = "Request body exceeds maximum allowed size (413 Payload Too Large)";
    return false;
  }

  detail::JsonCursor cur(body);
  cur.skip_ws();
  if (cur.eof()) {
    out_err = "Empty JSON request body";
    return false;
  }
  if (!cur.consume('{')) {
    out_err = "Request body must be a JSON object";
    return false;
  }

  size_t messages_content_len = 0U;
  size_t message_count = 0U;

  cur.skip_ws();
  if (cur.peek() != '}') {
    std::string key;
    for (;;) {
      if (!cur.parse_string(key, out_err)) {
        return false;
      }
      if (!cur.consume(':')) {
        out_err = "Expected ':' after JSON key";
        return false;
      }
      if (key == "model") {
        if (!cur.parse_string(out_req.model, out_err)) {
          return false;
        }
        if (out_req.model.empty()) {
          out_err = "model must be a non-empty string";
          return false;
        }
      } else if (key == "max_tokens") {
        int64_t mt = 0;
        if (!cur.parse_int64(mt, out_err)) {
          return false;
        }
        if (mt <= 0) {
          out_err = "max_tokens must be a positive integer";
          return false;
        }
        out_req.max_tokens = static_cast<size_t>(mt);
      } else if (key == "stream") {
        if (!cur.parse_bool(out_stream, out_err)) {
          return false;
        }
      } else if (key == "adapter_id") {
        int64_t aid = -1;
        if (!cur.parse_int64(aid, out_err)) {
          return false;
        }
        if (aid < -1 || aid > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
          out_err = "adapter_id must be -1 (base) or non-negative int32 (LoRA)";
          return false;
        }
        out_req.adapter_id = static_cast<int32_t>(aid);
      } else if (key == "response_format") {
        if (!detail::parse_response_format(cur, out_req.json_object_mode, 1U, out_err)) {
          return false;
        }
      } else if (key == "messages") {
        if (!detail::parse_messages_array(cur, messages_content_len, message_count, 1U, out_err)) {
          return false;
        }
      } else {
        if (!cur.skip_value(1U, out_err)) {
          return false;
        }
      }

      cur.skip_ws();
      if (cur.peek() == ',') {
        (void)cur.consume(',');
        continue;
      }
      if (cur.peek() == '}') {
        break;
      }
      out_err = "Expected ',' or '}' in root JSON object";
      return false;
    }
  }

  (void)cur.consume('}');
  cur.skip_ws();
  if (!cur.eof()) {
    out_err = "Trailing characters after root JSON object";
    return false;
  }

  // Synthesize deterministic prompt tokens proportional to messages content length.
  // Always emits at least 1 token (BOS = 1) and caps to keep test/runtime bounded.
  const size_t approx_tokens =
      std::clamp<size_t>((messages_content_len + 3U) / 4U, 1U, 256U);
  out_req.prompt_tokens.clear();
  out_req.prompt_tokens.reserve(approx_tokens);
  out_req.prompt_tokens.push_back(1);
  for (size_t i = 1U; i < approx_tokens; ++i) {
    const int32_t tok = static_cast<int32_t>(
        100U + ((messages_content_len + i * 31U + message_count) % 10000U));
    out_req.prompt_tokens.push_back(tok);
  }

  return true;
}

// ============================================================================
// GlimmerOpenAiHttpRouter
// ============================================================================

class GlimmerOpenAiHttpRouter {
 public:
  explicit GlimmerOpenAiHttpRouter(serving_p11::ServingPipelineConfig cfg = {})
      : pipeline_(std::move(cfg)) {}

  [[nodiscard]] HttpResponse handle_request(const HttpRequest& req) {
    const std::string_view route = detail::strip_query_string(req.path);

    if (route == "/health") {
      if (req.method != "GET") {
        return make_method_not_allowed("GET");
      }
      return HttpResponse{
          .status_code = 200,
          .content_type = "application/json",
          .is_sse = false,
          .body = R"({"status":"ok","model":"muse-glimmer-1.5-30b"})",
          .sse_frames = {},
      };
    }

    if (route == "/v1/models") {
      if (req.method != "GET") {
        return make_method_not_allowed("GET");
      }
      return HttpResponse{
          .status_code = 200,
          .content_type = "application/json",
          .is_sse = false,
          .body =
              R"({"object":"list","data":[{"id":"muse-glimmer-1.5-30b","object":"model","owned_by":"meta"}]})",
          .sse_frames = {},
      };
    }

    if (route == "/metrics") {
      if (req.method != "GET") {
        return make_method_not_allowed("GET");
      }
      return handle_metrics();
    }

    if (route == "/v1/chat/completions") {
      if (req.method != "POST") {
        return make_method_not_allowed("POST");
      }
      return handle_chat_completions(req);
    }

    return HttpResponse{
        .status_code = 404,
        .content_type = "application/json",
        .is_sse = false,
        .body = detail::make_json_error("Not Found", "not_found_error"),
        .sse_frames = {},
    };
  }

  [[nodiscard]] const serving_p11::OpenAiServingPipeline& pipeline() const noexcept {
    return pipeline_;
  }

  [[nodiscard]] serving_p11::OpenAiServingPipeline& pipeline() noexcept {
    return pipeline_;
  }

  // Serializes an HttpResponse into raw HTTP/1.1 wire bytes.
  [[nodiscard]] static std::string serialize_http11(const HttpResponse& resp) {
    std::string out;
    out.reserve(resp.body.size() + 192U);
    out += "HTTP/1.1 ";
    out += std::to_string(resp.status_code);
    out.push_back(' ');
    out += status_reason(resp.status_code);
    out += "\r\nContent-Type: ";
    out += resp.content_type;
    out += "\r\n";
    if (resp.is_sse) {
      out += "Cache-Control: no-cache\r\n";
      out += "Connection: keep-alive\r\n";
    } else {
      out += "Content-Length: ";
      out += std::to_string(resp.body.size());
      out += "\r\n";
    }
    out += "\r\n";
    out += resp.body;
    return out;
  }

 private:
  [[nodiscard]] static std::string_view status_reason(int code) noexcept {
    switch (code) {
      case 200:
        return "OK";
      case 400:
        return "Bad Request";
      case 404:
        return "Not Found";
      case 405:
        return "Method Not Allowed";
      case 413:
        return "Payload Too Large";
      default:
        return "Error";
    }
  }

  [[nodiscard]] static HttpResponse make_method_not_allowed(std::string_view allowed) {
    std::string msg = "Method Not Allowed; expected ";
    msg += allowed;
    return HttpResponse{
        .status_code = 405,
        .content_type = "application/json",
        .is_sse = false,
        .body = detail::make_json_error(msg, "method_not_allowed_error"),
        .sse_frames = {},
    };
  }

  [[nodiscard]] HttpResponse handle_metrics() const {
    const serving_p11::ServingPipelineStats st = pipeline_.stats();
    std::ostringstream oss;
    oss << "# HELP glimmer_requests_completed Total completed serving requests.\n"
        << "# TYPE glimmer_requests_completed counter\n"
        << "glimmer_requests_completed " << st.completed_requests << "\n"
        << "# HELP glimmer_cow_forks_total Total copy-on-write KV sequence forks.\n"
        << "# TYPE glimmer_cow_forks_total counter\n"
        << "glimmer_cow_forks_total " << st.cow_forks_performed << "\n"
        << "# HELP glimmer_hip_graph_hit_rate HIP graph bucket cache hit rate.\n"
        << "# TYPE glimmer_hip_graph_hit_rate gauge\n"
        << "glimmer_hip_graph_hit_rate " << std::fixed << std::setprecision(4)
        << st.graph_bucket_hit_rate << "\n"
        << "# HELP glimmer_leaked_kv_pages Leaked physical KV pages after completion.\n"
        << "# TYPE glimmer_leaked_kv_pages gauge\n"
        << "glimmer_leaked_kv_pages " << st.leaked_kv_pages << "\n";
    return HttpResponse{
        .status_code = 200,
        .content_type = "text/plain",
        .is_sse = false,
        .body = oss.str(),
        .sse_frames = {},
    };
  }

  [[nodiscard]] HttpResponse handle_chat_completions(const HttpRequest& req) {
    if (req.content_length > kMaxBodyBytes || req.body.size() > kMaxBodyBytes) {
      return HttpResponse{
          .status_code = 413,
          .content_type = "application/json",
          .is_sse = false,
          .body = detail::make_json_error(
              "Request body exceeds maximum allowed size of 4 MiB",
              "payload_too_large_error"),
          .sse_frames = {},
      };
    }

    serving_p11::ServingRequest serving_req{};
    bool is_stream = false;
    std::string parse_err;
    if (!parse_chat_completion_json(req.body, serving_req, is_stream, parse_err)) {
      return HttpResponse{
          .status_code = 400,
          .content_type = "application/json",
          .is_sse = false,
          .body = detail::make_json_error(parse_err, "invalid_request_error"),
          .sse_frames = {},
      };
    }

    serving_req.request_id = next_request_id_++;

    std::string submit_err;
    if (!pipeline_.submit_request(serving_req, &submit_err)) {
      return HttpResponse{
          .status_code = 400,
          .content_type = "application/json",
          .is_sse = false,
          .body = detail::make_json_error(submit_err, "invalid_request_error"),
          .sse_frames = {},
      };
    }

    std::vector<std::string> sse_wire_frames;
    bool saw_done = false;
    while (pipeline_.has_pending_work()) {
      const std::vector<serving_p11::SseFrame> batch = pipeline_.step_decode_batch();
      for (const serving_p11::SseFrame& frame : batch) {
        if (frame.request_id != serving_req.request_id) {
          continue;
        }
        if (frame.is_done) {
          if (!saw_done) {
            sse_wire_frames.emplace_back("data: [DONE]\n\n");
            saw_done = true;
          }
        } else {
          std::string wire = frame.payload;
          if (!wire.starts_with("data: ")) {
            wire.insert(0U, "data: ");
          }
          if (!wire.ends_with("\n\n")) {
            wire += "\n\n";
          }
          sse_wire_frames.push_back(std::move(wire));
        }
      }
    }

    if (is_stream) {
      if (!saw_done) {
        sse_wire_frames.emplace_back("data: [DONE]\n\n");
      }
      std::string body;
      for (const std::string& f : sse_wire_frames) {
        body += f;
      }
      return HttpResponse{
          .status_code = 200,
          .content_type = "text/event-stream",
          .is_sse = true,
          .body = std::move(body),
          .sse_frames = std::move(sse_wire_frames),
      };
    }

    // Non-streaming OpenAI chat.completion JSON response.
    const std::string_view generated = pipeline_.generated_text(serving_req.request_id);
    const size_t prompt_tokens = serving_req.prompt_tokens.size();
    const size_t completion_tokens = serving_req.max_tokens;
    const size_t total_tokens = prompt_tokens + completion_tokens;

    std::string out;
    out.reserve(256U + generated.size());
    out += "{\"id\":\"chatcmpl-";
    out += std::to_string(serving_req.request_id);
    out += "\",\"object\":\"chat.completion\",\"model\":\"";
    out += detail::json_escape(serving_req.model);
    out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
    out += detail::json_escape(generated);
    out += "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":";
    out += std::to_string(prompt_tokens);
    out += ",\"completion_tokens\":";
    out += std::to_string(completion_tokens);
    out += ",\"total_tokens\":";
    out += std::to_string(total_tokens);
    out += "}}";

    return HttpResponse{
        .status_code = 200,
        .content_type = "application/json",
        .is_sse = false,
        .body = std::move(out),
        .sse_frames = {},
    };
  }

  serving_p11::OpenAiServingPipeline pipeline_;
  uint64_t next_request_id_ = 1ULL;
};

}  // namespace strata::glimmer::http_p12
