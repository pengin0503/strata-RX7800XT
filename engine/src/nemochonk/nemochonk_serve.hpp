#pragma once

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_mtp_controller.hpp"
#include "nemochonk_quant_codec.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// ============================================================================
// Constants & Strict Numeric / Spec Parsing Helpers (Zero atoi, Zero getenv)
// ============================================================================

inline constexpr std::string_view kDefaultServeHost = "127.0.0.1";
inline constexpr uint16_t kDefaultServePort = 8080;
inline constexpr size_t kMaxRequestPayloadBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB hard cap
inline constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL;                  // 64 KiB header cap
inline constexpr size_t kMaxHeaderCount = 128U;
inline constexpr std::string_view kEngineVersion = "0.1.0";

inline bool parse_i64_strict_range(std::string_view s,
                                   int64_t min_val,
                                   int64_t max_val,
                                   int64_t& out) {
  if (s.empty()) return false;
  // Reject leading whitespace or '+' explicitly.
  const char first = s.front();
  if (!(first == '-' || (first >= '0' && first <= '9'))) return false;
  if (first == '-' && s.size() == 1) return false;
  for (size_t i = 1; i < s.size(); ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
  }
  // NUL-terminate into stack/string buffer for strtoll.
  std::string buf(s);
  errno = 0;
  char* endptr = nullptr;
  const long long v = std::strtoll(buf.c_str(), &endptr, 10);
  if (errno == ERANGE || endptr == nullptr || endptr != buf.c_str() + buf.size()) {
    return false;
  }
  const int64_t val = static_cast<int64_t>(v);
  if (val < min_val || val > max_val) return false;
  out = val;
  return true;
}

inline bool parse_u64_strict_range(std::string_view s,
                                   uint64_t min_val,
                                   uint64_t max_val,
                                   uint64_t& out) {
  if (s.empty()) return false;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
  }
  std::string buf(s);
  errno = 0;
  char* endptr = nullptr;
  const unsigned long long v = std::strtoull(buf.c_str(), &endptr, 10);
  if (errno == ERANGE || endptr == nullptr || endptr != buf.c_str() + buf.size()) {
    return false;
  }
  const uint64_t val = static_cast<uint64_t>(v);
  if (val < min_val || val > max_val) return false;
  out = val;
  return true;
}

inline bool parse_f64_strict_range(std::string_view s,
                                   double min_val,
                                   double max_val,
                                   double& out) {
  if (s.empty()) return false;
  // Reject leading/trailing whitespace and hex floats/NaN/Inf strings.
  const char first = s.front();
  if (!(first == '-' || (first >= '0' && first <= '9'))) return false;
  for (char c : s) {
    if (std::isspace(static_cast<unsigned char>(c)) || c == 'x' || c == 'X') {
      return false;
    }
  }
  std::string buf(s);
  errno = 0;
  char* endptr = nullptr;
  const double v = std::strtod(buf.c_str(), &endptr);
  if (errno == ERANGE || endptr == nullptr || endptr != buf.c_str() + buf.size()) {
    return false;
  }
  if (!std::isfinite(v) || v < min_val || v > max_val) return false;
  out = v;
  return true;
}

inline std::string ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline std::string_view trim_ows(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return sv;
}

inline bool parse_reasoning_effort(std::string_view s, ReasoningEffort& out) {
  const std::string low = ascii_lower(s);
  if (low == "low") {
    out = ReasoningEffort::Low;
    return true;
  }
  if (low == "high") {
    out = ReasoningEffort::High;
    return true;
  }
  if (low == "max") {
    out = ReasoningEffort::Max;
    return true;
  }
  return false;
}

inline std::string_view reasoning_effort_name(ReasoningEffort e) {
  switch (e) {
    case ReasoningEffort::Low: return "low";
    case ReasoningEffort::High: return "high";
    case ReasoningEffort::Max: return "max";
  }
  return "low";
}

// Parses `--custom-quant NAME:BPW:BLOCK:SCALE` into a QuantFormatSpec.
inline bool parse_custom_quant_spec(std::string_view spec_str,
                                    QuantFormatSpec& out,
                                    std::string* err = nullptr) {
  std::vector<std::string_view> parts;
  size_t start = 0;
  while (start <= spec_str.size()) {
    const size_t colon = spec_str.find(':', start);
    if (colon == std::string_view::npos) {
      parts.push_back(spec_str.substr(start));
      break;
    }
    parts.push_back(spec_str.substr(start, colon - start));
    start = colon + 1;
  }
  if (parts.size() != 4) {
    if (err) *err = "custom-quant must have format NAME:BPW:BLOCK:SCALE";
    return false;
  }
  if (parts[0].empty()) {
    if (err) *err = "custom-quant NAME cannot be empty";
    return false;
  }
  for (char c : parts[0]) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (!(std::isalnum(uc) || c == '_' || c == '-' || c == '.')) {
      if (err) *err = "custom-quant NAME contains invalid characters";
      return false;
    }
  }
  double bpw = 0.0;
  if (!parse_f64_strict_range(parts[1], 0.1, 32.0, bpw)) {
    if (err) *err = "custom-quant BPW must be a finite number in [0.1, 32.0]";
    return false;
  }
  int64_t block_size = 0;
  if (!parse_i64_strict_range(parts[2], 1, 65536, block_size)) {
    if (err) *err = "custom-quant BLOCK must be an integer in [1, 65536]";
    return false;
  }
  int64_t scale_bytes = 0;
  if (!parse_i64_strict_range(parts[3], 0, 1024, scale_bytes)) {
    if (err) *err = "custom-quant SCALE must be an integer in [0, 1024]";
    return false;
  }

  const long long milli_bpw = std::llround(bpw * 1000.0);
  if (milli_bpw <= 0 || milli_bpw > 32000LL) {
    if (err) *err = "custom-quant BPW out of valid milli-bit range";
    return false;
  }

  out = QuantFormatSpec{};
  out.name = std::string(parts[0]);
  out.block_size = static_cast<uint32_t>(block_size);
  out.bits_per_weight_x1000 = static_cast<uint32_t>(milli_bpw);
  out.scale_bytes_per_block = static_cast<uint32_t>(scale_bytes);
  out.alignment_bytes = 64;
  out.supports_rdna3_gpu = true;
  out.supports_zen5_avx512 = true;
  out.reasoning_quality_safe = (bpw >= 2.60);
  return true;
}

// ============================================================================
// JSON Escaping & Formatting Helpers
// ============================================================================

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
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
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline std::string json_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  out += json_escape(s);
  out.push_back('"');
  return out;
}

inline std::string format_fixed_double(double v, int precision = 3) {
  if (!std::isfinite(v)) return "0.0";
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << v;
  return oss.str();
}

// ============================================================================
// Safe HTTP/1.1 Request Parser (4 MiB Cap, NUL Rejection, Header Overflow Guard)
// ============================================================================

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string http_version;
  std::unordered_map<std::string, std::string> headers; // lowercase keys
  std::string body;
  uint64_t content_length = 0;
  bool has_content_length = false;
};

struct HttpParseResult {
  bool ok = false;
  int status_code = 400;
  std::string error;
  HttpRequest request;
};

struct HttpResponse {
  int status_code = 200;
  std::string status_text = "OK";
  std::string content_type = "application/json";
  std::string body;
  bool is_sse = false;

  std::string serialize() const {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "Connection: close\r\n";
    if (is_sse) {
      oss << "Cache-Control: no-cache\r\n";
    } else {
      oss << "Content-Length: " << body.size() << "\r\n";
    }
    oss << "\r\n" << body;
    return oss.str();
  }
};

inline std::string http_status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    default: return "Error";
  }
}

inline HttpResponse make_json_error_response(int status_code, std::string_view message) {
  HttpResponse resp{};
  resp.status_code = status_code;
  resp.status_text = http_status_text(status_code);
  resp.content_type = "application/json";
  std::ostringstream oss;
  oss << "{\"error\":{\"message\":" << json_string(message)
      << ",\"type\":\"invalid_request_error\",\"code\":" << status_code << "}}";
  resp.body = oss.str();
  return resp;
}

inline bool has_valid_header_token(std::string_view sv) {
  if (sv.empty()) return false;
  for (unsigned char c : sv) {
    if (c <= 0x20U || c >= 0x7FU || c == ':') return false;
  }
  return true;
}

inline bool has_disallowed_control_chars(std::string_view sv) {
  for (unsigned char c : sv) {
    if (c == '\0' || (c < 0x20U && c != '\t') || c == 0x7FU) return true;
  }
  return false;
}

// Parses only the HTTP header block (up to and including "\r\n\r\n"), validating
// NUL bytes, header size cap, header count cap, request line, and Content-Length.
inline HttpParseResult parse_http_headers(std::string_view header_block,
                                          size_t max_payload_bytes = kMaxRequestPayloadBytes) {
  HttpParseResult res{};
  if (header_block.empty()) {
    res.status_code = 400;
    res.error = "empty HTTP request";
    return res;
  }
  if (header_block.find('\0') != std::string_view::npos) {
    res.status_code = 400;
    res.error = "NUL byte rejected in HTTP headers";
    return res;
  }
  if (header_block.size() > kMaxHeaderBytes) {
    res.status_code = 431;
    res.error = "HTTP header section exceeds 64 KiB limit";
    return res;
  }

  const size_t first_crlf = header_block.find("\r\n");
  if (first_crlf == std::string_view::npos || first_crlf == 0) {
    res.status_code = 400;
    res.error = "malformed HTTP request line";
    return res;
  }

  const std::string_view req_line = header_block.substr(0, first_crlf);
  if (has_disallowed_control_chars(req_line)) {
    res.status_code = 400;
    res.error = "control character rejected in HTTP request line";
    return res;
  }

  const size_t sp1 = req_line.find(' ');
  const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
      req_line.find(' ', sp2 + 1) != std::string_view::npos) {
    res.status_code = 400;
    res.error = "HTTP request line must have METHOD TARGET VERSION";
    return res;
  }

  const std::string_view method = req_line.substr(0, sp1);
  const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::string_view version = req_line.substr(sp2 + 1);
  if (!has_valid_header_token(method) || target.empty() || target.front() != '/' ||
      (version != "HTTP/1.1" && version != "HTTP/1.0")) {
    res.status_code = 400;
    res.error = "invalid HTTP method, target, or version";
    return res;
  }

  res.request.method = std::string(method);
  const size_t qpos = target.find('?');
  if (qpos == std::string_view::npos) {
    res.request.path = std::string(target);
  } else {
    res.request.path = std::string(target.substr(0, qpos));
    res.request.query = std::string(target.substr(qpos + 1));
  }
  res.request.http_version = std::string(version);

  size_t pos = first_crlf + 2;
  size_t header_count = 0;
  while (pos < header_block.size()) {
    const size_t next_crlf = header_block.find("\r\n", pos);
    const std::string_view line = (next_crlf == std::string_view::npos)
                                      ? header_block.substr(pos)
                                      : header_block.substr(pos, next_crlf - pos);
    if (line.empty()) break;
    ++header_count;
    if (header_count > kMaxHeaderCount) {
      res.status_code = 431;
      res.error = "HTTP header count exceeds safety limit";
      return res;
    }
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      res.status_code = 400;
      res.error = "malformed HTTP header line";
      return res;
    }
    const std::string_view raw_key = line.substr(0, colon);
    const std::string_view raw_val = trim_ows(line.substr(colon + 1));
    if (!has_valid_header_token(raw_key) || has_disallowed_control_chars(raw_val)) {
      res.status_code = 400;
      res.error = "invalid characters in HTTP header";
      return res;
    }
    const std::string key = ascii_lower(raw_key);
    if (key == "transfer-encoding") {
      res.status_code = 400;
      res.error = "chunked/transfer-encoding is not supported; provide explicit Content-Length";
      return res;
    }
    if (key == "content-length") {
      uint64_t cl = 0;
      if (!parse_u64_strict_range(raw_val, 0ULL, std::numeric_limits<uint64_t>::max(), cl)) {
        res.status_code = 400;
        res.error = "malformed Content-Length header";
        return res;
      }
      if (res.request.has_content_length && res.request.content_length != cl) {
        res.status_code = 400;
        res.error = "conflicting duplicate Content-Length headers";
        return res;
      }
      if (cl > static_cast<uint64_t>(max_payload_bytes)) {
        res.status_code = 413;
        res.error = "request payload exceeds 4 MiB limit";
        return res;
      }
      res.request.has_content_length = true;
      res.request.content_length = cl;
    }
    res.request.headers[key] = std::string(raw_val);
    if (next_crlf == std::string_view::npos) break;
    pos = next_crlf + 2;
  }

  res.ok = true;
  res.status_code = 200;
  return res;
}

// Parses a complete raw HTTP/1.1 request (headers + body).
inline HttpParseResult parse_http_request(std::string_view raw,
                                          size_t max_payload_bytes = kMaxRequestPayloadBytes) {
  HttpParseResult res{};
  if (raw.empty()) {
    res.status_code = 400;
    res.error = "empty HTTP request";
    return res;
  }
  if (raw.find('\0') != std::string_view::npos) {
    res.status_code = 400;
    res.error = "NUL byte rejected in HTTP request";
    return res;
  }

  const size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string_view::npos) {
    if (raw.size() > kMaxHeaderBytes) {
      res.status_code = 431;
      res.error = "HTTP header section exceeds 64 KiB limit";
    } else {
      res.status_code = 400;
      res.error = "unterminated HTTP header block";
    }
    return res;
  }

  res = parse_http_headers(raw.substr(0, sep), max_payload_bytes);
  if (!res.ok) return res;

  const std::string_view body = raw.substr(sep + 4);
  if (body.size() > max_payload_bytes) {
    res.ok = false;
    res.status_code = 413;
    res.error = "request payload exceeds 4 MiB limit";
    return res;
  }
  if (res.request.has_content_length) {
    if (static_cast<uint64_t>(body.size()) != res.request.content_length) {
      res.ok = false;
      res.status_code = 400;
      res.error = "HTTP body size does not match Content-Length";
      return res;
    }
  } else if (!body.empty()) {
    res.ok = false;
    res.status_code = 400;
    res.error = "HTTP request body present without Content-Length";
    return res;
  }

  res.request.body.assign(body.data(), body.size());
  res.ok = true;
  res.status_code = 200;
  return res;
}

// ============================================================================
// OpenAI-Compatible Chat Completions Request / Response & SSE Formatter
// ============================================================================

struct ChatMessage {
  std::string role;
  std::string content;
};

struct ChatCompletionRequest {
  std::string model = std::string(kModelName);
  std::vector<ChatMessage> messages;
  SamplingConfig sampling{};
  bool stream = false;
  uint32_t mtp_max = 2;
};

struct CompletionTimings {
  double ttft_first_token_ms = 0.0;
  double ttft_first_visible_answer_ms = 0.0;
  double total_ms = 0.0;
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;
  uint32_t mtp_draft_k = 0;
  float mtp_ema_accept_rate = 0.0f;
};

struct GenerationChunk {
  std::string text;
  double elapsed_ms = 0.0;
  uint32_t mtp_drafted = 0;
  uint32_t mtp_accepted = 0;
};

struct ChatCompletionOutput {
  std::string id;
  int64_t created = 0;
  std::string model;
  std::string reasoning_content;
  std::string content;
  std::string finish_reason = "stop";
  ReasoningEffort effort = ReasoningEffort::Low;
  CompletionTimings timings{};
  std::vector<std::string> audit_warnings;
  bool zero_ssd_feasible = true;
};

inline bool parse_chat_completion_request(std::string_view json_body,
                                          const SamplingConfig& default_sampling,
                                          uint32_t default_mtp_max,
                                          ChatCompletionRequest& out,
                                          std::string* err = nullptr) {
  if (json_body.empty()) {
    if (err) *err = "request body must be a JSON object";
    return false;
  }
  if (json_body.find('\0') != std::string_view::npos) {
    if (err) *err = "NUL byte rejected in JSON body";
    return false;
  }

  detail::JsonValue root;
  detail::MiniJsonParser parser(json_body);
  if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
    if (err && err->empty()) *err = "request body must be a JSON object";
    return false;
  }

  out = ChatCompletionRequest{};
  out.sampling = default_sampling;
  out.mtp_max = std::min<uint32_t>(default_mtp_max, 3U);

  if (const auto* m = root.find("model")) {
    if (m->kind != detail::JsonValue::Kind::String || m->str_val.empty()) {
      if (err) *err = "'model' must be a non-empty string";
      return false;
    }
    out.model = m->str_val;
  }

  const auto* msgs = root.find("messages");
  if (!msgs || msgs->kind != detail::JsonValue::Kind::Array || msgs->arr_val.empty()) {
    if (err) *err = "'messages' must be a non-empty array";
    return false;
  }
  out.messages.reserve(msgs->arr_val.size());
  for (const auto& item : msgs->arr_val) {
    if (item.kind != detail::JsonValue::Kind::Object) {
      if (err) *err = "each entry in 'messages' must be an object";
      return false;
    }
    const auto* role = item.find("role");
    const auto* content = item.find("content");
    if (!role || role->kind != detail::JsonValue::Kind::String || role->str_val.empty()) {
      if (err) *err = "message missing non-empty string 'role'";
      return false;
    }
    if (!content || content->kind != detail::JsonValue::Kind::String) {
      if (err) *err = "message missing string 'content'";
      return false;
    }
    out.messages.push_back(ChatMessage{role->str_val, content->str_val});
  }

  if (const auto* re = root.find("reasoning_effort")) {
    if (re->kind != detail::JsonValue::Kind::String ||
        !parse_reasoning_effort(re->str_val, out.sampling.effort)) {
      if (err) *err = "'reasoning_effort' must be one of: low, high, max";
      return false;
    }
  }

  if (const auto* temp = root.find("temperature")) {
    double v = 0.0;
    if (temp->kind != detail::JsonValue::Kind::Number ||
        !parse_f64_strict_range(temp->raw_number, 0.0, 2.0, v)) {
      if (err) *err = "'temperature' must be a number in [0.0, 2.0]";
      return false;
    }
    out.sampling.temperature = static_cast<float>(v);
  }

  if (const auto* tp = root.find("top_p")) {
    double v = 0.0;
    if (tp->kind != detail::JsonValue::Kind::Number ||
        !parse_f64_strict_range(tp->raw_number, 1e-6, 1.0, v)) {
      if (err) *err = "'top_p' must be a number in (0.0, 1.0]";
      return false;
    }
    out.sampling.top_p = static_cast<float>(v);
  }

  if (const auto* mp = root.find("min_p")) {
    double v = 0.0;
    if (mp->kind != detail::JsonValue::Kind::Number ||
        !parse_f64_strict_range(mp->raw_number, 0.0, 1.0, v)) {
      if (err) *err = "'min_p' must be a number in [0.0, 1.0]";
      return false;
    }
    out.sampling.min_p = static_cast<float>(v);
  }

  const auto* mt = root.find("max_tokens");
  if (!mt) mt = root.find("max_completion_tokens");
  if (mt) {
    uint64_t v = 0;
    if (mt->kind != detail::JsonValue::Kind::Number ||
        !parse_u64_strict_range(mt->raw_number, 1ULL, static_cast<uint64_t>(kMaxPositionEmbeddings), v)) {
      if (err) *err = "'max_tokens' must be an integer in [1, 1048576]";
      return false;
    }
    out.sampling.max_tokens = static_cast<uint32_t>(v);
  }

  if (const auto* st = root.find("stream")) {
    if (st->kind != detail::JsonValue::Kind::Bool) {
      if (err) *err = "'stream' must be a boolean";
      return false;
    }
    out.stream = st->bool_val;
  }

  if (const auto* mm = root.find("mtp_max")) {
    uint64_t v = 0;
    if (mm->kind != detail::JsonValue::Kind::Number || !parse_u64_strict_range(mm->raw_number, 0ULL, 3ULL, v)) {
      if (err) *err = "'mtp_max' must be an integer in [0, 3]";
      return false;
    }
    out.mtp_max = static_cast<uint32_t>(v);
  }

  return true;
}

inline std::string format_warnings_json_array(const std::vector<std::string>& warnings) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < warnings.size(); ++i) {
    if (i > 0) oss << ",";
    oss << json_string(warnings[i]);
  }
  oss << "]";
  return oss.str();
}

inline std::string format_timings_json(const CompletionTimings& t) {
  std::ostringstream oss;
  oss << "{\"ttft_first_token_ms\":" << format_fixed_double(t.ttft_first_token_ms, 3)
      << ",\"ttft_first_visible_answer_ms\":" << format_fixed_double(t.ttft_first_visible_answer_ms, 3)
      << ",\"total_ms\":" << format_fixed_double(t.total_ms, 3)
      << ",\"prompt_tokens\":" << t.prompt_tokens
      << ",\"completion_tokens\":" << t.completion_tokens
      << ",\"mtp_draft_k\":" << t.mtp_draft_k
      << ",\"mtp_ema_accept_rate\":" << format_fixed_double(static_cast<double>(t.mtp_ema_accept_rate), 4)
      << "}";
  return oss.str();
}

inline std::string format_chat_completion_json(const ChatCompletionOutput& out) {
  std::ostringstream oss;
  oss << "{"
      << "\"id\":" << json_string(out.id) << ","
      << "\"object\":\"chat.completion\","
      << "\"created\":" << out.created << ","
      << "\"model\":" << json_string(out.model) << ","
      << "\"choices\":[{"
      << "\"index\":0,"
      << "\"message\":{"
      << "\"role\":\"assistant\","
      << "\"reasoning_content\":" << json_string(out.reasoning_content) << ","
      << "\"content\":" << json_string(out.content)
      << "},"
      << "\"finish_reason\":" << json_string(out.finish_reason)
      << "}],"
      << "\"usage\":{"
      << "\"prompt_tokens\":" << out.timings.prompt_tokens << ","
      << "\"completion_tokens\":" << out.timings.completion_tokens << ","
      << "\"total_tokens\":" << (out.timings.prompt_tokens + out.timings.completion_tokens)
      << "},"
      << "\"timings\":" << format_timings_json(out.timings) << ","
      << "\"metadata\":{"
      << "\"reasoning_effort\":" << json_string(reasoning_effort_name(out.effort)) << ","
      << "\"zero_ssd_feasible\":" << (out.zero_ssd_feasible ? "true" : "false") << ","
      << "\"warnings\":" << format_warnings_json_array(out.audit_warnings)
      << "}"
      << "}";
  return oss.str();
}

inline std::string format_sse_data_frame(std::string_view json_payload) {
  std::string out;
  out.reserve(json_payload.size() + 8);
  out += "data: ";
  out.append(json_payload.data(), json_payload.size());
  out += "\n\n";
  return out;
}

inline std::string format_sse_chunk_json(std::string_view id,
                                         int64_t created,
                                         std::string_view model,
                                         std::string_view delta_json,
                                         std::optional<std::string_view> finish_reason = std::nullopt,
                                         const CompletionTimings* timings = nullptr,
                                         const std::vector<std::string>* warnings = nullptr,
                                         std::optional<ReasoningEffort> effort = std::nullopt) {
  std::ostringstream oss;
  oss << "{"
      << "\"id\":" << json_string(id) << ","
      << "\"object\":\"chat.completion.chunk\","
      << "\"created\":" << created << ","
      << "\"model\":" << json_string(model) << ","
      << "\"choices\":[{"
      << "\"index\":0,"
      << "\"delta\":" << delta_json << ","
      << "\"finish_reason\":";
  if (finish_reason.has_value()) {
    oss << json_string(*finish_reason);
  } else {
    oss << "null";
  }
  oss << "}]";
  if (timings != nullptr) {
    oss << ",\"timings\":" << format_timings_json(*timings);
  }
  if (warnings != nullptr) {
    oss << ",\"metadata\":{";
    if (effort.has_value()) {
      oss << "\"reasoning_effort\":" << json_string(reasoning_effort_name(*effort)) << ",";
    }
    oss << "\"warnings\":" << format_warnings_json_array(*warnings) << "}";
  }
  oss << "}";
  return oss.str();
}

// ============================================================================
// Phase 6 & Phase 7 Live Telemetry Snapshot & JSON Formatter
// ============================================================================

inline constexpr uint64_t kServeMallBudgetBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kRdna3MoeCrossoverSkinnyMaxM = 5U;
inline constexpr uint32_t kRdna3MoeCrossoverWmmaMinM = 16U;
inline constexpr std::string_view kRocmMqaCacheLayoutNormal = "NORMAL";
inline constexpr uint32_t kSparseIndexerMaxLogitsMb = 256U;

struct Mall64MiBResidencyTelemetry {
  uint64_t pinned_bytes = kGdpTotalStateBytes;
  uint64_t budget_bytes = kServeMallBudgetBytes;
  bool within_budget = true;
};

struct HiSparseHostKvTelemetry {
  uint32_t active_pages = 0U;
  uint32_t dsa_layers = kNumDsaLayers;
  bool zero_ssd_compliant = true;
};

struct SnapshotPrefixCacheTelemetry {
  uint64_t hits = 0ULL;
  uint64_t misses = 0ULL;
  uint64_t entries = 0ULL;
};

struct QuantDraftLmHeadTelemetry {
  bool active = false;
  double delta_kld = 0.0;
};

struct DirectFileBridgeTelemetry {
  bool o_direct_enabled = false;
  bool page_cache_bypass = true;
};

struct Rdna3WmmaWarmupTelemetry {
  bool warmed_up = true;
  uint32_t moe_crossover_skinny_max_m = kRdna3MoeCrossoverSkinnyMaxM;
  uint32_t moe_crossover_wmma_min_m = kRdna3MoeCrossoverWmmaMinM;
};

struct RocmMqaCacheLayoutTelemetry {
  std::string cache_layout = std::string(kRocmMqaCacheLayoutNormal);
  uint32_t sparse_indexer_max_logits_mb = kSparseIndexerMaxLogitsMb;
};

struct Phase67Telemetry {
  Mall64MiBResidencyTelemetry mall_64mib_residency{};
  HiSparseHostKvTelemetry hisparse_host_kv{};
  SnapshotPrefixCacheTelemetry snapshot_prefix_cache{};
  QuantDraftLmHeadTelemetry quant_draft_lm_head{};
  DirectFileBridgeTelemetry direct_file_bridge{};
  Rdna3WmmaWarmupTelemetry rdna3_wmma_warmup{};
  RocmMqaCacheLayoutTelemetry rocm_mqa_cache_layout{};
};

inline std::string format_phase67_telemetry_fields_json(const Phase67Telemetry& t) {
  const bool within_budget =
      t.mall_64mib_residency.within_budget &&
      (t.mall_64mib_residency.pinned_bytes <= t.mall_64mib_residency.budget_bytes);
  const std::string_view layout =
      t.rocm_mqa_cache_layout.cache_layout.empty()
          ? kRocmMqaCacheLayoutNormal
          : std::string_view(t.rocm_mqa_cache_layout.cache_layout);

  std::ostringstream oss;
  oss << "\"mall_64mib_residency\":{"
      << "\"pinned_bytes\":" << t.mall_64mib_residency.pinned_bytes << ","
      << "\"budget_bytes\":" << t.mall_64mib_residency.budget_bytes << ","
      << "\"within_budget\":" << (within_budget ? "true" : "false")
      << "},"
      << "\"hisparse_host_kv\":{"
      << "\"active_pages\":" << t.hisparse_host_kv.active_pages << ","
      << "\"dsa_layers\":" << t.hisparse_host_kv.dsa_layers << ","
      << "\"zero_ssd_compliant\":" << (t.hisparse_host_kv.zero_ssd_compliant ? "true" : "false")
      << "},"
      << "\"snapshot_prefix_cache\":{"
      << "\"hits\":" << t.snapshot_prefix_cache.hits << ","
      << "\"misses\":" << t.snapshot_prefix_cache.misses << ","
      << "\"entries\":" << t.snapshot_prefix_cache.entries
      << "},"
      << "\"quant_draft_lm_head\":{"
      << "\"active\":" << (t.quant_draft_lm_head.active ? "true" : "false") << ","
      << "\"delta_kld\":" << format_fixed_double(t.quant_draft_lm_head.delta_kld, 6)
      << "},"
      << "\"direct_file_bridge\":{"
      << "\"o_direct_enabled\":" << (t.direct_file_bridge.o_direct_enabled ? "true" : "false") << ","
      << "\"page_cache_bypass\":" << (t.direct_file_bridge.page_cache_bypass ? "true" : "false")
      << "},"
      << "\"rdna3_wmma_warmup\":{"
      << "\"warmed_up\":" << (t.rdna3_wmma_warmup.warmed_up ? "true" : "false") << ","
      << "\"moe_crossover_skinny_max_m\":" << t.rdna3_wmma_warmup.moe_crossover_skinny_max_m << ","
      << "\"moe_crossover_wmma_min_m\":" << t.rdna3_wmma_warmup.moe_crossover_wmma_min_m
      << "},"
      << "\"rocm_mqa_cache_layout\":{"
      << "\"cache_layout\":" << json_string(layout) << ","
      << "\"sparse_indexer_max_logits_mb\":" << t.rocm_mqa_cache_layout.sparse_indexer_max_logits_mb
      << "}";
  return oss.str();
}

// ============================================================================
// NemoChonk Protocol Router & Localhost HTTP/1.1 Server
// ============================================================================

struct ServerConfig {
  std::string host = std::string(kDefaultServeHost);
  uint16_t port = kDefaultServePort;
  std::string model_id = std::string(kModelName);
  std::string model_path;
  std::string params_path;
  std::string tekken_path;
  HeterogeneousQuantPlan quant_plan{"IQ3_M", "IQ3_XS", "IQ3_XXS", 32U, 131072U, true, 1280ULL * 1024ULL * 1024ULL, 2048ULL * 1024ULL * 1024ULL};
  ResidencyBudget budget{};
  SamplingConfig default_sampling{};
  uint32_t mtp_max = 2;
  size_t max_payload_bytes = kMaxRequestPayloadBytes;
  Phase67Telemetry telemetry{};
  uint32_t parallel = 1;
  uint32_t threads = 8;
};

using GenerateChunksFn = std::function<std::vector<GenerationChunk>(const ChatCompletionRequest&)>;
using TelemetryProviderFn = std::function<Phase67Telemetry()>;

class NemoChonkServer {
 public:
  explicit NemoChonkServer(ServerConfig cfg,
                           QuantCodecRegistry registry = QuantCodecRegistry{},
                           GenerateChunksFn generator = nullptr)
      : cfg_(std::move(cfg)),
        registry_(std::move(registry)),
        generator_(std::move(generator)),
        telemetry_(cfg_.telemetry) {
    plan_result_ = evaluate_zero_ssd_plan(registry_, cfg_.quant_plan, cfg_.budget);
  }

  const ServerConfig& config() const noexcept { return cfg_; }
  const ZeroSsdPlanResult& plan_result() const noexcept { return plan_result_; }
  const QuantCodecRegistry& registry() const noexcept { return registry_; }

  void set_telemetry(const Phase67Telemetry& telemetry) { telemetry_ = telemetry; }
  void set_telemetry_provider(TelemetryProviderFn provider) {
    telemetry_provider_ = std::move(provider);
  }

  Phase67Telemetry current_telemetry() const {
    Phase67Telemetry t = telemetry_provider_ ? telemetry_provider_() : telemetry_;
    t.mall_64mib_residency.within_budget =
        t.mall_64mib_residency.within_budget &&
        (t.mall_64mib_residency.pinned_bytes <= t.mall_64mib_residency.budget_bytes);
    t.hisparse_host_kv.zero_ssd_compliant =
        t.hisparse_host_kv.zero_ssd_compliant && plan_result_.zero_ssd_feasible;
    if (t.rocm_mqa_cache_layout.cache_layout.empty()) {
      t.rocm_mqa_cache_layout.cache_layout = std::string(kRocmMqaCacheLayoutNormal);
    }
    return t;
  }

  HttpResponse handle_raw_http(std::string_view raw_request) {
    const HttpParseResult parsed = parse_http_request(raw_request, cfg_.max_payload_bytes);
    if (!parsed.ok) {
      return make_json_error_response(parsed.status_code, parsed.error);
    }
    return handle_request(parsed.request);
  }

  HttpResponse handle_request(const HttpRequest& req) {
    if (req.path == "/health") {
      if (req.method != "GET") {
        return make_json_error_response(405, "Method Not Allowed: use GET /health");
      }
      return handle_health();
    }
    if (req.path == "/v1/status") {
      if (req.method != "GET") {
        return make_json_error_response(405, "Method Not Allowed: use GET /v1/status");
      }
      return handle_status();
    }
    if (req.path == "/v1/models") {
      if (req.method != "GET") {
        return make_json_error_response(405, "Method Not Allowed: use GET /v1/models");
      }
      return handle_models();
    }
    if (req.path == "/v1/chat/completions") {
      if (req.method != "POST") {
        return make_json_error_response(405, "Method Not Allowed: use POST /v1/chat/completions");
      }
      return handle_chat_completions(req.body);
    }
    return make_json_error_response(404, "Not Found");
  }

#if defined(__unix__) || defined(__APPLE__)
  // Runs a strict-localhost-default blocking HTTP/1.1 accept loop until stop_flag is set.
  bool serve_forever(std::atomic<bool>* stop_flag = nullptr, std::string* err = nullptr) {
    const int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
      if (err) *err = "socket() failed";
      return false;
    }
    ScopedFd server_guard(srv_fd);

    int opt = 1;
    (void)::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    const std::string bind_host = (cfg_.host == "localhost") ? std::string("127.0.0.1") : cfg_.host;
    if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
      if (err) *err = "invalid IPv4 host address: " + cfg_.host;
      return false;
    }

    if (::bind(srv_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
      if (err) *err = "bind() failed on " + bind_host + ":" + std::to_string(cfg_.port);
      return false;
    }
    if (::listen(srv_fd, 64) < 0) {
      if (err) *err = "listen() failed";
      return false;
    }

    while (!stop_flag || !stop_flag->load()) {
      pollfd pfd{};
      pfd.fd = srv_fd;
      pfd.events = POLLIN;
      const int prc = ::poll(&pfd, 1, 250);
      if (prc < 0) {
        if (errno == EINTR) continue;
        if (err) *err = "poll() failed";
        return false;
      }
      if (prc == 0) continue;

      sockaddr_in cli_addr{};
      socklen_t cli_len = sizeof(cli_addr);
      const int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
      if (cli_fd < 0) {
        if (errno == EINTR) continue;
        continue;
      }
      ScopedFd client_guard(cli_fd);
      configure_client_socket(cli_fd);
      handle_client_socket(cli_fd);
    }
    return true;
  }
#endif

 private:
#if defined(__unix__) || defined(__APPLE__)
  class ScopedFd {
   public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() noexcept {
      if (fd_ >= 0) ::close(fd_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
   private:
    int fd_ = -1;
  };

  static void configure_client_socket(int fd) noexcept {
    static const bool sigpipe_ignored = []() noexcept {
      std::signal(SIGPIPE, SIG_IGN);
      return true;
    }();
    (void)sigpipe_ignored;
#if defined(SO_NOSIGPIPE)
    const int no_sigpipe = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }

  static bool write_all(int fd, std::string_view data) {
    size_t written = 0;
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

  void handle_client_socket(int fd) {
    std::string buf;
    buf.reserve(4096);
    bool headers_parsed = false;
    size_t header_end = 0;
    uint64_t expected_body = 0;
    HttpRequest parsed_req{};
    HttpResponse early_error{};
    bool has_early_error = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);

    char chunk[4096];
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        early_error = make_json_error_response(408, "request read timed out");
        has_early_error = true;
        break;
      }
      const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLIN;
      const int prc = ::poll(&pfd, 1, static_cast<int>(std::max<int64_t>(1, rem_ms)));
      if (prc <= 0) {
        if (prc < 0 && errno == EINTR) continue;
        if (prc == 0) {
          early_error = make_json_error_response(408, "request read timed out");
          has_early_error = true;
        }
        break;
      }
      const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (n == 0) break;

      const size_t nbytes = static_cast<size_t>(n);
      // Reject NUL bytes immediately during streaming read.
      if (std::memchr(chunk, '\0', nbytes) != nullptr) {
        early_error = make_json_error_response(400, "NUL byte rejected in HTTP request");
        has_early_error = true;
        break;
      }
      buf.append(chunk, nbytes);

      if (!headers_parsed) {
        const size_t sep = buf.find("\r\n\r\n");
        if (sep == std::string::npos) {
          if (buf.size() > kMaxHeaderBytes) {
            early_error = make_json_error_response(431, "HTTP header section exceeds 64 KiB limit");
            has_early_error = true;
            break;
          }
          continue;
        }
        header_end = sep + 4;
        HttpParseResult hres = parse_http_headers(
            std::string_view(buf.data(), sep), cfg_.max_payload_bytes);
        if (!hres.ok) {
          early_error = make_json_error_response(hres.status_code, hres.error);
          has_early_error = true;
          break;
        }
        headers_parsed = true;
        parsed_req = std::move(hres.request);
        expected_body = parsed_req.has_content_length ? parsed_req.content_length : 0ULL;
      }

      if (headers_parsed) {
        const size_t current_body = buf.size() - header_end;
        if (current_body > cfg_.max_payload_bytes) {
          early_error = make_json_error_response(413, "request payload exceeds 4 MiB limit");
          has_early_error = true;
          break;
        }
        if (static_cast<uint64_t>(current_body) >= expected_body) {
          break;
        }
      }
    }

    HttpResponse resp{};
    if (has_early_error) {
      resp = std::move(early_error);
    } else if (!headers_parsed) {
      resp = make_json_error_response(400, "incomplete HTTP request");
    } else {
      const size_t body_len = buf.size() - header_end;
      if (body_len > cfg_.max_payload_bytes) {
        resp = make_json_error_response(413, "request payload exceeds 4 MiB limit");
      } else if (parsed_req.has_content_length && static_cast<uint64_t>(body_len) != parsed_req.content_length) {
        resp = make_json_error_response(400, "HTTP body size does not match Content-Length");
      } else if (!parsed_req.has_content_length && body_len > 0U) {
        resp = make_json_error_response(400, "HTTP request body present without Content-Length");
      } else {
        parsed_req.body.assign(buf.data() + header_end, body_len);
        resp = handle_request(parsed_req);
      }
    }
    const std::string wire = resp.serialize();
    (void)write_all(fd, wire);
  }
#endif

  void append_common_status_fields(std::ostringstream& oss, bool include_max_context) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    oss << "\"host\":" << json_string(cfg_.host) << ","
        << "\"port\":" << cfg_.port << ","
        << "\"zero_ssd_feasible\":" << (plan_result_.zero_ssd_feasible ? "true" : "false") << ","
        << "\"trunk_codec\":" << json_string(cfg_.quant_plan.trunk_codec) << ","
        << "\"hot_codec\":" << json_string(cfg_.quant_plan.hot_expert_codec) << ","
        << "\"cold_codec\":" << json_string(cfg_.quant_plan.cold_expert_codec) << ","
        << "\"total_vram_mib\":" << format_fixed_double(static_cast<double>(plan_result_.total_vram_bytes) / kMiB, 1) << ","
        << "\"total_ram_mib\":" << format_fixed_double(static_cast<double>(plan_result_.total_ram_bytes) / kMiB, 1) << ","
        << "\"vram_budget_mib\":" << format_fixed_double(static_cast<double>(cfg_.budget.vram_budget_bytes) / kMiB, 1) << ","
        << "\"ram_budget_mib\":" << format_fixed_double(static_cast<double>(cfg_.budget.ram_budget_bytes) / kMiB, 1) << ",";
    if (include_max_context) {
      oss << "\"max_context\":" << cfg_.quant_plan.context_tokens << ",";
    }
    oss << "\"mtp_max\":" << cfg_.mtp_max << ","
        << "\"default_effort\":" << json_string(reasoning_effort_name(cfg_.default_sampling.effort)) << ","
        << format_phase67_telemetry_fields_json(current_telemetry());
  }

  HttpResponse handle_health() const {
    HttpResponse resp{200, "OK", "application/json", {}};
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"engine\":\"strata-nemochonk\","
        << "\"version\":" << json_string(kEngineVersion) << ","
        << "\"model\":" << json_string(cfg_.model_id) << ",";
    append_common_status_fields(oss, false);
    oss << "}";
    resp.body = oss.str();
    return resp;
  }

  HttpResponse handle_status() const {
    HttpResponse resp{200, "OK", "application/json", {}};
    std::ostringstream oss;
    oss << "{\"service\":\"strata\",\"loaded\":true,\"status\":\"ok\","
        << "\"engine\":\"strata-nemochonk\","
        << "\"version\":" << json_string(kEngineVersion) << ","
        << "\"model\":" << json_string(cfg_.model_id) << ","
        << "\"arch\":\"nemochonk_95b\",";
    append_common_status_fields(oss, true);
    oss << "}";
    resp.body = oss.str();
    return resp;
  }

  HttpResponse handle_models() const {
    HttpResponse resp{};
    resp.status_code = 200;
    resp.status_text = "OK";
    resp.content_type = "application/json";
    std::ostringstream oss;
    oss << "{"
        << "\"object\":\"list\","
        << "\"data\":[{"
        << "\"id\":" << json_string(cfg_.model_id) << ","
        << "\"object\":\"model\","
        << "\"created\":1766016000,"
        << "\"owned_by\":\"mistralai\","
        << "\"architecture\":\"nemochonk-hybrid-72\","
        << "\"max_context_length\":" << cfg_.quant_plan.context_tokens << ","
        << "\"zero_ssd_feasible\":" << (plan_result_.zero_ssd_feasible ? "true" : "false")
        << "}]"
        << "}";
    resp.body = oss.str();
    return resp;
  }

  static uint32_t estimate_prompt_tokens(const std::vector<ChatMessage>& messages) {
    uint64_t chars = 0;
    for (const auto& m : messages) {
      chars += static_cast<uint64_t>(m.role.size()) + static_cast<uint64_t>(m.content.size()) + 4ULL;
    }
    const uint64_t est = std::max<uint64_t>(1ULL, (chars + 3ULL) / 4ULL);
    return static_cast<uint32_t>(std::min<uint64_t>(est, static_cast<uint64_t>(kMaxPositionEmbeddings)));
  }

  static std::string_view utf8_safe_prefix(std::string_view sv, size_t max_bytes) noexcept {
    if (sv.size() <= max_bytes) return sv;
    size_t len = max_bytes;
    while (len > 0U && (static_cast<unsigned char>(sv[len]) & 0xC0U) == 0x80U) --len;
    return sv.substr(0U, len);
  }

  std::vector<GenerationChunk> default_generate_chunks(const ChatCompletionRequest& req) const {
    const std::string effort_str(reasoning_effort_name(req.sampling.effort));
    const std::string& last_user = req.messages.back().content;
    std::string preview(utf8_safe_prefix(last_user, 64U));
    return {
        GenerationChunk{"[THI", 12.5, 2, 1},
        GenerationChunk{"NK]Analyzing request at effort=" + effort_str + " for: " + preview, 24.0, 2, 1},
        GenerationChunk{"[/THI", 35.0, 2, 1},
        GenerationChunk{"NK]\n", 42.0, 2, 1},
        GenerationChunk{"NemoChonk-Nano protocol ready (", 55.0, 2, 2},
        GenerationChunk{"effort=" + effort_str + ", zero_ssd=" +
                            (plan_result_.zero_ssd_feasible ? "true" : "false") + ").",
                        68.0, 2, 1},
    };
  }

  HttpResponse handle_chat_completions(std::string_view body) {
    ChatCompletionRequest creq{};
    std::string perr;
    if (!parse_chat_completion_request(body, cfg_.default_sampling, cfg_.mtp_max, creq, &perr)) {
      return make_json_error_response(400, perr);
    }

    const std::vector<std::string> warnings = audit_sampling_config(creq.sampling);
    const std::vector<GenerationChunk> chunks =
        generator_ ? generator_(creq) : default_generate_chunks(creq);

    const uint64_t seq = ++req_counter_;
    const std::string id = "chatcmpl-nemochonk-" + std::to_string(seq);
    const int64_t created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    ThinkStreamTracker tracker;
    AdaptiveMtpController mtp(std::min<uint32_t>(2U, creq.mtp_max), creq.mtp_max);

    ChatCompletionOutput out{};
    out.id = id;
    out.created = created;
    out.model = creq.model.empty() ? cfg_.model_id : creq.model;
    out.effort = creq.sampling.effort;
    out.audit_warnings = warnings;
    out.zero_ssd_feasible = plan_result_.zero_ssd_feasible;
    out.timings.prompt_tokens = estimate_prompt_tokens(creq.messages);

    std::string sse_stream;
    if (creq.stream) {
      sse_stream += format_sse_data_frame(
          format_sse_chunk_json(out.id, out.created, out.model, "{\"role\":\"assistant\"}"));
    }

    double last_ms = 0.0;
    uint32_t emitted_tokens = 0;
    for (const auto& ch : chunks) {
      if (ch.mtp_drafted > 0 && creq.mtp_max > 0) {
        const uint32_t d = std::min<uint32_t>(ch.mtp_drafted, creq.mtp_max);
        const uint32_t a = std::min<uint32_t>(ch.mtp_accepted, d);
        (void)mtp.observe(d, a);
      }
      std::string r_delta;
      std::string a_delta;
      tracker.feed(ch.text, ch.elapsed_ms, &r_delta, &a_delta);
      last_ms = std::max(last_ms, ch.elapsed_ms);

      if (!r_delta.empty()) {
        out.reasoning_content += r_delta;
        ++emitted_tokens;
        if (creq.stream) {
          sse_stream += format_sse_data_frame(format_sse_chunk_json(
              out.id, out.created, out.model,
              "{\"reasoning_content\":" + json_string(r_delta) + "}"));
        }
      }
      if (!a_delta.empty()) {
        out.content += a_delta;
        ++emitted_tokens;
        if (creq.stream) {
          sse_stream += format_sse_data_frame(format_sse_chunk_json(
              out.id, out.created, out.model,
              "{\"content\":" + json_string(a_delta) + "}"));
        }
      }
      if (emitted_tokens >= creq.sampling.max_tokens) {
        out.finish_reason = "length";
        break;
      }
    }

    if (out.finish_reason != "length") {
      std::string r_flush;
      std::string a_flush;
      tracker.flush(last_ms, &r_flush, &a_flush);
      if (!r_flush.empty()) {
        out.reasoning_content += r_flush;
        ++emitted_tokens;
        if (creq.stream) {
          sse_stream += format_sse_data_frame(format_sse_chunk_json(
              out.id, out.created, out.model,
              "{\"reasoning_content\":" + json_string(r_flush) + "}"));
        }
      }
      if (!a_flush.empty()) {
        out.content += a_flush;
        ++emitted_tokens;
        if (creq.stream) {
          sse_stream += format_sse_data_frame(format_sse_chunk_json(
              out.id, out.created, out.model,
              "{\"content\":" + json_string(a_flush) + "}"));
        }
      }
    }

    out.timings.ttft_first_token_ms =
        (tracker.ttft_first_token_ms() >= 0.0) ? tracker.ttft_first_token_ms() : 0.0;
    out.timings.ttft_first_visible_answer_ms =
        (tracker.ttft_first_visible_answer_ms() >= 0.0) ? tracker.ttft_first_visible_answer_ms() : last_ms;
    out.timings.total_ms = last_ms;
    out.timings.completion_tokens = emitted_tokens;
    out.timings.mtp_draft_k = (creq.mtp_max == 0) ? 0U : mtp.current_draft_k();
    out.timings.mtp_ema_accept_rate = mtp.ema_accept_rate();

    HttpResponse resp{};
    resp.status_code = 200;
    resp.status_text = "OK";
    if (creq.stream) {
      sse_stream += format_sse_data_frame(format_sse_chunk_json(
          out.id, out.created, out.model, "{}", out.finish_reason, &out.timings,
          &out.audit_warnings, out.effort));
      sse_stream += "data: [DONE]\n\n";
      resp.content_type = "text/event-stream";
      resp.is_sse = true;
      resp.body = std::move(sse_stream);
    } else {
      resp.content_type = "application/json";
      resp.body = format_chat_completion_json(out);
    }
    return resp;
  }

  ServerConfig cfg_;
  QuantCodecRegistry registry_;
  GenerateChunksFn generator_;
  ZeroSsdPlanResult plan_result_{};
  Phase67Telemetry telemetry_{};
  TelemetryProviderFn telemetry_provider_{};
  std::atomic<uint64_t> req_counter_{0};
};

} // namespace strata::nemochonk
