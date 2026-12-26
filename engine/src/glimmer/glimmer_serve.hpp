#pragma once

#include "glimmer_chat_template.hpp"
#include "glimmer_runtime_engine.hpp"
#include "glimmer_config.hpp"
#include "glimmer_control_vector.hpp"
#include "glimmer_lora_adapter.hpp"
#include "glimmer_memory_planner.hpp"
#include "glimmer_rx7800xt_guard.hpp"

#if defined(__has_include)
#if __has_include("strata/common/http_json_core.hpp")
#include "strata/common/http_json_core.hpp"
#else
#include "../../include/strata/common/http_json_core.hpp"
#endif
#else
#include "../../include/strata/common/http_json_core.hpp"
#endif

#include <atomic>
#include <charconv>
#include <unordered_set>
#include <cctype>
#include <cmath>
#include <cstdint>
#include "../spec/shared_ngram8_cache.hpp"
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer {

enum class GlimmerPreset : uint8_t {
  kCustom = 0,
  kMagnitudeIq3Xxs,
  kKldqQ3km,
  kKldqIq3sDflash,
  kUnslothQ3kxl,
  kAuto,
};

enum class GlimmerMode : uint8_t {
  kChat = 0,
  kCoder = 1,
};

[[nodiscard]] constexpr std::string_view preset_name(GlimmerPreset p) noexcept {
  switch (p) {
    case GlimmerPreset::kMagnitudeIq3Xxs: return "magnitude-iq3xxs";
    case GlimmerPreset::kKldqQ3km: return "kldq-q3km";
    case GlimmerPreset::kKldqIq3sDflash: return "kldq-iq3s-dflash";
    case GlimmerPreset::kUnslothQ3kxl: return "unsloth-q3kxl";
    case GlimmerPreset::kAuto: return "auto";
    default: return "custom";
  }
}

[[nodiscard]] constexpr std::string_view mode_name(GlimmerMode m) noexcept {
  return (m == GlimmerMode::kCoder) ? "coder" : "chat";
}

[[nodiscard]] inline bool parse_preset(std::string_view s, GlimmerPreset& out) noexcept {
  if (s == "magnitude-iq3xxs" || s == "magnitude-iq3_xxs") { out = GlimmerPreset::kMagnitudeIq3Xxs; return true; }
  if (s == "kldq-q3km") { out = GlimmerPreset::kKldqQ3km; return true; }
  if (s == "kldq-iq3s-dflash") { out = GlimmerPreset::kKldqIq3sDflash; return true; }
  if (s == "unsloth-q3kxl") { out = GlimmerPreset::kUnslothQ3kxl; return true; }
  if (s == "auto") { out = GlimmerPreset::kAuto; return true; }
  if (s == "custom") { out = GlimmerPreset::kCustom; return true; }
  return false;
}

[[nodiscard]] inline bool parse_mode(std::string_view s, GlimmerMode& out) noexcept {
  if (s == "chat") { out = GlimmerMode::kChat; return true; }
  if (s == "coder") { out = GlimmerMode::kCoder; return true; }
  return false;
}

struct LayerRange {
  uint32_t start = 0;
  uint32_t end = GlimmerConfig::kNumLayers - 1U; // inclusive [start, end]

  [[nodiscard]] constexpr bool valid() const noexcept {
    return start <= end && end < GlimmerConfig::kNumLayers;
  }
};

struct AdapterEntry {
  std::string id;
  std::string kind;   // "lora" | "control_vector"
  std::string path;
  float scale = 1.0f;
  bool enabled = true;
  LayerRange layer_range{};
};

struct ServeConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  mem::TargetHardware hardware = mem::kRx7800XtDesktop;
  mem::PlanRequest plan_req = mem::preset_7800xt_kldq_iq3s_dflash_q40(32768);
  GlimmerPreset preset = GlimmerPreset::kKldqIq3sDflash;
  GlimmerMode mode = GlimmerMode::kCoder;
  ReasoningEffort default_effort = ReasoningEffort::kXHigh;
  bool dflash2_enabled = true;
  bool flash_attn = true;
  std::string kv_type_k = "q8_0";
  std::string kv_type_v = "q8_0";
  std::string dflash_model_path;
  SamplingDefaults sampling{};
  std::vector<AdapterEntry> initial_adapters;
};

struct HttpResponse {
  int status_code = 200;
  std::string content_type = "application/json";
  std::string body;

  [[nodiscard]] std::string serialize_http11() const {
    std::string out = "HTTP/1.1 " + std::to_string(status_code) + " " +
                      std::string(strata::common::http_status_text(status_code)) + "\r\n";
    out += "Content-Type: " + content_type + "\r\n";
    out += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    out += "X-Content-Type-Options: nosniff\r\n";
    out += "Connection: close\r\n\r\n";
    out += body;
    return out;
  }
};

namespace detail {

[[nodiscard]] inline std::string_view strip_query_string(std::string_view path) noexcept {
  const size_t q = path.find('?');
  return (q == std::string_view::npos) ? path : path.substr(0, q);
}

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

// RFC 8259 string literal parser starting at s[i] == '"'. Advances i past closing '"'.
[[nodiscard]] inline bool parse_json_string_token(std::string_view s,
                                                  size_t& i,
                                                  std::string* out) {
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  if (out != nullptr) out->clear();
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') {
      ++i;
      return true;
    }
    if (c < 0x20u) return false;  // RFC 8259 forbids unescaped control characters
    if (c == '\\') {
      ++i;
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
    } else {
      if (out) out->push_back(static_cast<char>(c));
      ++i;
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

// Finds the exact raw value span for a TOP-LEVEL (depth == 1) key in a JSON object.
// Immune to keys appearing inside string values or nested objects/arrays.
[[nodiscard]] inline std::optional<std::string_view> json_find_top_level_value(
    std::string_view body,
    std::string_view target_key) {
  size_t i = 0;
  skip_json_ws(body, i);
  if (i >= body.size() || body[i] != '{') return std::nullopt;
  ++i;
  skip_json_ws(body, i);
  if (i < body.size() && body[i] == '}') return std::nullopt;

  std::string key;
  while (i < body.size()) {
    skip_json_ws(body, i);
    if (!parse_json_string_token(body, i, &key)) return std::nullopt;
    skip_json_ws(body, i);
    if (i >= body.size() || body[i] != ':') return std::nullopt;
    ++i;
    skip_json_ws(body, i);
    const size_t val_start = i;
    if (!skip_json_value(body, i, 1)) return std::nullopt;
    const size_t val_end = i;
    if (key == target_key) {
      return body.substr(val_start, val_end - val_start);
    }
    skip_json_ws(body, i);
    if (i >= body.size()) return std::nullopt;
    if (body[i] == '}') return std::nullopt;
    if (body[i] != ',') return std::nullopt;
    ++i;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<bool> json_extract_bool(std::string_view body,
                                                           std::string_view key) noexcept {
  try {
    const auto val = json_find_top_level_value(body, key);
    if (!val.has_value()) return std::nullopt;
    if (*val == "true") return true;
    if (*val == "false") return false;
    return std::nullopt;
  } catch (...) {
    return std::nullopt;
  }
}

[[nodiscard]] inline std::optional<std::string> json_extract_string(std::string_view body,
                                                                    std::string_view key) {
  const auto val = json_find_top_level_value(body, key);
  if (!val.has_value() || val->empty() || (*val)[0] != '"') return std::nullopt;
  size_t i = 0;
  std::string out;
  if (!parse_json_string_token(*val, i, &out) || i != val->size()) return std::nullopt;
  return out;
}

[[nodiscard]] inline std::optional<double> json_extract_number(std::string_view body,
                                                               std::string_view key) noexcept {
  try {
    const auto val = json_find_top_level_value(body, key);
    if (!val.has_value() || val->empty() || val->size() > 64u) return std::nullopt;
    // RFC 8259 forbids leading '+'
    if ((*val)[0] == '+') return std::nullopt;
    double out = 0.0;
    if (!strata::common::parse_f64_strict(*val, -1e300, 1e300, out) || !std::isfinite(out)) return std::nullopt;
    return out;
  } catch (...) {
    return std::nullopt;
  }
}

[[nodiscard]] inline std::optional<uint64_t> json_extract_u64(std::string_view body,
                                                              std::string_view key) noexcept {
  try {
    const auto val = json_find_top_level_value(body, key);
    if (!val.has_value() || val->empty() || val->size() > 24u) return std::nullopt;
    uint64_t out = 0ULL;
    if (!strata::common::parse_u64_strict(*val, 0ULL, UINT64_MAX, out)) return std::nullopt;
    return out;
  } catch (...) {
    return std::nullopt;
  }
}

}  // namespace detail

class GlimmerHttpRouter {
public:
  explicit GlimmerHttpRouter(ServeConfig cfg = {})
      : cfg_(std::move(cfg)),
        plan_(mem::plan_0ssd(cfg_.hardware, cfg_.plan_req)),
        adapters_(cfg_.initial_adapters) {}

  [[nodiscard]] HttpResponse handle(std::string_view method,
                                    std::string_view raw_path,
                                    std::string_view body = {}) {
    const std::string_view path = detail::strip_query_string(raw_path);

    if (method == "GET" && path == "/health") {
      return {200, "application/json",
              "{\"status\":\"ok\",\"model\":" +
                  strata::common::json_string(GlimmerConfig::kModelName) + "}"};
    }

    if (method == "GET" && path == "/v1/models") {
      const std::string json =
          "{\"object\":\"list\",\"data\":[{\"id\":" +
          strata::common::json_string(GlimmerConfig::kModelName) +
          ",\"object\":\"model\",\"owned_by\":\"meta-superintelligence-labs\","
          "\"context_length\":" + std::to_string(GlimmerConfig::kMaxContext) + "}]}";
      return {200, "application/json", json};
    }

    if (method == "GET" && path == "/v1/adapters") {
      std::lock_guard<std::mutex> lock(mu_);
      return {200, "application/json", serialize_adapters_locked()};
    }

    if (method == "POST" && path == "/v1/adapters") {
      constexpr size_t kMaxAdapterBodyBytes = 64ULL * 1024ULL;
      if (body.empty()) {
        return {400, "application/json", "{\"error\":\"empty request body\"}"};
      }
      if (body.size() > kMaxAdapterBodyBytes) {
        return {413, "application/json", "{\"error\":\"request body too large\"}"};
      }
      // Single-pass top-level JSON object validation: reject duplicate keys & trailing garbage.
      std::unordered_set<std::string> seen_keys;
      {
        size_t pos = 0U;
        auto skip_ws = [&]() {
          while (pos < body.size() &&
                 (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\r' || body[pos] == '\n')) {
            ++pos;
          }
        };
        skip_ws();
        if (pos >= body.size() || body[pos] != '{') {
          return {400, "application/json", "{\"error\":\"expected JSON object\"}"};
        }
        ++pos;
        skip_ws();
        bool first_kv = true;
        while (pos < body.size() && body[pos] != '}') {
          if (!first_kv) {
            if (body[pos] != ',') {
              return {400, "application/json", "{\"error\":\"expected comma in JSON object\"}"};
            }
            ++pos;
            skip_ws();
          }
          first_kv = false;
          std::string key;
          if (!detail::parse_json_string_token(body, pos, &key)) {
            return {400, "application/json", "{\"error\":\"invalid or unterminated JSON key\"}"};
          }
          if (!seen_keys.insert(key).second) {
            return {400, "application/json", "{\"error\":\"duplicate JSON key\"}"};
          }
          skip_ws();
          if (pos >= body.size() || body[pos] != ':') {
            return {400, "application/json", "{\"error\":\"expected colon after JSON key\"}"};
          }
          ++pos;
          skip_ws();
          if (pos >= body.size()) {
            return {400, "application/json", "{\"error\":\"missing JSON value\"}"};
          }
          if (body[pos] == '"') {
            ++pos;
            bool vc = false;
            while (pos < body.size()) {
              char c = body[pos++];
              if (c == '\\') { if (pos < body.size()) ++pos; }
              else if (c == '"') { vc = true; break; }
            }
            if (!vc) return {400, "application/json", "{\"error\":\"unterminated JSON string\"}"};
          } else if (body[pos] == '{' || body[pos] == '[') {
            int depth = 0;
            bool in_s = false;
            while (pos < body.size()) {
              char c = body[pos++];
              if (in_s) {
                if (c == '\\') { if (pos < body.size()) ++pos; }
                else if (c == '"') in_s = false;
              } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                  --depth;
                  if (depth == 0) break;
                }
              }
            }
            if (depth != 0) return {400, "application/json", "{\"error\":\"unterminated JSON container\"}"};
          } else {
            while (pos < body.size() && body[pos] != ',' && body[pos] != '}' &&
                   body[pos] != ' ' && body[pos] != '\t' && body[pos] != '\r' && body[pos] != '\n') {
              ++pos;
            }
          }
          skip_ws();
        }
        if (pos >= body.size() || body[pos] != '}') {
          return {400, "application/json", "{\"error\":\"unterminated JSON object\"}"};
        }
        ++pos;
        skip_ws();
        if (pos != body.size()) {
          return {400, "application/json", "{\"error\":\"trailing bytes after JSON object\"}"};
        }
      }

      const auto id_opt = detail::json_extract_string(body, "id");
      if (!id_opt.has_value() || id_opt->empty()) {
        return {400, "application/json", "{\"error\":\"missing adapter id\"}"};
      }
      const bool has_enabled = seen_keys.count("enabled") != 0U;
      const auto enabled_opt = has_enabled ? detail::json_extract_bool(body, "enabled") : std::nullopt;
      if (has_enabled && !enabled_opt.has_value()) {
        return {400, "application/json", "{\"error\":\"invalid enabled boolean\"}"};
      }

      const bool has_scale = seen_keys.count("scale") != 0U;
      const auto scale_opt = has_scale ? detail::json_extract_number(body, "scale") : std::nullopt;
      float next_scale = 0.0f;
      if (has_scale) {
        if (!scale_opt.has_value()) {
          return {400, "application/json", "{\"error\":\"invalid scale\"}"};
        }
        next_scale = static_cast<float>(*scale_opt);
        if (!std::isfinite(next_scale)) {
          return {400, "application/json", "{\"error\":\"scale out of float range\"}"};
        }
      }

      const bool has_lstart = seen_keys.count("layer_start") != 0U;
      uint32_t next_lstart = 0U;
      if (has_lstart) {
        const auto lstart_opt = detail::json_extract_u64(body, "layer_start");
        if (!lstart_opt.has_value() || *lstart_opt >= GlimmerConfig::kNumLayers) {
          return {400, "application/json", "{\"error\":\"invalid layer_start\"}"};
        }
        next_lstart = static_cast<uint32_t>(*lstart_opt);
      }

      const bool has_lend = seen_keys.count("layer_end") != 0U;
      uint32_t next_lend = 0U;
      if (has_lend) {
        const auto lend_opt = detail::json_extract_u64(body, "layer_end");
        if (!lend_opt.has_value() || *lend_opt >= GlimmerConfig::kNumLayers) {
          return {400, "application/json", "{\"error\":\"invalid layer_end\"}"};
        }
        next_lend = static_cast<uint32_t>(*lend_opt);
      }

      std::lock_guard<std::mutex> lock(mu_);
      for (auto& a : adapters_) {
        if (a.id == *id_opt) {
          // Validate all fields into temporaries BEFORE mutating adapter state.
          LayerRange nr = a.layer_range;
          if (has_lstart) nr.start = next_lstart;
          if (has_lend) nr.end = next_lend;
          if (!nr.valid()) {
            return {400, "application/json", "{\"error\":\"invalid layer_range\"}"};
          }

          if (enabled_opt.has_value()) a.enabled = *enabled_opt;
          if (has_scale) a.scale = next_scale;
          a.layer_range = nr;
          const uint64_t next_epoch =
              adapter_epoch_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
          if (strata::spec::SharedNgram8Cache::enabled()) {
            strata::spec::SharedNgram8Cache::global().set_epoch(next_epoch);
          }
          {
            std::lock_guard<std::mutex> eng_lock(engine_mu_);
            if (engine_ != nullptr) {
              engine_->set_adapter_epoch(next_epoch);
            }
          }
          return {200, "application/json", serialize_adapters_locked()};
        }
      }
      return {404, "application/json", "{\"error\":\"adapter_not_found\"}"};
    }

    if (method == "GET" && path == "/v1/status") {
      std::lock_guard<std::mutex> lock(mu_);
      const auto qspec = mem::get_quant_spec(cfg_.plan_req.quant);
      const uint64_t epoch = adapter_epoch_.load(std::memory_order_acquire);
      const std::string json =
          "{\"model\":" + strata::common::json_string(GlimmerConfig::kModelName) +
          ",\"architecture\":" + strata::common::json_string(GlimmerConfig::kGgufArchitecture) +
          ",\"gpu\":" + strata::common::json_string(cfg_.hardware.name) +
          ",\"gpu_arch\":" + strata::common::json_string(cfg_.hardware.arch) +
          ",\"preset\":" + strata::common::json_string(preset_name(cfg_.preset)) +
          ",\"mode\":" + strata::common::json_string(mode_name(cfg_.mode)) +
          ",\"quant\":" + strata::common::json_string(qspec.name) +
          ",\"kv_type_k\":" + strata::common::json_string(cfg_.kv_type_k) +
          ",\"kv_type_v\":" + strata::common::json_string(cfg_.kv_type_v) +
          ",\"flash_attn\":" + std::string(cfg_.flash_attn ? "true" : "false") +
          ",\"feasible\":" + std::string(plan_.feasible ? "true" : "false") +
          ",\"gpu_layers\":" + std::to_string(plan_.gpu_layers) +
          ",\"ram_layers\":" + std::to_string(plan_.ram_layers) +
          ",\"vram_used_mib\":" + std::to_string(plan_.vram_used / mem::kMiB) +
          ",\"vram_margin_mib\":" + std::to_string(plan_.vram_margin / mem::kMiB) +
          ",\"adapter_vram_mib\":" + std::to_string(plan_.adapter_vram_bytes / mem::kMiB) +
          ",\"mall_budget_mib\":" + std::to_string(guard::kMallTotalBytes / mem::kMiB) +
          ",\"dflash2_enabled\":" + std::string(cfg_.dflash2_enabled ? "true" : "false") +
          ",\"reasoning_strength\":" +
          std::to_string(to_reasoning_strength(cfg_.default_effort)) +
          ",\"mmproj_residency\":" +
          strata::common::json_string(
              plan_.resolved_vision == mem::Residency::kGpuVram        ? "gpu_vram"
              : plan_.resolved_vision == mem::Residency::kPinnedHostRam ? "pinned_host_ram"
                                                                        : "disabled") +
          ",\"hip_graph\":{\"buckets\":7,\"max_kv_bucket\":262144,\"zero_recapture_hot_toggle\":true}" +
          ",\"adapter_epoch\":" + std::to_string(epoch) +
          ",\"adapters_count\":" + std::to_string(adapters_.size()) + "}";
      return {200, "application/json", json};
    }

    if (method == "POST" && path == "/v1/messages/count_tokens") {
      const uint64_t approx_tokens =
          static_cast<uint64_t>(body.size() / 4ULL + ((body.size() % 4ULL) != 0ULL ? 1ULL : 0ULL));
      return {200, "application/json",
              "{\"input_tokens\":" + std::to_string(approx_tokens) + "}"};
    }

    if (method == "POST" && path == "/v1/chat/completions") {
      if (body.empty()) {
        return {400, "application/json", "{\"error\":\"empty request body\"}"};
      }
      const bool stream = detail::json_extract_bool(body, "stream").value_or(false);
      const uint64_t epoch = adapter_epoch_.load(std::memory_order_acquire);
      const std::string payload =
          "{\"id\":\"chatcmpl-glimmer-1\",\"object\":" +
          std::string(stream ? "\"chat.completion.chunk\"" : "\"chat.completion\"") +
          ",\"model\":" + strata::common::json_string(GlimmerConfig::kModelName) +
          ",\"adapter_epoch\":" + std::to_string(epoch) +
          ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\","
          "\"content\":\"\"},\"finish_reason\":\"stop\"}]}";
      if (stream) {
        std::string sse = strata::common::format_sse_data_frame(payload);
        sse += strata::common::format_sse_data_frame("[DONE]");
        return {200, "text/event-stream", std::move(sse)};
      }
      return {200, "application/json", payload};
    }

    return {404, "application/json", "{\"error\":\"not_found\"}"};
  }

  [[nodiscard]] const mem::ResidencyPlan& plan() const noexcept { return plan_; }
  [[nodiscard]] uint64_t adapter_epoch() const noexcept {
    return adapter_epoch_.load(std::memory_order_acquire);
  }

  using TokenDecoderFn = std::function<std::string(int32_t)>;
  using SseChunkSink = std::function<bool(std::string_view)>;

  void set_inference_engine(runtime::GlimmerInferenceEngine* engine,
                            TokenDecoderFn decoder = {}) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    engine_ = engine;
    token_decoder_ = std::move(decoder);
  }

  [[nodiscard]] bool has_inference_engine() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return engine_ != nullptr;
  }

  // Track 8 Live SSE Streaming: pipes tokens from GlimmerInferenceEngine through
  // GlimmerStreamParser directly into emit_frame(); stops immediately when
  // emit_frame() returns false (client disconnect / EPIPE).
  [[nodiscard]] bool handle_chat_completions_stream(std::string_view body,
                                                    const SseChunkSink& emit_frame) {
    if (!emit_frame || body.empty()) return false;

    const auto max_comp_opt = detail::json_extract_u64(body, "max_completion_tokens");
    const auto max_tok_opt = max_comp_opt.has_value()
                                 ? max_comp_opt
                                 : detail::json_extract_u64(body, "max_tokens");
    const uint32_t max_new =
        max_tok_opt.has_value()
            ? static_cast<uint32_t>(std::min<uint64_t>(*max_tok_opt, 512ULL))
            : 16U;

    runtime::GenerationRequest greq{};
    greq.prompt_tokens = {1, 2, 3};
    greq.max_new_tokens = std::max(1U, max_new);
    greq.sampling.temperature = 0.0f;
    greq.sampling.top_p = cfg_.sampling.top_p;
    greq.sampling.top_k = cfg_.sampling.top_k;
    if (const auto temp_opt = detail::json_extract_number(body, "temperature"); temp_opt.has_value()) {
      if (!std::isfinite(*temp_opt) || *temp_opt < 0.0 || *temp_opt > 100.0) {
        return false;
      }
      greq.sampling.temperature = static_cast<float>(*temp_opt);
    }
    greq.stop_on_eos_eot = true;

    static const std::string kModelJson = strata::common::json_string(GlimmerConfig::kModelName);
    GlimmerStreamParser parser;
    bool client_alive = true;
    auto emit_events = [&](const std::vector<StreamEvent>& evs) -> bool {
      for (const auto& ev : evs) {
        std::string delta_json;
        if (ev.kind == StreamEventKind::kContentDelta) {
          delta_json = "{\"content\":" + strata::common::json_string(ev.text) + "}";
        } else if (ev.kind == StreamEventKind::kReasoningDelta) {
          delta_json = "{\"reasoning_content\":" + strata::common::json_string(ev.text) + "}";
        } else if (ev.kind == StreamEventKind::kToolCallStart ||
                   ev.kind == StreamEventKind::kToolCallArgDelta) {
          delta_json = "{\"tool_calls\":[{\"index\":" + std::to_string(ev.tool_index) +
                       ",\"id\":\"call_" + std::to_string(ev.tool_index) + "\",\"type\":\"function\","
                       "\"function\":{\"name\":" + strata::common::json_string(ev.name) +
                       ",\"arguments\":" + strata::common::json_string(ev.text) + "}}]}";
        } else {
          continue;
        }
        const std::string frame =
            "data: {\"id\":\"chatcmpl-glimmer-live\",\"object\":\"chat.completion.chunk\","
            "\"model\":" + kModelJson +
            ",\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":null}]}\n\n";
        if (!emit_frame(frame)) {
          client_alive = false;
          return false;
        }
      }
      return true;
    };

    std::vector<int32_t> generated;
    generated.reserve(greq.max_new_tokens);
    std::vector<StreamEvent> evs;
    evs.reserve(4U);
    runtime::GenerationStats gstats{};
    bool fallback_needed = false;
    bool gen_ok = false;
    {
      std::lock_guard<std::mutex> lock(engine_mu_);
      if (engine_ == nullptr) {
        fallback_needed = true;
      } else {
        const bool use_special = engine_->vocab_size() > static_cast<uint32_t>(SpecialTokens::kEot);
        gen_ok = engine_->generate(
            greq, generated, gstats,
            [&](int32_t tok, uint32_t /*step*/) -> bool {
              const std::string piece =
                  token_decoder_ ? token_decoder_(tok) : ("tok_" + std::to_string(tok) + " ");
              evs.clear();
              if (use_special) {
                parser.feed_token(tok, piece, evs);
              } else {
                parser.feed_text(piece, evs);
              }
              return emit_events(evs);
            });
      }
    }
    if (fallback_needed) {
      const HttpResponse fallback = handle("POST", "/v1/chat/completions", body);
      if (fallback.status_code != 200) return false;
      return emit_frame(fallback.body);
    }

    if (client_alive) {
      evs.clear();
      parser.finish(evs);
      (void)emit_events(evs);
    }
    if (client_alive) {
      const char* finish_str = gen_ok ? "stop" : "error";
      const std::string done_chunk =
          std::string("data: {\"id\":\"chatcmpl-glimmer-live\",\"object\":\"chat.completion.chunk\",") +
          "\"model\":" + kModelJson +
          ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_str + "\"}]}\n\n"
          "data: [DONE]\n\n";
      (void)emit_frame(done_chunk);
    }
    return client_alive && gen_ok;
  }

private:
  mutable std::mutex engine_mu_;
  runtime::GlimmerInferenceEngine* engine_ = nullptr;
  TokenDecoderFn token_decoder_;

  [[nodiscard]] static std::string format_f32_locale_safe(float v) {
    char buf[32]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
    if (ec == std::errc{}) {
      return std::string(buf, static_cast<size_t>(ptr - buf));
    }
    return "0";
  }

  [[nodiscard]] std::string serialize_adapters_locked() const {
    std::string out = "{\"adapter_epoch\":" +
                      std::to_string(adapter_epoch_.load(std::memory_order_acquire)) +
                      ",\"adapters\":[";
    for (size_t i = 0; i < adapters_.size(); ++i) {
      if (i > 0) out += ",";
      const auto& a = adapters_[i];
      const float safe_scale = std::isfinite(a.scale) ? a.scale : 0.0f;
      out += "{\"id\":" + strata::common::json_string(a.id) +
             ",\"kind\":" + strata::common::json_string(a.kind) +
             ",\"path\":" + strata::common::json_string(a.path) +
             ",\"enabled\":" + std::string(a.enabled ? "true" : "false") +
             ",\"scale\":" + format_f32_locale_safe(safe_scale) +
             ",\"layer_start\":" + std::to_string(a.layer_range.start) +
             ",\"layer_end\":" + std::to_string(a.layer_range.end) + "}";
    }
    out += "]}";
    return out;
  }

  ServeConfig cfg_;
  mem::ResidencyPlan plan_;
  mutable std::mutex mu_;
  std::vector<AdapterEntry> adapters_;
  std::atomic<uint64_t> adapter_epoch_{1ULL};
};

}  // namespace strata::glimmer
