#pragma once

#include "nemochonk_config.hpp"
#if __has_include("strata/common/http_json_core.hpp")
#include "strata/common/http_json_core.hpp"
#else
#include "../../include/strata/common/http_json_core.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Mistral 5 Nano (Tekken v15) control tokens & sampling constants.
inline constexpr std::string_view kTekkenBos = "<s>";
inline constexpr std::string_view kTekkenEos = "</s>";
inline constexpr std::string_view kTagSystemPromptOpen = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kTagSystemPromptClose = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kTagInstOpen = "[INST]";
inline constexpr std::string_view kTagInstClose = "[/INST]";
inline constexpr std::string_view kTagAvailableToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kTagAvailableToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kTagToolCallsOpen = "[TOOL_CALLS]";
inline constexpr std::string_view kTagToolCallsClose = "[/TOOL_CALLS]";
inline constexpr std::string_view kTagToolArgs = "[ARGS]";
inline constexpr std::string_view kTagToolCallId = "[CALL_ID]";
inline constexpr std::string_view kTagToolResultsOpen = "[TOOL_RESULTS]";
inline constexpr std::string_view kTagToolResultsClose = "[/TOOL_RESULTS]";
inline constexpr std::string_view kTagThinkOpen = "[THINK]";
inline constexpr std::string_view kTagThinkClose = "[/THINK]";

inline constexpr uint32_t kMinHighEffortMaxTokens = 4096U;
inline constexpr float kRecommendedTopP = 1.0f;
inline constexpr float kRecommendedMinP = 0.005f;
inline constexpr float kSamplingFloatEps = 1e-4f;

namespace m5_detail {

inline std::string escape_json_str(std::string_view s) {
  return strata::common::json_escape(s);
}

inline std::string quote_json_str(std::string_view s) {
  return strata::common::json_string(s);
}

inline std::string to_ascii_lower(std::string_view sv) {
  return strata::common::ascii_lower(sv);
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1U);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1U);
  return sv;
}

inline size_t utf8_char_len(unsigned char b) noexcept {
  if ((b & 0x80U) == 0U) return 1U;
  if ((b & 0xE0U) == 0xC0U) return 2U;
  if ((b & 0xF0U) == 0xE0U) return 3U;
  if ((b & 0xF8U) == 0xF0U) return 4U;
  return 1U;
}

inline size_t trailing_incomplete_utf8_bytes(std::string_view sv) noexcept {
  const size_t max_back = std::min<size_t>(sv.size(), 3U);
  for (size_t back = 1U; back <= max_back; ++back) {
    const unsigned char b = static_cast<unsigned char>(sv[sv.size() - back]);
    if ((b & 0xC0U) == 0x80U) continue;
    return (utf8_char_len(b) > back) ? back : 0U;
  }
  return 0U;
}

inline std::vector<uint32_t> decode_utf8_codepoints(std::string_view sv) {
  std::vector<uint32_t> cps;
  cps.reserve(sv.size());
  for (size_t i = 0; i < sv.size();) {
    const unsigned char b0 = static_cast<unsigned char>(sv[i]);
    if ((b0 & 0x80U) == 0U) {
      cps.push_back(b0);
      ++i;
      continue;
    }
    const size_t len = utf8_char_len(b0);
    bool ok = (len >= 2U && i + len <= sv.size());
    for (size_t k = 1U; ok && k < len; ++k) {
      if ((static_cast<unsigned char>(sv[i + k]) & 0xC0U) != 0x80U) ok = false;
    }
    if (!ok) {
      cps.push_back(0xFFFDU);
      ++i;
      continue;
    }
    uint32_t cp = b0 & ((len == 2U) ? 0x1FU : (len == 3U ? 0x0FU : 0x07U));
    for (size_t k = 1U; k < len; ++k) {
      cp = (cp << 6U) | static_cast<uint32_t>(static_cast<unsigned char>(sv[i + k]) & 0x3FU);
    }
    const bool overlong =
        (len == 2U && cp < 0x80U) || (len == 3U && cp < 0x800U) || (len == 4U && cp < 0x10000U);
    const bool surrogate = (cp >= 0xD800U && cp <= 0xDFFFU);
    if (overlong || surrogate || cp > 0x10FFFFU) {
      cps.push_back(0xFFFDU);
      ++i;
      continue;
    }
    cps.push_back(cp);
    i += len;
  }
  return cps;
}

inline void encode_utf8_codepoint(uint32_t cp, std::string& out) {
  if ((cp >= 0xD800U && cp <= 0xDFFFU) || cp > 0x10FFFFU) cp = 0xFFFDU;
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

inline size_t longest_proper_prefix_suffix(std::string_view text, std::string_view tag) noexcept {
  if (text.empty() || tag.size() <= 1U) return 0U;
  const size_t max_len = std::min(text.size(), tag.size() - 1U);
  for (size_t len = max_len; len > 0U; --len) {
    if (text.substr(text.size() - len) == tag.substr(0U, len)) return len;
  }
  return 0U;
}

inline size_t compute_safe_emit_len(std::string_view buf,
                                    std::initializer_list<std::string_view> tags) noexcept {
  size_t hold = 0U;
  for (std::string_view tag : tags) hold = std::max(hold, longest_proper_prefix_suffix(buf, tag));
  if (hold >= buf.size()) return 0U;
  const size_t cand = buf.size() - hold;
  const size_t utf8_hold = trailing_incomplete_utf8_bytes(buf.substr(0U, cand));
  return (utf8_hold < cand) ? (cand - utf8_hold) : 0U;
}

// Lightweight strict JSON parser for extracting [TOOL_CALLS] objects/arrays without external deps.
class ToolJsonScanner {
 public:
  explicit ToolJsonScanner(std::string_view src) noexcept : src_(src) {}

  void skip_ws() noexcept {
    while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
  }
  bool eof() const noexcept { return pos_ >= src_.size(); }
  char peek() const noexcept { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }
  size_t pos() const noexcept { return pos_; }

  bool consume(char expected) noexcept {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (pos_ >= src_.size() || src_[pos_] != '"') return false;
    ++pos_;
    out.clear();
    while (pos_ < src_.size()) {
      const char c = src_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= src_.size()) return false;
      switch (src_[pos_++]) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0U;
          if (!parse_hex4(pos_, cp)) return false;
          pos_ += 4U;
          if (cp >= 0xD800U && cp <= 0xDBFFU) {
            bool paired = false;
            if (pos_ + 6U <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1U] == 'u') {
              uint32_t low = 0U;
              if (parse_hex4(pos_ + 2U, low) && low >= 0xDC00U && low <= 0xDFFFU) {
                pos_ += 6U;
                cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                paired = true;
              }
            }
            if (!paired) cp = 0xFFFDU;
          } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
            cp = 0xFFFDU;
          }
          encode_utf8_codepoint(cp, out);
          break;
        }
        default: return false;
      }
    }
    return false;
  }

  bool capture_raw_value(std::string& raw_out, int depth = 0) {
    if (depth > 64) return false;
    skip_ws();
    if (pos_ >= src_.size()) return false;
    const size_t start = pos_;
    const char c = src_[pos_];
    if (c == '"') {
      std::string dummy;
      if (!parse_string(dummy)) return false;
      raw_out.assign(src_.substr(start, pos_ - start));
      return true;
    }
    if (c == '{' || c == '[') {
      const char close_ch = (c == '{') ? '}' : ']';
      ++pos_;
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == close_ch) {
        ++pos_;
        raw_out.assign(src_.substr(start, pos_ - start));
        return true;
      }
      while (pos_ < src_.size()) {
        std::string tmp;
        if (c == '{' && (!parse_string(tmp) || !consume(':'))) return false;
        if (!capture_raw_value(tmp, depth + 1)) return false;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ',') {
          ++pos_;
          continue;
        }
        if (pos_ < src_.size() && src_[pos_] == close_ch) {
          ++pos_;
          raw_out.assign(src_.substr(start, pos_ - start));
          return true;
        }
        return false;
      }
      return false;
    }
    while (pos_ < src_.size()) {
      const char ch = src_[pos_];
      if (ch == ',' || ch == '}' || ch == ']' || std::isspace(static_cast<unsigned char>(ch))) break;
      ++pos_;
    }
    if (pos_ == start) return false;
    raw_out.assign(src_.substr(start, pos_ - start));
    return true;
  }

 private:
  bool parse_hex4(size_t offset, uint32_t& out) const noexcept {
    if (offset + 4U > src_.size()) return false;
    uint32_t cp = 0U;
    for (size_t k = 0U; k < 4U; ++k) {
      const char h = src_[offset + k];
      uint32_t v = 0U;
      if (h >= '0' && h <= '9') v = static_cast<uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') v = static_cast<uint32_t>(10 + (h - 'a'));
      else if (h >= 'A' && h <= 'F') v = static_cast<uint32_t>(10 + (h - 'A'));
      else return false;
      cp = (cp << 4U) | v;
    }
    out = cp;
    return true;
  }

  std::string_view src_;
  size_t pos_ = 0U;
};

} // namespace m5_detail

// Reasoning effort controller (low / medium / high / max).
enum class Mistral5Effort : uint8_t { Low = 0, Medium = 1, High = 2, Max = 3 };

inline bool parse_mistral5_effort(std::string_view s, Mistral5Effort& out) {
  static constexpr std::array<std::pair<std::string_view, Mistral5Effort>, 4> kMap = {{
      {"low", Mistral5Effort::Low},
      {"medium", Mistral5Effort::Medium},
      {"high", Mistral5Effort::High},
      {"max", Mistral5Effort::Max},
  }};
  const std::string low = m5_detail::to_ascii_lower(m5_detail::trim_ascii_ws(s));
  for (const auto& [name, val] : kMap) {
    if (low == name) {
      out = val;
      return true;
    }
  }
  return false;
}

inline std::string_view mistral5_effort_name(Mistral5Effort e) noexcept {
  static constexpr std::array<std::string_view, 4> kNames = {"low", "medium", "high", "max"};
  const size_t idx = static_cast<size_t>(e);
  return (idx < kNames.size()) ? kNames[idx] : kNames[0];
}

inline ReasoningEffort to_config_reasoning_effort(Mistral5Effort e) noexcept {
  if (e == Mistral5Effort::High) return ReasoningEffort::High;
  if (e == Mistral5Effort::Max) return ReasoningEffort::Max;
  return ReasoningEffort::Low;
}

inline Mistral5Effort from_config_reasoning_effort(ReasoningEffort e) noexcept {
  if (e == ReasoningEffort::High) return Mistral5Effort::High;
  if (e == ReasoningEffort::Max) return Mistral5Effort::Max;
  return Mistral5Effort::Low;
}

struct Mistral5SamplingRequest {
  Mistral5Effort effort = Mistral5Effort::Low;
  float temperature = 1.0f;
  float top_p = kRecommendedTopP;
  float min_p = kRecommendedMinP;
  uint32_t max_tokens = 4096U;
};

struct EffortPolicyDecision {
  Mistral5SamplingRequest effective{};
  uint32_t suggested_think_budget = 512U;
  bool max_tokens_adjusted = false;
  bool sampling_adjusted = false;
  bool compliant = true;
  std::vector<std::string> warnings;
};

class Mistral5EffortController {
 public:
  static uint32_t recommended_think_budget(Mistral5Effort effort) noexcept {
    static constexpr std::array<uint32_t, 4> kBudgets = {512U, 2048U, 4096U, 16384U};
    const size_t idx = static_cast<size_t>(effort);
    return (idx < kBudgets.size()) ? kBudgets[idx] : 512U;
  }

  static bool requires_4096_guard(Mistral5Effort effort) noexcept {
    return effort == Mistral5Effort::High || effort == Mistral5Effort::Max;
  }

  static EffortPolicyDecision audit(const Mistral5SamplingRequest& req) {
    EffortPolicyDecision dec{};
    dec.effective = req;
    dec.suggested_think_budget = recommended_think_budget(req.effort);
    if (requires_4096_guard(req.effort) && req.max_tokens < kMinHighEffortMaxTokens) {
      dec.compliant = false;
      dec.warnings.emplace_back(
          "high/max reasoning effort requires max_tokens >= 4096 to avoid exhausting budget inside [THINK].");
    }
    if (!near_eq(req.top_p, kRecommendedTopP)) {
      dec.compliant = false;
      dec.warnings.emplace_back(
          "Recommended top_p for Mistral 5 Nano is 1.0; top_p < 1.0 can trigger repetitive loops.");
    }
    if (!near_eq(req.min_p, kRecommendedMinP)) {
      dec.compliant = false;
      dec.warnings.emplace_back("Recommended min_p for Mistral 5 Nano is 0.005.");
    }
    return dec;
  }

  static EffortPolicyDecision apply(const Mistral5SamplingRequest& req,
                                    bool enforce_recommended_sampling = true) {
    EffortPolicyDecision dec = audit(req);
    if (requires_4096_guard(req.effort) && dec.effective.max_tokens < kMinHighEffortMaxTokens) {
      dec.effective.max_tokens = kMinHighEffortMaxTokens;
      dec.max_tokens_adjusted = true;
    }
    if (enforce_recommended_sampling) {
      if (!near_eq(dec.effective.top_p, kRecommendedTopP)) {
        dec.effective.top_p = kRecommendedTopP;
        dec.sampling_adjusted = true;
      }
      if (!near_eq(dec.effective.min_p, kRecommendedMinP)) {
        dec.effective.min_p = kRecommendedMinP;
        dec.sampling_adjusted = true;
      }
    }
    if (!std::isfinite(dec.effective.temperature) || dec.effective.temperature < 0.0f) {
      dec.effective.temperature = 1.0f;
      dec.sampling_adjusted = true;
    }
    dec.compliant = !dec.max_tokens_adjusted && !dec.sampling_adjusted && dec.warnings.empty();
    return dec;
  }

 private:
  static bool near_eq(float v, float target) noexcept {
    return std::isfinite(v) && std::fabs(v - target) <= kSamplingFloatEps;
  }
};

// Mistral 5 Nano (Tekken v15) chat template formatter.
struct Mistral5ToolDefinition {
  std::string name;
  std::string description;
  std::string parameters_json = "{}";
};

struct Mistral5ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json = "{}";
};

struct Mistral5ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<Mistral5ToolCall> tool_calls;
  std::string tool_call_id;
  std::string name;
};

struct Mistral5FormatOptions {
  bool include_bos = true;
  bool include_assistant_reasoning = false;
  std::vector<Mistral5ToolDefinition> available_tools;
  std::optional<Mistral5Effort> effort_hint;
};

class Mistral5ChatFormatter {
 public:
  static std::string format_available_tools(const std::vector<Mistral5ToolDefinition>& tools) {
    if (tools.empty()) return {};
    std::string out(kTagAvailableToolsOpen);
    out.push_back('[');
    for (size_t i = 0; i < tools.size(); ++i) {
      if (i > 0U) out.push_back(',');
      const auto& t = tools[i];
      std::string validated_params = "{}";
      const std::string_view params = m5_detail::trim_ascii_ws(t.parameters_json);
      if (!params.empty()) {
        m5_detail::ToolJsonScanner sc(params);
        std::string captured;
        if (sc.capture_raw_value(captured)) {
          sc.skip_ws();
          if (sc.eof()) validated_params = sanitize_control_tags(captured);
        }
      }
      out += "{\"type\":\"function\",\"function\":{\"name\":";
      out += m5_detail::quote_json_str(sanitize_control_tags(t.name));
      out += ",\"description\":";
      out += m5_detail::quote_json_str(sanitize_control_tags(t.description));
      out += ",\"parameters\":";
      out += validated_params;
      out += "}}";
    }
    out.push_back(']');
    out += kTagAvailableToolsClose;
    return out;
  }

  static std::string format_tool_calls_block(const std::vector<Mistral5ToolCall>& calls) {
    if (calls.empty()) return {};
    std::string out(kTagToolCallsOpen);
    out.push_back('[');
    for (size_t i = 0; i < calls.size(); ++i) {
      if (i > 0U) out.push_back(',');
      const auto& c = calls[i];
      std::string validated_args = "{}";
      const std::string_view args = m5_detail::trim_ascii_ws(c.arguments_json);
      if (!args.empty()) {
        m5_detail::ToolJsonScanner sc(args);
        std::string captured;
        if (sc.capture_raw_value(captured)) {
          sc.skip_ws();
          if (sc.eof()) validated_args = sanitize_control_tags(captured);
        }
      }
      out += "{\"name\":";
      out += m5_detail::quote_json_str(sanitize_control_tags(c.name));
      out += ",\"arguments\":";
      out += validated_args;
      if (!c.id.empty()) {
        out += ",\"id\":";
        out += m5_detail::quote_json_str(sanitize_control_tags(c.id));
      }
      out.push_back('}');
    }
    out.push_back(']');
    return out;
  }

  static std::string format_tool_results_block(const std::vector<const Mistral5ChatMessage*>& tool_msgs) {
    if (tool_msgs.empty()) return {};
    std::string out(kTagToolResultsOpen);
    out.push_back('[');
    for (size_t i = 0; i < tool_msgs.size(); ++i) {
      if (i > 0U) out.push_back(',');
      const auto* m = tool_msgs[i];
      out.push_back('{');
      bool first = true;
      auto field = [&](std::string_view k, std::string_view v) {
        if (!first) out.push_back(',');
        out.push_back('"');
        out += k;
        out += "\":";
        out += m5_detail::quote_json_str(v);
        first = false;
      };
      if (!m->tool_call_id.empty()) field("call_id", sanitize_control_tags(m->tool_call_id));
      if (!m->name.empty()) field("name", sanitize_control_tags(m->name));
      field("content", sanitize_control_tags(m->content));
      out.push_back('}');
    }
    out.push_back(']');
    out += kTagToolResultsClose;
    return out;
  }

  static std::string format_prompt(const std::vector<Mistral5ChatMessage>& messages,
                                   const Mistral5FormatOptions& opts = {}) {
    std::string out;
    out.reserve(512U);
    if (opts.include_bos) out += kTekkenBos;

    std::string system_text;
    for (const auto& msg : messages) {
      if (m5_detail::to_ascii_lower(msg.role) == "system") {
        if (!system_text.empty() && !msg.content.empty()) system_text += "\n\n";
        system_text += msg.content;
      }
    }
    if (opts.effort_hint.has_value()) {
      if (!system_text.empty()) system_text += "\n";
      system_text += "Reasoning effort: ";
      system_text += mistral5_effort_name(*opts.effort_hint);
    }
    if (!system_text.empty()) {
      out += kTagSystemPromptOpen;
      out += system_text;
      out += kTagSystemPromptClose;
    }
    if (!opts.available_tools.empty()) out += format_available_tools(opts.available_tools);

    for (size_t i = 0; i < messages.size();) {
      const std::string role = m5_detail::to_ascii_lower(messages[i].role);
      if (role == "system") {
        ++i;
      } else if (role == "tool") {
        std::vector<const Mistral5ChatMessage*> batch;
        while (i < messages.size() && m5_detail::to_ascii_lower(messages[i].role) == "tool") {
          batch.push_back(&messages[i++]);
        }
        out += format_tool_results_block(batch);
      } else if (role == "assistant") {
        if (opts.include_assistant_reasoning && !messages[i].reasoning_content.empty()) {
          out += kTagThinkOpen;
          out += messages[i].reasoning_content;
          out += kTagThinkClose;
        }
        out += messages[i].content;
        if (!messages[i].tool_calls.empty()) out += format_tool_calls_block(messages[i].tool_calls);
        out += kTekkenEos;
        ++i;
      } else {
        out += kTagInstOpen;
        out += sanitize_control_tags(messages[i].content);
        out += kTagInstClose;
        ++i;
      }
    }
    return out;
  }

 private:
  static std::string sanitize_control_tags(std::string_view text) {
    static constexpr std::array<std::string_view, 14U> kControlTags = {
        kTekkenBos, kTekkenEos, kTagInstOpen, kTagInstClose,
        kTagSystemPromptOpen, kTagSystemPromptClose,
        kTagThinkOpen, kTagThinkClose,
        kTagAvailableToolsOpen, kTagAvailableToolsClose,
        kTagToolCallsOpen, kTagToolCallsClose,
        kTagToolResultsOpen, kTagToolResultsClose,
    };
    std::string out;
    out.reserve(text.size());
    size_t cursor = 0;
    while (cursor < text.size()) {
      const size_t pos = text.find_first_of("[<", cursor);
      if (pos == std::string_view::npos) {
        out.append(text.substr(cursor));
        break;
      }
      out.append(text.substr(cursor, pos-cursor+1));
      for (auto tag : kControlTags) {
        if (text.substr(pos, tag.size()) == tag) {
          out.push_back(' ');
          break;
        }
      }
      cursor = pos+1;
    }
    return out;
  }
};

// Streaming [THINK] & [TOOL_CALLS] state-machine parser (UTF-8 safe).
struct Mistral5StreamDelta {
  std::string reasoning_content;
  std::string content;
  std::vector<Mistral5ToolCall> tool_calls;
  bool eos_seen = false;
};

class Mistral5StreamParser {
 public:
  enum class State : uint8_t { Content = 0, Reasoning = 1, ToolCalls = 2 };

  State state() const noexcept { return state_; }
  bool eos_seen() const noexcept { return eos_seen_; }
  const std::string& accumulated_reasoning() const noexcept { return total_reasoning_; }
  const std::string& accumulated_content() const noexcept { return total_content_; }
  const std::vector<Mistral5ToolCall>& accumulated_tool_calls() const noexcept { return total_tool_calls_; }

  void reset() {
    state_ = State::Content;
    eos_seen_ = false;
    pending_.clear();
    tool_calls_buf_.clear();
    tool_in_string_ = tool_escaped_ = false;
    total_reasoning_.clear();
    total_content_.clear();
    total_tool_calls_.clear();
  }

  Mistral5StreamDelta feed(std::string_view chunk) {
    Mistral5StreamDelta delta{};
    if (!chunk.empty() && !eos_seen_) {
      pending_.append(chunk.data(), chunk.size());
      drain(delta, /*is_flush=*/false);
    }
    delta.eos_seen = eos_seen_;
    return delta;
  }

  Mistral5StreamDelta flush() {
    Mistral5StreamDelta delta{};
    drain(delta, /*is_flush=*/true);
    if (state_ == State::ToolCalls && !tool_calls_buf_.empty()) finalize_tool_calls(delta);
    delta.eos_seen = eos_seen_;
    return delta;
  }

  static std::vector<Mistral5ToolCall> parse_tool_calls_payload(std::string_view payload) {
    std::vector<Mistral5ToolCall> calls;
    const std::string_view trimmed = m5_detail::trim_ascii_ws(payload);
    if (trimmed.empty()) return calls;

    if (trimmed.front() == '[' || trimmed.front() == '{') {
      if (parse_json_tool_calls(trimmed, calls) && !calls.empty()) return calls;
      calls.clear();
    }

    auto find_unquoted_sep = [&](size_t start) -> size_t {
      bool in_str = false;
      bool esc = false;
      for (size_t i = start; i < trimmed.size(); ++i) {
        const char ch = trimmed[i];
        if (in_str) {
          if (esc) esc = false;
          else if (ch == '\\') esc = true;
          else if (ch == '"') in_str = false;
          continue;
        }
        if (ch == '"') {
          in_str = true;
        } else if (i + kTagToolCallsOpen.size() <= trimmed.size() &&
                   trimmed.compare(i, kTagToolCallsOpen.size(), kTagToolCallsOpen) == 0) {
          return i;
        }
      }
      return std::string_view::npos;
    };
    for (size_t offset = 0; offset < trimmed.size();) {
      const size_t next_sep = find_unquoted_sep(offset);
      const std::string_view s = m5_detail::trim_ascii_ws(
          (next_sep == std::string_view::npos) ? trimmed.substr(offset)
                                               : trimmed.substr(offset, next_sep - offset));
      if (const size_t args_pos = s.find(kTagToolArgs); !s.empty() && args_pos != std::string_view::npos) {
        Mistral5ToolCall tc{};
        const std::string_view head = s.substr(0U, args_pos);
        if (const size_t id_pos = head.find(kTagToolCallId); id_pos != std::string_view::npos) {
          tc.name = std::string(m5_detail::trim_ascii_ws(head.substr(0U, id_pos)));
          tc.id = std::string(m5_detail::trim_ascii_ws(head.substr(id_pos + kTagToolCallId.size())));
        } else {
          tc.name = std::string(m5_detail::trim_ascii_ws(head));
        }
        const std::string_view args_sv = m5_detail::trim_ascii_ws(s.substr(args_pos + kTagToolArgs.size()));
        tc.arguments_json = args_sv.empty() ? std::string("{}") : std::string(args_sv);
        if (!tc.name.empty()) calls.push_back(std::move(tc));
      }
      if (next_sep == std::string_view::npos) break;
      offset = next_sep + kTagToolCallsOpen.size();
    }
    return calls;
  }

 private:
  static bool parse_single_json_tool_call(m5_detail::ToolJsonScanner& sc, Mistral5ToolCall& out) {
    if (!sc.consume('{')) return false;
    out = Mistral5ToolCall{};
    sc.skip_ws();
    if (sc.peek() == '}') {
      sc.consume('}');
      return false;
    }
    while (!sc.eof()) {
      std::string key;
      if (!sc.parse_string(key) || !sc.consume(':')) return false;
      sc.skip_ws();
      if (key == "name") {
        if (!sc.parse_string(out.name)) return false;
      } else if (key == "id" || key == "call_id") {
        if (!sc.parse_string(out.id)) return false;
      } else if (key == "arguments") {
        if (sc.peek() == '"') {
          if (!sc.parse_string(out.arguments_json)) return false;
        } else if (!sc.capture_raw_value(out.arguments_json)) {
          return false;
        }
      } else if (key == "function" && sc.peek() == '{') {
        Mistral5ToolCall nested;
        if (!parse_single_json_tool_call(sc, nested)) return false;
        if (!nested.name.empty()) out.name = std::move(nested.name);
        if (!nested.arguments_json.empty()) out.arguments_json = std::move(nested.arguments_json);
        if (out.id.empty() && !nested.id.empty()) out.id = std::move(nested.id);
      } else {
        std::string ignored;
        if (!sc.capture_raw_value(ignored)) return false;
      }
      sc.skip_ws();
      if (sc.peek() == ',') {
        sc.consume(',');
        continue;
      }
      if (sc.peek() == '}') {
        sc.consume('}');
        return !out.name.empty();
      }
      return false;
    }
    return false;
  }

  static bool parse_json_tool_calls(std::string_view payload, std::vector<Mistral5ToolCall>& out) {
    m5_detail::ToolJsonScanner sc(payload);
    sc.skip_ws();
    if (sc.peek() == '[') {
      sc.consume('[');
      sc.skip_ws();
      if (sc.peek() == ']') {
        sc.consume(']');
        sc.skip_ws();
        return sc.eof();
      }
      while (!sc.eof()) {
        Mistral5ToolCall tc;
        if (!parse_single_json_tool_call(sc, tc)) return false;
        out.push_back(std::move(tc));
        sc.skip_ws();
        if (sc.peek() == ',') {
          sc.consume(',');
          continue;
        }
        if (sc.peek() == ']') {
          sc.consume(']');
          sc.skip_ws();
          return sc.eof();
        }
        return false;
      }
      return false;
    }
    if (sc.peek() == '{') {
      Mistral5ToolCall tc;
      if (!parse_single_json_tool_call(sc, tc)) return false;
      out.push_back(std::move(tc));
      sc.skip_ws();
      return sc.eof();
    }
    return false;
  }

  static void advance_quote(char c, bool& in_str, bool& esc) noexcept {
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
    } else if (c == '"') in_str = true;
  }

  void emit_for_state(std::string_view sv, Mistral5StreamDelta& delta) {
    if (sv.empty()) return;
    if (state_ == State::Content) {
      delta.content.append(sv.data(), sv.size());
      total_content_.append(sv.data(), sv.size());
    } else if (state_ == State::Reasoning) {
      delta.reasoning_content.append(sv.data(), sv.size());
      total_reasoning_.append(sv.data(), sv.size());
    } else {
      tool_calls_buf_.append(sv.data(), sv.size());
      for (char c : sv) advance_quote(c, tool_in_string_, tool_escaped_);
    }
  }

  void finalize_tool_calls(Mistral5StreamDelta& delta) {
    for (auto& tc : parse_tool_calls_payload(tool_calls_buf_)) {
      total_tool_calls_.push_back(tc);
      delta.tool_calls.push_back(std::move(tc));
    }
    tool_calls_buf_.clear();
    tool_in_string_ = tool_escaped_ = false;
  }

  void drain(Mistral5StreamDelta& delta, bool is_flush) {
    while (!pending_.empty() && !eos_seen_) {
      const std::string_view view(pending_);
      const std::string_view t1 = (state_ == State::Content)     ? kTagThinkOpen
                                  : (state_ == State::Reasoning) ? kTagThinkClose
                                                                 : kTagToolCallsClose;
      const std::string_view t2 = (state_ == State::ToolCalls) ? kTagThinkOpen : kTagToolCallsOpen;
      size_t p1 = std::string_view::npos, p2 = p1, p_eos = p1;
      if (state_ != State::ToolCalls) {
        p1 = view.find(t1);
        p2 = view.find(t2);
        p_eos = view.find(kTekkenEos);
      } else {
        // Persist state only for committed input. Held tag/UTF-8 suffixes
        // are examined next time, with the same quote state.
        bool in_str = tool_in_string_, esc = tool_escaped_;
        for (size_t i = 0; i < view.size(); ++i) {
          if (!in_str) {
            if (view.substr(i,t1.size()) == t1) { p1=i; break; }
            if (view.substr(i,t2.size()) == t2) { p2=i; break; }
            if (view.substr(i,kTekkenEos.size()) == kTekkenEos) { p_eos=i; break; }
          }
          advance_quote(view[i], in_str, esc);
        }
      }
      const size_t earliest = std::min({p1, p2, p_eos});

      if (earliest != std::string_view::npos) {
        emit_for_state(view.substr(0U, earliest), delta);
        if (state_ == State::ToolCalls) finalize_tool_calls(delta);
        if (earliest == p1) {
          pending_.erase(0U, earliest + t1.size());
          state_ = (state_ == State::Content) ? State::Reasoning : State::Content;
        } else if (earliest == p2) {
          pending_.erase(0U, earliest + t2.size());
          if (state_ == State::ToolCalls) {
            state_ = State::Reasoning;
          } else {
            state_ = State::ToolCalls;
            tool_calls_buf_.clear();
          }
        } else {
          pending_.erase(0U, earliest + kTekkenEos.size());
          eos_seen_ = true;
          state_ = State::Content;
        }
        continue;
      }

      if (is_flush) {
        emit_for_state(view, delta);
        pending_.clear();
        if (state_ == State::ToolCalls) {
          finalize_tool_calls(delta);
          state_ = State::Content;
        }
        break;
      }

      const size_t safe = m5_detail::compute_safe_emit_len(view, {t1, t2, kTekkenEos});
      if (safe > 0U) {
        emit_for_state(view.substr(0U, safe), delta);
        pending_.erase(0U, safe);
      }
      break;
    }
  }

  State state_ = State::Content;
  bool eos_seen_ = false;
  std::string pending_;
  std::string tool_calls_buf_;
  bool tool_in_string_ = false, tool_escaped_ = false;
  std::string total_reasoning_;
  std::string total_content_;
  std::vector<Mistral5ToolCall> total_tool_calls_;
};

// N-gram repetition & degenerate loop detector.
enum class RepetitionKind : uint8_t { None = 0, PeriodicSuffix = 1, NgramFrequency = 2 };

struct RepetitionDetectorConfig {
  size_t max_codepoint_window = 1024U;
  size_t max_period_codepoints = 96U;
  size_t min_short_period_repeats = 6U;
  size_t min_short_period_span = 18U;
  size_t min_medium_period_repeats = 4U;
  size_t min_long_period_repeats = 3U;
  size_t word_ngram_n = 4U;
  size_t max_word_window = 256U;
  size_t word_ngram_repeat_threshold = 5U;
};

struct RepetitionStatus {
  bool loop_detected = false;
  RepetitionKind kind = RepetitionKind::None;
  size_t period = 0U;
  size_t repeat_count = 0U;
  std::string sample;
};

class Mistral5RepetitionLoopDetector {
 public:
  explicit Mistral5RepetitionLoopDetector(RepetitionDetectorConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.word_ngram_n == 0U) cfg_.word_ngram_n = 1U;
  }

  void reset() {
    utf8_carry_.clear();
    cp_window_.clear();
    word_carry_.clear();
    word_window_.clear();
    word_ngram_counts_.clear();
    status_ = RepetitionStatus{};
  }

  const RepetitionStatus& status() const noexcept { return status_; }
  bool loop_detected() const noexcept { return status_.loop_detected; }

  const RepetitionStatus& feed(std::string_view chunk) {
    if (chunk.empty() || status_.loop_detected) return status_;
    utf8_carry_.append(chunk.data(), chunk.size());
    const size_t complete = utf8_carry_.size() - m5_detail::trailing_incomplete_utf8_bytes(utf8_carry_);
    if (complete == 0U) return status_;

    const auto cps = m5_detail::decode_utf8_codepoints(std::string_view(utf8_carry_.data(), complete));
    utf8_carry_.erase(0U, complete);
    for (uint32_t cp : cps) {
      cp_window_.push_back(cp);
      if (cp_window_.size() > cfg_.max_codepoint_window) cp_window_.pop_front();
      ingest_word_codepoint(cp);
    }
    check_periodic_suffix();
    if (!status_.loop_detected) check_word_ngrams();
    return status_;
  }

 private:
  static bool is_cp_whitespace(uint32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x3000U;
  }
  static bool is_cp_ascii_punct(uint32_t cp) noexcept {
    return (cp >= 0x21U && cp <= 0x2FU) || (cp >= 0x3AU && cp <= 0x40U) ||
           (cp >= 0x5BU && cp <= 0x60U) || (cp >= 0x7BU && cp <= 0x7EU);
  }
  static bool is_cp_alnum_or_non_ascii(uint32_t cp) noexcept {
    return (cp >= 0x80U && !is_cp_whitespace(cp)) ||
           (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  }
  static uint32_t fold_ascii_lower(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32U) : cp;
  }

  std::string codepoints_to_utf8(size_t start_idx, size_t count) const {
    std::string out;
    out.reserve(count * 2U);
    const size_t end_idx = std::min(cp_window_.size(), start_idx + count);
    for (size_t i = start_idx; i < end_idx; ++i) m5_detail::encode_utf8_codepoint(cp_window_[i], out);
    return out;
  }

  std::string join_ngram(size_t start) const {
    std::string ng;
    for (size_t i = 0U; i < cfg_.word_ngram_n; ++i) {
      if (i > 0U) ng.push_back(' ');
      ng += word_window_[start + i];
    }
    return ng;
  }

  void check_periodic_suffix() {
    const size_t n = cp_window_.size();
    if (n < cfg_.min_short_period_span) return;
    const size_t max_p = std::min(cfg_.max_period_codepoints, n / 3U);
    for (size_t p = 1U; p <= max_p; ++p) {
      size_t reps = 1U;
      while ((reps + 1U) * p <= n) {
        bool match = true;
        const size_t base = n - (reps + 1U) * p, tail = n - p;
        for (size_t k = 0U; k < p; ++k) {
          if (fold_ascii_lower(cp_window_[base + k]) != fold_ascii_lower(cp_window_[tail + k])) {
            match = false;
            break;
          }
        }
        if (!match) break;
        ++reps;
      }

      const size_t span = reps * p;
      const size_t min_reps = (p <= 4U)    ? cfg_.min_short_period_repeats
                              : (p <= 32U) ? cfg_.min_medium_period_repeats
                                           : cfg_.min_long_period_repeats;
      const size_t min_span = (p <= 4U)    ? cfg_.min_short_period_span
                              : (p <= 32U) ? std::max<size_t>(24U, p * cfg_.min_medium_period_repeats)
                                           : p * cfg_.min_long_period_repeats;
      if (reps < min_reps || span < min_span) continue;

      bool has_alnum = false, all_ws = true;
      for (size_t k = 0U; k < p; ++k) {
        const uint32_t cp = cp_window_[n - p + k];
        if (!is_cp_whitespace(cp)) all_ws = false;
        if (is_cp_alnum_or_non_ascii(cp)) has_alnum = true;
      }
      if (all_ws || (!has_alnum && span < 64U)) continue;

      status_ = {true, RepetitionKind::PeriodicSuffix, p, reps, codepoints_to_utf8(n - p, p)};
      return;
    }
  }

  void push_word(std::string word) {
    if (word.empty()) return;
    word_window_.push_back(std::move(word));
    if (word_window_.size() >= cfg_.word_ngram_n) {
      ++word_ngram_counts_[join_ngram(word_window_.size() - cfg_.word_ngram_n)];
    }
    if (word_window_.size() > cfg_.max_word_window) {
      if (word_window_.size() >= cfg_.word_ngram_n) {
        if (auto it = word_ngram_counts_.find(join_ngram(0U)); it != word_ngram_counts_.end()) {
          if (it->second <= 1U) word_ngram_counts_.erase(it);
          else --(it->second);
        }
      }
      word_window_.pop_front();
    }
  }

  void ingest_word_codepoint(uint32_t cp) {
    if (is_cp_whitespace(cp) || is_cp_ascii_punct(cp)) {
      if (!word_carry_.empty()) {
        push_word(std::move(word_carry_));
        word_carry_.clear();
      }
      return;
    }
    m5_detail::encode_utf8_codepoint(fold_ascii_lower(cp), word_carry_);
  }

  void check_word_ngrams() {
    for (const auto& [ng, cnt] : word_ngram_counts_) {
      if (cnt >= cfg_.word_ngram_repeat_threshold) {
        status_ = {true, RepetitionKind::NgramFrequency, cfg_.word_ngram_n, cnt, ng};
        return;
      }
    }
  }

  RepetitionDetectorConfig cfg_;
  std::string utf8_carry_;
  std::deque<uint32_t> cp_window_;
  std::string word_carry_;
  std::deque<std::string> word_window_;
  std::unordered_map<std::string, size_t> word_ngram_counts_;
  RepetitionStatus status_{};
};

} // namespace strata::nemochonk
