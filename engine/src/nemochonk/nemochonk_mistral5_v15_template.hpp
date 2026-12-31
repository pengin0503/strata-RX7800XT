#pragma once

#include "nemochonk_mistral5_chat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::nemochonk {

// Mistral 5 / NemoChonk (TokenizerVersion.v15) exact control tokens (llama.cpp#35028).
inline constexpr std::string_view kV15BosToken = kTekkenBos;
inline constexpr std::string_view kV15EosToken = kTekkenEos;
inline constexpr std::string_view kV15TagSystemPromptOpen = kTagSystemPromptOpen;
inline constexpr std::string_view kV15TagSystemPromptClose = kTagSystemPromptClose;
inline constexpr std::string_view kV15TagAvailableToolsOpen = kTagAvailableToolsOpen;
inline constexpr std::string_view kV15TagAvailableToolsClose = kTagAvailableToolsClose;
inline constexpr std::string_view kV15TagModelSettingsOpen = "[MODEL_SETTINGS]";
inline constexpr std::string_view kV15TagModelSettingsClose = "[/MODEL_SETTINGS]";
inline constexpr std::string_view kV15TagInstOpen = kTagInstOpen;
inline constexpr std::string_view kV15TagInstClose = kTagInstClose;
inline constexpr std::string_view kV15TagImg = "[IMG]";
inline constexpr std::string_view kV15TagThinkOpen = kTagThinkOpen;
inline constexpr std::string_view kV15TagThinkClose = kTagThinkClose;
inline constexpr std::string_view kV15TagToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kV15TagArgs = "[ARGS]";
inline constexpr std::string_view kV15TagToolResultsOpen = kTagToolResultsOpen;
inline constexpr std::string_view kV15TagToolResultsClose = kTagToolResultsClose;

namespace v15_detail {

inline bool is_balanced_json_fragment(std::string_view sv) {
  const std::string_view t = m5_detail::trim_ascii_ws(sv);
  if (t.empty()) return false;
  m5_detail::ToolJsonScanner sc(t);
  std::string raw;
  if (!sc.capture_raw_value(raw)) return false;
  sc.skip_ws();
  return sc.eof();
}

inline std::string neutralize_v15_control_tags(std::string_view sv) {
  static constexpr std::array<std::string_view, 15> kControlTags = {
      kV15BosToken,
      kV15EosToken,
      kV15TagSystemPromptOpen,
      kV15TagSystemPromptClose,
      kV15TagAvailableToolsOpen,
      kV15TagAvailableToolsClose,
      kV15TagModelSettingsOpen,
      kV15TagModelSettingsClose,
      kV15TagInstOpen,
      kV15TagInstClose,
      kV15TagImg,
      kV15TagThinkOpen,
      kV15TagThinkClose,
      kV15TagToolCalls,
      kV15TagArgs,
  };
  static constexpr std::array<std::string_view, 2> kToolResTags = {
      kV15TagToolResultsOpen,
      kV15TagToolResultsClose,
  };
  std::string out;
  out.reserve(sv.size());
  size_t i = 0U;
  while (i < sv.size()) {
    const size_t next = sv.find_first_of("[<", i);
    if (next == std::string_view::npos) { out.append(sv.substr(i)); break; }
    out.append(sv.substr(i, next-i));
    i=next;
    size_t matched = 0U;
    for (const std::string_view tag : kControlTags) {
      if (i + tag.size() <= sv.size() && sv.compare(i, tag.size(), tag) == 0) {
        matched = tag.size();
        break;
      }
    }
    if (matched == 0U) {
      for (const std::string_view tag : kToolResTags) {
        if (i + tag.size() <= sv.size() && sv.compare(i, tag.size(), tag) == 0) {
          matched = tag.size();
          break;
        }
      }
    }
    if (matched > 0U) {
      // Insert zero-width space after the opening '[' or '<' so Tekken special-token matching
      // cannot recognize injected control tags while keeping human-readable text intact.
      out.push_back(sv[i]);
      out += "\xE2\x80\x8B";
      out.append(sv.data() + i + 1U, matched - 1U);
      i += matched;
    } else {
      out.push_back(sv[i]);
      ++i;
    }
  }
  return out;
}

}  // namespace v15_detail

// Mistral v15 chat template data model.
enum class V15ContentPartType : uint8_t { Text = 0, Image = 1, ImageUrl = 2, Thinking = 3, Unsupported = 4 };

struct V15ContentPart {
  V15ContentPartType type = V15ContentPartType::Text;
  std::string text;
  bool closed = true;

  static V15ContentPart make_text(std::string value) { return {V15ContentPartType::Text, std::move(value), true}; }
  static V15ContentPart make_image() { return {V15ContentPartType::Image, {}, true}; }
  static V15ContentPart make_image_url() { return {V15ContentPartType::ImageUrl, {}, true}; }
  static V15ContentPart make_thinking(std::string thinking, bool is_closed = true) {
    return {V15ContentPartType::Thinking, std::move(thinking), is_closed};
  }
};

struct V15ToolDefinition {
  std::string name;
  std::string description;
  std::string parameters_json;
};

struct V15ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct V15Message {
  std::string role;
  std::string content;
  std::vector<V15ContentPart> content_parts;
  std::string reasoning_content;
  std::vector<V15ToolCall> tool_calls;
  std::string tool_call_id;
  bool prefix = false;

  static V15Message make_system(std::string text) { return {"system", std::move(text), {}, {}, {}, {}, false}; }
  static V15Message make_user(std::string text) { return {"user", std::move(text), {}, {}, {}, {}, false}; }
  static V15Message make_assistant(std::string text,
                                   std::string reasoning = {},
                                   std::vector<V15ToolCall> calls = {},
                                   bool is_prefix = false) {
    return {"assistant", std::move(text), {}, std::move(reasoning), std::move(calls), {}, is_prefix};
  }
  static V15Message make_tool(std::string call_id, std::string text) {
    return {"tool", std::move(text), {}, {}, {}, std::move(call_id), false};
  }
};

struct V15TemplateOptions {
  std::string bos_token = std::string(kV15BosToken);
  std::string eos_token = std::string(kV15EosToken);
  std::vector<V15ToolDefinition> tools;
  std::string reasoning_effort = "high";
  bool strict_reasoning_effort = true;
  std::optional<std::string> json_schema;
};

struct V15RenderResult {
  bool ok = false;
  std::string prompt;
  std::string error;
  std::vector<std::string> warnings;
  std::string effective_reasoning_effort;
};

// Exact upstream mistralai-NemoChonk.jinja renderer.
class Mistral5V15Template {
 public:
  static bool validate_reasoning_effort(std::string_view requested,
                                        bool strict,
                                        std::string& out_effective,
                                        std::vector<std::string>& out_warnings,
                                        std::string& out_error) {
    const std::string_view eff = requested.empty() ? std::string_view("high") : requested;
    if (eff == "low" || eff == "high" || eff == "max") {
      out_effective.assign(eff);
      return true;
    }
    if (eff == "medium" && !strict) {
      out_effective = "high";
      out_warnings.emplace_back(
          "Legacy reasoning_effort \"medium\" is deprecated in Mistral v15 (NemoChonk); mapped to \"high\".");
      return true;
    }
    out_error = "reasoning_effort must be low, high or max";
    return false;
  }

  static V15RenderResult render(const std::vector<V15Message>& messages,
                                const V15TemplateOptions& opts = V15TemplateOptions{}) {
    V15RenderResult res{};
    res.prompt.reserve(512U);
    res.prompt += opts.bos_token;

    auto fail = [&](std::string msg = {}) -> V15RenderResult {
      res.ok = false;
      res.prompt.clear();
      if (!msg.empty()) res.error = std::move(msg);
      return res;
    };

    bool first_user = true;
    std::vector<const V15ToolCall*> pending_calls;
    std::vector<const V15Message*> pending_results;
    ContentState ns_state{};

    for (size_t idx = 0U; idx < messages.size(); ++idx) {
      const V15Message& message = messages[idx];
      const bool is_first = (idx == 0U) || (messages[idx - 1U].role != message.role);
      const bool is_last = (idx + 1U == messages.size()) || (messages[idx + 1U].role != message.role);
      if (is_first || message.role == "system") ns_state.text = false;

      if (message.role == "system") {
        res.prompt += kV15TagSystemPromptOpen;
        if (!append_content(message, ns_state, res.prompt, res.error)) return fail();
        res.prompt += kV15TagSystemPromptClose;
      } else if (message.role == "user") {
        if (first_user) {
          first_user = false;
          if (!opts.tools.empty()) {
            res.prompt += kV15TagAvailableToolsOpen;
            res.prompt.push_back('[');
            for (size_t t = 0U; t < opts.tools.size(); ++t) {
              const V15ToolDefinition& tool = opts.tools[t];
              const std::string_view p = m5_detail::trim_ascii_ws(tool.parameters_json);
              const std::string_view params_out = p.empty() ? std::string_view("{}") : p;
              if (!v15_detail::is_balanced_json_fragment(params_out)) {
                return fail("Invalid JSON in tool parameters for tool: " + tool.name);
              }
              res.prompt += "{\"type\":\"function\",\"function\":{\"name\":";
              res.prompt += m5_detail::quote_json_str(tool.name);
              res.prompt += ",\"description\":";
              res.prompt += m5_detail::quote_json_str(tool.description);
              res.prompt += ",\"parameters\":";
              res.prompt += v15_detail::neutralize_v15_control_tags(params_out);
              res.prompt += "}}";
              if (t + 1U < opts.tools.size()) res.prompt += ", ";
            }
            res.prompt.push_back(']');
            res.prompt += kV15TagAvailableToolsClose;
          }

          if (!validate_reasoning_effort(opts.reasoning_effort, opts.strict_reasoning_effort,
                                         res.effective_reasoning_effort, res.warnings, res.error)) {
            return fail();
          }

          res.prompt += kV15TagModelSettingsOpen;
          res.prompt.push_back('{');
          if (opts.json_schema.has_value()) {
            const std::string_view schema_trimmed = m5_detail::trim_ascii_ws(*opts.json_schema);
            if (!schema_trimmed.empty()) {
              if (!v15_detail::is_balanced_json_fragment(schema_trimmed)) {
                return fail("Invalid JSON in json_schema");
              }
              res.prompt += "\"json_schema\":";
              res.prompt += v15_detail::neutralize_v15_control_tags(schema_trimmed);
              res.prompt.push_back(',');
            }
          }
          res.prompt += "\"reasoning_effort\":";
          res.prompt += m5_detail::quote_json_str(res.effective_reasoning_effort);
          res.prompt.push_back('}');
          res.prompt += kV15TagModelSettingsClose;
        }

        if (is_first) res.prompt += kV15TagInstOpen;
        if (!append_content(message, ns_state, res.prompt, res.error, /*neutralize_tags=*/true)) return fail();
        if (is_last) res.prompt += kV15TagInstClose;
      } else if (message.role == "assistant") {
        if (!message.reasoning_content.empty()) {
          res.prompt += kV15TagThinkOpen;
          res.prompt += message.reasoning_content;
          res.prompt += kV15TagThinkClose;
          ns_state.text = false;
        }
        if (!append_content(message, ns_state, res.prompt, res.error)) return fail();
        if (is_first) pending_calls.clear();
        for (const auto& call : message.tool_calls) pending_calls.push_back(&call);
        if (is_last) {
          for (const auto* call : pending_calls) {
            const std::string_view args_trimmed = m5_detail::trim_ascii_ws(call->arguments_json);
            res.prompt += kV15TagToolCalls;
            res.prompt += v15_detail::neutralize_v15_control_tags(call->name);
            res.prompt += kV15TagArgs;
            res.prompt += args_trimmed.empty()
                              ? std::string("{}")
                              : v15_detail::neutralize_v15_control_tags(args_trimmed);
          }
          if (!message.prefix) res.prompt += opts.eos_token;
        }
      } else if (message.role == "tool") {
        pending_results.push_back(&message);
        if (is_last) {
          std::unordered_map<std::string_view, std::vector<size_t>> results;
          if (!pending_calls.empty()) {
            results.reserve(pending_results.size());
            for (size_t i=0; i<pending_results.size(); ++i)
              results[pending_results[i]->tool_call_id].push_back(i);
          }

          auto emit_result = [&](const V15Message* result_msg) -> bool {
            ContentState fresh{};
            res.prompt += kV15TagToolResultsOpen;
            if (!append_content(*result_msg, fresh, res.prompt, res.error, /*neutralize_tags=*/true)) return false;
            res.prompt += kV15TagToolResultsClose;
            return true;
          };

          std::vector<bool> emitted(pending_results.size(), false);
          for (const auto* call : pending_calls) {
            if (call->id.empty()) continue;
            const auto it = results.find(call->id);
            if (it == results.end()) continue;
            for (size_t ri : it->second) {
              if (!emit_result(pending_results[ri])) return fail();
              emitted[ri] = true;
            }
            results.erase(it);
          }
          for (size_t ri = 0; ri < pending_results.size(); ++ri) {
            if (!emitted[ri] && !emit_result(pending_results[ri])) return fail();
          }
          pending_results.clear();
          pending_calls.clear();
        }
      } else {
        return fail("Unsupported role: " + message.role);
      }
    }

    res.ok = true;
    return res;
  }

 private:
  struct ContentState {
    bool text = false;
  };

  static bool append_content(const V15Message& message,
                             ContentState& state,
                             std::string& out,
                             std::string& out_error,
                             bool neutralize_tags = false) {
    std::string_view sep = state.text ? std::string_view("\n\n") : std::string_view("");
    if (message.content_parts.empty()) {
      if (!message.content.empty()) {
        out += sep;
        out += neutralize_tags ? v15_detail::neutralize_v15_control_tags(message.content)
                               : message.content;
        state.text = true;
      }
      return true;
    }

    for (const auto& part : message.content_parts) {
      if (part.type == V15ContentPartType::Text) {
        if (!part.text.empty()) {
          out += sep;
          out += neutralize_tags ? v15_detail::neutralize_v15_control_tags(part.text)
                                 : part.text;
          sep = "";
          state.text = true;
        }
      } else if ((part.type == V15ContentPartType::Image || part.type == V15ContentPartType::ImageUrl) &&
                 (message.role == "user" || message.role == "tool")) {
        out += kV15TagImg;
        sep = "";
        state.text = false;
      } else if (part.type == V15ContentPartType::Thinking && message.role == "assistant") {
        out += kV15TagThinkOpen;
        out += part.text;
        sep = "";
        state.text = false;
        if (part.closed) out += kV15TagThinkClose;
      } else {
        out_error = "Unsupported content for " + message.role;
        return false;
      }
    }
    return true;
  }
};

// Streaming & non-streaming parser for Mistral v15 assistant output.
struct V15StreamDelta {
  std::string reasoning_content;
  std::string content;
  std::vector<V15ToolCall> tool_calls;
  bool eos_seen = false;
};

struct V15ParsedAssistantOutput {
  std::string reasoning_content;
  std::string content;
  std::vector<V15ToolCall> tool_calls;
  bool eos_seen = false;
  bool unclosed_think = false;
  bool incomplete_tool_call = false;
};

class Mistral5V15StreamParser {
 public:
  Mistral5V15StreamParser() = default;

  void reset() {
    state_ = State::Normal;
    buf_.clear();
    current_tool_name_.clear();
    reset_args_state();
    accumulated_reasoning_.clear();
    accumulated_content_.clear();
    accumulated_tool_calls_.clear();
    eos_seen_ = false;
    unclosed_think_ = false;
    incomplete_tool_call_ = false;
    next_call_seq_ = 1U;
  }

  V15StreamDelta feed(std::string_view chunk) {
    V15StreamDelta delta{};
    if (state_ != State::Finished && !chunk.empty()) {
      buf_.append(chunk.data(), chunk.size());
      process_buffer(delta, /*is_flush=*/false);
    }
    delta.eos_seen = eos_seen_;
    return delta;
  }

  V15StreamDelta flush() {
    V15StreamDelta delta{};
    if (state_ != State::Finished) process_buffer(delta, /*is_flush=*/true);
    delta.eos_seen = eos_seen_;
    return delta;
  }

  static V15ParsedAssistantOutput parse(std::string_view raw) {
    Mistral5V15StreamParser p;
    (void)p.feed(raw);
    (void)p.flush();
    return {p.accumulated_reasoning(), p.accumulated_content(), p.accumulated_tool_calls(),
            p.eos_seen(), p.unclosed_think(), p.incomplete_tool_call()};
  }

  const std::string& accumulated_reasoning() const noexcept { return accumulated_reasoning_; }
  const std::string& accumulated_content() const noexcept { return accumulated_content_; }
  const std::vector<V15ToolCall>& accumulated_tool_calls() const noexcept { return accumulated_tool_calls_; }
  bool eos_seen() const noexcept { return eos_seen_; }
  bool unclosed_think() const noexcept { return unclosed_think_; }
  bool incomplete_tool_call() const noexcept { return incomplete_tool_call_; }

 private:
  enum class State : uint8_t { Normal = 0, InThink = 1, InToolName = 2, InToolArgs = 3, Finished = 4 };
  static constexpr std::string_view kLegacyToolCallsClose = kTagToolCallsClose;

  void reset_args_state() noexcept {
    current_tool_args_.clear();
    args_started_ = false;
    args_is_compound_ = false;
    args_in_string_ = false;
    args_escaped_ = false;
    args_bracket_stack_.clear();
  }

  void emit_content(std::string_view sv, V15StreamDelta& delta) {
    if (sv.empty()) return;
    delta.content.append(sv.data(), sv.size());
    accumulated_content_.append(sv.data(), sv.size());
  }

  void emit_reasoning(std::string_view sv, V15StreamDelta& delta) {
    if (sv.empty()) return;
    delta.reasoning_content.append(sv.data(), sv.size());
    accumulated_reasoning_.append(sv.data(), sv.size());
  }

  void finalize_tool_call(V15StreamDelta& delta) {
    V15ToolCall call{};
    char id_buf[32];
    std::snprintf(id_buf, sizeof(id_buf), "call_%u", next_call_seq_++);
    call.id = id_buf;
    call.name = std::string(m5_detail::trim_ascii_ws(current_tool_name_));
    const std::string_view trimmed = m5_detail::trim_ascii_ws(current_tool_args_);
    call.arguments_json = trimmed.empty() ? std::string("{}") : std::string(trimmed);
    delta.tool_calls.push_back(call);
    accumulated_tool_calls_.push_back(std::move(call));
    current_tool_name_.clear();
    reset_args_state();
  }

  void process_buffer(V15StreamDelta& delta, bool is_flush) {
    while (state_ != State::Finished) {
      if (state_ == State::Normal) {
        static constexpr std::array<std::string_view, 4> kTags = {
            kV15TagThinkOpen, kV15TagToolCalls, kV15EosToken, kLegacyToolCallsClose};
        size_t best_pos = std::string::npos;
        size_t best_idx = 0U;
        for (size_t i = 0U; i < kTags.size(); ++i) {
          const size_t p = buf_.find(kTags[i]);
          if (p < best_pos) {
            best_pos = p;
            best_idx = i;
          }
        }
        if (best_pos != std::string::npos) {
          emit_content(std::string_view(buf_.data(), best_pos), delta);
          if (best_idx == 2U) {
            buf_.clear();
            eos_seen_ = true;
            state_ = State::Finished;
            return;
          }
          buf_.erase(0U, best_pos + kTags[best_idx].size());
          if (best_idx == 0U) {
            state_ = State::InThink;
          } else if (best_idx == 1U) {
            current_tool_name_.clear();
            current_tool_args_.clear();
            state_ = State::InToolName;
          }
          continue;
        }
        if (is_flush) {
          emit_content(buf_, delta);
          buf_.clear();
          return;
        }
        const size_t emit_len = m5_detail::compute_safe_emit_len(
            buf_, {kV15TagThinkOpen, kV15TagToolCalls, kV15EosToken, kLegacyToolCallsClose});
        if (emit_len > 0U) {
          emit_content(std::string_view(buf_.data(), emit_len), delta);
          buf_.erase(0U, emit_len);
        }
        return;
      }

      if (state_ == State::InThink) {
        const size_t pos_close = buf_.find(kV15TagThinkClose);
        const size_t pos_eos = buf_.find(kV15EosToken);
        if (pos_close < pos_eos) {
          emit_reasoning(std::string_view(buf_.data(), pos_close), delta);
          buf_.erase(0U, pos_close + kV15TagThinkClose.size());
          state_ = State::Normal;
          continue;
        }
        if (pos_eos != std::string::npos) {
          emit_reasoning(std::string_view(buf_.data(), pos_eos), delta);
          buf_.clear();
          eos_seen_ = true;
          unclosed_think_ = true;
          state_ = State::Finished;
          return;
        }
        if (is_flush) {
          emit_reasoning(buf_, delta);
          buf_.clear();
          unclosed_think_ = true;
          return;
        }
        const size_t emit_len = m5_detail::compute_safe_emit_len(buf_, {kV15TagThinkClose, kV15EosToken});
        if (emit_len > 0U) {
          emit_reasoning(std::string_view(buf_.data(), emit_len), delta);
          buf_.erase(0U, emit_len);
        }
        return;
      }

      if (state_ == State::InToolName) {
        const size_t pos_args = buf_.find(kV15TagArgs);
        const size_t pos_eos = buf_.find(kV15EosToken);
        if (pos_args < pos_eos) {
          current_tool_name_.append(buf_.data(), pos_args);
          buf_.erase(0U, pos_args + kV15TagArgs.size());
          reset_args_state();
          state_ = State::InToolArgs;
          continue;
        }
        if (pos_eos != std::string::npos) {
          incomplete_tool_call_ = true;
          buf_.clear();
          eos_seen_ = true;
          state_ = State::Finished;
          return;
        }
        if (is_flush) {
          incomplete_tool_call_ = true;
          buf_.clear();
          return;
        }
        const size_t hold = std::max(m5_detail::longest_proper_prefix_suffix(buf_, kV15TagArgs),
                                     m5_detail::longest_proper_prefix_suffix(buf_, kV15EosToken));
        const size_t take = buf_.size() - hold;
        if (take > 0U) {
          current_tool_name_.append(buf_.data(), take);
          buf_.erase(0U, take);
        }
        return;
      }

      // State::InToolArgs
      size_t consumed = 0U;
      bool completed = false;
      for (size_t i = 0U; i < buf_.size(); ++i) {
        const char c = buf_[i];
        if (!args_started_) {
          if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            consumed = i + 1U;
            continue;
          }
          args_started_ = true;
          if (c == '{' || c == '[') {
            args_is_compound_ = true;
            args_bracket_stack_.clear();
            args_bracket_stack_.push_back(c == '{' ? '}' : ']');
            current_tool_args_.push_back(c);
            consumed = i + 1U;
            continue;
          }
          args_is_compound_ = false;
          break;
        }
        if (args_is_compound_) {
          if (!args_in_string_) {
            if (i + kV15EosToken.size() <= buf_.size() &&
                buf_.compare(i, kV15EosToken.size(), kV15EosToken) == 0) {
              incomplete_tool_call_ = true;
              buf_.erase(0U, i);
              state_ = State::Normal;
              completed = false;
              consumed = 0U;
              break;
            }
            if (!is_flush) {
              const size_t rem = buf_.size() - i;
              if (rem < kV15EosToken.size() && kV15EosToken.compare(0U, rem, buf_.data() + i, rem) == 0) {
                break;
              }
            }
          }
          current_tool_args_.push_back(c);
          consumed = i + 1U;
          if (args_in_string_) {
            if (args_escaped_) args_escaped_ = false;
            else if (c == '\\') args_escaped_ = true;
            else if (c == '"') args_in_string_ = false;
          } else if (c == '"') {
            args_in_string_ = true;
          } else if (c == '{') {
            args_bracket_stack_.push_back('}');
          } else if (c == '[') {
            args_bracket_stack_.push_back(']');
          } else if (c == '}' || c == ']') {
            if (!args_bracket_stack_.empty() && args_bracket_stack_.back() == c) {
              args_bracket_stack_.pop_back();
              if (args_bracket_stack_.empty()) {
                completed = true;
                break;
              }
            }
          }
        }
      }

      if (state_ == State::Normal) {
        continue;
      }
      if (completed) {
        buf_.erase(0U, consumed);
        finalize_tool_call(delta);
        state_ = State::Normal;
        continue;
      }
      if (args_started_ && !args_is_compound_) {
        size_t stop_pos = std::string::npos;
        bool in_str = args_in_string_;
        bool esc = args_escaped_;
        size_t safe_scan_end = consumed;
        for (size_t j = consumed; j < buf_.size(); ++j) {
          if (!in_str) {
            if ((j + kV15TagToolCalls.size() <= buf_.size() &&
                 buf_.compare(j, kV15TagToolCalls.size(), kV15TagToolCalls) == 0) ||
                (j + kLegacyToolCallsClose.size() <= buf_.size() &&
                 buf_.compare(j, kLegacyToolCallsClose.size(), kLegacyToolCallsClose) == 0) ||
                (j + kV15EosToken.size() <= buf_.size() &&
                 buf_.compare(j, kV15EosToken.size(), kV15EosToken) == 0)) {
              stop_pos = j;
              break;
            }
          }
          const char ch = buf_[j];
          if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
          } else if (ch == '"') {
            in_str = true;
          }
          safe_scan_end = j + 1U;
        }
        (void)safe_scan_end;
        if (stop_pos != std::string::npos) {
          current_tool_args_.append(buf_.data() + consumed, stop_pos - consumed);
          buf_.erase(0U, stop_pos);
          finalize_tool_call(delta);
          state_ = State::Normal;
          continue;
        }
        if (is_flush) {
          current_tool_args_.append(buf_.data() + consumed, buf_.size() - consumed);
          buf_.clear();
          finalize_tool_call(delta);
          state_ = State::Normal;
        }
        return;
      }

      buf_.erase(0U, consumed);
      if (is_flush) {
        incomplete_tool_call_ = true;
        buf_.clear();
      }
      return;
    }
  }

  State state_ = State::Normal;
  std::string buf_;
  std::string current_tool_name_;
  std::string current_tool_args_;
  bool args_started_ = false;
  bool args_is_compound_ = false;
  bool args_in_string_ = false;
  bool args_escaped_ = false;
  std::string args_bracket_stack_;

  std::string accumulated_reasoning_;
  std::string accumulated_content_;
  std::vector<V15ToolCall> accumulated_tool_calls_;
  bool eos_seen_ = false;
  bool unclosed_think_ = false;
  bool incomplete_tool_call_ = false;
  uint32_t next_call_seq_ = 1U;
};

}  // namespace strata::nemochonk
