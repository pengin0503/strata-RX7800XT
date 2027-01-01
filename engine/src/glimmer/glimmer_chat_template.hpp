#pragma once

#include "glimmer_config.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

// ============================================================================
// Muse Spark Open Chat Template, Reasoning Effort & ATEM XML Stream Parser
// ============================================================================
struct SpecialTokens {
  static constexpr int32_t kBos = GlimmerConfig::kBosTokenId;         // 200000
  static constexpr int32_t kEos = GlimmerConfig::kEosTokenId;         // 200001 (STOP)
  static constexpr int32_t kEom = GlimmerConfig::kEomTokenId;         // 200007 (NOT STOP)
  static constexpr int32_t kEot = GlimmerConfig::kEotTokenId;         // 200008 (STOP)
  static constexpr int32_t kPad = GlimmerConfig::kPadTokenId;         // 200018
  static constexpr int32_t kStart = GlimmerConfig::kStartTokenId;     // 200022
  static constexpr int32_t kMessage = GlimmerConfig::kMessageTokenId; // 200023
  static constexpr int32_t kVideo = GlimmerConfig::kVideoTokenId;     // 200091
  static constexpr int32_t kPatch = GlimmerConfig::kImageTokenId;     // 200092

  static constexpr std::string_view kBosStr = "<|begin_of_text|>";
  static constexpr std::string_view kEosStr = "<|end_of_text|>";
  static constexpr std::string_view kEomStr = "<|eom|>";
  static constexpr std::string_view kEotStr = "<|eot|>";
  static constexpr std::string_view kStartStr = "<|start|>";
  static constexpr std::string_view kMessageStr = "<|message|>";
  static constexpr std::string_view kVideoStr = "<|video|>";
  static constexpr std::string_view kPatchStr = "<|patch|>";

  [[nodiscard]] static constexpr bool is_stop_token(int32_t id) noexcept {
    return id == kEos || id == kEot;
  }

  // Keep the first stop ID for accounting, discard the rest of a verified block.
  [[nodiscard]] static constexpr size_t through_stop(std::span<const int32_t> ids) noexcept {
    for (size_t i = 0; i < ids.size(); ++i) {
      if (is_stop_token(ids[i])) return i + 1;
    }
    return ids.size();
  }
};

struct SamplingDefaults {
  float temperature = 1.0f;
  float top_p = 0.95f;
  int32_t top_k = 64;
};

enum class ReasoningEffort : uint16_t {
  kLow = 8,
  kMedium = 32,
  kHigh = 256,
  kXHigh = 512,
};

[[nodiscard]] constexpr uint16_t to_reasoning_strength(ReasoningEffort e) noexcept {
  return static_cast<uint16_t>(e);
}

[[nodiscard]] inline bool parse_reasoning_effort(std::optional<std::string_view> opt,
                                                 ReasoningEffort& out,
                                                 std::string* err = nullptr) {
  if (!opt.has_value() || opt->empty()) {
    out = ReasoningEffort::kXHigh;
    return true;
  }
  const std::string_view v = *opt;
  if (v == "low") { out = ReasoningEffort::kLow; return true; }
  if (v == "medium") { out = ReasoningEffort::kMedium; return true; }
  if (v == "high") { out = ReasoningEffort::kHigh; return true; }
  if (v == "xhigh") { out = ReasoningEffort::kXHigh; return true; }
  if (err) {
    *err = "Unsupported reasoning_effort: " + std::string(v) +
           ". Expected one of: low, medium, high, xhigh.";
  }
  return false;
}

// ============================================================================
// Escaping & Reasoning-Keyword Normalization
// ============================================================================
inline void append_escaped_text(std::string& out, std::string_view input) {
  size_t start=0, pos=0;
  while ((pos=input.find('<',pos))!=std::string_view::npos) {
    const auto tail=input.substr(pos);
    if (tail.starts_with("<|") || tail.starts_with("<image>") || tail.starts_with("<video>")) {
      out.append(input.substr(start,pos+1-start));
      out.push_back(' ');
      start=pos+1;
    }
    ++pos;
  }
  out.append(input.substr(start));
}

[[nodiscard]] inline std::string escape_text(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  append_escaped_text(out,input);
  return out;
}

[[nodiscard]] inline std::string escape_header(std::string_view input) {
  std::string s = escape_text(input);
  for (char& c : s) {
    if (c == '\r' || c == '\n') c = ' ';
  }
  return s;
}

[[nodiscard]] inline std::string escape_attr(std::string_view input) {
  const std::string h = escape_header(input);
  std::string out;
  out.reserve(h.size() + 8);
  for (char c : h) {
    switch (c) {
      case '&':  out += "&amp;"; break;
      case '"':  out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      case '<':  out += "&lt;"; break;
      case '>':  out += "&gt;"; break;
      default:   out.push_back(c); break;
    }
  }
  return out;
}

[[nodiscard]] inline std::string unescape_xml_attr(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (size_t i = 0; i < input.size();) {
    if (input.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 5; }
    else if (input.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 6; }
    else if (input.substr(i).starts_with("&#39;")) { out.push_back('\''); i += 5; }
    else if (input.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 4; }
    else if (input.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 4; }
    else { out.push_back(input[i]); ++i; }
  }
  return out;
}

// Case-insensitive replacement of "reasoning effort" -> "reasoning strength" preserving leading case.
// Compare ASCII template keywords only; no temporary lowercase copy of an
// arbitrarily long caller-supplied system prompt and no locale dependency.
inline size_t find_reasoning_keyword(std::string_view s, std::string_view needle, size_t pos=0) {
  while ((pos=s.find_first_of("rR",pos))!=std::string_view::npos) {
    if (needle.size()>s.size()-pos) break;
    size_t i=1;
    for (;i<needle.size();++i) {
      char c=s[pos+i];
      if (c>='A' && c<='Z') c=static_cast<char>(c+('a'-'A'));
      if (c!=needle[i]) break;
    }
    if (i==needle.size()) return pos;
    ++pos;
  }
  return std::string_view::npos;
}

[[nodiscard]] inline std::string normalize_reasoning_keyword(std::string_view sys_text) {
  static constexpr std::string_view kNeedle = "reasoning effort";
  std::string out;
  out.reserve(sys_text.size() + 16);
  size_t pos = 0;
  while (pos < sys_text.size()) {
    const size_t hit = find_reasoning_keyword(sys_text,kNeedle,pos);
    if (hit == std::string::npos) {
      out.append(sys_text.substr(pos));
      break;
    }
    out.append(sys_text.substr(pos, hit - pos));
    const std::string_view matched = sys_text.substr(hit, kNeedle.size());
    const bool all_upper = std::isupper(static_cast<unsigned char>(matched[0])) &&
                           std::isupper(static_cast<unsigned char>(matched[1]));
    const bool r_upper = std::isupper(static_cast<unsigned char>(matched[0]));
    const bool e_upper = std::isupper(static_cast<unsigned char>(matched[10]));
    if (all_upper) {
      out += "REASONING STRENGTH";
    } else if (r_upper && e_upper) {
      out += "Reasoning Strength";
    } else if (r_upper) {
      out += "Reasoning strength";
    } else {
      out += "reasoning strength";
    }
    pos = hit + kNeedle.size();
  }
  return out;
}

[[nodiscard]] inline bool contains_reasoning_strength_ci(std::string_view s) {
  return find_reasoning_keyword(s,"reasoning strength:") != std::string_view::npos;
}

// ============================================================================
// Chat Message & Tool Definitions (fixes Jinja `sameas` via std::optional<bool>)
// ============================================================================
struct ContentPart {
  enum class Type : uint8_t { kText, kImage, kVideo };
  Type type = Type::kText;
  std::string text;
};

struct ToolCallSpec {
  std::string id;
  std::string name;
  // Ordered key-value pairs; values are already serialized without stripping whitespace.
  std::vector<std::pair<std::string, std::string>> args;
};

struct ChatMessage {
  std::string role; // system | developer | user | tool | assistant
  std::vector<ContentPart> content;
  std::optional<std::string> reasoning;
  std::optional<std::string> recipient;
  std::optional<bool> end_turn;
  std::vector<ToolCallSpec> tool_calls;
  std::optional<std::string> name;
  std::optional<std::string> tool_call_id;
};

struct ToolDef {
  std::string name;
  std::string description;
  std::string parameters_json;
};

struct TemplateRenderOptions {
  ReasoningEffort reasoning_effort = ReasoningEffort::kXHigh;
  std::string_view cutoff_date = "2026-02-28";
  std::optional<std::string> current_date;
  std::optional<std::string> json_schema;
  bool add_generation_prompt = true;
  bool preserve_tool_ids = false;
};

inline void append_content_parts(std::string& out, const std::vector<ContentPart>& parts) {
  for (const auto& p : parts) {
    switch (p.type) {
      case ContentPart::Type::kText:  append_escaped_text(out, p.text); break;
      case ContentPart::Type::kImage: out += SpecialTokens::kPatchStr; break;
      case ContentPart::Type::kVideo: out += SpecialTokens::kVideoStr; break;
    }
  }
}

[[nodiscard]] inline std::string render_content_parts(const std::vector<ContentPart>& parts) {
  std::string out;
  append_content_parts(out, parts);
  return out;
}

[[nodiscard]] inline std::string render_atem_tool_call(const ToolCallSpec& tc, bool preserve_id=false) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out += escape_attr(tc.name);
  if (preserve_id && !tc.id.empty()) out += "\" id=\"" + escape_attr(tc.id);
  out += "\">\n";
  for (const auto& [k, v] : tc.args) {
    out += "<atem:parameter name=\"";
    out += escape_attr(k);
    out += "\">";
    out += escape_text(v);
    out += "</atem:parameter>\n";
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

[[nodiscard]] inline std::string render_chat_template(
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolDef>& tools,
    const TemplateRenderOptions& opts = {}) {
  std::string out;
  out.reserve(1024);
  out += SpecialTokens::kBosStr;

  // Build system prompt sections in exact Muse Spark Open order
  std::vector<std::string> sys_sections;
  sys_sections.emplace_back(
      "You are an open source large language model trained by Meta Superintelligence Labs");
  sys_sections.push_back("Knowledge cutoff: " + escape_header(opts.cutoff_date) + ".");
  if (opts.current_date.has_value() && !opts.current_date->empty()) {
    sys_sections.push_back("Current date: " + escape_header(*opts.current_date) + ".");
  }

  size_t msg_start = 0;
  bool caller_sets_strength=false;
  if (!messages.empty() &&
      (messages[0].role == "system" || messages[0].role == "developer")) {
    auto normalized_caller_sys = normalize_reasoning_keyword(render_content_parts(messages[0].content));
    if (!normalized_caller_sys.empty()) {
      caller_sets_strength=contains_reasoning_strength_ci(normalized_caller_sys);
      sys_sections.push_back(std::move(normalized_caller_sys));
    }
    msg_start = 1;
  }

  if (!tools.empty()) {
    std::string tool_block = "Available tools:\n";
    for (const auto& td : tools) {
      tool_block += "- " + escape_header(td.name);
      if (!td.description.empty()) {
        tool_block += ": " + escape_text(td.description);
      }
      if (!td.parameters_json.empty()) {
        tool_block += " " + escape_text(td.parameters_json);
      }
      tool_block += "\n";
    }
    sys_sections.push_back(std::move(tool_block));
  }

  if (opts.json_schema.has_value() && !opts.json_schema->empty()) {
    sys_sections.push_back("Respond with JSON matching schema: " + escape_text(*opts.json_schema));
  }

  if (!caller_sets_strength) {
    sys_sections.push_back("Reasoning strength: " +
                           std::to_string(to_reasoning_strength(opts.reasoning_effort)) + ".");
  }

  // Emit system message
  out += SpecialTokens::kStartStr;
  out += "system";
  out += SpecialTokens::kMessageStr;
  for (size_t i = 0; i < sys_sections.size(); ++i) {
    if (i > 0) out += "\n\n";
    out += sys_sections[i];
  }
  out += SpecialTokens::kEotStr;

  // Map tool_call_id -> tool name for tool response resolution
  std::unordered_map<std::string_view, std::string_view> call_id_to_name;

  for (size_t idx = msg_start; idx < messages.size(); ++idx) {
    const auto& m = messages[idx];
    if (m.role == "user") {
      out += SpecialTokens::kStartStr;
      out += "user";
      out += SpecialTokens::kMessageStr;
      append_content_parts(out,m.content);
      out += SpecialTokens::kEotStr;
    } else if (opts.preserve_tool_ids && (m.role == "system" || m.role == "developer")) {
      out += SpecialTokens::kStartStr;
      out += m.role;
      out += SpecialTokens::kMessageStr;
      append_content_parts(out,m.content);
      out += SpecialTokens::kEotStr;
    } else if (m.role == "assistant") {
      if (m.reasoning.has_value() && !m.reasoning->empty()) {
        out += SpecialTokens::kStartStr;
        out += "assistant to=self";
        out += SpecialTokens::kMessageStr;
        out += escape_text(*m.reasoning);
        out += SpecialTokens::kEomStr;
      }
      const bool has_body = m.tool_calls.empty() || std::any_of(m.content.begin(), m.content.end(),
          [](const ContentPart& part){return part.type!=ContentPart::Type::kText || !part.text.empty();});
      if (has_body) {
        const std::string rec = m.recipient.has_value() ? escape_header(*m.recipient) : "user";
        out += SpecialTokens::kStartStr;
        out += "assistant to=" + rec;
        out += SpecialTokens::kMessageStr;
        append_content_parts(out,m.content);
        const bool terminate_turn = m.end_turn.value_or(m.tool_calls.empty());
        out += terminate_turn ? SpecialTokens::kEotStr : SpecialTokens::kEomStr;
      }
      for (size_t tc_i = 0; tc_i < m.tool_calls.size(); ++tc_i) {
        const auto& tc = m.tool_calls[tc_i];
        if (!tc.id.empty()) {
          call_id_to_name[tc.id] = tc.name;
        }
        out += SpecialTokens::kStartStr;
        out += "assistant to=" + escape_header(tc.name);
        out += SpecialTokens::kMessageStr;
        out += render_atem_tool_call(tc,opts.preserve_tool_ids);
        const bool is_last = (tc_i + 1 == m.tool_calls.size());
        out += is_last ? SpecialTokens::kEotStr : SpecialTokens::kEomStr;
      }
    } else if (m.role == "tool") {
      std::string_view tname;
      if (m.name.has_value() && !m.name->empty()) {
        tname = *m.name;
      } else if (m.tool_call_id.has_value() && !m.tool_call_id->empty()) {
        auto it = call_id_to_name.find(*m.tool_call_id);
        tname = (it != call_id_to_name.end()) ? it->second : *m.tool_call_id;
      } else {
        tname = "tool";
      }
      out += SpecialTokens::kStartStr;
      out += "tool " + escape_header(tname);
      out += SpecialTokens::kMessageStr;
      out += "<tool_output name=\"" + escape_attr(tname);
      if (opts.preserve_tool_ids && m.tool_call_id.has_value())
        out += "\" tool_call_id=\"" + escape_attr(*m.tool_call_id);
      out += "\">\n";
      append_content_parts(out,m.content);
      out += "\n</tool_output>";
      out += SpecialTokens::kEotStr;
    }
  }

  if (opts.add_generation_prompt) {
    out += SpecialTokens::kStartStr;
    out += "assistant";
  }
  return out;
}

// Raw completions sometimes generate an entire ATEM header. Check the
// actual control IDs before decoding, so literal header text is preserved.
template <class Decode>
[[nodiscard]] inline std::span<const int32_t> user_reply_body(
    std::span<const int32_t> ids, Decode decode_header) {
  using T = SpecialTokens;
  auto reply = [&](std::span<const int32_t> rest) {
    if (rest.empty() || rest.front() != T::kStart) return ids;
    rest = rest.subspan(1);
    const auto end = std::find(rest.begin(), rest.end(), T::kMessage);
    if (end == rest.end()) return ids;
    const auto header = rest.first(static_cast<size_t>(end - rest.begin()));
    if (std::string_view(decode_header(header)) != "assistant to=user") return ids;
    return rest.subspan(header.size() + 1);
  };
  // Only discard earlier messages if the final recipient and turn are complete.
  if (!ids.empty() && T::is_stop_token(ids.back())) {
    const auto last = std::find(ids.rbegin(), ids.rend(), T::kEom);
    if (last != ids.rend()) {
      const auto body = reply(ids.subspan(static_cast<size_t>(last.base() - ids.begin())));
      if (body.size() > 1 && body.size() < ids.size()) return body;
    }
  }
  return reply(!ids.empty() && ids.front() == T::kEom ? ids.subspan(1) : ids);
}

// The single-turn GPU runner prepends BOS itself. Fix the recipient so
// a short completion budget is available for the user-facing answer.
[[nodiscard]] inline std::string render_direct_answer_prompt(
    const std::string& prompt, ReasoningEffort effort) {
  ChatMessage user;
  user.role = "user";
  user.content.push_back({ContentPart::Type::kText, prompt});
  TemplateRenderOptions opts;
  opts.reasoning_effort = effort;
  std::string text = render_chat_template({user}, {}, opts);
  text.erase(0, SpecialTokens::kBosStr.size());
  text += " to=user";
  text += SpecialTokens::kMessageStr;
  return text;
}

// ============================================================================
// Streaming Parser State Machine (Split-Chunk Safe & Injection Resistant)
// ============================================================================
enum class StreamEventKind : uint8_t {
  kReasoningDelta,
  kCommentaryDelta,
  kContentDelta,
  kToolCallStart,
  kToolCallArgDelta,
  kToolCallArgEnd,
  kToolCallEnd,
  kMessageEnd,
  kTurnEnd,
  kError,
};

struct StreamEvent {
  StreamEventKind kind = StreamEventKind::kContentDelta;
  std::string name;
  std::string text;
  size_t tool_index = 0;
};

class GlimmerStreamParser {
public:
  enum class State : uint8_t {
    kExpectStart,
    kInHeader,
    kInReasoning,
    kInCommentary,
    kInUserContent,
    kInToolBody,
    kInParamValue,
    kDone,
  };

  static constexpr size_t kMaxBufBytes = 1024U * 1024U; // 1 MiB DoS cap

  explicit GlimmerStreamParser(bool prompt_has_assistant_prefix = true)
      : state_(prompt_has_assistant_prefix ? State::kInHeader : State::kExpectStart) {}

  // Preferred token-ID-aware path: literal "<|eot|>" in BPE text cannot hijack state.
  void feed_token(int32_t token_id, std::string_view piece, std::vector<StreamEvent>& out) {
    if (state_ == State::kDone) return;

    if (token_id == SpecialTokens::kEos || token_id == SpecialTokens::kEot) {
      flush_active_payload(out);
      out.push_back(StreamEvent{StreamEventKind::kTurnEnd, {}, {}, tool_count_});
      state_ = State::kDone;
      return;
    }
    if (token_id == SpecialTokens::kEom) {
      flush_active_payload(out);
      out.push_back(StreamEvent{StreamEventKind::kMessageEnd, {}, {}, tool_count_});
      state_ = State::kExpectStart;
      return;
    }
    if (token_id == SpecialTokens::kStart) {
      buf_.clear();
      header_buf_.clear();
      in_invoke_ = false;
      current_tool_name_.clear();
      current_param_name_.clear();
      state_ = State::kInHeader;
      return;
    }
    if (token_id == SpecialTokens::kMessage && state_ == State::kInHeader) {
      enter_recipient_state(out);
      return;
    }

    // Normal text token payload (never interpret control tokens from piece)
    if (state_ == State::kInHeader) {
      // Wave s11p39: Reject oversized header piece before allocating into header_buf_.
      if (piece.size() > kMaxHeaderBytes || header_buf_.size() > kMaxHeaderBytes - piece.size()) {
        out.push_back(StreamEvent{StreamEventKind::kError, {}, "header exceeds limit", tool_count_});
        state_ = State::kDone;
        return;
      }
      header_buf_.append(piece);
      return;
    }
    if (state_ == State::kInReasoning) {
      if (!piece.empty()) out.push_back({StreamEventKind::kReasoningDelta, {}, std::string(piece), tool_count_});
      return;
    }
    if (state_ == State::kInCommentary) {
      if (!piece.empty()) out.push_back({StreamEventKind::kCommentaryDelta, {}, std::string(piece), tool_count_});
      return;
    }
    if (state_ == State::kInUserContent) {
      if (!piece.empty()) out.push_back({StreamEventKind::kContentDelta, {}, std::string(piece), tool_count_});
      return;
    }
    if (state_ == State::kInToolBody || state_ == State::kInParamValue) {
      if (buf_.size() + piece.size() > kMaxBufBytes) {
        out.push_back(StreamEvent{StreamEventKind::kError, {}, "ATEM buffer exceeds limit", tool_count_});
        state_ = State::kDone;
        return;
      }
      buf_.append(piece);
      parse_atem_buffer(out);
    }
  }

  // Raw-text streaming path with longest-suffix holdback for split tags.
  void feed_text(std::string_view chunk, std::vector<StreamEvent>& out) {
    if (state_ == State::kDone || chunk.empty()) return;
    if (buf_.size() + chunk.size() > kMaxBufBytes) {
      out.push_back({StreamEventKind::kError, {}, "stream buffer exceeds limit", tool_count_});
      state_ = State::kDone;
      return;
    }
    buf_.append(chunk);

    bool progress = true;
    while (progress && state_ != State::kDone) {
      progress = false;
      if (state_ == State::kExpectStart) {
        const size_t pos = buf_.find(SpecialTokens::kStartStr);
        if (pos != std::string::npos) {
          buf_.erase(0, pos + SpecialTokens::kStartStr.size());
          header_buf_.clear();
          state_ = State::kInHeader;
          progress = true;
        } else {
          keep_suffix(SpecialTokens::kStartStr.size() - 1);
        }
      } else if (state_ == State::kInHeader) {
        const size_t pos = buf_.find(SpecialTokens::kMessageStr);
        if (pos != std::string::npos) {
          header_buf_.append(buf_.data(), pos);
          buf_.erase(0, pos + SpecialTokens::kMessageStr.size());
          enter_recipient_state(out);
          progress = true;
        } else if (buf_.size() + header_buf_.size() > kMaxHeaderBytes) {
          out.push_back({StreamEventKind::kError, {}, "header exceeds limit", tool_count_});
          state_ = State::kDone;
        }
      } else if (state_ == State::kInReasoning || state_ == State::kInCommentary ||
                 state_ == State::kInUserContent) {
        const auto kind = (state_ == State::kInReasoning)   ? StreamEventKind::kReasoningDelta
                        : (state_ == State::kInCommentary)  ? StreamEventKind::kCommentaryDelta
                                                            : StreamEventKind::kContentDelta;
        const size_t p_eom = buf_.find(SpecialTokens::kEomStr);
        const size_t p_eot = buf_.find(SpecialTokens::kEotStr);
        const size_t p_eos = buf_.find(SpecialTokens::kEosStr);
        const size_t first = std::min({p_eom, p_eot, p_eos});
        if (first != std::string::npos) {
          if (first > 0) {
            out.push_back({kind, {}, buf_.substr(0, first), tool_count_});
          }
          if (first == p_eom) {
            buf_.erase(0, first + SpecialTokens::kEomStr.size());
            out.push_back({StreamEventKind::kMessageEnd, {}, {}, tool_count_});
            state_ = State::kExpectStart;
          } else if (first == p_eot) {
            buf_.erase(0, first + SpecialTokens::kEotStr.size());
            out.push_back({StreamEventKind::kTurnEnd, {}, {}, tool_count_});
            state_ = State::kDone;
          } else {
            buf_.erase(0, first + SpecialTokens::kEosStr.size());
            out.push_back({StreamEventKind::kTurnEnd, {}, {}, tool_count_});
            state_ = State::kDone;
          }
          progress = true;
        } else {
          const size_t hold = compute_ctrl_holdback(buf_);
          if (buf_.size() > hold) {
            const size_t emit_len = buf_.size() - hold;
            out.push_back({kind, {}, buf_.substr(0, emit_len), tool_count_});
            buf_.erase(0, emit_len);
          }
        }
      } else if (state_ == State::kInToolBody || state_ == State::kInParamValue) {
        const size_t before = buf_.size();
        const State prev_state = state_;
        parse_atem_buffer(out, true);
        if (state_ == State::kInToolBody || state_ == State::kInParamValue) {
          const size_t p_eom = buf_.find(SpecialTokens::kEomStr);
          const size_t p_eot = buf_.find(SpecialTokens::kEotStr);
          const size_t p_eos = buf_.find(SpecialTokens::kEosStr);
          const size_t first = std::min({p_eom, p_eot, p_eos});
          if (first != std::string::npos) {
            // Flush any partial param value / open invoke before ending message/turn.
            const std::string pre = buf_.substr(0, first);
            if (state_ == State::kInParamValue) {
              if (!pre.empty()) {
                out.push_back({StreamEventKind::kToolCallArgDelta, current_param_name_, pre, tool_count_});
              }
              out.push_back({StreamEventKind::kToolCallArgEnd, current_param_name_, {}, tool_count_});
              current_param_name_.clear();
              state_ = State::kInToolBody;
            }
            if (in_invoke_) {
              out.push_back({StreamEventKind::kToolCallEnd, current_tool_name_, {}, tool_count_});
              ++tool_count_;
              in_invoke_ = false;
            }
            if (first == p_eom) {
              buf_.erase(0, first + SpecialTokens::kEomStr.size());
              out.push_back({StreamEventKind::kMessageEnd, {}, {}, tool_count_});
              state_ = State::kExpectStart;
            } else {
              const size_t dlen = (first == p_eot) ? SpecialTokens::kEotStr.size()
                                                   : SpecialTokens::kEosStr.size();
              buf_.erase(0, first + dlen);
              out.push_back({StreamEventKind::kTurnEnd, {}, {}, tool_count_});
              state_ = State::kDone;
            }
            progress = true;
          }
        }
        if (buf_.size() != before || state_ != prev_state) {
          progress = true;
        }
      }
    }
  }

  void finish(std::vector<StreamEvent>& out) {
    if (state_ == State::kDone) return;
    flush_active_payload(out);
    state_ = State::kDone;
  }

  [[nodiscard]] State state() const noexcept { return state_; }
  [[nodiscard]] size_t tool_calls_emitted() const noexcept { return tool_count_; }

private:
  static constexpr size_t kMaxHeaderBytes = 256;
  static constexpr size_t kMaxOpenTagBytes = 4096;
  static constexpr std::string_view kParamClose = "</atem:parameter>";
  static constexpr std::string_view kInvokeClose = "</atem:invoke>";

  [[nodiscard]] static bool is_space_or_start(std::string_view s, size_t pos) noexcept {
    if (pos == 0) return true;
    const char c = s[pos - 1];
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }

  [[nodiscard]] static size_t find_tag_delimited(std::string_view text,
                                                 std::string_view tag_prefix) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
      const size_t hit = text.find(tag_prefix, pos);
      if (hit == std::string_view::npos) return std::string_view::npos;
      const size_t after = hit + tag_prefix.size();
      if (after >= text.size()) return std::string_view::npos;
      const char next = text[after];
      if (next == ' ' || next == '\t' || next == '\n' || next == '\r' || next == '>' || next == '/') {
        return hit;
      }
      pos = after;
    }
    return std::string_view::npos;
  }

  void enter_recipient_state(std::vector<StreamEvent>& out) {
    // Word-boundary match for "to=" so e.g. "crypto=foo" does not match.
    size_t to_pos = std::string::npos;
    size_t search = 0;
    while (search < header_buf_.size()) {
      const size_t hit = header_buf_.find("to=", search);
      if (hit == std::string::npos) break;
      if (is_space_or_start(header_buf_, hit)) {
        to_pos = hit;
        break;
      }
      search = hit + 3;
    }

    if (to_pos == std::string::npos) {
      current_recipient_ = "user";
    } else {
      current_recipient_ = header_buf_.substr(to_pos + 3);
      while (!current_recipient_.empty() &&
             (current_recipient_.back() == ' ' || current_recipient_.back() == '\t')) {
        current_recipient_.pop_back();
      }
    }
    if (current_recipient_.find('\n') != std::string::npos ||
        current_recipient_.find('\r') != std::string::npos) {
      out.push_back({StreamEventKind::kError, {}, "invalid newline in recipient header", tool_count_});
      state_ = State::kDone;
      return;
    }
    header_buf_.clear();
    if (current_recipient_ == "self") {
      state_ = State::kInReasoning;
    } else if (current_recipient_ == "commentary") {
      state_ = State::kInCommentary;
    } else if (current_recipient_ == "user") {
      state_ = State::kInUserContent;
    } else {
      state_ = State::kInToolBody;
      in_invoke_ = false;
    }
  }

  static std::optional<std::string> extract_name_attr(std::string_view tag) {
    // Require whitespace before name=" so e.g. filename="x" does not match.
    size_t search = 0;
    while (search < tag.size()) {
      const size_t npos = tag.find("name=\"", search);
      if (npos == std::string_view::npos) return std::nullopt;
      if (npos > 0 && (tag[npos - 1] == ' ' || tag[npos - 1] == '\t' ||
                       tag[npos - 1] == '\n' || tag[npos - 1] == '\r')) {
        const size_t vstart = npos + 6;
        const size_t vend = tag.find('"', vstart);
        if (vend == std::string_view::npos) return std::nullopt;
        return unescape_xml_attr(tag.substr(vstart, vend - vstart));
      }
      search = npos + 6;
    }
    return std::nullopt;
  }

  void parse_atem_buffer(std::vector<StreamEvent>& out, bool stop_on_ctrl = false) {
    while (true) {
      if (state_ == State::kInParamValue) {
        const size_t cpos = buf_.find(kParamClose);
        const size_t ctrl_pos = stop_on_ctrl
                                    ? std::min({buf_.find(SpecialTokens::kEomStr),
                                                buf_.find(SpecialTokens::kEotStr),
                                                buf_.find(SpecialTokens::kEosStr)})
                                    : std::string::npos;
        if (cpos != std::string::npos && (ctrl_pos == std::string::npos || cpos < ctrl_pos)) {
          if (cpos > 0) {
            out.push_back({StreamEventKind::kToolCallArgDelta, current_param_name_,
                           buf_.substr(0, cpos), tool_count_});
          }
          buf_.erase(0, cpos + kParamClose.size());
          out.push_back({StreamEventKind::kToolCallArgEnd, current_param_name_, {}, tool_count_});
          current_param_name_.clear();
          state_ = State::kInToolBody;
          continue;
        }
        if (ctrl_pos != std::string::npos) {
          return; // Let feed_text flush param & close invoke on control token
        }
        // Hold back suffix that could be prefix of </atem:parameter> or control tokens
        const size_t hold = stop_on_ctrl
                                ? std::max(longest_prefix_suffix(buf_, kParamClose),
                                           compute_ctrl_holdback(buf_))
                                : longest_prefix_suffix(buf_, kParamClose);
        if (buf_.size() > hold) {
          const size_t emit_len = buf_.size() - hold;
          out.push_back({StreamEventKind::kToolCallArgDelta, current_param_name_,
                         buf_.substr(0, emit_len), tool_count_});
          buf_.erase(0, emit_len);
        }
        return;
      }

      // state_ == State::kInToolBody
      if (!in_invoke_) {
        const size_t ipos = find_tag_delimited(buf_, "<atem:invoke");
        if (ipos == std::string::npos) return;
        const size_t gt = buf_.find('>', ipos);
        if (gt == std::string::npos) {
          if (buf_.size() - ipos > kMaxOpenTagBytes) {
            out.push_back({StreamEventKind::kError, {}, "unclosed <atem:invoke tag exceeds limit",
                           tool_count_});
            buf_.clear();
            state_ = State::kDone;
          }
          return;
        }
        const std::string_view tag(buf_.data() + ipos, gt - ipos + 1);
        auto tname = extract_name_attr(tag);
        current_tool_name_ = tname.value_or(current_recipient_);
        buf_.erase(0, gt + 1);
        in_invoke_ = true;
        out.push_back({StreamEventKind::kToolCallStart, current_tool_name_, {}, tool_count_});
        continue;
      }

      const size_t ppos = find_tag_delimited(buf_, "<atem:parameter");
      const size_t epos = buf_.find(kInvokeClose);
      if (ppos != std::string::npos && (epos == std::string::npos || ppos < epos)) {
        const size_t gt = buf_.find('>', ppos);
        if (gt == std::string::npos) {
          if (buf_.size() - ppos > kMaxOpenTagBytes) {
            out.push_back({StreamEventKind::kError, {}, "unclosed <atem:parameter tag exceeds limit",
                           tool_count_});
            buf_.clear();
            state_ = State::kDone;
          }
          return;
        }
        const std::string_view tag(buf_.data() + ppos, gt - ppos + 1);
        auto pname = extract_name_attr(tag);
        current_param_name_ = pname.value_or("");
        buf_.erase(0, gt + 1);
        state_ = State::kInParamValue;
        continue;
      }
      if (epos != std::string::npos) {
        buf_.erase(0, epos + kInvokeClose.size());
        out.push_back({StreamEventKind::kToolCallEnd, current_tool_name_, {}, tool_count_});
        ++tool_count_;
        in_invoke_ = false;
        continue;
      }
      return;
    }
  }

  void flush_active_payload(std::vector<StreamEvent>& out) {
    if (state_ == State::kInParamValue) {
      if (!buf_.empty()) {
        out.push_back({StreamEventKind::kToolCallArgDelta, current_param_name_, buf_, tool_count_});
        buf_.clear();
      }
      out.push_back({StreamEventKind::kToolCallArgEnd, current_param_name_, {}, tool_count_});
      current_param_name_.clear();
      state_ = State::kInToolBody;
    }
    if (state_ == State::kInToolBody && in_invoke_) {
      out.push_back({StreamEventKind::kToolCallEnd, current_tool_name_, {}, tool_count_});
      ++tool_count_;
      in_invoke_ = false;
      buf_.clear();
      return;
    }
    if (buf_.empty()) return;
    if (state_ == State::kInReasoning) {
      out.push_back({StreamEventKind::kReasoningDelta, {}, buf_, tool_count_});
    } else if (state_ == State::kInCommentary) {
      out.push_back({StreamEventKind::kCommentaryDelta, {}, buf_, tool_count_});
    } else if (state_ == State::kInUserContent) {
      out.push_back({StreamEventKind::kContentDelta, {}, buf_, tool_count_});
    }
    buf_.clear();
  }

  void keep_suffix(size_t max_len) {
    if (buf_.size() > max_len) {
      buf_.erase(0, buf_.size() - max_len);
    }
  }

  [[nodiscard]] static size_t longest_prefix_suffix(std::string_view text,
                                                    std::string_view needle) noexcept {
    if (needle.empty()) return 0;
    const size_t max_k = std::min(text.size(), needle.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
      if (text.substr(text.size() - k) == needle.substr(0, k)) {
        return k;
      }
    }
    return 0;
  }

  [[nodiscard]] static size_t compute_ctrl_holdback(std::string_view text) noexcept {
    return std::max({
        longest_prefix_suffix(text, SpecialTokens::kEomStr),
        longest_prefix_suffix(text, SpecialTokens::kEotStr),
        longest_prefix_suffix(text, SpecialTokens::kEosStr),
    });
  }

  State state_ = State::kInHeader;
  std::string buf_;
  std::string header_buf_;
  std::string current_recipient_;
  std::string current_tool_name_;
  std::string current_param_name_;
  bool in_invoke_ = false;
  size_t tool_count_ = 0;
};

}  // namespace strata::glimmer
