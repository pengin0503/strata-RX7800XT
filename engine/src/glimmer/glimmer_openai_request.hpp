#pragma once

#include "glimmer_serve_json.hpp"
#include "glimmer_chat_template.hpp"
#include "glimmer_utf8.hpp"
#include "glimmer_serve_sse_utils.hpp"

#include <cstdlib>
#include <charconv>
#include <optional>
#include <cstdio>
#include <initializer_list>
#include <utility>

namespace strata::glimmer::openai {

struct TokenLimits {
    int32_t default_tokens{512};
    int32_t max_tokens{1048576};
};

// Keep structured metadata separate from the short text-only hot path.
// Sparse entries avoid a per-message vector even for large text histories.
struct ToolMessageFields {
    size_t message_index{};
    std::string calls_json;
    std::string call_id;
    std::string name;
    std::string reasoning;
    std::string recipient;
    std::optional<bool> end_turn;
};
struct StructuredConversation {
    std::vector<ChatMessage> messages;
    std::vector<ToolDef> tools;
};

struct RequestedSampling {
    bool supplied{};
    std::optional<double> temperature;
    // Native Glimmer presently exposes greedy verification only. Report the
    // effective mode rather than silently claiming requested sampling.
    void diagnose_greedy() const {
        if (supplied && (!temperature || *temperature != 0.0))
            std::fprintf(stderr, "[glimmer HTTP] requested temperature not applied; effective temperature=0 (greedy)\n");
    }
};

struct ParsedChatReq {
    std::string model{"muse-glimmer-1.5-30b"};
    std::vector<std::pair<std::string, std::string>> messages;
    std::vector<ToolMessageFields> tool_history;
    std::string tools_json;
    RequestedSampling sampling;
    int32_t max_tokens{512};
    bool stream{false};
    bool include_usage{false};
    serve_sse::StopSequenceConfig stop{};
};

struct ParsedCompletionReq {
    std::string model{"muse-glimmer-1.5-30b"};
    std::string prompt;
    RequestedSampling sampling;
    int32_t max_tokens{512};
    bool stream{false};
    bool include_usage{false};
    serve_sse::StopSequenceConfig stop{};
};

namespace json = strata::glimmer::detail;

// Collect borrowed value spans in one traversal. Only keys are decoded here.
// Keep the first occurrence, as in the single-pass request parsers.
using Field = std::pair<std::string_view, std::string_view&>;
inline bool read_fields(std::string_view src, size_t& pos, std::initializer_list<Field> fields) {
    json::skip_json_ws(src, pos);
    if (pos == src.size() || src[pos++] != '{') return false;
    json::skip_json_ws(src, pos);
    if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
    std::string key;
    while (pos < src.size()) {
        if (!json::parse_json_string_token(src, pos, &key)) return false;
        json::skip_json_ws(src, pos);
        if (pos == src.size() || src[pos++] != ':') return false;
        json::skip_json_ws(src, pos);
        const size_t start = pos;
        if (!json::skip_json_value(src, pos, 1)) return false;
        for (const auto& [name, value] : fields) {
            if (name == key && value.empty()) value = src.substr(start, pos - start);
        }
        json::skip_json_ws(src, pos);
        if (pos == src.size()) return false;
        if (src[pos] == '}') { ++pos; return true; }
        if (src[pos++] != ',') return false;
        json::skip_json_ws(src, pos);
    }
    return false;
}

inline bool read_request(std::string_view body, std::initializer_list<Field> fields) {
    size_t pos = 0;
    // Validate raw bytes once. The JSON parser checks escaped UTF-16 pairs.
    const bool fast_utf8 =
        json::simd_utf8_enabled(std::getenv("STRATA_KFD_FAST_UTF8"));
    if (!json::valid_utf8(body, fast_utf8) || !read_fields(body, pos, fields)) return false;
    json::skip_json_ws(body, pos);
    return pos == body.size();
}

inline bool read_string(std::string_view value, std::string& out) {
    size_t pos = 0;
    return json::parse_json_string_token(value, pos, &out) && pos == value.size();
}

inline bool read_limit(std::string_view value, int32_t& out, int32_t max_tokens = 1048576) {
    if (value.empty() || value == "null") return true;
    int64_t n = 0;
    if (!strata::common::parse_i64_strict(value, 1, max_tokens, n)) return false;
    out = static_cast<int32_t>(n);
    return true;
}

// The enclosing read_fields has already validated separators and nesting.
template<class Read>
inline bool read_objects(std::string_view array, Read read) {
    if (!array.starts_with('[')) return false;
    size_t pos = 1;
    json::skip_json_ws(array, pos);
    while (pos < array.size() && array[pos] != ']') {
        if (!read(pos)) return false;
        json::skip_json_ws(array, pos);
        if (pos < array.size() && array[pos] == ',') ++pos;
        json::skip_json_ws(array, pos);
    }
    return pos < array.size() && array[pos] == ']';
}

inline bool parse_message_content(std::string_view value, std::string& out) {
    out.clear();
    if (value == "null") return true;
    if (value.starts_with('"')) return read_string(value, out);
    return read_objects(value, [&](size_t& pos) {
        // This endpoint passes only (role,text) to the model. Never turn
        // distinct images into the same text-only prompt and KV cache key.
        std::string_view text, type, image, input_image, audio, video, file;
        if (!read_fields(value, pos, {{"text", text}, {"type", type}, {"image_url", image},
                {"input_image", input_image}, {"input_audio", audio}, {"video_url", video},
                {"file", file}})) return false;
        if (!image.empty() || !input_image.empty() || !audio.empty() ||
            !video.empty() || !file.empty()) return false;
        if (!type.empty()) {
            std::string kind;
            if (!read_string(type, kind) || (kind != "text" && kind != "input_text" &&
                    kind != "output_text") || text.empty()) return false;
        }
        if (text.empty()) return true;
        std::string piece;
        if (!read_string(text, piece)) return false;
        if (!out.empty() && !piece.empty()) out.push_back('\n');
        out += piece;
        return true;
    });
}

inline std::optional<double> parse_temperature(std::string_view raw) noexcept {
    if (raw.empty()) return std::nullopt;
    double v = 0;
    const auto [ptr, ec] = std::from_chars(raw.data(), raw.data()+raw.size(), v);
    if (ec != std::errc{} || ptr != raw.data()+raw.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

inline bool parse_lora_update(std::string_view body, size_t& index, float& scale) {
    std::string_view raw_index,raw_scale;
    if (!read_request(body,{{"index",raw_index},{"scale",raw_scale}})) return false;
    uint64_t idx=0;
    if (!strata::common::parse_u64_strict(raw_index,0,std::numeric_limits<size_t>::max(),idx)) return false;
    const auto value=parse_temperature(raw_scale);
    if (!value || *value < -std::numeric_limits<float>::max() ||
        *value > std::numeric_limits<float>::max()) return false;
    index=static_cast<size_t>(idx);
    scale=static_cast<float>(*value);
    return true;
}
inline bool parse_arguments(std::string_view src, ToolCallSpec& out) {
    size_t pos=0;
    json::skip_json_ws(src,pos);
    if (pos == src.size() || src[pos++] != '{') return false;
    json::skip_json_ws(src,pos);
    if (pos < src.size() && src[pos] == '}') {
        ++pos;
        json::skip_json_ws(src,pos);
        return pos == src.size();
    }
    while (pos < src.size()) {
        std::string key;
        if (!json::parse_json_string_token(src,pos,&key)) return false;
        json::skip_json_ws(src,pos);
        if (pos == src.size() || src[pos++] != ':') return false;
        json::skip_json_ws(src,pos);
        const size_t first=pos;
        if (!json::skip_json_value(src,pos,1)) return false;
        out.args.emplace_back(std::move(key),src.substr(first,pos-first));
        json::skip_json_ws(src,pos);
        if (pos == src.size()) return false;
        if (src[pos] == '}') {
            ++pos;
            json::skip_json_ws(src,pos);
            return pos == src.size();
        }
        if (src[pos++] != ',') return false;
        json::skip_json_ws(src,pos);
    }
    return false;
}

inline bool parse_tool_call(std::string_view array,size_t& pos,ToolCallSpec& call) {
    std::string_view id, type, fn;
    if (!read_fields(array,pos,{{"id",id},{"type",type},{"function",fn}})) return false;
    std::string kind;
    if (!type.empty() && (!read_string(type,kind) || kind!="function")) return false;
    if (!id.empty() && !read_string(id,call.id)) return false;
    std::string_view name,args;
    size_t fp=0;
    if (!read_fields(fn,fp,{{"name",name},{"arguments",args}}) || !read_string(name,call.name) ||
        call.name.empty()) return false;
    if (args.empty()) return true;
    std::string unquoted;
    if (args.starts_with('"')) {
        if (!read_string(args,unquoted)) return false;
        args=unquoted;
    }
    return parse_arguments(args,call);
}

inline bool parse_tool_definition(std::string_view array,size_t& pos,ToolDef& def) {
    std::string_view type, fn;
    if (!read_fields(array,pos,{{"type",type},{"function",fn}})) return false;
    std::string kind;
    if (!type.empty() && (!read_string(type,kind) || kind!="function")) return false;
    std::string_view name, desc, params;
    size_t fp=0;
    if (!read_fields(fn,fp,{{"name",name},{"description",desc},{"parameters",params}}) ||
        !read_string(name,def.name) || def.name.empty()) return false;
    if (!desc.empty() && !read_string(desc,def.description)) return false;
    if (!params.empty()) def.parameters_json=params;
    return true;
}

inline bool has_tool_metadata(const ParsedChatReq& req) noexcept {
    return !req.tools_json.empty() || !req.tool_history.empty();
}

// This route is used only for the existing Muse/ATEM chat template. A
// malformed/unsupported extension keeps the legacy accepted request path
// with a diagnostic; unsupported fields are not a model admission veto.
inline std::optional<StructuredConversation> structured_conversation(const ParsedChatReq& req) {
    if (!has_tool_metadata(req)) return std::nullopt;
    StructuredConversation out;
    if (!req.tools_json.empty() && !read_objects(req.tools_json,[&](size_t& pos) {
          ToolDef def;
          if (!parse_tool_definition(req.tools_json,pos,def)) return false;
          out.tools.push_back(std::move(def));
          return true;
        })) return std::nullopt;
    out.messages.reserve(req.messages.size());
    size_t next=0;
    for (size_t i=0;i<req.messages.size();++i) {
        const auto& [role,content]=req.messages[i];
        ChatMessage msg;
        msg.role=role;
        if (role!="user" && role!="assistant" && role!="system" && role!="developer" && role!="tool")
            return std::nullopt;
        if (!content.empty()) msg.content.push_back({ContentPart::Type::kText,content});
        if (next<req.tool_history.size() && req.tool_history[next].message_index==i) {
            const auto& ext=req.tool_history[next++];
            if (!ext.reasoning.empty()) msg.reasoning=ext.reasoning;
            if (!ext.recipient.empty()) msg.recipient=ext.recipient;
            if (ext.end_turn.has_value()) msg.end_turn=ext.end_turn;
            if (!ext.name.empty()) msg.name=ext.name;
            if (!ext.call_id.empty()) msg.tool_call_id=ext.call_id;
            if (!ext.calls_json.empty() && (role!="assistant" ||
                !read_objects(ext.calls_json,[&](size_t& pos) {
                    ToolCallSpec call;
                    if (!parse_tool_call(ext.calls_json,pos,call)) return false;
                    msg.tool_calls.push_back(std::move(call));
                    return true;
                }))) return std::nullopt;
        }
        out.messages.push_back(std::move(msg));
    }
    return next==req.tool_history.size() ? std::optional<StructuredConversation>(std::move(out)) : std::nullopt;
}

namespace parse_detail {

// Consume one already-proven JSON value and keep its first-occurrence span.
inline bool take_span(std::string_view src, size_t& pos,
                      std::string_view& dst, bool& seen) {
    const size_t start = pos;
    if (!json::skip_json_value(src, pos, 1)) return false;
    if (!seen) {
        seen = true;
        dst = src.substr(start, pos - start);
    }
    return true;
}

// Parse one chat message object directly, decoding role/content strings in the
// same traversal that skips unknown fields (validation matches read_fields).
inline bool parse_message_object(std::string_view src, size_t& pos,
                                 ParsedChatReq& request) {
    auto& out=request.messages;
    if (pos >= src.size() || src[pos] != '{') return false;
    ++pos;
    json::skip_json_ws(src, pos);
    if (pos < src.size() && src[pos] == '}') return false;  // missing role

    bool role_seen = false;
    bool content_seen = false;
    bool content_string = false;
    bool calls_seen = false;
    bool calls_is_array = false;
    std::string_view calls_span, call_id_span, name_span;
    bool call_id_seen=false,name_seen=false,reason_seen=false,recipient_seen=false,end_seen=false;
    std::string_view reason_span,recipient_span,end_span;
    std::string role;
    std::string content;
    std::string_view content_span;
    std::string key;
    while (pos < src.size()) {
        if (!json::parse_json_string_token(src, pos, &key)) return false;
        json::skip_json_ws(src, pos);
        if (pos >= src.size() || src[pos++] != ':') return false;
        json::skip_json_ws(src, pos);
        if (pos >= src.size()) return false;
        if (key == "role" && !role_seen) {
            role_seen = true;
            if (src[pos] != '"' || !json::parse_json_string_token(src, pos, &role)) return false;
        } else if (key == "content" && !content_seen) {
            content_seen = true;
            if (src[pos] == '"') {
                content_string = true;
                if (!json::parse_json_string_token(src, pos, &content)) return false;
            } else {
                const size_t start = pos;
                if (!json::skip_json_value(src, pos, 3)) return false;
                content_span = src.substr(start, pos - start);
            }
        } else if (key == "tool_calls" && !calls_seen) {
            calls_seen = true;
            const size_t start = pos;
            if (!json::skip_json_value(src, pos, 3)) return false;
            calls_span=src.substr(start,pos-start);
            calls_is_array = calls_span.starts_with('[');
        } else if (key == "reasoning_content") {
            if (!take_span(src,pos,reason_span,reason_seen)) return false;
        } else if (key == "recipient") {
            if (!take_span(src,pos,recipient_span,recipient_seen)) return false;
        } else if (key == "end_turn") {
            if (!take_span(src,pos,end_span,end_seen)) return false;
        } else if (key == "tool_call_id") {
            if (!take_span(src,pos,call_id_span,call_id_seen)) return false;
        } else if (key == "name") {
            if (!take_span(src,pos,name_span,name_seen)) return false;
        } else {
            if (!json::skip_json_value(src, pos, 3)) return false;
        }
        json::skip_json_ws(src, pos);
        if (pos >= src.size()) return false;
        if (src[pos] == '}') { ++pos; break; }
        if (src[pos++] != ',') return false;
        json::skip_json_ws(src, pos);
    }
    if (!role_seen) return false;
    if (!content_seen) {
        if (!(role == "assistant" && (calls_is_array || reason_span.starts_with('"')))) return false;
    } else if (!content_string) {
        if (!parse_message_content(content_span, content)) return false;
    }
    ToolMessageFields ext;
    ext.message_index=out.size();
    auto nonempty_array=[](std::string_view a) {
        if (a.empty() || a=="null") return false;
        if (!a.starts_with('[')) return true;
        size_t p=1; json::skip_json_ws(a,p);
        return p<a.size() && a[p]!=']';
    };
    if (nonempty_array(calls_span)) ext.calls_json=calls_span;
    if (!call_id_span.empty()) (void)read_string(call_id_span,ext.call_id);
    if (role=="tool" && !name_span.empty()) (void)read_string(name_span,ext.name);
    if (role=="assistant") {
        if (reason_span.starts_with('"')) (void)read_string(reason_span,ext.reasoning);
        if (recipient_span.starts_with('"')) (void)read_string(recipient_span,ext.recipient);
        if (end_span=="true" || end_span=="false") ext.end_turn=end_span=="true";
    }
    if (!ext.calls_json.empty() || !ext.call_id.empty() || !ext.name.empty() ||
        !ext.reasoning.empty() || !ext.recipient.empty() || ext.end_turn.has_value())
        request.tool_history.push_back(std::move(ext));
    out.emplace_back(std::move(role), std::move(content));
    return true;
}

inline bool parse_messages_array(std::string_view src, size_t& pos,
                                 ParsedChatReq& out) {
    if (pos >= src.size() || src[pos] != '[') return false;
    ++pos;
    json::skip_json_ws(src, pos);
    if (pos >= src.size()) return false;
    if (src[pos] == ']') { ++pos; return true; }
    while (pos < src.size()) {
        if (!parse_message_object(src, pos, out)) return false;
        json::skip_json_ws(src, pos);
        if (pos >= src.size()) return false;
        if (src[pos] == ']') { ++pos; return true; }
        if (src[pos++] != ',') return false;
        json::skip_json_ws(src, pos);
    }
    return false;
}

// One traversal over the top-level object: known fields are decoded directly
// while unknown fields and duplicate values are still validated by skip_json_value.
template <bool IsChat, class Request>
inline bool parse_openai_request(std::string_view body, Request& out, TokenLimits limits) {
    out = Request{};
    out.max_tokens = limits.default_tokens;
    if (!json::valid_utf8(
            body, json::simd_utf8_enabled(std::getenv("STRATA_KFD_FAST_UTF8")))) {
        return false;
    }

    size_t pos = 0;
    json::skip_json_ws(body, pos);
    if (pos >= body.size() || body[pos++] != '{') return false;
    json::skip_json_ws(body, pos);

    std::string_view model, limit, completion_limit, stream, options, stop, temperature, tools;
    bool temperature_seen=false,tools_seen=false;
    bool model_seen = false, limit_seen = false, completion_seen = false;
    bool stream_seen = false, options_seen = false, stop_seen = false;
    bool input_seen = false;
    std::string key;

    if (pos < body.size() && body[pos] == '}') {
        ++pos;
    } else {
        for (;;) {
            if (!json::parse_json_string_token(body, pos, &key)) return false;
            json::skip_json_ws(body, pos);
            if (pos >= body.size() || body[pos++] != ':') return false;
            json::skip_json_ws(body, pos);
            if (pos >= body.size()) return false;

            if (key == "model") {
                if (!take_span(body, pos, model, model_seen)) return false;
            } else if (key == "max_tokens") {
                if (!take_span(body, pos, limit, limit_seen)) return false;
            } else if (key == "max_completion_tokens") {
                if (!take_span(body, pos, completion_limit, completion_seen)) return false;
            } else if (key == "stream") {
                if (!take_span(body, pos, stream, stream_seen)) return false;
            } else if (key == "stream_options") {
                if (!take_span(body, pos, options, options_seen)) return false;
            } else if (key == "stop") {
                if (!take_span(body, pos, stop, stop_seen)) return false;
            } else if (key == "temperature") {
                if (!take_span(body,pos,temperature,temperature_seen)) return false;
            } else if (key == "tools") {
                if (!take_span(body,pos,tools,tools_seen)) return false;
            } else if (key == "messages") {
                if constexpr (IsChat) {
                    if (!input_seen) {
                        input_seen = true;
                        if (!parse_messages_array(body, pos, out)) return false;
                    } else if (!json::skip_json_value(body, pos, 1)) {
                        return false;
                    }
                } else if (!json::skip_json_value(body, pos, 1)) {
                    return false;
                }
            } else if (key == "prompt") {
                if constexpr (!IsChat) {
                    if (!input_seen) {
                        input_seen = true;
                        if (body[pos] != '"' ||
                            !json::parse_json_string_token(body, pos, &out.prompt)) return false;
                    } else if (!json::skip_json_value(body, pos, 1)) {
                        return false;
                    }
                } else if (!json::skip_json_value(body, pos, 1)) {
                    return false;
                }
            } else {
                if (!json::skip_json_value(body, pos, 1)) return false;
            }

            json::skip_json_ws(body, pos);
            if (pos >= body.size()) return false;
            if (body[pos] == '}') { ++pos; break; }
            if (body[pos++] != ',') return false;
            json::skip_json_ws(body, pos);
        }
    }
    json::skip_json_ws(body, pos);
    if (pos != body.size()) return false;

    if (model.starts_with('"') && model.size() > 2 && !read_string(model, out.model)) return false;
    if (IsChat && !completion_limit.empty() && completion_limit != "null") limit = completion_limit;
    if (!read_limit(limit, out.max_tokens, limits.max_tokens)) return false;
    out.stream = stream == "true";
    out.include_usage = serve_sse::parse_include_usage_at(options, 0);
    if (!stop.empty() && !serve_sse::parse_stop_sequences_at(stop, 0, out.stop)) return false;
    if (temperature_seen && temperature!="null") {
        out.sampling.supplied=true;
        out.sampling.temperature=parse_temperature(temperature);
    }
    if constexpr (IsChat) {
        if (tools_seen && tools!="null") {
            size_t t=tools.starts_with('[')?1:0;
            json::skip_json_ws(tools,t);
            if (t>=tools.size() || tools[t]!=']') out.tools_json=tools;
        }
        return input_seen && !out.messages.empty();
    } else {
        return input_seen;
    }
}

}  // namespace parse_detail

inline bool parse_openai_chat_request(std::string_view body, ParsedChatReq& out,
                                      TokenLimits limits = {}) {
    return parse_detail::parse_openai_request<true>(body, out, limits);
}

inline bool parse_openai_completion_request(std::string_view body, ParsedCompletionReq& out) {
    return parse_detail::parse_openai_request<false>(body, out, TokenLimits{});
}

} // namespace strata::glimmer::openai
