#pragma once

#include "glimmer_serve_json.hpp"
#include "glimmer_utf8.hpp"
#include "glimmer_serve_sse_utils.hpp"

#include <cstdlib>
#include <initializer_list>
#include <utility>

namespace strata::glimmer::openai {

struct TokenLimits {
    int32_t default_tokens{512};
    int32_t max_tokens{1048576};
};

struct ParsedChatReq {
    std::string model{"muse-glimmer-1.5-30b"};
    std::vector<std::pair<std::string, std::string>> messages;
    int32_t max_tokens{512};
    bool stream{false};
    bool include_usage{false};
    serve_sse::StopSequenceConfig stop{};
};

struct ParsedCompletionReq {
    std::string model{"muse-glimmer-1.5-30b"};
    std::string prompt;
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
                                 std::vector<std::pair<std::string, std::string>>& out) {
    if (pos >= src.size() || src[pos] != '{') return false;
    ++pos;
    json::skip_json_ws(src, pos);
    if (pos < src.size() && src[pos] == '}') return false;  // missing role

    bool role_seen = false;
    bool content_seen = false;
    bool content_string = false;
    bool calls_seen = false;
    bool calls_is_array = false;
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
            calls_is_array = src.substr(start, pos - start).starts_with('[');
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
        if (!(role == "assistant" && calls_is_array)) return false;
    } else if (!content_string) {
        if (!parse_message_content(content_span, content)) return false;
    }
    out.emplace_back(std::move(role), std::move(content));
    return true;
}

inline bool parse_messages_array(std::string_view src, size_t& pos,
                                 std::vector<std::pair<std::string, std::string>>& out) {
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

    std::string_view model, limit, completion_limit, stream, options, stop;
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
            } else if (key == "messages") {
                if constexpr (IsChat) {
                    if (!input_seen) {
                        input_seen = true;
                        if (!parse_messages_array(body, pos, out.messages)) return false;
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
    if constexpr (IsChat) {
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
