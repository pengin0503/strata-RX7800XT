#pragma once

#include "glimmer_serve_json.hpp"
#include "glimmer_utf8.hpp"
#include "glimmer_serve_sse_utils.hpp"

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
// Keep the first occurrence, as in find_top_level_key.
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
    if (!json::valid_utf8(body) || !read_fields(body, pos, fields)) return false;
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
        std::string_view text;
        if (!read_fields(value, pos, {{"text", text}})) return false;
        if (text.empty()) return true;
        std::string piece;
        if (!read_string(text, piece)) return false;
        if (!out.empty() && !piece.empty()) out.push_back('\n');
        out += piece;
        return true;
    });
}

template<class Request>
inline bool read_openai_request(std::string_view body, Request& out, std::string_view input_key,
                                std::string_view& input, TokenLimits limits = {}) {
    out = Request{};
    out.max_tokens = limits.default_tokens;
    std::string_view model, limit, completion_limit, stream, options, stop;
    if (!read_request(body, {{input_key, input}, {"model", model}, {"stream", stream},
                             {"max_tokens", limit}, {"max_completion_tokens", completion_limit},
                             {"stream_options", options}, {"stop", stop}})) return false;
    if (model.starts_with('"') && model.size() > 2 && !read_string(model, out.model)) return false;
    if (input_key == "messages" && !completion_limit.empty() && completion_limit != "null") {
        limit = completion_limit;
    }
    if (!read_limit(limit, out.max_tokens, limits.max_tokens)) return false;
    out.stream = stream == "true";
    out.include_usage = serve_sse::parse_include_usage_at(options, 0);
    return stop.empty() || serve_sse::parse_stop_sequences_at(stop, 0, out.stop);
}

inline bool parse_openai_chat_request(std::string_view body, ParsedChatReq& out, TokenLimits limits = {}) {
    std::string_view messages;
    if (!read_openai_request(body, out, "messages", messages, limits)) return false;
    return read_objects(messages, [&](size_t& pos) {
        std::string_view role, content, calls;
        if (!read_fields(messages, pos, {{"role", role}, {"content", content}, {"tool_calls", calls}})) return false;
        std::string r, c;
        if (!read_string(role, r)) return false;
        // Assistant tool calls may omit content. As with explicit null, the
        // text-only chat template emits an empty message for that turn.
        if (content.empty() && r == "assistant" && calls.starts_with('[')) content = "null";
        if (!parse_message_content(content, c)) return false;
        out.messages.emplace_back(std::move(r), std::move(c));
        return true;
    }) && !out.messages.empty();
}

inline bool parse_openai_completion_request(std::string_view body, ParsedCompletionReq& out) {
    std::string_view prompt;
    return read_openai_request(body, out, "prompt", prompt) && read_string(prompt, out.prompt);
}

} // namespace strata::glimmer::openai
