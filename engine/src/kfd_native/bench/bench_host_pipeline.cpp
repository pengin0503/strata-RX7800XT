// Host-only KFD input pipeline. Build with -std=c++23 -O3 -march=native
// -Iengine/src/kfd_native -Iengine/src/glimmer -Iengine/include.
#include "glimmer_chat_prompt.hpp"
#include "kfd_df2_wave_bc.hpp"
#include "kfd_http_server.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
using namespace strata::kfd;
using namespace strata::glimmer::tokenizer;

void check(bool ok) {
    if (!ok) std::abort();
}

// Warm once. Keep a result visible to the caller for every timed operation.
template<class F>
void measure(const char* label, unsigned iterations, F run) {
    using Clock = std::chrono::steady_clock;
    size_t sum = run();
    const auto start = Clock::now();
    for (unsigned i = 0; i < iterations; ++i) sum += run();
    const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
    std::printf("%-24s %10.2f us/op  check=%zu\n", label, elapsed.count() / iterations, sum);
}

std::string repeat(std::string_view fragment) {
    std::string s;
    while (s.size() < 262144) s += fragment;
    return s;
}
} // namespace

int main() {
    auto tok = GlimmerBpeTokenizer::make_synthetic();
    const auto ascii = repeat("hello there hello the world ");
    const auto mixed = repeat("int x = 42; // 日本語 🚀 hello ");
    std::vector<int32_t> ids;
    for (const auto* input : {&ascii, &mixed}) {
        measure(input == &ascii ? "encode/ASCII" : "encode/mixed", 8, [&] {
            check(tok.encode(*input, ids));
            return ids.size();
        });
        check(tok.decode(ids) == *input);
        measure(input == &ascii ? "decode/ASCII" : "decode/mixed", 16, [&] {
            return tok.decode(ids).size();
        });
    }

#ifdef GLIMMER_HAVE_PCRE2
    tok.enable_llama4_split(true);
    for (const auto* input : {&ascii, &mixed}) {
        measure(input == &ascii ? "llama4/ASCII" : "llama4/mixed", 8, [&] {
            check(tok.encode(*input, ids));
            return ids.size();
        });
        check(tok.decode(ids) == *input);
    }
#endif

    const std::string chat = R"({"messages":[{"role":"user","content":")" + mixed +
                             R"("}],"max_tokens":32,"stream":true})";
    const std::string raw = R"({"prompt":")" + mixed + R"(","max_tokens":32,"stream":true})";
    measure("parse/chat", 30, [&] {
        http_serve::ParsedChatReq req;
        check(http_serve::parse_openai_chat_request(chat, req));
        check(req.stream && req.max_tokens == 32 && req.messages.at(0).second == mixed);
        return req.messages.size();
    });
    measure("parse/completion", 30, [&] {
        http_serve::ParsedCompletionReq req;
        check(http_serve::parse_openai_completion_request(raw, req));
        check(req.stream && req.max_tokens == 32 && req.prompt == mixed);
        return req.prompt.size();
    });

    // One HTTP stream, short token-sized deltas. Exclude socket latency.
    namespace sse = strata::glimmer::serve_sse;
    constexpr std::string_view pieces[]{" int", " x", " = ", "42", ";\n", "// ", "日本語", " 🚀"};
    measure("SSE/4096-deltas", 32, [&] {
        sse::SseChunkFormatter chunks("chatcmpl-kfd-123", "muse-glimmer-1.5-30b", sse::CompletionKind::Chat);
        size_t bytes = 0;
        for (unsigned i = 0; i < 4096; ++i) {
            bytes += chunks.delta(pieces[i % std::size(pieces)]).size();
        }
        return bytes;
    });

    // Only the last user turn changes. Include the same cache construction
    // and checks on each side except for retention of the previous request.
    using strata::glimmer::ChatPromptCache;
    std::vector<ChatPromptCache::Message> messages{{"system", mixed}, {"user", "x"}};
    ChatPromptCache reference(tok);
    const auto expected = reference.encode(messages);
    check(!expected.empty());
    for (bool reuse : {false, true}) {
        ChatPromptCache cache(tok);
        measure(reuse ? "chat-encode/reuse" : "chat-encode/cold", reuse ? 200 : 8, [&] {
            auto& c = messages.back().second.front();
            c = c == 'x' ? 'y' : 'x';
            ChatPromptCache fresh(tok);
            const auto& output = (reuse ? cache : fresh).encode(messages);
            check(output.size() == expected.size());
            return output.size();
        });
        check(cache.encode(messages) == ChatPromptCache(tok).encode(messages));
    }

    std::mt19937 rng(42);
    std::vector<int32_t> prompt(262144);
    for (auto& t : prompt) t = static_cast<int32_t>(rng() % 200000);
    std::copy_n(prompt.begin(), 32, prompt.end() - 32);
    for (bool reuse : {false, true}) {
        OnlineSuffixIndex history;
        measure(reuse ? "suffix/reuse" : "suffix/rebuild", 40, [&] {
            // Roll back the last prediction before preparing the next request.
            history.prepare_prompt(prompt, prompt.size() + 128, reuse ? prompt.size() - 32 : 0);
            const auto m = history.find({});
            check(m.match_len == 32 && m.block[1] == prompt[32]);
            history.append(m.block[1]);
            return m.recency_dist;
        });
    }
}
