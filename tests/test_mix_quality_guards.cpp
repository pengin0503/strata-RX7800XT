#include "engine/src/mix/mix_quality_guards.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_think_loop_12_token_3x() {
    strata::mix::ThinkLoopGuardConfig cfg;
    cfg.think_budget = 512;
    strata::mix::ThinkLoopGuard guard(cfg);
    guard.begin_think();

    // Prefix of 10 unique tokens
    for (int32_t i = 0; i < 10; ++i) {
        auto r = guard.observe_token(1000 + i);
        CHECK(!r.should_inject_close);
    }

    // Repeat a 12-token n-gram 3 consecutive times
    bool triggered = false;
    for (int rep = 0; rep < 3; ++rep) {
        for (int32_t k = 0; k < 12; ++k) {
            auto r = guard.observe_token(100 + k);
            if (rep == 2 && k == 11) {
                CHECK(r.should_inject_close);
                CHECK(r.reason == strata::mix::ThinkTriggerReason::LoopDetected);
                CHECK(r.detected_ngram_len == 12);
                CHECK(r.injection_text == "\n</think>\n");
                triggered = true;
            } else {
                CHECK(!r.should_inject_close);
            }
        }
    }
    CHECK(triggered);
    CHECK(guard.has_injected_close());
    CHECK(guard.state() == strata::mix::ThinkState::ClosingInjected);

    // No double injection on subsequent tokens
    for (int32_t k = 0; k < 24; ++k) {
        auto r = guard.observe_token(100 + (k % 12));
        CHECK(!r.should_inject_close);
        CHECK(r.injection_text.empty());
    }
}

void test_think_loop_20_token_3x_with_sliding_window() {
    strata::mix::ThinkLoopGuardConfig cfg;
    cfg.think_budget = 1024;
    cfg.window_size = 128;
    strata::mix::ThinkLoopGuard guard(cfg);
    guard.begin_think();

    // Push 150 unique tokens (> 128 window) first to exercise ring wrap-around
    for (int32_t i = 0; i < 150; ++i) {
        auto r = guard.observe_token(10000 + i);
        CHECK(!r.should_inject_close);
    }

    // Now emit a 20-token n-gram 3 consecutive times (60 tokens <= 128 window)
    bool triggered = false;
    for (int rep = 0; rep < 3; ++rep) {
        for (int32_t k = 0; k < 20; ++k) {
            auto r = guard.observe_token(500 + k);
            if (rep == 2 && k == 19) {
                CHECK(r.should_inject_close);
                CHECK(r.reason == strata::mix::ThinkTriggerReason::LoopDetected);
                CHECK(r.detected_ngram_len == 20);
                CHECK(r.injection_text == "\n</think>\n");
                triggered = true;
            } else {
                CHECK(!r.should_inject_close);
            }
        }
    }
    CHECK(triggered);
    CHECK(guard.think_tokens() == 210);
}

void test_think_loop_out_of_range_ngrams_do_not_trigger() {
    // 11-token n-gram repeated 3 times (below min_ngram=12) should not trigger
    {
        strata::mix::ThinkLoopGuardConfig cfg;
        cfg.think_budget = 512;
        strata::mix::ThinkLoopGuard guard(cfg);
        guard.begin_think();
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t k = 0; k < 11; ++k) {
                auto r = guard.observe_token(200 + k);
                CHECK(!r.should_inject_close);
            }
        }
        CHECK(guard.state() == strata::mix::ThinkState::Thinking);
    }

    // 25-token n-gram repeated 3 times (above max_ngram=24) should not trigger
    {
        strata::mix::ThinkLoopGuardConfig cfg;
        cfg.think_budget = 512;
        strata::mix::ThinkLoopGuard guard(cfg);
        guard.begin_think();
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t k = 0; k < 25; ++k) {
                auto r = guard.observe_token(300 + k);
                CHECK(!r.should_inject_close);
            }
        }
        CHECK(guard.state() == strata::mix::ThinkState::Thinking);
    }
}

void test_think_budget_single_injection_and_extensions() {
    // 1. Exact budget trigger and no double injection
    {
        strata::mix::ThinkLoopGuardConfig cfg;
        cfg.think_start_token = 1;
        cfg.think_end_token = 2;
        cfg.think_budget = 32;
        strata::mix::ThinkLoopGuard guard(cfg);

        // Tokens before <think> do not count
        CHECK(!guard.observe_token(99).should_inject_close);
        CHECK(guard.state() == strata::mix::ThinkState::Outside);

        // Enter <think>
        CHECK(!guard.observe_token(1).should_inject_close);
        CHECK(guard.state() == strata::mix::ThinkState::Thinking);

        int inject_count = 0;
        for (int32_t i = 0; i < 64; ++i) {
            auto r = guard.observe_token(1000 + i);
            if (r.should_inject_close) {
                ++inject_count;
                CHECK(i == 31);  // 32nd think token
                CHECK(r.reason == strata::mix::ThinkTriggerReason::BudgetExceeded);
                CHECK(r.injection_text == "\n</think>\n");
            }
        }
        CHECK(inject_count == 1);
        CHECK(guard.has_injected_close());
    }

    // 2. +512 and 2x budget extensions
    {
        strata::mix::ThinkLoopGuardConfig cfg;
        cfg.think_budget = 256;
        strata::mix::ThinkLoopGuard guard(cfg);
        guard.begin_think();

        CHECK(guard.think_budget() == 256);
        CHECK(guard.extend_budget_plus_512() == 768);
        CHECK(guard.think_budget() == 768);
        CHECK(guard.extend_budget_2x() == 1536);
        CHECK(guard.think_budget() == 1536);

        for (int32_t i = 0; i < 1535; ++i) {
            auto r = guard.observe_token(5000 + i);
            CHECK(!r.should_inject_close);
        }
        auto last = guard.observe_token(99999);
        CHECK(last.should_inject_close);
        CHECK(last.reason == strata::mix::ThinkTriggerReason::BudgetExceeded);
        CHECK(last.think_tokens == 1536);

        // No double injection
        CHECK(!guard.observe_token(100000).should_inject_close);
    }

    // 3. Natural </think> closes without injection
    {
        strata::mix::ThinkLoopGuardConfig cfg;
        cfg.think_start_token = 1;
        cfg.think_end_token = 2;
        cfg.think_budget = 64;
        strata::mix::ThinkLoopGuard guard(cfg);
        CHECK(!guard.observe_token(1).should_inject_close);
        CHECK(!guard.observe_token(10).should_inject_close);
        CHECK(!guard.observe_token(2).should_inject_close);
        CHECK(guard.state() == strata::mix::ThinkState::Closed);
        CHECK(!guard.has_injected_close());
    }
}

void test_lora_auto_lang_gate() {
    strata::mix::LoraAutoLangGate gate;

    // Japanese prompts: Hiragana, Katakana, CJK Unified Ideographs, mixed
    CHECK(gate.compute_scale("\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF") == 1.0f);  // こんにちは
    CHECK(gate.compute_scale("\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88") == 1.0f);                          // テスト
    CHECK(gate.compute_scale("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E") == 1.0f);                          // 日本語
    CHECK(gate.compute_scale("Optimize Qwen3.5 \xE6\x8E\xA8\xE8\xAB\x96 speed") == 1.0f);               // 推論

    auto diag = gate.analyze(
        "\xE3\x81\x82\xE3\x82\xA2\xE6\xBC\xA2");  // あア漢
    CHECK(diag.has_hiragana);
    CHECK(diag.has_katakana);
    CHECK(diag.has_cjk);
    CHECK(diag.ja_char_count == 3);
    CHECK(diag.is_japanese());
    CHECK(diag.scale == 1.0f);

    // Pure English prompt -> bypass (0.0f)
    const std::string_view en_prompt =
        "Explain the memory bandwidth advantages of Q4_K_M quantization on RDNA3 GPUs.";
    CHECK(gate.compute_scale(en_prompt) == 0.0f);
    CHECK(gate.should_bypass(en_prompt));

    // Pure Code prompt -> bypass (0.0f)
    const std::string_view code_prompt =
        "template <typename T>\n"
        "inline T clamp_val(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }\n"
        "def fib(n: int) -> int:\n"
        "    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n";
    CHECK(gate.compute_scale(code_prompt) == 0.0f);
    CHECK(gate.should_bypass(code_prompt));

    // Non-Japanese UTF-8 (accented Latin, Greek, emoji) -> bypass (0.0f)
    CHECK(gate.compute_scale("Caf\xC3\xA9 \xCE\xB1\xCE\xB2\xCE\xB3 \xF0\x9F\x9A\x80") == 0.0f);

    // Empty & malformed UTF-8 handled safely
    CHECK(gate.compute_scale("") == 0.0f);
    const std::string bad_utf8 = std::string("\xE3\x81") + "abc\xFF\xFE";
    CHECK(gate.compute_scale(bad_utf8) == 0.0f);

    // Custom ja_scale
    strata::mix::LoraAutoLangConfig custom_cfg;
    custom_cfg.ja_scale = 0.75f;
    strata::mix::LoraAutoLangGate custom_gate(custom_cfg);
    CHECK(custom_gate.compute_scale("\xE3\x81\x82") == 0.75f);
    CHECK(custom_gate.compute_scale("pure english") == 0.0f);

    // Boundary codepoints
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x3040u));
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x309Fu));
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x30A0u));
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x30FFu));
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x4E00u));
    CHECK(strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x9FFFu));
    CHECK(!strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x303Fu));
    CHECK(!strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x3100u));
    CHECK(!strata::mix::LoraAutoLangGate::is_japanese_codepoint(0x4DFFu));
    CHECK(!strata::mix::LoraAutoLangGate::is_japanese_codepoint(0xA000u));
}

void test_json_grammar_mask_transitions() {
    strata::mix::JsonGrammarMask mask(true);

    // 1. Opening state: only '{' (or whitespace) allowed
    CHECK(mask.is_token_allowed("{"));
    CHECK(mask.is_token_allowed("  {"));
    CHECK(mask.is_token_allowed("{\""));
    CHECK(!mask.is_token_allowed("["));
    CHECK(!mask.is_token_allowed("\"key\""));
    CHECK(!mask.is_token_allowed("}"));
    CHECK(!mask.is_token_allowed(","));
    CHECK(!mask.is_token_allowed(":"));
    CHECK(!mask.is_token_allowed("hello"));
    CHECK(!mask.is_token_allowed(""));

    CHECK(mask.advance("{"));
    CHECK(mask.expected_state() == strata::mix::JsonExpect::ObjectKeyOrClose);

    // 2. After '{': key '"' or '}' allowed; ':', ',', bare identifier rejected
    CHECK(mask.is_token_allowed("\""));
    CHECK(mask.is_token_allowed("}"));
    CHECK(!mask.is_token_allowed(":"));
    CHECK(!mask.is_token_allowed(","));
    CHECK(!mask.is_token_allowed("tool"));

    CHECK(mask.advance("\"name\""));
    CHECK(mask.expected_state() == strata::mix::JsonExpect::ObjectColon);

    // 3. After key: only ':' allowed
    CHECK(mask.is_token_allowed(":"));
    CHECK(mask.is_token_allowed(": \""));
    CHECK(!mask.is_token_allowed(","));
    CHECK(!mask.is_token_allowed("}"));
    CHECK(!mask.is_token_allowed("\"val\""));

    CHECK(mask.advance(": "));
    CHECK(mask.expected_state() == strata::mix::JsonExpect::Value);

    // 4. Value position: string, number, bool, null, object, array allowed
    CHECK(mask.is_token_allowed("\"search\""));
    CHECK(mask.is_token_allowed("42"));
    CHECK(mask.is_token_allowed("-3.14e-2"));
    CHECK(mask.is_token_allowed("true"));
    CHECK(mask.is_token_allowed("false"));
    CHECK(mask.is_token_allowed("null"));
    CHECK(mask.is_token_allowed("{"));
    CHECK(mask.is_token_allowed("["));
    CHECK(!mask.is_token_allowed(","));
    CHECK(!mask.is_token_allowed("}"));
    CHECK(!mask.is_token_allowed(":"));
    CHECK(!mask.is_token_allowed("01"));  // invalid leading zero

    CHECK(mask.advance("\"get_weather\""));
    CHECK(mask.expected_state() == strata::mix::JsonExpect::ObjectCommaOrClose);

    // 5. After value: ',' or '}' allowed
    CHECK(mask.is_token_allowed(","));
    CHECK(mask.is_token_allowed("}"));
    CHECK(!mask.is_token_allowed(":"));
    CHECK(!mask.is_token_allowed("\"next\""));

    CHECK(mask.advance(", "));
    CHECK(mask.expected_state() == strata::mix::JsonExpect::ObjectKey);

    // Trailing comma must be rejected
    CHECK(!mask.is_token_allowed("}"));
    CHECK(mask.is_token_allowed("\"args\""));

    // Multi-token nested tool call payload
    CHECK(mask.advance("\"args\": {\"city\": \"Miyazaki\", "));
    CHECK(mask.advance("\"days\": 3, \"unit\": \"c\", "));
    CHECK(mask.advance("\"flags\": [true, false, null, -12.5], "));
    CHECK(mask.advance("\"escaped\": \"line1\\n\\u3042\"}"));
    CHECK(!mask.is_complete());

    // Close root object
    CHECK(mask.advance("}"));
    CHECK(mask.is_complete());
    CHECK(mask.nesting_depth() == 0);

    // Trailing non-whitespace rejected after root close
    CHECK(mask.is_token_allowed("\n"));
    CHECK(!mask.is_token_allowed("{"));
    CHECK(!mask.is_token_allowed(","));
    CHECK(!mask.is_token_allowed("extra"));
}

void test_json_grammar_mask_top256_and_latency() {
    strata::mix::JsonGrammarMask mask(true);
    CHECK(mask.advance("{\"tool\": "));

    // Build 256 realistic BPE-like candidate tokens
    std::vector<std::string> storage;
    storage.reserve(256);
    const char* samples[] = {
        "\"calc\"", "\"search\"", "123", "true", "false", "null", "{", "[",
        ",", "}", "]", ":", "invalid", "00", " ", "\n",
        "\"a\\nb\"", "-0.5", "1e10", "tru", "fal", "nul", "\"", "foo"
    };
    for (size_t i = 0; i < 256; ++i) {
        storage.emplace_back(samples[i % (sizeof(samples) / sizeof(samples[0]))]);
    }
    std::vector<std::string_view> candidates;
    candidates.reserve(256);
    for (const auto& s : storage) {
        candidates.emplace_back(s);
    }

    std::vector<float> logits(256, 1.0f);
    const size_t allowed = mask.mask_top_k(candidates, logits);
    CHECK(allowed > 0 && allowed < 256);

    // Spot-check masked vs unmasked logits
    CHECK(logits[0] == 1.0f);                  // "\"calc\"" -> allowed
    CHECK(logits[6] == 1.0f);                  // "{" -> allowed
    CHECK(std::isinf(logits[8]) && logits[8] < 0.0f);   // "," -> masked
    CHECK(std::isinf(logits[9]) && logits[9] < 0.0f);   // "}" -> masked
    CHECK(std::isinf(logits[11]) && logits[11] < 0.0f); // ":" -> masked
    CHECK(std::isinf(logits[12]) && logits[12] < 0.0f); // "invalid" -> masked
    CHECK(std::isinf(logits[13]) && logits[13] < 0.0f); // "00" -> masked

    // Measure average latency over 2000 iterations of Top-256 masking
    constexpr int kIters = 2000;
    std::vector<uint8_t> bitmask(256, 0);
    size_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        sink += mask.compute_mask(candidates.data(), bitmask.data(), candidates.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_call =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    CHECK(sink == allowed * static_cast<size_t>(kIters));
    std::printf("[bench] JsonGrammarMask Top-256 avg latency: %.3f us (allowed=%zu/256)\n",
                us_per_call, allowed);
}

}  // namespace

int main() {
    test_think_loop_12_token_3x();
    test_think_loop_20_token_3x_with_sliding_window();
    test_think_loop_out_of_range_ngrams_do_not_trigger();
    test_think_budget_single_injection_and_extensions();
    test_lora_auto_lang_gate();
    test_json_grammar_mask_transitions();
    test_json_grammar_mask_top256_and_latency();

    if (g_failures == 0) {
        std::printf("ALL TRACK 3 QUALITY GUARD TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
}
