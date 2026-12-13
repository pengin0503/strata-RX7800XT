// engine/tests/xgrammar_bitmask_fsm_test.cpp
//
// Standalone C++20 unit test suite for Pack 20 Lane 6:
//   XGrammar Compressed Vocabulary Bitmask + SGLang Jump-Forward Constrained Decoder.

#include "strata/core/xgrammar_bitmask_fsm.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

// ---------------------------------------------------------------------------
// Test 1: Dynamic env toggle STRATA_XGRAMMAR_BITMASK (default OFF, uncached)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    set_env_var(kEnvXgrammarBitmask, nullptr);
    CHECK(!xgrammar_bitmask_enabled());

    set_env_var(kEnvXgrammarBitmask, "1");
    CHECK(xgrammar_bitmask_enabled());

    set_env_var(kEnvXgrammarBitmask, "0");
    CHECK(!xgrammar_bitmask_enabled());

    set_env_var(kEnvXgrammarBitmask, "");
    CHECK(!xgrammar_bitmask_enabled());

    set_env_var(kEnvXgrammarBitmask, "true");
    CHECK(!xgrammar_bitmask_enabled());

    set_env_var(kEnvXgrammarBitmask, "yes");
    CHECK(!xgrammar_bitmask_enabled());

    // Re-enable dynamically to prove it is NOT static-const cached.
    set_env_var(kEnvXgrammarBitmask, "1");
    CHECK(xgrammar_bitmask_enabled());

    // Verify apply_state_mask_if_enabled respects dynamic env state.
    AdaptiveGrammarFsm fsm(8u);
    const XgrammarStateId s0 = fsm.add_state();
    CHECK(fsm.allow_context_independent_token(s0, 3u));

    std::vector<float> logits(8u, 1.5f);
    set_env_var(kEnvXgrammarBitmask, "0");
    const BitmaskApplyResult off_res = fsm.apply_state_mask_if_enabled(
        s0, logits.data(), logits.size(),
        [](XgrammarStateId, std::uint32_t) noexcept { return false; });
    CHECK(!off_res.applied);
    CHECK(logits[0] == 1.5f && logits[3] == 1.5f);

    set_env_var(kEnvXgrammarBitmask, "1");
    const BitmaskApplyResult on_res = fsm.apply_state_mask_if_enabled(
        s0, logits.data(), logits.size(),
        [](XgrammarStateId, std::uint32_t) noexcept { return false; });
    CHECK(on_res.applied);
    CHECK(std::isinf(logits[0]) && logits[0] < 0.0f);
    CHECK(logits[3] == 1.5f);

    set_env_var(kEnvXgrammarBitmask, nullptr);
    CHECK(!xgrammar_bitmask_enabled());
}

// ---------------------------------------------------------------------------
// Test 2: 248,320-vocab (Qwen4) bitmask memory footprint & word-boundary ops
// ---------------------------------------------------------------------------
void test_qwen4_vocab_bitmask_word_boundaries() {
    VocabBitmask mask(kXgrammarQwen4VocabSize, false);
    CHECK(mask.vocab_size() == 248320u);
    CHECK(mask.num_words() == 7760u);
    CHECK(mask.byte_size() == 31040u);  // ~30.3 KiB (< 32 KiB L1D)
    CHECK(!mask.any());
    CHECK(mask.count_allowed() == 0u);

    // Set tokens across word boundaries (0, 31, 32, 33, 63, 64, middle, last token).
    const std::vector<std::size_t> allowed_tokens = {
        0u, 31u, 32u, 33u, 63u, 64u, 123456u, 248287u, 248288u, 248319u
    };
    for (const std::size_t tok : allowed_tokens) {
        mask.set(tok);
    }

    // Out-of-bounds set/clear/test must be completely safe no-ops.
    mask.set(248320u);
    mask.set(999999u);
    CHECK(!mask.test(248320u));
    CHECK(!mask.test(999999u));

    CHECK(mask.any());
    CHECK(mask.count_allowed() == allowed_tokens.size());
    for (const std::size_t tok : allowed_tokens) {
        CHECK(mask.test(tok));
    }
    CHECK(!mask.test(1u));
    CHECK(!mask.test(30u));
    CHECK(!mask.test(34u));
    CHECK(!mask.test(248318u));

    // Also populate one entire all-1 word (word 100 -> tokens [3200..3231]).
    for (std::size_t tok = 3200u; tok < 3232u; ++tok) {
        mask.set(tok);
    }
    CHECK(mask.word_data()[100] == 0xFFFFFFFFu);

    // Apply to full 248,320 float logits.
    std::vector<float> logits(kXgrammarQwen4VocabSize);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(i % 97u) * 0.25f - 5.0f;
    }

    const BitmaskApplyResult res = mask.apply_to_logits(logits.data(), logits.size());
    CHECK(res.applied);
    CHECK(!res.fallback_all_zero);
    CHECK(res.effective_vocab == kXgrammarQwen4VocabSize);
    CHECK(res.allowed_count == allowed_tokens.size() + 32u);
    CHECK(res.masked_count == kXgrammarQwen4VocabSize - (allowed_tokens.size() + 32u));

    // Verify exact logit preservation vs -infinity masking across all 248,320 entries.
    std::size_t finite_count = 0u;
    std::size_t neg_inf_count = 0u;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (mask.test(i)) {
            const float expected = static_cast<float>(i % 97u) * 0.25f - 5.0f;
            CHECK(logits[i] == expected);
            ++finite_count;
        } else {
            if (std::isinf(logits[i]) && logits[i] < 0.0f) {
                ++neg_inf_count;
            }
        }
    }
    CHECK(finite_count == res.allowed_count);
    CHECK(neg_inf_count == res.masked_count);

    // Non-multiple-of-32 vocab size tail-bit masking & set/merge/intersect checks.
    VocabBitmask odd_mask(37u, true);
    CHECK(odd_mask.num_words() == 2u);
    CHECK(odd_mask.count_allowed() == 37u);
    CHECK(odd_mask.test(36u));
    CHECK(!odd_mask.test(37u));

    std::vector<float> odd_logits(37u, 2.0f);
    odd_mask.clear(0u);
    odd_mask.clear(31u);
    odd_mask.clear(32u);
    odd_mask.clear(36u);
    const BitmaskApplyResult odd_res = odd_mask.apply_to_logits(odd_logits.data(), odd_logits.size());
    CHECK(odd_res.applied);
    CHECK(odd_res.allowed_count == 33u);
    CHECK(odd_res.masked_count == 4u);
    CHECK(std::isinf(odd_logits[0]) && odd_logits[0] < 0.0f);
    CHECK(std::isinf(odd_logits[31]) && odd_logits[31] < 0.0f);
    CHECK(std::isinf(odd_logits[32]) && odd_logits[32] < 0.0f);
    CHECK(std::isinf(odd_logits[36]) && odd_logits[36] < 0.0f);
    CHECK(odd_logits[1] == 2.0f && odd_logits[35] == 2.0f);

    // Test merge_or and intersect_and.
    VocabBitmask a(65u, false);
    VocabBitmask b(65u, false);
    a.set(5u);
    a.set(64u);
    b.set(32u);
    b.set(64u);
    VocabBitmask u = a;
    u.merge_or(b);
    CHECK(u.count_allowed() == 3u);
    CHECK(u.test(5u) && u.test(32u) && u.test(64u));

    VocabBitmask inter = a;
    inter.intersect_and(b);
    CHECK(inter.count_allowed() == 1u);
    std::uint32_t single_id = 0u;
    CHECK(inter.find_single_allowed(single_id));
    CHECK(single_id == 64u);
}

// ---------------------------------------------------------------------------
// Test 3: All-zero safety fallback & empty/bounds safety (never all -inf)
// ---------------------------------------------------------------------------
void test_all_zero_fallback_and_bounds_safety() {
    // All-zero mask on Qwen4 vocab must NOT produce all -infinity.
    const VocabBitmask zero_mask(kXgrammarQwen4VocabSize, false);
    std::vector<float> logits(kXgrammarQwen4VocabSize, 3.25f);
    const BitmaskApplyResult res = zero_mask.apply_to_logits(logits.data(), logits.size());
    CHECK(!res.applied);
    CHECK(res.fallback_all_zero);
    CHECK(res.allowed_count == 0u);
    CHECK(res.masked_count == 0u);
    CHECK(logits[0] == 3.25f);
    CHECK(logits[31] == 3.25f);
    CHECK(logits[32] == 3.25f);
    CHECK(logits[kXgrammarQwen4VocabSize - 1u] == 3.25f);

    // Mask has allowed bits ONLY beyond caller's n -> effective [0, n) is all-zero -> fallback!
    VocabBitmask high_only(128u, false);
    high_only.set(100u);
    std::vector<float> small_logits(64u, 0.75f);
    const BitmaskApplyResult high_res =
        high_only.apply_to_logits(small_logits.data(), small_logits.size());
    CHECK(!high_res.applied);
    CHECK(high_res.fallback_all_zero);
    CHECK(small_logits[0] == 0.75f && small_logits[63] == 0.75f);

    // Caller passes n > vocab_size with valid allowed bit in [0, vocab_size) -> extra entries masked.
    VocabBitmask tiny(10u, false);
    tiny.set(4u);
    std::vector<float> wider_logits(16u, 1.0f);
    const BitmaskApplyResult wide_res =
        tiny.apply_to_logits(wider_logits.data(), wider_logits.size());
    CHECK(wide_res.applied);
    CHECK(wide_res.allowed_count == 1u);
    CHECK(wide_res.masked_count == 15u);
    CHECK(wider_logits[4] == 1.0f);
    CHECK(std::isinf(wider_logits[12]) && wider_logits[12] < 0.0f);

    // Empty vocab, nullptr, and n == 0 safety.
    const VocabBitmask empty_mask(0u, false);
    CHECK(empty_mask.empty());
    CHECK(!empty_mask.apply_to_logits(wider_logits.data(), wider_logits.size()).applied);
    CHECK(!tiny.apply_to_logits(nullptr, 10u).applied);
    CHECK(!tiny.apply_to_logits(wider_logits.data(), 0u).applied);
}

// ---------------------------------------------------------------------------
// Test 4: AdaptiveGrammarFsm context-independent + context-dependent union
// ---------------------------------------------------------------------------
void test_adaptive_context_independent_and_dependent_union() {
    constexpr std::size_t kVocab = 1024u;
    constexpr std::uint32_t kTokComma = 10u;
    constexpr std::uint32_t kTokQuote = 11u;
    constexpr std::uint32_t kTokCloseBrace = 42u;
    constexpr std::uint32_t kTokCloseBracket = 43u;
    constexpr std::uint32_t kTokEscape = 99u;

    AdaptiveGrammarFsm fsm(kVocab);
    const XgrammarStateId s_value = fsm.add_state();
    const XgrammarStateId s_done = fsm.add_state(/*is_accepting=*/true);

    // Precomputed context-independent tokens: comma + quote + token range [100, 110).
    CHECK(fsm.add_context_independent_transition(s_value, kTokComma, s_value));
    CHECK(fsm.add_context_independent_transition(s_value, kTokQuote, s_value));
    CHECK(fsm.add_context_independent_range(s_value, 100u, 110u, s_value) == 10u);

    // Context-dependent adaptive tokens validated dynamically (e.g., stack-depth closing tokens).
    CHECK(fsm.add_context_dependent_token(s_value, kTokCloseBrace, s_done));
    CHECK(fsm.add_context_dependent_token(s_value, kTokCloseBracket, s_done));
    CHECK(fsm.add_context_dependent_token(s_value, kTokEscape, s_value));

    // Out-of-bounds state or token must return false safely.
    CHECK(!fsm.add_context_dependent_token(s_value, 5000u, s_done));
    CHECK(!fsm.add_context_dependent_token(999u, kTokCloseBrace, s_done));

    // Scenario A: brace_depth = 1, bracket_depth = 0, in_string = false -> only '}' accepted.
    int brace_depth = 1;
    int bracket_depth = 0;
    bool in_string = false;

    auto validator = [&](XgrammarStateId, std::uint32_t tok) -> bool {
        if (tok == kTokCloseBrace) return brace_depth > 0;
        if (tok == kTokCloseBracket) return bracket_depth > 0;
        if (tok == kTokEscape) return in_string;
        return false;
    };

    VocabBitmask eff_mask;
    const AdaptiveMaskStats stats_a = fsm.compute_effective_mask(s_value, eff_mask, validator);
    CHECK(stats_a.valid_state);
    CHECK(stats_a.context_independent_count == 12u);
    CHECK(stats_a.adaptive_candidates == 3u);
    CHECK(stats_a.adaptive_accepted == 1u);
    CHECK(stats_a.total_allowed == 13u);
    CHECK(eff_mask.test(kTokComma));
    CHECK(eff_mask.test(105u));
    CHECK(eff_mask.test(kTokCloseBrace));
    CHECK(!eff_mask.test(kTokCloseBracket));
    CHECK(!eff_mask.test(kTokEscape));

    // Scenario B: brace_depth = 0, bracket_depth = 2, in_string = true -> ']' and '\' accepted.
    brace_depth = 0;
    bracket_depth = 2;
    in_string = true;

    std::vector<float> logits(kVocab, 4.0f);
    const BitmaskApplyResult apply_b =
        fsm.apply_state_mask(s_value, logits.data(), logits.size(), validator);
    CHECK(apply_b.applied);
    CHECK(apply_b.allowed_count == 14u);
    CHECK(logits[kTokComma] == 4.0f);
    CHECK(logits[kTokCloseBracket] == 4.0f);
    CHECK(logits[kTokEscape] == 4.0f);
    CHECK(std::isinf(logits[kTokCloseBrace]) && logits[kTokCloseBrace] < 0.0f);
    CHECK(std::isinf(logits[0]) && logits[0] < 0.0f);

    // State transition check.
    CHECK(fsm.advance_state(s_value, kTokCloseBracket) == s_done);
    CHECK(fsm.advance_state(s_value, 999u) == kXgrammarInvalidState);
}

// ---------------------------------------------------------------------------
// Test 5: SGLang Jump-Forward multi-token deterministic chain skip
// ---------------------------------------------------------------------------
void test_jump_forward_multi_token_skip() {
    // Simulate JSON tool-call FSM:
    //   s0 --'{"'--> s1 --'tool'--> s2 --'": "'--> s3 [BRANCH: 'search' | 'calc']
    //   s4 --'", "'--> s5 --'args'--> s6 --'": {'--> s7 [BRANCH: arg keys]
    //   s8 --'}'--> s9 (accepting)
    constexpr std::uint32_t kTokOpenObj = 100u;
    constexpr std::uint32_t kTokTool = 101u;
    constexpr std::uint32_t kTokColonQuote = 102u;
    constexpr std::uint32_t kTokSearch = 200u;
    constexpr std::uint32_t kTokCalc = 201u;
    constexpr std::uint32_t kTokQuoteCommaQuote = 103u;
    constexpr std::uint32_t kTokArgs = 104u;
    constexpr std::uint32_t kTokColonOpenObj = 105u;
    constexpr std::uint32_t kTokArgQ = 300u;
    constexpr std::uint32_t kTokArgX = 301u;
    constexpr std::uint32_t kTokCloseObj = 106u;

    AdaptiveGrammarFsm fsm(512u);
    const XgrammarStateId s0 = fsm.add_state();
    const XgrammarStateId s1 = fsm.add_state();
    const XgrammarStateId s2 = fsm.add_state();
    const XgrammarStateId s3 = fsm.add_state();  // branching on tool name
    const XgrammarStateId s4 = fsm.add_state();
    const XgrammarStateId s5 = fsm.add_state();
    const XgrammarStateId s6 = fsm.add_state();
    const XgrammarStateId s7 = fsm.add_state();  // branching on args
    const XgrammarStateId s8 = fsm.add_state();
    const XgrammarStateId s9 = fsm.add_state(/*is_accepting=*/true);

    fsm.add_context_independent_transition(s0, kTokOpenObj, s1);
    fsm.add_context_independent_transition(s1, kTokTool, s2);
    fsm.add_context_independent_transition(s2, kTokColonQuote, s3);

    fsm.add_context_independent_transition(s3, kTokSearch, s4);
    fsm.add_context_independent_transition(s3, kTokCalc, s4);

    fsm.add_context_independent_transition(s4, kTokQuoteCommaQuote, s5);
    fsm.add_context_independent_transition(s5, kTokArgs, s6);
    fsm.add_context_independent_transition(s6, kTokColonOpenObj, s7);

    fsm.add_context_independent_transition(s7, kTokArgQ, s8);
    fsm.add_context_independent_transition(s7, kTokArgX, s8);

    fsm.add_context_independent_transition(s8, kTokCloseObj, s9);

    // Jump 1: skips 3 tokens `{"tool": "` without GPU forward passes!
    const JumpForwardResult j1 = fsm.extract_jump_forward_tokens(s0);
    CHECK(j1.steps_taken == 3u);
    CHECK(j1.forced_tokens.size() == 3u);
    CHECK(j1.forced_tokens[0] == kTokOpenObj);
    CHECK(j1.forced_tokens[1] == kTokTool);
    CHECK(j1.forced_tokens[2] == kTokColonQuote);
    CHECK(j1.final_state == s3);
    CHECK(j1.stopped_by_branching);
    CHECK(!j1.stopped_by_cycle);

    // Respect max_jump_steps cap (cap = 2 stops before 3rd token).
    const JumpForwardResult j1_capped = fsm.extract_jump_forward_tokens(s0, 2u);
    CHECK(j1_capped.steps_taken == 2u);
    CHECK(j1_capped.forced_tokens.size() == 2u);
    CHECK(j1_capped.final_state == s2);
    CHECK(j1_capped.stopped_by_max_steps);

    // Model samples 'search' at branching state s3 -> advances to s4.
    const XgrammarStateId after_tool = fsm.advance_state(j1.final_state, kTokSearch);
    CHECK(after_tool == s4);

    // Jump 2: skips 3 tokens `", "args": {` cleanly!
    const JumpForwardResult j2 = fsm.extract_jump_forward_tokens(after_tool);
    CHECK(j2.steps_taken == 3u);
    CHECK(j2.forced_tokens[0] == kTokQuoteCommaQuote);
    CHECK(j2.forced_tokens[1] == kTokArgs);
    CHECK(j2.forced_tokens[2] == kTokColonOpenObj);
    CHECK(j2.final_state == s7);
    CHECK(j2.stopped_by_branching);

    // Jump 3: from s8 -> s9 (accepting) emits `}` and stops at accepting state s9.
    const JumpForwardResult j3 = fsm.extract_jump_forward_tokens(s8);
    CHECK(j3.steps_taken == 1u);
    CHECK(j3.forced_tokens[0] == kTokCloseObj);
    CHECK(j3.final_state == s9);
    CHECK(j3.stopped_by_accepting);
}

// ---------------------------------------------------------------------------
// Test 6: Jump-Forward cycle protection & boundary/edge-case safety
// ---------------------------------------------------------------------------
void test_jump_forward_cycle_protection_and_safety() {
    AdaptiveGrammarFsm fsm(64u);

    // Self-loop: s0 --(1)--> s0
    const XgrammarStateId s0 = fsm.add_state();
    fsm.add_context_independent_transition(s0, 1u, s0);

    const JumpForwardResult self_res = fsm.extract_jump_forward_tokens(s0, 16u);
    CHECK(self_res.empty());
    CHECK(self_res.steps_taken == 0u);
    CHECK(self_res.final_state == s0);
    CHECK(self_res.stopped_by_cycle);

    // 2-state cycle: s1 --(2)--> s2 --(3)--> s1
    const XgrammarStateId s1 = fsm.add_state();
    const XgrammarStateId s2 = fsm.add_state();
    fsm.add_context_independent_transition(s1, 2u, s2);
    fsm.add_context_independent_transition(s2, 3u, s1);

    const JumpForwardResult cyc2_res = fsm.extract_jump_forward_tokens(s1, 16u);
    CHECK(cyc2_res.steps_taken == 1u);
    CHECK(cyc2_res.forced_tokens.size() == 1u);
    CHECK(cyc2_res.forced_tokens[0] == 2u);
    CHECK(cyc2_res.final_state == s2);
    CHECK(cyc2_res.stopped_by_cycle);

    // Lasso cycle: s3 --(4)--> s4 --(5)--> s5 --(6)--> s4
    const XgrammarStateId s3 = fsm.add_state();
    const XgrammarStateId s4 = fsm.add_state();
    const XgrammarStateId s5 = fsm.add_state();
    fsm.add_context_independent_transition(s3, 4u, s4);
    fsm.add_context_independent_transition(s4, 5u, s5);
    fsm.add_context_independent_transition(s5, 6u, s4);

    const JumpForwardResult lasso_res = fsm.extract_jump_forward_tokens(s3, 16u);
    CHECK(lasso_res.steps_taken == 2u);
    CHECK(lasso_res.forced_tokens.size() == 2u);
    CHECK(lasso_res.forced_tokens[0] == 4u);
    CHECK(lasso_res.forced_tokens[1] == 5u);
    CHECK(lasso_res.final_state == s5);
    CHECK(lasso_res.stopped_by_cycle);

    // Dead-end state (0 allowed tokens).
    const XgrammarStateId s_dead = fsm.add_state();
    const JumpForwardResult dead_res = fsm.extract_jump_forward_tokens(s_dead);
    CHECK(dead_res.empty());
    CHECK(dead_res.stopped_by_dead_end);

    // Context-dependent state must not blindly jump forward.
    const XgrammarStateId s_ctx = fsm.add_state();
    fsm.add_context_independent_transition(s_ctx, 7u, s_dead);
    fsm.add_context_dependent_token(s_ctx, 8u, s_dead);
    const JumpForwardResult ctx_res = fsm.extract_jump_forward_tokens(s_ctx);
    CHECK(ctx_res.empty());
    CHECK(ctx_res.stopped_by_context_dep);

    // Missing transition (allowed token without outgoing transition).
    const XgrammarStateId s_missing = fsm.add_state();
    fsm.allow_context_independent_token(s_missing, 9u);
    const JumpForwardResult miss_res = fsm.extract_jump_forward_tokens(s_missing);
    CHECK(miss_res.empty());
    CHECK(miss_res.stopped_by_missing_transition);

    // Invalid state ID.
    const JumpForwardResult inv_res = fsm.extract_jump_forward_tokens(9999u);
    CHECK(inv_res.empty());
    CHECK(inv_res.stopped_by_invalid_state);

    // Empty vocab FSM safety (no states -> invalid_state).
    AdaptiveGrammarFsm empty_fsm(0u);
    const JumpForwardResult empty_res = empty_fsm.extract_jump_forward_tokens(0u);
    CHECK(empty_res.empty());
    CHECK(empty_res.stopped_by_invalid_state);

    // Regression: vocab_size == 0 with valid states must still set an explicit stop reason.
    const XgrammarStateId empty_dead = empty_fsm.add_state(/*is_accepting=*/false);
    const XgrammarStateId empty_acc = empty_fsm.add_state(/*is_accepting=*/true);
    const JumpForwardResult empty_dead_res = empty_fsm.extract_jump_forward_tokens(empty_dead);
    CHECK(empty_dead_res.empty());
    CHECK(empty_dead_res.stopped_by_dead_end);
    CHECK(!empty_dead_res.stopped_by_invalid_state);

    const JumpForwardResult empty_acc_res = empty_fsm.extract_jump_forward_tokens(empty_acc);
    CHECK(empty_acc_res.empty());
    CHECK(empty_acc_res.stopped_by_accepting);
    CHECK(!empty_acc_res.stopped_by_invalid_state);

    // Regression: max_jump_steps == SIZE_MAX must not overflow max_jump_steps + 1u,
    // and max_jump_steps == 0 must stop cleanly with stopped_by_max_steps.
    const JumpForwardResult max_step_res =
        fsm.extract_jump_forward_tokens(s3, std::numeric_limits<std::size_t>::max());
    CHECK(max_step_res.steps_taken == 2u);
    CHECK(max_step_res.stopped_by_cycle);

    const JumpForwardResult zero_step_res = fsm.extract_jump_forward_tokens(s3, 0u);
    CHECK(zero_step_res.empty());
    CHECK(zero_step_res.steps_taken == 0u);
    CHECK(zero_step_res.final_state == s3);
    CHECK(zero_step_res.stopped_by_max_steps);
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_qwen4_vocab_bitmask_word_boundaries();
    test_all_zero_fallback_and_bounds_safety();
    test_adaptive_context_independent_and_dependent_union();
    test_jump_forward_multi_token_skip();
    test_jump_forward_cycle_protection_and_safety();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed.\n", g_failures, g_checks);
        return 1;
    }

    std::printf("PASS: all %d checks passed across 6 tests.\n", g_checks);
    return 0;
}
