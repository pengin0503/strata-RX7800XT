#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "engine/src/mix/mix_composite_drafter.hpp"
#include "engine/src/mix/mix_longctx_yarn_leansparse.hpp"
#include "engine/src/mix/mix_lossless_sampler.hpp"
#include "engine/src/mix/mix_quality_guards.hpp"
#include "engine/src/mix/mix_serve_session.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);\
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define CHECK_THROWS(expr, ExcType)                                               \
    do {                                                                          \
        bool caught = false;                                                      \
        try {                                                                     \
            (void)(expr);                                                         \
        } catch (const ExcType&) {                                                \
            caught = true;                                                        \
        } catch (...) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: wrong exception for %s\n",        \
                         __FILE__, __LINE__, #expr);                              \
            ++g_failures;                                                         \
            caught = true;                                                        \
        }                                                                         \
        if (!caught) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: expected %s for %s\n",            \
                         __FILE__, __LINE__, #ExcType, #expr);                    \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

struct ZeroRng {
    using result_type = uint64_t;
    static constexpr result_type min() noexcept { return 0; }
    static constexpr result_type max() noexcept { return std::numeric_limits<uint64_t>::max(); }
    result_type operator()() noexcept { return 0; }
};

// ============================================================================
// 1. mix_lossless_sampler.hpp adversarial tests
// ============================================================================
void test_sampler_adversarial() {
    using namespace strata::mix;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    std::mt19937_64 rng(42);

    // Empty logits
    CHECK_THROWS(LosslessSampler::compute_candidates({}, {}, SamplerConfig{}), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::sample_from_candidates({}, rng), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::sample_categorical({}, rng), std::invalid_argument);

    // NaN logits (index 0, scattered, all-NaN) under greedy & stochastic + top_k
    {
        std::vector<float> logits = {nan_f, -5.0f, 3.0f, nan_f, 1.0f, nan_f};
        auto greedy = LosslessSampler::compute_candidates(logits, {}, SamplerConfig::exact_greedy());
        CHECK(greedy.size() == 1);
        CHECK(greedy[0].id == 2);
        CHECK(greedy[0].prob == 1.0f);

        SamplerConfig cfg;
        cfg.temperature = 0.7f;
        cfg.top_k = 3;
        auto stoch = LosslessSampler::compute_candidates(logits, {}, cfg);
        CHECK(stoch.size() == 3);
        double sum = 0.0;
        for (const auto& c : stoch) {
            CHECK(std::isfinite(c.prob) && c.prob >= 0.0f);
            sum += c.prob;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-5);
        CHECK(stoch[0].id == 2);

        std::vector<float> all_nan = {nan_f, nan_f, nan_f, nan_f};
        auto all_nan_c = LosslessSampler::compute_candidates(all_nan, {}, cfg);
        CHECK(!all_nan_c.empty());
        double sum_nan = 0.0;
        for (const auto& c : all_nan_c) {
            CHECK(std::isfinite(c.prob) && c.prob > 0.0f);
            sum_nan += c.prob;
        }
        CHECK(std::fabs(sum_nan - 1.0) < 1e-5);
    }

    // +Inf ties, all -Inf, all negative, all equal
    {
        SamplerConfig cfg;
        cfg.temperature = 0.8f;
        cfg.top_k = 4;

        std::vector<float> inf_ties = {1.0f, inf_f, -2.0f, inf_f, 5.0f};
        auto c_inf = LosslessSampler::compute_candidates(inf_ties, {}, cfg);
        CHECK(c_inf.size() >= 2);
        CHECK(std::fabs(c_inf[0].prob - 0.5f) < 1e-5f);
        CHECK(std::fabs(c_inf[1].prob - 0.5f) < 1e-5f);

        std::vector<float> all_neg_inf = {-inf_f, -inf_f, -inf_f};
        auto c_ninf = LosslessSampler::compute_candidates(all_neg_inf, {}, cfg);
        CHECK(c_ninf.size() == 3);
        for (const auto& c : c_ninf) {
            CHECK(std::fabs(c.prob - (1.0f / 3.0f)) < 1e-5f);
        }

        std::vector<float> all_neg = {-1000.0f, -1001.0f, -1002.0f};
        auto c_neg = LosslessSampler::compute_candidates(all_neg, {}, cfg);
        CHECK(c_neg.size() == 3 && c_neg[0].id == 0 && std::isfinite(c_neg[0].prob));

        std::vector<float> all_eq = {-5.0f, -5.0f, -5.0f, -5.0f};
        auto c_eq = LosslessSampler::compute_candidates(all_eq, {}, cfg);
        CHECK(c_eq.size() == 4);
        for (const auto& c : c_eq) {
            CHECK(std::fabs(c.prob - 0.25f) < 1e-5f);
        }
    }

    // Extreme temperatures: <= 0, NaN, +Inf, subnormal
    {
        std::vector<float> logits = {1.0f, 2.0f, -inf_f, 2.0f};
        for (float t : {0.0f, -1.0f, nan_f}) {
            SamplerConfig cfg;
            cfg.temperature = t;
            auto c = LosslessSampler::compute_candidates(logits, {}, cfg);
            CHECK(c.size() == 1 && c[0].id == 1 && c[0].prob == 1.0f);
        }
        {
            SamplerConfig cfg;
            cfg.temperature = inf_f;
            auto c = LosslessSampler::compute_candidates(logits, {}, cfg);
            double sum = 0.0;
            for (const auto& x : c) {
                CHECK(std::isfinite(x.prob));
                sum += x.prob;
            }
            CHECK(std::fabs(sum - 1.0) < 1e-5);
        }
        {
            SamplerConfig cfg;
            cfg.temperature = std::numeric_limits<float>::denorm_min();
            auto c = LosslessSampler::compute_candidates(logits, {}, cfg);
            double sum = 0.0;
            for (const auto& x : c) {
                CHECK(std::isfinite(x.prob));
                sum += x.prob;
            }
            CHECK(std::fabs(sum - 1.0) < 1e-5);
        }
    }

    // repeat_penalty <= 0 / NaN / Inf
    {
        std::vector<float> base = {2.0f, -2.0f, 1.0f};
        std::vector<int32_t> hist = {0, 1, -1, 999999};
        for (float rp : {0.0f, -1.5f, nan_f, inf_f}) {
            std::vector<float> l = base;
            LosslessSampler::apply_repeat_penalty(l, hist, rp, 64);
            CHECK(l == base);
        }
    }

    // DRY penalty: huge history, empty history, out-of-range IDs, invalid params, huge exponent
    {
        std::vector<float> l = {1.0f, 2.0f, 3.0f, 4.0f};
        LosslessSampler::apply_dry_penalty(l, {}, 0.8f);
        LosslessSampler::apply_dry_penalty(l, {1}, 0.8f);
        LosslessSampler::apply_dry_penalty(l, {1, 2, 1, 2}, nan_f);
        LosslessSampler::apply_dry_penalty(l, {1, 2, 1, 2}, -0.5f);
        LosslessSampler::apply_dry_penalty(l, {1, 2, 1, 2}, 0.8f, 0.0f);
        LosslessSampler::apply_dry_penalty(l, {1, 2, 1, 2}, 0.8f, nan_f);
        CHECK(l[0] == 1.0f && l[1] == 2.0f && l[2] == 3.0f && l[3] == 4.0f);

        // Huge repeating history with dry_penalty_last_n = 0 (must not hang or overflow to Inf/NaN)
        std::vector<int32_t> huge_hist(8000, 1);
        huge_hist[10] = -5;
        huge_hist[20] = 999999;
        LosslessSampler::apply_dry_penalty(l, huge_hist, 0.8f, 1.75f, 0, 0);
        CHECK(std::isfinite(l[1]));
        CHECK(l[1] < 2.0f);
    }

    // Probability sum drift in sample_from_candidates & zero residual mass
    {
        std::vector<TokenCandidate> drifted = {
            {10, 1.0f, 0.25f},
            {20, 0.5f, 0.25f},
            {30, 0.0f, nan_f},
        };
        int c10 = 0, c20 = 0;
        for (int i = 0; i < 200; ++i) {
            int32_t id = LosslessSampler::sample_from_candidates(drifted, rng);
            CHECK(id == 10 || id == 20);
            if (id == 10) ++c10;
            if (id == 20) ++c20;
        }
        CHECK(c10 > 50 && c20 > 50);

        std::vector<float> p = {0.2f, 0.5f, 0.3f};
        int32_t res = LosslessSampler::sample_residual(p, p, rng);
        CHECK(res >= 0 && res < 3);

        // Zero-prob target token must NEVER be accepted even if u == 0.0
        ZeroRng zero_rng;
        std::vector<int32_t> draft_toks = {0};
        std::vector<std::vector<float>> draft_p = {{0.8f, 0.2f}};
        std::vector<std::vector<float>> target_p = {{0.0f, 1.0f}, {0.5f, 0.5f}};
        auto sr = LosslessSampler::speculative_verify_probs(draft_toks, draft_p, target_p, zero_rng);
        CHECK(!sr.all_accepted);
        CHECK(sr.num_accepted == 0);
        CHECK(sr.rejected_index == 0);
        CHECK(sr.tokens.size() == 1 && sr.tokens[0] == 1);

        // K = 0 speculative verify
        auto sr0 = LosslessSampler::speculative_verify_probs({}, {}, {{0.0f, 1.0f}}, rng);
        CHECK(sr0.all_accepted && sr0.num_accepted == 0 && sr0.tokens.size() == 1 && sr0.tokens[0] == 1);

        // Mismatched sizes
        CHECK_THROWS(LosslessSampler::speculative_verify_probs({0}, {}, {{0.5f, 0.5f}, {0.5f, 0.5f}}, rng),
                     std::invalid_argument);
        CHECK_THROWS(LosslessSampler::speculative_verify_probs({0}, {{0.5f, 0.5f}}, {{0.5f, 0.5f}}, rng),
                     std::invalid_argument);
        CHECK_THROWS(LosslessSampler::speculative_verify_probs({9}, {{0.5f, 0.5f}}, {{0.5f, 0.5f}, {0.5f, 0.5f}}, rng),
                     std::out_of_range);
    }

    std::printf("[PASS] test_sampler_adversarial\n");
}

// ============================================================================
// 2. mix_quality_guards.hpp adversarial tests
// ============================================================================
void test_quality_guards_adversarial() {
    using namespace strata::mix;

    // ThinkLoopGuard: zero budget, window_size=0, exact wrap-around, huge ngram overflow
    {
        ThinkLoopGuardConfig cfg;
        cfg.think_budget = 0;
        cfg.window_size = 0;
        ThinkLoopGuard guard(cfg);
        guard.begin_think();
        auto r1 = guard.observe_token(100);
        CHECK(r1.should_inject_close);
        CHECK(r1.reason == ThinkTriggerReason::BudgetExceeded);
        auto r2 = guard.observe_token(101);
        CHECK(!r2.should_inject_close);

        // Overflow clamp on budget extensions
        guard.extend_budget_add(std::numeric_limits<size_t>::max());
        CHECK(guard.think_budget() == std::numeric_limits<size_t>::max());
        guard.extend_budget_2x();
        CHECK(guard.think_budget() == std::numeric_limits<size_t>::max());
    }
    {
        // Exact wrap-around boundary at window_size = 12 (min_ngram=4, repeats=3 => 12 tokens)
        ThinkLoopGuardConfig cfg;
        cfg.window_size = 12;
        cfg.min_ngram = 4;
        cfg.max_ngram = 4;
        cfg.min_consecutive_repeats = 3;
        cfg.think_budget = 100;
        ThinkLoopGuard guard(cfg);
        guard.begin_think();
        // Push 5 noise tokens so the 12-token loop wraps around the ring buffer boundary
        for (int32_t t = 1; t <= 5; ++t) {
            auto r = guard.observe_token(t);
            CHECK(!r.should_inject_close);
        }
        bool triggered = false;
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t t = 10; t < 14; ++t) {
                auto r = guard.observe_token(t);
                if (r.should_inject_close) {
                    triggered = true;
                    CHECK(r.reason == ThinkTriggerReason::LoopDetected);
                    CHECK(r.detected_ngram_len == 4);
                }
            }
        }
        CHECK(triggered);
    }
    {
        // Huge min_ngram / max_ngram / repeats overflow guard (must not UB or infinite loop)
        ThinkLoopGuardConfig cfg;
        cfg.window_size = 32;
        cfg.min_ngram = std::numeric_limits<size_t>::max() / 2;
        cfg.max_ngram = std::numeric_limits<size_t>::max();
        cfg.min_consecutive_repeats = 3;
        ThinkLoopGuard guard(cfg);
        guard.begin_think();
        for (int32_t i = 0; i < 40; ++i) {
            auto r = guard.observe_token(i % 2);
            CHECK(!r.should_inject_close);
        }
    }

    // LoraAutoLangGate: malformed UTF-8 (truncated, overlong, surrogates, 4-byte, random fuzz)
    {
        LoraAutoLangGate gate;
        CHECK(gate.should_bypass(""));
        // Truncated 2, 3, 4 byte sequences
        CHECK(gate.should_bypass(std::string_view("\xC2", 1)));
        CHECK(gate.should_bypass(std::string_view("\xE3\x81", 2)));
        CHECK(gate.should_bypass(std::string_view("\xF0\x9F\x98", 3)));
        // Overlong encodings
        CHECK(gate.should_bypass(std::string_view("\xC0\xAF\xE0\x80\xAF\xF0\x80\x80\xAF", 9)));
        // UTF-16 surrogate U+D800 (ED A0 80) and > U+10FFFF (F4 90 80 80)
        CHECK(gate.should_bypass(std::string_view("\xED\xA0\x80\xF4\x90\x80\x80", 7)));
        // Valid 4-byte emoji (U+1F600) is NOT Japanese
        CHECK(gate.should_bypass("\xF0\x9F\x98\x80 hello"));
        // Valid 4-byte emoji followed by Hiragana 'あ' (E3 81 82)
        CHECK(!gate.should_bypass("\xF0\x9F\x98\x80\xE3\x81\x82"));

        // Fuzz 200 random byte buffers (ASan/UBSan check for OOB / infinite loop)
        std::mt19937 rng(123);
        for (int iter = 0; iter < 200; ++iter) {
            std::string buf(static_cast<size_t>(rng() % 64), '\0');
            for (char& ch : buf) {
                ch = static_cast<char>(rng() & 0xFFu);
            }
            auto res = gate.analyze(buf);
            CHECK(res.scale == 0.0f || res.scale == 1.0f);
        }
    }

    // JsonGrammarMask: deep nesting DoS, malformed escapes, trailing garbage, empty tokens, non-ASCII, nullptrs
    {
        JsonGrammarMask mask(false);
        // 64 levels of '[' allowed, 65th rejected
        for (int d = 0; d < JsonGrammarMask::kMaxNestingDepth; ++d) {
            CHECK(mask.advance("["));
        }
        CHECK(mask.nesting_depth() == JsonGrammarMask::kMaxNestingDepth);
        CHECK(!mask.advance("["));
        CHECK(!mask.advance("{"));
        for (int d = 0; d < JsonGrammarMask::kMaxNestingDepth; ++d) {
            CHECK(mask.advance("]"));
        }
        CHECK(mask.is_complete());
        // Trailing garbage after complete JSON
        CHECK(!mask.advance("x"));
        CHECK(!mask.advance(","));
        CHECK(!mask.advance("{"));
        CHECK(mask.advance("  \n\t "));
        CHECK(mask.is_complete());
    }
    {
        // Malformed escapes & partial \uXXXX
        JsonGrammarMask mask(true);
        CHECK(!mask.advance(""));
        CHECK(mask.advance("{\"k\":\""));
        CHECK(!mask.is_token_allowed("\\x\"}"));
        CHECK(!mask.is_token_allowed("\\u12\"}"));
        CHECK(!mask.is_token_allowed("\\u123g\"}"));
        CHECK(!mask.is_token_allowed(std::string_view("\x01", 1)));  // unescaped control char
        CHECK(mask.advance("\\u3042日本語\"}"));
        CHECK(mask.is_complete());
    }
    {
        // Root number trailing garbage
        JsonGrammarMask mask(false);
        CHECK(mask.advance("123"));
        CHECK(mask.is_complete());
        CHECK(!mask.is_token_allowed("abc"));
        CHECK(!mask.is_token_allowed(","));
        CHECK(!mask.is_token_allowed("}"));
        CHECK(mask.advance(" "));
        CHECK(mask.is_complete());
    }
    {
        // Null pointers & count > kMaxTopK (300)
        JsonGrammarMask mask(true);
        CHECK(mask.compute_mask(nullptr, nullptr, 10) == 0);
        CHECK(mask.mask_top_k(nullptr, nullptr, 10) == 0);

        std::vector<std::string_view> cands(300, "{");
        std::vector<uint8_t> bits(300, 99);
        std::vector<float> logits(300, 1.0f);
        CHECK(mask.compute_mask(cands.data(), bits.data(), 300) == JsonGrammarMask::kMaxTopK);
        CHECK(bits[0] == 1u && bits[255] == 1u && bits[256] == 0u && bits[299] == 0u);
        CHECK(mask.mask_top_k(cands.data(), logits.data(), 300) == JsonGrammarMask::kMaxTopK);
        CHECK(logits[0] == 1.0f && std::isinf(logits[256]) && std::isinf(logits[299]));
    }

    std::printf("[PASS] test_quality_guards_adversarial\n");
}

// ============================================================================
// 3. mix_composite_drafter.hpp adversarial tests
// ============================================================================
void test_composite_drafter_adversarial() {
    using namespace strata::mix;
    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();

    // SuffixV3Drafter: empty, short, K > remaining, bounded memory under huge history
    {
        SuffixV3Drafter d;
        CHECK(!d.propose(3).matched);
        CHECK(!d.propose(0).matched);
        d.append_tokens({1, 2});
        CHECK(!d.propose(3).matched);
        d.append_tokens({3, 4, 1, 2, 3});
        // Only 1 continuation token (4) follows match at pos 2? Wait: history = [1,2,3,4,1,2,3], query_end=6, best_end=2, avail=4
        auto m = d.propose(100);
        CHECK(m.matched);
        CHECK(m.draft_tokens.size() == 4);
        CHECK(m.draft_tokens[0] == 4);
    }
    {
        // Bounded memory under 50,000 tokens
        SuffixV3Drafter::Config cfg;
        cfg.max_history_len = 2048;
        cfg.max_index_keys = 1024;
        SuffixV3Drafter d(cfg);
        for (int32_t i = 0; i < 50000; ++i) {
            d.append_token(i);
        }
        CHECK(d.history_size() <= cfg.max_history_len);
        // Append a repeating pattern at the end and verify matching still works after compaction
        d.append_tokens({900001, 900002, 900003, 900004, 900005, 900001, 900002, 900003});
        auto m = d.propose(2);
        CHECK(m.matched && m.draft_tokens.size() == 2);
        CHECK(m.draft_tokens[0] == 900004 && m.draft_tokens[1] == 900005);
    }

    // CompositeDrafterPolicy: alpha out of range / NaN, invalid costs, huge K, Tree-Verify invariance
    {
        CHECK(!CompositeDrafterPolicy::kAllowTreeVerify);
        CHECK(!CompositeDrafterPolicy::allows_tree_verify());

        CompositeDrafterPolicy::Config bad_tv;
        bad_tv.enable_tree_verify = true;
        CHECK_THROWS(CompositeDrafterPolicy(bad_tv), std::invalid_argument);

        for (double bad_beta : {0.0, -0.1, 1.5, nan_d, inf_d}) {
            CompositeDrafterPolicy::Config bad;
            bad.ema_beta = bad_beta;
            CHECK_THROWS(CompositeDrafterPolicy(bad), std::invalid_argument);
        }
        {
            CompositeDrafterPolicy::Config bad;
            bad.min_speedup_to_speculate = nan_d;
            CHECK_THROWS(CompositeDrafterPolicy(bad), std::invalid_argument);
        }

        // expected_accepted_tokens with out-of-range alpha, NaN, and huge K
        CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, -5.0) == 1.0);
        CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, nan_d) == 1.0);
        CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, 2.5) == 4.0);
        CHECK(CompositeDrafterPolicy::expected_accepted_tokens(0, 0.9) == 1.0);
        CHECK(CompositeDrafterPolicy::expected_accepted_tokens(-5, 0.9) == 1.0);
        // Huge K must return in O(1) without hanging
        double huge_exact = CompositeDrafterPolicy::expected_accepted_tokens(
            std::numeric_limits<int>::max(), 1.0);
        CHECK(std::isfinite(huge_exact) && huge_exact > 2e9);
        double huge_near = CompositeDrafterPolicy::expected_accepted_tokens(
            std::numeric_limits<int>::max(), 1.0 - 1e-9);
        CHECK(std::isfinite(huge_near) && huge_near > 1e8);

        // Zero / negative / NaN / Inf costs
        CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, 0.0, 0.0) == 0.0);
        CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, -0.5, 1.0) == 0.0);
        CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, 0.0, -1.0) == 0.0);
        CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, nan_d, 1.0) == 0.0);
        CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, 0.0, inf_d) == 0.0);

        CompositeDrafterPolicy pol;
        pol.record_alpha(DrafterKind::MTP, nan_d);
        CHECK(std::isfinite(pol.alpha_hat(DrafterKind::MTP)));
        auto dec = pol.select_best(3, true, true);
        CHECK(!dec.tree_verify_allowed);
    }

    std::printf("[PASS] test_composite_drafter_adversarial\n");
}

// ============================================================================
// 4. mix_serve_session.hpp adversarial tests
// ============================================================================
void test_serve_session_adversarial() {
    using namespace strata::mix;

    // Invalid coalescer configs
    CHECK_THROWS(StartupSlabCoalescer(0, 256), std::invalid_argument);
    CHECK_THROWS(StartupSlabCoalescer(40, 0), std::invalid_argument);
    CHECK_THROWS(StartupSlabCoalescer(40, 3), std::invalid_argument);
    CHECK_THROWS(StartupSlabCoalescer(40, 255), std::invalid_argument);

    StartupSlabCoalescer coalescer(4, 256);

    // Empty upload list
    {
        auto res = coalescer.coalesce({}, true);
        CHECK(res.slabs.empty() && res.placements.empty());
        CHECK(res.input_copy_calls == 0 && res.coalesced_copy_calls == 0);
        CHECK(res.reduction_factor == 0.0);
    }

    // 0-byte tensors (alone and mixed, with pack_buffers = true)
    {
        std::vector<uint8_t> payload = {1, 2, 3, 4};
        std::vector<TensorUploadDesc> uploads = {
            {1, 0, 0, nullptr},
            {2, 0, 0, payload.data()},
            {3, 1, 0, nullptr},
            {4, 1, 4, payload.data()},
            {5, 1, 0, nullptr},
        };
        auto res = coalescer.coalesce(uploads, true);
        CHECK(res.slabs.size() == 2);
        CHECK(res.slabs[0].total_bytes == 0);
        CHECK(res.slabs[0].host_slab_buffer.empty());
        CHECK(res.slabs[1].total_bytes == 256);
        CHECK(res.slabs[1].host_slab_buffer.size() == 256);
        CHECK(res.slabs[1].host_slab_buffer[0] == 1 && res.slabs[1].host_slab_buffer[3] == 4);
    }

    // Integer overflow in align_up, cursor, total_payload_bytes, total_slab_bytes
    {
        const size_t kMax = std::numeric_limits<size_t>::max();
        std::vector<TensorUploadDesc> ov1 = {
            {1, 0, kMax - 10, nullptr},
        };
        CHECK_THROWS(coalescer.coalesce(ov1, false), std::overflow_error);

        std::vector<TensorUploadDesc> ov2 = {
            {1, 0, kMax / 2 + 1024, nullptr},
            {2, 0, kMax / 2 + 1024, nullptr},
        };
        CHECK_THROWS(coalescer.coalesce(ov2, false), std::overflow_error);

        std::vector<TensorUploadDesc> ov3 = {
            {1, 0, kMax / 2, nullptr},
            {2, 1, kMax / 2 + 512, nullptr},
        };
        CHECK_THROWS(coalescer.coalesce(ov3, false), std::overflow_error);
    }

    // RAM cap == 0, max_turns == 0, unsorted/duplicate turn_id rollback
    {
        GdnTurnCheckpointRing ring_zero_ram(5, 0);
        CHECK(!ring_zero_ram.save_turn(1, 10, {1, 2, 3}));
        CHECK(ring_zero_ram.empty());
        CHECK(ring_zero_ram.save_turn(2, 10, {}));  // 0-byte fits in 0-byte RAM cap
        CHECK(ring_zero_ram.current_ram_bytes() == 0);

        GdnTurnCheckpointRing ring_zero_turns(0, 1024);
        CHECK(!ring_zero_turns.save_turn(1, 10, {}));

        GdnTurnCheckpointRing ring(10, 1024);
        // Unsorted turn_ids and token_pos + duplicate turn_id update
        CHECK(ring.save_turn(30, 300, std::vector<uint8_t>(100, 3)));
        CHECK(ring.save_turn(10, 100, std::vector<uint8_t>(100, 1)));
        CHECK(ring.save_turn(20, 200, std::vector<uint8_t>(100, 2)));
        CHECK(ring.current_ram_bytes() == 300);
        // Update duplicate turn_id 20 with new size and token_pos
        CHECK(ring.save_turn(20, 250, std::vector<uint8_t>(150, 9)));
        CHECK(ring.size() == 3);
        CHECK(ring.current_ram_bytes() == 350);

        const auto* best = ring.find_best_rollback(260);
        CHECK(best != nullptr && best->turn_id == 20 && best->token_pos == 250);
        const auto* best2 = ring.find_best_rollback(50);
        CHECK(best2 == nullptr);
    }

    std::printf("[PASS] test_serve_session_adversarial\n");
}

// ============================================================================
// 5. mix_longctx_yarn_leansparse.hpp adversarial tests
// ============================================================================
void test_longctx_adversarial() {
    using namespace strata::mix;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    const double nan_d = std::numeric_limits<double>::quiet_NaN();

    // YaRN RoPE invalid configs
    {
        YarnRopeConfig c;
        c.dim = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.dim = 63;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.dim = 64;
        c.orig_ctx = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.orig_ctx = 262144;
        c.target_ctx = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.target_ctx = 524288;
        c.rope_theta = nan_d;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.rope_theta = 1000000.0;
        c.beta_fast = 0.0;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);
        c.beta_fast = 32.0;
        c.mscale_coeff = nan_d;
        CHECK_THROWS(compute_yarn_inv_freqs(c), std::invalid_argument);

        YarnRopeConfig valid;
        auto sched = compute_yarn_inv_freqs(valid);
        CHECK_THROWS(apply_yarn_rope_inplace(nullptr, 64, 10, sched), std::invalid_argument);
        std::vector<float> dummy(64, 1.0f);
        CHECK_THROWS(apply_yarn_rope_inplace(dummy.data(), 0, 10, sched), std::invalid_argument);
        CHECK_THROWS(apply_yarn_rope_inplace(dummy.data(), 63, 10, sched), std::invalid_argument);
    }

    // LeanSparseQuantizer: dim == 0 accounting (no SIGFPE), all-zero, NaN/Inf, extreme outliers, odd dim
    {
        auto acc0 = LeanSparseQuantizer::compute_accounting(100, 0, LeanSparseMode::Int4PackedSymmetric, 64);
        CHECK(acc0.total_quantized_bytes() == 0 && acc0.compression_ratio() == 0.0);

        // All-zero vectors
        std::vector<float> zeros(65, 0.0f);
        auto q8z = LeanSparseQuantizer::quantize_int8(zeros.data(), zeros.size(), 32);
        auto d8z = LeanSparseQuantizer::dequantize_int8(q8z);
        for (float v : d8z) CHECK(v == 0.0f);
        CHECK(LeanSparseQuantizer::dot_int8(zeros.data(), q8z) == 0.0f);

        auto q4z = LeanSparseQuantizer::quantize_int4(zeros.data(), zeros.size(), 32);
        auto d4z = LeanSparseQuantizer::dequantize_int4(q4z);
        for (float v : d4z) CHECK(v == 0.0f);
        CHECK(LeanSparseQuantizer::dot_int4(zeros.data(), q4z) == 0.0f);

        // NaN / Inf / extreme outliers (must not trigger UBSan float-cast-overflow)
        std::vector<float> nasty = {
            nan_f, inf_f, -inf_f, std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max(), 1e20f, -1e20f, 1e-35f, 0.0f, 1.5f, -2.5f
        };
        auto q8n = LeanSparseQuantizer::quantize_int8(nasty.data(), nasty.size(), 4);
        auto d8n = LeanSparseQuantizer::dequantize_int8(q8n);
        for (float v : d8n) CHECK(std::isfinite(v));

        auto q4n = LeanSparseQuantizer::quantize_int4(nasty.data(), nasty.size(), 4);
        auto d4n = LeanSparseQuantizer::dequantize_int4(q4n);
        for (float v : d4n) CHECK(std::isfinite(v));

        CHECK_THROWS(LeanSparseQuantizer::dot_int8(nullptr, q8n), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::dot_int4(nullptr, q4n), std::invalid_argument);
    }

    // ColdRopeProtectedKvCodec: all-zero, near-1e-12, NaN/Inf, FLT_MAX outliers, nullptr
    {
        CHECK_THROWS(ColdRopeProtectedKvCodec::encode_cold(nullptr), std::invalid_argument);
        CHECK_THROWS(ColdRopeProtectedKvCodec::store_token(nullptr, KvTier::Hot), std::invalid_argument);
        ColdRopeProtectedKvCodec::fwht64_inplace(nullptr);  // must be no-op

        // All-zero vector
        std::array<float, 256> z{};
        auto ez = ColdRopeProtectedKvCodec::encode_cold(z.data());
        auto dz = ColdRopeProtectedKvCodec::decode_cold(ez);
        for (float v : dz) CHECK(v == 0.0f);

        // Near-1e-12 tiny vector (norm_y ~ 2e-12)
        std::array<float, 256> tiny{};
        tiny.fill(2.5e-13f);
        auto et = ColdRopeProtectedKvCodec::encode_cold(tiny.data());
        auto dt = ColdRopeProtectedKvCodec::decode_cold(et);
        for (float v : dt) CHECK(std::isfinite(v));

        // NaN, +Inf, -Inf, FLT_MAX mix across RoPE and NoPE
        std::array<float, 256> bad{};
        for (size_t i = 0; i < 256; ++i) {
            if (i % 5 == 0) bad[i] = nan_f;
            else if (i % 5 == 1) bad[i] = inf_f;
            else if (i % 5 == 2) bad[i] = -inf_f;
            else if (i % 5 == 3) bad[i] = std::numeric_limits<float>::max();
            else bad[i] = -1e25f;
        }
        auto eb = ColdRopeProtectedKvCodec::encode_cold(bad.data());
        auto db = ColdRopeProtectedKvCodec::decode_cold(eb);
        for (float v : db) CHECK(std::isfinite(v));
    }

    std::printf("[PASS] test_longctx_adversarial\n");
}

}  // namespace

int main() {
    test_sampler_adversarial();
    test_quality_guards_adversarial();
    test_composite_drafter_adversarial();
    test_serve_session_adversarial();
    test_longctx_adversarial();

    if (g_failures == 0) {
        std::printf("ALL ADVERSARIAL C++ EDGE-CASE TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
}
