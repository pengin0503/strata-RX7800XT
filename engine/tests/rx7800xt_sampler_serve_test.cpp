// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// R52 Stream 10: Universal Lossless Sampler & Serving Buffer Reuse Parity Tests.

#include "mix_lossless_sampler.hpp"
#include "mix_serve_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::mix::LosslessSampler;
using strata::mix::MixServeSession;
using strata::mix::ResumeAction;
using strata::mix::SamplerConfig;
using strata::mix::ServeBufferPool;
using strata::mix::SpeculativeResult;
using strata::mix::StrictResumePlanner;
using strata::mix::TokenCandidate;

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

uint32_t float_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Independent naive full-sort O(V log V) reference implementation for 0-ULP parity checks.
std::vector<TokenCandidate> reference_compute_candidates(
    const std::vector<float>& raw_logits,
    const std::vector<int32_t>& history,
    const SamplerConfig& config) {
    std::vector<float> logits = raw_logits;
    if (!history.empty() && std::isfinite(config.repeat_penalty) &&
        config.repeat_penalty > 0.0f && config.repeat_penalty != 1.0f) {
        const size_t start = (config.repeat_last_n > 0 &&
                              history.size() > static_cast<size_t>(config.repeat_last_n))
                                 ? (history.size() - static_cast<size_t>(config.repeat_last_n))
                                 : 0;
        std::vector<uint8_t> seen(logits.size(), 0);
        for (size_t i = start; i < history.size(); ++i) {
            if (history[i] < 0) continue;
            const size_t id = static_cast<size_t>(history[i]);
            if (id >= logits.size() || seen[id]) continue;
            seen[id] = 1;
            if (std::isfinite(logits[id])) {
                logits[id] = (logits[id] > 0.0f) ? (logits[id] / config.repeat_penalty)
                                                 : (logits[id] * config.repeat_penalty);
            }
        }
    }
    if (history.size() >= 2 && std::isfinite(config.dry_multiplier) &&
        config.dry_multiplier > 0.0f && std::isfinite(config.dry_base) &&
        config.dry_base > 0.0f) {
        LosslessSampler::apply_dry_penalty(
            logits, history, config.dry_multiplier, config.dry_base,
            config.dry_allowed_length, config.dry_penalty_last_n,
            config.dry_sequence_breakers);
    }

    const float kNegInf = -std::numeric_limits<float>::infinity();
    std::vector<TokenCandidate> cands;
    cands.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = std::isnan(logits[i]) ? kNegInf : logits[i];
        cands.push_back(TokenCandidate{static_cast<int32_t>(i), v, 0.0f});
    }
    auto cmp_desc = [](const TokenCandidate& a, const TokenCandidate& b) noexcept {
        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
    };
    std::sort(cands.begin(), cands.end(), cmp_desc);

    if (std::isnan(config.temperature) || config.temperature <= 0.0f) {
        cands.resize(1);
        cands[0].prob = 1.0f;
        return cands;
    }

    if (config.top_k > 0 && static_cast<size_t>(config.top_k) < cands.size()) {
        cands.resize(static_cast<size_t>(config.top_k));
    }

    const double max_logit = static_cast<double>(cands[0].logit);
    std::vector<double> probs_d(cands.size(), 0.0);
    if (std::isinf(max_logit) && max_logit > 0.0) {
        size_t cnt = 0;
        while (cnt < cands.size() && std::isinf(cands[cnt].logit) && cands[cnt].logit > 0.0f) ++cnt;
        for (size_t i = 0; i < cnt; ++i) probs_d[i] = 1.0 / static_cast<double>(cnt);
    } else if (!std::isfinite(max_logit)) {
        for (size_t i = 0; i < cands.size(); ++i) probs_d[i] = 1.0 / static_cast<double>(cands.size());
    } else {
        const double inv_temp = 1.0 / static_cast<double>(config.temperature);
        if (!std::isfinite(inv_temp)) {
            size_t cnt = 0;
            while (cnt < cands.size() && static_cast<double>(cands[cnt].logit) == max_logit) ++cnt;
            for (size_t i = 0; i < cnt; ++i) probs_d[i] = 1.0 / static_cast<double>(cnt);
        } else {
            double sum_exp = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                const double val = std::isfinite(cands[i].logit)
                                       ? std::exp((static_cast<double>(cands[i].logit) - max_logit) * inv_temp)
                                       : 0.0;
                probs_d[i] = val;
                sum_exp += val;
            }
            if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
                cands.resize(1);
                cands[0].prob = 1.0f;
                return cands;
            }
            for (double& p : probs_d) p /= sum_exp;
        }
    }

    auto trunc_renorm = [&](size_t keep) {
        if (keep >= cands.size()) return;
        cands.resize(keep);
        probs_d.resize(keep);
        double norm = 0.0;
        for (double p : probs_d) norm += p;
        if (norm > 0.0 && std::isfinite(norm)) {
            for (double& p : probs_d) p /= norm;
        } else {
            cands.resize(1);
            probs_d.assign(1, 1.0);
        }
    };

    if (std::isfinite(config.min_p) && config.min_p > 0.0f) {
        const double threshold = probs_d[0] * static_cast<double>(config.min_p);
        size_t keep = 1;
        while (keep < cands.size() && probs_d[keep] >= threshold) ++keep;
        trunc_renorm(keep);
    }
    if (std::isfinite(config.top_p) && config.top_p > 0.0f && config.top_p < 1.0f) {
        double cumsum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cumsum += probs_d[i];
            keep = i + 1;
            if (cumsum >= static_cast<double>(config.top_p)) break;
        }
        trunc_renorm(keep);
    }
    for (size_t i = 0; i < cands.size(); ++i) cands[i].prob = static_cast<float>(probs_d[i]);
    return cands;
}

void check_candidates_bit_exact(
    const std::vector<TokenCandidate>& got,
    const std::vector<TokenCandidate>& ref,
    const char* label) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch got=%zu ref=%zu\n", label, got.size(), ref.size());
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i].id != ref[i].id ||
            float_bits(got[i].logit) != float_bits(ref[i].logit) ||
            float_bits(got[i].prob) != float_bits(ref[i].prob)) {
            std::fprintf(stderr,
                         "FAIL [%s] idx=%zu: got=(id=%d,logit=%.9g,prob=%.9g) ref=(id=%d,logit=%.9g,prob=%.9g)\n",
                         label, i, got[i].id, got[i].logit, got[i].prob,
                         ref[i].id, ref[i].logit, ref[i].prob);
            ++g_failures;
            return;
        }
    }
}

void test_sampler_parity_modes() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    // Peaked distribution (2048 vocab) to trigger SIMD + min_p/top_p pre-filters + heap + nth_element.
    const size_t V = 2048;
    std::vector<float> logits(V);
    for (size_t i = 0; i < V; ++i) logits[i] = dist(rng);
    logits[17] = 14.25f;
    logits[513] = 13.75f;
    logits[1029] = 12.50f;
    logits[2041] = 11.25f;

    std::vector<int32_t> history = {17, 513, 17, -5, 999999, 1029};

    const std::pair<const char*, SamplerConfig> configs[] = {
        {"exact_greedy", SamplerConfig::exact_greedy()},
        {"temp_zero_topk256", SamplerConfig::make_preset(0.0f, 256, 1.0f, 0.0f, 1.0f)},
        {"temp_nan", SamplerConfig::make_preset(std::numeric_limits<float>::quiet_NaN(), 256, 0.95f, 0.05f, 1.0f)},
        {"topk1_pos_temp", SamplerConfig::make_preset(0.8f, 1, 0.95f, 0.05f, 1.05f)},
        {"code_json", SamplerConfig::code_json()},
        {"ja_chat", SamplerConfig::ja_chat()},
        {"think_reasoning", SamplerConfig::think_reasoning()},
        {"topk64_no_trunc", SamplerConfig::make_preset(0.7f, 64, 1.0f, 0.0f, 1.0f)},
        {"topk600_nth_element", SamplerConfig::make_preset(0.7f, 600, 0.92f, 0.02f, 1.0f)},
        {"topk0_minp005", SamplerConfig::make_preset(0.6f, 0, 1.0f, 0.05f, 1.0f)},
        {"topk0_minp005_topp095", SamplerConfig::make_preset(0.6f, 0, 0.95f, 0.05f, 1.05f)},
        {"topk0_minp100_ties", SamplerConfig::make_preset(0.6f, 0, 1.0f, 1.0f, 1.0f)},
        {"topk0_minp150_gt1", SamplerConfig::make_preset(0.6f, 0, 1.0f, 1.5f, 1.0f)},
        {"topk0_topp090_only", SamplerConfig::make_preset(0.6f, 0, 0.90f, 0.0f, 1.0f)},
        {"topk0_topp099_only", SamplerConfig::make_preset(0.8f, 0, 0.99f, 0.0f, 1.0f)},
        {"high_temp_2_5", SamplerConfig::make_preset(2.5f, 256, 0.95f, 0.01f, 1.1f)},
        {"tiny_temp_subnormal", SamplerConfig::make_preset(std::numeric_limits<float>::denorm_min(), 64, 0.95f, 0.05f, 1.0f)},
    };

    for (const auto& [name, cfg] : configs) {
        const auto got = LosslessSampler::compute_candidates(logits, history, cfg);
        const auto ref = reference_compute_candidates(logits, history, cfg);
        check_candidates_bit_exact(got, ref, name);
    }

    // Flat/uniform distribution with top_k=0 and top_p=0.95 (exercises fallback when head < top_p).
    std::vector<float> flat(1024, 1.0f);
    const SamplerConfig flat_cfg = SamplerConfig::make_preset(1.0f, 0, 0.95f, 0.0f, 1.0f);
    check_candidates_bit_exact(
        LosslessSampler::compute_candidates(flat, {}, flat_cfg),
        reference_compute_candidates(flat, {}, flat_cfg),
        "flat_topp_fallback");

    // Long repeat history (> 64 tokens) to exercise overflow sparse-reset path.
    std::vector<int32_t> long_hist;
    for (int32_t i = 0; i < 150; ++i) long_hist.push_back((i * 13) % static_cast<int32_t>(V));
    SamplerConfig long_rep = SamplerConfig::make_preset(0.7f, 128, 0.95f, 0.02f, 1.15f);
    long_rep.repeat_last_n = 128;
    check_candidates_bit_exact(
        LosslessSampler::compute_candidates(logits, long_hist, long_rep),
        reference_compute_candidates(logits, long_hist, long_rep),
        "long_repeat_history_128");
}

void test_sampler_ties_nan_inf_edge_cases() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNegInf = -kInf;

    // 1. Exact ties broken by smallest token ID.
    std::vector<float> ties(1024, -5.0f);
    ties[700] = 3.0f;
    ties[300] = 3.0f;
    ties[50] = 3.0f;
    for (const auto& cfg : {SamplerConfig::exact_greedy(),
                            SamplerConfig::make_preset(0.7f, 1, 1.0f, 0.0f, 1.0f),
                            SamplerConfig::make_preset(0.7f, 16, 1.0f, 0.0f, 1.0f),
                            SamplerConfig::make_preset(0.7f, 0, 1.0f, 1.0f, 1.0f)}) {
        const auto got = LosslessSampler::compute_candidates(ties, {}, cfg);
        const auto ref = reference_compute_candidates(ties, {}, cfg);
        check_candidates_bit_exact(got, ref, "exact_ties");
        CHECK(got[0].id == 50);
    }

    // 2. All NaN logits -> smallest id (0), -inf logit.
    std::vector<float> all_nan(64, kNan);
    for (const auto& cfg : {SamplerConfig::exact_greedy(),
                            SamplerConfig::make_preset(0.7f, 8, 0.9f, 0.05f, 1.0f)}) {
        const auto got = LosslessSampler::compute_candidates(all_nan, {}, cfg);
        const auto ref = reference_compute_candidates(all_nan, {}, cfg);
        check_candidates_bit_exact(got, ref, "all_nan");
        CHECK(got[0].id == 0);
    }

    // 3. NaN at index 0 with valid finite peak later (tests SIMD clean_logit[0]).
    std::vector<float> nan0(128, -2.0f);
    nan0[0] = kNan;
    nan0[1] = kNan;
    nan0[77] = 4.5f;
    nan0[99] = kNan;
    for (const auto& cfg : {SamplerConfig::exact_greedy(),
                            SamplerConfig::make_preset(0.6f, 16, 0.95f, 0.05f, 1.0f),
                            SamplerConfig::make_preset(0.6f, 0, 0.95f, 0.05f, 1.0f)}) {
        const auto got = LosslessSampler::compute_candidates(nan0, {}, cfg);
        const auto ref = reference_compute_candidates(nan0, {}, cfg);
        check_candidates_bit_exact(got, ref, "nan_at_zero");
        CHECK(got[0].id == 77);
    }

    // 4. Multiple +Inf logits -> uniform probability across +Inf ties.
    std::vector<float> pos_inf(600, 1.0f);
    pos_inf[12] = kInf;
    pos_inf[345] = kInf;
    pos_inf[400] = kNegInf;
    pos_inf[500] = kNan;
    for (const auto& cfg : {SamplerConfig::exact_greedy(),
                            SamplerConfig::make_preset(0.6f, 32, 0.95f, 0.05f, 1.0f),
                            SamplerConfig::make_preset(0.6f, 0, 0.95f, 0.05f, 1.0f)}) {
        const auto got = LosslessSampler::compute_candidates(pos_inf, {}, cfg);
        const auto ref = reference_compute_candidates(pos_inf, {}, cfg);
        check_candidates_bit_exact(got, ref, "pos_inf_ties");
        CHECK(got[0].id == 12);
    }

    // 5. All -Inf logits.
    std::vector<float> all_neginf(32, kNegInf);
    check_candidates_bit_exact(
        LosslessSampler::compute_candidates(all_neginf, {}, SamplerConfig::make_preset(0.8f, 8, 1.0f, 0.0f, 1.0f)),
        reference_compute_candidates(all_neginf, {}, SamplerConfig::make_preset(0.8f, 8, 1.0f, 0.0f, 1.0f)),
        "all_neginf");
}

void test_speculative_verify_logits_parity() {
    std::mt19937 gen(1337);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    const size_t V = 1024;
    const size_t K = 4;

    std::vector<std::vector<float>> draft_logits(K, std::vector<float>(V));
    std::vector<std::vector<float>> target_logits(K + 1, std::vector<float>(V));
    for (size_t i = 0; i < K; ++i) {
        for (size_t v = 0; v < V; ++v) {
            draft_logits[i][v] = nd(gen);
            target_logits[i][v] = draft_logits[i][v] + 0.35f * nd(gen);
        }
    }
    for (size_t v = 0; v < V; ++v) target_logits[K][v] = nd(gen);

    std::vector<int32_t> draft_tokens(K);
    for (size_t i = 0; i < K; ++i) {
        draft_tokens[i] = static_cast<int32_t>(
            std::max_element(draft_logits[i].begin(), draft_logits[i].end()) - draft_logits[i].begin());
    }
    std::vector<int32_t> base_history = {10, 20, 30, 40};
    const SamplerConfig cfg = SamplerConfig::think_reasoning();

    // Compare optimized sparse speculative_verify_logits against dense compute_dense_probs + speculative_verify_probs.
    for (uint64_t seed = 1; seed <= 32; ++seed) {
        std::mt19937_64 rng_opt(seed);
        const SpeculativeResult got = LosslessSampler::speculative_verify_logits(
            draft_tokens, draft_logits, target_logits, base_history, cfg, rng_opt);

        std::vector<std::vector<float>> dp(K), tp(K + 1);
        std::vector<int32_t> hist = base_history;
        for (size_t i = 0; i < K; ++i) {
            dp[i] = LosslessSampler::compute_dense_probs(draft_logits[i], hist, cfg);
            tp[i] = LosslessSampler::compute_dense_probs(target_logits[i], hist, cfg);
            hist.push_back(draft_tokens[i]);
        }
        tp[K] = LosslessSampler::compute_dense_probs(target_logits[K], hist, cfg);

        std::mt19937_64 rng_ref(seed);
        const SpeculativeResult ref = LosslessSampler::speculative_verify_probs(draft_tokens, dp, tp, rng_ref);

        CHECK(got.tokens == ref.tokens);
        CHECK(got.num_accepted == ref.num_accepted);
        CHECK(got.all_accepted == ref.all_accepted);
        CHECK(got.rejected_index == ref.rejected_index);
    }

    // Verify pointer+size sample() overload matches vector sample() overload bit-exactly.
    std::mt19937_64 r1(999), r2(999);
    const int32_t s1 = LosslessSampler::sample(target_logits[0], base_history, cfg, r1);
    const int32_t s2 = LosslessSampler::sample(target_logits[0].data(), target_logits[0].size(), base_history, cfg, r2);
    CHECK(s1 == s2);
}

void test_sampler_buffer_reuse() {
    std::vector<float> logits(4096, -1.0f);
    logits[100] = 5.0f;
    logits[200] = 4.5f;
    std::vector<TokenCandidate> cands;
    cands.reserve(256);
    const SamplerConfig cfg = SamplerConfig::ja_chat();
    std::vector<int32_t> hist = {100, 200, 300};

    // Warmup once, then verify capacity & data pointer never reallocate across 500 tokens.
    LosslessSampler::compute_candidates_into(logits.data(), logits.size(), hist, cfg, cands);
    const size_t cap0 = cands.capacity();
    const TokenCandidate* ptr0 = cands.data();
    for (int step = 0; step < 500; ++step) {
        logits[(step * 7) % 4096] = 4.0f + 0.001f * static_cast<float>(step);
        LosslessSampler::compute_candidates_into(logits.data(), logits.size(), hist, cfg, cands);
        CHECK(cands.capacity() == cap0);
        CHECK(cands.data() == ptr0);
    }
}

void test_serve_buffer_pool_and_session() {
    ServeBufferPool pool(4096, 4096);
    const size_t tok_cap0 = pool.token_ids().capacity();
    const int32_t* tok_ptr0 = pool.token_ids().data();
    const size_t line_cap0 = pool.line_buf().capacity();
    const char* line_ptr0 = pool.line_buf().data();

    // 1. Repeated CSV parsing reuses vector capacity without reallocation.
    for (int req = 0; req < 500; ++req) {
        CHECK(pool.parse_csv_token_ids("1,42,1000,248319,0", 248320));
        CHECK(pool.token_ids().size() == 5);
        CHECK(pool.token_ids()[0] == 1);
        CHECK(pool.token_ids()[3] == 248319);
        CHECK(pool.token_ids().capacity() == tok_cap0);
        CHECK(pool.token_ids().data() == tok_ptr0);
    }

    // Invalid CSV inputs rejected cleanly.
    CHECK(!pool.parse_csv_token_ids("", 248320));
    CHECK(!pool.parse_csv_token_ids("-1,2,3", 248320));
    CHECK(!pool.parse_csv_token_ids("248320", 248320));
    CHECK(!pool.parse_csv_token_ids("12,abc,34", 248320));
    CHECK(pool.token_ids().empty());

    // 2. Per-token protocol & SSE JSON formatting reuses line_buf without reallocation.
    for (int tok = 0; tok < 1000; ++tok) {
        const std::string_view line = pool.format_token_line(tok);
        CHECK(line == ("T " + std::to_string(tok) + "\n"));
        CHECK(pool.line_buf().capacity() == line_cap0);
        CHECK(pool.line_buf().data() == line_ptr0);

        const std::string_view sse = pool.format_sse_token_json(
            tok, "hi \"quote\" \\slash\n\t\x01", tok == 999, "stop");
        CHECK(sse.find("data: {\"token_id\":") == 0);
        CHECK(sse.find("\\\"quote\\\" \\\\slash\\n\\t\\u0001") != std::string_view::npos);
        if (tok == 999) {
            CHECK(sse.find("\"finished\":true,\"finish_reason\":\"stop\"") != std::string_view::npos);
        } else {
            CHECK(sse.find("\"finished\":false}") != std::string_view::npos);
        }
        CHECK(pool.line_buf().capacity() == line_cap0);
        CHECK(pool.line_buf().data() == line_ptr0);
    }

    // 3. Batched speculative token lines.
    pool.clear_line();
    pool.append_token_line(11);
    pool.append_token_line(22);
    pool.append_token_line(33);
    CHECK(pool.line_buf() == "T 11\nT 22\nT 33\n");
    CHECK(pool.line_buf().capacity() == line_cap0);

    // 4. SIMD StrictResumePlanner::longest_common_prefix at every mismatch offset (0..127).
    std::vector<int32_t> a(128), b(128);
    for (int i = 0; i < 128; ++i) a[static_cast<size_t>(i)] = i * 3 + 7;
    b = a;
    CHECK(StrictResumePlanner::longest_common_prefix(a, b) == 128);
    for (size_t pos = 0; pos < 128; ++pos) {
        b = a;
        b[pos] ^= 1;
        CHECK(StrictResumePlanner::longest_common_prefix(a, b) == pos);
    }

    // 5. MixServeSession span commit & batch append buffer reuse.
    MixServeSession session(4, 1024 * 1024);
    session.reserve_tokens(512);
    const std::vector<int32_t> t1 = {1, 2, 3, 4, 5};
    const std::vector<uint8_t> s1(256, 0xAA);
    CHECK(session.commit_turn_from_span(1, t1.data(), t1.size(), s1.data(), s1.size()));
    const int32_t* sess_ptr0 = session.cached_tokens().data();
    const int32_t extra[3] = {6, 7, 8};
    session.append_cached_tokens(extra, 3);
    CHECK(session.cached_tokens().size() == 8);
    CHECK(session.cached_tokens().data() == sess_ptr0);

    const std::vector<int32_t> next_req = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto plan_live = session.plan_request(next_req);
    CHECK(plan_live.action == ResumeAction::ResumeLive);
    CHECK(plan_live.resume_token_pos == 8);
    CHECK(plan_live.tokens_to_prefill == 2);

    const std::vector<int32_t> rollback_req = {1, 2, 3, 4, 5, 99};
    const auto plan_rb = session.plan_request(rollback_req);
    CHECK(plan_rb.action == ResumeAction::RollbackAndResume);
    CHECK(plan_rb.resume_token_pos == 5);
}

}  // namespace

int main() {
    test_sampler_parity_modes();
    test_sampler_ties_nan_inf_edge_cases();
    test_speculative_verify_logits_parity();
    test_sampler_buffer_reuse();
    test_serve_buffer_pool_and_session();

    if (g_failures == 0) {
        std::printf("PASS: rx7800xt_sampler_serve_test (all sampler bit-exact & serving reuse checks passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d assertion(s)\n", g_failures);
    return 1;
}
