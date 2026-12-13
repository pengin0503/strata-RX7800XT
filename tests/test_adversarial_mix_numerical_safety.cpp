#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include "engine/src/mix/mix_track1_4_runtime_facade.hpp"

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

void test_lossless_sampler_adversarial() {
    using namespace strata::mix;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    std::mt19937_64 rng(1337);

    // 1. Empty vocab checks
    CHECK_THROWS(LosslessSampler::compute_candidates({}, {}, SamplerConfig{}), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::compute_dense_probs({}, {}, SamplerConfig{}), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::sample_from_candidates({}, rng), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::sample_categorical({}, rng), std::invalid_argument);
    CHECK_THROWS(LosslessSampler::sample_residual({}, {}, rng), std::invalid_argument);

    // 2. NaN / Inf logits under greedy and stochastic
    {
        std::vector<float> logits = {nan_f, -2.0f, 4.0f, nan_f, 1.5f};
        auto greedy = LosslessSampler::compute_candidates(logits, {}, SamplerConfig::exact_greedy());
        CHECK(greedy.size() == 1);
        CHECK(greedy[0].id == 2);
        CHECK(greedy[0].prob == 1.0f);

        std::vector<float> all_nan = {nan_f, nan_f, nan_f};
        auto greedy_nan = LosslessSampler::compute_candidates(all_nan, {}, SamplerConfig::exact_greedy());
        CHECK(greedy_nan.size() == 1);
        CHECK(greedy_nan[0].id == 0);
        CHECK(greedy_nan[0].prob == 1.0f);

        SamplerConfig cfg;
        cfg.temperature = 0.7f;
        cfg.top_k = 0;  // top_k=0 disables top_k truncation
        cfg.top_p = 1.0f;
        auto stoch_nan = LosslessSampler::compute_candidates(all_nan, {}, cfg);
        CHECK(stoch_nan.size() == 3);
        for (const auto& c : stoch_nan) {
            CHECK(std::isfinite(c.prob) && std::fabs(c.prob - (1.0f / 3.0f)) < 1e-5f);
        }

        std::vector<float> inf_ties = {nan_f, inf_f, 10.0f, inf_f, -inf_f};
        auto c_inf = LosslessSampler::compute_candidates(inf_ties, {}, cfg);
        CHECK(c_inf.size() == 5);
        CHECK(c_inf[0].id == 1 && std::fabs(c_inf[0].prob - 0.5f) < 1e-5f);
        CHECK(c_inf[1].id == 3 && std::fabs(c_inf[1].prob - 0.5f) < 1e-5f);
        CHECK(c_inf[2].prob == 0.0f);

        std::vector<float> all_ninf = {-inf_f, -inf_f, -inf_f};
        auto c_ninf = LosslessSampler::compute_candidates(all_ninf, {}, cfg);
        CHECK(c_ninf.size() == 3);
        for (const auto& c : c_ninf) {
            CHECK(std::isfinite(c.prob) && std::fabs(c.prob - (1.0f / 3.0f)) < 1e-5f);
        }
    }

    // 3. top_k=0, top_k=-5, top_p=0, top_p=1, tiny top_p, extreme temperatures
    {
        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f};
        SamplerConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 0.0f;
        auto c_p0 = LosslessSampler::compute_candidates(logits, {}, cfg);
        CHECK(c_p0.size() == 4);

        cfg.top_k = -5;
        cfg.top_p = 1.0f;
        auto c_p1 = LosslessSampler::compute_candidates(logits, {}, cfg);
        CHECK(c_p1.size() == 4);

        cfg.top_p = 1e-9f;
        auto c_tiny_p = LosslessSampler::compute_candidates(logits, {}, cfg);
        CHECK(c_tiny_p.size() == 1);
        CHECK(c_tiny_p[0].id == 3);
        CHECK(std::fabs(c_tiny_p[0].prob - 1.0f) < 1e-6f);

        // Subnormal temperature (1/T overflows to +Inf)
        cfg.top_p = 1.0f;
        cfg.temperature = 1e-40f;
        auto c_sub_t = LosslessSampler::compute_candidates({1.0f, 5.0f, 5.0f, 2.0f}, {}, cfg);
        CHECK(c_sub_t.size() == 4);
        CHECK(std::fabs(c_sub_t[0].prob - 0.5f) < 1e-5f);
        CHECK(std::fabs(c_sub_t[1].prob - 0.5f) < 1e-5f);

        // +Inf temperature -> uniform over finite logits
        cfg.temperature = inf_f;
        auto c_inf_t = LosslessSampler::compute_candidates({1.0f, 100.0f, -inf_f}, {}, cfg);
        CHECK(c_inf_t.size() == 3);
        CHECK(std::fabs(c_inf_t[0].prob - 0.5f) < 1e-5f);
        CHECK(std::fabs(c_inf_t[1].prob - 0.5f) < 1e-5f);
        CHECK(c_inf_t[2].prob == 0.0f);
    }

    // 4. Repeat & DRY penalties with INT_MIN / out-of-range tokens
    {
        std::vector<float> logits = {2.0f, -2.0f, 1.0f};
        std::vector<int32_t> hist = {-1, 999, 0, 1, 0, 1};
        LosslessSampler::apply_repeat_penalty(logits, hist, 1.5f, std::numeric_limits<int>::min());
        CHECK(std::isfinite(logits[0]) && std::isfinite(logits[1]));
        LosslessSampler::apply_dry_penalty(
            logits, hist, 2.0f, 1.75f,
            std::numeric_limits<int>::min(),
            std::numeric_limits<int>::min(),
            {});
        CHECK(std::isfinite(logits[0]) && std::isfinite(logits[1]));
    }

    // 5. Speculative verification boundary & exception checks
    {
        std::vector<std::vector<float>> empty_vocab = {{}};
        CHECK_THROWS(
            LosslessSampler::speculative_verify_probs({0}, empty_vocab, {{}, {}}, rng),
            std::invalid_argument);
        CHECK_THROWS(
            LosslessSampler::speculative_verify_probs({-1}, {{0.5f, 0.5f}}, {{0.5f, 0.5f}, {0.5f, 0.5f}}, rng),
            std::out_of_range);
        CHECK_THROWS(
            LosslessSampler::speculative_verify_probs({2}, {{0.5f, 0.5f}}, {{0.5f, 0.5f}, {0.5f, 0.5f}}, rng),
            std::out_of_range);
        CHECK_THROWS(
            LosslessSampler::sample_categorical({0.0f, nan_f, -1.0f}, rng),
            std::invalid_argument);
    }
}

void test_composite_drafter_adversarial() {
    using namespace strata::mix;

    // 1. GDN 61.4 MiB Tree-Verify rejection
    static_assert(!CompositeDrafterPolicy::kAllowTreeVerify, "Tree-Verify must be disabled");
    CHECK(!CompositeDrafterPolicy::allows_tree_verify());
    CHECK(CompositeDrafterPolicy::kGdnLayerCount == 30);
    CHECK(std::fabs(CompositeDrafterPolicy::kGdnRecurrentStateMiB - 61.4) < 1e-9);

    CompositeDrafterPolicy::Config bad_tv;
    bad_tv.enable_tree_verify = true;
    CHECK_THROWS(CompositeDrafterPolicy{bad_tv}, std::invalid_argument);

    // 2. Invalid ema_beta / min_speedup_to_speculate
    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();
    for (double bad_beta : {0.0, -0.1, 1.01, nan_d, inf_d}) {
        CompositeDrafterPolicy::Config cfg;
        cfg.ema_beta = bad_beta;
        CHECK_THROWS(CompositeDrafterPolicy{cfg}, std::invalid_argument);
    }
    for (double bad_sp : {-0.01, nan_d, inf_d}) {
        CompositeDrafterPolicy::Config cfg;
        cfg.min_speedup_to_speculate = bad_sp;
        CHECK_THROWS(CompositeDrafterPolicy{cfg}, std::invalid_argument);
    }

    // 3. expected_accepted_tokens & net_speedup numerical stability
    CHECK(CompositeDrafterPolicy::expected_accepted_tokens(0, 0.5) == 1.0);
    CHECK(CompositeDrafterPolicy::expected_accepted_tokens(-3, 0.9) == 1.0);
    CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, nan_d) == 1.0);
    CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, -inf_d) == 1.0);
    CHECK(CompositeDrafterPolicy::expected_accepted_tokens(3, inf_d) == 4.0);
    const double near_one_small_k = CompositeDrafterPolicy::expected_accepted_tokens(3, 1.0 - 1e-12);
    CHECK(std::isfinite(near_one_small_k) && std::fabs(near_one_small_k - 4.0) < 1e-9);
    const double near_one_big_k = CompositeDrafterPolicy::expected_accepted_tokens(100000, 1.0 - 1e-10);
    CHECK(std::isfinite(near_one_big_k) && near_one_big_k > 90000.0 && near_one_big_k <= 100001.0);

    CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, -1.0, 1.0) == 0.0);
    CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, 0.0, 0.0) == 0.0);
    CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, nan_d, 1.0) == 0.0);
    CHECK(CompositeDrafterPolicy::net_speedup(3, 0.8, 0.0, inf_d) == 0.0);

    // 4. select_best clamps max_k and always sets tree_verify_allowed = false
    CompositeDrafterPolicy policy;
    CompositeDrafterPolicy::StepContext ctx;
    ctx.suffix_available_k = 100;
    ctx.max_k = -5;
    auto d0 = policy.select_best(ctx);
    CHECK(d0.drafter == DrafterKind::None);
    CHECK(d0.k == 0);
    CHECK(!d0.tree_verify_allowed);

    // 5. SuffixV3Drafter edge cases: empty, propose(0), tiny max_history_len compaction
    SuffixV3Drafter::Config scfg;
    scfg.min_match_len = 1;  // clamped to 3
    scfg.max_match_len = 2;  // clamped to 3
    scfg.max_history_len = 4;
    scfg.max_index_keys = 2;
    scfg.bucket_cap = 1;
    SuffixV3Drafter suffix(scfg);
    CHECK(suffix.config().min_match_len == 3);
    CHECK(suffix.config().max_match_len == 3);
    suffix.append_tokens(nullptr, 5);
    CHECK(suffix.history_size() == 0);
    CHECK(!suffix.propose(0).matched);
    for (int i = 0; i < 20; ++i) {
        suffix.append_token(i % 3);
    }
    CHECK(suffix.history_size() <= 4);
    auto m = suffix.propose(3);
    (void)m;
}

void test_longctx_yarn_leansparse_adversarial() {
    using namespace strata::mix;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    const float flt_max = std::numeric_limits<float>::max();

    // 1. ctx_len = 0 & invalid YaRN configs
    {
        YarnRopeConfig cfg;
        cfg.orig_ctx = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.orig_ctx = 262144;
        cfg.target_ctx = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.target_ctx = 524288;
        cfg.dim = 0;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.dim = 63;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.dim = 64;
        cfg.rope_theta = 1.0;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.rope_theta = 1000000.0;
        cfg.beta_fast = 0.0;
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
        cfg.beta_fast = 32.0;
        cfg.mscale_coeff = std::numeric_limits<double>::infinity();
        CHECK_THROWS(compute_yarn_inv_freqs(cfg), std::invalid_argument);
    }

    // 2. YaRN RoPE scaling extreme / overflow boundary
    {
        YarnRopeConfig cfg;
        cfg.dim = 2;  // smallest even dim
        cfg.orig_ctx = 1;
        cfg.target_ctx = std::numeric_limits<uint32_t>::max();
        cfg.rope_theta = 1e300;
        cfg.beta_fast = 1.0;
        cfg.beta_slow = 32.0;  // inverted beta_fast < beta_slow
        auto sched = compute_yarn_inv_freqs(cfg);
        CHECK(sched.inv_freqs.size() == 1);
        CHECK(std::isfinite(sched.scale) && std::isfinite(sched.mscale));
        CHECK(std::isfinite(sched.inv_freqs[0]) && sched.inv_freqs[0] >= 0.0f);
        CHECK(sched.ramp_weights[0] >= 0.0f && sched.ramp_weights[0] <= 1.0f);

        std::array<float, 2> vec = {1.0f, -1.0f};
        apply_yarn_rope_inplace(vec.data(), 2, std::numeric_limits<uint32_t>::max(), sched, true);
        CHECK(std::isfinite(vec[0]) && std::isfinite(vec[1]));

        CHECK_THROWS(apply_yarn_rope_inplace(nullptr, 2, 0, sched), std::invalid_argument);
        CHECK_THROWS(apply_yarn_rope_inplace(vec.data(), 4, 0, sched), std::invalid_argument);
    }

    // 3. FP16 edge cases
    CHECK(fp16_to_float(float_to_fp16(flt_max)) == 65504.0f);
    CHECK(fp16_to_float(float_to_fp16(-flt_max)) == -65504.0f);
    CHECK(std::isinf(fp16_to_float(float_to_fp16(inf_f))));
    CHECK(std::isnan(fp16_to_float(float_to_fp16(nan_f))));
    CHECK(fp16_to_float(float_to_fp16(0.0f)) == 0.0f);

    // 4. LeanSparseQuantizer edge cases & budget boundaries
    {
        float dummy = 1.0f;
        CHECK_THROWS(LeanSparseQuantizer::quantize_int8(nullptr, 64), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::quantize_int8(&dummy, 0), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::quantize_int4(nullptr, 64), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::quantize_int4(&dummy, 0), std::invalid_argument);

        // Odd dims + NaN/Inf/FLT_MAX/subnormal
        std::vector<float> extreme = {nan_f, inf_f, -inf_f, flt_max, -flt_max, 1e-10f, 0.0f};
        auto q8 = LeanSparseQuantizer::quantize_int8(extreme.data(), extreme.size(), 3);
        auto d8 = LeanSparseQuantizer::dequantize_int8(q8);
        CHECK(d8.size() == extreme.size());
        for (float v : d8) {
            CHECK(std::isfinite(v));
        }

        auto q4 = LeanSparseQuantizer::quantize_int4(extreme.data(), extreme.size(), 3);
        auto d4 = LeanSparseQuantizer::dequantize_int4(q4);
        CHECK(d4.size() == extreme.size());
        for (float v : d4) {
            CHECK(std::isfinite(v));
        }
        std::vector<float> q_ones(extreme.size(), 1.0f);
        CHECK(std::isfinite(LeanSparseQuantizer::dot_int8(q_ones.data(), q8)));
        CHECK(std::isfinite(LeanSparseQuantizer::dot_int4(q_ones.data(), q4)));

        // Truncated buffers throw
        QuantizedInt8Vector bad_q8;
        bad_q8.dim = 16;
        bad_q8.data.resize(8);
        CHECK_THROWS(LeanSparseQuantizer::dequantize_int8(bad_q8), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::dot_int8(q_ones.data(), bad_q8), std::invalid_argument);

        QuantizedInt4Vector bad_q4;
        bad_q4.dim = 16;
        bad_q4.packed.resize(4);
        CHECK_THROWS(LeanSparseQuantizer::dequantize_int4(bad_q4), std::invalid_argument);
        CHECK_THROWS(LeanSparseQuantizer::dot_int4(q_ones.data(), bad_q4), std::invalid_argument);

        // Accounting zero boundaries and 1M budget
        auto acc0 = LeanSparseQuantizer::compute_accounting(0, 0, LeanSparseMode::Int4PackedSymmetric, 0);
        CHECK(acc0.total_quantized_bytes() == 0);
        CHECK(acc0.compression_ratio() == 0.0);
        CHECK(acc0.bits_per_element() == 0.0);

        auto acc1m = LeanSparseQuantizer::compute_accounting(1048576, 320, LeanSparseMode::Int4PackedSymmetric, 64);
        CHECK(acc1m.raw_mib() == 1280.0);
        CHECK(acc1m.quantized_mib() == 170.0);
    }

    // 5. ColdRopeProtectedKvCodec edge cases
    {
        CHECK_THROWS(ColdRopeProtectedKvCodec::encode_cold(nullptr), std::invalid_argument);
        CHECK_THROWS(ColdRopeProtectedKvCodec::store_token(nullptr, KvTier::Cold), std::invalid_argument);
        ColdRopeProtectedKvCodec::fwht64_inplace(nullptr);

        std::array<float, 256> extreme_kv{};
        for (size_t i = 0; i < 256; ++i) {
            if (i % 4 == 0) extreme_kv[i] = nan_f;
            else if (i % 4 == 1) extreme_kv[i] = inf_f;
            else if (i % 4 == 2) extreme_kv[i] = -inf_f;
            else extreme_kv[i] = flt_max;
        }
        auto enc = ColdRopeProtectedKvCodec::encode_cold(extreme_kv.data());
        auto dec = ColdRopeProtectedKvCodec::decode_cold(enc);
        for (float v : dec) {
            CHECK(std::isfinite(v));
        }
        CHECK(ColdKvCompressedVector::payload_bytes() == 112);
        CHECK(ColdKvCompressedVector::total_bytes() == 120);
        CHECK(ColdKvCompressedVector::payload_bits_per_dim() == 3.5);
    }
}

void test_quality_guards_adversarial() {
    using namespace strata::mix;

    // 1. ThinkLoopGuard: window_size=0, think_budget=0, SIZE_MAX overflow clamp
    {
        ThinkLoopGuardConfig cfg;
        cfg.window_size = 0;
        cfg.think_budget = 0;
        ThinkLoopGuard guard(cfg);
        guard.begin_think();
        auto r1 = guard.observe_token(42);
        CHECK(r1.should_inject_close);
        CHECK(r1.reason == ThinkTriggerReason::BudgetExceeded);
        auto r2 = guard.observe_token(43);
        CHECK(!r2.should_inject_close);

        CHECK(guard.extend_budget_add(std::numeric_limits<size_t>::max()) ==
              std::numeric_limits<size_t>::max());
        CHECK(guard.extend_budget_2x() == std::numeric_limits<size_t>::max());
    }

    // 2. LoraAutoLangGate: malformed UTF-8 & empty input
    {
        LoraAutoLangGate gate;
        CHECK(gate.compute_scale("") == 0.0f);
        const std::string bad_utf8("\x80\xC0\xAF\xE0\x80\x80\xED\xA0\x80\xF4\x90\x80\x80\xFF", 14);
        CHECK(gate.compute_scale(bad_utf8) == 0.0f);
        CHECK(!gate.analyze(bad_utf8).is_japanese());
        CHECK(gate.compute_scale("hello \xE3\x81\x82") == 1.0f);  // Hiragana 'あ'
    }

    // 3. JsonGrammarMask: null/empty, >256 TopK, >64 nesting depth, invalid escapes/numbers
    {
        JsonGrammarMask mask(true);
        CHECK(!mask.is_token_allowed(""));
        CHECK(!mask.advance(""));
        CHECK(mask.compute_mask(nullptr, nullptr, 10) == 0);
        CHECK(mask.mask_top_k(nullptr, nullptr, 10) == 0);

        std::vector<std::string_view> cands(300, "{");
        std::vector<float> logits(300, 1.0f);
        const size_t allowed = mask.mask_top_k(cands, logits);
        CHECK(allowed == JsonGrammarMask::kMaxTopK);
        CHECK(logits[255] == 1.0f);
        CHECK(std::isinf(logits[256]) && logits[256] < 0.0f);

        // Nesting depth > 64 rejected
        JsonGrammarMask deep(false);
        for (uint8_t d = 0; d < JsonGrammarMask::kMaxNestingDepth; ++d) {
            CHECK(deep.advance("["));
        }
        CHECK(!deep.advance("["));
        CHECK(!deep.advance("{"));
    }
}

void test_serve_session_adversarial() {
    using namespace strata::mix;

    // 1. GdnTurnCheckpointRing 61.4 MiB / 614 MiB budget boundaries
    CHECK(kDefaultGdnTurnBytes == 64382566ULL);
    {
        GdnTurnCheckpointRing zero_turns(0, 1024);
        CHECK(!zero_turns.save_turn(1, 10, {1, 2, 3}));

        GdnTurnCheckpointRing small_ram(10, 4);
        CHECK(!small_ram.save_turn(1, 10, {1, 2, 3, 4, 5}));
        CHECK(small_ram.empty());

        GdnTurnCheckpointRing ring(3, 10);
        CHECK(ring.save_turn(1, 5, {1, 2, 3, 4}));
        CHECK(ring.save_turn(2, 10, {1, 2, 3, 4}));
        CHECK(ring.current_ram_bytes() == 8);
        // Updating existing turn_id=1 replaces prior bytes
        CHECK(ring.save_turn(1, 6, {1, 2}));
        CHECK(ring.current_ram_bytes() == 6);
        // Exceeding RAM budget evicts oldest
        CHECK(ring.save_turn(3, 15, {1, 2, 3, 4, 5, 6}));
        CHECK(ring.current_ram_bytes() <= ring.max_ram_bytes());
        CHECK(ring.evicted_count() >= 1);
    }

    // 2. StrictResumePlanner empty & divergence
    {
        auto p0 = StrictResumePlanner::plan({}, {});
        CHECK(p0.action == ResumeAction::ColdPrefill);
        CHECK(p0.tokens_to_prefill == 0);

        auto p1 = StrictResumePlanner::plan({1, 2, 3}, {}, nullptr);
        CHECK(p1.action == ResumeAction::ResetFullPrefill);
        CHECK(p1.strict_divergence_rejected);
    }

    // 3. StartupSlabCoalescer boundaries & overflow
    {
        CHECK_THROWS(StartupSlabCoalescer(0, 256), std::invalid_argument);
        CHECK_THROWS(StartupSlabCoalescer(40, 0), std::invalid_argument);
        CHECK_THROWS(StartupSlabCoalescer(40, 3), std::invalid_argument);

        StartupSlabCoalescer coalescer(4, 256);
        CHECK_THROWS(coalescer.coalesce({TensorUploadDesc{1, 4, 16, nullptr}}), std::out_of_range);
        CHECK_THROWS(
            coalescer.coalesce({TensorUploadDesc{1, 0, std::numeric_limits<size_t>::max(), nullptr}}),
            std::overflow_error);

        auto empty_res = coalescer.coalesce({}, true);
        CHECK(empty_res.slabs.empty());
        CHECK(empty_res.coalesced_copy_calls == 0);

        auto zero_ptr_res = coalescer.coalesce({TensorUploadDesc{1, 0, 64, nullptr}}, true);
        CHECK(zero_ptr_res.slabs.size() == 1);
        CHECK(zero_ptr_res.slabs[0].host_slab_buffer.size() == 256);
    }
}

void test_runtime_facade_adversarial() {
    using namespace strata::mix;

    // 1. Hard-lock invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0 accepted; =1 rejected
    {
        EnvMap ok_env = {
            {"STRATA_HC_Q8", "0"},
            {"STRATA_KV_FP8", "0"},
            {"STRATA_DRIVE_TEMP", "   "},
            {"STRATA_MIX_TREE_VERIFY", "false"},
            {"STRATA_MIX_YARN_TARGET_CTX", "524288"},
        };
        auto parsed = parse_config_from_env(ok_env);
        CHECK(parsed.validation.ok);
        CHECK(!parsed.config.hc_q8_requested);
        CHECK(!parsed.config.kv_fp8_requested);
    }
    {
        EnvMap bad_env = {
            {"STRATA_HC_Q8", "1"},
            {"STRATA_KV_FP8", "1"},
            {"STRATA_DRIVE_TEMP", "/tmp/ssd"},
            {"STRATA_MIX_TREE_VERIFY", "1"},
            {"STRATA_LORA_ADAPTERS", "LPFchan,OS-Software"},
            {"STRATA_MIX_YARN_TARGET_CTX", "0"},
        };
        auto parsed = parse_config_from_env(bad_env);
        CHECK(!parsed.validation.ok);
        CHECK(parsed.validation.has_error(ValidationErrorCode::HardLockHcQ8Enabled));
        CHECK(parsed.validation.has_error(ValidationErrorCode::HardLockKvFp8Enabled));
        CHECK(parsed.validation.has_error(ValidationErrorCode::HardLockDriveTempSet));
        CHECK(parsed.validation.has_error(ValidationErrorCode::HardLockTreeVerifyEnabled));
        CHECK(parsed.validation.has_error(ValidationErrorCode::HardLockLoraStackConflict));
        CHECK(parsed.validation.has_error(ValidationErrorCode::InvalidYarnTargetCtx));
        CHECK_THROWS(Track14RuntimeFacade{parsed.config}, std::invalid_argument);
    }

    // 2. ctx_len=0 via yarn_orig_ctx=0 when yarn_leansparse enabled
    {
        Track14RuntimeConfig cfg;
        cfg.enable_yarn_leansparse = true;
        cfg.yarn_orig_ctx = 0;
        CHECK_THROWS(Track14RuntimeFacade{cfg}, std::invalid_argument);
    }

    // 3. Greedy baseline verify_and_observe_step with NaN at index 0 of target_probs
    {
        Track14RuntimeConfig cfg;  // exact baseline mode (enable_lossless_sampler = false)
        Track14RuntimeFacade facade(cfg);
        std::mt19937_64 rng(7);
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        auto res = facade.verify_and_observe_step(
            DrafterKind::SuffixV3,
            {1},
            {{0.0f, 1.0f, 0.0f}},
            {{nan_f, 0.9f, 0.1f}, {nan_f, 0.2f, 0.8f}},
            rng);
        CHECK(res.speculative.all_accepted);
        CHECK(res.speculative.tokens.size() == 2);
        CHECK(res.speculative.tokens[0] == 1);
        CHECK(res.speculative.tokens[1] == 2);
    }
}

}  // namespace

int main() {
    test_lossless_sampler_adversarial();
    test_composite_drafter_adversarial();
    test_longctx_yarn_leansparse_adversarial();
    test_quality_guards_adversarial();
    test_serve_session_adversarial();
    test_runtime_facade_adversarial();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d adversarial checks\n", g_failures);
        return 1;
    }
    std::printf("ALL ADVERSARIAL MIX NUMERICAL SAFETY TESTS PASSED\n");
    return 0;
}
