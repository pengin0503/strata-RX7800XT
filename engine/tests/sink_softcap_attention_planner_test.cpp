// engine/tests/sink_softcap_attention_planner_test.cpp
//
// Pack 23 Lane 3 (Track B: SOTA Import):
// Standalone C++20 unit test suite for Sink-Aware Attention & Fast Wave32 Minimax
// Logit Softcap Planner.

#include "strata/core/sink_softcap_attention_planner.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)                \
    do {                           \
        if (!(expr)) {             \
            fail(#expr, __LINE__); \
        }                          \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset or non-"1" values.
    set_env_var(kEnvSinkSoftcapAttn, nullptr);
    CHECK(!sink_softcap_attn_enabled());

    set_env_var(kEnvSinkSoftcapAttn, "0");
    CHECK(!sink_softcap_attn_enabled());

    set_env_var(kEnvSinkSoftcapAttn, "");
    CHECK(!sink_softcap_attn_enabled());

    set_env_var(kEnvSinkSoftcapAttn, "true");
    CHECK(!sink_softcap_attn_enabled());

    set_env_var(kEnvSinkSoftcapAttn, "2");
    CHECK(!sink_softcap_attn_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kEnvSinkSoftcapAttn, "1");
    CHECK(sink_softcap_attn_enabled());
    {
        const auto cfg = SinkSoftcapAttentionConfig::gemma_attention(2048u, 2.5f);
        const auto plan = plan_sink_softcap_attention(cfg);
        CHECK(plan.env_enabled);
        CHECK(plan.softcap_active);
        CHECK(plan.virtual_sink_active);
        CHECK(plan.use_fast_wave32_tanh);
        CHECK(plan.estimated_transcendental_ops_avoided == 4096u);
    }

    // Toggle back OFF -> ON to prove zero static caching.
    set_env_var(kEnvSinkSoftcapAttn, "0");
    CHECK(!sink_softcap_attn_enabled());
    {
        const auto cfg = SinkSoftcapAttentionConfig::gemma_attention(2048u, 2.5f);
        const auto plan = plan_sink_softcap_attention(cfg);
        CHECK(!plan.env_enabled);
        CHECK(!plan.use_fast_wave32_tanh);
        CHECK(plan.estimated_transcendental_ops_avoided == 0u);
    }

    set_env_var(kEnvSinkSoftcapAttn, "1");
    CHECK(sink_softcap_attn_enabled());

    // Clean up to default unset state.
    set_env_var(kEnvSinkSoftcapAttn, nullptr);
    CHECK(!sink_softcap_attn_enabled());

    ++g_tests_passed;
}

void test_fast_wave32_tanh_accuracy_and_safety() {
    using namespace strata::core;

    constexpr int kSteps = 400000;
    float max_err = 0.0f;
    for (int i = 0; i <= kSteps; ++i) {
        const float x = -20.0f + (40.0f * static_cast<float>(i)) / static_cast<float>(kSteps);
        const float got = fast_wave32_tanh(x);
        const float ref = std::tanh(x);
        CHECK(std::isfinite(got));
        CHECK(got >= -1.0f && got <= 1.0f);
        const float err = std::fabs(got - ref);
        if (err > max_err) {
            max_err = err;
        }
    }
    CHECK(max_err < 1e-5f);

    // Odd symmetry across representative points.
    const std::array<float, 8> sym_pts = {0.01f, 0.25f, 1.0f, 2.5f, 5.0f, 8.99f, 9.0f, 15.0f};
    for (float x : sym_pts) {
        CHECK(fast_wave32_tanh(-x) == -fast_wave32_tanh(x));
    }

    // Smooth clamping for |x| >= 9.0f and +/-inf.
    CHECK(fast_wave32_tanh(9.0f) == 1.0f);
    CHECK(fast_wave32_tanh(-9.0f) == -1.0f);
    CHECK(fast_wave32_tanh(12.34f) == 1.0f);
    CHECK(fast_wave32_tanh(-12.34f) == -1.0f);
    CHECK(fast_wave32_tanh(std::numeric_limits<float>::infinity()) == 1.0f);
    CHECK(fast_wave32_tanh(-std::numeric_limits<float>::infinity()) == -1.0f);

    // Zero & signed zero preservation.
    const float pos_zero = fast_wave32_tanh(0.0f);
    const float neg_zero = fast_wave32_tanh(-0.0f);
    CHECK(pos_zero == 0.0f && !std::signbit(pos_zero));
    CHECK(neg_zero == 0.0f && std::signbit(neg_zero));

    // NaN safety.
    CHECK(std::isnan(fast_wave32_tanh(std::numeric_limits<float>::quiet_NaN())));

    ++g_tests_passed;
}

void test_apply_logit_softcap_inplace() {
    using namespace strata::core;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // Preserves -inf masks, bounds finite/+inf to [-cap, +cap], preserves NaN.
    std::vector<float> logits_fast = {-1000.0f, -50.0f, -10.0f, 0.0f, 10.0f, 50.0f, 1000.0f, neg_inf, pos_inf, qnan};
    std::vector<float> logits_exact = logits_fast;
    constexpr float kCap = 50.0f;

    apply_logit_softcap_inplace(logits_fast.data(), logits_fast.size(), kCap, true);
    apply_logit_softcap_inplace(logits_exact.data(), logits_exact.size(), kCap, false);

    // Check finite entries match reference and stay in [-cap, +cap].
    for (std::size_t i = 0u; i < 7u; ++i) {
        CHECK(std::isfinite(logits_fast[i]));
        CHECK(logits_fast[i] >= -kCap && logits_fast[i] <= kCap);
        CHECK(approx_eq(logits_fast[i], logits_exact[i], 1e-3f));
    }
    // Check extreme finite values saturate cleanly to +/-cap.
    CHECK(approx_eq(logits_fast[0], -kCap, 1e-4f));
    CHECK(approx_eq(logits_fast[6], kCap, 1e-4f));
    // Check -inf mask preserved verbatim!
    CHECK(std::isinf(logits_fast[7]) && logits_fast[7] < 0.0f);
    CHECK(std::isinf(logits_exact[7]) && logits_exact[7] < 0.0f);
    // Check +inf capped to +cap.
    CHECK(logits_fast[8] == kCap);
    CHECK(logits_exact[8] == kCap);
    // Check NaN preserved.
    CHECK(std::isnan(logits_fast[9]));
    CHECK(std::isnan(logits_exact[9]));

    // No-op when cap <= 0, non-finite cap, empty, or nullptr.
    const std::vector<float> orig = {-123.0f, 0.0f, 456.0f, neg_inf};
    for (float bad_cap : {0.0f, -1.0f, -50.0f, neg_inf, pos_inf, qnan}) {
        std::vector<float> copy = orig;
        apply_logit_softcap_inplace(copy.data(), copy.size(), bad_cap, true);
        for (std::size_t i = 0u; i < orig.size(); ++i) {
            CHECK(copy[i] == orig[i]);
        }
    }
    apply_logit_softcap_inplace(nullptr, 10u, 50.0f, true);
    std::vector<float> empty_vec;
    apply_logit_softcap_inplace(empty_vec.data(), 0u, 50.0f, true);

    ++g_tests_passed;
}

void test_sink_aware_softmax_mass_conservation() {
    using namespace strata::core;

    const std::array<float, 4> logits = {1.0f, 2.0f, 3.0f, 0.5f};
    std::array<float, 4> probs{};

    // 1. Disabled virtual sink (-inf) -> standard softmax, p_sink == 0.0f, sum(probs) == 1.0f.
    const float p_sink_off = sink_aware_softmax_f32(
        logits.data(), logits.size(), -std::numeric_limits<float>::infinity(), 0.0f, probs.data());
    CHECK(p_sink_off == 0.0f);
    float sum_off = 0.0f;
    for (float p : probs) {
        CHECK(p > 0.0f && p < 1.0f);
        sum_off += p;
    }
    CHECK(approx_eq(sum_off, 1.0f, 1e-6f));

    // 2. Finite virtual sink logit -> sum(probs) + p_sink == 1.0f and matches exact analytical formula.
    const float sink_logit = 3.0f;
    const float p_sink = sink_aware_softmax_f32(
        logits.data(), logits.size(), sink_logit, 0.0f, probs.data());

    double z = std::exp(static_cast<double>(sink_logit));
    for (float l : logits) {
        z += std::exp(static_cast<double>(l));
    }
    const float expected_p_sink = static_cast<float>(std::exp(static_cast<double>(sink_logit)) / z);
    CHECK(approx_eq(p_sink, expected_p_sink, 1e-6f));

    float sum_probs = 0.0f;
    for (std::size_t i = 0u; i < logits.size(); ++i) {
        const float expected_p = static_cast<float>(std::exp(static_cast<double>(logits[i])) / z);
        CHECK(approx_eq(probs[i], expected_p, 1e-6f));
        sum_probs += probs[i];
    }
    CHECK(sum_probs <= 1.0f);
    CHECK(approx_eq(sum_probs + p_sink, 1.0f, 1e-6f));

    // 3. Monotonicity: larger virtual_sink_logit absorbs strictly more mass.
    const float p_sink_low = sink_aware_softmax_f32(
        logits.data(), logits.size(), -2.0f, 0.0f, probs.data());
    const float p_sink_mid = sink_aware_softmax_f32(
        logits.data(), logits.size(), 2.0f, 0.0f, probs.data());
    const float p_sink_high = sink_aware_softmax_f32(
        logits.data(), logits.size(), 8.0f, 0.0f, probs.data());
    CHECK(p_sink_low > 0.0f && p_sink_low < p_sink_mid && p_sink_mid < p_sink_high && p_sink_high < 1.0f);

    ++g_tests_passed;
}

void test_sink_aware_softmax_fused_softcap_and_masks() {
    using namespace strata::core;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const std::array<float, 6> logits = {100.0f, 15.0f, neg_inf, -20.0f, 45.0f, neg_inf};
    constexpr float kCap = 30.0f;
    constexpr float kSink = 25.0f;

    std::array<float, 6> probs_fused{};
    const float p_sink_fused = sink_aware_softmax_f32(
        logits.data(), logits.size(), kSink, kCap, probs_fused.data(), true);

    // Compare against two-step: apply_logit_softcap_inplace + sink_aware_softmax_f32(softcap=0).
    std::array<float, 6> capped = logits;
    apply_logit_softcap_inplace(capped.data(), capped.size(), kCap, true);
    std::array<float, 6> probs_two_step{};
    const float p_sink_two_step = sink_aware_softmax_f32(
        capped.data(), capped.size(), kSink, 0.0f, probs_two_step.data(), true);

    CHECK(approx_eq(p_sink_fused, p_sink_two_step, 1e-6f));
    CHECK(probs_fused[2] == 0.0f);  // Masked -inf position must have exact 0.0 probability.
    CHECK(probs_fused[5] == 0.0f);

    float sum = 0.0f;
    for (std::size_t i = 0u; i < logits.size(); ++i) {
        CHECK(approx_eq(probs_fused[i], probs_two_step[i], 1e-6f));
        sum += probs_fused[i];
    }
    CHECK(approx_eq(sum + p_sink_fused, 1.0f, 1e-6f));

    ++g_tests_passed;
}

void test_sink_aware_softmax_edge_cases() {
    using namespace strata::core;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 1. Empty input (n == 0).
    CHECK(sink_aware_softmax_f32(nullptr, 0u, 1.5f, 50.0f, nullptr) == 1.0f);
    CHECK(sink_aware_softmax_f32(nullptr, 0u, pos_inf, 50.0f, nullptr) == 1.0f);
    CHECK(sink_aware_softmax_f32(nullptr, 0u, neg_inf, 50.0f, nullptr) == 0.0f);
    CHECK(sink_aware_softmax_f32(nullptr, 0u, qnan, 50.0f, nullptr) == 0.0f);

    // 2. Null pointers with n > 0.
    std::array<float, 3> out_buf = {9.0f, 9.0f, 9.0f};
    CHECK(sink_aware_softmax_f32(nullptr, 3u, 1.0f, 50.0f, out_buf.data()) == 0.0f);
    CHECK(out_buf[0] == 0.0f && out_buf[1] == 0.0f && out_buf[2] == 0.0f);
    const std::array<float, 3> valid_in = {1.0f, 2.0f, 3.0f};
    CHECK(sink_aware_softmax_f32(valid_in.data(), 3u, 1.0f, 50.0f, nullptr) == 0.0f);

    // 3. All -inf logits with -inf sink -> all 0.0f, p_sink == 0.0f, zero NaN.
    const std::array<float, 3> all_neg_inf = {neg_inf, neg_inf, neg_inf};
    out_buf = {1.0f, 1.0f, 1.0f};
    float p_sink = sink_aware_softmax_f32(all_neg_inf.data(), 3u, neg_inf, 50.0f, out_buf.data());
    CHECK(p_sink == 0.0f);
    for (float p : out_buf) {
        CHECK(p == 0.0f);
    }

    // 4. All -inf logits with finite sink -> virtual sink absorbs 100% (p_sink == 1.0f).
    out_buf = {1.0f, 1.0f, 1.0f};
    p_sink = sink_aware_softmax_f32(all_neg_inf.data(), 3u, -10.0f, 50.0f, out_buf.data());
    CHECK(p_sink == 1.0f);
    for (float p : out_buf) {
        CHECK(p == 0.0f);
    }

    // 5. NaN in logits -> zero-fill, p_sink == 0.0f, no NaN leakage.
    const std::array<float, 3> with_nan = {1.0f, qnan, 2.0f};
    out_buf = {1.0f, 1.0f, 1.0f};
    p_sink = sink_aware_softmax_f32(with_nan.data(), 3u, 1.0f, 50.0f, out_buf.data());
    CHECK(p_sink == 0.0f);
    for (float p : out_buf) {
        CHECK(p == 0.0f);
    }

    // 6. NaN in virtual_sink_logit -> zero-fill, p_sink == 0.0f, no NaN leakage.
    out_buf = {1.0f, 1.0f, 1.0f};
    p_sink = sink_aware_softmax_f32(valid_in.data(), 3u, qnan, 50.0f, out_buf.data());
    CHECK(p_sink == 0.0f);
    for (float p : out_buf) {
        CHECK(p == 0.0f);
    }

    // 7. +inf logits (softcap disabled) + +inf sink -> uniform 1/3 split.
    const std::array<float, 3> with_pos_inf = {pos_inf, 5.0f, pos_inf};
    p_sink = sink_aware_softmax_f32(with_pos_inf.data(), 3u, pos_inf, 0.0f, out_buf.data());
    CHECK(approx_eq(p_sink, 1.0f / 3.0f, 1e-6f));
    CHECK(approx_eq(out_buf[0], 1.0f / 3.0f, 1e-6f));
    CHECK(out_buf[1] == 0.0f);
    CHECK(approx_eq(out_buf[2], 1.0f / 3.0f, 1e-6f));

    // 8. +inf logits with softcap enabled (cap = 50.0f) -> capped to +50.0f, finite softmax!
    p_sink = sink_aware_softmax_f32(with_pos_inf.data(), 3u, 50.0f, 50.0f, out_buf.data());
    CHECK(approx_eq(p_sink, 1.0f / 3.0f, 1e-5f));
    CHECK(approx_eq(out_buf[0], 1.0f / 3.0f, 1e-5f));
    CHECK(approx_eq(out_buf[2], 1.0f / 3.0f, 1e-5f));
    CHECK(approx_eq(out_buf[0] + out_buf[1] + out_buf[2] + p_sink, 1.0f, 1e-5f));

    // 9. Extreme large finite logits -> numerically stable without overflow/NaN.
    const std::array<float, 3> huge = {1e30f, 1e30f - 1.0f, -1e30f};
    p_sink = sink_aware_softmax_f32(huge.data(), 3u, 0.0f, 0.0f, out_buf.data());
    CHECK(std::isfinite(p_sink));
    float huge_sum = p_sink;
    for (float p : out_buf) {
        CHECK(std::isfinite(p) && p >= 0.0f && p <= 1.0f);
        huge_sum += p;
    }
    CHECK(approx_eq(huge_sum, 1.0f, 1e-5f));

    ++g_tests_passed;
}

void test_planner_presets() {
    using namespace strata::core;

    set_env_var(kEnvSinkSoftcapAttn, "1");

    const auto gemma_cfg = SinkSoftcapAttentionConfig::gemma_attention(1024u);
    const auto gemma_plan = plan_sink_softcap_attention(gemma_cfg);
    CHECK(gemma_plan.env_enabled);
    CHECK(gemma_plan.softcap_active);
    CHECK(gemma_plan.effective_softcap == kGemmaAttnLogitSoftcap);
    CHECK(!gemma_plan.virtual_sink_active);
    CHECK(gemma_plan.use_fast_wave32_tanh);
    CHECK(gemma_plan.wave_width == 32u);
    CHECK(gemma_plan.estimated_transcendental_ops_avoided == 2048u);

    const auto sink_cfg = SinkSoftcapAttentionConfig::streaming_sink_attention(512u, 4.0f, 0.0f);
    const auto sink_plan = plan_sink_softcap_attention(sink_cfg);
    CHECK(sink_plan.env_enabled);
    CHECK(!sink_plan.softcap_active);
    CHECK(sink_plan.virtual_sink_active);
    CHECK(sink_plan.effective_sink_logit == 4.0f);
    CHECK(!sink_plan.use_fast_wave32_tanh);
    CHECK(sink_plan.estimated_transcendental_ops_avoided == 0u);

    SinkSoftcapAttentionConfig host_cfg = SinkSoftcapAttentionConfig::gemma_attention(256u, 1.0f);
    host_cfg.arch = SinkSoftcapArch::GenericHostScalar;
    const auto host_plan = plan_sink_softcap_attention(host_cfg);
    CHECK(host_plan.wave_width == 1u);

    set_env_var(kEnvSinkSoftcapAttn, nullptr);

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;

    const float denorm = std::numeric_limits<float>::denorm_min();
    const float flt_max = std::numeric_limits<float>::max();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // 1. Subnormal cap must NOT turn 0.0f logit into NaN via 0.0f * (1.0f / denorm) == 0 * inf.
    {
        std::array<float, 4> logits = {0.0f, 1.0f, -1.0f, neg_inf};
        apply_logit_softcap_inplace(logits.data(), logits.size(), denorm, true);
        CHECK(!std::isnan(logits[0]) && logits[0] == 0.0f);
        CHECK(logits[1] == denorm);
        CHECK(logits[2] == -denorm);
        CHECK(std::isinf(logits[3]) && logits[3] < 0.0f);

        std::array<float, 3> sm_in = {0.0f, 1.0f, -1.0f};
        std::array<float, 3> sm_out = {-1.0f, -1.0f, -1.0f};
        const float p_sink = sink_aware_softmax_f32(
            sm_in.data(), sm_in.size(), 0.0f, denorm, sm_out.data(), true);
        CHECK(std::isfinite(p_sink) && p_sink > 0.0f);
        float total = p_sink;
        for (float p : sm_out) {
            CHECK(std::isfinite(p) && p > 0.0f);
            total += p;
        }
        CHECK(approx_eq(total, 1.0f, 1e-5f));
    }

    // 2. Near-FLT_MAX cap must remain finite without subnormal inv_cap corruption.
    {
        std::array<float, 2> logits = {0.0f, flt_max};
        apply_logit_softcap_inplace(logits.data(), logits.size(), flt_max, true);
        CHECK(logits[0] == 0.0f);
        CHECK(std::isfinite(logits[1]) && logits[1] > 0.0f && logits[1] <= flt_max);
    }

    // 3. seq_len * 2u saturation (no uint32_t wraparound for huge seq_len).
    {
        set_env_var(kEnvSinkSoftcapAttn, "1");
        auto cfg = SinkSoftcapAttentionConfig::gemma_attention(
            std::numeric_limits<std::uint32_t>::max());
        CHECK(cfg.is_valid());
        const auto plan = plan_sink_softcap_attention(cfg);
        CHECK(plan.use_fast_wave32_tanh);
        CHECK(plan.estimated_transcendental_ops_avoided ==
              std::numeric_limits<std::uint32_t>::max());

        // RTX 3060 (sm_86) Warp32 path preserved.
        cfg.arch = SinkSoftcapArch::Sm86AmpereWarp32;
        cfg.seq_len = 512u;
        CHECK(cfg.is_valid());
        const auto sm86_plan = plan_sink_softcap_attention(cfg);
        CHECK(sm86_plan.wave_width == 32u);
        CHECK(sm86_plan.estimated_transcendental_ops_avoided == 1024u);

        // 4. Invalid arch enum fails closed.
        cfg.arch = static_cast<SinkSoftcapArch>(99u);
        CHECK(!cfg.is_valid());
        const auto bad_plan = plan_sink_softcap_attention(cfg);
        CHECK(bad_plan.wave_width == 1u);
        CHECK(!bad_plan.softcap_active);
        CHECK(!bad_plan.virtual_sink_active);
        CHECK(!bad_plan.use_fast_wave32_tanh);
        CHECK(bad_plan.estimated_transcendental_ops_avoided == 0u);
        set_env_var(kEnvSinkSoftcapAttn, nullptr);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_fast_wave32_tanh_accuracy_and_safety();
    test_apply_logit_softcap_inplace();
    test_sink_aware_softmax_mass_conservation();
    test_sink_aware_softmax_fused_softcap_and_masks();
    test_sink_aware_softmax_edge_cases();
    test_planner_presets();
    test_adversarial_regressions();

    std::printf("sink_softcap_attention_planner_test: %d/%d tests PASSED\n",
                g_tests_passed, g_tests_passed);
    return 0;
}
