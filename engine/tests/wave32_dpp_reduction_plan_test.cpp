// engine/tests/wave32_dpp_reduction_plan_test.cpp
//
// Pack 21 Lane 5 (Track B1: RDNA 3 Specialized Import #3):
// Standalone C++20 unit test suite for Wave32 Hardware DPP Zero-LDS Butterfly
// Reduction & Fused Online Softmax / RMSNorm Planner + Host Simulator.

#include "strata/core/wave32_dpp_reduction_plan.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)         \
    do {                    \
        if (!(expr)) {      \
            fail(#expr, __LINE__); \
        }                   \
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

    set_env_var(kEnvWave32DppReduce, nullptr);
    CHECK(!wave32_dpp_reduce_enabled());

    set_env_var(kEnvWave32DppReduce, "0");
    CHECK(!wave32_dpp_reduce_enabled());

    set_env_var(kEnvWave32DppReduce, "");
    CHECK(!wave32_dpp_reduce_enabled());

    set_env_var(kEnvWave32DppReduce, "true");
    CHECK(!wave32_dpp_reduce_enabled());

    set_env_var(kEnvWave32DppReduce, "2");
    CHECK(!wave32_dpp_reduce_enabled());

    set_env_var(kEnvWave32DppReduce, "1");
    CHECK(wave32_dpp_reduce_enabled());
    {
        const auto sched = DppReductionSchedule::plan(
            DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 32u);
        CHECK(sched.env_enabled);
        const auto dispatch = DppDualVendorDispatch::build(DppReduceOp::RmsNorm, 64u);
        CHECK(dispatch.env_enabled);
    }

    // Toggle back OFF dynamically to verify zero static caching.
    set_env_var(kEnvWave32DppReduce, nullptr);
    CHECK(!wave32_dpp_reduce_enabled());
    {
        const auto sched = DppReductionSchedule::plan(
            DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 32u);
        CHECK(!sched.env_enabled);
    }

    ++g_tests_passed;
}

void test_gfx1101_5step_dpp_schedule() {
    using namespace strata::core;

    const auto sched = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::OnlineSoftmax, 32u,
        DppCrossHalfMode::PermlaneX16);

    CHECK(sched.valid);
    CHECK(sched.uses_hardware_dpp());
    CHECK(!sched.uses_cuda_shfl_xor());
    CHECK(sched.wave_size == 32u);
    CHECK(sched.block_threads == 32u);
    CHECK(sched.num_waves == 1u);
    CHECK(sched.num_steps == 5u);
    CHECK(sched.is_zero_lds());
    CHECK(!sched.needs_inter_wave_lds);
    CHECK(sched.lds_bytes == 0u);
    CHECK(sched.inter_wave_barriers == 0u);
    CHECK(sched.needs_readlane_broadcast);
    CHECK(std::strcmp(sched.dispatch_backend, "hip_gfx1101_wave32_dpp") == 0);

    // Verify exact 4 DPP row_shr steps + 1 cross-half permlanex16 step.
    CHECK(sched.steps[0].op == DppStepOp::DppRowShr1 && sched.steps[0].dpp_ctrl == kDppCtrlRowShr1);
    CHECK(sched.steps[1].op == DppStepOp::DppRowShr2 && sched.steps[1].dpp_ctrl == kDppCtrlRowShr2);
    CHECK(sched.steps[2].op == DppStepOp::DppRowShr4 && sched.steps[2].dpp_ctrl == kDppCtrlRowShr4);
    CHECK(sched.steps[3].op == DppStepOp::DppRowShr8 && sched.steps[3].dpp_ctrl == kDppCtrlRowShr8);
    CHECK(sched.steps[4].op == DppStepOp::DppPermlaneX16 && sched.steps[4].cross_half);

    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(!sched.steps[i].uses_lds);
        CHECK(sched.steps[i].lane_delta == static_cast<std::uint8_t>(1u << i));
    }

    // Verify RowBcast15 and DsBpermute cross-half variants.
    const auto bcast_sched = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 32u,
        DppCrossHalfMode::RowBcast15);
    CHECK(bcast_sched.steps[4].op == DppStepOp::DppRowBcast15);
    CHECK(bcast_sched.steps[4].dpp_ctrl == kDppCtrlRowBcast15);
    CHECK(!bcast_sched.steps[4].uses_lds);

    const auto bperm_sched = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::RmsNorm, 32u,
        DppCrossHalfMode::DsBpermute);
    CHECK(bperm_sched.steps[4].op == DppStepOp::DppDsBpermuteCrossHalf);
    CHECK(!bperm_sched.steps[4].uses_lds);

    // Invalid zero threads.
    const auto invalid = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 0u);
    CHECK(!invalid.valid);
    CHECK(invalid.num_steps == 0u);

    ++g_tests_passed;
}

void test_sm86_warp32_schedule_and_dual_vendor() {
    using namespace strata::core;

    const auto dispatch = DppDualVendorDispatch::build(DppReduceOp::RmsNorm, 32u);
    const auto& cuda_sched = dispatch.for_arch(DppTargetArch::Sm86AmpereWarp32);
    const auto& hip_sched = dispatch.for_arch(DppTargetArch::Gfx1101Rdna3Wave32);

    CHECK(hip_sched.uses_hardware_dpp());
    CHECK(cuda_sched.uses_cuda_shfl_xor());
    CHECK(!cuda_sched.uses_hardware_dpp());
    CHECK(cuda_sched.num_steps == 5u);
    CHECK(cuda_sched.is_zero_lds());
    CHECK(!cuda_sched.needs_readlane_broadcast);
    CHECK(std::strcmp(cuda_sched.dispatch_backend, "cuda_sm86_warp32_shfl_xor") == 0);

    const std::array<std::uint8_t, 5> expected_masks = {16u, 8u, 4u, 2u, 1u};
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(cuda_sched.steps[i].dpp_ctrl == expected_masks[i]);
        CHECK(cuda_sched.steps[i].lane_delta == expected_masks[i]);
        CHECK(!cuda_sched.steps[i].uses_lds);
    }
    CHECK(cuda_sched.steps[0].op == DppStepOp::CudaShflXor16);
    CHECK(cuda_sched.steps[4].op == DppStepOp::CudaShflXor1);

    ++g_tests_passed;
}

void test_multi_wave_lds_schedule() {
    using namespace strata::core;

    // 32 threads -> strictly 0 LDS.
    const auto s32 = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 32u);
    CHECK(!s32.needs_inter_wave_lds);
    CHECK(s32.lds_bytes == 0u);
    CHECK(s32.inter_wave_barriers == 0u);

    // 128 threads -> 4 waves -> 4 floats (16 B) for Sum, 8 floats (32 B) for OnlineSoftmax.
    const auto s128_sum = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 128u);
    CHECK(s128_sum.num_waves == 4u);
    CHECK(s128_sum.needs_inter_wave_lds);
    CHECK(!s128_sum.is_zero_lds());
    CHECK(s128_sum.lds_elements == 4u);
    CHECK(s128_sum.lds_bytes == 16u);
    CHECK(s128_sum.inter_wave_barriers == 2u);

    const auto s128_sm = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::OnlineSoftmax, 128u);
    CHECK(s128_sm.num_waves == 4u);
    CHECK(s128_sm.lds_elements == 8u);
    CHECK(s128_sm.lds_bytes == 32u);

    // Clamp > 1024 threads to hardware block limit (1024 threads / 32 waves).
    const auto s2048 = DppReductionSchedule::plan(
        DppTargetArch::Sm86AmpereWarp32, DppReduceOp::Max, 2048u);
    CHECK(s2048.block_threads == kDppMaxBlockThreads);
    CHECK(s2048.num_waves == kDppMaxWavesPerBlock);
    CHECK(s2048.lds_bytes == kDppMaxWavesPerBlock * sizeof(float));

    ++g_tests_passed;
}

void test_bit_accurate_32lane_sum_and_max() {
    using namespace strata::core;

    // Exact dyadic floats (integer * 0.25f) guarantee bit-accurate associative sum & max.
    std::array<float, 32> lanes{};
    double ref_sum = 0.0;
    float ref_max = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < 32; ++i) {
        const float v = static_cast<float>(static_cast<int>(i * 7u % 29u) - 14) * 0.25f;
        lanes[i] = v;
        ref_sum += static_cast<double>(v);
        if (v > ref_max) {
            ref_max = v;
        }
    }
    const float expected_sum = static_cast<float>(ref_sum);

    // Check all 3 gfx1101 cross-half modes + sm_86 Warp32.
    const std::array<DppCrossHalfMode, 3> modes = {
        DppCrossHalfMode::PermlaneX16,
        DppCrossHalfMode::RowBcast15,
        DppCrossHalfMode::DsBpermute};

    for (DppCrossHalfMode m : modes) {
        const float got_sum = wave32_dpp_reduce_sum(lanes, DppTargetArch::Gfx1101Rdna3Wave32, m);
        const float got_max = wave32_dpp_reduce_max(lanes, DppTargetArch::Gfx1101Rdna3Wave32, m);
        CHECK(got_sum == expected_sum);
        CHECK(got_max == ref_max);
    }

    const float sm86_sum = wave32_dpp_reduce_sum(lanes, DppTargetArch::Sm86AmpereWarp32);
    const float sm86_max = wave32_dpp_reduce_max(lanes, DppTargetArch::Sm86AmpereWarp32);
    CHECK(sm86_sum == expected_sum);
    CHECK(sm86_max == ref_max);

    ++g_tests_passed;
}

void test_multi_wave_block_sum_and_max() {
    using namespace strata::core;

    const std::array<std::size_t, 7> sizes = {1u, 17u, 32u, 33u, 128u, 257u, 1024u};
    const std::array<std::uint32_t, 4> blocks = {32u, 64u, 128u, 256u};

    for (std::size_t n : sizes) {
        std::vector<float> buf(n);
        double ref_sum = 0.0;
        float ref_max = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < n; ++i) {
            // Exact integer-quarter values for bit-accurate multi-wave comparison.
            const float v = static_cast<float>(static_cast<int>((i * 13u + 5u) % 41u) - 20) * 0.25f;
            buf[i] = v;
            ref_sum += static_cast<double>(v);
            if (v > ref_max) {
                ref_max = v;
            }
        }
        const float expected_sum = static_cast<float>(ref_sum);

        for (std::uint32_t bt : blocks) {
            const float hip_sum = wave32_dpp_reduce_sum(
                buf.data(), buf.size(), bt, DppTargetArch::Gfx1101Rdna3Wave32);
            const float hip_max = wave32_dpp_reduce_max(
                buf.data(), buf.size(), bt, DppTargetArch::Gfx1101Rdna3Wave32);
            const float cuda_sum = wave32_dpp_reduce_sum(
                buf.data(), buf.size(), bt, DppTargetArch::Sm86AmpereWarp32);
            const float cuda_max = wave32_dpp_reduce_max(
                buf.data(), buf.size(), bt, DppTargetArch::Sm86AmpereWarp32);

            CHECK(hip_sum == expected_sum);
            CHECK(hip_max == ref_max);
            CHECK(cuda_sum == expected_sum);
            CHECK(cuda_max == ref_max);
        }
    }

    ++g_tests_passed;
}

void test_online_softmax_accuracy_and_extreme_logits() {
    using namespace strata::core;

    // 1. Multi-wave accuracy vs double-precision reference.
    {
        constexpr std::size_t kN = 193u;
        std::vector<float> logits(kN);
        double max_d = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < kN; ++i) {
            logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 4.5f;
            if (static_cast<double>(logits[i]) > max_d) {
                max_d = static_cast<double>(logits[i]);
            }
        }
        std::vector<double> ref_probs(kN);
        double ref_sum = 0.0;
        for (std::size_t i = 0; i < kN; ++i) {
            ref_probs[i] = std::exp(static_cast<double>(logits[i]) - max_d);
            ref_sum += ref_probs[i];
        }
        for (double& p : ref_probs) {
            p /= ref_sum;
        }

        std::vector<float> hip_probs(kN, 0.0f);
        std::vector<float> cuda_probs(kN, 0.0f);
        const auto hip_res = wave32_dpp_online_softmax(
            logits.data(), hip_probs.data(), kN, 128u, DppTargetArch::Gfx1101Rdna3Wave32);
        const auto cuda_res = wave32_dpp_online_softmax(
            logits.data(), cuda_probs.data(), kN, 128u, DppTargetArch::Sm86AmpereWarp32);

        CHECK(hip_res.status == DppNumericStatus::Ok);
        CHECK(cuda_res.status == DppNumericStatus::Ok);
        CHECK(hip_res.used_inter_wave_lds);
        CHECK(approx_eq(hip_res.prob_sum, 1.0f, 1e-5f));
        CHECK(approx_eq(cuda_res.prob_sum, 1.0f, 1e-5f));

        for (std::size_t i = 0; i < kN; ++i) {
            CHECK(approx_eq(hip_probs[i], static_cast<float>(ref_probs[i]), 1e-5f));
            CHECK(approx_eq(cuda_probs[i], static_cast<float>(ref_probs[i]), 1e-5f));
        }
    }

    // 2. Large positive & negative logits (+1000 / -1000): must not overflow or NaN.
    {
        std::array<float, 32> logits{};
        logits.fill(-1000.0f);
        logits[3] = 1000.0f;
        logits[19] = 1000.0f;
        logits[31] = 999.0f;

        std::array<float, 32> probs{};
        const auto res = wave32_dpp_online_softmax(
            logits.data(), probs.data(), logits.size(), 32u,
            DppTargetArch::Gfx1101Rdna3Wave32, DppCrossHalfMode::PermlaneX16);

        CHECK(res.status == DppNumericStatus::Ok);
        CHECK(!res.used_inter_wave_lds);
        CHECK(res.max_logit == 1000.0f);
        CHECK(approx_eq(res.prob_sum, 1.0f, 1e-5f));

        const float denom = 2.0f + std::exp(-1.0f);
        CHECK(approx_eq(probs[3], 1.0f / denom, 1e-5f));
        CHECK(approx_eq(probs[19], 1.0f / denom, 1e-5f));
        CHECK(approx_eq(probs[31], std::exp(-1.0f) / denom, 1e-5f));
        CHECK(probs[0] == 0.0f);
    }

    // 3. All large negative logits (-1000, -1001, ...): must not underflow to NaN.
    {
        std::array<float, 32> logits{};
        for (std::size_t i = 0; i < 32; ++i) {
            logits[i] = -1000.0f - static_cast<float>(i % 4u);
        }
        std::array<float, 32> probs{};
        const auto res = wave32_dpp_online_softmax(
            logits.data(), probs.data(), logits.size(), 32u);
        CHECK(res.status == DppNumericStatus::Ok);
        CHECK(approx_eq(res.prob_sum, 1.0f, 1e-5f));
        for (float p : probs) {
            CHECK(std::isfinite(p) && p > 0.0f);
        }
    }

    ++g_tests_passed;
}

void test_online_softmax_edge_cases() {
    using namespace strata::core;

    // Empty input.
    {
        float dummy = 0.0f;
        const auto res = wave32_dpp_online_softmax(&dummy, &dummy, 0u);
        CHECK(res.status == DppNumericStatus::EmptyInput);
    }

    // Null pointers.
    {
        float dummy = 0.0f;
        CHECK(wave32_dpp_online_softmax(nullptr, &dummy, 4u).status == DppNumericStatus::InvalidInput);
        CHECK(wave32_dpp_online_softmax(&dummy, nullptr, 4u).status == DppNumericStatus::InvalidInput);
    }

    // NaN guard.
    {
        std::array<float, 32> logits{};
        logits.fill(1.0f);
        logits[17] = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 32> probs{};
        probs.fill(-1.0f);
        const auto res = wave32_dpp_online_softmax(logits.data(), probs.data(), logits.size());
        CHECK(res.status == DppNumericStatus::NaNDetected);
        for (float p : probs) {
            CHECK(std::isfinite(p) && p == 0.0f);
        }
    }

    // All -Inf guard.
    {
        std::array<float, 32> logits{};
        logits.fill(-std::numeric_limits<float>::infinity());
        std::array<float, 32> probs{};
        probs.fill(-1.0f);
        const auto res = wave32_dpp_online_softmax(logits.data(), probs.data(), logits.size());
        CHECK(res.status == DppNumericStatus::AllNegInfFallback);
        CHECK(res.prob_sum == 0.0f);
        for (float p : probs) {
            CHECK(std::isfinite(p) && p == 0.0f);
        }
    }

    // +Inf tie guard.
    {
        std::array<float, 32> logits{};
        logits.fill(5.0f);
        logits[2] = std::numeric_limits<float>::infinity();
        logits[25] = std::numeric_limits<float>::infinity();
        std::array<float, 32> probs{};
        const auto res = wave32_dpp_online_softmax(logits.data(), probs.data(), logits.size());
        CHECK(res.status == DppNumericStatus::PosInfTieFallback);
        CHECK(approx_eq(res.prob_sum, 1.0f, 1e-5f));
        CHECK(approx_eq(probs[2], 0.5f, 1e-6f));
        CHECK(approx_eq(probs[25], 0.5f, 1e-6f));
        CHECK(probs[0] == 0.0f);
    }

    // Subnormal logits.
    {
        std::array<float, 32> logits{};
        const float sub = std::numeric_limits<float>::denorm_min();
        for (std::size_t i = 0; i < 32; ++i) {
            logits[i] = (i % 2 == 0) ? sub : -sub;
        }
        std::array<float, 32> probs{};
        const auto res = wave32_dpp_online_softmax(logits.data(), probs.data(), logits.size());
        CHECK(res.status == DppNumericStatus::Ok);
        CHECK(approx_eq(res.prob_sum, 1.0f, 1e-5f));
        for (float p : probs) {
            CHECK(approx_eq(p, 1.0f / 32.0f, 1e-5f));
        }
    }

    ++g_tests_passed;
}

void test_rmsnorm_accuracy_single_and_multi_wave() {
    using namespace strata::core;

    const std::array<std::pair<std::size_t, std::uint32_t>, 3> configs = {{
        {32u, 32u},
        {256u, 128u},
        {513u, 256u},
    }};

    for (const auto& [n, bt] : configs) {
        std::vector<float> x(n), w(n), hip_out(n, 0.0f), cuda_out(n, 0.0f);
        double ref_sum_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = std::cos(static_cast<float>(i) * 0.23f) * 3.0f - 0.5f;
            w[i] = 0.75f + 0.25f * std::sin(static_cast<float>(i) * 0.11f);
            ref_sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const float eps = 1e-6f;
        const double ref_inv_rms =
            1.0 / std::sqrt(ref_sum_sq / static_cast<double>(n) + static_cast<double>(eps));

        const auto hip_res = wave32_dpp_rmsnorm(
            x.data(), w.data(), hip_out.data(), n, eps, bt, DppTargetArch::Gfx1101Rdna3Wave32);
        const auto cuda_res = wave32_dpp_rmsnorm(
            x.data(), w.data(), cuda_out.data(), n, eps, bt, DppTargetArch::Sm86AmpereWarp32);

        CHECK(hip_res.status == DppNumericStatus::Ok);
        CHECK(cuda_res.status == DppNumericStatus::Ok);
        CHECK(hip_res.used_inter_wave_lds == (bt > 32u));
        CHECK(approx_eq(hip_res.inv_rms, static_cast<float>(ref_inv_rms), 1e-5f));
        CHECK(approx_eq(cuda_res.inv_rms, static_cast<float>(ref_inv_rms), 1e-5f));

        for (std::size_t i = 0; i < n; ++i) {
            const float expected = static_cast<float>(
                static_cast<double>(x[i]) * ref_inv_rms * static_cast<double>(w[i]));
            CHECK(approx_eq(hip_out[i], expected, 1e-4f));
            CHECK(approx_eq(cuda_out[i], expected, 1e-4f));
        }
    }

    ++g_tests_passed;
}

void test_rmsnorm_edge_cases() {
    using namespace strata::core;

    // Empty / invalid.
    {
        float dummy = 0.0f;
        CHECK(wave32_dpp_rmsnorm(&dummy, nullptr, &dummy, 0u).status == DppNumericStatus::EmptyInput);
        CHECK(wave32_dpp_rmsnorm(nullptr, nullptr, &dummy, 8u).status == DppNumericStatus::InvalidInput);
        CHECK(wave32_dpp_rmsnorm(&dummy, nullptr, nullptr, 8u).status == DppNumericStatus::InvalidInput);
    }

    // Zero-RMS guard (all zeros + eps == 0.0f).
    {
        std::array<float, 32> x{};
        std::array<float, 32> out{};
        out.fill(-1.0f);
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size(), 0.0f);
        CHECK(res.status == DppNumericStatus::ZeroRmsFallback);
        CHECK(res.inv_rms == 0.0f);
        for (float v : out) {
            CHECK(std::isfinite(v) && v == 0.0f);
        }
    }

    // NaN / Inf guards.
    {
        std::array<float, 32> x{};
        x.fill(1.0f);
        x[9] = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 32> out{};
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size());
        CHECK(res.status == DppNumericStatus::NaNDetected);
        for (float v : out) {
            CHECK(std::isfinite(v) && v == 0.0f);
        }

        x[9] = std::numeric_limits<float>::infinity();
        const auto res_inf = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size());
        CHECK(res_inf.status == DppNumericStatus::InfDetected);
        for (float v : out) {
            CHECK(std::isfinite(v) && v == 0.0f);
        }
    }

    // Large finite inputs where x^2 overflows FP32 (e.g. 1e25f) -> OverflowRescaled.
    {
        std::array<float, 32> x{};
        x.fill(1e25f);
        std::array<float, 32> out{};
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size(), 1e-6f);
        CHECK(res.status == DppNumericStatus::OverflowRescaled);
        for (float v : out) {
            CHECK(approx_eq(v, 1.0f, 1e-5f));
        }
    }

    // Subnormal inputs with eps == 0.0f -> safe ZeroRmsFallback (no NaN).
    {
        std::array<float, 32> x{};
        x.fill(std::numeric_limits<float>::denorm_min());
        std::array<float, 32> out{};
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size(), 0.0f);
        CHECK(res.status == DppNumericStatus::ZeroRmsFallback);
        for (float v : out) {
            CHECK(std::isfinite(v));
        }
    }

    ++g_tests_passed;
}

void test_reduce_sum_max_nan_inf_empty_guards() {
    using namespace strata::core;

    CHECK(wave32_dpp_reduce_sum(nullptr, 0u) == 0.0f);
    CHECK(wave32_dpp_reduce_max(nullptr, 0u) == -std::numeric_limits<float>::infinity());

    // NaN must propagate in both sum and max across both architectures.
    std::array<float, 32> lanes{};
    lanes.fill(2.0f);
    lanes[21] = std::numeric_limits<float>::quiet_NaN();

    CHECK(std::isnan(wave32_dpp_reduce_sum(lanes, DppTargetArch::Gfx1101Rdna3Wave32)));
    CHECK(std::isnan(wave32_dpp_reduce_max(lanes, DppTargetArch::Gfx1101Rdna3Wave32)));
    CHECK(std::isnan(wave32_dpp_reduce_sum(lanes, DppTargetArch::Sm86AmpereWarp32)));
    CHECK(std::isnan(wave32_dpp_reduce_max(lanes, DppTargetArch::Sm86AmpereWarp32)));

    // +Inf propagation.
    lanes[21] = std::numeric_limits<float>::infinity();
    CHECK(std::isinf(wave32_dpp_reduce_sum(lanes)) && wave32_dpp_reduce_sum(lanes) > 0.0f);
    CHECK(std::isinf(wave32_dpp_reduce_max(lanes)) && wave32_dpp_reduce_max(lanes) > 0.0f);

    // +Inf + -Inf -> NaN in sum, +Inf in max.
    lanes[4] = -std::numeric_limits<float>::infinity();
    CHECK(std::isnan(wave32_dpp_reduce_sum(lanes)));
    CHECK(std::isinf(wave32_dpp_reduce_max(lanes)) && wave32_dpp_reduce_max(lanes) > 0.0f);

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;

    // 1. Out-of-range DppCrossHalfMode enum safely falls back to PermlaneX16.
    const auto bad_mode = static_cast<DppCrossHalfMode>(99);
    const auto sched = DppReductionSchedule::plan(
        DppTargetArch::Gfx1101Rdna3Wave32, DppReduceOp::Sum, 32u, bad_mode);
    CHECK(sched.valid);
    CHECK(sched.cross_half_mode == DppCrossHalfMode::PermlaneX16);
    CHECK(sched.steps[4].op == DppStepOp::DppPermlaneX16);
    CHECK(sched.steps[4].lane_delta == 16u);
    CHECK(sched.steps[4].cross_half);

    // 2. RMSNorm at FLT_MAX avoids subnormal 1/max_abs precision loss.
    {
        std::array<float, 32> x{};
        x.fill(std::numeric_limits<float>::max());
        std::array<float, 32> out{};
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size(), 1e-6f);
        CHECK(res.status == DppNumericStatus::OverflowRescaled);
        for (float v : out) {
            CHECK(approx_eq(v, 1.0f, 1e-6f));
        }
    }

    // 3. RMSNorm when sum_sq is finite but mean_sq + eps overflows -> OverflowRescaled (not ZeroRmsFallback).
    {
        std::array<float, 1> x = {1.5e19f};  // x^2 = 2.25e38f (finite)
        std::array<float, 1> out = {0.0f};
        const auto res = wave32_dpp_rmsnorm(x.data(), nullptr, out.data(), x.size(), 2.0e38f);
        CHECK(res.status == DppNumericStatus::OverflowRescaled);
        CHECK(std::isfinite(out[0]) && out[0] > 0.0f);
    }

    // 4. dpp_combine_online_softmax with +Inf m values must not produce NaN via Inf - Inf.
    {
        const float pos_inf = std::numeric_limits<float>::infinity();
        const DppOnlineSoftmaxState a{pos_inf, 1.0f};
        const DppOnlineSoftmaxState b{pos_inf, 2.0f};
        const auto c = dpp_detail::dpp_combine_online_softmax(a, b);
        CHECK(std::isinf(c.m) && c.m > 0.0f);
        CHECK(!std::isnan(c.d) && approx_eq(c.d, 3.0f, 1e-6f));
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_gfx1101_5step_dpp_schedule();
    test_sm86_warp32_schedule_and_dual_vendor();
    test_multi_wave_lds_schedule();
    test_bit_accurate_32lane_sum_and_max();
    test_multi_wave_block_sum_and_max();
    test_online_softmax_accuracy_and_extreme_logits();
    test_online_softmax_edge_cases();
    test_rmsnorm_accuracy_single_and_multi_wave();
    test_rmsnorm_edge_cases();
    test_reduce_sum_max_nan_inf_empty_guards();
    test_adversarial_regressions();

    std::printf("ALL %d TESTS PASSED\n", g_tests_passed);
    return 0;
}
