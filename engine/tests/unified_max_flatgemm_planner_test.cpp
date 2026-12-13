// SPDX-License-Identifier: MIT
// engine/tests/unified_max_flatgemm_planner_test.cpp
//
// Pack 25 Lane 5 — SOTA Inference Import (Wave 7-3):
// Standalone C++20 unit test suite for Unified Max-Shift Softmax &
// Double-Buffered FlatGEMM Small-M Dispatcher (FlashDecoding++ style).

#include "strata/core/unified_max_flatgemm_planner.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail_check(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)               \
    do {                          \
        if (!(expr)) {            \
            fail_check(#expr, __LINE__); \
        }                         \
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

void reset_all_env() {
    using namespace strata::core;
    set_env_var(kUnifiedMaxFlatEnvVar, nullptr);
    set_env_var(kUnifiedMaxFlatHcQ8EnvVar, nullptr);
    set_env_var(kUnifiedMaxFlatKvFp8EnvVar, nullptr);
}

std::vector<double> exact_softmax_f64(const std::vector<float>& logits) {
    const std::size_t n = logits.size();
    std::vector<double> out(n, 0.0);
    double max_val = -std::numeric_limits<double>::infinity();
    for (float x : logits) {
        if (static_cast<double>(x) > max_val) {
            max_val = static_cast<double>(x);
        }
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isinf(logits[i]) && logits[i] < 0.0f) {
            out[i] = 0.0;
        } else {
            out[i] = std::exp(static_cast<double>(logits[i]) - max_val);
            sum += out[i];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        out[i] /= sum;
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]));
        const float err = static_cast<float>(std::fabs(static_cast<double>(a[i]) - b[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    reset_all_env();

    // Default OFF
    CHECK(!unified_max_flatgemm_enabled());

    set_env_var(kUnifiedMaxFlatEnvVar, "");
    CHECK(!unified_max_flatgemm_enabled());
    set_env_var(kUnifiedMaxFlatEnvVar, "0");
    CHECK(!unified_max_flatgemm_enabled());
    set_env_var(kUnifiedMaxFlatEnvVar, "false");
    CHECK(!unified_max_flatgemm_enabled());
    set_env_var(kUnifiedMaxFlatEnvVar, "true");
    CHECK(!unified_max_flatgemm_enabled());
    set_env_var(kUnifiedMaxFlatEnvVar, "2");
    CHECK(!unified_max_flatgemm_enabled());

    UnifiedMaxFlatGemmRequest req{};
    req.arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    req.m = 1u;
    req.n = 4096u;
    req.k = 4096u;

    {
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(!plan.env_enabled);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BypassEnvDisabled);
        CHECK(!plan.use_flatgemm);
    }

    // Dynamically enable -> active immediately (never static-cached)
    set_env_var(kUnifiedMaxFlatEnvVar, "1");
    CHECK(unified_max_flatgemm_enabled());
    {
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.env_enabled);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered);
        CHECK(plan.use_flatgemm);
    }

    // Dynamically disable again -> returns to OFF immediately
    set_env_var(kUnifiedMaxFlatEnvVar, "0");
    CHECK(!unified_max_flatgemm_enabled());
    {
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(!plan.env_enabled);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BypassEnvDisabled);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_softmax_sync_free_fast_path() {
    using namespace strata::core;

    const std::vector<float> logits = {-4.5f, -1.2f, 0.0f, 2.3f, 5.1f, 8.7f, 12.0f, -9.0f};
    std::vector<float> probs(logits.size(), 0.0f);

    const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
    CHECK(res.valid);
    CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::OkSyncFree);
    CHECK(res.sync_free_fast_path);
    CHECK(!res.used_fallback_rescale);
    CHECK(res.effective_shift == 16.0f);
    CHECK(std::fabs(res.actual_max - 12.0f) < 1e-6f);

    const auto ref = exact_softmax_f64(logits);
    CHECK(max_abs_diff(probs, ref) < kUnifiedMaxFlatSoftmaxTolerance);

    float sum = 0.0f;
    for (float p : probs) {
        CHECK(p >= 0.0f && p <= 1.0f);
        sum += p;
    }
    CHECK(std::fabs(sum - 1.0f) < 1e-5f);

    // Larger vector (n = 512) within unified_max_scale
    std::vector<float> large_logits(512);
    for (std::size_t i = 0; i < large_logits.size(); ++i) {
        large_logits[i] = -6.0f + 18.0f * std::sin(static_cast<float>(i) * 0.13f);
    }
    std::vector<float> large_probs(large_logits.size(), 0.0f);
    const auto res_large = unified_max_softmax_f32(
        large_logits.data(), large_probs.data(), large_logits.size(), 16.0f);
    CHECK(res_large.valid);
    CHECK(res_large.status == UnifiedMaxFlatSoftmaxStatus::OkSyncFree);
    CHECK(res_large.sync_free_fast_path);
    CHECK(max_abs_diff(large_probs, exact_softmax_f64(large_logits)) < kUnifiedMaxFlatSoftmaxTolerance);

    ++g_tests_passed;
}

void test_softmax_dynamic_fallback_rescaling() {
    using namespace strata::core;

    // Case 1: actual_max exceeds unified_max_scale moderately (+30 vs 16)
    {
        const std::vector<float> logits = {10.0f, 22.5f, 30.25f, 29.0f, -5.0f};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled);
        CHECK(!res.sync_free_fast_path);
        CHECK(res.used_fallback_rescale);
        CHECK(std::fabs(res.effective_shift - 30.25f) < 1e-6f);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    // Case 2: extreme overflow logits (+500.0f vs unified_max_scale = 16.0f)
    {
        const std::vector<float> logits = {498.5f, 500.0f, 499.2f, 495.0f, 0.0f};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled);
        CHECK(res.used_fallback_rescale);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    // Case 3: extreme negative logits (-500.0f vs unified_max_scale = 16.0f) -> underflow guard
    {
        const std::vector<float> logits = {-502.0f, -500.0f, -501.0f, -499.5f};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::UnderflowRescaled);
        CHECK(!res.sync_free_fast_path);
        CHECK(res.used_fallback_rescale);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    // Case 4: non-finite unified_max_scale -> safe dynamic fallback
    {
        const std::vector<float> logits = {-1.0f, 0.5f, 2.0f};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(
            logits.data(), probs.data(), logits.size(), std::numeric_limits<float>::quiet_NaN());
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled);
        CHECK(res.used_fallback_rescale);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    ++g_tests_passed;
}

void test_softmax_nan_inf_subnormal_guards() {
    using namespace strata::core;

    // Empty / null
    {
        float dummy = 0.0f;
        CHECK(!unified_max_softmax_f32(nullptr, &dummy, 4u).valid);
        CHECK(!unified_max_softmax_f32(&dummy, nullptr, 4u).valid);
        const auto res = unified_max_softmax_f32(&dummy, &dummy, 0u);
        CHECK(!res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::EmptyOrNullInput);
    }

    // NaN detection
    {
        const std::vector<float> logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        std::vector<float> probs(logits.size(), 99.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(!res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::NaNDetected);
        for (float p : probs) {
            CHECK(p == 0.0f);
        }
    }

    // +Inf tie handling
    {
        const float pinf = std::numeric_limits<float>::infinity();
        const std::vector<float> logits = {1.0f, pinf, -5.0f, pinf};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::PosInfTieHandled);
        CHECK(res.pos_inf_count == 2u);
        CHECK(probs[0] == 0.0f);
        CHECK(std::fabs(probs[1] - 0.5f) < 1e-6f);
        CHECK(probs[2] == 0.0f);
        CHECK(std::fabs(probs[3] - 0.5f) < 1e-6f);
    }

    // All -Inf uniform fallback
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const std::vector<float> logits = {ninf, ninf, ninf, ninf};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::AllNegInfUniformFallback);
        for (float p : probs) {
            CHECK(std::fabs(p - 0.25f) < 1e-6f);
        }
    }

    // Mixed finite + -Inf (causal mask)
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const std::vector<float> logits = {2.0f, 3.5f, ninf, ninf};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.status == UnifiedMaxFlatSoftmaxStatus::OkSyncFree);
        CHECK(probs[2] == 0.0f && probs[3] == 0.0f);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    // Subnormal inputs
    {
        const float denorm = std::numeric_limits<float>::denorm_min();
        const std::vector<float> logits = {denorm, -denorm, 1e-42f, 0.0f, 1.0f};
        std::vector<float> probs(logits.size(), 0.0f);
        const auto res = unified_max_softmax_f32(logits.data(), probs.data(), logits.size(), 16.0f);
        CHECK(res.valid);
        CHECK(res.subnormal_inputs >= 2u);
        CHECK(max_abs_diff(probs, exact_softmax_f64(logits)) < kUnifiedMaxFlatSoftmaxTolerance);
    }

    ++g_tests_passed;
}

void test_split_k_partial_merge() {
    using namespace strata::core;

    // Full attention logits across 6 tokens, head_dim = 4, split into 2 tiles of 3 tokens
    const std::vector<float> logits = {1.0f, 3.0f, 2.0f, 4.0f, 22.0f, 19.0f};
    const std::size_t head_dim = 4u;
    const std::vector<std::vector<float>> values = {
        {1.0f, 0.0f, 2.0f, -1.0f},
        {0.5f, 1.5f, -0.5f, 2.0f},
        {-1.0f, 2.0f, 1.0f, 0.5f},
        {2.0f, -1.0f, 0.0f, 3.0f},
        {0.25f, 4.0f, -2.0f, 1.0f},
        {3.0f, 1.0f, 1.5f, -0.5f},
    };

    // Exact FP64 attention output
    const auto exact_p = exact_softmax_f64(logits);
    std::vector<double> exact_v(head_dim, 0.0);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        for (std::size_t d = 0; d < head_dim; ++d) {
            exact_v[d] += exact_p[i] * static_cast<double>(values[i][d]);
        }
    }

    // Tile 0 uses unified_max_scale = 16.0f (max=3.0 <= 16.0)
    // Tile 1 exceeds unified_max_scale -> locally shifts by tile_max = 22.0f
    UnifiedMaxFlatPartialTile tiles[2];
    tiles[0].used_scale = 16.0f;
    tiles[0].tile_max = 3.0f;
    tiles[0].weighted_v.assign(head_dim, 0.0f);
    for (std::size_t i = 0; i < 3; ++i) {
        const float w = std::exp(logits[i] - tiles[0].used_scale);
        tiles[0].sum_exp += w;
        for (std::size_t d = 0; d < head_dim; ++d) {
            tiles[0].weighted_v[d] += w * values[i][d];
        }
    }

    tiles[1].used_scale = 22.0f;
    tiles[1].tile_max = 22.0f;
    tiles[1].weighted_v.assign(head_dim, 0.0f);
    for (std::size_t i = 3; i < 6; ++i) {
        const float w = std::exp(logits[i] - tiles[1].used_scale);
        tiles[1].sum_exp += w;
        for (std::size_t d = 0; d < head_dim; ++d) {
            tiles[1].weighted_v[d] += w * values[i][d];
        }
    }

    std::vector<float> merged_v(head_dim, 0.0f);
    const auto merge_res = unified_max_flat_merge_partials_f32(tiles, 2u, merged_v.data(), head_dim);
    CHECK(merge_res.valid);
    CHECK(!merge_res.sync_free_merge);
    CHECK(merge_res.rescaled_tiles == 1u);
    CHECK(merge_res.global_scale == 22.0f);
    CHECK(max_abs_diff(merged_v, exact_v) < kUnifiedMaxFlatSoftmaxTolerance);

    // Sync-free merge when both tiles share identical scale
    tiles[1].used_scale = 16.0f;
    const auto sync_free_res =
        unified_max_flat_merge_partials_f32(tiles, 2u, merged_v.data(), head_dim);
    CHECK(sync_free_res.valid);
    CHECK(sync_free_res.sync_free_merge);
    CHECK(sync_free_res.rescaled_tiles == 0u);

    ++g_tests_passed;
}

void test_flatgemm_planner_rx7800xt_and_rtx3060() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kUnifiedMaxFlatEnvVar, "1");

    // Verify hardware specs
    const auto rx = unified_max_flat_gpu_spec(UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt);
    CHECK(rx.wave_or_warp_size == 32u);
    CHECK(rx.compute_units_or_sms == 60u);
    CHECK(rx.shared_mem_cap_bytes == 65536u);
    CHECK(std::strcmp(rx.arch_name, "gfx1101") == 0);

    const auto rtx = unified_max_flat_gpu_spec(UnifiedMaxFlatGpuArch::Sm86Rtx3060);
    CHECK(rtx.wave_or_warp_size == 32u);
    CHECK(rtx.compute_units_or_sms == 28u);
    CHECK(rtx.shared_mem_cap_bytes == 49152u);
    CHECK(std::strcmp(rtx.arch_name, "sm_86") == 0);

    // Small-M (1..8) on RX 7800 XT -> FlatGEMM Double-Buffered
    for (std::uint32_t m = 1u; m <= 8u; ++m) {
        UnifiedMaxFlatGemmRequest req{};
        req.arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
        req.layer_kind = UnifiedMaxFlatLayerKind::GqaDecodeAttention;
        req.input_dtype = UnifiedMaxFlatDType::Fp16;
        req.m = m;
        req.n = 4096u;
        req.k = 4096u;

        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered);
        CHECK(plan.use_flatgemm);
        CHECK(plan.use_unified_max_softmax);
        CHECK(plan.double_buffered);
        CHECK(plan.buffer_stages == 2u);
        CHECK(plan.tile_m >= m && plan.tile_m <= 8u);
        CHECK(plan.shared_mem_bytes > 0u && plan.shared_mem_bytes <= 65536u);
        CHECK(plan.threads_per_block % 32u == 0u);
        CHECK(plan.grid_y == 1u);
        CHECK(plan.split_k >= 1u);
        CHECK(plan.guardrails.all_safety_invariants_ok());
    }

    // Small-M (1..8) on RTX 3060 (including FP32 stress test against 48 KiB shared mem cap)
    for (std::uint32_t m : {1u, 2u, 4u, 8u}) {
        UnifiedMaxFlatGemmRequest req{};
        req.arch = UnifiedMaxFlatGpuArch::Sm86Rtx3060;
        req.layer_kind = UnifiedMaxFlatLayerKind::DenseMlpProjection;
        req.input_dtype = UnifiedMaxFlatDType::Fp32;
        req.m = m;
        req.n = 1024u;
        req.k = 4096u;

        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered);
        CHECK(plan.use_flatgemm);
        CHECK(!plan.use_unified_max_softmax); // Dense MLP, not attention
        CHECK(plan.double_buffered);
        CHECK(plan.buffer_stages == 2u);
        CHECK(plan.shared_mem_bytes > 0u && plan.shared_mem_bytes <= 49152u);
        CHECK(plan.threads_per_block % 32u == 0u);
        CHECK(plan.split_k >= 1u);
    }

    // M > 8 clean fallback to WMMA on RX 7800 XT
    for (std::uint32_t m : {9u, 16u, 32u, 128u}) {
        UnifiedMaxFlatGemmRequest req{};
        req.arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
        req.layer_kind = UnifiedMaxFlatLayerKind::StandardAttention;
        req.input_dtype = UnifiedMaxFlatDType::Fp16;
        req.m = m;
        req.n = 4096u;
        req.k = 4096u;

        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::WmmaRdna3Fallback);
        CHECK(!plan.use_flatgemm);
        CHECK(plan.use_unified_max_softmax);
        CHECK(plan.tile_m >= 16u);
        CHECK(plan.tile_k == 16u);
        CHECK(plan.shared_mem_bytes <= 65536u);
    }

    // M > 8 clean fallback to TensorCore on RTX 3060
    for (std::uint32_t m : {9u, 16u, 64u}) {
        UnifiedMaxFlatGemmRequest req{};
        req.arch = UnifiedMaxFlatGpuArch::Sm86Rtx3060;
        req.layer_kind = UnifiedMaxFlatLayerKind::StandardAttention;
        req.input_dtype = UnifiedMaxFlatDType::Fp16;
        req.m = m;
        req.n = 4096u;
        req.k = 4096u;

        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::TensorCoreSm86Fallback);
        CHECK(!plan.use_flatgemm);
        CHECK(plan.tile_m >= 16u);
        CHECK(plan.tile_k == 16u);
        CHECK(plan.shared_mem_bytes <= 49152u);
    }

    reset_all_env();
    ++g_tests_passed;
}

void test_guardrails_and_gdn_bypass() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kUnifiedMaxFlatEnvVar, "1");

    UnifiedMaxFlatGemmRequest base{};
    base.arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
    base.layer_kind = UnifiedMaxFlatLayerKind::GqaDecodeAttention;
    base.input_dtype = UnifiedMaxFlatDType::Fp16;
    base.m = 4u;
    base.n = 2048u;
    base.k = 2048u;

    // 1. STRATA_HC_Q8=0 enforcement (env + request flag)
    set_env_var(kUnifiedMaxFlatHcQ8EnvVar, "1");
    {
        const auto plan = unified_max_flat_plan_gemm(base);
        CHECK(!plan.valid);
        CHECK(!plan.guardrails.hc_q8_zero_ok);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BlockedHcQ8Policy);
    }
    set_env_var(kUnifiedMaxFlatHcQ8EnvVar, "0");
    {
        auto req = base;
        req.hc_q8_requested = true;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(!plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BlockedHcQ8Policy);
    }

    // 2. STRATA_KV_FP8=0 enforcement (env + request flag + FP8 dtype)
    set_env_var(kUnifiedMaxFlatKvFp8EnvVar, "1");
    {
        const auto plan = unified_max_flat_plan_gemm(base);
        CHECK(!plan.valid);
        CHECK(!plan.guardrails.kv_fp8_zero_ok);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BlockedKvFp8Policy);
    }
    set_env_var(kUnifiedMaxFlatKvFp8EnvVar, "0");
    {
        auto req = base;
        req.input_dtype = UnifiedMaxFlatDType::Fp8E4M3Forbidden;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(!plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BlockedKvFp8Policy);
    }

    // 3. 0-SSD PASS enforcement
    {
        auto req = base;
        req.ssd_spill_bytes = 4096u;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(!plan.valid);
        CHECK(!plan.guardrails.zero_ssd_pass);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BlockedSsdSpillPolicy);
    }

    // 4. GDN Linear-Only bypass (both planner and softmax wrapper)
    {
        auto req = base;
        req.layer_kind = UnifiedMaxFlatLayerKind::GdnLinearOnly;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.gdn_bypassed);
        CHECK(plan.guardrails.gdn_linear_only_bypass);
        CHECK(plan.guardrails.all_safety_invariants_ok());
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::BypassGdnLinearOnly);
        CHECK(!plan.use_flatgemm);
        CHECK(!plan.use_unified_max_softmax);

        const float logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float untouched[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        const auto sres = unified_max_flat_softmax_for_layer_f32(
            UnifiedMaxFlatLayerKind::GdnLinearOnly, logits, untouched, 4u);
        CHECK(sres.valid);
        CHECK(sres.status == UnifiedMaxFlatSoftmaxStatus::BypassedGdnLinearOnly);
        for (float v : untouched) {
            CHECK(v == -7.0f);
        }
    }

    // 5. Invalid zero dimensions
    {
        auto req = base;
        req.m = 0u;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(!plan.valid);
        CHECK(plan.dispatch_path == UnifiedMaxFlatDispatchPath::InvalidDimensions);
    }

    // 6. Status / dispatch name helpers
    CHECK(std::strcmp(unified_max_flat_softmax_status_name(
                          UnifiedMaxFlatSoftmaxStatus::OkSyncFree),
                      "OkSyncFree") == 0);
    CHECK(std::strcmp(unified_max_flat_dispatch_path_name(
                          UnifiedMaxFlatDispatchPath::FlatGemmDoubleBuffered),
                      "FlatGemmDoubleBuffered") == 0);

    reset_all_env();
    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;
    reset_all_env();
    set_env_var(kUnifiedMaxFlatEnvVar, "1");

    // Regression 9: ceil_div_u32 & align_up_u32 overflow protection at UINT32_MAX dimensions.
    {
        const std::uint32_t umax = std::numeric_limits<std::uint32_t>::max();
        CHECK(unified_max_flat_detail::ceil_div_u32(umax, 128u) == (1u + ((umax - 1u) / 128u)));
        CHECK(unified_max_flat_detail::ceil_div_u32(0u, 128u) == 0u);
        CHECK(unified_max_flat_detail::align_up_u32(umax, 128u) == umax);

        UnifiedMaxFlatGemmRequest req{};
        req.arch = UnifiedMaxFlatGpuArch::Gfx1101Rx7800Xt;
        req.layer_kind = UnifiedMaxFlatLayerKind::GqaDecodeAttention;
        req.input_dtype = UnifiedMaxFlatDType::Fp16;
        req.m = 4u;
        req.n = umax;
        req.k = umax;
        const auto plan = unified_max_flat_plan_gemm(req);
        CHECK(plan.valid);
        CHECK(plan.grid_x > 0u);
        CHECK(plan.grid_y == 1u);
        CHECK(plan.grid_z >= 1u);
    }

    // Regression 10: In-place unified_max_softmax_f32 (logits == probs_out) across all paths.
    {
        // 10a: Sync-free fast path in-place
        const std::vector<float> orig_fast = {-2.0f, 0.5f, 4.0f, 11.5f};
        std::vector<float> buf = orig_fast;
        const auto r_fast = unified_max_softmax_f32(buf.data(), buf.data(), buf.size(), 16.0f);
        CHECK(r_fast.valid);
        CHECK(r_fast.status == UnifiedMaxFlatSoftmaxStatus::OkSyncFree);
        CHECK(max_abs_diff(buf, exact_softmax_f64(orig_fast)) < kUnifiedMaxFlatSoftmaxTolerance);

        // 10b: Dynamic fallback rescale (actual_max > unified_max_scale) in-place
        const std::vector<float> orig_hi = {10.0f, 25.0f, 32.5f, 31.0f};
        buf = orig_hi;
        const auto r_hi = unified_max_softmax_f32(buf.data(), buf.data(), buf.size(), 16.0f);
        CHECK(r_hi.valid);
        CHECK(r_hi.status == UnifiedMaxFlatSoftmaxStatus::MaxExceededRescaled);
        CHECK(max_abs_diff(buf, exact_softmax_f64(orig_hi)) < kUnifiedMaxFlatSoftmaxTolerance);

        // 10c: +Inf tie handling in-place
        const float pinf = std::numeric_limits<float>::infinity();
        buf = {1.0f, pinf, -3.0f, pinf};
        const auto r_inf = unified_max_softmax_f32(buf.data(), buf.data(), buf.size(), 16.0f);
        CHECK(r_inf.valid);
        CHECK(r_inf.status == UnifiedMaxFlatSoftmaxStatus::PosInfTieHandled);
        CHECK(buf[0] == 0.0f);
        CHECK(std::fabs(buf[1] - 0.5f) < 1e-6f);
        CHECK(buf[2] == 0.0f);
        CHECK(std::fabs(buf[3] - 0.5f) < 1e-6f);
    }

    // Regression 11: unified_max_flat_merge_partials_f32 rejects NaN/Inf in weighted_v and zeroes out_v.
    {
        UnifiedMaxFlatPartialTile tiles[2];
        tiles[0].used_scale = 16.0f;
        tiles[0].sum_exp = 1.0f;
        tiles[0].weighted_v = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
        tiles[1].used_scale = 16.0f;
        tiles[1].sum_exp = 1.0f;
        tiles[1].weighted_v = {1.0f, 1.0f, 1.0f, 1.0f};

        std::vector<float> out_v(4u, 77.0f);
        const auto r_nan = unified_max_flat_merge_partials_f32(tiles, 2u, out_v.data(), 4u);
        CHECK(!r_nan.valid);
        for (float v : out_v) {
            CHECK(v == 0.0f);
        }

        tiles[0].weighted_v[1] = std::numeric_limits<float>::infinity();
        out_v.assign(4u, 88.0f);
        const auto r_inf = unified_max_flat_merge_partials_f32(tiles, 2u, out_v.data(), 4u);
        CHECK(!r_inf.valid);
        for (float v : out_v) {
            CHECK(v == 0.0f);
        }
    }

    // Regression 12: Unvalidated enum values fail closed in planner and layer softmax wrapper.
    {
        UnifiedMaxFlatGemmRequest base{};
        base.m = 4u;
        base.n = 1024u;
        base.k = 1024u;

        auto bad_arch = base;
        bad_arch.arch = static_cast<UnifiedMaxFlatGpuArch>(99);
        const auto p_arch = unified_max_flat_plan_gemm(bad_arch);
        CHECK(!p_arch.valid);
        CHECK(p_arch.dispatch_path == UnifiedMaxFlatDispatchPath::InvalidConfig);

        auto bad_layer = base;
        bad_layer.layer_kind = static_cast<UnifiedMaxFlatLayerKind>(99);
        const auto p_layer = unified_max_flat_plan_gemm(bad_layer);
        CHECK(!p_layer.valid);
        CHECK(p_layer.dispatch_path == UnifiedMaxFlatDispatchPath::InvalidConfig);

        auto bad_dtype = base;
        bad_dtype.input_dtype = static_cast<UnifiedMaxFlatDType>(99);
        const auto p_dtype = unified_max_flat_plan_gemm(bad_dtype);
        CHECK(!p_dtype.valid);
        CHECK(p_dtype.dispatch_path == UnifiedMaxFlatDispatchPath::InvalidConfig);

        const float logits[2] = {1.0f, 2.0f};
        float out[2] = {5.0f, 5.0f};
        const auto s_bad = unified_max_flat_softmax_for_layer_f32(
            static_cast<UnifiedMaxFlatLayerKind>(99), logits, out, 2u);
        CHECK(!s_bad.valid);
        CHECK(s_bad.status == UnifiedMaxFlatSoftmaxStatus::InvalidLayerKind);
        CHECK(out[0] == 0.0f && out[1] == 0.0f);
    }

    reset_all_env();
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_softmax_sync_free_fast_path();
    test_softmax_dynamic_fallback_rescaling();
    test_softmax_nan_inf_subnormal_guards();
    test_split_k_partial_merge();
    test_flatgemm_planner_rx7800xt_and_rtx3060();
    test_guardrails_and_gdn_bypass();
    test_adversarial_regressions();

    std::printf("unified_max_flatgemm_planner_test: ALL %d TEST GROUPS PASSED\n",
                g_tests_passed);
    return 0;
}
