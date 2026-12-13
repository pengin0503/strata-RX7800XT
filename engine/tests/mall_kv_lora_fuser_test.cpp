// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/mall_kv_lora_fuser_test.cpp
//
// Standalone C++20 unit tests for strata::core::mall_kv_lora_fuser.hpp.

#include "strata/core/mall_kv_lora_fuser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_tests_failed;                                                      \
            return;                                                                \
        }                                                                          \
    } while (0)

void run_test(const char* name, void (*fn)()) {
    const int before_fail = g_tests_failed;
    fn();
    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

// Deterministic pseudo-random float generator in [-0.5, 0.5] (no external deps).
std::vector<float> make_det_matrix(size_t count, uint64_t seed) {
    std::vector<float> out(count);
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0U; i < count; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t r = s * 0x2545f4914f6cdd1dULL;
        const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
        out[i] = static_cast<float>(u - 0.5);
    }
    return out;
}

// Separate unfused reference baseline:
//   Q += scale * B_q * (A_q * x)
//   K += scale * B_k * (A_k * x)
//   V += scale * B_v * (A_v * x)
void apply_separate_qkv_lora_baseline(const std::vector<float>& x,
                                      const std::vector<float>& a_q,
                                      const std::vector<float>& a_k,
                                      const std::vector<float>& a_v,
                                      const std::vector<float>& b_q,
                                      const std::vector<float>& b_k,
                                      const std::vector<float>& b_v,
                                      std::vector<float>&       q_out,
                                      std::vector<float>&       k_out,
                                      std::vector<float>&       v_out,
                                      size_t                    num_tokens,
                                      size_t                    hidden_dim,
                                      size_t                    q_dim,
                                      size_t                    kv_dim,
                                      size_t                    rank,
                                      float                     scale) {
    auto apply_one = [&](const std::vector<float>& a,
                         const std::vector<float>& b,
                         std::vector<float>&       y,
                         size_t                    out_dim) {
        std::vector<float> h(rank, 0.0f);
        for (size_t t = 0U; t < num_tokens; ++t) {
            for (size_t r = 0U; r < rank; ++r) {
                float acc = 0.0f;
                for (size_t k = 0U; k < hidden_dim; ++k) {
                    acc += a[r * hidden_dim + k] * x[t * hidden_dim + k];
                }
                h[r] = acc;
            }
            for (size_t o = 0U; o < out_dim; ++o) {
                float acc = 0.0f;
                for (size_t r = 0U; r < rank; ++r) {
                    acc += b[o * rank + r] * h[r];
                }
                y[t * out_dim + o] += scale * acc;
            }
        }
    };
    apply_one(a_q, b_q, q_out, q_dim);
    apply_one(a_k, b_k, k_out, kv_dim);
    apply_one(a_v, b_v, v_out, kv_dim);
}

void test_dynamic_env_toggle() {
    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_MALL_KV_LORA_FUSER", nullptr);
    CHECK(!mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "1");
    CHECK(mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "0");
    CHECK(!mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "  TrUe  ");
    CHECK(mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "false");
    CHECK(!mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "ON");
    CHECK(mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "yes");
    CHECK(mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_MALL_KV_LORA_FUSER", "off");
    CHECK(!mall_kv_lora_fuser_enabled());

    // FP8 env override must disable the fuser even when STRATA_MALL_KV_LORA_FUSER=1.
    set_env_var("STRATA_MALL_KV_LORA_FUSER", "1");
    set_env_var("STRATA_KV_FP8", "1");
    CHECK(mall_kv_lora_fp8_env_requested());
    CHECK(!mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_KV_FP8", "0");
    CHECK(!mall_kv_lora_fp8_env_requested());
    CHECK(mall_kv_lora_fuser_enabled());

    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_MALL_KV_LORA_FUSER", nullptr);
    CHECK(!mall_kv_lora_fuser_enabled());
}

void test_rx7800xt_mall_residency_rank16_and_rank32() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();
    CHECK(rx7800xt.cache_bytes == 64ULL * 1024ULL * 1024ULL);
    CHECK(rx7800xt.alignment_bytes == 128ULL);
    CHECK(rx7800xt.wave_size == 32U);

    // Case A: Rank-16 full 7-target LoRA (Q/K/V/O/Gate/Up/Down) on a 7B-class
    // model (28 layers, H=3072, Q=3072, KV=1024, FFN=8192, FP16) -> fits in 64 MiB MALL.
    MallKvLoraConfig cfg16{};
    cfg16.num_layers    = 28U;
    cfg16.hidden_dim    = 3072U;
    cfg16.q_dim         = 3072U;
    cfg16.kv_dim        = 1024U;
    cfg16.ffn_dim       = 8192U;
    cfg16.rank          = 16U;
    cfg16.adapter_dtype = MallLoraDtype::kFp16;

    const MallKvLoraPlan p16 = MallKvLoraFuser::plan(cfg16, rx7800xt);
    CHECK(p16.ok());
    CHECK(p16.fits_full_mall());
    CHECK(p16.residency_mode == MallResidencyMode::kFullMallPinned);
    CHECK(p16.total_working_set_bytes <= p16.effective_cache_budget_bytes);
    CHECK(p16.total_working_set_bytes < kRx7800XtMallBytes);
    CHECK(p16.layer_slab_bytes % 128ULL == 0ULL);
    CHECK(p16.total_adapter_slab_bytes % 128ULL == 0ULL);
    CHECK(p16.intermediate_activation_bytes % 128ULL == 0ULL);
    CHECK(p16.layer_slab_entries.size() == 14U);  // 7 targets * (A + B)

    // Verify contiguous, non-overlapping 128B-aligned slab layout.
    uint64_t expected_off = 0ULL;
    for (const auto& entry : p16.layer_slab_entries) {
        CHECK(entry.offset_bytes == expected_off);
        CHECK(entry.offset_bytes % 128ULL == 0ULL);
        CHECK(entry.aligned_bytes % 128ULL == 0ULL);
        CHECK(entry.aligned_bytes >= entry.raw_bytes);
        expected_off += entry.aligned_bytes;
    }
    CHECK(expected_off == p16.layer_slab_bytes);

    // Case B: Rank-32 Attention LoRA (Q/K/V/O) on 30-layer 8B model
    // (H=4096, Q=4096, KV=1024, FP16) -> 48.75 MiB slab + scratch fits cleanly inside strict 52 MiB MALL cap.
    MallKvLoraConfig cfg32{};
    cfg32.num_layers    = 30U;
    cfg32.hidden_dim    = 4096U;
    cfg32.q_dim         = 4096U;
    cfg32.kv_dim        = 1024U;
    cfg32.ffn_dim       = 11008U;
    cfg32.rank          = 32U;
    cfg32.enable_gate   = false;
    cfg32.enable_up     = false;
    cfg32.enable_down   = false;
    cfg32.adapter_dtype = MallLoraDtype::kFp16;

    const MallKvLoraPlan p32 = MallKvLoraFuser::plan(cfg32, rx7800xt);
    CHECK(p32.ok());
    CHECK(p32.effective_cache_budget_bytes == 52ULL * 1024ULL * 1024ULL);
    CHECK(p32.fits_full_mall());
    CHECK(p32.residency_mode == MallResidencyMode::kFullMallPinned);
    CHECK(p32.total_working_set_bytes <= p32.effective_cache_budget_bytes);
    CHECK(p32.layer_slab_entries.size() == 8U);  // 4 targets * (A + B)

    // Case B2: 32 layers (52 MiB slab + scratch > 52 MiB cap) must NOT over-pin full MALL.
    cfg32.num_layers = 32U;
    const MallKvLoraPlan p32_over = MallKvLoraFuser::plan(cfg32, rx7800xt);
    CHECK(p32_over.ok());
    CHECK(!p32_over.fits_full_mall());
    CHECK(p32_over.residency_mode == MallResidencyMode::kPerLayerL2Pinned);
}

void test_launch_reduction_and_throughput_recovery() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();

    // 7 targets (Q/K/V/O + Gate/Up/Down): 7 -> 2 launches/layer (3.5x reduction).
    MallKvLoraConfig cfg7{};
    cfg7.num_layers               = 28U;
    cfg7.hidden_dim               = 3072U;
    cfg7.q_dim                    = 3072U;
    cfg7.kv_dim                   = 1024U;
    cfg7.ffn_dim                  = 8192U;
    cfg7.rank                     = 16U;
    cfg7.base_tok_per_sec         = 161.53;
    cfg7.lora_unfused_tok_per_sec = 129.06;

    const MallKvLoraPlan p7 = MallKvLoraFuser::plan(cfg7, rx7800xt);
    CHECK(p7.ok());
    CHECK(p7.unfused_launches_per_layer == 7U);
    CHECK(p7.fused_launches_per_layer == 2U);
    CHECK(p7.launch_reduction_factor >= 3.5 - 1e-9);
    CHECK(p7.total_unfused_launches == 7U * 28U);
    CHECK(p7.total_fused_launches == 2U * 28U);
    CHECK(p7.fused_passes.size() == 2U);
    CHECK(p7.fused_passes[0].kind == MallFusedPassKind::kAttentionQkvFused);
    CHECK(p7.fused_passes[0].wave_size == 32U);
    CHECK(p7.fused_passes[0].fused_projections == 4U);
    CHECK(p7.fused_passes[1].kind == MallFusedPassKind::kFfnGateUpFused);
    CHECK(p7.fused_passes[1].wave_size == 32U);
    CHECK(p7.fused_passes[1].fused_projections == 3U);

    // Check overhead recovery % and recovered tok/s bounds.
    CHECK(p7.lora_overhead_ms > 1.5 && p7.lora_overhead_ms < 1.6);
    CHECK(p7.overhead_recovery_pct > 50.0 && p7.overhead_recovery_pct <= 92.0 + 1e-9);
    CHECK(p7.recovered_tok_per_sec > 129.06);
    CHECK(p7.recovered_tok_per_sec < 161.53);

    // 6 targets (Q/K/V/O + Gate/Up): 6 -> 2 launches/layer (3.0x reduction).
    MallKvLoraConfig cfg6 = cfg7;
    cfg6.enable_down = false;
    const MallKvLoraPlan p6 = MallKvLoraFuser::plan(cfg6, rx7800xt);
    CHECK(p6.ok());
    CHECK(p6.unfused_launches_per_layer == 6U);
    CHECK(p6.fused_launches_per_layer == 2U);
    CHECK(p6.launch_reduction_factor >= 3.0 - 1e-9);
}

void test_fused_qkv_lora_numerical_equivalence() {
    set_env_var("STRATA_KV_FP8", nullptr);

    // Test both rank=16 and rank=32 with GQA (q_dim != kv_dim) and multi-token batch.
    for (const size_t rank : {size_t{16}, size_t{32}}) {
        const size_t num_tokens = 4U;
        const size_t hidden_dim = 128U;
        const size_t q_dim      = 128U;
        const size_t kv_dim     = 64U;
        const float  scale      = 2.0f / static_cast<float>(rank);  // alpha/rank

        const auto x   = make_det_matrix(num_tokens * hidden_dim, 101ULL + rank);
        const auto a_q = make_det_matrix(rank * hidden_dim, 202ULL + rank);
        const auto a_k = make_det_matrix(rank * hidden_dim, 303ULL + rank);
        const auto a_v = make_det_matrix(rank * hidden_dim, 404ULL + rank);
        const auto b_q = make_det_matrix(q_dim * rank, 505ULL + rank);
        const auto b_k = make_det_matrix(kv_dim * rank, 606ULL + rank);
        const auto b_v = make_det_matrix(kv_dim * rank, 707ULL + rank);

        auto q_base = make_det_matrix(num_tokens * q_dim, 808ULL + rank);
        auto k_base = make_det_matrix(num_tokens * kv_dim, 909ULL + rank);
        auto v_base = make_det_matrix(num_tokens * kv_dim, 1010ULL + rank);

        auto q_fused = q_base;
        auto k_fused = k_base;
        auto v_fused = v_base;

        std::vector<float> a_qkv_packed;
        const MallKvLoraStatus pack_st =
            pack_qkv_lora_a_f32(a_q, a_k, a_v, rank, hidden_dim, a_qkv_packed);
        CHECK(pack_st == MallKvLoraStatus::kOk);
        CHECK(a_qkv_packed.size() == 3U * rank * hidden_dim);

        const MallKvLoraStatus fused_st = apply_fused_qkv_lora_f32(
            x, a_qkv_packed, b_q, b_k, b_v, q_fused, k_fused, v_fused,
            num_tokens, hidden_dim, q_dim, kv_dim, rank, scale);
        CHECK(fused_st == MallKvLoraStatus::kOk);

        apply_separate_qkv_lora_baseline(
            x, a_q, a_k, a_v, b_q, b_k, b_v, q_base, k_base, v_base,
            num_tokens, hidden_dim, q_dim, kv_dim, rank, scale);

        double max_abs_err = 0.0;
        for (size_t i = 0U; i < q_base.size(); ++i) {
            max_abs_err = std::max(max_abs_err,
                                   static_cast<double>(std::fabs(q_fused[i] - q_base[i])));
        }
        for (size_t i = 0U; i < k_base.size(); ++i) {
            max_abs_err = std::max(max_abs_err,
                                   static_cast<double>(std::fabs(k_fused[i] - k_base[i])));
            max_abs_err = std::max(max_abs_err,
                                   static_cast<double>(std::fabs(v_fused[i] - v_base[i])));
        }
        CHECK(max_abs_err < 1e-5);
    }
}

void test_fp8_rejection() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();

    // 1. Adapter dtype FP8 E4M3 / E5M2 rejected.
    MallKvLoraConfig cfg{};
    cfg.adapter_dtype = MallLoraDtype::kFp8E4M3;
    CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);

    cfg.adapter_dtype = MallLoraDtype::kFp8E5M2;
    CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);

    // 2. KV cache dtype FP8 rejected even if adapter is FP16.
    cfg.adapter_dtype  = MallLoraDtype::kFp16;
    cfg.kv_cache_dtype = MallLoraDtype::kFp8E4M3;
    CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);

    cfg.kv_cache_dtype = MallLoraDtype::kFp8E5M2;
    CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);

    // 3. Runtime env STRATA_KV_FP8=1 rejects both plan() and apply_fused_qkv_lora_f32().
    cfg.kv_cache_dtype = MallLoraDtype::kFp16;
    set_env_var("STRATA_KV_FP8", "1");
    CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);

    std::vector<float> x(16, 1.0f), a(3 * 4 * 16, 0.1f), bq(16 * 4, 0.1f),
        bk(8 * 4, 0.1f), bv(8 * 4, 0.1f), q(16, 0.0f), k(8, 0.0f), v(8, 0.0f);
    CHECK(apply_fused_qkv_lora_f32(x, a, bq, bk, bv, q, k, v, 1, 16, 16, 8, 4, 0.5f) ==
          MallKvLoraStatus::kFp8Rejected);

    set_env_var("STRATA_KV_FP8", nullptr);
}

void test_rtx3060_3mib_l2_fallback() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();
    const MallGpuProfile rtx3060  = MallGpuProfile::rtx3060();
    CHECK(rtx3060.cache_bytes == 3ULL * 1024ULL * 1024ULL);

    // Full 7-target rank-16 7B model:
    //   layer_slab ~ 1.57 MiB (fits in 2.55 MiB L2 budget -> kPerLayerL2Pinned)
    //   total_slab ~ 44 MiB (exceeds 3 MiB L2, fits in 64 MiB MALL)
    MallKvLoraConfig cfg16{};
    cfg16.num_layers = 28U;
    cfg16.hidden_dim = 3072U;
    cfg16.q_dim      = 3072U;
    cfg16.kv_dim     = 1024U;
    cfg16.ffn_dim    = 8192U;
    cfg16.rank       = 16U;

    const MallKvLoraPlan p_rx  = MallKvLoraFuser::plan(cfg16, rx7800xt);
    const MallKvLoraPlan p_3060_l2 = MallKvLoraFuser::plan(cfg16, rtx3060);
    CHECK(p_rx.ok());
    CHECK(p_3060_l2.ok());
    CHECK(p_rx.residency_mode == MallResidencyMode::kFullMallPinned);
    CHECK(p_3060_l2.residency_mode == MallResidencyMode::kPerLayerL2Pinned);
    CHECK(!p_3060_l2.fits_full_mall());
    CHECK(p_3060_l2.launch_reduction_factor >= 3.5 - 1e-9);

    // Rank-32 7-target 8B model:
    //   layer_slab ~ 4.4 MiB > 3 MiB L2 -> clean kVramStreamingFallback on RTX 3060!
    MallKvLoraConfig cfg32{};
    cfg32.num_layers = 32U;
    cfg32.hidden_dim = 4096U;
    cfg32.q_dim      = 4096U;
    cfg32.kv_dim     = 1024U;
    cfg32.ffn_dim    = 11008U;
    cfg32.rank       = 32U;

    const MallKvLoraPlan p_3060_stream = MallKvLoraFuser::plan(cfg32, rtx3060);
    CHECK(p_3060_stream.ok());
    CHECK(p_3060_stream.residency_mode == MallResidencyMode::kVramStreamingFallback);
    CHECK(!p_3060_stream.fits_full_mall());
    CHECK(p_3060_stream.fused_launches_per_layer == 2U);
    CHECK(p_rx.overhead_recovery_pct > p_3060_l2.overhead_recovery_pct);
}

void test_nan_inf_zero_rank_and_overflow_safety() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();

    // 1. Zero-rank plan is a clean no-op with zero slab and zero launches.
    MallKvLoraConfig cfg_zero{};
    cfg_zero.rank = 0U;
    const MallKvLoraPlan p_zero = MallKvLoraFuser::plan(cfg_zero, rx7800xt);
    CHECK(p_zero.ok());
    CHECK(p_zero.total_adapter_slab_bytes == 0ULL);
    CHECK(p_zero.fused_launches_per_layer == 0U);
    CHECK(p_zero.unfused_launches_per_layer == 0U);
    CHECK(p_zero.recovered_tok_per_sec == cfg_zero.base_tok_per_sec);

    // 2. Zero-rank apply_fused_qkv_lora_f32 leaves Q/K/V untouched.
    std::vector<float> q = {1.25f, -2.5f};
    std::vector<float> k = {0.5f};
    std::vector<float> v = {-0.75f};
    std::vector<float> empty_f;
    CHECK(apply_fused_qkv_lora_f32(empty_f, empty_f, empty_f, empty_f, empty_f,
                                   q, k, v, 1, 4, 2, 1, 0, 1.0f) == MallKvLoraStatus::kOk);
    CHECK(q[0] == 1.25f && q[1] == -2.5f && k[0] == 0.5f && v[0] == -0.75f);

    // 3. NaN / Inf in config rejected.
    MallKvLoraConfig cfg_nan{};
    cfg_nan.base_tok_per_sec = std::numeric_limits<double>::quiet_NaN();
    CHECK(MallKvLoraFuser::plan(cfg_nan, rx7800xt).status == MallKvLoraStatus::kNonFiniteInput);

    MallKvLoraConfig cfg_inf{};
    cfg_inf.lora_unfused_tok_per_sec = std::numeric_limits<double>::infinity();
    CHECK(MallKvLoraFuser::plan(cfg_inf, rx7800xt).status == MallKvLoraStatus::kNonFiniteInput);

    // 4. NaN / Inf in apply_fused_qkv_lora_f32 inputs or scale rejected without mutating outputs.
    std::vector<float> x(8, 1.0f);
    std::vector<float> a(3 * 2 * 8, 0.25f);
    std::vector<float> bq(4 * 2, 0.25f);
    std::vector<float> bk(2 * 2, 0.25f);
    std::vector<float> bv(2 * 2, 0.25f);
    std::vector<float> q_out(4, 3.0f);
    std::vector<float> k_out(2, 4.0f);
    std::vector<float> v_out(2, 5.0f);

    CHECK(apply_fused_qkv_lora_f32(x, a, bq, bk, bv, q_out, k_out, v_out,
                                   1, 8, 4, 2, 2,
                                   std::numeric_limits<float>::quiet_NaN()) ==
          MallKvLoraStatus::kNonFiniteInput);
    CHECK(q_out[0] == 3.0f && k_out[0] == 4.0f && v_out[0] == 5.0f);

    x[3] = std::numeric_limits<float>::infinity();
    CHECK(apply_fused_qkv_lora_f32(x, a, bq, bk, bv, q_out, k_out, v_out,
                                   1, 8, 4, 2, 2, 1.0f) ==
          MallKvLoraStatus::kNonFiniteInput);
    CHECK(q_out[0] == 3.0f);

    // 5. Buffer size mismatch rejected.
    x[3] = 1.0f;
    std::vector<float> short_bq(4, 0.25f);
    CHECK(apply_fused_qkv_lora_f32(x, a, short_bq, bk, bv, q_out, k_out, v_out,
                                   1, 8, 4, 2, 2, 1.0f) ==
          MallKvLoraStatus::kBufferSizeMismatch);

    // 6. Integer overflow safety in slab size & helper arithmetic.
    uint64_t tmp = 0ULL;
    CHECK(!mall_checked_mul_u64(std::numeric_limits<uint64_t>::max(), 2ULL, tmp));
    CHECK(!mall_checked_add_u64(std::numeric_limits<uint64_t>::max(), 1ULL, tmp));
    CHECK(!mall_checked_align_up_u64(std::numeric_limits<uint64_t>::max(), 128ULL, tmp));

    MallKvLoraConfig cfg_ovf{};
    cfg_ovf.num_layers = std::numeric_limits<uint32_t>::max();
    cfg_ovf.hidden_dim = std::numeric_limits<uint32_t>::max();
    cfg_ovf.q_dim      = std::numeric_limits<uint32_t>::max();
    cfg_ovf.kv_dim     = std::numeric_limits<uint32_t>::max();
    cfg_ovf.ffn_dim    = std::numeric_limits<uint32_t>::max();
    cfg_ovf.rank       = std::numeric_limits<uint32_t>::max();
    CHECK(MallKvLoraFuser::plan(cfg_ovf, rx7800xt).status == MallKvLoraStatus::kOverflow);
}

void test_bf16_and_fp32_slab_scaling() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();

    MallKvLoraConfig cfg_fp16{};
    cfg_fp16.num_layers    = 16U;
    cfg_fp16.hidden_dim    = 2048U;
    cfg_fp16.q_dim         = 2048U;
    cfg_fp16.kv_dim        = 512U;
    cfg_fp16.ffn_dim       = 5504U;
    cfg_fp16.rank          = 16U;
    cfg_fp16.adapter_dtype = MallLoraDtype::kFp16;

    MallKvLoraConfig cfg_bf16 = cfg_fp16;
    cfg_bf16.adapter_dtype = MallLoraDtype::kBf16;

    MallKvLoraConfig cfg_fp32 = cfg_fp16;
    cfg_fp32.adapter_dtype = MallLoraDtype::kFp32;

    const MallKvLoraPlan p_fp16 = MallKvLoraFuser::plan(cfg_fp16, rx7800xt);
    const MallKvLoraPlan p_bf16 = MallKvLoraFuser::plan(cfg_bf16, rx7800xt);
    const MallKvLoraPlan p_fp32 = MallKvLoraFuser::plan(cfg_fp32, rx7800xt);

    CHECK(p_fp16.ok() && p_bf16.ok() && p_fp32.ok());
    CHECK(p_fp16.total_adapter_slab_bytes == p_bf16.total_adapter_slab_bytes);
    CHECK(p_fp32.total_adapter_slab_bytes == 2ULL * p_fp16.total_adapter_slab_bytes);
    CHECK(p_fp16.fits_full_mall());
    CHECK(p_bf16.fits_full_mall());
    CHECK(p_fp32.fits_full_mall());
}

void test_adversarial_regressions() {
    set_env_var("STRATA_KV_FP8", nullptr);
    const MallGpuProfile rx7800xt = MallGpuProfile::rx7800xt();

    // Regression 6: STRATA_KV_FP8 must be fail-closed for arbitrary non-disabled strings.
    for (const char* bad_fp8 : {"2", "fp8", "e4m3", "E5M2", "enable"}) {
        set_env_var("STRATA_KV_FP8", bad_fp8);
        set_env_var("STRATA_MALL_KV_LORA_FUSER", "1");
        CHECK(mall_kv_lora_fp8_env_requested());
        CHECK(!mall_kv_lora_fuser_enabled());
        MallKvLoraConfig cfg{};
        CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kFp8Rejected);
    }
    set_env_var("STRATA_KV_FP8", "  off  ");
    CHECK(!mall_kv_lora_fp8_env_requested());
    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_MALL_KV_LORA_FUSER", nullptr);

    // Regression 7: wave32_workgroups must not overflow uint32_t when output dim is UINT32_MAX.
    {
        MallKvLoraConfig cfg{};
        cfg.num_layers = 1U;
        cfg.hidden_dim = 1U;
        cfg.q_dim      = std::numeric_limits<uint32_t>::max();
        cfg.kv_dim     = 1U;
        cfg.ffn_dim    = 1U;
        cfg.rank       = 1U;
        cfg.enable_q   = true;
        cfg.enable_k   = false;
        cfg.enable_v   = false;
        cfg.enable_o   = false;
        cfg.enable_gate = false;
        cfg.enable_up   = false;
        cfg.enable_down = false;
        const MallKvLoraPlan p = MallKvLoraFuser::plan(cfg, rx7800xt);
        CHECK(p.ok());
        CHECK(p.fused_passes.size() == 1U);
        CHECK(p.fused_passes[0].wave32_workgroups ==
              1U + (std::numeric_limits<uint32_t>::max() - 1U) / rx7800xt.wave_size);
        CHECK(p.fused_passes[0].wave32_workgroups > 0U);
    }

    // Regression 8: effective_cache_budget_bytes near UINT64_MAX with pin_budget_fraction == 1.0 (no UB).
    {
        MallGpuProfile huge_gpu = rx7800xt;
        huge_gpu.cache_bytes = std::numeric_limits<uint64_t>::max();
        huge_gpu.pin_budget_fraction = 1.0;
        MallKvLoraConfig cfg{};
        const MallKvLoraPlan p = MallKvLoraFuser::plan(cfg, huge_gpu);
        CHECK(p.ok());
        CHECK(p.effective_cache_budget_bytes == std::numeric_limits<uint64_t>::max());
    }

    // Regression 9: Tiny positive tok/s causing 1000.0 / tok_s -> +Inf rejected as kNonFiniteInput.
    {
        MallKvLoraConfig cfg{};
        cfg.base_tok_per_sec = 1e-308;
        cfg.lora_unfused_tok_per_sec = 1e-308;
        CHECK(MallKvLoraFuser::plan(cfg, rx7800xt).status == MallKvLoraStatus::kNonFiniteInput);
    }

    // Regression 10: float-narrowing overflow (> FLT_MAX) in apply_fused_qkv_lora_f32
    // must return kNonFiniteInput AND leave q_out/k_out/v_out completely untouched.
    {
        std::vector<float> x(2, 1e20f);
        std::vector<float> a(3 * 1 * 2, 1e20f);  // dot product ~ 2e40 (finite double, +Inf float)
        std::vector<float> bq(2, 1.0f);
        std::vector<float> bk(2, 1.0f);
        std::vector<float> bv(2, 1.0f);
        std::vector<float> q_out = {1.25f, -2.5f};
        std::vector<float> k_out = {3.5f, -4.5f};
        std::vector<float> v_out = {5.5f, -6.5f};
        const auto q_orig = q_out;
        const auto k_orig = k_out;
        const auto v_orig = v_out;

        const MallKvLoraStatus st = apply_fused_qkv_lora_f32(
            x, a, bq, bk, bv, q_out, k_out, v_out, 1, 2, 2, 2, 1, 1.0f);
        CHECK(st == MallKvLoraStatus::kNonFiniteInput);
        CHECK(q_out == q_orig);
        CHECK(k_out == k_orig);
        CHECK(v_out == v_orig);
    }
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("rx7800xt_mall_residency_rank16_and_rank32",
             test_rx7800xt_mall_residency_rank16_and_rank32);
    run_test("launch_reduction_and_throughput_recovery",
             test_launch_reduction_and_throughput_recovery);
    run_test("fused_qkv_lora_numerical_equivalence",
             test_fused_qkv_lora_numerical_equivalence);
    run_test("fp8_rejection", test_fp8_rejection);
    run_test("rtx3060_3mib_l2_fallback", test_rtx3060_3mib_l2_fallback);
    run_test("nan_inf_zero_rank_and_overflow_safety",
             test_nan_inf_zero_rank_and_overflow_safety);
    run_test("bf16_and_fp32_slab_scaling", test_bf16_and_fp32_slab_scaling);
    run_test("adversarial_regressions", test_adversarial_regressions);

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
