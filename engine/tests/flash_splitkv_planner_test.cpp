// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/flash_splitkv_planner_test.cpp
//
// Standalone C++20 unit tests for strata::core::flash_splitkv_planner.hpp.

#include "strata/core/flash_splitkv_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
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

void test_arch_profiles() {
    const auto rx = GpuArchProfile::rx7800xt_gfx1101();
    CHECK(rx.vendor == GpuVendor::AmdRdna3);
    CHECK(rx.cu_or_sm_count == 60U);
    CHECK(rx.wave_size == 32U);
    CHECK(rx.l2_or_mall_bytes == 64ULL * 1024ULL * 1024ULL);
    CHECK(rx.lds_or_smem_bytes == 64U * 1024U);
    CHECK(rx.peak_bw_gbs == 624.0);

    const auto rtx = GpuArchProfile::rtx3060_sm86();
    CHECK(rtx.vendor == GpuVendor::NvidiaAmpere);
    CHECK(rtx.cu_or_sm_count == 28U);
    CHECK(rtx.wave_size == 32U);
    CHECK(rtx.l2_or_mall_bytes == 3ULL * 1024ULL * 1024ULL);
    CHECK(rtx.lds_or_smem_bytes == 48U * 1024U);
    CHECK(rtx.max_optin_smem_bytes == 99U * 1024U);
    CHECK(rtx.peak_bw_gbs == 360.0);

    const auto gen = GpuArchProfile::from_device_props(
        40U, 64U, 16ULL * 1024ULL * 1024ULL, 64U * 1024U, 450.0, "generic_wave64");
    CHECK(gen.cu_or_sm_count == 40U);
    CHECK(gen.wave_size == 64U);
    CHECK(gen.preferred_block_threads == 256U);
}

void test_rx7800xt_wave_tail_avoidance_1k_to_1m() {
    const auto rx = GpuArchProfile::rx7800xt_gfx1101();
    const uint32_t seq_lens[] = {
        1024U, 2048U, 4096U, 8192U, 16384U, 32768U,
        65536U, 131072U, 262144U, 524288U, 1048576U
    };
    const uint32_t kv_heads_list[] = {1U, 4U, 8U};
    const uint32_t page_sizes[] = {16U, 32U};

    for (uint32_t kv_heads : kv_heads_list) {
        for (uint32_t page_sz : page_sizes) {
            for (uint32_t seq_len : seq_lens) {
                SplitKvQuery q{};
                q.batch_size        = 1U;
                q.n_q_heads         = 32U;
                q.n_kv_heads        = kv_heads;
                q.head_dim          = 128U;
                q.kv_seq_len        = seq_len;
                q.q_seq_len         = 1U;
                q.page_block_tokens = page_sz;
                q.min_chunk_tokens  = 128U;
                q.kv_format         = KvFormat::K8V4;
                q.enable_gqa_pack   = true;

                const SplitKvPlan p = plan_flash_splitkv(rx, q);
                CHECK(p.valid);
                CHECK(p.reject_reason == SplitKvRejectReason::None);
                CHECK(p.num_splits >= 1U);
                CHECK((p.tokens_per_split % page_sz) == 0U);
                CHECK(static_cast<uint64_t>(p.num_splits) * p.tokens_per_split >= seq_len);
                if (p.num_splits > 1U) {
                    CHECK(p.tokens_per_split >= q.min_chunk_tokens);
                    CHECK(static_cast<uint64_t>(p.num_splits - 1U) * p.tokens_per_split < seq_len);
                }
                CHECK(p.grid_x == p.num_splits);
                CHECK(p.total_blocks == p.grid_x * p.grid_y * p.grid_z);
                CHECK((p.block_threads % rx.wave_size) == 0U);
                CHECK(p.dynamic_smem_bytes <= rx.max_optin_smem_bytes);

                // Strictly avoid the 61..65 block wave-quantization tail zone on 60 CUs.
                CHECK(!(p.total_blocks >= 61U && p.total_blocks <= 65U));
                if (p.full_waves > 1U) {
                    CHECK(p.wave_efficiency >= 0.75);
                }
            }
        }
    }

    // Small KV working set should fit in 64 MiB Infinity Cache on RX 7800 XT.
    SplitKvQuery small_q{};
    small_q.n_q_heads  = 32U;
    small_q.n_kv_heads = 4U;
    small_q.head_dim   = 128U;
    small_q.kv_seq_len = 4096U;
    small_q.kv_format  = KvFormat::K8V4;
    const SplitKvPlan small_p = plan_flash_splitkv(rx, small_q);
    CHECK(small_p.valid);
    CHECK(small_p.l2_kv_resident_hint);
}

void test_rtx3060_28sm_scaling() {
    const auto rtx = GpuArchProfile::rtx3060_sm86();
    const auto rx  = GpuArchProfile::rx7800xt_gfx1101();

    const uint32_t seq_lens[] = {
        1024U, 4096U, 16384U, 65536U, 262144U, 1048576U
    };

    for (uint32_t seq_len : seq_lens) {
        SplitKvQuery q{};
        q.batch_size        = 1U;
        q.n_q_heads         = 32U;
        q.n_kv_heads        = 4U;
        q.head_dim          = 128U;
        q.kv_seq_len        = seq_len;
        q.page_block_tokens = 16U;
        q.min_chunk_tokens  = 128U;
        q.kv_format         = KvFormat::Fp16;
        q.enable_gqa_pack   = true;

        const SplitKvPlan p_rtx = plan_flash_splitkv(rtx, q);
        CHECK(p_rtx.valid);
        CHECK((p_rtx.tokens_per_split % 16U) == 0U);
        CHECK((p_rtx.block_threads % 32U) == 0U);
        CHECK(p_rtx.dynamic_smem_bytes <= rtx.max_optin_smem_bytes);
        // Avoid 29..32 block tail-effect zone on 28 SMs.
        CHECK(!(p_rtx.total_blocks >= 29U && p_rtx.total_blocks <= 32U));
        if (p_rtx.full_waves > 1U) {
            CHECK(p_rtx.wave_efficiency >= 0.75);
        }

        // At long context (64K+), RX 7800 XT (60 CUs) should dispatch more total
        // blocks than RTX 3060 (28 SMs).
        if (seq_len >= 65536U) {
            const SplitKvPlan p_rx = plan_flash_splitkv(rx, q);
            CHECK(p_rx.valid);
            CHECK(p_rx.total_blocks > p_rtx.total_blocks);
            CHECK(p_rx.num_splits > p_rtx.num_splits);
        }
    }
}

void test_gqa_32q_4kv_packing() {
    const auto rx  = GpuArchProfile::rx7800xt_gfx1101();
    const auto rtx = GpuArchProfile::rtx3060_sm86();

    SplitKvQuery q{};
    q.batch_size        = 1U;
    q.n_q_heads         = 32U;
    q.n_kv_heads        = 4U;
    q.head_dim          = 128U;
    q.kv_seq_len        = 65536U;
    q.page_block_tokens = 16U;
    q.min_chunk_tokens  = 128U;
    q.kv_format         = KvFormat::K8V4;
    q.enable_gqa_pack   = true;

    // On RX 7800 XT (60 CUs), grid_y=4 divides 60 evenly -> exact 100% wave efficiency!
    const SplitKvPlan p_rx = plan_flash_splitkv(rx, q);
    CHECK(p_rx.valid);
    CHECK(p_rx.gqa_group_size == 8U);
    CHECK(p_rx.grid_y == 4U);
    CHECK(p_rx.grid_z == 1U);
    CHECK((p_rx.total_blocks % 60U) == 0U);
    CHECK(p_rx.wave_efficiency > 0.999999);

    // On RTX 3060 (28 SMs), grid_y=4 divides 28 evenly -> exact 100% wave efficiency!
    const SplitKvPlan p_rtx = plan_flash_splitkv(rtx, q);
    CHECK(p_rtx.valid);
    CHECK(p_rtx.gqa_group_size == 8U);
    CHECK(p_rtx.grid_y == 4U);
    CHECK((p_rtx.total_blocks % 28U) == 0U);
    CHECK(p_rtx.wave_efficiency > 0.999999);

    // Unpacked GQA mode: grid_y == n_q_heads == 32.
    q.enable_gqa_pack = false;
    const SplitKvPlan p_unpacked = plan_flash_splitkv(rx, q);
    CHECK(p_unpacked.valid);
    CHECK(p_unpacked.gqa_group_size == 1U);
    CHECK(p_unpacked.grid_y == 32U);
}

void test_kv_formats_and_fp8_rejection() {
    CHECK(STRATA_KV_FP8 == 0);
    CHECK(!kFlashSplitKvFp8Supported);
    CHECK(kv_bytes_per_token_per_head(KvFormat::Fp8, 128U) == 0U);

    const auto rx  = GpuArchProfile::rx7800xt_gfx1101();
    const auto rtx = GpuArchProfile::rtx3060_sm86();
    const auto gen = GpuArchProfile::from_device_props(
        32U, 32U, 8ULL * 1024ULL * 1024ULL, 48U * 1024U, 400.0);

    const KvFormat valid_formats[] = {
        KvFormat::Fp16, KvFormat::Int8, KvFormat::K8V4, KvFormat::Q4_0
    };
    for (KvFormat fmt : valid_formats) {
        CHECK(kv_bytes_per_token_per_head(fmt, 128U) > 0U);
        SplitKvQuery q{};
        q.kv_format = fmt;
        q.kv_seq_len = 8192U;
        CHECK(plan_flash_splitkv(rx, q).valid);
        CHECK(plan_flash_splitkv(rtx, q).valid);
        CHECK(plan_flash_splitkv(gen, q).valid);
    }

    // Strict FP8 rejection across all profiles.
    SplitKvQuery fp8_q{};
    fp8_q.kv_format = KvFormat::Fp8;
    fp8_q.kv_seq_len = 8192U;

    const SplitKvPlan r1 = plan_flash_splitkv(rx, fp8_q);
    CHECK(!r1.valid);
    CHECK(r1.reject_reason == SplitKvRejectReason::Fp8Forbidden);

    const SplitKvPlan r2 = plan_flash_splitkv(rtx, fp8_q);
    CHECK(!r2.valid);
    CHECK(r2.reject_reason == SplitKvRejectReason::Fp8Forbidden);

    const SplitKvPlan r3 = plan_flash_splitkv(gen, fp8_q);
    CHECK(!r3.valid);
    CHECK(r3.reject_reason == SplitKvRejectReason::Fp8Forbidden);
}

void test_scratch_budget_bounds() {
    const auto rx = GpuArchProfile::rx7800xt_gfx1101();

    SplitKvQuery q{};
    q.batch_size        = 2U;
    q.n_q_heads         = 32U;
    q.n_kv_heads        = 4U;
    q.head_dim          = 128U;
    q.kv_seq_len        = 65536U;
    q.q_seq_len         = 1U;
    q.kv_format         = KvFormat::K8V4;

    // Tight scratch cap: 128 KiB -> planner must stay within budget.
    q.max_scratch_bytes = 128ULL * 1024ULL;
    const SplitKvPlan p_tight = plan_flash_splitkv(rx, q);
    CHECK(p_tight.valid);
    CHECK(p_tight.scratch_bytes <= q.max_scratch_bytes);
    CHECK(p_tight.num_splits >= 1U);

    // Ultra-tight scratch cap: 512 bytes (less than 2 splits require) -> fallback to 1 split, 0 scratch.
    q.max_scratch_bytes = 512ULL;
    const SplitKvPlan p_single = plan_flash_splitkv(rx, q);
    CHECK(p_single.valid);
    CHECK(p_single.num_splits == 1U);
    CHECK(p_single.scratch_bytes == 0ULL);
    CHECK(!p_single.uses_split_combine);
}

void test_combine_splitkv_exact_equivalence() {
    constexpr uint32_t kSeqLen  = 2048U;
    constexpr uint32_t kHeadDim = 128U;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> q(kHeadDim);
    std::vector<float> k(static_cast<size_t>(kSeqLen) * kHeadDim);
    std::vector<float> v(static_cast<size_t>(kSeqLen) * kHeadDim);
    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);
    for (float& x : v) x = dist(rng);

    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    // Compute exact fp32 attention logits (with large +400.0 offset to stress
    // log-sum-exp overflow/underflow stability), then compute single-pass
    // softmax attention reference in fp64 from those exact fp32 logits.
    std::vector<float> scores(kSeqLen);
    float max_score_f32 = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0U; t < kSeqLen; ++t) {
        double dot = 0.0;
        for (uint32_t d = 0U; d < kHeadDim; ++d) {
            dot += static_cast<double>(q[d]) *
                   static_cast<double>(k[static_cast<size_t>(t) * kHeadDim + d]);
        }
        const float shifted =
            static_cast<float>(dot * static_cast<double>(scale) + 400.0 +
                               ((t % 512U == 0U) ? 8.0 : 0.0));
        scores[t] = shifted;
        if (shifted > max_score_f32) max_score_f32 = shifted;
    }

    const double max_score = static_cast<double>(max_score_f32);
    double ref_l = 0.0;
    std::vector<double> ref_o(kHeadDim, 0.0);
    for (uint32_t t = 0U; t < kSeqLen; ++t) {
        const double p = std::exp(static_cast<double>(scores[t]) - max_score);
        ref_l += p;
        for (uint32_t d = 0U; d < kHeadDim; ++d) {
            ref_o[d] += p * static_cast<double>(v[static_cast<size_t>(t) * kHeadDim + d]);
        }
    }
    for (uint32_t d = 0U; d < kHeadDim; ++d) {
        ref_o[d] /= ref_l;
    }
    const double ref_lse = max_score + std::log(ref_l);

    // Test multiple split counts including uneven splits + an injected empty split.
    const uint32_t split_counts[] = {1U, 7U, 15U, 30U, 60U};
    for (uint32_t num_splits : split_counts) {
        const uint32_t tps = (kSeqLen + num_splits - 1U) / num_splits;
        const uint32_t total_slots = num_splits + 1U;  // +1 empty split slot
        std::vector<float> partial_o(static_cast<size_t>(total_slots) * kHeadDim, 0.0f);
        std::vector<float> partial_m(total_slots, -std::numeric_limits<float>::infinity());
        std::vector<float> partial_l(total_slots, 0.0f);

        for (uint32_t s = 0U; s < num_splits; ++s) {
            const uint32_t start = s * tps;
            const uint32_t end   = std::min(kSeqLen, start + tps);
            if (start >= end) {
                continue;
            }
            float ms_f32 = -std::numeric_limits<float>::infinity();
            for (uint32_t t = start; t < end; ++t) {
                if (scores[t] > ms_f32) ms_f32 = scores[t];
            }
            const double ms = static_cast<double>(ms_f32);
            double ls = 0.0;
            std::vector<double> os(kHeadDim, 0.0);
            for (uint32_t t = start; t < end; ++t) {
                const double w = std::exp(static_cast<double>(scores[t]) - ms);
                ls += w;
                for (uint32_t d = 0U; d < kHeadDim; ++d) {
                    os[d] += w * static_cast<double>(v[static_cast<size_t>(t) * kHeadDim + d]);
                }
            }
            partial_m[s] = ms_f32;
            partial_l[s] = static_cast<float>(ls);
            for (uint32_t d = 0U; d < kHeadDim; ++d) {
                partial_o[static_cast<size_t>(s) * kHeadDim + d] = static_cast<float>(os[d] / ls);
            }
        }

        std::vector<float> out_o(kHeadDim, -999.0f);
        float out_lse = 0.0f;
        const bool ok = SplitKvCombineReference::combine_splitkv_f32(
            partial_o.data(), partial_m.data(), partial_l.data(),
            total_slots, kHeadDim, out_o.data(), &out_lse);
        CHECK(ok);

        double max_abs_err = 0.0;
        for (uint32_t d = 0U; d < kHeadDim; ++d) {
            const double err = std::fabs(static_cast<double>(out_o[d]) - ref_o[d]);
            if (err > max_abs_err) max_abs_err = err;
        }
        CHECK(max_abs_err < 1e-6);
        CHECK(std::fabs(static_cast<double>(out_lse) - ref_lse) < 1e-4);
    }

    // Verify batch combine helper across 4 rows x 2 splits.
    constexpr uint32_t kRows = 4U;
    constexpr uint32_t kSplits = 2U;
    constexpr uint32_t kDim = 8U;
    std::vector<float> b_po(kRows * kSplits * kDim, 2.0f);
    std::vector<float> b_pm(kRows * kSplits, 1.0f);
    std::vector<float> b_pl(kRows * kSplits, 3.0f);
    std::vector<float> b_out(kRows * kDim, 0.0f);
    CHECK(SplitKvCombineReference::combine_splitkv_batch_f32(
        b_po.data(), b_pm.data(), b_pl.data(), kRows, kSplits, kDim, b_out.data()));
    for (float x : b_out) {
        CHECK(std::fabs(x - 2.0f) < 1e-6f);
    }
}

void test_combine_nan_inf_guards() {
    constexpr uint32_t kDim = 4U;
    float po[2 * kDim] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float pm[2] = {1.0f, 2.0f};
    float pl[2] = {1.0f, 1.0f};
    float out[kDim] = {0.0f};

    // Valid baseline
    CHECK(SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));

    // NaN in partial_m
    pm[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    CHECK(out[0] == 0.0f);
    pm[1] = 2.0f;

    // +Inf in partial_m
    pm[0] = std::numeric_limits<float>::infinity();
    CHECK(!SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    pm[0] = 1.0f;

    // Negative partial_l
    pl[1] = -0.5f;
    CHECK(!SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    pl[1] = 1.0f;

    // +Inf in partial_l
    pl[0] = std::numeric_limits<float>::infinity();
    CHECK(!SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    pl[0] = 1.0f;

    // NaN in partial_o
    po[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    po[3] = 4.0f;

    // All-empty splits (l=0, m=-inf) -> valid, zero output
    pm[0] = -std::numeric_limits<float>::infinity();
    pm[1] = -std::numeric_limits<float>::infinity();
    pl[0] = 0.0f;
    pl[1] = 0.0f;
    CHECK(SplitKvCombineReference::combine_splitkv_f32(po, pm, pl, 2U, kDim, out));
    for (float x : out) CHECK(x == 0.0f);
}

void test_dynamic_env_toggle() {
    ::unsetenv("STRATA_FLASH_SPLITKV_PLANNER");
    CHECK(!flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "1", 1);
    CHECK(flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "0", 1);
    CHECK(!flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "true", 1);
    CHECK(flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "FALSE", 1);
    CHECK(!flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "ON", 1);
    CHECK(flash_splitkv_planner_enabled());

    ::setenv("STRATA_FLASH_SPLITKV_PLANNER", "yes", 1);
    CHECK(flash_splitkv_planner_enabled());

    ::unsetenv("STRATA_FLASH_SPLITKV_PLANNER");
    CHECK(!flash_splitkv_planner_enabled());
}

void test_invalid_inputs() {
    const auto rx = GpuArchProfile::rx7800xt_gfx1101();

    GpuArchProfile bad_arch = rx;
    bad_arch.cu_or_sm_count = 0U;
    SplitKvQuery q{};
    const SplitKvPlan p1 = plan_flash_splitkv(bad_arch, q);
    CHECK(!p1.valid);
    CHECK(p1.reject_reason == SplitKvRejectReason::InvalidArch);

    // Non-divisible GQA heads (n_q_heads=30, n_kv_heads=4)
    SplitKvQuery bad_q = q;
    bad_q.n_q_heads = 30U;
    bad_q.n_kv_heads = 4U;
    const SplitKvPlan p2 = plan_flash_splitkv(rx, bad_q);
    CHECK(!p2.valid);
    CHECK(p2.reject_reason == SplitKvRejectReason::InvalidQuery);

    // Zero kv_seq_len
    SplitKvQuery zero_q = q;
    zero_q.kv_seq_len = 0U;
    const SplitKvPlan p3 = plan_flash_splitkv(rx, zero_q);
    CHECK(!p3.valid);
    CHECK(p3.reject_reason == SplitKvRejectReason::InvalidQuery);
}

void test_adversarial_regressions() {
    const auto rx = GpuArchProfile::rx7800xt_gfx1101();

    // (a) grid_z 32-bit overflow (65536 * 65536 == 0 mod 2^32) must NOT divide by zero.
    {
        SplitKvQuery q{};
        q.batch_size = 65536U;
        q.q_seq_len  = 65536U;
        const SplitKvPlan p = plan_flash_splitkv(rx, q);
        CHECK(!p.valid);
        CHECK(p.reject_reason == SplitKvRejectReason::InvalidQuery);
    }

    // (b) NaN / +Inf peak_bw_gbs must be rejected as InvalidArch.
    {
        GpuArchProfile nan_arch = rx;
        nan_arch.peak_bw_gbs = std::numeric_limits<double>::quiet_NaN();
        SplitKvQuery q{};
        const SplitKvPlan p1 = plan_flash_splitkv(nan_arch, q);
        CHECK(!p1.valid);
        CHECK(p1.reject_reason == SplitKvRejectReason::InvalidArch);

        GpuArchProfile inf_arch = rx;
        inf_arch.peak_bw_gbs = std::numeric_limits<double>::infinity();
        const SplitKvPlan p2 = plan_flash_splitkv(inf_arch, q);
        CHECK(!p2.valid);
        CHECK(p2.reject_reason == SplitKvRejectReason::InvalidArch);
    }

    // (c) 32-bit smem wraparound (page_block_tokens=65536, head_dim=16384 -> kv_tile_bytes wraps mod 2^32)
    //     must be rejected as SmemBudgetExceeded rather than passing.
    {
        SplitKvQuery q{};
        q.page_block_tokens = 65536U;
        q.head_dim          = 16384U;
        q.kv_format         = KvFormat::Fp16;
        const SplitKvPlan p = plan_flash_splitkv(rx, q);
        CHECK(!p.valid);
        CHECK(p.reject_reason == SplitKvRejectReason::SmemBudgetExceeded);
    }

    // (d) Huge head_dim (0x40000000) must reject as SmemBudgetExceeded (not wrap to 0 / Fp8Forbidden).
    {
        SplitKvQuery q{};
        q.head_dim  = 0x40000000U;
        q.kv_format = KvFormat::Fp16;
        const SplitKvPlan p = plan_flash_splitkv(rx, q);
        CHECK(!p.valid);
        CHECK(p.reject_reason == SplitKvRejectReason::SmemBudgetExceeded);
    }

    // (e) Overflow-free ceil_div_u32 and saturating compute_splitkv_scratch_bytes.
    CHECK(detail::ceil_div_u32(0xFFFFFFFFU, 16U) == 268435456U);
    CHECK(compute_splitkv_scratch_bytes(0xFFFFFFFFU, 0xFFFFFFFFU, 32U, 128U, 4U) ==
          std::numeric_limits<uint64_t>::max());

    // (f) combine_splitkv_batch_f32 rejects null pointers cleanly without pointer arithmetic UB.
    CHECK(!SplitKvCombineReference::combine_splitkv_batch_f32(
        nullptr, nullptr, nullptr, 2U, 2U, 4U, nullptr));
}

}  // namespace

int main() {
    run_test("arch_profiles", test_arch_profiles);
    run_test("rx7800xt_wave_tail_avoidance_1k_to_1m", test_rx7800xt_wave_tail_avoidance_1k_to_1m);
    run_test("rtx3060_28sm_scaling", test_rtx3060_28sm_scaling);
    run_test("gqa_32q_4kv_packing", test_gqa_32q_4kv_packing);
    run_test("kv_formats_and_fp8_rejection", test_kv_formats_and_fp8_rejection);
    run_test("scratch_budget_bounds", test_scratch_budget_bounds);
    run_test("combine_splitkv_exact_equivalence", test_combine_splitkv_exact_equivalence);
    run_test("combine_nan_inf_guards", test_combine_nan_inf_guards);
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("invalid_inputs", test_invalid_inputs);
    run_test("adversarial_regressions", test_adversarial_regressions);

    std::printf("SUMMARY: passed=%d failed=%d\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
